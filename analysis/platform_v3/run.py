"""User EOS against fixed LJ simulation and 16-fluid HEOS reference grids."""
import sys,json,hashlib,math,uuid,datetime,statistics,collections,html,csv,subprocess,shutil,platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
V2=ROOT.parent/'platform_v2'
sys.path.insert(0,str(V2))
from core import make_eos,Unsupported
from paper.legacy_eos import Cubic,props
import CoolProp.CoolProp as CP
R=8.31446261815324
FLUIDS=['Argon','Krypton','Xenon','Nitrogen','Methane','Propane','n-Butane','Benzene','CarbonDioxide','R134a','Acetone','SulfurDioxide','Water','Ammonia','Methanol','Ethanol']
LJ_MAP={'p':'p','u_res':'u_res','cv':'cv','cp':'cp','kappa_T':'kappa_T','speed_sound_squared':'speed_sound_squared'}
REAL_PROPS={'p','cv','cp','speed_sound','u'}
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def finite(v):
    try:
        v=float(v);return v if math.isfinite(v) else None
    except (ValueError,TypeError,OverflowError):return None
def card(spec,fluid):
    lj=fluid=='LJ'
    if lj:base={'Tc':1.32,'Pc':0.1300602,'omega':-0.042286,'R':1.0,'molar_mass':1.0}
    else:base={'Tc':CP.PropsSI('Tcrit',fluid),'Pc':CP.PropsSI('Pcrit',fluid),'omega':CP.PropsSI('acentric',fluid),'rhoc':CP.PropsSI('rhomolar_critical',fluid),'R':R,'molar_mass':CP.PropsSI('molar_mass',fluid)}
    if spec.get('parameter_recipe')=='vdW_critical':base.update(a=27*base['R']**2*base['Tc']**2/(64*base['Pc']),b=base['R']*base['Tc']/(8*base['Pc']))
    base.update(spec.get('parameters',{}));base.update(spec.get('fluid_parameters',{}).get(fluid,{}))
    if any(f not in base for f in spec.get('required_parameters',[])):raise ValueError('Missing parameters for '+fluid)
    domain=(spec.get('domains',{}).get(fluid) or spec.get('domain',{}))
    if not domain:domain={'T':[1e-8,1e6],'rho':[1e-12,1e8]}
    if spec.get('rho_limit_parameter'):
        limit=1/base[spec['rho_limit_parameter']]
        domain={'T':list(domain['T']),'rho':[domain['rho'][0],min(domain['rho'][1],0.999*limit)]}
    c=dict(id=spec['id'],version=spec['version'],source=spec['source'],parameter_source=spec['parameter_source'],unit_system='LJ_reduced' if lj else 'SI_molar',domain=domain,kind=spec['kind'],R=base['R'],parameters=base)
    for field in ('expression','residual_expression','closure','quadrature_tolerance','T_red','rho_red','alpha_r','alpha_0'):
        if field in spec:c[field]=spec[field]
    if spec['kind']=='helmholtz':
        c['T_red']=base.get('T_red',spec.get('T_red',base['Tc']))
        c['rho_red']=base.get('rho_red',spec.get('rho_red',base.get('rhoc',1.0)))
    if not lj:c['molar_mass']=base['molar_mass']
    return c
def predict(eos,t,d,prop):
    if not eos.inside(t,d):return None,'outside_domain'
    try:
        x=eos.properties(t,d)
        if prop=='speed_sound_squared':v=x['speed_sound']**2 if 'speed_sound' in x else None
        else:v=x.get(prop)
        if v is None:return None,'unsupported_property'
        v=finite(v)
        return (v,'ok') if v is not None else (None,'nonfinite_prediction')
    except Unsupported:return None,'unsupported_state'
    except (ValueError,ZeroDivisionError,OverflowError,ArithmeticError) as e:return None,'model_failure:'+type(e).__name__
def rec(dataset,fluid,model,source,prop,t,d,phase,ref,pred,status,point,flag=None):
    err=pred-ref if status=='ok' else None
    return dict(dataset=dataset,fluid=fluid,model=model,reference_kind=source,property=prop,T=t,rho=d,phase=phase,point_id=point,flag=flag,reference=ref,prediction=pred,error=err,status=status)
def metrics(rows):
    good=[r for r in rows if r['status']=='ok'];e=np.array([r['error'] for r in good]);rel=np.array([abs(r['error']/r['reference']) for r in good if abs(r['reference'])>1e-10]);
    return dict(planned=len(rows),valid=len(good),coverage=len(good)/len(rows) if rows else None,status_counts=dict(collections.Counter(r['status'] for r in rows)),bias=float(e.mean()) if len(e) else None,MAE=float(abs(e).mean()) if len(e) else None,RMSE=float(np.sqrt(np.mean(e*e))) if len(e) else None,AAD_percent=float(100*rel.mean()) if len(rel) else None,relative_n=len(rel))
def run_lj(spec,out):
    src=V2/'paper/lj_full/rows.json'; raw=load(src); eos=make_eos(card(spec,'LJ'));rows=[]
    cache={}
    for r in raw:
        point=f"{r['sheet']}:{r['line']}";t,d=r['T'],r['rho'];prop=r['property'];ref=r['reference'];phase=r['region']
        key=(t,d,prop)
        if key not in cache:cache[key]=predict(eos,t,d,prop)
        pred,status=cache[key]
        rows.append(rec('LJ','LJ',spec['id'],'simulation',prop,t,d,phase,ref,pred,status,point,r['flag']))
        if r['status']=='ok':rows.append(rec('LJ','LJ','PR','simulation',prop,t,d,phase,ref,r['prediction'],'ok',point,r['flag']))
        else:rows.append(rec('LJ','LJ','PR','simulation',prop,t,d,phase,ref,None,r['status'],point,r['flag']))
    # Classical van der Waals pressure, with candidate LJ critical constants from prior report.
    a=27*1.32**2/(64*.1300602);b=1.32/(8*.1300602)
    for r in raw:
        if r['property']!='p':continue
        t,d=r['T'],r['rho'];den=1-b*d
        pred=finite(t*d/den-a*d*d) if den>0 else None
        status='ok' if pred is not None else 'outside_covolume_domain'
        rows.append(rec('LJ','LJ','vdW','simulation','p',t,d,r['region'],r['reference'],pred,status,f"{r['sheet']}:{r['line']}",r['flag']))
    # Original Redlich-Kwong pressure baseline.
    ark=.42748*1.32**2.5/.1300602;brk=.08664*1.32/.1300602
    for r in raw:
        if r['property']!='p':continue
        t,d=r['T'],r['rho']
        rk=finite(t*d/(1-brk*d)-ark*d*d/(math.sqrt(t)*(1+brk*d))) if brk*d<1 else None
        rows.append(rec('LJ','LJ','RK','simulation','p',t,d,r['region'],r['reference'],rk,'ok' if rk is not None else 'outside_covolume_domain',f"{r['sheet']}:{r['line']}",r['flag']))
    # SRK on the same simulation rows; source property conventions follow lj_full.py.
    MAP={'pvT':('p','p'),'u':('u_res','ur'),'c_v':('cv','cv'),'c_p':('cp','cp'),'beta':('kappa_T','kappa'),'alpha':('alpha_p','ap'),'gamma':('gamma','gam'),'mue_JT':('muJT','muJT'),'Grueneisen':('Grun','Grun'),'w':('speed_sound_squared','w2'),'mue':('mu_res','mur')}
    srk=Cubic('SRK',Tc=1.32,Pc=.1300602,omega=-.042286,R=1.0)
    for sheet,(property_name,outkey) in MAP.items():
        items=[r for r in raw if r['sheet']==sheet]
        for start in range(0,len(items),1000):
            block=items[start:start+1000]
            t=np.array([r['T'] for r in block]);d=np.array([r['rho'] for r in block])
            try:
                with np.errstate(all='ignore'):
                    result=props(srk,t,d,1.32,.1300602)
                    values=t*d*result['Z'] if outkey=='p' else result[outkey]
                for i,r in enumerate(block):
                    v=finite(values[i]);status='ok' if v is not None else 'nonfinite_prediction'
                    if d[i]*srk.Ob*srk.rhor>=1:status='outside_covolume_domain';v=None
                    elif outkey in ('cp','kappa','ap','muJT','w2') and result['W'][i]<=0:status='mechanically_unstable';v=None
                    rows.append(rec('LJ','LJ','SRK','simulation',property_name,r['T'],r['rho'],r['region'],r['reference'],v,status,f"{sheet}:{r['line']}",r['flag']))
            except (ValueError,ZeroDivisionError,OverflowError,ArithmeticError) as e:
                for r in block:rows.append(rec('LJ','LJ','SRK','simulation',property_name,r['T'],r['rho'],r['region'],r['reference'],None,'model_failure:'+type(e).__name__,f"{sheet}:{r['line']}",r['flag']))
    dump(out/'lj_rows.json',rows)
    return rows,sha(src)
def run_real(spec,out):
    rows=[];source_hashes={}
    for fluid in FLUIDS:
        src=V2/'paper/real_dense'/fluid/'rows.json';source_hashes[fluid]=sha(src)
        raw=load(src);eos=make_eos(card(spec,fluid));unique={}
        for r in raw:
            if r['model']!='PR':continue
            key=(r['kind'],r['T'],r.get('rhor'),r['property'])
            point=f"{r['kind']}:{r['Tr']}:{r.get('rhor','sat')}:{r['property']}"
            prop=r['property'];t=r['T'];d=r.get('rho');ref=r['reference']
            if r['status']=='reference_two_phase':pred,status=None,'reference_two_phase'
            elif ref is None:pred,status=None,'reference_failure'
            elif r['kind']=='saturation':pred,status=None,'saturation_not_implemented'
            else:pred,status=predict(eos,t,d,prop)
            rows.append(rec('real',fluid,spec['id'],'reference_eos',prop,t,d,r['phase'],ref,pred,status,point))
            # vdW is a classical pressure-only baseline.
            if r['kind']=='grid' and prop=='p':
                tc=CP.PropsSI('Tcrit',fluid);pc=CP.PropsSI('Pcrit',fluid);a=27*R*R*tc*tc/(64*pc);b=R*tc/(8*pc);a_rk=.42748*R*R*tc**2.5/pc;b_rk=.08664*R*tc/pc
                pv=finite(R*t*d/(1-b*d)-a*d*d) if b*d<1 and ref is not None else None
                st='reference_two_phase' if ref is None else 'ok' if pv is not None else 'outside_covolume_domain'
                rows.append(rec('real',fluid,'vdW','reference_eos','p',t,d,r['phase'],ref,pv,st,point))
                rv=finite(R*t*d/(1-b_rk*d)-a_rk*d*d/(math.sqrt(t)*(1+b_rk*d))) if b_rk*d<1 and ref is not None else None
                rs='reference_two_phase' if ref is None else 'ok' if rv is not None else 'outside_covolume_domain'
                rows.append(rec('real',fluid,'RK','reference_eos','p',t,d,r['phase'],ref,rv,rs,point))
        # Preserve existing PR/SRK on exactly the same planned points.
        for r in raw:
            point=f"{r['kind']}:{r['Tr']}:{r.get('rhor','sat')}:{r['property']}"
            rows.append(rec('real',fluid,r['model'],'reference_eos',r['property'],r['T'],r.get('rho'),r['phase'],r['reference'],r['prediction'],r['status'],point))
        print(fluid,len(rows),flush=True)
    dump(out/'real_rows.json',rows)
    return rows,source_hashes
def summarize(rows,out):
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['dataset'],r['fluid'],r['model'],r['property'],r['phase'])].append(r)
    result=[dict(zip(('dataset','fluid','model','property','phase'),k),**metrics(v)) for k,v in groups.items()]
    dump(out/'summary.json',result)
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['dataset','fluid','model','property','phase','planned','valid','coverage','bias','MAE','RMSE','AAD_percent','relative_n','status_counts']);w.writeheader();w.writerows(result)
    return result
def dashboard(summary,out,spec):
    lines=['<!doctype html><meta charset="utf-8"><title>EOS 输入方程对比</title><style>body{font:15px system-ui;margin:3em auto;max-width:1300px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:5px;text-align:right}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f5f7fa}</style>',f'<h1>{html.escape(spec["id"])} 与经典/工业方程对比</h1><p>候选研究结果。LJ 为模拟参考；真实流体为 HEOS 参考方程，不是实验真值。PR、SRK 为工业常用立方方程；vdW 为经典方程。对比须同时查看覆盖率和共同成功点。</p>','<p><a href="summary.csv">统计 CSV</a> · <a href="lj_rows.json">LJ 逐点</a> · <a href="real_rows.json">真实流体逐点</a> · <a href="manifest.json">运行清单</a></p>']
    for dataset in ('LJ','real'):
        rr=[x for x in summary if x['dataset']==dataset]
        lines.append(f'<h2>{dataset}</h2><table><tr><th>流体 / 模型 / 性质 / 区域</th><th>计划</th><th>有效</th><th>覆盖率</th><th>Bias</th><th>MAE</th><th>RMSE</th><th>AAD %</th></tr>')
        for x in rr:
            def fmt(v):return '—' if v is None else f'{v:.4g}'
            lines.append(f'<tr><td>{html.escape(x["fluid"])} / {html.escape(x["model"])} / {html.escape(x["property"])} / {html.escape(str(x["phase"]))}</td><td>{x["planned"]}</td><td>{x["valid"]}</td><td>{fmt(x["coverage"])}</td><td>{fmt(x["bias"])}</td><td>{fmt(x["MAE"])}</td><td>{fmt(x["RMSE"])}</td><td>{fmt(x["AAD_percent"])}</td></tr>')
        lines.append('</table>')
    (out/'dashboard.html').write_text(''.join(lines),encoding='utf-8')
def main(path):
    path=Path(path).resolve();spec=load(path)
    for key in ('id','version','source','parameter_source','kind'):assert key in spec,key
    if spec['kind'] not in ('pvt','helmholtz'):raise ValueError('kind must be pvt or helmholtz')
    runroot=ROOT/'runs';runroot.mkdir(exist_ok=True)
    out=runroot/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]);out.mkdir()
    manifest=dict(status='started',input=str(path),input_sha256=sha(path),code_sha256=sha(Path(__file__)),source={'LJ':'Stephan 2019 SI simulation','real':'CoolProp HEOS reference EOS'},baselines=['PR','SRK','vdW','RK'],started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    shutil.copyfile(path,out/'input.json')
    manifest['environment']={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'CoolProp':CP.get_global_param_string('version')}
    dump(out/'manifest.json',manifest)
    try:
        lj,lh=run_lj(spec,out);real,rh=run_real(spec,out);summary=summarize(lj+real,out);dashboard(summary,out,spec);subprocess.run([sys.executable,str(ROOT/'postprocess.py'),str(out)],check=True);subprocess.run([sys.executable,str(ROOT/'overview.py'),str(out)],check=True);subprocess.run([sys.executable,str(ROOT/'experimental_run.py'),str(out)],check=True)
        manifest.update(status='completed',lj_source_sha256=lh,real_source_sha256=rh,counts={'LJ':len(lj),'real':len(real)},summary_rows=len(summary),ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    except Exception as e:manifest.update(status='failed',error=repr(e));raise
    finally:dump(out/'manifest.json',manifest)
    print(out)
if __name__=='__main__':main(sys.argv[1])
