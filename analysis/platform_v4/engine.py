"""One-command, provenance-preserving LJ, HEOS, experiments and diagnostics."""
from pathlib import Path
import sys,json,gzip,csv,hashlib,datetime,uuid,time,platform,traceback,collections,math,shutil,argparse
import numpy as np
from models import *
from experimental_parse import parse
ROOT=Path(__file__).resolve().parent
V2=ROOT.parent/'platform_v2'
PROPS=['p','Z','u_res','h_res','cv_res','cv','cp','kappa_T','alpha_p','speed_sound','muJT','Grun','gamma']
FLUIDS=['Argon','Krypton','Xenon','Nitrogen','Methane','Propane','n-Butane','Benzene','CarbonDioxide','R134a','Acetone','SulfurDioxide','Water','Ammonia','Methanol','Ethanol','n-Nonane','Toluene','Ethane']
DEFAULT={'fluids':FLUIDS,'hybrid_ideal':True,'Tr':list(np.round(np.arange(.6,2.0001,.05),4)),'rhor':list(np.round(np.r_[np.geomspace(.02,.6,20),np.linspace(.65,2.9,46)],5)),'critical_Tr':list(np.round(np.arange(.96,1.1201,.01),4)),'critical_rhor':list(np.round(np.arange(.6,1.6001,.05),4)),'sat_Tr':list(np.round(np.arange(.56,.9901,.01),4)),'critical_tag_Tr_distance':.05,'critical_tag_rhor_distance':.4,'dense_tag_rhor':2.,'low_density_tag_rhor':.1,'near_sat_relative_density':.05,'properties':PROPS,'fit':False,'weighting':'none; source and fluid strata separate','LJ_units':'standard epsilon,sigma,mass; w is speed, not squared speed','schema_version':4}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(x):
    if isinstance(x,(float,np.floating)):return float(x) if math.isfinite(x) else None
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x

def reference(s,t,d):
    s.update(CP.DmolarT_INPUTS,d,t)
    if 0<=s.Q()<=1:return {},'two_phase','reference_two_phase'
    phase={CP.iphase_liquid:'liquid',CP.iphase_gas:'gas',CP.iphase_supercritical:'supercritical',CP.iphase_supercritical_gas:'supercritical_gas',CP.iphase_supercritical_liquid:'supercritical_liquid',CP.iphase_critical_point:'critical'}.get(s.phase(),'unknown');o=dict(p=s.p(),dpdrho=s.first_partial_deriv(CP.iP,CP.iDmolar,CP.iT),dpdT=s.first_partial_deriv(CP.iP,CP.iT,CP.iDmolar),cv=s.cvmolar(),u=s.umolar(),u_res=s.gas_constant()*t*s.tau()*s.dalphar_dTau(),cv_res=-s.gas_constant()*s.tau()**2*s.d2alphar_dTau2())
    return enrich(o,t,d,s.gas_constant(),s.molar_mass()),phase,'ok'

def safe(model,t,d):
    if not model.inside(t,d):return {},'outside_domain',''
    try:
        o=model.properties(t,d)
        if o['dpdrho']<=0:return o,'mechanically_unstable','dp/drho <= 0'
        if o.get('cv',1)<=0:return o,'thermally_unstable','cv <= 0'
        return o,'ok',''
    except Exception as e:return {},'model_failure',type(e).__name__+': '+str(e)

def tags(t,d,info,phase,cfg):
    tr=t/info['Tc'];rr=d/info['rhoc'] if d is not None else None
    a=[]
    if abs(tr-1)<=cfg['critical_tag_Tr_distance'] and rr is not None and abs(rr-1)<=cfg['critical_tag_rhor_distance']:a.append('near_critical')
    if rr is not None and rr>=cfg['dense_tag_rhor']:a.append('high_density_proxy_not_freezing_line')
    if rr is not None and rr<=cfg['low_density_tag_rhor']:a.append('dilute')
    if tr>1:a.append('supercritical_temperature')
    if phase=='saturation':a.append('coexistence')
    return a

class Writer:
    def __init__(self,path):self.f=gzip.open(path,'wt',encoding='utf-8');self.n=0
    def row(self,base,model,prop,ref,pred,status,detail=''):
        if status=='ok' and (pred is None or not math.isfinite(float(pred))):status='unsupported_property';pred=None
        x=dict(base,model=model,property=prop,reference=ref,prediction=pred if status=='ok' else None,attempted_prediction=pred,status=status,detail=detail,error=pred-ref if status=='ok' and ref is not None else None)
        self.f.write(json.dumps(clean(x),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n');self.n+=1
    def close(self):self.f.close()

def basepoint(dataset,fluid,pid,t,d,phase,source,cfg):
    info=fluid_info(fluid)
    return dict(dataset=dataset,fluid=fluid,point_id=pid,T=t,rho=d,phase=phase,source=source,tags=tags(t,d,info,phase,cfg),Tr=t/info['Tc'],rhor=d/info['rhoc'] if d is not None else None)

def real_run(spec,cfg,out,fluid):
    ms=models(spec,fluid,cfg['hybrid_ideal']);info=fluid_info(fluid);s=CP.AbstractState('HEOS',fluid);w=Writer(out/(fluid+'.jsonl.gz'));timing=collections.Counter();satcache={};diagnostics=[]
    for dataset,tt,dd in [('HEOS_grid',cfg['Tr'],cfg['rhor']),('HEOS_critical',cfg['critical_Tr'],cfg['critical_rhor'])]:
        for tr in tt:
            for rr in dd:
                t,d=tr*info['Tc'],rr*info['rhoc'];st='ok';ref={};phase='unknown'
                try:ref,phase,st=reference(s,t,d)
                except Exception as e:st='reference_failure'
                bp=basepoint(dataset,fluid,f'{dataset}:{tr}:{rr}',t,d,phase,'CoolProp HEOS '+CP.get_global_param_string('version'),cfg)
                bp['p_input']=ref.get('p')
                for m in ms:
                    start=time.perf_counter();o,sta,detail=safe(m,t,d) if st=='ok' else ({},st,'');timing[m.id]+=time.perf_counter()-start
                    for prop in cfg['properties']:w.row(bp,m.id,prop,ref.get(prop),o.get(prop),sta if prop in ref or st!='ok' else 'reference_property_unavailable',detail)
    for tr in cfg['sat_Tr']:
        t=tr*info['Tc'];bp=basepoint('HEOS_saturation',fluid,f'sat:{tr}',t,None,'saturation','CoolProp HEOS',cfg)
        try:
            s.update(CP.QT_INPUTS,0,t);dl=s.rhomolar();p=s.p();hl=s.hmolar();s.update(CP.QT_INPUTS,1,t);dv=s.rhomolar();ref=dict(p_sat=p,rho_l=dl,rho_v=dv,latent_heat=s.hmolar()-hl);st='ok'
        except Exception as e:ref={};st='reference_failure'
        for m in ms:
            start=time.perf_counter();co={};status=st;detail=''
            if st=='ok':
                try:co=saturation(m,t,(dv,dl))
                except Exception as e:status='saturation_failure';detail=type(e).__name__+': '+str(e)
            timing[m.id]+=time.perf_counter()-start
            for prop in ['p_sat','rho_l','rho_v','latent_heat']:w.row(bp,m.id,prop,ref.get(prop),co.get(prop),status,detail)
    for m in ms:
        result=dict(fluid=fluid,model=m.id,parameters=m.parameters,structure=m.structure,domain=m.domain,seconds=timing[m.id],ideal_contribution='real-fluid ideal gas from HEOS; user supplied ideal term retained' if cfg['hybrid_ideal'] else 'user ideal term only')
        try:
            result['critical']=critical(m)
            c=result['critical'];result['critical_relative_errors']={k:(c[k]-info[k])/info[k] for k in ['Tc','Pc','rhoc']}
            # Local diagnostic at each model critical point; not pooled into fair common-grid comparison.
            local=[]
            for tr in [.98,.995,1.005,1.02]:
                for rr in [.8,1.,1.2]:
                    t,d=tr*c['Tc'],rr*c['rhoc'];o,st,de=safe(m,t,d)
                    try:ref,phase,rst=reference(s,t,d)
                    except Exception:ref={};rst='reference_failure'
                    local.append(dict(T=t,rho=d,status=st,reference_status=rst,p=o.get('p'),p_reference=ref.get('p'),cp=o.get('cp'),cp_reference=ref.get('cp')))
            result['model_critical_neighborhood']=local
        except Exception as e:result['critical_failure']=str(e)
        virial=[]
        for tr in [.65,.8,1.,1.2,1.5,2.,3.]:
            t=tr*info['Tc'];h=info['rhoc']*1e-5
            try:
                z1=m.p(t,h)/(m.R*t*h);z2=m.p(t,2*h)/(m.R*t*2*h)
                b2=(4*(z1-1)-(z2-1))/(2*h);b3=((z2-1)-2*(z1-1))/(2*h*h)
                s.update(CP.DmolarT_INPUTS,h,t)
                virial.append(dict(T=t,B2=b2,B2_reference=s.Bvirial(),B3=b3,B3_reference=s.Cvirial(),method='two-density finite difference; numerical diagnostic'))
            except Exception as e:virial.append(dict(T=t,failure=str(e)))
        result['virial']=virial;diagnostics.append(result)
    w.close();dump(out/(fluid+'_diagnostics.json'),clean(diagnostics));return w.n

def lj_run(spec,cfg,out):
    src=V2/'paper/lj_full/rows.json';raw=read(src);ms=models(spec,'LJ',cfg['hybrid_ideal']);ms=ms[:-1];cache={};w=Writer(out/'LJ.jsonl.gz')
    for r in raw:
        prop='speed_sound' if r['sheet']=='w' else r['property'];t,d=r['T'],r['rho']
        bp=basepoint('LJ_simulation','LJ',f"{r['sheet']}:{r['line']}",t,d,r['region'],str(r['source']),cfg)
        bp.update(source_row=r['line'],source_sheet=r['sheet'],flag=r['flag'],uncertainty=r.get('uncertainty'),source_sha256=sha(src) if False else None)
        for m in ms:
            key=m.id,t,d
            if key not in cache:cache[key]=safe(m,t,d)
            o,st,de=cache[key];w.row(bp,m.id,prop,r['reference'],o.get(prop),st,de)
    w.close();return dict(rows=w.n,reference_rows=len(raw),source_sha256=sha(src),unit_correction='All predictions in standard LJ units. Source w column is speed, not w squared. v2/v3 normalized residual-energy/response comparisons are superseded.')

def experimental_run(spec,cfg,out):
    points,sources,reject=parse();points=[p for p in points if p['fluid'] in cfg['fluids']];w=Writer(out/'experimental.jsonl.gz');sets={};cache={}
    if cfg.get('experimental_properties'):points=[p for p in points if p['property'] in cfg['experimental_properties']]
    if cfg.get('experimental_phases'):points=[p for p in points if p['phase'] in cfg['experimental_phases']]
    dump(out/'experimental_sources.json',sources);dump(out/'experimental_exclusions.json',reject);dump(out/'experimental_points.json',points)
    for n,p in enumerate(points):
        fluid,t=p['fluid'],p['T'];pr=p['property'];mm=p['molar_mass'];pressure=p['p_input']
        if fluid not in sets:sets[fluid]=models(spec,fluid,cfg['hybrid_ideal'])
        ms=sets[fluid];bp=basepoint('experimental',fluid,p['id'],t,None,p['phase'],p['doi'],cfg);bp.update(p_input=pressure,uncertainty=p['uncertainty'],doi=p['doi'],source_sha256=p['source_sha256'],source_row=p['row'],duplicate_like=p.get('duplicate_like',False))
        for m in ms:
            val=None;st='ok';detail=''
            try:
                if pr in ['p_sat','rho_sat_l','rho_sat_l_molar']:
                    key=(fluid,m.id,t,'sat')
                    if key not in cache:
                        try:
                            dv=CP.PropsSI('Dmolar','T',t,'Q',1,fluid);dl=CP.PropsSI('Dmolar','T',t,'Q',0,fluid);cache[key]=saturation(m,t,(dv,dl))
                        except Exception as e:cache[key]=e
                    co=cache[key]
                    if isinstance(co,Exception):raise co
                    val=co['p_sat'] if pr=='p_sat' else co['rho_l']*(mm if pr=='rho_sat_l' else 1)
                else:
                    key=(fluid,m.id,t,pressure,p['phase'])
                    if key not in cache:
                        try:cache[key]=m.density(t,pressure,branch='liquid' if p['phase']=='Liquid' else 'gas' if p['phase']=='Gas' else 'stable',grid=100)['rho']
                        except Exception as e:cache[key]=e
                    d=cache[key]
                    if isinstance(d,Exception):raise d
                    if pr in ['rho_mass','rho_molar']:val=d*(mm if pr=='rho_mass' else 1)
                    else:o,st,detail=safe(m,t,d);val=o.get(pr)
            except Exception as e:st='solver_failure';detail=type(e).__name__+': '+str(e)
            w.row(bp,m.id,pr,p['reference'],val,st,detail)
            if pr in ['rho_mass','rho_molar']:
                d=p['reference']/(mm if pr=='rho_mass' else 1);o,st,de=safe(m,t,d);q=dict(bp,rho=d,uncertainty=None,dataset='experimental_pressure_consistency',point_id=p['id']+':pressure_consistency')
                w.row(q,m.id,'p',pressure,o.get('p'),st,de)
        # HEOS is a prediction only on the experimental layer.
        try:
            if pr=='p_sat':v=CP.PropsSI('P','T',t,'Q',0,fluid)
            elif pr in ['rho_sat_l','rho_sat_l_molar']:v=CP.PropsSI('Dmass' if pr=='rho_sat_l' else 'Dmolar','T',t,'Q',0,fluid)
            else:v=CP.PropsSI({'rho_mass':'Dmass','rho_molar':'Dmolar','cv':'Cvmolar','speed_sound':'speed_of_sound'}[pr],'T',t,'P',pressure,fluid)
            w.row(bp,'HEOS',pr,p['reference'],v,'ok')
        except Exception as e:w.row(bp,'HEOS',pr,p['reference'],None,'solver_failure',str(e))
        if (n+1)%200==0:print('experimental',n+1,'/',len(points),flush=True)
    w.close();return dict(reported_values=len(points),sources=len(sources),rows=w.n)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('input',nargs='?')
    a.add_argument('--fit-run')
    a.add_argument('--prediction-mode',choices=['existing','recompute'],default='existing')
    a.add_argument('--output')
    a.add_argument('--stages',nargs='+')
    a.add_argument('--require-all',action='store_true')
    a.add_argument('--config')
    a.add_argument('--smoke',action='store_true')
    a.add_argument('--no-report',action='store_true')
    a.add_argument('--comparison-run',action='append',default=[])
    a.add_argument('--observations',help='External or published unit-labelled CSV table')
    a.add_argument('--release-id',help='Identity of the external publication/release')
    a.add_argument('--refresh-review',help='Refresh evidence tables from an existing native review without recomputing predictions')
    a.add_argument('--preflight',action='store_true',help='Report EOS/operator support and missing dependencies')
    a.add_argument('--catalogue',help='Fingerprint-verified publication directory or manifest')
    a.add_argument('--release',help='Execute selected published observations from a fingerprinted release')
    a.add_argument('--fluids',nargs='+')
    a.add_argument('--properties',nargs='+')
    a.add_argument('--no-hybrid-ideal',action='store_true')
    args=a.parse_args()
    if args.catalogue or args.preflight:
        from capabilities import catalogue,assess,write_report
        if args.catalogue:data=catalogue(args.catalogue)
        else:
            if not args.input:a.error('--preflight requires an equation card')
            cfg=read(args.config) if args.config else {}
            data=assess(read(args.input),args.fluids or cfg.get('fluids',['Argon']),args.properties or cfg.get('properties',['p','rho_mass','cv','cp','speed_sound','p_sat','B2']),not args.no_hybrid_ideal)
        output=Path(args.output) if args.output else ROOT/'runs'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
        write_report(data,output)
        return
    if args.release:
        if not args.input:a.error('--release requires an equation card')
        from release_review import execute
        output=Path(args.output) if args.output else ROOT/'runs'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
        execute(args.input,args.release,output,args.fluids,args.properties,not args.no_hybrid_ideal)
        return
    if args.refresh_review:
        output=Path(args.refresh_review)
        scope=read(output/'research_scope.json')
        card=read(output/'input.json')
        if (output/'upstream/run_manifest.json').exists():
            from handoff import load
            from review_evidence import research_scope
            upstream,manifest,observations,upstream_card=load(output/'upstream')
            scope=research_scope(manifest,read(upstream/'protocol.json'),observations,upstream_card)
            dump(output/'research_scope.json',scope)
        from comparison_evidence import build as build_comparison
        build_comparison(output,scope,card['id'])
        dump(output/'evidence_refresh.json',dict(source='existing native review.jsonl.gz',source_sha256=sha(output/'review.jsonl.gz'),code_sha256=sha(ROOT/'comparison_evidence.py')))
        print('Evidence tables refreshed',output,flush=True)
        return
    if args.observations:
        if not args.input:a.error('External observations require an equation card')
        from external_review import execute
        output=Path(args.output) if args.output else ROOT/'runs'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
        execute(args.input,args.observations,output,args.release_id)
        return
    if args.fit_run:
        from handoff import review
        output=Path(args.output) if args.output else ROOT/'runs'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
        import os
        if output.exists():raise ValueError(f'Output already exists: {output}')
        print('OUTPUT',output.resolve(),flush=True)
        try:
            review(Path(args.fit_run),output,args.prediction_mode,args.stages,args.require_all,args.comparison_run,
                   int(os.environ.get('PR_EOS_REVIEW_WORKERS','1')),read(args.config) if args.config else None)
        except Exception as error:
            output.mkdir(parents=True,exist_ok=True)
            dump(output/'failure.json',dict(status='failed',error_type=type(error).__name__,detail=str(error),upstream=str(Path(args.fit_run).resolve())))
            from report import shell
            import html
            (output/'dashboard.html').write_text(shell('Review failed','<p>'+html.escape(str(error))+'</p><a href="failure.json">Error record</a>'),encoding='utf-8')
            dump(output/'manifest.json',dict(status='failed'))
            dump(output/'completion_manifest.json',dict(status='failed',verification='not_completed'))
            raise
        return
    if not args.input or not args.stages:
        a.error("Choose --fit-run, --release, --observations, --preflight, --catalogue or an equation with explicit --stages.")
    if "LJ" in args.stages:
        a.error("The published edition omits the LJ reference archive.")
    from selected_analysis import execute
    spec = read(args.input)
    cfg = dict(DEFAULT)
    if args.config:
        cfg.update(read(args.config))
    if args.smoke:
        cfg.update(fluids=["Argon"], Tr=[.8, 2.], rhor=[.1, .8, 2.],
                   critical_Tr=[.99, 1.01], critical_rhor=[.8, 1.2], sat_Tr=[.7, .85, .95])
    output = Path(args.output) if args.output else ROOT / "runs" / uuid.uuid4().hex
    execute(spec, cfg, output, args.stages, args.require_all)


if __name__ == "__main__":
    main()
