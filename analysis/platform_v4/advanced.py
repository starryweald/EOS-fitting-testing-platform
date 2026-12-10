"""Auditable supplements: residual cp, inversion loci, signed error closure and descriptor joins."""
from pathlib import Path
import sys,json,gzip,collections,math,time,hashlib
import numpy as np
from models import *
from report import csvout,shell,table

def build(out):
    from engine import Writer,dump,safe
    out=Path(out);start=time.time();w=Writer(out/'residual_cp.jsonl.gz');inversions=[];gas_cache={}
    for path in sorted(out.glob('*.jsonl.gz')):
        if path.name in ['residual_cp.jsonl.gz','error_decomposition.jsonl.gz']:continue
        groups=collections.defaultdict(dict);jt=collections.defaultdict(list)
        with gzip.open(path,'rt',encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)
                if r['property'] in ['cp','cv','cv_res']:groups[(r['dataset'],r['fluid'],r['point_id'],r['model'])][r['property']]=r
                if r['dataset']=='HEOS_grid' and r['property']=='muJT' and r['status']=='ok':jt[(r['fluid'],r['model'],r['T'])].append(r)
        for key,d in groups.items():
            if set(d)!=set(['cp','cv','cv_res']):continue
            a,b,c=[d[k] for k in ['cp','cv','cv_res']];gas=1 if a['fluid']=='LJ' else R
            if a['fluid']=='LJ':continue
            if a['fluid'] not in gas_cache:gas_cache[a['fluid']]=CP.PropsSI('gas_constant',a['fluid'])
            refgas=gas_cache[a['fluid']];ref=a['reference']-b['reference']+c['reference']-refgas if all(r['reference'] is not None for r in [a,b,c]) else None
            good=all(r['status']=='ok' for r in [a,b,c]);pred=a['prediction']-b['prediction']+c['prediction']-gas if good else None
            base={k:v for k,v in a.items() if k not in ['model','property','reference','prediction','attempted_prediction','error','status','detail']}
            base['derivation']='cp_res=cp-cv+cv_res-R; reference uses its own gas constant'
            w.row(base,a['model'],'cp_res',ref,pred,'ok' if good else 'component_unavailable')
        print('residual cp',path.name,w.n,flush=True)
        # Zero crossings are linearly bracketed diagnostics, not globally complete inversion curves.
        for (fluid,model,t),rr in jt.items():
            rr.sort(key=lambda r:r['rho'])
            for a,b in zip(rr[:-1],rr[1:]):
                if a['prediction']*b['prediction']<0:
                    q=-a['prediction']/(b['prediction']-a['prediction']);inversions.append(dict(fluid=fluid,model=model,T=t,rho_estimate=a['rho']+q*(b['rho']-a['rho']),rho_bracket_low=a['rho'],rho_bracket_high=b['rho'],method='linear zero bracket on accepted grid; requires refinement',reference_kind='model diagnostic'))
    w.close();csvout(out/'inversion_brackets.csv',inversions)
    # At identical physical T,p: PR-real minus reference = omega term + EOS term + LJ-mapping term.
    tp=out/'TP_paths.jsonl.gz';groups=collections.defaultdict(dict)
    with gzip.open(tp,'rt',encoding='utf-8') as f:
        for line in f:
            r=json.loads(line)
            if r['dataset']=='HEOS_TP' and r['model'] in ['PR','LJ-TcPc']:groups[(r['fluid'],r['point_id'],r['property'])][r['model']]=r
    cache={};variants={};decomp=[]
    for (fluid,pid,prop),d in groups.items():
        if set(d)!=set(['PR','LJ-TcPc']):continue
        a,b=d['PR'],d['LJ-TcPc'];record=dict(fluid=fluid,point_id=pid,property=prop,T=a['T'],p=a['p_input'],status='unavailable')
        if a['status']==b['status']=='ok':
            key=(fluid,a['T'],a['p_input'])
            try:
                if fluid not in variants:
                    m=Analytic('PR',fluid);i=m.info;m.model=Cubic('PR',Tc=i['Tc'],Pc=i['Pc'],omega=-.042286,R=R);variants[fluid]=m
                if key not in cache:
                    m=variants[fluid];rho=m.density(a['T'],a['p_input'],grid=160)['rho'];values,st,de=safe(m,a['T'],rho)
                    if st!='ok':raise ValueError(st)
                    values['rho_molar']=rho;cache[key]=values
                mid=cache[key][prop];omega=a['prediction']-mid;eos=mid-b['prediction'];mapping=b['prediction']-a['reference'];total=a['error']
                record.update(status='ok',omega_term=omega,EOS_term=eos,LJ_mapping_term=mapping,total_error=total,closure_residual=omega+eos+mapping-total)
            except Exception as e:record['detail']=str(e)
        decomp.append(record)
    csvout(out/'error_decomposition.csv',decomp);dump(out/'error_decomposition.json',decomp)
    dump(out/'advanced_manifest.json',dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=time.time()-start,residual_cp_rows=w.n,inversion_brackets=len(inversions),decomposition_rows=len(decomp),max_closure_residual=max((abs(r['closure_residual']) for r in decomp if r['status']=='ok'),default=None),omega_variant=-.042286,meaning='algebraic signed decomposition at identical T,p; not a unique causal attribution or fitted model'))
    (out/'advanced.html').write_text(shell('误差归因与反转线诊断','<a href="dashboard.html">总览</a><p>带符号恒等分解：PR真实参数−参考 = ω换算项 + 方程项 + LJ映射项。三项在同一 T,p 计算；不把绝对误差均值相加，也不将分解当作唯一因果解释。ω固定为已有候选 LJ 值 -0.042286，无重拟合。</p><a href="error_decomposition.csv">逐点分解 CSV</a> · <a href="inversion_brackets.csv">JT反转密度括区 CSV</a>'+table(inversions)),encoding='utf-8')
    print('ADVANCED COMPLETE',w.n,len(decomp),flush=True)
if __name__=='__main__':build(Path(sys.argv[1]))
