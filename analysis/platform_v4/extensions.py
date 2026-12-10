"""Additional LJ source properties, fixed-T,p propagation, descriptors and audits."""
from pathlib import Path
import json,math,collections,hashlib
import numpy as np
from openpyxl import load_workbook
from models import *

def lj_extended(spec,cfg,out):
    from engine import Writer,basepoint,dump,sha,safe
    project=Path(__file__).resolve().parents[4]
    src=project/'01_PR-LJ核心研究/03_数据/01_原始数据/初期数据包/ci9b00620_si_002.xlsx'
    wb=load_workbook(src,read_only=True,data_only=True);ms=models(spec,'LJ',cfg['hybrid_ideal'])[:-1];w=Writer(out/'LJ_extended.jsonl.gz');cache={};inventory=[];rejected=[]
    mapping={'tilde(a)':'alpha_r','tilde(a)_01':'Ar01','tilde(a)_02':'Ar02','tilde(a)_10':'Ar10','tilde(a)_20':'Ar20','tilde(a)_11':'Ar11','rho_l':'rho_l','rho_v':'rho_v','p_v':'p_sat','dh_v':'latent_heat','B':'B2','C':'B3'}
    for sheet in wb.sheetnames:
        inventory.append(dict(sheet=sheet,rows=wb[sheet].max_row,handling='evaluated in extension' if sheet in mapping else 'evaluated in homogeneous layer' if sheet in ['u','pvT','alpha','beta','gamma','mue','mue_JT','Grueneisen','w','c_p','c_v'] else 'source metadata' if sheet in ['Sources','region'] else 'not evaluated: requires separate observable definition or interfacial model'))
    for sheet,prop in mapping.items():
        for line,row in enumerate(wb[sheet].values,1):
            if line<=6 or all(x is None for x in row):continue
            try:t=float(row[4]);ref=float(row[5]);d=float(row[3] or 0)
            except (ValueError,TypeError):rejected.append(dict(sheet=sheet,line=line,reason='missing numeric T/reference'));continue
            bp=basepoint('LJ_'+('saturation' if sheet in ['rho_l','rho_v','p_v','dh_v'] else 'virial' if sheet in ['B','C'] else 'derivatives'),'LJ',f'{sheet}:{line}',t,d if d>0 else None,str(row[1]),str(row[8]),cfg)
            bp.update(source_row=line,source_sheet=sheet,flag=row[7],uncertainty=row[6])
            for m in ms:
                key=(m.id,t,'sat' if sheet in ['rho_l','rho_v','p_v','dh_v'] else 'virial' if sheet in ['B','C'] else d)
                if key not in cache:
                    try:
                        if key[-1]=='sat':values=saturation(m,t,(max(.0001,.08*(t/1.32)**8),min(1.1,.31+.6*max(1-t/1.32,.0001)**.33)))
                        elif key[-1]=='virial':
                            h=1e-5;z1=m.p(t,h)/(t*h);z2=m.p(t,2*h)/(t*2*h);values={'B2':(4*(z1-1)-(z2-1))/(2*h),'B3':((z2-1)-2*(z1-1))/(2*h*h)}
                        else:
                            o=m.properties(t,d);ar=m.ar(t,d)
                            values={'alpha_r':ar,'Ar01':o['Z']-1,'Ar02':o['dpdrho']/t-1-2*(o['Z']-1),'Ar10':o['u_res']/t,'Ar20':-o['cv_res'],'Ar11':o['Z']-o['dpdT']/d}
                        cache[key]=(values,'ok','')
                    except Exception as e:cache[key]=({},'solver_failure',str(e))
                values,st,de=cache[key];w.row(bp,m.id,prop,ref,values.get(prop),st,de)
    wb.close();w.close();dump(out/'LJ_workbook_audit.json',dict(path=str(src),sha256=sha(src),inventory=inventory,parse_rejections=rejected,rows=w.n));return w.n

def tp_analysis(spec,cfg,out):
    from engine import Writer,basepoint,reference,safe
    w=Writer(out/'TP_paths.jsonl.gz')
    for fluid in cfg['fluids']:
        ms=models(spec,fluid,cfg['hybrid_ideal']);info=fluid_info(fluid);s=CP.AbstractState('HEOS',fluid)
        for tr in cfg.get('TP_Tr',[.7,.85,.95,1.01,1.05,1.2,1.5,2.]):
            for pr in cfg.get('TP_Pr',np.geomspace(.05,5.,25)):
                t,p=tr*info['Tc'],pr*info['Pc'];ref={};phase='unknown';rst='ok';d=None
                try:s.update(CP.PT_INPUTS,p,t);d=s.rhomolar();ref,phase,rst=reference(s,t,d);ref['rho_molar']=d
                except Exception:rst='reference_failure'
                bp=basepoint('HEOS_TP',fluid,f'TP:{tr}:{pr}',t,d,phase,'CoolProp HEOS',cfg);bp['p_input']=p
                for m in ms:
                    st=rst;detail='';o={}
                    if rst=='ok':
                        try:
                            dm=m.density(t,p,branch='stable',grid=160)['rho'];o,st,detail=safe(m,t,dm);o['rho_molar']=dm
                            fixed,fs,fd=safe(m,t,d)
                            # Exact algebraic error decomposition, not a causal attribution.
                            if st==fs=='ok' and 'cp' in o and 'cp' in fixed:
                                b=dict(bp,dataset='density_propagation')
                                w.row(b,m.id,'cp_fixed_rho',ref.get('cp'),fixed['cp'],'ok')
                                w.row(b,m.id,'cp_density_shift',0.,o['cp']-fixed['cp'],'ok')
                        except Exception as e:st='solver_failure';detail=str(e)
                    for prop in ['rho_molar','cp','cv','speed_sound','u_res','h_res']:w.row(bp,m.id,prop,ref.get(prop),o.get(prop),st,detail)
        print('TP paths',fluid,flush=True)
    w.close();return w.n

def descriptors(cfg,out):
    from engine import dump
    from report import csvout,shell,table
    families={'Argon':'monatomic','Krypton':'monatomic','Xenon':'monatomic','Nitrogen':'diatomic','Methane':'compact_hydrocarbon','Ethane':'alkane','Propane':'alkane','n-Butane':'alkane','n-Nonane':'alkane','Benzene':'aromatic','Toluene':'aromatic','CarbonDioxide':'linear_triatomic','Water':'associating','Ammonia':'associating','Methanol':'alcohol','Ethanol':'alcohol','R134a':'halogenated','Acetone':'ketone','SulfurDioxide':'bent_triatomic'}
    rows=[]
    for f in cfg['fluids']:
        r=dict(fluid=f,**fluid_info(f),family=families.get(f,'unknown'),family_evidence='structural classification; not causal attribution',dipole_D=None,quadrupole_tensor=None,quadrupole_convention=None,polarizability=None,descriptor_status='quantitative molecular descriptors not yet independently curated')
        for key in ['CAS','formula','INCHI']:
            try:r[key]=CP.get_fluid_param_string(f,key)
            except Exception:r[key]=None
        r['source']='CoolProp '+CP.get_global_param_string('version');r['structure_lookup']='https://webbook.nist.gov/cgi/cbook.cgi?ID='+str(r.get('CAS',''))
        rows.append(r)
    dump(out/'fluid_descriptors.json',rows);csvout(out/'fluid_descriptors.csv',rows)
    (out/'fluids.html').write_text(shell('流体与分子特征覆盖','<a href="dashboard.html">总览</a><p>未知描述符保留为空，不能解释为无偶极矩或无四极矩。分子类别仅用于分层，不能单独证明相互作用的因果影响。</p>'+table(rows)),encoding='utf-8')
    return rows
