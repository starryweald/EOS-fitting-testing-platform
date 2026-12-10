"""Strict extraction of direct pure-fluid measurement points from pinned NIST ThermoML JSON."""
from pathlib import Path
import json,hashlib,math,collections
import CoolProp.CoolProp as CP
ROOT=Path(__file__).resolve().parent
SOURCES=ROOT/'experimental_sources'
MAP={'carbon dioxide':'CarbonDioxide','nitrogen':'Nitrogen','methane':'Methane','water':'Water','1,1,1,2-tetrafluoroethane':'R134a','propane':'Propane','n-nonane':'n-Nonane','nonane':'n-Nonane','methanol':'Methanol','ethanol':'Ethanol','benzene':'Benzene'}
MAP.update({'argon':'Argon','ethane':'Ethane','toluene':'Toluene','methylbenzene':'Toluene'})

def propname(node):
    if isinstance(node,dict):
        if isinstance(node.get('ePropName'),str):return node['ePropName']
        for v in node.values():
            x=propname(v)
            if x:return x
    return None
def vname(node):
    if isinstance(node,dict):
        for k,v in node.items():
            if k.startswith('e') and isinstance(v,str) and k!='eVarPhase':return v
            x=vname(v)
            if x:return x
    return None
def physical(name,has_pressure,phase):
    if name=='Mass density, kg/m3':return 'rho_mass' if has_pressure else 'rho_sat_l' if phase=='Liquid' else None
    if name=='Amount density, mol/m3':return 'rho_molar' if has_pressure else 'rho_sat_l_molar' if phase=='Liquid' else None
    if name=='Speed of sound, m/s':return 'speed_sound' if has_pressure else None
    if name=='Molar heat capacity at constant volume, J/K/mol':return 'cv' if has_pressure else None
    if name=='Vapor or sublimation pressure, kPa':return 'p_sat' if phase=='Liquid' else None
    return None
def parse():
    points=[];sources=[];reject=collections.Counter();seen=set()
    for path in sorted(SOURCES.glob('*.json')):
        if path.name=='download_manifest.json':continue
        data=json.loads(path.read_text(encoding='utf-8'));doi=data['Citation'].get('sDOI')
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        sources.append(dict(doi=doi,path=str(path),sha256=sha,title=data['Citation'].get('sTitle'),year=data['Citation'].get('yrPubYr')))
        compounds={c.get('RegNum',{}).get('nOrgNum',i+1):next((MAP[n.lower()] for n in c.get('sCommonName',[]) if n.lower() in MAP),None) for i,c in enumerate(data.get('Compound',[]))}
        for ds in data.get('PureOrMixtureData',[]):
            comps=[x['RegNum']['nOrgNum'] for x in ds.get('Component',[])]
            if len(comps)!=1:reject['mixture_dataset']+=len(ds.get('NumValues',[]));continue
            fluid=compounds.get(comps[0]);
            if not fluid:reject['unsupported_compound']+=len(ds.get('NumValues',[]));continue
            vars={v['nVarNumber']:vname(v.get('VariableID',{})) for v in ds.get('Variable',[])}
            constraints={vname(c.get('ConstraintID',{})):c.get('nConstraintValue') for c in ds.get('Constraint',[]) if c.get('nConstraintValue') is not None}
            pdefs={p['nPropNumber']:p for p in ds.get('Property',[])}
            phase=pdefs[next(iter(pdefs))].get('PropPhaseID',{}).get('ePropPhase','unknown') if pdefs else 'unknown'
            for line,row in enumerate(ds.get('NumValues',[]),1):
                values={vars.get(v['nVarNumber']):v['nVarValue'] for v in row.get('VariableValue',[]) if v.get('nVarNumber') in vars}
                t=values.get('Temperature, K',constraints.get('Temperature, K'));p=values.get('Pressure, kPa',constraints.get('Pressure, kPa'))
                if t is None:reject['no_temperature']+=1;continue
                for pv in row.get('PropertyValue',[]):
                    pd=pdefs.get(pv.get('nPropNumber'))
                    if not pd:reject['unknown_property']+=1;continue
                    if pd.get('ePresentation')!='Direct value, X':reject['not_direct']+=1;continue
                    name=propname(pd.get('Property-MethodID'))
                    phase=pd.get('PropPhaseID',{}).get('ePropPhase','unknown')
                    kind=physical(name,p is not None,phase)
                    if not kind:reject['unsupported_property_or_phase']+=1;continue
                    value=pv.get('nPropValue')
                    if not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:reject['invalid_value']+=1;continue
                    unc=pv.get('CombinedUncertainty',{}).get('nCombExpandUncertValue')
                    method=pd.get('Property-MethodID',{}).get('PropertyGroup',{})
                    method=next((v.get('sMethodName') or v.get('eMethodName') for v in method.values() if isinstance(v,dict) and (v.get('sMethodName') or v.get('eMethodName'))),None)
                    if method and method.lower().startswith('derived'):
                        reject['derived_property']+=1;continue
                    key=(doi,fluid,kind,float(t),float(p) if p is not None else None,float(value))
                    duplicate=key in seen
                    if duplicate:reject['duplicate_like_records_retained']+=1
                    seen.add(key)
                    molar_mass=CP.PropsSI('molar_mass',fluid)
                    native=float(value)
                    if kind=='rho_mass':value=native # kg/m3
                    elif kind=='rho_molar':value=native # mol/m3
                    elif kind=='rho_sat_l':value=native
                    elif kind=='rho_sat_l_molar':value=native
                    elif kind=='p_sat':value=native*1000
                    points.append(dict(duplicate_like=duplicate,id=f'{doi}:POMD{ds["nPureOrMixtureDataNumber"]}:row{line}:prop{pv["nPropNumber"]}',doi=doi,source_sha256=sha,source_file=path.name,dataset=ds['nPureOrMixtureDataNumber'],row=line,compound_number=comps[0],fluid=fluid,phase=phase,method=method,property=kind,original_property=name,original_value=native,original_uncertainty=unc,uncertainty=float(unc*1000 if kind=='p_sat' else unc) if unc is not None else None,reference=float(value),T=float(t),p_input=float(p*1000) if p is not None else None,molar_mass=molar_mass))
    return points,sources,dict(reject)
if __name__=='__main__':
    a,b,c=parse();print('POINTS',len(a),'FLUIDS',dict(collections.Counter(x['fluid'] for x in a)),'PROPS',dict(collections.Counter(x['property'] for x in a)),'REJECT',c)
