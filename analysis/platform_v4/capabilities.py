"""Versioned operator menu and structural EOS/data capability preflight."""
from pathlib import Path
import csv,json,hashlib,collections,html

PROPERTY_MENU={
    'p':dict(unit='Pa',needs=['pressure'],coordinates=['T','rho_input']),
    'rho_mass':dict(unit='kg/m³',needs=['pressure','density_root'],coordinates=['T','p_input']),
    'rho_molar':dict(unit='mol/m³',needs=['pressure','density_root'],coordinates=['T','p_input']),
    'cv':dict(unit='J/(mol K)',needs=['residual_closure','ideal_heat_capacity'],coordinates=['T','rho_input_or_p_input']),
    'cp':dict(unit='J/(mol K)',needs=['residual_closure','ideal_heat_capacity','pressure_derivatives'],coordinates=['T','rho_input_or_p_input']),
    'speed_sound':dict(unit='m/s',needs=['residual_closure','ideal_heat_capacity','pressure_derivatives','molar_mass'],coordinates=['T','rho_input_or_p_input']),
    'p_sat':dict(unit='Pa',needs=['residual_closure','coexistence_root'],coordinates=['T']),
    'rho_sat_l':dict(unit='kg/m³',needs=['residual_closure','coexistence_root','molar_mass'],coordinates=['T']),
    'rho_sat_l_molar':dict(unit='mol/m³',needs=['residual_closure','coexistence_root'],coordinates=['T']),
    'B2':dict(unit='m³/mol',needs=['dilute_limit'],coordinates=['T']),
    'dpdrho':dict(unit='Pa m³/mol',needs=['pressure_derivatives'],coordinates=['T','rho_input']),
    'dpdT':dict(unit='Pa/K',needs=['pressure_derivatives'],coordinates=['T','rho_input'])
}
SCHEMA='pr-eos-capabilities/1.0'
EVIDENCE_SCHEMA='pr-eos-data-evidence/1.0'
PROPERTY_MENU.update({
    'Z':dict(unit='1',needs=['pressure'],coordinates=['T','rho_input']),
    'u_res':dict(unit='J/mol',needs=['residual_closure'],coordinates=['T','rho_input']),
    'h_res':dict(unit='J/mol',needs=['residual_closure'],coordinates=['T','rho_input']),
    'cv_res':dict(unit='J/(mol K)',needs=['residual_closure'],coordinates=['T','rho_input']),
    'mu_res':dict(unit='J/mol',needs=['residual_closure'],coordinates=['T','rho_input']),
    'alpha_r':dict(unit='1',needs=['residual_closure'],coordinates=['T','rho_input']),
    'kappa_T':dict(unit='1/Pa',needs=['pressure_derivatives'],coordinates=['T','rho_input']),
    'alpha_p':dict(unit='1/K',needs=['pressure_derivatives'],coordinates=['T','rho_input']),
    'gamma':dict(unit='Pa/K',needs=['pressure_derivatives'],coordinates=['T','rho_input']),
    'muJT':dict(unit='K/Pa',needs=['residual_closure','ideal_heat_capacity','pressure_derivatives'],coordinates=['T','rho_input']),
    'Grun':dict(unit='1',needs=['residual_closure','ideal_heat_capacity','pressure_derivatives'],coordinates=['T','rho_input']),
    'latent_heat':dict(unit='J/mol',needs=['residual_closure','coexistence_root'],coordinates=['T'])
})


def assess(card,fluids,properties,hybrid=True):
    from models import User,ideal
    result=[]
    for fluid in fluids:
        reason='';model=None
        implicit=bool(card.get('internal_variables')) or card.get('kind') not in ['pvt','helmholtz']
        if implicit:reason='Internal/implicit variables require a registered solver, branch and implicit derivatives'
        else:
            try:model=User(card,fluid,hybrid,compute_structure_diagnostics=False)
            except Exception as error:reason=str(error)
        closure=card.get('kind')=='helmholtz' or bool(card.get('residual_expression')) or card.get('closure')=='integrate_ideal_limit'
        ideal_available=bool(card.get('cv0_expression')) or (card.get('kind')=='helmholtz' and bool(card.get('alpha_0')))
        if hybrid and model:
            try:ideal(fluid,model.info['Tc']);ideal_available=True
            except Exception:pass
        available={'pressure':model is not None,'density_root':model is not None,
                   'pressure_derivatives':model is not None,'residual_closure':closure,
                   'ideal_heat_capacity':ideal_available,'molar_mass':model is not None,
                   'coexistence_root':closure,'dilute_limit':bool(card.get('virial_b2_expression'))}
        for prop in properties:
            menu=PROPERTY_MENU.get(prop)
            missing=[name for name in menu['needs'] if not available.get(name)] if menu else ['registered_property_operator']
            status='unsupported_equation' if implicit else 'missing_parameters' if model is None else 'unsupported_property' if missing else 'supported'
            probe=dict(status='not_run')
            if status=='supported':
                from handoff import predict
                model.virial_b2_expression=card.get('virial_b2_expression')
                t=model.info['Tc']*(.7 if prop in ['p_sat','rho_sat_l','rho_sat_l_molar','latent_heat'] else 1.1)
                density=model.info['rhoc']*.05
                point=dict(T=t,fluid=fluid,property=prop,phase='Gas',rho_input=density,p_input=None)
                if prop in ['rho_mass','rho_molar']:
                    point.update(rho_input=None,p_input=model.p(t,density))
                try:
                    value=predict(model,point)
                    if not __import__('math').isfinite(value):raise ValueError('Nonfinite native probe result')
                    probe=dict(status='executed',operator='handoff.predict',value=float(value),T=t,rho_input=point['rho_input'],p_input=point['p_input'])
                except Exception as error:
                    probe=dict(status='failed_at_probe_state',operator='handoff.predict',reason=str(error),T=t)
                    status='operator_available_probe_failed'
            result.append(dict(fluid=fluid,model=card.get('id','unknown'),property=prop,
                               unit=menu['unit'] if menu else 'unknown',status=status,missing=missing,
                               reason=reason or ', '.join(missing),coordinates=menu['coordinates'] if menu else [],
                               native_probe=probe,
                               ideal_convention='explicit cv0_expression' if card.get('cv0_expression') else 'explicit alpha_0' if card.get('kind')=='helmholtz' and card.get('alpha_0') else 'HEOS ideal contribution' if hybrid and ideal_available else 'not_supplied',
                               domain=model.domain if model else card.get('domain'),support_scope='operator availability; individual state-domain and root checks remain necessary'))
    return dict(schema=SCHEMA,equation_id=card.get('id'),properties=PROPERTY_MENU,capabilities=result)


def release_table(manifest_path):
    manifest_path=Path(manifest_path).resolve()
    if manifest_path.is_dir():manifest_path=manifest_path/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    outputs=manifest.get('outputs_sha256',{})
    name='fit_candidates.csv'
    if name not in outputs:raise ValueError('Release has no fingerprinted fit_candidates.csv')
    data=manifest_path.parent/name
    actual=hashlib.sha256(data.read_bytes()).hexdigest()
    if actual!=outputs[name]:raise ValueError(f'Release fingerprint mismatch: {name}; actual={actual}; expected={outputs[name]}')
    with data.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    return manifest_path,rows,actual


def catalogue(manifest_path):
    candidate=Path(manifest_path).resolve()
    if candidate.is_file():
        data=json.loads(candidate.read_text(encoding='utf-8-sig'))
        schema=data.get('schema')
        if schema==EVIDENCE_SCHEMA:
            for release in data['releases'].values():
                for field in ('manifest','table'):
                    path=candidate.parent/release[field]
                    with path.open('rb') as stream:
                        actual=hashlib.file_digest(stream,'sha256').hexdigest()
                    if actual!=release[f'{field}_sha256']:
                        raise ValueError(f'Evidence catalogue fingerprint mismatch: {path}')
            return data
        if isinstance(schema,str) and schema.startswith('pr-eos-data-evidence/'):
            raise ValueError(f'Unsupported evidence catalogue schema: {schema}')
    path,rows,fingerprint=release_table(manifest_path)
    groups=collections.defaultdict(list)
    for row in rows:groups[row['fluid'],row['property']].append(row)
    entries=[]
    for (fluid,prop),records in sorted(groups.items()):
        temperatures=[float(row['T']) for row in records if row.get('T')]
        entries.append(dict(fluid=fluid,property=prop,unit=PROPERTY_MENU.get(prop,{}).get('unit','unregistered'),
                            records=len(records),sources=len({r.get('doi','unknown') for r in records}),
                            T_min=min(temperatures) if temperatures else None,T_max=max(temperatures) if temperatures else None,
                            operator_registered=prop in PROPERTY_MENU))
    return dict(schema=SCHEMA,release_id=path.parent.name,manifest='manifest.json',table='fit_candidates.csv',
                table_sha256=fingerprint,properties=PROPERTY_MENU,entries=entries)


def evidence_table(data):
    labels={'fit_ready':'可拟合候选','reference_only':'仅参考','literature_pending':'文献待提取','evidence_gap':'缺证据'}
    properties=data['properties']
    headers=('流体','性质','单位','证据状态','发布集','记录数','温度范围（K）','依据','来源')
    body=[]
    for row in data['entries']:
        prop=properties.get(row['property'],{})
        span=f"{row['T_min']:g}–{row['T_max']:g}" if 'T_min' in row else ''
        release=data['releases'].get(row.get('release'),{})
        cells=[row['fluid'],prop.get('label',row['property']),prop.get('unit',''),labels[row['status']],
               release.get('id',''),row['records'],span,row['reason']]
        rendered=''.join(f'<td>{html.escape(str(cell))}</td>' for cell in cells)
        url=row.get('url','')
        source=f'<a href="{html.escape(url,quote=True)}">查看原文</a>' if url.startswith('https://') else ''
        body.append(f'<tr>{rendered}<td>{source}</td></tr>')
    return ('<p>记录数按发布集统计。正式运行仍须核对方程算子和数据划分。</p>'
            '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{key}</th>' for key in headers)
            +'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>')


def write_report(data,out):
    from report import shell,table
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'capabilities.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=data.get('capabilities',data.get('entries',[]))
    if data['schema']==EVIDENCE_SCHEMA:
        title,body='流体物性证据目录',evidence_table(data)
    else:
        title='方程与资料能力预检'
        body='<p>支持状态同时列出方程依赖、物性算子和单位。具体状态的定义域、根存在性及稳定性由执行阶段检查。</p>'+table(rows)
    (out/'dashboard.html').write_text(shell(title,body),encoding='utf-8')
    print(json.dumps(dict(output=str(out),schema=data['schema'],rows=len(rows)),ensure_ascii=False))
