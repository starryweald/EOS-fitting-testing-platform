"""Native frozen-run review. Version 1 uses relative, fingerprinted artifacts."""
from pathlib import Path
import csv,json,hashlib,math,collections,shutil,time,sys,functools
import numpy as np
from scipy.optimize import brentq
from concurrent.futures import ProcessPoolExecutor
from models import User,Analytic,fluid_info,saturation,expression

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if len(reader.fieldnames or [])!=len(set(reader.fieldnames or [])):raise ValueError(f'Duplicate CSV column names in {path.name}')
        return list(reader)

def observation_key(row):
    return tuple(row[field] for field in ('release_id','fluid','id'))


def upstream_attempt(row):
    if row is None:
        return None
    text = row.get('attempted_prediction') or row.get('predicted')
    value = float(text) if text else None
    return value if value is not None and math.isfinite(value) else None


def comparable_status(status):
    if 'nonpositive or nonfinite' in status or status=='physical_nonpositive':
        return 'physical_nonpositive'
    if status in {'missing_parameters','missing_descriptor','parameter_unestimable'}:
        return 'missing_parameters'
    if status in {'missing_residual_closure','missing_dilute_limit','unsupported_property'}:
        return 'unsupported_property'
    if status in {'outside_domain','at_or_above_Tc'} or 'outside configured' in status:
        return 'outside_domain'
    if status in {'batch_solver_failure','solver_failure'} or ':' in status:
        return 'solver_failure'
    return status


def cache_density_brackets(model):
    """Reuse native density-grid pressure values for isothermal review points."""
    @functools.lru_cache(maxsize=128)
    def isotherm(t, lo, hi, grid):
        densities=np.geomspace(lo,hi,grid)
        critical=getattr(model,'info',{})
        if critical and abs(t/critical['Tc']-1)<.03:
            # Resolve closely spaced roots near critical density without changing the branch rule.
            center=critical['rhoc']
            near=np.linspace(.55*center,1.45*center,257)
            densities=np.unique(np.r_[densities,near[(lo<near)&(near<hi)]])
        pressures=[]
        for rho in densities:
            try:
                pressures.append(model.p(t,rho))
            except (ValueError,OverflowError,ZeroDivisionError):
                pressures.append(np.nan)
        return densities,np.asarray(pressures)

    def roots(t,p,bounds=None,grid=400):
        lo,hi=bounds or model.domain['rho']
        if not 0<lo<hi:
            raise ValueError('Positive density bounds required')
        densities,pressures=isotherm(t,lo,hi,grid)
        gaps=pressures-p
        left,right=gaps[:-1],gaps[1:]
        brackets=np.flatnonzero(np.isfinite(left)&np.isfinite(right)&((left==0)|((left<0)&(right>0))|((left>0)&(right<0))))
        found=[]
        for i in brackets:
            try:
                rho=float(densities[i]) if left[i]==0 else brentq(
                    lambda d:model.p(t,d)-p,densities[i],densities[i+1],xtol=1e-12,rtol=1e-12)
                if abs(model.p(t,rho)-p)>1e-7*max(abs(p),model.R*t*rho,1e-15):
                    continue
                if all(abs(rho-r['rho'])>=1e-7*max(rho,1e-20) for r in found):
                    slope=model.derivatives(t,rho)[0]
                    found.append(dict(rho=rho,dpdrho=slope,mechanically_stable=slope>0))
            except (ValueError,OverflowError,ZeroDivisionError):
                continue
        return found

    model.roots=roots


@functools.lru_cache(maxsize=2048)
def review_saturation(model,t,fluid):
    # Seed the candidate EOS independently of the reference EOS's coexistence curve.
    rhoc=fluid_info(fluid)['rhoc']
    guess=(.1*rhoc,2*rhoc)
    return saturation(model,t,guess)

def load(run):
    run=Path(run).resolve()
    if run.is_file():run=run.parent
    manifest=json.loads((run/'run_manifest.json').read_text(encoding='utf-8-sig'))
    if manifest.get('schema')!=1:
        raise ValueError(f'run_manifest.schema: actual={manifest.get("schema")}, expected=1')
    if manifest.get('contract','pr-eos-frozen-run/1.0') not in ['pr-eos-frozen-run/1.0','pr-eos-frozen-run/1.1','pr-eos-frozen-run/1.2']:
        raise ValueError(f'Unsupported contract {manifest.get("contract")}')
    if manifest.get('observation_key',['release_id','fluid','id'])!=['release_id','fluid','id']:
        raise ValueError('observation_key must be release_id,fluid,id')
    required=['observations.csv','partitions.csv','predictions.csv','fitted_equation.json','protocol.json']
    if manifest.get('contract')=='pr-eos-frozen-run/1.2':
        required.append('observation_dictionary.json')
    for name in required:
        if name not in manifest.get('artifacts',{}):raise ValueError(f'artifacts missing {name}')
    for name,expected in manifest['artifacts'].items():
        path=(run/name).resolve()
        if not path.is_relative_to(run):raise ValueError(f'Unsafe artifact path {name}')
        actual=digest(path)
        if actual!=expected:raise ValueError(f'{name}: actual SHA256={actual}, expected={expected}')
    dictionary=None
    if manifest.get('contract')=='pr-eos-frozen-run/1.2':
        if 'observation_dictionary.json' not in manifest['artifacts']:raise ValueError('Contract 1.2 requires fingerprinted observation_dictionary.json')
        dictionary=json.loads((run/'observation_dictionary.json').read_text(encoding='utf-8-sig'))
        if dictionary.get('release_id')!=manifest.get('release_id'):raise ValueError('Dictionary release_id differs from run manifest')
        units=dictionary.get('si_units',{})
        for field,expected in [('T','K'),('p_input','Pa'),('rho_input','mol/m³')]:
            if units.get(field)!=expected:raise ValueError(f'Dictionary {field} unit actual={units.get(field)} expected={expected}')
        for field in ['unknown','uncertainty','native_uncertainty','coordinate_uncertainty','quality_flag']:
            if not dictionary.get('conventions',{}).get(field):raise ValueError(f'Dictionary missing convention {field}')
    observations=read_csv(run/'observations.csv');keys=set();splits={}
    for row in read_csv(run/'partitions.csv'):
        key=(row['fluid'],row['id'])
        if key in splits:raise ValueError(f'duplicate partition {key}')
        splits[key]=row['partition']
    expected_units={'rho_mass':{'kg/m³','kg/m3'},'rho_molar':{'mol/m³','mol/m3'},'p':{'Pa'},'p_sat':{'Pa'},'cv':{'J/(mol K)','J/(mol·K)'},'cp':{'J/(mol K)','J/(mol·K)'},'speed_sound':{'m/s'}}
    expected_units.update(B2={'m³/mol'},rho_sat_l={'kg/m³','kg/m3'},rho_sat_l_molar={'mol/m³','mol/m3'})
    for row in observations:
        key=observation_key(row)
        if key in keys:raise ValueError(f'duplicate observation key {key}')
        keys.add(key)
        if dictionary and dictionary['si_units'].get(row['property'])!=row['unit']:raise ValueError(f'Dictionary unit mismatch {key}: actual={row["unit"]} expected={dictionary["si_units"].get(row["property"])}')
        if row['partition'] not in ['train','calibration','validation','test','diagnostic','external']:raise ValueError(f'partition {key}: {row["partition"]}')
        if splits.get((row['fluid'],row['id']), 'diagnostic')!=row['partition']:raise ValueError(f'partition mismatch {key}: {row["partition"]}')
        if row['property'] in expected_units and row['unit'] not in expected_units[row['property']]:raise ValueError(f'unit {key}: actual={row["unit"]}, expected={expected_units[row["property"]]}')
    expected_splits={(r['fluid'],r['id']) for r in observations if r['partition']!='diagnostic'}
    if set(splits)-{(r['fluid'],r['id']) for r in observations}:raise ValueError('partitions.csv contains keys absent from observations')
    if expected_splits-set(splits):raise ValueError('partitions.csv missing frozen observation keys')
    return run,manifest,observations,json.loads((run/'fitted_equation.json').read_text(encoding='utf-8-sig'))

def predict(model,row):
    t=float(row['T']);prop=row['property'];mass=fluid_info(row['fluid'])['M']
    if not model.domain['T'][0]<=t<=model.domain['T'][1]:raise ValueError('outside_domain: temperature outside declared equation domain')
    if row.get('rho_input') is not None and row.get('rho_input')!='' and not model.inside(t,float(row['rho_input'])):
        raise ValueError('outside_domain: explicit density outside declared equation domain')
    if prop=='B2':
        if isinstance(model,Analytic):
            return float(model.terms(t,0)[3]/model.model.rhor)
        if not getattr(model,'virial_b2_expression',None):
            raise KeyError('B2 dilute-limit expression')
        return float(expression(model.virial_b2_expression,{'T':t},model.parameters))
    if prop in ('p_sat','rho_sat_l','rho_sat_l_molar','latent_heat'):
        values=review_saturation(model,t,row['fluid'])
        model.last_solver_evidence=values
        if prop=='latent_heat':return values['latent_heat']
        return values['p_sat'] if prop=='p_sat' else values['rho_l']*(mass if prop=='rho_sat_l' else 1)
    rho=float(row['rho_input']) if row.get('rho_input') else None
    if rho is None:
        phase=row['phase'].lower();branch='liquid' if 'liquid' in phase else 'gas' if 'gas' in phase else 'stable'
        solved=model.density(t,float(row['p_input']),branch=branch,grid=160)
        rho=solved['rho']
        model.last_solver_evidence=solved
    if prop=='rho_mass':return rho*mass
    if prop=='rho_molar':return rho
    if prop=='p':return model.p(t,rho)
    if prop=='alpha_r':return model.ar(t,rho)
    return model.properties(t,rho)[prop]

def load_review_models(fluid,cards,names,analytic_cards):
    models,errors={},{}
    for name in names:
        try:
            model=Analytic('PR',fluid) if name not in cards or name in analytic_cards else User(cards[name],fluid,hybrid=cards[name].get('hybrid_ideal',True),compute_structure_diagnostics=False)
            if isinstance(model,Analytic):
                # The fitting contract specifies these rounded PR constants.
                model.model.Oa=.457235529
                model.model.Ob=.077796074
                model.domain['rho'][1]=(1-1e-10)/(model.model.Ob*model.R*model.info['Tc']/model.info['Pc'])
                model.domain['T']=[1e-9,1e9]
            model.virial_b2_expression=cards.get(name,{}).get('virial_b2_expression')
            cache_density_brackets(model)
            models[name]=model
        except (ValueError,KeyError,ArithmeticError) as error:
            errors[name]=str(error)
    return models,errors


def outcome(row, name, models, errors):
    if name in errors:
        return None,'unsupported_equation' if 'unsupported_equation' in errors[name] else 'missing_parameters',errors[name]
    try:
        models[name].last_solver_evidence={}
        value=predict(models[name],row)
        if not math.isfinite(value):raise ValueError('nonfinite prediction')
        if row['property'] not in ['B2','dpdrho','dpdT','u_res','h_res','cv_res','mu_res','alpha_r','muJT','alpha_p','gamma','Grun'] and value<=0:
            return value,'physical_nonpositive',json.dumps(dict(raw_prediction=value,unit=row['unit'],evaluation='finite_value_computed',physical_eligibility='nonpositive_for_positive_property_evaluation',T=row['T'],rho_input=row.get('rho_input'),p_input=row.get('p_input'),interpretation='Finite EOS value; rejected from positive-property accuracy statistics. Metastable tensile states require their own protocol.'),ensure_ascii=False)
        return value,'ok',json.dumps(getattr(models[name],'last_solver_evidence',{}),ensure_ascii=False)
    except KeyError as error:
        return None,'unsupported_property',str(error)
    except (ValueError,RuntimeError,ArithmeticError) as error:
        detail=str(error)
        return None,'outside_domain' if 'outside_domain' in detail else 'solver_failure',detail


def recompute_fluid(task):
    fluid,rows,cards,names,analytic_cards=task
    models,errors=load_review_models(fluid,cards,names,analytic_cards)
    return fluid,[(*observation_key(row),name,*outcome(row,name,models,errors)) for row in rows for name in names]


def review(run,out,mode='existing',stages=None,require_all=False,comparison_runs=None,workers=1,stage_config=None):
    from engine import Writer,basepoint,DEFAULT,dump
    from report import build,table,shell,csvout
    start=time.perf_counter();run,manifest,observations,card=load(run)
    if not 1<=workers<=8:
        raise ValueError('review-workers must be between 1 and 8')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    upstream=out/'upstream';shutil.copytree(run,upstream,ignore=shutil.ignore_patterns('assets','pages','__pycache__'))
    # Verify the preserved bundle again so a concurrent upstream rewrite cannot
    # silently change the observations between validation and report generation.
    _,snapshot_manifest,snapshot_observations,snapshot_card=load(upstream)
    if snapshot_manifest!=manifest or snapshot_observations!=observations or snapshot_card!=card:
        raise ValueError('Upstream bundle changed during snapshot; retry from a frozen run directory')
    dump(out/'input.json',card)
    from capabilities import assess,write_report
    write_report(assess(card,sorted({r['fluid'] for r in observations}),sorted({r['property'] for r in observations}),card.get('hybrid_ideal',True)),out/'capability_preflight')
    code=out/'code';code.mkdir()
    for name in ['handoff.py','review_evidence.py','comparison_evidence.py','capabilities.py','release_review.py','external_review.py','selected_analysis.py','transfer_review.py','cross_fluid.py','models.py','engine.py','report.py']:
        shutil.copyfile(Path(__file__).parent/name,code/name)
    for parent,name in [('platform_v2','core.py'),('platform_v3','run.py')]:
        shutil.copyfile(Path(__file__).resolve().parents[1]/parent/name,code/(parent+'_'+name))
    dump(out/'environment.json',dict(python=sys.version,numpy=np.__version__,code_hashes={p.name:digest(p) for p in code.iterdir()}))
    plan=[];cards={card['id']:card};extra_exports={};comparisons=[]
    include_implicit_pr=True
    analytic_pr_cards=set()
    upstream_protocol=json.loads((run/'protocol.json').read_text(encoding='utf-8-sig'))
    if upstream_protocol.get('model')=='standard_PR':
        analytic_pr_cards.add(card['id'])
        include_implicit_pr=False
    for number,directory in enumerate(comparison_runs or []):
        other,other_manifest,other_obs,other_card=load(directory)
        if {observation_key(r):r for r in other_obs}!={observation_key(r):r for r in observations}:raise ValueError('comparison run frozen observations differ')
        model_id=other_card['id']+'__comparison_'+str(number+1)
        shutil.copytree(other,out/('comparison_'+str(number+1)),ignore=shutil.ignore_patterns('assets','pages','__pycache__'))
        comparisons.append(dict(model=model_id,run_id=other_manifest['run_id'],manifest_sha256=digest(other/'run_manifest.json')))
        cards[model_id]=other_card
        other_protocol=json.loads((other/'protocol.json').read_text(encoding='utf-8-sig'))
        if other_protocol.get('model')=='standard_PR':
            analytic_pr_cards.add(model_id)
            include_implicit_pr=False
        other_index={observation_key(o):o for o in other_obs}
        for row in read_csv(other/'predictions.csv'):
            if row['partition']=='standard_PR_test':continue
            key=(*observation_key(row),model_id)
            if key in extra_exports:raise ValueError(f'duplicate comparison prediction {key}')
            obs=other_index.get(observation_key(row))
            if obs is None:raise ValueError(f'unknown comparison prediction key {key}')
            for field in ['T','p_input','rho_input','property','reference','unit','phase','doi']:
                if row.get(field)!=obs.get(field):raise ValueError(f'comparison prediction mismatch {key} {field}')
            extra_exports[key]=row
    review_models=list(cards)+(['PR'] if include_implicit_pr else [])

    if 'LJ' in (stages or []):
        try:User(card,'LJ');plan.append(dict(stage='LJ',status='available_not_executed',detail='Use independent analysis for LJ archive'))
        except Exception as error:plan.append(dict(stage='LJ',status='missing_parameters',detail=str(error)))
    plan.append(dict(stage='experimental',status='ready',observations=len(observations)))
    from selected_analysis import STAGES
    if set(stages or [])-set(STAGES):raise ValueError('Unknown requested stage')
    dump(out/'execution_plan.json',plan)
    if require_all and any(r['status']!='ready' for r in plan):raise ValueError(f'Blocked execution plan: {plan}')
    exported={};observation_index={observation_key(row):row for row in observations}
    for row in read_csv(run/'predictions.csv'):
        if observation_key(row) not in observation_index:raise ValueError(f'unknown prediction key {observation_key(row)}')
        obs=observation_index[observation_key(row)]
        if row['partition'] not in [obs['partition'],'standard_PR_test']:raise ValueError(f'prediction partition mismatch {observation_key(row)}')
        for field in ['T','p_input','rho_input','property','reference','unit','phase','doi']:
            if row.get(field)!=obs.get(field):raise ValueError(f'prediction mismatch {observation_key(row)} {field}: actual={row.get(field)} expected={obs.get(field)}')
        name='PR' if row['partition']=='standard_PR_test' else card['id'];key=(*observation_key(row),name)
        if key in exported:raise ValueError(f'duplicate model prediction {key}')
        exported[key]=row
    exported.update(extra_exports)
    differences=[];counts=collections.Counter();writer=Writer(out/'review.jsonl.gz')
    prepared_models={}
    parallel={}
    if mode=='recompute' and workers>1:
        grouped=collections.defaultdict(list)
        for obs in observations:
            grouped[obs['fluid']].append(obs)
        tasks=((fluid,rows,cards,review_models,analytic_pr_cards) for fluid,rows in grouped.items())
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for fluid,computed in pool.map(recompute_fluid,tasks):
                parallel.update({tuple(row[:4]):tuple(row[4:]) for row in computed})
                print(f'Recomputed {fluid} · {len(computed)} model records',file=sys.stderr,flush=True)
    for obs in observations:
        fluid=obs['fluid']
        if mode=='recompute' and workers==1 and fluid not in prepared_models:
            prepared_models[fluid]=load_review_models(fluid,cards,review_models,analytic_pr_cards)
            print(f'Loaded model for {fluid} · {len(prepared_models)} fluids',file=sys.stderr,flush=True)
        for name in review_models:
            key=(*observation_key(obs),name);old=exported.get(key);status='ok';value=None;detail=''
            previous_raw = upstream_attempt(old)
            if mode=='existing':
                if old is None:status='prediction_absent'
                else:
                    if old['reference']!=obs['reference'] or old['unit']!=obs['unit']:raise ValueError(f'prediction observation mismatch {key}')
                    value=float(old['predicted']) if old['predicted'] else None
                    status=comparable_status(old['status'])
                    if status != 'ok':
                        value = previous_raw
                    detail=json.dumps(dict(upstream_status=old['status'],upstream_reason=old.get('failure_reason','')),ensure_ascii=False)
            elif workers>1:
                value,status,detail=parallel.pop(key)
            else:
                value,status,detail=outcome(obs,name,*prepared_models[fluid])
            if old is not None and mode=='recompute':
                previous=float(old['predicted']) if old['predicted'] else None
                matched=(comparable_status(status)==comparable_status(old['status'])) and (status!='ok' or (previous is not None and math.isclose(value,previous,rel_tol=1e-8,abs_tol=1e-7)))
                delta=value-previous if value is not None and previous is not None else None
                uncertainty=float(obs['uncertainty']) if obs.get('uncertainty') else None
                differences.append(dict(release_id=key[0],fluid=key[1],id=key[2],model=name,property=obs['property'],phase=obs['phase'],T=obs['T'],p_input=obs.get('p_input'),rho_input=obs.get('rho_input'),unit=obs['unit'],upstream=previous,recomputed=value,status=status,upstream_status=old['status'],matched=matched,numerical_match=math.isclose(value,previous,rel_tol=1e-8,abs_tol=1e-7) if status==old['status']=='ok' else None,difference=delta,difference_over_reported_uncertainty=abs(delta)/uncertainty if delta is not None and uncertainty and uncertainty>0 else None,uncertainty_semantics=obs.get('uncertainty_kind','reported_unspecified'),upstream_reason=old.get('failure_reason',''),recomputed_reason=detail,conclusion_impact='requires_claim_specific_review'))
            density=float(obs['rho_input']) if obs.get('rho_input') else None
            if old is not None and mode=='recompute':
                from review_evidence import classify_discrepancy
                differences[-1]['upstream_raw_prediction']=previous_raw
                differences[-1]['upstream_solver_status']=old.get('solver_status')
                differences[-1]['upstream_physical_eligibility']=old.get('physical_eligibility')
                differences[-1]['upstream_eligibility_criterion']=old.get('eligibility_criterion')
                differences[-1]['raw_value_exported_upstream']=previous_raw is not None
                differences[-1]['finite_value_recomputed']=value is not None and math.isfinite(value)
                differences[-1]['raw_numerical_match']=math.isclose(value,previous_raw,rel_tol=1e-8,abs_tol=1e-7) if differences[-1]['finite_value_recomputed'] and previous_raw is not None else None
                differences[-1]['physical_eligibility']='nonpositive_for_positive_property_evaluation' if status=='physical_nonpositive' else 'eligible_for_selected_accuracy_operator' if status=='ok' else 'not_established'
                differences[-1]['discrepancy_class']=classify_discrepancy(differences[-1])
            base=basepoint('frozen_'+obs['partition'],obs['fluid'],json.dumps(observation_key(obs)),float(obs['T']),density,obs['phase'],obs['doi'],DEFAULT)
            base.update(release_id=obs['release_id'],partition=obs['partition'],native_unit=obs['unit'],data_kind=obs.get('data_kind','unknown'),p_input=float(obs['p_input']) if obs.get('p_input') else None,uncertainty=float(obs['uncertainty']) if obs.get('uncertainty') else None)
            for field in ['uncertainty_kind','coverage_factor','quality_flag','experiment_id','source_family','uncertainty_source']:
                base[field]=obs.get(field) or 'unknown'
            base['evaluation_status']='finite_value_computed' if value is not None and math.isfinite(value) else 'no_finite_value'
            base['physical_eligibility']='eligible_for_selected_accuracy_operator' if status=='ok' else 'nonpositive_for_positive_property_evaluation' if status=='physical_nonpositive' else 'not_established'
            base['upstream_raw_prediction']=previous_raw
            base['upstream_raw_value_status']='present' if base['upstream_raw_prediction'] is not None else 'not_exported'
            for field in ('solver_status','physical_eligibility','eligibility_criterion'):
                base['upstream_'+field] = old.get(field) or None if old is not None else None
            base['observation_provenance']={field:value for field,value in obs.items() if field not in ['T','reference','p_input','rho_input','uncertainty']}
            if manifest.get('contract')=='pr-eos-frozen-run/1.2':
                core={'release_id','fluid','id','property','unit','T','p_input','rho_input','phase','reference','uncertainty','doi','layer','data_kind','partition'}
                base['observation_provenance']={k:v for k,v in obs.items() if k not in core and v}
            writer.row(base,name,obs['property'],float(obs['reference']),value,status,detail);counts[status]+=1
    writer.close();csvout(out/'prediction_differences.csv',differences)
    auxiliary=[stage for stage in stages or [] if stage not in ['experimental','LJ']]
    if auxiliary:
        from selected_analysis import execute
        config=dict(DEFAULT)
        config.update(stage_config or {})
        config['fluids']=sorted({row['fluid'] for row in observations})
        auxiliary_out=out/'reference_diagnostics'
        try:
            execute(card,config,auxiliary_out,auxiliary,require_all)
            stage_manifest=json.loads((auxiliary_out/'manifest.json').read_text(encoding='utf-8'))
            plan.extend(stage_manifest['stages'])
        except Exception as error:
            plan.append(dict(stage='reference_diagnostics',status='failed',error=str(error)))
    dump(out/'execution_plan.json',plan)
    build(out)
    from cross_fluid import build as cross_fluid
    cross_fluid(out)
    protocol=json.loads((run/'protocol.json').read_text(encoding='utf-8-sig'))
    from transfer_review import build as transfer_review
    transfer_review(out,protocol,card['id'])
    from review_evidence import research_scope,reconciliation,diagnostic_tables
    scope=research_scope(manifest,protocol,observations,card)
    from comparison_evidence import build as comparison_evidence
    comparison_evidence(out,scope,card['id'])
    dump(out/'research_scope.json',scope)
    diagnostic_groups=diagnostic_tables(out,differences)
    link=run/'report.html'
    info=dict(schema=1,upstream_run_id=manifest['run_id'],upstream_manifest_sha256=digest(run/'run_manifest.json'),mode=mode,observations=len(observations),partitions=dict(collections.Counter(r['partition'] for r in observations)),planned=len(review_models)*len(observations),statuses=dict(counts),comparison_count=len(differences),mismatches=sum(not r['matched'] for r in differences),relative_tolerance=1e-8,absolute_tolerance=1e-7,seconds=time.perf_counter()-start,transfer_evidence='尚未检验：需按冻结分组和参数作用域审查',execution_plan=plan)
    info['status']='partial' if sum(counts.values())!=counts.get('ok',0) or any(r['status'] not in ['ready','completed'] for r in plan) else 'completed'
    info['models']={name:spec for name,spec in cards.items()}
    info['verification']=dict(materials='complete',read='complete',recomputed='complete' if mode=='recompute' else 'not_requested',
                              numerical_agreement=('matched' if not info['mismatches'] else 'differences_retained')
                              if mode=='recompute' and differences else 'not_established',
                              scientific_scope=(manifest.get('research_design') or {}).get('purpose','legacy_or_undeclared'))
    info['comparison_runs']=comparisons
    exported_count=sum(1 for obs in observations for name in review_models if (*observation_key(obs),name) in exported)
    checks=reconciliation(mode,info['planned'],exported_count,differences)
    info['checks']=checks
    info['transfer_evidence']=scope
    if checks['mismatches']:info['status']='mismatch'
    dump(out/'review.json',info)
    dash=out/'dashboard.html';text=dash.read_text(encoding='utf-8');text=text.replace('<nav>','<nav><a href="prediction_differences.csv">Pointwise differences and raw values</a> · <a href="transfer.html">Contributions by fluid</a> · <a href="research_scope.json">Research scope</a> · <a href="upstream/report.html">Upstream run</a> · <a href="review.json">Review receipt</a> · <a href="execution_plan.json">Execution plan</a> · ',1)
    text=text.replace('<h1>','<p>Prediction mode '+mode+' · Upstream '+manifest['run_id']+'</p>'+table([checks])+table(diagnostic_groups)+'<h1>',1)
    text=text.replace('<h1>',table([{key:scope[key] for key in ['holdout_unit','training_fluids','calibration_fluids','wholly_heldout_fluids','synthetic_fixture','independent_physical_evidence','scientific_representativeness']}])+'<h1>',1)
    text=text.replace('示例方程为未拟合 vdW，不能代表用户新方程。','方程与参数来自该运行的冻结方程卡。')
    text=text.replace('<nav>','<nav><a href="matched_comparisons.html">Matched comparisons</a> · ',1)
    text=text.replace('<nav>','<nav><a href="capability_preflight/dashboard.html">EOS and property capabilities</a> · ',1)
    if (out/'reference_diagnostics/dashboard.html').exists():text=text.replace('<nav>','<nav><a href="reference_diagnostics/dashboard.html">Reference grids and diagnostic stages</a> · ',1)
    # This report entry only links artifacts present in the selected task.
    import re
    text=re.sub(r'<a href="([^"/]+)">[^<]*</a>\s*·?\s*',lambda m:m.group(0) if (out/m[1]).exists() else '',text)
    dash.write_text(text,encoding='utf-8')
    dump(out/'manifest.json',dict(status=info['status'],upstream=info))
    dump(out/'completion_manifest.json',dict(status=info['status'],verification=checks['recomputation'],integrity=checks['integrity'],checks=checks))
    print(json.dumps({key:info[key] for key in ['upstream_run_id','mode','observations','planned','status','checks']},ensure_ascii=False),flush=True)
    return info
