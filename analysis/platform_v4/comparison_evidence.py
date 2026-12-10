"""Matched-observation metrics with explicit grouping and bootstrap sampling unit."""
import collections,gzip,json
from pathlib import Path
import numpy as np
from report import SIGNED,csvout,shell,table


def build(out,scope,user):
    out=Path(out)
    points=collections.defaultdict(dict)
    with gzip.open(out/'review.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            points[row['dataset'],row['fluid'],row['property'],row['point_id']][row['model']]=row
    groups=collections.defaultdict(list)
    for (dataset,fluid,prop,key),models in points.items():
        for model,row in models.items():
            if model==user:continue
            candidate=models.get(user)
            groups[dataset,prop,model].append((candidate,row))
    result=[];contributions=[];sensitivity=[];gaps=[]
    families=scope.get('family_by_fluid',{})
    training_sources={row['source'] for models in points.values() for row in models.values() if row['partition'] in ['train','calibration']}
    for (dataset,prop,baseline),pairs in groups.items():
        common=[(a,b) for a,b in pairs if a and a['status']==b['status']=='ok']
        variants={'exclude_training_sources':[(a,b) for a,b in common if a['source'] not in training_sources]}
        metadata=scope.get('descriptor_metadata',{})
        variants['measured_descriptors_only']=[(a,b) for a,b in common if metadata.get(a['fluid']) and all(isinstance(d,dict) and d.get('evidence_type')=='measured' for d in metadata[a['fluid']].values())]
        for label,subset in variants.items():
            sensitivity.append(dict(partition=dataset,property=prop,baseline=baseline,view=label,original_common=len(common),remaining_common=len(subset),user_MAE=float(np.mean([abs(a['error']) for a,b in subset])) if subset else None,baseline_MAE=float(np.mean([abs(b['error']) for a,b in subset])) if subset else None,source_identity='exact reported source IDs; source-family independence unknown',descriptor_rule='all descriptor evidence_type fields explicitly measured; missing metadata remains unknown'))
        for fluid in scope['target_fluids']:
            selected=[(a,b) for a,b in pairs if b['fluid']==fluid]
            descriptor=metadata.get(fluid,{})
            gaps.append(dict(partition=dataset,property=prop,baseline=baseline,fluid=fluid,family=families.get(fluid,'unknown'),planned=len(selected),common=sum(a is not None and a['status']==b['status']=='ok' for a,b in selected),data_status='available' if selected else 'data_gap',descriptor_status='metadata_present' if descriptor else 'unknown',T_min=min((a['T'] for a,b in selected if a),default=None),T_max=max((a['T'] for a,b in selected if a),default=None)))
        refs=[abs(a['reference']) for a,b in common]
        floor=max(float(np.median(refs))*1e-8,1e-30) if refs else 1e-30
        for weighting in ['observation','source','fluid','family']:
            blocks=collections.defaultdict(list)
            for a,b in common:
                key={'source':a['source'],'fluid':a['fluid'],'family':families.get(a['fluid'],'unknown')}.get(weighting,a['point_id'])
                blocks[key].append((a,b))
            metrics=[]
            for key,block in blocks.items():
                av=np.array([a['error'] for a,b in block]);bv=np.array([b['error'] for a,b in block]);ref=np.array([abs(a['reference']) for a,b in block])
                mask=ref>floor
                metrics.append([av.mean(),abs(av).mean(),(av**2).mean(),bv.mean(),abs(bv).mean(),(bv**2).mean(),float(np.mean(100*abs(av[mask])/ref[mask])) if prop not in SIGNED and mask.any() else np.nan,float(np.mean(100*abs(bv[mask])/ref[mask])) if prop not in SIGNED and mask.any() else np.nan])
            m=np.array(metrics)
            aggregate=np.mean(m,axis=0) if len(m) else [None]*8
            ci=[None,None]
            if len(m)>1:
                rng=np.random.default_rng(20261208);delta=m[:,4]-m[:,1]
                samples=[float(np.mean(rng.choice(delta,size=len(delta),replace=True))) for _ in range(200)]
                ci=list(map(float,np.quantile(samples,[.025,.975])))
            result.append(dict(partition=dataset,property=prop,baseline=baseline,weighting=weighting,planned=len(pairs),user_success=sum(a is not None and a['status']=='ok' for a,b in pairs),baseline_success=sum(b['status']=='ok' for a,b in pairs),common=len(common),groups=len(blocks),group_sizes=json.dumps({str(k):len(v) for k,v in blocks.items()}),user_Bias=aggregate[0],user_MAE=aggregate[1],user_RMSE=float(np.sqrt(aggregate[2])) if len(m) else None,baseline_Bias=aggregate[3],baseline_MAE=aggregate[4],baseline_RMSE=float(np.sqrt(aggregate[5])) if len(m) else None,user_AARD_percent=float(aggregate[6]) if len(m) and np.isfinite(aggregate[6]) else None,baseline_AARD_percent=float(aggregate[7]) if len(m) and np.isfinite(aggregate[7]) else None,relative_floor=floor,relative_denominator=sum(abs(a['reference'])>floor for a,b in common) if prop not in SIGNED else 0,MAE_improvement_CI_low=ci[0],MAE_improvement_CI_high=ci[1],interval_definition='200 bootstrap resamples of equal-weight groups; conditional on frozen records',comparable_status='common_success' if common else 'no_common_points'))
        bysource=collections.defaultdict(list)
        for a,b in common:bysource[a['source']].append((a,b))
        total_reduction=sum(abs(b['error'])-abs(a['error']) for a,b in common)
        for source,block in bysource.items():
            reduction=sum(abs(b['error'])-abs(a['error']) for a,b in block)
            remaining=len(common)-len(block)
            contributions.append(dict(partition=dataset,property=prop,baseline=baseline,source=source,common=len(block),sum_absolute_error_reduction=reduction,without_source_common=remaining,without_source_MAE_reduction=(total_reduction-reduction)/remaining if remaining else None))
    family_groups=collections.defaultdict(list)
    for row in gaps:family_groups[row['partition'],row['property'],row['baseline'],str(row['family'])].append(row)
    family_coverage=[]
    for key,rows in family_groups.items():
        family_coverage.append(dict(zip(['partition','property','baseline','family'],key),target_fluids=len({r['fluid'] for r in rows}),fluids_with_data=sum(r['planned']>0 for r in rows),fluids_with_descriptor_metadata=sum(r['descriptor_status']=='metadata_present' for r in rows),fluids_with_common_success=sum(r['common']>0 for r in rows),planned=sum(r['planned'] for r in rows),common=sum(r['common'] for r in rows),grouping_rule='declared primary family or unknown; unique fluid within each row'))
    csvout(out/'family_coverage.csv',family_coverage)
    csvout(out/'matched_weighted_metrics.csv',result)
    csvout(out/'source_contributions.csv',contributions)
    csvout(out/'evidence_sensitivity.csv',sensitivity)
    csvout(out/'target_family_gaps.csv',gaps)
    fluid_selection=[]
    for fluid in sorted(set(scope['target_fluids'])|set(scope.get('selected_fluids',[]))):
        rows=[r for models in points.values() for r in models.values() if r['fluid']==fluid]
        observed=len({(r['dataset'],r['point_id']) for r in rows})
        fluid_selection.append(dict(fluid=fluid,registered_target=fluid in scope['target_fluids'],selected_observations=observed,output_records=len(rows),successful_records=sum(r['status']=='ok' for r in rows),verification_contribution='none' if not observed else 'see per-property common-success counts',selection_gap_reason='registered_but_no_selected_observations; upstream selection reason not supplied' if not observed else 'selected'))
    csvout(out/'fluid_selection_coverage.csv',fluid_selection)
    body='<a href="dashboard.html">总览</a><p>所有误差在双方共同成功的观测上计算。权重按观测、来源、流体或族等权，组大小随表提供。区间以该行分组单位重采样，条件为当前冻结观测。unknown 族合并为未知组。AARD 仅使用超过逐性质分母阈值的参考值，变号性质使用带单位误差。</p>'+table(result)+'<h2>逐来源贡献及排除该来源</h2>'+table(contributions)
    body+='<h2>登记目标与实际入选</h2><p>登记不构成验证。无入选观测的流体贡献为零；缺少上游筛选日志时，不能推断未入选的原因。</p>'+table(fluid_selection)+'<h2>来源与描述符筛选</h2>'+table(sensitivity)+'<h2>目标族覆盖</h2>'+table(family_coverage)+'<h2>目标流体族和状态范围缺口</h2>'+table(gaps)
    (out/'matched_comparisons.html').write_text(shell('共同点误差、覆盖与分组区间',body),encoding='utf-8')
