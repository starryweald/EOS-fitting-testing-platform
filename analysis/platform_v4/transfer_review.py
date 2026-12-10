"""Matched-point improvement contributions with explicit denominators."""
import gzip,json,collections
from pathlib import Path
from report import shell,table,csvout

def build(out,protocol,user):
    out=Path(out);points=collections.defaultdict(dict)
    with gzip.open(out/'review.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            points[(row['dataset'],row['fluid'],row['property'],row['point_id'])][row['model']]=row
    groups=collections.defaultdict(list)
    for (dataset,fluid,prop,pid),models in points.items():
        if user not in models:continue
        for name,row in models.items():
            if name==user:continue
            candidate=models[user]
            if candidate['status']==row['status']=='ok':
                groups[dataset,prop,name,fluid].append(abs(row['error'])-abs(candidate['error']))
    rows=[]
    for (dataset,prop,baseline,fluid),values in groups.items():
        rows.append(dict(partition=dataset,property=prop,baseline=baseline,fluid=fluid,common=len(values),sum_absolute_error_reduction=sum(values),mean_absolute_error_reduction=sum(values)/len(values)))
    summaries=[];aggregated=collections.defaultdict(list)
    for row in rows:aggregated[row['partition'],row['property'],row['baseline']].append(row)
    for (partition,prop,baseline),items in aggregated.items():
        largest=max(items,key=lambda row:row['sum_absolute_error_reduction'])
        rest=[row for row in items if row is not largest];n=sum(row['common'] for row in items);nr=sum(row['common'] for row in rest)
        summaries.append(dict(partition=partition,property=prop,baseline=baseline,weighting='observation_equal_on_common_success',common=n,improved_fluids=sum(r['mean_absolute_error_reduction']>0 for r in items),degraded_fluids=sum(r['mean_absolute_error_reduction']<0 for r in items),mean_absolute_error_reduction=sum(r['sum_absolute_error_reduction'] for r in items)/n,largest_contributor=largest['fluid'],without_largest_common=nr,without_largest_mean_reduction=sum(r['sum_absolute_error_reduction'] for r in rest)/nr if nr else None))
    csvout(out/'fluid_contributions.csv',rows);csvout(out/'without_largest.csv',summaries)
    families=protocol.get('fluid_families',{})
    held=set(protocol.get('holdout_families',[]))
    groups=[dict(流体族=family,成员='、'.join(fluids),角色='整族留出' if family in held else '开发或覆盖目标')
            for family,fluids in families.items()]
    body='<a href="dashboard.html">总览</a><p>正值表示共同成功点上的绝对误差减少。逐性质按观测等权计算，单位沿用该性质。来源或温度留出支持相应状态范围的复评。跨流体迁移证据需结合参数作用域和整流体留出设计审查。</p><h2>去掉贡献最大流体</h2>'+table(summaries)+'<h2>逐流体贡献</h2>'+table(rows)+'<h2>上游流体族</h2>'+table(groups)
    (out/'transfer.html').write_text(shell('改善与退化的流体贡献',body),encoding='utf-8')
