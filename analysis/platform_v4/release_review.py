"""Pinned release adapter preserving the fitting release's SI property convention."""
from pathlib import Path
import csv,json,hashlib
from capabilities import release_table,PROPERTY_MENU,assess,write_report


def execute(card_path,release,out,fluids=None,properties=None,hybrid=True):
    from engine import dump
    from external_review import execute as external
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    manifest,records,fingerprint=release_table(release)
    card=json.loads(Path(card_path).read_text(encoding='utf-8-sig'))
    card['hybrid_ideal']=hybrid
    selected=[r for r in records if (not fluids or r['fluid'] in fluids) and (not properties or r['property'] in properties)]
    if not selected:raise ValueError('No published observations match the selected fluids/properties')
    unsupported=[r for r in selected if r['property'] not in PROPERTY_MENU]
    supported=[r for r in selected if r['property'] in PROPERTY_MENU]
    dump(out/'release_selection.json',dict(schema='pr-eos-release-selection/1.0',release_id=manifest.parent.name,
         manifest_relative_to_output=__import__('os').path.relpath(manifest,out),table_sha256=fingerprint,
         selected=len(selected),registered=len(supported),unregistered=len(unsupported),
         unit_convention='fit_candidates SI molar property convention, pr-eos-capabilities/1.0'))
    if not supported:raise ValueError('Selected publication properties have no registered observation operators')
    card_file=out/'equation.json';dump(card_file,card)
    converted=[]
    for row in supported:
        converted.append(dict(row,id=row.get('observation_id') or row.get('id'),unit=PROPERTY_MENU[row['property']]['unit'],
                              data_kind=row.get('data_kind') or 'published_experimental_candidate'))
    if any(not row['id'] for row in converted):raise ValueError('Published observation lacks observation_id/id')
    table=out/'selected_observations.csv'
    fields=list(dict.fromkeys(k for row in converted for k in row))
    with table.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(converted)
    preflight=assess(card,sorted({r['fluid'] for r in converted}),sorted({r['property'] for r in converted}),hybrid)
    write_report(preflight,out/'preflight')
    result=external(card_file,table,out/'evaluation',manifest.parent.name)
    from report import shell
    (out/'dashboard.html').write_text(shell('发布资料原生评价','<a href="preflight/dashboard.html">方程与性质预检</a> · <a href="evaluation/report/dashboard.html">误差分析</a> · <a href="release_selection.json">发布版本与筛选清单</a>'),encoding='utf-8')
    dump(out/'manifest.json',dict(status=result['status']))
    return result
