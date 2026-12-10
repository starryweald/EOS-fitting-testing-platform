"""Freeze a unit-labelled external table before using the native review pipeline."""
from pathlib import Path
import csv,json,hashlib,shutil
from handoff import read_csv,digest,review


def execute(card_path,csv_path,out,release_id=None):
    from engine import dump
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    bundle=out/'external_bundle';bundle.mkdir()
    source=Path(csv_path).resolve()
    release_id=release_id or 'external-'+digest(source)[:16]
    raw=read_csv(source)
    if not raw:raise ValueError('External CSV has no observations')
    required={'fluid','id','property','unit','T','reference','doi'}
    missing=required-set(raw[0])
    if missing:raise ValueError(f'External CSV missing columns {sorted(missing)}')
    rows=[]
    for index,row in enumerate(raw,2):
        value=dict(row,release_id=release_id,partition='external',phase=row.get('phase') or 'unknown',data_kind=row.get('data_kind') or 'external_reported',p_input=row.get('p_input',''),rho_input=row.get('rho_input',''),uncertainty=row.get('uncertainty',''))
        for field in ['T','reference']:
            import math
            if not math.isfinite(float(value[field])):raise ValueError(f'CSV row {index} {field}: expected finite number')
        rows.append(value)
    def write(name,records,fields):
        with (bundle/name).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    fields=list(rows[0])
    write('observations.csv',rows,fields)
    write('partitions.csv',rows,['fluid','id','partition'])
    write('predictions.csv',[],fields+['predicted','status','failure_reason'])
    shutil.copyfile(card_path,bundle/'fitted_equation.json');shutil.copyfile(source,bundle/'original.csv')
    dump(bundle/'protocol.json',dict(schema=2,fluids=sorted({r['fluid'] for r in rows}),split='external_evaluation',data_source=str(source),release_id=release_id))
    names=['observations.csv','partitions.csv','predictions.csv','fitted_equation.json','original.csv','protocol.json']
    dump(bundle/'run_manifest.json',dict(schema=1,contract='pr-eos-frozen-run/1.1',run_id=release_id,release_id=release_id,artifacts={name:digest(bundle/name) for name in names}))
    result=review(bundle,out/'report',mode='recompute')
    from report import shell
    (out/'dashboard.html').write_text(shell('外部资料评价','<a href="report/dashboard.html">打开原生误差报告</a>'),encoding='utf-8')
    dump(out/'manifest.json',dict(status=result['status']))
    return result
