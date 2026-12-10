"""Separate HEOS extrapolation without deleting states or changing numerical predictions."""
from pathlib import Path
import json,gzip,collections,hashlib,sys,shutil

def apply(out):
    out=Path(out);refs={r['fluid']:r for r in json.loads((out/'reference_models.json').read_text(encoding='utf-8'))};archive=out/'pre_reference_domain';archive.mkdir(exist_ok=True);records=[]
    for p in sorted(out.glob('*.jsonl.gz')):
        if p.name in ['LJ.jsonl.gz','LJ_extended.jsonl.gz','experimental.jsonl.gz']:continue
        if (archive/p.name).exists():continue
        tmp=p.with_name(p.name+'.domain_tmp');n=0;changed=0;why=collections.Counter()
        with gzip.open(p,'rt',encoding='utf-8') as src,gzip.open(tmp,'wt',encoding='utf-8') as dst:
            for line in src:
                r=json.loads(line);n+=1;ds=r['dataset'];lim=refs.get(r['fluid']);reason=[]
                if lim and (ds.startswith('HEOS_') or ds=='density_propagation') and not ds.startswith('HEOS_extrapolation_'):
                    if lim['Tmin'] is not None and r['T']<lim['Tmin']:reason.append('T_below_reference_Tmin')
                    if lim['Tmax'] is not None and r['T']>lim['Tmax']:reason.append('T_above_reference_Tmax')
                    pressure=r.get('p_input')
                    if pressure is None and r['property']=='p_sat':pressure=r.get('reference')
                    if pressure is not None and lim['pmax'] is not None and pressure>lim['pmax']:reason.append('p_above_reference_pmax')
                    r['reference_domain']='extrapolation' if reason else 'within_published_T_p_bounds'
                    r['reference_domain_note']='T/p bounds only; not a complete solid-fluid stability certificate'
                    if reason:
                        r['original_dataset']=ds;r['dataset']='HEOS_extrapolation_'+ds;r['reference_domain_reasons']=reason;r['tags']=r.get('tags',[])+['reference_extrapolation'];changed+=1;why.update(reason)
                dst.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
        before=hashlib.sha256(p.read_bytes()).hexdigest();p.rename(archive/p.name);tmp.rename(p)
        records.append(dict(file=p.name,rows=n,relabeled=changed,reasons=dict(why),before_sha256=before,after_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        print('reference-domain audit',p.name,changed,'/',n,flush=True)
    manifest=out/'reference_domain_audit.json'
    old=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else []
    manifest.write_text(json.dumps(old+records,ensure_ascii=False,indent=2),encoding='utf-8')
    return records
if __name__=='__main__':apply(Path(sys.argv[1]))
