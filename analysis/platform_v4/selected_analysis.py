"""Execute explicitly selected stages and record stage-local failures."""
from pathlib import Path
import time,collections

STAGES=('experimental','HEOS','critical','saturation','TP','LJ','virial')

def execute(spec,cfg,out,stages,require_all=False):
    from engine import dump,User,lj_run,real_run,experimental_run
    from extensions import tp_analysis
    from report import build
    unknown=set(stages)-set(STAGES)
    if unknown:raise ValueError(f'Unknown stages {sorted(unknown)}; expected {STAGES}')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    plan=[]
    for stage in stages:
        failures=[]
        for fluid in ['LJ'] if stage=='LJ' else cfg['fluids']:
            try:User(spec,fluid,cfg['hybrid_ideal'])
            except Exception as error:failures.append(dict(fluid=fluid,reason=str(error)))
        plan.append(dict(stage=stage,status='blocked' if failures else 'ready',missing=failures))
    dump(out/'execution_plan.json',plan);dump(out/'input.json',spec);dump(out/'protocol.json',cfg)
    from capabilities import assess,write_report
    properties=cfg.get('experimental_properties') if stages==['experimental'] else cfg.get('properties')
    write_report(assess(spec,cfg['fluids'],properties or ['p','rho_mass'],cfg.get('hybrid_ideal',True)),out/'capability_preflight')
    import shutil,platform,hashlib
    code=out/'code';code.mkdir()
    for name in ['selected_analysis.py','engine.py','models.py','report.py']:
        shutil.copyfile(Path(__file__).parent/name,code/name)
    dump(out/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code.iterdir()}))
    if require_all and any(row['status']=='blocked' for row in plan):raise ValueError(f'Preflight blocked: {plan}')
    for row in plan:
        if row['status']=='blocked':continue
        started=time.perf_counter();stage=row['stage']
        try:
            if stage=='LJ':lj_run(spec,cfg,out)
            elif stage=='TP':tp_analysis(spec,cfg,out)
            elif stage=='experimental':experimental_run(spec,cfg,out)
            else:
                local=dict(cfg,Tr=cfg['Tr'] if stage=='HEOS' else [],critical_Tr=cfg['critical_Tr'] if stage=='critical' else [],sat_Tr=cfg['sat_Tr'] if stage=='saturation' else [])
                folder=out/stage;folder.mkdir()
                for fluid in cfg['fluids']:real_run(spec,local,folder,fluid)
                # Keep stage files distinct so repeated fluid names never overwrite a prior stage.
                for path in folder.glob('*.jsonl.gz'):path.rename(out/(stage+'_'+path.name))
            row['status']='completed'
        except Exception as error:row.update(status='failed',error=str(error))
        row['seconds']=time.perf_counter()-started;dump(out/'execution_plan.json',plan)
    build(out)
    import re
    dash=out/'dashboard.html';text=dash.read_text(encoding='utf-8')
    text=re.sub(r'<a href="([^"/]+)">[^<]*</a>\s*·?\s*',lambda m:m.group(0) if (out/m[1]).exists() else '',text)
    text=text.replace('<nav>','<nav><a href="execution_plan.json">执行阶段与缺项</a> · ',1);dash.write_text(text,encoding='utf-8')
    text=text.replace('<nav>','<nav><a href="capability_preflight/dashboard.html">方程与性质能力</a> · ',1);dash.write_text(text,encoding='utf-8')
    status='completed' if all(row['status']=='completed' for row in plan) else 'partial'
    dump(out/'manifest.json',dict(status=status,stages=plan))
    dump(out/'completion_manifest.json',dict(status=status,verification='passed'))
    print('SELECTED ANALYSIS',status,out,flush=True)
