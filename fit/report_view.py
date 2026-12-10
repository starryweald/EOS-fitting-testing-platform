"""Offline, filterable visual report. No configuration JSON shown to the user."""
import csv
import html
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from plotly.offline import get_plotlyjs
from data_access import NAMES, UNITS
from equation_view import equation_sections
from expanded import COLLECTIONS
from fluid_names import CHINESE


RUNS = Path(__file__).resolve().parent / "runs"
SAMPLING_RULES = {
    "legacy_source_ceil": "Historical sampling rounds each source quota up. The actual total can exceed the requested count.",
    "balanced_exact": "Strict sampling allocates at least one observation per source and respects the requested cap. It rejects caps smaller than the source count.",
    "all_eligible": "All eligible observations.",
    "frozen_partition": "Frozen split. Fitting observation IDs must match the partition file.",
}


def sampling_section(audit):
    if not audit:
        return ""
    requested = audit["requested_limit"]
    target = "The protocol uses all eligible observations." if requested is None else f"The protocol requests {requested:,} per group."
    rows = []
    for group in audit["groups"]:
        values = (group["fluid"], NAMES[group["property"]], group["sources"], group["eligible"],
                  group["selected"], group["removed"], "Above requested limit" if group["above_requested_limit"] else "—")
        rows.append("<tr>"+"".join(f"<td>{html.escape(str(value))}</td>" for value in values)+"</tr>")
    return (f'<details class="panel" id="sampling" open><summary>Requested and selected observations</summary>'
            f'<p>{target}{SAMPLING_RULES[audit["rule"]]} Counts are taken after selection, before the split and operator checks.</p>'
            '<div class="scroll"><table><thead><tr><th>Fluid</th><th>Property</th><th>Candidate sources</th>'
            '<th>Eligible</th><th>Selected</th><th>Removed by sampling</th><th>Exceeded</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div></details>")


def source_label(protocol):
    source = protocol.get("data_source", "experimental")
    return (COLLECTIONS[protocol["collection"]][0] if source == "expanded" or (source == "reference" and protocol.get("collection") == "heos_multiphase") else
                   {"experimental": "Public experimental data", "csv": "User-supplied data", "reference": "HEOS calculated reference", "v4_archive":"platform_v4 · HEOS archive reference"}[source])


def run_entry(folder, result):
    protocol = result["protocol"]
    properties = {}
    for row in result["summary"]:
        if row["planned"] and row["partition"] != "standard_PR_test":
            group = properties.setdefault(row["fluid"], [])
            if row["property"] not in group:
                group.append(row["property"])
    return dict(id=folder.name, properties=properties, source=source_label(protocol),
                model=(protocol.get("equation") or {}).get("id", {"user_expression":"Custom EOS","standard_PR":"Standard PR"}.get(protocol["model"], "Modified PR")),
                created=result.get("created_utc", ""))


def refresh_index():
    entries = []
    for report in RUNS.glob("*/report.html"):
        result = json.loads(report.with_name("result.json").read_text(encoding="utf-8"))
        entries.append(run_entry(report.parent, result))
    entries.sort(key=lambda entry: (entry["created"], entry["id"]), reverse=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=RUNS, delete=False) as temp:
        temp.write("window.FIT_REPORTS = " + json.dumps(entries, ensure_ascii=False) + ";")
    Path(temp.name).replace(RUNS / "report_index.js")


def write_report(path, result, records, *, update_index=True):
    path = Path(path)
    archived = path.resolve().parent.parent == RUNS
    mode = "Shared parameters" if result["protocol"]["mode"] == "shared" else "Per-fluid fitting"
    source = result["protocol"].get("data_source", "experimental")
    source_name = source_label(result["protocol"])
    entry = run_entry(path.parent, result)
    chart_fields = ("fluid","property","partition","status","id","doi","T","p_input","rho_input","reference","predicted","scale")
    chart_rows = [{key: row.get(key) for key in chart_fields} for row in records]
    data = json.dumps({"records": chart_rows, "summary": result["summary"], "names": NAMES, "units": UNITS,
                       "current": entry, "fluidNames": CHINESE,
                       "absoluteFloor": result["protocol"].get("objective", {}).get("absolute_floor", {})},
                      ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    page = TEMPLATE.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", data)
    page = page.replace("__MODE__", mode).replace("__SOURCE__", source_name)
    page = page.replace("__EQUATIONS__", equation_sections(result))
    page = page.replace("__SAMPLING__", sampling_section(result.get("preview", {}).get("sampling")))
    page = page.replace("__RESEARCH__", '<a class="button" href="research_coverage.html">Research scope and holdout coverage</a>'
                        if result.get("preview", {}).get("coverage_audit") else "")
    page = page.replace("__INDEX__", '<script src="../report_index.js"></script>' if archived else "")
    page = page.replace("__CATALOGUE__", '<a href="../../data_expansion/全Fluid覆盖.html">查看全Fluid数据覆盖</a>' if archived else "")
    page = page.replace("__BANNER__", "These states are calculated with HEOS. Holdout errors measure agreement with the reference equation." if source in {"v4_archive", "reference"}
                        else "Review coverage and the split before interpreting holdout errors.")
    path.write_text(page.replace("__COVERAGE__",f"{len(result['fits'])} fluids · {result['data']['selected']:,} selected observations · baseline excluded from count"), encoding="utf-8")
    if archived and update_index:
        refresh_index()


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fluid model fitting report</title><style>
:root{--ink:#203332;--muted:#62736f;--line:#dce4e0;--green:#23685c;--paper:#f5f7f3}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 'Segoe UI','Microsoft YaHei',sans-serif}
main{max-width:1240px;margin:auto;padding:36px 28px}header{display:flex;justify-content:space-between;align-items:center;gap:16px}
.eyebrow{color:var(--green);font-size:12px;letter-spacing:2px}h1{font-size:30px;font-weight:600;margin:6px 0}h2{font-size:19px;font-weight:600;margin:0 0 14px}
p{color:var(--muted);margin:4px 0 16px}a{color:var(--green)}.button{display:inline-block;padding:9px 16px;border:1px solid var(--line);border-radius:8px;text-decoration:none;background:white}
.notice{padding:12px 16px;background:#e8efdf;border-radius:9px;color:#435640;margin:18px 0}
.panel{background:white;border:1px solid var(--line);border-radius:14px;margin:20px 0;padding:22px;box-shadow:0 4px 18px #20333203}
.filters{display:grid;grid-template-columns:repeat(5,minmax(130px,1fr));gap:14px}label{display:block;font-size:12px;color:var(--muted)}select{width:100%;padding:9px;background:#fff;border:1px solid var(--line);border-radius:7px;color:var(--ink);margin-top:5px;font:inherit}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:20px}.metric{padding:14px 18px;background:#f6f8f5;border-radius:9px}.metric b{display:block;font-size:22px;font-weight:500}.metric small{color:var(--muted)}
#chart{height:480px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:11px 14px;text-align:left;border-bottom:1px solid var(--line)}th{font-size:12px;color:var(--muted);font-weight:500}td{font-size:14px}.scroll{overflow:auto}
details summary{cursor:pointer;font-weight:600}footer{color:var(--muted);font-size:12px;padding-bottom:20px}@media(max-width:850px){.filters{grid-template-columns:repeat(2,1fr)}main{padding:20px 12px}header{align-items:flex-start}.metrics{gap:8px}.panel{padding:14px}}
.formula{font:16px/1.9 Cambria,Consolas,'Microsoft YaHei',serif;background:#f4f7f4;border-left:3px solid #71978d;padding:12px 16px;overflow-wrap:anywhere;margin-bottom:12px}h3{font-size:16px}.readout{color:#344e48;font-size:14px}[hidden]{display:none!important}
.scope{display:grid;grid-template-columns:1fr 1.3fr 2fr;gap:14px}.hint{font-size:13px;color:var(--muted);margin:8px 0 16px}.context{margin-top:12px}.context label{min-width:200px}select:disabled{background:#f5f7f3}@media(max-width:700px){.scope{grid-template-columns:1fr}.context label{min-width:0}}
</style><script>__PLOTLY__</script></head><body><main>
<header><div><div class="eyebrow">FLUID MODEL WORKBENCH</div><h1>Fitting results</h1><p>__MODE__ · __SOURCE__<br>__COVERAGE__</p></div><nav><a class="button" href="#equation">View equation</a> <a class="button" href="predictions.csv" download>Download predictions</a></nav></header>
<div class="notice">__BANNER__</div>
<nav>__RESEARCH__</nav>
__SAMPLING__
<section class="panel" id="results"><h2>Explore model performance</h2><div class="scope">
<label>Fluid<select id="fluid"></select></label><label>Property<select id="prop"></select></label><label>Run and timestamp (UTC)<select id="run"></select></label></div>
<p class="hint"><span id="scopeNote"></span> __CATALOGUE__</p><div class="filters">
<label>Partition<select id="part"><option value="test">Holdout test</option><option value="train">Training data</option><option value="validation">Validation</option><option value="diagnostic">Diagnostic properties</option></select></label>
<label>Plot<select id="view"><option value="parity">Predicted vs. reference</option><option value="residual">Residual vs. temperature</option><option value="state">State-space error map</option><option value="isotherm">Isotherm</option><option value="hist">Error distribution</option><option value="baseline">Standard PR comparison</option></select></label>
<label id="errorLabel">Error measure<select id="error"><option value="relative">relative error / %</option><option value="absolute">Signed residual (native unit)</option><option value="scaled">Normalize by fitting scale</option></select></label></div>
<div class="filters context" id="stateControls" hidden><label id="coordLabel" hidden><span id="coordName"></span><select id="coord" aria-describedby="coordHelp"></select></label><label id="isoLabel" hidden>Temperature slice T / K<select id="iso" aria-describedby="coordHelp"></select></label></div>
<p class="hint" id="coordHelp" hidden></p>
<div class="metrics"><div class="metric"><small>Valid / planned</small><b id="coverage">—</b></div><div class="metric"><small>RMSE</small><b id="rmse">—</b></div><div class="metric"><small>Mean signed error</small><b id="bias">—</b></div></div>
<div id="chart" role="img" aria-label="Model performance plot"></div><p class="readout" id="axes"></p><p id="caption"></p>
</section><section class="panel" id="equation"><h2>Equation and parameters for the selected fluid</h2>__EQUATIONS__
</section><section class="panel"><h2>Selected calculation records</h2><div class="scroll"><table><thead><tr><th>Partition</th><th>Valid / planned</th><th>RMSE</th><th>Bias</th></tr></thead><tbody id="summary"></tbody></table></div><p id="failures"></p></section>
<footer>Plots use all valid records in the selected subset. Failure counts remain visible. Standard PR comparisons use common successful test points.</footer>
</main>__INDEX__<script>
const D=__DATA__;
const $=id=>document.getElementById(id), labels={train:'Training data',calibration:'New-fluid calibration',test:'Holdout test',validation:'Validation',external:'External evaluation',diagnostic:'Diagnostic properties',standard_PR_test:'Standard PR test'};
const colors=['#287568','#b66a45','#718ca8'];
const fmt=x=>x==null?'—':Number(x).toPrecision(5);
function fill(el,values,names){el.replaceChildren(...values.map(v=>{let o=document.createElement('option');o.value=v;o.textContent=names?.[v]||v;return o}))}
const archive=window.FIT_REPORTS||[], current=D.current;
const runs=[current,...archive.filter(r=>r.id!==current.id)];
const fluids=[...new Set(runs.flatMap(r=>Object.keys(r.properties)))].sort();
const fluidNames=Object.fromEntries(fluids.map(f=>[f,D.fluidNames[f]?D.fluidNames[f]+' · '+f:f]));
const query=new URLSearchParams(location.search);
fill($('fluid'),fluids,fluidNames);
$('fluid').value=Object.hasOwn(current.properties,query.get('fluid'))?query.get('fluid'):Object.keys(current.properties)[0];
function properties(preferred){
 const f=$('fluid').value;
 const props=[...new Set(runs.flatMap(r=>r.properties[f]||[]))];
 const first=D.records.find(r=>r.fluid===f&&r.partition==='test')?.property;
 const propertyNames=Object.fromEntries(props.map(p=>[p,D.names[p]+(current.properties[f]?.includes(p)?'':' · Other runs')]));
 fill($('prop'),props,propertyNames);
 $('prop').value=props.includes(preferred)?preferred:(first||props[0]);
 selectResult();
}
function openRun(id){
 const url=new URL('../'+encodeURIComponent(id)+'/report.html',location.href);
 url.searchParams.set('fluid',$('fluid').value);url.searchParams.set('property',$('prop').value);
 url.hash='results';location.assign(url.href);
}
function selectResult(){
 const f=$('fluid').value,p=$('prop').value,matching=runs.filter(r=>r.properties[f]?.includes(p));
 if(matching[0].id!==current.id){openRun(matching[0].id);return}
 const runNames=Object.fromEntries(matching.map(r=>[r.id,r.source+' · '+r.model+' · '+(r.created?r.created.slice(0,19).replace('T',' '):r.id)]));
 fill($('run'),matching.map(r=>r.id),runNames);$('run').disabled=matching.length===1;
 $('scopeNote').textContent=archive.length?'Browse '+fluids.length+' fluids with saved results. Other runs opens the latest report for that property. Plots and exports follow the selected run.':'This report covers the fluids and properties selected for this run.';
 const rows=D.records.filter(r=>r.fluid===f&&r.property===p);
 const parts=['test','train','calibration','validation','external','diagnostic'].filter(k=>rows.some(r=>r.partition===k));
 const previous=$('part').value;fill($('part'),parts,labels);
 if(parts.includes(previous))$('part').value=previous;
 const hasBaseline=rows.some(r=>r.partition==='standard_PR_test')&&parts.includes('test');
 const baseline=$('view').querySelector('option[value="baseline"]');
 baseline.disabled=!hasBaseline;
 if(!hasBaseline&&$('view').value==='baseline')$('view').value='parity';
 draw();
}
function draw(){
let f=$('fluid').value,p=$('prop').value,part=$('part').value,view=$('view').value,kind=$('error').value;
if(view==='baseline'){part='test';$('part').value='test'}$('part').disabled=view==='baseline'||$('part').options.length===1;
document.querySelectorAll('[data-equation]').forEach(el=>el.hidden=el.dataset.equation!==f);
let all=D.records.filter(r=>r.fluid===f&&r.property===p), planned=all.filter(r=>r.partition===part), good=planned.filter(r=>r.status==='ok');
let unit=D.units[p]||'',name=D.names[p]||p;
const err=r=>kind==='relative'?(Math.abs(r.reference)>(D.absoluteFloor[p]||0)?100*(r.predicted-r.reference)/Math.abs(r.reference):null):kind==='scaled'?(r.predicted-r.reference)/r.scale:r.predicted-r.reference;
const ename=name+(kind==='relative'?' relative error / %':kind==='scaled'?' scaled residual / 1':` signed residual / ${unit}`);
let errors=good.map(r=>r.predicted-r.reference),rmse=errors.length?Math.sqrt(errors.reduce((a,b)=>a+b*b,0)/errors.length):null,bias=errors.length?errors.reduce((a,b)=>a+b,0)/errors.length:null;
$('coverage').textContent=`${good.length} / ${planned.length}`;$('rmse').textContent=fmt(rmse)+' '+unit;$('bias').textContent=fmt(bias)+' '+unit;
let data=[],layout={paper_bgcolor:'white',plot_bgcolor:'white',font:{family:'Segoe UI,Microsoft YaHei,sans-serif',color:'#31443f'},margin:{l:95,r:35,t:75,b:80},xaxis:{gridcolor:'#edf0eb',zeroline:false,automargin:true},yaxis:{gridcolor:'#edf0eb',zeroline:false,automargin:true},legend:{orientation:'h',y:1.08},hovermode:'closest'};
const coords=['rho_input','p_input'].filter(k=>good.some(r=>Number.isFinite(r[k])));
const stateView=view==='state'||view==='isotherm';
$('stateControls').hidden=!stateView||!coords.length;
$('coordLabel').hidden=!stateView;$('isoLabel').hidden=view!=='isotherm';
$('errorLabel').hidden=view==='parity'||view==='isotherm';
$('coordHelp').hidden=!stateView;
let sliceCount=0;
let subset=[],coord,coordTitle;
if(stateView){
 const titles={rho_input:'Molar density ρ / (mol/m³)',p_input:'Pressure p / Pa'};
 const old=$('coord').value;fill($('coord'),coords,titles);if(coords.includes(old))$('coord').value=old;
 coord=$('coord').value;coordTitle=titles[coord]||'second state coordinate';subset=good.filter(r=>Number.isFinite(r[coord]));
 $('coordName').textContent=view==='state'?'Y axis · second state coordinate':'X axis · second state coordinate';
}
let text=good.map(r=>`${String(r.doi).replace(/</g,'&lt;')}<br>T = ${r.T} K<br>${r.rho_input!=null?'ρ = '+r.rho_input+' mol/m³':r.p_input==null?'Saturation state':'p = '+r.p_input+' Pa'}`);
if(view==='parity'){
data=[{x:good.map(r=>r.reference),y:good.map(r=>r.predicted),text,mode:'markers',type:'scatter',name:'Fitted model',marker:{size:7,color:colors[0],opacity:.75}}];
if(good.length){let lo=Infinity,hi=-Infinity;for(const r of good){lo=Math.min(lo,r.reference,r.predicted);hi=Math.max(hi,r.reference,r.predicted)}let pad=(hi-lo)*.05||1;lo-=pad;hi+=pad;data.push({x:[lo,hi],y:[lo,hi],mode:'lines',name:'Parity line',line:{dash:'dot',color:'#a3aaa4'},hoverinfo:'skip'});layout.xaxis.range=[lo,hi];layout.yaxis.range=[lo,hi];}
layout.xaxis.title=`Reference ${name} / ${unit}`;layout.yaxis.title=`Predicted ${name} / ${unit}`;
}else if(view==='residual'){
data=[{x:good.map(r=>r.T),y:good.map(err),text,mode:'markers',name:labels[part],marker:{size:7,color:colors[0]}}];layout.xaxis.title='Temperature / K';layout.yaxis.title=ename;
layout.shapes=[{type:'line',xref:'paper',x0:0,x1:1,y0:0,y1:0,line:{color:'#999',dash:'dot'}}];
}else if(view==='state'){
let mag=subset.reduce((v,r)=>Math.max(v,Math.abs(err(r))),0)||1;
data=[{type:'scatter',mode:'markers',x:subset.map(r=>r.T),y:subset.map(r=>r[coord]),name:name,
 marker:{size:7,color:subset.map(err),colorscale:'RdBu',reversescale:true,cmin:-mag,cmax:mag,showscale:true,colorbar:{title:{text:ename,side:'right'}}}}];
layout.xaxis.title='Temperature T / K';layout.yaxis.title=coordTitle;
}else if(view==='isotherm'){
 const counts=new Map();
 for(const r of subset)counts.set(r.T,(counts.get(r.T)||0)+1);
 const temps=[...counts.keys()].sort((a,b)=>a-b).map(String),old=$('iso').value;
 fill($('iso'),temps,Object.fromEntries([...counts].map(([t,n])=>[t,t+' K · '+n+' points'])));
 if(temps.length)$('iso').value=temps.includes(old)?old:temps.reduce((a,b)=>counts.get(+a)>=counts.get(+b)?a:b);
 const slice=subset.filter(r=>String(r.T)===$('iso').value);
 sliceCount=slice.length;
 data=['reference','predicted'].map((key,i)=>({type:'scatter',mode:'markers',name:i?'Model':'Reference',x:slice.map(r=>r[coord]),y:slice.map(r=>r[key]),marker:{symbol:i?'x':'circle-open',color:colors[i],size:8}}));
 layout.xaxis.title=coordTitle;layout.yaxis.title=name+' / '+unit;
}else if(view==='hist'){
data=[{x:good.map(err),type:'histogram',name:labels[part],marker:{color:colors[0]},opacity:.8}];layout.xaxis.title=ename;layout.yaxis.title='Record count N / 1';
}else{
let model=all.filter(r=>r.partition==='test'),base=all.filter(r=>r.partition==='standard_PR_test'),bm=new Map(base.filter(r=>r.status==='ok').map(r=>[r.id,r]));
let pairs=model.filter(r=>r.status==='ok'&&bm.has(r.id));
if(!pairs.length)layout.annotations=[{text:'No jointly successful test predictions',xref:'paper',yref:'paper',x:.5,y:.5,showarrow:false}];
data=[{y:pairs.map(err),type:'box',name:'Fitted model',boxpoints:'all',jitter:.35,pointpos:0,marker:{color:colors[0],size:4}},{y:pairs.map(r=>err(bm.get(r.id))),type:'box',name:'Standard PR',boxpoints:'all',jitter:.35,pointpos:0,marker:{color:colors[1],size:4}}];layout.yaxis.title=ename;layout.xaxis.title=`Common test points · pairs ${pairs.length}`;
}
if(stateView){
 $('coordHelp').textContent=!good.length?'No successful calculations in this selection.':!coords.length?'These observations have no independent pressure or molar-density coordinate. Use Residual vs. temperature.':
 view==='state'?'Color shows error at the selected pressure or molar density and temperature. The map contains '+subset.length+' points.':
 'Compare values at a measured temperature across pressure or molar density. At '+$('iso').value+' K there are '+sliceCount+' states.'+(sliceCount===1?'The slice contains one state.':'');
}
if((!good.length&&view!=='baseline')||(stateView&&!subset.length))layout.annotations=[{text:stateView&&good.length?'Pressure or density coordinate unavailable':'No valid data for this selection',xref:'paper',yref:'paper',x:.5,y:.5,showarrow:false}];
layout.title={text:f+' · '+name+' · '+labels[part],x:.04,font:{size:16}};
if(view==='residual')layout.xaxis.title='Temperature T / K';
if(view==='baseline')layout.xaxis.title='EOS model (category) · '+layout.xaxis.title;
$('axes').textContent='X axis  '+layout.xaxis.title+'　｜　Y axis  '+layout.yaxis.title+(view==='state'?'　｜　Color scale  '+ename:'');
for(const axis of [layout.xaxis,layout.yaxis])axis.title={text:axis.title,standoff:14};
Plotly.react('chart',data,layout,{responsive:true,displaylogo:false,toImageButtonOptions:{format:'svg',filename:`${f}_${p}_${view}`}});
$('caption').textContent=view==='baseline'?'The box plot uses only joint successes. The cards summarize all valid results of the fitted model.':`${f} · ${name}（${unit}）· ${labels[part]}。Cards summarize the full partition. The toolbar can zoom, reset and export SVG.`;
let summaries=D.summary.filter(r=>r.fluid===f&&r.property===p);
$('summary').replaceChildren(...summaries.map(r=>{let tr=document.createElement('tr');[labels[r.partition]||r.partition,`${r.valid} / ${r.planned}`,fmt(r.rmse)+' '+unit,fmt(r.bias)+' '+unit].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});return tr}));
let bad=planned.filter(r=>r.status!=='ok');$('failures').textContent=bad.length?`${bad.length} failures are excluded from error metrics. See the prediction CSV.`:`${planned.length} planned records, ${bad.length} failures.`;
}
$('fluid').onchange=()=>properties($('prop').value);$('prop').onchange=selectResult;$('run').onchange=()=>openRun($('run').value);
['part','view','error','coord','iso'].forEach(id=>$(id).onchange=draw);properties(query.get('property'));
</script></body></html>'''


def rebuild(folder, *, update_index=True):
    folder = Path(folder)
    result = json.loads((folder/"result.json").read_text(encoding="utf-8"))
    with (folder/"predictions.csv").open(encoding="utf-8", newline="") as fh:
        records = list(csv.DictReader(fh))
    for r in records:
        for key in ("T", "p_input", "rho_input", "reference", "uncertainty", "scale", "predicted"):
            r[key] = float(r[key]) if r.get(key) else None
    write_report(folder/"report.html", result, records, update_index=update_index)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    rebuild(ap.parse_args().folder)
