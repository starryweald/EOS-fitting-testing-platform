"""Cross-fluid comparisons within one dataset and property, preserving coverage."""
from pathlib import Path
import json,sys
from report import shell,UNITS,PROPERTY_LABELS,SIGNED

def build(out):
    out=Path(out)
    rows=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    pairs=json.loads((out/'paired.json').read_text(encoding='utf-8'))
    rows=[{k:r.get(k) for k in ['dataset','fluid','property','model','planned','valid','coverage','MAE','AAD_percent','P95_abs_error','P95_abs_relative_percent']} for r in rows if r['fluid']!='LJ']
    pairs=[{k:r.get(k) for k in ['dataset','fluid','property','baseline','common','common_fraction','user_MAE','baseline_MAE']} for r in pairs if r['fluid']!='LJ']
    key = lambda row: (row['dataset'], row['fluid'], row['property'])
    coverage = {key(row): row for row in json.loads((out/'coverage.json').read_text(encoding='utf-8'))}
    for row in rows:
        evidence = coverage[key(row)]
        row.update({field: evidence[field] for field in ('sources','T_min','T_max')})
    body='''<nav><a href="dashboard.html">总览</a> · <a href="fluids.html">分子特征</a> · <a href="coverage.html">数据覆盖</a></nav>
<p class="note">先选择同一数据层和同一性质，再比较流体。实验报告值与 HEOS 参考网格分开；外推诊断独立列出。相对误差只用于分母有效且不变号的性质。颜色与散点保留覆盖信息，空白表示无有效结果。跨流体比较是描述性诊断，不把网格点当作独立实验。</p>
<label>数据层 <select id="ds"></select></label><label>性质 <select id="prop"></select></label><label>指标 <select id="metric"><option value="auto">自动：相对 AAD 或绝对 MAE</option><option value="MAE">绝对 MAE</option></select></label>
<label>流体 <select id="fluid"></select></label><label>模型 <select id="model"></select></label>
<p id="meaning"></p><div id="heat" style="min-height:500px"></div><div id="scatter" style="min-height:480px"></div>
<h2>逐流体结果</h2><div id="records" class="scroll"></div><h2>共同有效点比较</h2><p class="muted">同一流体内用户模型与基线在双方均有效的点上比较；表中误差单位相同，但不同流体的绝对 MAE 不合并排名。</p><div id="pairs" class="scroll"></div>
<p><a href="summary.csv">完整分层统计 CSV</a> · <a href="paired.csv">共同有效点 CSV</a></p>
<script src="assets/plotly.min.js"></script><script>
const userId=USER_ID,rows=DATA,pairs=PAIRS,units=UNITS,signed=SIGNED,labels=LABELS,$=id=>document.getElementById(id);
const unique=a=>[...new Set(a)].sort(),esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function options(id,values){const old=$(id).value;$(id).innerHTML=values.map(x=>'<option>'+esc(x)+'</option>').join('');if(values.includes(old))$(id).value=old}
options('ds',unique(rows.map(r=>r.dataset)));
function subset(){return rows.filter(r=>r.dataset===$('ds').value&&r.property===$('prop').value)}
function selectModels(){const f=$('fluid').value;options('model',['全部',...unique(subset().filter(r=>f==='全部'||r.fluid===f).map(r=>r.model))]);draw()}
function selectFluids(){options('fluid',['全部',...unique(subset().map(r=>r.fluid))]);selectModels()}
function draw(){let ds=$('ds').value,pr=$('prop').value,f=$('fluid').value,m=$('model').value,a=subset().filter(r=>(f==='全部'||r.fluid===f)&&(m==='全部'||r.model===m)),p=pairs.filter(r=>r.dataset===ds&&r.property===pr&&(f==='全部'||r.fluid===f)&&(m==='全部'||r.baseline===m||m===userId)),useRelative=$('metric').value==='auto'&&!signed.includes(pr),metric=useRelative?'AAD_percent':'MAE',unit=useRelative?'%':(units[pr]||'protocol units'),fluids=unique(a.map(r=>r.fluid)),models=unique(a.map(r=>r.model)),by=new Map(a.map(r=>[r.model+'|'+r.fluid,r])),fmt=x=>x==null?'—':Number(x).toPrecision(4);
 $('meaning').textContent=(labels[pr]||pr)+'：'+(useRelative?'平均绝对相对误差 AAD / %':'平均绝对误差 MAE / '+unit)+'；计划/有效数与覆盖率见悬停及表格。';
 Plotly.react('heat',[{type:'heatmap',x:fluids,y:models,z:models.map(m=>fluids.map(f=>by.get(m+'|'+f)?.[metric]??null)),customdata:models.map(m=>fluids.map(f=>{let r=by.get(m+'|'+f);return r?`${r.valid}/${r.planned}; coverage=${(100*r.coverage).toFixed(1)}%`:'no records'})),hovertemplate:'%{y} / %{x}<br>error=%{z}<br>%{customdata}<extra></extra>',colorscale:'Viridis',colorbar:{title:{text:metric+' / '+unit}}}],{height:Math.max(460,models.length*48+160),margin:{l:140,r:70,t:55,b:110},title:'同一数据层与性质：流体 × 模型',xaxis:{title:{text:'Fluid / category'}},yaxis:{title:{text:'EOS model / category'}}},{responsive:true,displaylogo:false});
 Plotly.react('scatter',models.map(m=>{let b=a.filter(r=>r.model===m&&r[metric]!=null);return {type:'scatter',mode:'markers',name:m,x:b.map(r=>100*r.coverage),y:b.map(r=>r[metric]),text:b.map(r=>r.fluid+'; '+r.valid+'/'+r.planned),hovertemplate:'%{text}<br>coverage=%{x:.1f}%<br>error=%{y:.5g}<extra>%{fullData.name}</extra>'}}),{height:480,margin:{l:100,r:30,t:55,b:75},title:'误差与有效覆盖并列',xaxis:{title:{text:'Valid / planned records / %'},range:[0,105]},yaxis:{title:{text:metric+' / '+unit}}},{responsive:true,displaylogo:false});
 $('records').innerHTML='<table><thead><tr><th>流体</th><th>模型</th><th>全组温区 / K</th><th>全组来源数</th><th>'+esc(metric)+' / '+esc(unit)+'</th><th>有效/计划</th><th>覆盖率 / %</th></tr></thead><tbody>'+a.sort((x,y)=>x.fluid.localeCompare(y.fluid)||x.model.localeCompare(y.model)).map(r=>'<tr><td>'+'<a href="pages/'+encodeURIComponent([ds,r.fluid,pr].join('_'))+'.html">'+esc(r.fluid)+'</a>'+'</td><td>'+esc(r.model)+'</td><td>'+r.T_min+' – '+r.T_max+'</td><td>'+r.sources+'</td><td>'+fmt(r[metric])+'</td><td>'+r.valid+'/'+r.planned+'</td><td>'+(100*r.coverage).toFixed(1)+'</td></tr>').join('')+'</tbody></table>';
 $('pairs').innerHTML='<table><thead><tr><th>流体</th><th>基线</th><th>共同有效点</th><th>用户 MAE / '+esc(units[pr]||'protocol units')+'</th><th>基线 MAE / '+esc(units[pr]||'protocol units')+'</th></tr></thead><tbody>'+p.sort((x,y)=>x.fluid.localeCompare(y.fluid)||x.baseline.localeCompare(y.baseline)).map(r=>'<tr><td>'+esc(r.fluid)+'</td><td>'+esc(r.baseline)+'</td><td>'+r.common+'</td><td>'+fmt(r.user_MAE)+'</td><td>'+fmt(r.baseline_MAE)+'</td></tr>').join('')+'</tbody></table>';
}
function properties(){options('prop',unique(rows.filter(r=>r.dataset===$('ds').value).map(r=>r.property)));selectFluids()}
$('ds').onchange=properties;$('fluid').onchange=selectModels;$('model').onchange=draw;$('prop').onchange=selectFluids;$('metric').onchange=draw;properties();
</script>'''
    body=body.replace('USER_ID',json.dumps(json.loads((out/'input.json').read_text(encoding='utf-8'))['id']).replace('<','\\u005c\\u005cu003c'),1).replace('DATA',json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'),1).replace('PAIRS',json.dumps(pairs,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'),1).replace('UNITS',json.dumps(UNITS),1).replace('SIGNED',json.dumps(sorted(SIGNED)),1).replace('LABELS',json.dumps(PROPERTY_LABELS),1)
    (out/'cross_fluid.html').write_text(shell('跨流体误差与覆盖比较',body),encoding='utf-8')
    dash=out/'dashboard.html';s=dash.read_text(encoding='utf-8')
    if 'href="cross_fluid.html"' not in s:s=s.replace('<nav>','<nav><a href="cross_fluid.html">跨流体比较</a> · ',1);dash.write_text(s,encoding='utf-8')
    print('cross-fluid groups',len(rows),len(pairs),flush=True)

if __name__=='__main__':build(Path(sys.argv[1]))
