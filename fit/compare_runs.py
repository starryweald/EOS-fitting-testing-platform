"""Compare two frozen runs on identical observations; report failures before paired errors."""
import argparse
import csv
import html
import json
import math
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from data_access import NAMES, UNITS

HERE = Path(__file__).resolve().parent


def read_run(folder):
    result = json.loads((folder/"result.json").read_text(encoding="utf-8"))
    rows = {}
    with (folder/"predictions.csv").open(encoding="utf-8",newline="") as fh:
        for row in csv.DictReader(fh):
            if row["partition"] not in {"train","validation","test"}: continue
            key = (row["fluid"],row["id"])
            if key in rows: raise ValueError("运行中存在重复观测 ID")
            rows[key] = row
    return result, rows


def compare(a, b, output=None):
    a,b = Path(a).resolve(),Path(b).resolve()
    if a==b: raise ValueError("请选择两次不同的运行")
    left, x = read_run(a)
    right, y = read_run(b)
    def provenance(result):
        spec = result["protocol"]
        sources = {h for k,h in result["inputs"]["source_files"].items() if k!=spec.get("partition_path")}
        source = spec.get("data_source","experimental")
        version = result["inputs"]["environment"]["CoolProp"] if source=="reference" else ""
        return source,sources,version
    if provenance(left)!=provenance(right) or x.keys()!=y.keys():
        raise ValueError("数据来源、输入指纹或拟合观测 ID 不一致，不能作同点比较")
    groups = defaultdict(list)
    for key, row in x.items():
        other = y[key]
        for name in ("doi","partition","property","T","p_input","rho_input","phase","reference","scale"):
            if (row.get(name) or "") != (other.get(name) or ""):
                raise ValueError(f"观测条件、划分或权重不一致：{key} {name}")
        if row["partition"] in {"test","validation"}:
            groups[(row["partition"],row["fluid"],row["property"])].append((row,other))
    if not groups: raise ValueError("无可比较的留出点")
    dest = Path(output) if output else HERE/"comparisons"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    def model_name(r):
        p=r["protocol"]
        return p.get("equation",{}).get("id",p["model"])
    titles = ["分区","流体","物理量","单位","计划数","A 有效","B 有效","共同有效","A 配对 RMSE","B 配对 RMSE"]
    rows=[]
    for (part,f,p), pairs in sorted(groups.items()):
        valid=[pair for pair in pairs if all(r["status"]=="ok" for r in pair)]
        rmse=[math.sqrt(sum((float(pair[j]["predicted"])-float(pair[j]["reference"]))**2 for pair in valid)/len(valid)) if valid else None for j in range(2)]
        rows.append(["测试" if part=="test" else "验证",f,NAMES[p],UNITS[p],len(pairs),
                     *[sum(pair[j]["status"]=="ok" for pair in pairs) for j in range(2)],len(valid),*rmse])
    with (dest/"paired.csv").open("w",encoding="utf-8-sig",newline="") as fh:
        writer=csv.writer(fh); writer.writerow(titles); writer.writerows(rows)
    def fmt(v):
        return "—" if v is None else f"{v:.7g}" if isinstance(v,float) else html.escape(str(v))
    table = "".join("<tr>"+"".join(f"<td>{fmt(v)}</td>" for v in row)+"</tr>" for row in rows)
    source = {"experimental":"公开实验","expanded":"扩充实验资料","csv":"用户数据","v4_archive":"v4 归档 HEOS 计算参考","reference":"HEOS 计算参考"}[provenance(left)[0]]
    header="".join(f"<th>{v}</th>" for v in titles)
    (dest/"report.html").write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>同点模型比较</title>
<style>body{{max-width:1150px;margin:3rem auto;padding:0 1rem;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#233b35;background:#f6f8f5}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:8px;border-bottom:1px solid #dce4df;text-align:left}}.scroll{{overflow:auto}}a{{color:#206856}}</style>
<h1>同点模型比较</h1><p>{source} · 已核对训练与留出 ID、状态坐标、目标值和误差尺度。</p>
<p>A　{html.escape(model_name(left))} · {html.escape(a.name)}<br>B　{html.escape(model_name(right))} · {html.escape(b.name)}</p>
<p>RMSE 使用双方均成功的观测，并采用本行物理量的单位。用测试表现选择方程后，该测试集只能作为开发证据。</p>
<p><a href="paired.csv" download>导出比较表</a></p><div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{table}</tbody></table></div></html>''',encoding="utf-8")
    return dest/"report.html"


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("a",type=Path); ap.add_argument("b",type=Path)
    args=ap.parse_args()
    print(compare(args.a,args.b))
