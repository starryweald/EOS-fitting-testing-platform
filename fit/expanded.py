"""Versioned experimental collections; keep IAPWS development and comparison data addressable."""
import hashlib
import json
import os
from pathlib import Path
from data_access import load_csv

ROOT = Path(os.environ.get("EOS_RELEASES_DIR", Path(__file__).resolve().parent/"data_expansion"/"releases")).resolve()
DEFAULT_COLLECTION = "sound2023"
COLLECTIONS = {
    "all_fit_v2": ("全目录 · 实验联合库 v2", "all_fit_union_v2", "fit_candidates.csv"),
    "argon_experimental": ("氩原论文 · Burnett 第二维里系数", "argon_experimental_v1", "fit_candidates.csv"),
    "all_fit": ("全目录 · 多源实验候选 v1（冻结）", "all_fit_union_v1", "fit_candidates.csv"),
    "catalogue": ("全目录 · ThermoML 实验候选", "all_fluids_v1", "fit_candidates.csv"),
    "paper_tables": ("原始论文 · 氪氙及低温蒸气压", "original_tables_v1", "fit_candidates.csv"),
    "special_tables": ("原始论文 · 仲氢及 R1132(E)", "special_fluids_v1", "fit_candidates.csv"),
    "heos_multiphase": ("全目录 · HEOS 多相区计算参考", "heos_multiphase_v1", "reference.csv"),
    "sound2023": ("Water speed of sound · 2023 measurements", "sound2023_v1", "fit_candidates.csv"),
    "nist_v2": ("NIST 扩充实验", "nist_v2", "fit_candidates.csv"),
    "iapws_dev": ("IAPWS 水 · 开发资料", "iapws_v2", "IAPWS95_development.csv"),
    "iapws_check": ("IAPWS 水 · 比较资料", "iapws_v2", "IAPWS95_comparison.csv")
}

def read_collection(key, fluids=()):
    if key not in COLLECTIONS: raise ValueError("未知的实验数据版本")
    if "Propane" in fluids and "n-Propane" in fluids:
        raise ValueError("Propane 和 n-Propane 是同一种物质，请保留一个名称")
    label,folder,name=COLLECTIONS[key]
    manifest=ROOT/folder/"manifest.json"
    meta=json.loads(manifest.read_text(encoding="utf-8"))
    rows,sources,excluded=load_csv(ROOT/folder/name)
    if sources[0]["sha256"] != meta["outputs_sha256"][name]:
        raise ValueError(f"{label} 文件与发布指纹不一致")
    for row in rows:
        row["data_kind"] = "calculated_reference" if key == "heos_multiphase" else "archived_observation"
        if key=="heos_multiphase":
            row["measurement_identity"]="calculated_reference"
            row["reference_domain_status"]="inside"
        if row["fluid"] == "Propane" and "n-Propane" in fluids:
            row["fluid"] = "n-Propane"
    sources.append(dict(path=str(manifest),sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    return rows,sources,excluded
