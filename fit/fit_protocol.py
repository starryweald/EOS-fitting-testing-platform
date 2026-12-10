"""Selection, objective weights and portable run metadata."""
import csv
import hashlib
import json
import math
import os
import sys
from html import escape
from collections import Counter, defaultdict
from itertools import combinations
from tempfile import NamedTemporaryFile
from observation_provenance import FIELDS as PROVENANCE_FIELDS

PARTS = ("train", "calibration", "validation", "test", "external", "diagnostic")


def configure_research_scope(spec, names):
    families = spec.get("fluid_families", {})
    scope = spec.get("research_scope", {})
    if not isinstance(families, dict) or any(not isinstance(members, list) or not members
                                             for members in families.values()):
        raise ValueError("fluid_families 必须为族名到非空流体列表的映射")
    family_by_fluid = {}
    for family, members in families.items():
        for fluid in members:
            if fluid in family_by_fluid:
                raise ValueError(f"流体族重复归属：{fluid}")
            family_by_fluid[fluid] = family
    selected = set(spec["fluids"])
    targets = set(scope.get("target_families", families))
    test_families = set(spec.get("holdout_families", []))
    if (targets | test_families) - families.keys():
        raise ValueError("目标族和留出族必须在 fluid_families 中登记")
    if spec.get("split") == "family_holdout" and (not test_families or len(set(families)-test_families)<1):
        raise ValueError("整族留出至少需要一个训练族和一个留出族")
    held = set(spec.get("holdout_fluids", []))
    held.update(f for family in test_families for f in families[family])
    calibration = set(spec.get("calibration_fluids", []))
    if (held | calibration) - selected or calibration - held:
        raise ValueError("留出流体必须纳入任务，校准流体必须属于留出对象")
    purpose = scope.get("purpose", "exploratory")
    if purpose not in {"exploratory","source","strict_transfer","calibrated_transfer","limited"}:
        raise ValueError(f"未知研究用途：{purpose}")
    if purpose == "limited" and (not scope.get("rationale") or not scope.get("state_ranges")):
        raise ValueError("限定用途需要声明理由及状态边界")
    if purpose in {"strict_transfer", "calibrated_transfer"}:
        if not held or not targets or not all(scope.get(k) for k in ("state_ranges","properties","prediction_inputs","parameter_generation")):
            raise ValueError("迁移协议需要目标流体族、状态、性质、预测输入、参数生成规则和留出对象")
        if purpose == "strict_transfer" and (calibration or any(spec.get("parameter_scopes", {}).get(n, spec["mode"])!="shared" for n in names)):
            raise ValueError("严格迁移要求仅使用全局共享待估参数和已登记固定描述符")
        if set(scope["properties"]) - set(spec["fit_properties"]+spec["diagnostic_properties"]):
            raise ValueError("迁移预测性质须包含在本次任务中")
        if purpose == "strict_transfer":
            equation = spec.get("equation", {})
            metadata = equation.get("descriptor_metadata", {})
            for fluid in held:
                for descriptor in set(equation.get("fluid_parameters", {}).get(fluid, {}))-set(names):
                    if not metadata.get(fluid, {}).get(descriptor, {}).get("source"):
                        raise ValueError(f"留出流体 {fluid} 的描述符缺少来源：{descriptor}")
        if purpose == "calibrated_transfer" and (not calibration or not spec.get("partition_path") or not names or spec["mode"]!="independent" or spec.get("parameter_scopes")):
            raise ValueError("新流体校准需要独立参数、校准流体和含 calibration 分区的冻结表")
    elif calibration:
        raise ValueError("校准流体要求 research_scope.purpose=calibrated_transfer")
    return dict(purpose=purpose, target_families=sorted(targets), heldout_fluids=sorted(held),
                calibration_fluids=sorted(calibration), family_by_fluid=family_by_fluid,
                holdout_unit="family" if test_families else "fluid" if held else "source_or_state",
                **{k: scope[k] for k in ("state_ranges","properties","prediction_inputs","parameter_generation","rationale") if k in scope})


def family_coverage(raw, groups, active_groups, research, missing, spec):
    counts = defaultdict(Counter)
    available = Counter(p["fluid"] for p in raw if p["property"] in spec["fit_properties"]+spec["diagnostic_properties"])
    for fluid in sorted(groups.keys() | research["family_by_fluid"].keys()):
        family = research["family_by_fluid"].get(fluid, "未分族")
        counter = counts[family]
        slices = groups.get(fluid, {})
        rows = sum(len(slices.get(part, ())) for part in PARTS)
        complete = sum(not p.get("eligibility_reason") for part in PARTS for p in slices.get(part, ())) if fluid not in missing else 0
        active = active_groups.get(fluid, {})
        trained = len(active.get("train", []))
        calibrated = len(active.get("calibration", []))
        evaluable = complete and (spec["mode"]=="shared" or trained or calibrated or not spec["initial"])
        held = fluid in research["heldout_fluids"]
        counter.update(target_fluids=1, available_fluids=int(available[fluid]>0), available_observations=available[fluid],
                       planned_fluids=int(rows>0), planned_observations=rows,
                       descriptor_ready_fluids=int(rows>0 and fluid not in missing), eligible_observations=complete,
                       training_fluids=int(trained>0), training_observations=trained, calibration_fluids=int(calibrated>0),
                       calibration_observations=calibrated, heldout_fluids=int(held),
                       heldout_observations=rows if held else 0, uncovered_fluids=int(not evaluable),
                       uncovered_observations=rows-complete if evaluable else rows)
    return counts


def peak_memory_bytes():
    if sys.platform != "win32":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (field, ctypes.c_size_t) for field in (
                "peak", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    return counters.peak if query(process(), ctypes.byref(counters), counters.cb) else None


def save_checkpoint(path, signature, records):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(dict(signature=signature, records=records), stream, allow_nan=False)
    os.replace(stream.name, path)


def filter_reason(point, selection):
    for field in ("phase", "doi", "layer", "data_kind", "quality_flag"):
        if field in selection and point.get(field) not in selection[field]:
            return "filtered_" + field
    for field in ("T", "p_input", "rho_input"):
        if field in selection:
            low, high = selection[field]
            value = point.get(field)
            if value is None or (low is not None and value < low) or (high is not None and value > high):
                return "filtered_" + field
    return None


def validate_ranges(ranges):
    for field, limits in ranges.items():
        if field not in {"T","p_input","rho_input"} or not isinstance(limits, list) or len(limits)!=2:
            raise ValueError(f"无效状态范围：{field}，须为 SI 上下界")
        low, high = limits
        if any(v is not None and (not isinstance(v, (int,float)) or not math.isfinite(v) or v<0) for v in limits):
            raise ValueError(f"无效状态边界：{field}")
        if low is not None and high is not None and low > high:
            raise ValueError(f"状态区间下界大于上界：{field}")


def overlap(groups):
    rows = {part: [p for group in groups.values() for p in group[part]] for part in PARTS}
    keys = {
        "sources": lambda p: p["doi"],
        "fluids": lambda p: p["fluid"],
        "states": lambda p: (p["fluid"], p["T"], p.get("p_input"), p.get("rho_input"), p["phase"]),
    }
    return {f"{a}/{b}": {name: len({key(p) for p in rows[a]} & {key(p) for p in rows[b]})
                         for name, key in keys.items()} for a, b in combinations(PARTS, 2)}


def configure_objective(groups, spec):
    objective = spec.get("objective", {})
    balance = objective.get("balance", "point")
    scopes = [list(groups)] if spec["mode"] == "shared" else [[fluid] for fluid in groups]
    families = spec.get("research_design", {}).get("family_by_fluid", {})
    if balance not in {"point", "source", "fluid", "family"}:
        raise ValueError("objective.balance must be point, source, fluid or family")
    for scope in scopes:
        rows = [p for fluid in scope for p in groups[fluid]["train"]]
        keys = [(p["property"], {"point": None, "source": p["doi"], "fluid": p["fluid"],
                                "family": families.get(p["fluid"], ("unregistered", p["fluid"]))}[balance]) for p in rows]
        sizes = Counter(keys)
        for point, key in zip(rows, keys):
            weight = objective.get("property_weights", {}).get(point["property"], 1)
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"Invalid objective weight: {point['property']}")
            point["sqrt_weight"] = math.sqrt(weight / (sizes[key] if balance != "point" else 1))


def write_delivery(folder, result, records):
    observations = folder / "observations.csv"
    fields = ("release_id", "fluid", "id", "property", "unit", "T", "p_input", "rho_input",
              "phase", "reference", "uncertainty", "doi", "layer", "data_kind", "partition",
              "quality_flag", "experiment_id", *PROVENANCE_FIELDS)
    with observations.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(r for r in records if r["partition"] != "standard_PR_test")
    files = ("protocol.json", "replay.json", "result.json", "partitions.csv", "predictions.csv",
             "observations.csv", "equation.json", "fitted_equation.json", "input_observations.csv", "selection_exclusions.csv","viewed_observations.csv")
    schema_file = folder/"observation_dictionary.json"
    from data_access import UNITS
    dictionary = dict(release_id=result["protocol"]["release_id"], si_units=dict(T="K",p_input="Pa",rho_input="mol/m³",**UNITS),
                      conventions={
                          "unknown":"空单元格表示未登记。禁止将其推断为零或标准不确定度。",
                          "attempted_prediction":"预测表中的有限方程原值，单位同预测性质。筛选不合格时 predicted 留空，原值不纳入误差或训练成功统计。",
                          "solver_status":"记录方程或求解器是否得到有限值。批量求解按现有能力保留域内直接压力的非正原值。",
                          "physical_eligibility":"选定评价算子的资格判断。非正压力被正压评价排除，不能据此判定机械稳定性。",
                          "eligibility_criterion":"B2 允许有限有符号值，正值性质要求有限且严格为正。方程域与求解限制另行适用。",
                          "quality_flag":"原发布集明示质量评价。",
                          "cross_source_exact_match":"跨来源精确匹配标识，0、1 和空值分别保存。",
                          "uncertainty":"发布集给出的 SI 性质不确定度。拟合 scale 为独立字段。",
                          "native_uncertainty":"原值、量纲及评估定义。原表无法确定时留空。",
                          "coordinate_uncertainty":"原始坐标不确定度集中保存，和性质值的不确定度分别解释。",
                          "correlation_group":"由来源或协议明确登记。共享批次不自动推断定量相关性。",
                          "license":"采用来源明示许可；未登记时视为未知。",
                          "member/line/source_block":"稳定出处和源文件指纹，原文原始字段随观测保存。"},
                      identity_counts=dict(Counter(r.get("measurement_identity") or "unknown" for r in records if r["partition"]!="standard_PR_test")))
    schema_file.write_text(json.dumps(dictionary,ensure_ascii=False,indent=2),encoding="utf-8")
    files += (schema_file.name,)
    if audit:=result.get("preview",{}).get("coverage_audit"):
        rows=audit["rows"]
        columns=list(dict.fromkeys(k for row in rows for k in row))
        with (folder/"research_coverage.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        summary=dict(audit)
        summary.pop("rows")
        (folder/"research_audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        headings={"family":"流体族","property":"性质","phase":"相态","reduced_temperature":"约化温度区间",
                  "target_fluids":"目标流体","available_fluids":"有数据流体","planned_fluids":"计划流体",
                  "available_rows":"可用点","planned_rows":"计划点","test_rows":"测试点",
                  "test_training_source_seen_rows":"训练来源重叠点",
                  "test_source_seen_rows":"开发来源重叠点","test_state_seen_rows":"开发状态重叠点",
                  "independent_test_sources":"未见来源数","only_train_fluids":"仅训练流体",
                  "heldout_fluid_test_rows":"整流体留出点","heldout_family_test_rows":"整族留出点",
                  "missing_descriptor_rows":"缺描述符点","unknown_reference_domain_rows":"参考域未知点",
                  "outside_reference_domain_rows":"参考域外点","in_reference_domain_rows":"参考域内点"}
        visible=list(headings)
        cells="".join("<tr>"+"".join(f"<td>{escape(str(r.get(k,0)))}</td>" for k in visible)+"</tr>" for r in rows)
        title=escape(str(result["protocol"]["research_design"]["purpose"]))
        zero="、".join(map(escape,audit["zero_dipole_only_families"]))
        note=f"<p>{zero} 的评价样本仅覆盖零偶极对照，偶极修正机理未受检验。</p>" if zero else ""
        (folder/"research_coverage.html").write_text(
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>研究范围与留出覆盖</title><style>body{font:15px system-ui;margin:2rem;color:#253530}'
            'table{border-collapse:collapse;width:100%}td,th{padding:.45rem;border-bottom:1px solid #ddd;text-align:left}'
            'th{background:#f3f4f3;position:sticky;top:0}a{color:#256452}</style><h1>研究范围与留出覆盖</h1>'
            f'<p>协议用途 {title}。未见来源按训练、验证、校准的并集判定。流体计数在各层内去重。</p>{note}'
            '<p><a href="report.html">拟合结果</a> · <a href="research_coverage.csv">完整计数表</a></p><table><thead><tr>'
            +"".join(f"<th>{headings[k]}</th>" for k in visible)+f"</tr></thead><tbody>{cells}</tbody></table>",encoding="utf-8")
        files+=("research_coverage.csv","research_coverage.html","research_audit.json")
    manifest = dict(schema=1, contract="pr-eos-frozen-run/1.2", protocol_schema=result["protocol"]["schema"], run_id=folder.name,
                    platform="fit/system.py", platform_version="2",
                    status=result["execution_status"], release_id=result["protocol"]["release_id"],
                    verification=dict(materials="complete",read="pending",recomputed="pending",
                                      numerical_agreement="pending",scientific_scope=result["protocol"].get("research_design",{}).get("purpose")),
                    observation_key=["release_id", "fluid", "id"],
                    research_design=result["protocol"].get("research_design"),
                    research_fingerprint=result.get("research_fingerprint"),
                    parameter_scopes=result["protocol"].get("parameter_scopes") or result["protocol"]["mode"],
                    release_inputs=result["inputs"]["source_files"], artifacts={
                        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                        for name in files if (folder / name).is_file()})
    (folder / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
