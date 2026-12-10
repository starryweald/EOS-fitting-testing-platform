"""Multi-fluid EOS development runner. Uses direct ThermoML pure-fluid records."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import platform
import sys
import uuid
import time
import subprocess
import os
import shutil
import copy
from functools import lru_cache
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sympy
import plotly
import CoolProp.CoolProp as CP

from eos import ModelFailure, PR, R

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "analysis" / "platform_v4"
sys.path.insert(0, str(V4))
from experimental_parse import parse  # noqa: E402
from models import User as UserEOS, saturation as v4_saturation, expression as card_expression  # noqa: E402
from data_access import load_csv, reference_grid, catalog, NAMES, UNITS
from archive_data import load_archive
from expanded import read_collection, COLLECTIONS, ROOT as RELEASES
from observation_provenance import FIELDS as PROVENANCE_FIELDS, enrich_archive
from research_audit import group_for, grouped_folds, coverage_audit
from research_fit import optimize, optimize_mixed, describe, export_fitted_card
from report_view import write_report
from fit_protocol import (PARTS, filter_reason, overlap, write_delivery, configure_objective, save_checkpoint,
                          peak_memory_bytes, configure_research_scope, family_coverage, validate_ranges)

SUPPORTED = set(NAMES)
PR_PARAMETERS = ("alpha_linear", "alpha_quadratic", "log_b_ratio")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(None)
def fluid_info(name):
    return {"name": name, "Tc": CP.PropsSI("Tcrit", name), "Pc": CP.PropsSI("Pcrit", name),
            "M": CP.PropsSI("molar_mass", name), "omega": CP.PropsSI("acentric", name)}


def validate(spec):
    if spec.get("data_source", "experimental") not in ("experimental", "csv", "reference", "v4_archive", "expanded"):
        raise ValueError("Unknown data source")
    if spec["schema"] not in (1, 2) or spec["model"] not in ("PR_soave_exponential_correction", "user_expression", "standard_PR"):
        raise ValueError("Unsupported protocol or model")
    if spec["model"] == "user_expression":
        if "equation_path" not in spec or len(spec.get("parameter_names", [])) != len(spec["initial"]):
            raise ValueError("Custom equation path and matching parameter names required")
        if not Path(spec["equation_path"]).exists():
            raise FileNotFoundError(spec["equation_path"])
        if len(set(spec["parameter_names"])) != len(spec["parameter_names"]):
            raise ValueError("Parameter names must be unique")
        equation = json.loads(Path(spec["equation_path"]).read_text(encoding="utf-8"))
        if not isinstance(spec.get("evaluation_only", False), bool):
            raise ValueError("evaluation_only 必须为布尔值")
        if spec.get("evaluation_only") and spec["parameter_names"]:
            raise ValueError("固定参数复算协议不能含待估参数")
        if (not spec["parameter_names"] and not spec.get("evaluation_only")) or not all(isinstance(k, str) and k.isidentifier() for k in spec["parameter_names"]):
            raise ValueError("需要至少一个合法的参数名")
        if set(spec["parameter_names"]) & {"T", "rho", "tau", "delta", "v", "R", "Tc", "Pc", "rhoc", "molar_mass", "omega"}:
            raise ValueError("拟合参数不能覆盖流体常数或状态变量")
        if set(spec["parameter_names"]) & set(equation.get("parameter_expressions", {})):
            raise ValueError("A fitted parameter cannot be overwritten by parameter_expressions")
        equations = [equation[k] for k in ("expression","residual_expression","alpha_r","alpha_0","virial_b2_expression") if equation.get(k)]
        used = {n.id for s in equations for n in ast.walk(ast.parse(s, mode="eval")) if isinstance(n, ast.Name)}
        if equation.get("kind") == "helmholtz": used.update(["T_red","rho_red"])
        for name, expr in reversed(list(equation.get("parameter_expressions", {}).items())):
            if name in used:
                used.update(n.id for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n,ast.Name))
        missing = set(spec["parameter_names"]) - used
        if missing:
            raise ValueError("待拟合参数未进入方程：" + ", ".join(sorted(missing)))
        if (equation.get("kind") == "pvt" and not equation.get("residual_expression")
            and equation.get("closure") != "integrate_ideal_limit"
            and set(spec["fit_properties"]) & {"cv","cp","speed_sound","p_sat","rho_sat_l","rho_sat_l_molar"}):
            raise ValueError("拟合所选性质需要 PVT 剩余自由能闭合")
    if spec["mode"] not in ("independent", "shared") or not spec["fluids"] or len(set(spec["fluids"])) != len(spec["fluids"]):
        raise ValueError("Mode and unique fluid list required")
    if spec.get("objective", {}).get("absolute_floor") and any(
        not math.isfinite(v) or v <= 0 for v in spec["objective"]["absolute_floor"].values()
    ):
        raise ValueError("各性质绝对尺度下限必须为正有限数")
    if not set(spec["fit_properties"]).issubset(SUPPORTED):
        raise ValueError("Unsupported fitting property")
    if not set(spec["diagnostic_properties"]).issubset(SUPPORTED):
        raise ValueError("Unsupported diagnostic property")
    n = {"PR_soave_exponential_correction": 3, "standard_PR": 0}.get(spec["model"], len(spec.get("parameter_names", [])))
    for key in ("initial", "lower", "upper"):
        if len(spec[key]) != n or not np.isfinite(spec[key]).all():
            raise ValueError("Parameter array length mismatch or nonfinite value")
    if not np.all(np.array(spec["lower"]) < spec["initial"]) or not np.all(np.array(spec["initial"]) < spec["upper"]):
        raise ValueError("Initial parameters must be strictly inside bounds")
    if not spec["fit_properties"] or set(spec["fit_properties"]) & set(spec["diagnostic_properties"]):
        raise ValueError("请选择拟合性质，诊断性质必须另外指定")
    cap = spec["max_points_per_fluid_property"]
    if not math.isfinite(spec["relative_error_floor"]) or spec["relative_error_floor"] <= 0 or (cap is not None and (type(cap) != int or cap < 1)):
        raise ValueError("误差尺度需为正，样本上限需为正整数或全量")
    if type(spec["max_nfev"]) != int or spec["max_nfev"] < 1 or type(spec.get("starts", 1)) != int or not 1 <= spec.get("starts", 1) <= 32:
        raise ValueError("迭代预算须为正整数，起点数范围为 1–32")


def select_points(raw, spec, exclusion_log=None, sampling_audit=None):
    selected, omitted = [], Counter()
    fluid_set = set(spec["fluids"])
    wanted = set(spec["fit_properties"]) | set(spec["diagnostic_properties"])
    for p in raw:
        if p["fluid"] not in fluid_set or p["property"] not in wanted:
            continue
        reason = filter_reason(p, spec.get("selection", {}))
        if reason:
            pass
        elif p["duplicate_like"]:
            reason = "duplicate_like"
        elif p["property"] not in SUPPORTED:
            reason = "unsupported_observation_operator"
        elif p["property"] in ("rho_mass", "rho_molar", "cv", "cp", "speed_sound") and p["p_input"] is None and p.get("rho_input") is None:
            reason = "missing_pressure"
        elif not spec.get("partition_path") and p["property"] in ("p_sat", "rho_sat_l", "rho_sat_l_molar") and p["T"] >= fluid_info(p["fluid"])["Tc"]:
            reason = "at_or_above_Tc"
        if reason:
            omitted[reason] += 1
            if exclusion_log is not None:
                exclusion_log.append([p["fluid"],p["id"],p["property"],reason,p["doi"],p.get("experiment_id")])
        else:
            selected.append(p)
    # Deterministic, evenly spread subsampling by property and source.
    limit = spec["max_points_per_fluid_property"]
    rule = ("frozen_partition" if spec.get("partition_path") else "all_eligible" if limit is None else
            "balanced_exact" if spec.get("sampling") == "balanced_exact" else "legacy_source_ceil")
    if sampling_audit is not None:
        available = defaultdict(Counter)
        for point in selected:
            available[point["fluid"], point["property"]][point["doi"]] += 1
        sampling_audit.update(rule=rule, requested_limit=limit, groups=[])
        for fluid in spec["fluids"]:
            for prop in sorted(wanted):
                sources = available[fluid, prop]
                sampling_audit["groups"].append(dict(fluid=fluid, property=prop, eligible=sum(sources.values()),
                                                     sources=len(sources)))
    if rule in ("frozen_partition", "all_eligible"):
        record_sampling_counts(sampling_audit, selected)
        return selected, dict(omitted)
    groups = defaultdict(list)
    for p in selected:
        groups[(p["fluid"], p["property"], p["doi"])].append(p)
    bounded = []
    for fluid, prop in sorted(set((f, q) for f, q, _ in groups)):
        by_source = [groups[key] for key in sorted(groups) if key[:2] == (fluid, prop)]
        if rule == "legacy_source_ceil":
            cap = max(1, math.ceil(limit/len(by_source)))
            for group in by_source:
                group.sort(key=lambda p: (p["T"], p.get("p_input") or 0, p["id"]))
                idx = np.linspace(0, len(group)-1, min(cap,len(group)), dtype=int)
                bounded.extend(group[int(i)] for i in idx)
                if len(group)>cap: omitted["deterministic_point_limit"] += len(group)-cap
            continue
        if len(by_source)>limit:
            raise ValueError(f"{fluid} {prop} 的样本上限小于来源数，无法覆盖每个来源")
        quotas = [0]*len(by_source)
        remaining = min(limit, sum(map(len,by_source)))
        while remaining:
            for j, group in enumerate(by_source):
                if remaining and quotas[j] < len(group):
                    quotas[j] += 1
                    remaining -= 1
        for group, cap in zip(by_source, quotas):
            group.sort(key=lambda p: (p["T"], p.get("rho_input") or p.get("p_input") or 0, p["id"]))
            idx = np.linspace(0, len(group)-1, cap, dtype=int)
            bounded.extend(group[int(i)] for i in idx)
            if len(group)>cap: omitted["deterministic_point_limit"] += len(group)-cap
    if exclusion_log is not None:
        retained = {(p["fluid"],p["id"]) for p in bounded}
        exclusion_log.extend([p["fluid"],p["id"],p["property"],"deterministic_point_limit",p["doi"],p.get("experiment_id")]
                             for p in selected if (p["fluid"],p["id"]) not in retained)
    record_sampling_counts(sampling_audit, bounded)
    return bounded, dict(omitted)


def record_sampling_counts(audit, points):
    if audit is None:
        return
    selected = Counter((point["fluid"], point["property"]) for point in points)
    limit = audit["requested_limit"]
    effective = audit["rule"] in ("balanced_exact", "legacy_source_ceil")
    for group in audit["groups"]:
        count = selected[group["fluid"], group["property"]]
        group.update(selected=count, removed=group["eligible"]-count,
                     above_requested_limit=bool(effective and count > limit))


def split_points(points, spec):
    out = {}
    assigned = None
    if spec.get("partition_path"):
        assigned = {}
        with Path(spec["partition_path"]).open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["fluid"], row["id"])
                if key in assigned or row["partition"] not in set(PARTS)-{"diagnostic"}:
                    raise ValueError(f"划分表存在重复 ID 或无效分区：{key}")
                assigned[key] = row["partition"]
        eligible = [(p["fluid"],p["id"]) for p in points if p["property"] in spec["fit_properties"]]
        if len(set(eligible)) != len(eligible) or set(eligible) != set(assigned):
            raise ValueError(f"冻结划分表 ID 不匹配：缺少 {sorted(set(eligible)-assigned.keys())[:5]}，多余 {sorted(assigned.keys()-set(eligible))[:5]}")
    strategy = spec.get("split", "source_holdout_if_possible_else_temperature_block")
    by_fluid = defaultdict(list)
    for point in points:
        by_fluid[point["fluid"]].append(point)
    holdout = set(spec.get("holdout_sources", []))
    if strategy=="group_holdout":
        unit=spec["group_holdout"]["unit"]
        holdout_groups=set(spec["group_holdout"]["groups"])
        fit_rows=[p for p in points if p["property"] in spec["fit_properties"]]
        keys={group_for(p,unit) for p in fit_rows}
        if None in keys or not holdout_groups or not holdout_groups<keys:
            raise ValueError("整组留出要求完整分组键、至少一个训练组和一个测试组")
    design = spec.get("research_design", {})
    heldout = set(design.get("heldout_fluids", spec.get("holdout_fluids", [])))
    calibration_fluids = set(design.get("calibration_fluids", []))
    if assigned is None and strategy == "global_source_holdout" and not holdout:
        sources = sorted({p["doi"] for p in points if p["property"] in spec["fit_properties"]})
        if len(sources) < 2:
            raise ValueError("全局来源留出至少需要两个来源，或显式指定留出来源")
        holdout = {sources[-1]}
    for fluid in spec["fluids"]:
        rows = by_fluid[fluid]
        fit = [p for p in rows if p["property"] in spec["fit_properties"]]
        diagnostic = [p for p in rows if p["property"] in spec["diagnostic_properties"]]
        sources = sorted(set(p["doi"] for p in fit))
        validation = []
        external = []
        calibration = []
        if assigned is not None:
            blocks = defaultdict(list)
            states = {}
            for p in fit:
                part = assigned[(fluid,p["id"])]
                state = (p["doi"],p["T"],p.get("p_input"),p.get("rho_input"),p.get("phase"))
                if states.setdefault(state,part) != part:
                    raise ValueError(f"同一来源的同一状态被分到两组：{state}")
                blocks[part].append(p)
            train, validation, test = blocks["train"], blocks["validation"], blocks["test"]
            external = blocks["external"]
            calibration = blocks["calibration"]
            if fluid in heldout and train:
                raise ValueError(f"迁移留出泄漏：{fluid} 在冻结表中包含训练观测 {train[0]['id']}")
            if bool(calibration) != (fluid in calibration_fluids) or calibration and not (test or external):
                raise ValueError(f"校准分区与声明不一致或缺少独立评估：{fluid}")
            rule = "explicit_observation_manifest"
        elif not fit or strategy == "train_only":
            train, test, rule = fit, [], "train_only"
        elif strategy in {"fluid_holdout", "family_holdout"}:
            train, test = ([], fit) if fluid in heldout else (fit, [])
            rule = strategy
        elif strategy == "global_source_holdout":
            train = [p for p in fit if p["doi"] not in holdout]
            test = [p for p in fit if p["doi"] in holdout]
            rule = strategy
        elif strategy == "group_holdout":
            train = [p for p in fit if group_for(p,unit) not in holdout_groups]
            test = [p for p in fit if group_for(p,unit) in holdout_groups]
            rule = f"group_holdout:{unit}"
        elif len(sources) >= 2 and strategy != "temperature_block":
            test_source = sources[-1]
            train = [p for p in fit if p["doi"] != test_source]
            test = [p for p in fit if p["doi"] == test_source]
            rule = f"source_holdout:{test_source}"
        elif strategy == "within_fluid_source_holdout":
            train, test, rule = fit, [], "single_source_train_only"
        else:
            temperatures = sorted(set(p["T"] for p in fit))
            if len(temperatures) < 2:
                train, test, rule = fit, [], "single_temperature_train_only"
            else:
                cutoff = temperatures[max(1, min(len(temperatures)-1, int(len(temperatures)*.8)))]
                train = [p for p in fit if p["T"] < cutoff]
                test = [p for p in fit if p["T"] >= cutoff]
                rule = "upper_temperature_block; same source, not independent source validation"
        out[fluid] = dict(train=train, calibration=calibration, validation=validation, test=test, external=external, diagnostic=diagnostic, rule=rule)
    return out


@lru_cache(maxsize=65536)
def cv0(T, fluid):
    s = CP.AbstractState("HEOS", fluid)
    s.update(CP.DmolarT_INPUTS, 1e-6, T)
    return s.cp0molar()-R


class CustomModel:
    def __init__(self, fluid, coefs, spec):
        card = copy.deepcopy(spec.get("equation") or json.loads(Path(spec["equation_path"]).read_text(encoding="utf-8")))
        if card.get("kind") not in ("pvt", "helmholtz"):
            raise ValueError("Custom EOS must be PVT or Helmholtz")
        card.setdefault("fluid_parameters", {}).setdefault(fluid, {}).update(dict(zip(spec["parameter_names"], map(float, coefs))))
        self.model = UserEOS(card, fluid, compute_structure_diagnostics=False)
        self.virial_b2 = card.get("virial_b2_expression")
        self.M = fluid_info(fluid)["M"]
        self.rhoc = CP.PropsSI("rhomolar_critical", fluid)
        self.saturation = lru_cache(maxsize=2048)(lambda T: v4_saturation(self.model, T, (0.1*self.rhoc, 2*self.rhoc)))

    def predict(self, point, cv0=None):
        T, prop = point["T"], point["property"]
        if prop == "B2":
            if not self.virial_b2:
                raise ModelFailure("missing B2 dilute-limit expression")
            if not self.model.domain["T"][0] <= T <= self.model.domain["T"][1]:
                raise ModelFailure("outside configured T domain")
            return float(card_expression(self.virial_b2, {"T": T}, self.model.parameters))
        if point.get("rho_input") is not None:
            rho = point["rho_input"]
            if not self.model.inside(T, rho):
                raise ModelFailure("outside configured T,rho domain")
            return self.model.p(T, rho) if prop == "p" else self.model.properties(T, rho)[prop]
        if prop in ("p_sat", "rho_sat_l", "rho_sat_l_molar"):
            co = self.saturation(T)
            if prop == "p_sat":
                return co["p_sat"]
            return co["rho_l"]*(self.M if prop == "rho_sat_l" else 1)
        phase = point["phase"]
        branch = "liquid" if phase == "Liquid" else "gas" if phase in ("Gas", "Vapor") else "stable"
        rho = self.model.density(T, point["p_input"], branch=branch, grid=160)["rho"]
        if prop == "rho_mass":
            return rho*self.M
        if prop == "rho_molar":
            return rho
        properties = self.model.properties(T, rho)
        if prop not in properties:
            raise ModelFailure(f"custom EOS does not provide {prop}")
        return properties[prop]


def model_factory(fluid, coefs, spec):
    if spec["model"] == "user_expression":
        return CustomModel(fluid, coefs, spec)
    return PR(fluid_info(fluid), [0, 0, 0] if spec["model"] == "standard_PR" else coefs)


def prediction_attempt(model, point):
    if isinstance(model, str):
        return None, model, "not_evaluated"
    try:
        value = model.predict(point, cv0(point["T"], point["fluid"]) if isinstance(model, PR) and point["property"] in ("cv", "cp", "speed_sound") else None)
        if not math.isfinite(value):
            return None, "ModelFailure:nonpositive or nonfinite prediction", "nonfinite_value"
        status = "physical_nonpositive" if value <= 0 and point["property"] != "B2" else "ok"
        return float(value), status, "finite_value_computed"
    except (ModelFailure, ValueError, KeyError, ArithmeticError) as exc:
        return None, f"{type(exc).__name__}:{exc}", "solver_failure"


def safe_predict(model, point):
    attempted, status, _ = prediction_attempt(model, point)
    return attempted if status == "ok" else None, status


def point_scale(p, spec):
    # Expanded uncertainty from ThermoML is recorded but is not assumed 1 sigma.
    floor = max(spec["relative_error_floor"]*abs(p["reference"]), spec.get("objective", {}).get("absolute_floor", {}).get(p["property"], 1e-30))
    reported = p.get("uncertainty")
    if spec.get("objective", {}).get("use_reported_uncertainty", True) and isinstance(reported, (int, float)):
        return max(floor, reported)
    return floor


def residual(coefs, groups, spec, fit_fluid=None, count_failures=False):
    answer = []
    failures = 0
    for fluid in ([fit_fluid] if fit_fluid else spec["fluids"]):
        if not groups[fluid]["train"]:
            continue
        if "batch_frame" in groups[fluid]:
            batch = groups[fluid]["batch"]
            values = batch.values(groups[fluid]["batch_frame"], coefs[0])
            bad = ~np.isfinite(values)
            failures += int(bad.sum())
            answer.extend(np.where(bad, 1e4, (values-groups[fluid]["targets"])/groups[fluid]["scales"])
                          * groups[fluid]["weights"])
            continue
        try:
            model = model_factory(fluid, coefs, spec)
        except (ValueError, ArithmeticError):
            answer.extend([1e4]*len(groups[fluid]["train"]))
            failures += len(groups[fluid]["train"])
            continue
        for p in groups[fluid]["train"]:
            val, status = safe_predict(model, p)
            failures += status != "ok"
            answer.append(((val-p["reference"])/point_scale(p, spec) if status == "ok" else 1e4)*p.get("sqrt_weight", 1))
    values = np.asarray(answer)
    return (values, failures) if count_failures else values


def evaluate(model, points, spec, partition, batch_result=None):
    records = []
    for index, p in enumerate(points):
        if batch_result is None or p.get("eligibility_reason"):
            attempted, status, solver_status = prediction_attempt(model, p)
        else:
            values, pressure_attempts = batch_result
            if math.isfinite(value := values[index]):
                attempted, status, solver_status = float(value), "ok", "finite_value_computed"
            elif math.isfinite(value := pressure_attempts[index]) and value <= 0:
                attempted, status, solver_status = float(value), "physical_nonpositive", "finite_value_computed"
            else:
                attempted, status, solver_status = None, "batch_solver_failure", "no_finite_accepted_value"
        physical = {"ok":"eligible_for_selected_accuracy_operator",
                    "physical_nonpositive":"nonpositive_for_positive_property_evaluation"}.get(status, "not_established")
        criterion = "finite_signed_value" if p["property"] == "B2" else "finite_strictly_positive_value"
        records.append({"partition": partition, "id": p["id"], "fluid": p["fluid"], "doi": p["doi"],
                        "release_id": spec.get("release_id", spec.get("data_source", "experimental")),
                        "unit": UNITS[p["property"]], "data_kind": p.get("data_kind", spec.get("data_source", "experimental")),
                        "quality_flag": p.get("quality_flag"), "experiment_id": p.get("experiment_id"),
                        **{field:p.get(field) for field in PROVENANCE_FIELDS},
                        "model": "standard_PR" if partition == "standard_PR_test" else spec["model"],
                        "property": p["property"], "T": p["T"], "p_input": p["p_input"],
                        "rho_input": p.get("rho_input"), "layer": p.get("layer", spec.get("data_source", "experimental")),
                        "phase": p["phase"], "reference": p["reference"], "uncertainty": p["uncertainty"],
                        "scale": point_scale(p, spec), "sqrt_weight": p.get("sqrt_weight"),
                        "predicted": attempted if status == "ok" else None,
                        "attempted_prediction": attempted, "solver_status": solver_status,
                        "physical_eligibility": physical, "eligibility_criterion": criterion,
                        "status": status, "failure_reason": "" if status=="ok" else status})
    return records


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r["partition"], r["fluid"], r["property"])].append(r)
    output = []
    for (partition, fluid, prop), rows in sorted(groups.items()):
        valid = [r for r in rows if r["status"] == "ok"]
        e = np.array([r["predicted"]-r["reference"] for r in valid])
        z = np.array([(r["predicted"]-r["reference"])/r["scale"] for r in valid])
        output.append({"partition": partition, "fluid": fluid, "property": prop,
                       "planned": len(rows), "valid": len(valid), "failures": dict(Counter(r["status"] for r in rows if r["status"] != "ok")),
                       "bias": float(e.mean()) if len(e) else None,
                       "rmse": float(np.sqrt(np.mean(e*e))) if len(e) else None,
                       "standardized_rmse": float(np.sqrt(np.mean(z*z))) if len(z) else None})
    return output



def main():
    started = time.perf_counter()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, help="JSON fitting or fixed-evaluation protocol")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--catalog", action="store_true", help="Print pure-fluid coverage catalog")
    ap.add_argument("--evidence-catalogue", action="store_true", help="Print shared versioned property/data evidence")
    ap.add_argument("--preview", action="store_true", help="Show selection, partitions and eligibility without fitting")
    ap.add_argument("--checkpoint", type=Path, help="Resume completed fluid evaluation blocks in this folder")
    ap.add_argument("--expected-preview", help="Require the exact reviewed protocol/data fingerprint")
    ap.add_argument("--handoff", type=Path, help="Review a fitted run directory or its run_manifest.json")
    ap.add_argument("--prediction-mode", choices=("existing","recompute"), default="existing")
    ap.add_argument("--comparison-run", action="append", type=Path, default=[])
    ap.add_argument("--review-workers", type=int, choices=range(1,9), default=1)
    args = ap.parse_args()
    if args.evidence_catalogue:
        path=RELEASES.parent/"property_evidence_v2.json"
        if not path.is_file():
            ap.error("Provide a local property evidence index or use analysis --catalogue.")
        print(path.read_text(encoding="utf8"))
        return
    if args.handoff:
        run = args.handoff.resolve()
        if run.name == "run_manifest.json":
            run = run.parent
        output = (args.output or HERE/"reviews"/uuid.uuid4().hex[:12]).resolve()
        command = [sys.executable,"-X","utf8","-B",str(V4/"engine.py"),"--fit-run",str(run),
                   "--prediction-mode",args.prediction_mode,"--output",str(output)]
        for comparison in args.comparison_run:
            command.extend(["--comparison-run",str(comparison.resolve())])
        subprocess.run(command, check=True, cwd=V4,
                       env={**os.environ,"PR_EOS_REVIEW_WORKERS":str(args.review_workers)})
        print(output)
        return
    if args.catalog:
        print(json.dumps(catalog(parse()[0]), ensure_ascii=False))
        return
    if args.protocol is None:
        ap.error("Use --protocol for fitting or --handoff for review.")
    code_fingerprints = {name: digest(HERE/name) for name in ("system.py", "eos.py", "data_access.py", "report_view.py", "archive_data.py", "research_fit.py", "equation_view.py", "expanded.py", "fit_protocol.py", "dipole_batch.py", "dipole_batch_solver.py","observation_provenance.py","research_audit.py")}
    spec = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
    if spec.get("fluid_families"):
        spec["fluids"] = list(dict.fromkeys([*spec.get("fluids", []),
                                           *(fluid for members in spec["fluid_families"].values() for fluid in members)]))
    spec.setdefault("parameter_names", [])
    strategy = spec.get("split", "source_holdout_if_possible_else_temperature_block")
    if strategy not in {"explicit_observation_manifest", "source_holdout_if_possible_else_temperature_block",
                        "global_source_holdout", "within_fluid_source_holdout", "temperature_block", "fluid_holdout", "family_holdout", "group_holdout", "train_only"}:
        raise ValueError(f"未知划分策略：{strategy}")
    if strategy == "explicit_observation_manifest" and not spec.get("partition_path"):
        raise ValueError("冻结划分策略要求 partition_path")
    if strategy == "fluid_holdout" and not spec.get("holdout_fluids"):
        raise ValueError("整流体留出要求 holdout_fluids")
    if spec.get("expected_inputs"):
        for name, expected in spec["expected_inputs"].items():
            if digest(args.protocol.parent / name) != expected:
                raise ValueError(f"冻结输入指纹不一致：{name}")
    if spec.get("partition_path"):
        spec["partition_path"] = str((args.protocol.parent/Path(spec["partition_path"])).resolve())
    viewed=set()
    if spec.get("viewed_observations_path"):
        viewed_path=(args.protocol.parent/Path(spec["viewed_observations_path"])).resolve()
        spec["viewed_observations_path"]=str(viewed_path)
        with viewed_path.open(encoding="utf-8-sig",newline="") as stream:
            viewed={(row["fluid"],row["id"]) for row in csv.DictReader(stream)}
    if spec.get("model") == "user_expression":
        eq = Path(spec["equation_path"])
        spec["equation_path"] = str((eq if eq.is_absolute() else args.protocol.parent/eq).resolve())
    validate(spec)
    if "B2" in spec["fit_properties"] and not spec.get("objective", {}).get("absolute_floor", {}).get("B2"):
        raise ValueError("拟合 B2 必须声明 objective.absolute_floor.B2（m³/mol）")
    names = PR_PARAMETERS if spec["model"] == "PR_soave_exponential_correction" else spec["parameter_names"]
    if spec.get("parameter_scopes") and (set(spec["parameter_scopes"]) != set(names)
            or set(spec["parameter_scopes"].values()) - {"shared", "independent"}):
        raise ValueError("parameter_scopes 必须为每个待估参数指定 shared 或 independent")
    if spec["model"] == "user_expression":
        spec["equation"] = json.loads(Path(spec["equation_path"]).read_text(encoding="utf-8"))
    design = spec["research_design"] = configure_research_scope(spec, names)
    validate_ranges({k:v for k,v in spec.get("selection", {}).items() if k in {"T","p_input","rho_input"}})
    validate_ranges(design.get("state_ranges", {}))
    if design["heldout_fluids"] and not spec.get("partition_path") and strategy not in {"family_holdout","fluid_holdout"}:
        raise ValueError("声明了留出流体时需使用流体或流体族留出，或提供冻结分组")
    data_source = spec.get("data_source", "experimental")
    if data_source == "csv":
        path = Path(spec["csv_path"])
        spec["csv_path"] = str((path if path.is_absolute() else args.protocol.parent/path).resolve())
        raw, sources, parse_reject = load_csv(spec["csv_path"])
    elif data_source == "reference":
        if spec.get("collection") == "heos_multiphase":
            raw, sources, parse_reject = read_collection("heos_multiphase", spec["fluids"])
        else:
            raw, sources, parse_reject = reference_grid(spec)
    elif data_source == "v4_archive":
        raw, sources, parse_reject = load_archive(spec)
    elif data_source == "expanded":
        if spec["collection"] == "heos_multiphase":
            raise ValueError("HEOS 多相区网格须在 reference 计算参考入口使用")
        raw, sources, parse_reject = read_collection(spec["collection"], spec["fluids"])
    else:
        raw, sources, parse_reject = parse()
    spec.setdefault("release_id", COLLECTIONS[spec["collection"]][1] if spec.get("collection") in COLLECTIONS
                    else "csv-" + sources[0]["sha256"][:16] if data_source == "csv" else data_source)
    exclusions = []
    sampling_audit = {}
    points, selection_reject = select_points(raw, spec, exclusions, sampling_audit)
    if not points:
        raise ValueError(f'{spec["release_id"]} 没有符合条件的观测')
    if data_source=="expanded":
        sources.extend(enrich_archive(points,RELEASES))
    registry=spec.get("group_registry",{})
    for p in points:
        if source_family:=registry.get("source_families",{}).get(p["doi"]):
            p["source_family"]=source_family
        if batch:=registry.get("batches_by_observation",{}).get(p["id"]):
            p["experiment_batch"]=batch
    if viewed:
        sources.append(dict(path=str(viewed_path),sha256=digest(viewed_path)))
        for p in points:
            p["previously_viewed"]=(p["fluid"],p["id"]) in viewed
    groups = split_points(points, spec)
    equation = spec.get("equation", {})
    batch_solver = spec.get("solver") == "pr_dipole_batch"
    if batch_solver:
        from dipole_batch import DipoleBatch, signature, SUPPORTED_SIGNATURE
        if (signature(equation) != SUPPORTED_SIGNATURE or spec["parameter_names"] != ["lam"]
                or set(equation) & {"domain","domains","alpha_0","T_red","rho_red"}
                or any(set(values) != {"q"} for values in equation["fluid_parameters"].values())
                or any(not math.isfinite(values["q"]) for values in equation["fluid_parameters"].values())
                or set(equation.get("required_parameters", ())) != {"lam","q","b"}
                or set(equation.get("parameters", {}))-{"lam"}):
            raise ValueError("当前方程卡不适用 PR 偶极批量求解器，请选择标量路径")
    missing = {}
    without_observations = {fluid for fluid, group in groups.items() if not any(group[part] for part in PARTS)}
    inactive = {}
    descriptors = equation.get("descriptor_metadata", {})
    unsupported = {"cv","cp","speed_sound","p_sat","rho_sat_l","rho_sat_l_molar"} if (
        equation.get("kind") == "pvt" and not equation.get("residual_expression")
        and equation.get("closure") != "integrate_ideal_limit") else set()
    domains = {}
    for fluid in spec["fluids"]:
        if fluid in without_observations:
            inactive[fluid] = set()
            continue
        if batch_solver:
            fluid_info(fluid)
            if fluid not in equation["fluid_parameters"]:
                missing[fluid] = "missing_descriptor"
        else:
            try:
                model = model_factory(fluid, spec["initial"], spec)
                if isinstance(model, CustomModel) and (equation.get("domain") or equation.get("domains")):
                    domains[fluid] = model.model.domain
            except ValueError as exc:
                if not str(exc).startswith("Missing parameters for "):
                    raise
                missing[fluid] = "missing_descriptor"
        values = equation.get("fluid_parameters", {}).get(fluid, {})
        inactive[fluid] = {name for name, descriptor in equation.get("zero_disables", {}).items()
                           if values.get(descriptor) == 0}
    for point in points:
        domain = domains.get(point["fluid"])
        if point["property"] in unsupported:
            point["eligibility_reason"] = "missing_residual_closure"
        elif point["property"] == "B2" and spec["model"]=="user_expression" and not equation.get("virial_b2_expression"):
            point["eligibility_reason"] = "missing_dilute_limit"
        elif domain and any(value is not None and not domain[axis][0] <= value <= domain[axis][1]
                            for axis, value in (("T", point["T"]), ("rho", point.get("rho_input")))):
            point["eligibility_reason"] = "outside_domain"
    partition_overlap = overlap(groups)
    active_groups = {f: dict(g, train=[p for p in g["train"] if not p.get("eligibility_reason")]
                             if f not in missing and (not spec["initial"] or len(inactive[f]) < len(spec["initial"])) else [])
                     for f, g in groups.items()}
    for fluid, group in active_groups.items():
        group["calibration"] = [p for p in group["calibration"] if fluid not in missing and not p.get("eligibility_reason")]
    configure_objective(active_groups, spec)
    calibration_groups = {fluid: dict(group, train=group["calibration"]) for fluid, group in active_groups.items()}
    configure_objective(calibration_groups, spec)
    batches = {}
    if batch_solver:
        for fluid, group in active_groups.items():
            if fluid in missing or fluid in without_observations:
                continue
            pr = PR(fluid_info(fluid), [0, 0, 0])
            batch = DipoleBatch(fluid, (pr.f["Tc"], pr.b, pr.f["M"], pr.k), equation["fluid_parameters"][fluid]["q"], cv0)
            batches[fluid] = group["batch"] = batch
            if rows := group["train"]:
                group.update(batch_frame=batch.prepare(rows), targets=np.array([p["reference"] for p in rows]),
                             scales=np.array([point_scale(p, spec) for p in rows]),
                             weights=np.array([p["sqrt_weight"] for p in rows]))
    fingerprint = hashlib.sha256(json.dumps({
        "protocol":spec, "code":code_fingerprints, "inputs":sources,
        "partition_sha256":digest(spec["partition_path"]) if spec.get("partition_path") else None,
        "selection":[(p["fluid"],p["id"],part) for g in groups.values() for part in PARTS for p in g[part]],
    }, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if args.expected_preview and fingerprint != args.expected_preview:
        raise ValueError("协议、数据、代码或分组与预览时不同，请重新预览")
    weights_by_family = defaultdict(Counter)
    operator_coverage = defaultdict(lambda: defaultdict(Counter))
    for point in points:
        status = missing.get(point["fluid"]) or point.get("eligibility_reason", "eligible")
        operator_coverage[point["fluid"]][point["property"]].update(["planned", status])
    for fluid, group in active_groups.items():
        family = design["family_by_fluid"].get(fluid, "未分族")
        for point in group["train"]:
            weights_by_family[family].update(points=1,total_weight=point["sqrt_weight"]**2)
    audit = coverage_audit(raw,groups,active_groups,design,missing,spec,lambda f:fluid_info(f)["Tc"])
    cv_options = spec.get("cross_validation")
    cv_folds = []
    if cv_options:
        if spec["mode"]!="shared" or spec.get("parameter_scopes") or not spec["initial"] or batch_solver:
            raise ValueError("分组交叉验证当前使用共享待估参数和标量求解器")
        cv_folds=grouped_folds([p for g in active_groups.values() for p in g["train"]],
                              cv_options["unit"],cv_options["folds"],design["family_by_fluid"],spec.get("seed",12345))
    preview = dict(release_id=spec["release_id"], published_rows=len(raw), selected=len(points), sampling=sampling_audit,
                   coverage_audit=audit, cross_validation_fold_sizes=list(map(len,cv_folds)),
                   previously_viewed_counts={part:sum(bool(p.get("previously_viewed")) for g in groups.values() for p in g[part])
                                             for part in PARTS} if viewed else None,
                   research_design=design, research_fingerprint=fingerprint,
                   family_coverage=family_coverage(raw,groups,active_groups,design,missing,spec),
                   operator_coverage=operator_coverage,
                   training_weights_by_family=weights_by_family,
                   training_weights={f:dict(family=design["family_by_fluid"].get(f),
                                            points=len(g["train"]), total_weight=sum(p["sqrt_weight"]**2 for p in g["train"]))
                                     for f,g in active_groups.items()},
                   selection_rejections=selection_reject, overlap=partition_overlap, missing_descriptors=missing,
                   model_exclusions=dict(Counter(missing.get(p["fluid"]) or p["eligibility_reason"]
                                                 for p in points if p["fluid"] in missing or p.get("eligibility_reason"))),
                   degrees_of_freedom=len(spec["initial"]), partition_counts={
                       f: dict(rule=g["rule"], **{k: len(v) for k,v in g.items() if k!="rule"},
                               by_property={prop: {part: sum(p["property"]==prop for p in g[part])
                                                   for part in PARTS}
                                            for prop in sorted({p["property"] for k, v in g.items() if k!="rule" for p in v})})
                       for f,g in groups.items()},
                   objective={prop: dict(unit=UNITS[prop], points=len(rows), total_weight=sum(p["sqrt_weight"]**2 for p in rows))
                              for prop in spec["fit_properties"] if (rows := [p for g in active_groups.values()
                                                                             for p in g["train"] if p["property"]==prop])})
    preparation = time.perf_counter()-started
    if args.preview:
        print(json.dumps(preview, ensure_ascii=False))
        return
    checkpoint_signature = None
    if args.checkpoint:
        args.checkpoint.mkdir(parents=True, exist_ok=True)
        checkpoint_signature = hashlib.sha256(json.dumps({
            "protocol": spec, "sources": sources, "code": code_fingerprints,
            "observations": [(p["fluid"], p["id"], part) for f in groups.values()
                             for part, rows in f.items() if part != "rule" for p in rows],
            "environment": (sys.version, platform.platform(), np.__version__, scipy.__version__,
                            CP.get_global_param_string("version")),
        }, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        marker = args.checkpoint / "signature.txt"
        try:
            with marker.open("x", encoding="ascii") as stream:
                stream.write(checkpoint_signature)
        except FileExistsError:
            if marker.read_text(encoding="ascii") != checkpoint_signature:
                raise ValueError("检查点与当前协议、分组、数据、代码或环境指纹不一致")
    operation = "固定参数评价" if not spec["initial"] else "开始训练"
    print(f"已预检 {len(points)} 条观测，{operation}", file=sys.stderr, flush=True)
    fits = {}
    if spec.get("parameter_scopes"):
        fits = optimize_mixed(residual, active_groups, spec, names, inactive)
    elif spec["mode"] == "shared" and spec["initial"] and any(g["train"] for g in active_groups.values()):
        fit = optimize(residual, active_groups, spec)
        for fluid in spec["fluids"]:
            fits[fluid] = fit
    elif spec["mode"] == "independent" and spec["initial"]:
        for fluid in spec["fluids"]:
            if active_groups[fluid]["train"]:
                fits[fluid] = optimize(residual, active_groups, spec, fluid)
    for fluid in design["calibration_fluids"]:
        if calibration_groups[fluid]["train"]:
            fits[fluid] = optimize(residual, calibration_groups, spec, fluid)
    profile = []
    if "parameter_profile" in spec:
        grid=spec["parameter_profile"]
        if len(names)!=1 or spec["mode"]!="shared" or spec.get("parameter_scopes") or not fits or not (2<=len(grid)<=40):
            raise ValueError("训练剖面要求一个共享参数、已有训练拟合和 2–40 个网格值")
        for value in grid:
            if not math.isfinite(value) or not spec["lower"][0]<=value<=spec["upper"][0]:
                raise ValueError(f"训练剖面超出参数边界：{value}")
            errors,failures=residual([value],active_groups,spec,count_failures=True)
            profile.append(dict(parameter=names[0],value=value,weighted_sse=float(errors@errors),
                                training_count=len(errors),failed=failures))
    cv_results = []
    for i, fold in enumerate(cv_folds,1):
        held = {(p["fluid"],p["id"]) for p in fold}
        training = {f:dict(g,train=[dict(p) for p in g["train"] if (p["fluid"],p["id"]) not in held])
                    for f,g in active_groups.items()}
        configure_objective(training,spec)
        estimated,diag = optimize(residual,training,spec)
        scores = defaultdict(list)
        failures = 0
        by_fluid = defaultdict(list)
        for point in fold:
            by_fluid[point["fluid"]].append(point)
        for fluid, rows in by_fluid.items():
            model = model_factory(fluid,estimated.x,spec) if all(diag["identifiable"]) else "parameter_unestimable"
            for p in rows:
                value,status = safe_predict(model,p)
                if status!="ok":
                    failures += 1
                    continue
                label = design["family_by_fluid"].get(fluid,fluid) if cv_options.get("balance")=="family" else fluid
                scores[label,p["property"]].append(abs(value-p["reference"])/point_scale(p,spec))
        cv_results.append(dict(fold=i,count=len(fold),failed=failures,training_count=sum(len(g["train"]) for g in training.values()),
                               grouped_scaled_MAE_by_property={prop:float(np.mean([np.mean(v) for (_,q),v in scores.items() if q==prop]))
                                                              for prop in {q for _,q in scores}},
                               heldout_keys=sorted(held)))
    optimized = time.perf_counter()
    records = []
    fit_info = {}
    for fluid in spec["fluids"]:
        fit, diagnostics = fits.get(fluid, (None, {}))
        estimates = {name: float(value) for name,value,ok in zip(names, fit.x, diagnostics["identifiable"]) if ok} if fit is not None else {}
        can_predict = set(names) <= estimates.keys() | inactive[fluid]
        unavailable = ("no_observations" if fluid in without_observations else missing.get(fluid)
                       or (None if can_predict else "parameter_unestimable"))
        batch = batches.get(fluid)
        if unavailable:
            model, resolved = unavailable, {}
        elif batch:
            pr = PR(fluid_info(fluid), [0, 0, 0])
            rhoc = CP.PropsSI("rhomolar_critical",fluid)
            model = None
            resolved = dict(constants=dict(pr.f, R=R, rhoc=rhoc, b=pr.b, k=pr.k, ac=pr.ac,
                                           molar_mass=pr.f["M"], q=batch.q, lam=estimates.get("lam",0)),
                            reducing=dict(T_red=pr.f["Tc"],rho_red=rhoc),
                            domain=dict(T="T > 0 and Soave factor > 0",rho=[0,1/pr.b],rho_endpoints="open"))
            resolved["constants"].pop("name")
        else:
            model = model_factory(fluid, [estimates.get(name, 0) for name in names], spec)
            resolved = describe(model, spec)
        fixed = equation.get("fluid_parameters", {}).get(fluid, {})
        parameter_records = [dict(name=n, value=estimates.get(n), unit=equation.get("parameter_units", {}).get(n, "1"),
                                  scope=spec.get("parameter_scopes", {}).get(n, spec["mode"]),
                                  initial=spec["initial"][i], lower=spec["lower"][i], upper=spec["upper"][i],
                                  status="estimated" if n in estimates else "algebraically_inactive" if n in inactive[fluid] else "unestimable")
                             for i,n in enumerate(names)]
        local_descriptors = {**{n: {"unit": equation.get("parameter_units", {}).get(n, "未登记"),
                                   "source": equation.get("parameter_source", "equation.json")} for n in fixed},
                             **descriptors.get(fluid, {})}
        parameter_records.extend(dict(meta, name=n, value=fixed.get(n), scope="fixed",
                                      status="missing" if n not in fixed else "known_zero" if fixed[n]==0 else "known")
                                 for n, meta in local_descriptors.items())
        if spec["model"]!="user_expression" and not unavailable:
            parameter_records.extend(dict(name=name,value=model.f[name],unit=unit,scope="fixed",status="known",
                                          source="CoolProp pure-fluid constants",version=CP.get_global_param_string("version"))
                                     for name,unit in (("Tc","K"),("Pc","Pa"),("omega","1"),("M","kg/mol")))
        singular = np.linalg.svd(fit.jac, compute_uv=False).tolist() if fit is not None else []
        fit_info[fluid] = {"parameters": estimates, "parameter_records": parameter_records,
                           "estimate_status": unavailable or ("fixed" if not names else "estimated" if estimates else "zero_descriptor_degeneracy"),
                           "success": (unavailable in {None,"no_observations"}) and (fit is None or bool(fit.success)),
                           "message": str(fit.message) if fit is not None else unavailable or "fixed model",
                           "nfev": int(fit.nfev) if fit is not None else 0,
                           "cost": float(fit.cost) if fit is not None else None, "jacobian_singular_values": singular,
                           **diagnostics, "resolved_equation": resolved,
                           "split_rule": groups[fluid]["rule"], "train_ids": [p["id"] for p in active_groups[fluid]["train"]],
                           "calibration_ids": [p["id"] for p in active_groups[fluid]["calibration"]],
                           "transfer_role": "requires_calibration" if fluid in design["calibration_fluids"] else "held_out" if fluid in design["heldout_fluids"] else "development",
                           "test_ids": [p["id"] for p in groups[fluid]["test"]]}
        checkpoint = args.checkpoint / (hashlib.sha256(fluid.encode()).hexdigest()+".json") if args.checkpoint else None
        fluid_signature = hashlib.sha256(json.dumps([checkpoint_signature, estimates, unavailable],
                                                   sort_keys=True).encode()).hexdigest()
        if checkpoint and checkpoint.is_file():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved["signature"] != fluid_signature:
                raise ValueError(f"检查点的拟合参数已变化：{fluid}")
            records.extend(saved["records"])
            print(f"已恢复 {fluid}", file=sys.stderr, flush=True)
            continue
        first_record = len(records)
        for part in PARTS:
            rows = groups[fluid][part]
            batch = batches.get(fluid)
            batch_result = batch.values(batch.prepare(rows), estimates.get("lam", 0), capture_pressure=True) if batch and rows and not unavailable else None
            records.extend(evaluate(model, rows, spec, part, batch_result))
        if spec["model"] != "standard_PR" and spec.get("baseline", True):
            baseline = PR(fluid_info(fluid), [0, 0, 0])
            baseline_points = [{k:v for k,v in p.items() if k != "eligibility_reason"} for p in groups[fluid]["test"]]
            records.extend(evaluate(baseline, baseline_points, spec, "standard_PR_test"))
        if checkpoint:
            save_checkpoint(checkpoint, fluid_signature, records[first_record:])
        print(f"已计算 {fluid}", file=sys.stderr, flush=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or HERE/"runs"/f"{timestamp}_{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    with (output/"predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (output/"partitions.csv").open("w",newline="",encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["fluid","id","partition"])
        writer.writerows((r["fluid"],r["id"],r["partition"]) for r in records if r["partition"] in set(PARTS)-{"diagnostic"})
    with (output/"selection_exclusions.csv").open("w",newline="",encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["release_id","fluid","id","property","reason","doi","experiment_id"])
        writer.writerows([spec["release_id"], *row] for row in exclusions)
    source_files = {s["path"]: s["sha256"] for s in sources}
    if spec.get("partition_path"):
        source_files[spec["partition_path"]] = digest(spec["partition_path"])
    train_contribution = defaultdict(Counter)
    for row in records:
        if row["partition"]=="train" and row["sqrt_weight"] is not None:
            entry=train_contribution[row["property"]]
            entry["points"]+=1
            value=(row["predicted"]-row["reference"])/row["scale"] if row["status"]=="ok" else 1e4
            entry["weighted_squared_residual"]+=(row["sqrt_weight"]*value)**2
            entry["penalized_failures"]+=int(row["status"]!="ok")
    result = {"status": "candidate_not_scientific_validation",
              "training_objective_contribution":train_contribution,"cross_validation":cv_results,"training_parameter_profile":profile,
              "execution_status": "success" if all(r["status"]=="ok" for r in records) and all(x["success"] for x in fit_info.values()) else "partial_success" if any(r["status"]=="ok" for r in records) else "no_predictions",
              "preview": preview, "research_fingerprint":fingerprint,
              "timing_seconds": dict(preparation=preparation, optimization=optimized-started-preparation,
                                                       evaluation=time.perf_counter()-optimized),
              "peak_working_set_bytes_before_report": peak_memory_bytes(),
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": spec, "inputs": {"protocol_path": str(args.protocol.resolve()), "protocol_sha256": digest(args.protocol),
              "code_sha256": code_fingerprints,
              "adapter_sha256": {p.name: digest(p) for p in (V4/"experimental_parse.py", V4/"models.py", V4.parent/"platform_v2"/"core.py", V4.parent/"platform_v3"/"run.py")},
              "equation_sha256": digest(spec["equation_path"]) if spec["model"] == "user_expression" else None,
              "source_files": source_files, "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
              "numpy": np.__version__, "scipy": scipy.__version__, "sympy":sympy.__version__,
              "plotly":plotly.__version__,"CoolProp": CP.get_global_param_string("version")}},
              "data": {"parsed": len(raw), "parse_rejections": parse_reject, "selection_rejections": selection_reject,
                       "selected": len(points)}, "fits": fit_info, "summary": summarize(records),
              "notes": ["HEOS reference grids and the v4 HEOS archive are calculated references; experimental and CSV routes use their own observations.",
                        "For the built-in model, c1 changes the temperature slope, c2 the curvature, and c3 the effective co-volume; these are not uniquely identified molecular mechanisms.",
                        "Reference Tc and Pc set the built-in model scales; b correction may move its own critical point.",
                        "A fitted parameter is an effective EOS parameter; physical interpretation requires independent evidence.",
                        "No parameter intervals or mixture VLE in this version."]}
    (output/"result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    shutil.copyfile(args.protocol, output/"protocol.json")
    if spec["model"] == "user_expression":
        shutil.copyfile(spec["equation_path"], output/"equation.json")
    (output/"fitted_equation.json").write_text(json.dumps(export_fitted_card(spec, fit_info), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    replay = {k:v for k,v in spec.items() if k != "equation"}
    if spec["model"] == "user_expression": replay["equation_path"] = "equation.json"
    replay["partition_path"] = "partitions.csv"
    if data_source == "csv":
        shutil.copyfile(spec["csv_path"], output/"input_observations.csv")
        replay["csv_path"] = "input_observations.csv"
    if spec.get("viewed_observations_path"):
        shutil.copyfile(spec["viewed_observations_path"],output/"viewed_observations.csv")
        replay["viewed_observations_path"]="viewed_observations.csv"
    replay["expected_inputs"] = {name: digest(output/name) for name in ("partitions.csv", "equation.json", "input_observations.csv","viewed_observations.csv")
                                 if (output/name).exists()}
    (output/"replay.json").write_text(json.dumps(replay, ensure_ascii=False, indent=2), encoding="utf-8")
    report_started = time.perf_counter()
    write_report(output/"report.html", result, records)
    result["timing_seconds"].update(report=time.perf_counter()-report_started, total_before_manifest=time.perf_counter()-started)
    result["peak_working_set_bytes"] = peak_memory_bytes()
    (output/"result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_delivery(output, result, records)
    print(output.resolve())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(json.dumps({"execution_status": "invalid_input", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(2)
    except OSError as exc:
        print(json.dumps({"execution_status": "execution_error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
