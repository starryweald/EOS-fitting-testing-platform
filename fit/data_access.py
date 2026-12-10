"""Explicit experimental, user CSV, and calculated reference data routes."""
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

import CoolProp.CoolProp as CP
from observation_provenance import capture

UNITS = {"p": "Pa", "cp": "J/(mol·K)", "rho_mass": "kg/m³", "rho_molar": "mol/m³", "p_sat": "Pa", "rho_sat_l": "kg/m³",
         "rho_sat_l_molar": "mol/m³", "cv": "J/(mol·K)", "speed_sound": "m/s", "B2": "m³/mol"}
NAMES = {"p": "Pressure p", "cp": "Isobaric molar heat capacity Cₚ", "rho_mass": "Mass density ρₘ", "rho_molar": "Molar density ρ", "p_sat": "Vapor pressure pₛ",
         "rho_sat_l": "Saturated liquid mass density", "rho_sat_l_molar": "Saturated liquid molar density",
         "cv": "Isochoric molar heat capacity Cᵥ", "speed_sound": "Speed of sound w", "B2": "Second virial coefficient B₂"}


def catalog(experimental_points):
    counts = Counter(p["fluid"] for p in experimental_points if not p["duplicate_like"])
    fluids = sorted(set(CP.get_global_param_string("FluidsList").split(',')) | set(counts))
    result = []
    for name in fluids:
        try:
            # Reject pseudo-pure mixtures and missing acentric factors for this pure-fluid platform.
            pure = CP.get_fluid_param_string(name, "pure") == "true"
            CP.PropsSI("acentric", name)
            if pure:
                props = sorted(set(p["property"] for p in experimental_points if p["fluid"] == name and not p["duplicate_like"]))
                result.append({"name": name, "experimental_count": counts[name], "properties": props})
        except (ValueError, RuntimeError):
            continue
    return result


def load_csv(path):
    path = Path(path)
    records = []
    checked_fluids, ids = set(), {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"fluid", "property", "T", "reference", "doi"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV 缺少字段：" + ', '.join(sorted(required-set(reader.fieldnames or []))))
        for line, row in enumerate(reader, 2):
            prop = row["property"]
            observation_id = row.get("observation_id") or f"CSV:{path.name}:{line}"
            fluid = row["fluid"].strip()
            key = (fluid, observation_id)
            if key in ids:
                raise ValueError(f"{path}:{line} 重复观测键 {key}，首次出现于第 {ids[key]} 行")
            ids[key] = line
            if prop in UNITS and row.get("unit") and row["unit"].strip() != UNITS[prop]:
                raise ValueError(f"{path}:{line} [{row.get('observation_id')}] 单位冲突：{row['unit']}，预期 {UNITS[prop]}")
            if prop not in UNITS:
                raise ValueError(f"CSV 第 {line} 行：不支持的性质 {prop}")
            T, value = float(row["T"]), float(row["reference"])
            p = float(row["p_input"]) if row.get("p_input") else None
            rho = float(row["rho_input"]) if row.get("rho_input") else None
            if any(v is not None and (not math.isfinite(v) or v <= 0) for v in (p, rho)):
                raise ValueError(f"CSV 第 {line} 行：状态坐标必须为正有限数")
            if prop == "p" and (rho is None or p is not None):
                raise ValueError(f"CSV 第 {line} 行：压力观测需 rho_input / (mol/m³)，p_input 留空")
            if prop in ("cv", "cp", "speed_sound") and (p is None) == (rho is None):
                raise ValueError(f"CSV 第 {line} 行：热容和Speed of sound需 p_input 或 rho_input 其一")
            uncertainty = float(row["uncertainty"]) if row.get("uncertainty") else None
            if prop == "B2" and (p is not None or rho is not None):
                raise ValueError(f"{path}:{line} [{observation_id}] B2 只接受温度坐标")
            if not row["doi"].strip() or not math.isfinite(T) or T <= 0 or not math.isfinite(value) or (value <= 0 and prop!="B2"):
                raise ValueError(f"CSV 第 {line} 行：来源、温度或观测值无效")
            if prop in ("rho_mass", "rho_molar") and (p is None or rho is not None):
                raise ValueError(f"CSV 第 {line} 行：需要正值 p_input / Pa")
            if uncertainty is not None and (not math.isfinite(uncertainty) or uncertainty < 0):
                raise ValueError(f"CSV 第 {line} 行：不确定度无效")
            if fluid not in checked_fluids:
                CP.PropsSI("Tcrit", fluid)
                checked_fluids.add(fluid)
            records.append(dict(id=observation_id, fluid=fluid, property=prop, T=T,
                                p_input=p, rho_input=rho, reference=value, uncertainty=uncertainty, doi=row["doi"].strip(),
                                phase=row.get("phase") or "unknown", duplicate_like=False,
                                data_kind="user_supplied", source_file=path.name,
                                layer=row.get("role") or "csv",
                                quality_flag=row.get("quality_flag") or None,
                                experiment_id=row.get("experiment_id"), **capture(row)))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return records, [{"path": str(path.resolve()), "sha256": sha}], {}


def reference_grid(spec):
    """Supercritical HEOS benchmark; explicitly not experimental validation."""
    points, errors = [], Counter()
    for fluid in spec["fluids"]:
        state = CP.AbstractState("HEOS", fluid)
        tc, pc = state.T_critical(), state.p_critical()
        properties = set(spec["fit_properties"]) | set(spec["diagnostic_properties"])
        if properties-set(("rho_mass", "rho_molar", "cv", "speed_sound")):
            raise ValueError("参考网格仅支持单相密度、定容热容和Speed of sound")
        for tr in (1.10, 1.20, 1.35, 1.50, 1.70, 1.90):
            for pr in (0.1, 0.3, 0.6, 1.0):
                T, p = tc*tr, pc*pr
                try:
                    if T < state.Tmin() or T > state.Tmax() or p > state.pmax():
                        errors["reference_outside_domain"] += 1
                        continue
                    state.update(CP.PT_INPUTS, p, T)
                    values = {"rho_mass": state.rhomass, "rho_molar": state.rhomolar,
                              "cv": state.cvmolar, "speed_sound": state.speed_sound}
                    for prop in sorted(properties):
                        points.append(dict(id=f"HEOS:{fluid}:{tr}:{pr}:{prop}", fluid=fluid, property=prop,
                                           T=T, p_input=p, reference=values[prop](), uncertainty=None,
                                           doi=f"HEOS:{fluid}", phase="supercritical", duplicate_like=False,
                                           data_kind="calculated_reference"))
                except (ValueError, RuntimeError):
                    errors["reference_calculation_failed"] += 1
    return points, [], dict(errors)
