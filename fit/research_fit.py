"""Training-only optimizer selection and local diagnostics in bound-scaled coordinates."""
import copy
import numpy as np
from scipy.optimize import least_squares


def optimize(residual, groups, spec, fluid=None):
    low, high, first = (np.asarray(spec[k], dtype=float) for k in ("lower", "upper", "initial"))
    rng = np.random.default_rng(spec.get("seed", 12345))
    starts = [first, *rng.uniform(low, high, size=(spec.get("starts", 1)-1, len(first)))]
    trials, candidates = [], []
    for index, initial in enumerate(starts):
        record = {"initial": initial.tolist()}
        trials.append(record)
        try:
            fit = least_squares(residual, initial, bounds=(low, high), args=(groups, spec, fluid),
                                max_nfev=spec["max_nfev"], x_scale="jac")
        except (ValueError, ArithmeticError) as exc:
            record["error"] = str(exc)
            continue
        # Failed model evaluations use an explicit marker returned separately.
        _, failures = residual(fit.x, groups, spec, fluid, count_failures=True)
        record.update(cost=float(fit.cost), failures=failures, nfev=int(fit.nfev),
                      success=bool(fit.success), parameters=fit.x.tolist(), message=str(fit.message))
        candidates.append(((failures, not fit.success, fit.cost, index), fit))
    if not candidates:
        raise ValueError(f"所有起点都失败：{trials}")
    key, best = min(candidates, key=lambda item: item[0])
    scaled = best.jac * (high-low)
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0]*1e-6)) if len(singular) else 0
    threshold = singular[0]*1e-6 if len(singular) else 0
    identifiable = [int(np.count_nonzero(np.linalg.svd(np.delete(scaled, i, axis=1), compute_uv=False)
                                         > threshold)) < rank for i in range(len(first))]
    return best, dict(trials=trials, chosen_start=key[-1], train_failures=key[0],
                      scaled_singular_values=singular.tolist(), local_rank=rank,
                      parameter_count=len(first), rank_relative_threshold=1e-6,
                      active_bounds=best.active_mask.astype(int).tolist(),
                      weak_local_identification=rank < len(first), identifiable=identifiable)


def optimize_mixed(residual, groups, spec, names, inactive):
    """Pack one shared coordinate or a coordinate per fluid according to the protocol."""
    scopes = spec["parameter_scopes"]
    slots = list(dict.fromkeys(
        (name, None if scopes[name]=="shared" else fluid)
        for fluid, group in groups.items() if group["train"]
        for name in names if name not in inactive[fluid]))
    if not slots:
        return {}
    expanded = dict(spec)
    for field in ("initial", "lower", "upper"):
        expanded[field] = [spec[field][names.index(name)] for name, _ in slots]
    positions = {slot: i for i, slot in enumerate(slots)}
    indices = {fluid: [positions.get((name, None if scopes[name]=="shared" else fluid))
                       if name not in inactive[fluid] else None for name in names] for fluid in groups}

    def joint(values, grouped, _spec, _fluid, count_failures=False):
        residuals, failures = [], 0
        for fluid, group in grouped.items():
            if group["train"]:
                coefficients = [values[index] if index is not None else 0 for index in indices[fluid]]
                errors, failed = residual(coefficients, grouped, spec, fluid, True)
                residuals.extend(errors)
                failures += failed
        return (np.asarray(residuals), failures) if count_failures else np.asarray(residuals)

    fit, diagnostics = optimize(joint, groups, expanded)
    projected = {}
    for fluid, coordinates in indices.items():
        local = copy.copy(fit)
        local.x = [fit.x[i] if i is not None else 0 for i in coordinates]
        local.jac = np.column_stack([fit.jac[:, i] if i is not None else np.zeros(fit.jac.shape[0]) for i in coordinates])
        projected[fluid] = local, dict(diagnostics, joint_slots=slots,
                                      active_bounds=[diagnostics["active_bounds"][i] if i is not None else 0 for i in coordinates],
                                      identifiable=[diagnostics["identifiable"][i] if i is not None else False for i in coordinates])
    return projected


def describe(model, spec):
    if spec["model"] == "user_expression":
        base = model.model
        return dict(constants={k: float(v) for k, v in base.parameters.items()},
                    reducing={k: base.card[k] for k in ("T_red", "rho_red") if k in base.card},
                    domain=base.domain)
    return dict(constants={"Tc": model.f["Tc"], "Pc": model.f["Pc"], "omega": model.f["omega"],
                           "κ": model.k, "a_c": model.ac, "b": model.b})


def export_fitted_card(spec, fits):
    if spec["model"] == "user_expression":
        card = copy.deepcopy(spec["equation"])
    else:
        # Integrating PR pressure from the ideal dilute limit at fixed T.
        z = "(b*rhoc*delta)"
        attraction = "(ac*(1+k*(1-sqrt(1/tau)))**2*exp(alpha_linear*(1-1/tau)+alpha_quadratic*(1-1/tau)**2))"
        card = dict(kind="helmholtz", id="fitted_PR_exponential", version="1",
                    source="Local fit; fitted fluids listed in fluid_parameters",
                    parameter_source="Bounded least squares; see adjacent result.json",
                    alpha_r=f"-log(1-{z})-{attraction}*tau/(2*sqrt(2)*b*R*Tc)*log((1+(1+sqrt(2))*{z})/(1+(1-sqrt(2))*{z}))",
                    parameter_expressions=dict(k="0.37464+1.54226*omega-0.26992*omega**2",
                                               ac="0.457235529*R**2*Tc**2/Pc",
                                               b="0.077796074*R*Tc/Pc*exp(log_b_ratio)"),
                    rho_limit_parameter="b", required_parameters=["alpha_linear","alpha_quadratic","log_b_ratio"])
        card["virial_b2_expression"] = "b-ac*(1+k*(1-sqrt(T/Tc)))**2*exp(alpha_linear*(1-T/Tc)+alpha_quadratic*(1-T/Tc)**2)/(R*T)"
        # The native PR implementation requires the positive Soave branch.
        card["domains"] = {}
        for fluid, fit in fits.items():
            if not fit["resolved_equation"]:
                continue
            constants = fit["resolved_equation"]["constants"]
            k, tc = constants["κ"], constants["Tc"]
            lo, hi = 1e-8, 1e6
            if k > 0: hi = min(hi, tc*(1+1/k)**2*(1-1e-12))
            elif k < -1: lo = max(lo, tc*(1+1/k)**2*(1+1e-12))
            card["domains"][fluid] = {"T":[lo,hi], "rho":[1e-12,1e8]}
    for fluid, fit in fits.items():
        values = card.setdefault("fluid_parameters", {}).setdefault(fluid, {})
        for name in spec.get("parameter_names", ()):
            values.pop(name, None)
        values.update(fit["parameters"])
        if fit["resolved_equation"]:
            for record in fit.get("parameter_records", ()):
                if record["status"] == "algebraically_inactive":
                    values[record["name"]] = 0
        if spec["model"] == "standard_PR":
            values.update(alpha_linear=0, alpha_quadratic=0, log_b_ratio=0)
    for name in spec.get("parameter_names", ()):
        card.get("parameters", {}).pop(name, None)
    design = spec.get("research_design", {})
    if design.get("purpose") == "strict_transfer":
        shared = {}
        for fit in fits.values():
            for name, value in fit["parameters"].items():
                if name in shared and shared[name] != value:
                    raise ValueError(f"严格迁移参数不一致：{name}")
                shared[name] = value
        card.setdefault("parameters", {}).update(shared)
        card["transfer_rule"] = dict(parameter_generation=design["parameter_generation"],
                                     prediction_inputs=design["prediction_inputs"], shared_parameters=shared)
    card["research_design"] = design
    card["calibrated_fluids"] = [fluid for fluid, fit in fits.items() if fit["resolved_equation"]]
    card["parameter_records"] = {fluid: fit.get("parameter_records", []) for fluid, fit in fits.items()}
    card["operator_conventions"] = dict(units="SI_molar", density_branch="liquid/gas when labelled; otherwise stable",
                                        saturation="equal pressure and chemical potential",
                                        ideal_heat_capacity="explicit alpha_0 when provided; HEOS ideal otherwise")
    return card
