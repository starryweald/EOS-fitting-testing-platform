"""Auditable denominators and optional grouped development folds."""
from collections import Counter, defaultdict
from itertools import product
import hashlib
import math


def group_for(point, unit):
    if unit=="source":
        return point["doi"]
    if unit=="source_family":
        return point.get("source_family")
    if unit=="batch":
        batch=point.get("experiment_batch")
        return f"{point['doi']}:{batch}" if batch else None
    if unit=="fluid":
        return point["fluid"]
    raise ValueError(f"未知分组单位 {unit}")


def grouped_folds(rows, unit, count, families, seed=12345):
    """Freeze entire groups. Family grouping requires registered family IDs."""
    blocks=defaultdict(list)
    for p in rows:
        group=families.get(p["fluid"]) if unit=="family" else group_for(p,unit)
        if not group:
            raise ValueError(f"缺少 {unit} 分组键：{p['fluid']} / {p['id']}")
        blocks[group].append(p)
    if not 2 <= count <= len(blocks):
        raise ValueError("交叉验证折数须介于 2 和可用完整组数之间")
    folds=[[] for _ in range(count)]
    for name, points in sorted(blocks.items(),key=lambda x:(-len(x[1]),hashlib.sha256(f"{seed}:{x[0]}".encode()).digest())):
        folds[min(range(count),key=lambda i:len(folds[i]))].extend(points)
    return folds


def coverage_audit(raw, groups, active, design, missing, spec, critical):
    properties=spec["fit_properties"]+spec["diagnostic_properties"]
    families=design["family_by_fluid"]
    targets=defaultdict(set)
    for fluid in groups:
        targets[families.get(fluid,"未分族")].add(fluid)
    development_sources={p["doi"] for g in groups.values() for p in g["train"]+g["calibration"]+g["validation"]}
    training_sources={p["doi"] for g in groups.values() for p in g["train"]}
    development_states={(p["fluid"],p["T"],p.get("p_input"),p.get("rho_input"),p["phase"])
                        for g in groups.values() for p in g["train"]+g["calibration"]+g["validation"]}
    selection={(p["fluid"],p["id"]):part for g in groups.values() for part,rows in g.items()
               if part!="rule" for p in rows}
    active_keys={(p["fluid"],p["id"]) for g in active.values() for p in g["train"]}
    held=set(design["heldout_fluids"])
    test_only={f for f,g in groups.items() if g["test"] and not (g["train"] or g["calibration"] or g["validation"])}
    train_only={f for f,g in groups.items() if g["train"] and not (g["test"] or g["external"] or g["validation"])}
    reduced_cache={}
    strata=defaultdict(Counter)
    sets=defaultdict(lambda:defaultdict(set))
    descriptor=spec.get("equation",{}).get("fluid_parameters",{})
    tested=Counter()
    for (family,fl),prop in product(targets.items(),properties):
        strata[family,prop,"全部","全部"]["target_fluids"]=len(fl)
    for p in raw:
        fluid,prop=p["fluid"],p["property"]
        if fluid not in groups or prop not in properties:
            continue
        if fluid not in reduced_cache:
            reduced_cache[fluid]=critical(fluid)
        tr=p["T"]/reduced_cache[fluid]
        band="Tr < 0.9" if tr<.9 else "0.9 ≤ Tr < 1.1" if tr<1.1 else "Tr ≥ 1.1"
        family=families.get(fluid,"未分族")
        key=fluid,p["id"]
        part=selection.get(key)
        state=fluid,p["T"],p.get("p_input"),p.get("rho_input"),p["phase"]
        for cell in ((family,prop,"全部","全部"),(family,prop,p["phase"],band)):
            c,s=strata[cell],sets[cell]
            c["target_fluids"]=len(targets[family])
            c["available_rows"]+=1
            s["available_fluids"].add(fluid)
            if not part:
                continue
            s["planned_fluids"].add(fluid)
            c["planned_rows"]+=1
            c[part+"_rows"]+=1
            c["test_only_fluid_rows"]+=int(fluid in test_only)
            c["train_only_fluid_rows"]+=int(fluid in train_only)
            c["missing_descriptor_rows"]+=int(fluid in missing)
            c["in_reference_domain_rows" if p.get("reference_domain_status")=="inside" else
              "outside_reference_domain_rows" if p.get("reference_domain_status")=="outside" else "unknown_reference_domain_rows"]+=1
            if part=="test":
                independent=p["doi"] not in development_sources
                c["test_source_seen_rows" if not independent else "test_source_unseen_rows"]+=1
                c["test_training_source_seen_rows"]+=int(p["doi"] in training_sources)
                c["test_state_seen_rows"]+=int(state in development_states)
                if independent:
                    s["unseen_test_sources"].add(p["doi"])
                if fluid in held:
                    c["heldout_fluid_test_rows"]+=1
                    if family in spec.get("holdout_families",[]):
                        c["heldout_family_test_rows"]+=1
            if part=="train":
                s["train_fluids"].add(fluid)
            if part in {"test","external"}:
                s["evaluated_fluids"].add(fluid)
            if key in active_keys:
                c["effective_train_rows"]+=1
        if part in {"test","external"} and fluid not in missing:
            q=descriptor.get(fluid,{}).get("q")
            if isinstance(q,(int,float)) and math.isfinite(q):
                tested[family,"zero" if q==0 else "nonzero"]+=1
    output=[]
    for (family,prop,phase,band),counts in sorted(strata.items()):
        cell=sets[family,prop,phase,band]
        output.append(dict(family=family,property=prop,phase=phase,reduced_temperature=band,**counts,
                           available_fluids=len(cell["available_fluids"]),planned_fluids=len(cell["planned_fluids"]),
                           only_train_fluids=len(cell["train_fluids"]-cell["evaluated_fluids"]),
                           independent_test_sources=len(cell["unseen_test_sources"])))
    identity_counts=Counter(p.get("measurement_identity","unknown") for p in raw)
    return dict(rows=output, release_rows=len(raw), fluid_property_cells=len({(p["fluid"],p["property"]) for p in raw}),
                source_identity_counts=identity_counts,
                training_test_source_overlap_rows=sum(p["doi"] in training_sources for g in groups.values() for p in g["test"]),
                development_test_source_overlap_rows=sum(p["doi"] in development_sources for g in groups.values() for p in g["test"]),
                observed_test_only_fluids=sorted(test_only),
                zero_dipole_only_families=sorted(f for f in targets if tested[f,"zero"] and not tested[f,"nonzero"]))
