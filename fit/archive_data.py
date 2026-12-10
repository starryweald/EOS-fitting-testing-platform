"""Read the reference columns of the pinned platform_v4 archive."""
import gzip
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

ARCHIVE = Path(os.environ.get("EOS_HEOS_ARCHIVE", Path(__file__).parent / "local_heos_archive")).resolve()
PROPERTIES = {"p": "p", "cv": "cv", "cp": "cp", "speed_sound": "speed_sound",
              "p_sat": "p_sat", "rho_l": "rho_sat_l_molar"}


def archive_fluids():
    protocol = ARCHIVE / "protocol.json"
    if not protocol.is_file():
        raise ValueError("Set EOS_HEOS_ARCHIVE to a local HEOS run containing protocol.json.")
    return json.loads(protocol.read_text(encoding="utf-8"))["fluids"]


def load_archive(spec):
    wanted = set(spec["fit_properties"]) | set(spec["diagnostic_properties"])
    if wanted - set(PROPERTIES.values()):
        raise ValueError("归档层不含所选性质：" + ", ".join(sorted(wanted - set(PROPERTIES.values()))))
    valid_fluids = set(archive_fluids())
    errors, sources, rows = Counter(), [], []
    for fluid in spec["fluids"]:
        if fluid not in valid_fluids:
            raise ValueError(f"v4 归档中无 {fluid}")
        path = ARCHIVE / f"{fluid}.jsonl.gz"
        sources.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        unique = {}
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                # The pinned archive stores one copy per comparison model. Read one carrier.
                if '"model":"PR"' not in line:
                    continue
                r = json.loads(line)
                prop = PROPERTIES.get(r["property"])
                if r["model"] != "PR" or prop not in wanted:
                    continue
                if r["dataset"] not in {"HEOS_grid", "HEOS_critical", "HEOS_saturation"} or r.get("reference_domain") != "within_published_T_p_bounds":
                    errors["outside_reference_domain"] += 1
                    continue
                value = r["reference"]
                if value is None or not math.isfinite(value) or value <= 0:
                    errors["missing_or_nonpositive_reference"] += 1
                    continue
                # Saturation pressure is not a pressure input. Identical grid and
                # critical states carry one weight, even if the labels differ.
                key = (prop, r["T"], r["rho"])
                if key in unique:
                    if not math.isclose(unique[key]["reference"], value, rel_tol=1e-9):
                        raise ValueError(f"v4 同一状态参考值冲突：{fluid} {key}")
                    errors["overlapping_grid_state"] += 1
                    continue
                unique[key] = dict(id=f"v4:{fluid}:{r['point_id']}:{prop}", fluid=fluid,
                                   property=prop, T=r["T"], rho_input=r["rho"], p_input=None,
                                   reference=value, phase=r["phase"], uncertainty=None,
                                   doi=f"HEOS:{fluid}", source_point=r["point_id"], layer=r["dataset"],
                                   duplicate_like=False, data_kind="calculated_reference")
        rows.extend(unique.values())
    return rows, sources, dict(errors)
