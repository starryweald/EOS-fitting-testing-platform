"""Exercise fitting, fixed evaluation and independent replay on generated data."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "fit/system.py"
REVIEW = ROOT / "analysis/platform_v4/engine.py"
TRUE_A = 0.12


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run(entry, *args, success=True):
    process = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(entry), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    if success and process.returncode:
        raise RuntimeError(process.stdout + process.stderr)
    return process


def main(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fields = ("observation_id", "fluid", "property", "T", "rho_input", "reference",
              "unit", "doi", "phase", "role")
    with (output / "synthetic.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for fluid in ("Argon", "Methane"):
            for batch, temperature in enumerate((290.0, 310.0, 360.0), 1):
                for index, density in enumerate((80.0, 150.0, 240.0, 420.0), 1):
                    pressure = 8.31446261815324 * temperature * density + TRUE_A * density**2
                    writer.writerow((f"{fluid}-{batch}-{index}", fluid, "p", temperature,
                                     density, f"{pressure:.11f}", "Pa",
                                     f"synthetic:batch-{batch}", "Gas", "synthetic_fixture"))
    card = {
        "kind": "pvt", "id": "synthetic_quadratic_pressure", "version": "1",
        "source": "Synthetic analytic pressure fixture",
        "parameter_source": "One shared coefficient estimated from the synthetic training groups",
        "expression": "R*T*rho+a*rho**2", "residual_expression": "a*rho/(R*T)",
        "parameters": {"a": TRUE_A}, "required_parameters": ["a"],
        "domain": {"T": [100, 700], "rho": [0.001, 2500]},
    }
    write_json(output / "equation.json", card)
    protocol = {
        "schema": 2, "model": "user_expression", "mode": "shared",
        "equation_path": "equation.json", "parameter_names": ["a"],
        "fluids": ["Argon", "Methane"], "data_source": "csv", "csv_path": "synthetic.csv",
        "fit_properties": ["p"], "diagnostic_properties": [],
        "initial": [0.04], "lower": [0.001], "upper": [0.3],
        "relative_error_floor": 0.001, "max_points_per_fluid_property": None,
        "max_nfev": 40, "split": "global_source_holdout",
        "holdout_sources": ["synthetic:batch-3"], "objective": {"balance": "fluid"},
    }
    write_json(output / "fit_protocol.json", protocol)
    run(FIT, "--protocol", output / "fit_protocol.json", "--output", output / "fit")
    fitted = read_json(output / "fit/fitted_equation.json")
    for fluid in protocol["fluids"]:
        estimate = fitted["fluid_parameters"][fluid]["a"]
        if abs(estimate - TRUE_A) > 1e-6:
            raise AssertionError(f"{fluid} fit returned {estimate}")
    protocol.update(evaluation_only=True, parameter_names=[], initial=[], lower=[], upper=[])
    write_json(output / "fixed_protocol.json", protocol)
    run(FIT, "--protocol", output / "fixed_protocol.json", "--output", output / "fixed")
    for kind in ("fit", "fixed"):
        directory = output / f"{kind}_review"
        run(REVIEW, "--fit-run", output / kind, "--prediction-mode", "recompute", "--output", directory)
        receipt = read_json(directory / "review.json")
        if (receipt["partitions"].get("test") != 8 or receipt["mismatches"]
                or receipt["checks"]["numeric_comparisons"] < 24):
            raise AssertionError(receipt)
    modified = output / "changed_bundle"
    shutil.copytree(output / "fixed", modified)
    with (modified / "observation_dictionary.json").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    rejected = run(REVIEW, "--fit-run", modified, "--prediction-mode", "recompute",
                   "--output", output / "rejected", success=False)
    if rejected.returncode == 0:
        raise AssertionError("A changed dictionary passed bundle checks")
    failure = read_json(output / "rejected/failure.json")
    if "observation_dictionary.json: actual SHA256=" not in failure["detail"]:
        raise AssertionError(failure)
    print(f"PASS · 24 synthetic observations, 8 whole-source holdout points. See {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    main(parser.parse_args().output)
