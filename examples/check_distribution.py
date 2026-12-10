"""Verify tracked public inputs and the provenance of the bundled data."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = "fit/data_expansion/releases/sound2023_v1"
PUBLISHED = {f"{DATA}/fit_candidates.csv", f"{DATA}/manifest.json"}
TOP_LEVEL = {".gitattributes", ".gitignore", "LICENSE", "README.md", "requirements.txt", "MAINTENANCE.md",
             "THIRD_PARTY_NOTICES.md", ".github/workflows/check.yml", "examples/smoke.py",
             "examples/check_distribution.py", "fit/csv_template.csv"}
PYTHON_DIRS = {"fit", "analysis/platform_v2", "analysis/platform_v2/paper",
               "analysis/platform_v3", "analysis/platform_v4"}
EQUATION_EXAMPLES = {"example_equation.json", "example_caloric_vdw.json",
                     "example_helmholtz.json", "example_pressure_only.json"}

def main():
    local = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8")
    tracked = set(local.rstrip("\0").split("\0"))
    for name in sorted(tracked - TOP_LEVEL - PUBLISHED):
        path = Path(name)
        python_source = path.suffix == ".py" and path.parent.as_posix() in PYTHON_DIRS
        equation_example = path.parent.as_posix() == "analysis/platform_v4" and path.name in EQUATION_EXAMPLES
        if not (python_source or equation_example):
            raise SystemExit(f"Review redistribution terms before tracking {name}")
    if missing := (TOP_LEVEL | PUBLISHED) - tracked:
        raise SystemExit(f"Missing tracked release files: {sorted(missing)}")
    if (ROOT / "README.md").read_text(encoding="utf-8").count("```mermaid") != 2:
        raise SystemExit("Expected both workflow diagrams in the README")
    manifest = json.loads((ROOT / DATA / "manifest.json").read_text(encoding="utf-8"))
    data = (ROOT / DATA / "fit_candidates.csv").read_bytes()
    staged = subprocess.check_output(["git", "show", f":{DATA}/fit_candidates.csv"], cwd=ROOT)
    observed = hashlib.sha256(data).hexdigest()
    if (manifest.get("license") != "CC BY 4.0" or data != staged
            or observed != manifest["outputs_sha256"]["fit_candidates.csv"]):
        raise SystemExit("Data license or content hash differs from the manifest")
    print(f"Public distribution checked: {len(tracked)} tracked files")

if __name__ == "__main__":
    main()
