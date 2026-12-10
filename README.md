# EOS Fitting and Testing Platform

Fit and evaluate pure-fluid equations of state (EOS) with reproducible observation sets. The fitting platform accepts explicit pressure or residual Helmholtz-energy expressions. It exports an immutable run bundle containing the equation, parameter values, observations, data partitions, predictions, and file hashes. The analysis platform evaluates the recorded predictions or recomputes them at fixed parameters.

## Quick start

Use Python 3.12. From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

In Windows PowerShell, activate it with `.venv\Scripts\Activate.ps1`. In Bash, use `source .venv/bin/activate`. Then run:

```bash
python -m pip install -r requirements.txt
python -X utf8 -B examples/smoke.py --output run-output/demo
```

The example generates 24 synthetic pressure observations and reserves 8 from a held-out source. It checks parameter recovery, fixed-parameter evaluation, independent replay, and rejection of a changed file. Open `run-output/demo/fit/report.html` and `run-output/demo/fit_review/dashboard.html` for the two results. Use a new output directory when repeating a run.

## Fitting workflow

```mermaid
flowchart TD
    Data["Observation table<br/>Fluid, coordinates, value, units, source"] --> Check
    Model["Equation card<br/>Expression, parameters, domain"] --> Check
    Design["Protocol<br/>Properties, data selection, split, weights"] --> Check
    Check["Check data, units and operator requirements"] --> Ready{"Inputs sufficient?"}
    Ready -->|No| Stop["Record exclusions or input errors"]
    Ready -->|Yes| Freeze["Freeze observation IDs, units and partitions"]
    Freeze --> Mode{"Estimate parameters?"}
    Mode -->|Yes| Fit["Fit the training partition<br/>Record convergence and parameter diagnostics"]
    Mode -->|No| Fixed["Use the supplied fixed parameters"]
    Fit --> Predict["Predict each partition and record failures"]
    Fixed --> Predict
    Predict --> Out["Write the fitting report and hashed run bundle"]
```

## Error analysis workflow

```mermaid
flowchart TD
    Bundle["Frozen fitting run"] --> Validate
    Baseline["Optional comparison run on the same observations"] --> Validate
    Validate["Check hashes, observation keys, units, values and partitions"] --> Valid{"Checks passed?"}
    Valid -->|No| Rejected["Report the failing file or field"]
    Valid -->|Yes| Choice{"Prediction source"}
    Choice -->|Existing| Read["Read predictions and recorded statuses"]
    Choice -->|Recompute| Replay["Solve the frozen EOS at the original states"]
    Replay --> Audit["Reconcile predictions, failures and tolerance breaches"]
    Read --> Metrics["Compare with observations by fluid, property, source, state and partition"]
    Audit --> Metrics
    Metrics --> Report["Report error, coverage and paired comparisons"]
```

## Run your own equation

1. Start with the [CSV template](fit/csv_template.csv). Each row requires `fluid`, `property`, `T`, `reference` and `doi` or another traceable source ID. Temperature is in K, input pressure in Pa and input molar density in mol/m³. For a pressure observation, supply temperature and molar density. For a mass-density observation, supply temperature and pressure.
2. Start with a [pressure equation](analysis/platform_v4/example_pressure_only.json) or a [Helmholtz equation](analysis/platform_v4/example_helmholtz.json). Copy the generated `fit_protocol.json` and update the equation, CSV, fluid list and selected properties. Relative paths are resolved against the protocol directory.
3. Run the preview, fit and replay. For fixed paper parameters, set `evaluation_only` to `true` and use empty parameter-name, initial-value and bounds arrays.

```bash
python -X utf8 -B fit/system.py --protocol my_protocol.json --preview
python -X utf8 -B fit/system.py --protocol my_protocol.json --output run-output/fit
python -X utf8 -B analysis/platform_v4/engine.py --fit-run run-output/fit --prediction-mode recompute --output run-output/review
```

Before evaluating heat capacity, sound speed or saturation, check what the equation card can compute:

```bash
python -X utf8 -B analysis/platform_v4/engine.py my_equation.json --preflight --fluids Water --output run-output/preflight
```

## Experimental example

The repository includes 143 liquid-water speed-of-sound observations from Table 1 of El Hawary and Meier (2023). The command evaluates a fixed example EOS and standard PR on the published observations.

```bash
python -X utf8 -B analysis/platform_v4/engine.py analysis/platform_v4/example_caloric_vdw.json --release fit/data_expansion/releases/sound2023_v1 --fluids Water --properties speed_sound --output run-output/water
```

For external data, load a local CSV or set `EOS_RELEASES_DIR` to a local directory of versioned releases. The [third-party notices](THIRD_PARTY_NOTICES.md) document the distributed dataset and link to additional sources. HEOS output is a calculated reference and is labelled accordingly.

## Scope and license

The public edition ships command-line runners and interactive HTML reports. It covers explicit pure-fluid EOS and the registered observation operators. The internal research edition maintains the broader data inventory and desktop workflows. See [release boundaries and maintenance](MAINTENANCE.md).

Project code and documentation are under the [MIT License](LICENSE). The bundled water dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
