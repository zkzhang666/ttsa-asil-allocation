# TTSA for ASIL-Constrained Automotive Software Allocation

This repository contains the source code accompanying the manuscript
"Development Cost Optimization for Automotive Software Under ASIL
Compatibility and Resource Constraints."

The implementation evaluates Two-Stage Task-Scheme Adjustment (TTSA) for
development-cost optimization under ECU ASIL compatibility, shared-memory,
independent transient-fault reliability, and end-to-end timing constraints.
It also contains the constraint-scoped DRG/RRS reproductions, the genetic
algorithm (GA) baseline, and the exact mixed-integer linear programming (MILP)
reference used in the manuscript.

## Repository contents

```text
asil/ttsa/experiments/   TTSA, baselines, experiment drivers, and run scripts
asil/ttsa/visualization/ Final Fig. 4--5 plotting code
asil/ttsa/data/README.md Schema and result-data policy
TGG_data/                fixed input DAG topologies used by the scale study
tests/                   unit tests for the released implementation
```

The files under `TGG_data/` are experiment inputs, not result files. They
contain only task-dependency summaries for the fixed TGG topologies.

## Requirements

- Python 3.10 or newer
- NumPy for TTSA, DRG/RRS, and GA
- Gurobi and a valid Gurobi license only for the MILP reference

Create an environment and install the core dependency:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
```

For the MILP reference, additionally run:

```bash
python -m pip install -r requirements-milp.txt
```

To run the plotting code with locally generated figure-input tables, install:

```bash
python -m pip install -r requirements-figure.txt
```

## Quick start

Run TTSA on one parameterization of the built-in 31-task real-life automotive
benchmark:

```bash
python asil/ttsa/experiments/run_ttsa.py \
  --tasks 31 \
  --seed 0 \
  --ecus 16 \
  --r-req 0.96 \
  --gamma 1.0 \
  --output outputs/ttsa_31_seed0.json
```

Run one fixed TGG topology instead:

```bash
python asil/ttsa/experiments/run_ttsa.py \
  --tasks 50 \
  --seed 0 \
  --ecus 24 \
  --r-req 0.96 \
  --gamma 1.0 \
  --output outputs/ttsa_tgg50_seed0.json
```

Every generated result is written to an ignored local output directory and is
never required to be committed.

## Experiment drivers

The five manuscript experiment families are implemented by:

```text
reliability_requirement_sensitivity.py
realtime_requirement_sensitivity.py
storage_capacity_sensitivity.py
asil_capability_sensitivity.py
scalability_sensitivity.py
```

For example, a small reliability-requirement smoke run is:

```bash
python asil/ttsa/experiments/reliability_requirement_sensitivity.py \
  --seeds 2 \
  --rho-start 0.95 \
  --rho-stop 0.96 \
  --rho-step 0.01 \
  --output outputs/reliability_smoke.json
```

Use `--help` on any driver for all options. The `run_ga_*formal.sh` and
`run_milp_*formal.sh` scripts reproduce the configured GA and MILP experiment
families. MILP runs use `SOLVER_THREADS=1`, matching the manuscript setup.
Generated runs are placed under `asil/ttsa/outputs/` by default.

## Figure code

The final real-benchmark and scalability plotting entry points are:

```text
asil/ttsa/visualization/plot_real_benchmark_sensitivity.py
asil/ttsa/visualization/plot_scalability_sensitivity_paired.py
```

They read compact CSV schemas documented in `asil/ttsa/data/README.md`.
The plotting code is released, but the manuscript result tables and generated
figures are not distributed in this code-only repository.

## Baselines

- `literature_baselines.py`: constraint-scoped reproductions of DRG and RRS
- `ga_baseline.py`: full-constraint population-based search
- `milp_reference.py`: full-constraint exact MILP reference

DRG and RRS reproduce their reliability-and-timing search scopes and therefore
serve as diagnostic references after the common full-constraint deployability
check. GA and MILP optimize under the complete constraint set.

## Mechanism checks

The numerical assertions for the deterministic TTSA illustration are in:

```bash
python asil/ttsa/experiments/validate_ttsa_illustrative_example.py
```

## Tests

The core test suite uses the Python standard-library test runner:

```bash
python run_tests.py
```

MILP tests are skipped when `gurobipy` is unavailable.

## Model boundary

The reliability calculation is conditional on independent transient faults
across ECUs and distinct-ECU placement of subtasks from the same original
task. Scheduling uses a fixed-rank, nonpreemptive, append-only list schedule.
The response-dominant pair neighborhood follows DAG dependency edges and does
not add ECU machine-order edges. The code is an early design-space exploration
tool, not an ISO 26262 compliance argument.

## Result-file policy

Raw and processed result files are intentionally not distributed. In
particular, the repository contains no generated JSON/CSV result tables,
solver models, checkpoints, logs, or manuscript figures. All released scripts
generate their outputs locally under paths excluded by `.gitignore`.

## Citation

If you use this code, please cite the accompanying manuscript. A
machine-readable provisional citation is provided in `CITATION.cff`; it can be
updated with the final TVT bibliographic information after publication.
