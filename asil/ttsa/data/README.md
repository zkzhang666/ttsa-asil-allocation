# Figure-input data

When generated locally, the private `figure_inputs/` directory contains only
data consumed by the final Fig. 4 and Fig. 5 plotting scripts.  Full solver
outputs, diagnostic dictionaries, intermediate paired summaries, and unused
raw/summary tables are archived outside the working tree.

The retained set has 25 CSV files:

- real-benchmark sensitivity (`reliability`, `realtime`, `memory`, `asil`):
  one TTSA/DRG/RRS summary, one compact GA run table, one MILP summary, and one
  seed-paired cost table per experiment;
- scalability: TTSA/DRG/RRS raw and summary tables, GA task/ECU raw and summary
  tables, MILP task raw and summary tables, and the MILP ECU raw table needed
  for strict-validation filtering.

Each table is column-projected to its plotting schema.  In particular, paired
tables retain only the condition, seed, baseline, TTSA cost, and baseline cost.
The two scripts recompute cohort sizes, paired means, and seed-bootstrap 95%
confidence intervals at plot time.  The MILP ECU table retains
`strict_validation_valid`; omitting it would incorrectly include two failed
strict-validation cases at 30 ECUs.

The retained schemas are:

- real-benchmark core summary: condition, method, original-scope success,
  full-constraint success, and mean runtime;
- real-benchmark GA runs: condition, feasible flag, and runtime;
- real-benchmark MILP summary: condition, run count, feasible-incumbent count,
  and mean runtime;
- real-benchmark paired costs: condition, seed, baseline, TTSA cost, and
  baseline cost;
- scalability core raw/summary: pairing keys and cost/full-success fields, or
  plotting keys and the two success rates/mean runtime;
- scalability GA raw/summary: pairing keys, feasibility, total violation, and
  cost, or plotting keys, full-success rate, and mean runtime;
- scalability MILP task raw/summary: pairing keys, optimal/incumbent flags, and
  cost, or plotting keys, full-success rate, and mean runtime;
- scalability MILP ECU raw: pairing keys, method, incumbent/optimal/strict-
  validation flags, raw/validated costs, and total job runtime.

The GA inputs used for the manuscript correspond to population 200, at most
10,000 iterations, and a 100-generation stability criterion.  MILP uses one
solver thread.  Worker-count metadata is not part of any retained CSV.
