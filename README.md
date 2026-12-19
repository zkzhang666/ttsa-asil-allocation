# TTSA: Two-Stage Task-Scheme Adjustment

Python implementation for *Efficient Development Cost Optimization via ASIL
Decomposition in Software-Defined Vehicles*.

TTSA selects an ASIL decomposition for each task in a directed acyclic graph
and assigns its subtasks to electronic control units (ECUs). Stage 1 searches
for a low-cost allocation that meets the resource and reliability constraints.
Stage 2 keeps the decomposition options fixed and changes the placements to
reduce the end-to-end response time.

## Try it

Use Python 3.10 or later and NumPy. From the repository root, run:

```sh
python -m pip install -r requirements.txt
python -m examples.minimal_example
python -m unittest discover -s tests -v
```

The example uses two synthetic tasks and two ECUs. It does not need an
external solver, benchmark files or a network connection after installation.
Expected output:

```text
Status: OK
Cost: 12
Response time (ms): 7.0
Reliability: 0.999999997600
```

Both tasks use two ASIL-B subtasks. Each task takes 3 ms and costs 6 units.
One inter-ECU transfer adds 1 ms, giving a total of 7 ms.

## Use your own input

Build a [TaskPlatform](ttsa/model.py) as in the [example](examples/minimal_example.py).
Give each DAG edge a message time and each task its WCETs, memory demands and
development costs by ASIL. Use consistent time units for WCETs, message times,
the deadline and the reciprocal of each ECU's failure rate.

```python
from examples.minimal_example import small_platform
from ttsa import run_ttsa

report = run_ttsa(small_platform(), r_req=0.99999, rt_req=10.0)
if report["status"] == "OK":
    print(report["final"])
else:
    print(report["failure_stage"])
```

Here `r_req` is the required probability for one execution, not a multiplier
of a reliability upper bound. `rt_req` is the deadline in the chosen time unit.
Only `OK` indicates a deployable schedule. A search failure does not prove
that the instance is infeasible.

## Scope and citation

This version contains the TTSA core, input model, schedule evaluator, a
worked example and regression tests. [VERSION.md](VERSION.md) describes the
relationship to the experimental implementation and the checks performed.
The example illustrates the interface; it does not reproduce the paper's
benchmark figures. The full experimental code and execution scripts will
be released after acceptance.

Please cite the accompanying manuscript and identify the software version
used. Author information is in [CITATION.cff](CITATION.cff).
