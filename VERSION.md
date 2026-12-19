# TTSA 0.3.0 — code provenance

Compared with 0.2.0, the last single-task cost-reduction pass retains the
ECUs rejected for insufficient memory. The first task-pair pass reuses
those records. After a pair adjustment, TTSA recomputes the blocking
relations for the updated allocation.

## Relationship to the experiments

This package was prepared after the revision experiments. The source
fingerprints below identify file contents, not a historical Git commit.

| File | SHA-256 |
| --- | --- |
| Experimental `ttsa.py` | `d3d456ea9a8b83ec610c45c61acea923bd9e60a946384196e32b3c725107412b` |
| Packaged `ttsa/algorithm.py` | `6c739c64c887b3b80a980e7c0d7f05cfca5dc13833c4211b5d24576710957b6d` |

All 39 top-level functions in the packaged algorithm have the same Python
abstract syntax trees as their experimental counterparts. The package
uses local imports and omits the experimental deadline-calibration helper,
report printer and command-line driver. The scheduler keeps only the model
components needed for TTSA. The schedule evaluator is byte-for-byte identical.

## Validation

We ran the packaged and experimental implementations on identical inputs
under CPython 3.13.5 and NumPy 2.4.4. These are regression checks, not new
performance measurements.

| Cases | Inputs | Outcome |
| --- | --- | --- |
| 50 | 31 tasks, 16 ECUs, seeds 0 through 49, default setting | Both found schedules in all 50 cases. |
| 5 | Same size, seed 0, alternative settings below | Both found schedules in two cases and stopped during construction in three. |
| 6 | 50, 100, 150 and 200 tasks on 24 ECUs; 100 tasks on 10 and 50 ECUs; seed 0 | Both found schedules in all six cases. |

The default factors were 0.96 for reliability, 1.0 for timing and 1.0 for
memory, with ASIL-D-capable ECUs. The five alternative settings used memory
scales 0.4 and 0.6, timing factor 0.6, reliability factor 0.99 with timing
factor 0.8, and an all-ASIL-A platform.

Both implementations agreed on all 61 cases, including failure stages,
non-timing report fields and the decomposition and placement records at
each reported stage. Here only wall-clock runtime was excluded; schedule
response times were compared. We independently checked the constraints
and costs of all 58 successful schedules.

For the 31-task cases, we also checked status and, where available,
allocations, cost, reliability and response time against the archived
benchmark results. For the larger cases the archived comparison covered
status and cost. Numerical comparisons to the archives used a relative
tolerance of 1e-12. The full benchmark inputs and the internal comparison
harness are not part of this core package.
