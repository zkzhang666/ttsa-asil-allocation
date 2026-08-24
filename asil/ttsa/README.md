# TTSA implementation and local figure inputs

This directory is the maintained local TTSA source tree.  The implementation
under `experiments/` mirrors the public code release, while `visualization/`
contains only the two scripts used to generate the manuscript sensitivity
figures.

Generated experiment outputs belong under `outputs/` and are not versioned.
The private `data/figure_inputs/` directory contains the compact CSV tables
actually read by the plotting scripts.  It is intentionally excluded from the
public GitHub repository.

From the repository root:

```bash
python asil/ttsa/visualization/plot_real_benchmark_sensitivity.py --promote
python asil/ttsa/visualization/plot_scalability_sensitivity_paired.py --promote
```

The first command generates the requirement/resource panels and the combined
real-benchmark figure.  The second generates the scalability figure.
