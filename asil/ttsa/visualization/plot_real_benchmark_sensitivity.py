#!/usr/bin/env python3
"""Generate paired-cost panels for the real-benchmark sensitivity study.

The left and right columns retain deployable success and computation time.
Each middle cell is a compact 2x2 grid that compares TTSA with DRG, RRS, GA,
and certified-optimal MILP on baseline-specific common-success seeds.
By default the script writes local previews; ``--promote`` writes the
manuscript-ready assets under ``tex_chinese/figure``.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / ".matplotlib-cache"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent.parent
FIGURE_INPUTS = PROJECT_ROOT / "data" / "figure_inputs"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "advanced"
FORMAL_DIR = WORKSPACE_ROOT / "tex_chinese" / "figure"

PAIRED_INPUTS = {
    "reliability": FIGURE_INPUTS / "reliability" / "paired_costs.csv",
    "realtime": FIGURE_INPUTS / "realtime" / "paired_costs.csv",
    "storage": FIGURE_INPUTS / "memory" / "paired_costs.csv",
    "asil": FIGURE_INPUTS / "asil" / "paired_costs.csv",
}

REQUIREMENT_BASE = OUTPUT_DIR / "requirement_sensitivity_paired_cost_2x3"
RESOURCE_BASE = OUTPUT_DIR / "resource_sensitivity_paired_cost_2x3"
COMBINED_BASE = OUTPUT_DIR / "real_benchmark_sensitivity_paired_cost_4x3"
FORMAL_REQUIREMENT_BASE = FORMAL_DIR / "requirement_sensitivity_paired_cost_2x3"
FORMAL_RESOURCE_BASE = FORMAL_DIR / "resource_sensitivity_paired_cost_2x3"
FORMAL_COMBINED_BASE = FORMAL_DIR / "real_benchmark_sensitivity_paired_cost_4x3"

BASELINES = ("DRG", "RRS", "GA", "MILP")
METHODS = ("TTSA", "DRG", "RRS", "GA", "MILP")
METHOD_ORDER = ("DRG", "RRS", "GA", "MILP", "TTSA")
GAP_METHODS = ("DRG", "RRS")
STYLES = {
    "TTSA": {"color": "#B2182B", "marker": "o"},
    "DRG": {"color": "#E69F00", "marker": "s"},
    "RRS": {"color": "#4D4D4D", "marker": "D"},
    "GA": {"color": "#0072B2", "marker": "^"},
    "MILP": {"color": "#009E73", "marker": "v"},
}
MIN_PAIRED_N = 1
COLUMN_RATIOS = (1.0, 1.0, 1.0)
REQUIREMENT_SIZE = (7.16, 2.85)
RESOURCE_SIZE = (7.16, 2.85)
COMBINED_SIZE = (7.16, 5.40)

from figure_utils import (  # noqa: E402
    audit_layout,
    export_figure,
    print_report,
    render_preview,
    setup_style,
)


@dataclass(frozen=True)
class ExperimentSpec:
    key: str
    condition_name: str
    values: tuple
    xlabel: str
    outer_x_field: str
    ticks: tuple
    xlim: tuple[float, float]
    decimals: int | None = None
    categorical: bool = False


SPECS = {
    "reliability": ExperimentSpec(
        key="reliability",
        condition_name="rho",
        values=tuple(round(0.90 + 0.01 * index, 2) for index in range(10)),
        xlabel=r"$\rho$",
        outer_x_field="rho",
        ticks=(0.90, 0.93, 0.96, 0.99),
        xlim=(0.895, 0.995),
        decimals=2,
    ),
    "realtime": ExperimentSpec(
        key="realtime",
        condition_name="gamma",
        values=tuple(round(0.6 + 0.1 * index, 1) for index in range(9)),
        xlabel=r"$\gamma$",
        outer_x_field="gamma",
        ticks=(0.6, 1.0, 1.4),
        xlim=(0.56, 1.44),
        decimals=1,
    ),
    "storage": ExperimentSpec(
        key="storage",
        condition_name="eta",
        values=(0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6),
        xlabel=r"$\eta$",
        outer_x_field="eta",
        ticks=(0.4, 1.0, 1.6),
        xlim=(0.34, 1.66),
        decimals=1,
    ),
    "asil": ExperimentSpec(
        key="asil",
        condition_name="ecu_asil_capability",
        values=("A", "B", "C", "D"),
        xlabel=r"$h_{E_k}$",
        outer_x_field="ecu_asil_capability",
        ticks=(0, 1, 2, 3),
        xlim=(-0.46, 3.46),
        categorical=True,
    ),
}


def _configure_style() -> None:
    setup_style(journal="ieee", lang="en", use_sciplots=True, constrained_layout=False)
    plt.rcParams.update({
        "figure.dpi": 160,
        "font.size": 7.2,
        "axes.labelsize": 7.2,
        "axes.titlesize": 7.2,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.65,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "savefig.bbox": "standard",
    })


def _normalize_paired_frame(key: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"missing paired trial data for {key}: {path}")
    data = pd.read_csv(path)
    spec = SPECS[key]
    if spec.condition_name not in data.columns:
        raise ValueError(
            f"{path} lacks condition column {spec.condition_name!r}"
        )
    required = {
        "seed",
        "baseline",
        "ttsa_cost_keuro",
        "baseline_cost_keuro",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{path} lacks required columns: {sorted(missing)}")

    frame = data.copy()
    frame["experiment"] = key
    frame["condition_name"] = spec.condition_name
    frame["condition_value"] = frame[spec.condition_name]
    frame["seed"] = pd.to_numeric(frame["seed"], errors="raise").astype(int)
    for field in ("ttsa_cost_keuro", "baseline_cost_keuro"):
        frame[field] = pd.to_numeric(frame[field], errors="raise")
    if not spec.categorical:
        frame["condition_value"] = pd.to_numeric(
            frame["condition_value"], errors="raise"
        ).round(8)
    else:
        frame["condition_value"] = frame["condition_value"].astype(str)

    frame["delta_cost_keuro"] = (
        frame["ttsa_cost_keuro"] - frame["baseline_cost_keuro"]
    )
    frame["delta_cost_pct"] = (
        100.0 * frame["delta_cost_keuro"] / frame["baseline_cost_keuro"]
    )
    frame = frame[
        [
            "experiment",
            "condition_name",
            "condition_value",
            "seed",
            "baseline",
            "ttsa_cost_keuro",
            "baseline_cost_keuro",
            "delta_cost_keuro",
            "delta_cost_pct",
        ]
    ]
    duplicates = frame.duplicated(
        ["experiment", "baseline", "condition_value", "seed"], keep=False
    )
    if duplicates.any():
        sample = frame.loc[
            duplicates,
            ["experiment", "baseline", "condition_value", "seed"],
        ].head(5)
        raise ValueError(f"duplicate paired keys in {path}: {sample.to_dict('records')}")
    return frame


def load_all_paired() -> pd.DataFrame:
    frames = [
        _normalize_paired_frame(key, PAIRED_INPUTS[key])
        for key in SPECS
    ]
    paired = pd.concat(frames, ignore_index=True)
    if not np.isfinite(
        paired[
            [
                "ttsa_cost_keuro",
                "baseline_cost_keuro",
                "delta_cost_keuro",
                "delta_cost_pct",
            ]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError("paired cost table contains non-finite values")
    return paired


def bootstrap_summary(
    paired: pd.DataFrame,
    *,
    draws: int = 10_000,
) -> pd.DataFrame:
    rows: list[dict] = []
    for experiment_index, (key, spec) in enumerate(SPECS.items()):
        experiment_data = paired.loc[paired["experiment"].eq(key)]
        for baseline_index, baseline in enumerate(BASELINES):
            baseline_data = experiment_data.loc[
                experiment_data["baseline"].eq(baseline)
            ]
            for condition_index, condition in enumerate(spec.values):
                if spec.categorical:
                    match = baseline_data["condition_value"].astype(str).eq(
                        str(condition)
                    )
                else:
                    match = np.isclose(
                        pd.to_numeric(
                            baseline_data["condition_value"], errors="coerce"
                        ),
                        float(condition),
                        atol=1e-9,
                    )
                data = baseline_data.loc[
                    match, ["ttsa_cost_keuro", "baseline_cost_keuro"]
                ]
                n = len(data)
                if n < MIN_PAIRED_N:
                    continue
                costs = data.to_numpy(dtype=float)
                rng = np.random.default_rng(
                    20260823
                    + 100_003 * experiment_index
                    + 1_009 * baseline_index
                    + condition_index
                )
                indices = rng.integers(0, n, size=(draws, n))
                bootstrap_means = costs[indices].mean(axis=1)
                low, high = np.quantile(
                    bootstrap_means, [0.025, 0.975], axis=0
                )
                rows.append({
                    "experiment": key,
                    "condition_value": condition,
                    "baseline": baseline,
                    "n": n,
                    "ttsa_mean": float(costs[:, 0].mean()),
                    "ttsa_low": float(low[0]),
                    "ttsa_high": float(high[0]),
                    "baseline_mean": float(costs[:, 1].mean()),
                    "baseline_low": float(low[1]),
                    "baseline_high": float(high[1]),
                })
    return pd.DataFrame(rows)


def _truthy(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes"})
    )


def _load_core_summary(
    experiment: str,
    condition_name: str,
) -> list[dict]:
    path = FIGURE_INPUTS / experiment / "ttsa_drg_rrs_summary.csv"
    frame = pd.read_csv(path)
    required = {
        condition_name,
        "method",
        "original_scope_success_pct",
        "full_constraint_success_pct",
        "runtime_mean_s",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    return frame.loc[:, list(required)].to_dict("records")


def _load_ga_summary(
    experiment: str,
    condition_name: str,
) -> list[dict]:
    directory = FIGURE_INPUTS / experiment / "ga"
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no GA figure input found in {directory}")
    frame = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    required = {condition_name, "feasible", "runtime_s"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{directory} lacks columns: {sorted(missing)}")
    rows: list[dict] = []
    for condition, group in frame.groupby(condition_name, sort=True):
        if len(group) != 50:
            raise ValueError(
                f"expected 50 GA runs at {condition_name}={condition}, "
                f"found {len(group)}"
            )
        feasible = _truthy(group["feasible"])
        rows.append({
            condition_name: condition,
            "method": "GA",
            "original_scope_success_pct": 100.0 * feasible.mean(),
            "full_constraint_success_pct": 100.0 * feasible.mean(),
            "runtime_mean_s": float(pd.to_numeric(group["runtime_s"]).mean()),
        })
    return rows


def _load_milp_summary(
    experiment: str,
    condition_name: str,
) -> list[dict]:
    path = FIGURE_INPUTS / experiment / "milp_summary.csv"
    frame = pd.read_csv(path)
    required = {
        "condition_value",
        "total_runs",
        "feasible_incumbent_runs",
        "total_runtime_mean_s",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    rows: list[dict] = []
    for record in frame.loc[:, list(required)].to_dict("records"):
        total = int(record["total_runs"])
        feasible = int(record["feasible_incumbent_runs"])
        rows.append({
            condition_name: record["condition_value"],
            "method": "MILP",
            "original_scope_success_pct": 100.0 * feasible / total,
            "full_constraint_success_pct": 100.0 * feasible / total,
            "runtime_mean_s": float(record["total_runtime_mean_s"]),
        })
    return rows


def _load_outer_rows() -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    for key, condition_name in (
        ("reliability", "rho"),
        ("realtime", "gamma"),
        ("memory", "eta"),
        ("asil", "ecu_asil_capability"),
    ):
        experiment_rows = _load_core_summary(key, condition_name)
        experiment_rows.extend(_load_ga_summary(key, condition_name))
        experiment_rows.extend(_load_milp_summary(key, condition_name))
        output_key = "storage" if key == "memory" else key
        rows[output_key] = experiment_rows
    return rows


def _series(
    rows: list[dict],
    method: str,
    x_field: str,
    category_order: tuple | None = None,
) -> list[dict]:
    selected = [row for row in rows if row["method"] == method]
    if category_order is None:
        return sorted(selected, key=lambda row: float(row[x_field]))
    order = {value: index for index, value in enumerate(category_order)}
    return sorted(selected, key=lambda row: order[str(row[x_field])])


def _draw_success_gap(
    ax: plt.Axes,
    rows: list[dict],
    x_field: str,
    *,
    category_order: tuple | None = None,
    show_legend: bool = True,
    legend_loc: str = "center right",
    legend_bbox=None,
) -> None:
    category_index = (
        {value: index for index, value in enumerate(category_order)}
        if category_order is not None
        else None
    )
    for method in GAP_METHODS:
        points = _series(rows, method, x_field, category_order)
        if not points:
            continue
        xs = np.asarray([
            category_index[str(row[x_field])]
            if category_index is not None
            else float(row[x_field])
            for row in points
        ])
        scheduling = np.asarray([
            float(row["original_scope_success_pct"]) for row in points
        ])
        deployable = np.asarray([
            float(row["full_constraint_success_pct"]) for row in points
        ])
        style = STYLES[method]
        ax.fill_between(
            xs,
            deployable,
            scheduling,
            where=scheduling > deployable,
            color=style["color"],
            alpha=0.09,
            linewidth=0,
            interpolate=True,
            zorder=1,
        )
        ax.plot(
            xs,
            scheduling,
            color=style["color"],
            marker=style["marker"],
            linestyle=(0, (3.0, 2.0)),
            linewidth=0.75,
            markersize=3.6,
            markerfacecolor="white",
            markeredgewidth=0.75,
            alpha=0.9,
            zorder=2,
        )
    if show_legend:
        legend = ax.legend(
            handles=[
                Line2D(
                    [0], [0], color="#303030", linestyle=(0, (3.0, 2.0)),
                    linewidth=0.8, label="Scheduling",
                ),
                Line2D(
                    [0], [0], color="#303030", linestyle="-",
                    linewidth=0.8, label="Deployable",
                ),
            ],
            loc=legend_loc,
            bbox_to_anchor=legend_bbox,
            ncol=1,
            frameon=True,
            facecolor="white",
            edgecolor="#303030",
            framealpha=0.92,
            fancybox=False,
            borderpad=0.25,
            labelspacing=0.25,
            handlelength=1.55,
            handletextpad=0.35,
            fontsize=6.7,
        )
        legend.get_frame().set_linewidth(0.5)


def _legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color=STYLES[method]["color"],
            marker=STYLES[method]["marker"],
            linestyle="-",
            linewidth=0.7,
            markersize=4.2,
            markerfacecolor="white",
            markeredgewidth=0.8,
            label=method,
        )
        for method in METHODS
    ]


def _condition_x(spec: ExperimentSpec, value) -> float:
    if spec.categorical:
        return float(spec.values.index(str(value)))
    return float(value)


def _draw_outer_metric(
    ax: plt.Axes,
    rows: list[dict],
    spec: ExperimentSpec,
    field: str,
    ylabel: str,
) -> None:
    category_index = (
        {value: index for index, value in enumerate(spec.values)}
        if spec.categorical
        else None
    )
    for method in METHOD_ORDER:
        points = [row for row in rows if row["method"] == method]
        if category_index is None:
            points.sort(key=lambda row: float(row[spec.outer_x_field]))
            xs = np.asarray(
                [float(row[spec.outer_x_field]) for row in points], dtype=float
            )
        else:
            points.sort(key=lambda row: category_index[row[spec.outer_x_field]])
            xs = np.asarray(
                [category_index[row[spec.outer_x_field]] for row in points],
                dtype=float,
            )
        ys = np.asarray([
            np.nan if row[field] is None else float(row[field])
            for row in points
        ])
        style = STYLES[method]
        ax.plot(
            xs,
            ys,
            color=style["color"],
            marker=style["marker"],
            linestyle="-",
            linewidth=0.72,
            markersize=4.2 if method in {"GA", "MILP"} else 3.6,
            markerfacecolor="white",
            markeredgewidth=0.75,
            zorder=4 if method == "TTSA" else 3,
        )

    ax.set_xlim(*spec.xlim)
    ax.set_xticks(spec.ticks)
    if spec.categorical:
        ax.set_xticklabels(spec.values)
    # The varying parameter is stated in the panel title (``Y vs. X``).
    # Keep its tick values, but avoid repeating the parameter symbol below.
    ax.set_xlabel("")
    ax.set_ylabel(ylabel, labelpad=1.4)
    ax.yaxis.grid(True, color="#D8DDE3", linewidth=0.42, alpha=0.72)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.minorticks_off()
    ax.tick_params(
        direction="out",
        top=False,
        right=False,
        which="both",
        pad=1.6,
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#202020")
        spine.set_linewidth(0.65)


def _shared_cost_limits(
    summary: pd.DataFrame,
    key: str,
    baselines: tuple[str, ...] = BASELINES,
) -> tuple[float, float]:
    """Return one readable cost scale for a comparable baseline group."""
    data = summary.loc[
        summary["experiment"].eq(key)
        & summary["baseline"].isin(baselines)
    ]
    if data.empty:
        return 0.0, 1.0
    lower = float(data[["ttsa_low", "baseline_low"]].min().min())
    upper = float(data[["ttsa_high", "baseline_high"]].max().max())
    span = upper - lower
    if not np.isfinite(span) or span <= 0.0:
        return 0.0, 1.0
    step = 25.0 if span < 450.0 else 50.0
    lower_pad = 0.06 * span
    upper_pad = 0.20 * span
    return (
        step * np.floor((lower - lower_pad) / step),
        step * np.ceil((upper + upper_pad) / step),
    )


def _pair_count_range(
    paired: pd.DataFrame,
    spec: ExperimentSpec,
    baseline: str,
) -> tuple[int, int]:
    data = paired.loc[
        paired["experiment"].eq(spec.key)
        & paired["baseline"].eq(baseline)
    ]
    counts: list[int] = []
    for condition in spec.values:
        if spec.categorical:
            count = int(
                data["condition_value"].astype(str).eq(str(condition)).sum()
            )
        else:
            count = int(
                np.isclose(
                    pd.to_numeric(data["condition_value"], errors="coerce"),
                    float(condition),
                    atol=1e-9,
                ).sum()
            )
        counts.append(count)
    return min(counts), max(counts)


def _mini_data(
    summary: pd.DataFrame,
    spec: ExperimentSpec,
    baseline: str,
) -> pd.DataFrame:
    data = summary.loc[
        summary["experiment"].eq(spec.key)
        & summary["baseline"].eq(baseline)
    ].copy()
    if data.empty:
        return data
    order = {str(value): index for index, value in enumerate(spec.values)}
    data["_sort"] = data["condition_value"].map(
        lambda value: order[str(value)]
    )
    return data.sort_values("_sort")


def _draw_cost_mini(
    ax: plt.Axes,
    paired: pd.DataFrame,
    summary: pd.DataFrame,
    spec: ExperimentSpec,
    baseline: str,
    *,
    show_xlabels: bool,
    show_ylabels: bool,
    shared_ylim: tuple[float, float],
) -> None:
    data = _mini_data(summary, spec, baseline)
    if not data.empty:
        xs = np.asarray(
            [_condition_x(spec, value) for value in data["condition_value"]],
            dtype=float,
        )
        if spec.categorical:
            categorical_offset = 0.10
            ttsa_means = data["ttsa_mean"].to_numpy(dtype=float)
            baseline_means = data["baseline_mean"].to_numpy(dtype=float)
            for x, ttsa_mean, baseline_mean in zip(
                xs, ttsa_means, baseline_means
            ):
                ax.plot(
                    [x - categorical_offset, x + categorical_offset],
                    [ttsa_mean, baseline_mean],
                    color="#9AA0A6",
                    linewidth=0.48,
                    zorder=1,
                )

            for method, prefix, offset in (
                ("TTSA", "ttsa", -categorical_offset),
                (baseline, "baseline", categorical_offset),
            ):
                style = STYLES[method]
                means = data[f"{prefix}_mean"].to_numpy(dtype=float)
                low = data[f"{prefix}_low"].to_numpy(dtype=float)
                high = data[f"{prefix}_high"].to_numpy(dtype=float)
                ax.errorbar(
                    xs + offset,
                    means,
                    yerr=np.vstack((means - low, high - means)),
                    fmt="none",
                    ecolor=style["color"],
                    elinewidth=0.55,
                    capsize=1.2,
                    capthick=0.55,
                    alpha=0.78,
                    zorder=2,
                )
                ax.scatter(
                    xs + offset,
                    means,
                    s=9.5,
                    marker=style["marker"],
                    facecolor="white",
                    edgecolor=style["color"],
                    linewidth=0.58,
                    zorder=4,
                )
        else:
            for method, prefix in (("TTSA", "ttsa"), (baseline, "baseline")):
                style = STYLES[method]
                means = data[f"{prefix}_mean"].to_numpy(dtype=float)
                low = data[f"{prefix}_low"].to_numpy(dtype=float)
                high = data[f"{prefix}_high"].to_numpy(dtype=float)
                ax.fill_between(
                    xs,
                    low,
                    high,
                    color=style["color"],
                    alpha=0.10,
                    linewidth=0.0,
                    zorder=1,
                )
                if len(xs) == 1:
                    ax.errorbar(
                        xs,
                        means,
                        yerr=np.vstack((means - low, high - means)),
                        fmt="none",
                        ecolor=style["color"],
                        elinewidth=0.55,
                        capsize=1.2,
                        capthick=0.55,
                        alpha=0.78,
                        zorder=2,
                    )
                ax.plot(
                    xs,
                    means,
                    color=style["color"],
                    linestyle="-",
                    linewidth=0.82,
                    zorder=3,
                )
                ax.scatter(
                    xs,
                    means,
                    s=9.5,
                    marker=style["marker"],
                    facecolor="white",
                    edgecolor=style["color"],
                    linewidth=0.58,
                    zorder=4,
                )
    else:
        ax.text(
            0.5,
            0.50,
            "No paired costs",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=6.0,
            color="#4D4D4D",
        )

    ax.set_xlim(*spec.xlim)
    ax.set_ylim(*shared_ylim)
    ax.set_xticks(spec.ticks)
    if spec.categorical:
        ax.set_xticklabels(spec.values if show_xlabels else [])
    elif show_xlabels:
        assert spec.decimals is not None
        ax.set_xticklabels(
            [f"{float(value):.{spec.decimals}f}" for value in spec.ticks]
        )
    else:
        ax.set_xticklabels([])
    if not show_ylabels:
        ax.set_yticklabels([])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=(1, 2, 2.5, 5, 10)))
    if data.empty:
        _, n_max = _pair_count_range(paired, spec, baseline)
        n_text = f"n={n_max}"
    else:
        n_min = int(data["n"].min())
        n_max = int(data["n"].max())
        n_text = f"n={n_min}" if n_min == n_max else f"n={n_min}–{n_max}"
        if spec.categorical and len(data) == 1:
            only_level = str(data.iloc[0]["condition_value"])
            n_text = f"{n_text} ({only_level})"
    ax.text(
        0.035,
        0.955,
        baseline,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
        fontweight="medium",
        zorder=8,
    )
    ax.text(
        0.965,
        0.955,
        n_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        zorder=8,
    )
    ax.yaxis.grid(True, color="#D9DEE5", linewidth=0.32, alpha=0.78)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.minorticks_off()
    ax.tick_params(
        direction="out",
        length=1.7,
        width=0.43,
        pad=0.8,
        labelsize=6.0,
        top=False,
        right=False,
        which="both",
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#202020")
        spine.set_linewidth(0.58)


def _build_figure(
    row_keys: tuple[str, ...],
    paired: pd.DataFrame,
    summary: pd.DataFrame,
    output_base: Path,
    figure_size: tuple[float, float],
    export_formats: tuple[str, ...] = ("pdf", "svg", "png"),
) -> None:
    outer_rows = _load_outer_rows()
    row_count = len(row_keys)
    width, height = figure_size
    bottom = 0.030 if row_count == 4 else 0.055
    top = 0.931 if row_count == 4 else 0.868
    outer_hspace = 0.30

    fig = plt.figure(figsize=figure_size, constrained_layout=False)
    outer = fig.add_gridspec(
        row_count,
        3,
        left=0.072,
        right=0.992,
        bottom=bottom,
        top=top,
        width_ratios=COLUMN_RATIOS,
        wspace=0.18,
        hspace=outer_hspace,
    )

    row_axes: list[tuple[plt.Axes, np.ndarray, plt.Axes]] = []
    for row_index, key in enumerate(row_keys):
        spec = SPECS[key]
        success_ax = fig.add_subplot(outer[row_index, 0])
        middle = outer[row_index, 1].subgridspec(
            2, 2, wspace=0.10, hspace=0.24
        )
        cost_axes = np.asarray([
            fig.add_subplot(middle[0, 0]),
            fig.add_subplot(middle[0, 1]),
            fig.add_subplot(middle[1, 0]),
            fig.add_subplot(middle[1, 1]),
        ]).reshape(2, 2)
        runtime_ax = fig.add_subplot(outer[row_index, 2])

        rows = outer_rows[key]
        _draw_success_gap(
            success_ax,
            rows,
            spec.outer_x_field,
            category_order=spec.values if spec.categorical else None,
            legend_loc="center",
            legend_bbox=(0.43, 0.48) if row_index == 0 else None,
            show_legend=(row_index == 0),
        )
        _draw_outer_metric(
            success_ax,
            rows,
            spec,
            "full_constraint_success_pct",
            "",
        )
        success_ax.set_ylim(0.0, 105.0)
        success_ax.set_yticks((0, 25, 50, 75, 100))

        diagnostic_ylim = _shared_cost_limits(summary, key, ("DRG", "RRS"))
        full_constraint_ylim = _shared_cost_limits(
            summary,
            key,
            ("GA", "MILP"),
        )
        cost_ylims = {
            "DRG": diagnostic_ylim,
            "RRS": diagnostic_ylim,
            "GA": full_constraint_ylim,
            "MILP": full_constraint_ylim,
        }
        for index, (ax, baseline) in enumerate(
            zip(cost_axes.flat, BASELINES)
        ):
            _draw_cost_mini(
                ax,
                paired,
                summary,
                spec,
                baseline,
                show_xlabels=index >= 2,
                show_ylabels=index % 2 == 0,
                shared_ylim=cost_ylims[baseline],
            )

        _draw_outer_metric(
            runtime_ax,
            rows,
            spec,
            "runtime_mean_s",
            "",
        )
        runtime_ax.set_yscale("log")
        row_axes.append((success_ax, cost_axes, runtime_ax))

    fig.legend(
        handles=_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(METHODS),
        frameon=False,
        handlelength=1.8,
        handletextpad=0.35,
        columnspacing=1.05,
    )

    fig.canvas.draw()
    panel_index = 0
    point_y = 3.0 / (72.0 * height)
    point_x = 3.0 / (72.0 * width)
    for row_index, (key, axes_tuple) in enumerate(zip(row_keys, row_axes)):
        spec = SPECS[key]
        success_ax, cost_axes, runtime_ax = axes_tuple
        success_box = success_ax.get_position()
        runtime_box = runtime_ax.get_position()
        middle_left = min(ax.get_position().x0 for ax in cost_axes.flat)
        middle_right = max(ax.get_position().x1 for ax in cost_axes.flat)
        middle_bottom = min(ax.get_position().y0 for ax in cost_axes.flat)
        middle_top = max(ax.get_position().y1 for ax in cost_axes.flat)
        middle_center = (middle_left + middle_right) / 2.0

        panel_boxes = (
            (success_box.x0, success_box.x1, success_box.y1),
            (middle_left, middle_right, middle_top),
            (runtime_box.x0, runtime_box.x1, runtime_box.y1),
        )
        for column_index, (x0, x1, top_y) in enumerate(panel_boxes):
            panel = f"({chr(ord('a') + panel_index)})"
            fig.text(
                x0 - point_x,
                top_y + point_y,
                panel,
                ha="left",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )
            metric_title = (
                "Success rate (%)",
                "Paired cost (k\N{EURO SIGN})",
                "Time (s, log scale)",
            )[column_index]
            panel_title = f"{metric_title} vs. {spec.xlabel}"
            fig.text(
                (x0 + x1) / 2.0,
                top_y + point_y,
                panel_title,
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
            panel_index += 1

    preview = render_preview(fig, str(output_base) + "_preview.png", dpi=220)
    print(f"Preview: {preview}")
    verdict = print_report(audit_layout(fig))
    if verdict == "FAIL":
        plt.close(fig)
        raise RuntimeError(f"layout audit failed for {output_base.name}")
    export_figure(
        fig,
        str(output_base),
        formats=export_formats,
        dpi=600,
        size_inches=figure_size,
        grayscale_preview=False,
        tight=False,
    )
    grayscale = output_base.with_name(
        output_base.name + "_grayscale"
    ).with_suffix(".png")
    with Image.open(output_base.with_suffix(".png")) as image:
        image.convert("L").save(grayscale, dpi=(600, 600))
    print(f"Grayscale: {grayscale}")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--promote",
        action="store_true",
        help="write the manuscript-ready figure assets",
    )
    args = parser.parse_args(argv)

    _configure_style()
    paired = load_all_paired()
    summary = bootstrap_summary(paired)
    output_dir = FORMAL_DIR if args.promote else OUTPUT_DIR
    requirement_base = (
        FORMAL_REQUIREMENT_BASE if args.promote else REQUIREMENT_BASE
    )
    resource_base = FORMAL_RESOURCE_BASE if args.promote else RESOURCE_BASE
    combined_base = FORMAL_COMBINED_BASE if args.promote else COMBINED_BASE
    output_dir.mkdir(parents=True, exist_ok=True)
    _build_figure(
        ("reliability", "realtime"),
        paired,
        summary,
        requirement_base,
        REQUIREMENT_SIZE,
    )
    _build_figure(
        ("storage", "asil"),
        paired,
        summary,
        resource_base,
        RESOURCE_SIZE,
    )
    _build_figure(
        ("reliability", "realtime", "storage", "asil"),
        paired,
        summary,
        combined_base,
        COMBINED_SIZE,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
