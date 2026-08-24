#!/usr/bin/env python3
"""Generate the scalability figure with paired-cost mini-panels.

The success-rate and runtime columns retain the published scalability data.
Each middle cell is replaced by a compact 2x2 grid comparing TTSA with DRG,
RRS, GA, and certified-optimal MILP on baseline-specific common-success seeds.
By default the script writes local previews; ``--promote`` writes the
manuscript-ready asset.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / ".matplotlib-cache"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

import plot_real_benchmark_sensitivity as nested


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent.parent
FIGURE_INPUTS = PROJECT_ROOT / "data" / "figure_inputs"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "advanced"
FORMAL_DIR = WORKSPACE_ROOT / "tex_chinese" / "figure"

SCALABILITY_INPUTS = FIGURE_INPUTS / "scalability"
CORE_RAW = SCALABILITY_INPUTS / "ttsa_drg_rrs_raw.csv"
GA_TASK_RAW = SCALABILITY_INPUTS / "ga" / "tasks_raw.csv"
GA_ECU_RAW = SCALABILITY_INPUTS / "ga" / "ecus_raw.csv"
MILP_TASK_RAW = SCALABILITY_INPUTS / "milp" / "tasks_raw.csv"
MILP_ECU_RAW = SCALABILITY_INPUTS / "milp" / "ecus_raw.csv"
CORE_SUMMARY = SCALABILITY_INPUTS / "ttsa_drg_rrs_summary.csv"
GA_TASK_SUMMARY = SCALABILITY_INPUTS / "ga" / "tasks_summary.csv"
GA_ECU_SUMMARY = SCALABILITY_INPUTS / "ga" / "ecus_summary.csv"
MILP_TASK_SUMMARY = SCALABILITY_INPUTS / "milp" / "tasks_summary.csv"

OUTPUT_BASE = OUTPUT_DIR / "scalability_sensitivity_paired_cost_2x3"
FORMAL_BASE = FORMAL_DIR / "scalability_sensitivity_paired_cost_2x3"

BASELINES = ("DRG", "RRS", "GA", "MILP")
METHODS = ("TTSA", "DRG", "RRS", "GA", "MILP")
DRAW_ORDER = ("DRG", "RRS", "TTSA", "GA", "MILP")
GAP_METHODS = ("DRG", "RRS")
STYLES = {
    "TTSA": {"color": "#B2182B", "marker": "o"},
    "DRG": {"color": "#E69F00", "marker": "s"},
    "RRS": {"color": "#4D4D4D", "marker": "D"},
    "GA": {"color": "#0072B2", "marker": "^"},
    "MILP": {"color": "#009E73", "marker": "v"},
}
# Compact IEEE double-column canvas.  Width and typography stay fixed while
# vertical whitespace and panel height are reduced to the readable minimum.
FIGURE_SIZE = (7.16, 2.85)
COLUMN_RATIOS = (1.0, 1.0, 1.0)
BOOTSTRAP_DRAWS = 10_000

SPECS = {
    "tasks": nested.ExperimentSpec(
        key="tasks",
        condition_name="scale_value",
        values=tuple(range(50, 201, 10)),
        xlabel=r"$N$",
        outer_x_field="scale_value",
        ticks=(50, 100, 150, 200),
        xlim=(45.0, 205.0),
        decimals=0,
    ),
    "ecus": nested.ExperimentSpec(
        key="ecus",
        condition_name="scale_value",
        values=(10, 20, 30, 40, 50),
        xlabel=r"$K$",
        outer_x_field="scale_value",
        ticks=(10, 20, 30, 40, 50),
        xlim=(8.0, 52.0),
        decimals=0,
    ),
}

from figure_utils import (  # noqa: E402
    audit_layout,
    export_figure,
    print_report,
    render_preview,
    setup_style,
)


def _truthy(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes"})
    )


def _finite_positive(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.notna() & np.isfinite(values) & values.gt(0.0)


def _assert_unique(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    duplicate = frame.duplicated(keys, keep=False)
    if duplicate.any():
        sample = frame.loc[duplicate, keys].head(5).to_dict("records")
        raise ValueError(f"duplicate {label} keys {keys}: {sample}")


def _normalize_keys(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["axis"] = result["axis"].astype(str)
    result["scale_value"] = pd.to_numeric(
        result["scale_value"], errors="raise"
    ).astype(int)
    result["seed"] = pd.to_numeric(result["seed"], errors="raise").astype(int)
    return result


def _load_core_deployable() -> pd.DataFrame:
    core = _normalize_keys(pd.read_csv(CORE_RAW))
    core["cost_keuro"] = pd.to_numeric(core["cost"], errors="coerce")
    keep = _truthy(core["full_constraint_success"]) & _finite_positive(
        core["cost_keuro"]
    )
    core = core.loc[
        keep,
        ["axis", "scale_value", "seed", "method", "cost_keuro"],
    ].copy()
    for method in ("TTSA", "DRG", "RRS"):
        _assert_unique(
            core.loc[core["method"].eq(method)],
            ["axis", "scale_value", "seed"],
            method,
        )
    return core


def _load_ga_deployable() -> pd.DataFrame:
    ga = pd.concat(
        (pd.read_csv(GA_TASK_RAW), pd.read_csv(GA_ECU_RAW)),
        ignore_index=True,
    )
    ga = _normalize_keys(ga)
    ga["cost_keuro"] = pd.to_numeric(
        ga["development_cost_keuro"], errors="coerce"
    )
    violation = pd.to_numeric(ga["total_violation"], errors="coerce")
    keep = (
        _truthy(ga["feasible"])
        & violation.notna()
        & violation.abs().le(1e-9)
        & _finite_positive(ga["cost_keuro"])
    )
    ga = ga.loc[
        keep, ["axis", "scale_value", "seed", "cost_keuro"]
    ].copy()
    _assert_unique(ga, ["axis", "scale_value", "seed"], "GA")
    return ga


def _load_milp_deployable_optima() -> pd.DataFrame:
    milp = pd.concat(
        (pd.read_csv(MILP_TASK_RAW), pd.read_csv(MILP_ECU_RAW)),
        ignore_index=True,
        sort=False,
    )
    milp = _normalize_keys(milp)
    raw_cost = pd.to_numeric(milp["cost_keuro"], errors="coerce")
    validated_cost = pd.to_numeric(
        milp.get(
            "validated_cost_keuro",
            pd.Series(np.nan, index=milp.index),
        ),
        errors="coerce",
    )
    milp["cost_keuro"] = validated_cost.fillna(raw_cost)

    strict_raw = milp.get(
        "strict_validation_valid",
        pd.Series(pd.NA, index=milp.index, dtype="object"),
    )
    strict_known = strict_raw.notna() & strict_raw.astype("string").str.strip().ne("")
    strict_ok = (~strict_known) | _truthy(strict_raw)
    keep = (
        _truthy(milp["certified_optimal"])
        & _truthy(milp["feasible_incumbent"])
        & strict_ok
        & _finite_positive(milp["cost_keuro"])
    )
    milp = milp.loc[
        keep, ["axis", "scale_value", "seed", "cost_keuro"]
    ].copy()
    _assert_unique(
        milp,
        ["axis", "scale_value", "seed"],
        "certified-optimal validated MILP",
    )
    return milp


def _tested_conditions(axis_name: str, baseline: str) -> tuple[int, ...]:
    values = SPECS[axis_name].values
    if baseline in {"GA", "MILP"}:
        limit = 100 if axis_name == "tasks" else 30
        return tuple(int(value) for value in values if int(value) <= limit)
    return tuple(int(value) for value in values)


def build_paired_data() -> pd.DataFrame:
    core = _load_core_deployable()
    ttsa = core.loc[
        core["method"].eq("TTSA"),
        ["axis", "scale_value", "seed", "cost_keuro"],
    ].rename(columns={"cost_keuro": "ttsa_cost_keuro"})
    baselines = {
        method: core.loc[
            core["method"].eq(method),
            ["axis", "scale_value", "seed", "cost_keuro"],
        ].rename(columns={"cost_keuro": "baseline_cost_keuro"})
        for method in ("DRG", "RRS")
    }
    baselines["GA"] = _load_ga_deployable().rename(
        columns={"cost_keuro": "baseline_cost_keuro"}
    )
    baselines["MILP"] = _load_milp_deployable_optima().rename(
        columns={"cost_keuro": "baseline_cost_keuro"}
    )

    frames: list[pd.DataFrame] = []
    for baseline, baseline_data in baselines.items():
        pair = ttsa.merge(
            baseline_data,
            on=["axis", "scale_value", "seed"],
            how="inner",
            validate="one_to_one",
        )
        pair["experiment"] = pair["axis"]
        pair["condition_name"] = "scale_value"
        pair["condition_value"] = pair["scale_value"]
        pair["baseline"] = baseline
        pair["delta_cost_keuro"] = (
            pair["ttsa_cost_keuro"] - pair["baseline_cost_keuro"]
        )
        pair["delta_cost_pct"] = (
            100.0 * pair["delta_cost_keuro"] / pair["baseline_cost_keuro"]
        )
        pair["eligibility_rule"] = (
            "TTSA and baseline full-constraint deployable"
            if baseline != "MILP"
            else "TTSA deployable and MILP certified optimal after validation"
        )
        frames.append(pair)

    paired = pd.concat(frames, ignore_index=True)
    paired = paired[
        [
            "experiment",
            "condition_name",
            "condition_value",
            "axis",
            "scale_value",
            "seed",
            "baseline",
            "ttsa_cost_keuro",
            "baseline_cost_keuro",
            "delta_cost_keuro",
            "delta_cost_pct",
            "eligibility_rule",
        ]
    ].sort_values(
        ["experiment", "baseline", "condition_value", "seed"],
        ignore_index=True,
    )
    _assert_unique(
        paired,
        ["experiment", "baseline", "condition_value", "seed"],
        "paired scalability",
    )
    numeric = paired[
        [
            "ttsa_cost_keuro",
            "baseline_cost_keuro",
            "delta_cost_keuro",
            "delta_cost_pct",
        ]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("paired scalability costs contain non-finite values")
    return paired


def bootstrap_summary(paired: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for axis_index, axis_name in enumerate(SPECS):
        axis_data = paired.loc[paired["experiment"].eq(axis_name)]
        for baseline_index, baseline in enumerate(BASELINES):
            baseline_data = axis_data.loc[axis_data["baseline"].eq(baseline)]
            for condition_index, condition in enumerate(
                _tested_conditions(axis_name, baseline)
            ):
                data = baseline_data.loc[
                    baseline_data["condition_value"].eq(condition),
                    ["ttsa_cost_keuro", "baseline_cost_keuro"],
                ]
                n = len(data)
                # A zero-sized cohort has no cost estimate to display.  Keep
                # that scale point blank and exclude it from the in-panel n
                # range; n=1 remains a valid observed pair.
                if n == 0:
                    continue
                row = {
                    "experiment": axis_name,
                    "condition_value": condition,
                    "baseline": baseline,
                    "n": n,
                    "ttsa_mean": np.nan,
                    "ttsa_low": np.nan,
                    "ttsa_high": np.nan,
                    "baseline_mean": np.nan,
                    "baseline_low": np.nan,
                    "baseline_high": np.nan,
                }
                costs = data.to_numpy(dtype=float)
                rng = np.random.default_rng(
                    20260823
                    + 100_003 * axis_index
                    + 1_009 * baseline_index
                    + condition_index
                )
                indices = rng.integers(
                    0, n, size=(BOOTSTRAP_DRAWS, n)
                )
                means = costs[indices].mean(axis=1)
                low, high = np.quantile(means, [0.025, 0.975], axis=0)
                row.update({
                    "ttsa_mean": float(costs[:, 0].mean()),
                    "ttsa_low": float(low[0]),
                    "ttsa_high": float(high[0]),
                    "baseline_mean": float(costs[:, 1].mean()),
                    "baseline_low": float(low[1]),
                    "baseline_high": float(high[1]),
                })
                rows.append(row)
    return pd.DataFrame(rows)


def _optional_bool(value) -> bool | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"invalid Boolean value: {value!r}")


def _load_summary(path: Path, *, original_scope: bool) -> list[dict]:
    frame = pd.read_csv(path)
    required = {
        "axis",
        "scale_value",
        "method",
        "full_constraint_success_pct",
        "runtime_mean_s",
    }
    if original_scope:
        required.add("original_scope_success_pct")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    rows: list[dict] = []
    for record in frame.loc[:, list(required)].to_dict("records"):
        full_success = float(record["full_constraint_success_pct"])
        rows.append({
            "axis": str(record["axis"]),
            "scale_value": int(record["scale_value"]),
            "method": str(record["method"]),
            "original_scope_success_pct": (
                float(record["original_scope_success_pct"])
                if original_scope
                else full_success
            ),
            "full_constraint_success_pct": full_success,
            "runtime_mean_s": float(record["runtime_mean_s"]),
        })
    return rows


def _load_milp_ecu_summary() -> list[dict]:
    frame = _normalize_keys(pd.read_csv(MILP_ECU_RAW))
    required = {
        "axis",
        "scale_value",
        "seed",
        "method",
        "feasible_incumbent",
        "strict_validation_valid",
        "total_job_runtime_s",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{MILP_ECU_RAW} lacks columns: {sorted(missing)}")
    if not frame["axis"].eq("ecus").all() or not frame["method"].eq("MILP").all():
        raise ValueError("MILP ECU input must contain only ECU-axis MILP rows")
    _assert_unique(frame, ["scale_value", "seed"], "MILP ECU")

    rows: list[dict] = []
    for scale_value, group in frame.groupby("scale_value", sort=True):
        if len(group) != 50:
            raise ValueError(
                f"MILP K={scale_value} must contain 50 seeds, got {len(group)}"
            )
        deployable: list[bool] = []
        for record in group.to_dict("records"):
            feasible = _optional_bool(record["feasible_incumbent"]) is True
            strict = _optional_bool(record["strict_validation_valid"])
            deployable.append(feasible if strict is None else strict)
        runtimes = pd.to_numeric(group["total_job_runtime_s"], errors="raise")
        success_pct = 100.0 * sum(deployable) / len(deployable)
        rows.append({
            "axis": "ecus",
            "scale_value": int(scale_value),
            "method": "MILP",
            "original_scope_success_pct": success_pct,
            "full_constraint_success_pct": success_pct,
            "runtime_mean_s": float(runtimes.mean()),
        })
    if {row["scale_value"] for row in rows} != {10, 20, 30}:
        raise ValueError("MILP ECU results must cover K=10, 20, and 30")
    return rows


def _load_outer_rows() -> list[dict]:
    rows = _load_summary(CORE_SUMMARY, original_scope=True)
    ga_tasks = _load_summary(GA_TASK_SUMMARY, original_scope=False)
    ga_ecus = _load_summary(GA_ECU_SUMMARY, original_scope=False)
    milp_tasks = _load_summary(MILP_TASK_SUMMARY, original_scope=False)
    expected = {
        ("tasks", "GA"): {50, 60, 70, 80, 90, 100},
        ("ecus", "GA"): {10, 20, 30},
        ("tasks", "MILP"): {50, 60, 70, 80, 90, 100},
    }
    for subset, key in (
        (ga_tasks, ("tasks", "GA")),
        (ga_ecus, ("ecus", "GA")),
        (milp_tasks, ("tasks", "MILP")),
    ):
        axis_name, method = key
        if any(row["axis"] != axis_name or row["method"] != method for row in subset):
            raise ValueError(f"invalid {method} {axis_name} summary")
        if {row["scale_value"] for row in subset} != expected[key]:
            raise ValueError(f"incomplete {method} {axis_name} summary")
        rows.extend(subset)
    rows.extend(_load_milp_ecu_summary())
    return rows


def _series(rows: list[dict], axis_name: str, method: str) -> list[dict]:
    return sorted(
        (
            row for row in rows
            if row["axis"] == axis_name and row["method"] == method
        ),
        key=lambda row: row["scale_value"],
    )


def _draw_success_gap(
    ax: plt.Axes,
    rows: list[dict],
    axis_name: str,
    *,
    show_legend: bool,
    legend_loc: str,
    legend_bbox=None,
) -> None:
    for method in GAP_METHODS:
        points = _series(rows, axis_name, method)
        xs = np.asarray([point["scale_value"] for point in points])
        scheduling = np.asarray([
            point["original_scope_success_pct"] for point in points
        ])
        deployable = np.asarray([
            point["full_constraint_success_pct"] for point in points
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
            markersize=3.3,
            markerfacecolor="white",
            markeredgewidth=0.7,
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


def _configure_style() -> None:
    setup_style(
        journal="ieee",
        lang="en",
        use_sciplots=True,
        constrained_layout=False,
    )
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


def _draw_outer_metric(
    ax: plt.Axes,
    rows: list[dict],
    axis_name: str,
    field: str,
    ylabel: str,
) -> None:
    spec = SPECS[axis_name]
    for method in DRAW_ORDER:
        points = _series(rows, axis_name, method)
        if not points:
            continue
        xs = np.asarray([point["scale_value"] for point in points], dtype=float)
        ys = np.asarray([
            np.nan if point[field] is None else float(point[field])
            for point in points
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


def build_figure(
    paired: pd.DataFrame,
    summary: pd.DataFrame,
    output_base: Path = OUTPUT_BASE,
    figure_size: tuple[float, float] = FIGURE_SIZE,
    export_formats: tuple[str, ...] = ("pdf", "svg", "png"),
) -> None:
    rows = _load_outer_rows()
    width, height = figure_size
    fig = plt.figure(figsize=figure_size, constrained_layout=False)
    outer = fig.add_gridspec(
        2,
        3,
        left=0.072,
        right=0.992,
        bottom=0.055,
        top=0.868,
        width_ratios=COLUMN_RATIOS,
        wspace=0.18,
        hspace=0.30,
    )

    row_axes: list[tuple[plt.Axes, np.ndarray, plt.Axes]] = []
    for row_index, axis_name in enumerate(SPECS):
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

        _draw_success_gap(
            success_ax,
            rows,
            axis_name,
            show_legend=(row_index == 0),
            legend_loc="center right" if axis_name == "tasks" else "upper right",
            legend_bbox=None if axis_name == "tasks" else (0.98, 0.90),
        )
        _draw_outer_metric(
            success_ax,
            rows,
            axis_name,
            "full_constraint_success_pct",
            "",
        )
        success_ax.set_ylim(0.0, 105.0)
        success_ax.set_yticks((0, 25, 50, 75, 100))

        spec = SPECS[axis_name]
        diagnostic_ylim = nested._shared_cost_limits(
            summary,
            axis_name,
            ("DRG", "RRS"),
        )
        full_constraint_ylim = nested._shared_cost_limits(
            summary,
            axis_name,
            ("GA", "MILP"),
        )
        cost_ylims = {
            "DRG": diagnostic_ylim,
            "RRS": diagnostic_ylim,
            "GA": full_constraint_ylim,
            "MILP": full_constraint_ylim,
        }
        for index, (ax, baseline) in enumerate(zip(cost_axes.flat, BASELINES)):
            nested._draw_cost_mini(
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
            axis_name,
            "runtime_mean_s",
            "",
        )
        runtime_ax.set_yscale("log")
        row_axes.append((success_ax, cost_axes, runtime_ax))

    handles = [
        Line2D(
            [0],
            [0],
            color=STYLES[method]["color"],
            marker=STYLES[method]["marker"],
            linestyle="-",
            linewidth=0.72,
            markersize=3.8,
            markerfacecolor="white",
            label=method,
        )
        for method in METHODS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(handles),
        frameon=False,
        handlelength=1.8,
        handletextpad=0.35,
        columnspacing=1.05,
    )

    fig.canvas.draw()
    panel_index = 0
    point_y = 3.0 / (72.0 * height)
    point_x = 3.0 / (72.0 * width)
    for row_index, (axis_name, axes_tuple) in enumerate(zip(SPECS, row_axes)):
        spec = SPECS[axis_name]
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
        raise RuntimeError("layout audit failed for scalability trial")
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
        help="write the manuscript-ready figure asset",
    )
    args = parser.parse_args(argv)

    _configure_style()
    output_base = FORMAL_BASE if args.promote else OUTPUT_BASE
    output_base.parent.mkdir(parents=True, exist_ok=True)
    paired = build_paired_data()
    summary = bootstrap_summary(paired)
    build_figure(paired, summary, output_base=output_base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
