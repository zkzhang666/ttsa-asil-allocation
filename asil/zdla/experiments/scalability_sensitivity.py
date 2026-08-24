#!/usr/bin/env python3
"""Paired TGG scalability study with one fixed initial-memory ratio."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import statistics
import sys
import time
from copy import deepcopy
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.asil_capability_sensitivity import (  # noqa: E402
    _uniform_csv_rows,
)
from experiments.literature_baselines import (  # noqa: E402
    BASELINE_IMPLEMENTATION_REVISION,
    HU_DECOMPOSITION_BONUS_ETA,
    run_drg,
    run_rrs,
)
from experiments.method_identity import (  # noqa: E402
    FORMAL_METHOD,
    canonicalize_result_payload,
)
from experiments.reliability_requirement_sensitivity import (  # noqa: E402
    _add_checkpoint_argument,
    _build_environment as _build_real_benchmark_environment,
    _atomic_write_json,
    _checkpoint_due,
    _mean_ci,
    _normalized_result,
    _relaxed_maximum_reliability,
    _run_timed,
    _wilson_interval,
    _write_csv,
)
from experiments.tgg_50_pilot import TGGSummaryEnvironment  # noqa: E402
from experiments.two_stage_scheme_method import (  # noqa: E402
    derive_initial_cost_memory_reference_rt,
    run_method,
)


METHODS = (FORMAL_METHOD, "DRG", "RRS")
DEFAULT_TASK_COUNTS = tuple(range(50, 201, 10))
DEFAULT_ECU_COUNTS = (10, 20, 30, 40, 50)
FIXED_TASK_ECUS = 24
FIXED_ECU_TASKS = 100
CANONICAL_TASKS = 200
CANONICAL_ECUS = 50
REAL_BENCHMARK_ECUS = 16
EXPERIMENT_REVISION = "paired_tgg_real_benchmark_rho_mem_v2"


def _summary_path(task_count):
    path = REPOSITORY_ROOT / "TGG_data" / f"dag_summary_{task_count}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"missing TGG summary: {path}")
    return path


@lru_cache(maxsize=64)
def _canonical_pool(seed):
    return TGGSummaryEnvironment(
        _summary_path(CANONICAL_TASKS),
        seed,
        ecu_count=CANONICAL_ECUS,
    )


@lru_cache(maxsize=256)
def _topology_skeleton(task_count, seed):
    # Always build the skeleton with the maximum ECU count so its random
    # stream cannot depend on the target platform size.
    return TGGSummaryEnvironment(
        _summary_path(task_count),
        seed,
        ecu_count=CANONICAL_ECUS,
    )


def _copy_task_node_matrix(source, tasks, nodes):
    return {
        task: {
            level: {node: source[task][level][node] for node in nodes}
            for level in source[task]
        }
        for task in tasks
    }


def build_paired_environment(task_count, ecu_count, seed):
    """Build one scale point from a seed-specific canonical parameter pool."""
    if task_count > CANONICAL_TASKS:
        raise ValueError(f"task_count cannot exceed {CANONICAL_TASKS}")
    if ecu_count > CANONICAL_ECUS:
        raise ValueError(f"ecu_count cannot exceed {CANONICAL_ECUS}")

    canonical = _canonical_pool(seed)
    env = deepcopy(_topology_skeleton(task_count, seed))
    tasks = list(env.tasks)
    nodes = list(canonical.nodes)[:ecu_count]

    env.nodes = {node: deepcopy(canonical.nodes[node]) for node in nodes}
    env.num_high_ecus = sum(env.nodes[node]["is_high"] for node in nodes)
    env.num_low_ecus = ecu_count - env.num_high_ecus
    env.req_asil = {task: "D" for task in tasks}
    env.task_mem = {
        task: deepcopy(canonical.task_mem[task]) for task in tasks
    }
    env.dev_cost = {
        task: deepcopy(canonical.dev_cost[task]) for task in tasks
    }
    env.deploy_factor = {
        task: {
            node: canonical.deploy_factor[task][node] for node in nodes
        }
        for task in tasks
    }
    env.base_wcet = _copy_task_node_matrix(
        canonical.base_wcet,
        tasks,
        nodes,
    )
    env.task_asil_wcet_base = _copy_task_node_matrix(
        canonical.task_asil_wcet_base,
        tasks,
        nodes,
    )
    env.wcet_jitter = _copy_task_node_matrix(
        canonical.wcet_jitter,
        tasks,
        nodes,
    )
    env.comm_factor = {
        (source, target): canonical.comm_factor[(source, target)]
        for source in nodes
        for target in nodes
    }
    return env


def initial_memory_ratio(env):
    demand = sum(env.task_mem[task]["D"] for task in env.tasks)
    capacity = sum(properties["mem"] for properties in env.nodes.values())
    return capacity / demand


@lru_cache(maxsize=64)
def real_benchmark_memory_ratio(seed):
    """Return the seed-paired ratio from the 31-task/16-ECU benchmark."""
    env = _build_real_benchmark_environment(seed, REAL_BENCHMARK_ECUS)
    return initial_memory_ratio(env)


def _target_memory_ratio(args, seed):
    if args.memory_ratio_source == "real-benchmark":
        return real_benchmark_memory_ratio(seed)
    return args.memory_ratio


def scale_to_memory_ratio(env, target_ratio):
    if target_ratio <= 0.0:
        raise ValueError("target memory ratio must be positive")
    configured = deepcopy(env)
    current = initial_memory_ratio(configured)
    scale = target_ratio / current
    for properties in configured.nodes.values():
        properties["mem"] *= scale
    actual = initial_memory_ratio(configured)
    if abs(actual - target_ratio) > 1e-10:
        raise AssertionError("failed to establish the target memory ratio")
    return configured, scale


def _condition_payloads(args):
    payloads = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        target_ratio = _target_memory_ratio(args, seed)
        for task_count in args.task_counts:
            payloads.append((
                "tasks",
                task_count,
                task_count,
                args.fixed_task_ecus,
                seed,
                args.rho,
                args.gamma,
                target_ratio,
                args.timeout,
            ))
        for ecu_count in args.ecu_counts:
            payloads.append((
                "ecus",
                ecu_count,
                args.fixed_ecu_tasks,
                ecu_count,
                seed,
                args.rho,
                args.gamma,
                target_ratio,
                args.timeout,
            ))
    return payloads


def _condition_key(axis, value, seed):
    return f"{axis}:{value}:seed:{seed}"


def _run_condition(payload):
    (
        axis,
        scale_value,
        task_count,
        ecu_count,
        seed,
        rho,
        gamma,
        memory_ratio,
        timeout_s,
    ) = payload
    base_env = build_paired_environment(task_count, ecu_count, seed)
    base_ratio = initial_memory_ratio(base_env)
    env, capacity_scale = scale_to_memory_ratio(base_env, memory_ratio)
    relaxed_maximum, task_maxima = _relaxed_maximum_reliability(env)
    r_req = rho * relaxed_maximum
    reference_rt, reference = derive_initial_cost_memory_reference_rt(env, 1.0)
    common = {
        "axis": axis,
        "scale_value": scale_value,
        "tasks": task_count,
        "ecus": ecu_count,
        "seed": seed,
        "rho": rho,
        "gamma": gamma,
        "rho_mem_target": memory_ratio,
        "rho_mem_unscaled": base_ratio,
        "rho_mem_actual": initial_memory_ratio(env),
        "capacity_scale": capacity_scale,
        "R_max_relaxed": relaxed_maximum,
        "R_req": r_req,
        "RT_reference": reference_rt,
        "RT_req": None if reference_rt is None else gamma * reference_rt,
    }
    if reference_rt is None:
        return {
            "key": _condition_key(axis, scale_value, seed),
            "status": "REFERENCE_FAIL",
            "condition": common,
            "task_maxima": task_maxima,
            "reference": reference,
            "runs": [],
        }

    rt_req = gamma * reference_rt
    calls = (
        (
            FORMAL_METHOD,
            lambda: run_method(
                deepcopy(env),
                r_req,
                rt_req=rt_req,
                gamma=gamma,
            ),
        ),
        ("DRG", lambda: run_drg(deepcopy(env), r_req, rt_req)),
        ("RRS", lambda: run_rrs(deepcopy(env), r_req, rt_req)),
    )
    runs = []
    for method, function in calls:
        result, wall_runtime, error = _run_timed(timeout_s, function)
        runs.append({
            **common,
            "RT_req": rt_req,
            **_normalized_result(
                method,
                result,
                wall_runtime,
                r_req,
                rt_req,
                error,
            ),
        })
    return {
        "key": _condition_key(axis, scale_value, seed),
        "status": "OK",
        "condition": common,
        "task_maxima": task_maxima,
        "reference": reference,
        "runs": runs,
    }


def _summarize(completed):
    raw_rows = [
        row
        for result in completed.values()
        for row in result.get("runs", ())
    ]
    summary_rows = []
    axes = (
        ("tasks", sorted({row["scale_value"] for row in raw_rows if row["axis"] == "tasks"})),
        ("ecus", sorted({row["scale_value"] for row in raw_rows if row["axis"] == "ecus"})),
    )
    for axis, values in axes:
        for scale_value in values:
            scale_rows = [
                row for row in raw_rows
                if row["axis"] == axis and row["scale_value"] == scale_value
            ]
            for method in METHODS:
                rows = [row for row in scale_rows if row["method"] == method]
                total = len(rows)
                original = [row for row in rows if row["original_scope_success"]]
                full = [row for row in rows if row["full_constraint_success"]]
                original_low, original_high = _wilson_interval(len(original), total)
                full_low, full_high = _wilson_interval(len(full), total)
                cost_mean, cost_ci, cost_n = _mean_ci(row["cost"] for row in original)
                full_cost_mean, full_cost_ci, full_cost_n = _mean_ci(
                    row["cost"] for row in full
                )
                runtime_mean, runtime_ci, runtime_n = _mean_ci(
                    row["wall_runtime_s"] for row in rows
                )
                summary_rows.append({
                    "axis": axis,
                    "scale_value": scale_value,
                    "tasks": scale_rows[0]["tasks"] if scale_rows else None,
                    "ecus": scale_rows[0]["ecus"] if scale_rows else None,
                    "method": method,
                    "total_runs": total,
                    "rho_mem_actual_mean": (
                        statistics.fmean(row["rho_mem_actual"] for row in rows)
                        if rows else None
                    ),
                    "original_scope_successes": len(original),
                    "original_scope_success_pct": 100.0 * len(original) / total if total else None,
                    "original_success_ci_low_pct": 100.0 * original_low if original_low is not None else None,
                    "original_success_ci_high_pct": 100.0 * original_high if original_high is not None else None,
                    "full_constraint_successes": len(full),
                    "full_constraint_success_pct": 100.0 * len(full) / total if total else None,
                    "full_success_ci_low_pct": 100.0 * full_low if full_low is not None else None,
                    "full_success_ci_high_pct": 100.0 * full_high if full_high is not None else None,
                    "original_cost_mean_keuro": cost_mean,
                    "original_cost_ci95_keuro": cost_ci,
                    "original_cost_n": cost_n,
                    "full_cost_mean_keuro": full_cost_mean,
                    "full_cost_ci95_keuro": full_cost_ci,
                    "full_cost_n": full_cost_n,
                    "runtime_mean_s": runtime_mean,
                    "runtime_ci95_s": runtime_ci,
                    "runtime_n": runtime_n,
                    "timeouts": sum(row["status"] == "TIMEOUT" for row in rows),
                    "errors": sum(row["status"] == "ERROR" for row in rows),
                })
    return raw_rows, summary_rows


def _configuration(args):
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    return {
        "experiment_revision": EXPERIMENT_REVISION,
        "baseline_implementation_revision": BASELINE_IMPLEMENTATION_REVISION,
        "hu_decomposition_bonus_eta": HU_DECOMPOSITION_BONUS_ETA,
        "task_counts": list(args.task_counts),
        "fixed_task_ecus": args.fixed_task_ecus,
        "ecu_counts": list(args.ecu_counts),
        "fixed_ecu_tasks": args.fixed_ecu_tasks,
        "seeds": seeds,
        "rho": args.rho,
        "gamma": args.gamma,
        "rho_mem_source": args.memory_ratio_source,
        "rho_mem_fixed_target": (
            args.memory_ratio
            if args.memory_ratio_source == "fixed"
            else None
        ),
        "rho_mem_targets_by_seed": {
            str(seed): _target_memory_ratio(args, seed)
            for seed in seeds
        },
        "timeout_s_per_method": args.timeout,
        "workers": args.workers,
        "methods": list(METHODS),
        "all_tasks_required_asil": "D",
        "all_ecu_capabilities": "D",
        "parameter_pairing": (
            "one 200-task/50-ECU canonical physical-parameter pool per seed; "
            "task-count points use task prefixes and 24 fixed ECUs; ECU-count "
            "points use the same 100-task graph and fixed ECU prefixes"
        ),
        "memory_control": (
            "scale all ECU capacities proportionally at every seed/scale point "
            "so total ECU capacity / original ASIL-D task memory equals the "
            "same seed's 31-task/16-ECU real-benchmark ratio"
            if args.memory_ratio_source == "real-benchmark"
            else
            "scale all ECU capacities proportionally at every seed/scale point "
            "so total ECU capacity / original ASIL-D task memory equals target"
        ),
        "development_cost_aggregation": (
            "mean over each method's original-scope successful runs at each "
            "scale point; failures excluded"
        ),
    }


def _write_checkpoint(
    path,
    configuration,
    completed,
    elapsed_s,
    write_csv=False,
):
    raw_rows, summary_rows = _summarize(completed)
    expected = (
        len(configuration["seeds"])
        * (len(configuration["task_counts"]) + len(configuration["ecu_counts"]))
    )
    payload = {
        "status": "COMPLETE" if len(completed) == expected else "PARTIAL",
        "configuration": configuration,
        "completed_conditions": len(completed),
        "expected_conditions": expected,
        "elapsed_s": elapsed_s,
        "condition_results": [completed[key] for key in sorted(completed)],
        "summary": summary_rows,
    }
    _atomic_write_json(path, payload)
    if write_csv:
        _write_csv(
            path.with_name(path.stem + "_raw.csv"),
            _uniform_csv_rows(raw_rows),
        )
        _write_csv(path.with_name(path.stem + "_summary.csv"), summary_rows)


def _print_summary(summary_rows):
    print("\n=== Scalability summary ===")
    print(f"{'axis':>5} {'value':>5} {'method':>6} {'orig.':>7} {'full':>7} {'cost':>10} {'time(s)':>11}")
    print("-" * 62)
    for row in summary_rows:
        cost = row["original_cost_mean_keuro"]
        runtime = row["runtime_mean_s"]
        print(
            f"{row['axis']:>5} {row['scale_value']:>5} {row['method']:>6} "
            f"{row['original_scope_success_pct']:>6.1f}% "
            f"{row['full_constraint_success_pct']:>6.1f}% "
            f"{('-' if cost is None else f'{cost:.2f}'):>10} "
            f"{('-' if runtime is None else f'{runtime:.4f}'):>11}"
        )


def _parse_args():
    parser = argparse.ArgumentParser(description="Run the paired TGG scalability study.")
    parser.add_argument("--task-counts", nargs="+", type=int, default=DEFAULT_TASK_COUNTS)
    parser.add_argument("--fixed-task-ecus", type=int, default=FIXED_TASK_ECUS)
    parser.add_argument("--ecu-counts", nargs="+", type=int, default=DEFAULT_ECU_COUNTS)
    parser.add_argument("--fixed-ecu-tasks", type=int, default=FIXED_ECU_TASKS)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument(
        "--memory-ratio-source",
        choices=("real-benchmark", "fixed"),
        default="real-benchmark",
    )
    parser.add_argument(
        "--memory-ratio",
        type=float,
        default=2.1,
        help="Target used only with --memory-ratio-source=fixed.",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "results"
            / "scalability_sensitivity_tgg_50seeds_rho096_gamma100_rhomem_real_benchmark.json"
        ),
    )
    _add_checkpoint_argument(parser)
    args = parser.parse_args()
    args.task_counts = tuple(dict.fromkeys(args.task_counts))
    args.ecu_counts = tuple(dict.fromkeys(args.ecu_counts))
    if not args.task_counts or not args.ecu_counts:
        parser.error("both scale axes require at least one point")
    if args.workers < 1 or args.seeds < 1:
        parser.error("workers and seeds must be positive")
    return args


def main():
    args = _parse_args()
    configuration = _configuration(args)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = {}
    previous_elapsed = 0.0
    if output.is_file() and not args.restart:
        existing = canonicalize_result_payload(
            json.loads(output.read_text(encoding="utf-8"))
        )
        if existing.get("configuration") != configuration:
            raise SystemExit("existing checkpoint uses a different configuration")
        completed = {
            item["key"]: item for item in existing.get("condition_results", ())
        }
        previous_elapsed = float(existing.get("elapsed_s", 0.0))

    payloads = [
        payload for payload in _condition_payloads(args)
        if _condition_key(payload[0], payload[1], payload[4]) not in completed
    ]
    expected = len(completed) + len(payloads)
    ratio_description = (
        "seed-paired real benchmark"
        if args.memory_ratio_source == "real-benchmark"
        else f"fixed {args.memory_ratio:.3f}"
    )
    print(
        f"Scalability: task counts={args.task_counts} at K={args.fixed_task_ecus}; "
        f"ECUs={args.ecu_counts} at N={args.fixed_ecu_tasks}; "
        f"seeds={args.seeds}, rho_mem={ratio_description}, "
        f"workers={args.workers}, timeout={args.timeout:.0f}s/method",
        flush=True,
    )
    started = time.perf_counter()

    processed = 0

    def accept(result):
        nonlocal processed
        completed[result["key"]] = result
        processed += 1
        elapsed = previous_elapsed + time.perf_counter() - started
        if _checkpoint_due(processed, args.checkpoint_every):
            _write_checkpoint(output, configuration, completed, elapsed)
        runs = result.get("runs", ())
        full = sum(row["full_constraint_success"] for row in runs)
        print(
            f"[{len(completed):04d}/{expected}] {result['key']}, "
            f"status={result['status']}, full={full}/{len(runs)}, "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    if args.workers == 1:
        for payload in payloads:
            accept(_run_condition(payload))
    elif payloads:
        with multiprocessing.Pool(args.workers) as pool:
            for result in pool.imap_unordered(_run_condition, payloads):
                accept(result)

    elapsed = previous_elapsed + time.perf_counter() - started
    _write_checkpoint(
        output,
        configuration,
        completed,
        elapsed,
        write_csv=True,
    )
    _, summary_rows = _summarize(completed)
    _print_summary(summary_rows)
    print(f"\nJSON: {output}")
    print(f"Raw CSV: {output.with_name(output.stem + '_raw.csv')}")
    print(f"Summary CSV: {output.with_name(output.stem + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
