#!/usr/bin/env python3
"""Run the GA baseline on the paired TGG scalability design."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import statistics
import sys
import time
from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.ga_baseline import (  # noqa: E402
    GA_IMPLEMENTATION_REVISION,
    run_ga_optimization,
)
from experiments.asil_capability_sensitivity import (  # noqa: E402
    _uniform_csv_rows,
)
from experiments.reliability_requirement_sensitivity import (  # noqa: E402
    _atomic_write_json,
    _mean_ci,
    _relaxed_maximum_reliability,
    _wilson_interval,
    _write_csv,
)
from experiments.scalability_sensitivity import (  # noqa: E402
    DEFAULT_ECU_COUNTS,
    FIXED_ECU_TASKS,
    FIXED_TASK_ECUS,
    build_paired_environment,
    initial_memory_ratio,
    real_benchmark_memory_ratio,
    scale_to_memory_ratio,
)
from experiments.two_stage_scheme_method import (  # noqa: E402
    derive_initial_cost_memory_reference_rt,
)


EXPERIMENT_REVISION = "ga_paired_tgg_real_benchmark_rho_mem_v3_pipeline"
DEFAULT_GA_TASK_COUNTS = tuple(range(50, 101, 10))
COMPATIBLE_RESUME_REVISION_TRANSITIONS = {
    (
        "ga_paired_tgg_real_benchmark_rho_mem_v2_scale_barrier",
        EXPERIMENT_REVISION,
    ),
}


def _condition_key(axis, value, seed):
    return f"{axis}:{value}:seed:{seed}"


def _condition_payloads(args):
    payloads = []
    settings = {
        "rho": args.rho,
        "gamma": args.gamma,
        "population": args.population,
        "max_iterations": args.max_iterations,
        "stability_generations": args.stability_generations,
        "crossover_rate": args.crossover_rate,
        "mutation_rate": args.mutation_rate,
        "elite_count": args.elite_count,
        "tournament_size": args.tournament_size,
    }
    seeds = tuple(range(args.seed_start, args.seed_start + args.seeds))
    memory_ratios = {
        seed: real_benchmark_memory_ratio(seed) for seed in seeds
    }
    if args.axis in ("tasks", "both"):
        for task_count in args.task_counts:
            for seed in seeds:
                payloads.append((
                    "tasks",
                    task_count,
                    task_count,
                    args.fixed_task_ecus,
                    seed,
                    memory_ratios[seed],
                    settings,
                ))
    if args.axis in ("ecus", "both"):
        for ecu_count in args.ecu_counts:
            for seed in seeds:
                payloads.append((
                    "ecus",
                    ecu_count,
                    args.fixed_ecu_tasks,
                    ecu_count,
                    seed,
                    memory_ratios[seed],
                    settings,
                ))
    return payloads


def _payload_stages(payloads):
    stages = {}
    for payload in payloads:
        key = (payload[0], payload[1])
        stages.setdefault(key, []).append(payload)
    return [
        (key, stages[key])
        for key in sorted(
            stages,
            key=lambda item: (0 if item[0] == "tasks" else 1, item[1]),
        )
    ]


def _run_condition(payload):
    (
        axis,
        scale_value,
        task_count,
        ecu_count,
        seed,
        memory_ratio,
        settings,
    ) = payload
    key = _condition_key(axis, scale_value, seed)
    try:
        base_env = build_paired_environment(task_count, ecu_count, seed)
        base_ratio = initial_memory_ratio(base_env)
        env, capacity_scale = scale_to_memory_ratio(
            base_env,
            memory_ratio,
        )
        relaxed_maximum, _ = _relaxed_maximum_reliability(env)
        r_req = settings["rho"] * relaxed_maximum
        reference_rt, reference = derive_initial_cost_memory_reference_rt(
            env,
            1.0,
        )
        if reference_rt is None:
            return {
                "key": key,
                "axis": axis,
                "scale_value": scale_value,
                "tasks": task_count,
                "ecus": ecu_count,
                "seed": seed,
                "status": "REFERENCE_FAIL",
                "error": reference.get("status", "UNKNOWN"),
            }

        rt_req = settings["gamma"] * reference_rt
        result = run_ga_optimization(
            deepcopy(env),
            r_req=r_req,
            rt_req=rt_req,
            gamma=settings["gamma"],
            pop_size=settings["population"],
            max_generations=settings["max_iterations"],
            seed=seed,
            crossover_rate=settings["crossover_rate"],
            mutation_rate=settings["mutation_rate"],
            elite_count=settings["elite_count"],
            tournament_size=settings["tournament_size"],
            stability_generations=settings["stability_generations"],
        )
        best = result["best"]
        return {
            "key": key,
            "axis": axis,
            "scale_value": scale_value,
            "tasks": task_count,
            "ecus": ecu_count,
            "seed": seed,
            "rho": settings["rho"],
            "gamma": settings["gamma"],
            "rho_mem_target": memory_ratio,
            "rho_mem_unscaled": base_ratio,
            "rho_mem_actual": initial_memory_ratio(env),
            "capacity_scale": capacity_scale,
            "R_max_relaxed": relaxed_maximum,
            "R_req": r_req,
            "RT_reference_us": reference_rt,
            "RT_req_us": rt_req,
            "status": result["status"],
            "feasible": bool(best["feasible"]),
            "development_cost_keuro": best["development_cost"],
            "response_time_us": best["response_time"],
            "reliability": best["reliability"],
            "max_memory_utilization": best["max_memory_utilization"],
            "total_violation": best["violations"]["total"],
            "fitness_evaluations": result["budget"][
                "fitness_evaluations"
            ],
            "iterations_executed": result["budget"][
                "iterations_executed"
            ],
            "stop_reason": result["termination"]["stop_reason"],
            "runtime_s": result["timing"]["total_seconds"],
            "error": None,
        }
    except Exception as exc:
        return {
            "key": key,
            "axis": axis,
            "scale_value": scale_value,
            "tasks": task_count,
            "ecus": ecu_count,
            "seed": seed,
            "status": "ERROR",
            "feasible": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _summarize(rows):
    summary = []
    for axis in ("tasks", "ecus"):
        values = sorted({
            row["scale_value"]
            for row in rows
            if row["axis"] == axis
        })
        for value in values:
            points = [
                row
                for row in rows
                if row["axis"] == axis
                and row["scale_value"] == value
            ]
            completed = [row for row in points if row["status"] != "ERROR"]
            feasible = [row for row in completed if row.get("feasible")]
            success_low, success_high = _wilson_interval(
                len(feasible),
                len(points),
            )
            cost_mean, cost_ci, cost_n = _mean_ci(
                row["development_cost_keuro"] for row in feasible
            )
            runtime_mean, runtime_ci, runtime_n = _mean_ci(
                row.get("runtime_s") for row in completed
            )
            summary.append({
                "axis": axis,
                "scale_value": value,
                "tasks": points[0]["tasks"] if points else None,
                "ecus": points[0]["ecus"] if points else None,
                "method": "GA",
                "total_runs": len(points),
                "rho_mem_actual_mean": _mean_or_none(
                    row.get("rho_mem_actual") for row in completed
                ),
                "original_scope_successes": len(feasible),
                "original_scope_success_pct": (
                    100.0 * len(feasible) / len(points) if points else None
                ),
                "original_success_ci_low_pct": (
                    100.0 * success_low if success_low is not None else None
                ),
                "original_success_ci_high_pct": (
                    100.0 * success_high if success_high is not None else None
                ),
                "full_constraint_successes": len(feasible),
                "full_constraint_success_pct": (
                    100.0 * len(feasible) / len(points) if points else None
                ),
                "full_success_ci_low_pct": (
                    100.0 * success_low if success_low is not None else None
                ),
                "full_success_ci_high_pct": (
                    100.0 * success_high if success_high is not None else None
                ),
                "original_cost_mean_keuro": cost_mean,
                "original_cost_ci95_keuro": cost_ci,
                "original_cost_n": cost_n,
                "runtime_mean_s": runtime_mean,
                "runtime_ci95_s": runtime_ci,
                "runtime_n": runtime_n,
                "errors": sum(row["status"] == "ERROR" for row in points),
            })
    return summary


def _mean_or_none(values):
    available = [value for value in values if value is not None]
    return statistics.fmean(available) if available else None


def _configuration(args):
    return {
        "experiment_revision": EXPERIMENT_REVISION,
        "ga_implementation_revision": GA_IMPLEMENTATION_REVISION,
        "axis": args.axis,
        "task_counts": (
            list(args.task_counts)
            if args.axis in ("tasks", "both") else []
        ),
        "fixed_task_ecus": args.fixed_task_ecus,
        "ecu_counts": (
            list(args.ecu_counts)
            if args.axis in ("ecus", "both") else []
        ),
        "fixed_ecu_tasks": args.fixed_ecu_tasks,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "rho": args.rho,
        "gamma": args.gamma,
        "population": args.population,
        "max_iterations": args.max_iterations,
        "stability_generations": args.stability_generations,
        "crossover_rate": args.crossover_rate,
        "mutation_rate": args.mutation_rate,
        "elite_count": args.elite_count,
        "tournament_size": args.tournament_size,
        "workers": args.workers,
        "execution_order": (
            "ascending scale with a barrier between sizes"
            if args.stage_barrier
            else
            "scale-major pipeline without a barrier between sizes"
        ),
        "memory_control": (
            "the same seed's 31-task/16-ECU real-benchmark memory ratio"
        ),
    }


def _resume_configuration_differences(previous, current):
    """Return result-affecting configuration differences.

    Queue order may change when resuming because it changes only when work is
    submitted, not the generated instances or GA search for each condition.
    """
    ignored = {"execution_order"}
    revision_transition = (
        previous.get("experiment_revision"),
        current.get("experiment_revision"),
    )
    if revision_transition in COMPATIBLE_RESUME_REVISION_TRANSITIONS:
        ignored.add("experiment_revision")
    keys = (set(previous) | set(current)) - ignored
    return {
        key: (previous.get(key), current.get(key))
        for key in sorted(keys)
        if previous.get(key) != current.get(key)
    }


def _write_checkpoint(
    path,
    configuration,
    completed,
    elapsed_s,
    write_csv=False,
    resume_info=None,
):
    rows = [completed[key] for key in sorted(completed)]
    expected = len(_condition_payloads_from_configuration(configuration))
    payload = {
        "status": "COMPLETE" if len(rows) == expected else "PARTIAL",
        "configuration": configuration,
        "completed_conditions": len(rows),
        "expected_conditions": expected,
        "elapsed_s": elapsed_s,
        "summary": _summarize(rows),
        "results": rows,
    }
    if resume_info is not None:
        payload["resume"] = resume_info
    _atomic_write_json(path, payload)
    if write_csv:
        _write_csv(
            path.with_name(path.stem + "_runs.csv"),
            _uniform_csv_rows(rows),
        )
        _write_csv(
            path.with_name(path.stem + "_summary.csv"),
            payload["summary"],
        )


def _condition_payloads_from_configuration(configuration):
    count = len(configuration["seeds"]) * (
        len(configuration["task_counts"])
        + len(configuration["ecu_counts"])
    )
    return range(count)


def _default_output(args):
    task_tag = (
        f"t{min(args.task_counts)}to{max(args.task_counts)}"
        if args.axis in ("tasks", "both") else ""
    )
    ecu_tag = (
        f"k{min(args.ecu_counts)}to{max(args.ecu_counts)}"
        if args.axis in ("ecus", "both") else ""
    )
    scale_tag = "_".join(tag for tag in (task_tag, ecu_tag) if tag)
    return (
        REPOSITORY_ROOT
        / "asil"
        / "ga_results_scalability"
        / (
            f"ga_scalability_{args.axis}_{scale_tag}_{args.seeds}seeds_"
            f"rho{round(100 * args.rho):03d}_gamma{round(100 * args.gamma):03d}_"
            f"p{args.population}_i{args.max_iterations}_"
            f"s{args.stability_generations}.json"
        )
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run GA on the paired TGG scalability experiment.",
    )
    parser.add_argument(
        "--axis",
        choices=("tasks", "ecus", "both"),
        default="both",
    )
    parser.add_argument(
        "--task-counts",
        nargs="+",
        type=int,
        default=DEFAULT_GA_TASK_COUNTS,
    )
    parser.add_argument("--fixed-task-ecus", type=int, default=FIXED_TASK_ECUS)
    parser.add_argument(
        "--ecu-counts",
        nargs="+",
        type=int,
        default=DEFAULT_ECU_COUNTS,
    )
    parser.add_argument("--fixed-ecu-tasks", type=int, default=FIXED_ECU_TASKS)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--population", type=int, default=200)
    parser.add_argument("--max-iterations", type=int, default=10000)
    parser.add_argument("--stability-generations", type=int, default=100)
    parser.add_argument("--crossover-rate", type=float, default=0.85)
    parser.add_argument("--mutation-rate", type=float, default=0.10)
    parser.add_argument("--elite-count", type=int, default=1)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument("--workers", type=int, default=50)
    parser.add_argument(
        "--stage-barrier",
        action="store_true",
        help=(
            "Wait for every seed at one scale before starting the next scale. "
            "The default keeps workers busy with a scale-major pipeline."
        ),
    )
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help=(
            "Import completed conditions from another compatible checkpoint. "
            "Queue order may differ, but all result-affecting settings must "
            "match."
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help=(
            "Write an intermediate JSON checkpoint after this many newly "
            "completed runs; CSV files are written only at completion."
        ),
    )
    args = parser.parse_args()
    args.task_counts = tuple(dict.fromkeys(args.task_counts))
    args.ecu_counts = tuple(dict.fromkeys(args.ecu_counts))
    if args.workers < 1 or args.seeds < 1:
        parser.error("workers and seeds must be positive")
    if args.checkpoint_every < 1:
        parser.error("checkpoint interval must be positive")
    if args.population < 2 or not 1 <= args.elite_count < args.population:
        parser.error("population and elite count are inconsistent")
    if args.max_iterations < 0 or args.stability_generations < 1:
        parser.error("iteration limits must be non-negative/positive")
    if not 0.0 < args.rho <= 1.0 or args.gamma <= 0.0:
        parser.error("rho and gamma are outside their valid ranges")
    if args.restart and args.resume_from is not None:
        parser.error("--restart and --resume-from cannot be used together")
    return args


def main():
    args = _parse_args()
    configuration = _configuration(args)
    output = (args.output or _default_output(args)).resolve()
    completed = {}
    previous_elapsed = 0.0
    resume_info = None
    checkpoint_source = None
    if args.resume_from is not None:
        checkpoint_source = args.resume_from.resolve()
        if output.is_file() and checkpoint_source != output:
            raise SystemExit(
                "output already exists; omit --resume-from to continue it or "
                "choose a different --output"
            )
        if not checkpoint_source.is_file():
            raise SystemExit(
                f"resume checkpoint does not exist: {checkpoint_source}"
            )
    elif output.is_file() and not args.restart:
        checkpoint_source = output

    if checkpoint_source is not None:
        existing = json.loads(checkpoint_source.read_text(encoding="utf-8"))
        previous_configuration = existing.get("configuration", {})
        differences = _resume_configuration_differences(
            previous_configuration,
            configuration,
        )
        if differences:
            details = ", ".join(
                f"{key}: {old!r} -> {new!r}"
                for key, (old, new) in differences.items()
            )
            raise SystemExit(
                "checkpoint has incompatible result settings: " + details
            )
        completed = {
            row["key"]: row for row in existing.get("results", ())
        }
        previous_elapsed = float(existing.get("elapsed_s", 0.0))
        resume_info = existing.get("resume")
        if checkpoint_source != output:
            resume_info = {
                "source_checkpoint": checkpoint_source.name,
                "source_status": existing.get("status"),
                "source_execution_order": previous_configuration.get(
                    "execution_order"
                ),
                "imported_conditions": len(completed),
            }

    payloads = [
        payload
        for payload in _condition_payloads(args)
        if _condition_key(payload[0], payload[1], payload[4]) not in completed
    ]
    expected = len(completed) + len(payloads)
    print(
        f"GA scalability: axis={args.axis}, seeds={args.seeds}, "
        f"population={args.population}, max_iterations={args.max_iterations}, "
        f"stability={args.stability_generations}, workers={args.workers}, "
        f"queue={'barrier' if args.stage_barrier else 'pipeline'}",
        flush=True,
    )
    started = time.perf_counter()

    processed = 0

    def accept(row):
        nonlocal processed
        completed[row["key"]] = row
        processed += 1
        elapsed = previous_elapsed + time.perf_counter() - started
        if processed % args.checkpoint_every == 0:
            _write_checkpoint(
                output,
                configuration,
                completed,
                elapsed,
                resume_info=resume_info,
            )
        print(
            f"[{len(completed):04d}/{expected}] {row['key']} "
            f"status={row['status']} feasible={row.get('feasible', False)} "
            f"runtime={row.get('runtime_s', math.nan):.2f}s",
            flush=True,
        )

    if args.stage_barrier:
        stages = _payload_stages(payloads)
        if args.workers == 1:
            for (axis, scale_value), stage_payloads in stages:
                print(
                    f"Stage {axis}={scale_value}: "
                    f"{len(stage_payloads)} pending runs",
                    flush=True,
                )
                for payload in stage_payloads:
                    accept(_run_condition(payload))
                elapsed = previous_elapsed + time.perf_counter() - started
                _write_checkpoint(
                    output,
                    configuration,
                    completed,
                    elapsed,
                    resume_info=resume_info,
                )
        elif stages:
            with multiprocessing.Pool(args.workers) as pool:
                for (axis, scale_value), stage_payloads in stages:
                    print(
                        f"Stage {axis}={scale_value}: "
                        f"{len(stage_payloads)} pending runs",
                        flush=True,
                    )
                    for row in pool.imap_unordered(
                        _run_condition,
                        stage_payloads,
                        chunksize=1,
                    ):
                        accept(row)
                    elapsed = previous_elapsed + time.perf_counter() - started
                    _write_checkpoint(
                        output,
                        configuration,
                        completed,
                        elapsed,
                        resume_info=resume_info,
                    )
    elif args.workers == 1:
        print(
            f"Pipeline queue: {len(payloads)} pending runs in scale order",
            flush=True,
        )
        for payload in payloads:
            accept(_run_condition(payload))
    elif payloads:
        print(
            f"Pipeline queue: {len(payloads)} pending runs in scale order",
            flush=True,
        )
        with multiprocessing.Pool(args.workers) as pool:
            for row in pool.imap_unordered(
                _run_condition,
                payloads,
                chunksize=1,
            ):
                accept(row)

    elapsed = previous_elapsed + time.perf_counter() - started
    _write_checkpoint(
        output,
        configuration,
        completed,
        elapsed,
        write_csv=True,
        resume_info=resume_info,
    )
    print(f"JSON: {output}")
    print(f"Raw CSV: {output.with_name(output.stem + '_runs.csv')}")
    print(f"Summary CSV: {output.with_name(output.stem + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
