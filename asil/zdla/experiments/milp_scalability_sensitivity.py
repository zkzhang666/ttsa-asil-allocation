#!/usr/bin/env python3
"""Run exact MILP on the paired TGG scalability experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import statistics
import sys
import threading
import time
from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.milp_reference import (  # noqa: E402
    FORMULATION_REVISION,
    MilpModelSizeLimitExceeded,
    MilpTotalTimeLimitExceeded,
    _relaxed_maximum_reliability,
    solve_exact_milp,
)
from experiments.scalability_instance_model import (  # noqa: E402
    DEFAULT_ECU_COUNTS,
    DEFAULT_TASK_COUNTS,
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


EXPERIMENT_REVISION = "exact_milp_paired_tgg_scalability_v1"
Z_95 = 1.959963984540054
RESUME_LIMIT_FIELDS = {
    "time_limit_s_per_solve",
    "total_time_limit_s_per_job",
    "max_complete_schemes",
    "execution_order",
    "workers",
}
RESUME_SCOPE_FIELDS = {"task_counts", "ecu_counts", "seeds"}


def _mean_ci(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return None, None, 0
    mean = statistics.fmean(values)
    if len(values) == 1:
        return mean, 0.0, 1
    half_width = Z_95 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, half_width, len(values)


def _uniform_csv_rows(rows):
    fields = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    return [
        {field: row.get(field) for field in fields}
        for row in rows
    ]


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _condition_key(axis, value, seed):
    return f"{axis}:{value}:seed:{seed}"


def _condition_jobs(args):
    jobs = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        memory_ratio = real_benchmark_memory_ratio(seed)
        if args.axis in ("tasks", "both"):
            for task_count in args.task_counts:
                jobs.append({
                    "axis": "tasks",
                    "scale_value": task_count,
                    "task_count": task_count,
                    "ecu_count": args.fixed_task_ecus,
                    "seed": seed,
                    "memory_ratio": memory_ratio,
                    "rho": args.rho,
                    "gamma": args.gamma,
                    "time_limit": args.time_limit,
                    "total_time_limit": args.total_time_limit,
                    "max_complete_schemes": args.max_complete_schemes,
                    "solver_threads": args.solver_threads,
                    "solver_output": args.solver_output,
                    "solver_progress_seconds": args.solver_progress_seconds,
                    "progress_mode": args.progress_mode,
                })
        if args.axis in ("ecus", "both"):
            for ecu_count in args.ecu_counts:
                jobs.append({
                    "axis": "ecus",
                    "scale_value": ecu_count,
                    "task_count": args.fixed_ecu_tasks,
                    "ecu_count": ecu_count,
                    "seed": seed,
                    "memory_ratio": memory_ratio,
                    "rho": args.rho,
                    "gamma": args.gamma,
                    "time_limit": args.time_limit,
                    "total_time_limit": args.total_time_limit,
                    "max_complete_schemes": args.max_complete_schemes,
                    "solver_threads": args.solver_threads,
                    "solver_output": args.solver_output,
                    "solver_progress_seconds": args.solver_progress_seconds,
                    "progress_mode": args.progress_mode,
                })
    return jobs


def _job_stages(jobs):
    stages = {}
    for job in jobs:
        key = (job["axis"], job["scale_value"])
        stages.setdefault(key, []).append(job)
    return [
        (key, stages[key])
        for key in sorted(
            stages,
            key=lambda item: (0 if item[0] == "tasks" else 1, item[1]),
        )
    ]


def _pipeline_jobs(jobs):
    return sorted(
        jobs,
        key=lambda job: (
            0 if job["axis"] == "tasks" else 1,
            job["scale_value"],
            job["seed"],
        ),
    )


def _prepare_instance(job):
    base_env = build_paired_environment(
        job["task_count"],
        job["ecu_count"],
        job["seed"],
    )
    unscaled_ratio = initial_memory_ratio(base_env)
    env, capacity_scale = scale_to_memory_ratio(
        base_env,
        job["memory_ratio"],
    )
    relaxed_maximum, _ = _relaxed_maximum_reliability(env)
    reference_rt, reference = derive_initial_cost_memory_reference_rt(
        deepcopy(env),
        1.0,
    )
    r_req = job["rho"] * relaxed_maximum
    rt_req = (
        None
        if reference_rt is None
        else job["gamma"] * reference_rt
    )
    metadata = {
        "rho": job["rho"],
        "gamma": job["gamma"],
        "rho_mem_target": job["memory_ratio"],
        "rho_mem_unscaled": unscaled_ratio,
        "rho_mem_actual": initial_memory_ratio(env),
        "capacity_scale": capacity_scale,
        "R_max_relaxed": relaxed_maximum,
        "R_req": r_req,
        "RT_reference_us": reference_rt,
        "RT_req_us": rt_req,
        "reference_status": reference.get("status"),
    }
    return env, r_req, rt_req, metadata


def _base_row(job):
    return {
        "key": _condition_key(
            job["axis"],
            job["scale_value"],
            job["seed"],
        ),
        "axis": job["axis"],
        "scale_value": job["scale_value"],
        "tasks": job["task_count"],
        "ecus": job["ecu_count"],
        "seed": job["seed"],
        "method": "MILP",
    }


def _failed_row(job, started, status, error, **extra):
    return {
        **_base_row(job),
        "status": status,
        "solver_optimal": False,
        "certified_optimal": False,
        "optimal": False,
        "has_solution": False,
        "feasible_incumbent": False,
        "error": error,
        "total_job_runtime_s": time.perf_counter() - started,
        **extra,
    }


def _run_job(job):
    started = time.perf_counter()
    base = _base_row(job)
    if job["progress_mode"] == "lines":
        print(
            f"[job-start] {base['key']} pid={os.getpid()}",
            flush=True,
        )
    try:
        env, r_req, rt_req, metadata = _prepare_instance(job)
        if rt_req is None:
            return _failed_row(
                job,
                started,
                "REFERENCE_FAIL",
                "initial cost-and-memory reference allocation failed",
                **metadata,
            )
        result = solve_exact_milp(
            env,
            r_req,
            rt_req,
            time_limit=job["time_limit"],
            total_time_limit=job["total_time_limit"],
            max_complete_schemes=job["max_complete_schemes"],
            threads=job["solver_threads"],
            output_flag=job["solver_output"],
            progress_interval=(
                job["solver_progress_seconds"]
                if job["progress_mode"] == "lines"
                else 0.0
            ),
            progress_label=base["key"],
        )
        validation = result.get("validation") or {}
        feasible = bool(validation.get("valid"))
        solver_optimal = bool(result["optimal"])
        certified_optimal = solver_optimal and feasible
        return {
            **base,
            **metadata,
            "status": result["status"],
            "solver_optimal": solver_optimal,
            "certified_optimal": certified_optimal,
            "optimal": certified_optimal,
            "has_solution": bool(result["has_solution"]),
            "feasible_incumbent": feasible,
            "strict_validation_valid": validation.get("strict_valid"),
            "solver_objective_keuro": result["objective"],
            "cost_keuro": result["objective"] if feasible else None,
            "best_bound_keuro": result["best_bound"],
            "mip_gap": result["mip_gap"],
            "response_time_us": (
                validation.get("response_time") if feasible else None
            ),
            "reliability": (
                validation.get("reliability") if feasible else None
            ),
            "memory_used_mb": (
                validation.get("memory_used") if feasible else None
            ),
            "violations": validation.get("violations", ()),
            "strict_violations": validation.get("strict_violations", ()),
            "numerical_deviations": validation.get(
                "numerical_deviations",
                (),
            ),
            "validation_tolerance": validation.get("tolerance"),
            "maximum_violation": validation.get("maximum_violation"),
            "validated_cost_keuro": validation.get("cost"),
            "validated_response_time_us": validation.get("response_time"),
            "validated_reliability": validation.get("reliability"),
            "validated_memory_used_mb": validation.get("memory_used"),
            "solver_runtime_s": result["runtime_s"],
            "build_runtime_s": result["build_runtime_s"],
            "solve_wall_runtime_s": result["wall_runtime_s"],
            "total_milp_runtime_s": result["total_wall_runtime_s"],
            "branch_and_bound_nodes": result["node_count"],
            "solution_count": result["solution_count"],
            "model": result["model"],
            "error": None,
            "total_job_runtime_s": time.perf_counter() - started,
        }
    except MilpModelSizeLimitExceeded as exc:
        return _failed_row(
            job,
            started,
            "MODEL_SIZE_LIMIT",
            str(exc),
            scheme_limit=exc.limit,
            schemes_observed=exc.observed,
        )
    except MilpTotalTimeLimitExceeded as exc:
        return _failed_row(
            job,
            started,
            "TOTAL_TIME_LIMIT",
            str(exc),
            timeout_phase=exc.phase,
        )
    except MemoryError as exc:
        return _failed_row(
            job,
            started,
            "MEMORY_ERROR",
            f"{type(exc).__name__}: {exc}",
        )
    except Exception as exc:  # pragma: no cover - preserves long batches
        return _failed_row(
            job,
            started,
            "ERROR",
            f"{type(exc).__name__}: {exc}",
        )


def _mean_or_none(values):
    available = [value for value in values if value is not None]
    return statistics.fmean(available) if available else None


def _summarize(rows):
    summary = []
    for axis in ("tasks", "ecus"):
        values = sorted({
            row["scale_value"] for row in rows if row["axis"] == axis
        })
        for value in values:
            selected = [
                row
                for row in rows
                if row["axis"] == axis and row["scale_value"] == value
            ]
            feasible = [
                row
                for row in selected
                if (
                    row.get("feasible_incumbent")
                    if row.get("strict_validation_valid") is None
                    else row.get("strict_validation_valid")
                )
            ]
            optimal = [
                row
                for row in feasible
                if row.get("certified_optimal")
            ]
            cost_mean, cost_ci, cost_n = _mean_ci(
                (
                    row.get("validated_cost_keuro")
                    if row.get("validated_cost_keuro") is not None
                    else row.get("cost_keuro")
                )
                for row in feasible
            )
            runtime_mean, runtime_ci, runtime_n = _mean_ci(
                row.get("total_job_runtime_s") for row in selected
            )
            total = len(selected)
            success_pct = 100.0 * len(feasible) / total if total else None
            summary.append({
                "axis": axis,
                "scale_value": value,
                "tasks": selected[0]["tasks"] if selected else None,
                "ecus": selected[0]["ecus"] if selected else None,
                "method": "MILP",
                "total_runs": total,
                "rho_mem_actual_mean": _mean_or_none(
                    row.get("rho_mem_actual") for row in selected
                ),
                "original_scope_successes": len(feasible),
                "original_scope_success_pct": success_pct,
                "full_constraint_successes": len(feasible),
                "full_constraint_success_pct": success_pct,
                "optimal_runs": len(optimal),
                "optimal_pct": (
                    100.0 * len(optimal) / total if total else None
                ),
                "original_cost_mean_keuro": cost_mean,
                "original_cost_ci95_keuro": cost_ci,
                "original_cost_n": cost_n,
                "full_cost_mean_keuro": cost_mean,
                "full_cost_ci95_keuro": cost_ci,
                "full_cost_n": cost_n,
                "runtime_mean_s": runtime_mean,
                "runtime_ci95_s": runtime_ci,
                "runtime_n": runtime_n,
                "solver_time_limits": sum(
                    row["status"] == "TIME_LIMIT" for row in selected
                ),
                "total_time_limits": sum(
                    row["status"] == "TOTAL_TIME_LIMIT" for row in selected
                ),
                "model_size_limits": sum(
                    row["status"] == "MODEL_SIZE_LIMIT" for row in selected
                ),
                "memory_errors": sum(
                    row["status"] == "MEMORY_ERROR" for row in selected
                ),
                "errors": sum(
                    row["status"] == "ERROR" for row in selected
                ),
            })
    return summary


def _configuration(args):
    return {
        "experiment_revision": EXPERIMENT_REVISION,
        "formulation_revision": FORMULATION_REVISION,
        "axis": args.axis,
        "task_counts": (
            list(args.task_counts)
            if args.axis in ("tasks", "both")
            else []
        ),
        "fixed_task_ecus": args.fixed_task_ecus,
        "ecu_counts": (
            list(args.ecu_counts)
            if args.axis in ("ecus", "both")
            else []
        ),
        "fixed_ecu_tasks": args.fixed_ecu_tasks,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "rho": args.rho,
        "gamma": args.gamma,
        "time_limit_s_per_solve": args.time_limit,
        "total_time_limit_s_per_job": args.total_time_limit,
        "max_complete_schemes": args.max_complete_schemes,
        "solver_threads": args.solver_threads,
        "workers": args.workers,
        "solver_output": args.solver_output,
        "objective": "minimize development cost",
        "execution_order": (
            "scale-major pipeline without a barrier between sizes"
            if args.pipeline
            else "ascending scale with a barrier between sizes"
        ),
        "memory_control": (
            "the same seed's 31-task/16-ECU real-benchmark memory ratio"
        ),
        "requirements": (
            "R_req=rho*R_max_relaxed; "
            "RT_req=gamma*initial cost-and-memory reference response time"
        ),
        "limit_interpretation": (
            "TIME_LIMIT is a Gurobi solve limit; TOTAL_TIME_LIMIT also covers "
            "scheme enumeration and model construction; MODEL_SIZE_LIMIT is "
            "an explicit implementation resource guard, not infeasibility"
        ),
    }


def _resume_configuration_differences(previous, current):
    """Return configuration changes that alter the optimization instances."""
    differences = {}
    keys = (
        (set(previous) | set(current))
        - RESUME_LIMIT_FIELDS
        - RESUME_SCOPE_FIELDS
    )
    for key in sorted(keys):
        if previous.get(key) != current.get(key):
            differences[key] = (previous.get(key), current.get(key))
    return differences


def _merge_resume_configuration(previous, current, source_rows):
    """Accumulate requested scales and scales that have actual saved rows."""
    merged = dict(current)
    completed_scope = {
        "task_counts": set(),
        "ecu_counts": set(),
        "seeds": set(),
    }
    for row in source_rows:
        if row.get("seed") is not None:
            completed_scope["seeds"].add(int(row["seed"]))
        axis = row.get("axis")
        if axis == "tasks":
            completed_scope["task_counts"].add(row.get("scale_value"))
        elif axis == "ecus":
            completed_scope["ecu_counts"].add(row.get("scale_value"))
    for key in RESUME_SCOPE_FIELDS:
        merged[key] = sorted(
            completed_scope[key] | set(current.get(key, ()))
        )
    return merged


def _resume_completed_rows(source_rows):
    """Retain every prior row until a completed rerun replaces the same key."""
    return {row["key"]: row for row in source_rows}


def _resume_rerun_keys(source_rows, target_keys, rerun_statuses):
    """Select only in-scope prior rows whose status requests a rerun."""
    return {
        row["key"]
        for row in source_rows
        if (
            row.get("key") in target_keys
            and (
                row.get("status") in rerun_statuses
                or (
                    "INVALID" in rerun_statuses
                    and row.get("has_solution") is True
                    and not row.get("feasible_incumbent")
                )
            )
        )
    }


def _expected_jobs(configuration):
    return len(configuration["seeds"]) * (
        len(configuration["task_counts"])
        + len(configuration["ecu_counts"])
    )


def _format_elapsed(seconds):
    total = max(0, int(seconds))
    days, remainder = divmod(total, 24 * 60 * 60)
    hours, remainder = divmod(remainder, 60 * 60)
    minutes, seconds = divmod(remainder, 60)
    clock = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{days}d {clock}" if days else clock


def _default_output(args):
    tags = []
    if args.axis in ("tasks", "both"):
        tags.append(f"t{min(args.task_counts)}to{max(args.task_counts)}")
    if args.axis in ("ecus", "both"):
        tags.append(f"k{min(args.ecu_counts)}to{max(args.ecu_counts)}")
    scale_tag = "_".join(tags)
    return (
        PROJECT_ROOT
        / "data"
        / "results"
        / (
            f"milp_scalability_{args.axis}_{scale_tag}_{args.seeds}seeds_"
            f"rho{round(100 * args.rho):03d}_"
            f"gamma{round(100 * args.gamma):03d}.json"
        )
    )


def _write_checkpoint(
    path,
    configuration,
    completed,
    elapsed_s,
    write_csv=False,
    resume_info=None,
):
    rows = [completed[key] for key in sorted(completed)]
    expected = _expected_jobs(configuration)
    payload = {
        "status": "COMPLETE" if len(rows) == expected else "PARTIAL",
        "configuration": configuration,
        "completed_jobs": len(rows),
        "expected_jobs": expected,
        "elapsed_s": elapsed_s,
        "summary": _summarize(rows),
        "rows": rows,
    }
    if resume_info is not None:
        payload["resume"] = resume_info
    _atomic_write_json(path, payload)
    if write_csv:
        _write_csv(
            path.with_name(path.stem + "_raw.csv"),
            _uniform_csv_rows(rows),
        )
        _write_csv(
            path.with_name(path.stem + "_summary.csv"),
            payload["summary"],
        )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run exact MILP on paired TGG scalability instances.",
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
        default=DEFAULT_TASK_COUNTS,
    )
    parser.add_argument("--fixed-task-ecus", type=int, default=FIXED_TASK_ECUS)
    parser.add_argument(
        "--ecu-counts",
        nargs="+",
        type=int,
        default=DEFAULT_ECU_COUNTS,
    )
    parser.add_argument("--fixed-ecu-tasks", type=int, default=FIXED_ECU_TASKS)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--time-limit", type=float, default=2000.0)
    parser.add_argument(
        "--total-time-limit",
        type=float,
        default=2400.0,
        help="End-to-end limit including enumeration and model construction.",
    )
    parser.add_argument(
        "--max-complete-schemes",
        type=int,
        default=2_000_000,
        help="Resource guard; use 0 to disable.",
    )
    parser.add_argument("--solver-threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=1800.0,
        help="Print batch progress at this interval; use 0 to disable.",
    )
    parser.add_argument(
        "--solver-progress-seconds",
        type=float,
        default=3600.0,
        help="Print per-job Gurobi progress at this interval; use 0 to disable.",
    )
    parser.add_argument(
        "--progress-mode",
        choices=("compact", "lines", "quiet"),
        default="compact",
        help=(
            "compact updates one terminal line, lines prints periodic records, "
            "and quiet prints only the final paths"
        ),
    )
    parser.add_argument("--solver-output", action="store_true")
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help=(
            "Submit jobs in scale-major order without waiting for all jobs at "
            "one scale to finish before starting the next scale."
        ),
    )
    parser.add_argument("--restart", action="store_true")
    parser.add_argument(
        "--resume-from",
        type=Path,
        help=(
            "Import rows from a compatible JSON checkpoint. Solve and total "
            "time limits may change; optimization instances and all other "
            "settings must match."
        ),
    )
    parser.add_argument(
        "--rerun-status",
        action="append",
        default=[],
        help="Rerun matching statuses from an existing checkpoint.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List pending jobs without constructing or solving models.",
    )
    args = parser.parse_args()
    args.task_counts = tuple(dict.fromkeys(args.task_counts))
    args.ecu_counts = tuple(dict.fromkeys(args.ecu_counts))
    if args.max_complete_schemes == 0:
        args.max_complete_schemes = None
    if args.workers < 1 or args.seeds < 1 or args.solver_threads < 1:
        parser.error("workers, seeds, and solver threads must be positive")
    if args.time_limit <= 0.0 or args.total_time_limit <= 0.0:
        parser.error("solve and total time limits must be positive")
    if args.heartbeat_seconds < 0.0:
        parser.error("heartbeat interval cannot be negative")
    if args.solver_progress_seconds < 0.0:
        parser.error("solver progress interval cannot be negative")
    if args.max_complete_schemes is not None and args.max_complete_schemes < 1:
        parser.error("scheme limit must be positive or zero")
    if not 0.0 < args.rho <= 1.0 or args.gamma <= 0.0:
        parser.error("rho and gamma are outside their valid ranges")
    if args.restart and args.resume_from is not None:
        parser.error("--restart and --resume-from cannot be used together")
    return args


def main():
    args = _parse_args()
    jobs = _condition_jobs(args)
    configuration = _configuration(args)
    output = (args.output or _default_output(args)).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = {}
    rerun_keys = set()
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
                "checkpoint has incompatible optimization settings: " + details
            )
        source_rows = existing.get("rows", ())
        configuration = _merge_resume_configuration(
            previous_configuration,
            configuration,
            source_rows,
        )
        target_keys = {
            _condition_key(job["axis"], job["scale_value"], job["seed"])
            for job in jobs
        }
        matching_rows = [
            row for row in source_rows if row.get("key") in target_keys
        ]
        rerun_statuses = set(args.rerun_status)
        completed = _resume_completed_rows(source_rows)
        rerun_keys = _resume_rerun_keys(
            source_rows,
            target_keys,
            rerun_statuses,
        )
        previous_elapsed = float(existing.get("elapsed_s", 0.0))
        resume_info = existing.get("resume")
        if checkpoint_source != output:
            resume_info = {
                "source_checkpoint": checkpoint_source.name,
                "source_status": existing.get("status"),
                "source_time_limit_s_per_solve": previous_configuration.get(
                    "time_limit_s_per_solve"
                ),
                "source_total_time_limit_s_per_job": previous_configuration.get(
                    "total_time_limit_s_per_job"
                ),
                "imported_jobs": len(source_rows),
                "matching_imported_jobs": len(matching_rows),
                "ignored_out_of_scope_jobs": (
                    len(source_rows) - len(matching_rows)
                ),
                "rerun_statuses": sorted(rerun_statuses),
            }

    pending = [
        job
        for job in jobs
        if _condition_key(
            job["axis"],
            job["scale_value"],
            job["seed"],
        )
        not in completed
        or _condition_key(
            job["axis"],
            job["scale_value"],
            job["seed"],
        )
        in rerun_keys
    ]
    print(
        f"MILP scalability: axis={args.axis}, requested_jobs={len(jobs)}, "
        f"pending={len(pending)}, rho={args.rho}, gamma={args.gamma}, "
        f"solve_limit={args.time_limit:.0f}s, "
        f"total_limit={args.total_time_limit:.0f}s, "
        f"scheme_limit={args.max_complete_schemes}, "
        f"workers={args.workers}, "
        f"queue={'pipeline' if args.pipeline else 'barrier'}",
        flush=True,
    )
    if args.dry_run:
        for job in pending:
            print(
                f"  {job['axis']}={job['scale_value']} "
                f"tasks={job['task_count']} ecus={job['ecu_count']} "
                f"seed={job['seed']:02d}",
                flush=True,
            )
        return 0

    started = time.perf_counter()
    processed = 0
    pending_total = len(pending)
    expected_jobs = _expected_jobs(configuration)
    pool_context = multiprocessing.get_context("spawn")
    heartbeat_stop = threading.Event()
    status_lock = threading.Lock()
    latest_result = [None]

    def status_text():
        run_elapsed = time.perf_counter() - started
        text = (
            f"elapsed={_format_elapsed(run_elapsed)} "
            f"completed={processed}/{pending_total} "
            f"remaining={max(0, pending_total - processed)} "
            f"saved={len(completed)}/{expected_jobs}"
        )
        if latest_result[0] is not None:
            text += f" last={latest_result[0]}"
        return text

    def render_compact_status():
        with status_lock:
            sys.stdout.write("\r\033[2K" + status_text())
            sys.stdout.flush()

    def heartbeat():
        while not heartbeat_stop.wait(args.heartbeat_seconds):
            if args.progress_mode == "compact" and sys.stdout.isatty():
                render_compact_status()
            elif args.progress_mode == "lines":
                print(f"[heartbeat] {status_text()}", flush=True)

    heartbeat_thread = None
    if pending and args.heartbeat_seconds > 0.0:
        heartbeat_thread = threading.Thread(
            target=heartbeat,
            name="milp-progress-heartbeat",
            daemon=True,
        )
        heartbeat_thread.start()

    def accept(row):
        nonlocal processed
        completed[row["key"]] = row
        rerun_keys.discard(row["key"])
        processed += 1
        elapsed = previous_elapsed + time.perf_counter() - started
        _write_checkpoint(
            output,
            configuration,
            completed,
            elapsed,
            write_csv=True,
            resume_info=resume_info,
        )
        validation_text = (
            "valid" if row.get("feasible_incumbent") else "INVALID"
        )
        latest_result[0] = f"{row['key']}:{row['status']}:{validation_text}"
        if args.progress_mode == "compact" and sys.stdout.isatty():
            render_compact_status()
        elif args.progress_mode == "lines":
            print(
                f"[{processed:04d}/{pending_total:04d}] "
                f"saved={len(completed):04d}/{expected_jobs:04d} "
                f"{row['key']} "
                f"status={row['status']} "
                f"cost={row.get('cost_keuro')} "
                f"validation={validation_text} "
                f"gap={row.get('mip_gap')} "
                f"runtime={row.get('total_job_runtime_s', 0.0):.1f}s",
                flush=True,
            )

    if args.pipeline:
        queued_jobs = _pipeline_jobs(pending)
        print(
            f"Pipeline queue: {len(queued_jobs)} pending jobs in scale order",
            flush=True,
        )
        if args.workers == 1:
            for job in queued_jobs:
                accept(_run_job(job))
        elif queued_jobs:
            with pool_context.Pool(
                args.workers,
                maxtasksperchild=1,
            ) as pool:
                for row in pool.imap_unordered(
                    _run_job,
                    queued_jobs,
                    chunksize=1,
                ):
                    accept(row)
    else:
        stages = _job_stages(pending)
        if args.workers == 1:
            for (axis, scale_value), stage_jobs in stages:
                print(
                    f"Stage {axis}={scale_value}: {len(stage_jobs)} pending jobs",
                    flush=True,
                )
                for job in stage_jobs:
                    accept(_run_job(job))
        elif stages:
            with pool_context.Pool(
                args.workers,
                maxtasksperchild=1,
            ) as pool:
                for (axis, scale_value), stage_jobs in stages:
                    print(
                        f"Stage {axis}={scale_value}: "
                        f"{len(stage_jobs)} pending jobs",
                        flush=True,
                    )
                    for row in pool.imap_unordered(
                        _run_job,
                        stage_jobs,
                        chunksize=1,
                    ):
                        accept(row)

    heartbeat_stop.set()
    if heartbeat_thread is not None:
        heartbeat_thread.join(timeout=1.0)
    if args.progress_mode == "compact" and sys.stdout.isatty():
        render_compact_status()
        print()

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
    print(f"Raw CSV: {output.with_name(output.stem + '_raw.csv')}")
    print(f"Summary CSV: {output.with_name(output.stem + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
