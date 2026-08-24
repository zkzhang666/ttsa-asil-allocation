#!/usr/bin/env python3
"""Exact-MILP companion runs for the four formal sensitivity studies."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import multiprocessing
import statistics
import sys
import time
from copy import deepcopy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.asil_capability_sensitivity import (  # noqa: E402
    ASIL_CAPABILITIES,
    _set_all_ecu_capabilities,
)
from experiments.milp_reference import (  # noqa: E402
    FORMULATION_REVISION,
    solve_exact_milp,
)
from experiments.reliability_requirement_sensitivity import (  # noqa: E402
    _add_checkpoint_argument,
    _atomic_write_json,
    _build_environment,
    _checkpoint_due,
    _mean_ci,
    _relaxed_maximum_reliability,
    _rho_values,
    _write_csv,
)
from experiments.realtime_requirement_sensitivity import (  # noqa: E402
    _gamma_values,
)
from experiments.storage_capacity_sensitivity import (  # noqa: E402
    _initial_memory_ratio,
    _scale_ecu_capacity,
    _total_ecu_capacity,
    _total_initial_task_memory,
)
from experiments.two_stage_scheme_method import (  # noqa: E402
    derive_initial_cost_memory_reference_rt,
)


EXPERIMENT_REVISION = "exact_milp_sensitivity_v2"


_CSV_BOOL_FIELDS = {
    "solver_optimal",
    "certified_optimal",
    "optimal",
    "has_solution",
    "feasible_incumbent",
}
_CSV_INT_FIELDS = {"seed", "solution_count"}
_CSV_FLOAT_FIELDS = {
    "condition_value",
    "rho",
    "gamma",
    "R_max_relaxed",
    "R_max_relaxed_D",
    "R_max_relaxed_condition",
    "R_req",
    "RT_reference",
    "RT_reference_D",
    "RT_req",
    "initial_task_memory_mb",
    "baseline_ecu_capacity_mb",
    "actual_ecu_capacity_mb",
    "rho_mem_eta1",
    "rho_mem_actual",
    "solver_objective_keuro",
    "cost_keuro",
    "best_bound_keuro",
    "mip_gap",
    "response_time_us",
    "reliability",
    "solver_runtime_s",
    "build_runtime_s",
    "solve_wall_runtime_s",
    "total_milp_runtime_s",
    "branch_and_bound_nodes",
    "total_job_runtime_s",
}
_CSV_LITERAL_FIELDS = {
    "memory_used_mb",
    "violations",
    "validation_tolerance",
    "maximum_validation_violation",
    "model",
    "reference",
}


def _load_raw_csv(path):
    """Restore typed MILP rows from a previously exported raw CSV."""
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            row = {}
            for field, value in raw.items():
                if value == "":
                    row[field] = None
                elif field in _CSV_BOOL_FIELDS:
                    if value not in {"True", "False"}:
                        raise ValueError(
                            f"invalid Boolean value for {field}: {value}"
                        )
                    row[field] = value == "True"
                elif field in _CSV_INT_FIELDS:
                    row[field] = int(value)
                elif field in _CSV_FLOAT_FIELDS:
                    row[field] = float(value)
                elif field in _CSV_LITERAL_FIELDS:
                    row[field] = ast.literal_eval(value)
                else:
                    row[field] = value
            rows.append(row)
    return rows


def _validate_imported_rows(rows, jobs, path):
    expected = {
        _condition_key(
            job["seed"],
            job["condition_name"],
            job["condition_value"],
        )
        for job in jobs
    }
    imported = {}
    for row in rows:
        if row.get("method") != "MILP":
            raise SystemExit(f"non-MILP row in resume source: {path}")
        key = _condition_key(
            row["seed"],
            row["condition_name"],
            row["condition_value"],
        )
        if key in imported:
            raise SystemExit(f"duplicate row {key} in resume source: {path}")
        imported[key] = row
    missing = expected - set(imported)
    extra = set(imported) - expected
    if missing or extra:
        raise SystemExit(
            f"resume source does not match requested jobs: {path}; "
            f"missing={len(missing)}, extra={len(extra)}"
        )
    return imported


def _eta_values(start, stop, step):
    return _gamma_values(start, stop, step)


def _condition_key(seed, condition_name, condition_value):
    return f"{seed}:{condition_name}:{condition_value}"


def _condition_jobs(args):
    common = {
        "experiment": args.experiment,
        "ecu_count": args.ecus,
        "time_limit": args.time_limit,
        "solver_threads": args.solver_threads,
        "solver_output": args.solver_output,
    }
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    if args.experiment == "reliability":
        conditions = (
            ("rho", value)
            for value in _rho_values(
                args.rho_start,
                args.rho_stop,
                args.rho_step,
            )
        )
    elif args.experiment == "realtime":
        conditions = (
            ("gamma", value)
            for value in _gamma_values(
                args.gamma_start,
                args.gamma_stop,
                args.gamma_step,
            )
        )
    elif args.experiment == "storage":
        conditions = (
            ("eta", value)
            for value in _eta_values(
                args.eta_start,
                args.eta_stop,
                args.eta_step,
            )
        )
    else:
        conditions = (
            ("ecu_asil_capability", value)
            for value in args.capabilities
        )
    conditions = tuple(conditions)
    return [
        {
            **common,
            "seed": seed,
            "condition_name": condition_name,
            "condition_value": condition_value,
            "rho": args.rho,
            "gamma": args.gamma,
        }
        for seed in seeds
        for condition_name, condition_value in conditions
    ]


def _prepare_instance(job):
    seed = job["seed"]
    experiment = job["experiment"]
    condition = job["condition_value"]
    base_env = _build_environment(seed, job["ecu_count"])

    if experiment == "asil":
        reference_env = _set_all_ecu_capabilities(base_env, "D")
        relaxed_maximum, _ = _relaxed_maximum_reliability(reference_env)
        reference_rt, reference = derive_initial_cost_memory_reference_rt(
            deepcopy(reference_env),
            1.0,
        )
        env = _set_all_ecu_capabilities(base_env, str(condition))
        condition_maximum, _ = _relaxed_maximum_reliability(env)
        r_req = job["rho"] * relaxed_maximum
        rt_req = reference_rt
        metadata = {
            "rho": job["rho"],
            "gamma": 1.0,
            "R_max_relaxed_D": relaxed_maximum,
            "R_max_relaxed_condition": condition_maximum,
            "R_req": r_req,
            "RT_reference_D": reference_rt,
            "RT_req": rt_req,
        }
        return env, r_req, rt_req, reference, metadata

    relaxed_maximum, _ = _relaxed_maximum_reliability(base_env)
    reference_rt, reference = derive_initial_cost_memory_reference_rt(
        deepcopy(base_env),
        1.0,
    )
    if experiment == "reliability":
        rho = float(condition)
        gamma = job["gamma"]
        env = base_env
    elif experiment == "realtime":
        rho = job["rho"]
        gamma = float(condition)
        env = base_env
    else:
        rho = job["rho"]
        gamma = 1.0
        env = _scale_ecu_capacity(base_env, float(condition))

    r_req = rho * relaxed_maximum
    rt_req = None if reference_rt is None else gamma * reference_rt
    metadata = {
        "rho": rho,
        "gamma": gamma,
        "R_max_relaxed": relaxed_maximum,
        "R_req": r_req,
        "RT_reference": reference_rt,
        "RT_req": rt_req,
    }
    if experiment == "storage":
        metadata.update({
            "eta": float(condition),
            "initial_task_memory_mb": _total_initial_task_memory(base_env),
            "baseline_ecu_capacity_mb": _total_ecu_capacity(base_env),
            "actual_ecu_capacity_mb": _total_ecu_capacity(env),
            "rho_mem_eta1": _initial_memory_ratio(base_env),
            "rho_mem_actual": _initial_memory_ratio(env),
        })
    return env, r_req, rt_req, reference, metadata


def _run_job(job):
    started = time.perf_counter()
    base = {
        "seed": job["seed"],
        "experiment": job["experiment"],
        "condition_name": job["condition_name"],
        "condition_value": job["condition_value"],
        "method": "MILP",
    }
    try:
        env, r_req, rt_req, reference, metadata = _prepare_instance(job)
        if rt_req is None:
            return {
                **base,
                **metadata,
                "status": "REFERENCE_FAIL",
                "optimal": False,
                "feasible_incumbent": False,
                "error": "initial reference allocation failed",
                "total_job_runtime_s": time.perf_counter() - started,
            }
        result = solve_exact_milp(
            env,
            r_req,
            rt_req,
            time_limit=job["time_limit"],
            threads=job["solver_threads"],
            output_flag=job["solver_output"],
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
            "solver_objective_keuro": result["objective"],
            "cost_keuro": result["objective"] if feasible else None,
            "best_bound_keuro": result["best_bound"],
            "mip_gap": result["mip_gap"],
            "response_time_us": (
                validation.get("response_time") if feasible else None
            ),
            "reliability": validation.get("reliability") if feasible else None,
            "memory_used_mb": validation.get("memory_used") if feasible else None,
            "violations": validation.get("violations", ()),
            "validation_tolerance": validation.get("tolerance"),
            "maximum_validation_violation": validation.get(
                "maximum_violation"
            ),
            "solver_runtime_s": result["runtime_s"],
            "build_runtime_s": result["build_runtime_s"],
            "solve_wall_runtime_s": result["wall_runtime_s"],
            "total_milp_runtime_s": result["total_wall_runtime_s"],
            "branch_and_bound_nodes": result["node_count"],
            "solution_count": result["solution_count"],
            "model": result["model"],
            "reference": reference,
            "error": None,
            "total_job_runtime_s": time.perf_counter() - started,
        }
    except Exception as exc:  # pragma: no cover - preserves long batch runs
        return {
            **base,
            "status": "ERROR",
            "optimal": False,
            "feasible_incumbent": False,
            "error": f"{type(exc).__name__}: {exc}",
            "total_job_runtime_s": time.perf_counter() - started,
        }


def _summarize(rows, condition_name, condition_values):
    summaries = []
    for condition in condition_values:
        selected = [
            row
            for row in rows
            if row["condition_name"] == condition_name
            and row["condition_value"] == condition
        ]
        total = len(selected)
        solver_optimal = [
            row for row in selected if row.get("solver_optimal")
        ]
        optimal = [row for row in selected if row.get("certified_optimal")]
        feasible = [
            row for row in selected if row.get("feasible_incumbent")
        ]
        optimal_cost, optimal_cost_ci, optimal_cost_n = _mean_ci(
            row["cost_keuro"] for row in optimal
        )
        incumbent_cost, incumbent_cost_ci, incumbent_cost_n = _mean_ci(
            row["cost_keuro"] for row in feasible
        )
        total_time, total_time_ci, total_time_n = _mean_ci(
            row.get("total_milp_runtime_s")
            for row in selected
            if row.get("total_milp_runtime_s") is not None
        )
        gaps = [
            row["mip_gap"]
            for row in feasible
            if row.get("mip_gap") is not None
        ]
        summaries.append({
            "condition_name": condition_name,
            "condition_value": condition,
            "total_runs": total,
            "solver_optimal_runs": len(solver_optimal),
            "optimal_runs": len(optimal),
            "optimal_pct": 100.0 * len(optimal) / total if total else None,
            "feasible_incumbent_runs": len(feasible),
            "feasible_incumbent_pct": (
                100.0 * len(feasible) / total if total else None
            ),
            "time_limit_runs": sum(
                row["status"] == "TIME_LIMIT" for row in selected
            ),
            "infeasible_runs": sum(
                row["status"] == "INFEASIBLE" for row in selected
            ),
            "error_runs": sum(row["status"] == "ERROR" for row in selected),
            "optimal_cost_mean_keuro": optimal_cost,
            "optimal_cost_ci95_keuro": optimal_cost_ci,
            "optimal_cost_n": optimal_cost_n,
            "incumbent_cost_mean_keuro": incumbent_cost,
            "incumbent_cost_ci95_keuro": incumbent_cost_ci,
            "incumbent_cost_n": incumbent_cost_n,
            "total_runtime_mean_s": total_time,
            "total_runtime_ci95_s": total_time_ci,
            "total_runtime_n": total_time_n,
            "mip_gap_mean": statistics.fmean(gaps) if gaps else None,
            "mip_gap_max": max(gaps) if gaps else None,
        })
    return summaries


def _configuration(args, jobs):
    condition_name = jobs[0]["condition_name"]
    condition_values = []
    for job in jobs:
        value = job["condition_value"]
        if value not in condition_values:
            condition_values.append(value)
    definitions = {
        "reliability": "R_req=rho*R_max_relaxed; RT_req=gamma*RT_reference",
        "realtime": "R_req=rho*R_max_relaxed; RT_req=gamma*RT_reference",
        "storage": (
            "scale every ECU capacity by eta; keep the eta=1 reliability "
            "and real-time requirements"
        ),
        "asil": (
            "set every ECU capability to A/B/C/D; keep requirements derived "
            "from the all-D platform"
        ),
    }
    return {
        "experiment_revision": EXPERIMENT_REVISION,
        "formulation_revision": FORMULATION_REVISION,
        "experiment": args.experiment,
        "tasks": 31,
        "ecus": args.ecus,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "condition_name": condition_name,
        "condition_values": condition_values,
        "rho": args.rho,
        "gamma": args.gamma,
        "time_limit_s_per_model": args.time_limit,
        "solver_threads": args.solver_threads,
        "workers": args.workers,
        "solver_output": args.solver_output,
        "objective": "minimize development cost",
        "condition_definition": definitions[args.experiment],
        "runtime_interpretation": (
            "formal runtime comparison requires workers=1 and solver_threads=1"
        ),
    }


def _default_output(args):
    return (
        PROJECT_ROOT
        / "data"
        / "results"
        / f"milp_{args.experiment}_31tasks_{args.seeds}seeds.json"
    )


def _write_checkpoint(
    path,
    configuration,
    completed,
    elapsed_s,
    write_csv=False,
):
    rows = [completed[key] for key in sorted(completed)]
    summary = _summarize(
        rows,
        configuration["condition_name"],
        configuration["condition_values"],
    )
    payload = {
        "status": (
            "COMPLETE"
            if len(rows)
            == len(configuration["seeds"])
            * len(configuration["condition_values"])
            else "PARTIAL"
        ),
        "configuration": configuration,
        "completed_jobs": len(rows),
        "elapsed_s": elapsed_s,
        "rows": rows,
        "summary": summary,
    }
    _atomic_write_json(path, payload)
    if write_csv:
        _write_csv(path.with_name(path.stem + "_raw.csv"), rows)
        _write_csv(path.with_name(path.stem + "_summary.csv"), summary)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run exact MILP companions to the formal studies."
    )
    parser.add_argument(
        "experiment",
        choices=("reliability", "realtime", "storage", "asil"),
    )
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ecus", type=int, default=16)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--rho-start", type=float, default=0.90)
    parser.add_argument("--rho-stop", type=float, default=0.99)
    parser.add_argument("--rho-step", type=float, default=0.01)
    parser.add_argument("--gamma-start", type=float, default=0.6)
    parser.add_argument("--gamma-stop", type=float, default=1.4)
    parser.add_argument("--gamma-step", type=float, default=0.1)
    parser.add_argument("--eta-start", type=float, default=0.4)
    parser.add_argument("--eta-stop", type=float, default=1.6)
    parser.add_argument("--eta-step", type=float, default=0.2)
    parser.add_argument(
        "--capabilities",
        nargs="+",
        choices=ASIL_CAPABILITIES,
        default=list(ASIL_CAPABILITIES),
    )
    parser.add_argument("--time-limit", type=float, default=600.0)
    parser.add_argument("--solver-threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--solver-output", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument(
        "--resume-from-raw",
        type=Path,
        help=(
            "initialize a new checkpoint from an existing raw CSV; rows whose "
            "status is selected by --rerun-status are omitted and rerun"
        ),
    )
    parser.add_argument(
        "--rerun-status",
        action="append",
        default=[],
        help="status to rerun when importing --resume-from-raw (repeatable)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list pending jobs without solving or writing output files",
    )
    _add_checkpoint_argument(parser)
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.seeds <= 0 or args.workers <= 0 or args.solver_threads <= 0:
        raise SystemExit("seeds, workers, and solver threads must be positive")
    if args.ecus < 4:
        raise SystemExit("--ecus must be at least 4")
    if args.time_limit <= 0.0:
        raise SystemExit("--time-limit must be positive")
    if not 0.0 < args.rho <= 1.0 or not 0.0 < args.gamma:
        raise SystemExit("rho and gamma must be positive; rho cannot exceed 1")
    if args.workers != 1 or args.solver_threads != 1:
        print(
            "Warning: parallel execution is suitable for throughput only; "
            "do not use its per-model runtimes for formal comparison.",
            flush=True,
        )

    jobs = _condition_jobs(args)
    configuration = _configuration(args, jobs)
    output = args.output or _default_output(args)
    completed = {}
    previous_elapsed = 0.0
    if output.is_file() and not args.restart:
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("configuration") != configuration:
            raise SystemExit(
                "refusing to resume a result with a different configuration: "
                f"{output}"
            )
        for row in previous.get("rows", ()):
            key = _condition_key(
                row["seed"],
                row["condition_name"],
                row["condition_value"],
            )
            completed[key] = row
        previous_elapsed = float(previous.get("elapsed_s", 0.0))
        print(f"Resume: {len(completed)} completed jobs", flush=True)
    elif args.resume_from_raw is not None:
        if not args.resume_from_raw.is_file():
            raise SystemExit(
                f"resume raw CSV does not exist: {args.resume_from_raw}"
            )
        imported = _validate_imported_rows(
            _load_raw_csv(args.resume_from_raw),
            jobs,
            args.resume_from_raw,
        )
        rerun_statuses = set(args.rerun_status)
        completed = {
            key: row
            for key, row in imported.items()
            if row.get("status") not in rerun_statuses
        }
        selected = len(imported) - len(completed)
        print(
            f"Imported {len(imported)} jobs from {args.resume_from_raw}; "
            f"selected {selected} for rerun with statuses "
            f"{sorted(rerun_statuses)}",
            flush=True,
        )

    pending = [
        job
        for job in jobs
        if _condition_key(
            job["seed"],
            job["condition_name"],
            job["condition_value"],
        ) not in completed
    ]
    started = time.perf_counter()
    print(
        f"MILP {args.experiment}: jobs={len(jobs)}, pending={len(pending)}, "
        f"workers={args.workers}, solver_threads={args.solver_threads}, "
        f"time_limit={args.time_limit:.0f}s",
        flush=True,
    )
    if args.dry_run:
        for job in pending:
            print(
                f"  seed={job['seed']:02d} "
                f"{job['condition_name']}={job['condition_value']}",
                flush=True,
            )
        return 0

    processed = 0

    def accept(row):
        nonlocal processed
        key = _condition_key(
            row["seed"],
            row["condition_name"],
            row["condition_value"],
        )
        completed[key] = row
        processed += 1
        elapsed = previous_elapsed + time.perf_counter() - started
        if _checkpoint_due(processed, args.checkpoint_every):
            _write_checkpoint(output, configuration, completed, elapsed)
        gap = row.get("mip_gap")
        gap_text = "n/a" if gap is None else f"{100.0 * gap:.3f}%"
        validation_text = (
            "valid" if row.get("feasible_incumbent") else "INVALID"
        )
        print(
            f"[{len(completed):04d}/{len(jobs):04d}] "
            f"seed={row['seed']:02d} "
            f"{row['condition_name']}={row['condition_value']} "
            f"status={row['status']} "
            f"solver_cost={row.get('solver_objective_keuro')} "
            f"validation={validation_text} gap={gap_text} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    if args.workers == 1:
        for job in pending:
            accept(_run_job(job))
    elif pending:
        with multiprocessing.get_context("spawn").Pool(
            processes=args.workers,
            maxtasksperchild=1,
        ) as pool:
            for row in pool.imap_unordered(_run_job, pending):
                accept(row)

    elapsed = previous_elapsed + time.perf_counter() - started
    _write_checkpoint(
        output,
        configuration,
        completed,
        elapsed,
        write_csv=True,
    )
    print(f"JSON: {output}")
    print(f"Raw CSV: {output.with_name(output.stem + '_raw.csv')}")
    print(f"Summary CSV: {output.with_name(output.stem + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
