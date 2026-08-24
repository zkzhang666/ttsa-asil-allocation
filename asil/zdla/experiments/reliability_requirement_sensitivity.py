#!/usr/bin/env python3
"""Paired reliability-requirement sensitivity experiment.

The current paper method, Xie's DRG, and Hu's TRS/RRS use the same generated
instance and requirements at every seed/rho point.  Literature baselines retain
their original reliability/real-time constraint scope; ASIL and memory are
checked only after they return a schedule.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import random
import statistics
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import literature_baselines as _literature_baselines  # noqa: E402

# Older experiment snapshots did not expose these metadata constants.  Keep
# checkpoint recovery compatible without changing the baseline algorithms.
if not hasattr(_literature_baselines, "BASELINE_IMPLEMENTATION_REVISION"):
    _literature_baselines.BASELINE_IMPLEMENTATION_REVISION = (
        "legacy_unversioned"
    )
if not hasattr(_literature_baselines, "HU_DECOMPOSITION_BONUS_ETA"):
    _literature_baselines.HU_DECOMPOSITION_BONUS_ETA = 1.0

BASELINE_IMPLEMENTATION_REVISION = (
    _literature_baselines.BASELINE_IMPLEMENTATION_REVISION
)
HU_DECOMPOSITION_BONUS_ETA = (
    _literature_baselines.HU_DECOMPOSITION_BONUS_ETA
)
derive_algorithm1_reference_rt = (
    _literature_baselines.derive_algorithm1_reference_rt
)
derive_cost_schedule_reference_rt = (
    _literature_baselines.derive_cost_schedule_reference_rt
)
run_drg = _literature_baselines.run_drg
run_rrs = _literature_baselines.run_rrs
run_trs = _literature_baselines.run_trs
from experiments.method_identity import (  # noqa: E402
    FORMAL_METHOD,
    LEGACY_FORMAL_METHOD,
    canonical_method_name,
    canonicalize_result_payload,
)
from experiments.runner import MasterScheduler, SystemEnvironment  # noqa: E402
from experiments.tgg_50_pilot import run_with_timeout  # noqa: E402
from experiments.two_stage_scheme_method import (  # noqa: E402
    _task_reliability_upper_bound,
    derive_initial_cost_memory_reference_rt,
    run_method,
)


METHODS = (FORMAL_METHOD, "DRG", "TRS", "RRS")
METHOD_CHOICES = METHODS + (LEGACY_FORMAL_METHOD,)
DEFAULT_METHODS = (FORMAL_METHOD, "DRG", "RRS")
DEFAULT_CHECKPOINT_EVERY = 10
DEFAULT_RHOS = tuple(round(0.90 + 0.01 * index, 2) for index in range(10))
Z_95 = 1.959963984540054


def _rho_values(start, stop, step):
    count = int(round((stop - start) / step))
    values = tuple(round(start + step * index, 10) for index in range(count + 1))
    if not values or abs(values[-1] - stop) > 1e-9:
        raise ValueError("rho range must include the stop value exactly")
    return values


def _build_environment(seed, ecu_count):
    random.seed(seed)
    np.random.seed(seed)
    high_ecus = min(4, ecu_count)
    return SystemEnvironment(
        num_high_ecus=high_ecus,
        num_low_ecus=ecu_count - high_ecus,
    )


def _relaxed_maximum_reliability(env):
    scheduler = MasterScheduler(
        deepcopy(env),
        0.0,
        float("inf"),
    )
    task_maxima = {
        task: _task_reliability_upper_bound(scheduler, task)
        for task in scheduler.env.tasks
    }
    return math.prod(task_maxima.values()), task_maxima


def _run_timed(timeout_s, function):
    started = time.perf_counter()
    try:
        result = run_with_timeout(timeout_s, function)
        return result, time.perf_counter() - started, None
    except TimeoutError as exc:
        return None, time.perf_counter() - started, f"TIMEOUT: {exc}"
    except Exception as exc:  # Keep the remaining paired experiment recoverable.
        return None, time.perf_counter() - started, (
            f"{type(exc).__name__}: {exc}"
        )


def _normalized_result(method, result, wall_runtime, r_req, rt_req, error):
    diagnostic_defaults = {
        "cost_schedule_runtime_s": None,
        "reliability_repair_runtime_s": None,
        "processor_reassignment_runtime_s": None,
        "method_adjustment_runtime_s": None,
        "reliability_repair_moves": None,
        "prs_moves": None,
        "prs_quota_scope": None,
        "prs_subtasks_assigned": None,
        "initial_prs_feasible": None,
        "initial_prs_response_time": None,
        "adjustment_entered": None,
        "adjustment_accepted_moves": None,
        "adjustment_candidates_checked": None,
        "hu_reference_cost": None,
        "hu_decomposition_bonus_eta": None,
    }
    if result is None:
        return {
            "method": method,
            "status": "TIMEOUT" if error and error.startswith("TIMEOUT") else "ERROR",
            "error": error,
            "cost": None,
            "response_time": None,
            "reliability": None,
            "internal_runtime_s": None,
            "wall_runtime_s": wall_runtime,
            "rel_ok": False,
            "rt_ok": False,
            "mem_ok": None,
            "asil_ok": None,
            "replica_independence_ok": None,
            "original_scope_success": False,
            "full_constraint_success": False,
            **diagnostic_defaults,
        }

    method = canonical_method_name(method)
    if method == FORMAL_METHOD:
        final = result.get("final") or {}
        cost = final.get("cost")
        response_time = final.get("wcrt")
        reliability = final.get("reliability")
        mem_ok = final.get("mem_ok")
        asil_ok = final.get("asil_ok")
        replica_independence_ok = True
    elif method == "DRG":
        final = result.get("final") or {}
        cost = final.get("cost")
        response_time = final.get("wcrt")
        reliability = final.get("rel_val")
        mem_ok = final.get("mem_ok")
        asil_ok = final.get("asil_ok")
        replica_independence_ok = final.get(
            "replica_independence_ok"
        )
    else:
        final = result.get("final") or {}
        cost = final.get("cost")
        response_time = final.get("response_time")
        reliability = final.get("reliability")
        mem_ok = final.get("mem_ok")
        asil_ok = final.get("asil_ok")
        replica_independence_ok = final.get(
            "replica_independence_ok"
        )

    rel_ok = reliability is not None and reliability >= r_req - 1e-12
    rt_ok = response_time is not None and response_time <= rt_req + 1e-9
    original_scope_success = bool(
        result.get("status") == "OK"
        and cost is not None
        and rel_ok
        and rt_ok
    )
    full_constraint_success = bool(
        original_scope_success
        and mem_ok is True
        and asil_ok is True
        and replica_independence_ok is True
    )
    diagnostics = dict(diagnostic_defaults)
    if method in {"TRS", "RRS"}:
        stage_runtime = result.get("stage_runtime_s") or {}
        reliability_repair = result.get("reliability_repair") or {}
        prs = result.get("prs") or {}
        initial_prs = result.get("initial_prs") or {}
        adjustment = result.get(method.lower()) or {}
        adjustment_runtime_key = (
            "task_reducing_s"
            if method == "TRS"
            else "reliability_raising_s"
        )
        diagnostics.update({
            "cost_schedule_runtime_s": stage_runtime.get(
                "cost_schedule_s"
            ),
            "reliability_repair_runtime_s": stage_runtime.get(
                "reliability_repair_s"
            ),
            "processor_reassignment_runtime_s": stage_runtime.get(
                "processor_reassignment_s"
            ),
            "method_adjustment_runtime_s": stage_runtime.get(
                adjustment_runtime_key
            ),
            "reliability_repair_moves": reliability_repair.get("moves"),
            "prs_moves": prs.get("moves"),
            "prs_quota_scope": prs.get("quota_scope"),
            "prs_subtasks_assigned": len(prs.get("quota_records", ())),
            "initial_prs_feasible": initial_prs.get("feasible"),
            "initial_prs_response_time": initial_prs.get("response_time"),
            "adjustment_entered": adjustment.get("entered"),
            "adjustment_accepted_moves": adjustment.get("accepted_moves"),
            "adjustment_candidates_checked": adjustment.get(
                "candidates_checked"
            ),
            "hu_reference_cost": adjustment.get(
                "reference_cost",
                reliability_repair.get("reference_cost"),
            ),
            "hu_decomposition_bonus_eta": adjustment.get(
                "eta",
                reliability_repair.get("eta"),
            ),
        })
    return {
        "method": method,
        "status": result.get("status", "UNKNOWN"),
        "error": error,
        "cost": cost,
        "response_time": response_time,
        "reliability": reliability,
        "internal_runtime_s": result.get("runtime_s"),
        "wall_runtime_s": wall_runtime,
        "rel_ok": rel_ok,
        "rt_ok": rt_ok,
        "mem_ok": mem_ok,
        "asil_ok": asil_ok,
        "replica_independence_ok": replica_independence_ok,
        "original_scope_success": original_scope_success,
        "full_constraint_success": full_constraint_success,
        **diagnostics,
    }


def _run_seed(payload):
    (
        seed,
        ecu_count,
        rhos,
        gamma,
        timeout_s,
        methods,
        reference_mode,
    ) = payload
    env = _build_environment(seed, ecu_count)
    relaxed_max, task_maxima = _relaxed_maximum_reliability(env)

    fixed_rt_req = None
    fixed_reference = None
    if reference_mode == "paper_initial":
        fixed_rt_req, fixed_reference = (
            derive_initial_cost_memory_reference_rt(
                env,
                gamma,
            )
        )
    elif reference_mode == "cost_schedule":
        fixed_rt_req, fixed_reference = derive_cost_schedule_reference_rt(
            env,
            gamma,
        )

    runs = []
    references = {}
    for rho in rhos:
        r_req = rho * relaxed_max
        if reference_mode == "algorithm1":
            rt_req, reference = derive_algorithm1_reference_rt(
                env,
                r_req,
                gamma,
            )
        else:
            rt_req, reference = fixed_rt_req, fixed_reference
        references[str(rho)] = reference
        if rt_req is None:
            return {
                "seed": seed,
                "status": "REFERENCE_FAIL",
                "relaxed_maximum_reliability": relaxed_max,
                "task_maxima": task_maxima,
                "references": references,
                "failed_rho": rho,
                "runs": runs,
            }
        method_registry = {
            FORMAL_METHOD: lambda: run_method(
                deepcopy(env),
                r_req,
                rt_req=rt_req,
                gamma=gamma,
            ),
            "DRG": lambda: run_drg(deepcopy(env), r_req, rt_req),
            "TRS": lambda: run_trs(
                deepcopy(env),
                r_req,
                rt_req,
            ),
            "RRS": lambda: run_rrs(
                deepcopy(env),
                r_req,
                rt_req,
            ),
        }
        method_calls = tuple(
            (method, method_registry[method])
            for method in methods
        )
        for method, function in method_calls:
            result, wall_runtime, error = _run_timed(timeout_s, function)
            runs.append({
                "seed": seed,
                "rho": rho,
                "R_max_relaxed": relaxed_max,
                "R_req": r_req,
                "RT_reference": reference.get("reference_response_time"),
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
        "seed": seed,
        "status": "OK",
        "relaxed_maximum_reliability": relaxed_max,
        "references": references,
        "runs": runs,
    }


def _mean_ci(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return None, None, 0
    mean = statistics.fmean(values)
    if len(values) == 1:
        return mean, 0.0, 1
    half_width = Z_95 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, half_width, len(values)


def _wilson_interval(successes, total):
    if total <= 0:
        return None, None
    proportion = successes / total
    denominator = 1.0 + Z_95 * Z_95 / total
    center = (
        proportion + Z_95 * Z_95 / (2.0 * total)
    ) / denominator
    half_width = (
        Z_95
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + Z_95 * Z_95 / (4.0 * total * total)
        )
        / denominator
    )
    return center - half_width, center + half_width


def _summarize(seed_results, rhos, methods=METHODS):
    raw_rows = [
        row
        for seed_result in seed_results
        for row in seed_result.get("runs", ())
    ]
    summary_rows = []
    for rho in rhos:
        rows_at_rho = [
            row for row in raw_rows
            if abs(row["rho"] - rho) < 1e-12
        ]
        methods_by_seed = {}
        for row in rows_at_rho:
            methods_by_seed.setdefault(row["seed"], {})[row["method"]] = row
        common_success_seeds = {
            seed
            for seed, method_rows in methods_by_seed.items()
            if all(
                method_rows.get(method, {}).get("full_constraint_success")
                for method in methods
            )
        }
        for method in methods:
            rows = [
                row for row in rows_at_rho
                if row["method"] == method
            ]
            total = len(rows)
            original_successes = sum(
                row["original_scope_success"] for row in rows
            )
            full_successes = sum(
                row["full_constraint_success"] for row in rows
            )
            resource_compliant = sum(
                row["original_scope_success"]
                and row["mem_ok"] is True
                and row["asil_ok"] is True
                for row in rows
            )
            full_rows = [
                row for row in rows if row["full_constraint_success"]
            ]
            original_rows = [
                row for row in rows if row["original_scope_success"]
            ]
            original_cost_mean, original_cost_ci, original_cost_n = _mean_ci(
                row["cost"] for row in original_rows
            )
            cost_mean, cost_ci, cost_n = _mean_ci(
                row["cost"] for row in full_rows
            )
            rt_mean, rt_ci, rt_n = _mean_ci(
                row["response_time"] for row in full_rows
            )
            runtime_mean, runtime_ci, runtime_n = _mean_ci(
                row["wall_runtime_s"] for row in rows
            )
            paired_rows = [
                row for row in rows
                if row["seed"] in common_success_seeds
            ]
            paired_cost_mean, paired_cost_ci, paired_cost_n = _mean_ci(
                row["cost"] for row in paired_rows
            )
            paired_rt_mean, paired_rt_ci, paired_rt_n = _mean_ci(
                row["response_time"] for row in paired_rows
            )
            success_low, success_high = _wilson_interval(
                full_successes,
                total,
            )
            summary_rows.append({
                "rho": rho,
                "method": method,
                "total_runs": total,
                "original_scope_successes": original_successes,
                "original_scope_success_pct": (
                    100.0 * original_successes / total if total else None
                ),
                "resource_compliant_successes": resource_compliant,
                "resource_compliance_pct_of_original": (
                    100.0 * resource_compliant / original_successes
                    if original_successes else None
                ),
                "full_constraint_successes": full_successes,
                "full_constraint_success_pct": (
                    100.0 * full_successes / total if total else None
                ),
                "full_success_ci_low_pct": (
                    100.0 * success_low if success_low is not None else None
                ),
                "full_success_ci_high_pct": (
                    100.0 * success_high if success_high is not None else None
                ),
                "original_cost_mean_keuro": original_cost_mean,
                "original_cost_ci95_keuro": original_cost_ci,
                "original_cost_n": original_cost_n,
                "cost_mean_keuro": cost_mean,
                "cost_ci95_keuro": cost_ci,
                "cost_n": cost_n,
                "response_time_mean_us": rt_mean,
                "response_time_ci95_us": rt_ci,
                "response_time_n": rt_n,
                "paired_common_successes": len(common_success_seeds),
                "paired_cost_mean_keuro": paired_cost_mean,
                "paired_cost_ci95_keuro": paired_cost_ci,
                "paired_cost_n": paired_cost_n,
                "paired_response_time_mean_us": paired_rt_mean,
                "paired_response_time_ci95_us": paired_rt_ci,
                "paired_response_time_n": paired_rt_n,
                "runtime_mean_s": runtime_mean,
                "runtime_ci95_s": runtime_ci,
                "runtime_n": runtime_n,
                "timeouts": sum(row["status"] == "TIMEOUT" for row in rows),
                "errors": sum(row["status"] == "ERROR" for row in rows),
            })
    return raw_rows, summary_rows


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fieldnames.append(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _configuration(args, rhos, methods):
    if args.reference_mode == "paper_initial":
        rt_definition = (
            "gamma * proposed cost-and-memory-priority initial "
            "allocation response time before reliability repair; "
            "independent of rho"
        )
    elif args.reference_mode == "cost_schedule":
        rt_definition = (
            "gamma * Hu Section IV-A development cost-minimization "
            "schedule response time; independent of rho; ablation only"
        )
    else:
        rt_definition = (
            "gamma * Hu Algorithm-1 reliability-constrained reference "
            "response time at each rho; ablation only"
        )
    return {
        "baseline_implementation_revision": BASELINE_IMPLEMENTATION_REVISION,
        "tasks": 31,
        "ecus": args.ecus,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "rhos": list(rhos),
        "gamma": args.gamma,
        "hu_decomposition_bonus_eta": HU_DECOMPOSITION_BONUS_ETA,
        "timeout_s_per_method": args.timeout,
        "workers": args.workers,
        "methods": list(methods),
        "reference_mode": args.reference_mode,
        "reference_depends_on_rho": args.reference_mode == "algorithm1",
        "R_req_definition": "rho * relaxed maximum reliability",
        "RT_req_definition": rt_definition,
        "method_scope": {
            FORMAL_METHOD: "ASIL, memory, reliability, and real-time",
            "DRG": (
                "reliability, real-time, and distinct-ECU subtasks; "
                "posterior memory/ASIL check"
            ),
            "TRS": (
                "reliability, real-time, and distinct-ECU subtasks; "
                "posterior memory/ASIL check"
            ),
            "RRS": (
                "reliability, real-time, and distinct-ECU subtasks; "
                "posterior memory/ASIL check"
            ),
        },
    }


def _add_checkpoint_argument(parser):
    def positive_int(value):
        parsed = int(value)
        if parsed < 1:
            raise argparse.ArgumentTypeError("must be positive")
        return parsed

    parser.add_argument(
        "--checkpoint-every",
        type=positive_int,
        default=DEFAULT_CHECKPOINT_EVERY,
        help=(
            "Write an intermediate JSON checkpoint after this many newly "
            "completed items; CSV files are written only at completion."
        ),
    )


def _checkpoint_due(completed_since_start, checkpoint_every):
    if checkpoint_every < 1:
        raise ValueError("checkpoint interval must be positive")
    return completed_since_start % checkpoint_every == 0


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the paired reliability-requirement sensitivity study."
    )
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ecus", type=int, default=16)
    parser.add_argument("--rho-start", type=float, default=0.90)
    parser.add_argument("--rho-stop", type=float, default=0.99)
    parser.add_argument("--rho-step", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument(
        "--reference-mode",
        choices=("paper_initial", "cost_schedule", "algorithm1"),
        default="paper_initial",
        help=(
            "Use the proposed cost-and-memory-priority initial allocation "
            "(formal setting), Hu's Section IV-A cost schedule, or Hu's "
            "rho-dependent Algorithm-1 schedule."
        ),
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_CHOICES,
        default=list(DEFAULT_METHODS),
        help="Run only the selected methods.",
    )
    parser.add_argument(
        "--base-results",
        type=Path,
        help=(
            "Preserve runs from an existing JSON result and add only the "
            "selected methods."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, multiprocessing.cpu_count())),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "results"
            / (
                "reliability_requirement_sensitivity_31tasks_"
                "50seeds_paper_initial_rtref.json"
            )
        ),
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Rerun the selected methods for every seed.",
    )
    _add_checkpoint_argument(parser)
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    return args


def _covered_methods(seed_results):
    return {
        row["method"]
        for seed_result in seed_results
        for row in seed_result.get("runs", ())
    }


def _has_coverage(seed_result, methods, rhos):
    available = {
        (row["method"], round(float(row["rho"]), 10))
        for row in seed_result.get("runs", ())
    }
    return all(
        (method, round(float(rho), 10)) in available
        for method in methods
        for rho in rhos
    )


def _merge_seed_result(previous, update):
    if previous is None:
        return update
    runs = {
        (row["method"], round(float(row["rho"]), 10)): row
        for row in previous.get("runs", ())
    }
    runs.update({
        (row["method"], round(float(row["rho"]), 10)): row
        for row in update.get("runs", ())
    })
    merged = dict(previous)
    merged.update({
        key: value
        for key, value in update.items()
        if key != "runs"
    })
    merged["runs"] = sorted(
        runs.values(),
        key=lambda row: (float(row["rho"]), METHODS.index(row["method"])),
    )
    return merged


def _validate_base_results(payload, args, rhos):
    configuration = payload.get("configuration", {})
    expected = {
        "tasks": 31,
        "ecus": args.ecus,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "rhos": list(rhos),
        "gamma": args.gamma,
        "reference_mode": args.reference_mode,
    }
    mismatches = {
        key: (configuration.get(key), value)
        for key, value in expected.items()
        if configuration.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "base result configuration does not match this run: "
            f"{mismatches}"
        )


def main():
    args = _parse_args()
    if args.seeds <= 0:
        raise SystemExit("--seeds must be positive")
    if args.ecus < 4:
        raise SystemExit("--ecus must be at least 4")
    if not 0.0 < args.gamma:
        raise SystemExit("--gamma must be positive")
    rhos = _rho_values(args.rho_start, args.rho_stop, args.rho_step)
    requested_methods = tuple(
        dict.fromkeys(canonical_method_name(method) for method in args.methods)
    )

    completed = {}
    previous_elapsed_s = 0.0
    base_methods = set()
    base_payload = None
    if args.base_results is not None:
        if not args.base_results.is_file():
            raise SystemExit(
                f"--base-results does not exist: {args.base_results}"
            )
        base_payload = canonicalize_result_payload(json.loads(
            args.base_results.read_text(encoding="utf-8")
        ))
        _validate_base_results(base_payload, args, rhos)
        base_seed_results = base_payload.get("seed_results", ())
        base_methods = _covered_methods(base_seed_results)
        completed = {
            int(item["seed"]): item
            for item in base_seed_results
            if item.get("status") == "OK"
        }

    output_methods = tuple(
        method
        for method in METHODS
        if method in base_methods or method in requested_methods
    )
    configuration = _configuration(args, rhos, output_methods)

    if args.output.is_file() and not args.restart:
        previous = canonicalize_result_payload(
            json.loads(args.output.read_text(encoding="utf-8"))
        )
        if previous.get("configuration") != configuration:
            raise SystemExit(
                "refusing to overwrite an existing result with a different "
                f"configuration: {args.output}. Choose another --output."
            )
        previous_elapsed_s = float(previous.get("elapsed_s", 0.0))
        completed = {
            int(item["seed"]): item
            for item in previous.get("seed_results", ())
            if item.get("status") == "OK"
        }
        if completed:
            print(
                f"Resume: {len(completed)} completed seeds loaded from "
                f"{args.output}",
                flush=True,
            )

    requested_seeds = configuration["seeds"]
    pending = []
    for seed in requested_seeds:
        current = completed.get(seed)
        missing_methods = (
            requested_methods
            if args.restart
            else tuple(
                method
                for method in requested_methods
                if not _has_coverage(current or {}, (method,), rhos)
            )
        )
        if missing_methods:
            pending.append((
                seed,
                args.ecus,
                rhos,
                args.gamma,
                args.timeout,
                missing_methods,
                args.reference_mode,
            ))

    started = time.perf_counter()
    run_has_work = bool(pending)
    print(
        f"Reliability sensitivity: {len(requested_seeds)} paired seeds, "
        f"{len(rhos)} rho values, methods={','.join(requested_methods)}, "
        f"{args.workers} workers",
        flush=True,
    )

    def checkpoint(write_csv=False):
        seed_results = [completed[seed] for seed in sorted(completed)]
        raw_rows, summary_rows = _summarize(
            seed_results,
            rhos,
            output_methods,
        )
        complete_count = sum(
            _has_coverage(seed_result, output_methods, rhos)
            for seed_result in seed_results
        )
        payload = {
            "status": (
                "COMPLETE"
                if complete_count == len(requested_seeds)
                else "PARTIAL"
            ),
            "configuration": configuration,
            "completed_seeds": complete_count,
            "elapsed_s": (
                previous_elapsed_s + time.perf_counter() - started
                if run_has_work
                else previous_elapsed_s
            ),
            "seed_results": seed_results,
            "summary": summary_rows,
        }
        _atomic_write_json(args.output, payload)
        if write_csv:
            _write_csv(
                args.output.with_name(args.output.stem + "_raw.csv"),
                raw_rows,
            )
            _write_csv(
                args.output.with_name(args.output.stem + "_summary.csv"),
                summary_rows,
            )

    if pending:
        processed = 0
        with multiprocessing.Pool(processes=args.workers) as pool:
            for seed_result in pool.imap_unordered(_run_seed, pending):
                seed = int(seed_result["seed"])
                completed[seed] = _merge_seed_result(
                    completed.get(seed),
                    seed_result,
                )
                processed += 1
                if _checkpoint_due(processed, args.checkpoint_every):
                    checkpoint()
                status_counts = Counter(
                    row["status"]
                    for row in seed_result.get("runs", ())
                )
                status_summary = ",".join(
                    f"{status}:{count}"
                    for status, count in sorted(status_counts.items())
                )
                print(
                    f"[{processed:02d}/{len(pending)}] "
                    f"seed={seed_result['seed']:02d}, "
                    f"runs={len(seed_result.get('runs', ()))}, "
                    f"statuses={status_summary}, "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    checkpoint(write_csv=True)

    print(f"JSON: {args.output}")
    print(f"Raw CSV: {args.output.with_name(args.output.stem + '_raw.csv')}")
    print(
        "Summary CSV: "
        f"{args.output.with_name(args.output.stem + '_summary.csv')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
