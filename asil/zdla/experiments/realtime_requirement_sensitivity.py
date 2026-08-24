#!/usr/bin/env python3
"""Paired real-time-requirement sensitivity experiment."""

from __future__ import annotations

import argparse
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
    _atomic_write_json,
    _build_environment,
    _checkpoint_due,
    _mean_ci,
    _normalized_result,
    _relaxed_maximum_reliability,
    _run_timed,
    _wilson_interval,
    _write_csv,
)
from experiments.two_stage_scheme_method import (  # noqa: E402
    derive_initial_cost_memory_reference_rt,
    run_method,
)


METHODS = (FORMAL_METHOD, "DRG", "RRS")
EXPERIMENT_REVISION = "gamma_paper_initial_v1"


def _gamma_values(start, stop, step):
    count = int(round((stop - start) / step))
    values = tuple(round(start + step * index, 10) for index in range(count + 1))
    if not values or abs(values[-1] - stop) > 1e-9:
        raise ValueError("gamma range must include the stop value exactly")
    return values


def _run_seed(payload):
    seed, ecu_count, rho, gammas, timeout_s = payload
    env = _build_environment(seed, ecu_count)
    relaxed_maximum, task_maxima = _relaxed_maximum_reliability(env)
    r_req = rho * relaxed_maximum
    reference_rt, reference = derive_initial_cost_memory_reference_rt(
        env,
        1.0,
    )
    if reference_rt is None:
        return {
            "seed": seed,
            "status": "REFERENCE_FAIL",
            "relaxed_maximum_reliability": relaxed_maximum,
            "task_maxima": task_maxima,
            "reference": reference,
            "runs": [],
        }

    runs = []
    for gamma in gammas:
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
        for method, function in calls:
            result, wall_runtime, error = _run_timed(timeout_s, function)
            runs.append({
                "seed": seed,
                "rho": rho,
                "gamma": gamma,
                "R_max_relaxed": relaxed_maximum,
                "R_req": r_req,
                "RT_reference": reference_rt,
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
        "relaxed_maximum_reliability": relaxed_maximum,
        "task_maxima": task_maxima,
        "reference": reference,
        "runs": runs,
    }


def _summarize(seed_results, gammas):
    raw_rows = [
        row
        for seed_result in seed_results
        for row in seed_result.get("runs", ())
    ]
    summary_rows = []
    for gamma in gammas:
        rows_at_gamma = [
            row
            for row in raw_rows
            if abs(float(row["gamma"]) - gamma) < 1e-12
        ]
        methods_by_seed = {}
        for row in rows_at_gamma:
            methods_by_seed.setdefault(row["seed"], {})[row["method"]] = row
        common_success_seeds = {
            seed
            for seed, method_rows in methods_by_seed.items()
            if all(
                method_rows.get(method, {}).get("full_constraint_success")
                for method in METHODS
            )
        }
        for method in METHODS:
            rows = [
                row for row in rows_at_gamma if row["method"] == method
            ]
            total = len(rows)
            original_rows = [
                row for row in rows if row["original_scope_success"]
            ]
            full_rows = [
                row for row in rows if row["full_constraint_success"]
            ]
            original_successes = len(original_rows)
            full_successes = len(full_rows)
            resource_compliant = sum(
                row["original_scope_success"]
                and row["mem_ok"] is True
                and row["asil_ok"] is True
                for row in rows
            )
            # Match Hu et al.: average each method over its own successful runs.
            original_cost_mean, original_cost_ci, original_cost_n = _mean_ci(
                row["cost"] for row in original_rows
            )
            cost_mean, cost_ci, cost_n = _mean_ci(
                row["cost"] for row in full_rows
            )
            response_mean, response_ci, response_n = _mean_ci(
                row["response_time"] for row in full_rows
            )
            runtime_mean, runtime_ci, runtime_n = _mean_ci(
                row["wall_runtime_s"] for row in rows
            )
            paired_rows = [
                row
                for row in rows
                if row["seed"] in common_success_seeds
            ]
            paired_cost_mean, paired_cost_ci, paired_cost_n = _mean_ci(
                row["cost"] for row in paired_rows
            )
            success_low, success_high = _wilson_interval(
                full_successes,
                total,
            )
            summary_rows.append({
                "rho": raw_rows[0]["rho"] if raw_rows else None,
                "gamma": gamma,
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
                "response_time_mean_us": response_mean,
                "response_time_ci95_us": response_ci,
                "response_time_n": response_n,
                "paired_common_successes": len(common_success_seeds),
                "paired_cost_mean_keuro": paired_cost_mean,
                "paired_cost_ci95_keuro": paired_cost_ci,
                "paired_cost_n": paired_cost_n,
                "runtime_mean_s": runtime_mean,
                "runtime_ci95_s": runtime_ci,
                "runtime_n": runtime_n,
                "timeouts": sum(row["status"] == "TIMEOUT" for row in rows),
                "errors": sum(row["status"] == "ERROR" for row in rows),
            })
    return raw_rows, summary_rows


def _configuration(args, gammas):
    return {
        "experiment_revision": EXPERIMENT_REVISION,
        "baseline_implementation_revision": BASELINE_IMPLEMENTATION_REVISION,
        "hu_decomposition_bonus_eta": HU_DECOMPOSITION_BONUS_ETA,
        "tasks": 31,
        "ecus": args.ecus,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "rho": args.rho,
        "gammas": list(gammas),
        "timeout_s_per_method": args.timeout,
        "workers": args.workers,
        "methods": list(METHODS),
        "R_req_definition": "rho * relaxed maximum reliability",
        "RT_req_definition": (
            "gamma * proposed cost-and-memory-priority initial allocation "
            "response time before reliability repair; independent of rho"
        ),
        "development_cost_aggregation": (
            "mean over each method's original-scope successful runs at each "
            "gamma; failures excluded; no fixed common-seed cohort"
        ),
        "method_scope": {
            FORMAL_METHOD: "ASIL, memory, reliability, and real-time",
            "DRG": (
                "reliability, real-time, and distinct-ECU subtasks; "
                "posterior memory/ASIL check"
            ),
            "RRS": (
                "reliability, real-time, and distinct-ECU subtasks; "
                "posterior memory/ASIL check"
            ),
        },
    }


def _write_checkpoint(
    path,
    configuration,
    completed,
    elapsed_s,
    write_csv=False,
):
    seed_results = [completed[seed] for seed in sorted(completed)]
    raw_rows, summary_rows = _summarize(
        seed_results,
        tuple(configuration["gammas"]),
    )
    payload = {
        "status": (
            "COMPLETE"
            if len(seed_results) == len(configuration["seeds"])
            else "PARTIAL"
        ),
        "configuration": configuration,
        "completed_seeds": len(seed_results),
        "elapsed_s": elapsed_s,
        "seed_results": seed_results,
        "summary": summary_rows,
    }
    _atomic_write_json(path, payload)
    if write_csv:
        _write_csv(path.with_name(path.stem + "_raw.csv"), raw_rows)
        _write_csv(path.with_name(path.stem + "_summary.csv"), summary_rows)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the paired real-time-requirement sensitivity study."
    )
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ecus", type=int, default=16)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--gamma-start", type=float, default=0.6)
    parser.add_argument("--gamma-stop", type=float, default=1.4)
    parser.add_argument("--gamma-step", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore a compatible partial result and rerun all seeds.",
    )
    _add_checkpoint_argument(parser)
    return parser.parse_args()


def _default_output(args):
    rho_tag = int(round(100 * args.rho))
    return (
        PROJECT_ROOT
        / "data"
        / "results"
        / (
            "realtime_requirement_sensitivity_31tasks_"
            f"{args.seeds}seeds_rho{rho_tag:03d}_paper_initial.json"
        )
    )


def main():
    args = _parse_args()
    if args.seeds <= 0:
        raise SystemExit("--seeds must be positive")
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.ecus < 4:
        raise SystemExit("--ecus must be at least 4")
    if not 0.0 < args.rho <= 1.0:
        raise SystemExit("--rho must be in (0, 1]")
    if args.gamma_step <= 0.0:
        raise SystemExit("--gamma-step must be positive")
    if args.gamma_start <= 0.0 or args.gamma_stop < args.gamma_start:
        raise SystemExit("invalid gamma range")

    gammas = _gamma_values(
        args.gamma_start,
        args.gamma_stop,
        args.gamma_step,
    )
    configuration = _configuration(args, gammas)
    output = args.output or _default_output(args)
    completed = {}
    previous_elapsed_s = 0.0
    if output.is_file() and not args.restart:
        previous = canonicalize_result_payload(
            json.loads(output.read_text(encoding="utf-8"))
        )
        if previous.get("configuration") != configuration:
            raise SystemExit(
                "refusing to resume a result with a different configuration: "
                f"{output}"
            )
        completed = {
            int(item["seed"]): item
            for item in previous.get("seed_results", ())
            if item.get("status") == "OK"
        }
        previous_elapsed_s = float(previous.get("elapsed_s", 0.0))
        if completed:
            print(
                f"Resume: {len(completed)} completed seeds loaded from {output}",
                flush=True,
            )

    pending = [
        (
            seed,
            args.ecus,
            args.rho,
            gammas,
            args.timeout,
        )
        for seed in configuration["seeds"]
        if seed not in completed
    ]
    started = time.perf_counter()
    print(
        f"Gamma sensitivity: seeds={args.seeds}, rho={args.rho:.2f}, "
        f"gamma={gammas[0]:.1f}..{gammas[-1]:.1f}, "
        f"methods={','.join(METHODS)}, workers={args.workers}",
        flush=True,
    )

    processed = 0

    def accept(result):
        nonlocal processed
        seed = int(result["seed"])
        completed[seed] = result
        processed += 1
        elapsed = previous_elapsed_s + time.perf_counter() - started
        if _checkpoint_due(processed, args.checkpoint_every):
            _write_checkpoint(output, configuration, completed, elapsed)
        statuses = statistics.fmean(
            row["full_constraint_success"]
            for row in result.get("runs", ())
        ) if result.get("runs") else 0.0
        print(
            f"[{len(completed):02d}/{args.seeds}] seed={seed:02d}, "
            f"full-success cells={100.0 * statuses:.1f}%, "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    if args.workers == 1:
        for payload in pending:
            accept(_run_seed(payload))
    elif pending:
        with multiprocessing.Pool(processes=args.workers) as pool:
            for result in pool.imap_unordered(_run_seed, pending):
                accept(result)

    elapsed = previous_elapsed_s + time.perf_counter() - started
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
