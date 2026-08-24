#!/usr/bin/env python3
"""Paired ECU-storage-capacity sensitivity experiment for the real benchmark."""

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
EXPERIMENT_REVISION = "storage_capacity_eta_v1"


def _eta_values(start, stop, step):
    count = int(round((stop - start) / step))
    values = tuple(round(start + step * index, 10) for index in range(count + 1))
    if not values or abs(values[-1] - stop) > 1e-9:
        raise ValueError("eta range must include the stop value exactly")
    return values


def _total_initial_task_memory(env):
    return sum(
        env.task_mem[task][env.req_asil[task]]
        for task in env.tasks
    )


def _total_ecu_capacity(env):
    return sum(properties["mem"] for properties in env.nodes.values())


def _initial_memory_ratio(env):
    demand = _total_initial_task_memory(env)
    if demand <= 0.0:
        raise ValueError("total initial task memory must be positive")
    return _total_ecu_capacity(env) / demand


def _scale_ecu_capacity(env, eta):
    if eta <= 0.0:
        raise ValueError("eta must be positive")
    scaled = deepcopy(env)
    for properties in scaled.nodes.values():
        properties["mem"] *= eta
    return scaled


def _close(left, right, tolerance=1e-9):
    return abs(float(left) - float(right)) <= tolerance * max(
        1.0,
        abs(float(left)),
        abs(float(right)),
    )


def _validated_reused_rows(source_seed, relaxed_maximum, r_req, reference_rt):
    if source_seed is None:
        return None
    if source_seed.get("status") != "OK":
        raise ValueError("eta=1 source seed is not complete")
    if not _close(
        source_seed["relaxed_maximum_reliability"],
        relaxed_maximum,
        tolerance=1e-12,
    ):
        raise ValueError("eta=1 source uses a different generated instance")
    source_reference = source_seed.get("reference") or {}
    if not _close(
        source_reference.get("reference_response_time"),
        reference_rt,
        tolerance=1e-12,
    ):
        raise ValueError("eta=1 source uses a different RT reference")

    rows = [
        deepcopy(row)
        for row in source_seed.get("runs", ())
        if abs(float(row.get("gamma", -1.0)) - 1.0) < 1e-12
    ]
    if {row.get("method") for row in rows} != set(METHODS):
        raise ValueError("eta=1 source does not contain all formal methods")
    for row in rows:
        if not _close(row["R_req"], r_req, tolerance=1e-12):
            raise ValueError("eta=1 source uses a different reliability requirement")
        if not _close(row["RT_req"], reference_rt, tolerance=1e-12):
            raise ValueError("eta=1 source uses a different real-time requirement")
    return rows


def _run_seed(payload):
    seed, ecu_count, rho, etas, timeout_s, source_seed = payload
    baseline_env = _build_environment(seed, ecu_count)
    relaxed_maximum, task_maxima = _relaxed_maximum_reliability(baseline_env)
    r_req = rho * relaxed_maximum
    reference_rt, reference = derive_initial_cost_memory_reference_rt(
        baseline_env,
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

    baseline_demand = _total_initial_task_memory(baseline_env)
    baseline_capacity = _total_ecu_capacity(baseline_env)
    baseline_ratio = _initial_memory_ratio(baseline_env)
    reused_rows = _validated_reused_rows(
        source_seed,
        relaxed_maximum,
        r_req,
        reference_rt,
    )

    runs = []
    for eta in etas:
        scaled_env = _scale_ecu_capacity(baseline_env, eta)
        actual_capacity = _total_ecu_capacity(scaled_env)
        actual_ratio = _initial_memory_ratio(scaled_env)
        shared = {
            "seed": seed,
            "rho": rho,
            "gamma": 1.0,
            "eta": eta,
            "capacity_scale": eta,
            "R_max_relaxed": relaxed_maximum,
            "R_req": r_req,
            "RT_reference": reference_rt,
            "RT_req": reference_rt,
            "initial_task_memory_mb": baseline_demand,
            "baseline_ecu_capacity_mb": baseline_capacity,
            "actual_ecu_capacity_mb": actual_capacity,
            "rho_mem_eta1": baseline_ratio,
            "rho_mem_actual": actual_ratio,
        }
        if abs(eta - 1.0) < 1e-12 and reused_rows is not None:
            for source_row in reused_rows:
                row = dict(source_row)
                row.update(shared)
                row["eta_one_reused"] = True
                runs.append(row)
            continue

        calls = (
            (
                FORMAL_METHOD,
                lambda: run_method(
                    deepcopy(scaled_env),
                    r_req,
                    rt_req=reference_rt,
                    gamma=1.0,
                ),
            ),
            (
                "DRG",
                lambda: run_drg(
                    deepcopy(scaled_env),
                    r_req,
                    reference_rt,
                ),
            ),
            (
                "RRS",
                lambda: run_rrs(
                    deepcopy(scaled_env),
                    r_req,
                    reference_rt,
                ),
            ),
        )
        for method, function in calls:
            result, wall_runtime, error = _run_timed(timeout_s, function)
            runs.append({
                **shared,
                "eta_one_reused": False,
                **_normalized_result(
                    method,
                    result,
                    wall_runtime,
                    r_req,
                    reference_rt,
                    error,
                ),
            })
    return {
        "seed": seed,
        "status": "OK",
        "relaxed_maximum_reliability": relaxed_maximum,
        "task_maxima": task_maxima,
        "reference": reference,
        "baseline_memory": {
            "initial_task_memory_mb": baseline_demand,
            "ecu_capacity_mb": baseline_capacity,
            "rho_mem": baseline_ratio,
        },
        "runs": runs,
    }


def _summarize(seed_results, etas):
    raw_rows = [
        row
        for seed_result in seed_results
        for row in seed_result.get("runs", ())
    ]
    summary_rows = []
    for eta in etas:
        rows_at_eta = [
            row
            for row in raw_rows
            if abs(float(row["eta"]) - eta) < 1e-12
        ]
        for method in METHODS:
            rows = [row for row in rows_at_eta if row["method"] == method]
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
            success_low, success_high = _wilson_interval(
                full_successes,
                total,
            )
            summary_rows.append({
                "rho": raw_rows[0]["rho"] if raw_rows else None,
                "gamma": 1.0,
                "eta": eta,
                "capacity_scale": eta,
                "method": method,
                "total_runs": total,
                "rho_mem_eta1_mean": statistics.fmean(
                    row["rho_mem_eta1"] for row in rows
                ) if rows else None,
                "rho_mem_actual_mean": statistics.fmean(
                    row["rho_mem_actual"] for row in rows
                ) if rows else None,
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
                "runtime_mean_s": runtime_mean,
                "runtime_ci95_s": runtime_ci,
                "runtime_n": runtime_n,
                "timeouts": sum(row["status"] == "TIMEOUT" for row in rows),
                "errors": sum(row["status"] == "ERROR" for row in rows),
                "eta_one_reused_runs": sum(
                    bool(row.get("eta_one_reused")) for row in rows
                ),
            })
    return raw_rows, summary_rows


def _canonicalize_seed_result(seed_result):
    for row in seed_result.get("runs", ()):
        legacy_reference = row.pop("RT_reference_eta1", None)
        if legacy_reference is not None:
            row.setdefault("RT_reference", legacy_reference)
    return seed_result


def _configuration(args, etas, reuse_source):
    return {
        "experiment_revision": EXPERIMENT_REVISION,
        "baseline_implementation_revision": BASELINE_IMPLEMENTATION_REVISION,
        "hu_decomposition_bonus_eta": HU_DECOMPOSITION_BONUS_ETA,
        "tasks": 31,
        "ecus": args.ecus,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "rho": args.rho,
        "gamma": 1.0,
        "etas": list(etas),
        "timeout_s_per_method": args.timeout,
        "workers": args.workers,
        "methods": list(METHODS),
        "R_req_definition": "rho * relaxed maximum reliability",
        "RT_req_definition": (
            "per-seed response time of the proposed cost-and-memory-priority "
            "initial allocation at eta=1; fixed for every eta"
        ),
        "eta_definition": (
            "rho_mem(eta) / rho_mem(1); implemented by multiplying every "
            "baseline ECU capacity by eta while keeping task memory fixed"
        ),
        "rho_mem_definition": (
            "total ECU memory capacity divided by the sum of original-task "
            "memory at required ASIL"
        ),
        "development_cost_aggregation": (
            "mean over each method's original-scope successful runs at each "
            "eta; failures excluded; no fixed common-seed cohort"
        ),
        "eta_one_reuse_source": str(reuse_source) if reuse_source else None,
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
        tuple(configuration["etas"]),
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


def _default_eta_one_source():
    return (
        PROJECT_ROOT
        / "data"
        / "results"
        / (
            "realtime_requirement_sensitivity_31tasks_50seeds_"
            "rho096_paper_initial_w4.json"
        )
    )


def _load_eta_one_source(path, args):
    if path is None:
        return {}
    if not path.is_file():
        raise SystemExit(f"eta=1 reuse source does not exist: {path}")
    payload = canonicalize_result_payload(
        json.loads(path.read_text(encoding="utf-8"))
    )
    configuration = payload.get("configuration") or {}
    expected_seeds = set(range(args.seed_start, args.seed_start + args.seeds))
    source_seeds = set(configuration.get("seeds", ()))
    checks = (
        payload.get("status") == "COMPLETE",
        configuration.get("tasks") == 31,
        configuration.get("ecus") == args.ecus,
        expected_seeds <= source_seeds,
        _close(configuration.get("rho"), args.rho, tolerance=1e-12),
        set(configuration.get("methods", ())) == set(METHODS),
        any(
            abs(float(gamma) - 1.0) < 1e-12
            for gamma in configuration.get("gammas", ())
        ),
    )
    if not all(checks):
        raise SystemExit(
            "eta=1 reuse source is incompatible with this experiment"
        )
    return {
        int(item["seed"]): item
        for item in payload.get("seed_results", ())
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the paired ECU-storage-capacity sensitivity study."
    )
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ecus", type=int, default=16)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--eta-start", type=float, default=0.4)
    parser.add_argument("--eta-stop", type=float, default=1.6)
    parser.add_argument("--eta-step", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--eta-one-source",
        type=Path,
        default=_default_eta_one_source(),
        help="Completed gamma study from which the eta=1 rows are reused.",
    )
    parser.add_argument(
        "--no-reuse-eta-one",
        action="store_true",
        help="Run eta=1 again instead of reusing a compatible prior result.",
    )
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
            "storage_capacity_sensitivity_31tasks_"
            f"{args.seeds}seeds_rho{rho_tag:03d}_gamma100.json"
        )
    )


def _print_summary(summary_rows):
    print("\n=== ECU-storage-capacity summary ===")
    print(
        f"{'eta':>4} {'method':<6} {'orig.':>7} {'full':>7} "
        f"{'cost':>10} {'time(s)':>10}"
    )
    print("-" * 51)
    for row in summary_rows:
        cost = row["original_cost_mean_keuro"]
        runtime = row["runtime_mean_s"]
        print(
            f"{row['eta']:>4.1f} {row['method']:<6} "
            f"{row['original_scope_success_pct']:>6.1f}% "
            f"{row['full_constraint_success_pct']:>6.1f}% "
            f"{cost if cost is not None else float('nan'):>10.2f} "
            f"{runtime if runtime is not None else float('nan'):>10.4f}"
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
    if args.eta_step <= 0.0:
        raise SystemExit("--eta-step must be positive")
    if args.eta_start <= 0.0 or args.eta_stop < args.eta_start:
        raise SystemExit("invalid eta range")

    etas = _eta_values(args.eta_start, args.eta_stop, args.eta_step)
    reuse_path = None if args.no_reuse_eta_one else args.eta_one_source
    source_by_seed = _load_eta_one_source(reuse_path, args)
    configuration = _configuration(args, etas, reuse_path)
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
            int(item["seed"]): _canonicalize_seed_result(item)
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
            etas,
            args.timeout,
            source_by_seed.get(seed),
        )
        for seed in configuration["seeds"]
        if seed not in completed
    ]
    started = time.perf_counter()
    print(
        f"ECU storage capacity: seeds={args.seeds}, rho={args.rho:.2f}, "
        f"gamma=1.0, eta={etas[0]:.1f}..{etas[-1]:.1f}, "
        f"methods={','.join(METHODS)}, workers={args.workers}, "
        f"reuse-eta1={'yes' if source_by_seed else 'no'}",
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
    _, summary_rows = _summarize(
        [completed[seed] for seed in sorted(completed)],
        etas,
    )
    _print_summary(summary_rows)
    print(f"\nJSON: {output}")
    print(f"Raw CSV: {output.with_name(output.stem + '_raw.csv')}")
    print(f"Summary CSV: {output.with_name(output.stem + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
