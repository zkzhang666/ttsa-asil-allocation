#!/usr/bin/env python3
"""Paired ECU-ASIL-capability sensitivity experiment."""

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
ASIL_CAPABILITIES = ("A", "B", "C", "D")
EXPERIMENT_REVISION = "uniform_ecu_asil_capability_v2_with_A"


def _close(left, right, tolerance=1e-9):
    return abs(float(left) - float(right)) <= tolerance * max(
        1.0,
        abs(float(left)),
        abs(float(right)),
    )


def _set_all_ecu_capabilities(env, capability):
    if capability not in ASIL_CAPABILITIES:
        raise ValueError(f"unsupported ECU ASIL capability: {capability}")
    configured = deepcopy(env)
    for properties in configured.nodes.values():
        properties["asil"] = capability
    return configured


def _validated_reused_rows(source_seed, relaxed_maximum, r_req, reference_rt):
    if source_seed is None:
        return None
    if source_seed.get("status") != "OK":
        raise ValueError("ASIL-D source seed is not complete")
    if not _close(
        source_seed["relaxed_maximum_reliability"],
        relaxed_maximum,
        tolerance=1e-12,
    ):
        raise ValueError("ASIL-D source uses a different generated instance")
    source_reference = source_seed.get("reference") or {}
    if not _close(
        source_reference.get("reference_response_time"),
        reference_rt,
        tolerance=1e-12,
    ):
        raise ValueError("ASIL-D source uses a different RT reference")

    rows = [
        deepcopy(row)
        for row in source_seed.get("runs", ())
        if abs(float(row.get("gamma", -1.0)) - 1.0) < 1e-12
    ]
    if {row.get("method") for row in rows} != set(METHODS):
        raise ValueError("ASIL-D source does not contain all formal methods")
    for row in rows:
        if not _close(row["R_req"], r_req, tolerance=1e-12):
            raise ValueError("ASIL-D source uses a different reliability requirement")
        if not _close(row["RT_req"], reference_rt, tolerance=1e-12):
            raise ValueError("ASIL-D source uses a different real-time requirement")
    return rows


def _run_seed(payload):
    seed, ecu_count, rho, timeout_s, source_seed = payload
    base_env = _build_environment(seed, ecu_count)
    if set(base_env.req_asil.values()) != {"D"}:
        raise ValueError("formal ASIL-capability study requires all tasks to be ASIL D")

    asil_d_env = _set_all_ecu_capabilities(base_env, "D")
    relaxed_maximum_d, task_maxima_d = _relaxed_maximum_reliability(asil_d_env)
    r_req = rho * relaxed_maximum_d
    reference_rt, reference = derive_initial_cost_memory_reference_rt(
        asil_d_env,
        1.0,
    )
    if reference_rt is None:
        return {
            "seed": seed,
            "status": "REFERENCE_FAIL",
            "relaxed_maximum_reliability_D": relaxed_maximum_d,
            "task_maxima_D": task_maxima_d,
            "reference": reference,
            "runs": [],
        }

    reused_rows = _validated_reused_rows(
        source_seed,
        relaxed_maximum_d,
        r_req,
        reference_rt,
    )
    runs = []
    relaxed_by_capability = {}
    for capability in ASIL_CAPABILITIES:
        env = _set_all_ecu_capabilities(base_env, capability)
        relaxed_condition, _ = _relaxed_maximum_reliability(env)
        relaxed_by_capability[capability] = relaxed_condition
        shared = {
            "seed": seed,
            "rho": rho,
            "gamma": 1.0,
            "task_required_asil": "D",
            "ecu_asil_capability": capability,
            "R_max_relaxed_D": relaxed_maximum_d,
            "R_max_relaxed_condition": relaxed_condition,
            "R_max_relaxed": relaxed_condition,
            "R_req": r_req,
            "RT_reference_D": reference_rt,
            "RT_reference": reference_rt,
            "RT_req": reference_rt,
        }
        if capability == "D" and reused_rows is not None:
            for source_row in reused_rows:
                row = dict(source_row)
                row.update(shared)
                row["asil_d_reused"] = True
                runs.append(row)
            continue

        calls = (
            (
                FORMAL_METHOD,
                lambda: run_method(
                    deepcopy(env),
                    r_req,
                    rt_req=reference_rt,
                    gamma=1.0,
                ),
            ),
            (
                "DRG",
                lambda: run_drg(
                    deepcopy(env),
                    r_req,
                    reference_rt,
                ),
            ),
            (
                "RRS",
                lambda: run_rrs(
                    deepcopy(env),
                    r_req,
                    reference_rt,
                ),
            ),
        )
        for method, function in calls:
            result, wall_runtime, error = _run_timed(timeout_s, function)
            runs.append({
                **shared,
                "asil_d_reused": False,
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
        "relaxed_maximum_reliability_D": relaxed_maximum_d,
        "relaxed_maximum_by_capability": relaxed_by_capability,
        "task_maxima_D": task_maxima_d,
        "reference": reference,
        "runs": runs,
    }


def _summarize(seed_results):
    raw_rows = [
        row
        for seed_result in seed_results
        for row in seed_result.get("runs", ())
    ]
    summary_rows = []
    for capability in ASIL_CAPABILITIES:
        rows_at_capability = [
            row
            for row in raw_rows
            if row["ecu_asil_capability"] == capability
        ]
        for method in METHODS:
            rows = [
                row for row in rows_at_capability if row["method"] == method
            ]
            total = len(rows)
            original_rows = [
                row for row in rows if row["original_scope_success"]
            ]
            asil_rows = [
                row
                for row in original_rows
                if row["asil_ok"] is True
                and row["replica_independence_ok"] is True
            ]
            memory_rows = [
                row for row in original_rows if row["mem_ok"] is True
            ]
            full_rows = [
                row for row in rows if row["full_constraint_success"]
            ]
            original_successes = len(original_rows)
            asil_successes = len(asil_rows)
            memory_successes = len(memory_rows)
            full_successes = len(full_rows)

            original_cost_mean, original_cost_ci, original_cost_n = _mean_ci(
                row["cost"] for row in original_rows
            )
            full_cost_mean, full_cost_ci, full_cost_n = _mean_ci(
                row["cost"] for row in full_rows
            )
            runtime_mean, runtime_ci, runtime_n = _mean_ci(
                row["wall_runtime_s"] for row in rows
            )
            original_low, original_high = _wilson_interval(
                original_successes,
                total,
            )
            asil_low, asil_high = _wilson_interval(asil_successes, total)
            full_low, full_high = _wilson_interval(full_successes, total)
            summary_rows.append({
                "rho": raw_rows[0]["rho"] if raw_rows else None,
                "gamma": 1.0,
                "task_required_asil": "D",
                "ecu_asil_capability": capability,
                "method": method,
                "total_runs": total,
                "original_scope_successes": original_successes,
                "original_scope_success_pct": (
                    100.0 * original_successes / total if total else None
                ),
                "original_success_ci_low_pct": (
                    100.0 * original_low if original_low is not None else None
                ),
                "original_success_ci_high_pct": (
                    100.0 * original_high if original_high is not None else None
                ),
                "asil_compliant_successes": asil_successes,
                "asil_compliant_success_pct": (
                    100.0 * asil_successes / total if total else None
                ),
                "asil_success_ci_low_pct": (
                    100.0 * asil_low if asil_low is not None else None
                ),
                "asil_success_ci_high_pct": (
                    100.0 * asil_high if asil_high is not None else None
                ),
                "asil_compliance_pct_of_original": (
                    100.0 * asil_successes / original_successes
                    if original_successes else None
                ),
                "memory_compliant_successes": memory_successes,
                "memory_compliance_pct_of_original": (
                    100.0 * memory_successes / original_successes
                    if original_successes else None
                ),
                "full_constraint_successes": full_successes,
                "full_constraint_success_pct": (
                    100.0 * full_successes / total if total else None
                ),
                "full_success_ci_low_pct": (
                    100.0 * full_low if full_low is not None else None
                ),
                "full_success_ci_high_pct": (
                    100.0 * full_high if full_high is not None else None
                ),
                "original_cost_mean_keuro": original_cost_mean,
                "original_cost_ci95_keuro": original_cost_ci,
                "original_cost_n": original_cost_n,
                "full_cost_mean_keuro": full_cost_mean,
                "full_cost_ci95_keuro": full_cost_ci,
                "full_cost_n": full_cost_n,
                "runtime_mean_s": runtime_mean,
                "runtime_ci95_s": runtime_ci,
                "runtime_n": runtime_n,
                "timeouts": sum(row["status"] == "TIMEOUT" for row in rows),
                "errors": sum(row["status"] == "ERROR" for row in rows),
                "asil_d_reused_runs": sum(
                    bool(row.get("asil_d_reused")) for row in rows
                ),
            })
    return raw_rows, summary_rows


def _configuration(args, reuse_source):
    return {
        "experiment_revision": EXPERIMENT_REVISION,
        "baseline_implementation_revision": BASELINE_IMPLEMENTATION_REVISION,
        "hu_decomposition_bonus_eta": HU_DECOMPOSITION_BONUS_ETA,
        "tasks": 31,
        "ecus": args.ecus,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "rho": args.rho,
        "gamma": 1.0,
        "task_required_asil": "D",
        "ecu_asil_capabilities": list(ASIL_CAPABILITIES),
        "timeout_s_per_method": args.timeout,
        "workers": args.workers,
        "methods": list(METHODS),
        "R_req_definition": (
            "rho times the relaxed maximum reliability on the all-ASIL-D "
            "ECU platform; fixed across ECU capability levels"
        ),
        "RT_req_definition": (
            "response time of the proposed cost-and-memory-priority initial "
            "allocation on the all-ASIL-D ECU platform; gamma=1 and fixed "
            "across ECU capability levels"
        ),
        "controlled_variable": (
            "only the maximum ASIL capability of every ECU changes; topology, "
            "WCET, WCRT, failure rate, cost, task memory, and ECU memory are "
            "paired by seed"
        ),
        "development_cost_aggregation": (
            "mean over each method's original-scope successful runs at each "
            "ECU capability; failures excluded; no fixed common-seed cohort"
        ),
        "asil_d_reuse_source": str(reuse_source) if reuse_source else None,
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


def _uniform_csv_rows(rows):
    """Align mixed-version result rows without discarding diagnostic fields."""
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


def _write_checkpoint(
    path,
    configuration,
    completed,
    elapsed_s,
    write_csv=False,
):
    seed_results = [completed[seed] for seed in sorted(completed)]
    raw_rows, summary_rows = _summarize(seed_results)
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
        _write_csv(
            path.with_name(path.stem + "_raw.csv"),
            _uniform_csv_rows(raw_rows),
        )
        _write_csv(path.with_name(path.stem + "_summary.csv"), summary_rows)


def _default_asil_d_source():
    return (
        PROJECT_ROOT
        / "data"
        / "results"
        / (
            "realtime_requirement_sensitivity_31tasks_50seeds_"
            "rho096_paper_initial_w4.json"
        )
    )


def _load_asil_d_source(path, args):
    if path is None:
        return {}
    if not path.is_file():
        raise SystemExit(f"ASIL-D reuse source does not exist: {path}")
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
            "ASIL-D reuse source is incompatible with this experiment"
        )
    return {
        int(item["seed"]): item
        for item in payload.get("seed_results", ())
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the paired ECU-ASIL-capability sensitivity study."
    )
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ecus", type=int, default=16)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--asil-d-source",
        type=Path,
        default=_default_asil_d_source(),
        help="Completed gamma study from which the all-D rows are reused.",
    )
    parser.add_argument(
        "--no-reuse-asil-d",
        action="store_true",
        help="Run the all-D platform again instead of reusing prior results.",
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
            "asil_capability_sensitivity_31tasks_"
            f"{args.seeds}seeds_rho{rho_tag:03d}_gamma100.json"
        )
    )


def _print_summary(summary_rows):
    print("\n=== ECU-ASIL-capability summary ===")
    print(
        f"{'ASIL':>4} {'method':<6} {'orig.':>7} {'ASIL-ok':>8} "
        f"{'full':>7} {'cost':>10} {'time(s)':>10}"
    )
    print("-" * 71)
    for row in summary_rows:
        cost = row["original_cost_mean_keuro"]
        runtime = row["runtime_mean_s"]
        print(
            f"{row['ecu_asil_capability']:>4} {row['method']:<6} "
            f"{row['original_scope_success_pct']:>6.1f}% "
            f"{row['asil_compliant_success_pct']:>7.1f}% "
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

    reuse_path = None if args.no_reuse_asil_d else args.asil_d_source
    source_by_seed = _load_asil_d_source(reuse_path, args)
    configuration = _configuration(args, reuse_path)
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
            args.timeout,
            source_by_seed.get(seed),
        )
        for seed in configuration["seeds"]
        if seed not in completed
    ]
    started = time.perf_counter()
    print(
        f"ECU ASIL capability: seeds={args.seeds}, rho={args.rho:.2f}, "
        f"gamma=1.0, levels={','.join(ASIL_CAPABILITIES)}, "
        f"methods={','.join(METHODS)}, workers={args.workers}, "
        f"reuse-D={'yes' if source_by_seed else 'no'}",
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
        [completed[seed] for seed in sorted(completed)]
    )
    _print_summary(summary_rows)
    print(f"\nJSON: {output}")
    print(f"Raw CSV: {output.with_name(output.stem + '_raw.csv')}")
    print(f"Summary CSV: {output.with_name(output.stem + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
