#!/usr/bin/env python3
"""Compare TTSA cost-only, pressure-only, and sequential construction."""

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

from experiments.reliability_requirement_sensitivity import (  # noqa: E402
    _atomic_write_json,
    _build_environment,
    _relaxed_maximum_reliability,
    _run_timed,
    _write_csv,
)
from experiments.storage_capacity_sensitivity import (  # noqa: E402
    _eta_values,
    _initial_memory_ratio,
    _scale_ecu_capacity,
)
from experiments.two_stage_scheme_method import (  # noqa: E402
    derive_initial_cost_memory_reference_rt,
    run_method,
)


STRATEGIES = ("cost_only", "pressure_only", "sequential")
EXPERIMENT_REVISION = "construction_mode_ablation_v1"


def _mean(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return statistics.fmean(values) if values else None


def _run_strategy(strategy, env, r_req, rt_req, timeout_s):
    if strategy == "cost_only":
        order = "rank_u"
        enable_fallback = False
    elif strategy == "pressure_only":
        order = "pressure_safe"
        enable_fallback = False
    elif strategy == "sequential":
        order = "rank_u"
        enable_fallback = True
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    result, wall_runtime, error = _run_timed(
        timeout_s,
        lambda: run_method(
            deepcopy(env),
            r_req,
            rt_req=rt_req,
            gamma=1.0,
            phase1_order=order,
            enable_fallback=enable_fallback,
        ),
    )
    if result is None:
        return {
            "strategy": strategy,
            "status": "ERROR" if error else "UNKNOWN",
            "error": error,
            "wall_runtime_s": wall_runtime,
            "full_constraint_success": False,
        }

    final = result.get("final") or {}
    initial = result.get("initial_cost_schedule") or {}
    construction = result.get("construction") or {}
    reliability = result.get("reliability_repair") or {}
    single = result.get("phase1_single_scheme_repair") or {}
    pair = result.get("phase1_pair_repair") or {}
    success = bool(
        result.get("status") == "OK"
        and final.get("feasible") is True
        and final.get("mem_ok") is True
        and final.get("asil_ok") is True
    )
    return {
        "strategy": strategy,
        "status": result.get("status", "UNKNOWN"),
        "failure_stage": result.get("failure_stage"),
        "error": error,
        "full_constraint_success": success,
        "final_cost": final.get("cost"),
        "final_response_time": final.get("wcrt"),
        "final_reliability": final.get("reliability"),
        "max_memory_utilization": final.get("max_memory_utilization"),
        "initial_cost": initial.get("cost"),
        "initial_response_time": initial.get("wcrt"),
        "initial_reliability": initial.get("reliability"),
        "internal_runtime_s": result.get("runtime_s"),
        "wall_runtime_s": wall_runtime,
        "fallback_used": bool(result.get("fallback_used")),
        "selected_order": result.get("phase1_order"),
        "schemes_attempted_selected": construction.get("schemes_attempted"),
        "lower_bound_rejections_selected": construction.get(
            "lower_bound_rejections"
        ),
        "reliability_moves_selected": reliability.get("moves", 0),
        "reliability_candidates_selected": reliability.get("candidates", 0),
        "single_cost_moves_selected": single.get("moves", 0),
        "pair_cost_moves_selected": pair.get("accepted_moves", 0),
    }


def _attempt_total(rows_by_strategy, field):
    cost = rows_by_strategy["cost_only"].get(field)
    pressure = rows_by_strategy["pressure_only"].get(field)
    sequential = rows_by_strategy["sequential"]
    if cost is None:
        return None
    if not sequential.get("fallback_used"):
        return cost
    if pressure is None:
        return None
    return cost + pressure


def _run_seed(payload):
    seed, ecu_count, rho, etas, timeout_s = payload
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

    runs = []
    for eta_index, eta in enumerate(etas):
        env = _scale_ecu_capacity(baseline_env, eta)
        # Rotate execution order across cells to balance interpreter warm-up.
        offset = (seed + eta_index) % len(STRATEGIES)
        execution_order = STRATEGIES[offset:] + STRATEGIES[:offset]
        rows_by_strategy = {
            strategy: _run_strategy(
                strategy,
                env,
                r_req,
                reference_rt,
                timeout_s,
            )
            for strategy in execution_order
        }

        sequential = rows_by_strategy["sequential"]
        for selected_field, total_field in (
            ("schemes_attempted_selected", "schemes_attempted_total"),
            ("reliability_moves_selected", "reliability_moves_total"),
            (
                "reliability_candidates_selected",
                "reliability_candidates_total",
            ),
            ("single_cost_moves_selected", "single_cost_moves_total"),
            ("pair_cost_moves_selected", "pair_cost_moves_total"),
        ):
            sequential[total_field] = _attempt_total(
                rows_by_strategy,
                selected_field,
            )

        for strategy in STRATEGIES:
            row = rows_by_strategy[strategy]
            row.setdefault(
                "schemes_attempted_total",
                row.get("schemes_attempted_selected"),
            )
            row.setdefault(
                "reliability_moves_total",
                row.get("reliability_moves_selected"),
            )
            row.setdefault(
                "reliability_candidates_total",
                row.get("reliability_candidates_selected"),
            )
            row.setdefault(
                "single_cost_moves_total",
                row.get("single_cost_moves_selected"),
            )
            row.setdefault(
                "pair_cost_moves_total",
                row.get("pair_cost_moves_selected"),
            )
            row.update({
                "seed": seed,
                "rho": rho,
                "gamma": 1.0,
                "eta": eta,
                "R_max_relaxed": relaxed_maximum,
                "R_req": r_req,
                "RT_reference": reference_rt,
                "RT_req": reference_rt,
                "rho_mem_actual": _initial_memory_ratio(env),
                "execution_position": execution_order.index(strategy),
            })
            runs.append(row)

    return {
        "seed": seed,
        "status": "OK",
        "relaxed_maximum_reliability": relaxed_maximum,
        "task_maxima": task_maxima,
        "reference": reference,
        "runs": runs,
    }


def _summarize(seed_results, etas):
    raw_rows = [
        row
        for result in seed_results
        for row in result.get("runs", ())
    ]
    summary = []
    comparisons = []
    for eta in etas:
        eta_rows = [
            row for row in raw_rows
            if abs(float(row["eta"]) - eta) < 1e-12
        ]
        by_seed = {}
        for row in eta_rows:
            by_seed.setdefault(row["seed"], {})[row["strategy"]] = row
        common_successes = {
            seed
            for seed, rows in by_seed.items()
            if all(
                rows.get(strategy, {}).get("full_constraint_success")
                for strategy in STRATEGIES
            )
        }
        for strategy in STRATEGIES:
            rows = [row for row in eta_rows if row["strategy"] == strategy]
            successes = [
                row for row in rows if row["full_constraint_success"]
            ]
            common = [row for row in rows if row["seed"] in common_successes]
            summary.append({
                "eta": eta,
                "strategy": strategy,
                "total_runs": len(rows),
                "successes": len(successes),
                "success_rate_pct": (
                    100.0 * len(successes) / len(rows) if rows else None
                ),
                "mean_cost_success": _mean(successes, "final_cost"),
                "mean_cost_common_success": _mean(common, "final_cost"),
                "common_successes": len(common_successes),
                "mean_initial_reliability": _mean(
                    rows,
                    "initial_reliability",
                ),
                "mean_reliability_moves_all": _mean(
                    rows,
                    "reliability_moves_total",
                ),
                "mean_reliability_candidates_all": _mean(
                    rows,
                    "reliability_candidates_total",
                ),
                "mean_schemes_attempted_all": _mean(
                    rows,
                    "schemes_attempted_total",
                ),
                "mean_runtime_all_s": _mean(rows, "wall_runtime_s"),
                "mean_runtime_success_s": _mean(
                    successes,
                    "wall_runtime_s",
                ),
            })

        cost_rows = {
            row["seed"]: row
            for row in eta_rows
            if row["strategy"] == "cost_only"
        }
        pressure_rows = {
            row["seed"]: row
            for row in eta_rows
            if row["strategy"] == "pressure_only"
        }
        sequential_rows = {
            row["seed"]: row
            for row in eta_rows
            if row["strategy"] == "sequential"
        }
        fallback_invocations = sum(
            row.get("fallback_used", False)
            for row in sequential_rows.values()
        )
        fallback_recoveries = sum(
            sequential_rows[seed].get("full_constraint_success", False)
            and not cost_rows[seed].get("full_constraint_success", False)
            and pressure_rows[seed].get("full_constraint_success", False)
            for seed in sequential_rows
        )
        comparisons.append({
            "eta": eta,
            "common_successes": len(common_successes),
            "cost_only_success_pressure_fail": sum(
                cost_rows[seed].get("full_constraint_success", False)
                and not pressure_rows[seed].get(
                    "full_constraint_success",
                    False,
                )
                for seed in cost_rows
            ),
            "pressure_success_cost_only_fail": sum(
                pressure_rows[seed].get("full_constraint_success", False)
                and not cost_rows[seed].get("full_constraint_success", False)
                for seed in pressure_rows
            ),
            "fallback_invocations": fallback_invocations,
            "fallback_recoveries": fallback_recoveries,
            "mean_pressure_minus_cost_common": (
                statistics.fmean(
                    pressure_rows[seed]["final_cost"]
                    - cost_rows[seed]["final_cost"]
                    for seed in common_successes
                )
                if common_successes else None
            ),
            "mean_pressure_runtime_minus_cost_s": statistics.fmean(
                pressure_rows[seed]["wall_runtime_s"]
                - cost_rows[seed]["wall_runtime_s"]
                for seed in cost_rows
            ) if cost_rows else None,
        })
    return raw_rows, summary, comparisons


def _configuration(args, etas):
    return {
        "experiment_revision": EXPERIMENT_REVISION,
        "tasks": 31,
        "ecus": args.ecus,
        "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "rho": args.rho,
        "gamma": 1.0,
        "etas": list(etas),
        "timeout_s_per_strategy": args.timeout,
        "workers": args.workers,
        "strategies": list(STRATEGIES),
        "R_req_definition": "rho * relaxed maximum reliability",
        "RT_req_definition": (
            "per-seed response time of the current paper initial allocation "
            "at eta=1; fixed across eta and strategies"
        ),
        "eta_definition": "every baseline ECU capacity multiplied by eta",
        "cost_aggregation": (
            "both each strategy's successful runs and the common-success "
            "paired cohort are reported"
        ),
    }


def _write_output(path, configuration, completed, elapsed_s, complete=False):
    seed_results = [completed[seed] for seed in sorted(completed)]
    raw_rows, summary, comparisons = _summarize(
        seed_results,
        tuple(configuration["etas"]),
    )
    payload = {
        "status": "COMPLETE" if complete else "PARTIAL",
        "configuration": configuration,
        "completed_seeds": len(seed_results),
        "elapsed_s": elapsed_s,
        "seed_results": seed_results,
        "summary": summary,
        "comparisons": comparisons,
    }
    _atomic_write_json(path, payload)
    if complete:
        _write_csv(path.with_name(path.stem + "_raw.csv"), raw_rows)
        _write_csv(path.with_name(path.stem + "_summary.csv"), summary)
        _write_csv(
            path.with_name(path.stem + "_comparisons.csv"),
            comparisons,
        )


def _print_summary(summary, comparisons):
    print("\n=== Construction-mode ablation ===")
    print(
        f"{'eta':>4} {'strategy':<14} {'OK':>7} {'cost':>10} "
        f"{'common':>10} {'R moves':>9} {'time(s)':>9}"
    )
    print("-" * 70)
    for row in summary:
        print(
            f"{row['eta']:>4.1f} {row['strategy']:<14} "
            f"{row['successes']:>2}/{row['total_runs']:<2} "
            f"{row['mean_cost_success'] if row['mean_cost_success'] is not None else float('nan'):>10.2f} "
            f"{row['mean_cost_common_success'] if row['mean_cost_common_success'] is not None else float('nan'):>10.2f} "
            f"{row['mean_reliability_moves_all'] if row['mean_reliability_moves_all'] is not None else float('nan'):>9.2f} "
            f"{row['mean_runtime_all_s'] if row['mean_runtime_all_s'] is not None else float('nan'):>9.4f}"
        )
    print("\n=== Paired differences ===")
    print(
        f"{'eta':>4} {'common':>7} {'P-only':>8} {'C-only':>8} "
        f"{'fallback':>9} {'recover':>8} {'P-C cost':>10}"
    )
    print("-" * 68)
    for row in comparisons:
        delta = row["mean_pressure_minus_cost_common"]
        print(
            f"{row['eta']:>4.1f} {row['common_successes']:>7} "
            f"{row['pressure_success_cost_only_fail']:>8} "
            f"{row['cost_only_success_pressure_fail']:>8} "
            f"{row['fallback_invocations']:>9} "
            f"{row['fallback_recoveries']:>8} "
            f"{delta if delta is not None else float('nan'):>10.2f}"
        )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ecus", type=int, default=16)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--eta-start", type=float, default=0.4)
    parser.add_argument("--eta-stop", type=float, default=1.6)
    parser.add_argument("--eta-step", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _default_output(args):
    rho_tag = int(round(100 * args.rho))
    return (
        PROJECT_ROOT
        / "data"
        / "results"
        / (
            "construction_mode_ablation_31tasks_"
            f"{args.seeds}seeds_rho{rho_tag:03d}_gamma100.json"
        )
    )


def main():
    args = _parse_args()
    if args.seeds <= 0 or args.workers <= 0:
        raise SystemExit("--seeds and --workers must be positive")
    if args.checkpoint_every <= 0:
        raise SystemExit("--checkpoint-every must be positive")
    if not 0.0 < args.rho <= 1.0:
        raise SystemExit("--rho must be in (0, 1]")
    etas = _eta_values(args.eta_start, args.eta_stop, args.eta_step)
    configuration = _configuration(args, etas)
    output = args.output or _default_output(args)
    completed = {}
    previous_elapsed_s = 0.0
    if output.is_file() and not args.restart:
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("configuration") != configuration:
            raise SystemExit(
                "refusing to resume a result with a different configuration: "
                f"{output}"
            )
        completed = {
            int(result["seed"]): result
            for result in previous.get("seed_results", ())
            if result.get("status") == "OK"
        }
        previous_elapsed_s = float(previous.get("elapsed_s", 0.0))

    pending = [
        (seed, args.ecus, args.rho, etas, args.timeout)
        for seed in configuration["seeds"]
        if seed not in completed
    ]
    started = time.perf_counter()
    print(
        f"Construction modes: seeds={args.seeds}, rho={args.rho:.2f}, "
        f"eta={etas[0]:.1f}..{etas[-1]:.1f}, workers={args.workers}",
        flush=True,
    )

    processed = 0

    def accept(result):
        nonlocal processed
        seed = int(result["seed"])
        completed[seed] = result
        processed += 1
        elapsed = previous_elapsed_s + time.perf_counter() - started
        if processed % args.checkpoint_every == 0:
            _write_output(output, configuration, completed, elapsed)
        successes = sum(
            row.get("full_constraint_success", False)
            for row in result.get("runs", ())
        )
        print(
            f"[{len(completed):02d}/{args.seeds}] seed={seed:02d}, "
            f"successful cells={successes}/{len(result.get('runs', ()))}, "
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
    complete = len(completed) == len(configuration["seeds"])
    _write_output(output, configuration, completed, elapsed, complete=complete)
    _, summary, comparisons = _summarize(
        [completed[seed] for seed in sorted(completed)],
        etas,
    )
    _print_summary(summary, comparisons)
    print(f"\nJSON: {output}")
    if complete:
        print(f"Raw CSV: {output.with_name(output.stem + '_raw.csv')}")
        print(f"Summary CSV: {output.with_name(output.stem + '_summary.csv')}")
        print(
            "Comparisons CSV: "
            f"{output.with_name(output.stem + '_comparisons.csv')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
