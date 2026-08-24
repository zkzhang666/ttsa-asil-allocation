#!/usr/bin/env python3
"""Batch only the GA baseline across independent formal-model seeds."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import statistics
import sys
import time
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.ga_baseline import (  # noqa: E402
    GA_IMPLEMENTATION_REVISION,
    compute_relaxed_maximum_reliability,
    run_ga_optimization,
)
from experiments.runner import build_formal_environment  # noqa: E402
from experiments.two_stage_scheme_method import (  # noqa: E402
    derive_initial_cost_memory_reference_rt,
)


ASIL_CAPABILITIES = ("A", "B", "C", "D")


def _configure_platform(base_env, memory_scale, asil_capability):
    if memory_scale <= 0.0:
        raise ValueError("ECU memory scale must be positive")
    if asil_capability not in ASIL_CAPABILITIES:
        raise ValueError(f"unsupported ECU ASIL capability: {asil_capability}")
    env = deepcopy(base_env)
    for properties in env.nodes.values():
        properties["mem"] *= memory_scale
        properties["asil"] = asil_capability
    return env


def _run_seed(payload):
    seed, settings = payload
    base_env = build_formal_environment(
        seed=seed,
        num_high_ecus=settings["high_ecus"],
        num_low_ecus=settings["low_ecus"],
    )
    env = _configure_platform(
        base_env,
        settings.get("ecu_memory_scale", 1.0),
        settings.get("ecu_asil_capability", "D"),
    )
    condition_maximum, task_maxima = compute_relaxed_maximum_reliability(env)
    base_maximum = condition_maximum
    fixed_reference = None
    effective_rt_req = settings["rt_req"]
    if settings.get("fixed_base_requirements"):
        base_maximum, _ = compute_relaxed_maximum_reliability(base_env)
        if effective_rt_req is None:
            effective_rt_req, fixed_reference = (
                derive_initial_cost_memory_reference_rt(
                    base_env,
                    settings["gamma"],
                )
            )
            if effective_rt_req is None:
                raise RuntimeError(
                    "failed to construct the all-D eta=1 reference schedule: "
                    f"{fixed_reference.get('status', 'UNKNOWN')}"
                )
    requirement_maximum = (
        base_maximum
        if settings.get("fixed_base_requirements")
        else condition_maximum
    )
    r_req = (
        settings["rho"] * requirement_maximum
        if settings["rho"] is not None
        else settings["r_req"]
    )
    result = run_ga_optimization(
        env,
        r_req=r_req,
        rt_req=effective_rt_req,
        gamma=settings["gamma"],
        pop_size=settings["population"],
        max_generations=settings["generations"],
        seed=seed,
        crossover_rate=settings["crossover_rate"],
        mutation_rate=settings["mutation_rate"],
        elite_count=settings["elite_count"],
        tournament_size=settings["tournament_size"],
        stability_generations=settings["stability_generations"],
    )
    if fixed_reference is not None:
        result["reference_schedule"] = fixed_reference
        result["settings"].update({
            "reference_response_time": fixed_reference[
                "reference_response_time"
            ],
            "response_time_source": (
                "gamma_times_all_D_eta1_cost_memory_reference"
            ),
        })
    result["settings"].update({
        "high_ecus": settings["high_ecus"],
        "low_ecus": settings["low_ecus"],
        "rho": settings["rho"],
        "ecu_memory_scale": settings.get("ecu_memory_scale", 1.0),
        "ecu_asil_capability": settings.get("ecu_asil_capability", "D"),
        "fixed_base_requirements": bool(
            settings.get("fixed_base_requirements")
        ),
        "relaxed_maximum_reliability": requirement_maximum,
        "condition_relaxed_maximum_reliability": condition_maximum,
        "base_relaxed_maximum_reliability": base_maximum,
        "reliability_requirement": r_req,
        "reliability_requirement_source": (
            "rho_times_relaxed_maximum"
            if settings["rho"] is not None else "explicit"
        ),
    })
    result["task_reliability_maxima"] = task_maxima
    return result


def _csv_row(result):
    best = result["best"]
    violations = best["violations"]
    return {
        "seed": result["settings"]["seed"],
        "ecus": result["settings"]["ecus"],
        "rho": result["settings"]["rho"],
        "ecu_memory_scale": result["settings"]["ecu_memory_scale"],
        "ecu_asil_capability": result["settings"]["ecu_asil_capability"],
        "R_max_relaxed": result["settings"]["relaxed_maximum_reliability"],
        "R_max_relaxed_condition": result["settings"][
            "condition_relaxed_maximum_reliability"
        ],
        "R_req": result["settings"]["reliability_requirement"],
        "RT_reference_us": result["settings"]["reference_response_time"],
        "RT_req_us": result["settings"]["response_time_requirement"],
        "status": result["status"],
        "feasible": best["feasible"],
        "development_cost_keuro": best["development_cost"],
        "response_time_us": best["response_time"],
        "reliability": best["reliability"],
        "max_memory_utilization": best["max_memory_utilization"],
        "total_violation": violations["total"],
        "fitness_evaluations": result["budget"]["fitness_evaluations"],
        "iterations_executed": result["budget"]["iterations_executed"],
        "stop_reason": result["termination"]["stop_reason"],
        "runtime_s": result["timing"]["total_seconds"],
    }


def _write_csv(path, results):
    rows = [_csv_row(result) for result in results]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _summarize(results):
    feasible = [
        result
        for result in results
        if result["best"]["feasible"]
    ]
    return {
        "total_runs": len(results),
        "feasible_runs": len(feasible),
        "success_rate_pct": (
            100.0 * len(feasible) / len(results) if results else None
        ),
        "mean_feasible_cost_keuro": (
            statistics.fmean(
                result["best"]["development_cost"]
                for result in feasible
            )
            if feasible else None
        ),
        "mean_feasible_response_time_us": (
            statistics.fmean(
                result["best"]["response_time"]
                for result in feasible
            )
            if feasible else None
        ),
        "mean_runtime_s": (
            statistics.fmean(
                result["timing"]["total_seconds"]
                for result in results
            )
            if results else None
        ),
        "mean_iterations_executed": (
            statistics.fmean(
                result["budget"]["iterations_executed"]
                for result in results
            )
            if results else None
        ),
    }


def _write_checkpoint(
    path,
    configuration,
    completed,
    started,
    write_csv=False,
):
    results = [completed[seed] for seed in sorted(completed)]
    requested = configuration["seeds"]
    payload = {
        "status": (
            "COMPLETE"
            if len(results) == len(requested)
            else "PARTIAL"
        ),
        "configuration": configuration,
        "completed_seeds": len(results),
        "elapsed_s": time.perf_counter() - started,
        "summary": _summarize(results),
        "results": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    if write_csv:
        _write_csv(
            path.with_name(path.stem + "_runs.csv"),
            results,
        )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run only the GA baseline over multiple random seeds.",
    )
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--population", type=int, default=200)
    parser.add_argument(
        "--generations",
        "--max-iterations",
        dest="generations",
        type=int,
        default=10000,
    )
    parser.add_argument("--stability-generations", type=int)
    reliability = parser.add_mutually_exclusive_group()
    reliability.add_argument(
        "--rho",
        type=float,
        help=(
            "Set each seed's R_req=rho*R_max (default: 0.96 unless "
            "--r-req is used)."
        ),
    )
    reliability.add_argument(
        "--r-req",
        type=float,
        help="Use one absolute reliability requirement for every seed.",
    )
    parser.add_argument("--rt-req", type=float)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument(
        "--ecus",
        type=int,
        help="Total ECU count (default: 16).",
    )
    parser.add_argument("--high-ecus", type=int)
    parser.add_argument("--low-ecus", type=int)
    parser.add_argument(
        "--ecu-memory-scale",
        type=float,
        default=1.0,
        help="Multiply every baseline ECU memory capacity by this value.",
    )
    parser.add_argument(
        "--ecu-asil-capability",
        choices=ASIL_CAPABILITIES,
        default="D",
        help="Set the maximum ASIL capability of every ECU.",
    )
    parser.add_argument(
        "--fixed-base-requirements",
        action="store_true",
        help=(
            "Derive R_req and RT_req from the unmodified all-D, eta=1 "
            "platform and keep them fixed after changing the platform."
        ),
    )
    parser.add_argument("--crossover-rate", type=float, default=0.85)
    parser.add_argument("--mutation-rate", type=float, default=0.10)
    parser.add_argument("--elite-count", type=int, default=1)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON checkpoint path; a configuration-specific default is used.",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore a compatible partial result and rerun all seeds.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help=(
            "Write an intermediate JSON checkpoint after this many newly "
            "completed seeds; the CSV file is written only at completion."
        ),
    )
    return parser.parse_args()


def _resolve_ecu_counts(args):
    split_requested = args.high_ecus is not None or args.low_ecus is not None
    if args.ecus is not None and split_requested:
        raise SystemExit(
            "use either --ecus or --high-ecus/--low-ecus, not both"
        )
    if split_requested:
        high_ecus = 4 if args.high_ecus is None else args.high_ecus
        low_ecus = 12 if args.low_ecus is None else args.low_ecus
        ecu_count = high_ecus + low_ecus
    else:
        ecu_count = 16 if args.ecus is None else args.ecus
        high_ecus = min(4, ecu_count)
        low_ecus = ecu_count - high_ecus
    if ecu_count < 4 or high_ecus <= 0 or low_ecus < 0:
        raise SystemExit("the platform must contain at least four ECUs")
    return ecu_count, high_ecus, low_ecus


def _default_output(args, rho, ecu_count):
    reliability = (
        f"rho{int(round(100 * rho)):03d}"
        if rho is not None
        else f"rreq{int(round(100 * args.r_req)):03d}"
    )
    gamma = int(round(100 * args.gamma))
    stability = (
        f"s{args.stability_generations}"
        if args.stability_generations is not None
        else "snone"
    )
    platform = ""
    if (
        args.fixed_base_requirements
        or abs(args.ecu_memory_scale - 1.0) > 1e-12
        or args.ecu_asil_capability != "D"
    ):
        eta = int(round(100 * args.ecu_memory_scale))
        platform = f"_eta{eta:03d}_asil{args.ecu_asil_capability}"
    return (
        PROJECT_ROOT
        / "data"
        / "results"
        / (
            f"ga_xiemdc_31tasks_{args.seeds}seeds_{reliability}_"
            f"gamma{gamma:03d}_"
            f"ecus{ecu_count}_p{args.population}_i{args.generations}_"
            f"{stability}{platform}.json"
        )
    )


def main():
    args = _parse_args()
    if args.seeds <= 0:
        raise SystemExit("--seeds must be positive")
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.checkpoint_every <= 0:
        raise SystemExit("--checkpoint-every must be positive")
    if args.population < 2:
        raise SystemExit("--population must be at least 2")
    if args.generations < 0:
        raise SystemExit("--generations must be non-negative")
    if (
        args.stability_generations is not None
        and args.stability_generations <= 0
    ):
        raise SystemExit("--stability-generations must be positive")
    if args.gamma <= 0.0:
        raise SystemExit("--gamma must be positive")
    if args.ecu_memory_scale <= 0.0:
        raise SystemExit("--ecu-memory-scale must be positive")

    ecu_count, high_ecus, low_ecus = _resolve_ecu_counts(args)
    rho = 0.96 if args.rho is None and args.r_req is None else args.rho
    if rho is not None and not 0.0 < rho <= 1.0:
        raise SystemExit("--rho must be in (0, 1]")
    if args.r_req is not None and not 0.0 < args.r_req <= 1.0:
        raise SystemExit("--r-req must be in (0, 1]")
    output = args.output or _default_output(args, rho, ecu_count)

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    settings = {
        "population": args.population,
        "generations": args.generations,
        "rho": rho,
        "r_req": args.r_req,
        "rt_req": args.rt_req,
        "gamma": args.gamma,
        "high_ecus": high_ecus,
        "low_ecus": low_ecus,
        "crossover_rate": args.crossover_rate,
        "mutation_rate": args.mutation_rate,
        "elite_count": args.elite_count,
        "tournament_size": args.tournament_size,
        "stability_generations": args.stability_generations,
        "ecu_memory_scale": args.ecu_memory_scale,
        "ecu_asil_capability": args.ecu_asil_capability,
        "fixed_base_requirements": args.fixed_base_requirements,
    }
    configuration = {
        "method": "Hu-style block GA",
        "implementation_revision": GA_IMPLEMENTATION_REVISION,
        "tasks": 31,
        "ecus": ecu_count,
        "workers": args.workers,
        "seeds": seeds,
        "R_req_definition": (
            "rho * relaxed maximum reliability"
            if rho is not None else "absolute requirement"
        ),
        "RT_req_definition": (
            "explicit"
            if args.rt_req is not None
            else (
                "gamma * proposed cost-and-memory-priority initial "
                "allocation response time before reliability repair"
            )
        ),
        **{
            key: settings[key]
            for key in (
                "population",
                "generations",
                "rho",
                "r_req",
                "rt_req",
                "gamma",
                "high_ecus",
                "low_ecus",
                "crossover_rate",
                "mutation_rate",
                "elite_count",
                "tournament_size",
                "stability_generations",
            )
        },
    }
    if (
        args.fixed_base_requirements
        or abs(args.ecu_memory_scale - 1.0) > 1e-12
        or args.ecu_asil_capability != "D"
    ):
        configuration.update({
            "ecu_memory_scale": args.ecu_memory_scale,
            "ecu_asil_capability": args.ecu_asil_capability,
            "fixed_base_requirements": args.fixed_base_requirements,
            "platform_requirement_reference": (
                "unmodified all-D eta=1 platform"
                if args.fixed_base_requirements
                else "modified platform"
            ),
        })

    completed = {}
    if output.is_file():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("configuration") != configuration:
            raise SystemExit(
                "refusing to overwrite an existing result with a different "
                f"configuration: {output}. Choose another --output."
            )
        if not args.restart:
            completed = {
                int(result["settings"]["seed"]): result
                for result in previous.get("results", ())
            }
            if completed:
                print(
                    f"Resume: {len(completed)} seeds loaded from {output}",
                    flush=True,
                )

    pending = [
        (seed, settings)
        for seed in seeds
        if seed not in completed
    ]
    started = time.perf_counter()
    print(
        f"GA batch: {len(seeds)} seeds, population={args.population}, "
        f"max_iterations={args.generations}, "
        f"stability_generations={args.stability_generations}, "
        f"ecus={ecu_count}, "
        f"rho={rho if rho is not None else 'absolute'}, workers={args.workers}, "
        f"eta={args.ecu_memory_scale}, "
        f"ECU-ASIL={args.ecu_asil_capability}, "
        f"fixed-base-req={'yes' if args.fixed_base_requirements else 'no'}",
        flush=True,
    )

    if pending:
        processed = 0
        with multiprocessing.Pool(processes=args.workers) as pool:
            for result in pool.imap_unordered(_run_seed, pending):
                seed = int(result["settings"]["seed"])
                completed[seed] = result
                processed += 1
                if processed % args.checkpoint_every == 0:
                    _write_checkpoint(
                        output,
                        configuration,
                        completed,
                        started,
                    )
                best = result["best"]
                print(
                    f"[{len(completed):02d}/{len(seeds)}] seed={seed:02d}, "
                    f"status={result['status']}, "
                    f"cost={best['development_cost']:.3f} kEUR, "
                    f"iterations={result['budget']['iterations_executed']}, "
                    f"stop={result['termination']['stop_reason']}, "
                    f"time={result['timing']['total_seconds']:.3f}s",
                    flush=True,
                )

    _write_checkpoint(
        output,
        configuration,
        completed,
        started,
        write_csv=True,
    )
    summary = _summarize(
        [completed[seed] for seed in sorted(completed)]
    )
    print(
        f"Summary: feasible={summary['feasible_runs']}/"
        f"{summary['total_runs']} "
        f"({summary['success_rate_pct']:.1f}%), "
        f"mean feasible cost="
        f"{summary['mean_feasible_cost_keuro']:.3f} kEUR"
        if summary["mean_feasible_cost_keuro"] is not None
        else (
            f"Summary: feasible=0/{summary['total_runs']} (0.0%), "
            "mean feasible cost=N/A"
        ),
        flush=True,
    )
    if summary["mean_runtime_s"] is not None:
        print(
            f"Mean runtime: {summary['mean_runtime_s']:.3f}s per seed; "
            f"mean iterations: "
            f"{summary['mean_iterations_executed']:.1f}",
            flush=True,
        )
    print(f"JSON: {output}")
    print(
        "CSV: "
        f"{output.with_name(output.stem + '_runs.csv')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
