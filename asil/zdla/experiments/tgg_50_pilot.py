#!/usr/bin/env python3
"""Run one formal-parameter pilot on an existing TGG dependency summary.

The historical filename is retained for compatibility, but the command accepts
any available TGG task count through ``--tasks`` or an explicit ``--summary``.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import random
import re
import signal
import sys
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.paper_methods import paper_scheduler_kwargs
from experiments.runner import (
    DATA_RESULTS,
    MasterScheduler,
    SystemEnvironment,
    sample_formal_value,
)


R_REQ = 0.90
WEIGHTS = {"w_time": 0.0, "w_high": 0.0, "w_node": 0.0, "w_cost": 1.0}
EDGE_PATTERN = re.compile(r"Task\s+(\d+)\s+-->\s+Task\s+(\d+)")


class TGGSummaryEnvironment(SystemEnvironment):
    def __init__(self, summary_path: Path, seed: int, ecu_count: int = 16):
        self.summary_path = summary_path
        self.synthetic_seed = seed
        random.seed(seed)
        np.random.seed(seed)
        high_ecus = min(4, ecu_count)
        super().__init__(
            num_high_ecus=high_ecus,
            num_low_ecus=ecu_count - high_ecus,
        )

    def _load_sdv_topology(self):
        text = self.summary_path.read_text(encoding="utf-8")
        task_match = re.search(r"Total Tasks\):\s*(\d+)", text)
        if task_match is None:
            raise ValueError(f"Missing task count in {self.summary_path}")

        task_count = int(task_match.group(1))
        self.tasks = [f"T{i}" for i in range(1, task_count + 1)]
        self.req_asil = {task: "D" for task in self.tasks}
        self.dag_preds = defaultdict(list)
        self.dag_succs = defaultdict(dict)
        self.task_mem = {task: {} for task in self.tasks}
        self.dev_cost = {task: {} for task in self.tasks}
        self.deploy_factor = {task: {} for task in self.tasks}
        self.base_wcet = {task: {} for task in self.tasks}
        self.task_asil_wcet_base = {task: {} for task in self.tasks}
        self.wcet_jitter = {task: {} for task in self.tasks}

        for source_idx, target_idx in EDGE_PATTERN.findall(text):
            source = f"T{source_idx}"
            target = f"T{target_idx}"
            self.dag_succs[source][target] = sample_formal_value(
                "message_wcrt_us"
            )
            self.dag_preds[target].append(source)


def graph_metrics(env):
    edge_count = sum(len(successors) for successors in env.dag_succs.values())
    possible_edges = len(env.tasks) * (len(env.tasks) - 1) // 2
    longest_to = {task: 1 for task in env.tasks}
    for task in env.tasks:
        for successor in env.dag_succs[task]:
            longest_to[successor] = max(
                longest_to[successor], longest_to[task] + 1
            )
    return {
        "tasks": len(env.tasks),
        "edges": edge_count,
        "density": edge_count / possible_edges,
        "sources": sum(not env.dag_preds[task] for task in env.tasks),
        "sinks": sum(not env.dag_succs[task] for task in env.tasks),
        "longest_path_tasks": max(longest_to.values()),
    }


def run_with_timeout(timeout_s, function):
    previous = signal.signal(
        signal.SIGALRM,
        lambda _signum, _frame: (_ for _ in ()).throw(
            TimeoutError(f"exceeded {timeout_s:.0f}s")
        ),
    )
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        return function()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _format_value(value, decimals=3):
    if value is None:
        return "-"
    return f"{value:.{decimals}f}"


def _constraint_checks(result, rt_req):
    return {
        "ASIL": result.get("asil_ok") is True,
        "memory": result.get("mem_ok") is True,
        "reliability": (
            result.get("rel_val") is not None
            and result["rel_val"] >= R_REQ - 1e-12
        ),
        "real-time": (
            result.get("wcrt") is not None
            and result["wcrt"] <= rt_req + 1e-12
        ),
    }


def print_result_summary(metrics, rt_req, rtia, dcpr, runtimes, saving, stats):
    print("\n=== TGG Pilot Results ===")
    print(
        f"Graph: {metrics['tasks']} tasks, {metrics['edges']} edges, "
        f"density {metrics['density']:.2%}, "
        f"longest path {metrics['longest_path_tasks']} tasks"
    )
    print(f"Requirements: R >= {R_REQ:.3f}, RT <= {rt_req:.3f} us")
    print()
    print(
        f"{'Method':<8} {'Status':<10} {'Cost (kEUR)':>12} "
        f"{'RT (us)':>12} {'Reliability':>12} {'Feasible':>10} "
        f"{'Time (s)':>10}"
    )
    print("-" * 82)
    for name, result, runtime in (
        ("RTIA", rtia, runtimes["rtia"]),
        ("DCPR", dcpr, runtimes["dcpr"]),
    ):
        checks = _constraint_checks(result, rt_req)
        feasible = result.get("status") == "OK" and all(checks.values())
        print(
            f"{name:<8} {str(result.get('status', '-')):<10} "
            f"{_format_value(result.get('cost')):>12} "
            f"{_format_value(result.get('wcrt')):>12} "
            f"{_format_value(result.get('rel_val'), 6):>12} "
            f"{('YES' if feasible else 'NO'):>10} "
            f"{runtime:>10.3f}"
        )

    if saving is not None:
        print(f"\nDevelopment-cost saving vs RTIA: {saving:.2f}%")
    dcpr_checks = _constraint_checks(dcpr, rt_req)
    print(
        "DCPR constraints: "
        + ", ".join(
            f"{name}={'PASS' if passed else 'FAIL'}"
            for name, passed in dcpr_checks.items()
        )
    )
    print(
        "DCPR search: "
        f"{stats.get('pairs_considered', 0)} pairs, "
        f"{stats.get('combinations_considered', 0)} combinations, "
        f"{stats.get('accepted_pair_moves', 0)} accepted moves"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run RTIA and blocker-guided DCPR on one TGG task graph."
    )
    parser.add_argument(
        "--tasks",
        type=int,
        default=50,
        help="Task count used to select TGG_data/dag_summary_<N>.txt.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Explicit TGG summary path; overrides --tasks.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ecus",
        type=int,
        default=16,
        help="Number of ECUs in the target platform (default: 16).",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional result JSON path.",
    )
    args = parser.parse_args()

    summary = args.summary
    if summary is None:
        summary = REPO_ROOT / "TGG_data" / f"dag_summary_{args.tasks}.txt"
    if not summary.is_file():
        parser.error(f"TGG summary does not exist: {summary}")
    if args.ecus < 4:
        parser.error("--ecus must be at least 4 for four-subtask options")

    env = TGGSummaryEnvironment(summary, args.seed, ecu_count=args.ecus)
    metrics = graph_metrics(env)

    output = args.output
    if output is None:
        platform_suffix = "" if args.ecus == 16 else f"_ecu{args.ecus}"
        output = (
            Path(DATA_RESULTS)
            / (
                f"tgg_{metrics['tasks']}{platform_suffix}_seed"
                f"{args.seed}_pilot.json"
            )
        )

    scheduler_kwargs = paper_scheduler_kwargs()
    print(
        f"TGG pilot: tasks={metrics['tasks']}, ECUs={args.ecus}, "
        f"seed={args.seed}, "
        f"timeout={args.timeout:.0f}s per stage",
        flush=True,
    )
    print(
        "Method: RTIA -> blocker-guided DCPR "
        f"(B={scheduler_kwargs['blocker_diagnostic_limit']}, "
        f"L={scheduler_kwargs['blocker_partner_limit']})",
        flush=True,
    )
    print("[1/3] Deriving the RT requirement with RTIA ...", flush=True)
    probe_scheduler = MasterScheduler(
        deepcopy(env), R_REQ, float("inf"), weights=WEIGHTS, **scheduler_kwargs
    )
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        probe_state = run_with_timeout(
            args.timeout, lambda: probe_scheduler._solve_phase1("DARA")
        )
    probe_s = time.perf_counter() - started
    probe = probe_scheduler._finalize_state(probe_state)
    if probe.get("status") != "OK":
        allocated = len(probe_state.get("alloc", {}))
        used_memory = sum(probe_state.get("mem_used", {}).values())
        total_memory = sum(node["mem"] for node in env.nodes.values())
        failure_report = {
            "summary": str(summary),
            "seed": args.seed,
            "R_req": R_REQ,
            "graph": metrics,
            "platform": {
                "ecus": args.ecus,
                "memory_capacity_mb": total_memory,
            },
            "status": "RTIA_PROBE_FAILED",
            "internal_status": probe.get("status"),
            "allocated_tasks": allocated,
            "total_tasks": len(env.tasks),
            "used_memory_mb": used_memory,
            "memory_utilization": (
                used_memory / total_memory if total_memory else None
            ),
            "probe_runtime_s": probe_s,
            "explanation": (
                "RTIA found no deployable allocation for the next task under "
                "its current partial schedule. This is a heuristic failure, "
                "not a proof that no feasible complete allocation exists."
            ),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(failure_report, indent=2),
            encoding="utf-8",
        )
        print(f"[1/3] RTIA probe failed after {probe_s:.3f}s")
        print("\n=== Pilot Stopped ===")
        print(f"Internal status: {probe.get('status')}")
        print(f"Allocated tasks: {allocated}/{len(env.tasks)}")
        print(
            f"Memory in the partial schedule: {used_memory:.3f}/"
            f"{total_memory:.3f} MB ({used_memory / total_memory:.2%})"
        )
        print(
            "Meaning: RTIA could not extend its current partial schedule; "
            "this does not prove global infeasibility."
        )
        print(
            "For a larger task graph, increase --ecus or run RAS separately "
            "to determine whether the fixed platform is feasible."
        )
        print(f"\nFailure JSON: {output}", flush=True)
        return 2
    print(
        f"[1/3] Done in {probe_s:.3f}s; RT requirement = "
        f"{math.ceil(probe['wcrt'])} us",
        flush=True,
    )

    rt_req = math.ceil(probe["wcrt"])
    scheduler = MasterScheduler(
        deepcopy(env), R_REQ, rt_req, weights=WEIGHTS, **scheduler_kwargs
    )
    print("[2/3] Constructing the RTIA schedule ...", flush=True)
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        rtia_state = run_with_timeout(
            args.timeout, lambda: scheduler._solve_phase1("DARA")
        )
    rtia_s = time.perf_counter() - started
    rtia = scheduler._finalize_state(rtia_state)
    print(f"[2/3] Done in {rtia_s:.3f}s", flush=True)

    print("[3/3] Optimizing development cost with DCPR ...", flush=True)
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            dcpr_state = run_with_timeout(
                args.timeout,
                lambda: scheduler._solve_phase2(deepcopy(rtia_state), "DTRG"),
            )
        dcpr = scheduler._finalize_state(dcpr_state)
    except TimeoutError as exc:
        dcpr = {"status": "TIMEOUT", "error": str(exc)}
    dcpr_s = time.perf_counter() - started
    print(f"[3/3] Finished in {dcpr_s:.3f}s", flush=True)

    saving = None
    if rtia.get("cost", 0.0) and dcpr.get("status") == "OK":
        saving = (rtia["cost"] - dcpr["cost"]) / rtia["cost"] * 100.0
    pair_stats = dcpr.get("pair_search_stats", {})
    report = {
        "summary": str(summary),
        "seed": args.seed,
        "R_req": R_REQ,
        "RT_req": rt_req,
        "graph": metrics,
        "platform": {"ecus": args.ecus},
        "probe_runtime_s": probe_s,
        "rtia_runtime_s": rtia_s,
        "dcpr_runtime_s": dcpr_s,
        "RTIA": {
            key: rtia.get(key)
            for key in ("status", "cost", "wcrt", "rel_val", "mem_ok", "asil_ok")
        },
        "DCPR": {
            key: dcpr.get(key)
            for key in ("status", "cost", "wcrt", "rel_val", "mem_ok", "asil_ok")
        },
        "saving_vs_RTIA_pct": saving,
        "pair_stats": pair_stats,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_result_summary(
        metrics,
        rt_req,
        rtia,
        dcpr,
        {"rtia": rtia_s, "dcpr": dcpr_s},
        saving,
        pair_stats,
    )
    print(f"\nDetailed JSON: {output}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
