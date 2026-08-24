#!/usr/bin/env python3
"""Constraint-scoped reproductions of Xie's DRG and Hu's TRS/RRS."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import sys
import time
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner import MasterScheduler, SystemEnvironment
from experiments.tgg_50_pilot import (
    R_REQ as DEFAULT_R_REQ,
    TGGSummaryEnvironment,
    graph_metrics,
    run_with_timeout,
)
from experiments.two_stage_scheme_method import (
    EPS,
    _candidate,
    _minimum_injective_assignment,
)


BASELINE_IMPLEMENTATION_REVISION = (
    "xie_drg_reliability_ordered_ial_and_hu_fixed_cost_v1"
)
HU_DECOMPOSITION_BONUS_ETA = 1.0


def _hu_scheduler(env, r_req, rt_req):
    return MasterScheduler(
        deepcopy(env),
        r_req,
        rt_req,
    )


def _direct_cost(scheduler, allocations):
    return sum(
        scheduler._scheme_cost(task, item["rule"])
        for task, item in allocations.items()
    )


def _allocation_record(allocations):
    return {
        task: {
            "rule": list(item["rule"]),
            "ecus": list(item["p"]),
            "reliability": item["r_val"],
        }
        for task, item in allocations.items()
    }


def _summary(scheduler, allocations, evaluation, r_req, rt_req):
    if evaluation is None:
        return {
            "feasible": False,
            "resource_feasible": None,
            "cost": None,
            "response_time": None,
            "reliability": None,
            "max_memory_utilization": None,
            "mem_ok": None,
            "asil_ok": None,
            "replica_independence_ok": None,
        }
    max_memory = max(
        (
            evaluation["mem_used"][node]
            / max(scheduler._n_mem[node], EPS)
            for node in scheduler.env.nodes
        ),
        default=0.0,
    )
    replica_independence_ok = all(
        len(item["p"]) == len(set(item["p"]))
        for item in allocations.values()
    )
    return {
        "feasible": (
            evaluation["reliability"] >= r_req - 1e-15
            and evaluation["wcrt"] <= rt_req + 1e-9
            and replica_independence_ok
        ),
        "resource_feasible": (
            evaluation["mem_ok"] and evaluation["asil_ok"]
        ),
        "cost": _direct_cost(scheduler, allocations),
        "response_time": evaluation["wcrt"],
        "reliability": evaluation["reliability"],
        "max_memory_utilization": max_memory,
        "mem_ok": evaluation["mem_ok"],
        "asil_ok": evaluation["asil_ok"],
        "replica_independence_ok": replica_independence_ok,
        "constraint_scope": (
            "reliability_real_time_and_distinct_ecu_subtasks"
        ),
    }


def run_drg(env, r_req, rt_req):
    """Run Xie's FRA followed by one AFT-descending DRG pass."""
    started = time.perf_counter()
    scheduler = MasterScheduler(
        deepcopy(env),
        r_req,
        rt_req,
        phase2_task_order="aft_desc",
    )
    fra_state = scheduler._solve_phase1("FRA")
    fra = scheduler._finalize_state(deepcopy(fra_state))
    if fra_state.get("status") != "OK":
        return {
            "method": "DRG",
            "status": fra.get("status", "FRA_FAIL"),
            "failure_stage": "FRA",
            "runtime_s": time.perf_counter() - started,
            "fra": fra,
            "final": None,
        }

    drg_state = scheduler._solve_phase2(fra_state, "DRG")
    final = scheduler._finalize_state(drg_state)
    status = final.get("status", "FAIL")
    return {
        "method": "DRG",
        "status": status,
        "failure_stage": None if status == "OK" else "DRG",
        "runtime_s": time.perf_counter() - started,
        "constraint_scope": (
            "reliability_real_time_and_distinct_ecu_subtasks"
        ),
        "fra": fra,
        "final": final,
    }


def _literature_schedule(scheduler, allocations, stop_before=None):
    """Build Hu's rank-ordered insertion schedule without resource filtering."""
    env = scheduler.env
    order = sorted(
        env.tasks,
        key=lambda task: (
            -scheduler.rank_u[task],
            scheduler._task_index[task],
        ),
    )
    node_intervals = {node: [] for node in env.nodes}
    task_ast = {}
    task_aft = {}

    for task in order:
        if task == stop_before:
            return {
                "task_aft": task_aft,
                "node_intervals": node_intervals,
            }
        if task not in allocations:
            return None
        item = allocations[task]
        if len(set(item["p"])) != len(item["p"]):
            return None
        intervals = []
        for asil, node in zip(item["rule"], item["p"]):
            ready = 0.0
            for predecessor in env.dag_preds[task]:
                if predecessor not in task_aft:
                    return None
                ready = max(
                    ready,
                    task_aft[predecessor]
                    + scheduler._hier_comm(
                        env.dag_succs[predecessor].get(task, 0.0),
                        allocations[predecessor]["p"],
                        (node,),
                        "RRS",
                    ),
                )
            wcet = env.base_wcet[task][f"L_{asil}"][node]
            start = scheduler._earliest_gap(
                node_intervals,
                node,
                ready,
                wcet,
            )
            finish = start + wcet
            bisect.insort_left(
                node_intervals[node],
                (start, finish),
                key=lambda interval: interval[0],
            )
            intervals.append((node, start, finish))
        task_ast[task] = min(
            start for _, start, _ in intervals
        )
        task_aft[task] = scheduler._release_finish_from_intervals(
            intervals
        )

    if stop_before is not None:
        return None

    reliability_log = sum(
        math.log(max(item["r_val"], 1e-300))
        for item in allocations.values()
    )
    mem_used = {node: 0.0 for node in env.nodes}
    asil_ok = True
    for task, item in allocations.items():
        for asil, node in zip(item["rule"], item["p"]):
            mem_used[node] += env.task_mem[task][asil]
            if scheduler._n_asil_val[node] < env.asil_val[asil]:
                asil_ok = False
    mem_ok = all(
        mem_used[node] <= scheduler._n_mem[node] + EPS
        for node in env.nodes
    )
    return {
        "wcrt": max(task_aft.values()) if task_aft else 0.0,
        "reliability": math.exp(reliability_log),
        "reliability_log": reliability_log,
        "task_ast": task_ast,
        "task_aft": task_aft,
        "node_intervals": node_intervals,
        "mem_used": mem_used,
        "mem_ok": mem_ok,
        "asil_ok": asil_ok,
    }


def _maximum_reliability_candidate(scheduler, task, rule):
    """Assign fixed-rule subtasks exactly by rectangular linear assignment."""
    rule = tuple(rule)
    cache = getattr(scheduler, "_hu_reliability_candidate_cache", None)
    if cache is None:
        cache = {}
        scheduler._hu_reliability_candidate_cache = cache
    key = (task, rule)
    if key in cache:
        cached = cache[key]
        return None if cached is None else dict(cached)

    env = scheduler.env
    nodes = tuple(env.nodes)
    costs = []
    for asil in rule:
        row = []
        for node in nodes:
            wcet = env.base_wcet[task][f"L_{asil}"][node]
            failure = 1.0 - math.exp(
                -scheduler._n_lambda[node] * wcet
            )
            row.append(math.log(max(failure, 1e-300)))
        costs.append(row)

    assignment = _minimum_injective_assignment(costs)
    if assignment is None:
        cache[key] = None
        return None
    _, columns = assignment
    placement = [nodes[column] for column in columns]

    # Equal-ASIL rows have identical costs.  The subset-DP reference resolves
    # their equivalent permutations by lexicographic ECU name.
    for asil in set(rule):
        indices = [index for index, value in enumerate(rule) if value == asil]
        ordered_nodes = sorted(placement[index] for index in indices)
        for index, node in zip(indices, ordered_nodes):
            placement[index] = node

    candidate = _candidate(scheduler, task, rule, tuple(placement))
    cache[key] = candidate
    return dict(candidate)


def _cost_first_schedule(scheduler):
    """Construct Hu's Section IV-A development-cost schedule."""
    allocations = {}
    selected_order = sorted(
        scheduler.env.tasks,
        key=lambda task: (
            -scheduler.rank_u[task],
            scheduler._task_index[task],
        ),
    )
    for task in scheduler.env.tasks:
        rule = min(
            scheduler.rules_map[scheduler.env.req_asil[task]],
            key=lambda candidate: (
                scheduler._scheme_cost(task, candidate),
                len(candidate),
                tuple(candidate),
            ),
        )
        item = _maximum_reliability_candidate(
            scheduler,
            task,
            tuple(rule),
        )
        if item is None:
            return None, {
                "status": "CONSTRUCTION_FAIL",
                "task": task,
            }
        allocations[task] = item
    return allocations, {
        "status": "OK",
        "selected_order": selected_order,
        "resource_constraints_enforced": False,
        "distinct_ecu_subtasks": True,
    }


def _repair_hu_reliability(
    scheduler,
    allocations,
    r_req,
    eta=HU_DECOMPOSITION_BONUS_ETA,
):
    """Apply Hu's decomposition-reliability-value adjustment."""
    current_alloc = dict(allocations)
    current = _literature_schedule(scheduler, current_alloc)
    reference_cost = _direct_cost(scheduler, current_alloc)
    moves = []
    candidates_checked = 0
    max_moves = len(scheduler.env.tasks) * 4
    while (
        current is not None
        and current["reliability"] < r_req - 1e-15
        and len(moves) < max_moves
    ):
        candidates = []
        for task in scheduler.env.tasks:
            old = current_alloc[task]
            old_rule = tuple(old["rule"])
            old_upper = old["r_val"]
            for new_rule in scheduler.rules_map[
                scheduler.env.req_asil[task]
            ]:
                new_rule = tuple(new_rule)
                if new_rule == old_rule:
                    continue
                replacement = _maximum_reliability_candidate(
                    scheduler,
                    task,
                    new_rule,
                )
                candidates_checked += 1
                if replacement is None:
                    continue
                key = _rrs_transition_key(
                    scheduler,
                    task,
                    old_rule,
                    new_rule,
                    old_upper,
                    replacement["r_val"],
                    reference_cost,
                    eta,
                )
                if key is not None:
                    candidates.append((key, task, replacement))
        if not candidates:
            break
        _, task, replacement = min(candidates)
        old_rule = list(current_alloc[task]["rule"])
        current_alloc[task] = replacement
        current = _literature_schedule(scheduler, current_alloc)
        moves.append({
            "task": task,
            "from": old_rule,
            "to": list(replacement["rule"]),
        })
    return current_alloc, current, {
        "moves": len(moves),
        "candidates": candidates_checked,
        "reference_cost": reference_cost,
        "eta": eta,
        "target_met": (
            current is not None
            and current["reliability"] >= r_req - 1e-15
        ),
        "transitions": moves,
    }


def _rule_upper_bound(scheduler, task, rule):
    candidate = _maximum_reliability_candidate(
        scheduler,
        task,
        tuple(rule),
    )
    return 0.0 if candidate is None else candidate["r_val"]


def _hu_time_bundle(
    scheduler,
    task,
    rule,
    allocations,
    quota,
):
    """Assign every subtask by EFT subject to Hu's Eq. (21) quota."""
    prefix = _literature_schedule(
        scheduler,
        allocations,
        stop_before=task,
    )
    if prefix is None:
        return None
    task_aft = prefix["task_aft"]
    node_intervals = prefix["node_intervals"]
    env = scheduler.env
    placement = [None] * len(rule)
    replica_order = sorted(
        range(len(rule)),
        key=lambda index: (
            env.asil_val[rule[index]],
            index,
        ),
    )

    for replica_index in replica_order:
        asil = rule[replica_index]
        choices = []
        for node in env.nodes:
            if node in placement:
                continue
            wcet = env.base_wcet[task][f"L_{asil}"][node]
            reliability = math.exp(
                -scheduler._n_lambda[node] * wcet
            )
            if reliability < quota - 1e-15:
                continue

            ready = 0.0
            for predecessor in env.dag_preds[task]:
                if predecessor not in task_aft:
                    return None
                ready = max(
                    ready,
                    task_aft[predecessor]
                    + scheduler._hier_comm(
                        env.dag_succs[predecessor].get(task, 0.0),
                        allocations[predecessor]["p"],
                        (node,),
                        "RRS",
                    ),
                )
            start = scheduler._earliest_gap(
                node_intervals,
                node,
                ready,
                wcet,
            )
            finish = start + wcet
            choices.append((
                finish,
                -reliability,
                scheduler._n_order[node],
                node,
            ))

        if not choices:
            return None
        _, _, _, node = min(choices)
        placement[replica_index] = node

    result = _candidate(scheduler, task, rule, placement)
    return result


def _hu_prs(scheduler, allocations, r_req):
    """Processor reassignment with Hu's per-subtask Eq. (21) quota."""
    current_alloc = dict(allocations)
    order = sorted(
        scheduler.env.tasks,
        key=lambda task: (
            -scheduler.rank_u[task],
            scheduler._task_index[task],
        ),
    )

    @lru_cache(maxsize=None)
    def fixed_rule_upper(task, rule):
        return _rule_upper_bound(scheduler, task, rule)

    processed_reliability = 1.0
    quotas = {}
    quota_records = []
    moves = 0
    candidates = 0
    for index, task in enumerate(order):
        future_upper = math.prod(
            fixed_rule_upper(
                future,
                tuple(current_alloc[future]["rule"]),
            )
            for future in order[index + 1:]
        )
        quota = r_req / max(
            processed_reliability * future_upper,
            1e-300,
        )
        quota = min(1.0, max(0.0, quota))
        quotas[task] = quota
        candidates += 1
        replacement = _hu_time_bundle(
            scheduler,
            task,
            current_alloc[task]["rule"],
            current_alloc,
            quota,
        )
        if replacement is None:
            return current_alloc, None, {
                "status": "PRS_FAIL",
                "moves": moves,
                "candidates": candidates,
                "quota_scope": "subtask",
                "distinct_ecu_subtasks": True,
                "quotas": quotas,
                "quota_records": quota_records,
                "failed_task": task,
            }
        if (
            replacement["rule"],
            replacement["p"],
        ) != (
            current_alloc[task]["rule"],
            current_alloc[task]["p"],
        ):
            moves += 1
        current_alloc[task] = replacement
        processed_reliability *= replacement["r_val"]
        for replica_index, (asil, node) in enumerate(zip(
            replacement["rule"],
            replacement["p"],
        )):
            wcet = scheduler.env.base_wcet[task][f"L_{asil}"][node]
            quota_records.append({
                "task": task,
                "replica": replica_index,
                "asil": asil,
                "ecu": node,
                "quota": quota,
                "reliability": math.exp(
                    -scheduler._n_lambda[node] * wcet
                ),
            })

    evaluation = _literature_schedule(scheduler, current_alloc)
    if (
        evaluation is None
        or evaluation["reliability"] < r_req - 1e-15
    ):
        return current_alloc, evaluation, {
            "status": "PRS_FAIL",
            "moves": moves,
            "candidates": candidates,
            "quota_scope": "subtask",
            "distinct_ecu_subtasks": True,
            "quotas": quotas,
            "quota_records": quota_records,
        }
    return current_alloc, evaluation, {
        "status": "OK",
        "moves": moves,
        "candidates": candidates,
        "quota_scope": "subtask",
        "distinct_ecu_subtasks": True,
        "quotas": quotas,
        "quota_records": quota_records,
    }


def _rrs_transition_key(
    scheduler,
    task,
    old_rule,
    new_rule,
    old_upper,
    new_upper,
    reference_cost,
    eta=HU_DECOMPOSITION_BONUS_ETA,
):
    if eta < 0.0:
        raise ValueError("Hu's decomposition bonus eta must be nonnegative")
    reliability_gain = new_upper / max(old_upper, 1e-300)
    cost_delta = (
        scheduler._scheme_cost(task, new_rule)
        - scheduler._scheme_cost(task, old_rule)
    )
    if reliability_gain <= 1.0 + 1e-15:
        return None
    resulting_cost = reference_cost + cost_delta
    value = reliability_gain / max(abs(resulting_cost), EPS)
    if cost_delta <= EPS:
        value += eta
    return (
        -value,
        cost_delta,
        -reliability_gain,
        scheduler._task_index[task],
        tuple(new_rule),
    )


def run_trs(
    env,
    r_req,
    rt_req,
    eta=HU_DECOMPOSITION_BONUS_ETA,
):
    """Run Hu's reliability-constrained schedule, PRS, and TRS adjustment."""
    started = time.perf_counter()
    stage_started = started
    stage_runtime = {}
    scheduler = _hu_scheduler(env, r_req, rt_req)
    allocations, construction = _cost_first_schedule(scheduler)
    stage_runtime["cost_schedule_s"] = time.perf_counter() - stage_started
    if allocations is None:
        return {
            "method": "TRS",
            "status": "CONSTRUCTION_FAIL",
            "failure_stage": "cost_schedule",
            "runtime_s": time.perf_counter() - started,
            "stage_runtime_s": stage_runtime,
            "construction": construction,
            "final": None,
        }

    stage_started = time.perf_counter()
    cost_allocations = dict(allocations)
    reference_cost = _direct_cost(scheduler, cost_allocations)
    cost_evaluation = _literature_schedule(scheduler, allocations)
    allocations, reliability_evaluation, reliability_stats = (
        _repair_hu_reliability(
            scheduler,
            allocations,
            r_req,
            eta=eta,
        )
    )
    stage_runtime["reliability_repair_s"] = (
        time.perf_counter() - stage_started
    )
    if (
        reliability_evaluation is None
        or reliability_evaluation["reliability"] < r_req - 1e-15
    ):
        return {
            "method": "TRS",
            "status": "RELIABILITY_FAIL",
            "failure_stage": "reliability_schedule",
            "runtime_s": time.perf_counter() - started,
            "stage_runtime_s": stage_runtime,
            "construction": construction,
            "reliability_repair": reliability_stats,
            "cost_schedule": _summary(
                scheduler,
                cost_allocations,
                cost_evaluation,
                r_req,
                rt_req,
            ),
            "final": None,
        }

    reliability_allocations = dict(allocations)
    stage_started = time.perf_counter()
    prs_allocations, prs_evaluation, prs_stats = _hu_prs(
        scheduler,
        allocations,
        r_req,
    )
    stage_runtime["processor_reassignment_s"] = (
        time.perf_counter() - stage_started
    )
    initial_prs = _summary(
        scheduler,
        prs_allocations,
        prs_evaluation,
        r_req,
        rt_req,
    )
    initial_prs["status"] = prs_stats["status"]
    if prs_evaluation is None:
        allocations = reliability_allocations
        current = reliability_evaluation
    else:
        allocations = prs_allocations
        current = prs_evaluation
    upper_cache = {}

    def upper(task, rule):
        key = (task, tuple(rule))
        if key not in upper_cache:
            upper_cache[key] = _rule_upper_bound(
                scheduler,
                task,
                tuple(rule),
            )
        return upper_cache[key]

    blocked = set()
    accepted = []
    candidates_checked = 0
    max_steps = len(env.tasks) * 4
    adjustment_entered = current["wcrt"] > rt_req + 1e-9
    stage_started = time.perf_counter()
    while current["wcrt"] > rt_req + 1e-9 and len(accepted) < max_steps:
        current_upper = math.prod(
            upper(task, allocations[task]["rule"])
            for task in scheduler.env.tasks
        )
        transitions = []
        for task in scheduler.env.tasks:
            old_rule = tuple(allocations[task]["rule"])
            old_upper = upper(task, old_rule)
            for new_rule in scheduler.rules_map[
                scheduler.env.req_asil[task]
            ]:
                new_rule = tuple(new_rule)
                transition = (task, old_rule, new_rule)
                task_reduction = len(old_rule) - len(new_rule)
                if (
                    task_reduction <= 0
                    or new_rule == old_rule
                    or transition in blocked
                ):
                    continue
                new_upper = upper(task, new_rule)
                trial_upper = (
                    current_upper
                    / max(old_upper, 1e-300)
                    * new_upper
                )
                if trial_upper < r_req - 1e-15:
                    continue
                cost_delta = (
                    scheduler._scheme_cost(task, new_rule)
                    - scheduler._scheme_cost(task, old_rule)
                )
                resulting_cost = reference_cost + cost_delta
                count_value = task_reduction / max(
                    abs(resulting_cost),
                    EPS,
                )
                if cost_delta <= EPS:
                    count_value += eta
                key = (
                    -count_value,
                    cost_delta,
                    scheduler._task_index[task],
                    new_rule,
                )
                transitions.append((key, transition))
        if not transitions:
            break

        move_accepted = False
        for _, transition in sorted(transitions):
            candidates_checked += 1
            task, old_rule, new_rule = transition
            trial_alloc = dict(allocations)
            trial_alloc[task] = {
                **trial_alloc[task],
                "rule": new_rule,
            }
            trial_alloc, trial, trial_prs = _hu_prs(
                scheduler,
                trial_alloc,
                r_req,
            )
            if (
                trial is None
                or trial["reliability"] < r_req - 1e-15
            ):
                blocked.add(transition)
                continue

            allocations = trial_alloc
            current = trial
            accepted.append({
                "task": task,
                "from": list(old_rule),
                "to": list(new_rule),
                "task_reduction": len(old_rule) - len(new_rule),
                "cost": _direct_cost(scheduler, allocations),
                "response_time": current["wcrt"],
                "reliability": current["reliability"],
                "prs_moves": trial_prs["moves"],
            })
            move_accepted = True
            break
        if not move_accepted:
            break

    stage_runtime["task_reducing_s"] = time.perf_counter() - stage_started
    final = _summary(
        scheduler,
        allocations,
        current,
        r_req,
        rt_req,
    )
    status = "OK" if final["feasible"] else "REALTIME_FAIL"
    return {
        "method": "TRS",
        "status": status,
        "failure_stage": None if status == "OK" else "task_reducing",
        "runtime_s": time.perf_counter() - started,
        "stage_runtime_s": stage_runtime,
        "constraint_scope": (
            "reliability_real_time_and_distinct_ecu_subtasks"
        ),
        "construction": construction,
        "reliability_repair": reliability_stats,
        "prs": prs_stats,
        "initial_prs": initial_prs,
        "trs": {
            "entered": adjustment_entered,
            "reference_cost": reference_cost,
            "eta": eta,
            "accepted_moves": len(accepted),
            "candidates_checked": candidates_checked,
            "blocked_transitions": len(blocked),
            "moves": accepted,
        },
        "final": final,
        "allocations": _allocation_record(allocations),
    }


def run_rrs(
    env,
    r_req,
    rt_req,
    eta=HU_DECOMPOSITION_BONUS_ETA,
):
    """Run Hu's reliability-constrained schedule, PRS, and RRS adjustment."""
    started = time.perf_counter()
    stage_started = started
    stage_runtime = {}
    scheduler = _hu_scheduler(env, r_req, rt_req)
    allocations, construction = _cost_first_schedule(scheduler)
    stage_runtime["cost_schedule_s"] = time.perf_counter() - stage_started
    if allocations is None:
        return {
            "method": "RRS",
            "status": "CONSTRUCTION_FAIL",
            "failure_stage": "cost_schedule",
            "runtime_s": time.perf_counter() - started,
            "stage_runtime_s": stage_runtime,
            "construction": construction,
            "final": None,
        }

    stage_started = time.perf_counter()
    cost_allocations = dict(allocations)
    reference_cost = _direct_cost(scheduler, cost_allocations)
    cost_evaluation = _literature_schedule(scheduler, allocations)
    allocations, reliability_evaluation, reliability_stats = (
        _repair_hu_reliability(
            scheduler,
            allocations,
            r_req,
            eta=eta,
        )
    )
    stage_runtime["reliability_repair_s"] = (
        time.perf_counter() - stage_started
    )
    if (
        reliability_evaluation is None
        or reliability_evaluation["reliability"] < r_req - 1e-15
    ):
        return {
            "method": "RRS",
            "status": "RELIABILITY_FAIL",
            "failure_stage": "reliability_schedule",
            "runtime_s": time.perf_counter() - started,
            "stage_runtime_s": stage_runtime,
            "construction": construction,
            "reliability_repair": reliability_stats,
            "cost_schedule": _summary(
                scheduler,
                cost_allocations,
                cost_evaluation,
                r_req,
                rt_req,
            ),
            "final": None,
        }

    reliability_allocations = dict(allocations)
    stage_started = time.perf_counter()
    prs_allocations, prs_evaluation, prs_stats = _hu_prs(
        scheduler,
        allocations,
        r_req,
    )
    stage_runtime["processor_reassignment_s"] = (
        time.perf_counter() - stage_started
    )
    initial_prs = _summary(
        scheduler,
        prs_allocations,
        prs_evaluation,
        r_req,
        rt_req,
    )
    initial_prs["status"] = prs_stats["status"]
    if prs_evaluation is None:
        allocations = reliability_allocations
        current = reliability_evaluation
    else:
        allocations = prs_allocations
        current = prs_evaluation

    upper_cache = {}

    def upper(task, rule):
        key = (task, tuple(rule))
        if key not in upper_cache:
            upper_cache[key] = _rule_upper_bound(
                scheduler,
                task,
                tuple(rule),
            )
        return upper_cache[key]

    blocked = set()
    accepted = []
    candidates_checked = 0
    last_prs_stats = prs_stats
    max_steps = len(env.tasks) * 4
    adjustment_entered = (
        prs_evaluation is None
        or prs_evaluation["wcrt"] > rt_req + 1e-9
    )
    stage_started = time.perf_counter()
    while current["wcrt"] > rt_req + 1e-9 and len(accepted) < max_steps:
        transitions = []
        for task in scheduler.env.tasks:
            old_rule = tuple(allocations[task]["rule"])
            old_upper = upper(task, old_rule)
            for new_rule in scheduler.rules_map[
                scheduler.env.req_asil[task]
            ]:
                new_rule = tuple(new_rule)
                transition = (task, old_rule, new_rule)
                if new_rule == old_rule or transition in blocked:
                    continue
                new_upper = upper(task, new_rule)
                key = _rrs_transition_key(
                    scheduler,
                    task,
                    old_rule,
                    new_rule,
                    old_upper,
                    new_upper,
                    reference_cost,
                    eta,
                )
                if key is not None:
                    transitions.append(
                        (key, transition, new_upper)
                    )
        if not transitions:
            break

        move_applied = False
        for _, transition, _ in sorted(transitions):
            candidates_checked += 1
            task, old_rule, new_rule = transition
            replacement = _maximum_reliability_candidate(
                scheduler,
                task,
                new_rule,
            )
            if replacement is None:
                blocked.add(transition)
                continue

            raised_alloc = dict(allocations)
            raised_alloc[task] = replacement
            trial_alloc, trial, trial_prs = _hu_prs(
                scheduler,
                raised_alloc,
                r_req,
            )
            last_prs_stats = trial_prs
            if trial is None:
                allocations = raised_alloc
                current = _literature_schedule(
                    scheduler,
                    allocations,
                )
            else:
                allocations = trial_alloc
                current = trial
            accepted.append({
                "task": task,
                "from": list(old_rule),
                "to": list(new_rule),
                "cost": _direct_cost(scheduler, allocations),
                "response_time": current["wcrt"],
                "reliability": current["reliability"],
                "prs_status": trial_prs["status"],
                "prs_moves": trial_prs["moves"],
            })
            move_applied = True
            break
        if not move_applied:
            break

    stage_runtime["reliability_raising_s"] = (
        time.perf_counter() - stage_started
    )
    final = _summary(
        scheduler,
        allocations,
        current,
        r_req,
        rt_req,
    )
    status = "OK" if final["feasible"] else "REALTIME_FAIL"
    return {
        "method": "RRS",
        "status": status,
        "failure_stage": None if status == "OK" else "reliability_raising",
        "runtime_s": time.perf_counter() - started,
        "stage_runtime_s": stage_runtime,
        "constraint_scope": (
            "reliability_real_time_and_distinct_ecu_subtasks"
        ),
        "construction": construction,
        "reliability_repair": reliability_stats,
        "prs": prs_stats,
        "final_prs": last_prs_stats,
        "initial_prs": initial_prs,
        "rrs": {
            "entered": adjustment_entered,
            "reference_cost": reference_cost,
            "eta": eta,
            "accepted_moves": len(accepted),
            "candidates_checked": candidates_checked,
            "blocked_transitions": len(blocked),
            "moves": accepted,
        },
        "final": final,
        "allocations": _allocation_record(allocations),
    }


def derive_algorithm1_reference_rt(
    env,
    r_req,
    gamma,
):
    """Derive an ablation reference from Hu's Algorithm-1 schedule."""
    scheduler = _hu_scheduler(env, r_req, float("inf"))
    allocations, construction = _cost_first_schedule(scheduler)
    if allocations is None:
        return None, construction
    allocations, evaluation, reliability_repair = _repair_hu_reliability(
        scheduler,
        allocations,
        r_req,
    )
    if (
        evaluation is None
        or evaluation["reliability"] < r_req - 1e-15
    ):
        return None, {
            "status": "RELIABILITY_FAIL",
            "construction": construction,
            "reliability_repair": reliability_repair,
        }
    return gamma * evaluation["wcrt"], {
        "status": "OK",
        "gamma": gamma,
        "reference_schedule": "hu_algorithm1_reliability_constrained",
        "rho_dependent": True,
        "reference_response_time": evaluation["wcrt"],
        "requirement": gamma * evaluation["wcrt"],
        "distinct_ecu_subtasks": True,
        "construction": construction,
        "reliability_repair": reliability_repair,
    }


def derive_cost_schedule_reference_rt(
    env,
    gamma,
):
    """Derive Hu's formal RT reference from the Section IV-A schedule."""
    scheduler = _hu_scheduler(env, 0.0, float("inf"))
    allocations, construction = _cost_first_schedule(scheduler)
    if allocations is None:
        return None, construction
    evaluation = _literature_schedule(scheduler, allocations)
    if evaluation is None:
        return None, {
            "status": "SCHEDULING_FAIL",
            "construction": construction,
        }
    return gamma * evaluation["wcrt"], {
        "status": "OK",
        "gamma": gamma,
        "reference_schedule": "hu_section_a_cost_minimization",
        "rho_dependent": False,
        "reference_response_time": evaluation["wcrt"],
        "requirement": gamma * evaluation["wcrt"],
        "distinct_ecu_subtasks": True,
        "construction": construction,
        "reliability_repair": None,
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run DRG, TRS, and RRS with reliability, real-time, and "
            "distinct-ECU subtask constraints."
        )
    )
    parser.add_argument(
        "--method",
        choices=("drg", "trs", "rrs", "both", "all"),
        default="all",
    )
    parser.add_argument("--tasks", type=int, default=31)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ecus", type=int, default=16)
    parser.add_argument("--r-req", type=float, default=DEFAULT_R_REQ)
    parser.add_argument("--rt-req", type=float)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _build_environment(args):
    summary = args.summary
    if summary is None and args.tasks != 31:
        summary = REPO_ROOT / "TGG_data" / f"dag_summary_{args.tasks}.txt"
    if summary is not None:
        if not summary.is_file():
            raise FileNotFoundError(f"TGG summary does not exist: {summary}")
        return TGGSummaryEnvironment(
            summary,
            args.seed,
            ecu_count=args.ecus,
        ), str(summary)

    random.seed(args.seed)
    np.random.seed(args.seed)
    high_ecus = min(4, args.ecus)
    return SystemEnvironment(
        num_high_ecus=high_ecus,
        num_low_ecus=args.ecus - high_ecus,
    ), "built-in 31-task automotive benchmark"


def _print_result(result):
    final = result.get("final")
    if result["method"] == "DRG" and final is not None:
        print(
            f"DRG: {result['status']}, cost={final['cost']:.0f} kEUR, "
            f"RT={final['wcrt']:.0f} us, R={final['rel_val']:.9f}, "
            f"time={result['runtime_s']:.6f}s"
        )
        return
    if final is not None:
        print(
            f"{result['method']}: {result['status']}, "
            f"cost={final['cost']:.0f} kEUR, "
            f"RT={final['response_time']:.0f} us, "
            f"R={final['reliability']:.9f}, "
            f"time={result['runtime_s']:.6f}s"
        )
        return
    print(
        f"{result['method']}: {result['status']}, "
        f"stage={result.get('failure_stage')}, "
        f"time={result['runtime_s']:.6f}s"
    )


def main():
    args = _parse_args()
    if args.ecus < 4:
        raise SystemExit("--ecus must be at least 4")
    if args.rt_req is None and not 0.6 <= args.gamma <= 1.4:
        raise SystemExit("--gamma must be in [0.6, 1.4]")

    env, source = _build_environment(args)
    if args.rt_req is None:
        rt_req, reference = derive_cost_schedule_reference_rt(
            env,
            args.gamma,
        )
        if rt_req is None:
            raise RuntimeError(
                "could not derive RT requirement from the cost-first schedule"
            )
    else:
        rt_req = args.rt_req
        reference = {
            "status": "SUPPLIED",
            "requirement": rt_req,
        }

    methods = (
        ("DRG", run_drg),
        ("TRS", run_trs),
        ("RRS", run_rrs),
    )
    if args.method in {"drg", "trs", "rrs"}:
        methods = tuple(
            item for item in methods
            if item[0].lower() == args.method
        )
    elif args.method == "both":
        methods = tuple(
            item for item in methods
            if item[0] in {"DRG", "RRS"}
        )
    results = {}
    for name, method in methods:
        print(f"Running {name} ...", flush=True)
        result = run_with_timeout(
            args.timeout,
            lambda method=method: method(
                deepcopy(env),
                args.r_req,
                rt_req,
            ),
        )
        results[name] = result
        _print_result(result)

    metrics = graph_metrics(env)
    report = {
        "source": source,
        "seed": args.seed,
        "graph": metrics,
        "platform": {"ecus": args.ecus},
        "requirements": {
            "reliability": args.r_req,
            "response_time": rt_req,
            "reference": reference,
        },
        "results": results,
    }
    output = args.output or (
        PROJECT_ROOT
        / "data"
        / "results"
        / (
            f"literature_baselines_{metrics['tasks']}tasks_"
            f"seed{args.seed}_gamma{args.gamma:.1f}.json"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(f"JSON: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
