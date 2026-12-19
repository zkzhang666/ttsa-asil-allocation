"""Two-Stage Task-Scheme Adjustment core, extracted from the manuscript implementation.

No experiment drivers, generated instances, baseline algorithms, or CLI entry points.
"""
from __future__ import annotations
import math
import time
from copy import deepcopy
import numpy as np
from .schedule_evaluation import evaluate_rank_order_schedule as _evaluate
from .model import MasterScheduler

EPS = 1e-12
WEIGHTS = {"w_time": 0.0, "w_high": 0.0, "w_node": 0.0, "w_cost": 1.0}


def _memory_awareness_enabled(scheduler):
    """Return whether search candidates enforce shared-memory capacity."""
    return bool(getattr(scheduler, "_ttsa_memory_awareness", True))


def _memory_prioritization_enabled(scheduler):
    """Return whether candidate ordering uses memory scarcity/utilization."""
    return bool(getattr(scheduler, "_ttsa_memory_prioritization", True))


def _candidate(scheduler, task, rule, placement):
    rule = tuple(rule)
    placement = tuple(placement)
    cache = getattr(scheduler, "_complete_scheme_candidate_cache", None)
    if cache is None:
        cache = {}
        scheduler._complete_scheme_candidate_cache = cache
    key = (task, rule, placement)
    if key in cache:
        return dict(cache[key])

    wcets = tuple(
        scheduler.env.base_wcet[task][f"L_{asil}"][node]
        for asil, node in zip(rule, placement)
    )
    candidate = {
        "rule": rule,
        "p": placement,
        "r_val": scheduler._task_reliability(task, rule, placement),
        "duration": scheduler._release_finish(wcets),
        "work": sum(wcets),
    }
    cache[key] = candidate
    return dict(candidate)


def _rule_key(scheduler, task, rule):
    return (
        scheduler._scheme_cost(task, rule),
        len(rule),
        tuple(rule),
    )


def _cost(scheduler, allocations):
    return sum(
        _complete_scheme_cost(scheduler, task, item)
        for task, item in allocations.items()
    )


def _complete_scheme_cost(scheduler, task, item):
    """Return a cached cost for one immutable complete task scheme."""
    key = (task, tuple(item["rule"]), tuple(item["p"]))
    cache = getattr(scheduler, "_complete_scheme_cost_cache", None)
    if cache is None:
        cache = {}
        scheduler._complete_scheme_cost_cache = cache
    if key not in cache:
        cache[key] = scheduler._allocation_cost(
            task,
            item["rule"],
            item["p"],
        )
    return cache[key]


def _reliability_log_with_replacements(allocations, replacements):
    """Recompute reliability in allocation order without rebuilding a schedule."""
    reliability_log = 0.0
    for task, current in allocations.items():
        item = replacements.get(task, current)
        reliability_log += math.log(max(item["r_val"], 1e-300))
    return reliability_log


def _replacement_reliability_log(
    current_log,
    allocations,
    replacements,
    threshold_log=None,
):
    """Update reliability in constant time, with an exact threshold fallback."""
    trial_log = current_log
    for task, candidate in replacements.items():
        trial_log -= math.log(max(allocations[task]["r_val"], 1e-300))
        trial_log += math.log(max(candidate["r_val"], 1e-300))
    if (
        threshold_log is not None
        and abs(trial_log - threshold_log) <= 1e-12
    ):
        return _reliability_log_with_replacements(allocations, replacements)
    return trial_log


def _memory_used(scheduler, allocations, released=()):
    released = set(released)
    used = {node: 0.0 for node in scheduler.env.nodes}
    for task, item in allocations.items():
        if task in released:
            continue
        for asil, node in zip(item["rule"], item["p"]):
            used[node] += scheduler.env.task_mem[task][asil]
    return used


def _memory_after_releasing(scheduler, allocations, used, released):
    remaining = dict(used)
    for task in released:
        item = allocations[task]
        for asil, node in zip(item["rule"], item["p"]):
            remaining[node] -= scheduler.env.task_mem[task][asil]
    return remaining


def _memory_after_candidate(scheduler, used, task, candidate):
    updated = dict(used)
    for asil, node in zip(candidate["rule"], candidate["p"]):
        updated[node] += scheduler.env.task_mem[task][asil]
    return updated


def _prefix_schedule_context(scheduler, allocations, target):
    """Return the target's ready time and node clocks under rank_u order."""
    env = scheduler.env
    node_time = {node: 0.0 for node in env.nodes}
    task_aft = {}
    order = sorted(
        env.tasks,
        key=lambda task: (
            -scheduler.rank_u[task],
            scheduler._task_index[task],
        ),
    )
    for task in order:
        if task == target:
            break
        if task not in allocations:
            return None
        item = allocations[task]
        ready = 0.0
        for pred in env.dag_preds[task]:
            if pred not in task_aft:
                return None
            ready = max(
                ready,
                task_aft[pred]
                + scheduler._hier_comm(
                    env.dag_succs[pred].get(task, 0.0),
                    allocations[pred]["p"],
                    item["p"],
                ),
            )
        finishes = []
        for asil, node in zip(item["rule"], item["p"]):
            finish = max(ready, node_time[node]) + env.base_wcet[task][f"L_{asil}"][node]
            finishes.append(finish)
            node_time[node] = finish
        task_aft[task] = scheduler._release_finish(finishes)

    ready = 0.0
    for pred in env.dag_preds[target]:
        if pred not in task_aft:
            return None
        ready = max(
            ready,
            task_aft[pred]
            + scheduler._hier_comm(
                env.dag_succs[pred].get(target, 0.0),
                allocations[pred]["p"],
                allocations[target]["p"],
            ),
        )
    return ready, node_time


def _prefix_task_state(scheduler, allocations, target):
    """Return predecessor completion times and ECU clocks before ``target``."""
    env = scheduler.env
    node_time = {node: 0.0 for node in env.nodes}
    task_aft = {}
    order = sorted(
        env.tasks,
        key=lambda task: (
            -scheduler.rank_u[task],
            scheduler._task_index[task],
        ),
    )
    for task in order:
        if task == target:
            break
        if task not in allocations:
            return None
        item = allocations[task]
        ready = 0.0
        for pred in env.dag_preds[task]:
            if pred not in task_aft:
                return None
            ready = max(
                ready,
                task_aft[pred]
                + scheduler._hier_comm(
                    env.dag_succs[pred].get(task, 0.0),
                    allocations[pred]["p"],
                    item["p"],
                ),
            )
        finishes = []
        for asil, node in zip(item["rule"], item["p"]):
            finish = max(ready, node_time[node]) + env.base_wcet[task][f"L_{asil}"][node]
            finishes.append(finish)
            node_time[node] = finish
        task_aft[task] = scheduler._release_finish(finishes)
    return task_aft, node_time


def _best_time_bundle(scheduler, task, rule, allocations, quota):
    """Choose the exact earliest-EFT placement by branch and bound."""
    prefix = _prefix_task_state(scheduler, allocations, task)
    if prefix is None:
        return None
    task_aft, node_time = prefix
    used = _memory_used(scheduler, allocations, released=(task,))
    node_lists = []
    env = scheduler.env
    for asil in rule:
        node_lists.append([
            node for node in env.nodes
            if scheduler._n_asil_val[node] >= env.asil_val[asil]
            and (
                not _memory_awareness_enabled(scheduler)
                or used[node] + env.task_mem[task][asil]
                <= scheduler._n_mem[node] + EPS
            )
        ])
    if any(not nodes for nodes in node_lists):
        return None

    wcet = [
        {
            node: env.base_wcet[task][f"L_{asil}"][node]
            for node in nodes
        }
        for asil, nodes in zip(rule, node_lists)
    ]
    failure_log = [
        {
            node: math.log(max(
                1.0 - math.exp(-scheduler._n_lambda[node] * wcet[index][node]),
                1e-300,
            ))
            for node in nodes
        }
        for index, nodes in enumerate(node_lists)
    ]
    ready_by_node = {node: 0.0 for node in env.nodes}
    for node in env.nodes:
        for pred in env.dag_preds[task]:
            if pred not in task_aft:
                continue
            ready_by_node[node] = max(
                ready_by_node[node],
                task_aft[pred]
                + scheduler._hier_comm(
                    env.dag_succs[pred].get(task, 0.0),
                    allocations[pred]["p"],
                    (node,),
                ),
            )

    ordered_nodes = []
    for index, nodes in enumerate(node_lists):
        ordered_nodes.append(sorted(
            nodes,
            key=lambda node: (
                max(ready_by_node[node], node_time[node])
                + wcet[index][node],
                failure_log[index][node],
                node,
            ),
        ))

    effective_quota = quota - 1e-15
    reliability_log_limit = (
        math.log(max(1.0 - effective_quota, 1e-300))
        if 0.0 < effective_quota < 1.0
        else None
    )
    best = None
    placement = [None] * len(rule)
    used_nodes = set()

    def search(index, ready, partial_failure_log):
        nonlocal best

        if reliability_log_limit is not None:
            optimistic_log = partial_failure_log
            for remaining in range(index, len(rule)):
                previous_same = next(
                    (
                        placement[position]
                        for position in range(remaining - 1, -1, -1)
                        if rule[position] == rule[remaining]
                        and placement[position] is not None
                    ),
                    None,
                )
                available = [
                    node for node in ordered_nodes[remaining]
                    if node not in used_nodes
                    and (
                        previous_same is None
                        or scheduler._n_order[node]
                        > scheduler._n_order[previous_same]
                    )
                ]
                if not available:
                    return
                optimistic_log += min(
                    failure_log[remaining][node] for node in available
                )
            if optimistic_log > reliability_log_limit:
                return

        lower_finish = ready
        for assigned in range(index):
            node = placement[assigned]
            lower_finish = max(
                lower_finish,
                max(ready, node_time[node]) + wcet[assigned][node],
            )
        for remaining in range(index, len(rule)):
            previous_same = next(
                (
                    placement[position]
                    for position in range(remaining - 1, -1, -1)
                    if rule[position] == rule[remaining]
                    and placement[position] is not None
                ),
                None,
            )
            available = [
                node for node in ordered_nodes[remaining]
                if node not in used_nodes
                and (
                    previous_same is None
                    or scheduler._n_order[node]
                    > scheduler._n_order[previous_same]
                )
            ]
            if not available:
                return
            lower_finish = max(
                lower_finish,
                min(
                    max(ready, node_time[node]) + wcet[remaining][node]
                    for node in available
                ),
            )
        if best is not None and lower_finish > best[0][0]:
            return

        if index == len(rule):
            complete = tuple(placement)
            finish = max(
                (
                    max(ready, node_time[node]) + wcet[position][node]
                    for position, node in enumerate(complete)
                ),
                default=ready,
            )
            candidate = _candidate(scheduler, task, rule, complete)
            if candidate["r_val"] < quota - 1e-15:
                return
            key = (finish, -candidate["r_val"], complete)
            if best is None or key < best[0]:
                candidate["duration"] = finish - ready
                best = (key, candidate)
            return

        previous_same = next(
            (
                placement[position]
                for position in range(index - 1, -1, -1)
                if rule[position] == rule[index]
            ),
            None,
        )
        for node in ordered_nodes[index]:
            if node in used_nodes:
                continue
            if (
                previous_same is not None
                and scheduler._n_order[node]
                <= scheduler._n_order[previous_same]
            ):
                continue
            placement[index] = node
            used_nodes.add(node)
            search(
                index + 1,
                max(ready, ready_by_node[node]),
                partial_failure_log + failure_log[index][node],
            )
            used_nodes.remove(node)
            placement[index] = None

    search(0, 0.0, 0.0)
    return best[1] if best is not None else None


def _build_bundle(
    scheduler,
    task,
    rule,
    allocations,
    released=(),
    mode="reliability",
    used_memory=None,
    collect_blocked=True,
):
    """Build one complete scheme without enumerating its placements.

    The children are assigned atomically with a deterministic greedy rule.  A
    failed attempt also reports nodes whose remaining memory blocked a child;
    those nodes are used to construct the next task-pair search scope.
    """
    env = scheduler.env
    released = set(released)
    used = (
        _memory_used(scheduler, allocations, released=released)
        if used_memory is None
        else dict(used_memory)
    )
    eft_context = (
        _prefix_schedule_context(scheduler, allocations, task)
        if mode == "eft"
        else None
    )
    if mode == "eft" and eft_context is None:
        mode = "time"
    placement = [None] * len(rule)
    blocked_nodes = set()
    child_order = []
    eligible_nodes = []
    memory_blocked_nodes = []

    for index, asil in enumerate(rule):
        mem_req = env.task_mem[task][asil]
        compatible = []
        memory_blocked = []
        for node in env.nodes:
            if scheduler._n_asil_val[node] < env.asil_val[asil]:
                continue
            if (
                _memory_awareness_enabled(scheduler)
                and used[node] + mem_req > scheduler._n_mem[node] + EPS
            ):
                if collect_blocked:
                    memory_blocked.append(node)
                continue
            compatible.append(node)
        eligible_nodes.append(compatible)
        memory_blocked_nodes.append(memory_blocked)
        child_order.append(
            (
                len(compatible)
                if _memory_prioritization_enabled(scheduler)
                else 0,
                -env.asil_val[asil],
                -mem_req
                if _memory_prioritization_enabled(scheduler)
                else 0,
                index,
            )
        )
    child_order.sort()

    for index in [item[-1] for item in child_order]:
        asil = rule[index]
        mem_req = env.task_mem[task][asil]
        if collect_blocked:
            blocked_nodes.update(
                node
                for node in memory_blocked_nodes[index]
                if node not in placement
            )
        candidates = []
        for node in eligible_nodes[index]:
            if node in placement:
                continue
            wcet = env.base_wcet[task][f"L_{asil}"][node]
            reliability_key = scheduler._n_lambda[node] * wcet
            utilization = (
                (used[node] + mem_req) / max(scheduler._n_mem[node], 1)
                if (
                    _memory_awareness_enabled(scheduler)
                    and _memory_prioritization_enabled(scheduler)
                )
                else 0.0
            )
            if mode == "eft":
                ready, node_time = eft_context
                finish = max(ready, node_time[node]) + wcet
                key = (finish, reliability_key, utilization, scheduler._n_order[node])
            elif mode == "time":
                key = (wcet, scheduler._n_order[node])
            elif mode == "storage":
                key = (utilization, reliability_key, wcet, scheduler._n_order[node])
            elif mode == "balanced":
                key = (reliability_key, wcet, utilization, scheduler._n_order[node])
            else:
                key = (reliability_key, utilization, wcet, scheduler._n_order[node])
            candidates.append((key, node))
        if not candidates:
            return None, blocked_nodes
        _, node = min(candidates)
        placement[index] = node
        used[node] += mem_req

    return _candidate(scheduler, task, rule, placement), blocked_nodes


def _blc_wcrt_scores(scheduler):
    """Return a HEFTM-BLC-shaped diagnostic score using message WCRT.

    Kulagina et al. use edge file sizes in BLC.  Our edge values are message
    response times, so this is deliberately labelled a proxy rather than a
    faithful implementation of HEFTM-BLC.
    """
    scores = {}
    env = scheduler.env
    average_wcet = {
        task: float(np.mean(list(env.base_wcet[task][f"L_{env.req_asil[task]}"].values())))
        for task in env.tasks
    }

    def score(task):
        if task in scores:
            return scores[task]
        outgoing = max(
            (
                communication + score(successor)
                for successor, communication in env.dag_succs[task].items()
            ),
            default=0.0,
        )
        incoming = max(
            (
                env.dag_succs[predecessor].get(task, 0.0)
                for predecessor in env.dag_preds[task]
            ),
            default=0.0,
        )
        scores[task] = average_wcet[task] + outgoing + incoming
        return scores[task]

    for task in env.tasks:
        score(task)
    return scores


def _rule_memory(scheduler, task, rule):
    return sum(scheduler.env.task_mem[task][asil] for asil in rule)


def _scarcity_probe(scheduler, task, allocations):
    """Return constructible rules and a static-storage scarcity key."""
    candidates = []
    rules = sorted(
        scheduler.rules_map[scheduler.env.req_asil[task]],
        key=lambda rule: _rule_key(scheduler, task, rule),
    )
    for rule in rules:
        candidate, _ = _build_bundle(
            scheduler,
            task,
            rule,
            allocations,
            collect_blocked=False,
        )
        if candidate is not None:
            candidates.append(candidate)
    minimum_memory = min(
        (_rule_memory(scheduler, task, item["rule"]) for item in candidates),
        default=float("inf"),
    )
    key = (
        len(candidates),
        -minimum_memory,
        -scheduler.rank_u[task],
        scheduler._task_index[task],
    )
    return key, candidates, len(rules)


def _minimum_task_memory(scheduler, task):
    """Return an optimistic memory lower bound for one unallocated task."""
    return min(
        (
            _rule_memory(scheduler, task, rule)
            for rule in scheduler.rules_map[scheduler.env.req_asil[task]]
        ),
        default=float("inf"),
    )


def _pressure_safe_candidate(
    scheduler,
    task,
    allocations,
    remaining,
    memory_lower_bounds,
):
    """Return the first cost-ordered scheme passing the future-memory check.

    Stable sorting preserves the environment's fixed option enumeration for
    exact cost ties. Memory utilization remains the first ECU-selection key
    within each option; it is not a secondary complete-scheme objective.
    """
    env = scheduler.env
    used_before = _memory_used(scheduler, allocations)
    future_lower_bound = sum(
        memory_lower_bounds[other] for other in remaining if other != task
    )
    attempted = 0
    lower_bound_rejections = 0
    rules = sorted(
        scheduler.rules_map[env.req_asil[task]],
        key=lambda rule: scheduler._scheme_cost(task, rule),
    )
    for rule in rules:
        attempted += 1
        candidate, _ = _build_bundle(
            scheduler,
            task,
            rule,
            allocations,
            mode="storage",
            collect_blocked=False,
        )
        if candidate is None:
            continue
        used_after = dict(used_before)
        for asil, node in zip(candidate["rule"], candidate["p"]):
            used_after[node] += env.task_mem[task][asil]
        remaining_capacity = sum(
            scheduler._n_mem[node] - used_after[node] for node in env.nodes
        )
        if future_lower_bound > remaining_capacity + EPS:
            lower_bound_rejections += 1
            continue
        return candidate, attempted, lower_bound_rejections
    return None, attempted, lower_bound_rejections


def _initial_cost_schedule(scheduler, order_mode="rank_u"):
    """Choose low-cost complete schemes under one phase-1 task order."""
    supported = {
        "rank_u",
        "blc_wcrt_proxy",
        "scarcity_static",
        "scarcity_dynamic",
        "pressure_safe",
    }
    if order_mode not in supported:
        raise ValueError(f"unsupported phase-1 order: {order_mode}")

    allocations = {}
    attempted = 0
    ranking_evaluations = 0
    lower_bound_rejections = 0
    selected_order = []
    remaining = set(scheduler.env.tasks)
    memory_lower_bounds = None

    if order_mode in {"rank_u", "pressure_safe"}:
        fixed_order = sorted(
            scheduler.env.tasks,
            key=lambda task: (
                -scheduler.rank_u[task],
                scheduler._task_index[task],
            ),
        )
        if order_mode == "pressure_safe":
            memory_lower_bounds = {
                task: _minimum_task_memory(scheduler, task)
                for task in scheduler.env.tasks
            }
    elif order_mode == "blc_wcrt_proxy":
        scores = _blc_wcrt_scores(scheduler)
        fixed_order = sorted(
            scheduler.env.tasks,
            key=lambda task: (
                -scores[task],
                -scheduler.rank_u[task],
                scheduler._task_index[task],
            ),
        )
    elif order_mode == "scarcity_static":
        probes = {}
        for task in scheduler.env.tasks:
            key, _, count = _scarcity_probe(scheduler, task, {})
            probes[task] = key
            attempted += count
            ranking_evaluations += 1
        fixed_order = sorted(scheduler.env.tasks, key=lambda task: probes[task])
    else:
        fixed_order = None

    while remaining:
        chosen_candidate = None
        if order_mode == "scarcity_dynamic":
            probes = {}
            for task in remaining:
                key, candidates, count = _scarcity_probe(
                    scheduler, task, allocations
                )
                probes[task] = (key, candidates)
                attempted += count
                ranking_evaluations += 1
            task = min(remaining, key=lambda item: probes[item][0])
            candidates = probes[task][1]
            if candidates:
                chosen_candidate = candidates[0]
        else:
            task = fixed_order[len(selected_order)]

        if order_mode == "pressure_safe":
            chosen_candidate, count, rejected = _pressure_safe_candidate(
                scheduler,
                task,
                allocations,
                remaining,
                memory_lower_bounds,
            )
            attempted += count
            lower_bound_rejections += rejected

        if chosen_candidate is None and order_mode != "pressure_safe":
            rules = sorted(
                scheduler.rules_map[scheduler.env.req_asil[task]],
                key=lambda rule: _rule_key(scheduler, task, rule),
            )
            for rule in rules:
                attempted += 1
                candidate, _ = _build_bundle(
                    scheduler,
                    task,
                    rule,
                    allocations,
                    collect_blocked=False,
                )
                if candidate is not None:
                    chosen_candidate = candidate
                    break

        if chosen_candidate is None:
            return None, {
                "status": "CONSTRUCTION_FAIL",
                "order_mode": order_mode,
                "selected_order": selected_order,
                "schemes_attempted": attempted,
                "ranking_evaluations": ranking_evaluations,
                "lower_bound_rejections": lower_bound_rejections,
            }
        allocations[task] = chosen_candidate
        selected_order.append(task)
        remaining.remove(task)

    return allocations, {
        "status": "OK",
        "order_mode": order_mode,
        "selected_order": selected_order,
        "schemes_attempted": attempted,
        "ranking_evaluations": ranking_evaluations,
        "lower_bound_rejections": lower_bound_rejections,
    }


def _evaluate_replacement(scheduler, allocations, task, candidate):
    trial_alloc = dict(allocations)
    trial_alloc[task] = candidate
    return trial_alloc, _evaluate(scheduler, trial_alloc)


def _repair_reliability(scheduler, allocations, r_req):
    """Use complete scheme changes to raise reliability with low cost impact."""
    current_alloc = dict(allocations)
    current = _evaluate(scheduler, current_alloc)
    if current is None:
        return current_alloc, None, {"moves": 0, "candidates": 0}

    target_log = math.log(r_req)
    current_log = current["reliability_log"]
    moves = 0
    candidates_checked = 0
    while current_log < target_log - 1e-15:
        best = None
        used_memory = _memory_used(scheduler, current_alloc)
        for task in scheduler.env.tasks:
            old = current_alloc[task]
            old_cost = _cost(scheduler, {task: old})
            released_memory = _memory_after_releasing(
                scheduler,
                current_alloc,
                used_memory,
                (task,),
            )
            for rule in scheduler.rules_map[scheduler.env.req_asil[task]]:
                candidate, _ = _build_bundle(
                    scheduler,
                    task,
                    rule,
                    current_alloc,
                    released=(task,),
                    used_memory=released_memory,
                    collect_blocked=False,
                )
                candidates_checked += 1
                if candidate is None:
                    continue
                if (candidate["rule"], candidate["p"]) == (old["rule"], old["p"]):
                    continue
                reliability_ratio = candidate["r_val"] / max(
                    old["r_val"], 1e-300
                )
                if reliability_ratio <= 1.0 + 1e-15:
                    continue
                trial_log = _replacement_reliability_log(
                    current_log,
                    current_alloc,
                    {task: candidate},
                    threshold_log=target_log - 1e-15,
                )
                delta_cost = _cost(scheduler, {task: candidate}) - old_cost
                reaches = trial_log >= target_log - 1e-15
                if reaches:
                    key = (
                        0,
                        delta_cost,
                        -reliability_ratio,
                        scheduler._task_index[task],
                    )
                elif delta_cost <= EPS:
                    key = (
                        1,
                        -reliability_ratio,
                        delta_cost,
                        scheduler._task_index[task],
                    )
                else:
                    benefit = (reliability_ratio - 1.0) / delta_cost
                    key = (
                        2,
                        -benefit,
                        delta_cost,
                        -reliability_ratio,
                        scheduler._task_index[task],
                    )
                if best is None or key < best[0]:
                    best = (key, task, candidate, trial_log)
        if best is None:
            break
        _, task, candidate, current_log = best
        current_alloc[task] = candidate
        current_log = _reliability_log_with_replacements(current_alloc, {})
        moves += 1

    current = _evaluate(scheduler, current_alloc)

    return current_alloc, current, {
        "moves": moves,
        "candidates": candidates_checked,
        "target_met": current is not None and current["reliability"] >= r_req - 1e-15,
    }


def _minimum_injective_assignment(cost_matrix):
    """Return the exact minimum-cost injective row-to-column assignment.

    This is the rectangular Hungarian algorithm for a matrix with no more
    rows than columns. Non-finite entries represent forbidden assignments.
    """
    row_count = len(cost_matrix)
    if row_count == 0:
        return 0.0, ()
    column_count = len(cost_matrix[0])
    if row_count > column_count or any(
        len(row) != column_count for row in cost_matrix
    ):
        return None

    row_potential = [0.0] * (row_count + 1)
    column_potential = [0.0] * (column_count + 1)
    matched_row = [0] * (column_count + 1)
    predecessor = [0] * (column_count + 1)

    for row in range(1, row_count + 1):
        matched_row[0] = row
        minimum_slack = [float("inf")] * (column_count + 1)
        visited = [False] * (column_count + 1)
        column = 0
        while True:
            visited[column] = True
            active_row = matched_row[column]
            delta = float("inf")
            next_column = 0
            for candidate in range(1, column_count + 1):
                if visited[candidate]:
                    continue
                cost = cost_matrix[active_row - 1][candidate - 1]
                if math.isfinite(cost):
                    reduced = (
                        cost
                        - row_potential[active_row]
                        - column_potential[candidate]
                    )
                    if reduced < minimum_slack[candidate]:
                        minimum_slack[candidate] = reduced
                        predecessor[candidate] = column
                if minimum_slack[candidate] < delta:
                    delta = minimum_slack[candidate]
                    next_column = candidate
            if not math.isfinite(delta):
                return None
            for candidate in range(column_count + 1):
                if visited[candidate]:
                    row_potential[matched_row[candidate]] += delta
                    column_potential[candidate] -= delta
                else:
                    minimum_slack[candidate] -= delta
            column = next_column
            if matched_row[column] == 0:
                break
        while True:
            previous = predecessor[column]
            matched_row[column] = matched_row[previous]
            column = previous
            if column == 0:
                break

    assignment = [-1] * row_count
    for column in range(1, column_count + 1):
        if matched_row[column] != 0:
            assignment[matched_row[column] - 1] = column - 1
    if any(column < 0 for column in assignment):
        return None
    cost = sum(
        cost_matrix[row][column]
        for row, column in enumerate(assignment)
    )
    return cost, tuple(assignment)


def _minimum_injective_assignment_cost(cost_matrix):
    """Return only the cost of an exact injective assignment."""
    result = _minimum_injective_assignment(cost_matrix)
    return None if result is None else result[0]


def _task_reliability_upper_bound(scheduler, task):
    """Compute the exact relaxed reliability maximum by linear assignment."""
    best = 0.0
    env = scheduler.env
    nodes = tuple(env.nodes)
    for rule in scheduler.rules_map[env.req_asil[task]]:
        costs = []
        for asil in rule:
            row = []
            for node in nodes:
                if scheduler._n_asil_val[node] < env.asil_val[asil]:
                    row.append(float("inf"))
                    continue
                wcet = env.base_wcet[task][f"L_{asil}"][node]
                failure_probability = 1.0 - math.exp(
                    -scheduler._n_lambda[node] * wcet
                )
                row.append(math.log(max(failure_probability, 1e-300)))
            costs.append(row)
        best_failure_log = _minimum_injective_assignment_cost(costs)
        if best_failure_log is not None:
            best = max(best, 1.0 - math.exp(best_failure_log))
    return best


def _equal_share_reliability_requirement(
    r_req,
    task_count,
    processed_reliability,
    remaining_tasks,
):
    """Return the equal-share reliability requirement for the current task."""
    reserved = r_req ** (1.0 / task_count)
    return r_req / (
        max(processed_reliability, 1e-300)
        * reserved ** remaining_tasks
    )


def _migrate_for_response_time(scheduler, allocations, r_req, rt_req):
    """Migrate complete schemes under dynamically updated FRA quotas."""
    current_alloc = dict(allocations)
    current = _evaluate(scheduler, current_alloc)
    if current is None:
        return current_alloc, None, {"moves": 0, "candidates": 0}

    order = sorted(
        scheduler.env.tasks,
        key=lambda task: (
            -scheduler.rank_u[task],
            scheduler._task_index[task],
        ),
    )
    quotas = {}
    processed_reliability = 1.0
    moves = 0
    candidates_checked = 0
    for index, task in enumerate(order):
        quota = _equal_share_reliability_requirement(
            r_req,
            len(order),
            processed_reliability,
            len(order) - index - 1,
        )
        quotas[task] = quota
        old = current_alloc[task]
        candidates_checked += 1
        candidate = _best_time_bundle(
            scheduler, task, old["rule"], current_alloc, quota
        )
        candidates = [] if candidate is None else [candidate]

        best = None
        for candidate in candidates:
            trial_alloc, trial = _evaluate_replacement(
                scheduler, current_alloc, task, candidate
            )
            if trial is None or trial["reliability"] < r_req - 1e-15:
                continue
            if trial["wcrt"] > current["wcrt"] + 1e-9:
                continue
            if (
                trial["task_aft"][task]
                >= current["task_aft"][task] - 1e-9
                and trial["wcrt"] >= current["wcrt"] - 1e-9
            ):
                continue
            key = (
                trial["task_aft"][task],
                trial["wcrt"],
                -trial["reliability_log"],
                candidate["p"],
            )
            if best is None or key < best[0]:
                best = (key, trial_alloc, trial)
        if best is not None:
            _, current_alloc, current = best
            moves += 1
        processed_reliability *= current_alloc[task]["r_val"]

    return current_alloc, current, {
        "moves": moves,
        "candidates": candidates_checked,
        "target_met": current is not None and current["wcrt"] <= rt_req + 1e-9,
        "quotas": quotas,
    }


def _task_pair_scope(scheduler, allocations, blocked_by_task=None):
    """Build pairs from memory rejections, optionally reusing a final scan."""
    pairs = set()
    used_memory = _memory_used(scheduler, allocations)
    owners_by_node = {node: set() for node in scheduler.env.nodes}
    for owner, item in allocations.items():
        for node in item["p"]:
            owners_by_node[node].add(owner)
    for task in scheduler.env.tasks:
        if blocked_by_task is not None:
            for node in blocked_by_task.get(task, ()):
                for owner in owners_by_node[node]:
                    if owner != task:
                        pairs.add(tuple(sorted(
                            (task, owner),
                            key=lambda item: scheduler._task_index[item],
                        )))
            continue
        old_cost = _cost(scheduler, {task: allocations[task]})
        released_memory = _memory_after_releasing(
            scheduler,
            allocations,
            used_memory,
            (task,),
        )
        for rule in scheduler.rules_map[scheduler.env.req_asil[task]]:
            if scheduler._scheme_cost(task, rule) >= old_cost - EPS:
                continue
            _, blocked_nodes = _build_bundle(
                scheduler,
                task,
                rule,
                allocations,
                released=(task,),
                used_memory=released_memory,
                collect_blocked=True,
            )
            for node in blocked_nodes:
                for owner in owners_by_node[node]:
                    if owner != task:
                        pairs.add(tuple(sorted(
                            (task, owner),
                            key=lambda item: scheduler._task_index[item],
                        )))

    if pairs:
        return pairs

    # A fallback keeps the mechanism defined even when no memory conflict was
    # observed in the current iteration: direct dependencies are the most
    # likely to exchange ECUs without creating a large all-pairs search.
    for task, successors in scheduler.env.dag_succs.items():
        for successor in successors:
            pairs.add(tuple(sorted(
                (task, successor),
                key=lambda item: scheduler._task_index[item],
            )))
    return pairs


def _pair_candidates(
    scheduler,
    allocations,
    task_a,
    task_b,
    mode="reliability",
    used_memory=None,
):
    """Return ordered pair replacements without copying all allocations."""
    old_a = allocations[task_a]
    old_b = allocations[task_b]
    rules_a = [
        (rule, scheduler._scheme_cost(task_a, rule))
        for rule in scheduler.rules_map[scheduler.env.req_asil[task_a]]
    ]
    rules_b = [
        (rule, scheduler._scheme_cost(task_b, rule))
        for rule in scheduler.rules_map[scheduler.env.req_asil[task_b]]
    ]
    old_pair_cost = _cost(scheduler, {task_a: old_a, task_b: old_b})
    base_used = (
        _memory_used(scheduler, allocations)
        if used_memory is None
        else used_memory
    )
    used_memory = _memory_after_releasing(
        scheduler,
        allocations,
        base_used,
        (task_a, task_b),
    )
    results = []
    first_candidates = {}
    for rule_a, cost_a in rules_a:
        for rule_b, cost_b in rules_b:
            if cost_a + cost_b >= old_pair_cost - EPS:
                continue
            for first, second, first_rule, second_rule in (
                (task_a, task_b, rule_a, rule_b),
                (task_b, task_a, rule_b, rule_a),
            ):
                first_key = (first, tuple(first_rule))
                if first_key not in first_candidates:
                    first_candidates[first_key], _ = _build_bundle(
                        scheduler,
                        first,
                        first_rule,
                        allocations,
                        released=(task_a, task_b),
                        mode=mode,
                        used_memory=used_memory,
                        collect_blocked=False,
                    )
                first_candidate = first_candidates[first_key]
                if first_candidate is None:
                    continue
                used_after_first = _memory_after_candidate(
                    scheduler,
                    used_memory,
                    first,
                    first_candidate,
                )
                second_candidate, _ = _build_bundle(
                    scheduler,
                    second,
                    second_rule,
                    allocations,
                    released=(second,),
                    mode=mode,
                    used_memory=used_after_first,
                    collect_blocked=False,
                )
                if second_candidate is None:
                    continue
                if first == task_a:
                    candidate_a, candidate_b = first_candidate, second_candidate
                else:
                    candidate_a, candidate_b = second_candidate, first_candidate
                new_pair_cost = _cost(
                    scheduler,
                    {task_a: candidate_a, task_b: candidate_b},
                )
                results.append((
                    candidate_a,
                    candidate_b,
                    new_pair_cost - old_pair_cost,
                ))
    return results


def _response_pair_scope(scheduler, allocations):
    """Use adjacent pairs on the current response-dominant dependency chain."""
    pairs = set()
    current = _evaluate(scheduler, allocations)
    if current is None or not current["task_aft"]:
        return pairs
    exits = [
        task for task in scheduler.env.tasks
        if not scheduler.env.dag_succs[task]
    ]
    current_task = max(
        exits,
        key=lambda task: current["task_aft"].get(task, 0.0),
    )
    dependency_chain = [current_task]
    while scheduler.env.dag_preds[current_task]:
        predecessor = max(
            scheduler.env.dag_preds[current_task],
            key=lambda pred: (
                current["task_aft"].get(pred, 0.0)
                + scheduler._hier_comm(
                    scheduler.env.dag_succs[pred][current_task],
                    allocations[pred]["p"],
                    allocations[current_task]["p"],
                ),
                scheduler.rank_u[pred],
                -scheduler._task_index[pred],
            ),
        )
        dependency_chain.append(predecessor)
        current_task = predecessor
    dependency_chain.reverse()
    for task_a, task_b in zip(dependency_chain, dependency_chain[1:]):
        pairs.add(tuple(sorted(
            (task_a, task_b), key=lambda x: scheduler._task_index[x]
        )))
    return pairs


def _response_pair_candidates(
    scheduler,
    allocations,
    task_a,
    task_b,
    used_memory=None,
):
    """Migrate two complete schemes while keeping their ASIL rules fixed."""
    rules_a = (allocations[task_a]["rule"],)
    rules_b = (allocations[task_b]["rule"],)
    base_used = (
        _memory_used(scheduler, allocations)
        if used_memory is None
        else used_memory
    )
    used_memory = _memory_after_releasing(
        scheduler,
        allocations,
        base_used,
        (task_a, task_b),
    )
    results = []
    for rule_a in rules_a:
        for rule_b in rules_b:
            for first, second, first_rule, second_rule in (
                (task_a, task_b, rule_a, rule_b),
                (task_b, task_a, rule_b, rule_a),
            ):
                first_candidate, _ = _build_bundle(
                    scheduler,
                    first,
                    first_rule,
                    allocations,
                    released=(task_a, task_b),
                    mode="time",
                    used_memory=used_memory,
                    collect_blocked=False,
                )
                if first_candidate is None:
                    continue
                used_after_first = _memory_after_candidate(
                    scheduler,
                    used_memory,
                    first,
                    first_candidate,
                )
                second_candidate, _ = _build_bundle(
                    scheduler,
                    second,
                    second_rule,
                    allocations,
                    released=(second,),
                    mode="time",
                    used_memory=used_after_first,
                    collect_blocked=False,
                )
                if second_candidate is None:
                    continue
                if first == task_a:
                    candidate_a, candidate_b = first_candidate, second_candidate
                else:
                    candidate_a, candidate_b = second_candidate, first_candidate
                results.append((candidate_a, candidate_b))
    return results


def _repair_response_time_by_pairs(scheduler, allocations, r_req, rt_req):
    """Use response-dominant scheme pairs until no response-time gain remains."""
    current_alloc = dict(allocations)
    current = _evaluate(scheduler, current_alloc)
    accepted = 0
    pairs_considered = 0
    candidates_checked = 0
    rounds = 0
    while current is not None:
        best = None
        used_memory = _memory_used(scheduler, current_alloc)
        for task_a, task_b in sorted(
            _response_pair_scope(scheduler, current_alloc)
        ):
            pairs_considered += 1
            for candidate_a, candidate_b in _response_pair_candidates(
                scheduler,
                current_alloc,
                task_a,
                task_b,
                used_memory=used_memory,
            ):
                candidates_checked += 1
                trial_alloc = dict(current_alloc)
                trial_alloc[task_a] = candidate_a
                trial_alloc[task_b] = candidate_b
                trial = _evaluate(scheduler, trial_alloc)
                if trial is None or trial["reliability"] < r_req - 1e-15:
                    continue
                if trial["wcrt"] >= current["wcrt"] - 1e-9:
                    continue
                trial_cost = _cost(scheduler, trial_alloc)
                key = (trial["wcrt"], trial_cost, -trial["reliability_log"], task_a, task_b)
                if best is None or key < best[0]:
                    best = (key, trial_alloc, trial)
        if best is None:
            break
        _, current_alloc, current = best
        accepted += 1
        rounds += 1
    return current_alloc, current, {
        "accepted_moves": accepted,
        "pairs_considered": pairs_considered,
        "candidates": candidates_checked,
        "rounds": rounds,
        "target_met": current is not None and current["wcrt"] <= rt_req + 1e-9,
    }


def _repair_cost_by_single_scheme(
    scheduler, allocations, r_req, rt_req=None, final_blocked_by_task=None
):
    """Reduce single-task cost and optionally retain the terminating scan."""
    current_alloc = dict(allocations)
    current = _evaluate(scheduler, current_alloc)
    moves = 0
    checked = 0
    feasible_log = math.log(max(r_req - 1e-15, 1e-300))
    if final_blocked_by_task is not None:
        final_blocked_by_task.clear()
    while current is not None:
        best = None
        best_delta = float("-inf")
        round_blocked = {} if final_blocked_by_task is not None else None
        used_memory = _memory_used(scheduler, current_alloc)
        for task in scheduler.env.tasks:
            old = current_alloc[task]
            old_cost = _cost(scheduler, {task: old})
            released_memory = _memory_after_releasing(
                scheduler,
                current_alloc,
                used_memory,
                (task,),
            )
            for rule in scheduler.rules_map[scheduler.env.req_asil[task]]:
                if scheduler._scheme_cost(task, rule) >= old_cost - EPS:
                    continue
                candidate, blocked_nodes = _build_bundle(
                    scheduler,
                    task,
                    rule,
                    current_alloc,
                    released=(task,),
                    used_memory=released_memory,
                    collect_blocked=round_blocked is not None,
                )
                if round_blocked is not None:
                    round_blocked.setdefault(task, set()).update(blocked_nodes)
                checked += 1
                if candidate is None:
                    continue
                trial_log = _replacement_reliability_log(
                    current["reliability_log"],
                    current_alloc,
                    {task: candidate},
                    threshold_log=feasible_log,
                )
                if trial_log < feasible_log:
                    continue
                delta = old_cost - _cost(scheduler, {task: candidate})
                if delta <= EPS:
                    continue
                if delta < best_delta:
                    continue
                trial_alloc, trial = _evaluate_replacement(
                    scheduler, current_alloc, task, candidate
                )
                if trial is None:
                    continue
                if rt_req is not None and trial["wcrt"] > rt_req + 1e-9:
                    continue
                key = (-delta, trial["wcrt"], -trial["reliability_log"], str(task))
                if best is None or key < best[0]:
                    best = (key, task, trial_alloc, trial)
                    best_delta = delta
        if best is None:
            if final_blocked_by_task is not None:
                final_blocked_by_task.update(round_blocked)
            break
        _, task, current_alloc, current = best
        moves += 1
    return current_alloc, current, {"moves": moves, "candidates": checked}


def _repair_cost_by_pairs(
    scheduler, allocations, r_req, rt_req=None, initial_blocked_by_task=None
):
    """Apply failure-reason-guided complete pair exchanges."""
    current_alloc = dict(allocations)
    current = _evaluate(scheduler, current_alloc)
    accepted = 0
    pairs_considered = 0
    candidates_checked = 0
    rounds = 0
    feasible_log = math.log(max(r_req - 1e-15, 1e-300))
    while current is not None:
        pairs = _task_pair_scope(
            scheduler, current_alloc, blocked_by_task=initial_blocked_by_task
        )
        # A retained scan is valid only for the unchanged single-task output.
        initial_blocked_by_task = None
        best = None
        best_delta = None
        current_cost = _cost(scheduler, current_alloc)
        cost_guard = max(
            1e-9,
            math.ulp(max(abs(current_cost), 1.0))
            * max(8, 2 * len(current_alloc)),
        )
        used_memory = _memory_used(scheduler, current_alloc)
        for task_a, task_b in sorted(pairs):
            pairs_considered += 1
            for candidate_a, candidate_b, delta_cost in _pair_candidates(
                scheduler,
                current_alloc,
                task_a,
                task_b,
                mode="reliability",
                used_memory=used_memory,
            ):
                candidates_checked += 1
                replacements = {
                    task_a: candidate_a,
                    task_b: candidate_b,
                }
                trial_log = _replacement_reliability_log(
                    current["reliability_log"],
                    current_alloc,
                    replacements,
                    threshold_log=feasible_log,
                )
                if trial_log < feasible_log:
                    continue
                if delta_cost >= -EPS + cost_guard:
                    continue
                if (
                    best_delta is not None
                    and delta_cost > best_delta + cost_guard
                ):
                    continue
                trial_alloc = dict(current_alloc)
                trial_alloc.update(replacements)
                trial_cost = _cost(scheduler, trial_alloc)
                if trial_cost >= current_cost - EPS:
                    continue
                if best is not None and trial_cost > best[0][0]:
                    continue
                trial = _evaluate(scheduler, trial_alloc)
                if trial is None:
                    continue
                if rt_req is not None and trial["wcrt"] > rt_req + 1e-9:
                    continue
                key = (trial_cost, trial["wcrt"], -trial["reliability_log"], task_a, task_b)
                if best is None or key < best[0]:
                    best = (key, trial_alloc, trial)
                    best_delta = delta_cost
        if best is None:
            break
        _, current_alloc, current = best
        accepted += 1
        rounds += 1
    return current_alloc, current, {
        "accepted_moves": accepted,
        "pairs_considered": pairs_considered,
        "candidates": candidates_checked,
        "rounds": rounds,
    }


def _attach_cost(scheduler, result, allocations):
    if result is None:
        return None
    result = dict(result)
    result["cost"] = _cost(scheduler, allocations)
    result["max_memory_utilization"] = max(
        result["mem_used"][node] / scheduler._n_mem[node]
        for node in scheduler.env.nodes
    ) if scheduler.env.nodes else 0.0
    result["asil_ok"] = all(
        scheduler._n_asil_val[node] >= scheduler.env.asil_val[asil]
        for item in allocations.values()
        for asil, node in zip(item["rule"], item["p"])
    )
    result["mem_ok"] = all(
        result["mem_used"][node] <= scheduler._n_mem[node] + EPS
        for node in scheduler.env.nodes
    )
    return result


def _summarize(scheduler, allocations, result, r_req, rt_req):
    result = _attach_cost(scheduler, result, allocations)
    if result is None:
        return {"status": "FAIL"}
    result["feasible"] = bool(
        result["asil_ok"]
        and result["mem_ok"]
        and result["reliability"] >= r_req - 1e-15
        and result["wcrt"] <= rt_req + 1e-9
    )
    return {
        key: result.get(key)
        for key in (
            "cost", "wcrt", "reliability", "reliability_log",
            "max_memory_utilization", "asil_ok", "mem_ok", "feasible",
        )
    } | {"status": "OK" if result["feasible"] else "INFEASIBLE"}


def _run_once(
    scheduler,
    r_req,
    rt_req,
    gamma,
    phase1_order,
    enable_reliability_repair=True,
    enable_stage1_single_repair=True,
    enable_stage1_pair_repair=True,
    enable_stage2_single_reallocation=True,
    enable_stage2_pair_reallocation=True,
):
    started = time.perf_counter()
    allocations, construction = _initial_cost_schedule(
        scheduler, order_mode=phase1_order
    )
    if allocations is None:
        return {
            "status": "SEARCH_FAIL",
            "failure_stage": "construction",
            "runtime_s": time.perf_counter() - started,
            "phase1_order": phase1_order,
            "RT_req": rt_req,
            "construction": construction,
        }
    initial_alloc = dict(allocations)
    initial = _attach_cost(scheduler, _evaluate(scheduler, initial_alloc), initial_alloc)
    if initial is None:
        return {
            "status": "SEARCH_FAIL",
            "failure_stage": "initial_evaluation",
            "runtime_s": time.perf_counter() - started,
            "phase1_order": phase1_order,
            "RT_req": rt_req,
            "construction": construction,
        }
    reference_rt = initial["wcrt"]
    if rt_req is None:
        rt_req = gamma * reference_rt
    scheduler.RT_req = rt_req
    if enable_reliability_repair:
        reliability_alloc, reliability_result, reliability_stats = (
            _repair_reliability(scheduler, initial_alloc, r_req)
        )
        reliability_result = _attach_cost(
            scheduler, reliability_result, reliability_alloc
        )
    else:
        reliability_alloc = initial_alloc
        reliability_result = initial
        reliability_stats = {
            "enabled": False,
            "moves": 0,
            "candidates": 0,
            "target_met": (
                reliability_result is not None
                and reliability_result["reliability"] >= r_req - 1e-15
            ),
        }
    if (
        reliability_result is None
        or reliability_result["reliability"] < r_req - 1e-15
    ):
        return {
            "status": "SEARCH_FAIL",
            "failure_stage": "reliability_repair",
            "runtime_s": time.perf_counter() - started,
            "phase1_order": phase1_order,
            "gamma": gamma,
            "reference_rt": reference_rt,
            "RT_req": rt_req,
            "construction": construction,
            "initial_cost_schedule": _summarize(
                scheduler, initial_alloc, initial, r_req, rt_req
            ),
            "after_reliability": _summarize(
                scheduler,
                reliability_alloc,
                reliability_result,
                r_req,
                rt_req,
            ),
            "reliability_repair": reliability_stats,
        }
    final_blocked_by_task = (
        {} if enable_stage1_single_repair and enable_stage1_pair_repair else None
    )
    if enable_stage1_single_repair:
        phase1_single_alloc, phase1_single_result, phase1_single_stats = (
            _repair_cost_by_single_scheme(
                scheduler, reliability_alloc, r_req, rt_req=None,
                final_blocked_by_task=final_blocked_by_task,
            )
        )
        phase1_single_result = _attach_cost(
            scheduler, phase1_single_result, phase1_single_alloc
        )
    else:
        phase1_single_alloc = reliability_alloc
        phase1_single_result = reliability_result
        phase1_single_stats = {
            "enabled": False,
            "accepted_moves": 0,
            "candidates": 0,
            "rounds": 0,
        }
    if enable_stage1_pair_repair:
        phase1_alloc, phase1_result, phase1_pair_stats = (
            _repair_cost_by_pairs(
                scheduler,
                phase1_single_alloc,
                r_req,
                rt_req=None,
                initial_blocked_by_task=final_blocked_by_task,
            )
        )
        phase1_result = _attach_cost(
            scheduler,
            phase1_result,
            phase1_alloc,
        )
    else:
        phase1_alloc = phase1_single_alloc
        phase1_result = phase1_single_result
        phase1_pair_stats = {
            "enabled": False,
            "accepted_moves": 0,
            "pairs_considered": 0,
            "candidates": 0,
            "rounds": 0,
        }

    if enable_stage2_single_reallocation:
        phase2_single_alloc, phase2_single_result, phase2_single_stats = (
            _migrate_for_response_time(scheduler, phase1_alloc, r_req, rt_req)
        )
        phase2_single_result = _attach_cost(
            scheduler, phase2_single_result, phase2_single_alloc
        )
    else:
        phase2_single_alloc = phase1_alloc
        phase2_single_result = phase1_result
        phase2_single_stats = {
            "enabled": False,
            "moves": 0,
            "candidates": 0,
            "target_met": (
                phase2_single_result is not None
                and phase2_single_result["wcrt"] <= rt_req + 1e-9
            ),
            "quotas": {},
        }
    if enable_stage2_pair_reallocation:
        final_alloc, final_result, phase2_pair_stats = (
            _repair_response_time_by_pairs(
                scheduler,
                phase2_single_alloc,
                r_req,
                rt_req,
            )
        )
        final_result = _attach_cost(
            scheduler,
            final_result,
            final_alloc,
        )
    else:
        final_alloc = phase2_single_alloc
        final_result = phase2_single_result
        phase2_pair_stats = {
            "enabled": False,
            "accepted_moves": 0,
            "pairs_considered": 0,
            "candidates": 0,
            "rounds": 0,
        }
    runtime_s = time.perf_counter() - started
    final_summary = _summarize(
        scheduler, final_alloc, final_result, r_req, rt_req
    )
    return {
        "status": "OK" if final_summary["status"] == "OK" else "SEARCH_FAIL",
        "failure_stage": (
            None if final_summary["status"] == "OK" else "final_constraints"
        ),
        "runtime_s": runtime_s,
        "phase1_order": phase1_order,
        "mechanism_config": {
            "memory_awareness": _memory_awareness_enabled(scheduler),
            "memory_prioritization": _memory_prioritization_enabled(
                scheduler
            ),
            "reliability_repair": bool(enable_reliability_repair),
            "stage1_single_repair": bool(enable_stage1_single_repair),
            "stage1_pair_repair": bool(enable_stage1_pair_repair),
            "stage2_single_reallocation": bool(
                enable_stage2_single_reallocation
            ),
            "stage2_pair_reallocation": bool(
                enable_stage2_pair_reallocation
            ),
        },
        "gamma": gamma,
        "reference_rt": reference_rt,
        "RT_req": rt_req,
        "construction": construction,
        "initial_cost_schedule": _summarize(scheduler, initial_alloc, initial, r_req, rt_req),
        "after_reliability": _summarize(scheduler, reliability_alloc, reliability_result, r_req, rt_req),
        "phase1_single_scheme": _summarize(
            scheduler, phase1_single_alloc, phase1_single_result, r_req, rt_req
        ),
        "phase1_after_pairs": _summarize(
            scheduler, phase1_alloc, phase1_result, r_req, rt_req
        ),
        "phase2_single_migration": _summarize(
            scheduler, phase2_single_alloc, phase2_single_result, r_req, rt_req
        ),
        "final": final_summary,
        "reliability_repair": reliability_stats,
        "phase1_single_scheme_repair": phase1_single_stats,
        "phase1_pair_repair": phase1_pair_stats,
        "phase2_single_migration_stats": phase2_single_stats,
        "phase2_pair_migration": phase2_pair_stats,
    }


def run_ttsa(
    env,
    r_req,
    rt_req=None,
    gamma=1.0,
    phase1_order="rank_u",
    enable_fallback=True,
    enable_memory_awareness=True,
    enable_memory_prioritization=True,
    enable_reliability_repair=True,
    enable_stage1_single_repair=True,
    enable_stage1_pair_repair=True,
    enable_stage2_single_reallocation=True,
    enable_stage2_pair_reallocation=True,
):
    """Run TTSA with optional, backward-compatible mechanism ablations."""
    started = time.perf_counter()
    scheduler = MasterScheduler(
        deepcopy(env),
        r_req,
        float("inf") if rt_req is None else rt_req,
        weights=WEIGHTS,
    )
    scheduler._ttsa_memory_awareness = bool(enable_memory_awareness)
    scheduler._ttsa_memory_prioritization = bool(
        enable_memory_prioritization
    )
    task_reliability_max = {
        task: _task_reliability_upper_bound(scheduler, task)
        for task in scheduler.env.tasks
    }
    system_reliability_max = math.prod(task_reliability_max.values())
    reliability_certificate = {
        "task_max": task_reliability_max,
        "system_max": system_reliability_max,
        "requirement": r_req,
    }
    if system_reliability_max < r_req - 1e-15:
        return {
            "status": "RELIABILITY_IMPOSSIBLE",
            "failure_stage": "relaxed_reliability",
            "runtime_s": time.perf_counter() - started,
            "phase1_order": phase1_order,
            "fallback_used": False,
            "reliability_certificate": reliability_certificate,
        }

    primary = _run_once(
        scheduler,
        r_req,
        rt_req,
        gamma,
        phase1_order,
        enable_reliability_repair=enable_reliability_repair,
        enable_stage1_single_repair=enable_stage1_single_repair,
        enable_stage1_pair_repair=enable_stage1_pair_repair,
        enable_stage2_single_reallocation=(
            enable_stage2_single_reallocation
        ),
        enable_stage2_pair_reallocation=(
            enable_stage2_pair_reallocation
        ),
    )
    primary_runtime = primary.get("runtime_s", 0.0)
    primary["reliability_certificate"] = reliability_certificate
    primary["fallback_used"] = False
    primary["attempts"] = [
        {
            "order": phase1_order,
            "status": primary["status"],
            "failure_stage": primary.get("failure_stage"),
            "runtime_s": primary_runtime,
        }
    ]
    if (
        primary["status"] == "OK"
        or not enable_fallback
        or phase1_order == "pressure_safe"
    ):
        primary["runtime_s"] = time.perf_counter() - started
        return primary

    fallback_rt_req = primary.get("RT_req", rt_req)
    fallback_scheduler = MasterScheduler(
        deepcopy(env),
        r_req,
        float("inf") if fallback_rt_req is None else fallback_rt_req,
        weights=WEIGHTS,
    )
    fallback_scheduler._ttsa_memory_awareness = bool(
        enable_memory_awareness
    )
    fallback_scheduler._ttsa_memory_prioritization = bool(
        enable_memory_prioritization
    )
    fallback = _run_once(
        fallback_scheduler,
        r_req,
        fallback_rt_req,
        gamma,
        "pressure_safe",
        enable_reliability_repair=enable_reliability_repair,
        enable_stage1_single_repair=enable_stage1_single_repair,
        enable_stage1_pair_repair=enable_stage1_pair_repair,
        enable_stage2_single_reallocation=(
            enable_stage2_single_reallocation
        ),
        enable_stage2_pair_reallocation=(
            enable_stage2_pair_reallocation
        ),
    )
    fallback_runtime = fallback.get("runtime_s", 0.0)
    fallback["runtime_s"] = time.perf_counter() - started
    fallback["primary_order"] = phase1_order
    fallback["fallback_used"] = True
    fallback["reliability_certificate"] = reliability_certificate
    fallback["attempts"] = primary["attempts"] + [
        {
            "order": "pressure_safe",
            "status": fallback["status"],
            "failure_stage": fallback.get("failure_stage"),
            "runtime_s": fallback_runtime,
        }
    ]
    return fallback
