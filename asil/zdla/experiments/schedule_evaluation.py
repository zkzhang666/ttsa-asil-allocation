"""Schedule evaluation shared by the manuscript TTSA implementation.

The evaluator rebuilds a nonpreemptive rank-ordered list schedule for a fixed
set of complete task schemes.  It intentionally uses append-only ECU clocks:
each subtask starts after both its DAG predecessors and the higher-ranked work
already assigned to its target ECU have completed.
"""

from __future__ import annotations

import math


EPS = 1e-12


def evaluate_rank_order_schedule(scheduler, allocations):
    """Evaluate fixed complete-task allocations under the manuscript model."""
    env = scheduler.env
    if set(allocations) != set(env.tasks):
        return None

    mem_used = {node: 0.0 for node in env.nodes}
    reliability_log = 0.0
    for task, item in allocations.items():
        if len(set(item["p"])) != len(item["p"]):
            return None
        for asil, node in zip(item["rule"], item["p"]):
            if scheduler._n_asil_val[node] < env.asil_val[asil]:
                return None
            mem_used[node] += env.task_mem[task][asil]
            if mem_used[node] > scheduler._n_mem[node] + EPS:
                return None
        reliability_log += math.log(max(item["r_val"], 1e-300))

    node_time = {node: 0.0 for node in env.nodes}
    task_ast = {}
    task_aft = {}
    order = sorted(env.tasks, key=lambda task: scheduler.rank_u[task], reverse=True)
    for task in order:
        item = allocations[task]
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
                    item["p"],
                    "DARA",
                ),
            )

        starts = []
        finishes = []
        for asil, node in zip(item["rule"], item["p"]):
            start = max(ready, node_time[node])
            finish = start + env.base_wcet[task][f"L_{asil}"][node]
            starts.append(start)
            finishes.append(finish)
            node_time[node] = finish
        task_ast[task] = min(starts)
        task_aft[task] = scheduler._release_finish(finishes)

    return {
        "wcrt": max(task_aft.values()) if task_aft else 0.0,
        "reliability": math.exp(reliability_log),
        "reliability_log": reliability_log,
        "task_ast": task_ast,
        "task_aft": task_aft,
        "mem_used": mem_used,
    }
