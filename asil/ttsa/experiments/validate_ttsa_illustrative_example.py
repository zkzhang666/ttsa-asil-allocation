#!/usr/bin/env python3
"""Validate the numerical example used by the two TTSA mechanism figures."""

import math


CAPACITY = {"E1": 6.0, "E2": 6.0, "E3": 7.0, "E4": 6.0}
FAILURE_RATE = {"E1": 9e-5, "E2": 2e-5, "E3": 1e-5, "E4": 8e-5}
MEMORY = {
    "T1": {"A": 2.0, "C": 3.0, "D": 4.0},
    "T2": {"A": 2.0, "C": 4.0, "D": 5.0},
    "T3": {"D": 4.0},
}
COST = {
    "T1": {"A": 5.0, "C": 11.0, "D": 13.0},
    "T2": {"A": 4.0, "C": 9.0, "D": 12.0},
    "T3": {"D": 10.0},
}

# Only entries used in the illustrated allocations are needed here.
WCET = {
    ("T1", "C", "E1"): 350.0,
    ("T1", "A", "E4"): 400.0,
    ("T1", "D", "E1"): 300.0,
    ("T1", "D", "E3"): 500.0,
    ("T1", "D", "E4"): 800.0,
    ("T2", "D", "E3"): 700.0,
    ("T2", "C", "E1"): 600.0,
    ("T2", "C", "E3"): 300.0,
    ("T2", "A", "E4"): 500.0,
    ("T3", "D", "E2"): 400.0,
}

R_REQ = 0.9600
COMMUNICATION = 100.0

CURRENT = {
    "T1": (("C", "E1"), ("A", "E4")),
    "T2": (("D", "E3"),),
    "T3": (("D", "E2"),),
}
SINGLE_T1 = {
    "T1": (("D", "E1"),),
    "T2": CURRENT["T2"],
    "T3": CURRENT["T3"],
}
STAGE1_JOINT = {
    "T1": (("D", "E3"),),
    "T2": (("C", "E1"), ("A", "E4")),
    "T3": CURRENT["T3"],
}
STAGE2_JOINT = {
    "T1": (("D", "E1"),),
    "T2": (("C", "E3"), ("A", "E4")),
    "T3": CURRENT["T3"],
}


def task_cost(task, allocation):
    return sum(COST[task][asil] for asil, _ in allocation)


def function_cost(allocation):
    return sum(task_cost(task, scheme) for task, scheme in allocation.items())


def subtask_reliability(task, asil, ecu):
    return math.exp(-FAILURE_RATE[ecu] * WCET[(task, asil, ecu)])


def task_reliability(task, allocation):
    failure_probability = math.prod(
        1.0 - subtask_reliability(task, asil, ecu)
        for asil, ecu in allocation
    )
    return 1.0 - failure_probability


def function_reliability(allocation):
    return math.prod(
        task_reliability(task, scheme)
        for task, scheme in allocation.items()
    )


def memory_used(allocation):
    used = {ecu: 0.0 for ecu in CAPACITY}
    for task, scheme in allocation.items():
        ecus = [ecu for _, ecu in scheme]
        assert len(ecus) == len(set(ecus)), task
        for asil, ecu in scheme:
            used[ecu] += MEMORY[task][asil]
    return used


def assert_memory_feasible(allocation):
    used = memory_used(allocation)
    assert all(used[ecu] <= CAPACITY[ecu] + 1e-12 for ecu in CAPACITY)
    return used


def chain_schedule(allocation):
    """Schedule T1 -> T2 -> T3 with a 100-us intertask WCRT."""
    completion = 0.0
    rows = []
    for index, task in enumerate(("T1", "T2", "T3")):
        ready = completion + (COMMUNICATION if index else 0.0)
        finishes = []
        for asil, ecu in allocation[task]:
            finish = ready + WCET[(task, asil, ecu)]
            rows.append((task, asil, ecu, ready, finish))
            finishes.append(finish)
        completion = max(finishes)
    return completion, rows


def main():
    current_memory = assert_memory_feasible(CURRENT)
    assert_memory_feasible(SINGLE_T1)
    stage1_memory = assert_memory_feasible(STAGE1_JOINT)
    stage2_memory = assert_memory_feasible(STAGE2_JOINT)

    current_pair_cost = task_cost("T1", CURRENT["T1"]) + task_cost("T2", CURRENT["T2"])
    joint_pair_cost = task_cost("T1", STAGE1_JOINT["T1"]) + task_cost("T2", STAGE1_JOINT["T2"])
    assert current_pair_cost == 28.0
    assert joint_pair_cost == 26.0
    assert function_cost(STAGE1_JOINT) == function_cost(STAGE2_JOINT) == 36.0

    current_r = function_reliability(CURRENT)
    single_r = function_reliability(SINGLE_T1)
    stage1_r = function_reliability(STAGE1_JOINT)
    stage2_r = function_reliability(STAGE2_JOINT)
    assert current_r >= R_REQ
    assert single_r < R_REQ
    assert stage1_r >= R_REQ
    assert stage2_r >= R_REQ

    # Releasing T1 leaves T2 on E3: 2 MB is free, below T1-D's 4 MB.
    assert CAPACITY["E3"] - current_memory["E3"] == 2.0
    assert MEMORY["T1"]["D"] == 4.0
    # Before stage 2, the fast cross-placement is blocked in both directions.
    assert CAPACITY["E1"] - stage1_memory["E1"] == 2.0
    assert CAPACITY["E3"] - stage1_memory["E3"] == 3.0
    assert MEMORY["T1"]["D"] == MEMORY["T2"]["C"] == 4.0
    assert stage2_memory == {"E1": 4.0, "E2": 4.0, "E3": 4.0, "E4": 2.0}

    rt_before, rows_before = chain_schedule(STAGE1_JOINT)
    rt_after, rows_after = chain_schedule(STAGE2_JOINT)
    assert rt_before == 1700.0
    assert rt_after == 1400.0

    print(f"Stage 1 pair cost: {current_pair_cost:.0f} -> {joint_pair_cost:.0f} kEUR")
    print(f"Single-task reliability: {single_r:.4f} < {R_REQ:.4f}")
    print(f"Joint Stage 1 reliability: {stage1_r:.4f} >= {R_REQ:.4f}")
    print(f"Stage 2 RT: {rt_before:.0f} -> {rt_after:.0f} us")
    print(f"Stage 2 cost: {function_cost(STAGE2_JOINT):.0f} kEUR")
    print(f"Stage 2 reliability: {stage2_r:.4f} >= {R_REQ:.4f}")
    print("Before rows:", rows_before)
    print("After rows:", rows_after)


if __name__ == "__main__":
    main()
