#!/usr/bin/env python3
"""Exact MILP reference for the current manuscript model.

The model enumerates every complete task scheme (decomposition option plus an
injective ECU placement) and minimizes development cost subject to the same
ASIL, shared-memory, functional-reliability, non-preemptive scheduling, and
response-time requirements used by the manuscript. Scheme variables preserve
the exact cost, memory, and reliability model, while scheduling variables are
aggregated by task and ECU to avoid duplicating inactive candidate jobs.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner import ErdosRenyiDAGEnvironment, MasterScheduler
from experiments.two_stage_scheme_method import (
    WEIGHTS,
    _task_reliability_upper_bound,
    derive_initial_cost_memory_reference_rt,
    run_method,
)


EPS = 1e-6
SOLVER_FEASIBILITY_TOLERANCE = 1e-6
VALIDATION_RELATIVE_SCALE_TOLERANCE = 1e-8
FORMULATION_REVISION = "compact_task_node_linked_v3"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "results" / "milp_reference_pilot.json"
)


def _relaxed_maximum_reliability(env):
    scheduler = MasterScheduler(deepcopy(env), 0.0, float("inf"))
    task_maxima = {
        task: _task_reliability_upper_bound(scheduler, task)
        for task in scheduler.env.tasks
    }
    return math.prod(task_maxima.values()), task_maxima


class MilpTotalTimeLimitExceeded(RuntimeError):
    """Raised when model construction exhausts the end-to-end time budget."""

    def __init__(self, phase, time_limit):
        self.phase = phase
        self.time_limit = time_limit
        super().__init__(
            f"MILP total time limit of {time_limit:g}s exceeded during {phase}"
        )


class MilpModelSizeLimitExceeded(RuntimeError):
    """Raised before an explicitly bounded scheme table grows too large."""

    def __init__(self, limit, observed):
        self.limit = limit
        self.observed = observed
        super().__init__(
            f"complete-scheme limit {limit} exceeded at {observed} schemes"
        )


@dataclass(frozen=True)
class Replica:
    index: int
    asil: str
    node: str
    duration: float


@dataclass(frozen=True)
class CompleteScheme:
    task: str
    index: int
    rule: tuple[str, ...]
    placement: tuple[str, ...]
    cost: float
    reliability: float
    log_reliability: float
    memory_by_node: tuple[tuple[str, float], ...]
    replicas: tuple[Replica, ...]

    def memory(self, node):
        return dict(self.memory_by_node).get(node, 0.0)


def _canonical_equal_asil_placement(rule, placement, node_order):
    """Remove permutations among replicas that have the same ASIL."""
    for asil in set(rule):
        indices = [index for index, value in enumerate(rule) if value == asil]
        ranks = [node_order[placement[index]] for index in indices]
        if ranks != sorted(ranks):
            return False
    return True


def _check_total_deadline(deadline, time_limit, phase):
    if deadline is not None and time.perf_counter() >= deadline:
        raise MilpTotalTimeLimitExceeded(phase, time_limit)


def enumerate_complete_schemes(
    env,
    *,
    max_complete_schemes=None,
    deadline=None,
    total_time_limit=None,
):
    """Enumerate all deployable complete task schemes without truncation."""
    if max_complete_schemes is not None and max_complete_schemes <= 0:
        raise ValueError("max_complete_schemes must be positive or None")
    scheduler = MasterScheduler(
        deepcopy(env),
        0.0,
        float("inf"),
        weights=WEIGHTS,
    )
    nodes = tuple(scheduler.env.nodes)
    node_order = {node: index for index, node in enumerate(nodes)}
    schemes = {}
    complete_scheme_count = 0

    for task in scheduler.env.tasks:
        _check_total_deadline(
            deadline,
            total_time_limit,
            "complete-scheme enumeration",
        )
        task_schemes = []
        for rule in scheduler.rules_map[scheduler.env.req_asil[task]]:
            rule = tuple(rule)
            compatible = []
            for asil in rule:
                compatible.append(tuple(
                    node
                    for node in nodes
                    if scheduler._n_asil_val[node]
                    >= scheduler.env.asil_val[asil]
                ))
            if any(not choices for choices in compatible):
                continue

            for placement_index, placement in enumerate(
                itertools.product(*compatible)
            ):
                if placement_index % 4096 == 0:
                    _check_total_deadline(
                        deadline,
                        total_time_limit,
                        "complete-scheme enumeration",
                    )
                if len(set(placement)) != len(placement):
                    continue
                if not _canonical_equal_asil_placement(
                    rule,
                    placement,
                    node_order,
                ):
                    continue

                reliability = scheduler._task_reliability(
                    task,
                    rule,
                    placement,
                )
                memory = {node: 0.0 for node in nodes}
                replicas = []
                for replica_index, (asil, node) in enumerate(
                    zip(rule, placement)
                ):
                    memory[node] += scheduler.env.task_mem[task][asil]
                    replicas.append(Replica(
                        index=replica_index,
                        asil=asil,
                        node=node,
                        duration=scheduler.env.base_wcet[task][f"L_{asil}"][node],
                    ))
                task_schemes.append(CompleteScheme(
                    task=task,
                    index=len(task_schemes),
                    rule=rule,
                    placement=tuple(placement),
                    cost=scheduler._allocation_cost(task, rule, placement),
                    reliability=reliability,
                    log_reliability=math.log(max(reliability, 1e-300)),
                    memory_by_node=tuple(
                        (node, value) for node, value in memory.items() if value
                    ),
                    replicas=tuple(replicas),
                ))
                complete_scheme_count += 1
                if (
                    max_complete_schemes is not None
                    and complete_scheme_count > max_complete_schemes
                ):
                    raise MilpModelSizeLimitExceeded(
                        max_complete_schemes,
                        complete_scheme_count,
                    )
        if not task_schemes:
            raise ValueError(f"Task {task} has no complete scheme")
        schemes[task] = tuple(task_schemes)
    return scheduler, schemes


def _communication(scheduler, src_scheme, dst_scheme):
    return _communication_for_placements(
        scheduler,
        src_scheme.task,
        dst_scheme.task,
        src_scheme.placement,
        dst_scheme.placement,
    )


def _communication_for_placements(
    scheduler,
    src_task,
    dst_task,
    src_placement,
    dst_placement,
):
    base = scheduler.env.dag_succs[src_task][dst_task]
    return scheduler._hier_comm(
        base,
        src_placement,
        dst_placement,
        "MILP",
    )


def _safe_horizon(
    scheduler,
    schemes,
    *,
    deadline=None,
    total_time_limit=None,
):
    work = 0.0
    for task_schemes in schemes.values():
        _check_total_deadline(
            deadline,
            total_time_limit,
            "safe-horizon construction",
        )
        work += max(
            sum(replica.duration for replica in scheme.replicas)
            for scheme in task_schemes
        )
    communication = 0.0
    for src, successors in scheduler.env.dag_succs.items():
        _check_total_deadline(
            deadline,
            total_time_limit,
            "safe-horizon construction",
        )
        for dst in successors:
            communication += _communication_for_placements(
                scheduler,
                src,
                dst,
                tuple(scheduler.env.nodes),
                tuple(scheduler.env.nodes),
            )
    return max(1.0, work + communication)


def _status_name(status):
    names = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.NUMERIC: "NUMERIC",
    }
    return names.get(status, f"STATUS_{status}")


def validate_solution(scheduler, selected, starts, r_req, rt_req):
    """Recheck a Gurobi incumbent independently of the MILP constraints."""
    env = scheduler.env
    violations = []
    strict_violations = []
    numerical_deviations = []
    memory = {node: 0.0 for node in env.nodes}
    intervals = {node: [] for node in env.nodes}
    task_finish = {}
    reliability_log = 0.0
    total_cost = 0.0
    maximum_violation = {
        "memory_mb": 0.0,
        "overlap_us": 0.0,
        "precedence_us": 0.0,
        "reliability": 0.0,
        "response_time_us": 0.0,
    }
    time_tolerance = max(
        EPS,
        VALIDATION_RELATIVE_SCALE_TOLERANCE * max(1.0, rt_req),
    )

    def record_hard_violation(message):
        violations.append(message)
        strict_violations.append(message)

    def record_scaled_violation(message, excess, tolerance, strict_tolerance):
        if excess > strict_tolerance:
            strict_violations.append(message)
        if excess > tolerance:
            violations.append(message)
        elif excess > strict_tolerance:
            numerical_deviations.append(message)

    if set(selected) != set(env.tasks):
        record_hard_violation("not exactly one selected scheme per task")

    for task, scheme in selected.items():
        if len(set(scheme.placement)) != len(scheme.placement):
            record_hard_violation(f"{task}: repeated ECU")
        total_cost += scheme.cost
        reliability_log += scheme.log_reliability
        finishes = []
        for replica in scheme.replicas:
            key = (task, scheme.index, replica.index)
            start = starts[key]
            finish = start + replica.duration
            finishes.append(finish)
            memory[replica.node] += env.task_mem[task][replica.asil]
            intervals[replica.node].append((start, finish, task, replica.index))
            if (
                scheduler._n_asil_val[replica.node]
                < env.asil_val[replica.asil]
            ):
                record_hard_violation(
                    f"{task}: ASIL violation on {replica.node}"
                )
        task_finish[task] = max(finishes, default=0.0)

    for node, used in memory.items():
        memory_excess = used - scheduler._n_mem[node]
        maximum_violation["memory_mb"] = max(
            maximum_violation["memory_mb"],
            memory_excess,
        )
        memory_tolerance = max(
            EPS,
            VALIDATION_RELATIVE_SCALE_TOLERANCE
            * max(1.0, scheduler._n_mem[node]),
        )
        record_scaled_violation(
            f"{node}: memory exceeds capacity by {memory_excess:.12g} MB",
            memory_excess,
            memory_tolerance,
            EPS,
        )
        ordered = sorted(intervals[node])
        for left, right in zip(ordered, ordered[1:]):
            overlap = left[1] - right[0]
            maximum_violation["overlap_us"] = max(
                maximum_violation["overlap_us"],
                overlap,
            )
            record_scaled_violation(
                f"{node}: overlap {left[2]}[{left[3]}]/"
                f"{right[2]}[{right[3]}] by {overlap:.12g} us",
                overlap,
                time_tolerance,
                EPS,
            )

    for src, successors in env.dag_succs.items():
        for dst in successors:
            comm = _communication(scheduler, selected[src], selected[dst])
            ready = task_finish[src] + comm
            for replica in selected[dst].replicas:
                start = starts[(dst, selected[dst].index, replica.index)]
                precedence_excess = ready - start
                maximum_violation["precedence_us"] = max(
                    maximum_violation["precedence_us"],
                    precedence_excess,
                )
                record_scaled_violation(
                    f"{src}->{dst}: precedence violated by "
                    f"{precedence_excess:.12g} us",
                    precedence_excess,
                    time_tolerance,
                    EPS,
                )

    reliability = math.exp(reliability_log)
    response_time = max(task_finish.values(), default=0.0)
    reliability_shortfall = r_req - reliability
    reliability_log_shortfall = max(
        0.0,
        math.log(r_req) - reliability_log,
    )
    maximum_violation["reliability"] = max(0.0, reliability_shortfall)
    record_scaled_violation(
        "reliability shortfall "
        f"{reliability_shortfall:.12g} ({reliability} < {r_req})",
        reliability_log_shortfall,
        SOLVER_FEASIBILITY_TOLERANCE,
        1e-12,
    )
    response_excess = response_time - rt_req
    maximum_violation["response_time_us"] = max(0.0, response_excess)
    record_scaled_violation(
        f"response time exceeds requirement by {response_excess:.12g} us",
        response_excess,
        time_tolerance,
        EPS,
    )

    return {
        "valid": not violations,
        "strict_valid": not strict_violations,
        "violations": violations,
        "strict_violations": strict_violations,
        "numerical_deviations": numerical_deviations,
        "tolerance": {
            "memory_mb": EPS,
            "time_us": time_tolerance,
            "reliability_log": SOLVER_FEASIBILITY_TOLERANCE,
        },
        "maximum_violation": maximum_violation,
        "cost": total_cost,
        "reliability": reliability,
        "response_time": response_time,
        "memory_used": memory,
        "task_finish": task_finish,
    }


def solve_exact_milp(
    env,
    r_req,
    rt_req,
    *,
    time_limit=300.0,
    threads=1,
    output_flag=False,
    model_path=None,
    log_path=None,
    total_time_limit=None,
    max_complete_schemes=None,
    progress_interval=0.0,
    progress_label=None,
):
    """Solve the exact cost-minimization MILP with compact scheduling state."""
    if not math.isfinite(rt_req) or rt_req <= 0.0:
        raise ValueError("rt_req must be finite and positive")
    if not 0.0 < r_req <= 1.0:
        raise ValueError("r_req must be in (0, 1]")
    if total_time_limit is not None and total_time_limit <= 0.0:
        raise ValueError("total_time_limit must be positive or None")
    if progress_interval < 0.0:
        raise ValueError("progress_interval cannot be negative")

    function_started = time.perf_counter()
    deadline = (
        function_started + total_time_limit
        if total_time_limit is not None
        else None
    )
    scheduler, schemes = enumerate_complete_schemes(
        env,
        max_complete_schemes=max_complete_schemes,
        deadline=deadline,
        total_time_limit=total_time_limit,
    )
    _check_total_deadline(deadline, total_time_limit, "model construction")
    safe_horizon = _safe_horizon(
        scheduler,
        schemes,
        deadline=deadline,
        total_time_limit=total_time_limit,
    )
    big_m = 2.0 * (safe_horizon + rt_req)
    gurobi_env = gp.Env(empty=True)
    gurobi_env.setParam("OutputFlag", int(bool(output_flag)))
    gurobi_env.start()
    model = gp.Model("tits_exact_cost_reference", env=gurobi_env)
    model.Params.OutputFlag = int(bool(output_flag))
    model.Params.Threads = max(1, int(threads))
    model.Params.TimeLimit = float(time_limit)
    model.Params.MIPGap = 0.0
    model.Params.FeasibilityTol = SOLVER_FEASIBILITY_TOLERANCE
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        model.Params.LogFile = str(log_path)

    choose = {}
    for task, task_schemes in schemes.items():
        _check_total_deadline(deadline, total_time_limit, "model construction")
        for scheme in task_schemes:
            y = model.addVar(vtype=GRB.BINARY, name=f"y_{task}_{scheme.index}")
            choose[(task, scheme.index)] = y

    starts = {
        (task, node): model.addVar(
            lb=0.0,
            ub=rt_req,
            vtype=GRB.CONTINUOUS,
            name=f"s_{task}_{node}",
        )
        for task in scheduler.env.tasks
        for node in scheduler.env.nodes
    }
    use_node = {
        (task, node): model.addVar(
            vtype=GRB.BINARY,
            name=f"x_{task}_{node}",
        )
        for task in scheduler.env.tasks
        for node in scheduler.env.nodes
    }
    duration_on_node = {
        (task, node): model.addVar(
            lb=0.0,
            vtype=GRB.CONTINUOUS,
            name=f"p_{task}_{node}",
        )
        for task in scheduler.env.tasks
        for node in scheduler.env.nodes
    }
    schemes_on_node = {}
    for task, task_schemes in schemes.items():
        for node in scheduler.env.nodes:
            _check_total_deadline(
                deadline,
                total_time_limit,
                "model construction",
            )
            schemes_on_node[(task, node)] = [
                scheme
                for scheme in task_schemes
                if node in scheme.placement
            ]

    finish = {
        task: model.addVar(
            lb=0.0,
            ub=rt_req,
            vtype=GRB.CONTINUOUS,
            name=f"f_{task}",
        )
        for task in scheduler.env.tasks
    }
    makespan = model.addVar(
        lb=0.0,
        ub=rt_req,
        vtype=GRB.CONTINUOUS,
        name="response_time",
    )
    model.update()

    for task, task_schemes in schemes.items():
        _check_total_deadline(deadline, total_time_limit, "model construction")
        model.addConstr(
            gp.quicksum(choose[(task, scheme.index)] for scheme in task_schemes)
            == 1,
            name=f"choose_{task}",
        )
        for node in scheduler.env.nodes:
            containing = schemes_on_node[(task, node)]
            start = starts[(task, node)]
            model.addConstr(
                use_node[(task, node)]
                == gp.quicksum(
                    choose[(task, scheme.index)] for scheme in containing
                ),
                name=f"link_use_{task}_{node}",
            )
            model.addConstr(
                duration_on_node[(task, node)]
                == gp.quicksum(
                    next(
                        replica.duration
                        for replica in scheme.replicas
                        if replica.node == node
                    )
                    * choose[(task, scheme.index)]
                    for scheme in containing
                ),
                name=f"link_duration_{task}_{node}",
            )
            model.addConstr(
                start <= rt_req * use_node[(task, node)],
                name=f"activate_{task}_{node}",
            )
            model.addConstr(
                finish[task]
                >= start + duration_on_node[(task, node)],
                name=f"finish_{task}_{node}",
            )
        model.addConstr(makespan >= finish[task], name=f"makespan_{task}")

    # Gurobi owns the completed linear expressions.  This index can be large
    # and is not needed by optimization or independent solution validation.
    del schemes_on_node

    for node in scheduler.env.nodes:
        _check_total_deadline(deadline, total_time_limit, "model construction")
        model.addConstr(
            gp.quicksum(
                scheme.memory(node) * choose[(task, scheme.index)]
                for task, task_schemes in schemes.items()
                for scheme in task_schemes
                if scheme.memory(node)
            )
            <= scheduler._n_mem[node],
            name=f"memory_{node}",
        )

    _check_total_deadline(deadline, total_time_limit, "model construction")
    model.addConstr(
        gp.quicksum(
            scheme.log_reliability * choose[(task, scheme.index)]
            for task, task_schemes in schemes.items()
            for scheme in task_schemes
        )
        >= math.log(r_req),
        name="functional_reliability",
    )
    _check_total_deadline(deadline, total_time_limit, "model construction")

    precedence_constraint_count = 0
    communication_pair_constraint_count = 0
    communication_variables = {}
    for src, successors in scheduler.env.dag_succs.items():
        _check_total_deadline(deadline, total_time_limit, "model construction")
        for dst in successors:
            comm = model.addVar(
                lb=0.0,
                ub=safe_horizon,
                vtype=GRB.CONTINUOUS,
                name=f"comm_{src}_{dst}",
            )
            communication_variables[(src, dst)] = comm
            base = scheduler.env.dag_succs[src][dst]
            for src_node in scheduler.env.nodes:
                for dst_node in scheduler.env.nodes:
                    if src_node == dst_node:
                        continue
                    pair_comm = base * (
                        1.0
                        + scheduler.env.comm_factor.get(
                            (src_node, dst_node),
                            0.0,
                        )
                    )
                    model.addConstr(
                        comm
                        >= pair_comm
                        * (
                            use_node[(src, src_node)]
                            + use_node[(dst, dst_node)]
                            - 1.0
                        ),
                        name=f"comm_pair_{src}_{dst}_{src_node}_{dst_node}",
                    )
                    communication_pair_constraint_count += 1
                    precedence_constraint_count += 1
            for dst_node in scheduler.env.nodes:
                model.addConstr(
                    starts[(dst, dst_node)]
                    >= finish[src] + comm
                    - big_m * (1.0 - use_node[(dst, dst_node)]),
                    name=f"prec_{src}_{dst}_{dst_node}",
                )
                precedence_constraint_count += 1

    order_variable_count = 0
    precedence_order_pairs = 0
    tasks = list(scheduler.env.tasks)
    for left_index, left_task in enumerate(tasks):
        _check_total_deadline(deadline, total_time_limit, "model construction")
        for right_task in tasks[left_index + 1:]:
            if (
                right_task in scheduler.env.dag_succs[left_task]
                or left_task in scheduler.env.dag_succs[right_task]
            ):
                precedence_order_pairs += len(scheduler.env.nodes)
                continue
            for node in scheduler.env.nodes:
                left_start = starts[(left_task, node)]
                right_start = starts[(right_task, node)]
                left_use = use_node[(left_task, node)]
                right_use = use_node[(right_task, node)]
                before = model.addVar(
                    vtype=GRB.BINARY,
                    name=f"o_{node}_{order_variable_count}",
                )
                inactive = 2.0 - left_use - right_use
                model.addConstr(
                    left_start + duration_on_node[(left_task, node)]
                    <= right_start + big_m * (1.0 - before + inactive),
                    name=f"noov_l_{node}_{order_variable_count}",
                )
                model.addConstr(
                    right_start + duration_on_node[(right_task, node)]
                    <= left_start + big_m * (before + inactive),
                    name=f"noov_r_{node}_{order_variable_count}",
                )
                order_variable_count += 1

    model.setObjective(
        gp.quicksum(
            scheme.cost * choose[(task, scheme.index)]
            for task, task_schemes in schemes.items()
            for scheme in task_schemes
        ),
        GRB.MINIMIZE,
    )
    model.update()
    model_stats = {
        "formulation_revision": FORMULATION_REVISION,
        "task_count": len(scheduler.env.tasks),
        "ecu_count": len(scheduler.env.nodes),
        "complete_scheme_count": sum(len(values) for values in schemes.values()),
        "start_variable_count": len(starts),
        "use_variable_count": len(use_node),
        "duration_variable_count": len(duration_on_node),
        "communication_variable_count": len(communication_variables),
        "order_variable_count": order_variable_count,
        "precedence_order_pairs_skipped": precedence_order_pairs,
        "precedence_constraint_count": precedence_constraint_count,
        "communication_pair_constraint_count": (
            communication_pair_constraint_count
        ),
        "variable_count": model.NumVars,
        "constraint_count": model.NumConstrs,
        "nonzero_count": model.NumNZs,
        "safe_horizon": safe_horizon,
        "big_m": big_m,
    }
    del communication_variables
    del duration_on_node
    del finish
    del makespan
    del tasks
    del use_node
    gc.collect()
    if model_path is not None:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        model.write(str(model_path))

    _check_total_deadline(deadline, total_time_limit, "model construction")
    build_runtime = time.perf_counter() - function_started
    if deadline is not None:
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            raise MilpTotalTimeLimitExceeded(
                "model construction",
                total_time_limit,
            )
        model.Params.TimeLimit = min(float(time_limit), remaining)
    started = time.perf_counter()
    last_progress_report = [-float("inf")]

    def report_progress(callback_model, where):
        if where != GRB.Callback.MIP or progress_interval <= 0.0:
            return
        try:
            runtime = callback_model.cbGet(GRB.Callback.RUNTIME)
            if runtime - last_progress_report[0] < progress_interval:
                return
            last_progress_report[0] = runtime
            incumbent = callback_model.cbGet(GRB.Callback.MIP_OBJBST)
            bound = callback_model.cbGet(GRB.Callback.MIP_OBJBND)
            nodes = callback_model.cbGet(GRB.Callback.MIP_NODCNT)
            solutions = callback_model.cbGet(GRB.Callback.MIP_SOLCNT)
            has_incumbent = (
                math.isfinite(incumbent)
                and abs(incumbent) < 0.5 * GRB.INFINITY
            )
            gap = None
            if has_incumbent and math.isfinite(bound):
                gap = abs(incumbent - bound) / max(abs(incumbent), 1e-12)
            label = progress_label or "MILP"
            incumbent_text = f"{incumbent:.6f}" if has_incumbent else "-"
            bound_text = f"{bound:.6f}" if math.isfinite(bound) else "-"
            gap_text = f"{100.0 * gap:.4f}%" if gap is not None else "-"
            print(
                f"[milp-progress] {label} solve={runtime:.0f}s "
                f"nodes={nodes:.0f} solutions={solutions:.0f} "
                f"incumbent={incumbent_text} bound={bound_text} "
                f"gap={gap_text}",
                flush=True,
            )
        except Exception:
            return

    try:
        if progress_interval > 0.0:
            model.optimize(report_progress)
        else:
            model.optimize()
    except Exception:
        model.dispose()
        gurobi_env.dispose()
        raise
    wall_runtime = time.perf_counter() - started
    total_wall_runtime = time.perf_counter() - function_started
    status = _status_name(model.Status)
    has_solution = model.SolCount > 0
    result = {
        "status": status,
        "has_solution": has_solution,
        "optimal": model.Status == GRB.OPTIMAL,
        "runtime_s": model.Runtime,
        "build_runtime_s": build_runtime,
        "wall_runtime_s": wall_runtime,
        "total_wall_runtime_s": total_wall_runtime,
        "solution_count": model.SolCount,
        "node_count": model.NodeCount,
        "objective": model.ObjVal if has_solution else None,
        "best_bound": model.ObjBound if model.Status != GRB.INFEASIBLE else None,
        "mip_gap": model.MIPGap if has_solution else None,
        "model": model_stats,
        "selected_schemes": None,
        "validation": None,
    }
    if not has_solution:
        model.dispose()
        gurobi_env.dispose()
        return result

    try:
        selected = {}
        selected_starts = {}
        selected_records = {}
        for task, task_schemes in schemes.items():
            chosen = max(
                task_schemes,
                key=lambda scheme: choose[(task, scheme.index)].X,
            )
            selected[task] = chosen
            selected_records[task] = {
                "rule": list(chosen.rule),
                "placement": list(chosen.placement),
                "cost": chosen.cost,
                "reliability": chosen.reliability,
                "starts": [],
            }
            for replica in chosen.replicas:
                key = (task, chosen.index, replica.index)
                value = starts[(task, replica.node)].X
                selected_starts[key] = value
                selected_records[task]["starts"].append(value)

        validation = validate_solution(
            scheduler,
            selected,
            selected_starts,
            r_req,
            rt_req,
        )
        result["selected_schemes"] = selected_records
        result["validation"] = validation
        return result
    finally:
        model.dispose()
        gurobi_env.dispose()


def _ttsa_summary(result):
    final = result.get("final") or {}
    return {
        "status": result.get("status"),
        "cost": final.get("cost"),
        "response_time": final.get("wcrt"),
        "reliability": final.get("reliability"),
        "feasible": final.get("feasible", False),
        "runtime_s": result.get("runtime_s"),
        "fallback_used": result.get("fallback_used", False),
    }


def run_pilot(
    task_counts,
    *,
    seed=42,
    rho=0.96,
    gamma=1.0,
    edge_probability=0.9,
    time_limit=120.0,
    threads=1,
    output_flag=False,
    model_dir=None,
):
    rows = []
    for task_count in task_counts:
        env = ErdosRenyiDAGEnvironment(
            task_count=task_count,
            edge_probability=edge_probability,
            seed=seed,
            num_high_ecus=4,
            num_low_ecus=0,
        )
        relaxed_maximum, _ = _relaxed_maximum_reliability(env)
        r_req = rho * relaxed_maximum
        rt_req, reference = derive_initial_cost_memory_reference_rt(env, gamma)
        row = {
            "tasks": task_count,
            "ecus": 4,
            "seed": seed,
            "rho": rho,
            "gamma": gamma,
            "edge_probability": edge_probability,
            "R_max_relaxed": relaxed_maximum,
            "R_req": r_req,
            "RT_req": rt_req,
            "reference": reference,
            "TTSA": None,
            "MILP": None,
            "ttsa_gap_pct": None,
        }
        if rt_req is None:
            row["status"] = "REFERENCE_FAIL"
            rows.append(row)
            print(f"N={task_count}: reference construction failed", flush=True)
            continue

        ttsa = run_method(deepcopy(env), r_req, rt_req=rt_req)
        row["TTSA"] = _ttsa_summary(ttsa)
        model_path = None
        log_path = None
        if model_dir is not None:
            model_dir = Path(model_dir)
            model_path = model_dir / f"milp_n{task_count}_seed{seed}.lp"
            log_path = model_dir / f"milp_n{task_count}_seed{seed}.log"
        milp = solve_exact_milp(
            env,
            r_req,
            rt_req,
            time_limit=time_limit,
            threads=threads,
            output_flag=output_flag,
            model_path=model_path,
            log_path=log_path,
        )
        row["MILP"] = milp
        row["status"] = milp["status"]
        if (
            milp["optimal"]
            and milp["validation"]
            and milp["validation"]["valid"]
            and row["TTSA"]["feasible"]
        ):
            optimum = milp["objective"]
            row["ttsa_gap_pct"] = (
                100.0 * (row["TTSA"]["cost"] - optimum) / optimum
            )
        rows.append(row)
        print(
            f"N={task_count}: MILP={milp['status']} "
            f"cost={milp['objective']} build={milp['build_runtime_s']:.3f}s "
            f"solve={milp['wall_runtime_s']:.3f}s "
            f"total={milp['total_wall_runtime_s']:.3f}s; "
            f"TTSA={row['TTSA']['status']} cost={row['TTSA']['cost']} "
            f"gap={row['ttsa_gap_pct']}",
            flush=True,
        )
    return {
        "configuration": {
            "formulation_revision": FORMULATION_REVISION,
            "task_counts": list(task_counts),
            "ecus": 4,
            "seed": seed,
            "rho": rho,
            "gamma": gamma,
            "edge_probability": edge_probability,
            "time_limit_s": time_limit,
            "threads": threads,
            "objective": "min_development_cost",
            "hard_constraints": [
                "ASIL compatibility",
                "shared ECU memory",
                "distinct ECUs within one original task",
                "functional reliability",
                "DAG precedence and communication WCRT",
                "non-preemptive ECU execution",
                "response time",
            ],
        },
        "rows": rows,
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the exact compact MILP reference pilot."
    )
    parser.add_argument("--tasks", nargs="+", type=int, default=(4, 6, 8))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rho", type=float, default=0.96)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--edge-probability", type=float, default=0.9)
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--solver-output", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = _parse_args()
    payload = run_pilot(
        args.tasks,
        seed=args.seed,
        rho=args.rho,
        gamma=args.gamma,
        edge_probability=args.edge_probability,
        time_limit=args.time_limit,
        threads=args.threads,
        output_flag=args.solver_output,
        model_dir=args.model_dir,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(f"JSON: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
