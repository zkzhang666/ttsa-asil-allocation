#!/usr/bin/env python3
"""Hu-style genetic-algorithm baseline for the current formal model."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from copy import deepcopy
from itertools import product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.runner import MasterScheduler, build_formal_environment
from experiments.two_stage_scheme_method import (
    _task_reliability_upper_bound,
    derive_initial_cost_memory_reference_rt,
)


SLOTS_PER_TASK = 4
LEGAL_ASIL_BLOCKS = (
    ("A", "C", None, None),
    ("B", "B", None, None),
    ("D", None, None, None),
    ("A", "A", "B", None),
    ("A", "A", "A", "A"),
)
EPS = 1e-12
GA_IMPLEMENTATION_REVISION = "xie_mdc_seed_v1"


def compute_relaxed_maximum_reliability(env):
    """Compute the memory-relaxed functional reliability maximum."""
    scheduler = MasterScheduler(deepcopy(env), 0.0, float("inf"))
    task_maxima = {
        task: _task_reliability_upper_bound(scheduler, task)
        for task in scheduler.env.tasks
    }
    return math.prod(task_maxima.values()), task_maxima


def _copy_chromosome(chromosome):
    return {name: list(genes) for name, genes in chromosome.items()}


def _task_slice(task_index):
    start = SLOTS_PER_TASK * task_index
    return slice(start, start + SLOTS_PER_TASK)


def _active_slots(chromosome, task_index):
    block = chromosome["asil"][_task_slice(task_index)]
    return tuple(offset for offset, asil in enumerate(block) if asil is not None)


def _valid_chromosome_shape(chromosome, task_count):
    expected = SLOTS_PER_TASK * task_count
    return (
        set(chromosome) == {"processor", "priority", "asil"}
        and all(len(chromosome[name]) == expected for name in chromosome)
    )


def _compatible_nodes(scheduler, asil):
    required = scheduler.env.asil_val[asil]
    return [
        node
        for node in scheduler.env.nodes
        if scheduler._n_asil_val[node] >= required
    ]


def _place_rule(scheduler, task, block, mem_used, rng=None):
    """Construct one distinct-ECU placement for a legal four-slot block."""
    env = scheduler.env
    nodes = list(env.nodes)
    placement = [0] * SLOTS_PER_TASK
    used = set()
    active = [slot for slot, asil in enumerate(block) if asil is not None]
    active.sort(
        key=lambda slot: (
            len(_compatible_nodes(scheduler, block[slot])),
            -env.asil_val[block[slot]],
            -env.task_mem[task][block[slot]],
            slot,
        )
    )

    for slot in active:
        asil = block[slot]
        compatible = [
            node
            for node in _compatible_nodes(scheduler, asil)
            if node not in used
        ]
        if not compatible:
            compatible = [node for node in nodes if node not in used]
        if not compatible:
            raise ValueError(
                "a decomposition requires more distinct ECUs than available"
            )

        if rng is None:
            compatible.sort(
                key=lambda node: (
                    mem_used[node] + env.task_mem[task][asil]
                    > scheduler._n_mem[node] + EPS,
                    (
                        mem_used[node] + env.task_mem[task][asil]
                    )
                    / max(scheduler._n_mem[node], EPS),
                    scheduler._n_lambda[node]
                    * env.base_wcet[task][f"L_{asil}"][node],
                    scheduler._n_order[node],
                )
            )
            node = compatible[0]
        else:
            node = rng.choice(compatible)

        placement[slot] = scheduler._n_order[node]
        used.add(node)
        mem_used[node] += env.task_mem[task][asil]

    return placement


def _minimum_cost_block(scheduler, task):
    """Select Xie's MDC decomposition without checking other constraints."""
    return min(
        LEGAL_ASIL_BLOCKS,
        key=lambda block: (
            scheduler._scheme_cost(
                task,
                tuple(asil for asil in block if asil is not None),
            ),
            LEGAL_ASIL_BLOCKS.index(block),
        ),
    )


def _place_mdc_rule(scheduler, task, block):
    """Complete an MDC block with its most reliable distinct-ECU placement."""
    env = scheduler.env
    nodes = list(env.nodes)
    active = [slot for slot, asil in enumerate(block) if asil is not None]
    if len(active) > len(nodes):
        raise ValueError(
            "a decomposition requires more distinct ECUs than available"
        )

    compatible = [
        _compatible_nodes(scheduler, block[slot])
        for slot in active
    ]
    assignments = (
        choices
        for choices in product(*compatible)
        if len(set(choices)) == len(choices)
    )
    best = min(
        assignments,
        key=lambda choices: (
            sum(
                scheduler._n_lambda[node]
                * env.base_wcet[task][f"L_{block[slot]}"][node]
                for slot, node in zip(active, choices)
            ),
            tuple(scheduler._n_order[node] for node in choices),
        ),
        default=None,
    )

    if best is None:
        assignments = (
            choices
            for choices in product(nodes, repeat=len(active))
            if len(set(choices)) == len(choices)
        )
        best = min(
            assignments,
            key=lambda choices: (
                sum(
                    scheduler._n_asil_val[node]
                    < env.asil_val[block[slot]]
                    for slot, node in zip(active, choices)
                ),
                sum(
                    scheduler._n_lambda[node]
                    * env.base_wcet[task][f"L_{block[slot]}"][node]
                    for slot, node in zip(active, choices)
                ),
                tuple(scheduler._n_order[node] for node in choices),
            ),
        )

    placement = [0] * SLOTS_PER_TASK
    for slot, node in zip(active, best):
        placement[slot] = scheduler._n_order[node]
    return placement


def compute_mdc_chromosome(scheduler):
    """Encode Xie's MDC decomposition as Hu's complete GA seed."""
    env = scheduler.env
    task_count = len(env.tasks)
    chromosome = {
        "processor": [0] * (SLOTS_PER_TASK * task_count),
        "priority": [0.0] * (SLOTS_PER_TASK * task_count),
        "asil": [None] * (SLOTS_PER_TASK * task_count),
    }
    rank_values = list(scheduler.rank_u.values())
    rank_min = min(rank_values, default=0.0)
    rank_span = max(rank_values, default=0.0) - rank_min
    cost = 0.0

    task_order = sorted(
        env.tasks,
        key=lambda task: (
            -scheduler.rank_u[task],
            scheduler._task_index[task],
        ),
    )
    for task in task_order:
        task_index = scheduler._task_index[task]
        block = _minimum_cost_block(scheduler, task)
        rule = tuple(asil for asil in block if asil is not None)
        cost += scheduler._scheme_cost(task, rule)
        placement = _place_mdc_rule(scheduler, task, block)
        priority = (
            1.0
            if rank_span <= EPS
            else (scheduler.rank_u[task] - rank_min) / rank_span
        )

        task_slice = _task_slice(task_index)
        chromosome["asil"][task_slice] = block
        chromosome["processor"][task_slice] = placement
        chromosome["priority"][task_slice] = [
            priority if asil is not None else 0.0 for asil in block
        ]

    return cost, chromosome


def _random_chromosome(scheduler, rng):
    env = scheduler.env
    task_count = len(env.tasks)
    chromosome = {
        "processor": [0] * (SLOTS_PER_TASK * task_count),
        "priority": [0.0] * (SLOTS_PER_TASK * task_count),
        "asil": [None] * (SLOTS_PER_TASK * task_count),
    }
    mem_used = {node: 0.0 for node in env.nodes}

    for task_index, task in enumerate(env.tasks):
        block = rng.choice(LEGAL_ASIL_BLOCKS)
        placement = _place_rule(
            scheduler,
            task,
            block,
            mem_used,
            rng=rng,
        )
        task_slice = _task_slice(task_index)
        chromosome["asil"][task_slice] = block
        chromosome["processor"][task_slice] = placement
        chromosome["priority"][task_slice] = [
            rng.random() if asil is not None else 0.0 for asil in block
        ]

    return chromosome


def evaluate_chromosome(scheduler, chromosome, r_req, rt_req):
    """Decode and evaluate one chromosome under all formal constraints."""
    env = scheduler.env
    task_count = len(env.tasks)
    if not _valid_chromosome_shape(chromosome, task_count):
        raise ValueError("chromosome must contain three segments of length 4N")

    allocations = {}
    mem_used = {node: 0.0 for node in env.nodes}
    active_count = 0
    duplicate_count = 0
    asil_violation_count = 0
    structural_violation_count = 0
    development_cost = 0.0
    reliability_log = 0.0

    for task_index, task in enumerate(env.tasks):
        task_slice = _task_slice(task_index)
        block = tuple(chromosome["asil"][task_slice])
        if block not in LEGAL_ASIL_BLOCKS:
            structural_violation_count += 1
            block = LEGAL_ASIL_BLOCKS[2]

        slots = tuple(
            slot for slot, asil in enumerate(block) if asil is not None
        )
        rule = tuple(block[slot] for slot in slots)
        nodes = tuple(
            list(env.nodes)[chromosome["processor"][
                SLOTS_PER_TASK * task_index + slot
            ] % len(env.nodes)]
            for slot in slots
        )
        priorities = tuple(
            float(chromosome["priority"][
                SLOTS_PER_TASK * task_index + slot
            ])
            for slot in slots
        )
        active_count += len(slots)
        duplicate_count += len(nodes) - len(set(nodes))

        for asil, node in zip(rule, nodes):
            if scheduler._n_asil_val[node] < env.asil_val[asil]:
                asil_violation_count += 1
            mem_used[node] += env.task_mem[task][asil]

        reliability = scheduler._task_reliability(task, rule, nodes)
        reliability_log += math.log(max(reliability, 1e-300))
        development_cost += scheduler._scheme_cost(task, rule)
        allocations[task] = {
            "slots": slots,
            "rule": rule,
            "p": nodes,
            "priority": priorities,
            "reliability": reliability,
        }

    node_time = {node: 0.0 for node in env.nodes}
    task_ast = {}
    task_aft = {}
    slot_finish = {}
    unscheduled = {
        (task, slot)
        for task in env.tasks
        for slot in allocations[task]["slots"]
    }
    schedule_violation = 0

    while unscheduled:
        ready_slots = []
        for task, slot in unscheduled:
            if all(pred in task_aft for pred in env.dag_preds[task]):
                item = allocations[task]
                slot_position = item["slots"].index(slot)
                ready_slots.append(
                    (
                        item["priority"][slot_position],
                        scheduler.rank_u[task],
                        -scheduler._task_index[task],
                        -slot,
                        task,
                        slot,
                        slot_position,
                    )
                )

        if not ready_slots:
            schedule_violation = 1
            break

        _, _, _, _, task, slot, slot_position = max(ready_slots)
        item = allocations[task]
        node = item["p"][slot_position]
        asil = item["rule"][slot_position]
        ready_time = 0.0
        for pred in env.dag_preds[task]:
            ready_time = max(
                ready_time,
                task_aft[pred]
                + scheduler._hier_comm(
                    env.dag_succs[pred].get(task, 0.0),
                    allocations[pred]["p"],
                    item["p"],
                    "GA",
                ),
            )

        start = max(ready_time, node_time[node])
        finish = start + env.base_wcet[task][f"L_{asil}"][node]
        node_time[node] = finish
        slot_finish[(task, slot)] = (start, finish)
        unscheduled.remove((task, slot))

        if all(
            (task, task_slot) in slot_finish
            for task_slot in item["slots"]
        ):
            starts = [
                slot_finish[(task, task_slot)][0]
                for task_slot in item["slots"]
            ]
            finishes = [
                slot_finish[(task, task_slot)][1]
                for task_slot in item["slots"]
            ]
            task_ast[task] = min(starts)
            task_aft[task] = scheduler._release_finish(finishes)

    response_time = (
        max(task_aft.values())
        if len(task_aft) == task_count
        else float("inf")
    )
    reliability = math.exp(reliability_log)
    memory_overflow = sum(
        max(0.0, mem_used[node] - scheduler._n_mem[node])
        / max(scheduler._n_mem[node], EPS)
        for node in env.nodes
    )
    max_memory_utilization = max(
        (
            mem_used[node] / max(scheduler._n_mem[node], EPS)
            for node in env.nodes
        ),
        default=0.0,
    )
    reliability_shortfall = max(
        0.0,
        math.log(max(r_req, 1e-300)) - reliability_log,
    ) / max(abs(math.log(max(r_req, 1e-300))), EPS)
    rt_excess = (
        0.0
        if rt_req is None or not math.isfinite(rt_req)
        else max(0.0, response_time - rt_req) / max(rt_req, EPS)
    )
    discrete_violation = (
        structural_violation_count
        + duplicate_count
        + asil_violation_count
    ) / max(active_count, 1)
    total_violation = (
        discrete_violation
        + memory_overflow
        + reliability_shortfall
        + rt_excess
        + schedule_violation
    )
    feasible = total_violation <= EPS

    if feasible:
        fitness_key = (
            0,
            development_cost,
            response_time,
            -reliability,
        )
    else:
        fitness_key = (
            1,
            total_violation,
            development_cost,
            response_time,
        )

    return {
        "fitness_key": fitness_key,
        "feasible": feasible,
        "development_cost": development_cost,
        "reliability": reliability,
        "response_time": response_time,
        "memory_used": mem_used,
        "max_memory_utilization": max_memory_utilization,
        "violations": {
            "structural": structural_violation_count,
            "duplicate_ecu": duplicate_count,
            "asil": asil_violation_count,
            "memory_overflow": memory_overflow,
            "reliability_shortfall": reliability_shortfall,
            "rt_excess": rt_excess,
            "schedule": schedule_violation,
            "total": total_violation,
        },
        "task_ast": task_ast,
        "task_aft": task_aft,
    }


def _tournament(population, rng, tournament_size):
    contenders = rng.sample(
        population,
        min(tournament_size, len(population)),
    )
    return min(contenders, key=lambda item: item["evaluation"]["fitness_key"])


def _crossover(parent_a, parent_b, task_count, rng):
    child = _copy_chromosome(parent_a)
    if task_count <= 1:
        return child
    cut = SLOTS_PER_TASK * rng.randint(1, task_count - 1)
    for segment in child:
        child[segment][cut:] = parent_b[segment][cut:]
    return child


def _mutate(chromosome, scheduler, rng):
    env = scheduler.env
    task_index = rng.randrange(len(env.tasks))
    task = env.tasks[task_index]
    task_slice = _task_slice(task_index)
    mutation = rng.choice(("asil", "processor", "priority"))

    if mutation == "asil":
        current = tuple(chromosome["asil"][task_slice])
        choices = [block for block in LEGAL_ASIL_BLOCKS if block != current]
        block = rng.choice(choices)
        empty_mem = {node: 0.0 for node in env.nodes}
        chromosome["asil"][task_slice] = block
        chromosome["processor"][task_slice] = _place_rule(
            scheduler,
            task,
            block,
            empty_mem,
            rng=rng,
        )
        chromosome["priority"][task_slice] = [
            rng.random() if asil is not None else 0.0 for asil in block
        ]
        return

    active = _active_slots(chromosome, task_index)
    if not active:
        return
    slot = rng.choice(active)
    gene_index = SLOTS_PER_TASK * task_index + slot

    if mutation == "priority":
        chromosome["priority"][gene_index] = rng.random()
        return

    asil = chromosome["asil"][gene_index]
    used = {
        list(env.nodes)[chromosome["processor"][
            SLOTS_PER_TASK * task_index + other
        ] % len(env.nodes)]
        for other in active
        if other != slot
    }
    compatible = [
        node
        for node in _compatible_nodes(scheduler, asil)
        if node not in used
    ]
    choices = compatible or [
        node for node in env.nodes
        if node not in used
    ]
    if not choices:
        return
    chromosome["processor"][gene_index] = scheduler._n_order[
        rng.choice(choices)
    ]


def _public_evaluation(evaluation):
    return {
        key: value
        for key, value in evaluation.items()
        if key not in {"fitness_key", "task_ast", "task_aft"}
    }


def run_ga_optimization(
    env,
    r_req=0.90,
    rt_req=None,
    gamma=1.0,
    pop_size=30,
    max_generations=12000,
    seed=42,
    crossover_rate=0.85,
    mutation_rate=0.10,
    elite_count=1,
    tournament_size=3,
    stability_generations=None,
):
    """Run a block-preserving Hu-style GA seeded with one Xie MDC individual."""
    if pop_size < 2:
        raise ValueError("pop_size must be at least 2")
    if not 1 <= elite_count < pop_size:
        raise ValueError("elite_count must be in [1, pop_size)")
    if max_generations < 0:
        raise ValueError("max_generations must be non-negative")
    if (
        stability_generations is not None
        and stability_generations <= 0
    ):
        raise ValueError("stability_generations must be positive")

    reference = None
    if rt_req is None:
        effective_rt_req, reference = derive_initial_cost_memory_reference_rt(
            env,
            gamma,
        )
        if effective_rt_req is None:
            raise RuntimeError(
                "failed to construct the paper initial reference schedule: "
                f"{reference.get('status', 'UNKNOWN')}"
            )
        response_time_source = "gamma_times_paper_initial_reference"
        reference_response_time = reference["reference_response_time"]
    else:
        effective_rt_req = float(rt_req)
        response_time_source = "explicit"
        reference_response_time = None

    started = time.perf_counter()
    rng = random.Random(seed)
    scheduler = MasterScheduler(
        deepcopy(env),
        r_req,
        effective_rt_req,
    )
    mdc_cost, mdc_chromosome = compute_mdc_chromosome(scheduler)
    mdc_probe = evaluate_chromosome(
        scheduler,
        mdc_chromosome,
        r_req,
        None,
    )

    population = []
    initial_chromosomes = [mdc_chromosome]
    initial_chromosomes.extend(
        _random_chromosome(scheduler, rng)
        for _ in range(pop_size - 1)
    )
    for chromosome in initial_chromosomes:
        population.append(
            {
                "chromosome": chromosome,
                "evaluation": evaluate_chromosome(
                    scheduler,
                    chromosome,
                    r_req,
                    effective_rt_req,
                ),
            }
        )

    initialization_seconds = time.perf_counter() - started
    fitness_evaluations = pop_size
    best = deepcopy(
        min(
            population,
            key=lambda item: item["evaluation"]["fitness_key"],
        )
    )
    improvements = [
        {
            "generation": 0,
            **_public_evaluation(best["evaluation"]),
        }
    ]

    evolution_started = time.perf_counter()
    iterations_executed = 0
    last_improvement_iteration = 0
    stop_reason = "max_iterations"
    for generation in range(1, max_generations + 1):
        population.sort(
            key=lambda item: item["evaluation"]["fitness_key"]
        )
        next_population = deepcopy(population[:elite_count])

        while len(next_population) < pop_size:
            parent_a = _tournament(population, rng, tournament_size)
            parent_b = _tournament(population, rng, tournament_size)
            if rng.random() < crossover_rate:
                chromosome = _crossover(
                    parent_a["chromosome"],
                    parent_b["chromosome"],
                    len(env.tasks),
                    rng,
                )
            else:
                chromosome = _copy_chromosome(parent_a["chromosome"])

            if rng.random() < mutation_rate:
                _mutate(chromosome, scheduler, rng)

            evaluation = evaluate_chromosome(
                scheduler,
                chromosome,
                r_req,
                effective_rt_req,
            )
            fitness_evaluations += 1
            next_population.append(
                {
                    "chromosome": chromosome,
                    "evaluation": evaluation,
                }
            )

        population = next_population
        iterations_executed = generation
        generation_best = min(
            population,
            key=lambda item: item["evaluation"]["fitness_key"],
        )
        if (
            generation_best["evaluation"]["fitness_key"]
            < best["evaluation"]["fitness_key"]
        ):
            best = deepcopy(generation_best)
            last_improvement_iteration = generation
            improvements.append(
                {
                    "generation": generation,
                    **_public_evaluation(best["evaluation"]),
                }
            )
        if (
            stability_generations is not None
            and generation - last_improvement_iteration
            >= stability_generations
        ):
            stop_reason = "fitness_stable"
            break

    evolution_seconds = time.perf_counter() - evolution_started
    total_seconds = time.perf_counter() - started
    best_evaluation = _public_evaluation(best["evaluation"])
    status = (
        "FEASIBLE"
        if best_evaluation["feasible"]
        else "NO_FEASIBLE_IN_BUDGET"
    )

    return {
        "status": status,
        "method": "Hu-style block GA",
        "implementation_revision": GA_IMPLEMENTATION_REVISION,
        "encoding": {
            "segments": ("processor", "priority", "asil"),
            "segment_length": SLOTS_PER_TASK * len(env.tasks),
            "slots_per_task": SLOTS_PER_TASK,
        },
        "settings": {
            "tasks": len(env.tasks),
            "ecus": len(env.nodes),
            "seed": seed,
            "population_size": pop_size,
            "generations": max_generations,
            "max_iterations": max_generations,
            "stability_generations": stability_generations,
            "elite_count": elite_count,
            "tournament_size": tournament_size,
            "crossover_rate": crossover_rate,
            "mutation_rate": mutation_rate,
            "reliability_requirement": r_req,
            "response_time_requirement": effective_rt_req,
            "response_time_source": response_time_source,
            "reference_response_time": reference_response_time,
            "gamma": gamma,
        },
        "budget": {
            "fitness_evaluations": fitness_evaluations,
            "iterations_executed": iterations_executed,
            "generations_executed": iterations_executed,
            "reference_decodes": 1,
            "total_decodes": fitness_evaluations + 1,
        },
        "termination": {
            "stop_reason": stop_reason,
            "max_iterations": max_generations,
            "iterations_executed": iterations_executed,
            "stability_generations": stability_generations,
            "last_improvement_iteration": last_improvement_iteration,
        },
        "timing": {
            "initialization_seconds": initialization_seconds,
            "evolution_seconds": evolution_seconds,
            "total_seconds": total_seconds,
            "seconds_per_generation": (
                evolution_seconds / iterations_executed
                if iterations_executed
                else 0.0
            ),
            "seconds_per_fitness_evaluation": (
                evolution_seconds
                / max(fitness_evaluations - pop_size, 1)
            ),
        },
        "mdc": {
            "decomposition_definition": (
                "Xie per-task minimum-development-cost decomposition"
            ),
            "chromosome_completion": (
                "Hu reliability-maximizing distinct-ECU allocation and "
                "HEFT priorities"
            ),
            "uses_memory_during_construction": False,
            "uses_reliability_requirement_during_construction": False,
            "uses_realtime_requirement_during_construction": False,
            "development_cost": mdc_cost,
            "decoded_response_time": mdc_probe["response_time"],
            "evaluation_without_rt_constraint": _public_evaluation(mdc_probe),
        },
        "reference_schedule": reference,
        "best": best_evaluation,
        "best_chromosome": best["chromosome"],
        "improvements": improvements,
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Hu-style GA baseline on the 31-task benchmark.",
    )
    parser.add_argument(
        "--generations",
        "--max-iterations",
        dest="generations",
        type=int,
        default=10,
    )
    parser.add_argument("--stability-generations", type=int)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    reliability = parser.add_mutually_exclusive_group()
    reliability.add_argument(
        "--rho",
        type=float,
        help=(
            "Set R_req=rho*R_max for this seed (default: 0.96 unless "
            "--r-req is used)."
        ),
    )
    reliability.add_argument(
        "--r-req",
        type=float,
        help="Use an absolute reliability requirement instead of --rho.",
    )
    parser.add_argument("--rt-req", type=float)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument(
        "--ecus",
        type=int,
        help="Total ECU count (default: 16).",
    )
    parser.add_argument("--high-ecus", type=int)
    parser.add_argument("--low-ecus", type=int)
    parser.add_argument("--crossover-rate", type=float, default=0.85)
    parser.add_argument("--mutation-rate", type=float, default=0.10)
    parser.add_argument("--elite-count", type=int, default=1)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument("--output", type=Path)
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


def _default_output(args):
    stability = (
        f"s{args.stability_generations}"
        if args.stability_generations is not None
        else "snone"
    )
    return (
        PROJECT_ROOT
        / "data"
        / "results"
        / (
            f"ga_baseline_31tasks_seed{args.seed}_"
            f"p{args.population}_i{args.generations}_{stability}.json"
        )
    )


def main():
    args = _parse_args()
    ecu_count, high_ecus, low_ecus = _resolve_ecu_counts(args)
    rho = 0.96 if args.rho is None and args.r_req is None else args.rho
    if rho is not None and not 0.0 < rho <= 1.0:
        raise SystemExit("--rho must be in (0, 1]")
    if args.r_req is not None and not 0.0 < args.r_req <= 1.0:
        raise SystemExit("--r-req must be in (0, 1]")
    if (
        args.stability_generations is not None
        and args.stability_generations <= 0
    ):
        raise SystemExit("--stability-generations must be positive")
    env = build_formal_environment(
        seed=args.seed,
        num_high_ecus=high_ecus,
        num_low_ecus=low_ecus,
    )
    relaxed_maximum, task_maxima = compute_relaxed_maximum_reliability(env)
    r_req = rho * relaxed_maximum if rho is not None else args.r_req
    result = run_ga_optimization(
        env,
        r_req=r_req,
        rt_req=args.rt_req,
        gamma=args.gamma,
        pop_size=args.population,
        max_generations=args.generations,
        seed=args.seed,
        crossover_rate=args.crossover_rate,
        mutation_rate=args.mutation_rate,
        elite_count=args.elite_count,
        tournament_size=args.tournament_size,
        stability_generations=args.stability_generations,
    )
    result["settings"].update({
        "ecus": ecu_count,
        "high_ecus": high_ecus,
        "low_ecus": low_ecus,
        "rho": rho,
        "relaxed_maximum_reliability": relaxed_maximum,
        "reliability_requirement": r_req,
        "reliability_requirement_source": (
            "rho_times_relaxed_maximum" if rho is not None else "explicit"
        ),
    })
    result["task_reliability_maxima"] = task_maxima

    output = args.output or _default_output(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    settings = result["settings"]
    budget = result["budget"]
    timing = result["timing"]
    best = result["best"]
    print(
        f"GA baseline: tasks={settings['tasks']}, ecus={settings['ecus']}, "
        f"seed={settings['seed']}"
    )
    print(
        "Encoding: 3 segments x "
        f"{result['encoding']['segment_length']} genes "
        f"({SLOTS_PER_TASK} slots/task)"
    )
    print(
        f"Budget: population={settings['population_size']}, "
        f"max iterations={settings['max_iterations']}, "
        f"executed={budget['iterations_executed']}, "
        f"stop={result['termination']['stop_reason']}, "
        f"fitness evaluations={budget['fitness_evaluations']}"
    )
    print(
        f"Requirements: R>={settings['reliability_requirement']:.6f}, "
        f"RT<={settings['response_time_requirement']:.3f} us "
        f"({settings['response_time_source']})"
    )
    print(
        f"Result: {result['status']}, "
        f"cost={best['development_cost']:.3f} kEUR, "
        f"RT={best['response_time']:.3f} us, "
        f"R={best['reliability']:.9f}, "
        f"max-memory={best['max_memory_utilization']:.3f}"
    )
    print(
        f"Timing: init={timing['initialization_seconds']:.6f}s, "
        f"evolution={timing['evolution_seconds']:.6f}s, "
        f"total={timing['total_seconds']:.6f}s, "
        f"per-generation={timing['seconds_per_generation']:.6f}s"
    )
    print(f"JSON: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
