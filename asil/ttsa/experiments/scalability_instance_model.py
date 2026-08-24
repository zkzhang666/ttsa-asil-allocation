"""Low-dependency construction of paired scalability instances."""

from __future__ import annotations

import random
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.scheduling_model import SystemEnvironment
from experiments.tgg_support import TGGSummaryEnvironment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]

DEFAULT_TASK_COUNTS = tuple(range(50, 201, 10))
DEFAULT_ECU_COUNTS = (10, 20, 30, 40, 50)
FIXED_TASK_ECUS = 24
FIXED_ECU_TASKS = 100
CANONICAL_TASKS = 200
CANONICAL_ECUS = 50
REAL_BENCHMARK_ECUS = 16


def _summary_path(task_count):
    path = REPOSITORY_ROOT / "TGG_data" / f"dag_summary_{task_count}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"missing TGG summary: {path}")
    return path


@lru_cache(maxsize=64)
def _canonical_pool(seed):
    return TGGSummaryEnvironment(
        _summary_path(CANONICAL_TASKS),
        seed,
        ecu_count=CANONICAL_ECUS,
    )


@lru_cache(maxsize=256)
def _topology_skeleton(task_count, seed):
    return TGGSummaryEnvironment(
        _summary_path(task_count),
        seed,
        ecu_count=CANONICAL_ECUS,
    )


def _copy_task_node_matrix(source, tasks, nodes):
    return {
        task: {
            level: {node: source[task][level][node] for node in nodes}
            for level in source[task]
        }
        for task in tasks
    }


def build_paired_environment(task_count, ecu_count, seed):
    """Build one scale point from a seed-specific canonical parameter pool."""
    if task_count > CANONICAL_TASKS:
        raise ValueError(f"task_count cannot exceed {CANONICAL_TASKS}")
    if ecu_count > CANONICAL_ECUS:
        raise ValueError(f"ecu_count cannot exceed {CANONICAL_ECUS}")

    canonical = _canonical_pool(seed)
    env = deepcopy(_topology_skeleton(task_count, seed))
    tasks = list(env.tasks)
    nodes = list(canonical.nodes)[:ecu_count]

    env.nodes = {node: deepcopy(canonical.nodes[node]) for node in nodes}
    env.num_high_ecus = sum(env.nodes[node]["is_high"] for node in nodes)
    env.num_low_ecus = ecu_count - env.num_high_ecus
    env.req_asil = {task: "D" for task in tasks}
    env.task_mem = {
        task: deepcopy(canonical.task_mem[task]) for task in tasks
    }
    env.dev_cost = {
        task: deepcopy(canonical.dev_cost[task]) for task in tasks
    }
    env.deploy_factor = {
        task: {
            node: canonical.deploy_factor[task][node] for node in nodes
        }
        for task in tasks
    }
    env.base_wcet = _copy_task_node_matrix(
        canonical.base_wcet,
        tasks,
        nodes,
    )
    env.task_asil_wcet_base = _copy_task_node_matrix(
        canonical.task_asil_wcet_base,
        tasks,
        nodes,
    )
    env.wcet_jitter = _copy_task_node_matrix(
        canonical.wcet_jitter,
        tasks,
        nodes,
    )
    env.comm_factor = {
        (source, target): canonical.comm_factor[(source, target)]
        for source in nodes
        for target in nodes
    }
    return env


def initial_memory_ratio(env):
    demand = sum(env.task_mem[task]["D"] for task in env.tasks)
    capacity = sum(properties["mem"] for properties in env.nodes.values())
    return capacity / demand


def _build_real_benchmark_environment(seed, ecu_count):
    random.seed(seed)
    np.random.seed(seed)
    high_ecus = min(4, ecu_count)
    return SystemEnvironment(
        num_high_ecus=high_ecus,
        num_low_ecus=ecu_count - high_ecus,
    )


@lru_cache(maxsize=64)
def real_benchmark_memory_ratio(seed):
    env = _build_real_benchmark_environment(seed, REAL_BENCHMARK_ECUS)
    return initial_memory_ratio(env)


def scale_to_memory_ratio(env, target_ratio):
    if target_ratio <= 0.0:
        raise ValueError("target memory ratio must be positive")
    configured = deepcopy(env)
    current = initial_memory_ratio(configured)
    scale = target_ratio / current
    for properties in configured.nodes.values():
        properties["mem"] *= scale
    actual = initial_memory_ratio(configured)
    if abs(actual - target_ratio) > 1e-10:
        raise AssertionError("failed to establish the target memory ratio")
    return configured, scale
