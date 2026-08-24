"""Fixed-TGG instance loading and bounded execution helpers."""

from __future__ import annotations

import random
import re
import signal
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.scheduling_model import SystemEnvironment, sample_formal_value


DEFAULT_R_REQ = 0.90
EDGE_PATTERN = re.compile(r"Task\s+(\d+)\s+-->\s+Task\s+(\d+)")


class TGGSummaryEnvironment(SystemEnvironment):
    """Build a formal-parameter instance on a fixed TGG topology."""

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
    """Return the topology statistics reported by the command-line entry."""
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
    """Run ``function`` with a POSIX wall-clock timeout."""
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
