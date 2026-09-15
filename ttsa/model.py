"""Task/platform data and scheduling primitives required by TTSA.

Inputs are supplied by the caller; this module contains no instance generator.
WCETs, communication times, and failure rates must use consistent time units.
"""
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class TaskPlatform:
    """Input mappings for one DAG and ECU platform.

    nodes: ECU -> {'asil': str, 'mem': float, 'lambda': float}.
    req_asil: task -> original ASIL.
    task_mem and dev_cost: task -> ASIL -> value.
    base_wcet: task -> 'L_' + ASIL -> ECU -> WCET.
    dag_preds: task -> predecessor list.
    dag_succs: task -> successor -> cross-ECU message WCRT.
    """
    tasks: list
    nodes: dict
    req_asil: dict
    task_mem: dict
    dev_cost: dict
    base_wcet: dict
    dag_preds: dict
    dag_succs: dict
    asil_val: dict = field(default_factory=lambda: dict(zip("ABCD", (1, 2, 3, 4))))
    comm_factor: dict = field(default_factory=dict)


class MasterScheduler:
    """Minimal scheduler context used by the TTSA core."""
    def __init__(self, env, R_req_G, RT_req, weights=None):
        self.env = env
        self.R_req_G = R_req_G
        self.RT_req = RT_req
        self.weights = weights or {
            "w_time": 0.0, "w_high": 0.0, "w_node": 0.0, "w_cost": 1.0
        }
        self.replica_finish_mode = "sync"
        self.rules_map = {
            "D": [("D",), ("C", "A"), ("B", "B"), ("B", "A", "A"), ("A", "A", "A", "A")],
            "C": [("C",), ("B", "A"), ("A", "A", "A")],
            "B": [("B",), ("A", "A")],
            "A": [("A",)],
        }
        self._cache_node_props()
        self.rank_u = self._calculate_rank_u()
        self._hier_comm_cache = {}

    def _cache_node_props(self):
            """预提取节点属性为 flat dict，避免热路径中重复 dict-of-dict 查找。"""
            nodes = self.env.nodes
            self._n_is_high = {n: nodes[n].get('is_high', False) for n in nodes}
            self._n_asil_val = {n: self.env.asil_val[nodes[n]['asil']] for n in nodes}
            self._n_lambda = {n: nodes[n]['lambda'] for n in nodes}
            self._n_mem = {n: nodes[n]['mem'] for n in nodes}
            self._n_order = {n: idx for idx, n in enumerate(nodes)}
            self._task_index = {task: idx for idx, task in enumerate(self.env.tasks)}

    def _calculate_rank_u(self, force_asil=None):
            """
            ASIL-aware upward rank:
            rank_u(T_i)=avg_WCET(T_i, initial_ASIL_i)+max_j{avg_comm + rank_u(T_j)}。

            若要复现 Xie 2019/2021 的全 ASIL-D 场景，可把 force_asil = 'D'。
            本文主实验默认所有任务初始 ASIL 均为 D。
            """
            ranks = {}
            avg_w = {}
            for t in self.env.tasks:
                native_asil = force_asil or self.env.req_asil[t]
                avg_w[t] = np.mean(list(self.env.base_wcet[t][f'L_{native_asil}'].values()))

            def get_r(t):
                if t in ranks:
                    return ranks[t]
                if not self.env.dag_succs[t]:
                    ranks[t] = avg_w[t]
                    return ranks[t]
                ranks[t] = avg_w[t] + max(
                    c + get_r(s)
                    for s, c in self.env.dag_succs[t].items()
                )
                return ranks[t]

            for t in self.env.tasks:
                get_r(t)
            return ranks

    def _release_finish(self, replica_finishes):
            if not replica_finishes:
                return 0.0
            if self.replica_finish_mode == 'async_first':
                return min(replica_finishes)
            return max(replica_finishes)

    def _hier_comm(self, c_base, p1, p2, algo=None):
            """Return zero on one ECU and the given message WCRT across ECUs."""
            if not p1 or not p2:
                return c_base
            key = (c_base, tuple(p1), tuple(p2))
            cached = self._hier_comm_cache.get(key)
            if cached is not None:
                return cached
            crosses_ecu = False
            for src in p1:
                for dst in p2:
                    if src == dst:
                        continue
                    crosses_ecu = True
                    break
                if crosses_ecu:
                    break
            if not crosses_ecu:
                self._hier_comm_cache[key] = 0.0
                return 0.0
            max_factor = max(
                self.env.comm_factor.get((src, dst), 0.0)
                for src in p1
                for dst in p2
                if src != dst
            )
            value = c_base * (1.0 + max_factor)
            self._hier_comm_cache[key] = value
            return value

    def _task_reliability(self, task, rule, nodes):
            if len(nodes) != len(set(nodes)):
                return 0.0
            fail_p = 1.0
            for a, n in zip(rule, nodes):
                w = self.env.base_wcet[task][f'L_{a}'][n]
                fail_p *= (1.0 - math.exp(-self._n_lambda[n] * w))
            return 1.0 - fail_p

    def _scheme_cost(self, task, rule):
            """Return the task/ASIL development cost of a decomposition scheme."""
            return sum(self.env.dev_cost[task][a] for a in rule)

    def _allocation_cost(self, task, rule, nodes, xie_cost=False):
            return self._scheme_cost(task, rule)
