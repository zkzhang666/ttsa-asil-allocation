"""Shared model utilities and archived RTIA/DCPR experiment runner.

The current manuscript method is exposed by ``run_paper_method.py`` and
``paper_methods.solve_paper_method``. Running this module directly reproduces
the previous RTIA/DCPR experiment suite.
"""

import argparse
import bisect
import csv
import glob
import heapq
import itertools
import math
import multiprocessing
import os
import random
import sys
import time
from collections import defaultdict
from copy import deepcopy

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from utils.rtgg import generate_task_graph
from experiments.legacy_methods import (
    LEGACY_COOP_MAX_PAIRS,
    LEGACY_COOP_MAX_PAIR_PASSES,
    LEGACY_COOP_MAX_TASK_POOL,
    LEGACY_VALIDATION_WORKER_LIMIT,
    legacy_scheduler_kwargs,
)
from experiments.paper_methods import (
    PAPER_PAIR_ORDER,
    PAPER_PHASE1_MAPPING,
    PAPER_PHASE1_MODE,
    PAPER_PHASE2_MODE,
    paper_scheduler_kwargs,
)

DATA_TGG = os.path.join(PROJECT_ROOT, "data", "tgg")
DATA_TGG_RHO06 = os.path.join(DATA_TGG, "rho0.6")
DATA_TGG_EXP4 = os.environ.get("ZDLA_EXP4_RTGG_DIR", DATA_TGG_RHO06)
EXP4_DEADLINE_SOURCE = os.environ.get("ZDLA_EXP4_DEADLINE_SOURCE", "dara").lower()
EXP4_TOPOLOGY_ONLY = os.environ.get("ZDLA_EXP4_TOPOLOGY_ONLY", "0") == "1"
DATA_RESULTS = os.path.join(PROJECT_ROOT, "data", "results")
PAPER_SEED_COUNT = 10
SENSITIVITY_SEED_COUNT = 50
LITERATURE_ALGOS = ('FRA', 'DRG')
ASIL_LEVELS = ('A', 'B', 'C', 'D')
FORMAL_PARAMETER_RANGES = {
    'failure_rate_per_us': (1e-5, 1e-4),
    'wcet_us': (100, 1600),
    'message_wcrt_us': (100, 1600),
    'development_cost_keuro': (0, 30),
    'task_memory_mb': (1, 5),
    'ecu_memory_mb': (20, 32),
}
FORMAL_OPEN_INTERVAL_KEYS = frozenset()
DEFAULT_CROSS_DOMAIN_RHO = 0.0
DISPLAY_NAMES = {
    'FRA': 'FRA',
    'DRG': 'DRG',
    'DARA': 'DARA',
    'DTRG': 'DTRG',
}


def display_name(name):
    return DISPLAY_NAMES.get(name, name)

random.seed(42)
np.random.seed(42)


def sample_formal_value(key, rng=random):
    """Sample a continuous value from the formal parameter's closed interval."""
    lower, upper = FORMAL_PARAMETER_RANGES[key]
    return rng.uniform(lower, upper)


def sample_formal_failure_rate(rng=random):
    """Sample a continuous failure rate from the configured closed interval."""
    return sample_formal_value('failure_rate_per_us', rng)


def sample_formal_development_costs(rng=random):
    """Return ordered continuous ASIL A-D development costs."""
    return sorted(
        sample_formal_value('development_cost_keuro', rng)
        for _ in ASIL_LEVELS
    )


# =====================================================================
# 1. 正式实验环境与任务生成器
# =====================================================================
class SystemEnvironment:
    def __init__(self, num_high_ecus=4, num_low_ecus=12, mem_scale=1.0):
        self.num_high_ecus = num_high_ecus
        self.num_low_ecus = num_low_ecus
        self.mem_scale = mem_scale
        self.asil_val = {'A': 1, 'B': 2, 'C': 3, 'D': 4}

        self.nodes = {}
        self.tasks = [f'T{i}' for i in range(1, 32)]
        self.req_asil = {}
        self.dag_preds = defaultdict(list)
        self.dag_succs = defaultdict(dict)

        self.task_mem = {t: {} for t in self.tasks}
        self.dev_cost = {t: {} for t in self.tasks}
        self.deploy_factor = {t: {} for t in self.tasks}
        self.base_wcet = {t: {} for t in self.tasks}
        self.task_asil_wcet_base = {t: {} for t in self.tasks}
        self.wcet_jitter = {t: {} for t in self.tasks}

        # Formal experiments use the edge WCRT directly. The factor matrix is
        # retained only for explicit communication-sensitivity experiments.
        self.rho = DEFAULT_CROSS_DOMAIN_RHO
        self.comm_component_share = {
            'local': 0.0,
            'backbone': 1.0,
            'forwarding': 0.0,
        }
        self.comm_factor = {}

        self._load_sdv_topology()
        self._generate_nodes()
        self._generate_physical_parameters()
        self._generate_comm_factors()

    def _load_sdv_topology(self):
        # Main paper setting: all tasks are treated as ASIL D inputs. This
        # gives every task the complete ASIL-decomposition candidate set and
        # aligns the experiment with the strict safety requirement used by
        # the reproduced FRA/DRG references. The scheduler still supports
        # per-task initial ASILs through req_asil and rules_map.
        for i in range(1, 32):
            self.req_asil[f'T{i}'] = 'D'

        edges = [
            ('T1', 'T27'), ('T1', 'T22'), ('T2', 'T16'), ('T3', 'T28'),
            ('T8', 'T4'), ('T9', 'T26'), ('T12', 'T21'), ('T13', 'T7'),
            ('T13', 'T29'), ('T14', 'T24'), ('T15', 'T31'), ('T18', 'T5'),
            ('T18', 'T23'), ('T18', 'T11'), ('T20', 'T19'), ('T20', 'T17'),
            ('T20', 'T30'), ('T25', 'T6'), ('T25', 'T10')
        ]
        for u, v in edges:
            self.dag_succs[u][v] = sample_formal_value('message_wcrt_us')
            self.dag_preds[v].append(u)

    def _generate_nodes(self):
        node_id = 1
        high_nodes = []
        for _ in range(self.num_high_ecus):
            node_name = f'u{node_id}'
            domain_id = f'd{len(high_nodes) + 1}'
            self.nodes[node_name] = {
                'type': 'High', 'is_high': True,
                'parent_hp': node_name,
                'domain_id': domain_id,
                'asil': 'D',
                'mem': sample_formal_value('ecu_memory_mb'),
                'lambda': sample_formal_failure_rate(),
                'cost_factor': 1.0,
                'wcet_factor': 1.0,
            }
            high_nodes.append(node_name)
            node_id += 1
        for low_idx in range(self.num_low_ecus):
            node_name = f'u{node_id}'
            parent_hp = high_nodes[low_idx % len(high_nodes)] if high_nodes else None
            domain_id = self.nodes[parent_hp]['domain_id'] if parent_hp else f'd_low_{low_idx + 1}'
            self.nodes[node_name] = {
                'type': 'Low', 'is_high': False,
                'parent_hp': parent_hp,
                'domain_id': domain_id,
                'asil': 'D',
                'mem': sample_formal_value('ecu_memory_mb'),
                'lambda': sample_formal_failure_rate(),
                'cost_factor': 1.0,
                'wcet_factor': 1.0,
            }
            node_id += 1

    def _generate_physical_parameters(self):
        for t in self.tasks:
            for level in ASIL_LEVELS:
                base_memory = sample_formal_value('task_memory_mb')
                self.task_mem[t][level] = base_memory * self.mem_scale

            ordered_costs = sample_formal_development_costs()
            self.dev_cost[t].update(zip(ASIL_LEVELS, ordered_costs))

            for n in self.nodes:
                self.deploy_factor[t][n] = 1.0

            for lvl in ASIL_LEVELS:
                self.base_wcet[t][f'L_{lvl}'] = {}
                self.wcet_jitter[t][f'L_{lvl}'] = {}
                self.task_asil_wcet_base[t][f'L_{lvl}'] = {}
                for n in self.nodes:
                    wcet = sample_formal_value('wcet_us')
                    self.task_asil_wcet_base[t][f'L_{lvl}'][n] = wcet
                    self.wcet_jitter[t][f'L_{lvl}'][n] = 1.0
                    self.base_wcet[t][f'L_{lvl}'][n] = wcet

    def recompute_wcet_from_factors(self):
        """Rebuild WCET values for an explicit execution-factor sensitivity run."""
        for t in self.tasks:
            for lvl_key in self.base_wcet[t]:
                if lvl_key not in self.task_asil_wcet_base[t]:
                    continue
                for n in self.nodes:
                    base = self.task_asil_wcet_base[t][lvl_key][n]
                    jitter = self.wcet_jitter[t].get(lvl_key, {}).get(n, 1.0)
                    self.base_wcet[t][lvl_key][n] = (
                        base * self.nodes[n].get('wcet_factor', 1.0) * jitter
                    )
        return self

    def _sample_comm_factor(self, src, dst, rng):
        """Generate the extra WCRT factor for one ECU pair."""
        if src == dst:
            return 0.0

        if self.same_comm_domain(src, dst):
            return 0.0

        return rng.uniform(0.0, self.rho)

    def _generate_comm_factors(self):
        self.comm_factor = {}
        node_list = list(self.nodes.keys())
        for i, src in enumerate(node_list):
            self.comm_factor[(src, src)] = 0.0
            for dst in node_list[i + 1:]:
                factor = self._sample_comm_factor(src, dst, random)
                self.comm_factor[(src, dst)] = factor
                self.comm_factor[(dst, src)] = factor

    def set_comm_factor_range(self, rho, seed=None):
        """Regenerate ECU-pair WCRT factors with rho as the cross-domain maximum."""
        self.rho = float(rho)
        rng = random.Random(seed) if seed is not None else random
        self.comm_factor = {}
        node_list = list(self.nodes.keys())
        for i, src in enumerate(node_list):
            self.comm_factor[(src, src)] = 0.0
            for dst in node_list[i + 1:]:
                factor = self._sample_comm_factor(src, dst, rng)
                self.comm_factor[(src, dst)] = factor
                self.comm_factor[(dst, src)] = factor
        return self

    def set_comm_factor_matrix(self, factors):
        """Use externally analysed ECU-pair factors for an arbitrary topology."""
        self.comm_factor = {}
        for src in self.nodes:
            self.comm_factor[(src, src)] = 0.0
            for dst in self.nodes:
                if src == dst:
                    continue
                if (src, dst) in factors:
                    factor = factors[(src, dst)]
                elif (dst, src) in factors:
                    factor = factors[(dst, src)]
                else:
                    raise ValueError(f'Missing communication factor for ECU pair ({src}, {dst})')
                self.comm_factor[(src, dst)] = max(0.0, float(factor))
        return self

    def same_comm_domain(self, src, dst):
        """Return True when two ECUs belong to the same HP communication domain."""
        if src == dst:
            return True
        src_domain = self.nodes.get(src, {}).get('domain_id', src)
        dst_domain = self.nodes.get(dst, {}).get('domain_id', dst)
        return src_domain == dst_domain


class ErdosRenyiDAGEnvironment(SystemEnvironment):
    """Synthetic DAG generated from an ordered Erdos-Renyi graph."""

    def __init__(
        self,
        task_count,
        edge_probability=0.9,
        seed=42,
        num_high_ecus=4,
        num_low_ecus=12,
        mem_scale=1.0,
    ):
        if task_count < 1:
            raise ValueError('task_count must be positive')
        if not 0.0 <= edge_probability <= 1.0:
            raise ValueError('edge_probability must be in [0, 1]')
        self.task_count = int(task_count)
        self.edge_probability = float(edge_probability)
        self.synthetic_seed = int(seed)
        self._edge_rng = random.Random(self.synthetic_seed)
        self._message_rng = random.Random(self.synthetic_seed + 1)
        random.seed(self.synthetic_seed)
        np.random.seed(self.synthetic_seed)
        super().__init__(
            num_high_ecus=num_high_ecus,
            num_low_ecus=num_low_ecus,
            mem_scale=mem_scale,
        )

    def _load_sdv_topology(self):
        self.tasks = [f'T{i}' for i in range(1, self.task_count + 1)]
        self.req_asil = {task: 'D' for task in self.tasks}
        self.dag_preds = defaultdict(list)
        self.dag_succs = defaultdict(dict)
        self.task_mem = {task: {} for task in self.tasks}
        self.dev_cost = {task: {} for task in self.tasks}
        self.deploy_factor = {task: {} for task in self.tasks}
        self.base_wcet = {task: {} for task in self.tasks}
        self.task_asil_wcet_base = {task: {} for task in self.tasks}
        self.wcet_jitter = {task: {} for task in self.tasks}

        for src_index, src in enumerate(self.tasks):
            for dst in self.tasks[src_index + 1:]:
                edge_score = self._edge_rng.random()
                message_wcrt = sample_formal_value(
                    'message_wcrt_us', self._message_rng
                )
                if edge_score >= self.edge_probability:
                    continue
                self.dag_succs[src][dst] = message_wcrt
                self.dag_preds[dst].append(src)


class SyntheticTGGEnvironment(SystemEnvironment):
    """
    Synthetic all-ASIL-D environment for scalability experiments.

    TGG supplies only the DAG topology. All formal task, message, and ECU
    parameters are generated by the same model as SystemEnvironment.
    """

    def __init__(
        self,
        task_count,
        ccr=1.0,
        shape=1.0,
        heterogeneity=0.5,
        acc=20,
        procs=16,
        num_high_ecus=4,
        num_low_ecus=12,
        mem_scale=1.0,
        seed=42,
        force_tgg=False,
        tgg_tag=None,
        use_python_tgg=False,
        prefer_fixed_rtgg=True,
        fixed_rtgg_dir=None,
        tgg_topology_only=False,
    ):
        self.task_count = task_count
        self.tgg_ccr = ccr
        self.tgg_shape = shape
        self.tgg_heterogeneity = heterogeneity
        self.tgg_acc = acc
        self.tgg_procs = procs
        self.synthetic_seed = seed
        self.force_tgg = force_tgg or os.environ.get("ZDLA_REGENERATE_TGG", "0") == "1"
        self.tgg_tag = tgg_tag
        self.use_python_tgg = use_python_tgg
        self.prefer_fixed_rtgg = prefer_fixed_rtgg
        self.fixed_rtgg_dir = fixed_rtgg_dir
        # Kept in the signature for old launch scripts; TGG is always
        # topology-only under the formal parameter model.
        _ = tgg_topology_only
        super().__init__(num_high_ecus=num_high_ecus, num_low_ecus=num_low_ecus, mem_scale=mem_scale)

    def _load_sdv_topology(self):
        self.tasks = [f'T{i}' for i in range(1, self.task_count + 1)]
        self.req_asil = {}
        self.dag_preds = defaultdict(list)
        self.dag_succs = defaultdict(dict)
        self.task_mem = {t: {} for t in self.tasks}
        self.dev_cost = {t: {} for t in self.tasks}
        self.deploy_factor = {t: {} for t in self.tasks}
        self.base_wcet = {t: {} for t in self.tasks}
        self.task_asil_wcet_base = {t: {} for t in self.tasks}
        self.wcet_jitter = {t: {} for t in self.tasks}

        nodes_file, procs_file, fixed_rtgg = self._resolve_tgg_files()
        try:
            if fixed_rtgg:
                self._load_tgg_edges(nodes_file)
            elif self.use_python_tgg:
                if self.force_tgg or not os.path.exists(nodes_file):
                    self._build_fallback_tgg()
                    self._write_fallback_tgg(nodes_file)
                else:
                    self._load_tgg_edges(nodes_file)
            elif self.force_tgg or not os.path.exists(nodes_file):
                generate_task_graph(
                    nodes=self.task_count,
                    acc=self.tgg_acc,
                    ccr=self.tgg_ccr,
                    procs=self.tgg_procs,
                    het=self.tgg_heterogeneity,
                    shape=self.tgg_shape,
                    output_nodes_name=nodes_file,
                    output_proc_name=procs_file,
                )
                self._load_tgg_edges(nodes_file)
            else:
                self._load_tgg_edges(nodes_file)
        except Exception as exc:
            if fixed_rtgg:
                raise
            print(f"提示：原 TGG 程序不可用 ({exc})，使用 Python TGG fallback 生成合成 DAG。")
            self._build_fallback_tgg()
            self._write_fallback_tgg(nodes_file)

        for t in self.tasks:
            self.req_asil[t] = 'D'

    def _resolve_tgg_files(self):
        if self.prefer_fixed_rtgg and not self.force_tgg:
            fixed_dir = self.fixed_rtgg_dir or DATA_TGG
            node_matches = sorted(glob.glob(os.path.join(fixed_dir, f'rtgg_nodes_{self.task_count}_*.txt')))
            if node_matches:
                return node_matches[0], None, True
            if self.fixed_rtgg_dir:
                raise FileNotFoundError(
                    f"Missing fixed rtgg files for task_count={self.task_count} in {fixed_dir}"
                )
        tag = f'_{self.tgg_tag}' if self.tgg_tag else ''
        nodes_file = os.path.join(DATA_TGG, f'exp4_tgg_nodes_{self.task_count}{tag}.txt')
        procs_file = os.path.join(DATA_TGG, f'exp4_tgg_procs_{self.task_count}{tag}.txt')
        return nodes_file, procs_file, False

    def _load_tgg_edges(self, path):
        with open(path, encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        for line in lines[2:]:
            parts = line.split()
            if len(parts) < 3:
                continue
            u_idx, v_idx = int(parts[0]), int(parts[1])
            u, v = f'T{u_idx}', f'T{v_idx}'
            if u in self.task_mem and v in self.task_mem:
                self.dag_succs[u][v] = sample_formal_value(
                    'message_wcrt_us'
                )
                self.dag_preds[v].append(u)

    def _build_fallback_tgg(self):
        """Fallback DAG generator with TGG-style knobs for non-Linux hosts."""
        depth = max(3, int(round(math.sqrt(self.task_count) * max(self.tgg_shape, 0.2))))
        depth = min(depth, self.task_count)
        layers = [[] for _ in range(depth)]
        for idx, task in enumerate(self.tasks):
            layer_idx = min(depth - 1, int(idx * depth / self.task_count))
            layers[layer_idx].append(task)

        edge_prob = min(0.9, max(0.05, self.tgg_acc / 100.0))
        def add_edge(u, v):
            if v in self.dag_succs[u]:
                return
            comm = sample_formal_value('message_wcrt_us')
            self.dag_succs[u][v] = comm
            self.dag_preds[v].append(u)

        for layer_idx in range(depth - 1):
            src_layers = layers[layer_idx]
            dst_layers = layers[layer_idx + 1]
            for u in src_layers:
                for v in dst_layers:
                    if random.random() < edge_prob:
                        add_edge(u, v)
                if layer_idx + 2 < depth:
                    for v in layers[layer_idx + 2]:
                        if random.random() < edge_prob * 0.25:
                            add_edge(u, v)

        for layer_idx in range(1, depth):
            prev_candidates = [t for layer in layers[:layer_idx] for t in layer]
            for v in layers[layer_idx]:
                if not self.dag_preds[v] and prev_candidates:
                    add_edge(random.choice(prev_candidates), v)

        for layer_idx in range(depth - 1):
            next_candidates = [t for layer in layers[layer_idx + 1:] for t in layer]
            for u in layers[layer_idx]:
                if not self.dag_succs[u] and next_candidates:
                    add_edge(u, random.choice(next_candidates))

    def _write_fallback_tgg(self, nodes_file):
        """Persist fallback TGG data so reruns have auditable graph files."""
        os.makedirs(DATA_TGG, exist_ok=True)
        with open(nodes_file, "w", encoding="utf-8") as f:
            f.write(f"{self.task_count}\n")
            f.write("src dst comm\n")
            for src in self.tasks:
                src_idx = int(src[1:])
                for dst, comm_us in sorted(self.dag_succs[src].items(), key=lambda item: int(item[0][1:])):
                    dst_idx = int(dst[1:])
                    f.write(f"{src_idx} {dst_idx} {comm_us / 25.0:.8f}\n")


def build_formal_environment(seed=42, num_high_ecus=4, num_low_ecus=12):
    """Build the 31-task environment with the manuscript's formal inputs."""
    random.seed(seed)
    np.random.seed(seed)
    return SystemEnvironment(
        num_high_ecus=num_high_ecus,
        num_low_ecus=num_low_ecus,
    )


# =====================================================================
# 2. 核心调度引擎：Phase 1(FRA/DARA) + Phase 2(DRG/DTRG)
# =====================================================================
class MasterScheduler:
    def __init__(
        self,
        env: SystemEnvironment,
        R_req_G,
        RT_req,
        weights=None,
        phase1_mode=PAPER_PHASE1_MODE,
        phase2_mode=PAPER_PHASE2_MODE,
        phase2_task_order='aft_desc',
        p_max=None,
        phase2_max_passes=None,
        reliability_transfer='equal',
        replica_finish_mode='sync',
        phase1_mapping=PAPER_PHASE1_MAPPING,
        pair_pruning=True,
        dd_state_dominance=True,
        rollout_width=None,
        rollout_state_cache=False,
        pair_order=PAPER_PAIR_ORDER,
        pair_scope='path',
        pair_candidate_cache=True,
        pair_window_cache=True,
        pair_combination_scan='nested',
        pair_move_cache=False,
        replica_symmetry=True,
        lazy_pair_candidates=True,
        phase1_eft_pruning=True,
        phase1_reliability_pruning=True,
        phase1_scheme_screening=False,
        blocker_diagnostic_limit=64,
        blocker_partner_limit=4,
        literature_direct_cost=False,
    ):
        self.env = env
        self.R_req_G = R_req_G
        self.RT_req = RT_req
        self.phase1_mode = phase1_mode
        self.phase2_mode = phase2_mode
        if phase2_task_order not in {'aft_desc', 'rank_desc'}:
            raise ValueError(
                "phase2_task_order must be 'aft_desc' or 'rank_desc'"
            )
        self.phase2_task_order = phase2_task_order
        self.weights = weights or {
            'w_time': 0.03,
            'w_high': 0.15,
            'w_node': 0.02,
            'w_cost': 0.80,
        }
        # Legacy hook for optional Phase-1 candidate-pool experiments. The
        # paper method leaves this unset and uses one representative per ASIL
        # decomposition scheme.
        self.p_max = p_max
        self.phase2_max_passes = phase2_max_passes
        self.reliability_transfer = reliability_transfer
        self.replica_finish_mode = replica_finish_mode
        self.pair_pruning = pair_pruning
        self.dd_state_dominance = dd_state_dominance
        if pair_order not in {'gain', 'aft_desc', 'aft_asc'}:
            raise ValueError(
                "pair_order must be 'gain', 'aft_desc', or 'aft_asc'"
            )
        self.pair_order = pair_order
        if pair_scope not in {
            'path',
            'edge',
            'aft_adjacent',
            'all',
            'aft_path_neighbor',
            'resource_conflict',
            'blocker_guided',
            'cost_bound_all',
            'union_neighbor',
        }:
            raise ValueError(
                "pair_scope must be 'path', 'edge', 'aft_adjacent', 'all', "
                "'aft_path_neighbor', 'resource_conflict', "
                "'blocker_guided', 'cost_bound_all', or 'union_neighbor'"
            )
        self.pair_scope = pair_scope
        self.pair_candidate_cache = bool(pair_candidate_cache)
        self.pair_window_cache = bool(pair_window_cache)
        self.pair_move_cache = bool(pair_move_cache)
        self.replica_symmetry = bool(replica_symmetry)
        self.lazy_pair_candidates = bool(lazy_pair_candidates)
        self.phase1_eft_pruning = bool(phase1_eft_pruning)
        self.phase1_reliability_pruning = bool(
            phase1_reliability_pruning
        )
        self.phase1_scheme_screening = bool(phase1_scheme_screening)
        self.blocker_diagnostic_limit = (
            None
            if blocker_diagnostic_limit is None
            else max(1, int(blocker_diagnostic_limit))
        )
        self.blocker_partner_limit = (
            None
            if blocker_partner_limit is None
            else max(1, int(blocker_partner_limit))
        )
        self.literature_direct_cost = bool(literature_direct_cost)
        if pair_combination_scan not in {'heap', 'nested'}:
            raise ValueError(
                "pair_combination_scan must be 'heap' or 'nested'"
            )
        self.pair_combination_scan = pair_combination_scan
        if phase1_mapping not in {
            'joint',
            'joint_pbsa',
            'sequential',
            'dual_path',
        }:
            raise ValueError(
                "phase1_mapping must be 'joint', 'joint_pbsa', "
                "'sequential', or 'dual_path'"
            )
        self.phase1_mapping = phase1_mapping
        if (
            self.phase1_mapping == 'joint_pbsa'
            and self.phase1_mode
            not in {'eft', 'predictive_eft', 'rollout_eft', 'rollout_scheme'}
        ):
            raise ValueError(
                "joint_pbsa currently requires phase1_mode='eft' or "
                "'predictive_eft', 'rollout_eft', or 'rollout_scheme'"
            )
        self.rollout_width = (
            None if rollout_width is None else max(1, int(rollout_width))
        )
        self.rollout_state_cache = bool(rollout_state_cache)
        # Each task enumerates the decomposition candidates induced by its
        # initial ASIL. The main experiments set all initial ASILs to D, while
        # the same mechanism remains valid for heterogeneous initial ASILs.
        self.rules_map = {
            'D': [('D',), ('C', 'A'), ('B', 'B'), ('B', 'A', 'A'), ('A', 'A', 'A', 'A')],
            'C': [('C',), ('B', 'A'), ('A', 'A', 'A')],
            'B': [('B',), ('A', 'A')],
            'A': [('A',)],
        }
        # Xie et al. TITS 2021 的 FRA/DRG 基线假设所有任务按 ASIL-D 功能处理，
        # 并只枚举论文 Fig. 2 中的五种 ASIL-D 分解方案。
        self.xie_rules = [('C', 'A'), ('B', 'B'), ('D',), ('B', 'A', 'A'), ('A', 'A', 'A', 'A')]
        self._cache_node_props()
        self.rank_u = self._calculate_rank_u()
        self.rank_u_xie = self._calculate_rank_u(force_asil='D')
        self._predictive_profiles = None
        self._pair_scope_cache = {}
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

    def _canonical_pair(self, task_a, task_b):
        if self._task_index[task_a] <= self._task_index[task_b]:
            return task_a, task_b
        return task_b, task_a

    def _path_related_pair_set(self):
        """Task pairs where one task is a direct or indirect predecessor."""
        cached = self._pair_scope_cache.get(self.pair_scope)
        if cached is not None:
            return cached
        cache_scope = self.pair_scope
        if cache_scope in {'aft_path_neighbor', 'union_neighbor'}:
            cache_scope = 'path'
            cached = self._pair_scope_cache.get(cache_scope)
            if cached is not None:
                return cached
        if cache_scope in {'resource_conflict', 'blocker_guided'}:
            cache_scope = 'all'
            cached = self._pair_scope_cache.get(cache_scope)
            if cached is not None:
                return cached
        if cache_scope == 'edge':
            pairs = set()
            for task, succs in self.env.dag_succs.items():
                for succ in succs:
                    pairs.add(self._canonical_pair(task, succ))
            self._pair_scope_cache[cache_scope] = pairs
            return pairs
        if cache_scope == 'all':
            pairs = set()
            for idx, task_a in enumerate(self.env.tasks):
                for task_b in self.env.tasks[idx + 1:]:
                    pairs.add((task_a, task_b))
            self._pair_scope_cache[cache_scope] = pairs
            return pairs

        reachable = {task: set() for task in self.env.tasks}

        def dfs(src, node):
            for succ in self.env.dag_succs.get(node, {}):
                if succ in reachable[src]:
                    continue
                reachable[src].add(succ)
                dfs(src, succ)

        for task in self.env.tasks:
            dfs(task, task)

        pairs = set()
        for task, succs in reachable.items():
            for succ in succs:
                pairs.add(self._canonical_pair(task, succ))
        self._pair_scope_cache[cache_scope] = pairs
        return pairs

    # -----------------------------------------------------------------
    # 公共基础函数
    # -----------------------------------------------------------------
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

    @staticmethod
    def _legacy_node_cross_mapping(p1, p2):
        return any(a != b for a in p1 for b in p2)

    def _release_finish(self, replica_finishes):
        if not replica_finishes:
            return 0.0
        if self.replica_finish_mode == 'async_first':
            return min(replica_finishes)
        return max(replica_finishes)

    def _release_finish_from_intervals(self, intervals):
        return self._release_finish([e for _, _, e in intervals])

    def _is_cross_mapping(self, p1, p2):
        # This indicator records whether a dependency crosses ECU boundaries.
        return self._legacy_node_cross_mapping(p1, p2)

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

    def _task_budget_weight(self, task):
        """Upward-rank weight retained for the supplemental transfer ablation."""
        rank_sum = sum(max(self.rank_u[t], 1e-12) for t in self.env.tasks)
        rank_part = max(self.rank_u[task], 1e-12) / max(rank_sum, 1e-12)
        return rank_part

    def _dynamic_task_reliability(self, task, remaining_tasks, finished_r_prod):
        """Supplemental inverse-rank reliability-transfer variant.

        Higher-rank tasks receive a smaller exponent, which yields a stricter
        local reliability requirement than equal transfer.  The main paper
        scheduler uses ``reliability_transfer='equal'``.
        """
        remaining_r = min(1.0, max(0.0, self.R_req_G / (finished_r_prod + 1e-15)))
        inv_weights = {
            t: 1.0 / max(self._task_budget_weight(t), 1e-12)
            for t in remaining_tasks
        }
        inv_sum = sum(inv_weights.values())
        exponent = inv_weights[task] / max(inv_sum, 1e-12)
        return min(1.0, max(0.0, remaining_r ** exponent))

    def _task_reliability_upper_bound(self, task, mem_used):
        """Fast optimistic task-level reliability upper bound.

        This is used only by the supplemental Rmax-aware transfer pilot.  It
        relaxes future-task competition and replica node separation while still
        respecting each replica's ASIL capability and current memory state.
        """
        best_r = 0.0
        for rule in self.rules_map[self.env.req_asil[task]]:
            fail_p = 1.0
            for asil in rule:
                valid = self._irs_ial_filter(
                    asil=asil,
                    check_asil=True,
                    check_mem=True,
                    mem_used=mem_used,
                    task_mem_req=self.env.task_mem[task][asil],
                )
                if not valid:
                    fail_p = None
                    break
                min_fail = min(
                    1.0
                    - math.exp(
                        -self._n_lambda[node]
                        * self.env.base_wcet[task][f'L_{asil}'][node]
                    )
                    for node in valid
                )
                fail_p *= min_fail
            if fail_p is None:
                continue
            best_r = max(best_r, 1.0 - fail_p)
        return best_r

    def _rmax_task_reliability(self, future_tasks, finished_r_prod, mem_used):
        """Transfer the system reliability goal using future task Rmax values."""
        future_prod = 1.0
        for task in future_tasks:
            future_prod *= self._task_reliability_upper_bound(task, mem_used)
        denom = finished_r_prod * future_prod
        if denom <= 1e-300:
            return 1.0
        return min(1.0, max(0.0, self.R_req_G / (denom + 1e-15)))

    def _build_predictive_profiles(self):
        """Build an optimistic deployability-aware successor-cost table."""
        if self._predictive_profiles is not None:
            return self._predictive_profiles

        r_up = self.R_req_G ** (1.0 / len(self.env.tasks))
        min_duration = {}
        min_single = {}
        placement_options = {}

        for task in self.env.tasks:
            best_any = float('inf')
            best_single = {}
            task_options = []
            for rule in self.rules_map[self.env.req_asil[task]]:
                node_lists = []
                for asil in rule:
                    valid = [
                        node
                        for node in self.env.nodes
                        if self._n_asil_val[node] >= self.env.asil_val[asil]
                        and self.env.task_mem[task][asil] <= self._n_mem[node] + 1e-12
                    ]
                    if not valid:
                        break
                    node_lists.append(valid)
                if len(node_lists) != len(rule):
                    continue

                for placement in self._iter_placements(node_lists, rule):
                    if self._task_reliability(task, rule, placement) + 1e-15 < r_up:
                        continue
                    duration = max(
                        self.env.base_wcet[task][f'L_{asil}'][node]
                        for asil, node in zip(rule, placement)
                    )
                    best_any = min(best_any, duration)
                    task_options.append({
                        'rule': rule,
                        'placement': placement,
                        'duration': duration,
                    })
                    if len(rule) == 1:
                        node = placement[0]
                        best_single[node] = min(
                            best_single.get(node, float('inf')),
                            duration,
                        )

            if not math.isfinite(best_any):
                best_any = min(
                    self.env.base_wcet[task][f'L_{self.env.req_asil[task]}'].values()
                )
            min_duration[task] = best_any
            min_single[task] = best_single
            task_options.sort(key=lambda opt: (opt['duration'], opt['rule'], opt['placement']))
            if len(task_options) > 128:
                kept = task_options[:128]
                seen = {opt['placement'] for opt in kept}
                # Keep exact single-replica same-node options because they are
                # the only options that can make same-ECU communication zero
                # under the deployment-related message-WCRT model.
                for opt in task_options[128:]:
                    if len(opt['placement']) == 1 and opt['placement'] not in seen:
                        kept.append(opt)
                        seen.add(opt['placement'])
                task_options = kept
            placement_options[task] = task_options

        downstream = {}

        def optimistic_tail(task):
            if task in downstream:
                return downstream[task]
            if not self.env.dag_succs[task]:
                downstream[task] = 0.0
                return 0.0
            downstream[task] = max(
                comm + min_duration[succ] + optimistic_tail(succ)
                for succ, comm in self.env.dag_succs[task].items()
            )
            return downstream[task]

        for task in self.env.tasks:
            optimistic_tail(task)

        self._predictive_profiles = {
            'min_duration': min_duration,
            'min_single': min_single,
            'downstream': downstream,
            'placement_options': placement_options,
            'transition_cache': {},
        }
        return self._predictive_profiles

    def _predictive_successor_transition(self, comm, placement, succ, profiles):
        """Best optimistic transition from a current placement to a successor."""
        key = (comm, tuple(placement), succ)
        cache = profiles['transition_cache']
        if key in cache:
            return cache[key]

        best_transition = comm + profiles['min_duration'][succ]
        for option in profiles['placement_options'].get(succ, ()):
            transition = (
                self._hier_comm(
                    comm,
                    tuple(placement),
                    option['placement'],
                    'DARA',
                )
                + option['duration']
            )
            if transition < best_transition:
                best_transition = transition

        cache[key] = best_transition
        return best_transition

    def _predictive_candidate_score(self, task, placement, finish):
        """Insertion EFT plus a PEFT-inspired optimistic successor tail."""
        profiles = self._build_predictive_profiles()
        if not self.env.dag_succs[task]:
            return finish

        successor_terms = []
        for succ, comm in self.env.dag_succs[task].items():
            best_transition = self._predictive_successor_transition(
                comm,
                placement,
                succ,
                profiles,
            )
            successor_terms.append(
                best_transition + profiles['downstream'][succ]
            )
        return finish + max(successor_terms)

    def _irs_ial_filter(self, asil, check_asil, check_mem, mem_used, task_mem_req):
        """
        Phase 1/2 通用候选节点预筛选。
        只做硬资源过滤：ASIL 资质 + 内存容量。
        实时可插入性不要在这里粗筛，Phase 2 由 _insert_in_gap 精确判断。
        """
        asil_thresh = self.env.asil_val[asil] if check_asil else 0
        valid = []
        for n in self.env.nodes:
            if check_asil and asil_thresh > self._n_asil_val[n]:
                continue
            if check_mem and mem_used[n] + task_mem_req > self._n_mem[n] + 1e-12:
                continue
            valid.append(n)
        return valid

    def _preserves_replica_symmetry(self, rule, replica_idx, placement, node):
        if not self.replica_symmetry:
            return True
        asil = rule[replica_idx]
        for previous in range(replica_idx - 1, -1, -1):
            if rule[previous] != asil:
                continue
            if previous >= len(placement):
                return True
            previous_node = placement[previous]
            if previous_node is None:
                return True
            return self._n_order[node] > self._n_order[previous_node]
        return True

    def _iter_placements(self, cands, rule=None):
        placements = (
            p for p in itertools.product(*cands)
            if len(set(p)) == len(p)
        )
        if rule is None or not self.replica_symmetry:
            return placements
        return (
            placement
            for placement in placements
            if all(
                self._preserves_replica_symmetry(
                    rule,
                    replica_idx,
                    placement,
                    placement[replica_idx],
                )
                for replica_idx in range(len(rule))
            )
        )

    def _iter_pbsa_placements(
        self,
        task,
        rule,
        candidate_lists,
        dynamic_r,
        search_state,
        node_time,
        task_aft,
    ):
        """Yield complete mappings after lossless Phase-1 branch-and-bound.

        The reliability upper bound is optimistic because each remaining
        replica independently selects its most reliable unused ECU. EFT is
        evaluated exactly only for complete mappings, because the paper DARA
        mode compares ASIL-scheme representatives with suffix lookahead.
        """
        replica_count = len(rule)
        placement = [None] * replica_count
        used_nodes = set()
        fail_maps = []
        fail_orders = []
        for replica_idx, asil in enumerate(rule):
            fail_map = {}
            for node in candidate_lists[replica_idx]:
                wcet = self.env.base_wcet[task][f'L_{asil}'][node]
                fail = 1.0 - math.exp(-self._n_lambda[node] * wcet)
                fail_map[node] = fail
            fail_maps.append(fail_map)
            fail_orders.append(
                sorted((fail_map[node], node) for node in candidate_lists[replica_idx])
            )
        same_asil_prefix = [
            len(set(rule[:depth])) <= 1
            for depth in range(replica_count + 1)
        ]
        dd_seen = [set() for _ in range(replica_count + 1)]
        optimistic_ready = max(
            (task_aft[pred] for pred in self.env.dag_preds[task]),
            default=0.0,
        )

        def optimistic_reliability_bound(depth, partial_fail):
            optimistic_fail = partial_fail
            for replica_idx in range(depth, replica_count):
                min_fail = None
                for fail, node in fail_orders[replica_idx]:
                    if node not in used_nodes:
                        min_fail = fail
                        break
                if min_fail is None:
                    return None
                optimistic_fail *= min_fail

            return 1.0 - optimistic_fail

        def optimistic_eft_bound(depth):
            finish_bound = 0.0
            for replica_idx in range(depth):
                asil = rule[replica_idx]
                node = placement[replica_idx]
                wcet = self.env.base_wcet[task][f'L_{asil}'][node]
                finish_bound = max(
                    finish_bound,
                    max(optimistic_ready, node_time[node]) + wcet,
                )
            for replica_idx in range(depth, replica_count):
                asil = rule[replica_idx]
                best_finish = min(
                    (
                        max(optimistic_ready, node_time[node])
                        + self.env.base_wcet[task][f'L_{asil}'][node]
                        for node in candidate_lists[replica_idx]
                        if node not in used_nodes
                    ),
                    default=float('inf'),
                )
                finish_bound = max(finish_bound, best_finish)
            return finish_bound

        def visit(depth, partial_fail):
            search_state['partial_nodes'] += 1
            reliability_ub = optimistic_reliability_bound(depth, partial_fail)
            if reliability_ub is None:
                search_state['deployability_pruned'] += 1
                return

            can_meet_requirement = reliability_ub + 1e-15 >= dynamic_r
            if (
                self.phase1_reliability_pruning
                and not can_meet_requirement
                and reliability_ub
                <= search_state['best_fallback_r'] + 1e-15
            ):
                search_state['reliability_pruned'] += 1
                return

            best_rule_finish = search_state['best_finish_by_rule'].get(
                tuple(rule),
                float('inf'),
            )
            if (
                self.phase1_eft_pruning
                and self.phase1_mode == 'rollout_scheme'
                and can_meet_requirement
                and optimistic_eft_bound(depth) >= best_rule_finish - 1e-12
            ):
                search_state['eft_bound_pruned'] += 1
                return

            if (
                self.dd_state_dominance
                and same_asil_prefix[depth]
            ):
                state_key = frozenset(used_nodes)
                if state_key in dd_seen[depth]:
                    search_state['dd_state_pruned'] += 1
                    return
                dd_seen[depth].add(state_key)
                search_state['dd_frontier_added'] += 1
                search_state['dd_frontier_max'] = max(
                    search_state['dd_frontier_max'],
                    1,
                )

            if depth == replica_count:
                search_state['complete_mappings'] += 1
                yield tuple(placement), partial_fail
                return

            asil = rule[depth]
            for node in candidate_lists[depth]:
                if node in used_nodes:
                    continue
                if not self._preserves_replica_symmetry(
                    rule,
                    depth,
                    placement,
                    node,
                ):
                    continue
                placement[depth] = node
                used_nodes.add(node)
                replica_fail = fail_maps[depth][node]
                yield from visit(depth + 1, partial_fail * replica_fail)
                used_nodes.remove(node)
                placement[depth] = None

        yield from visit(0, 1.0)

    def _sequential_eft_placement(
        self,
        task,
        rule,
        candidate_lists,
        alloc,
        task_aft,
        node_time,
        node_intervals,
        algo_type,
    ):
        """Construct one placement by Xie-style sequential replica assignment.

        Replicas are processed in ascending ASIL order. Each replica selects
        the unused feasible ECU with the smallest local EFT. This preserves
        the same deployability filters as joint enumeration while reducing one
        scheme from a Cartesian-product search to at most ``m * |U|`` checks.
        """
        placement = [None] * len(rule)
        used_nodes = set()
        node_checks = 0
        replica_order = sorted(
            range(len(rule)),
            key=lambda idx: (self.env.asil_val[rule[idx]], idx),
        )
        insertion_mode = (
            algo_type == 'DARA'
            and self.phase1_mode in {'insert_eft', 'predictive_eft'}
        )

        for replica_idx in replica_order:
            asil = rule[replica_idx]
            best_node = None
            best_key = None
            for node in candidate_lists[replica_idx]:
                if node in used_nodes:
                    continue
                node_checks += 1

                ready_time = 0.0
                for pred in self.env.dag_preds[task]:
                    c_base = self.env.dag_succs[pred].get(task, 0.0)
                    pred_nodes = alloc[pred][1]
                    ready_time = max(
                        ready_time,
                        task_aft[pred]
                        + self._hier_comm(c_base, pred_nodes, (node,), algo_type),
                    )

                wcet = self.env.base_wcet[task][f'L_{asil}'][node]
                if insertion_mode:
                    start = self._earliest_gap(
                        node_intervals,
                        node,
                        ready_time,
                        wcet,
                    )
                else:
                    start = max(ready_time, node_time[node])
                finish = start + wcet
                key = (finish, wcet, str(node))
                if best_key is None or key < best_key:
                    best_key = key
                    best_node = node

            if best_node is None:
                return None, node_checks
            placement[replica_idx] = best_node
            used_nodes.add(best_node)

        return tuple(placement), node_checks

    def _xie_drg_reliability_ordered_placement(
        self,
        task,
        rule,
        candidate_lists,
        alloc,
        task_ast,
        task_aft,
        node_intervals,
    ):
        """Construct one Xie-style DRG placement from the FRA schedule.

        Xie's DRG first identifies the insertable ASIL levels of each ECU and
        then orders those choices by subtask reliability. Replicas are handled
        in ascending ASIL order, and an ECU already selected for another
        replica of the same original task is excluded. Each returned interval
        uses that ECU's own EST and latest-finish bound.
        """
        placement = [None] * len(rule)
        intervals = [None] * len(rule)
        used_nodes = set()
        replica_order = sorted(
            range(len(rule)),
            key=lambda idx: (self.env.asil_val[rule[idx]], idx),
        )

        for replica_idx in replica_order:
            asil = rule[replica_idx]
            best = None
            for node in candidate_lists[replica_idx]:
                if node in used_nodes:
                    continue
                ready_node = 0.0
                for pred in self.env.dag_preds[task]:
                    c_base = self.env.dag_succs[pred].get(task, 0.0)
                    ready_node = max(
                        ready_node,
                        task_aft[pred]
                        + self._hier_comm(
                            c_base,
                            alloc[pred][1],
                            (node,),
                            'DRG',
                        ),
                    )

                deadline_node = self.RT_req
                for succ, c_base in self.env.dag_succs[task].items():
                    deadline_node = min(
                        deadline_node,
                        task_ast[succ]
                        - self._hier_comm(
                            c_base,
                            (node,),
                            alloc[succ][1],
                            'DRG',
                        ),
                    )
                if deadline_node < ready_node:
                    continue

                wcet = self.env.base_wcet[task][f'L_{asil}'][node]
                inserted = self._insert_in_gap(
                    node_intervals=node_intervals,
                    n=node,
                    ready_time=ready_node,
                    deadline=deadline_node,
                    wcet=wcet,
                )
                if inserted is None:
                    continue

                start, finish = inserted
                reliability = math.exp(-self._n_lambda[node] * wcet)
                key = (-reliability, finish, wcet, str(node))
                if best is None or key < best[0]:
                    best = (key, node, start, finish)

            if best is None:
                return None
            _, node, start, finish = best
            placement[replica_idx] = node
            intervals[replica_idx] = (node, start, finish)
            used_nodes.add(node)

        return tuple(placement), tuple(intervals)

    @staticmethod
    def _earliest_gap(node_intervals, n, ready_time, wcet):
        """Phase 1 可用：不限制局部 deadline，只找 earliest non-overlap start。"""
        intervals = node_intervals.get(n, [])
        curr = ready_time
        for s, e in intervals:
            if curr + wcet <= s:
                return curr
            curr = max(curr, e)
        return curr

    @staticmethod
    def _insert_in_gap(node_intervals, n, ready_time, deadline, wcet):
        """
        Phase 2 的真正 slack insertion：
        在节点 n 的空闲区间中寻找最早可插入位置，要求：
        start >= ready_time 且 start+wcet <= deadline 且不与已有任务重叠。
        假定 node_intervals[n] 始终按起始时间排序。
        """
        if deadline < ready_time:
            return None

        intervals = node_intervals.get(n, [])
        curr = ready_time
        for s, e in intervals:
            if curr + wcet <= s and curr + wcet <= deadline:
                return curr, curr + wcet
            curr = max(curr, e)

        if curr + wcet <= deadline:
            return curr, curr + wcet
        return None

    def _memory_check_violation(self, mem_used):
        for n in self.env.nodes:
            if mem_used[n] > self.env.nodes[n]['mem'] + 1e-9:
                return True
        return False

    def _asil_check_violation(self, alloc):
        for _, (rule, nodes) in alloc.items():
            for a, n in zip(rule, nodes):
                if self.env.asil_val[a] > self.env.asil_val[self.env.nodes[n]['asil']]:
                    return True
        return False

    def _task_reliability(self, task, rule, nodes):
        if len(nodes) != len(set(nodes)):
            return 0.0
        fail_p = 1.0
        for a, n in zip(rule, nodes):
            w = self.env.base_wcet[task][f'L_{a}'][n]
            fail_p *= (1.0 - math.exp(-self._n_lambda[n] * w))
        return 1.0 - fail_p

    def _scheme_cost(self, task, rule):
        """Scheme-level cost kept only for reference."""
        return sum(self.env.dev_cost[task][a] for a in rule)

    def _replica_cost(self, task, asil, node, xie_cost=False):
        """Return one replica's task/ASIL-related development cost."""
        if xie_cost:
            return self.env.dev_cost[task][asil]
        return (
            self.env.dev_cost[task][asil]
            * self.env.deploy_factor[task][node]
        )

    def _allocation_cost(self, task, rule, nodes, xie_cost=False):
        return sum(
            self._replica_cost(task, a, n, xie_cost=xie_cost)
            for a, n in zip(rule, nodes)
        )

    def _total_cost(self, alloc, xie_cost=False):
        return sum(
            self._allocation_cost(t, alloc[t][0], alloc[t][1], xie_cost=xie_cost)
            for t in self.env.tasks
        )

    def _high_memory_share(self, mem_used):
        high_mem = sum(mem_used[n] for n in self.env.nodes if self._n_is_high[n])
        low_mem = sum(mem_used[n] for n in self.env.nodes if not self._n_is_high[n])
        total_mem = high_mem + low_mem
        if total_mem <= 1e-12:
            return 0.0, 0.0
        return high_mem / total_mem * 100.0, low_mem / total_mem * 100.0

    def _candidate_high_memory_share(self, task, rule, nodes):
        total_mem = sum(self.env.task_mem[task][a] for a in rule)
        if total_mem <= 1e-12:
            return 0.0
        high_mem = sum(
            self.env.task_mem[task][a]
            for a, n in zip(rule, nodes)
            if self._n_is_high[n]
        )
        return high_mem / total_mem

    def _precedence_constraints_hold(
        self,
        alloc,
        alloc_intervals,
        task_ast,
        task_aft,
    ):
        """Check every destination subtask against its own message delay."""
        for src, succs in self.env.dag_succs.items():
            if src not in alloc:
                continue
            for dst, c_base in succs.items():
                if dst not in alloc:
                    continue

                dst_intervals = alloc_intervals.get(dst, ())
                if len(dst_intervals) == len(alloc[dst][1]):
                    for dst_node, start, _finish in dst_intervals:
                        comm = self._hier_comm(
                            c_base,
                            alloc[src][1],
                            (dst_node,),
                        )
                        if start + 1e-9 < task_aft[src] + comm:
                            return False
                    continue

                # Backward compatibility for archived states without
                # replica-level intervals.
                comm = self._hier_comm(
                    c_base,
                    alloc[src][1],
                    alloc[dst][1],
                )
                if task_ast[dst] + 1e-9 < task_aft[src] + comm:
                    return False
        return True

    def _finalize_state(self, state):
        alloc = state['alloc']
        mem_used = state['mem_used']
        actual_r_vals = state['actual_r_vals']
        task_ast = state['task_ast']
        task_aft = state['task_aft']
        xie_cost_mode = state.get('cost_mode') == 'xie'
        complete = all(
            t in alloc and t in actual_r_vals and t in task_aft
            for t in self.env.tasks
        )
        status = state.get('status', 'OK')
        if not complete:
            return {
                'status': status if status != 'OK' else 'SCHEDULE_FAIL',
                'cost': 0,
                'wcrt': 0.0,
                'rel_val': 0.0,
                'high_pct': 0,
                'low_pct': 0,
                'mem_ok': not self._memory_check_violation(mem_used),
                'asil_ok': not self._asil_check_violation(alloc),
                'replica_independence_ok': all(
                    len(placement) == len(set(placement))
                    for _rule, placement in alloc.values()
                ),
                'RT_req': self.RT_req,
                'R_req': self.R_req_G,
                'phase1_mapping': state.get(
                    'phase1_mapping',
                    self.phase1_mapping,
                ),
                'phase1_mapping_checks': state.get(
                    'phase1_mapping_checks',
                    0,
                ),
                'phase1_complete_candidates': state.get(
                    'phase1_complete_candidates',
                    0,
                ),
                'phase1_mapping_search_runtime_ms': state.get(
                    'phase1_mapping_search_runtime_ms',
                    0.0,
                ),
                'phase1_pruning_stats': deepcopy(
                    state.get('phase1_pruning_stats', {})
                ),
                'pair_search_stats': deepcopy(
                    state.get('pair_search_stats', {})
                ),
            }

        actual_rel_log = sum(math.log(max(actual_r_vals[t], 1e-300)) for t in self.env.tasks)
        actual_rel = math.exp(actual_rel_log)
        wcrt = max(task_aft.values()) if task_aft else 0.0
        alloc_intervals = state.get('alloc_intervals', {})
        precedence_ok = self._precedence_constraints_hold(
            alloc,
            alloc_intervals,
            task_ast,
            task_aft,
        )
        replica_independence_ok = all(
            len(placement) == len(set(placement))
            for _rule, placement in alloc.values()
        )
        high_pct, low_pct = self._high_memory_share(mem_used)
        edge_count = 0
        cross_count = 0
        for src, succs in self.env.dag_succs.items():
            if src not in alloc:
                continue
            for dst in succs:
                if dst not in alloc:
                    continue
                edge_count += 1
                if self._is_cross_mapping(alloc[src][1], alloc[dst][1]):
                    cross_count += 1
        if status == 'OK' and not precedence_ok:
            status = 'PREC_FAIL_FINAL'
        if status == 'OK' and not replica_independence_ok:
            status = 'REPLICA_ISOLATION_FAIL_FINAL'

        return {
            'status': status,
            'cost': self._total_cost(alloc, xie_cost=xie_cost_mode) if alloc else 0,
            'wcrt': wcrt,
            'rel_val': actual_rel,
            # Backward-compatible field names; values are memory-resource shares,
            # not replica-count shares.
            'high_pct': high_pct,
            'low_pct': low_pct,
            'cross_edge_pct': (cross_count / edge_count * 100) if edge_count else 0,
            # FRA/DRG share the same platform timing/cost inputs but do not
            # enforce ASIL capability or memory constraints during search. We
            # still report posterior violations so figures do not imply
            # deployability.
            'mem_ok': not self._memory_check_violation(mem_used),
            'asil_ok': not self._asil_check_violation(alloc),
            'replica_independence_ok': replica_independence_ok,
            'RT_req': self.RT_req,
            'R_req': self.R_req_G,
            'precedence_ok': precedence_ok,
            'phase1_mapping': state.get(
                'phase1_mapping',
                self.phase1_mapping,
            ),
            'phase1_mapping_checks': state.get(
                'phase1_mapping_checks',
                0,
            ),
            'phase1_complete_candidates': state.get(
                'phase1_complete_candidates',
                0,
            ),
            'phase1_mapping_search_runtime_ms': state.get(
                'phase1_mapping_search_runtime_ms',
                0.0,
            ),
            'phase1_pruning_stats': deepcopy(
                state.get('phase1_pruning_stats', {})
            ),
            'pair_search_stats': deepcopy(
                state.get('pair_search_stats', {})
            ),
        }

    # -----------------------------------------------------------------
    # 统一入口：DRG 从 FRA 初始调度出发；DTRG 从 DARA 初始调度出发。
    # -----------------------------------------------------------------
    def solve_scheduler(self, algo_type):
        algo_type = algo_type.upper()
        if algo_type in {'FRA', 'FRA_XIE'}:
            state = self._solve_phase1('FRA')
            return self._finalize_state(state)
        if algo_type == 'DARA':
            state = self._solve_phase1('DARA')
            return self._finalize_state(state)
        if algo_type in {'DRG', 'DRG_XIE'}:
            state = self._solve_phase1('FRA')
            if state.get('status') != 'OK':
                return self._finalize_state(state)
            refined = self._solve_phase2(state, 'DRG')
            return self._finalize_state(refined)
        if algo_type == 'DTRG':
            state = self._solve_phase1('DARA')
            if state.get('status') != 'OK':
                return self._finalize_state(state)
            refined = self._solve_phase2(state, 'DTRG')
            return self._finalize_state(refined)
        raise ValueError(f'Unknown algorithm type: {algo_type}')

    # -----------------------------------------------------------------
    # Phase 1：FRA / DARA 前向列表调度
    # -----------------------------------------------------------------
    def _solve_phase1_dual_path(self, eft_abs_tol=1e-9, eft_rel_tol=0.0):
        """Run DARA's dual-path Phase-1 candidate construction.

        The sequential path gives a low-cost reference assignment. The complete
        mapping path evaluates the deployability-aware joint replica-mapping
        space with suffix rollout. The selected path is the feasible one with
        the smaller WCRT under the same constraints.
        """
        original_mapping = self.phase1_mapping
        states = []
        try:
            for mapping in ('sequential', 'joint_pbsa'):
                self.phase1_mapping = mapping
                state = self._solve_phase1(
                    'DARA',
                    eft_abs_tol=eft_abs_tol,
                    eft_rel_tol=eft_rel_tol,
                )
                result = self._finalize_state(state)
                complete = (
                    result.get('cost', 0) > 0
                    and result.get('wcrt', 0) > 0
                    and result.get('rel_val', 0) > 0
                )
                states.append({
                    'mapping': mapping,
                    'state': state,
                    'result': result,
                    'feasible': _is_feasible_result(result),
                    'complete': complete,
                })
        finally:
            self.phase1_mapping = original_mapping

        feasible = [item for item in states if item['feasible']]
        if feasible:
            chosen = min(
                feasible,
                key=lambda item: (
                    item['result']['wcrt'],
                    0 if item['mapping'] == 'sequential' else 1,
                ),
            )
        else:
            complete = [item for item in states if item['complete']]
            if complete:
                chosen = min(
                    complete,
                    key=lambda item: (
                        item['result']['wcrt'],
                        0 if item['mapping'] == 'sequential' else 1,
                    ),
                )
            else:
                chosen = states[-1]

        selected_state = deepcopy(chosen['state'])
        selected_state['phase1_mapping'] = 'dual_path'
        selected_state['phase1_selected_mapping'] = chosen['mapping']
        selected_state['phase1_mapping_checks'] = sum(
            item['state'].get('phase1_mapping_checks', 0)
            for item in states
        )
        selected_state['phase1_complete_candidates'] = sum(
            item['state'].get('phase1_complete_candidates', 0)
            for item in states
        )
        return selected_state

    def _solve_phase1(self, algo_type, eft_abs_tol=1e-9, eft_rel_tol=0.0):
        """
        Phase-1 rank-list scheduling.

        FRA follows Xie et al.'s full ASIL-D, append-only EFT-first behavior.
        DARA supports append-only EFT (``eft``), insertion-based EFT
        (``insert_eft``), and deployability-aware predictive EFT
        (``predictive_eft``) for controlled comparisons.
        """
        if algo_type == 'DARA' and self.phase1_mapping == 'dual_path':
            return self._solve_phase1_dual_path(
                eft_abs_tol=eft_abs_tol,
                eft_rel_tol=eft_rel_tol,
            )

        check_asil = algo_type in ['DARA']
        check_mem = algo_type in ['DARA']
        xie_baseline = algo_type == 'FRA'
        xie_cost_model = xie_baseline and not self.literature_direct_cost

        mem_used = {n: 0.0 for n in self.env.nodes}
        node_time = {n: 0.0 for n in self.env.nodes}
        node_intervals = {n: [] for n in self.env.nodes}
        task_ast = {t: 0.0 for t in self.env.tasks}
        task_aft = {t: 0.0 for t in self.env.tasks}
        alloc = {}
        alloc_intervals = {t: [] for t in self.env.tasks}
        actual_r_vals = {}
        phase1_mapping_checks = 0
        phase1_complete_candidates = 0
        phase1_mapping_search_runtime_ms = 0.0
        phase1_pruning_stats = {
            'partial_nodes': 0,
            'complete_mappings': 0,
            'deployability_pruned': 0,
            'reliability_pruned': 0,
            'eft_bound_pruned': 0,
            'dd_state_pruned': 0,
            'dd_frontier_added': 0,
            'dd_frontier_max': 0,
            'rollout_states': 0,
            'rollout_state_pruned': 0,
            'rollout_frontier_max': 0,
            'scheme_table_rows': 0,
            'scheme_static_pruned': 0,
            'scheme_reliability_pruned': 0,
            'scheme_table_runtime_ms': 0.0,
        }

        rank_map = self.rank_u_xie if xie_baseline else self.rank_u
        order = sorted(self.env.tasks, key=lambda x: rank_map[x], reverse=True)
        finished_r_prod = 1.0

        def rollout_wcrt_from_candidate(task_index, task, candidate):
            """Score a Phase-1 candidate by completing the suffix with SRA.

            This supplemental mode is intentionally lightweight: the current
            candidate is fixed, then remaining tasks are completed with the
            same cheap sequential-replica EFT rule used as the incumbent.
            """
            mem_r = deepcopy(mem_used)
            node_time_r = deepcopy(node_time)
            node_intervals_r = deepcopy(node_intervals)
            task_ast_r = deepcopy(task_ast)
            task_aft_r = deepcopy(task_aft)
            alloc_r = deepcopy(alloc)
            actual_r = deepcopy(actual_r_vals)
            finished_prod_r = finished_r_prod

            def commit(local_task, local_candidate):
                nonlocal finished_prod_r
                for asil, node in zip(local_candidate['rule'], local_candidate['p']):
                    mem_r[node] += self.env.task_mem[local_task][asil]
                for node, start, finish in local_candidate['intervals']:
                    node_time_r[node] = max(node_time_r[node], finish)
                    bisect.insort_left(
                        node_intervals_r[node],
                        (start, finish),
                        key=lambda item: item[0],
                    )
                alloc_r[local_task] = (local_candidate['rule'], local_candidate['p'])
                task_ast_r[local_task] = min(
                    start for _, start, _ in local_candidate['intervals']
                )
                task_aft_r[local_task] = local_candidate['finish']
                actual_r[local_task] = local_candidate['r_val']
                finished_prod_r *= local_candidate['r_val']

            def build_candidate(local_task, rule, placement):
                ready_t = 0.0
                for pred in self.env.dag_preds[local_task]:
                    if pred not in alloc_r:
                        return None
                    c_base = self.env.dag_succs[pred].get(local_task, 0.0)
                    pred_nodes = alloc_r[pred][1]
                    ready_t = max(
                        ready_t,
                        task_aft_r[pred]
                        + self._hier_comm(c_base, pred_nodes, placement, 'DARA'),
                    )

                fail_p = 1.0
                intervals = []
                starts = []
                finishes = []
                for asil, node in zip(rule, placement):
                    wcet = self.env.base_wcet[local_task][f'L_{asil}'][node]
                    fail_p *= 1.0 - math.exp(-self._n_lambda[node] * wcet)
                    start = max(ready_t, node_time_r[node])
                    finish = start + wcet
                    intervals.append((node, start, finish))
                    starts.append(start)
                    finishes.append(finish)
                return {
                    'rule': rule,
                    'p': placement,
                    'intervals': intervals,
                    'start': min(starts) if starts else 0.0,
                    'finish': self._release_finish(finishes),
                    'r_val': 1.0 - fail_p,
                }

            commit(task, candidate)

            for future_idx in range(task_index + 1, len(order)):
                future_task = order[future_idx]
                remaining = len(order) - future_idx - 1
                r_up = self.R_req_G ** (1.0 / len(self.env.tasks))
                future_r_up_prod = r_up ** remaining
                dynamic_r = self.R_req_G / (
                    finished_prod_r * future_r_up_prod + 1e-15
                )
                dynamic_r = min(1.0, max(0.0, dynamic_r))

                future_candidates = []
                fallback_candidates = []
                for rule in self.rules_map[self.env.req_asil[future_task]]:
                    node_lists = []
                    for asil in rule:
                        valid = self._irs_ial_filter(
                            asil=asil,
                            check_asil=True,
                            check_mem=True,
                            mem_used=mem_r,
                            task_mem_req=self.env.task_mem[future_task][asil],
                        )
                        if not valid:
                            break
                        node_lists.append(valid)
                    if len(node_lists) != len(rule):
                        continue
                    placement, _ = self._sequential_eft_placement(
                        task=future_task,
                        rule=rule,
                        candidate_lists=node_lists,
                        alloc=alloc_r,
                        task_aft=task_aft_r,
                        node_time=node_time_r,
                        node_intervals=node_intervals_r,
                        algo_type='DARA',
                    )
                    if placement is None:
                        continue
                    next_candidate = build_candidate(
                        future_task,
                        rule,
                        placement,
                    )
                    if next_candidate is None:
                        continue
                    fallback_candidates.append(next_candidate)
                    if next_candidate['r_val'] + 1e-15 >= dynamic_r:
                        future_candidates.append(next_candidate)

                if future_candidates:
                    chosen = min(
                        future_candidates,
                        key=lambda item: (item['finish'], item['rule'], item['p']),
                    )
                elif fallback_candidates:
                    chosen = max(
                        fallback_candidates,
                        key=lambda item: (item['r_val'], -item['finish']),
                    )
                else:
                    return float('inf')
                commit(future_task, chosen)

            total_rel = 1.0
            for value in actual_r.values():
                total_rel *= value
            if total_rel + 1e-15 < self.R_req_G:
                return float('inf')
            return max(task_aft_r.values()) if task_aft_r else float('inf')

        def rollout_best_candidate_with_cache(task_index, task, rollout_pool):
            """Score a rollout pool with a shared suffix state frontier.

            States from different current-task candidates are advanced through
            the same cheap SRA suffix policy.  At each suffix layer, states
            with the same future-facing boundary mapping are compared by ECU
            availability, memory use, reliability, boundary AFTs, and current
            response time.  A dominated state cannot improve the current
            rollout pool and is removed before more suffix work is spent on it.
            """
            if not rollout_pool:
                return None

            nodes_order = tuple(self.env.nodes)
            remaining_sets = [
                set(order[pos:])
                for pos in range(len(order) + 1)
            ]
            for candidate in rollout_pool:
                candidate['rollout_finish'] = float('inf')
                candidate['rollout_state_pruned'] = False

            def commit_state(state, local_task, local_candidate):
                for asil, node in zip(local_candidate['rule'], local_candidate['p']):
                    state['mem'][node] += self.env.task_mem[local_task][asil]
                for node, start, finish in local_candidate['intervals']:
                    state['node_time'][node] = max(state['node_time'][node], finish)
                    bisect.insort_left(
                        state['node_intervals'][node],
                        (start, finish),
                        key=lambda item: item[0],
                    )
                state['alloc'][local_task] = (
                    local_candidate['rule'],
                    local_candidate['p'],
                )
                state['task_ast'][local_task] = min(
                    start for _, start, _ in local_candidate['intervals']
                )
                state['task_aft'][local_task] = local_candidate['finish']
                state['finished_prod'] *= local_candidate['r_val']

            def build_candidate_from_state(state, local_task, rule, placement):
                ready_t = 0.0
                for pred in self.env.dag_preds[local_task]:
                    if pred not in state['alloc']:
                        return None
                    c_base = self.env.dag_succs[pred].get(local_task, 0.0)
                    pred_nodes = state['alloc'][pred][1]
                    ready_t = max(
                        ready_t,
                        state['task_aft'][pred]
                        + self._hier_comm(c_base, pred_nodes, placement, 'DARA'),
                    )

                fail_p = 1.0
                intervals = []
                starts = []
                finishes = []
                for asil, node in zip(rule, placement):
                    wcet = self.env.base_wcet[local_task][f'L_{asil}'][node]
                    fail_p *= 1.0 - math.exp(-self._n_lambda[node] * wcet)
                    start = max(ready_t, state['node_time'][node])
                    finish = start + wcet
                    intervals.append((node, start, finish))
                    starts.append(start)
                    finishes.append(finish)
                return {
                    'rule': rule,
                    'p': placement,
                    'intervals': intervals,
                    'start': min(starts) if starts else 0.0,
                    'finish': self._release_finish(finishes),
                    'r_val': 1.0 - fail_p,
                }

            def choose_suffix_candidate(state, future_idx):
                future_task = order[future_idx]
                remaining = len(order) - future_idx - 1
                r_up = self.R_req_G ** (1.0 / len(self.env.tasks))
                future_r_up_prod = r_up ** remaining
                dynamic_r = self.R_req_G / (
                    state['finished_prod'] * future_r_up_prod + 1e-15
                )
                dynamic_r = min(1.0, max(0.0, dynamic_r))

                future_candidates = []
                fallback_candidates = []
                for rule in self.rules_map[self.env.req_asil[future_task]]:
                    node_lists = []
                    for asil in rule:
                        valid = self._irs_ial_filter(
                            asil=asil,
                            check_asil=True,
                            check_mem=True,
                            mem_used=state['mem'],
                            task_mem_req=self.env.task_mem[future_task][asil],
                        )
                        if not valid:
                            break
                        node_lists.append(valid)
                    if len(node_lists) != len(rule):
                        continue
                    placement, _ = self._sequential_eft_placement(
                        task=future_task,
                        rule=rule,
                        candidate_lists=node_lists,
                        alloc=state['alloc'],
                        task_aft=state['task_aft'],
                        node_time=state['node_time'],
                        node_intervals=state['node_intervals'],
                        algo_type='DARA',
                    )
                    if placement is None:
                        continue
                    next_candidate = build_candidate_from_state(
                        state,
                        future_task,
                        rule,
                        placement,
                    )
                    if next_candidate is None:
                        continue
                    fallback_candidates.append(next_candidate)
                    if next_candidate['r_val'] + 1e-15 >= dynamic_r:
                        future_candidates.append(next_candidate)

                if future_candidates:
                    return min(
                        future_candidates,
                        key=lambda item: (
                            item['finish'],
                            item['rule'],
                            item['p'],
                        ),
                    )
                if fallback_candidates:
                    return max(
                        fallback_candidates,
                        key=lambda item: (item['r_val'], -item['finish']),
                    )
                return None

            def boundary_key_and_aft(state, next_idx):
                remaining = remaining_sets[next_idx]
                boundary = []
                boundary_aft = []
                for scheduled_task in sorted(state['alloc']):
                    if any(
                        succ in remaining
                        for succ in self.env.dag_succs[scheduled_task]
                    ):
                        boundary.append(
                            (
                                scheduled_task,
                                state['alloc'][scheduled_task][1],
                            )
                        )
                        boundary_aft.append(state['task_aft'][scheduled_task])
                return tuple(boundary), tuple(boundary_aft)

            def dominates(a_metrics, b_metrics):
                (
                    _a_state,
                    a_boundary_aft,
                    a_node_time,
                    a_mem,
                    a_wcrt,
                    a_rel,
                ) = a_metrics
                (
                    _b_state,
                    b_boundary_aft,
                    b_node_time,
                    b_mem,
                    b_wcrt,
                    b_rel,
                ) = b_metrics
                return (
                    all(x <= y + 1e-12 for x, y in zip(a_boundary_aft, b_boundary_aft))
                    and all(x <= y + 1e-12 for x, y in zip(a_node_time, b_node_time))
                    and all(x <= y + 1e-12 for x, y in zip(a_mem, b_mem))
                    and a_wcrt <= b_wcrt + 1e-12
                    and a_rel + 1e-15 >= b_rel
                )

            def prune_frontier(states, next_idx):
                grouped = defaultdict(list)
                for state in states:
                    key, boundary_aft = boundary_key_and_aft(state, next_idx)
                    metrics = (
                        state,
                        boundary_aft,
                        tuple(state['node_time'][node] for node in nodes_order),
                        tuple(state['mem'][node] for node in nodes_order),
                        max(state['task_aft'].values()) if state['task_aft'] else 0.0,
                        state['finished_prod'],
                    )
                    frontier = grouped[key]
                    dominated = False
                    reduced = []
                    for stored in frontier:
                        if dominates(stored, metrics):
                            dominated = True
                            break
                        if dominates(metrics, stored):
                            stored[0]['root']['rollout_state_pruned'] = True
                            phase1_pruning_stats['rollout_state_pruned'] += 1
                            continue
                        reduced.append(stored)
                    if dominated:
                        state['root']['rollout_state_pruned'] = True
                        phase1_pruning_stats['rollout_state_pruned'] += 1
                        continue
                    reduced.append(metrics)
                    grouped[key] = reduced

                pruned = []
                for frontier in grouped.values():
                    pruned.extend(item[0] for item in frontier)
                phase1_pruning_stats['rollout_frontier_max'] = max(
                    phase1_pruning_stats['rollout_frontier_max'],
                    len(pruned),
                )
                return pruned

            states = []
            for candidate in rollout_pool:
                state = {
                    'root': candidate,
                    'mem': deepcopy(mem_used),
                    'node_time': deepcopy(node_time),
                    'node_intervals': deepcopy(node_intervals),
                    'task_ast': deepcopy(task_ast),
                    'task_aft': deepcopy(task_aft),
                    'alloc': deepcopy(alloc),
                    'finished_prod': finished_r_prod,
                }
                commit_state(state, task, candidate)
                states.append(state)
            phase1_pruning_stats['rollout_states'] += len(states)
            states = prune_frontier(states, task_index + 1)

            for future_idx in range(task_index + 1, len(order)):
                next_states = []
                for state in states:
                    chosen = choose_suffix_candidate(state, future_idx)
                    if chosen is None:
                        state['root']['rollout_finish'] = float('inf')
                        continue
                    commit_state(state, order[future_idx], chosen)
                    next_states.append(state)
                phase1_pruning_stats['rollout_states'] += len(next_states)
                if not next_states:
                    break
                states = prune_frontier(next_states, future_idx + 1)

            for state in states:
                if state['finished_prod'] + 1e-15 < self.R_req_G:
                    continue
                score = (
                    max(state['task_aft'].values())
                    if state['task_aft']
                    else float('inf')
                )
                state['root']['rollout_finish'] = min(
                    state['root']['rollout_finish'],
                    score,
                )

            return min(
                rollout_pool,
                key=lambda c: (
                    c['rollout_finish'],
                    c['finish'],
                    c['tie_order'],
                ),
            )

        for idx, t in enumerate(order):
            remaining_tasks = order[idx:]
            if (
                algo_type == 'DARA'
                and self.phase1_mode == 'res'
                and self.reliability_transfer == 'weighted'
            ):
                dynamic_r = self._dynamic_task_reliability(t, remaining_tasks, finished_r_prod)
            elif (
                algo_type == 'DARA'
                and self.reliability_transfer == 'rmax'
            ):
                future_tasks = order[idx + 1:]
                dynamic_r = self._rmax_task_reliability(
                    future_tasks,
                    finished_r_prod,
                    mem_used,
                )
            else:
                remaining = len(order) - idx - 1
                r_up = self.R_req_G ** (1.0 / len(self.env.tasks))
                future_r_up_prod = r_up ** remaining
                dynamic_r = self.R_req_G / (finished_r_prod * future_r_up_prod + 1e-15)
                dynamic_r = min(1.0, max(0.0, dynamic_r))

            req_a = self.env.req_asil[t]
            rules = self.xie_rules if xie_baseline else self.rules_map[req_a]
            if algo_type == 'DARA' and self.phase1_scheme_screening:
                table_start = time.perf_counter()
                optimistic_ready = max(
                    (task_aft[pred] for pred in self.env.dag_preds[t]),
                    default=0.0,
                )
                scheme_table = []
                for rule_index, rule in enumerate(rules):
                    rule_candidates = []
                    for asil in rule:
                        valid = self._irs_ial_filter(
                            asil=asil,
                            check_asil=check_asil,
                            check_mem=check_mem,
                            mem_used=mem_used,
                            task_mem_req=self.env.task_mem[t][asil],
                        )
                        if not valid:
                            break
                        rule_candidates.append(valid)

                    statically_deployable = (
                        len(rule_candidates) == len(rule)
                        and len(set().union(*map(set, rule_candidates)))
                        >= len(rule)
                    )
                    reliability_ub = -1.0
                    eft_lb = float('inf')
                    if statically_deployable:
                        optimistic_fail = 1.0
                        replica_finish_lbs = []
                        for asil, valid in zip(rule, rule_candidates):
                            min_fail = min(
                                1.0 - math.exp(
                                    -self._n_lambda[node]
                                    * self.env.base_wcet[t][f'L_{asil}'][node]
                                )
                                for node in valid
                            )
                            optimistic_fail *= min_fail
                            replica_finish_lbs.append(min(
                                max(optimistic_ready, node_time[node])
                                + self.env.base_wcet[t][f'L_{asil}'][node]
                                for node in valid
                            ))
                        reliability_ub = 1.0 - optimistic_fail
                        eft_lb = max(replica_finish_lbs, default=0.0)
                    scheme_table.append({
                        'rule_index': rule_index,
                        'rule': rule,
                        'cands': rule_candidates,
                        'replica_count': len(rule),
                        'reliability_ub': reliability_ub,
                        'eft_lb': eft_lb,
                        'statically_deployable': statically_deployable,
                    })
                scheme_table.sort(key=lambda row: (
                    not row['statically_deployable'],
                    -row['reliability_ub'],
                    row['eft_lb'],
                    row['replica_count'],
                    row['rule_index'],
                ))
                task_search_table_runtime_ms = (
                    time.perf_counter() - table_start
                ) * 1000.0
            else:
                scheme_table = [
                    {
                        'rule_index': rule_index,
                        'rule': rule,
                        'cands': None,
                        'replica_count': len(rule),
                        'reliability_ub': 1.0,
                        'eft_lb': 0.0,
                        'statically_deployable': True,
                    }
                    for rule_index, rule in enumerate(rules)
                ]
                task_search_table_runtime_ms = 0.0
            candidates_all = []
            deployable_candidates = []
            stream_best_by_rule = {}
            stream_best_fallback = None
            task_candidate_ordinal = 0
            stream_rollout_scheme = (
                algo_type == 'DARA'
                and self.phase1_mode == 'rollout_scheme'
            )
            task_search_state = {
                'best_fallback_r': -1.0,
                'partial_nodes': 0,
                'complete_mappings': 0,
                'deployability_pruned': 0,
                'reliability_pruned': 0,
                'eft_bound_pruned': 0,
                'dd_state_pruned': 0,
                'dd_frontier_added': 0,
                'dd_frontier_max': 0,
                'rollout_states': 0,
                'rollout_state_pruned': 0,
                'rollout_frontier_max': 0,
                'scheme_table_rows': 0,
                'scheme_static_pruned': 0,
                'scheme_reliability_pruned': 0,
                'scheme_table_runtime_ms': 0.0,
                'best_finish_by_rule': {},
            }
            task_search_state['scheme_table_rows'] = len(scheme_table)
            task_search_state['scheme_table_runtime_ms'] = (
                task_search_table_runtime_ms
            )
            needs_resource_tiebreak = (
                algo_type == 'DARA'
                and self.phase1_mode in {'res', 'eft_res'}
            )
            needs_cost_tiebreak = not (
                xie_baseline
                or (
                    algo_type == 'DARA'
                    and self.phase1_mode in {
                        'eft',
                        'insert_eft',
                        'predictive_eft',
                        'rollout_eft',
                        'rollout_scheme',
                        'res',
                        'eft_res',
                    }
                )
            )

            for scheme_row in scheme_table:
                rule = scheme_row['rule']
                if not scheme_row['statically_deployable']:
                    if algo_type == 'DARA' and self.phase1_scheme_screening:
                        task_search_state['scheme_static_pruned'] += 1
                    continue
                if (
                    algo_type == 'DARA'
                    and self.phase1_scheme_screening
                    and scheme_row['reliability_ub'] + 1e-15 < dynamic_r
                    and scheme_row['reliability_ub']
                    <= task_search_state['best_fallback_r'] + 1e-15
                ):
                    task_search_state['scheme_reliability_pruned'] += 1
                    continue

                cands = scheme_row['cands']
                if cands is None:
                    cands = []
                    for asil in rule:
                        valid = self._irs_ial_filter(
                            asil=asil,
                            check_asil=check_asil,
                            check_mem=check_mem,
                            mem_used=mem_used,
                            task_mem_req=self.env.task_mem[t][asil],
                        )
                        if not valid:
                            break
                        cands.append(valid)
                    if len(cands) != len(rule):
                        continue

                # Active replication independence: 同一任务的副本不能放在同一 ECU。
                mapping_search_start = time.perf_counter()
                if xie_baseline or (
                    algo_type == 'DARA'
                    and self.phase1_mapping == 'sequential'
                ):
                    sequential_p, node_checks = self._sequential_eft_placement(
                        task=t,
                        rule=rule,
                        candidate_lists=cands,
                        alloc=alloc,
                        task_aft=task_aft,
                        node_time=node_time,
                        node_intervals=node_intervals,
                        algo_type=algo_type,
                    )
                    phase1_mapping_checks += node_checks
                    placements = () if sequential_p is None else (sequential_p,)
                elif (
                    algo_type == 'DARA'
                    and self.phase1_mapping == 'joint_pbsa'
                ):
                    placements = self._iter_pbsa_placements(
                        task=t,
                        rule=rule,
                        candidate_lists=cands,
                        dynamic_r=dynamic_r,
                        search_state=task_search_state,
                        node_time=node_time,
                        task_aft=task_aft,
                    )
                else:
                    placements = self._iter_placements(cands, rule)

                for p in placements:
                    placement_fail = None
                    if (
                        algo_type == 'DARA'
                        and self.phase1_mapping == 'joint_pbsa'
                    ):
                        p, placement_fail = p
                    if not (
                        xie_baseline
                        or (
                            algo_type == 'DARA'
                            and self.phase1_mapping == 'sequential'
                        )
                    ):
                        phase1_mapping_checks += 1
                    phase1_complete_candidates += 1
                    ready_t = 0.0
                    for pred in self.env.dag_preds[t]:
                        c_base = self.env.dag_succs[pred].get(t, 0.0)
                        pred_nodes = alloc[pred][1]
                        ready_t = max(
                            ready_t,
                            task_aft[pred]
                            + self._hier_comm(c_base, pred_nodes, p, algo_type),
                        )

                    fail_p = placement_fail if placement_fail is not None else 1.0
                    scheme_start_min = float('inf')
                    replica_finishes = []
                    temp_intervals = []
                    insertion_mode = (
                        algo_type == 'DARA'
                        and self.phase1_mode in {'insert_eft', 'predictive_eft'}
                    )
                    for a, n in zip(rule, p):
                        w = self.env.base_wcet[t][f'L_{a}'][n]
                        if placement_fail is None:
                            fail_p *= (1.0 - math.exp(-self._n_lambda[n] * w))
                        if insertion_mode:
                            start = self._earliest_gap(node_intervals, n, ready_t, w)
                        else:
                            start = max(ready_t, node_time[n])
                        finish = start + w
                        scheme_start_min = min(scheme_start_min, start)
                        replica_finishes.append(finish)
                        temp_intervals.append((n, start, finish))
                    scheme_finish = self._release_finish(replica_finishes)

                    r_val = 1.0 - fail_p
                    cost_val = (
                        self._allocation_cost(t, rule, p, xie_cost=xie_cost_model)
                        if needs_cost_tiebreak
                        else 0.0
                    )
                    if needs_resource_tiebreak:
                        mem_risk = max(
                            (mem_used[n] + self.env.task_mem[t][a])
                            / max(self._n_mem[n], 1e-12)
                            for a, n in zip(rule, p)
                        )
                        rel_over = max(0.0, r_val - dynamic_r)
                    else:
                        mem_risk = 0.0
                        rel_over = 0.0
                    candidate = {
                        'rule': rule,
                        'p': p,
                        # Deterministic tie order only. It is not an
                        # additional optimization criterion.
                        'tie_order': (
                            scheme_row['rule_index']
                            * (len(self.env.nodes) + 1) ** 5
                            + sum(
                                (self._n_order[node] + 1)
                                * (len(self.env.nodes) + 1)
                                ** (3 - placement_idx)
                                for placement_idx, node in enumerate(p)
                            )
                            if self.phase1_scheme_screening
                            else task_candidate_ordinal
                        ),
                        'intervals': temp_intervals,
                        'start': scheme_start_min if scheme_start_min != float('inf') else 0.0,
                        'finish': scheme_finish,
                        'r_val': r_val,
                        'cost': cost_val,
                        'mem_risk': mem_risk,
                        'high_ratio': 0.0,
                        'node_comm': 0.0,
                        'rel_over': rel_over,
                    }
                    task_candidate_ordinal += 1
                    if algo_type == 'DARA' and self.phase1_mode == 'predictive_eft':
                        candidate['predictive_finish'] = self._predictive_candidate_score(
                            t,
                            p,
                            scheme_finish,
                        )
                    if stream_rollout_scheme:
                        if (
                            stream_best_fallback is None
                            or (
                                candidate['r_val'],
                                -candidate['tie_order'],
                            )
                            > (
                                stream_best_fallback['r_val'],
                                -stream_best_fallback['tie_order'],
                            )
                        ):
                            stream_best_fallback = candidate
                        if r_val >= dynamic_r:
                            incumbent = stream_best_by_rule.get(tuple(rule))
                            if incumbent is None or (
                                candidate['finish'],
                                candidate['tie_order'],
                            ) < (
                                incumbent['finish'],
                                incumbent['tie_order'],
                            ):
                                stream_best_by_rule[tuple(rule)] = candidate
                    else:
                        deployable_candidates.append(candidate)
                        if r_val >= dynamic_r:
                            candidates_all.append(candidate)
                    if (
                        r_val >= dynamic_r
                        and algo_type == 'DARA'
                        and self.phase1_mapping == 'joint_pbsa'
                        and self.phase1_mode == 'rollout_scheme'
                    ):
                        best_finish_by_rule = task_search_state[
                            'best_finish_by_rule'
                        ]
                        best_finish_by_rule[tuple(rule)] = min(
                            best_finish_by_rule.get(
                                tuple(rule),
                                float('inf'),
                            ),
                            scheme_finish,
                        )
                    task_search_state['best_fallback_r'] = max(
                        task_search_state['best_fallback_r'],
                        r_val,
                    )
                phase1_mapping_search_runtime_ms += (
                    time.perf_counter() - mapping_search_start
                ) * 1000.0

            if stream_rollout_scheme:
                candidates_all = list(stream_best_by_rule.values())
                deployable_candidates = (
                    [stream_best_fallback]
                    if stream_best_fallback is not None
                    else []
                )

            if algo_type == 'DARA':
                scheme_stat_keys = {
                    'scheme_table_rows',
                    'scheme_static_pruned',
                    'scheme_reliability_pruned',
                    'scheme_table_runtime_ms',
                }
                for key in scheme_stat_keys:
                    phase1_pruning_stats[key] += task_search_state[key]

            if (
                algo_type == 'DARA'
                and self.phase1_mapping == 'joint_pbsa'
            ):
                for key in phase1_pruning_stats:
                    if key in scheme_stat_keys:
                        continue
                    if key == 'dd_frontier_max':
                        phase1_pruning_stats[key] = max(
                            phase1_pruning_stats[key],
                            task_search_state[key],
                        )
                    else:
                        phase1_pruning_stats[key] += task_search_state[key]

            if candidates_all:
                if algo_type == 'DARA' and self.phase1_mode == 'res':
                    eft_ordered = sorted(
                        candidates_all,
                        key=lambda c: (
                            c['finish'],
                            c['rule'],
                            c['p'],
                        ),
                    )
                    if self.p_max is None:
                        resource_pool = eft_ordered
                    else:
                        pool_size = max(1, int(self.p_max))
                        resource_pool = eft_ordered[:pool_size]
                    best = min(
                        resource_pool,
                        key=lambda c: (
                            c['mem_risk'],
                            c['rel_over'],
                            c['finish'],
                            c['rule'],
                            c['p'],
                        ),
                    )
                elif algo_type == 'DARA' and self.phase1_mode == 'eft_res':
                    best = min(
                        candidates_all,
                        key=lambda c: (
                            c['finish'],
                            c['mem_risk'],
                            c['rel_over'],
                            c['rule'],
                            c['p'],
                        ),
                    )
                elif algo_type == 'DARA' and self.phase1_mode == 'eft':
                    best = min(
                        candidates_all,
                        key=lambda c: (
                            c['finish'],
                            c['tie_order'],
                        ),
                    )
                elif algo_type == 'DARA' and self.phase1_mode == 'insert_eft':
                    best = min(
                        candidates_all,
                        key=lambda c: (
                            c['finish'],
                            c['tie_order'],
                        ),
                    )
                elif algo_type == 'DARA' and self.phase1_mode == 'predictive_eft':
                    best = min(
                        candidates_all,
                        key=lambda c: (
                            c['predictive_finish'],
                            c['finish'],
                            c['tie_order'],
                        ),
                    )
                elif algo_type == 'DARA' and self.phase1_mode == 'rollout_eft':
                    rollout_pool = sorted(
                        candidates_all,
                        key=lambda c: (
                            c['finish'],
                            c['tie_order'],
                        ),
                    )
                    if self.rollout_width is not None:
                        rollout_pool = rollout_pool[:self.rollout_width]
                    if self.rollout_state_cache and len(rollout_pool) > 1:
                        best = rollout_best_candidate_with_cache(
                            idx,
                            t,
                            rollout_pool,
                        )
                    else:
                        for candidate in rollout_pool:
                            candidate['rollout_finish'] = rollout_wcrt_from_candidate(
                                idx,
                                t,
                                candidate,
                            )
                        best = min(
                            rollout_pool,
                            key=lambda c: (
                                c['rollout_finish'],
                                c['finish'],
                                c['tie_order'],
                            ),
                        )
                elif algo_type == 'DARA' and self.phase1_mode == 'rollout_scheme':
                    best_by_rule = {}
                    for candidate in candidates_all:
                        rule_key = candidate['rule']
                        incumbent = best_by_rule.get(rule_key)
                        if incumbent is None or (
                            candidate['finish'],
                            candidate['tie_order'],
                        ) < (
                            incumbent['finish'],
                            incumbent['tie_order'],
                        ):
                            best_by_rule[rule_key] = candidate
                    rollout_pool = sorted(
                        best_by_rule.values(),
                        key=lambda c: (
                            self.rules_map[self.env.req_asil[t]].index(c['rule'])
                            if c['rule'] in self.rules_map[self.env.req_asil[t]]
                            else len(self.rules_map[self.env.req_asil[t]]),
                            c['finish'],
                            c['tie_order'],
                        ),
                    )
                    if self.rollout_state_cache and len(rollout_pool) > 1:
                        best = rollout_best_candidate_with_cache(
                            idx,
                            t,
                            rollout_pool,
                        )
                    else:
                        for candidate in rollout_pool:
                            candidate['rollout_finish'] = rollout_wcrt_from_candidate(
                                idx,
                                t,
                                candidate,
                            )
                        best = min(
                            rollout_pool,
                            key=lambda c: (
                                c['rollout_finish'],
                                c['finish'],
                                c['tie_order'],
                            ),
                        )
                elif xie_baseline:
                    best = min(
                        candidates_all,
                        key=lambda c: (
                            c['finish'],
                            c['tie_order'],
                        ),
                    )
                else:
                    best = min(
                        candidates_all,
                        key=lambda c: (
                            c['finish'],
                            c['cost'],
                            c['rule'],
                            c['p'],
                        ),
                    )
            else:
                best = None

            # If no candidate reaches the migrated task requirement, stop
            # pursuing EFT and select the most reliable deployable candidate.
            # Under the usual WCET monotonicity assumption this is often a
            # four-ASIL-A scheme, but node-dependent WCET means that ranking
            # only by ECU failure rate is insufficient.
            if best is None:
                if not deployable_candidates:
                    return {
                        'status': 'REL_FAIL_PARTIAL',
                        'alloc': alloc,
                        'alloc_intervals': alloc_intervals,
                        'task_ast': task_ast,
                        'task_aft': task_aft,
                        'actual_r_vals': actual_r_vals,
                        'mem_used': mem_used,
                        # Literature baselines choose schemes with the Xie
                        # objective, but the reported cost is evaluated with
                        # this paper's deployability-aware cost model so all
                        # curves share one y-axis.
                        'cost_mode': 'deploy',
                        'phase1_mapping': self.phase1_mapping,
                        'phase1_mapping_checks': phase1_mapping_checks,
                        'phase1_complete_candidates': phase1_complete_candidates,
                        'phase1_mapping_search_runtime_ms': (
                            phase1_mapping_search_runtime_ms
                        ),
                        'phase1_pruning_stats': phase1_pruning_stats,
                    }
                if xie_baseline:
                    lowest_failure_nodes = tuple(
                        sorted(self.env.nodes, key=lambda n: self._n_lambda[n])[:4]
                    )
                    lowest_failure_set = set(lowest_failure_nodes)
                    xie_fallback = [
                        candidate
                        for candidate in deployable_candidates
                        if candidate['rule'] == ('A', 'A', 'A', 'A')
                        and set(candidate['p']) == lowest_failure_set
                    ]
                    if xie_fallback:
                        best = min(xie_fallback, key=lambda c: c['tie_order'])
                    elif len(lowest_failure_nodes) >= 4:
                        rule = ('A', 'A', 'A', 'A')
                        p = lowest_failure_nodes
                        ready_t = 0.0
                        for pred in self.env.dag_preds[t]:
                            c_base = self.env.dag_succs[pred].get(t, 0.0)
                            pred_nodes = alloc[pred][1]
                            ready_t = max(
                                ready_t,
                                task_aft[pred]
                                + self._hier_comm(c_base, pred_nodes, p, algo_type),
                            )

                        fail_p = 1.0
                        scheme_start_min = float('inf')
                        replica_finishes = []
                        temp_intervals = []
                        for a, n in zip(rule, p):
                            w = self.env.base_wcet[t][f'L_{a}'][n]
                            fail_p *= (1.0 - math.exp(-self._n_lambda[n] * w))
                            start = max(ready_t, node_time[n])
                            finish = start + w
                            scheme_start_min = min(scheme_start_min, start)
                            replica_finishes.append(finish)
                            temp_intervals.append((n, start, finish))
                        r_val = 1.0 - fail_p
                        phase1_complete_candidates += 1
                        best = {
                            'rule': rule,
                            'p': p,
                            'tie_order': len(deployable_candidates),
                            'intervals': temp_intervals,
                            'start': (
                                scheme_start_min
                                if scheme_start_min != float('inf')
                                else 0.0
                            ),
                            'finish': self._release_finish(replica_finishes),
                            'r_val': r_val,
                            'cost': self._allocation_cost(
                                t,
                                rule,
                                p,
                                xie_cost=xie_cost_model,
                            ),
                        }
                    else:
                        return {
                            'status': 'REL_FAIL_PARTIAL',
                            'alloc': alloc,
                            'alloc_intervals': alloc_intervals,
                            'task_ast': task_ast,
                            'task_aft': task_aft,
                            'actual_r_vals': actual_r_vals,
                            'mem_used': mem_used,
                            'cost_mode': 'deploy',
                            'phase1_mapping': self.phase1_mapping,
                            'phase1_mapping_checks': phase1_mapping_checks,
                            'phase1_complete_candidates': phase1_complete_candidates,
                            'phase1_mapping_search_runtime_ms': (
                                phase1_mapping_search_runtime_ms
                            ),
                            'phase1_pruning_stats': phase1_pruning_stats,
                        }
                else:
                    best = max(
                        deployable_candidates,
                        key=lambda c: (
                            c['r_val'],
                            -c['tie_order'],
                        ),
                    )

            # Commit Phase 1 candidate。
            for a, n in zip(best['rule'], best['p']):
                mem_used[n] += self.env.task_mem[t][a]
            for n, s, e in best['intervals']:
                node_time[n] = max(node_time[n], e)
                bisect.insort_left(node_intervals[n], (s, e), key=lambda x: x[0])
                alloc_intervals[t].append((n, s, e))

            alloc[t] = (best['rule'], best['p'])
            task_ast[t] = min(s for _, s, _ in best['intervals'])
            task_aft[t] = best.get('finish', self._release_finish_from_intervals(best['intervals']))
            actual_r_vals[t] = best['r_val']
            finished_r_prod *= best['r_val']

        actual_rel_log = sum(math.log(max(actual_r_vals[t], 1e-300)) for t in self.env.tasks)
        actual_rel = math.exp(actual_rel_log)
        wcrt = max(task_aft.values()) if task_aft else 0.0
        status = 'OK'
        if actual_rel < self.R_req_G - 1e-15:
            status = 'REL_FAIL_FINAL'
        elif wcrt > self.RT_req + 1e-9:
            status = 'RT_FAIL_FINAL'

        return {
            'status': status,
            'alloc': alloc,
            'alloc_intervals': alloc_intervals,
            'task_ast': task_ast,
            'task_aft': task_aft,
            'actual_r_vals': actual_r_vals,
            'mem_used': mem_used,
            'cost_mode': 'deploy',
            'phase1_mapping': self.phase1_mapping,
            'phase1_mapping_checks': phase1_mapping_checks,
            'phase1_complete_candidates': phase1_complete_candidates,
            'phase1_mapping_search_runtime_ms': phase1_mapping_search_runtime_ms,
            'phase1_pruning_stats': phase1_pruning_stats,
        }

    def _failed_state(self, status):
        return {
            'status': status,
            'alloc': {},
            'alloc_intervals': {t: [] for t in self.env.tasks},
            'task_ast': {t: 0.0 for t in self.env.tasks},
            'task_aft': {t: 0.0 for t in self.env.tasks},
            'actual_r_vals': {t: 0.0 for t in self.env.tasks},
            'mem_used': {n: 0.0 for n in self.env.nodes},
            'cost_mode': 'deploy',
        }

    def _compute_task_lft(self, alloc, task_ast, task_aft, rt_req, algo_type):
        lft = {t: rt_req for t in self.env.tasks}

        order_rev = sorted(self.env.tasks, key=lambda x: self.rank_u[x])

        for t in order_rev:
            if self.env.dag_succs[t]:
                val = float("inf")
                for succ, c_base in self.env.dag_succs[t].items():
                    t_nodes = alloc[t][1]
                    succ_nodes = alloc[succ][1]
                    val = min(val, lft[succ] - self._hier_comm(c_base, t_nodes, succ_nodes, algo_type))
                lft[t] = min(lft[t], val)

        return lft
    # -----------------------------------------------------------------
    # Phase 2：DRG / DTRG 后向插入式降本
    # -----------------------------------------------------------------
    def _solve_phase2(self, state, algo_type):
        """
        DRG = fixed one-pass AFT-descending remapping from FRA.
        The paper DCPR configuration uses phase2_mode='gain_cert_pair' with
        pair_scope='blocker_guided'. It diagnoses failed lower-cost plans and
        checks the resulting blocker-linked task pairs under all constraints.
        Other gain and PBPR modes are retained for ablations and legacy
        validation.
        phase2_mode='pbpr_scan' executes one full pair-remapping scan. It is
        used to validate pair-search acceleration without waiting for full
        iterative DTRG convergence.
        phase2_mode='pbpr' is a legacy path-related task-pair neighborhood kept
        for validation.
        phase2_mode='pbpr_aft_lazy_dynasearch' adds an admissible upper-bound
        certificate and evaluates only the adjacent task pairs needed to prove
        the current-round path-DP choice.
        The experimental '_mem', '_rel', and '_win' variants refine the lazy
        certificate with memory, reliability, and external-window bounds before
        running full pair PBSA.
        phase2_mode='gain_batch_aft_dynasearch' first performs fast batched
        single-task remapping, then runs a limited number of AFT-Dynasearch
        pair-refinement rounds controlled by phase2_max_passes.
        """
        check_asil = algo_type in ['DTRG']
        check_mem = algo_type in ['DTRG']
        xie_baseline = algo_type == 'DRG'
        xie_cost_model = xie_baseline and not self.literature_direct_cost
        pbpr_modes = {
            'pbpr',
            'pbpr_exhaustive',
            'pbpr_scan',
            'pbpr_batch',
            'pbpr_aft_first',
            'pbpr_aft_dynasearch',
            'pbpr_aft_lazy_dynasearch',
            'pbpr_aft_lazy_mem_dynasearch',
            'pbpr_aft_lazy_rel_dynasearch',
            'pbpr_aft_lazy_win_dynasearch',
            'pbpr_chain_refine',
            'pbpr_cert',
            'pbpr_gblbfs',
        }
        pbpr_enabled = (
            algo_type == 'DTRG'
            and self.phase2_mode in pbpr_modes
        )
        strict_pbpr_modes = {
            'pbpr',
            'pbpr_exhaustive',
            'pbpr_scan',
            'pbpr_batch',
            'pbpr_aft_first',
            'pbpr_aft_dynasearch',
            'pbpr_aft_lazy_dynasearch',
            'pbpr_aft_lazy_mem_dynasearch',
            'pbpr_aft_lazy_rel_dynasearch',
            'pbpr_aft_lazy_win_dynasearch',
            'pbpr_cert',
            'pbpr_gblbfs',
        }
        strict_pair_pbpr = (
            pbpr_enabled
            and self.phase2_mode in strict_pbpr_modes
        )
        chain_refine_pbpr = pbpr_enabled and self.phase2_mode == 'pbpr_chain_refine'
        gain_driven = (
            algo_type in ['DTRG']
            and self.phase2_mode in [
                'gain',
                'gain_batch',
                'gain_cert_pair',
                'gain_edge_pair',
                'gain_batch_aft_dynasearch',
                'coop',
                *pbpr_modes,
            ]
        )
        coop_enabled = algo_type in ['DTRG'] and self.phase2_mode == 'coop'
        if gain_driven:
            max_passes = (
                len(self.env.tasks)
                if self.phase2_max_passes is None
                else max(0, int(self.phase2_max_passes))
            )
        else:
            max_passes = 1

        initial_state = deepcopy(state)
        alloc = deepcopy(state['alloc'])
        alloc_intervals = deepcopy(state['alloc_intervals'])
        task_ast = deepcopy(state['task_ast'])
        task_aft = deepcopy(state['task_aft'])
        actual_r_vals = deepcopy(state['actual_r_vals'])
        actual_log_vals = {
            t: math.log(max(actual_r_vals[t], 1e-300))
            for t in self.env.tasks
        }
        total_rel_log = [sum(actual_log_vals.values())]
        mem_used = deepcopy(state['mem_used'])
        pair_search_stats = {
            'scans': 0,
            'pairs_considered': 0,
            'pairs_cost_pruned': 0,
            'raw_candidates': 0,
            'candidate_cost_pruned': 0,
            'candidate_timing_pruned': 0,
            'combinations_considered': 0,
            'combinations_memory_pruned': 0,
            'combinations_timing_pruned': 0,
            'feasible_combinations': 0,
            'accepted_pair_moves': 0,
            'accepted_pairs': [],
            'pair_scan_runtime_s': 0.0,
            'dd_state_pruned': 0,
            'dd_frontier_added': 0,
            'dd_frontier_max': 0,
            'pairs_in_scope': 0,
            'candidate_cache_hits': 0,
            'candidate_cache_builds': 0,
            'candidate_source_partial_states': 0,
            'candidate_source_heap_max': 0,
            'pair_move_cache_hits': 0,
            'pair_move_cache_builds': 0,
            'external_window_cache_hits': 0,
            'external_window_cache_builds': 0,
            'external_slot_cache_hits': 0,
            'external_slot_cache_builds': 0,
            'external_free_gap_cache_hits': 0,
            'external_free_gap_cache_builds': 0,
            'state_window_cache_hits': 0,
            'state_window_cache_builds': 0,
            'external_contrib_cache_hits': 0,
            'external_contrib_cache_builds': 0,
            'cert_heap_pops': 0,
            'cert_heap_stale_skips': 0,
            'cert_heap_refreshes': 0,
            'cert_heap_stops': 0,
            'cert_pairs_requeued': 0,
            'combination_heap_pops': 0,
            'combination_heap_pushes': 0,
            'combination_heap_bound_stops': 0,
            'batch_candidate_moves': 0,
            'batch_committed_moves': 0,
            'batch_revalidated_moves': 0,
            'batch_rejected_moves': 0,
            'dynasearch_candidate_moves': 0,
            'dynasearch_selected_moves': 0,
            'dynasearch_rounds': 0,
            'lazy_dynasearch_exact_pairs': 0,
            'lazy_dynasearch_upper_stops': 0,
            'dynamic_bound_evals': 0,
            'dynamic_bound_zero': 0,
            'dynamic_bound_window_filters': 0,
            'lazy_first_stops': 0,
            'single_scans': 0,
            'single_candidates': 0,
            'single_accepted_moves': 0,
            'single_revalidated_moves': 0,
            'single_rejected_moves': 0,
            'active_pair_scopes': 0,
            'active_pairs_in_scope': 0,
            'active_scope_sizes': [],
            'active_scope_first_pairs': [],
            'active_pair_moves': 0,
            'blocker_candidates_diagnosed': 0,
            'blocker_candidates_memory': 0,
            'blocker_candidates_timing': 0,
            'blocker_candidates_reliability': 0,
            'blocker_candidates_multi': 0,
            'blocker_edges_generated': 0,
            'blocker_scope_build_runtime_s': 0.0,
            'time_candidate_build_s': 0.0,
            'time_external_filter_s': 0.0,
            'time_combination_search_s': 0.0,
            'time_exact_pair_eval_s': 0.0,
            'time_revalidate_s': 0.0,
        }

        node_intervals = {n: [] for n in self.env.nodes}
        for t in self.env.tasks:
            for n, s, e in alloc_intervals[t]:
                bisect.insort_left(node_intervals[n], (s, e), key=lambda x: x[0])

        hier_comm_cache = {}
        task_versions = {t: 0 for t in self.env.tasks}
        node_versions = {n: 0 for n in self.env.nodes}

        def hcomm(c_base, p1, p2):
            key = (c_base, tuple(p1), tuple(p2), algo_type)
            val = hier_comm_cache.get(key)
            if val is None:
                val = self._hier_comm(c_base, p1, p2, algo_type)
                hier_comm_cache[key] = val
            return val

        def remove_task(t):
            old_rule, old_p = alloc[t]
            old_intervals = list(alloc_intervals[t])
            old_r = actual_r_vals[t]
            for a, n in zip(old_rule, old_p):
                mem_used[n] -= self.env.task_mem[t][a]
                if mem_used[n] < 0 and abs(mem_used[n]) < 1e-9:
                    mem_used[n] = 0.0
            for n, s, e in old_intervals:
                try:
                    node_intervals[n].remove((s, e))
                except ValueError:
                    node_intervals[n] = [
                        it for it in node_intervals[n]
                        if not (abs(it[0] - s) < 1e-9 and abs(it[1] - e) < 1e-9)
                    ]
            return old_rule, old_p, old_intervals, old_r

        def commit_task(t, rule, p, alloc_ints, r_val):
            for a, n in zip(rule, p):
                mem_used[n] += self.env.task_mem[t][a]
            for n, s, e in alloc_ints:
                bisect.insort_left(node_intervals[n], (s, e), key=lambda x: x[0])
            new_log = math.log(max(r_val, 1e-300))
            old_log = actual_log_vals.get(t, 0.0)
            total_rel_log[0] += new_log - old_log
            actual_log_vals[t] = new_log
            alloc[t] = (rule, p)
            alloc_intervals[t] = list(alloc_ints)
            task_ast[t] = min(s for _, s, _ in alloc_ints)
            task_aft[t] = self._release_finish_from_intervals(alloc_ints)
            actual_r_vals[t] = r_val

        def enumerate_task_candidates(t, cost_upper_bound=None):
            req_a = self.env.req_asil[t]
            old_rule, old_p = alloc[t]
            old_cost = self._allocation_cost(t, old_rule, old_p, xie_cost=xie_cost_model)

            other_log = total_rel_log[0] - actual_log_vals[t]
            other_r_prod = math.exp(other_log)
            dynamic_r = min(1.0, max(0.0, self.R_req_G / (other_r_prod + 1e-15)))

            candidates = []
            rules = self.xie_rules if xie_baseline else self.rules_map[req_a]
            for rule in rules:
                cands = []
                for asil in rule:
                    valid = self._irs_ial_filter(
                        asil=asil,
                        check_asil=check_asil,
                        check_mem=check_mem,
                        mem_used=mem_used,
                        task_mem_req=self.env.task_mem[t][asil],
                    )
                    if not valid:
                        break
                    cands.append(valid)
                if len(cands) != len(rule):
                    continue

                if xie_baseline:
                    assignment = self._xie_drg_reliability_ordered_placement(
                        task=t,
                        rule=rule,
                        candidate_lists=cands,
                        alloc=alloc,
                        task_ast=task_ast,
                        task_aft=task_aft,
                        node_intervals=node_intervals,
                    )
                    placement_records = () if assignment is None else (assignment,)
                else:
                    placement_records = (
                        (placement, None)
                        for placement in self._iter_placements(cands, rule)
                    )

                for p, preset_intervals in placement_records:
                    cost_val = self._allocation_cost(t, rule, p, xie_cost=xie_cost_model)
                    if cost_upper_bound is not None and cost_val >= cost_upper_bound:
                        continue

                    fail_p = 1.0
                    if preset_intervals is not None:
                        temp_alloc_ints = list(preset_intervals)
                        for a, n in zip(rule, p):
                            w = self.env.base_wcet[t][f'L_{a}'][n]
                            fail_p *= (
                                1.0 - math.exp(-self._n_lambda[n] * w)
                            )
                    else:
                        ready_t = 0.0
                        for pred in self.env.dag_preds[t]:
                            c_base = self.env.dag_succs[pred].get(t, 0.0)
                            pred_nodes = alloc[pred][1]
                            ready_t = max(
                                ready_t,
                                task_aft[pred]
                                + hcomm(c_base, pred_nodes, p),
                            )

                        deadline_t = self.RT_req
                        for succ, c_base in self.env.dag_succs[t].items():
                            succ_nodes = alloc[succ][1]
                            deadline_t = min(
                                deadline_t,
                                task_ast[succ]
                                - hcomm(c_base, p, succ_nodes),
                            )
                        if deadline_t < ready_t:
                            continue

                        temp_alloc_ints = []
                        feasible = True
                        for a, n in zip(rule, p):
                            w = self.env.base_wcet[t][f'L_{a}'][n]
                            inserted = self._insert_in_gap(
                                node_intervals=node_intervals,
                                n=n,
                                ready_time=ready_t,
                                deadline=deadline_t,
                                wcet=w,
                            )
                            if inserted is None:
                                feasible = False
                                break
                            s_new, e_new = inserted
                            temp_alloc_ints.append((n, s_new, e_new))
                            fail_p *= (
                                1.0 - math.exp(-self._n_lambda[n] * w)
                            )
                        if not feasible:
                            continue

                    r_val = 1.0 - fail_p
                    if r_val < dynamic_r:
                        continue

                    candidates.append({
                        'rule': rule,
                        'p': p,
                        'alloc_ints': temp_alloc_ints,
                        'r_val': r_val,
                        'cost': cost_val,
                        'gain': old_cost - cost_val,
                    })
            return candidates

        def run_sequential_pass():
            if self.phase2_task_order == 'rank_desc':
                order_phase2 = sorted(
                    self.env.tasks,
                    key=lambda x: self.rank_u[x],
                    reverse=True,
                )
            else:
                order_phase2 = sorted(
                    self.env.tasks,
                    key=lambda x: task_aft[x],
                    reverse=True,
                )
            for t in order_phase2:
                old_rule, old_p, old_intervals, old_r = remove_task(t)
                old_cost = self._allocation_cost(t, old_rule, old_p, xie_cost=xie_cost_model)
                if algo_type == 'DTRG' or xie_baseline:
                    candidates = enumerate_task_candidates(t, cost_upper_bound=old_cost - 1e-9)
                else:
                    candidates = enumerate_task_candidates(t)
                if candidates:
                    best_candidate = min(candidates, key=lambda c: c['cost'])
                    commit_task(
                        t,
                        best_candidate['rule'],
                        best_candidate['p'],
                        best_candidate['alloc_ints'],
                        best_candidate['r_val'],
                    )
                else:
                    commit_task(t, old_rule, old_p, old_intervals, old_r)

        def snapshot_phase2_state():
            return {
                'alloc': dict(alloc),
                'alloc_intervals': {
                    task: list(intervals)
                    for task, intervals in alloc_intervals.items()
                },
                'task_ast': dict(task_ast),
                'task_aft': dict(task_aft),
                'actual_r_vals': dict(actual_r_vals),
                'actual_log_vals': dict(actual_log_vals),
                'total_rel_log': total_rel_log[0],
                'mem_used': dict(mem_used),
                'node_intervals': {
                    node: list(intervals)
                    for node, intervals in node_intervals.items()
                },
            }

        def restore_phase2_state(snapshot):
            alloc.clear()
            alloc.update(snapshot['alloc'])
            alloc_intervals.clear()
            alloc_intervals.update({
                task: list(intervals)
                for task, intervals in snapshot['alloc_intervals'].items()
            })
            task_ast.clear()
            task_ast.update(snapshot['task_ast'])
            task_aft.clear()
            task_aft.update(snapshot['task_aft'])
            actual_r_vals.clear()
            actual_r_vals.update(snapshot['actual_r_vals'])
            actual_log_vals.clear()
            actual_log_vals.update(snapshot['actual_log_vals'])
            total_rel_log[0] = snapshot['total_rel_log']
            mem_used.clear()
            mem_used.update(snapshot['mem_used'])
            node_intervals.clear()
            node_intervals.update({
                node: list(intervals)
                for node, intervals in snapshot['node_intervals'].items()
            })

        def current_result_state():
            return {
                'status': 'OK',
                'alloc': alloc,
                'alloc_intervals': alloc_intervals,
                'task_ast': task_ast,
                'task_aft': task_aft,
                'actual_r_vals': actual_r_vals,
                'mem_used': mem_used,
                'cost_mode': 'deploy',
                'phase1_mapping': state.get(
                    'phase1_mapping',
                    self.phase1_mapping,
                ),
                'phase1_mapping_checks': state.get(
                    'phase1_mapping_checks',
                    0,
                ),
                'phase1_complete_candidates': state.get(
                    'phase1_complete_candidates',
                    0,
                ),
                'pair_search_stats': deepcopy(pair_search_stats),
            }

        def candidate_task_pairs(
            max_pool=LEGACY_COOP_MAX_TASK_POOL,
            max_pairs=LEGACY_COOP_MAX_PAIRS,
        ):
            task_cost = {
                t: self._allocation_cost(t, alloc[t][0], alloc[t][1], xie_cost=xie_cost_model)
                for t in self.env.tasks
                if t in alloc
            }
            high_cost = sorted(task_cost, key=lambda t: task_cost[t], reverse=True)
            late_finish = sorted(task_cost, key=lambda t: task_aft[t], reverse=True)
            pool = []
            for t in high_cost[:max_pool] + late_finish[:max_pool]:
                if t not in pool:
                    pool.append(t)
                if len(pool) >= max_pool:
                    break
            pairs = []
            for idx, t1 in enumerate(pool):
                for t2 in pool[idx + 1:]:
                    direct = t2 in self.env.dag_succs[t1] or t1 in self.env.dag_succs[t2]
                    shared = bool(set(alloc[t1][1]) & set(alloc[t2][1]))
                    relation_rank = 0 if direct else (1 if shared else 2)
                    pairs.append((relation_rank, -(task_cost[t1] + task_cost[t2]), t1, t2))
            pairs.sort()
            return [(t1, t2) for _, _, t1, t2 in pairs[:max_pairs]]

        def try_pair_order(order):
            start_snapshot = snapshot_phase2_state()
            start_res = self._finalize_state(current_result_state())
            if not _is_feasible_result(start_res):
                restore_phase2_state(start_snapshot)
                return None
            start_cost = start_res['cost']
            for t in order:
                remove_task(t)
            success = True
            for t in order:
                candidates = enumerate_task_candidates(t)
                if not candidates:
                    success = False
                    break
                best_candidate = min(candidates, key=lambda c: c['cost'])
                commit_task(
                    t,
                    best_candidate['rule'],
                    best_candidate['p'],
                    best_candidate['alloc_ints'],
                    best_candidate['r_val'],
                )
            move = None
            if success:
                final_res = self._finalize_state(current_result_state())
                gain = start_cost - final_res['cost']
                if _is_feasible_result(final_res) and gain > 1e-9:
                    move = {
                        'gain': gain,
                        'cost': final_res['cost'],
                        'order': tuple(order),
                        'snapshot': snapshot_phase2_state(),
                    }
            restore_phase2_state(start_snapshot)
            return move

        def run_pairwise_passes():
            max_pair_passes = min(
                LEGACY_COOP_MAX_PAIR_PASSES,
                max(1, max_passes),
            )
            for _pair_pass in range(max_pair_passes):
                best_move = None
                for t1, t2 in candidate_task_pairs():
                    for order in ((t1, t2), (t2, t1)):
                        move = try_pair_order(order)
                        if move is None:
                            continue
                        if (
                            best_move is None
                            or move['gain'] > best_move['gain'] + 1e-9
                            or (
                                abs(move['gain'] - best_move['gain']) <= 1e-9
                                and move['cost'] < best_move['cost']
                            )
                        ):
                            best_move = move
                if best_move is None:
                    break
                restore_phase2_state(best_move['snapshot'])

        structural_template_cache = {}
        bounded_structural_cache = {}
        ranked_cost_source_cache = {}
        task_cost_lower_bound_cache = {}
        task_reliability_upper_bound_cache = {}
        active_pair_scope = [None]
        pair_move_cache = {}

        def cacheable_pair_move(move):
            cached = {
                key: value
                for key, value in move.items()
                if key != 'snapshot'
            }
            cached['snapshot'] = None
            return cached

        def structural_templates(t):
            """Static per-task candidate ingredients reused across DTRG rounds."""
            cached = structural_template_cache.get(t)
            if cached is not None:
                return cached

            templates = []
            req_a = self.env.req_asil[t]
            for rule in self.rules_map[req_a]:
                options = []
                valid_rule = True
                for asil in rule:
                    mem = self.env.task_mem[t][asil]
                    valid = []
                    for node in self.env.nodes:
                        if self._n_asil_val[node] < self.env.asil_val[asil]:
                            continue
                        wcet = self.env.base_wcet[t][f'L_{asil}'][node]
                        cost = self._replica_cost(t, asil, node)
                        fail = 1.0 - math.exp(-self._n_lambda[node] * wcet)
                        valid.append((cost, node, wcet, mem, fail))
                    if not valid:
                        valid_rule = False
                        break
                    valid.sort(key=lambda item: (item[0], str(item[1])))
                    options.append(tuple(valid))
                if not valid_rule:
                    continue

                suffix_lb = [0.0] * (len(rule) + 1)
                for idx in range(len(rule) - 1, -1, -1):
                    suffix_lb[idx] = suffix_lb[idx + 1] + options[idx][0][0]
                homogeneous_prefix = [
                    len(set(rule[:idx])) <= 1
                    for idx in range(len(rule) + 1)
                ]
                templates.append(
                    (rule, tuple(options), tuple(suffix_lb), tuple(homogeneous_prefix))
                )
            structural_template_cache[t] = tuple(templates)
            return structural_template_cache[t]

        def task_cost_lower_bound(t):
            """Optimistic assignment cost used only as an admissible bound."""
            if t in task_cost_lower_bound_cache:
                return task_cost_lower_bound_cache[t]
            best = float('inf')
            for rule, options, suffix_lb, _homogeneous_prefix in structural_templates(t):
                rule_best = float('inf')

                def assign(replica_idx, placement, used_nodes, partial_cost):
                    nonlocal rule_best
                    if partial_cost + suffix_lb[replica_idx] >= rule_best:
                        return
                    if replica_idx == len(rule):
                        rule_best = partial_cost
                        return
                    for cost, node, _wcet, _mem, _fail in options[replica_idx]:
                        if node in used_nodes:
                            continue
                        if not self._preserves_replica_symmetry(
                            rule,
                            replica_idx,
                            placement,
                            node,
                        ):
                            continue
                        if (
                            partial_cost + cost
                            + suffix_lb[replica_idx + 1]
                            >= rule_best
                        ):
                            continue
                        placement.append(node)
                        used_nodes.add(node)
                        assign(
                            replica_idx + 1,
                            placement,
                            used_nodes,
                            partial_cost + cost,
                        )
                        used_nodes.remove(node)
                        placement.pop()

                assign(0, [], set(), 0.0)
                best = min(best, rule_best)
            task_cost_lower_bound_cache[t] = best
            return best

        def task_reliability_upper_bound(t):
            """Optimistic reliability bound with only static mapping rules."""
            cached = task_reliability_upper_bound_cache.get(t)
            if cached is not None:
                return cached

            best = 0.0
            for rule, options, _suffix_lb, _homogeneous in structural_templates(t):
                rule_best = 0.0

                def assign(replica_idx, placement, used_nodes, fail_product):
                    nonlocal rule_best
                    if replica_idx == len(rule):
                        rule_best = max(rule_best, 1.0 - fail_product)
                        return
                    for _cost, node, _wcet, _mem, replica_fail in options[replica_idx]:
                        if node in used_nodes:
                            continue
                        if not self._preserves_replica_symmetry(
                            rule,
                            replica_idx,
                            placement,
                            node,
                        ):
                            continue
                        placement.append(node)
                        used_nodes.add(node)
                        assign(
                            replica_idx + 1,
                            placement,
                            used_nodes,
                            fail_product * replica_fail,
                        )
                        used_nodes.remove(node)
                        placement.pop()

                assign(0, [], set(), 1.0)
                best = max(best, rule_best)

            task_reliability_upper_bound_cache[t] = best
            return best

        cert_pair_heap = []
        cert_pair_counter = itertools.count()
        cert_pair_scope_cache = [None]
        cert_pair_active_token = {}

        def cert_pair_scope():
            if active_pair_scope[0] is not None:
                return active_pair_scope[0]
            if cert_pair_scope_cache[0] is None:
                cert_pair_scope_cache[0] = self._path_related_pair_set()
            return cert_pair_scope_cache[0]

        def current_pair_scope():
            if active_pair_scope[0] is not None:
                return active_pair_scope[0]
            return self._path_related_pair_set()

        def pair_gain_upper_bound(pair):
            t_i, t_j = pair
            return (
                self._allocation_cost(t_i, alloc[t_i][0], alloc[t_i][1])
                + self._allocation_cost(t_j, alloc[t_j][0], alloc[t_j][1])
                - task_cost_lower_bound(t_i)
                - task_cost_lower_bound(t_j)
            )

        def push_cert_pair(pair):
            ub = pair_gain_upper_bound(pair)
            versions = tuple(task_versions[task] for task in pair)
            token = next(cert_pair_counter)
            cert_pair_active_token[pair] = token
            heapq.heappush(
                cert_pair_heap,
                (-ub, token, pair, versions),
            )

        def initialize_cert_heap():
            if cert_pair_heap:
                return
            for pair in cert_pair_scope():
                push_cert_pair(pair)

        def refresh_cert_pairs_for_tasks(tasks):
            if self.phase2_mode not in {'pbpr_cert', 'pbpr_gblbfs'}:
                return
            scope = cert_pair_scope()
            touched = set(tasks)
            for pair in scope:
                if touched.intersection(pair):
                    push_cert_pair(pair)

        def build_cost_bounded_candidates(t, cost_limit, enable_dominance):
            """Enumerate candidates with branch-and-bound on assignment cost."""
            candidates = []
            for rule, options, suffix_lb, homogeneous_prefix in structural_templates(t):
                state_frontiers = [
                    defaultdict(list)
                    for _ in range(len(rule) + 1)
                ]

                def dominated_by_frontier(
                    replica_idx,
                    used_nodes,
                    partial_cost,
                    partial_fail,
                    partial_wcet_by_node,
                    partial_mem_by_node,
                ):
                    if not (
                        enable_dominance
                        and self.dd_state_dominance
                        and homogeneous_prefix[replica_idx]
                    ):
                        return False
                    state_key = frozenset(used_nodes)
                    frontier = state_frontiers[replica_idx][state_key]
                    for (
                        stored_cost,
                        stored_fail,
                        stored_wcet_by_node,
                        stored_mem_by_node,
                    ) in reversed(frontier):
                        weakly_better = (
                            stored_cost <= partial_cost + 1e-12
                            and stored_fail <= partial_fail + 1e-15
                            and all(
                                stored_wcet_by_node.get(node, 0.0)
                                <= partial_wcet_by_node.get(node, 0.0) + 1e-12
                                for node in state_key
                            )
                            and all(
                                stored_mem_by_node.get(node, 0.0)
                                <= partial_mem_by_node.get(node, 0.0) + 1e-12
                                for node in state_key
                            )
                        )
                        if weakly_better:
                            pair_search_stats['dd_state_pruned'] += 1
                            return True

                    reduced = []
                    for (
                        stored_cost,
                        stored_fail,
                        stored_wcet_by_node,
                        stored_mem_by_node,
                    ) in frontier:
                        current_better = (
                            partial_cost <= stored_cost + 1e-12
                            and partial_fail <= stored_fail + 1e-15
                            and all(
                                partial_wcet_by_node.get(node, 0.0)
                                <= stored_wcet_by_node.get(node, 0.0) + 1e-12
                                for node in state_key
                            )
                            and all(
                                partial_mem_by_node.get(node, 0.0)
                                <= stored_mem_by_node.get(node, 0.0) + 1e-12
                                for node in state_key
                            )
                        )
                        if not current_better:
                            reduced.append(
                                (
                                    stored_cost,
                                    stored_fail,
                                    stored_wcet_by_node,
                                    stored_mem_by_node,
                                )
                            )
                    reduced.append(
                        (
                            partial_cost,
                            partial_fail,
                            dict(partial_wcet_by_node),
                            dict(partial_mem_by_node),
                        )
                    )
                    state_frontiers[replica_idx][state_key] = reduced
                    pair_search_stats['dd_frontier_added'] += 1
                    pair_search_stats['dd_frontier_max'] = max(
                        pair_search_stats['dd_frontier_max'],
                        len(reduced),
                    )
                    return False

                def extend(
                    replica_idx,
                    placement,
                    wcets,
                    mems,
                    used_nodes,
                    partial_cost,
                    partial_fail,
                    partial_wcet_by_node,
                    partial_mem_by_node,
                ):
                    if replica_idx == len(rule):
                        p = tuple(placement)
                        wcet_tuple = tuple(wcets)
                        mem_tuple = tuple(mems)
                        candidates.append({
                            'rule': rule,
                            'p': p,
                            'wcets': wcet_tuple,
                            'max_wcet': max(wcet_tuple),
                            'mems': mem_tuple,
                            'mem_by_node': tuple(zip(p, mem_tuple)),
                            'r_val': 1.0 - partial_fail,
                            'cost': partial_cost,
                        })
                        return

                    if (
                        partial_cost + suffix_lb[replica_idx]
                        >= cost_limit - 1e-9
                    ):
                        return
                    if dominated_by_frontier(
                        replica_idx,
                        used_nodes,
                        partial_cost,
                        partial_fail,
                        partial_wcet_by_node,
                        partial_mem_by_node,
                    ):
                        return
                    for cost, node, wcet, mem, replica_fail in options[replica_idx]:
                        if node in used_nodes:
                            continue
                        if not self._preserves_replica_symmetry(
                            rule,
                            replica_idx,
                            placement,
                            node,
                        ):
                            continue
                        next_cost = partial_cost + cost
                        if (
                            next_cost + suffix_lb[replica_idx + 1]
                            >= cost_limit - 1e-9
                        ):
                            continue
                        placement.append(node)
                        wcets.append(wcet)
                        mems.append(mem)
                        used_nodes.add(node)
                        partial_wcet_by_node[node] = wcet
                        partial_mem_by_node[node] = mem
                        extend(
                            replica_idx + 1,
                            placement,
                            wcets,
                            mems,
                            used_nodes,
                            next_cost,
                            partial_fail * replica_fail,
                            partial_wcet_by_node,
                            partial_mem_by_node,
                        )
                        del partial_mem_by_node[node]
                        del partial_wcet_by_node[node]
                        used_nodes.remove(node)
                        mems.pop()
                        wcets.pop()
                        placement.pop()

                extend(0, [], [], [], set(), 0.0, 1.0, {}, {})

            pair_search_stats['raw_candidates'] += len(candidates)
            candidates.sort(
                key=lambda c: (c['cost'], -c['r_val'])
            )
            return candidates

        class RankedCostCandidateSource:
            """Generate one task's structural assignments by increasing cost."""

            def __init__(source_self, task):
                source_self.task = task
                source_self.templates = structural_templates(task)
                source_self.heap = []
                source_self.cache = []
                source_self.cache_costs = []
                source_self.counter = itertools.count()
                source_self.exhausted = False
                source_self.partial_states = 0
                source_self.heap_max = 0
                for template_idx, template in enumerate(source_self.templates):
                    source_self._push(
                        template_idx,
                        0,
                        (),
                        (),
                        (),
                        frozenset(),
                        0.0,
                        1.0,
                    )

            def _lower_bound(
                source_self,
                rule,
                options,
                replica_idx,
                placement,
                used_nodes,
                partial_cost,
            ):
                lower = partial_cost
                for idx in range(replica_idx, len(rule)):
                    best = None
                    for cost, node, _wcet, _mem, _fail in options[idx]:
                        if node in used_nodes:
                            continue
                        if not self._preserves_replica_symmetry(
                            rule,
                            idx,
                            placement,
                            node,
                        ):
                            continue
                        best = cost
                        break
                    if best is None:
                        return float('inf')
                    lower += best
                return lower

            def _push(
                source_self,
                template_idx,
                replica_idx,
                placement,
                wcets,
                mems,
                used_nodes,
                partial_cost,
                partial_fail,
            ):
                rule, options, _suffix_lb, _homogeneous = (
                    source_self.templates[template_idx]
                )
                lower = source_self._lower_bound(
                    rule,
                    options,
                    replica_idx,
                    placement,
                    used_nodes,
                    partial_cost,
                )
                if not math.isfinite(lower):
                    return
                complete = replica_idx == len(rule)
                state = (
                    template_idx,
                    replica_idx,
                    placement,
                    wcets,
                    mems,
                    used_nodes,
                    partial_cost,
                    partial_fail,
                )
                heapq.heappush(
                    source_self.heap,
                    (
                        lower,
                        1 if complete else 0,
                        partial_fail if complete else 0.0,
                        next(source_self.counter),
                        state,
                    ),
                )
                source_self.heap_max = max(
                    source_self.heap_max,
                    len(source_self.heap),
                )

            def _next(source_self):
                while source_self.heap:
                    _lower, _kind, _fail_key, _ordinal, state = heapq.heappop(
                        source_self.heap
                    )
                    (
                        template_idx,
                        replica_idx,
                        placement,
                        wcets,
                        mems,
                        used_nodes,
                        partial_cost,
                        partial_fail,
                    ) = state
                    rule, options, _suffix_lb, _homogeneous = (
                        source_self.templates[template_idx]
                    )
                    if replica_idx == len(rule):
                        pair_search_stats['raw_candidates'] += 1
                        mem_by_node = tuple(zip(placement, mems))
                        return {
                            'rule': rule,
                            'p': placement,
                            'wcets': wcets,
                            'max_wcet': max(wcets),
                            'mems': mems,
                            'mem_by_node': mem_by_node,
                            'r_val': 1.0 - partial_fail,
                            'cost': partial_cost,
                        }

                    source_self.partial_states += 1
                    pair_search_stats['candidate_source_partial_states'] += 1
                    for cost, node, wcet, mem, replica_fail in options[replica_idx]:
                        if node in used_nodes:
                            continue
                        if not self._preserves_replica_symmetry(
                            rule,
                            replica_idx,
                            placement,
                            node,
                        ):
                            continue
                        source_self._push(
                            template_idx,
                            replica_idx + 1,
                            placement + (node,),
                            wcets + (wcet,),
                            mems + (mem,),
                            used_nodes | {node},
                            partial_cost + cost,
                            partial_fail * replica_fail,
                        )
                    pair_search_stats['candidate_source_heap_max'] = max(
                        pair_search_stats['candidate_source_heap_max'],
                        source_self.heap_max,
                    )
                source_self.exhausted = True
                return None

            def get(source_self, index):
                while len(source_self.cache) <= index and not source_self.exhausted:
                    candidate = source_self._next()
                    if candidate is None:
                        break
                    source_self.cache.append(candidate)
                    source_self.cache_costs.append(candidate['cost'])
                return (
                    source_self.cache[index]
                    if index < len(source_self.cache)
                    else None
                )

            def prefix(source_self, cost_limit):
                """Materialize and return the cost-bounded candidate prefix."""
                while not source_self.exhausted:
                    if source_self.cache_costs:
                        if (
                            source_self.cache_costs[-1]
                            >= cost_limit - 1e-9
                        ):
                            break
                    candidate = source_self.get(len(source_self.cache))
                    if candidate is None:
                        break
                end = bisect.bisect_left(
                    source_self.cache_costs,
                    cost_limit - 1e-9,
                )
                return source_self.cache[:end]

        class BoundedCostCandidateView:
            def __init__(view_self, source, cost_limit):
                view_self.source = source
                view_self.cost_limit = cost_limit

            def get(view_self, index):
                candidate = view_self.source.get(index)
                if (
                    candidate is None
                    or candidate['cost'] >= view_self.cost_limit - 1e-9
                ):
                    return None
                return candidate

            def __getitem__(view_self, index):
                candidate = view_self.get(index)
                if candidate is None:
                    raise IndexError(index)
                return candidate

            def __iter__(view_self):
                index = 0
                while True:
                    candidate = view_self.get(index)
                    if candidate is None:
                        return
                    yield candidate
                    index += 1

            def __bool__(view_self):
                return view_self.get(0) is not None

        def candidate_fits_base_memory(candidate):
            caps = self._n_mem
            used = mem_used
            for node, mem in candidate['mem_by_node']:
                if used[node] + mem > caps[node] + 1e-12:
                    return False
            return True

        def pair_fits_memory(candidate_i, candidate_j):
            caps = self._n_mem
            used = mem_used
            combined = {}
            for node, mem in candidate_i['mem_by_node']:
                combined[node] = combined.get(node, 0.0) + mem
            for node, mem in candidate_j['mem_by_node']:
                combined[node] = combined.get(node, 0.0) + mem
            for node, mem in combined.items():
                if used[node] + mem > caps[node] + 1e-12:
                    return False
            return True

        external_slot_cache = {}
        external_free_gap_cache = {}

        def external_free_gaps(pair_key, node):
            key = (pair_key, node, node_versions[node])
            cached = (
                external_free_gap_cache.get(key)
                if self.pair_window_cache
                else None
            )
            if cached is not None:
                pair_search_stats['external_free_gap_cache_hits'] += 1
                return cached

            pair_search_stats['external_free_gap_cache_builds'] += 1
            gaps = []
            cursor = 0.0
            for start, end in node_intervals.get(node, []):
                if start > cursor:
                    gaps.append((cursor, start))
                cursor = max(cursor, end)
            if cursor <= self.RT_req:
                gaps.append((cursor, self.RT_req))
            ends = tuple(end for _, end in gaps)
            cached = (tuple(gaps), ends)
            if self.pair_window_cache:
                external_free_gap_cache[key] = cached
            return cached

        def external_free_gap_insert(pair_key, node, ready_t, deadline_t, wcet):
            if deadline_t < ready_t:
                return None
            gaps, ends = external_free_gaps(pair_key, node)
            idx = bisect.bisect_left(ends, ready_t + wcet)
            while idx < len(gaps):
                start, end = gaps[idx]
                insert_start = max(start, ready_t)
                if insert_start + wcet <= end and insert_start + wcet <= deadline_t:
                    return insert_start, insert_start + wcet
                if start > deadline_t - wcet:
                    break
                idx += 1
            return None

        def external_slot_insert(pair_key, node, ready_t, deadline_t, wcet):
            key = (pair_key, node, node_versions[node], ready_t, deadline_t, wcet)
            cached = (
                external_slot_cache.get(key)
                if self.pair_window_cache
                else None
            )
            if cached is not None:
                pair_search_stats['external_slot_cache_hits'] += 1
                return cached
            pair_search_stats['external_slot_cache_builds'] += 1
            inserted = external_free_gap_insert(
                pair_key,
                node,
                ready_t,
                deadline_t,
                wcet,
            )
            if self.pair_window_cache:
                external_slot_cache[key] = inserted
            return inserted

        def local_external_node_contributions(t, pair_tasks, placement_window_cache):
            key = ('__node_contrib__',)
            cached = (
                placement_window_cache.get(key)
                if self.pair_window_cache
                else None
            )
            if cached is not None:
                pair_search_stats['external_contrib_cache_hits'] += 1
                return cached

            pair_search_stats['external_contrib_cache_builds'] += 1
            external_preds = [
                pred for pred in self.env.dag_preds[t]
                if pred not in pair_tasks
            ]
            external_succs = [
                succ for succ in self.env.dag_succs[t]
                if succ not in pair_tasks
            ]
            ready_by_node = {}
            deadline_by_node = {}
            for node in self.env.nodes:
                ready_node = 0.0
                for pred in external_preds:
                    c_base = self.env.dag_succs[pred].get(t, 0.0)
                    ready_node = max(
                        ready_node,
                        task_aft[pred] + hcomm(c_base, alloc[pred][1], (node,)),
                    )

                deadline_node = self.RT_req
                for succ in external_succs:
                    c_base = self.env.dag_succs[t].get(succ, 0.0)
                    deadline_node = min(
                        deadline_node,
                        task_ast[succ] - hcomm(c_base, (node,), alloc[succ][1]),
                    )

                ready_by_node[node] = ready_node
                deadline_by_node[node] = deadline_node

            cached = (ready_by_node, deadline_by_node)
            if self.pair_window_cache:
                placement_window_cache[key] = cached
            return cached

        def external_placement_ready_deadline(
            t,
            placement,
            pair_tasks,
            placement_window_cache,
        ):
            cached = (
                placement_window_cache.get(placement)
                if self.pair_window_cache
                else None
            )
            if cached is not None:
                pair_search_stats['state_window_cache_hits'] += 1
                return cached
            pair_search_stats['state_window_cache_builds'] += 1
            ready_by_node, deadline_by_node = local_external_node_contributions(
                t,
                pair_tasks,
                placement_window_cache,
            )
            ready_t = max((ready_by_node[node] for node in placement), default=0.0)
            deadline_t = min(
                (deadline_by_node[node] for node in placement),
                default=self.RT_req,
            )
            cached = (ready_t, deadline_t)
            if self.pair_window_cache:
                placement_window_cache[placement] = cached
            return cached

        def external_window_from_ready_deadline(
            candidate,
            pair_key,
            ready_t,
            deadline_t,
        ):
            pair_search_stats['external_window_cache_builds'] += 1
            base_intervals = []
            slot_ok = deadline_t >= ready_t - 1e-12
            if (
                slot_ok
                and ready_t + candidate['max_wcet']
                > deadline_t + 1e-12
            ):
                slot_ok = False
            if slot_ok:
                for node, wcet in zip(candidate['p'], candidate['wcets']):
                    inserted = external_slot_insert(
                        pair_key,
                        node,
                        ready_t,
                        deadline_t,
                        wcet,
                    )
                    if inserted is None:
                        slot_ok = False
                        base_intervals = []
                        break
                    base_intervals.append((node, inserted[0], inserted[1]))
            base_ast = min(
                (start for _, start, _ in base_intervals),
                default=0.0,
            )
            base_aft = (
                self._release_finish_from_intervals(base_intervals)
                if base_intervals
                else 0.0
            )
            return (
                ready_t,
                deadline_t,
                slot_ok,
                base_intervals,
                base_ast,
                base_aft,
            )

        def filter_external_slot_candidates(t, candidates, pair_key, pair_tasks):
            """Filter candidates by external timing windows and keep windows."""
            timer_start = time.perf_counter()
            retained = []
            windows = {}
            placement_window_cache = {}

            try:
                for candidate in candidates:
                    # External ready/deadline depends on placement; WCET/slot
                    # feasibility is still checked for each candidate below.
                    ready_t, deadline_t = external_placement_ready_deadline(
                        t,
                        candidate['p'],
                        pair_tasks,
                        placement_window_cache,
                    )
                    window = external_window_from_ready_deadline(
                        candidate,
                        pair_key,
                        ready_t,
                        deadline_t,
                    )
                    if window[2]:
                        retained.append(candidate)
                        windows[id(candidate)] = window
                return retained, windows
            finally:
                pair_search_stats['time_external_filter_s'] += (
                    time.perf_counter() - timer_start
                )

        class PairFilteredCandidateView:
            """Lazily apply gain, memory, and external-window filters."""

            def __init__(
                view_self,
                task,
                structural,
                pair_key,
                pair_tasks,
                current_pair_cost,
                partner_min_cost,
                incumbent_gain,
                use_bound,
            ):
                view_self.task = task
                view_self.structural = structural
                view_self.pair_key = pair_key
                view_self.pair_tasks = pair_tasks
                view_self.current_pair_cost = current_pair_cost
                view_self.partner_min_cost = partner_min_cost
                view_self.incumbent_gain = incumbent_gain
                view_self.use_bound = use_bound
                view_self.raw_index = 0
                view_self.cache = []
                view_self.windows = {}
                view_self.exhausted = False
                view_self.placement_window_cache = {}

            def _structural_at(view_self, index):
                if hasattr(view_self.structural, 'get'):
                    return view_self.structural.get(index)
                return (
                    view_self.structural[index]
                    if index < len(view_self.structural)
                    else None
                )

            def get(view_self, index):
                timer_start = time.perf_counter()
                try:
                    while len(view_self.cache) <= index and not view_self.exhausted:
                        candidate = view_self._structural_at(view_self.raw_index)
                        view_self.raw_index += 1
                        if candidate is None:
                            view_self.exhausted = True
                            break
                        if (
                            view_self.use_bound
                            and view_self.current_pair_cost
                            - candidate['cost']
                            - view_self.partner_min_cost
                            <= view_self.incumbent_gain + 1e-9
                        ):
                            pair_search_stats['candidate_cost_pruned'] += 1
                            view_self.exhausted = True
                            break
                        if not candidate_fits_base_memory(candidate):
                            continue

                        ready_t, deadline_t = external_placement_ready_deadline(
                            view_self.task,
                            candidate['p'],
                            view_self.pair_tasks,
                            view_self.placement_window_cache,
                        )
                        window = external_window_from_ready_deadline(
                            candidate,
                            view_self.pair_key,
                            ready_t,
                            deadline_t,
                        )
                        if not window[2]:
                            pair_search_stats['candidate_timing_pruned'] += 1
                            continue
                        view_self.cache.append(candidate)
                        view_self.windows[id(candidate)] = window
                    return (
                        view_self.cache[index]
                        if index < len(view_self.cache)
                        else None
                    )
                finally:
                    pair_search_stats['time_external_filter_s'] += (
                        time.perf_counter() - timer_start
                    )

            def __getitem__(view_self, index):
                candidate = view_self.get(index)
                if candidate is None:
                    raise IndexError(index)
                return candidate

            def __bool__(view_self):
                return view_self.get(0) is not None

        def insert_pair_candidate(t, candidate, pair_tasks, scheduled_tasks):
            ready_t = 0.0
            for pred in self.env.dag_preds[t]:
                if pred in pair_tasks and pred not in scheduled_tasks:
                    return False
                c_base = self.env.dag_succs[pred].get(t, 0.0)
                ready_t = max(
                    ready_t,
                    task_aft[pred]
                    + hcomm(c_base, alloc[pred][1], candidate['p']),
                )

            deadline_t = self.RT_req
            for succ, c_base in self.env.dag_succs[t].items():
                if succ in pair_tasks and succ not in scheduled_tasks:
                    continue
                deadline_t = min(
                    deadline_t,
                    task_ast[succ]
                    - hcomm(c_base, candidate['p'], alloc[succ][1]),
                )
            if deadline_t < ready_t - 1e-12:
                return False

            intervals = []
            for node, wcet in zip(candidate['p'], candidate['wcets']):
                inserted = self._insert_in_gap(
                    node_intervals=node_intervals,
                    n=node,
                    ready_time=ready_t,
                    deadline=deadline_t,
                    wcet=wcet,
                )
                if inserted is None:
                    return False
                intervals.append((node, inserted[0], inserted[1]))

            commit_task(
                t,
                candidate['rule'],
                candidate['p'],
                intervals,
                candidate['r_val'],
            )
            scheduled_tasks.add(t)
            return True

        def pair_orders(t_i, t_j):
            if t_j in self.env.dag_succs[t_i]:
                return ((t_i, t_j),)
            if t_i in self.env.dag_succs[t_j]:
                return ((t_j, t_i),)
            return ((t_i, t_j), (t_j, t_i))

        def restore_removed_task_metadata(t, old_state):
            """Restore task dictionaries while keeping its resources removed."""
            old_rule, old_p, old_intervals, old_r = old_state
            old_log = math.log(max(old_r, 1e-300))
            prev_log = actual_log_vals.get(t, 0.0)
            total_rel_log[0] += old_log - prev_log
            actual_log_vals[t] = old_log
            alloc[t] = (old_rule, old_p)
            alloc_intervals[t] = list(old_intervals)
            actual_r_vals[t] = old_r
            if old_intervals:
                task_ast[t] = min(s for _, s, _ in old_intervals)
                task_aft[t] = self._release_finish_from_intervals(old_intervals)
            else:
                task_ast[t] = 0.0
                task_aft[t] = 0.0

        def reset_removed_pair(t_i, old_i, t_j, old_j):
            restore_removed_task_metadata(t_i, old_i)
            restore_removed_task_metadata(t_j, old_j)

        def mark_committed_move(tasks, nodes):
            for task in tasks:
                task_versions[task] += 1
            for node in nodes:
                node_versions[node] += 1
            refresh_cert_pairs_for_tasks(tasks)

        def evaluate_pair_combination(
            t_i,
            candidate_i,
            t_j,
            candidate_j,
            candidate_windows,
            pair_key,
            old_i,
            old_j,
            scan_cost,
            other_r_prod,
            current_pair_cost,
            other_max_aft,
        ):
            timer_start = time.perf_counter()
            candidate_by_task = {
                t_i: candidate_i,
                t_j: candidate_j,
            }
            pair_tasks = {t_i, t_j}
            best_snapshot = None
            best_result = None

            def insert_in_gap_overlay(node, ready_time, deadline, wcet, extra_intervals):
                if deadline < ready_time:
                    return None
                base_intervals = node_intervals.get(node, [])
                if extra_intervals:
                    intervals = sorted(
                        itertools.chain(base_intervals, extra_intervals),
                        key=lambda item: item[0],
                    )
                else:
                    intervals = base_intervals
                curr = ready_time
                for start, end in intervals:
                    if curr + wcet <= start and curr + wcet <= deadline:
                        return curr, curr + wcet
                    curr = max(curr, end)
                if curr + wcet <= deadline:
                    return curr, curr + wcet
                return None

            def schedule_order_locally(order):
                local_alloc = {}
                local_ast = {}
                local_aft = {}
                local_intervals = {}
                local_extra_by_node = defaultdict(list)
                scheduled_tasks = set()

                for task in order:
                    candidate = candidate_by_task[task]
                    (
                        ready_t,
                        deadline_t,
                        external_slot_ok,
                        base_intervals,
                        base_ast,
                        base_aft,
                    ) = candidate_windows[task][id(candidate)]
                    if not external_slot_ok:
                        return None
                    internal_changed = False
                    for pred in self.env.dag_preds[task]:
                        if pred not in pair_tasks:
                            continue
                        if pred not in scheduled_tasks:
                            return None
                        internal_changed = True
                        pred_aft = local_aft[pred]
                        pred_nodes = local_alloc[pred][1]
                        c_base = self.env.dag_succs[pred].get(task, 0.0)
                        ready_t = max(
                            ready_t,
                            pred_aft
                            + hcomm(c_base, pred_nodes, candidate['p']),
                        )

                    for succ, c_base in self.env.dag_succs[task].items():
                        if succ not in pair_tasks:
                            continue
                        if succ not in scheduled_tasks:
                            continue
                        internal_changed = True
                        succ_ast = local_ast[succ]
                        succ_nodes = local_alloc[succ][1]
                        deadline_t = min(
                            deadline_t,
                            succ_ast
                            - hcomm(c_base, candidate['p'], succ_nodes),
                        )
                    if deadline_t < ready_t - 1e-12:
                        return None

                    if (
                        not internal_changed
                        and all(
                            not local_extra_by_node[node]
                            for node in candidate['p']
                        )
                    ):
                        intervals = list(base_intervals)
                        task_ast_val = base_ast
                        task_aft_val = base_aft
                    else:
                        intervals = []
                        for node, wcet in zip(candidate['p'], candidate['wcets']):
                            inserted = insert_in_gap_overlay(
                                node,
                                ready_t,
                                deadline_t,
                                wcet,
                                local_extra_by_node[node],
                            )
                            if inserted is None:
                                return None
                            intervals.append((node, inserted[0], inserted[1]))
                        task_ast_val = min(start for _, start, _ in intervals)
                        task_aft_val = self._release_finish_from_intervals(intervals)

                    for node, start, end in intervals:
                        bisect.insort_left(
                            local_extra_by_node[node],
                            (start, end),
                            key=lambda item: item[0],
                        )
                    local_alloc[task] = (candidate['rule'], candidate['p'])
                    local_intervals[task] = intervals
                    local_ast[task] = task_ast_val
                    local_aft[task] = task_aft_val
                    scheduled_tasks.add(task)

                return local_intervals, local_aft

            for order in pair_orders(t_i, t_j):
                local_schedule = schedule_order_locally(order)
                if local_schedule is None:
                    continue
                local_intervals, local_aft = local_schedule
                result = {
                    'cost': scan_cost
                    - current_pair_cost
                    + candidate_i['cost']
                    + candidate_j['cost'],
                    'wcrt': max(
                        other_max_aft,
                        *(local_aft[task] for task in order),
                    ),
                    'rel_val': (
                        other_r_prod
                        * candidate_i['r_val']
                        * candidate_j['r_val']
                    ),
                    'affected_nodes': tuple(sorted({
                        node
                        for node, _, _ in itertools.chain(
                            old_i[2],
                            old_j[2],
                            *(local_intervals[task] for task in order),
                        )
                    })),
                }
                feasible_result = (
                    result['wcrt'] <= self.RT_req + 1e-9
                    and result['rel_val'] >= self.R_req_G - 1e-15
                )
                if not feasible_result:
                    continue
                if (
                    best_result is None
                    or result['cost'] < best_result['cost'] - 1e-9
                    or (
                        abs(result['cost'] - best_result['cost']) <= 1e-9
                        and result['wcrt'] < best_result['wcrt'] - 1e-9
                    )
                ):
                    best_result = result
                    committed_tasks = []
                    for task in order:
                        candidate = candidate_by_task[task]
                        commit_task(
                            task,
                            candidate['rule'],
                            candidate['p'],
                            local_intervals[task],
                            candidate['r_val'],
                        )
                        committed_tasks.append(task)
                    best_snapshot = snapshot_phase2_state()
                    for task in reversed(committed_tasks):
                        remove_task(task)
                    reset_removed_pair(t_i, old_i, t_j, old_j)
            try:
                return best_result, best_snapshot
            finally:
                pair_search_stats['time_exact_pair_eval_s'] += (
                    time.perf_counter() - timer_start
                )

        def find_best_pbpr_move():
            """Return the globally best improving pair move in one full scan."""
            scan_start = time.perf_counter()
            pruning = (
                self.pair_pruning
                and self.phase2_mode != 'pbpr_exhaustive'
            )
            bound_pruning = pruning
            batch_collect = self.phase2_mode in {
                'pbpr_batch',
                'pbpr_aft_dynasearch',
                'pbpr_aft_lazy_dynasearch',
                'pbpr_aft_lazy_mem_dynasearch',
                'pbpr_aft_lazy_rel_dynasearch',
                'pbpr_aft_lazy_win_dynasearch',
                'gain_batch_aft_dynasearch',
            }
            scan_snapshot = snapshot_phase2_state()
            scan_cost = self._finalize_state(current_result_state())['cost']
            pair_search_stats['scans'] += 1
            best_move = None
            best_gain = 0.0
            batch_moves = []

            min_structural_cost = {
                t: task_cost_lower_bound(t)
                for t in self.env.tasks
            }
            task_cost = {
                t: self._allocation_cost(t, alloc[t][0], alloc[t][1])
                for t in self.env.tasks
            }
            lazy_pair_heap_mode = self.phase2_mode in {
                'pbpr_cert',
                'pbpr_gblbfs',
            }
            def aft_adjacent_pairs_ordered():
                ordered = sorted(
                    self.env.tasks,
                    key=lambda task: (task_aft[task], str(task)),
                    reverse=True,
                )
                return [
                    self._canonical_pair(task_a, task_b)
                    for task_a, task_b in zip(ordered, ordered[1:])
                ]

            def aft_adjacent_pair_scope():
                return set(aft_adjacent_pairs_ordered())

            def aft_path_neighbor_pair_scope():
                path_pairs = self._path_related_pair_set()
                ordered = sorted(
                    self.env.tasks,
                    key=lambda task: (task_aft[task], str(task)),
                    reverse=True,
                )
                pairs = set()
                for idx, task in enumerate(ordered):
                    for left in range(idx - 1, -1, -1):
                        pair = self._canonical_pair(task, ordered[left])
                        if pair in path_pairs:
                            pairs.add(pair)
                            break
                    for right in range(idx + 1, len(ordered)):
                        pair = self._canonical_pair(task, ordered[right])
                        if pair in path_pairs:
                            pairs.add(pair)
                            break
                return pairs

            def resource_conflict_pair_scope():
                pairs = set()
                tasks_by_node = defaultdict(list)
                for task, (_rule, placement) in alloc.items():
                    for node in placement:
                        tasks_by_node[node].append(task)
                for tasks_on_node in tasks_by_node.values():
                    unique_tasks = sorted(
                        set(tasks_on_node),
                        key=lambda task: (task_aft[task], str(task)),
                        reverse=True,
                    )
                    for task_a, task_b in zip(
                        unique_tasks,
                        unique_tasks[1:],
                    ):
                        pairs.add(self._canonical_pair(task_a, task_b))
                return pairs

            def union_neighbor_pair_scope():
                return aft_path_neighbor_pair_scope() | resource_conflict_pair_scope()

            pair_scope = (
                cert_pair_scope()
                if lazy_pair_heap_mode
                else (
                    aft_path_neighbor_pair_scope()
                    if self.pair_scope == 'aft_path_neighbor'
                    else resource_conflict_pair_scope()
                    if self.pair_scope == 'resource_conflict'
                    else union_neighbor_pair_scope()
                    if self.pair_scope == 'union_neighbor'
                    else
                    aft_adjacent_pair_scope()
                    if (
                        self.pair_scope == 'aft_adjacent'
                        or self.phase2_mode == 'pbpr_aft_first'
                        or self.phase2_mode == 'pbpr_aft_dynasearch'
                        or self.phase2_mode == 'pbpr_aft_lazy_dynasearch'
                        or self.phase2_mode == 'pbpr_aft_lazy_mem_dynasearch'
                        or self.phase2_mode == 'pbpr_aft_lazy_rel_dynasearch'
                        or self.phase2_mode == 'pbpr_aft_lazy_win_dynasearch'
                        or self.phase2_mode == 'gain_batch_aft_dynasearch'
                    )
                    else current_pair_scope()
                )
            )
            pair_search_stats['pairs_in_scope'] += len(pair_scope)
            ordered_pairs = []
            if not lazy_pair_heap_mode:
                if self.pair_order == 'aft_desc':
                    pair_task_order = sorted(
                        self.env.tasks,
                        key=lambda task: (task_aft[task], str(task)),
                        reverse=True,
                    )
                elif self.pair_order == 'aft_asc':
                    pair_task_order = sorted(
                        self.env.tasks,
                        key=lambda task: (task_aft[task], str(task)),
                    )
                else:
                    pair_task_order = list(self.env.tasks)

                for pair_idx, t_i in enumerate(pair_task_order):
                    for offset, t_j in enumerate(pair_task_order[pair_idx + 1:]):
                        pair_key = self._canonical_pair(t_i, t_j)
                        if pair_key not in pair_scope:
                            continue
                        optimistic_gain = (
                            task_cost[t_i]
                            + task_cost[t_j]
                            - min_structural_cost[t_i]
                            - min_structural_cost[t_j]
                        )
                        if self.pair_order == 'gain':
                            sort_key = (-optimistic_gain, str(t_i), str(t_j))
                        else:
                            sort_key = (
                                pair_idx,
                                pair_idx + 1 + offset,
                                -optimistic_gain,
                                str(t_i),
                                str(t_j),
                            )
                        ordered_pairs.append(
                            (sort_key, -optimistic_gain, t_i, t_j)
                        )
                ordered_pairs.sort(key=lambda item: item[0])
            partners_by_task = defaultdict(list)
            for _, _, t_i, t_j in ordered_pairs:
                partners_by_task[t_i].append(t_j)
                partners_by_task[t_j].append(t_i)

            task_max_candidate_limit = {}
            if lazy_pair_heap_mode:
                task_max_candidate_limit = {
                    task: task_cost[task]
                    for task in self.env.tasks
                }
            else:
                if bound_pruning:
                    for task in self.env.tasks:
                        partners = partners_by_task.get(task, [])
                        task_max_candidate_limit[task] = max(
                            (
                                task_cost[task]
                                + task_cost[other]
                                - best_gain
                                - min_structural_cost[other]
                                for other in partners
                            ),
                            default=task_cost[task],
                        )
                else:
                    task_max_candidate_limit = {
                        task: float('inf')
                        for task in self.env.tasks
                    }

            def candidates_below(task, cost_limit):
                timer_start = time.perf_counter()
                build_limit = task_max_candidate_limit[task]
                try:
                    if self.lazy_pair_candidates:
                        source = (
                            ranked_cost_source_cache.get(task)
                            if self.pair_candidate_cache
                            else None
                        )
                        if source is None:
                            source = RankedCostCandidateSource(task)
                            if self.pair_candidate_cache:
                                ranked_cost_source_cache[task] = source
                            pair_search_stats['candidate_cache_builds'] += 1
                        else:
                            pair_search_stats['candidate_cache_hits'] += 1
                        return source.prefix(
                            min(build_limit, cost_limit)
                        )
                    if not self.pair_candidate_cache:
                        pair_search_stats['candidate_cache_builds'] += 1
                        return [
                            candidate
                            for candidate in build_cost_bounded_candidates(
                                task,
                                build_limit,
                                pruning,
                            )
                            if candidate['cost'] < cost_limit - 1e-9
                        ]
                    cache_key = (task, bool(pruning))
                    cached = bounded_structural_cache.get(cache_key)
                    if (
                        cached is None
                        or cached['limit']
                        < task_max_candidate_limit[task] - 1e-9
                    ):
                        cached = {
                            'limit': build_limit,
                            'candidates': build_cost_bounded_candidates(
                                task,
                                build_limit,
                                pruning,
                            ),
                        }
                        bounded_structural_cache[cache_key] = cached
                        pair_search_stats['candidate_cache_builds'] += 1
                    else:
                        pair_search_stats['candidate_cache_hits'] += 1
                    return [
                        candidate
                        for candidate in cached['candidates']
                        if candidate['cost'] < cost_limit - 1e-9
                    ]
                finally:
                    pair_search_stats['time_candidate_build_s'] += (
                        time.perf_counter() - timer_start
                    )

            def search_candidate_combinations(
                t_i,
                t_j,
                pair_key,
                old_i,
                old_j,
                candidates_i,
                candidates_j,
                candidate_windows,
                scan_cost,
                other_r_prod,
                current_pair_cost,
                pair_r_req,
                incumbent_gain,
                other_max_aft,
            ):
                """Search candidate pairs by descending possible gain."""
                timer_start = time.perf_counter()
                heap = []
                seen = set()
                local_best_gain = incumbent_gain
                local_best_move = None

                def candidate_at(sequence, index):
                    if hasattr(sequence, 'get'):
                        return sequence.get(index)
                    return sequence[index] if index < len(sequence) else None

                def process_combo(candidate_i, candidate_j):
                    nonlocal local_best_gain, local_best_move
                    pair_search_stats['combinations_considered'] += 1

                    if (
                        candidate_i['r_val'] * candidate_j['r_val']
                        < pair_r_req - 1e-15
                    ):
                        return False
                    if not pair_fits_memory(candidate_i, candidate_j):
                        pair_search_stats['combinations_memory_pruned'] += 1
                        return False
                    result, result_snapshot = evaluate_pair_combination(
                        t_i,
                        candidate_i,
                        t_j,
                        candidate_j,
                        candidate_windows,
                        pair_key,
                        old_i,
                        old_j,
                        scan_cost,
                        other_r_prod,
                        current_pair_cost,
                        other_max_aft,
                    )
                    if result is None:
                        pair_search_stats['combinations_timing_pruned'] += 1
                        return False

                    pair_search_stats['feasible_combinations'] += 1
                    exact_gain = scan_cost - result['cost']
                    if exact_gain > local_best_gain + 1e-9:
                        local_best_gain = exact_gain
                        local_best_move = {
                            'gain': exact_gain,
                            'pair': (t_i, t_j),
                            'pair_key': pair_key,
                            'candidate_i': candidate_i,
                            'candidate_j': candidate_j,
                            'cost': result['cost'],
                            'wcrt': result['wcrt'],
                            'rel_val': result['rel_val'],
                            'affected_nodes': result['affected_nodes'],
                            'snapshot': result_snapshot,
                        }
                        return True
                    return False

                if self.pair_combination_scan == 'nested':
                    for i_idx, candidate_i in enumerate(candidates_i):
                        min_cost_sum = (
                            candidate_i['cost'] + candidates_j[0]['cost']
                        )
                        if (
                            bound_pruning
                            and current_pair_cost - min_cost_sum
                            <= local_best_gain + 1e-9
                        ):
                            pair_search_stats['candidate_cost_pruned'] += (
                                len(candidates_i) - i_idx
                            )
                            pair_search_stats[
                                'combination_heap_bound_stops'
                            ] += 1
                            break
                        for j_idx, candidate_j in enumerate(candidates_j):
                            cost_sum = (
                                candidate_i['cost'] + candidate_j['cost']
                            )
                            if (
                                bound_pruning
                                and current_pair_cost - cost_sum
                                <= local_best_gain + 1e-9
                            ):
                                pair_search_stats[
                                    'candidate_cost_pruned'
                                ] += len(candidates_j) - j_idx
                                break
                            process_combo(candidate_i, candidate_j)
                    pair_search_stats['time_combination_search_s'] += (
                        time.perf_counter() - timer_start
                    )
                    return local_best_move

                def push(i_idx, j_idx):
                    if (i_idx, j_idx) in seen:
                        return
                    candidate_i = candidate_at(candidates_i, i_idx)
                    candidate_j = candidate_at(candidates_j, j_idx)
                    if candidate_i is None or candidate_j is None:
                        return
                    seen.add((i_idx, j_idx))
                    cost_sum = candidate_i['cost'] + candidate_j['cost']
                    heapq.heappush(heap, (cost_sum, i_idx, j_idx))
                    pair_search_stats['combination_heap_pushes'] += 1

                push(0, 0)
                while heap:
                    cost_sum, i_idx, j_idx = heapq.heappop(heap)
                    pair_search_stats['combination_heap_pops'] += 1
                    gain = current_pair_cost - cost_sum
                    if bound_pruning and gain <= local_best_gain + 1e-9:
                        pair_search_stats['candidate_cost_pruned'] += 1
                        pair_search_stats['combination_heap_bound_stops'] += 1
                        break

                    candidate_i = candidate_at(candidates_i, i_idx)
                    candidate_j = candidate_at(candidates_j, j_idx)
                    process_combo(candidate_i, candidate_j)

                    push(i_idx + 1, j_idx)
                    push(i_idx, j_idx + 1)

                pair_search_stats['time_combination_search_s'] += (
                    time.perf_counter() - timer_start
                )
                return local_best_move

            def evaluate_pair_for_certificate(t_i, t_j, incumbent_gain):
                pair_search_stats['pairs_considered'] += 1
                pair_key = self._canonical_pair(t_i, t_j)
                restore_phase2_state(scan_snapshot)
                local_best_gain = incumbent_gain
                local_best_move = None
                try:
                    old_i = remove_task(t_i)
                    old_j = remove_task(t_j)
                    current_pair_cost = (
                        self._allocation_cost(t_i, old_i[0], old_i[1])
                        + self._allocation_cost(t_j, old_j[0], old_j[1])
                    )

                    if bound_pruning:
                        limit_i = (
                            current_pair_cost
                            - local_best_gain
                            - min_structural_cost[t_j]
                        )
                        limit_j = (
                            current_pair_cost
                            - local_best_gain
                            - min_structural_cost[t_i]
                        )
                    else:
                        limit_i = float('inf')
                        limit_j = float('inf')
                    structural_i = candidates_below(t_i, limit_i)
                    structural_j = candidates_below(t_j, limit_j)
                    if not structural_i or not structural_j:
                        pair_search_stats['pairs_cost_pruned'] += 1
                        return None

                    other_log = (
                        total_rel_log[0]
                        - actual_log_vals[t_i]
                        - actual_log_vals[t_j]
                    )
                    other_r_prod = math.exp(other_log)
                    pair_r_req = self.R_req_G / max(other_r_prod, 1e-300)
                    if pair_r_req > 1.0 + 1e-15:
                        return None
                    pair_r_req = min(1.0, max(0.0, pair_r_req))

                    min_cost_i = structural_i[0]['cost']
                    min_cost_j = structural_j[0]['cost']
                    if bound_pruning and (
                        current_pair_cost - min_cost_i - min_cost_j
                        <= local_best_gain + 1e-9
                    ):
                        pair_search_stats['pairs_cost_pruned'] += 1
                        return None

                    pair_tasks = {t_i, t_j}
                    if self.lazy_pair_candidates:
                        candidates_i = PairFilteredCandidateView(
                            t_i,
                            structural_i,
                            pair_key,
                            pair_tasks,
                            current_pair_cost,
                            min_cost_j,
                            local_best_gain,
                            bound_pruning,
                        )
                        candidates_j = PairFilteredCandidateView(
                            t_j,
                            structural_j,
                            pair_key,
                            pair_tasks,
                            current_pair_cost,
                            min_cost_i,
                            local_best_gain,
                            bound_pruning,
                        )
                        if not candidates_i or not candidates_j:
                            return None
                        windows_i = candidates_i.windows
                        windows_j = candidates_j.windows
                    else:
                        candidates_i = []
                        for candidate in structural_i:
                            if (
                                bound_pruning
                                and current_pair_cost
                                - candidate['cost']
                                - min_cost_j
                                <= local_best_gain + 1e-9
                            ):
                                pair_search_stats['candidate_cost_pruned'] += 1
                                break
                            if candidate_fits_base_memory(candidate):
                                candidates_i.append(candidate)

                        candidates_j = []
                        for candidate in structural_j:
                            if (
                                bound_pruning
                                and current_pair_cost
                                - min_cost_i
                                - candidate['cost']
                                <= local_best_gain + 1e-9
                            ):
                                pair_search_stats['candidate_cost_pruned'] += 1
                                break
                            if candidate_fits_base_memory(candidate):
                                candidates_j.append(candidate)
                        if not candidates_i or not candidates_j:
                            return None

                        before_i = len(candidates_i)
                        before_j = len(candidates_j)
                        candidates_i, windows_i = filter_external_slot_candidates(
                            t_i,
                            candidates_i,
                            pair_key,
                            pair_tasks,
                        )
                        candidates_j, windows_j = filter_external_slot_candidates(
                            t_j,
                            candidates_j,
                            pair_key,
                            pair_tasks,
                        )
                        pair_search_stats['candidate_timing_pruned'] += (
                            before_i + before_j
                            - len(candidates_i) - len(candidates_j)
                        )
                        if not candidates_i or not candidates_j:
                            return None
                    other_max_aft = max(
                        (
                            task_aft[t]
                            for t in self.env.tasks
                            if t not in pair_tasks
                        ),
                        default=0.0,
                    )
                    return search_candidate_combinations(
                        t_i,
                        t_j,
                        pair_key,
                        old_i,
                        old_j,
                        candidates_i,
                        candidates_j,
                        {t_i: windows_i, t_j: windows_j},
                        scan_cost,
                        other_r_prod,
                        current_pair_cost,
                        pair_r_req,
                        local_best_gain,
                        other_max_aft,
                    )
                finally:
                    restore_phase2_state(scan_snapshot)

            if self.phase2_mode in {'pbpr_cert', 'pbpr_gblbfs'}:
                initialize_cert_heap()
                deferred_entries = []
                stop_entry = None
                seen_pairs = set()
                while cert_pair_heap:
                    neg_ub, ordinal, pair, versions = heapq.heappop(cert_pair_heap)
                    pair_search_stats['cert_heap_pops'] += 1
                    if cert_pair_active_token.get(pair) != ordinal:
                        pair_search_stats['cert_heap_stale_skips'] += 1
                        continue
                    current_versions = tuple(task_versions[task] for task in pair)
                    current_ub = pair_gain_upper_bound(pair)
                    if (
                        versions != current_versions
                        or abs(current_ub + neg_ub) > 1e-9
                    ):
                        push_cert_pair(pair)
                        pair_search_stats['cert_heap_refreshes'] += 1
                        continue
                    if pair in seen_pairs:
                        continue
                    if pruning and current_ub <= best_gain + 1e-9:
                        stop_entry = (neg_ub, ordinal, pair, versions)
                        pair_search_stats['cert_heap_stops'] += 1
                        break
                    seen_pairs.add(pair)
                    move = evaluate_pair_for_certificate(
                        pair[0],
                        pair[1],
                        best_gain,
                    )
                    deferred_entries.append((neg_ub, ordinal, pair, versions))
                    if move is not None and move['gain'] > best_gain + 1e-9:
                        best_gain = move['gain']
                        best_move = move
                if stop_entry is not None:
                    heapq.heappush(cert_pair_heap, stop_entry)
                for entry in deferred_entries:
                    heapq.heappush(cert_pair_heap, entry)
                pair_search_stats['cert_pairs_requeued'] += len(deferred_entries)
                ordered_pairs = ()

            lazy_dynasearch_modes = {
                'pbpr_aft_lazy_dynasearch': 0,
                'pbpr_aft_lazy_mem_dynasearch': 1,
                'pbpr_aft_lazy_rel_dynasearch': 2,
                'pbpr_aft_lazy_win_dynasearch': 3,
            }
            if self.phase2_mode in lazy_dynasearch_modes:
                bound_level = lazy_dynasearch_modes[self.phase2_mode]
                path_pairs = aft_adjacent_pairs_ordered()
                optimistic_by_pair = {
                    self._canonical_pair(t_i, t_j): max(
                        0.0,
                        -neg_optimistic_gain,
                    )
                    for _sort_key, neg_optimistic_gain, t_i, t_j
                    in ordered_pairs
                }
                exact_moves = {}
                evaluated_pairs = set()
                refined_pairs = set()
                refined_upper = dict(optimistic_by_pair)

                def path_dp_score(value_of_pair):
                    n_pairs = len(path_pairs)
                    dp = [0.0] * (n_pairs + 1)
                    take = [False] * n_pairs
                    for idx, pair in enumerate(path_pairs, start=1):
                        gain = max(0.0, value_of_pair(pair))
                        skip_gain = dp[idx - 1]
                        take_gain = (
                            dp[idx - 2] if idx >= 2 else 0.0
                        ) + gain
                        if gain > 1e-9 and take_gain > skip_gain + 1e-9:
                            dp[idx] = take_gain
                            take[idx - 1] = True
                        else:
                            dp[idx] = skip_gain

                    selected = []
                    idx = n_pairs
                    while idx > 0:
                        pair = path_pairs[idx - 1]
                        gain = max(0.0, value_of_pair(pair))
                        take_gain = (
                            dp[idx - 2] if idx >= 2 else 0.0
                        ) + gain
                        if (
                            take[idx - 1]
                            and gain > 1e-9
                            and abs(dp[idx] - take_gain) <= 1e-8
                        ):
                            selected.append(pair)
                            idx -= 2
                        else:
                            idx -= 1
                    selected.reverse()
                    return dp[n_pairs], selected

                def exact_value(pair):
                    move = exact_moves.get(pair)
                    return move['gain'] if move is not None else 0.0

                def upper_value(pair):
                    if pair in evaluated_pairs:
                        return exact_value(pair)
                    return refined_upper.get(pair, 0.0)

                def min_reliable_independent_cost(
                    candidates_i,
                    candidates_j,
                    pair_r_req,
                ):
                    """Relaxed min-cost pair under only product reliability."""
                    if pair_r_req is None:
                        return candidates_i[0]['cost'] + candidates_j[0]['cost']

                    by_rel_j = sorted(
                        (candidate['r_val'], candidate['cost'])
                        for candidate in candidates_j
                    )
                    rel_j = [item[0] for item in by_rel_j]
                    suffix_min_cost = [float('inf')] * (len(by_rel_j) + 1)
                    for idx in range(len(by_rel_j) - 1, -1, -1):
                        suffix_min_cost[idx] = min(
                            suffix_min_cost[idx + 1],
                            by_rel_j[idx][1],
                        )

                    best = float('inf')
                    for candidate_i in candidates_i:
                        threshold = pair_r_req / max(
                            candidate_i['r_val'],
                            1e-300,
                        )
                        pos = bisect.bisect_left(rel_j, threshold - 1e-15)
                        if pos < len(by_rel_j):
                            best = min(
                                best,
                                candidate_i['cost'] + suffix_min_cost[pos],
                            )
                    return best

                def dynamic_pair_upper_bound(pair):
                    if bound_level <= 0:
                        return refined_upper.get(pair, 0.0)
                    t_i, t_j = pair
                    pair_search_stats['dynamic_bound_evals'] += 1
                    restore_phase2_state(scan_snapshot)
                    try:
                        old_i = remove_task(t_i)
                        old_j = remove_task(t_j)
                        current_pair_cost = (
                            self._allocation_cost(t_i, old_i[0], old_i[1])
                            + self._allocation_cost(t_j, old_j[0], old_j[1])
                        )
                        limit_i = current_pair_cost - min_structural_cost[t_j]
                        limit_j = current_pair_cost - min_structural_cost[t_i]
                        candidates_i = candidates_below(t_i, limit_i)
                        candidates_j = candidates_below(t_j, limit_j)
                        if not candidates_i or not candidates_j:
                            pair_search_stats['dynamic_bound_zero'] += 1
                            return 0.0

                        if bound_level >= 1:
                            candidates_i = [
                                candidate for candidate in candidates_i
                                if candidate_fits_base_memory(candidate)
                            ]
                            candidates_j = [
                                candidate for candidate in candidates_j
                                if candidate_fits_base_memory(candidate)
                            ]
                            if not candidates_i or not candidates_j:
                                pair_search_stats['dynamic_bound_zero'] += 1
                                return 0.0

                        pair_r_req = None
                        if bound_level >= 2:
                            other_log = (
                                total_rel_log[0]
                                - actual_log_vals[t_i]
                                - actual_log_vals[t_j]
                            )
                            other_r_prod = math.exp(other_log)
                            pair_r_req = self.R_req_G / max(
                                other_r_prod,
                                1e-300,
                            )
                            if pair_r_req > 1.0 + 1e-15:
                                pair_search_stats['dynamic_bound_zero'] += 1
                                return 0.0
                            pair_r_req = min(1.0, max(0.0, pair_r_req))

                        if bound_level >= 3:
                            pair_tasks = {t_i, t_j}
                            pair_key = ('dyn_bound', pair)
                            before_i = len(candidates_i)
                            before_j = len(candidates_j)
                            candidates_i, windows_i = (
                                filter_external_slot_candidates(
                                    t_i,
                                    candidates_i,
                                    pair_key,
                                    pair_tasks,
                                )
                            )
                            candidates_j, windows_j = (
                                filter_external_slot_candidates(
                                    t_j,
                                    candidates_j,
                                    pair_key,
                                    pair_tasks,
                                )
                            )
                            pair_search_stats[
                                'dynamic_bound_window_filters'
                            ] += (
                                before_i + before_j
                                - len(candidates_i) - len(candidates_j)
                            )
                            if not candidates_i or not candidates_j:
                                pair_search_stats['dynamic_bound_zero'] += 1
                                return 0.0

                        best_sum = min_reliable_independent_cost(
                            candidates_i,
                            candidates_j,
                            pair_r_req,
                        )
                        if not math.isfinite(best_sum):
                            pair_search_stats['dynamic_bound_zero'] += 1
                            return 0.0
                        return max(0.0, current_pair_cost - best_sum)
                    finally:
                        restore_phase2_state(scan_snapshot)

                while True:
                    exact_score, _exact_pairs = path_dp_score(exact_value)
                    upper_score, upper_pairs = path_dp_score(upper_value)
                    if upper_score <= exact_score + 1e-9:
                        pair_search_stats['lazy_dynasearch_upper_stops'] += 1
                        break

                    unknown_pairs = [
                        pair for pair in upper_pairs
                        if pair not in evaluated_pairs
                    ]
                    if not unknown_pairs:
                        break
                    pair_to_eval = max(
                        unknown_pairs,
                        key=lambda pair: (
                            refined_upper.get(pair, 0.0),
                            str(pair[0]),
                            str(pair[1]),
                        ),
                    )
                    if (
                        bound_level > 0
                        and pair_to_eval not in refined_pairs
                    ):
                        refined_upper[pair_to_eval] = min(
                            refined_upper.get(pair_to_eval, 0.0),
                            dynamic_pair_upper_bound(pair_to_eval),
                        )
                        refined_pairs.add(pair_to_eval)
                        continue
                    move = evaluate_pair_for_certificate(
                        pair_to_eval[0],
                        pair_to_eval[1],
                        0.0,
                    )
                    evaluated_pairs.add(pair_to_eval)
                    exact_moves[pair_to_eval] = move
                    pair_search_stats['lazy_dynasearch_exact_pairs'] += 1

                batch_moves = [
                    move for move in exact_moves.values()
                    if move is not None and move.get('gain', 0.0) > 1e-9
                ]
                ordered_pairs = ()

            for pair_pos, (_, neg_optimistic_gain, t_i, t_j) in enumerate(ordered_pairs):
                    # Pairs are ordered by an admissible gain upper bound.
                    # Once that bound cannot beat the incumbent, the remaining
                    # pairs cannot improve the current best move either.
                    if (
                        pruning
                        and self.pair_order == 'gain'
                        and -neg_optimistic_gain <= best_gain + 1e-9
                    ):
                        pair_search_stats['pairs_cost_pruned'] += (
                            len(ordered_pairs) - pair_pos
                        )
                        break
                    pair_search_stats['pairs_considered'] += 1
                    pair_key = self._canonical_pair(t_i, t_j)
                    incumbent_gain = 0.0 if batch_collect else best_gain
                    alloc_sig = (
                        (alloc[t_i][0], alloc[t_i][1]),
                        (alloc[t_j][0], alloc[t_j][1]),
                    )
                    if self.pair_move_cache and batch_collect:
                        cached_pair_move = pair_move_cache.get(pair_key)
                        if (
                            cached_pair_move is not None
                            and cached_pair_move.get('alloc_sig') == alloc_sig
                        ):
                            pair_search_stats['pair_move_cache_hits'] += 1
                            batch_moves.append(dict(cached_pair_move['move']))
                            pair_search_stats['batch_candidate_moves'] += 1
                            continue
                    restore_phase2_state(scan_snapshot)
                    old_i = remove_task(t_i)
                    old_j = remove_task(t_j)
                    current_pair_cost = (
                        self._allocation_cost(t_i, old_i[0], old_i[1])
                        + self._allocation_cost(t_j, old_j[0], old_j[1])
                    )

                    if bound_pruning:
                        limit_i = (
                            current_pair_cost
                            - incumbent_gain
                            - min_structural_cost[t_j]
                        )
                        limit_j = (
                            current_pair_cost
                            - incumbent_gain
                            - min_structural_cost[t_i]
                        )
                    else:
                        limit_i = float('inf')
                        limit_j = float('inf')
                    structural_i = candidates_below(t_i, limit_i)
                    structural_j = candidates_below(t_j, limit_j)
                    if not structural_i or not structural_j:
                        pair_search_stats['pairs_cost_pruned'] += 1
                        continue

                    other_log = (
                        total_rel_log[0]
                        - actual_log_vals[t_i]
                        - actual_log_vals[t_j]
                    )
                    other_r_prod = math.exp(other_log)
                    pair_r_req = self.R_req_G / max(other_r_prod, 1e-300)
                    if pair_r_req > 1.0 + 1e-15:
                        continue
                    pair_r_req = min(1.0, max(0.0, pair_r_req))

                    min_cost_i = structural_i[0]['cost']
                    min_cost_j = structural_j[0]['cost']
                    if bound_pruning and (
                        current_pair_cost - min_cost_i - min_cost_j
                        <= incumbent_gain + 1e-9
                    ):
                        pair_search_stats['pairs_cost_pruned'] += 1
                        continue

                    pair_tasks = {t_i, t_j}
                    if self.lazy_pair_candidates:
                        candidates_i = PairFilteredCandidateView(
                            t_i,
                            structural_i,
                            pair_key,
                            pair_tasks,
                            current_pair_cost,
                            min_cost_j,
                            incumbent_gain,
                            bound_pruning,
                        )
                        candidates_j = PairFilteredCandidateView(
                            t_j,
                            structural_j,
                            pair_key,
                            pair_tasks,
                            current_pair_cost,
                            min_cost_i,
                            incumbent_gain,
                            bound_pruning,
                        )
                        if not candidates_i or not candidates_j:
                            continue
                        windows_i = candidates_i.windows
                        windows_j = candidates_j.windows
                    else:
                        # Apply admissible cost bounds before the more expensive
                        # memory and timing checks.
                        candidates_i = []
                        for candidate in structural_i:
                            if (
                                bound_pruning
                                and current_pair_cost
                                - candidate['cost']
                                - min_cost_j
                                <= incumbent_gain + 1e-9
                            ):
                                pair_search_stats['candidate_cost_pruned'] += 1
                                break
                            if candidate_fits_base_memory(candidate):
                                candidates_i.append(candidate)

                        candidates_j = []
                        for candidate in structural_j:
                            if (
                                bound_pruning
                                and current_pair_cost
                                - min_cost_i
                                - candidate['cost']
                                <= incumbent_gain + 1e-9
                            ):
                                pair_search_stats['candidate_cost_pruned'] += 1
                                break
                            if candidate_fits_base_memory(candidate):
                                candidates_j.append(candidate)
                        if not candidates_i or not candidates_j:
                            continue

                        before_i = len(candidates_i)
                        before_j = len(candidates_j)
                        candidates_i, windows_i = filter_external_slot_candidates(
                            t_i,
                            candidates_i,
                            pair_key,
                            pair_tasks,
                        )
                        candidates_j, windows_j = filter_external_slot_candidates(
                            t_j,
                            candidates_j,
                            pair_key,
                            pair_tasks,
                        )
                        pair_search_stats['candidate_timing_pruned'] += (
                            before_i + before_j
                            - len(candidates_i) - len(candidates_j)
                        )
                        if not candidates_i or not candidates_j:
                            continue
                    other_max_aft = max(
                        (
                            task_aft[t]
                            for t in self.env.tasks
                            if t not in pair_tasks
                        ),
                        default=0.0,
                    )
                    move = search_candidate_combinations(
                        t_i,
                        t_j,
                        pair_key,
                        old_i,
                        old_j,
                        candidates_i,
                        candidates_j,
                        {t_i: windows_i, t_j: windows_j},
                        scan_cost,
                        other_r_prod,
                        current_pair_cost,
                        pair_r_req,
                        incumbent_gain,
                        other_max_aft,
                    )
                    if batch_collect and move is not None:
                        if self.pair_move_cache:
                            pair_move_cache[pair_key] = {
                                'alloc_sig': alloc_sig,
                                'move': cacheable_pair_move(move),
                            }
                            pair_search_stats['pair_move_cache_builds'] += 1
                        batch_moves.append(move)
                        pair_search_stats['batch_candidate_moves'] += 1
                    elif move is not None and move['gain'] > best_gain + 1e-9:
                        best_gain = move['gain']
                        best_move = move
                        if self.phase2_mode == 'pbpr_aft_first':
                            pair_search_stats['lazy_first_stops'] += 1
                            break

            def revalidate_batch_move(move, batch_idx):
                timer_start = time.perf_counter()
                t_i, t_j = move['pair']
                candidate_i = move.get('candidate_i')
                candidate_j = move.get('candidate_j')
                try:
                    if candidate_i is None or candidate_j is None:
                        return None
                    start_snapshot = snapshot_phase2_state()
                    try:
                        current_scan_cost = self._finalize_state(
                            current_result_state()
                        )['cost']
                        old_i = remove_task(t_i)
                        old_j = remove_task(t_j)
                        current_pair_cost = (
                            self._allocation_cost(t_i, old_i[0], old_i[1])
                            + self._allocation_cost(t_j, old_j[0], old_j[1])
                        )
                        other_log = (
                            total_rel_log[0]
                            - actual_log_vals[t_i]
                            - actual_log_vals[t_j]
                        )
                        other_r_prod = math.exp(other_log)
                        pair_r_req = self.R_req_G / max(other_r_prod, 1e-300)
                        if pair_r_req > 1.0 + 1e-15:
                            return None
                        pair_r_req = min(1.0, max(0.0, pair_r_req))
                        if (
                            candidate_i['r_val'] * candidate_j['r_val']
                            < pair_r_req - 1e-15
                        ):
                            return None
                        if not pair_fits_memory(candidate_i, candidate_j):
                            return None

                        pair_tasks = {t_i, t_j}
                        unique_pair_key = (
                            'batch',
                            batch_idx,
                            self._canonical_pair(t_i, t_j),
                        )
                        candidates_i, windows_i = filter_external_slot_candidates(
                            t_i,
                            [candidate_i],
                            unique_pair_key,
                            pair_tasks,
                        )
                        candidates_j, windows_j = filter_external_slot_candidates(
                            t_j,
                            [candidate_j],
                            unique_pair_key,
                            pair_tasks,
                        )
                        if not candidates_i or not candidates_j:
                            return None
                        other_max_aft = max(
                            (
                                task_aft[t]
                                for t in self.env.tasks
                                if t not in pair_tasks
                            ),
                            default=0.0,
                        )
                        return search_candidate_combinations(
                            t_i,
                            t_j,
                            unique_pair_key,
                            old_i,
                            old_j,
                            candidates_i,
                            candidates_j,
                            {t_i: windows_i, t_j: windows_j},
                            current_scan_cost,
                            other_r_prod,
                            current_pair_cost,
                            pair_r_req,
                            0.0,
                            other_max_aft,
                        )
                    finally:
                        restore_phase2_state(start_snapshot)
                finally:
                    pair_search_stats['time_revalidate_s'] += (
                        time.perf_counter() - timer_start
                    )

            def dynasearch_batch_plan(moves):
                """Pick the best non-overlapping AFT-adjacent move set."""
                move_by_pair = {}
                for move in moves:
                    pair = self._canonical_pair(*move['pair'])
                    incumbent = move_by_pair.get(pair)
                    if (
                        incumbent is None
                        or move['gain'] > incumbent['gain'] + 1e-9
                    ):
                        move_by_pair[pair] = move

                path_pairs = aft_adjacent_pairs_ordered()
                n_pairs = len(path_pairs)
                dp = [0.0] * (n_pairs + 1)
                take = [False] * n_pairs
                for idx, pair in enumerate(path_pairs, start=1):
                    move = move_by_pair.get(pair)
                    gain = move['gain'] if move is not None else 0.0
                    skip_gain = dp[idx - 1]
                    take_gain = (dp[idx - 2] if idx >= 2 else 0.0) + gain
                    if (
                        move is not None
                        and gain > 1e-9
                        and take_gain > skip_gain + 1e-9
                    ):
                        dp[idx] = take_gain
                        take[idx - 1] = True
                    else:
                        dp[idx] = skip_gain

                selected = []
                idx = n_pairs
                while idx > 0:
                    pair = path_pairs[idx - 1]
                    move = move_by_pair.get(pair)
                    gain = move['gain'] if move is not None else 0.0
                    take_gain = (dp[idx - 2] if idx >= 2 else 0.0) + gain
                    if (
                        take[idx - 1]
                        and move is not None
                        and abs(dp[idx] - take_gain) <= 1e-8
                    ):
                        selected.append(move)
                        idx -= 2
                    else:
                        idx -= 1
                selected.reverse()
                pair_search_stats['dynasearch_candidate_moves'] += len(moves)
                pair_search_stats['dynasearch_selected_moves'] += len(selected)
                if selected:
                    pair_search_stats['dynasearch_rounds'] += 1
                return selected

            if batch_collect and batch_moves:
                restore_phase2_state(scan_snapshot)
                selected_moves = []
                used_tasks = set()
                affected_nodes = set()
                if self.phase2_mode in {
                    'pbpr_aft_dynasearch',
                    'pbpr_aft_lazy_dynasearch',
                    'pbpr_aft_lazy_mem_dynasearch',
                    'pbpr_aft_lazy_rel_dynasearch',
                    'pbpr_aft_lazy_win_dynasearch',
                    'gain_batch_aft_dynasearch',
                }:
                    planned_moves = dynasearch_batch_plan(batch_moves)
                else:
                    planned_moves = sorted(
                        batch_moves,
                        key=lambda item: (
                            -item['gain'],
                            tuple(str(task) for task in item['pair']),
                        ),
                    )
                for move in planned_moves:
                    pair_tasks = set(move['pair'])
                    if used_tasks.intersection(pair_tasks):
                        continue
                    pair_search_stats['batch_revalidated_moves'] += 1
                    revalidated = revalidate_batch_move(
                        move,
                        len(selected_moves),
                    )
                    if revalidated is None:
                        pair_search_stats['batch_rejected_moves'] += 1
                        continue
                    restore_phase2_state(revalidated['snapshot'])
                    selected_moves.append(revalidated)
                    used_tasks.update(pair_tasks)
                    affected_nodes.update(
                        revalidated.get('affected_nodes', ())
                    )

                if selected_moves:
                    final_snapshot = snapshot_phase2_state()
                    total_gain = sum(move['gain'] for move in selected_moves)
                    best_move = {
                        'gain': total_gain,
                        'pair': tuple(
                            task
                            for move in selected_moves
                            for task in move['pair']
                        ),
                        'pairs': [
                            tuple(sorted(move['pair']))
                            for move in selected_moves
                        ],
                        'cost': self._finalize_state(
                            current_result_state()
                        )['cost'],
                        'wcrt': max(task_aft.values(), default=0.0),
                        'rel_val': math.exp(total_rel_log[0]),
                        'affected_nodes': tuple(sorted(affected_nodes)),
                        'snapshot': final_snapshot,
                        'batch_moves': selected_moves,
                    }
                    pair_search_stats['batch_committed_moves'] += (
                        len(selected_moves)
                    )
                restore_phase2_state(scan_snapshot)

            restore_phase2_state(scan_snapshot)
            pair_search_stats['pair_scan_runtime_s'] += (
                time.perf_counter() - scan_start
            )
            return best_move

        def run_gain_improvements(pass_limit):
            pass_idx = 0
            while pass_limit is None or pass_idx < pass_limit:
                best_move = None
                for t in self.env.tasks:
                    old_rule, old_p, old_intervals, old_r = remove_task(t)
                    old_cost = self._allocation_cost(t, old_rule, old_p, xie_cost=xie_cost_model)
                    candidates = enumerate_task_candidates(t, cost_upper_bound=old_cost - 1e-9)
                    if candidates:
                        best_candidate = self._choose_dtrg_candidate(candidates)
                        if best_move is None or best_candidate['gain'] > best_move['gain'] + 1e-9:
                            best_move = {'task': t, **best_candidate}
                    commit_task(t, old_rule, old_p, old_intervals, old_r)

                if best_move is None:
                    break
                t = best_move['task']
                remove_task(t)
                affected_nodes = {
                    node
                    for node, _, _ in alloc_intervals.get(t, [])
                } | {
                    node
                    for node, _, _ in best_move['alloc_ints']
                }
                commit_task(
                    t,
                    best_move['rule'],
                    best_move['p'],
                    best_move['alloc_ints'],
                    best_move['r_val'],
                )
                mark_committed_move((t,), affected_nodes)
                pass_idx += 1

        def run_gain_batch_improvements(scan_limit):
            scan_idx = 0
            while scan_limit is None or scan_idx < scan_limit:
                scan_snapshot = snapshot_phase2_state()
                pair_search_stats['single_scans'] += 1
                proposed_moves = []

                for t in self.env.tasks:
                    old_rule, old_p, old_intervals, old_r = remove_task(t)
                    old_cost = self._allocation_cost(
                        t,
                        old_rule,
                        old_p,
                        xie_cost=xie_cost_model,
                    )
                    candidates = enumerate_task_candidates(
                        t,
                        cost_upper_bound=old_cost - 1e-9,
                    )
                    pair_search_stats['single_candidates'] += len(candidates)
                    if candidates:
                        best_candidate = self._choose_dtrg_candidate(candidates)
                        if best_candidate['gain'] > 1e-9:
                            proposed_moves.append({
                                'task': t,
                                **best_candidate,
                            })
                    commit_task(t, old_rule, old_p, old_intervals, old_r)

                if not proposed_moves:
                    restore_phase2_state(scan_snapshot)
                    break

                restore_phase2_state(scan_snapshot)
                committed_this_scan = 0
                for proposed in sorted(
                    proposed_moves,
                    key=lambda item: (-item['gain'], str(item['task'])),
                ):
                    t = proposed['task']
                    pair_search_stats['single_revalidated_moves'] += 1
                    old_rule, old_p, old_intervals, old_r = remove_task(t)
                    old_cost = self._allocation_cost(
                        t,
                        old_rule,
                        old_p,
                        xie_cost=xie_cost_model,
                    )
                    candidates = enumerate_task_candidates(
                        t,
                        cost_upper_bound=old_cost - 1e-9,
                    )
                    pair_search_stats['single_candidates'] += len(candidates)
                    if candidates:
                        best_candidate = self._choose_dtrg_candidate(candidates)
                        if best_candidate['gain'] > 1e-9:
                            affected_nodes = {
                                node
                                for node, _, _ in old_intervals
                            } | {
                                node
                                for node, _, _ in best_candidate['alloc_ints']
                            }
                            commit_task(
                                t,
                                best_candidate['rule'],
                                best_candidate['p'],
                                best_candidate['alloc_ints'],
                                best_candidate['r_val'],
                            )
                            mark_committed_move((t,), affected_nodes)
                            pair_search_stats['single_accepted_moves'] += 1
                            committed_this_scan += 1
                            continue

                    commit_task(t, old_rule, old_p, old_intervals, old_r)
                    pair_search_stats['single_rejected_moves'] += 1

                if committed_this_scan == 0:
                    break
                scan_idx += 1

        def diagnostic_candidates(task, current_cost):
            """Inspect lower-cost plans in best-first order for diagnosis."""
            if self.blocker_diagnostic_limit is not None:
                source = ranked_cost_source_cache.get(task)
                if source is None:
                    source = RankedCostCandidateSource(task)
                    ranked_cost_source_cache[task] = source
                    pair_search_stats['candidate_cache_builds'] += 1
                else:
                    pair_search_stats['candidate_cache_hits'] += 1
                candidates = []
                for index in range(self.blocker_diagnostic_limit):
                    candidate = source.get(index)
                    if (
                        candidate is None
                        or candidate['cost'] >= current_cost - 1e-9
                    ):
                        break
                    candidates.append(candidate)
                return candidates

            cache_key = (task, True)
            cached = bounded_structural_cache.get(cache_key)
            if cached is None or cached['limit'] < current_cost - 1e-9:
                cached = {
                    'limit': current_cost,
                    'candidates': build_cost_bounded_candidates(
                        task,
                        current_cost,
                        True,
                    ),
                }
                bounded_structural_cache[cache_key] = cached
                pair_search_stats['candidate_cache_builds'] += 1
            else:
                pair_search_stats['candidate_cache_hits'] += 1
            return [
                candidate
                for candidate in cached['candidates']
                if candidate['cost'] < current_cost - 1e-9
            ]

        def blocker_guided_pair_scope(residual_tasks):
            """Build task pairs from all coupled blockers of cheaper plans."""
            timer_start = time.perf_counter()
            all_tasks = set(self.env.tasks)
            current_cost = {
                task: self._allocation_cost(
                    task,
                    alloc[task][0],
                    alloc[task][1],
                    xie_cost=xie_cost_model,
                )
                for task in self.env.tasks
            }
            current_mem_by_task = {}
            for task, (rule, placement) in alloc.items():
                by_node = defaultdict(float)
                for asil, node in zip(rule, placement):
                    by_node[node] += self.env.task_mem[task][asil]
                current_mem_by_task[task] = dict(by_node)

            interval_records = defaultdict(list)
            for task, intervals in alloc_intervals.items():
                for node, start, end in intervals:
                    interval_records[node].append((start, end, task))
            for records in interval_records.values():
                records.sort(key=lambda item: item[0])

            # The interval list excluding a task is invariant while the
            # blocker scope is being built.  Materialize it once instead of
            # rebuilding the filtered list for every lower-cost candidate.
            interval_records_without_task = {
                task: {
                    node: tuple(
                        record
                        for record in interval_records.get(node, ())
                        if record[2] != task
                    )
                    for node in self.env.nodes
                }
                for task in all_tasks
            }

            # Reliability partner tests have the form
            # UB(other) / R_current(other) >= threshold.  A sorted ratio
            # index turns the repeated scan over all tasks into a suffix
            # lookup while preserving the exact same partner set.
            current_reliability = {
                task: actual_r_vals[task]
                for task in all_tasks
            }
            reliability_upper = {
                task: task_reliability_upper_bound(task)
                for task in all_tasks
            }
            reliability_ratio_items = sorted(
                (
                    reliability_upper[task]
                    / max(current_reliability[task], 1e-300),
                    task,
                )
                for task in all_tasks
            )
            reliability_ratios = [
                item[0] for item in reliability_ratio_items
            ]

            def gap_exists(records, ready, deadline, wcet):
                if deadline < ready - 1e-12:
                    return False
                cursor = ready
                for start, end, _task in records:
                    if cursor + wcet <= start and cursor + wcet <= deadline:
                        return True
                    cursor = max(cursor, end)
                return cursor + wcet <= deadline

            pairs = set()
            try:
                for task in residual_tasks:
                    task_candidates = diagnostic_candidates(
                        task,
                        current_cost[task],
                    )
                    task_partner_scores = {}
                    current_task_mem = current_mem_by_task[task]
                    other_reliability = math.exp(
                        total_rel_log[0] - actual_log_vals[task]
                    )
                    boundary_tasks = (
                        set(self.env.dag_preds[task])
                        | set(self.env.dag_succs[task])
                    )

                    for candidate in task_candidates:
                        pair_search_stats['blocker_candidates_diagnosed'] += 1
                        partner_sets = []
                        violation_types = set()

                        for node, required_mem in candidate['mem_by_node']:
                            external_mem = (
                                mem_used[node]
                                - current_task_mem.get(node, 0.0)
                            )
                            deficit = (
                                external_mem
                                + required_mem
                                - self._n_mem[node]
                            )
                            if deficit <= 1e-12:
                                continue
                            violation_types.add('memory')
                            partner_sets.append({
                                other
                                for other in all_tasks - {task}
                                if current_mem_by_task[other].get(node, 0.0)
                                >= deficit - 1e-12
                            })

                        ready_t = 0.0
                        for pred in self.env.dag_preds[task]:
                            c_base = self.env.dag_succs[pred].get(task, 0.0)
                            ready_t = max(
                                ready_t,
                                task_aft[pred]
                                + hcomm(c_base, alloc[pred][1], candidate['p']),
                            )
                        deadline_t = self.RT_req
                        for succ, c_base in self.env.dag_succs[task].items():
                            deadline_t = min(
                                deadline_t,
                                task_ast[succ]
                                - hcomm(c_base, candidate['p'], alloc[succ][1]),
                            )

                        if deadline_t < ready_t - 1e-12:
                            violation_types.add('timing')
                            partner_sets.append(set(boundary_tasks))
                        else:
                            for node, wcet in zip(
                                candidate['p'],
                                candidate['wcets'],
                            ):
                                records = interval_records_without_task[
                                    task
                                ][node]
                                if gap_exists(records, ready_t, deadline_t, wcet):
                                    continue
                                violation_types.add('timing')
                                slot_blockers = {
                                    owner
                                    for start, end, owner in records
                                    if end > ready_t + 1e-12
                                    and start < deadline_t - 1e-12
                                }
                                partner_sets.append(
                                    slot_blockers | boundary_tasks
                                )

                        if (
                            other_reliability * candidate['r_val']
                            < self.R_req_G - 1e-15
                        ):
                            violation_types.add('reliability')
                            threshold = self.R_req_G / max(
                                other_reliability
                                * candidate['r_val'],
                                1e-300,
                            )
                            start = bisect.bisect_left(
                                reliability_ratios,
                                threshold - 1e-15,
                            )
                            reliability_partners = {
                                other
                                for _ratio, other
                                in reliability_ratio_items[start:]
                                if other != task
                            }
                            partner_sets.append(reliability_partners)

                        if not violation_types:
                            continue
                        if 'memory' in violation_types:
                            pair_search_stats['blocker_candidates_memory'] += 1
                        if 'timing' in violation_types:
                            pair_search_stats['blocker_candidates_timing'] += 1
                        if 'reliability' in violation_types:
                            pair_search_stats[
                                'blocker_candidates_reliability'
                            ] += 1
                        if len(violation_types) > 1:
                            pair_search_stats['blocker_candidates_multi'] += 1

                        partners = set.intersection(*partner_sets)
                        for other in partners:
                            optimistic_gain = (
                                current_cost[task]
                                + current_cost[other]
                                - candidate['cost']
                                - task_cost_lower_bound(other)
                            )
                            if optimistic_gain <= 1e-9:
                                continue
                            task_partner_scores[other] = max(
                                task_partner_scores.get(other, 0.0),
                                optimistic_gain,
                            )


                    ranked_partners = sorted(
                        task_partner_scores.items(),
                        key=lambda item: (-item[1], str(item[0])),
                    )
                    if self.blocker_partner_limit is not None:
                        ranked_partners = ranked_partners[
                            :self.blocker_partner_limit
                        ]
                    for other, _score in ranked_partners:
                        pairs.add(self._canonical_pair(task, other))
                pair_search_stats['blocker_edges_generated'] += len(pairs)
                return pairs
            finally:
                pair_search_stats['blocker_scope_build_runtime_s'] += (
                    time.perf_counter() - timer_start
                )

        def build_active_pair_scope():
            """Pairs triggered by residual single-task cost gaps and blockers."""
            residual_tasks = set()
            for task in self.env.tasks:
                current_cost = self._allocation_cost(
                    task,
                    alloc[task][0],
                    alloc[task][1],
                    xie_cost=xie_cost_model,
                )
                if current_cost - task_cost_lower_bound(task) > 1e-9:
                    residual_tasks.add(task)

            if not residual_tasks:
                return set()

            if self.pair_scope == 'all':
                return {
                    pair
                    for pair in self._path_related_pair_set()
                    if residual_tasks.intersection(pair)
                }

            if self.pair_scope == 'aft_adjacent':
                ordered = sorted(
                    self.env.tasks,
                    key=lambda task: (task_aft[task], str(task)),
                    reverse=True,
                )
                return {
                    self._canonical_pair(task_a, task_b)
                    for task_a, task_b in zip(ordered, ordered[1:])
                    if task_a in residual_tasks or task_b in residual_tasks
                }

            if self.pair_scope == 'cost_bound_all':
                return {
                    self._canonical_pair(task_a, task_b)
                    for index, task_a in enumerate(self.env.tasks)
                    for task_b in self.env.tasks[index + 1:]
                    if task_a in residual_tasks or task_b in residual_tasks
                }

            if self.pair_scope == 'blocker_guided':
                return blocker_guided_pair_scope(residual_tasks)

            full_scope = self._path_related_pair_set()

            include_shared_nodes = self.phase2_mode != 'gain_edge_pair'
            node_tasks = defaultdict(set)
            if include_shared_nodes:
                for task, (_rule, placement) in alloc.items():
                    for node in placement:
                        node_tasks[node].add(task)

            pairs = set()
            for task in residual_tasks:
                blockers = set(self.env.dag_preds[task]) | set(
                    self.env.dag_succs[task]
                )
                if include_shared_nodes:
                    for node in alloc[task][1]:
                        blockers.update(node_tasks[node])
                blockers.discard(task)
                for other in blockers:
                    pair = self._canonical_pair(task, other)
                    if pair in full_scope:
                        pairs.add(pair)
            return pairs

        def run_certificate_pair_refinement(pair_move_limit):
            pair_moves = 0
            while pair_move_limit is None or pair_moves < pair_move_limit:
                scope = build_active_pair_scope()
                pair_search_stats['active_pair_scopes'] += 1
                pair_search_stats['active_pairs_in_scope'] += len(scope)
                pair_search_stats['active_scope_sizes'].append(len(scope))
                if not pair_search_stats['active_scope_first_pairs']:
                    pair_search_stats['active_scope_first_pairs'] = sorted(
                        tuple(sorted(pair))
                        for pair in scope
                    )
                if not scope:
                    break

                active_pair_scope[0] = scope
                try:
                    best_pair_move = find_best_pbpr_move()
                finally:
                    active_pair_scope[0] = None

                if best_pair_move is None:
                    break

                restore_phase2_state(best_pair_move['snapshot'])
                pair_search_stats['accepted_pair_moves'] += 1
                pair_search_stats['active_pair_moves'] += 1
                pair_moves += 1
                accepted_pair = best_pair_move.get(
                    'pair',
                    best_pair_move.get('order', ()),
                )
                pair_search_stats['accepted_pairs'].append(
                    tuple(sorted(accepted_pair))
                )
                mark_committed_move(
                    accepted_pair,
                    best_pair_move.get('affected_nodes', ()),
                )

        if strict_pair_pbpr:
            strict_pair_moves = 0
            while (
                self.phase2_max_passes is None
                or strict_pair_moves < max_passes
            ):
                best_pair_move = find_best_pbpr_move()
                if best_pair_move is None:
                    break
                restore_phase2_state(best_pair_move['snapshot'])
                batch_moves = best_pair_move.get('batch_moves')
                if batch_moves:
                    move_count = len(batch_moves)
                    pair_search_stats['accepted_pair_moves'] += move_count
                    strict_pair_moves += move_count
                    for pair in best_pair_move.get('pairs', []):
                        pair_search_stats['accepted_pairs'].append(
                            tuple(sorted(pair))
                        )
                    mark_committed_move(
                        best_pair_move.get('pair', ()),
                        best_pair_move.get('affected_nodes', ()),
                    )
                else:
                    pair_search_stats['accepted_pair_moves'] += 1
                    strict_pair_moves += 1
                    accepted_pair = best_pair_move.get(
                        'pair',
                        best_pair_move.get('order', ()),
                    )
                    pair_search_stats['accepted_pairs'].append(
                        tuple(sorted(accepted_pair))
                    )
                    mark_committed_move(
                        accepted_pair,
                        best_pair_move.get('affected_nodes', ()),
                    )
                if self.phase2_mode == 'pbpr_scan':
                    break
        elif gain_driven:
            if self.phase2_mode == 'gain_batch':
                run_gain_batch_improvements(max_passes)
            elif self.phase2_mode == 'gain_batch_aft_dynasearch':
                run_gain_batch_improvements(None)
                pair_round_limit = max_passes
                pair_rounds = 0
                while (
                    pair_round_limit is None
                    or pair_rounds < pair_round_limit
                ):
                    best_pair_move = find_best_pbpr_move()
                    if best_pair_move is None:
                        break
                    restore_phase2_state(best_pair_move['snapshot'])
                    batch_moves = best_pair_move.get('batch_moves')
                    if batch_moves:
                        move_count = len(batch_moves)
                        pair_search_stats['accepted_pair_moves'] += move_count
                        for pair in best_pair_move.get('pairs', []):
                            pair_search_stats['accepted_pairs'].append(
                                tuple(sorted(pair))
                            )
                    else:
                        move_count = 1
                        pair_search_stats['accepted_pair_moves'] += 1
                        accepted_pair = best_pair_move.get(
                            'pair',
                            best_pair_move.get('order', ()),
                        )
                        pair_search_stats['accepted_pairs'].append(
                            tuple(sorted(accepted_pair))
                        )
                    mark_committed_move(
                        best_pair_move.get('pair', ()),
                        best_pair_move.get('affected_nodes', ()),
                    )
                    pair_rounds += 1
            elif self.phase2_mode in {'gain_cert_pair', 'gain_edge_pair'}:
                run_gain_improvements(None)
                run_certificate_pair_refinement(max_passes)
            else:
                run_sequential_pass()
                run_gain_improvements(None if chain_refine_pbpr else max_passes)
            if coop_enabled:
                run_pairwise_passes()
            elif chain_refine_pbpr:
                while True:
                    best_pair_move = find_best_pbpr_move()
                    if best_pair_move is None:
                        break
                    restore_phase2_state(best_pair_move['snapshot'])
                    pair_search_stats['accepted_pair_moves'] += 1
                    accepted_pair = best_pair_move.get(
                        'pair',
                        best_pair_move.get('order', ()),
                    )
                    pair_search_stats['accepted_pairs'].append(
                        tuple(sorted(accepted_pair))
                    )
                    mark_committed_move(
                        accepted_pair,
                        best_pair_move.get('affected_nodes', ()),
                    )
                    if self.phase2_mode == 'pbpr_scan':
                        break
                    # A pair move can reopen profitable single-task moves.
                    run_gain_improvements(None)
        else:
            run_sequential_pass()

        result_state = current_result_state()
        final_res = self._finalize_state(result_state)
        if xie_baseline:
            accept_result = (
                final_res['status'] == 'OK'
                and final_res['wcrt'] <= final_res['RT_req'] + 1e-9
                and final_res['rel_val'] >= final_res['R_req'] - 1e-15
            )
        else:
            accept_result = _is_feasible_result(final_res)
        if not accept_result:
            fallback = deepcopy(initial_state)
            fallback['status'] = 'OK'
            return fallback
        return result_state

    def _choose_dtrg_candidate(self, candidates):
        return max(candidates, key=lambda c: c['gain'])



# =====================================================================
# 2.5 多进程 worker（模块级，供 ExperimentRunner 使用）
# =====================================================================

def _timed_solve(name, fn):
    """Return one algorithm result with CPU-time and wall-time measurements."""
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    res = fn()
    res['runtime_ms'] = (time.process_time() - cpu_start) * 1000.0
    res['wall_runtime_ms'] = (time.perf_counter() - wall_start) * 1000.0
    return name, res


def _solve_algorithms(env, r_req, rt_req, weights, algos=('FRA', 'DRG', 'DARA', 'DTRG')):
    return dict(
        _timed_solve(
            algo,
            lambda algo=algo: MasterScheduler(
                deepcopy(env),
                r_req,
                rt_req,
                weights=weights,
                **paper_scheduler_kwargs(),
            ).solve_scheduler(algo),
        )
        for algo in algos
    )


def _solve_with_fair_baselines(
    env,
    r_req,
    rt_req,
    weights,
    include_literature=False,
    include_seq=False,
):
    """Run one formal paper experiment point.

    FRA/DRG are external literature references. They may be included in
    requirement, platform, and SDV-parameter studies, but they are checked
    post hoc because their search does not enforce ECU ASIL and memory
    deployability. DARA/DTRG always use the official paper settings from
    ``paper_methods.py``. ``include_seq`` is retained only for legacy
    validation scripts and is disabled in the manuscript experiments.
    """
    results = {}
    if include_literature:
        results.update(_solve_algorithms(env, r_req, rt_req, weights, algos=LITERATURE_ALGOS))

    paper_kwargs = paper_scheduler_kwargs()
    dara_scheduler = MasterScheduler(
        deepcopy(env),
        r_req,
        rt_req,
        weights=weights,
        **paper_kwargs,
    )

    def solve_dara_state():
        dara_state = dara_scheduler._solve_phase1('DARA')
        return dara_scheduler._finalize_state(dara_state), dara_state

    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    dara_res, dara_state = solve_dara_state()
    dara_res['runtime_ms'] = (time.process_time() - cpu_start) * 1000.0
    dara_res['wall_runtime_ms'] = (time.perf_counter() - wall_start) * 1000.0
    results['DARA'] = dara_res

    if include_seq:
        name = 'DTRG-Seq'
        sch = MasterScheduler(
            deepcopy(env),
            r_req,
            rt_req,
            weights=weights,
            **legacy_scheduler_kwargs(name),
        )
        _, res = _timed_solve(
            name,
            lambda sch=sch: sch.solve_scheduler('DTRG'),
        )
        results[name] = res

    def solve_dtrg_from_dara():
        if dara_state.get('status') != 'OK':
            return dara_scheduler._finalize_state(dara_state)
        refined = dara_scheduler._solve_phase2(dara_state, 'DTRG')
        return dara_scheduler._finalize_state(refined)

    _, dtrg_res = _timed_solve('DTRG', solve_dtrg_from_dara)
    results['DTRG'] = dtrg_res
    return results


def _is_feasible_result(res):
    return (
        res['status'] == 'OK'
        and res.get('mem_ok', True)
        and res.get('asil_ok', True)
        and res['wcrt'] <= res['RT_req'] + 1e-9
        and res['rel_val'] >= res['R_req'] - 1e-15
    )


def _meets_reliability_timing(res):
    """Xie-style baseline acceptance: reliability and real-time only."""
    return (
        res['status'] == 'OK'
        and res['wcrt'] <= res['RT_req'] + 1e-9
        and res['rel_val'] >= res['R_req'] - 1e-15
    )


def _saving_rows(results):
    fra_cost = results.get("FRA", {'cost': 0})["cost"]
    drg_cost = results.get("DRG", {'cost': 0})["cost"]
    dara_cost = results.get("DARA", {'cost': 0})["cost"]
    dtrg_cost = results.get("DTRG", {'cost': 0})["cost"]
    dtrg_seq_cost = results.get("DTRG-Seq", {'cost': 0})["cost"]

    saving_drg_vs_fra = (fra_cost - drg_cost) / fra_cost * 100 if fra_cost > 0 else 0.0
    saving_vs_dara = (dara_cost - dtrg_cost) / dara_cost * 100 if dara_cost > 0 else 0.0
    saving_gain_vs_seq = (dtrg_seq_cost - dtrg_cost) / dtrg_seq_cost * 100 if dtrg_seq_cost > 0 else 0.0
    valid_drg_saving = (
        "FRA" in results and "DRG" in results
        and results["FRA"]["status"] == "OK" and results["DRG"]["status"] == "OK" and fra_cost > 0
    )
    valid_dara_saving = (
        "DARA" in results and "DTRG" in results
        and results["DARA"]["status"] == "OK" and results["DTRG"]["status"] == "OK" and dara_cost > 0
    )
    valid_seq_saving = (
        "DTRG-Seq" in results and "DTRG" in results
        and results["DTRG-Seq"]["status"] == "OK" and results["DTRG"]["status"] == "OK"
        and dtrg_seq_cost > 0
    )

    return {
        'fra_cost': fra_cost,
        'dara_cost': dara_cost,
        'dtrg_seq_cost': dtrg_seq_cost,
        'saving_drg_vs_fra': saving_drg_vs_fra,
        'saving_vs_dara': saving_vs_dara,
        'saving_gain_vs_seq': saving_gain_vs_seq,
        'valid_drg_saving': valid_drg_saving,
        'valid_dara_saving': valid_dara_saving,
        'valid_seq_saving': valid_seq_saving,
    }


def _common_result_fields(res):
    return {
        'cost': res['cost'],
        'wcrt': res['wcrt'],
        'rel_val': res['rel_val'],
        'high_pct': res['high_pct'],
        'low_pct': res['low_pct'],
        'cross_edge_pct': res.get('cross_edge_pct', 0.0),
        'RT_req': res['RT_req'],
        'R_req': res['R_req'],
        'feasible': _is_feasible_result(res),
        'runtime_ms': res['runtime_ms'],
        'wall_runtime_ms': res['wall_runtime_ms'],
        'mem_ok': res.get('mem_ok', True),
        'asil_ok': res.get('asil_ok', True),
        'rt_ok': res['status'] == 'OK' and res['wcrt'] <= res['RT_req'] + 1e-9,
        'rel_ok': res['status'] == 'OK' and res['rel_val'] >= res['R_req'] - 1e-15,
        'status': res['status'],
    }


def _comparison_result_fields(algo_name, savings):
    """CSV-only comparison fields for the final DTRG row."""
    is_dtrg = algo_name == 'DTRG'
    return {
        'FRA_cost': savings['fra_cost'] if algo_name == 'DRG' and savings['valid_drg_saving'] else '',
        'saving_drg_vs_fra_pct': (
            savings['saving_drg_vs_fra'] if algo_name == 'DRG' and savings['valid_drg_saving'] else ''
        ),
        'DARA_cost': savings['dara_cost'] if is_dtrg and savings['valid_dara_saving'] else '',
        'saving_vs_dara_pct': savings['saving_vs_dara'] if is_dtrg and savings['valid_dara_saving'] else '',
        'DTRG_Seq_cost': savings['dtrg_seq_cost'] if is_dtrg and savings['valid_seq_saving'] else '',
        'saving_gain_vs_seq_pct': savings['saving_gain_vs_seq'] if is_dtrg and savings['valid_seq_saving'] else '',
    }


def _worker_exp1(args):
    """处理一个 R_req 点。"""
    r, env, rt_req_exp1, weights = args
    results = _solve_with_fair_baselines(
        env,
        r,
        rt_req_exp1,
        weights,
        include_literature=True,
        include_seq=False,
    )
    savings = _saving_rows(results)

    rows = []
    for algo_name, res in results.items():
        row = {
            'R_req': r,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        }
        rows.append(row)

    drg_saving = savings['saving_drg_vs_fra'] if savings['valid_drg_saving'] else None
    dtrg_saving = savings['saving_vs_dara'] if savings['valid_dara_saving'] else None
    return r, rows, drg_saving, dtrg_saving


def _worker_exp2(args):
    """处理一个 deadline slack 乘数。"""
    mult, env, rt_dara, weights = args
    rt_req_us = rt_dara * mult
    results = _solve_with_fair_baselines(
        env,
        0.90,
        rt_req_us,
        weights,
        include_literature=True,
        include_seq=False,
    )
    savings = _saving_rows(results)

    rows = []
    for algo_name, res in results.items():
        row = {
            'mult': mult,
            'deadline_us': rt_req_us,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        }
        rows.append(row)

    drg_saving = savings['saving_drg_vs_fra'] if savings['valid_drg_saving'] else None
    dtrg_saving = savings['saving_vs_dara'] if savings['valid_dara_saving'] else None
    return mult, rows, drg_saving, dtrg_saving


def _build_exp3_memory_environment(beta, seed):
    """Build a nested task-memory instance for one beta/seed pair."""
    base_seed = 4200 + int(seed)
    random.seed(base_seed)
    np.random.seed(base_seed)
    env = SystemEnvironment()

    # Reuse the same centered U[-0.5, 0.5] draw for every beta under a fixed
    # seed. Increasing beta widens task-level demand dispersion without
    # systematically increasing the mean aggregate memory load.
    factor_rng = random.Random(5200 + int(seed))
    for task in sorted(env.tasks, key=lambda x: int(x[1:])):
        for asil in ('A', 'B', 'C', 'D'):
            zeta = 1.0 + float(beta) * (factor_rng.random() - 0.5)
            env.task_mem[task][asil] *= zeta
    return env


def _build_exp3_memory_scale_environment(gamma):
    """Build the real SDV instance with uniformly scaled task memory demand."""
    random.seed(42)
    np.random.seed(42)
    env = SystemEnvironment()
    for task in env.tasks:
        for asil in ('A', 'B', 'C', 'D'):
            env.task_mem[task][asil] *= float(gamma)
    return env


def _worker_exp3(args):
    """Process one deterministic task-memory scale point."""
    gamma, r_req, rt_req_exp3, weights = args
    env = _build_exp3_memory_scale_environment(gamma)
    results = _solve_with_fair_baselines(
        env,
        r_req,
        rt_req_exp3,
        weights,
        include_literature=True,
        include_seq=False,
    )
    savings = _saving_rows(results)

    rows = []
    for algo_name, res in results.items():
        row = {
            'gamma': gamma,
            'R_req': r_req,
            'RT_req_us': rt_req_exp3,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        }
        rows.append(row)

    drg_saving = savings['saving_drg_vs_fra'] if savings['valid_drg_saving'] else None
    dtrg_saving = savings['saving_vs_dara'] if savings['valid_dara_saving'] else None
    return gamma, rows, drg_saving, dtrg_saving


def _worker_exp4(args):
    """处理一个 task_count 的所有四种算法，返回 (task_count, rows, drg_saving, dtrg_saving)。"""
    task_count, ccr, shape, heterogeneity, alpha, weights, r_req = args

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    probe_env = SyntheticTGGEnvironment(
        task_count=task_count, ccr=ccr, shape=shape,
        heterogeneity=heterogeneity, procs=16, seed=seed,
        force_tgg=False, tgg_tag=None, use_python_tgg=False,
        fixed_rtgg_dir=DATA_TGG_EXP4,
        tgg_topology_only=EXP4_TOPOLOGY_ONLY,
    )
    probe_sch = MasterScheduler(
        probe_env,
        r_req,
        float('inf'),
        weights=weights,
        **paper_scheduler_kwargs(),
    )
    dara_probe = probe_sch.solve_scheduler('DARA')
    if (
        dara_probe['status'] == 'OK'
        and math.isfinite(dara_probe['wcrt'])
        and dara_probe['wcrt'] > 0
    ):
        rt_dara = dara_probe['wcrt']
    else:
        rt_dara = 0.0

    if EXP4_DEADLINE_SOURCE in {'fra', 'max'}:
        fra_probe = MasterScheduler(
            deepcopy(probe_env),
            r_req,
            float('inf'),
            weights=weights,
            **paper_scheduler_kwargs(),
        ).solve_scheduler('FRA')
        rt_fra = fra_probe['wcrt'] if (
            fra_probe['status'] == 'OK'
            and math.isfinite(fra_probe['wcrt'])
            and fra_probe['wcrt'] > 0
        ) else float('inf')
    else:
        rt_fra = float('-inf')

    if EXP4_DEADLINE_SOURCE == 'fra':
        base_deadline = rt_fra
    elif EXP4_DEADLINE_SOURCE == 'max':
        base_deadline = max(rt_dara, rt_fra)
    else:
        base_deadline = rt_dara
    rt_req = math.ceil(alpha * base_deadline) if math.isfinite(base_deadline) else float('inf')

    random.seed(seed)
    np.random.seed(seed)
    env = SyntheticTGGEnvironment(
        task_count=task_count, ccr=ccr, shape=shape,
        heterogeneity=heterogeneity, procs=16, seed=seed,
        force_tgg=False, tgg_tag=None, use_python_tgg=False,
        fixed_rtgg_dir=DATA_TGG_EXP4,
        tgg_topology_only=EXP4_TOPOLOGY_ONLY,
    )
    results = _solve_with_fair_baselines(
        env,
        r_req,
        rt_req,
        weights,
        include_literature=True,
        include_seq=False,
    )

    savings = _saving_rows(results)

    rows = []
    for algo_name, res in results.items():
        rows.append({
            'task_count': task_count,
            'seed': seed,
            'ccr': ccr,
            'shape': shape,
            'heterogeneity': heterogeneity,
            'alpha': alpha,
            'R_req': r_req,
            'RT_DARA_us': rt_dara,
            'RT_req_us': rt_req,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        })

    drg_saving = savings['saving_drg_vs_fra'] if savings['valid_drg_saving'] else None
    dtrg_saving = savings['saving_vs_dara'] if savings['valid_dara_saving'] else None
    return task_count, rows, drg_saving, dtrg_saving


def _worker_exp5(args):
    """处理一个低性能 ECU 配置，返回 (num_low_ecus, rows, dtrg_saving)。"""
    (num_low_ecus, env, r_req, rt_req, weights, rt_dara_val) = args

    rt_dara = rt_dara_val
    results = _solve_with_fair_baselines(
        env,
        r_req,
        rt_req,
        weights,
        include_literature=True,
        include_seq=False,
    )
    savings = _saving_rows(results)
    dtrg_saving = savings['saving_vs_dara'] if savings['valid_dara_saving'] else None
    total_ecus = len(env.nodes)

    rows = []
    for algo_name, res in results.items():
        rows.append({
            'num_low_ecus': num_low_ecus,
            'total_ecus': total_ecus,
            'R_req': r_req,
            'RT_DARA_us': rt_dara,
            'RT_req_us': rt_req,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        })

    return num_low_ecus, rows, dtrg_saving


def _worker_exp6(args):
    """Ablation point for one variant."""
    variant, env, r_req, rt_req, weights = args
    if variant == 'DARA':
        sch = MasterScheduler(
            env,
            r_req,
            rt_req,
            weights=weights,
            **legacy_scheduler_kwargs('DARA-EFT'),
        )
        algo = 'DARA'
    elif variant == 'DTRG-Seq':
        sch = MasterScheduler(
            env,
            r_req,
            rt_req,
            weights=weights,
            **legacy_scheduler_kwargs('DTRG-Seq'),
        )
        algo = 'DTRG'
    elif variant == 'DTRG':
        sch = MasterScheduler(
            env,
            r_req,
            rt_req,
            weights=weights,
            **legacy_scheduler_kwargs('DTRG-Gain'),
        )
        algo = 'DTRG'
    else:
        raise ValueError(f'Unknown ablation variant: {variant}')

    name, res = _timed_solve(variant, lambda: sch.solve_scheduler(algo))
    row = {
        'variant': name,
        'R_req': r_req,
        'RT_req_us': rt_req,
        **_common_result_fields(res),
    }
    return variant, row


def _set_deploy_cost_heterogeneity(env, delta, seed):
    """Set paired task-node deployment factors for one random seed.

    A seed reuses the same standardized draws at every delta. Delta therefore
    changes only the HP-ECU heterogeneity amplitude, rather than replacing the
    underlying random task-node matrix.
    """
    delta = float(delta)
    rng = random.Random(7000 + int(seed) * 97)
    for task in env.tasks:
        for node, info in env.nodes.items():
            if info.get('is_high', False):
                env.deploy_factor[task][node] = 1.5 + delta * rng.uniform(-1.0, 1.0)
            else:
                env.deploy_factor[task][node] = rng.uniform(0.8, 1.2)
    for info in env.nodes.values():
        info['cost_factor'] = 1.5 if info.get('is_high', False) else 1.0
    return env


def _set_execution_performance_heterogeneity(env, omega, seed):
    """Set paired HP-ECU execution factors and rebuild WCET matrices."""
    omega = float(omega)
    rng = random.Random(8000 + int(seed) * 97)
    for info in env.nodes.values():
        if info.get('is_high', False):
            info['wcet_factor'] = 1.0 - 0.5 * omega * rng.random()
        else:
            info['wcet_factor'] = 1.0
    env.recompute_wcet_from_factors()
    return env


def _phase1_reference_wcrts(env, r_req, weights):
    """Return the FRA and DARA phase-1 WCRTs used to set a fair deadline."""
    kwargs = paper_scheduler_kwargs()
    fra_probe = MasterScheduler(
        deepcopy(env), r_req, float('inf'), weights=weights, **kwargs
    ).solve_scheduler('FRA')
    dara_probe = MasterScheduler(
        deepcopy(env), r_req, float('inf'), weights=weights, **kwargs
    ).solve_scheduler('DARA')

    def valid_wcrt(result):
        if (
            result.get('status') == 'OK'
            and math.isfinite(result.get('wcrt', float('inf')))
            and result.get('wcrt', 0.0) > 0
        ):
            return result['wcrt']
        return float('nan')

    return valid_wcrt(fra_probe), valid_wcrt(dara_probe), fra_probe, dara_probe


def _reference_deadline_from_phase1(env, r_req, deadline_alpha, weights):
    """Use ceil(alpha * max(RT_FRA, RT_DARA)) for paired comparisons."""
    rt_fra, rt_dara, fra_probe, dara_probe = _phase1_reference_wcrts(
        env, r_req, weights
    )
    candidates = [value for value in (rt_fra, rt_dara) if math.isfinite(value)]
    if not candidates:
        return None, rt_fra, rt_dara, f"FRA={fra_probe.get('status')},DARA={dara_probe.get('status')}"
    return math.ceil(float(deadline_alpha) * max(candidates)), rt_fra, rt_dara, 'OK'


def _probe_exp7_deadline(args):
    """Obtain the shared max(FRA, DARA) deadline for one paired random seed."""
    seed, env, r_req, deadline_alpha, weights = args
    env = _set_deploy_cost_heterogeneity(env, 0.50, seed)
    deadline, _rt_fra, _rt_dara, status = _reference_deadline_from_phase1(
        env, r_req, deadline_alpha, weights
    )
    return seed, deadline, status


def _worker_exp7(args):
    """Sensitivity point for task-node deployment-cost heterogeneity."""
    delta, seed, env, r_req, rt_req, weights = args
    env = _set_deploy_cost_heterogeneity(env, delta, seed)
    results = _solve_with_fair_baselines(
        env, r_req, rt_req, weights, include_literature=True
    )
    savings = _saving_rows(results)
    rt_dara = results.get('DARA', {}).get('wcrt', 0.0)

    rows = []
    for algo_name, res in results.items():
        rows.append({
            'delta': delta,
            'seed': seed,
            'R_req': r_req,
            'RT_DARA_us': rt_dara,
            'RT_req_us': rt_req,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        })
    return delta, seed, rows, savings['saving_vs_dara'] if savings['valid_dara_saving'] else None


def _worker_exp8(args):
    """Sensitivity point for the cross-domain message-WCRT factor."""
    rho, seed, env, r_req, deadline_alpha, weights = args
    env.set_comm_factor_range(float(rho), seed=9000 + int(seed) * 97)

    rt_req, _rt_fra, rt_dara, _status = _reference_deadline_from_phase1(
        deepcopy(env), r_req, deadline_alpha, weights
    )
    if rt_req is None:
        rt_req = float('inf')
    if not math.isfinite(rt_dara):
        rt_dara = 0.0

    results = _solve_with_fair_baselines(
        env, r_req, rt_req, weights, include_literature=True
    )
    savings = _saving_rows(results)

    rows = []
    for algo_name, res in results.items():
        rows.append({
            'rho': rho,
            'seed': seed,
            'R_req': r_req,
            'RT_DARA_us': rt_dara,
            'RT_req_us': rt_req,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        })
    return rho, seed, rows, savings['saving_vs_dara'] if savings['valid_dara_saving'] else None


def _worker_exp10(args):
    """Sensitivity point for execution-performance-factor heterogeneity."""
    omega, seed, env, r_req, deadline_alpha, weights = args
    env = _set_execution_performance_heterogeneity(env, omega, seed)

    rt_req, _rt_fra, rt_dara, _status = _reference_deadline_from_phase1(
        deepcopy(env), r_req, deadline_alpha, weights
    )
    if rt_req is None:
        rt_req = float('inf')
    if not math.isfinite(rt_dara):
        rt_dara = 0.0

    results = _solve_with_fair_baselines(
        env, r_req, rt_req, weights, include_literature=True
    )
    savings = _saving_rows(results)

    rows = []
    for algo_name, res in results.items():
        rows.append({
            'omega': omega,
            'seed': seed,
            'R_req': r_req,
            'RT_DARA_us': rt_dara,
            'RT_req_us': rt_req,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        })
    return omega, seed, rows, savings['saving_vs_dara'] if savings['valid_dara_saving'] else None


def _set_all_d_workload(env):
    """Force the workload to the original all-ASIL-D assumption used by Xie-style baselines."""
    for task in env.tasks:
        env.req_asil[task] = 'D'
    return env


def _worker_exp9(args):
    """All-ASIL-D compatibility experiment."""
    env, r_req, rt_req, weights = args
    results = _solve_with_fair_baselines(env, r_req, rt_req, weights, include_literature=True)
    savings = _saving_rows(results)
    rows = []
    for algo_name, res in results.items():
        rows.append({
            'scenario': 'all_asil_d',
            'R_req': r_req,
            'RT_req_us': rt_req,
            'algo': algo_name,
            **_common_result_fields(res),
            **_comparison_result_fields(algo_name, savings),
        })
    return rows, (
        savings['saving_drg_vs_fra'] if savings['valid_drg_saving'] else None
    ), (
        savings['saving_vs_dara'] if savings['valid_dara_saving'] else None
    )


# =====================================================================
# 3. 实验引擎
# =====================================================================
class ExperimentRunner:
    def __init__(self, args):
        self.args = args

    @staticmethod
    def _constraint_string(res):
        schedule_ok = res.get('status', 'OK') == 'OK'
        status_note = "" if schedule_ok else f" Status:{res.get('status')}"
        return (
            f"Mem:{'OK' if res.get('mem_ok', True) else 'VIOL'} "
            f"ASIL:{'OK' if res.get('asil_ok', True) else 'VIOL'} "
            f"RT:{'OK' if schedule_ok and res['wcrt'] <= res['RT_req'] + 1e-9 else 'VIOL'} "
            f"Rel:{'OK' if schedule_ok and res['rel_val'] >= res['R_req'] - 1e-15 else 'VIOL'}"
            f"{status_note}"
        )

    def _print_row(self, prefix, algo_name, res):
        print(
            f"{prefix} {display_name(algo_name):<10} {res['cost']:>9.1f}k€ "
            f"{res['wcrt']:>7.0f}us  R={res['rel_val']!r:<22} "
            f"HMem:{res['high_pct']:>5.1f}% LMem:{res['low_pct']:>5.1f}%  "
            f"{self._constraint_string(res)}"
        )

    def run_exp1(self):
        print("\n" + "═" * 120)
        print("🧪 [实验1] 全局可靠性约束压力测试 (松弛因子 = 1.0)")
        print("═" * 120)
        random.seed(42)
        np.random.seed(42)
        env = SystemEnvironment()

        # base_sch = MasterScheduler(env, 0.90, float('inf'))
        # dara_alloc = base_sch.solve_scheduler('DARA')
        # rt_dara = dara_alloc['wcrt']
        # rt_req_exp1 = rt_dara

        # Experiment 1 varies R_req(G)=0.90..0.99.  The common real-time
        # requirement is taken from the strictest point in this range,
        # R_req(G)=0.99, so no extra E1 numerical threshold is introduced.
        weights = {'w_time': 0.0, 'w_high': 0.0, 'w_node': 0.0, 'w_cost': 1.0}
        reference_reliability_req = 0.99
        dara_probe = MasterScheduler(
            deepcopy(env),
            reference_reliability_req,
            float("inf"),
            weights=weights,
            phase1_mode="rollout_scheme",
        ).solve_scheduler("DARA")
        if dara_probe['status'] != 'OK' or dara_probe['wcrt'] <= 0:
            raise RuntimeError(
                "Experiment 1 could not find a feasible DARA probe point "
                f"at R_req={reference_reliability_req}."
            )
        slack_factor = 1.0
        rt_dara = dara_probe["wcrt"]
        rt_req_exp1 = math.ceil(rt_dara * slack_factor)
        print(
            f"⏱️ DARA@R={reference_reliability_req} 响应时间: {rt_dara:.0f} us, "
            f"可靠性: {dara_probe['rel_val']:.9f}, 实验截止时间: {rt_req_exp1:.0f} us\n"
        )
        print(f"{'R_req':<8} {'算法':<9} {'成本':>10} {'响应时间':>8} {'可靠性':<25} {'HMem%':>7} {'LMem%':>7}  约束状态")
        print("-" * 120)

        csv_rows = []
        drg_savings_vs_fra = []
        dtrg_savings_vs_dara = []
        r_values = [round(x, 2) for x in np.arange(0.90, 1.00, 0.01)]
        worker_args = [(r, env, rt_req_exp1, weights) for r in r_values]
        n_procs = min(len(worker_args), multiprocessing.cpu_count())
        with multiprocessing.Pool(processes=n_procs) as pool:
            mp_results = pool.map(_worker_exp1, worker_args)

        for r, rows, drg_saving, dtrg_saving in sorted(mp_results, key=lambda x: x[0]):
            if drg_saving is not None:
                drg_savings_vs_fra.append(drg_saving)
            if dtrg_saving is not None:
                dtrg_savings_vs_dara.append(dtrg_saving)
            for row in rows:
                self._print_row(f"{r:<8.3f}", row['algo'], row)
                csv_rows.append(row)

        with open(os.path.join(DATA_RESULTS, 'exp1_results.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'R_req', 'algo', 'cost', 'wcrt', 'rel_val', 'high_pct', 'low_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'FRA_cost', 'saving_drg_vs_fra_pct', 'DARA_cost',
                'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)
        print(f"\n📁 exp1_results.csv saved to data/results/ ({len(csv_rows)} 行)")
        if drg_savings_vs_fra:
            print(
                f"📉 DRG vs FRA 平均降本: {np.mean(drg_savings_vs_fra):.2f}%, "
                f"最高降本: {np.max(drg_savings_vs_fra):.2f}%"
            )
        if dtrg_savings_vs_dara:
            print(
                f"📉 DTRG vs DARA 平均降本: {np.mean(dtrg_savings_vs_dara):.2f}%, "
                f"最高降本: {np.max(dtrg_savings_vs_dara):.2f}%"
            )

    def run_exp2(self):
        print("\n" + "═" * 120)
        print("🧪 [实验2] 实时宽容度与时间变现能力测试 (Slack-to-Cash)")
        print("═" * 120)
        random.seed(42)
        np.random.seed(42)
        env = SystemEnvironment()

        weights = {'w_time': 0.0, 'w_high': 0.0, 'w_node': 0.0, 'w_cost': 1.0}
        r_req = 0.90
        # Share Experiment 1's strictest reliability point so the reliability
        # and real-time sensitivity studies use one baseline.
        reference_reliability_req = 0.99
        base_sch = MasterScheduler(
            deepcopy(env),
            reference_reliability_req,
            float('inf'),
            weights=weights,
            phase1_mode="rollout_scheme",
        )
        dara_alloc = base_sch.solve_scheduler('DARA')
        if dara_alloc['status'] != 'OK' or dara_alloc['wcrt'] <= 0:
            raise RuntimeError(
                "Experiment 2 could not obtain the common DARA reference "
                f"at R_req={reference_reliability_req}."
            )
        rt_dara = math.ceil(dara_alloc['wcrt'])

        print(f"{'乘数':<6} {'死线(us)':<10} {'算法':<9} {'成本':>10} {'响应时间':>8} {'可靠性':<25} {'HMem%':>7} {'LMem%':>7}  约束状态")
        print("-" * 120)

        csv_rows = []
        drg_savings_vs_fra = []
        dtrg_savings_vs_dara = []
        mult_values = list(np.arange(1.0, 2.0, 0.1))
        worker_args = [(mult, env, rt_dara, weights) for mult in mult_values]
        n_procs = min(len(worker_args), multiprocessing.cpu_count())
        with multiprocessing.Pool(processes=n_procs) as pool:
            mp_results = pool.map(_worker_exp2, worker_args)

        for mult, rows, drg_saving, dtrg_saving in sorted(mp_results, key=lambda x: x[0]):
            if drg_saving is not None:
                drg_savings_vs_fra.append(drg_saving)
            if dtrg_saving is not None:
                dtrg_savings_vs_dara.append(dtrg_saving)
            for row in rows:
                self._print_row(f"{mult:<6.1f} {row['deadline_us']:<10.0f}", row['algo'], row)
                csv_rows.append(row)

        with open(os.path.join(DATA_RESULTS, 'exp2_results.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'mult', 'deadline_us', 'algo', 'cost', 'wcrt', 'rel_val', 'high_pct', 'low_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'FRA_cost', 'saving_drg_vs_fra_pct', 'DARA_cost',
                'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)
        print(f"\n📁 exp2_results.csv saved to data/results/ ({len(csv_rows)} 行)")
        print(
            f"📉 DRG vs FRA 平均降本: {np.mean(drg_savings_vs_fra):.2f}%, "
            f"最高降本: {np.max(drg_savings_vs_fra):.2f}%"
        )
        print(
            f"📉 DTRG vs DARA 平均降本: {np.mean(dtrg_savings_vs_dara):.2f}%, "
            f"最高降本: {np.max(dtrg_savings_vs_dara):.2f}%"
        )

    def run_exp3(self):
        print("\n" + "═" * 120)
        print("🧪 [实验3] 任务存储需求规模测试")
        print("═" * 120)

        r_req = 0.90
        weights = {'w_time': 0.0, 'w_high': 0.0, 'w_node': 0.0, 'w_cost': 1.0}
        gamma_values = [round(float(x), 1) for x in np.arange(0.2, 1.01, 0.2)]

        reference_reliability_req = 0.99
        probe_env = _build_exp3_memory_scale_environment(1.0)
        probe = MasterScheduler(
            deepcopy(probe_env),
            reference_reliability_req,
            float("inf"),
            weights=weights,
            **paper_scheduler_kwargs(),
        ).solve_scheduler("DARA")
        if probe['status'] != 'OK' or probe['wcrt'] <= 0:
            raise RuntimeError(
                "实验3无法在 gamma=1.0 下获得 DARA 参考截止期。"
            )
        rt_req_exp3 = math.ceil(probe['wcrt'])

        print(
            f"R_req={r_req}, gamma={gamma_values}, "
            f"统一 RT_req={rt_req_exp3:.0f} us。\n"
        )

        csv_rows = []
        dtrg_savings_vs_dara = []
        worker_args = [
            (gamma, r_req, rt_req_exp3, weights)
            for gamma in gamma_values
        ]
        n_procs = min(len(worker_args), multiprocessing.cpu_count())
        mp_results = []
        with multiprocessing.Pool(processes=n_procs) as pool:
            for idx, result in enumerate(
                pool.imap_unordered(_worker_exp3, worker_args, chunksize=1),
                start=1,
            ):
                mp_results.append(result)
                if idx % 2 == 0 or idx == len(worker_args):
                    print(
                        f"  exp3 progress: {idx}/{len(worker_args)} "
                        f"gamma jobs finished",
                        flush=True,
                    )

        for gamma, rows, _, dtrg_saving in sorted(
            mp_results,
            key=lambda x: x[0],
        ):
            if dtrg_saving is not None:
                dtrg_savings_vs_dara.append(dtrg_saving)

            for row in rows:
                csv_rows.append(row)

        output_name = getattr(self.args, "exp3_output", "exp3_results.csv")
        with open(os.path.join(DATA_RESULTS, output_name), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'gamma', 'R_req', 'RT_req_us',
                'algo', 'cost', 'wcrt',
                'rel_val', 'high_pct', 'low_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'FRA_cost', 'saving_drg_vs_fra_pct', 'DARA_cost',
                'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)

        print(f"\n📁 {output_name} saved to data/results/ ({len(csv_rows)} 行)")
        for gamma in gamma_values:
            gamma_rows = [
                row for row in csv_rows
                if row['algo'] == 'DTRG' and abs(float(row['gamma']) - gamma) < 1e-12
            ]
            feasible_rows = [row for row in gamma_rows if row['status'] == 'OK']
            savings = [
                float(row['saving_vs_dara_pct'])
                for row in feasible_rows
                if row.get('saving_vs_dara_pct') not in ('', None)
            ]
            mean_cost = np.mean([float(row['cost']) for row in feasible_rows]) if feasible_rows else float('nan')
            mean_saving = np.mean(savings) if savings else float('nan')
            print(
                f"gamma={gamma:.1f}: DTRG feasible {len(feasible_rows)}/{len(gamma_rows)}, "
                f"mean cost={mean_cost:.1f} k€, mean saving={mean_saving:.2f}%"
            )
        if dtrg_savings_vs_dara:
            print(
                f"📉 DTRG vs DARA 平均降本: {np.mean(dtrg_savings_vs_dara):.2f}%, "
                f"最高降本: {np.max(dtrg_savings_vs_dara):.2f}%"
            )

    @staticmethod
    def _clone_nested_low_platform(max_env, num_low_ecus):
        """
        Build a nested platform view from a max-low-ECU environment.

        The base environment is generated once with the largest low-ECU count.
        For a smaller platform, this method keeps all high-performance ECUs and
        the first `num_low_ecus` low-performance ECUs. All retained nodes
        preserve their original parameters and all task/edge attributes remain
        fixed.
        """
        env = deepcopy(max_env)
        env.num_low_ecus = num_low_ecus

        high_nodes = sorted(
            [n for n, info in env.nodes.items() if info.get('is_high', False)],
            key=lambda n: int(n[1:]),
        )
        low_nodes = sorted(
            [n for n, info in env.nodes.items() if not info.get('is_high', False)],
            key=lambda n: int(n[1:]),
        )
        keep_nodes = set(high_nodes + low_nodes[:num_low_ecus])

        env.nodes = {
            n: info for n, info in env.nodes.items()
            if n in keep_nodes
        }

        # Prune WCET matrices so rank_u and candidate enumeration only see
        # nodes available in this platform configuration.
        for t in env.tasks:
            for lvl_key in list(env.base_wcet[t].keys()):
                env.base_wcet[t][lvl_key] = {
                    n: w for n, w in env.base_wcet[t][lvl_key].items()
                    if n in keep_nodes
                }
                if hasattr(env, 'wcet_jitter'):
                    env.wcet_jitter[t][lvl_key] = {
                        n: jitter for n, jitter in env.wcet_jitter[t][lvl_key].items()
                        if n in keep_nodes
                    }
                env.task_asil_wcet_base[t][lvl_key] = {
                    n: w for n, w in env.task_asil_wcet_base[t][lvl_key].items()
                    if n in keep_nodes
                }
            env.deploy_factor[t] = {
                n: factor for n, factor in env.deploy_factor[t].items()
                if n in keep_nodes
            }
        env.comm_factor = {
            (src, dst): factor
            for (src, dst), factor in env.comm_factor.items()
            if src in keep_nodes and dst in keep_nodes
        }

        return env

    @staticmethod
    def _extend_low_platform_from_anchor(base_env, max_low_ecus, seed=5042):
        """
        Extend the paper's original (4,3) platform without perturbing it.

        The input base_env is the same SystemEnvironment() used by Experiments
        1-3. Existing task/DAG/node/WCET data are preserved exactly. Only new
        low-performance ECU parameters and WCET entries are generated beyond
        the original twelve low ECUs.
        """
        env = deepcopy(base_env)
        env.num_low_ecus = max_low_ecus

        node_rng = random.Random(seed)
        wcet_rng = random.Random(seed + 1)
        comm_rng = random.Random(seed + 2)
        next_id = max(int(n[1:]) for n in env.nodes) + 1
        current_low = sum(1 for info in env.nodes.values() if not info.get('is_high', False))
        high_nodes = sorted(
            [n for n, info in env.nodes.items() if info.get('is_high', False)],
            key=lambda n: int(n[1:]),
        )
        for low_idx in range(current_low, max_low_ecus):
            node_name = f'u{next_id}'
            next_id += 1
            parent_hp = high_nodes[low_idx % len(high_nodes)] if high_nodes else None
            domain_id = env.nodes[parent_hp]['domain_id'] if parent_hp else f'd_low_{low_idx + 1}'
            env.nodes[node_name] = {
                'type': 'Low',
                'is_high': False,
                'parent_hp': parent_hp,
                'domain_id': domain_id,
                'asil': 'D',
                'mem': sample_formal_value('ecu_memory_mb', node_rng),
                'lambda': sample_formal_failure_rate(node_rng),
                'cost_factor': 1.0,
                'wcet_factor': 1.0,
            }
            for t in env.tasks:
                env.deploy_factor[t][node_name] = 1.0
                for lvl in ASIL_LEVELS:
                    lvl_key = f'L_{lvl}'
                    wcet = sample_formal_value('wcet_us', wcet_rng)
                    env.task_asil_wcet_base[t][lvl_key][node_name] = wcet
                    env.wcet_jitter[t].setdefault(lvl_key, {})[node_name] = 1.0
                    env.base_wcet[t][lvl_key][node_name] = wcet

            env.comm_factor[(node_name, node_name)] = 0.0
            for other_node in env.nodes:
                if other_node == node_name:
                    continue
                factor = env._sample_comm_factor(node_name, other_node, comm_rng)
                env.comm_factor[(node_name, other_node)] = factor
                env.comm_factor[(other_node, node_name)] = factor

        return env

    def run_exp5(self):
        print("\n" + "═" * 120, flush=True)
        print("🧪 [实验5] 嵌套式低性能 ECU 数量敏感性分析", flush=True)
        print("═" * 120, flush=True)

        task_count = 31
        graph_label = 'sdv_31_task_graph'
        low_settings = [8, 12, 16, 20, 24]
        max_low_ecus = max(low_settings)
        r_req = 0.90
        alpha = 1.0
        weights = {'w_time': 0.00, 'w_high': 0.00, 'w_node': 0.00, 'w_cost': 1.00}
        base_seed = 42

        # Generate the default 4+12 platform first so that point is identical
        # to the other experiments. Smaller platforms retain a nested subset;
        # larger platforms append LP-ECUs without changing existing nodes.
        random.seed(base_seed)
        np.random.seed(base_seed)
        base_env = SystemEnvironment()
        max_env = self._extend_low_platform_from_anchor(
            base_env=base_env,
            max_low_ecus=max_low_ecus,
            seed=base_seed + 5000,
        )

        rt_dara_by_low = {}
        probe_failures = []
        for num_low_ecus in low_settings:
            env_probe = self._clone_nested_low_platform(max_env, num_low_ecus)
            probe_sch = MasterScheduler(env_probe, r_req, float('inf'), weights=weights)
            dara_probe = probe_sch.solve_scheduler('DARA')
            if (
                dara_probe['status'] == 'OK'
                and math.isfinite(dara_probe['wcrt'])
                and dara_probe['wcrt'] > 0
            ):
                rt_dara_by_low[num_low_ecus] = dara_probe['wcrt']
            else:
                probe_failures.append((num_low_ecus, dara_probe['status']))

        if not rt_dara_by_low:
            raise RuntimeError("实验5无法获得有效的 RT_DARA，请检查嵌套平台可行性。")

        reference_low = min(rt_dara_by_low)
        common_rt_req = math.ceil(rt_dara_by_low[reference_low])

        config_text = ",".join(f"4+{low}" for low in low_settings)
        print(
            f"所有平台统一设置 RT_req={common_rt_req} us，"
            f"取自最小可行平台 4+{reference_low} 的 ceil(RT_DARA)；"
            f"k in {config_text}, R_req={r_req}",
            flush=True,
        )
        if probe_failures:
            failures = ", ".join(f"4+{e}:{s}" for e, s in probe_failures)
            print(f"提示：以下平台的 DARA 探测失败：{failures}")

        print(
            f"{'Config':<8} {'ECUs':>5} {'RT_DARA':>9} {'RT_req':>9} {'算法':<9} "
            f"{'成本':>10} {'响应时间':>8} {'可靠性':<25} {'可行':>5} {'CPU ms':>9}  约束状态",
            flush=True,
        )
        print("-" * 135, flush=True)

        # 预构建每个配置的 environment
        config_envs = {}
        for num_low_ecus in low_settings:
            config_envs[num_low_ecus] = self._clone_nested_low_platform(max_env, num_low_ecus)

        # 多进程并行处理每个低性能 ECU 配置
        worker_args = [
            (low, config_envs[low], r_req, common_rt_req, weights,
             rt_dara_by_low.get(low, 0.0))
            for low in low_settings
        ]
        n_procs = min(len(worker_args), multiprocessing.cpu_count())
        with multiprocessing.Pool(processes=n_procs) as pool:
            mp_results = pool.map(_worker_exp5, worker_args)

        csv_rows = []
        summary_rows = []
        dtrg_savings_vs_dara = []

        for num_low_ecus, rows, dtrg_saving in sorted(mp_results, key=lambda x: x[0]):
            total_ecus = len(config_envs[num_low_ecus].nodes)
            config_label = f"4+{num_low_ecus}"
            rt_dara = rt_dara_by_low.get(num_low_ecus, 0.0)
            rt_req = common_rt_req

            if dtrg_saving is not None:
                dtrg_savings_vs_dara.append(dtrg_saving)

            for row in rows:
                feasible = row['feasible']
                print(
                    f"{config_label:<8} {total_ecus:>5} {rt_dara:>9.0f} {rt_req:>9.0f} {display_name(row['algo']):<10} "
                    f"{row['cost']:>9.1f}k€ {row['wcrt']:>7.0f}us  R={row['rel_val']!r:<22} "
                    f"{'Y' if feasible else 'N':>5} {row['runtime_ms']:>9.1f}  "
                    f"Mem:{'OK' if row['mem_ok'] else 'VIOL'} "
                    f"ASIL:{'OK' if row['asil_ok'] else 'VIOL'} "
                    f"RT:{'OK' if row['rt_ok'] else 'VIOL'} "
                    f"Rel:{'OK' if row['rel_ok'] else 'VIOL'}",
                    flush=True,
                )
                row['config'] = config_label
                row['num_high_ecus'] = 4
                row['num_low_ecus'] = num_low_ecus
                row['total_ecus'] = total_ecus
                row['task_count'] = task_count
                row['graph'] = graph_label
                row['alpha'] = alpha

            # Summary
            dara_row = next((r for r in rows if r['algo'] == 'DARA'), None)
            dtrg_row = next((r for r in rows if r['algo'] == 'DTRG'), None)
            if dara_row and dtrg_row:
                dara_cost = dara_row['cost']
                dtrg_cost = dtrg_row['cost']
                summary_rows.append({
                    'config': config_label,
                    'total_ecus': total_ecus,
                    'task_count': task_count,
                    'graph': graph_label,
                    'dara_cost': dara_cost,
                    'dtrg_cost': dtrg_cost,
                    'saving_vs_dara_pct': dtrg_saving if dtrg_saving is not None else '',
                    'dara_wcrt_us': dara_row['wcrt'],
                    'dtrg_wcrt_us': dtrg_row['wcrt'],
                    'dara_runtime_ms': dara_row['runtime_ms'],
                    'dtrg_runtime_ms': dtrg_row['runtime_ms'],
                    'dara_wall_runtime_ms': dara_row['wall_runtime_ms'],
                    'dtrg_wall_runtime_ms': dtrg_row['wall_runtime_ms'],
                    'dara_feasible': dara_row['feasible'],
                    'dtrg_feasible': dtrg_row['feasible'],
                })

            csv_rows.extend(rows)

        with open(os.path.join(DATA_RESULTS, 'exp5_results.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'config', 'num_high_ecus', 'num_low_ecus', 'total_ecus',
                'task_count', 'graph', 'alpha',
                'R_req', 'RT_DARA_us', 'RT_req_us', 'algo',
                'cost', 'wcrt', 'rel_val', 'high_pct', 'low_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'DARA_cost', 'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)

        with open(os.path.join(DATA_RESULTS, 'exp5_summary.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'config', 'total_ecus', 'task_count', 'graph',
                'dara_cost', 'dtrg_cost', 'saving_vs_dara_pct',
                'dara_wcrt_us', 'dtrg_wcrt_us',
                'dara_runtime_ms', 'dtrg_runtime_ms',
                'dara_wall_runtime_ms', 'dtrg_wall_runtime_ms',
                'dara_feasible', 'dtrg_feasible',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(summary_rows)

        def summarize(values):
            if not values:
                return "无有效样本"
            return f"平均降本: {np.mean(values):.2f}%, 最高降本: {np.max(values):.2f}%"

        print("\n平台规模敏感性汇总表")
        print(
            f"{'Config':<8} {'ECUs':>5} {'DARA Cost':>10} {'DTRG Cost':>10} "
            f"{'Saving':>8} {'DTRG WCRT':>10} {'DTRG CPU':>9}"
        )
        print("-" * 72)
        for row in summary_rows:
            saving = row['saving_vs_dara_pct']
            saving_text = f"{saving:.2f}%" if saving != '' else "N/A"
            print(
                f"{row['config']:<8} {row['total_ecus']:>5} "
                f"{row['dara_cost']:>9.1f}k {row['dtrg_cost']:>9.1f}k "
                f"{saving_text:>8} {row['dtrg_wcrt_us']:>9.0f}us "
                f"{row['dtrg_runtime_ms']:>9.1f}"
            )

        print(f"\n📁 exp5_results.csv saved to data/results/ ({len(csv_rows)} 行)")
        print(f"📁 exp5_summary.csv saved to data/results/ ({len(summary_rows)} 行)")
        print(f"📉 DTRG vs DARA {summarize(dtrg_savings_vs_dara)}")

    def run_exp6(self):
        print("\n" + "═" * 120)
        print("🧪 [实验6] 联合副本映射机制对比实验")
        print("═" * 120)
        from experiments.mapping_search_ablation import run_ablation

        run_ablation(
            seeds=PAPER_SEED_COUNT,
            workers=min(LEGACY_VALIDATION_WORKER_LIMIT, multiprocessing.cpu_count()),
            r_req=0.90,
            deadline_alpha=1.0,
        )

    def run_exp7(self):
        print("\n" + "═" * 120)
        print("🧪 [实验7] 任务-节点部署成本异质性敏感性实验")
        print("═" * 120)

        r_req = 0.90
        deadline_alpha = 1.00
        weights = {'w_time': 0.00, 'w_high': 0.00, 'w_node': 0.00, 'w_cost': 1.00}
        deltas = [0.0, 0.25, 0.50, 0.75, 1.00]
        seeds = list(range(SENSITIVITY_SEED_COUNT))

        random.seed(42)
        np.random.seed(42)
        base_env = SystemEnvironment()

        probe_args = [
            (seed, deepcopy(base_env), r_req, deadline_alpha, weights)
            for seed in seeds
        ]
        n_procs = min(len(probe_args), multiprocessing.cpu_count())
        with multiprocessing.Pool(processes=n_procs) as pool:
            probe_results = pool.map(_probe_exp7_deadline, probe_args)

        deadlines = {
            seed: deadline
            for seed, deadline, _status in probe_results
            if deadline is not None
        }
        if len(deadlines) != len(seeds):
            failed = [
                f"seed={seed}:{status}"
                for seed, deadline, status in probe_results
                if deadline is None
            ]
            raise RuntimeError(
                "实验7无法为全部随机种子获得 delta=0 的 DARA 基准调度："
                + ", ".join(failed)
            )

        print(
            f"每个 seed 的五个 delta 共用 RT_req="
            f"{deadline_alpha:.1f} × max(RT_FRA,RT_DARA)，仅改变成本异质性幅度。\n"
        )
        print(
            f"{'delta':<7} {'seed':<5} {'算法':<9} {'成本':>10} {'响应时间':>8} {'可靠性':<25} "
            f"{'HMem%':>7} {'LMem%':>7} {'CPU ms':>9}  约束状态"
        )
        print("-" * 125)

        worker_args = [
            (delta, seed, deepcopy(base_env), r_req, deadlines[seed], weights)
            for delta in deltas
            for seed in seeds
        ]
        n_procs = min(len(worker_args), multiprocessing.cpu_count())
        mp_results = []
        with multiprocessing.Pool(processes=n_procs) as pool:
            for idx, result in enumerate(
                pool.imap_unordered(_worker_exp7, worker_args, chunksize=1),
                start=1,
            ):
                mp_results.append(result)
                if idx % 10 == 0 or idx == len(worker_args):
                    print(
                        f"  exp7 progress: {idx}/{len(worker_args)} "
                        f"delta-seed jobs finished",
                        flush=True,
                    )

        csv_rows = []
        savings = []
        for delta, seed, rows, saving in sorted(mp_results, key=lambda x: (x[0], x[1])):
            if saving is not None:
                savings.append(saving)
            for row in rows:
                print(
                    f"{delta:<7.2f} {seed:<5d} {display_name(row['algo']):<10} {row['cost']:>9.1f}k€ {row['wcrt']:>7.0f}us "
                    f"R={row['rel_val']!r:<22} HMem:{row['high_pct']:>5.1f}% LMem:{row['low_pct']:>5.1f}% "
                    f"{row['runtime_ms']:>9.1f}  {self._constraint_string(row)}"
                )
                csv_rows.append(row)

        with open(os.path.join(DATA_RESULTS, 'exp7_results.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'delta', 'seed', 'R_req', 'RT_DARA_us', 'RT_req_us', 'algo',
                'cost', 'wcrt', 'rel_val', 'high_pct', 'low_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'DARA_cost', 'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)

        print(f"\n📁 exp7_results.csv saved to data/results/ ({len(csv_rows)} 行)")
        if savings:
            print(f"📉 DTRG vs DARA 平均降本: {np.mean(savings):.2f}%, 最高降本: {np.max(savings):.2f}%")

    def run_exp8(self):
        print("\n" + "═" * 120)
        print("🧪 [实验8] 跨域消息 WCRT 因子敏感性实验")
        print("═" * 120)

        r_req = 0.90
        deadline_alpha = 1.00
        weights = {'w_time': 0.00, 'w_high': 0.00, 'w_node': 0.00, 'w_cost': 1.00}
        rho_values = [0.0, 0.25, 0.50, 0.75, 1.00]
        seeds = list(range(SENSITIVITY_SEED_COUNT))

        random.seed(42)
        np.random.seed(42)
        base_env = SystemEnvironment()

        print(
            f"固定 R_req={r_req}，每个 rho-seed 点使用 "
            f"{deadline_alpha:.1f} × max(RT_FRA,RT_DARA) 作为实时要求。\n"
        )
        print(
            f"{'rho':<6} {'seed':<5} {'算法':<9} {'成本':>10} {'响应时间':>8} {'可靠性':<25} "
            f"{'InterECU%':>9} {'HMem%':>7} {'CPU ms':>9}  约束状态"
        )
        print("-" * 125)

        worker_args = [
            (rho, seed, deepcopy(base_env), r_req, deadline_alpha, weights)
            for rho in rho_values
            for seed in seeds
        ]
        n_procs = min(len(worker_args), multiprocessing.cpu_count())
        mp_results = []
        with multiprocessing.Pool(processes=n_procs) as pool:
            for idx, result in enumerate(
                pool.imap_unordered(_worker_exp8, worker_args, chunksize=1),
                start=1,
            ):
                mp_results.append(result)
                if idx % 10 == 0 or idx == len(worker_args):
                    print(
                        f"  exp8 progress: {idx}/{len(worker_args)} "
                        f"rho-seed jobs finished",
                        flush=True,
                    )

        csv_rows = []
        savings = []
        for rho, seed, rows, saving in sorted(mp_results, key=lambda x: (x[0], x[1])):
            if saving is not None:
                savings.append(saving)
            for row in rows:
                print(
                    f"{rho:<6.2f} {seed:<5d} {display_name(row['algo']):<10} {row['cost']:>9.1f}k€ {row['wcrt']:>7.0f}us "
                    f"R={row['rel_val']!r:<22} X:{row['cross_edge_pct']:>5.1f}% "
                    f"HMem:{row['high_pct']:>5.1f}% {row['runtime_ms']:>9.1f}  "
                    f"{self._constraint_string(row)}"
                )
                csv_rows.append(row)

        with open(os.path.join(DATA_RESULTS, 'exp8_results.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'rho', 'seed', 'R_req', 'RT_DARA_us', 'RT_req_us', 'algo',
                'cost', 'wcrt', 'rel_val', 'high_pct', 'low_pct', 'cross_edge_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'FRA_cost', 'saving_drg_vs_fra_pct',
                'DARA_cost', 'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)

        print(f"\n📁 exp8_results.csv saved to data/results/ ({len(csv_rows)} 行)")
        if savings:
            print(f"📉 DTRG vs DARA 平均降本: {np.mean(savings):.2f}%, 最高降本: {np.max(savings):.2f}%")

    def run_exp10(self):
        print("\n" + "═" * 120)
        print("🧪 [实验10] ECU 执行性能因子敏感性实验")
        print("═" * 120)

        r_req = 0.90
        deadline_alpha = 1.00
        weights = {'w_time': 0.00, 'w_high': 0.00, 'w_node': 0.00, 'w_cost': 1.00}
        omega_values = [0.0, 0.25, 0.50, 0.75, 1.00]
        seeds = list(range(SENSITIVITY_SEED_COUNT))

        random.seed(42)
        np.random.seed(42)
        base_env = SystemEnvironment()

        print(
            f"{'omega':<7} {'seed':<5} {'算法':<9} {'成本':>10} {'响应时间':>8} {'可靠性':<25} "
            f"{'HMem%':>7} {'LMem%':>7} {'CPU ms':>9}  约束状态"
        )
        print("-" * 125)

        worker_args = [
            (omega, seed, deepcopy(base_env), r_req, deadline_alpha, weights)
            for omega in omega_values
            for seed in seeds
        ]
        n_procs = min(len(worker_args), multiprocessing.cpu_count())
        mp_results = []
        with multiprocessing.Pool(processes=n_procs) as pool:
            for idx, result in enumerate(
                pool.imap_unordered(_worker_exp10, worker_args, chunksize=1),
                start=1,
            ):
                mp_results.append(result)
                if idx % 10 == 0 or idx == len(worker_args):
                    print(
                        f"  exp10 progress: {idx}/{len(worker_args)} "
                        f"omega-seed jobs finished",
                        flush=True,
                    )

        csv_rows = []
        savings = []
        for omega, seed, rows, saving in sorted(mp_results, key=lambda x: (x[0], x[1])):
            if saving is not None:
                savings.append(saving)
            for row in rows:
                print(
                    f"{omega:<7.2f} {seed:<5d} {display_name(row['algo']):<10} {row['cost']:>9.1f}k€ {row['wcrt']:>7.0f}us "
                    f"R={row['rel_val']!r:<22} HMem:{row['high_pct']:>5.1f}% LMem:{row['low_pct']:>5.1f}% "
                    f"{row['runtime_ms']:>9.1f}  {self._constraint_string(row)}"
                )
                csv_rows.append(row)

        with open(os.path.join(DATA_RESULTS, 'exp10_results.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'omega', 'seed', 'R_req', 'RT_DARA_us', 'RT_req_us', 'algo',
                'cost', 'wcrt', 'rel_val', 'high_pct', 'low_pct', 'cross_edge_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'DARA_cost', 'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)

        print(f"\n📁 exp10_results.csv saved to data/results/ ({len(csv_rows)} 行)")
        if savings:
            print(f"📉 DTRG vs DARA 平均降本: {np.mean(savings):.2f}%, 最高降本: {np.max(savings):.2f}%")

    def run_exp9(self):
        print("\n" + "═" * 120)
        print("🧪 [实验9] 全 ASIL-D 原始假设兼容性实验")
        print("═" * 120)

        r_req = 0.90
        deadline_alpha = 1.30
        weights = {'w_time': 0.00, 'w_high': 0.00, 'w_node': 0.00, 'w_cost': 1.00}

        random.seed(42)
        np.random.seed(42)
        env = _set_all_d_workload(SystemEnvironment())
        probe = MasterScheduler(deepcopy(env), r_req, float('inf'), weights=weights).solve_scheduler('DARA')
        if probe['status'] != 'OK' or probe['wcrt'] <= 0:
            raise RuntimeError("实验9无法获得 all-ASIL-D 下的 DARA 探测调度。")
        rt_req = math.ceil(deadline_alpha * probe['wcrt'])

        print(
            f"所有任务均设为 ASIL D, R_req={r_req}, RT_req={rt_req:.0f} us "
            f"({deadline_alpha:.1f} × all-D DARA WCRT)\n"
        )
        print(
            f"{'算法':<7} {'成本':>10} {'响应时间':>8} {'可靠性':<25} "
            f"{'HMem%':>7} {'LMem%':>7} {'CPU ms':>9}  约束状态"
        )
        print("-" * 115)

        rows, drg_saving, dtrg_saving = _worker_exp9((env, r_req, rt_req, weights))
        for row in rows:
            print(
                f"{display_name(row['algo']):<10} {row['cost']:>9.1f}k€ {row['wcrt']:>7.0f}us "
                f"R={row['rel_val']!r:<22} HMem:{row['high_pct']:>5.1f}% "
                f"LMem:{row['low_pct']:>5.1f}% {row['runtime_ms']:>9.1f}  "
                f"{self._constraint_string(row)}"
            )

        with open(os.path.join(DATA_RESULTS, 'exp9_results.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'scenario', 'R_req', 'RT_req_us', 'algo',
                'cost', 'wcrt', 'rel_val', 'high_pct', 'low_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'FRA_cost', 'saving_drg_vs_fra_pct', 'DARA_cost', 'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)

        print(f"\n📁 exp9_results.csv saved to data/results/ ({len(rows)} 行)")
        if drg_saving is not None:
            print(f"📉 DRG vs FRA 降本: {drg_saving:.2f}%")
        if dtrg_saving is not None:
            print(f"📉 DTRG vs DARA 降本: {dtrg_saving:.2f}%")

    def run_exp4(self):
        print("\n" + "═" * 120)
        print("🧪 [实验4] TGG 合成全 ASIL-D 层次化异构 ECU 规模扩展实验")
        print("═" * 120)

        task_counts = [50, 60, 70, 80, 90, 100]
        r_req = 0.90
        ccr = 1.0
        shape = 1.0
        heterogeneity = 0.5
        alpha = 1.0
        weights = {'w_time': 0.00, 'w_high': 0.00, 'w_node': 0.00, 'w_cost': 1.00}

        print(
            f"{'|T|':<5} {'RT_DARA':>9} {'RT_req':>9} {'算法':<9} {'成本':>10} "
            f"{'响应时间':>8} {'可靠性':<25} {'可行':>5} {'CPU ms':>9}  约束状态"
        )
        print("-" * 130)

        # 多进程并行处理每个 task_count
        worker_args = [
            (tc, ccr, shape, heterogeneity, alpha, weights, r_req)
            for tc in task_counts
        ]
        worker_limit = int(os.environ.get("ZDLA_EXP4_WORKERS", "1") or "1")
        n_procs = max(
            1,
            min(worker_limit, len(worker_args), multiprocessing.cpu_count()),
        )
        if n_procs == 1:
            results_list = []
            for idx, worker_arg in enumerate(worker_args, start=1):
                result = _worker_exp4(worker_arg)
                print(
                    f"  [exp4] 完成 {idx}/{len(worker_args)}: |T|={result[0]}",
                    flush=True,
                )
                results_list.append(result)
        else:
            with multiprocessing.Pool(processes=n_procs) as pool:
                results_list = []
                for idx, result in enumerate(
                    pool.imap_unordered(_worker_exp4, worker_args, chunksize=1),
                    start=1,
                ):
                    print(
                        f"  [exp4] 完成 {idx}/{len(worker_args)}: |T|={result[0]}",
                        flush=True,
                    )
                    results_list.append(result)

        # 按 task_count 排序并汇总
        results_list.sort(key=lambda x: x[0])

        csv_rows = []
        dtrg_savings_vs_dara = []

        for task_count, rows, _, dtrg_saving in results_list:
            csv_rows.extend(rows)
            if dtrg_saving is not None:
                dtrg_savings_vs_dara.append(dtrg_saving)

            # 打印结果（按 task_count 排序后打印）
            for row in rows:
                print(
                    f"{row['task_count']:<5} {row['RT_DARA_us']:>9.0f} {row['RT_req_us']:>9.0f} "
                    f"s={row['seed']:<6} {display_name(row['algo']):<10} "
                    f"{row['cost']:>9.1f}k€ {row['wcrt']:>7.0f}us  R={row['rel_val']!r:<22} "
                    f"{'Y' if row['feasible'] else 'N':>5} {row['runtime_ms']:>9.1f}  "
                    f"Mem:{'OK' if row['mem_ok'] else 'VIOL'} "
                    f"ASIL:{'OK' if row['asil_ok'] else 'VIOL'} "
                    f"RT:{'OK' if row['rt_ok'] else 'VIOL'} "
                    f"Rel:{'OK' if row['rel_ok'] else 'VIOL'}"
                )

        with open(os.path.join(DATA_RESULTS, 'exp4_results.csv'), 'w', newline='', encoding='utf-8') as f:
            fields = [
                'task_count', 'seed', 'ccr', 'shape', 'heterogeneity', 'alpha',
                'R_req', 'RT_DARA_us', 'RT_req_us', 'algo',
                'cost', 'wcrt', 'rel_val', 'high_pct', 'low_pct',
                'feasible', 'runtime_ms', 'wall_runtime_ms',
                'mem_ok', 'asil_ok', 'rt_ok', 'rel_ok', 'status',
                'FRA_cost', 'saving_drg_vs_fra_pct', 'DARA_cost',
                'saving_vs_dara_pct',
                'DTRG_Seq_cost', 'saving_gain_vs_seq_pct',
            ]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)

        def summarize(values):
            if not values:
                return "无有效样本"
            return f"平均降本: {np.mean(values):.2f}%, 最高降本: {np.max(values):.2f}%"

        print(f"\n📁 exp4_results.csv saved to data/results/ ({len(csv_rows)} 行)")
        print(f"📉 DTRG vs DARA {summarize(dtrg_savings_vs_dara)}")


if __name__ == "__main__":
    print(
        "WARNING: runner.py is the archived RTIA/DCPR experiment suite; "
        "use experiments/run_paper_method.py for the current manuscript method.",
        file=sys.stderr,
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, default="all", choices=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'all'])
    parser.add_argument(
        "--exp3-deadline-alpha",
        type=float,
        default=1.30,
        help="Deadline multiplier used by Experiment 1-c / runner exp 3.",
    )
    parser.add_argument(
        "--exp3-output",
        type=str,
        default="exp3_results.csv",
        help="CSV filename for Experiment 1-c / runner exp 3 results.",
    )
    args = parser.parse_args()

    runner = ExperimentRunner(args)
    if args.exp in ['1', 'all']:
        runner.run_exp1()
    if args.exp in ['2', 'all']:
        runner.run_exp2()
    if args.exp in ['3', 'all']:
        runner.run_exp3()
    if args.exp in ['4', 'all']:
        runner.run_exp4()
    if args.exp in ['5', 'all']:
        runner.run_exp5()
    if args.exp in ['6', 'all']:
        runner.run_exp6()
    if args.exp in ['7', 'all']:
        runner.run_exp7()
    if args.exp in ['8', 'all']:
        runner.run_exp8()
    if args.exp == '9':
        runner.run_exp9()
    if args.exp in ['10', 'all']:
        runner.run_exp10()
