#!/usr/bin/env python3
"""Contract tests for the formal experiment parameter generator."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.runner import (
    ASIL_LEVELS,
    ErdosRenyiDAGEnvironment,
    FORMAL_OPEN_INTERVAL_KEYS,
    FORMAL_PARAMETER_RANGES,
    SyntheticTGGEnvironment,
    build_formal_environment,
)


def _in_range(value, key):
    lower, upper = FORMAL_PARAMETER_RANGES[key]
    if key in FORMAL_OPEN_INTERVAL_KEYS:
        return lower < value < upper
    return lower <= value <= upper


class FormalParameterModelTest(unittest.TestCase):
    def assert_environment_contract(self, env):
        for node in env.nodes.values():
            self.assertEqual(node['asil'], 'D')
            self.assertTrue(_in_range(node['lambda'], 'failure_rate_per_us'))
            self.assertTrue(_in_range(node['mem'], 'ecu_memory_mb'))
            self.assertIsInstance(node['mem'], float)
            self.assertEqual(node['cost_factor'], 1.0)
            self.assertEqual(node['wcet_factor'], 1.0)

        for task in env.tasks:
            costs = [env.dev_cost[task][level] for level in ASIL_LEVELS]
            self.assertEqual(costs, sorted(costs))
            self.assertTrue(all(a < b for a, b in zip(costs, costs[1:])))
            self.assertTrue(all(
                _in_range(cost, 'development_cost_keuro') for cost in costs
            ))
            self.assertTrue(all(isinstance(cost, float) for cost in costs))
            for level in ASIL_LEVELS:
                self.assertTrue(_in_range(
                    env.task_mem[task][level], 'task_memory_mb'
                ))
                self.assertIsInstance(env.task_mem[task][level], float)
                for wcet in env.base_wcet[task][f'L_{level}'].values():
                    self.assertTrue(_in_range(wcet, 'wcet_us'))
                    self.assertIsInstance(wcet, float)
            self.assertTrue(all(
                factor == 1.0 for factor in env.deploy_factor[task].values()
            ))

        for successors in env.dag_succs.values():
            for wcrt in successors.values():
                self.assertTrue(_in_range(wcrt, 'message_wcrt_us'))
                self.assertIsInstance(wcrt, float)
        self.assertTrue(all(factor == 0.0 for factor in env.comm_factor.values()))

    def test_31_task_environment_across_seeds(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                self.assert_environment_contract(build_formal_environment(seed))

    def test_tgg_uses_the_same_parameter_model(self):
        random.seed(42)
        np.random.seed(42)
        with tempfile.TemporaryDirectory() as tmp_dir:
            topology = Path(tmp_dir) / 'rtgg_nodes_5_test.txt'
            topology.write_text(
                '5\nsrc dst comm\n1 2 1\n1 3 1\n2 4 1\n3 4 1\n4 5 1\n',
                encoding='utf-8',
            )
            env = SyntheticTGGEnvironment(
                task_count=5,
                fixed_rtgg_dir=tmp_dir,
            )
            self.assert_environment_contract(env)

    def test_ordered_erdos_renyi_graph_is_a_dag(self):
        env = ErdosRenyiDAGEnvironment(
            task_count=50,
            edge_probability=0.9,
            seed=42,
        )
        self.assert_environment_contract(env)
        for src, successors in env.dag_succs.items():
            self.assertTrue(all(int(src[1:]) < int(dst[1:]) for dst in successors))

    def test_erdos_renyi_parameters_do_not_depend_on_edge_probability(self):
        sparse = ErdosRenyiDAGEnvironment(50, edge_probability=0.04, seed=42)
        dense = ErdosRenyiDAGEnvironment(50, edge_probability=0.9, seed=42)

        self.assertEqual(sparse.nodes, dense.nodes)
        self.assertEqual(sparse.task_mem, dense.task_mem)
        self.assertEqual(sparse.dev_cost, dense.dev_cost)
        self.assertEqual(sparse.base_wcet, dense.base_wcet)
        self.assertEqual(sparse.deploy_factor, dense.deploy_factor)
        sparse_edges = {
            (src, dst): wcrt
            for src, successors in sparse.dag_succs.items()
            for dst, wcrt in successors.items()
        }
        dense_edges = {
            (src, dst): wcrt
            for src, successors in dense.dag_succs.items()
            for dst, wcrt in successors.items()
        }
        self.assertLess(set(sparse_edges), set(dense_edges))
        self.assertTrue(all(
            dense_edges[edge] == wcrt for edge, wcrt in sparse_edges.items()
        ))


if __name__ == '__main__':
    unittest.main()
