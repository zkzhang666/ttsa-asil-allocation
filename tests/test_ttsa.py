"""Regression tests using only the public package and the synthetic DAG."""
import math
import unittest
from unittest.mock import patch

from examples.minimal_example import small_platform
from ttsa import algorithm, run_ttsa
from ttsa.model import MasterScheduler


class TestTTSA(unittest.TestCase):
    def test_two_task_dag(self):
        report = run_ttsa(small_platform(), r_req=0.99999, rt_req=10.0)
        self.assertEqual(report["status"], "OK")
        result = report["final"]
        self.assertTrue(result["asil_ok"] and result["mem_ok"] and result["feasible"])
        # Two ASIL-B subtasks per task. Each task takes max(2, 3) ms,
        # with one cross-ECU transfer of 1 ms on the dependency.
        self.assertEqual(result["wcrt"], 7.0)
        self.assertEqual(result["cost"], 12)
        p_failure = math.expm1(-2e-5) * math.expm1(-6e-5)
        self.assertAlmostEqual(result["reliability"], (1 - p_failure)**2, places=14)

    def test_deadline_miss(self):
        report = run_ttsa(small_platform(), r_req=0.99999, rt_req=1.0)
        self.assertEqual(report["status"], "SEARCH_FAIL")
        self.assertEqual(report["failure_stage"], "final_constraints")
        self.assertTrue(report["fallback_used"])
        self.assertFalse(report["final"]["feasible"])

    def test_reliability_precheck(self):
        report = run_ttsa(small_platform(), r_req=1.0, rt_req=10.0)
        self.assertEqual(report["status"], "RELIABILITY_IMPOSSIBLE")
        self.assertLess(report["reliability_certificate"]["system_max"], 1.0)

    def test_blocking_records(self):
        env = small_platform()
        # Both tasks need a D implementation on separate ECUs. With
        # 4 MB per ECU no lower-cost two-B option fits after releasing one task.
        for node in env.nodes.values():
            node["mem"] = 4
        for mem in env.task_mem.values():
            mem["B"] = 3
        scheduler = MasterScheduler(env, 0.0, 100)
        assignments = {
            task: algorithm._candidate(scheduler, task, ("D",), (node,))
            for task, node in zip(env.tasks, env.nodes)
        }
        blocked = {}
        alloc, _, _ = algorithm._repair_cost_by_single_scheme(
            scheduler, assignments, 0.0, final_blocked_by_task=blocked
        )
        self.assertTrue(any(blocked.values()))
        rescanned = algorithm._task_pair_scope(scheduler, alloc)
        with patch.object(algorithm, "_build_bundle", side_effect=AssertionError("rescanned")):
            cached = algorithm._task_pair_scope(scheduler, alloc, blocked_by_task=blocked)
        self.assertEqual(cached, rescanned)
        self.assertEqual(cached, {("sense", "act")})


if __name__ == "__main__":
    unittest.main()
