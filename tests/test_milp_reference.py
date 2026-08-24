import math
import unittest

try:
    import gurobipy  # noqa: F401
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("gurobipy is not installed") from exc

from experiments.milp_reference import (
    MilpModelSizeLimitExceeded,
    MilpTotalTimeLimitExceeded,
    enumerate_complete_schemes,
    solve_exact_milp,
    validate_solution,
)
from experiments.scheduling_model import ErdosRenyiDAGEnvironment


class ExactMilpReferenceTests(unittest.TestCase):
    def build_env(self, task_count=1, seed=17):
        return ErdosRenyiDAGEnvironment(
            task_count=task_count,
            edge_probability=0.0,
            seed=seed,
            num_high_ecus=4,
            num_low_ecus=0,
        )

    def test_all_35_unique_four_ecu_schemes_are_enumerated(self):
        env = self.build_env()
        _, schemes = enumerate_complete_schemes(env)
        self.assertEqual(35, len(schemes["T1"]))
        keys = {(scheme.rule, scheme.placement) for scheme in schemes["T1"]}
        self.assertEqual(35, len(keys))

    def test_scheme_limit_stops_enumeration_without_truncating_a_result(self):
        env = self.build_env()
        with self.assertRaises(MilpModelSizeLimitExceeded) as captured:
            enumerate_complete_schemes(env, max_complete_schemes=10)
        self.assertEqual(10, captured.exception.limit)
        self.assertEqual(11, captured.exception.observed)

    def test_log_reliability_tolerance_accepts_only_numerical_deviation(self):
        env = self.build_env()
        scheduler, schemes = enumerate_complete_schemes(env)
        scheme = schemes["T1"][0]
        selected = {"T1": scheme}
        starts = {
            ("T1", scheme.index, replica.index): 0.0
            for replica in scheme.replicas
        }
        within = validate_solution(
            scheduler,
            selected,
            starts,
            scheme.reliability * math.exp(0.5e-6),
            10000.0,
        )
        outside = validate_solution(
            scheduler,
            selected,
            starts,
            scheme.reliability * math.exp(1.5e-6),
            10000.0,
        )
        self.assertTrue(within["valid"])
        self.assertFalse(within["strict_valid"])
        self.assertTrue(within["numerical_deviations"])
        self.assertFalse(outside["valid"])

    def test_total_limit_covers_scheme_enumeration_and_model_building(self):
        env = self.build_env()
        with self.assertRaises(MilpTotalTimeLimitExceeded):
            solve_exact_milp(
                env,
                r_req=0.1,
                rt_req=10000.0,
                time_limit=30.0,
                total_time_limit=1e-12,
                threads=1,
            )

    def test_one_task_objective_matches_exhaustive_minimum(self):
        env = self.build_env()
        _, schemes = enumerate_complete_schemes(env)
        expected = min(scheme.cost for scheme in schemes["T1"])
        result = solve_exact_milp(
            env,
            r_req=0.1,
            rt_req=10000.0,
            time_limit=30.0,
            threads=1,
        )
        self.assertEqual("OPTIMAL", result["status"])
        self.assertTrue(result["validation"]["valid"])
        self.assertTrue(math.isclose(expected, result["objective"], abs_tol=1e-7))

    def test_precedence_and_nonoverlap_schedule_is_validated(self):
        env = ErdosRenyiDAGEnvironment(
            task_count=2,
            edge_probability=1.0,
            seed=23,
            num_high_ecus=4,
            num_low_ecus=0,
        )
        result = solve_exact_milp(
            env,
            r_req=0.1,
            rt_req=20000.0,
            time_limit=30.0,
            threads=1,
        )
        self.assertEqual("OPTIMAL", result["status"])
        self.assertTrue(result["validation"]["valid"])
        self.assertFalse(result["validation"]["violations"])
        self.assertEqual(8, result["model"]["start_variable_count"])
        self.assertEqual(8, result["model"]["use_variable_count"])
        self.assertEqual(8, result["model"]["duration_variable_count"])
        self.assertEqual(1, result["model"]["communication_variable_count"])
        self.assertEqual(0, result["model"]["order_variable_count"])
        self.assertEqual(4, result["model"]["precedence_order_pairs_skipped"])
        self.assertEqual(12, result["model"]["communication_pair_constraint_count"])
        self.assertEqual(16, result["model"]["precedence_constraint_count"])

    def test_independent_tasks_use_compact_task_node_ordering(self):
        env = self.build_env(task_count=2, seed=23)
        result = solve_exact_milp(
            env,
            r_req=0.1,
            rt_req=20000.0,
            time_limit=30.0,
            threads=1,
        )
        self.assertEqual("OPTIMAL", result["status"])
        self.assertTrue(result["validation"]["valid"])
        self.assertEqual(8, result["model"]["start_variable_count"])
        self.assertEqual(8, result["model"]["use_variable_count"])
        self.assertEqual(8, result["model"]["duration_variable_count"])
        self.assertEqual(0, result["model"]["communication_variable_count"])
        self.assertEqual(4, result["model"]["order_variable_count"])

    def test_impossible_response_time_is_infeasible(self):
        env = self.build_env()
        _, schemes = enumerate_complete_schemes(env)
        minimum_finish = min(
            max(replica.duration for replica in scheme.replicas)
            for scheme in schemes["T1"]
        )
        result = solve_exact_milp(
            env,
            r_req=0.1,
            rt_req=0.5 * minimum_finish,
            time_limit=30.0,
            threads=1,
        )
        self.assertEqual("INFEASIBLE", result["status"])

    def test_infeasible_memory_is_reported(self):
        env = self.build_env()
        for node in env.nodes:
            env.nodes[node]["mem"] = 0.01
        result = solve_exact_milp(
            env,
            r_req=0.1,
            rt_req=10000.0,
            time_limit=30.0,
            threads=1,
        )
        self.assertEqual("INFEASIBLE", result["status"])
        self.assertFalse(result["has_solution"])


if __name__ == "__main__":
    unittest.main()
