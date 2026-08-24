import unittest
from copy import deepcopy
from unittest.mock import patch

from experiments.literature_baselines import (
    HU_DECOMPOSITION_BONUS_ETA,
    _cost_first_schedule,
    _direct_cost,
    _literature_schedule,
    _maximum_reliability_candidate,
    _repair_hu_reliability,
    _rrs_transition_key,
    derive_algorithm1_reference_rt,
    derive_cost_schedule_reference_rt,
    run_drg,
    run_rrs,
    run_trs,
)
from experiments.runner import MasterScheduler, build_formal_environment
from experiments.two_stage_scheme_method import (
    _minimum_injective_assignment,
    _task_reliability_upper_bound,
)


class LiteratureBaselinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = build_formal_environment(seed=42)
        cls.rt_req, cls.reference = derive_cost_schedule_reference_rt(
            cls.env,
            1.0,
        )

    def test_reference_response_time_is_derived(self):
        self.assertIsNotNone(self.rt_req)
        self.assertGreater(self.rt_req, 0.0)
        self.assertEqual(self.reference["status"], "OK")

    def test_cost_schedule_reference_has_no_reliability_repair(self):
        requirement, reference = derive_cost_schedule_reference_rt(
            self.env,
            0.8,
        )

        self.assertIsNotNone(requirement)
        self.assertEqual(reference["status"], "OK")
        self.assertFalse(reference["rho_dependent"])
        self.assertEqual(
            reference["reference_schedule"],
            "hu_section_a_cost_minimization",
        )
        self.assertIsNone(reference["reliability_repair"])
        self.assertAlmostEqual(
            requirement,
            0.8 * reference["reference_response_time"],
        )

    def test_algorithm1_reference_is_marked_as_ablation(self):
        _, reference = derive_algorithm1_reference_rt(
            self.env,
            0.9,
            0.8,
        )

        self.assertTrue(reference["rho_dependent"])
        self.assertEqual(
            reference["reference_schedule"],
            "hu_algorithm1_reliability_constrained",
        )

    def test_drg_reports_but_does_not_enforce_memory(self):
        env = deepcopy(self.env)
        for node in env.nodes:
            env.nodes[node]["mem"] = 0.0
        result = run_drg(env, 0.9, float("inf"))

        self.assertEqual(result["status"], "OK")
        self.assertFalse(result["final"]["mem_ok"])
        self.assertEqual(
            result["constraint_scope"],
            "reliability_real_time_and_distinct_ecu_subtasks",
        )
        self.assertTrue(result["final"]["replica_independence_ok"])

    def test_drg_orders_insertable_ecus_by_reliability(self):
        env = deepcopy(self.env)
        target = "T1"
        env.dag_preds[target] = []
        env.dag_succs[target] = {}
        for node in env.nodes:
            env.nodes[node]["lambda"] = 1e-2
            env.base_wcet[target]["L_B"][node] = 1.0
        env.nodes["u1"]["lambda"] = 1e-6
        env.base_wcet[target]["L_B"]["u1"] = 100.0
        env.nodes["u2"]["lambda"] = 2e-6
        env.base_wcet[target]["L_B"]["u2"] = 60.0
        env.nodes["u3"]["lambda"] = 1e-3
        env.base_wcet[target]["L_B"]["u3"] = 1.0

        scheduler = MasterScheduler(env, 0.0, float("inf"))
        nodes = list(env.nodes)
        placement, intervals = (
            scheduler._xie_drg_reliability_ordered_placement(
                task=target,
                rule=("B", "B"),
                candidate_lists=(nodes, nodes),
                alloc={},
                task_ast={},
                task_aft={},
                node_intervals={node: [] for node in nodes},
            )
        )

        self.assertEqual(placement, ("u1", "u2"))
        self.assertEqual(len(placement), len(set(placement)))
        self.assertEqual(
            intervals,
            (("u1", 0.0, 100.0), ("u2", 0.0, 60.0)),
        )

    def test_precedence_check_uses_each_subtask_message_delay(self):
        env = deepcopy(self.env)
        env.dag_succs = {
            task: {} for task in env.tasks
        }
        env.dag_preds = {
            task: [] for task in env.tasks
        }
        env.dag_succs["T1"]["T2"] = 2.0
        env.dag_preds["T2"] = ["T1"]
        scheduler = MasterScheduler(env, 0.0, float("inf"))

        alloc = {
            "T1": (("D",), ("u1",)),
            "T2": (("B", "B"), ("u1", "u2")),
        }
        intervals = {
            "T1": [("u1", 0.0, 1.0)],
            "T2": [
                ("u1", 1.0, 2.0),
                ("u2", 3.0, 4.0),
            ],
        }

        self.assertTrue(
            scheduler._precedence_constraints_hold(
                alloc=alloc,
                alloc_intervals=intervals,
                task_ast={"T1": 0.0, "T2": 1.0},
                task_aft={"T1": 1.0, "T2": 4.0},
            )
        )
        intervals["T2"][1] = ("u2", 2.9, 3.9)
        self.assertFalse(
            scheduler._precedence_constraints_hold(
                alloc=alloc,
                alloc_intervals=intervals,
                task_ast={"T1": 0.0, "T2": 1.0},
                task_aft={"T1": 1.0, "T2": 3.9},
            )
        )

    def test_hu_schedule_uses_per_subtask_message_arrival(self):
        env = deepcopy(self.env)
        env.tasks = ["T1", "T2"]
        env.dag_succs = {"T1": {"T2": 2.0}, "T2": {}}
        env.dag_preds = {"T1": [], "T2": ["T1"]}
        for task in env.tasks:
            for asil in ("A", "B", "C", "D"):
                for node in env.nodes:
                    env.base_wcet[task][f"L_{asil}"][node] = 1.0
        scheduler = MasterScheduler(env, 0.0, float("inf"))
        allocations = {
            "T1": {
                "rule": ("D",),
                "p": ("u1",),
                "r_val": scheduler._task_reliability(
                    "T1", ("D",), ("u1",)
                ),
            },
            "T2": {
                "rule": ("B", "B"),
                "p": ("u1", "u2"),
                "r_val": scheduler._task_reliability(
                    "T2", ("B", "B"), ("u1", "u2")
                ),
            },
        }

        evaluation = _literature_schedule(scheduler, allocations)
        cross_delay = scheduler._hier_comm(
            2.0, ("u1",), ("u2",), "RRS"
        )
        self.assertAlmostEqual(evaluation["task_ast"]["T2"], 1.0)
        self.assertAlmostEqual(evaluation["wcrt"], 2.0 + cross_delay)

    def test_duplicate_ecus_do_not_receive_independent_reliability(self):
        scheduler = MasterScheduler(
            deepcopy(self.env),
            0.0,
            float("inf"),
        )

        self.assertEqual(
            scheduler._task_reliability(
                "T1",
                ("B", "B"),
                ("u1", "u1"),
            ),
            0.0,
        )

    def test_maximum_reliability_assignment_is_cached(self):
        scheduler = MasterScheduler(
            deepcopy(self.env),
            0.0,
            float("inf"),
        )
        target = "experiments.literature_baselines._minimum_injective_assignment"
        with patch(target, wraps=_minimum_injective_assignment) as solve:
            first = _maximum_reliability_candidate(
                scheduler,
                "T1",
                ("A", "A", "A", "A"),
            )
            second = _maximum_reliability_candidate(
                scheduler,
                "T1",
                ("A", "A", "A", "A"),
            )

        self.assertEqual(first, second)
        self.assertEqual(solve.call_count, 1)

    def test_rrs_returns_a_checked_result_or_explicit_failure(self):
        result = run_rrs(self.env, 0.9, self.rt_req)

        self.assertIn(result["status"], {
            "OK",
            "CONSTRUCTION_FAIL",
            "RELIABILITY_FAIL",
            "PRS_FAIL",
            "REALTIME_FAIL",
        })
        if result["final"] is not None:
            self.assertGreaterEqual(
                result["final"]["reliability"],
                0.9 - 1e-15,
            )
            self.assertTrue(
                result["final"]["replica_independence_ok"]
            )
        for item in result.get("allocations", {}).values():
            self.assertEqual(len(item["ecus"]), len(set(item["ecus"])))
        if result.get("prs"):
            self.assertEqual(result["prs"]["quota_scope"], "subtask")
            self.assertTrue(result["prs"]["distinct_ecu_subtasks"])
            for record in result["prs"]["quota_records"]:
                self.assertGreaterEqual(
                    record["reliability"],
                    record["quota"] - 1e-15,
                )
        if result.get("rrs"):
            self.assertEqual(
                result["rrs"]["reference_cost"],
                result["reliability_repair"]["reference_cost"],
            )
            self.assertEqual(
                result["rrs"]["eta"],
                HU_DECOMPOSITION_BONUS_ETA,
            )

    def test_hu_reliability_repair_keeps_initial_cost_reference(self):
        env = build_formal_environment(seed=1)
        scheduler = MasterScheduler(
            deepcopy(env),
            0.0,
            float("inf"),
        )
        allocations, _ = _cost_first_schedule(scheduler)
        reference_cost = _direct_cost(scheduler, allocations)
        maximum = 1.0
        for task in scheduler.env.tasks:
            maximum *= _task_reliability_upper_bound(
                scheduler,
                task,
            )

        target = "experiments.literature_baselines._rrs_transition_key"
        with patch(target, wraps=_rrs_transition_key) as transition_key:
            _, _, stats = _repair_hu_reliability(
                scheduler,
                allocations,
                0.96 * maximum,
            )

        self.assertGreater(stats["moves"], 1)
        self.assertEqual(stats["reference_cost"], reference_cost)
        self.assertEqual(stats["eta"], HU_DECOMPOSITION_BONUS_ETA)
        self.assertGreater(transition_key.call_count, 0)
        self.assertTrue(all(
            call.args[6] == reference_cost
            for call in transition_key.call_args_list
        ))
        self.assertTrue(all(
            call.args[7] == HU_DECOMPOSITION_BONUS_ETA
            for call in transition_key.call_args_list
        ))

    def test_trs_returns_a_checked_result_or_explicit_failure(self):
        result = run_trs(self.env, 0.9, self.rt_req)

        self.assertIn(result["status"], {
            "OK",
            "CONSTRUCTION_FAIL",
            "RELIABILITY_FAIL",
            "PRS_FAIL",
            "REALTIME_FAIL",
        })
        if result["final"] is not None:
            self.assertGreaterEqual(
                result["final"]["reliability"],
                0.9 - 1e-15,
            )

    def test_rrs_reports_but_does_not_enforce_memory(self):
        env = deepcopy(self.env)
        for node in env.nodes:
            env.nodes[node]["mem"] = 0.0

        result = run_rrs(env, 0.9, float("inf"))

        self.assertEqual(result["status"], "OK")
        self.assertFalse(result["final"]["mem_ok"])
        self.assertFalse(result["final"]["resource_feasible"])

    def test_rrs_continues_after_initial_prs_failure(self):
        scheduler = MasterScheduler(
            deepcopy(self.env),
            0.0,
            float("inf"),
        )
        maximum = 1.0
        for task in scheduler.env.tasks:
            maximum *= _task_reliability_upper_bound(
                scheduler,
                task,
            )
        rt_req, _ = derive_cost_schedule_reference_rt(
            self.env,
            0.8,
        )

        result = run_rrs(
            self.env,
            0.96 * maximum,
            rt_req,
        )

        self.assertEqual(result["prs"]["status"], "PRS_FAIL")
        self.assertTrue(result["rrs"]["entered"])
        self.assertGreater(result["rrs"]["accepted_moves"], 0)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["final_prs"]["status"], "OK")
        for record in result["final_prs"]["quota_records"]:
            self.assertGreaterEqual(
                record["reliability"],
                record["quota"] - 1e-15,
            )

    def test_trs_reports_but_does_not_enforce_memory(self):
        env = deepcopy(self.env)
        for node in env.nodes:
            env.nodes[node]["mem"] = 0.0

        result = run_trs(env, 0.5, float("inf"))

        self.assertEqual(result["status"], "OK")
        self.assertFalse(result["final"]["mem_ok"])
        self.assertFalse(result["final"]["resource_feasible"])

    def test_trs_continues_after_initial_prs_failure(self):
        scheduler = MasterScheduler(
            deepcopy(self.env),
            0.0,
            float("inf"),
        )
        maximum = 1.0
        for task in scheduler.env.tasks:
            maximum *= _task_reliability_upper_bound(
                scheduler,
                task,
            )
        rt_req, _ = derive_cost_schedule_reference_rt(
            self.env,
            0.8,
        )

        result = run_trs(
            self.env,
            0.96 * maximum,
            rt_req,
        )

        self.assertEqual(result["prs"]["status"], "PRS_FAIL")
        self.assertTrue(result["trs"]["entered"])
        self.assertNotEqual(result["status"], "PRS_FAIL")


if __name__ == "__main__":
    unittest.main()
