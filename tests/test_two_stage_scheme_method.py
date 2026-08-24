import itertools
import math
import random
import unittest
from unittest.mock import patch

from experiments.two_stage_scheme_method import (
    EPS,
    _best_time_bundle,
    _candidate,
    _cost,
    _fra_reliability_quota,
    _memory_used,
    _minimum_injective_assignment_cost,
    _prefix_task_state,
    _repair_cost_by_pairs,
    run_method,
)


class _Environment:
    tasks = ("T1", "T2")


class _Scheduler:
    def __init__(self, env, *_args, **_kwargs):
        self.env = env


class _CacheEnvironment:
    base_wcet = {"T1": {"L_D": {"E1": 10.0}}}


class _CacheScheduler:
    def __init__(self):
        self.env = _CacheEnvironment()
        self.reliability_calls = 0
        self.cost_calls = 0

    def _task_reliability(self, *_args):
        self.reliability_calls += 1
        return 0.99

    def _release_finish(self, values):
        return max(values)

    def _allocation_cost(self, *_args):
        self.cost_calls += 1
        return 7.0


_TIME_NODES = ("E1", "E2", "E3", "E4", "E5", "E6")


class _TimeEnvironment:
    tasks = ("P", "T")
    nodes = _TIME_NODES
    asil_val = {"A": 1}
    task_mem = {
        "P": {"A": 1.0},
        "T": {"A": 1.0},
    }
    dag_preds = {"P": (), "T": ("P",)}
    dag_succs = {"P": {"T": 7.0}, "T": {}}
    base_wcet = {
        "P": {"L_A": {node: 4.0 for node in _TIME_NODES}},
        "T": {
            "L_A": {
                "E1": 18.0,
                "E2": 9.0,
                "E3": 15.0,
                "E4": 6.0,
                "E5": 11.0,
                "E6": 8.0,
            }
        },
    }
    dev_cost = {
        "P": {"A": 1.0},
        "T": {"A": 1.0},
    }
    deploy_factor = {
        task: {node: 1.0 for node in _TIME_NODES}
        for task in tasks
    }
    comm_factor = {
        (source, target): 0.01 * (left + right)
        for left, source in enumerate(_TIME_NODES)
        for right, target in enumerate(_TIME_NODES)
    }


class _TimeScheduler:
    def __init__(self):
        self.env = _TimeEnvironment()
        self.rank_u = {"P": 2.0, "T": 1.0}
        self._task_index = {"P": 0, "T": 1}
        self._n_asil_val = {node: 4 for node in self.env.nodes}
        self._n_mem = {node: 100.0 for node in self.env.nodes}
        self._n_order = {
            node: index for index, node in enumerate(self.env.nodes)
        }
        self._n_lambda = {
            node: 0.012 + 0.004 * index
            for index, node in enumerate(self.env.nodes)
        }

    @staticmethod
    def _release_finish(values):
        return max(values)

    def _hier_comm(self, base, sources, targets, _algorithm=None):
        factors = [
            self.env.comm_factor[(source, target)]
            for source in sources
            for target in targets
            if source != target
        ]
        return 0.0 if not factors else base * (1.0 + max(factors))

    def _task_reliability(self, task, rule, nodes):
        if len(nodes) != len(set(nodes)):
            return 0.0
        failure = 1.0
        for asil, node in zip(rule, nodes):
            wcet = self.env.base_wcet[task][f"L_{asil}"][node]
            failure *= 1.0 - math.exp(-self._n_lambda[node] * wcet)
        return 1.0 - failure

    def _allocation_cost(self, task, rule, nodes, xie_cost=False):
        del xie_cost
        return sum(
            self.env.dev_cost[task][asil]
            * self.env.deploy_factor[task][node]
            for asil, node in zip(rule, nodes)
        )


class TwoStageSchemeMethodTest(unittest.TestCase):
    def test_complete_scheme_static_values_are_cached(self):
        scheduler = _CacheScheduler()
        first = _candidate(scheduler, "T1", ("D",), ("E1",))
        second = _candidate(scheduler, "T1", ("D",), ("E1",))

        self.assertEqual(first, second)
        self.assertEqual(scheduler.reliability_calls, 1)
        self.assertEqual(_cost(scheduler, {"T1": first}), 7.0)
        self.assertEqual(_cost(scheduler, {"T1": second}), 7.0)
        self.assertEqual(scheduler.cost_calls, 1)

    def test_rectangular_assignment_matches_brute_force(self):
        rng = random.Random(42)
        for row_count in range(1, 5):
            for column_count in range(row_count, 8):
                for _ in range(20):
                    matrix = [
                        [rng.uniform(-20.0, 5.0) for _ in range(column_count)]
                        for _ in range(row_count)
                    ]
                    expected = min(
                        sum(
                            matrix[row][column]
                            for row, column in enumerate(columns)
                        )
                        for columns in itertools.permutations(
                            range(column_count), row_count
                        )
                    )
                    actual = _minimum_injective_assignment_cost(matrix)
                    self.assertTrue(math.isclose(actual, expected, abs_tol=1e-10))

    def test_rectangular_assignment_rejects_infeasible_matrix(self):
        matrix = [[0.0, float("inf")], [1.0, float("inf")]]
        self.assertIsNone(_minimum_injective_assignment_cost(matrix))

    def test_rectangular_assignment_handles_forbidden_edges(self):
        rng = random.Random(7)
        for _ in range(100):
            matrix = [
                [
                    (
                        float("inf")
                        if rng.random() < 0.35
                        else rng.uniform(-10.0, 2.0)
                    )
                    for _ in range(6)
                ]
                for _ in range(4)
            ]
            feasible_costs = [
                sum(matrix[row][column] for row, column in enumerate(columns))
                for columns in itertools.permutations(range(6), 4)
                if all(
                    math.isfinite(matrix[row][column])
                    for row, column in enumerate(columns)
                )
            ]
            actual = _minimum_injective_assignment_cost(matrix)
            if feasible_costs:
                self.assertTrue(
                    math.isclose(actual, min(feasible_costs), abs_tol=1e-10)
                )
            else:
                self.assertIsNone(actual)

    def test_fra_quota_preserves_equal_share_product(self):
        r_req = 0.9
        quota_1 = _fra_reliability_quota(r_req, 2, 1.0, 1)
        quota_2 = _fra_reliability_quota(r_req, 2, quota_1, 0)

        self.assertAlmostEqual(quota_1, r_req ** 0.5)
        self.assertAlmostEqual(quota_1 * quota_2, r_req)

    def test_eft_branch_and_bound_matches_complete_enumeration(self):
        scheduler = _TimeScheduler()
        rule = ("A", "A", "A", "A")
        allocations = {
            "P": _candidate(scheduler, "P", ("A",), ("E1",)),
            "T": _candidate(
                scheduler,
                "T",
                rule,
                ("E2", "E3", "E4", "E5"),
            ),
        }

        def exhaustive(quota):
            task_aft, node_time = _prefix_task_state(
                scheduler, allocations, "T"
            )
            used = _memory_used(scheduler, allocations, released=("T",))
            best = None
            for placement in itertools.product(scheduler.env.nodes, repeat=4):
                if len(set(placement)) != len(placement):
                    continue
                if any(
                    scheduler._n_order[placement[left]]
                    >= scheduler._n_order[placement[right]]
                    for left in range(4)
                    for right in range(left + 1, 4)
                ):
                    continue
                if any(
                    used[node] + scheduler.env.task_mem["T"]["A"]
                    > scheduler._n_mem[node] + EPS
                    for node in placement
                ):
                    continue
                ready = max(
                    task_aft[pred]
                    + scheduler._hier_comm(
                        scheduler.env.dag_succs[pred]["T"],
                        allocations[pred]["p"],
                        placement,
                    )
                    for pred in scheduler.env.dag_preds["T"]
                )
                finish = max(
                    max(ready, node_time[node])
                    + scheduler.env.base_wcet["T"]["L_A"][node]
                    for node in placement
                )
                candidate = _candidate(scheduler, "T", rule, placement)
                if candidate["r_val"] < quota - 1e-15:
                    continue
                key = (finish, -candidate["r_val"], placement)
                if best is None or key < best[0]:
                    candidate = dict(candidate)
                    candidate["duration"] = finish - ready
                    best = (key, candidate)
            return None if best is None else best[1]

        for quota in (0.0, 0.99, 0.9999):
            expected = exhaustive(quota)
            actual = _best_time_bundle(
                scheduler, "T", rule, allocations, quota
            )
            self.assertEqual(actual, expected)

    def test_pair_cost_repair_executes_candidate_path(self):
        current = {
            "T1": {"rule": ("D",), "p": ("E1",), "r_val": 0.98},
            "T2": {"rule": ("D",), "p": ("E2",), "r_val": 0.98},
        }
        candidate_a = {
            "rule": ("D",),
            "p": ("E1",),
            "r_val": 0.99,
        }
        trial = dict(current)
        trial["T1"] = candidate_a

        def evaluate(_scheduler, allocations):
            reliability_log = sum(
                math.log(item["r_val"]) for item in allocations.values()
            )
            return {
                "reliability_log": reliability_log,
                "reliability": math.exp(reliability_log),
                "wcrt": 1.0,
            }

        def cost(_scheduler, allocations):
            return 9.0 if allocations["T1"]["r_val"] == 0.99 else 10.0

        with (
            patch(
                "experiments.two_stage_scheme_method._evaluate",
                side_effect=evaluate,
            ),
            patch(
                "experiments.two_stage_scheme_method._task_pair_scope",
                side_effect=({("T1", "T2")}, set()),
            ),
            patch(
                "experiments.two_stage_scheme_method._pair_candidates",
                return_value=[(candidate_a, current["T2"], -1.0)],
            ),
            patch(
                "experiments.two_stage_scheme_method._memory_used",
                return_value={},
            ),
            patch(
                "experiments.two_stage_scheme_method._cost",
                side_effect=cost,
            ),
        ):
            allocations, _, stats = _repair_cost_by_pairs(
                object(), current, 0.9
            )

        self.assertEqual(allocations, trial)
        self.assertEqual(stats["accepted_moves"], 1)

    def test_failed_primary_construction_uses_one_fallback(self):
        primary = {
            "status": "SEARCH_FAIL",
            "failure_stage": "construction",
            "runtime_s": 0.1,
            "RT_req": 100.0,
        }
        fallback = {
            "status": "OK",
            "failure_stage": None,
            "runtime_s": 0.2,
            "RT_req": 100.0,
            "final": {"feasible": True},
        }
        with (
            patch(
                "experiments.two_stage_scheme_method.MasterScheduler",
                _Scheduler,
            ),
            patch(
                "experiments.two_stage_scheme_method._task_reliability_upper_bound",
                return_value=0.99,
            ),
            patch(
                "experiments.two_stage_scheme_method._run_once",
                side_effect=(primary, fallback),
            ) as run_once,
        ):
            result = run_method(_Environment(), 0.9, rt_req=100.0)

        self.assertEqual(result["status"], "OK")
        self.assertTrue(result["fallback_used"])
        self.assertEqual(run_once.call_count, 2)
        self.assertEqual(run_once.call_args_list[0].args[-1], "rank_u")
        self.assertEqual(run_once.call_args_list[1].args[-1], "pressure_safe")
        self.assertEqual(len(result["attempts"]), 2)

    def test_fallback_can_be_disabled_for_ablation(self):
        primary = {
            "status": "SEARCH_FAIL",
            "failure_stage": "construction",
            "runtime_s": 0.1,
            "RT_req": 100.0,
        }
        with (
            patch(
                "experiments.two_stage_scheme_method.MasterScheduler",
                _Scheduler,
            ),
            patch(
                "experiments.two_stage_scheme_method._task_reliability_upper_bound",
                return_value=0.99,
            ),
            patch(
                "experiments.two_stage_scheme_method._run_once",
                return_value=primary,
            ) as run_once,
        ):
            result = run_method(
                _Environment(),
                0.9,
                rt_req=100.0,
                enable_fallback=False,
            )

        self.assertEqual(result["status"], "SEARCH_FAIL")
        self.assertFalse(result["fallback_used"])
        self.assertEqual(run_once.call_count, 1)
        self.assertEqual(len(result["attempts"]), 1)


if __name__ == "__main__":
    unittest.main()
