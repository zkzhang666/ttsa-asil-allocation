import unittest
from copy import deepcopy
from itertools import product

from experiments.ga_baseline import (
    LEGAL_ASIL_BLOCKS,
    SLOTS_PER_TASK,
    _mutate,
    _random_chromosome,
    compute_relaxed_maximum_reliability,
    compute_mdc_chromosome,
    evaluate_chromosome,
    run_ga_optimization,
)
from experiments.scheduling_model import MasterScheduler, build_formal_environment


class GABaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = build_formal_environment(seed=42)
        cls.scheduler = MasterScheduler(cls.env, 0.9, float("inf"))

    def assert_legal_blocks(self, chromosome):
        for task_index in range(len(self.env.tasks)):
            start = SLOTS_PER_TASK * task_index
            block = tuple(
                chromosome["asil"][start:start + SLOTS_PER_TASK]
            )
            self.assertIn(block, LEGAL_ASIL_BLOCKS)

    def assert_distinct_task_ecus(self, chromosome):
        for task_index in range(len(self.env.tasks)):
            start = SLOTS_PER_TASK * task_index
            block = chromosome["asil"][start:start + SLOTS_PER_TASK]
            ecus = [
                chromosome["processor"][start + slot]
                for slot, asil in enumerate(block)
                if asil is not None
            ]
            self.assertEqual(len(ecus), len(set(ecus)))

    def test_mdc_and_random_individuals_use_legal_task_blocks(self):
        mdc_cost, mdc = compute_mdc_chromosome(self.scheduler)
        random_individual = _random_chromosome(
            self.scheduler,
            __import__("random").Random(7),
        )

        expected_cost = 0.0
        for task_index, task in enumerate(self.env.tasks):
            start = SLOTS_PER_TASK * task_index
            selected = tuple(
                asil
                for asil in mdc["asil"][start:start + SLOTS_PER_TASK]
                if asil is not None
            )
            option_costs = [
                self.scheduler._scheme_cost(
                    task,
                    tuple(
                        asil for asil in block if asil is not None
                    ),
                )
                for block in LEGAL_ASIL_BLOCKS
            ]
            self.assertAlmostEqual(
                self.scheduler._scheme_cost(task, selected),
                min(option_costs),
            )
            expected_cost += min(option_costs)
        self.assertAlmostEqual(mdc_cost, expected_cost)

        self.assert_legal_blocks(mdc)
        self.assert_legal_blocks(random_individual)
        self.assert_distinct_task_ecus(mdc)
        self.assert_distinct_task_ecus(random_individual)
        for segment in ("processor", "priority", "asil"):
            self.assertEqual(
                len(mdc[segment]),
                SLOTS_PER_TASK * len(self.env.tasks),
            )

    def test_mdc_seed_does_not_depend_on_ecu_memory_capacity(self):
        _, baseline = compute_mdc_chromosome(self.scheduler)
        altered = MasterScheduler(
            deepcopy(self.env),
            0.9,
            float("inf"),
        )
        for index, node in enumerate(altered.env.nodes):
            altered._n_mem[node] = 0.01 if index % 2 == 0 else 10000.0

        _, changed_capacity = compute_mdc_chromosome(altered)

        self.assertEqual(
            baseline["asil"],
            changed_capacity["asil"],
        )
        self.assertEqual(
            baseline["processor"],
            changed_capacity["processor"],
        )
        self.assertEqual(
            baseline["priority"],
            changed_capacity["priority"],
        )

    def test_mdc_completion_maximizes_reliability_on_distinct_ecus(self):
        _, chromosome = compute_mdc_chromosome(self.scheduler)
        nodes = list(self.env.nodes)

        for task_index, task in enumerate(self.env.tasks):
            start = SLOTS_PER_TASK * task_index
            block = chromosome["asil"][start:start + SLOTS_PER_TASK]
            active = [
                slot for slot, asil in enumerate(block) if asil is not None
            ]
            actual = tuple(
                nodes[chromosome["processor"][start + slot]]
                for slot in active
            )
            candidates = [
                [
                    node
                    for node in nodes
                    if self.scheduler._n_asil_val[node]
                    >= self.env.asil_val[block[slot]]
                ]
                for slot in active
            ]
            feasible = [
                choices
                for choices in product(*candidates)
                if len(set(choices)) == len(choices)
            ]
            actual_hazard = sum(
                self.scheduler._n_lambda[node]
                * self.env.base_wcet[task][f"L_{block[slot]}"][node]
                for slot, node in zip(active, actual)
            )
            best_hazard = min(
                sum(
                    self.scheduler._n_lambda[node]
                    * self.env.base_wcet[task][f"L_{block[slot]}"][node]
                    for slot, node in zip(active, choices)
                )
                for choices in feasible
            )
            self.assertEqual(len(actual), len(set(actual)))
            self.assertAlmostEqual(actual_hazard, best_hazard)

    def test_mutation_preserves_legal_decomposition_blocks(self):
        rng = __import__("random").Random(11)
        chromosome = _random_chromosome(self.scheduler, rng)

        for _ in range(100):
            _mutate(chromosome, self.scheduler, rng)
            self.assert_legal_blocks(chromosome)
            self.assert_distinct_task_ecus(chromosome)

    def test_duplicate_ecu_subtasks_are_rejected(self):
        _, chromosome = compute_mdc_chromosome(self.scheduler)
        chromosome["asil"][:SLOTS_PER_TASK] = ("A", "A", "A", "A")
        chromosome["processor"][:SLOTS_PER_TASK] = (0, 0, 0, 0)
        evaluation = evaluate_chromosome(
            self.scheduler,
            chromosome,
            0.0,
            float("inf"),
        )

        self.assertFalse(evaluation["feasible"])
        self.assertEqual(evaluation["violations"]["duplicate_ecu"], 3)

    def test_evaluation_count_matches_generational_budget(self):
        result = run_ga_optimization(
            self.env,
            r_req=0.9,
            gamma=1.0,
            pop_size=6,
            max_generations=2,
            seed=3,
        )

        self.assertEqual(result["budget"]["fitness_evaluations"], 16)
        self.assertEqual(result["budget"]["iterations_executed"], 2)
        self.assertEqual(result["settings"]["generations"], 2)
        self.assertEqual(
            result["termination"]["stop_reason"],
            "max_iterations",
        )
        self.assertEqual(
            result["settings"]["response_time_source"],
            "gamma_times_ttsa_initial_reference",
        )
        self.assertIsNotNone(result["settings"]["reference_response_time"])
        self.assertEqual(
            result["reference_schedule"]["reference_schedule"],
            "ttsa_initial_cost_memory_allocation",
        )

    def test_stability_early_stop_records_actual_iterations(self):
        result = run_ga_optimization(
            self.env,
            r_req=0.9,
            gamma=1.0,
            pop_size=6,
            max_generations=100,
            seed=3,
            crossover_rate=0.0,
            mutation_rate=0.0,
            stability_generations=2,
        )

        self.assertEqual(
            result["termination"]["stop_reason"],
            "fitness_stable",
        )
        self.assertEqual(result["budget"]["iterations_executed"], 2)
        self.assertEqual(result["budget"]["fitness_evaluations"], 16)

    def test_relaxed_maximum_is_a_probability(self):
        maximum, task_maxima = compute_relaxed_maximum_reliability(self.env)

        self.assertGreater(maximum, 0.0)
        self.assertLessEqual(maximum, 1.0)
        self.assertEqual(set(task_maxima), set(self.env.tasks))


if __name__ == "__main__":
    unittest.main()
