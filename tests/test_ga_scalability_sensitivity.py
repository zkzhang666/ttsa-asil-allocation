import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments.ga_scalability_sensitivity import (
    _configuration,
    _condition_payloads,
    _payload_stages,
    _resume_configuration_differences,
)


class GaScalabilityQueueTests(unittest.TestCase):
    def args(self):
        return SimpleNamespace(
            axis="both",
            task_counts=(50, 60),
            fixed_task_ecus=24,
            ecu_counts=(10, 20),
            fixed_ecu_tasks=100,
            seeds=2,
            seed_start=0,
            rho=0.96,
            gamma=1.0,
            population=200,
            max_iterations=10000,
            stability_generations=100,
            crossover_rate=0.85,
            mutation_rate=0.10,
            elite_count=1,
            tournament_size=3,
            workers=50,
            stage_barrier=True,
        )

    @patch(
        "experiments.ga_scalability_sensitivity."
        "real_benchmark_memory_ratio",
        side_effect=lambda seed: 2.0 + seed,
    )
    def test_payloads_are_scale_major_then_seed_ordered(self, _mock_ratio):
        payloads = _condition_payloads(self.args())
        self.assertEqual(
            [(row[0], row[1], row[4]) for row in payloads],
            [
                ("tasks", 50, 0),
                ("tasks", 50, 1),
                ("tasks", 60, 0),
                ("tasks", 60, 1),
                ("ecus", 10, 0),
                ("ecus", 10, 1),
                ("ecus", 20, 0),
                ("ecus", 20, 1),
            ],
        )

    @patch(
        "experiments.ga_scalability_sensitivity."
        "real_benchmark_memory_ratio",
        side_effect=lambda seed: 2.0 + seed,
    )
    def test_optional_barrier_groups_the_same_payloads(self, _mock_ratio):
        stages = _payload_stages(_condition_payloads(self.args()))
        self.assertEqual(
            [(key, len(rows)) for key, rows in stages],
            [
                (("tasks", 50), 2),
                (("tasks", 60), 2),
                (("ecus", 10), 2),
                (("ecus", 20), 2),
            ],
        )

    def test_resume_allows_switching_from_barrier_to_pipeline(self):
        barrier_args = self.args()
        pipeline_args = self.args()
        pipeline_args.stage_barrier = False
        previous = _configuration(barrier_args)
        previous["experiment_revision"] = (
            "ga_paired_tgg_real_benchmark_rho_mem_v2_scale_barrier"
        )
        self.assertEqual(
            _resume_configuration_differences(
                previous,
                _configuration(pipeline_args),
            ),
            {},
        )

    def test_resume_rejects_unknown_revision_transition(self):
        previous_args = self.args()
        current_args = self.args()
        previous = _configuration(previous_args)
        previous["experiment_revision"] = "unknown_revision"
        self.assertEqual(
            _resume_configuration_differences(
                previous,
                _configuration(current_args),
            ),
            {
                "experiment_revision": (
                    "unknown_revision",
                    "ga_paired_tgg_real_benchmark_rho_mem_v3_pipeline",
                )
            },
        )

    def test_resume_rejects_result_affecting_changes(self):
        previous_args = self.args()
        current_args = self.args()
        current_args.population = 30
        self.assertEqual(
            _resume_configuration_differences(
                _configuration(previous_args),
                _configuration(current_args),
            ),
            {"population": (200, 30)},
        )


if __name__ == "__main__":
    unittest.main()
