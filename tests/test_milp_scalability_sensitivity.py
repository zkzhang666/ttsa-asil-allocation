import unittest
from types import SimpleNamespace

try:
    import gurobipy  # noqa: F401
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("gurobipy is not installed") from exc

from experiments.milp_scalability_sensitivity import (
    _configuration,
    _condition_jobs,
    _format_elapsed,
    _job_stages,
    _pipeline_jobs,
    _prepare_instance,
    _merge_resume_configuration,
    _resume_completed_rows,
    _resume_configuration_differences,
    _resume_rerun_keys,
    _summarize,
)


class MilpScalabilitySensitivityTests(unittest.TestCase):
    def args(self):
        return SimpleNamespace(
            axis="both",
            task_counts=(50, 60),
            fixed_task_ecus=24,
            ecu_counts=(10, 20),
            fixed_ecu_tasks=100,
            seeds=1,
            seed_start=0,
            rho=0.96,
            gamma=1.0,
            time_limit=10.0,
            total_time_limit=20.0,
            max_complete_schemes=1000,
            solver_threads=1,
            solver_output=False,
            workers=1,
            pipeline=False,
            solver_progress_seconds=300.0,
            progress_mode="compact",
        )

    def test_axes_use_24_ecus_and_100_tasks(self):
        jobs = _condition_jobs(self.args())
        task_jobs = [job for job in jobs if job["axis"] == "tasks"]
        ecu_jobs = [job for job in jobs if job["axis"] == "ecus"]
        self.assertEqual({job["ecu_count"] for job in task_jobs}, {24})
        self.assertEqual({job["task_count"] for job in ecu_jobs}, {100})

    def test_elapsed_time_format(self):
        self.assertEqual(_format_elapsed(65), "00:01:05")
        self.assertEqual(_format_elapsed(90061), "1d 01:01:01")

    def test_stages_are_ordered_and_do_not_mix_sizes(self):
        stages = _job_stages(_condition_jobs(self.args()))
        self.assertEqual(
            [key for key, _ in stages],
            [("tasks", 50), ("tasks", 60), ("ecus", 10), ("ecus", 20)],
        )

    def test_pipeline_is_scale_major_without_a_barrier(self):
        jobs = _condition_jobs(self.args())
        self.assertEqual(
            [
                (job["axis"], job["scale_value"], job["seed"])
                for job in _pipeline_jobs(jobs)
            ],
            [
                ("tasks", 50, 0),
                ("tasks", 60, 0),
                ("ecus", 10, 0),
                ("ecus", 20, 0),
            ],
        )

    def test_prepared_instance_uses_seed_paired_memory_ratio(self):
        job = _condition_jobs(self.args())[0]
        env, r_req, rt_req, metadata = _prepare_instance(job)
        self.assertEqual(len(env.tasks), 50)
        self.assertEqual(len(env.nodes), 24)
        self.assertGreater(r_req, 0.0)
        self.assertGreater(rt_req, 0.0)
        self.assertAlmostEqual(
            metadata["rho_mem_target"],
            metadata["rho_mem_actual"],
            places=10,
        )

    def test_summary_distinguishes_resource_limits_from_infeasibility(self):
        rows = [
            {
                "axis": "tasks",
                "scale_value": 50,
                "tasks": 50,
                "ecus": 24,
                "status": "MODEL_SIZE_LIMIT",
                "feasible_incumbent": False,
                "certified_optimal": False,
                "total_job_runtime_s": 3.0,
            },
            {
                "axis": "tasks",
                "scale_value": 50,
                "tasks": 50,
                "ecus": 24,
                "status": "TIME_LIMIT",
                "feasible_incumbent": True,
                "certified_optimal": False,
                "cost_keuro": 100.0,
                "rho_mem_actual": 2.0,
                "total_job_runtime_s": 5.0,
            },
        ]
        summary = _summarize(rows)[0]
        self.assertEqual(summary["model_size_limits"], 1)
        self.assertEqual(summary["solver_time_limits"], 1)
        self.assertEqual(summary["full_constraint_success_pct"], 50.0)

    def test_summary_requires_strict_validation_when_available(self):
        rows = [
            {
                "axis": "ecus",
                "scale_value": 30,
                "tasks": 100,
                "ecus": 30,
                "status": "OPTIMAL",
                "feasible_incumbent": True,
                "strict_validation_valid": False,
                "certified_optimal": True,
                "cost_keuro": 100.0,
                "total_job_runtime_s": 3.0,
            },
            {
                "axis": "ecus",
                "scale_value": 30,
                "tasks": 100,
                "ecus": 30,
                "status": "TIME_LIMIT",
                "feasible_incumbent": True,
                "strict_validation_valid": True,
                "certified_optimal": False,
                "cost_keuro": 120.0,
                "validated_cost_keuro": 119.0,
                "total_job_runtime_s": 5.0,
            },
        ]
        summary = _summarize(rows)[0]
        self.assertEqual(summary["full_constraint_successes"], 1)
        self.assertEqual(summary["optimal_runs"], 0)
        self.assertEqual(summary["full_cost_mean_keuro"], 119.0)

    def test_resume_allows_resource_limit_changes(self):
        previous_args = self.args()
        current_args = self.args()
        current_args.time_limit = 7200.0
        current_args.total_time_limit = 7500.0
        current_args.max_complete_schemes = 5_000_000
        self.assertEqual(
            _resume_configuration_differences(
                _configuration(previous_args),
                _configuration(current_args),
            ),
            {},
        )

    def test_resume_allows_worker_count_change(self):
        previous_args = self.args()
        previous_args.workers = 25
        current_args = self.args()
        current_args.workers = 10
        self.assertEqual(
            _resume_configuration_differences(
                _configuration(previous_args),
                _configuration(current_args),
            ),
            {},
        )

    def test_resume_allows_pipeline_and_narrower_scale_scope(self):
        previous_args = self.args()
        previous_args.ecu_counts = (10, 20, 30, 40, 50)
        current_args = self.args()
        current_args.axis = "ecus"
        current_args.task_counts = ()
        current_args.ecu_counts = (10, 20, 30)
        current_args.pipeline = True
        previous_args.axis = "ecus"
        previous_args.task_counts = ()
        self.assertEqual(
            _resume_configuration_differences(
                _configuration(previous_args),
                _configuration(current_args),
            ),
            {},
        )

    def test_resume_allows_expanding_scale_scope(self):
        previous_args = self.args()
        previous_args.axis = "ecus"
        previous_args.task_counts = ()
        previous_args.ecu_counts = (10, 20, 30)
        current_args = self.args()
        current_args.axis = "ecus"
        current_args.task_counts = ()
        current_args.ecu_counts = (10, 20, 30, 40)
        self.assertEqual(
            _resume_configuration_differences(
                _configuration(previous_args),
                _configuration(current_args),
            ),
            {},
        )

    def test_resume_allows_disjoint_scale_scope(self):
        previous_args = self.args()
        previous_args.axis = "ecus"
        previous_args.task_counts = ()
        previous_args.ecu_counts = (30,)
        current_args = self.args()
        current_args.axis = "ecus"
        current_args.task_counts = ()
        current_args.ecu_counts = (10, 20)
        self.assertEqual(
            _resume_configuration_differences(
                _configuration(previous_args),
                _configuration(current_args),
            ),
            {},
        )

    def test_resume_allows_seed_subrange(self):
        previous_args = self.args()
        previous_args.axis = "ecus"
        previous_args.task_counts = ()
        previous_args.seeds = 50
        current_args = self.args()
        current_args.axis = "ecus"
        current_args.task_counts = ()
        current_args.seed_start = 20
        current_args.seeds = 30
        self.assertEqual(
            _resume_configuration_differences(
                _configuration(previous_args),
                _configuration(current_args),
            ),
            {},
        )

    def test_resume_merges_disjoint_scale_scope(self):
        previous_args = self.args()
        previous_args.axis = "ecus"
        previous_args.task_counts = ()
        previous_args.ecu_counts = (30,)
        current_args = self.args()
        current_args.axis = "ecus"
        current_args.task_counts = ()
        current_args.ecu_counts = (10, 20)
        merged = _merge_resume_configuration(
            _configuration(previous_args),
            _configuration(current_args),
            [{"axis": "ecus", "scale_value": 30}],
        )
        self.assertEqual(merged["ecu_counts"], [10, 20, 30])

    def test_resume_drops_unfinished_historical_scales_from_expected_count(self):
        previous_args = self.args()
        previous_args.axis = "ecus"
        previous_args.task_counts = ()
        previous_args.ecu_counts = (10, 20, 30, 40, 50)
        current_args = self.args()
        current_args.axis = "ecus"
        current_args.task_counts = ()
        current_args.ecu_counts = (10, 20)
        merged = _merge_resume_configuration(
            _configuration(previous_args),
            _configuration(current_args),
            [{"axis": "ecus", "scale_value": 10}],
        )
        self.assertEqual(merged["ecu_counts"], [10, 20])

    def test_resume_merges_saved_and_requested_seed_ranges(self):
        previous_args = self.args()
        previous_args.axis = "ecus"
        previous_args.task_counts = ()
        previous_args.seeds = 50
        current_args = self.args()
        current_args.axis = "ecus"
        current_args.task_counts = ()
        current_args.seed_start = 20
        current_args.seeds = 30
        merged = _merge_resume_configuration(
            _configuration(previous_args),
            _configuration(current_args),
            [
                {"axis": "ecus", "scale_value": 30, "seed": seed}
                for seed in range(20)
            ],
        )
        self.assertEqual(merged["seeds"], list(range(50)))

    def test_resume_keeps_out_of_scope_rows(self):
        rows = [
            {"key": "ecus:30:seed:0", "status": "MODEL_SIZE_LIMIT"},
            {"key": "ecus:10:seed:0", "status": "TIME_LIMIT"},
        ]
        completed = _resume_completed_rows(rows)
        rerun_keys = _resume_rerun_keys(
            rows,
            {"ecus:10:seed:0", "ecus:20:seed:0"},
            {"MODEL_SIZE_LIMIT", "TIME_LIMIT"},
        )
        self.assertEqual(
            set(completed),
            {"ecus:10:seed:0", "ecus:30:seed:0"},
        )
        self.assertEqual(rerun_keys, {"ecus:10:seed:0"})

    def test_resume_can_rerun_invalid_solver_incumbent(self):
        rows = [{
            "key": "ecus:10:seed:2",
            "status": "OPTIMAL",
            "has_solution": True,
            "feasible_incumbent": False,
            "cost_keuro": None,
        }]
        rerun_keys = _resume_rerun_keys(
            rows,
            {"ecus:10:seed:2"},
            {"INVALID"},
        )
        self.assertEqual(rerun_keys, {"ecus:10:seed:2"})

    def test_timeout_rerun_rejects_instance_changes(self):
        previous_args = self.args()
        current_args = self.args()
        current_args.rho = 0.97
        self.assertEqual(
            _resume_configuration_differences(
                _configuration(previous_args),
                _configuration(current_args),
            ),
            {"rho": (0.96, 0.97)},
        )


if __name__ == "__main__":
    unittest.main()
