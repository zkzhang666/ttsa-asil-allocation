import unittest

from experiments.scalability_sensitivity import (
    build_paired_environment,
    initial_memory_ratio,
    real_benchmark_memory_ratio,
    scale_to_memory_ratio,
)


class ScalabilitySensitivityTest(unittest.TestCase):
    def test_capacity_scaling_establishes_exact_ratio(self):
        env = build_paired_environment(50, 24, 0)
        scaled, scale = scale_to_memory_ratio(env, 2.1)
        self.assertGreater(scale, 0.0)
        self.assertAlmostEqual(initial_memory_ratio(scaled), 2.1, places=12)
        self.assertEqual(env.task_mem, scaled.task_mem)

    def test_ecu_axis_reuses_tasks_and_shared_ecu_parameters(self):
        smaller = build_paired_environment(100, 10, 0)
        larger = build_paired_environment(100, 50, 0)
        self.assertEqual(smaller.task_mem, larger.task_mem)
        self.assertEqual(smaller.dev_cost, larger.dev_cost)
        for node, properties in smaller.nodes.items():
            self.assertEqual(properties, larger.nodes[node])
        for task in smaller.tasks:
            for level in smaller.base_wcet[task]:
                for node in smaller.nodes:
                    self.assertEqual(
                        smaller.base_wcet[task][level][node],
                        larger.base_wcet[task][level][node],
                    )

    def test_task_axis_reuses_ecus_and_task_prefix_parameters(self):
        smaller = build_paired_environment(50, 24, 0)
        larger = build_paired_environment(200, 24, 0)
        self.assertEqual(smaller.nodes, larger.nodes)
        for task in smaller.tasks:
            self.assertEqual(smaller.task_mem[task], larger.task_mem[task])
            self.assertEqual(smaller.dev_cost[task], larger.dev_cost[task])
            self.assertEqual(smaller.base_wcet[task], larger.base_wcet[task])

    def test_real_benchmark_ratio_is_fixed_across_scale_points(self):
        target = real_benchmark_memory_ratio(0)
        task_scaled, _ = scale_to_memory_ratio(
            build_paired_environment(200, 24, 0), target
        )
        ecu_scaled, _ = scale_to_memory_ratio(
            build_paired_environment(100, 10, 0), target
        )
        self.assertAlmostEqual(initial_memory_ratio(task_scaled), target)
        self.assertAlmostEqual(initial_memory_ratio(ecu_scaled), target)


if __name__ == "__main__":
    unittest.main()
