import unittest

try:
    import gurobipy  # noqa: F401
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("gurobipy is not installed") from exc

from experiments.milp_sensitivity import _prepare_instance


class MilpSensitivityInstanceTests(unittest.TestCase):
    def job(self, experiment, condition_name, condition_value):
        return {
            "experiment": experiment,
            "condition_name": condition_name,
            "condition_value": condition_value,
            "seed": 7,
            "ecu_count": 16,
            "rho": 0.96,
            "gamma": 0.8,
        }

    def test_reliability_changes_only_reliability_requirement(self):
        low = _prepare_instance(self.job("reliability", "rho", 0.90))
        high = _prepare_instance(self.job("reliability", "rho", 0.99))
        self.assertAlmostEqual(low[2], high[2])
        self.assertAlmostEqual(low[1] / 0.90, high[1] / 0.99)
        self.assertEqual(low[0].nodes, high[0].nodes)

    def test_realtime_changes_only_response_time_requirement(self):
        tight = _prepare_instance(self.job("realtime", "gamma", 0.6))
        loose = _prepare_instance(self.job("realtime", "gamma", 1.4))
        self.assertAlmostEqual(tight[1], loose[1])
        self.assertAlmostEqual(tight[2] / 0.6, loose[2] / 1.4)
        self.assertEqual(tight[0].nodes, loose[0].nodes)

    def test_storage_scales_capacity_and_keeps_requirements(self):
        low = _prepare_instance(self.job("storage", "eta", 0.5))
        base = _prepare_instance(self.job("storage", "eta", 1.0))
        self.assertAlmostEqual(low[1], base[1])
        self.assertAlmostEqual(low[2], base[2])
        for node in low[0].nodes:
            self.assertAlmostEqual(
                low[0].nodes[node]["mem"],
                0.5 * base[0].nodes[node]["mem"],
            )

    def test_asil_keeps_all_d_requirements(self):
        asil_a = _prepare_instance(
            self.job("asil", "ecu_asil_capability", "A")
        )
        asil_d = _prepare_instance(
            self.job("asil", "ecu_asil_capability", "D")
        )
        self.assertAlmostEqual(asil_a[1], asil_d[1])
        self.assertAlmostEqual(asil_a[2], asil_d[2])
        self.assertEqual(
            {properties["asil"] for properties in asil_a[0].nodes.values()},
            {"A"},
        )
        self.assertEqual(
            {properties["asil"] for properties in asil_d[0].nodes.values()},
            {"D"},
        )


if __name__ == "__main__":
    unittest.main()
