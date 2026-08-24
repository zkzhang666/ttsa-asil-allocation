import unittest
from types import SimpleNamespace

from experiments.storage_capacity_sensitivity import (
    METHODS,
    _eta_values,
    _initial_memory_ratio,
    _scale_ecu_capacity,
    _summarize,
)


class StoragePressureSensitivityTest(unittest.TestCase):
    def test_eta_grid_includes_both_endpoints(self):
        self.assertEqual(
            _eta_values(0.4, 1.6, 0.2),
            (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6),
        )

    def test_capacity_scaling_changes_only_memory_ratio(self):
        env = SimpleNamespace(
            tasks=["T1", "T2"],
            req_asil={"T1": "D", "T2": "D"},
            task_mem={"T1": {"D": 3.0}, "T2": {"D": 5.0}},
            nodes={"E1": {"mem": 10.0}, "E2": {"mem": 6.0}},
        )
        baseline = _initial_memory_ratio(env)
        scaled = _scale_ecu_capacity(env, 2.5)
        self.assertAlmostEqual(
            _initial_memory_ratio(scaled),
            2.5 * baseline,
        )
        self.assertEqual(env.nodes["E1"]["mem"], 10.0)
        self.assertEqual(scaled.task_mem, env.task_mem)

    def test_cost_uses_each_methods_own_successful_runs(self):
        seed_results = []
        for seed in (0, 1):
            runs = []
            for method in METHODS:
                original = method != "RRS" or seed == 0
                full = method == "TTSA"
                runs.append({
                    "seed": seed,
                    "rho": 0.96,
                    "eta": 1.5,
                    "rho_mem_eta1": 0.2,
                    "rho_mem_actual": 0.3,
                    "method": method,
                    "status": "OK",
                    "cost": 100.0 + seed,
                    "response_time": 1000.0,
                    "wall_runtime_s": 0.1,
                    "original_scope_success": original,
                    "full_constraint_success": full,
                    "mem_ok": full,
                    "asil_ok": True,
                })
            seed_results.append({"seed": seed, "status": "OK", "runs": runs})

        _, summary = _summarize(seed_results, (1.5,))
        by_method = {row["method"]: row for row in summary}
        self.assertEqual(by_method["TTSA"]["original_cost_n"], 2)
        self.assertEqual(
            by_method["TTSA"]["original_cost_mean_keuro"],
            100.5,
        )
        self.assertEqual(by_method["RRS"]["original_cost_n"], 1)
        self.assertEqual(
            by_method["RRS"]["original_cost_mean_keuro"],
            100.0,
        )


if __name__ == "__main__":
    unittest.main()
