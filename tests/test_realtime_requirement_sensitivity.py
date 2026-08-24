import unittest
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.reliability_requirement_sensitivity import (
    _normalized_result,
    _write_csv,
)
from experiments.realtime_requirement_sensitivity import (
    METHODS,
    _gamma_values,
    _summarize,
)


class RealtimeRequirementSensitivityTest(unittest.TestCase):
    def test_csv_writer_unions_diagnostic_fields(self):
        rows = [
            {"method": "TTSA", "cost": 1.0},
            {
                "method": "RRS",
                "cost": 2.0,
                "hu_reference_cost": 3.0,
            },
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            _write_csv(path, rows)
            with path.open(newline="", encoding="utf-8") as stream:
                written = list(csv.DictReader(stream))

        self.assertIn("hu_reference_cost", written[0])
        self.assertEqual(written[0]["hu_reference_cost"], "")
        self.assertEqual(written[1]["hu_reference_cost"], "3.0")

    def test_gamma_grid_includes_both_endpoints(self):
        self.assertEqual(
            _gamma_values(0.6, 1.4, 0.1),
            (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4),
        )

    def test_summary_separates_original_and_full_success(self):
        seed_results = []
        for seed in (0, 1):
            runs = []
            for method in METHODS:
                original = method != "RRS" or seed == 0
                full = method == "TTSA"
                runs.append({
                    "seed": seed,
                    "rho": 0.96,
                    "gamma": 0.8,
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

        _, summary = _summarize(seed_results, (0.8,))
        by_method = {row["method"]: row for row in summary}

        self.assertEqual(
            by_method["RRS"]["original_scope_success_pct"],
            50.0,
        )
        self.assertEqual(
            by_method["RRS"]["full_constraint_success_pct"],
            0.0,
        )
        self.assertEqual(
            by_method["TTSA"]["full_constraint_success_pct"],
            100.0,
        )
        self.assertEqual(by_method["TTSA"]["original_cost_n"], 2)
        self.assertEqual(by_method["TTSA"]["original_cost_mean_keuro"], 100.5)
        self.assertEqual(by_method["RRS"]["original_cost_n"], 1)
        self.assertEqual(by_method["RRS"]["original_cost_mean_keuro"], 100.0)

    def test_drg_normalization_uses_actual_independence_check(self):
        result = {
            "method": "DRG",
            "status": "OK",
            "runtime_s": 0.1,
            "final": {
                "cost": 100.0,
                "wcrt": 1000.0,
                "rel_val": 0.99,
                "mem_ok": True,
                "asil_ok": True,
                "replica_independence_ok": False,
            },
        }

        normalized = _normalized_result(
            "DRG",
            result,
            0.1,
            0.9,
            2000.0,
            None,
        )

        self.assertFalse(normalized["replica_independence_ok"])
        self.assertTrue(normalized["original_scope_success"])
        self.assertFalse(normalized["full_constraint_success"])


if __name__ == "__main__":
    unittest.main()
