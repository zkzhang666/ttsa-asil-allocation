import unittest
from types import SimpleNamespace

from experiments.asil_capability_sensitivity import (
    ASIL_CAPABILITIES,
    METHODS,
    _set_all_ecu_capabilities,
    _summarize,
    _uniform_csv_rows,
)


class AsilCapabilitySensitivityTest(unittest.TestCase):
    def test_capability_configuration_does_not_mutate_source(self):
        env = SimpleNamespace(
            nodes={"E1": {"asil": "D"}, "E2": {"asil": "D"}},
        )
        configured = _set_all_ecu_capabilities(env, "B")
        self.assertEqual(
            {item["asil"] for item in configured.nodes.values()},
            {"B"},
        )
        self.assertEqual(
            {item["asil"] for item in env.nodes.values()},
            {"D"},
        )

    def test_summary_separates_asil_and_memory_compliance(self):
        seed_results = []
        for seed in (0, 1):
            runs = []
            for capability in ASIL_CAPABILITIES:
                for method in METHODS:
                    asil_ok = method == "TTSA" or seed == 0
                    mem_ok = method != "RRS"
                    original = True
                    full = original and asil_ok and mem_ok
                    runs.append({
                        "seed": seed,
                        "rho": 0.96,
                        "ecu_asil_capability": capability,
                        "method": method,
                        "status": "OK",
                        "cost": 100.0 + seed,
                        "wall_runtime_s": 0.1,
                        "original_scope_success": original,
                        "full_constraint_success": full,
                        "mem_ok": mem_ok,
                        "asil_ok": asil_ok,
                        "replica_independence_ok": True,
                    })
            seed_results.append({"seed": seed, "status": "OK", "runs": runs})

        _, summary = _summarize(seed_results)
        by_key = {
            (row["ecu_asil_capability"], row["method"]): row
            for row in summary
        }
        self.assertEqual(
            by_key[("B", "DRG")]["asil_compliant_success_pct"],
            50.0,
        )
        self.assertEqual(
            by_key[("B", "DRG")]["full_constraint_success_pct"],
            50.0,
        )
        self.assertEqual(
            by_key[("B", "RRS")]["full_constraint_success_pct"],
            0.0,
        )
        self.assertEqual(
            by_key[("B", "TTSA")]["original_cost_mean_keuro"],
            100.5,
        )

    def test_raw_rows_share_one_csv_schema(self):
        rows = _uniform_csv_rows([
            {"seed": 0, "method": "TTSA"},
            {"seed": 0, "method": "RRS", "legacy_field": 1.0},
        ])
        field_sets = {frozenset(row) for row in rows}
        self.assertEqual(len(field_sets), 1)
        self.assertIsNone(rows[0]["legacy_field"])


if __name__ == "__main__":
    unittest.main()
