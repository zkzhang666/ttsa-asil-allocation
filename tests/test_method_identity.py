import unittest

from experiments.method_identity import (
    FORMAL_METHOD,
    canonical_method_name,
    canonicalize_result_payload,
)


class MethodIdentityTests(unittest.TestCase):
    def test_legacy_name_is_canonicalized(self):
        self.assertEqual(canonical_method_name("TLTSM"), FORMAL_METHOD)
        self.assertEqual(canonical_method_name("DRG"), "DRG")

    def test_legacy_payload_is_upgraded_without_losing_runs(self):
        payload = {
            "configuration": {
                "methods": ["TLTSM", "DRG"],
                "method_scope": {"TLTSM": "full", "DRG": "partial"},
            },
            "seed_results": [{
                "seed": 0,
                "runs": [
                    {"method": "TLTSM", "cost": 100.0},
                    {"method": "DRG", "cost": 120.0},
                ],
            }],
        }

        canonicalize_result_payload(payload)

        self.assertEqual(payload["configuration"]["methods"], ["TTSA", "DRG"])
        self.assertEqual(
            payload["configuration"]["method_scope"],
            {"TTSA": "full", "DRG": "partial"},
        )
        self.assertEqual(
            [row["method"] for row in payload["seed_results"][0]["runs"]],
            ["TTSA", "DRG"],
        )

    def test_scalability_condition_results_are_upgraded(self):
        payload = {
            "configuration": {"methods": ["TLTSM", "DRG", "RRS"]},
            "condition_results": [{
                "key": "tasks:50:0",
                "runs": [
                    {"method": "TLTSM", "cost": 100.0},
                    {"method": "DRG", "cost": 120.0},
                    {"method": "RRS", "cost": 110.0},
                ],
            }],
        }

        canonicalize_result_payload(payload)

        self.assertEqual(
            [
                row["method"]
                for row in payload["condition_results"][0]["runs"]
            ],
            ["TTSA", "DRG", "RRS"],
        )


if __name__ == "__main__":
    unittest.main()
