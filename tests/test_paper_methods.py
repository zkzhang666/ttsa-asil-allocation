import unittest
from unittest.mock import patch

from experiments.paper_methods import (
    PAPER_FALLBACK_CONSTRUCTION,
    PAPER_METHOD,
    PAPER_PRIMARY_CONSTRUCTION,
    PAPER_RELIABILITY_TRANSFER,
    paper_scheduler_kwargs,
    solve_paper_method,
)


class PaperMethodConfigurationTest(unittest.TestCase):
    def test_fra_reliability_transfer_is_explicit(self):
        self.assertEqual(PAPER_RELIABILITY_TRANSFER, "equal")
        self.assertEqual(
            paper_scheduler_kwargs()["reliability_transfer"],
            PAPER_RELIABILITY_TRANSFER,
        )

    def test_current_manuscript_method_is_explicit(self):
        self.assertEqual(PAPER_METHOD, "two_stage_complete_scheme")
        self.assertEqual(PAPER_PRIMARY_CONSTRUCTION, "rank_u")
        self.assertEqual(PAPER_FALLBACK_CONSTRUCTION, "pressure_safe")

    def test_official_entry_delegates_to_two_stage_method(self):
        env = {"name": "test"}
        expected = {"status": "OK"}
        with patch(
            "experiments.two_stage_scheme_method.run_method",
            return_value=expected,
        ) as run_method:
            result = solve_paper_method(
                env,
                0.9,
                rt_req=100.0,
                gamma=1.1,
            )

        self.assertIs(result, expected)
        delegated_env = run_method.call_args.args[0]
        self.assertIs(delegated_env, env)
        self.assertEqual(run_method.call_args.args[1], 0.9)
        self.assertEqual(run_method.call_args.kwargs["rt_req"], 100.0)
        self.assertEqual(run_method.call_args.kwargs["gamma"], 1.1)
        self.assertEqual(
            run_method.call_args.kwargs["phase1_order"],
            PAPER_PRIMARY_CONSTRUCTION,
        )


if __name__ == "__main__":
    unittest.main()
