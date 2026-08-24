"""Canonical entry points for the current manuscript method.

``solve_paper_method`` runs the two-stage memory-aware complete-scheme method
described in the manuscript.  The RTIA/DCPR scheduler helpers are retained
only so archived experiments remain reproducible.
"""

from copy import deepcopy
import sys


PAPER_METHOD = "two_stage_complete_scheme"
PAPER_PRIMARY_CONSTRUCTION = "rank_u"
PAPER_FALLBACK_CONSTRUCTION = "pressure_safe"
PAPER_RELIABILITY_TRANSFER = "equal"

# Compatibility settings for archived RTIA/DCPR experiments.  These are not
# the current manuscript method.
LEGACY_PHASE1_MODE = "rollout_scheme"
LEGACY_PHASE1_MAPPING = "dual_path"
LEGACY_PHASE2_MODE = "gain_cert_pair"
LEGACY_PAIR_SCOPE = "blocker_guided"
LEGACY_BLOCKER_DIAGNOSTIC_LIMIT = 64
LEGACY_BLOCKER_PARTNER_LIMIT = 4
LEGACY_PAIR_ORDER = "gain"

# Historical imports in runner.py and older pilots use the PAPER_* names.
PAPER_PHASE1_MODE = LEGACY_PHASE1_MODE
PAPER_PHASE1_MAPPING = LEGACY_PHASE1_MAPPING
PAPER_PHASE2_MODE = LEGACY_PHASE2_MODE
PAPER_PAIR_SCOPE = LEGACY_PAIR_SCOPE
PAPER_BLOCKER_DIAGNOSTIC_LIMIT = LEGACY_BLOCKER_DIAGNOSTIC_LIMIT
PAPER_BLOCKER_PARTNER_LIMIT = LEGACY_BLOCKER_PARTNER_LIMIT
PAPER_PAIR_ORDER = LEGACY_PAIR_ORDER

PAPER_SCHEDULER_KWARGS = {
    "phase1_mode": PAPER_PHASE1_MODE,
    "phase1_mapping": PAPER_PHASE1_MAPPING,
    "reliability_transfer": PAPER_RELIABILITY_TRANSFER,
    "phase2_mode": PAPER_PHASE2_MODE,
    "pair_scope": PAPER_PAIR_SCOPE,
    "pair_order": PAPER_PAIR_ORDER,
    "blocker_diagnostic_limit": PAPER_BLOCKER_DIAGNOSTIC_LIMIT,
    "blocker_partner_limit": PAPER_BLOCKER_PARTNER_LIMIT,
    "pair_pruning": True,
    "dd_state_dominance": True,
    "pair_candidate_cache": True,
    "pair_combination_scan": "heap",
    "rollout_width": None,
}


def paper_scheduler_kwargs(**overrides):
    """Return compatibility kwargs for archived RTIA/DCPR experiments."""
    kwargs = dict(PAPER_SCHEDULER_KWARGS)
    kwargs.update(overrides)
    return kwargs


def make_paper_scheduler(env, r_req, rt_req, weights=None, **overrides):
    """Construct the scheduler used by archived RTIA/DCPR experiments."""
    runner_module = sys.modules.get("experiments.runner") or sys.modules.get("runner")
    if runner_module is None:
        try:
            from experiments import runner as runner_module
        except ImportError:
            import runner as runner_module
    MasterScheduler = runner_module.MasterScheduler

    kwargs = paper_scheduler_kwargs(**overrides)
    return MasterScheduler(deepcopy(env), r_req, rt_req, weights=weights, **kwargs)


def solve_paper_algorithm(env, r_req, rt_req, weights, algo):
    """Run one archived RTIA/DCPR algorithm."""
    return make_paper_scheduler(env, r_req, rt_req, weights).solve_scheduler(algo)


def solve_paper_method(
    env,
    r_req,
    rt_req=None,
    gamma=1.0,
    phase1_order=PAPER_PRIMARY_CONSTRUCTION,
):
    """Run the current two-stage method described in the manuscript."""
    from experiments.two_stage_scheme_method import run_method

    return run_method(
        env,
        r_req,
        rt_req=rt_req,
        gamma=gamma,
        phase1_order=phase1_order,
    )


def summarize_paper_method_result(result, r_req, rt_req=None):
    """Convert a method result to the flat fields used by experiment tables."""
    final = result.get("final", {})
    effective_rt_req = result.get("RT_req", rt_req)
    return {
        "method": PAPER_METHOD,
        "status": result.get("status", "SEARCH_FAIL"),
        "failure_stage": result.get("failure_stage"),
        "cost": final.get("cost"),
        "wcrt": final.get("wcrt"),
        "rel_val": final.get("reliability"),
        "max_memory_utilization": final.get("max_memory_utilization"),
        "mem_ok": final.get("mem_ok"),
        "asil_ok": final.get("asil_ok"),
        "feasible": final.get("feasible", False),
        "R_req": r_req,
        "RT_req": effective_rt_req,
        "runtime_ms": 1000.0 * result.get("runtime_s", 0.0),
        "fallback_used": result.get("fallback_used", False),
    }
