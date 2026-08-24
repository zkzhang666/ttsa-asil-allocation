"""Legacy and validation-only scheduler configurations.

The manuscript experiments should not import these modes as their default
method implementation. They are kept here for ablations, pilot scripts, and
comparisons against older internal variants.
"""


LEGACY_COOP_MAX_TASK_POOL = 12
LEGACY_COOP_MAX_PAIRS = 80
LEGACY_COOP_MAX_PAIR_PASSES = 4
LEGACY_ROLLOUT_EFT_WIDTH = 8
LEGACY_VALIDATION_WORKER_LIMIT = 4

LEGACY_VARIANT_KWARGS = {
    "DARA-EFT": {
        "phase1_mode": "eft",
        "phase1_mapping": "dual_path",
        "phase2_mode": "gain",
    },
    "DTRG-Seq": {
        "phase1_mode": "rollout_scheme",
        "phase1_mapping": "joint_pbsa",
        "phase2_mode": "seq",
    },
    "DTRG-Gain": {
        "phase1_mode": "rollout_scheme",
        "phase1_mapping": "joint_pbsa",
        "phase2_mode": "gain",
    },
    "DTRG-Coop": {
        "phase1_mode": "rollout_scheme",
        "phase1_mapping": "joint_pbsa",
        "phase2_mode": "coop",
    },
    "DTRG-PBPR-ChainRefine": {
        "phase1_mode": "rollout_scheme",
        "phase1_mapping": "joint_pbsa",
        "phase2_mode": "pbpr_chain_refine",
    },
}


def legacy_scheduler_kwargs(variant, **overrides):
    """Return explicit kwargs for a validation-only method variant."""
    if variant not in LEGACY_VARIANT_KWARGS:
        raise ValueError(f"Unknown legacy variant: {variant}")
    kwargs = dict(LEGACY_VARIANT_KWARGS[variant])
    kwargs.update(overrides)
    return kwargs
