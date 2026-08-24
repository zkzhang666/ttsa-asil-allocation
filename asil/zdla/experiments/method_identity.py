"""Canonical method names and compatibility aliases for experiment results."""

from __future__ import annotations


FORMAL_METHOD = "TTSA"
LEGACY_FORMAL_METHOD = "TLTSM"


def canonical_method_name(name):
    """Map a historical serialized method name to its current paper name."""
    return FORMAL_METHOD if name == LEGACY_FORMAL_METHOD else name


def canonicalize_result_payload(payload):
    """Normalize method names in a loaded sensitivity-experiment payload."""
    configuration = payload.get("configuration")
    if isinstance(configuration, dict):
        methods = configuration.get("methods")
        if isinstance(methods, list):
            configuration["methods"] = [
                canonical_method_name(method) for method in methods
            ]
        scopes = configuration.get("method_scope")
        if isinstance(scopes, dict) and LEGACY_FORMAL_METHOD in scopes:
            scopes[FORMAL_METHOD] = scopes.pop(LEGACY_FORMAL_METHOD)

    collections = []
    if isinstance(payload.get("runs"), list):
        collections.append(payload["runs"])
    for result_key in ("seed_results", "condition_results"):
        for result in payload.get(result_key, ()):
            if isinstance(result, dict) and isinstance(
                result.get("runs"), list
            ):
                collections.append(result["runs"])
    for rows in collections:
        for row in rows:
            if isinstance(row, dict) and "method" in row:
                row["method"] = canonical_method_name(row["method"])
    return payload
