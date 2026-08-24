#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

EXPERIMENT="${1:-all}"
SEEDS="${SEEDS:-50}"
SEED_START="${SEED_START:-0}"
ECUS="${ECUS:-16}"
TIME_LIMIT="${TIME_LIMIT:-600}"
SOLVER_THREADS="${SOLVER_THREADS:-1}"
WORKERS="${WORKERS:-1}"
RESTART="${RESTART:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-asil/zdla/data/results}"

if [[ ! " reliability realtime storage asil all " =~ " ${EXPERIMENT} " ]]; then
    echo "Usage: $0 [reliability|realtime|storage|asil|all]" >&2
    exit 2
fi

cd "${REPO_ROOT}"

if ! "${PYTHON_BIN}" -c "import gurobipy, numpy" >/dev/null 2>&1; then
    echo "Python environment is missing gurobipy or numpy: ${PYTHON_BIN}" >&2
    echo "Activate the asil environment, then run this script again." >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

if [[ "${WORKERS}" != "1" || "${SOLVER_THREADS}" != "1" ]]; then
    echo "Warning: parallel runs are not valid for formal runtime comparison." >&2
fi

echo "Formal exact-MILP sensitivity experiments"
echo "  experiment=${EXPERIMENT}"
echo "  seeds=${SEEDS}, seed_start=${SEED_START}, ecus=${ECUS}"
echo "  time_limit=${TIME_LIMIT}s, solver_threads=${SOLVER_THREADS}"
echo "  workers=${WORKERS}, restart=${RESTART}"

run_experiment() {
    local name="$1"
    local output="${OUTPUT_DIR}/milp_${name}_31tasks_${SEEDS}seeds.json"
    local restart_args=()
    if [[ "${RESTART}" == "1" ]]; then
        restart_args+=(--restart)
    fi
    echo
    echo "Running ${name} sensitivity"
    PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
        asil/zdla/experiments/milp_sensitivity.py "${name}" \
        --seeds "${SEEDS}" \
        --seed-start "${SEED_START}" \
        --ecus "${ECUS}" \
        --rho 0.96 \
        --gamma 0.8 \
        --time-limit "${TIME_LIMIT}" \
        --solver-threads "${SOLVER_THREADS}" \
        --workers "${WORKERS}" \
        --output "${output}" \
        "${restart_args[@]}"
}

if [[ "${EXPERIMENT}" == "all" ]]; then
    run_experiment reliability
    run_experiment realtime
    run_experiment storage
    run_experiment asil
else
    run_experiment "${EXPERIMENT}"
fi

echo
echo "Formal exact-MILP experiments completed."
