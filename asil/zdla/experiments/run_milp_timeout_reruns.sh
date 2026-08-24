#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

EXPERIMENT="${1:-all}"
SEEDS="${SEEDS:-50}"
SEED_START="${SEED_START:-0}"
ECUS="${ECUS:-16}"
TIME_LIMIT="${TIME_LIMIT:-2000}"
SOLVER_THREADS="${SOLVER_THREADS:-1}"
WORKERS="${WORKERS:-1}"
DRY_RUN="${DRY_RUN:-0}"
INPUT_DIR="${INPUT_DIR:-asil/results_milp}"
OUTPUT_DIR="${OUTPUT_DIR:-asil/results_milp}"

if [[ ! " reliability realtime all " =~ " ${EXPERIMENT} " ]]; then
    echo "Usage: $0 [reliability|realtime|all]" >&2
    exit 2
fi

cd "${REPO_ROOT}"

if ! "${PYTHON_BIN}" -c "import gurobipy, numpy" >/dev/null 2>&1; then
    echo "Python environment is missing gurobipy or numpy: ${PYTHON_BIN}" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

if [[ "${WORKERS}" != "1" || "${SOLVER_THREADS}" != "1" ]]; then
    echo "Warning: use one worker and one solver thread for formal runtimes." >&2
fi

run_experiment() {
    local name="$1"
    local source="${INPUT_DIR}/milp_${name}_31tasks_${SEEDS}seeds_raw.csv"
    local output="${OUTPUT_DIR}/milp_${name}_31tasks_${SEEDS}seeds_2000s.json"
    local dry_run_args=()
    if [[ "${DRY_RUN}" == "1" ]]; then
        dry_run_args+=(--dry-run)
    fi

    echo
    echo "Rerunning ${name} TIME_LIMIT cells"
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
        --resume-from-raw "${source}" \
        --rerun-status TIME_LIMIT \
        --output "${output}" \
        "${dry_run_args[@]}"
}

echo "Targeted exact-MILP timeout reruns"
echo "  experiment=${EXPERIMENT}"
echo "  time_limit=${TIME_LIMIT}s, workers=${WORKERS}, solver_threads=${SOLVER_THREADS}"
echo "  source=${INPUT_DIR}"
echo "  output=${OUTPUT_DIR}/*_2000s.*"

if [[ "${EXPERIMENT}" == "all" ]]; then
    run_experiment reliability
    run_experiment realtime
else
    run_experiment "${EXPERIMENT}"
fi

echo
echo "Targeted timeout reruns completed."
