#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

MODE="${1:-both}"
SEEDS="${SEEDS:-1}"
SEED_START="${SEED_START:-0}"
RHO="${RHO:-0.96}"
GAMMA="${GAMMA:-1.0}"
TIME_LIMIT="${TIME_LIMIT:-2000}"
TOTAL_TIME_LIMIT="${TOTAL_TIME_LIMIT:-2400}"
MAX_COMPLETE_SCHEMES="${MAX_COMPLETE_SCHEMES:-2000000}"
SOLVER_THREADS="${SOLVER_THREADS:-1}"
WORKERS="${WORKERS:-1}"
HEARTBEAT_SECONDS="${HEARTBEAT_SECONDS:-1800}"
SOLVER_PROGRESS_SECONDS="${SOLVER_PROGRESS_SECONDS:-3600}"
PROGRESS_MODE="${PROGRESS_MODE:-compact}"
TASK_COUNTS="${TASK_COUNTS:-50 60 70 80 90 100 110 120 130 140 150 160 170 180 190 200}"
ECU_COUNTS="${ECU_COUNTS:-10 20 30 40 50}"
OUTPUT_DIR="${OUTPUT_DIR:-asil/ttsa/outputs/milp/scalability}"
OUTPUT_FILE="${OUTPUT_FILE:-}"
RESTART="${RESTART:-0}"
DRY_RUN="${DRY_RUN:-0}"
RESUME_FROM="${RESUME_FROM:-}"
RERUN_STATUSES="${RERUN_STATUSES:-}"
OUTPUT_SUFFIX="${OUTPUT_SUFFIX:-}"
STAGE_BARRIER="${STAGE_BARRIER:-1}"

if [[ "${MODE}" != "tasks" && "${MODE}" != "ecus" && "${MODE}" != "both" ]]; then
    echo "Usage: bash experiments/run_milp_scalability_formal.sh [tasks|ecus|both]" >&2
    exit 2
fi

if [[ "${MODE}" == "both" && -n "${RESUME_FROM}" ]]; then
    echo "RESUME_FROM requires tasks or ecus mode, not both" >&2
    exit 2
fi

if [[ "${MODE}" == "both" && -n "${OUTPUT_FILE}" ]]; then
    echo "OUTPUT_FILE requires tasks or ecus mode, not both" >&2
    exit 2
fi

if [[ -n "${RESUME_FROM}" && "${RESUME_FROM}" != /* ]]; then
    RESUME_FROM="$(cd "$(dirname "${RESUME_FROM}")" && pwd)/$(basename "${RESUME_FROM}")"
fi

cd "${REPO_ROOT}"

if ! "${PYTHON_BIN}" -c "import gurobipy, numpy" >/dev/null 2>&1; then
    echo "Python environment is missing gurobipy or numpy: ${PYTHON_BIN}" >&2
    exit 1
fi

read -r -a TASK_VALUES <<< "${TASK_COUNTS}"
read -r -a ECU_VALUES <<< "${ECU_COUNTS}"
mkdir -p "${OUTPUT_DIR}"

common=(
    --seeds "${SEEDS}"
    --seed-start "${SEED_START}"
    --rho "${RHO}"
    --gamma "${GAMMA}"
    --time-limit "${TIME_LIMIT}"
    --total-time-limit "${TOTAL_TIME_LIMIT}"
    --max-complete-schemes "${MAX_COMPLETE_SCHEMES}"
    --solver-threads "${SOLVER_THREADS}"
    --workers "${WORKERS}"
    --heartbeat-seconds "${HEARTBEAT_SECONDS}"
    --solver-progress-seconds "${SOLVER_PROGRESS_SECONDS}"
    --progress-mode "${PROGRESS_MODE}"
)
if [[ "${RESTART}" == "1" ]]; then
    common+=(--restart)
fi
if [[ "${DRY_RUN}" == "1" ]]; then
    common+=(--dry-run)
fi
if [[ -n "${RESUME_FROM}" ]]; then
    common+=(--resume-from "${RESUME_FROM}")
fi
if [[ -n "${RERUN_STATUSES}" ]]; then
    read -r -a RERUN_VALUES <<< "${RERUN_STATUSES}"
    for status in "${RERUN_VALUES[@]}"; do
        common+=(--rerun-status "${status}")
    done
fi
if [[ "${STAGE_BARRIER}" == "0" ]]; then
    common+=(--pipeline)
elif [[ "${STAGE_BARRIER}" != "1" ]]; then
    echo "STAGE_BARRIER must be 0 or 1" >&2
    exit 2
fi

echo "Formal exact-MILP scalability experiments"
echo "  mode=${MODE}, seeds=${SEEDS}, seed_start=${SEED_START}"
echo "  rho=${RHO}, gamma=${GAMMA}"
echo "  solve_limit=${TIME_LIMIT}s, total_limit=${TOTAL_TIME_LIMIT}s"
echo "  scheme_limit=${MAX_COMPLETE_SCHEMES}"
echo "  queue=$([[ "${STAGE_BARRIER}" == "0" ]] && echo pipeline || echo barrier)"

if [[ "${MODE}" == "tasks" || "${MODE}" == "both" ]]; then
    echo
    echo "Running task-count axis: ${TASK_VALUES[*]} tasks at 24 ECUs"
    task_output="${OUTPUT_DIR}/milp_scalability_tasks_${SEEDS}seeds${OUTPUT_SUFFIX}.json"
    if [[ -n "${OUTPUT_FILE}" ]]; then
        task_output="${OUTPUT_FILE}"
    fi
    PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
        asil/ttsa/experiments/milp_scalability_sensitivity.py \
        --axis tasks \
        "${common[@]}" \
        --task-counts "${TASK_VALUES[@]}" \
        --fixed-task-ecus 24 \
        --output "${task_output}"
fi

if [[ "${MODE}" == "ecus" || "${MODE}" == "both" ]]; then
    echo
    echo "Running ECU-count axis: ${ECU_VALUES[*]} ECUs at 100 tasks"
    ecu_output="${OUTPUT_DIR}/milp_scalability_ecus_${SEEDS}seeds${OUTPUT_SUFFIX}.json"
    if [[ -n "${OUTPUT_FILE}" ]]; then
        ecu_output="${OUTPUT_FILE}"
    fi
    PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
        asil/ttsa/experiments/milp_scalability_sensitivity.py \
        --axis ecus \
        "${common[@]}" \
        --ecu-counts "${ECU_VALUES[@]}" \
        --fixed-ecu-tasks 100 \
        --output "${ecu_output}"
fi

echo
echo "Formal exact-MILP scalability experiments completed."
