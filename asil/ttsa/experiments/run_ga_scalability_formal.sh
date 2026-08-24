#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

SEEDS="${SEEDS:-50}"
SEED_START="${SEED_START:-0}"
POPULATION="${POPULATION:-200}"
MAX_ITERATIONS="${MAX_ITERATIONS:-10000}"
STABILITY_GENERATIONS="${STABILITY_GENERATIONS:-100}"
WORKERS="${WORKERS:-50}"
RHO="${RHO:-0.96}"
GAMMA="${GAMMA:-1.0}"
TASK_COUNTS="${TASK_COUNTS:-50 60 70 80 90 100}"
ECU_COUNTS="${ECU_COUNTS:-10 20 30 40 50}"
OUTPUT_DIR="${OUTPUT_DIR:-asil/ga_results/ga_results_scalability}"
MODE="${1:-both}"
STAGE_BARRIER="${STAGE_BARRIER:-0}"
RESUME_FROM="${RESUME_FROM:-}"
TASKS_RESUME_FROM="${TASKS_RESUME_FROM:-}"
ECUS_RESUME_FROM="${ECUS_RESUME_FROM:-}"

if [[ "${MODE}" != "tasks" && "${MODE}" != "ecus" && "${MODE}" != "both" ]]; then
    echo "usage: bash experiments/run_ga_scalability_formal.sh [tasks|ecus|both]" >&2
    exit 2
fi

if [[ -n "${RESUME_FROM}" ]]; then
    if [[ "${MODE}" == "both" ]]; then
        echo "RESUME_FROM is ambiguous in both mode; use TASKS_RESUME_FROM and ECUS_RESUME_FROM" >&2
        exit 2
    elif [[ "${MODE}" == "tasks" ]]; then
        TASKS_RESUME_FROM="${TASKS_RESUME_FROM:-${RESUME_FROM}}"
    else
        ECUS_RESUME_FROM="${ECUS_RESUME_FROM:-${RESUME_FROM}}"
    fi
fi

absolute_checkpoint_path() {
    local checkpoint="$1"
    if [[ -z "${checkpoint}" || "${checkpoint}" == /* ]]; then
        printf '%s' "${checkpoint}"
        return
    fi
    local directory
    directory="$(cd "$(dirname "${checkpoint}")" && pwd)"
    printf '%s/%s' "${directory}" "$(basename "${checkpoint}")"
}

TASKS_RESUME_FROM="$(absolute_checkpoint_path "${TASKS_RESUME_FROM}")"
ECUS_RESUME_FROM="$(absolute_checkpoint_path "${ECUS_RESUME_FROM}")"

read -r -a TASK_VALUES <<< "${TASK_COUNTS}"
read -r -a ECU_VALUES <<< "${ECU_COUNTS}"
TASK_LAST_INDEX=$((${#TASK_VALUES[@]} - 1))
TASK_RANGE="${TASK_VALUES[0]}to${TASK_VALUES[${TASK_LAST_INDEX}]}"

cd "${REPO_ROOT}"
mkdir -p "${OUTPUT_DIR}"

common=(
    --seeds "${SEEDS}"
    --seed-start "${SEED_START}"
    --rho "${RHO}"
    --gamma "${GAMMA}"
    --population "${POPULATION}"
    --max-iterations "${MAX_ITERATIONS}"
    --stability-generations "${STABILITY_GENERATIONS}"
    --workers "${WORKERS}"
)
QUEUE_TAG="pipeline"
if [[ "${STAGE_BARRIER}" == "1" ]]; then
    common+=(--stage-barrier)
    QUEUE_TAG="barrier"
fi

echo "Formal GA scalability experiments"
echo "  mode=${MODE}, seeds=${SEEDS}, population=${POPULATION}"
echo "  max_iterations=${MAX_ITERATIONS}, stability=${STABILITY_GENERATIONS}"
echo "  workers=${WORKERS}, rho=${RHO}, gamma=${GAMMA}, queue=${QUEUE_TAG}"

if [[ "${MODE}" == "tasks" || "${MODE}" == "both" ]]; then
    echo
    echo "Running task-count axis: ${TASK_VALUES[*]} tasks at 24 ECUs"
    task_resume=()
    if [[ -n "${TASKS_RESUME_FROM}" ]]; then
        task_resume=(--resume-from "${TASKS_RESUME_FROM}")
        echo "  resuming from ${TASKS_RESUME_FROM}"
    fi
    "${PYTHON_BIN}" asil/ttsa/experiments/ga_scalability_sensitivity.py \
        --axis tasks \
        "${common[@]}" \
        "${task_resume[@]}" \
        --task-counts "${TASK_VALUES[@]}" \
        --fixed-task-ecus 24 \
        --output "${OUTPUT_DIR}/ga_scalability_tasks_${TASK_RANGE}_${SEEDS}seeds_p${POPULATION}_i${MAX_ITERATIONS}_s${STABILITY_GENERATIONS}_${QUEUE_TAG}.json"
fi

if [[ "${MODE}" == "ecus" || "${MODE}" == "both" ]]; then
    echo
    echo "Running ECU-count axis: ${ECU_VALUES[*]} ECUs at 100 tasks"
    ecu_resume=()
    if [[ -n "${ECUS_RESUME_FROM}" ]]; then
        ecu_resume=(--resume-from "${ECUS_RESUME_FROM}")
        echo "  resuming from ${ECUS_RESUME_FROM}"
    fi
    "${PYTHON_BIN}" asil/ttsa/experiments/ga_scalability_sensitivity.py \
        --axis ecus \
        "${common[@]}" \
        "${ecu_resume[@]}" \
        --ecu-counts "${ECU_VALUES[@]}" \
        --fixed-ecu-tasks 100 \
        --output "${OUTPUT_DIR}/ga_scalability_ecus_${SEEDS}seeds_p${POPULATION}_i${MAX_ITERATIONS}_s${STABILITY_GENERATIONS}_${QUEUE_TAG}.json"
fi

echo
echo "Formal GA scalability experiments completed."
