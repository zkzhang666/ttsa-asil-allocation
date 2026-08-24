#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

SEEDS="${SEEDS:-50}"
SEED_START="${SEED_START:-0}"
POPULATION="${POPULATION:-200}"
MAX_ITERATIONS="${MAX_ITERATIONS:-${GENERATIONS:-10000}}"
STABILITY_GENERATIONS="${STABILITY_GENERATIONS:-500}"
GAMMA="${GAMMA:-0.8}"
ECUS="${ECUS:-16}"
WORKERS="${WORKERS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-asil/zdla/data/results}"

if (($#)); then
    RHO_VALUES=("$@")
else
    RHO_VALUES=(0.90 0.91 0.92 0.93 0.94 0.95 0.96 0.97 0.98 0.99)
fi

cd "${REPO_ROOT}"

if ! "${PYTHON_BIN}" -c "import numpy" >/dev/null 2>&1; then
    echo "Python environment is missing numpy: ${PYTHON_BIN}" >&2
    echo "Activate the asil environment, then run this script again." >&2
    exit 1
fi

if [[ "${WORKERS}" != "1" ]]; then
    echo "Warning: WORKERS=${WORKERS} is not valid for formal runtime comparison." >&2
fi

echo "Formal GA experiment"
echo "  seeds=${SEEDS}, seed_start=${SEED_START}"
echo "  population=${POPULATION}, max_iterations=${MAX_ITERATIONS}"
echo "  stability_generations=${STABILITY_GENERATIONS}"
echo "  gamma=${GAMMA}, ecus=${ECUS}, workers=${WORKERS}"
echo "  rho=${RHO_VALUES[*]}"

gamma_tag="$("${PYTHON_BIN}" -c \
    'import sys; print(f"{round(float(sys.argv[1]) * 100):03d}")' \
    "${GAMMA}")"

for rho in "${RHO_VALUES[@]}"; do
    rho_tag="$("${PYTHON_BIN}" -c \
        'import sys; print(f"{round(float(sys.argv[1]) * 100):03d}")' \
        "${rho}")"
    output="${OUTPUT_DIR}/ga_formal_xiemdc_31tasks_${SEEDS}seeds_rho${rho_tag}_gamma${gamma_tag}_p${POPULATION}_i${MAX_ITERATIONS}_s${STABILITY_GENERATIONS}.json"

    echo
    echo "Running rho=${rho}"
    PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
        asil/zdla/experiments/ga_baseline_batch.py \
        --seeds "${SEEDS}" \
        --seed-start "${SEED_START}" \
        --population "${POPULATION}" \
        --max-iterations "${MAX_ITERATIONS}" \
        --stability-generations "${STABILITY_GENERATIONS}" \
        --rho "${rho}" \
        --gamma "${GAMMA}" \
        --ecus "${ECUS}" \
        --workers "${WORKERS}" \
        --output "${output}"
done

echo
echo "Formal GA experiment completed."
