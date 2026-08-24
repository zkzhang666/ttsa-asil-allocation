#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

SEEDS="${SEEDS:-50}"
SEED_START="${SEED_START:-0}"
POPULATION="${POPULATION:-200}"
MAX_ITERATIONS="${MAX_ITERATIONS:-10000}"
STABILITY_GENERATIONS="${STABILITY_GENERATIONS:-100}"
RHO="${RHO:-0.96}"
ECUS="${ECUS:-16}"
WORKERS="${WORKERS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-asil/ga_results/ga_results_realtime}"

if (($#)); then
    GAMMA_VALUES=("$@")
else
    GAMMA_VALUES=(0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4)
fi

cd "${REPO_ROOT}"

if ! "${PYTHON_BIN}" -c "import numpy" >/dev/null 2>&1; then
    echo "Python environment is missing numpy: ${PYTHON_BIN}" >&2
    echo "Activate the asil environment, then run this script again." >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

rho_tag="$("${PYTHON_BIN}" -c \
    'import sys; print(f"{round(float(sys.argv[1]) * 100):03d}")' \
    "${RHO}")"

echo "Formal GA real-time sensitivity experiment"
echo "  seeds=${SEEDS}, seed_start=${SEED_START}"
echo "  population=${POPULATION}, max_iterations=${MAX_ITERATIONS}"
echo "  stability_generations=${STABILITY_GENERATIONS}"
echo "  rho=${RHO}, ecus=${ECUS}, workers=${WORKERS}"
echo "  gamma=${GAMMA_VALUES[*]}"

for gamma in "${GAMMA_VALUES[@]}"; do
    gamma_tag="$("${PYTHON_BIN}" -c \
        'import sys; print(f"{round(float(sys.argv[1]) * 100):03d}")' \
        "${gamma}")"
    output="${OUTPUT_DIR}/ga_formal_xiemdc_31tasks_${SEEDS}seeds_rho${rho_tag}_gamma${gamma_tag}_p${POPULATION}_i${MAX_ITERATIONS}_s${STABILITY_GENERATIONS}.json"

    echo
    echo "Running gamma=${gamma}"
    PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
        asil/ttsa/experiments/ga_baseline_batch.py \
        --seeds "${SEEDS}" \
        --seed-start "${SEED_START}" \
        --population "${POPULATION}" \
        --max-iterations "${MAX_ITERATIONS}" \
        --stability-generations "${STABILITY_GENERATIONS}" \
        --rho "${RHO}" \
        --gamma "${gamma}" \
        --ecus "${ECUS}" \
        --workers "${WORKERS}" \
        --output "${output}"
done

echo
echo "Formal GA real-time sensitivity experiment completed."
