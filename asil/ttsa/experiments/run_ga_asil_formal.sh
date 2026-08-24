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
OUTPUT_DIR="${OUTPUT_DIR:-asil/ga_results/ga_results_asil}"

if (($#)); then
    ASIL_VALUES=("$@")
else
    ASIL_VALUES=(A B C D)
fi

cd "${REPO_ROOT}"
mkdir -p "${OUTPUT_DIR}"

rho_tag="$("${PYTHON_BIN}" -c \
    'import sys; print(f"{round(float(sys.argv[1]) * 100):03d}")' \
    "${RHO}")"

echo "Formal GA ECU-ASIL-capability sensitivity experiment"
echo "  seeds=${SEEDS}, population=${POPULATION}, max_iterations=${MAX_ITERATIONS}"
echo "  stability_generations=${STABILITY_GENERATIONS}, rho=${RHO}, gamma=1.0"
echo "  ecus=${ECUS}, workers=${WORKERS}, ECU-ASIL=${ASIL_VALUES[*]}"

for capability in "${ASIL_VALUES[@]}"; do
    output="${OUTPUT_DIR}/ga_asil_31tasks_${SEEDS}seeds_rho${rho_tag}_gamma100_asil${capability}_p${POPULATION}_i${MAX_ITERATIONS}_s${STABILITY_GENERATIONS}.json"

    echo
    echo "Running ECU ASIL capability=${capability}"
    PYTHONUNBUFFERED=1 "${PYTHON_BIN}" \
        asil/ttsa/experiments/ga_baseline_batch.py \
        --seeds "${SEEDS}" \
        --seed-start "${SEED_START}" \
        --population "${POPULATION}" \
        --max-iterations "${MAX_ITERATIONS}" \
        --stability-generations "${STABILITY_GENERATIONS}" \
        --rho "${RHO}" \
        --gamma 1.0 \
        --ecus "${ECUS}" \
        --workers "${WORKERS}" \
        --ecu-memory-scale 1.0 \
        --ecu-asil-capability "${capability}" \
        --fixed-base-requirements \
        --output "${output}"
done

echo
echo "Formal GA ECU-ASIL-capability sensitivity experiment completed."
