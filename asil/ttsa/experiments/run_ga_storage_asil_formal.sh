#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STORAGE_OUTPUT_DIR="${STORAGE_OUTPUT_DIR:-asil/ga_results/ga_results_storage}"
ASIL_OUTPUT_DIR="${ASIL_OUTPUT_DIR:-asil/ga_results/ga_results_asil}"

read -r -a STORAGE_VALUES <<< "${STORAGE_ETAS:-0.4 0.6 0.8 1.0 1.2 1.4 1.6}"
read -r -a ASIL_VALUES <<< "${ASIL_LEVELS:-A B C D}"

echo "=== Stage 1/2: GA ECU-storage sensitivity ==="
OUTPUT_DIR="${STORAGE_OUTPUT_DIR}" \
    "${SCRIPT_DIR}/run_ga_storage_formal.sh" "${STORAGE_VALUES[@]}"

echo
echo "=== Stage 2/2: GA ECU-ASIL-capability sensitivity ==="
OUTPUT_DIR="${ASIL_OUTPUT_DIR}" \
    "${SCRIPT_DIR}/run_ga_asil_formal.sh" "${ASIL_VALUES[@]}"

echo
echo "All formal GA platform-sensitivity experiments completed."
