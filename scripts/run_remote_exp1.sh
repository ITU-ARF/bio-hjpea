#!/usr/bin/env bash
set -euo pipefail

# Remote Linux/CUDA runner for Bio-HJEPA Experiment 1.
# Usage:
#   bash scripts/run_remote_exp1.sh                      # default Tahoe-100M subset config
#   bash scripts/run_remote_exp1.sh configs/custom.yaml  # custom YAML config

CONFIG="${1:-configs/exp1_tahoe_subset.yaml}"
OUTPUT_DIR="${2:-results/exp1_tahoe}"
BUNDLE_DIR="${BUNDLE_DIR:-data/tahoe_pseudobulk_p1_p4}"
SKIP_VERIFY="${SKIP_VERIFY:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "=== Bio-HJEPA Experiment 1 Remote Runner ==="
echo "Repo root:  ${REPO_ROOT}"
echo "Config:     ${CONFIG}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Bundle dir: ${BUNDLE_DIR}"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "--- GPU info ---"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi

# Ensure package is installed in editable mode into the active Python environment
python3 -m pip install --upgrade pip >/dev/null
python3 -m pip install -e .

if [[ "${SKIP_VERIFY}" != "1" ]]; then
    echo "=== Step 1: Running synthetic pipeline verification ==="
    python3 scripts/verify_pipeline.py
fi

if [[ ! -f "${BUNDLE_DIR}/counts.npz" ]]; then
    echo "=== Step 2: Preparing Tahoe-100M pseudobulk bundle at ${BUNDLE_DIR} ==="
    python3 scripts/prepare_tahoe_pseudobulk.py \
        --config "${CONFIG}" \
        --output-dir "${BUNDLE_DIR}"
else
    echo "=== Step 2: Found cached pseudobulk bundle at ${BUNDLE_DIR}, skipping download ==="
fi

echo "=== Step 3: Running Experiment 1 (with --resume) ==="
python3 scripts/run_experiment1.py \
    --config "${CONFIG}" \
    --output-dir "${OUTPUT_DIR}" \
    --resume

echo "=== Done! Results saved under ${OUTPUT_DIR} ==="
ls -lh "${OUTPUT_DIR}"
