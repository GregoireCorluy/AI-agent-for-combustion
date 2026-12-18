#!/usr/bin/env bash
# Local training on a single GPU, without accelerate (e.g. on Windows, where the multi-GPU
# launcher of run_train.sh fails). Same steps as run_train.sh: validate the data, then train.
# Usage: bash scripts/run_train_local.sh [config]   (default configs/qlora.yaml)
# The GPU can be chosen with CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1 bash scripts/run_train_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/qlora.yaml}"
python src/validate_dataset.py --config "$CONFIG"
RUN_NAME="$(date -u +%Y%m%dT%H%M%S)-$$"
echo "Training run (single process): $RUN_NAME ($CONFIG)"
# Only the first visible GPU is used (one process; train.py places the model on LOCAL_RANK 0).
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python src/train.py --config "$CONFIG" --run-name "$RUN_NAME"
