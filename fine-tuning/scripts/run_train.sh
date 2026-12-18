#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Usage: bash scripts/run_train.sh [config]   (default configs/qlora.yaml)
CONFIG="${1:-configs/qlora.yaml}"
python src/validate_dataset.py --config "$CONFIG"
RUN_NAME="$(date -u +%Y%m%dT%H%M%S)-$$"
echo "Training run: $RUN_NAME ($CONFIG)"
accelerate launch --multi_gpu --num_processes 3 src/train.py --config "$CONFIG" --run-name "$RUN_NAME"
