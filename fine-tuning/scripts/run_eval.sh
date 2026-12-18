#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Usage: bash scripts/run_eval.sh [config]   (default configs/qlora.yaml)
CONFIG="${1:-configs/qlora.yaml}"
python src/evaluate_model.py --config "$CONFIG" --split test
python src/evaluate_model.py --config "$CONFIG" --split test --base-only
