#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.2-3B-Instruct}"
export PROJECTION_DIM="${PROJECTION_DIM:-3072}"
export BATCH_SIZE="${BATCH_SIZE:-8}"

exec bash "$script_dir/eval.sh" "$@"
