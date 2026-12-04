#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B-Base}"
export PROJECTION_DIM="${PROJECTION_DIM:-1024}"
export BATCH_SIZE="${BATCH_SIZE:-32}"

exec bash "$script_dir/eval.sh" "$@"
