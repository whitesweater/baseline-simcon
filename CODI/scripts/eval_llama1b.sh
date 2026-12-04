#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.2-1B-Instruct}"
export PROJECTION_DIM="${PROJECTION_DIM:-2048}"

exec bash "$script_dir/eval.sh" "$@"
