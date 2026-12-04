#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B-Base}"
export PROJECTION_DIM="${PROJECTION_DIM:-1024}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export BATCH_SIZE="${BATCH_SIZE:-96}"
export LEARNING_RATE="${LEARNING_RATE:-3e-4}"
export WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
export MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
export SIRCL_WEIGHT="${SIRCL_WEIGHT:-0.05}"

if [[ "${DATA_NAME:-icot}" == "icot" && "${METHOD:-simcot-sircl}" == "simcot-sircl" ]]; then
    export EPOCHS="${EPOCHS:-20}"
    export SIRCL_RADIUS="${SIRCL_RADIUS:-6}"
fi

exec bash "$script_dir/train.sh" "$@"
