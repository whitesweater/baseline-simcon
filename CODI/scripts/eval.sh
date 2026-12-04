#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    echo "Set MODEL_PATH, PROJECTION_DIM, CKPT_DIR, and EVAL_DATA, then run bash CODI/scripts/eval.sh [test.py arguments]."
    exit 0
fi

codi_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dataset="${DATA_NAME:-gsm8k}"
case "$dataset" in
    gsm8k|gsm-hard|svamp|asdiv)
        data_options=(--eval_data_path "${EVAL_DATA:?Set the evaluation JSON path}")
        ;;
    commonsense)
        data_options=()
        if [[ -n "${EVAL_DATA:-}" ]]; then
            data_options=(--eval_data_path "$EVAL_DATA")
        fi
        ;;
    *) echo "Unknown evaluation DATA_NAME: $dataset" >&2; exit 2 ;;
esac

exec "${PYTHON:-python}" "$codi_dir/test.py" \
    --model_name_or_path "${MODEL_PATH:?Set MODEL_PATH}" \
    --ckpt_dir "${CKPT_DIR:?Set CKPT_DIR}" --train False \
    --data_name "$dataset" "${data_options[@]}" \
    --eval_output_dir "${EVAL_OUTPUT_DIR:-./outputs/eval}" \
    --seed "${SEED:-11}" --batch_size "${BATCH_SIZE:-16}" --model_max_length 512 \
    --use_lora True --lora_r 128 --lora_alpha 32 --lora_init --bf16 \
    --use_prj True --prj_dim "${PROJECTION_DIM:?Set PROJECTION_DIM}" \
    --num_latent "${NUM_LATENT:-6}" --inf_latent_iterations "${NUM_LATENT:-6}" \
    --remove_eos True --greedy True --inf_num_iterations 1 "$@"
