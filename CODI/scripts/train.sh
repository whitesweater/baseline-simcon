#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    echo "Set MODEL_PATH, PROJECTION_DIM, and TRAIN_DATA, then run bash CODI/scripts/train.sh [train.py arguments]."
    exit 0
fi

codi_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
method="${METHOD:-simcot-sircl}"
case "$method" in
    codi)         decoder=False; sircl=False ;;
    codi-sircl)   decoder=False; sircl=True ;;
    simcot)       decoder=True;  sircl=False ;;
    simcot-sircl) decoder=True;  sircl=True ;;
    *) echo "Unknown METHOD: $method" >&2; exit 2 ;;
esac

dataset="${DATA_NAME:-icot}"
case "$dataset" in
    icot) data_options=(--icot_train_path "${TRAIN_DATA:?Set the GSM8K-Aug JSON path}") ;;
    commonsense) data_options=() ;;
    *) echo "Unknown training DATA_NAME: $dataset" >&2; exit 2 ;;
esac

exec "${PYTHON:-python}" -m torch.distributed.run --standalone \
    --nproc_per_node "${NPROC_PER_NODE:-1}" "$codi_dir/train.py" \
    --model_name_or_path "${MODEL_PATH:?Set MODEL_PATH}" \
    --data_name "$dataset" "${data_options[@]}" \
    --output_dir "${OUTPUT_DIR:-./outputs}" --expt_name "${EXPT_NAME:-${dataset}-${method}}" \
    --seed "${SEED:-11}" --do_train --bf16 --report_to none \
    --model_max_length 512 --max_token_num 200 \
    --per_device_train_batch_size "${BATCH_SIZE:-32}" \
    --gradient_accumulation_steps "${GRAD_ACC:-1}" \
    --num_train_epochs "${EPOCHS:-10}" --learning_rate "${LEARNING_RATE:-8e-4}" \
    --max_grad_norm "${MAX_GRAD_NORM:-2.0}" --weight_decay 0.1 \
    --warmup_ratio "${WARMUP_RATIO:-0.03}" --lr_scheduler_type cosine \
    --use_lora True --lora_r 128 --lora_alpha 32 --lora_init \
    --use_decoder "$decoder" --num_latent "${NUM_LATENT:-6}" \
    --use_prj True --prj_dim "${PROJECTION_DIM:?Set PROJECTION_DIM}" \
    --distill_loss_div_std True --distill_loss_factor 20 --remove_eos True \
    --save_strategy epoch --save_safetensors False --logging_steps 10 \
    --use_trajectory_consistency "$sircl" \
    --trajectory_radius_threshold "${SIRCL_RADIUS:-2}" \
    --trajectory_loss_factor "${SIRCL_WEIGHT:-0.1}" "$@"
