#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODI_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT="$(cd "${CODI_DIR}/.." && pwd)"

source "${CODI_DIR}/config.env" || { echo "Error: config.env not found" >&2; exit 1; }
source "${ROOT}/CODI/train_on_gsm8k_dataset/env.sh"

if [[ -f "/hpc2ssd/JH_DATA/spooler/yhao481/.upload/proj/baseline/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source /hpc2ssd/JH_DATA/spooler/yhao481/.upload/proj/baseline/.venv/bin/activate
elif [[ -f "${CODI_VENV_PATH}" ]]; then
  # shellcheck disable=SC1090
  source "${CODI_VENV_PATH}"
fi

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-${CODI_MULTIMODEL_HF_HOME}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${CODI_MULTIMODEL_HF_DATASETS_CACHE}}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${CODI_MULTIMODEL_MODELSCOPE_CACHE}}"
export CODI_CACHE_DIR="${CODI_CACHE_DIR:-${CODI_MULTIMODEL_CACHE_DIR}}"
export CODI_TOKENIZED_CACHE_DIR="${CODI_TOKENIZED_CACHE_DIR:-${CODI_CACHE_DIR}/tokenized}"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128}"

RUN_ROOT="${RUN_ROOT:-${CODI_RUN_ROOT}/single_a800_commonsense_llama3b_decoder_sircl_v1}"
MODEL_PATH="${MODEL_PATH:-${CODI_MM_LLAMA3B_PATH}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/outputs/llama3b/decoder_sircl}"
EXPT_NAME="${EXPT_NAME:-commonsense_llama3b__decoder_sircl_single_a800_r01}"
LOGGING_DIR="${LOGGING_DIR:-${RUN_ROOT}/tensorboard/llama3b_decoder_sircl/${EXPT_NAME}}"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29741}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-16}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-8}"
LEARNING_RATE="${LEARNING_RATE:-3e-4}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-2.0}"
SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-8}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-False}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
PERIODIC_TEST_BATCH_SIZE="${PERIODIC_TEST_BATCH_SIZE:-8}"
TRAJECTORY_SPACE_TYPE="${TRAJECTORY_SPACE_TYPE:-euclidean}"
TRAJECTORY_RADIUS_THRESHOLD="${TRAJECTORY_RADIUS_THRESHOLD:-2}"
TRAJECTORY_LOSS_FACTOR="${TRAJECTORY_LOSS_FACTOR:-0.1}"

mkdir -p "${OUTPUT_DIR}" "${LOGGING_DIR}" "${RUN_ROOT}/logs"

cd "${CODI_DIR}"
exec torchrun --nnodes 1 --nproc_per_node "${NPROC_PER_NODE}" --master_port "${MASTER_PORT}" train.py \
  --output_dir "${OUTPUT_DIR}" \
  --expt_name "${EXPT_NAME}" \
  --logging_dir "${LOGGING_DIR}" \
  --logging_steps 10 \
  --model_name_or_path "${MODEL_PATH}" \
  --data_name commonsense \
  --seed 11 \
  --model_max_length 512 \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --bf16 \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}" \
  --dataloader_pin_memory True \
  --dataloader_persistent_workers True \
  --dataloader_prefetch_factor 2 \
  --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
  --learning_rate "${LEARNING_RATE}" \
  --max_grad_norm "${MAX_GRAD_NORM}" \
  --use_lora True \
  --lora_r 128 --lora_alpha 32 --lora_init \
  --save_strategy "${SAVE_STRATEGY}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT}" \
  --save_safetensors False \
  --weight_decay 0.1 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --do_train \
  --report_to tensorboard \
  --num_latent 6 \
  --logging_strategy steps \
  --use_prj True \
  --prj_dim 3072 \
  --prj_dropout 0.0 \
  --distill_loss_div_std True \
  --exp_mode False \
  --exp_data_num 200 \
  --remove_eos True \
  --distill_loss_factor 20 \
  --print_ref_model_stats True \
  --max_token_num 200 \
  --use_decoder True \
  --use_trajectory_consistency True \
  --trajectory_space_type "${TRAJECTORY_SPACE_TYPE}" \
  --trajectory_radius_threshold "${TRAJECTORY_RADIUS_THRESHOLD}" \
  --trajectory_loss_factor "${TRAJECTORY_LOSS_FACTOR}" \
  --run_test_on_save False \
  --periodic_test_datasets commonsense \
  --periodic_test_batch_size "${PERIODIC_TEST_BATCH_SIZE}" \
  --gradient_checkpointing "${GRADIENT_CHECKPOINTING}"
