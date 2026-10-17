#!/usr/bin/env bash
#SBATCH -p emergency_gpu
#SBATCH -J cs_ll1b_sim32
#SBATCH -o logs/slurm_%j_cs_ll1b_sim32.out
#SBATCH -e logs/slurm_%j_cs_ll1b_sim32.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --time=14:00:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI

set -euo pipefail

CODI_DIR="/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI"
ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
SCRIPT_DIR="${CODI_DIR}/scripts"

source "/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI/config.env" || { echo "Error: config.env not found" >&2; exit 1; }
if [[ -f "${ROOT}/CODI/train_on_gsm8k_dataset/env.sh" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT}/CODI/train_on_gsm8k_dataset/env.sh"
fi
if [[ -f "${CODI_VENV_PATH:-}" ]]; then
  # shellcheck disable=SC1090
  source "${CODI_VENV_PATH}"
else
  # shellcheck disable=SC1091
  source "${ROOT}/.venv/bin/activate"
fi

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-${CODI_RUN_ROOT}/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${CODI_RUN_ROOT}/hf_datasets_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128}"

RUN_ROOT="${RUN_ROOT:-${CODI_RUN_ROOT}/commonsense_llama1b_simcot_latent_budget_v1}"
EXPT_NAME="${EXPT_NAME:-commonsense_llama1b_simcot_latent32_bs128_notraj_r01}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/outputs/${EXPT_NAME}}"
LOGGING_DIR="${LOGGING_DIR:-${RUN_ROOT}/tensorboard/${EXPT_NAME}}"
RESULT_DIR="${RESULT_DIR:-${RUN_ROOT}/results/${EXPT_NAME}}"
MODEL_PATH="${MODEL_PATH:-${CODI_LLAMA1B_PATH}}"

mkdir -p "${OUTPUT_DIR}" "${LOGGING_DIR}" "${RESULT_DIR}" "${RUN_ROOT}/logs" logs

echo "[run] job=${SLURM_JOB_ID:-local} partition=${SLURM_JOB_PARTITION:-local} host=$(hostname)"
echo "[run] expt=${EXPT_NAME} output=${OUTPUT_DIR} result=${RESULT_DIR}"
echo "[run] latent=32 bs=32 grad_accum=4 effective_bs=128 use_trajectory_consistency=False"

cd "${CODI_DIR}"
exec python train.py \
  --output_dir "${OUTPUT_DIR}" \
  --expt_name "${EXPT_NAME}" \
  --logging_dir "${LOGGING_DIR}" \
  --logging_steps 10 \
  --model_name_or_path "${MODEL_PATH}" \
  --data_name commonsense \
  --seed 11 \
  --model_max_length 512 \
  --per_device_train_batch_size 32 \
  --gradient_accumulation_steps 4 \
  --bf16 \
  --dataloader_num_workers 4 \
  --dataloader_pin_memory True \
  --dataloader_persistent_workers True \
  --dataloader_prefetch_factor 2 \
  --num_train_epochs 10 \
  --learning_rate 8e-4 \
  --max_grad_norm 2.0 \
  --use_lora True \
  --lora_r 128 \
  --lora_alpha 32 \
  --lora_init \
  --save_strategy epoch \
  --save_total_limit 20 \
  --save_safetensors False \
  --weight_decay 0.1 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --do_train \
  --report_to tensorboard \
  --num_latent 32 \
  --logging_strategy steps \
  --use_prj True \
  --prj_dim 2048 \
  --prj_dropout 0.0 \
  --distill_loss_div_std True \
  --exp_mode False \
  --exp_data_num 200 \
  --remove_eos True \
  --distill_loss_factor 20 \
  --print_ref_model_stats False \
  --max_token_num 200 \
  --use_decoder True \
  --use_trajectory_consistency False \
  --run_test_on_save True \
  --periodic_test_datasets commonsense \
  --periodic_test_result_dir "${RESULT_DIR}" \
  --periodic_test_batch_size 8
