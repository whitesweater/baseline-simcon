#!/usr/bin/env bash
#SBATCH -p emergency_gpu
#SBATCH -J eval_csimcot
#SBATCH -o logs/slurm_%j_eval_csimcot.out
#SBATCH -e logs/slurm_%j_eval_csimcot.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI

set -euo pipefail

LATENT="${1:?latent token count required, e.g. 16 or 32}"
CKPT_DIR="${2:?checkpoint/final model dir required}"
RESULT_DIR="${3:?result dir required}"
BATCH_SIZE="${BATCH_SIZE:-8}"

ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
CODI_DIR="${ROOT}/CODI"
source "${CODI_DIR}/config.env"
if [[ -f "${CODI_VENV_PATH:-}" ]]; then
  source "${CODI_VENV_PATH}"
else
  source "${ROOT}/.venv/bin/activate"
fi

# 离线优先，避免无效代理反复 retry；数据/模型都已本地缓存
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy || true
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128}"
export HF_HOME="${HF_HOME:-${CODI_RUN_ROOT}/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${CODI_RUN_ROOT}/multimodel_gsm8k_math500_aime_v1/hf_datasets_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
mkdir -p "${RESULT_DIR}" logs

echo "[eval] job=${SLURM_JOB_ID:-local} host=$(hostname) latent=${LATENT}"
echo "[eval] ckpt=${CKPT_DIR}"
echo "[eval] result=${RESULT_DIR} batch=${BATCH_SIZE}"
nvidia-smi || true

cd "${CODI_DIR}"
python test_multi_dataset.py \
  --model_name_or_path "${CODI_LLAMA1B_PATH}" \
  --ckpt_dir "${CKPT_DIR}" \
  --datasets "commonsense" \
  --num_runs 1 \
  --result_dir "${RESULT_DIR}" \
  --save_latents False \
  --seed 11 \
  --model_max_length 512 \
  --bf16 \
  --lora_r 128 --lora_alpha 32 --lora_init \
  --batch_size "${BATCH_SIZE}" \
  --greedy True \
  --num_latent "${LATENT}" \
  --use_prj True \
  --prj_dim 2048 \
  --prj_no_ln False \
  --prj_dropout 0.0 \
  --inf_latent_iterations "${LATENT}" \
  --remove_eos True \
  --use_lora True
