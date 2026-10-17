#!/bin/bash
#SBATCH --job-name=sircl-preproj
#SBATCH --partition=i64m1tga800u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/reviewer_k9mk_preprojection_radius_20260804/full_%A_%a.out
#SBATCH --error=/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/reviewer_k9mk_preprojection_radius_20260804/full_%A_%a.err

set -euo pipefail

ROOT=/hpc2hdd/home/yhao481/jhupload/proj/baseline
CODI_DIR="${ROOT}/CODI"
STAGE_ROOT="${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
RUN_ROOT="${STAGE_ROOT}/results/reviewer_k9mk_preprojection_radius_20260804"
CKPT_ROOT=/hpc2hdd/home/yhao481/baidu/downloads/checkpoints/CODI/final_use_model_codi_sim_sircl
DATA_JSON="${STAGE_ROOT}/hf_datasets_cache/zen-E___gsm8k-aug_raw/gsm8k_test.json"
MODEL_PATH=/hpc2hdd/home/yhao481/jhupload/cache/Models/Llama-3.2-1B-Instruct

MODELS=(codi codi_sircl simcon simcon_sircl)
USE_DECODER=(0 0 1 1)
INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
MODEL="${MODELS[$INDEX]}"

mkdir -p "${RUN_ROOT}/${MODEL}"
cd "${CODI_DIR}"
source "${ROOT}/.venv/bin/activate"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

DECODER_FLAG=()
if [[ "${USE_DECODER[$INDEX]}" == "1" ]]; then
  DECODER_FLAG=(--use-decoder)
fi

python scripts/measure_sircl_preprojection.py \
  --model-label "${MODEL}" \
  --model-name-or-path "${MODEL_PATH}" \
  --ckpt-dir "${CKPT_ROOT}/${MODEL}" \
  --dataset-json "${DATA_JSON}" \
  --probe-output-dir "${RUN_ROOT}/${MODEL}" \
  "${DECODER_FLAG[@]}" \
  --batch-size "${BATCH_SIZE:-64}" \
  --expected-source-samples 1319 \
  --num-latent 6 \
  --radius 2 \
  --deltas 0.25 0.5 1 2
