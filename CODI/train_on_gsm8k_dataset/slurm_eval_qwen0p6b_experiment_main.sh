#!/bin/bash
#SBATCH -p i64m1tga800u
#SBATCH -J qwen0p6b_eval
#SBATCH -o logs/slurm_%j_qwen0p6b_eval.out
#SBATCH -e logs/slurm_%j_qwen0p6b_eval.err
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI

set -euo pipefail

EXPT_NAME="${1:-}"
RADIUS_THRESHOLD="${2:-4}"

if [[ -z "${EXPT_NAME}" ]]; then
  echo "Usage: $0 <experiment_name> [radius_threshold]"
  exit 1
fi

echo "=========================================="
echo "Job ID       : ${SLURM_JOB_ID:-manual}"
echo "Job Name     : ${SLURM_JOB_NAME:-qwen0p6b_eval}"
echo "Partition    : ${SLURM_JOB_PARTITION:-i64m1tga800u}"
echo "Node         : ${SLURM_NODELIST:-local-shell}"
echo "GPUs         : ${SLURM_GPUS_ON_NODE:-1}"
echo "Start Time   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Experiment   : ${EXPT_NAME}"
echo "Radius thr   : ${RADIUS_THRESHOLD}"
echo "=========================================="

CODI_DIR="/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI"
SCRIPT_DIR="${CODI_DIR}/train_on_gsm8k_dataset"

mkdir -p "${CODI_DIR}/logs"

# shellcheck disable=SC1091
source "${CODI_DIR}/config.env"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"
# shellcheck disable=SC1091
source "${CODI_VENV_PATH}"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export CODI_GSM8K_AUG_CACHE_DIR="${CODI_MULTIMODEL_HF_DATASETS_CACHE}"

MODEL_PATH="${CODI_QWEN3_0P6B_PATH}"
MODEL_NAME="${MODEL_PATH##*/}"
CHECKPOINT_ROOT="${CODI_SAVE_DIR}/qwen3_0p6b/${EXPT_NAME}/${MODEL_NAME}/ep_10/lr_0.0008/seed_11"
DEBUG_SHARD_ROOT="${CODI_RESULT_DIR}/checkpoint_sweeps_debug_shards/${EXPT_NAME}/${MODEL_NAME}/ep_10/lr_0.0008/seed_11"
MAIN_SHARD_ROOT="${CODI_RESULT_DIR}/checkpoint_sweeps_main_shards/${EXPT_NAME}/${MODEL_NAME}/ep_10/lr_0.0008/seed_11"
MAIN_RESULT_DIR="${CODI_RESULT_DIR}/checkpoint_sweeps_main/${EXPT_NAME}/${MODEL_NAME}/ep_10/lr_0.0008/seed_11"
EVAL_DATASETS="${CODI_POST_TRAIN_DATASETS:-gsm8k math500 aime svamp gsm-hard asdiv}"
EVAL_BATCH_SIZE="${CODI_MAIN_EVAL_BATCH_SIZE:-32}"
MODEL_MAX_LENGTH=512
PRJ_DIM=1024
NUM_LATENT=6

if [[ ! -d "${CHECKPOINT_ROOT}" ]]; then
  echo "Checkpoint root does not exist: ${CHECKPOINT_ROOT}"
  exit 1
fi

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model path is not ready: ${MODEL_PATH}"
  exit 1
fi

mkdir -p "${MAIN_SHARD_ROOT}"

mapfile -t CHECKPOINT_DIRS < <(
  find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | while read -r ckpt_dir; do
    if [[ -f "${ckpt_dir}/trainer_state.json" ]] && { [[ -f "${ckpt_dir}/model.safetensors" ]] || [[ -f "${ckpt_dir}/pytorch_model.bin" ]]; }; then
      printf '%s\n' "${ckpt_dir}"
    fi
  done
)

if [[ ${#CHECKPOINT_DIRS[@]} -eq 0 ]]; then
  echo "No ready checkpoint-* directories found under: ${CHECKPOINT_ROOT}"
  exit 1
fi

echo "Checkpoint root : ${CHECKPOINT_ROOT}"
echo "Checkpoint cnt  : ${#CHECKPOINT_DIRS[@]}"
echo "Main shard root : ${MAIN_SHARD_ROOT}"
echo "Main result dir : ${MAIN_RESULT_DIR}"
echo "Debug shard root: ${DEBUG_SHARD_ROOT}"
echo "Datasets        : ${EVAL_DATASETS}"
echo "Batch size      : ${EVAL_BATCH_SIZE}"

pushd "${CODI_DIR}" >/dev/null
for CKPT_DIR in "${CHECKPOINT_DIRS[@]}"; do
  CKPT_NAME="$(basename "${CKPT_DIR}")"
  MAIN_SHARD_DIR="${MAIN_SHARD_ROOT}/${CKPT_NAME}"
  DEBUG_SHARD_DIR="${DEBUG_SHARD_ROOT}/${CKPT_NAME}"

  if [[ -f "${MAIN_SHARD_DIR}/summary/all_results.csv" ]]; then
    echo "[skip] main shard already complete: ${MAIN_SHARD_DIR}"
    continue
  fi

  if [[ -f "${DEBUG_SHARD_DIR}/summary/all_results.csv" ]]; then
    echo "[copy] reusing completed debug shard: ${DEBUG_SHARD_DIR}"
    rm -rf "${MAIN_SHARD_DIR}"
    mkdir -p "$(dirname "${MAIN_SHARD_DIR}")"
    cp -a "${DEBUG_SHARD_DIR}" "${MAIN_SHARD_DIR}"
    continue
  fi

  rm -rf "${MAIN_SHARD_DIR}"
  mkdir -p "${MAIN_SHARD_DIR}"

  echo "------------------------------------------"
  echo "Evaluating ${CKPT_NAME}"
  echo "Result shard : ${MAIN_SHARD_DIR}"
  echo "------------------------------------------"

  python "${CODI_DIR}/test_multi_dataset.py" \
    --model_name_or_path "${MODEL_PATH}" \
    --ckpt_dir "${CKPT_DIR}" \
    --datasets "${EVAL_DATASETS}" \
    --num_runs 1 \
    --result_dir "${MAIN_SHARD_DIR}" \
    --seed 11 \
    --model_max_length "${MODEL_MAX_LENGTH}" \
    --bf16 \
    --lora_r 128 \
    --lora_alpha 32 \
    --lora_init \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --greedy True \
    --num_latent "${NUM_LATENT}" \
    --use_prj True \
    --prj_dim "${PRJ_DIM}" \
    --prj_no_ln False \
    --prj_dropout 0.0 \
    --inf_latent_iterations 6 \
    --remove_eos True \
    --use_lora True \
    --use_decoder True \
    --trajectory_space_type euclidean \
    --trajectory_radius_threshold "${RADIUS_THRESHOLD}" \
    --save_latents False
done
popd >/dev/null

bash "${SCRIPT_DIR}/slurm_debug_merge_llama1b_geodesic_sweep.sh" \
  "${MAIN_SHARD_ROOT}" \
  "${MAIN_RESULT_DIR}"

echo "=========================================="
echo "End Time     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
