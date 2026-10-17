#!/usr/bin/env bash
#SBATCH --job-name=l1-lengths-12ep
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-11%2

set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_ROOT="${CODI_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}}"
else
  SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SOURCE_DIR}/../.." && pwd)"
fi
SCRIPT_DIR="${REPO_ROOT}/CODI/train_on_gsm8k_dataset"
MODE=formal
DRY_RUN=0
TASK_ID="${SLURM_ARRAY_TASK_ID:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    formal|smoke) MODE="$1"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --task)
      [[ $# -ge 2 ]] || { echo "--task requires 0..11" >&2; exit 2; }
      TASK_ID="$2"; shift 2 ;;
    *) echo "Usage: $0 [formal|smoke] [--dry-run] [--task 0..11]" >&2; exit 2 ;;
  esac
done

if [[ -z "${TASK_ID}" && "${DRY_RUN}" == "1" ]]; then
  for task in {0..11}; do
    bash "$0" "${MODE}" --task "${task}" --dry-run
  done
  exit 0
fi
if [[ "${DRY_RUN}" != "1" && -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Submit with sbatch; this worker must not train on a login node." >&2
  exit 2
fi
[[ "${TASK_ID}" =~ ^([0-9]|1[01])$ ]] || { echo "Expected task id 0..11" >&2; exit 2; }
SEEDS=(1 11 22)
SEED="${SEEDS[TASK_ID % 3]}"
TOKENS="$((TASK_ID < 6 ? 16 : 32))"
if (( TASK_ID / 3 % 2 == 0 )); then
  METHOD=simcon
else
  METHOD=simcon_sircl
fi

if [[ -f "${REPO_ROOT}/CODI/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/CODI/config.env"
fi
export CODI_MULTIMODEL_TAG="${CODI_LENGTH_STAGE_TAG:-llama1b_gsm8k_latent_lengths_12ep_multiseed_20261017_v1}"
if [[ "${MODE}" == "smoke" ]]; then
  export CODI_MULTIMODEL_TAG="${CODI_MULTIMODEL_TAG}_smoke"
fi
export CODI_SEED="${SEED}"
export CODI_NUM_EPOCHS=12
export CODI_TRAIN_NNODES=1
export CODI_TRAIN_NPROC_PER_NODE=4
export CODI_TARGET_NPROC_PER_NODE=4
export CODI_PER_DEVICE_BATCH=32
export CODI_GRAD_ACC=1
export CODI_PREPARE_ASSETS=0
export CODI_POST_TRAIN_EVAL=1
export CODI_POST_TRAIN_DATASETS="gsm8k svamp gsm-hard asdiv"
export CODI_SAVE_STRATEGY=epoch
export CODI_SAVE_TOTAL_LIMIT=2
export CODI_EVAL_BATCH_SIZE=16
export CODI_SIRCL_SPACE_TYPE=euclidean
export CODI_SIRCL_RADIUS_THRESHOLD="$((TOKENS == 16 ? 6 : 10))"
export CODI_SIRCL_LOSS_FACTOR=0.05
export CODI_EXPT_SUFFIX=""
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
# Reuse the canonical model path so the existing tokenized cache key matches.
export CODI_MM_LLAMA1B_PATH="${CODI_LENGTH_MODEL_PATH:-${CODI_RUN_ROOT:-${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325}/multimodel_gsm8k_math500_aime_v1/models/Llama-3.2-1B-Instruct}"
export MASTER_PORT="$((24000 + ${SLURM_JOB_ID:-0} % 10000 + TASK_ID))"
export CODI_SIRCL_MASTER_PORT="${MASTER_PORT}"

args=(--num-latent "${TOKENS}" --variant "${METHOD}" --epochs 12 --per-device-batch 32 --grad-acc 1)
if [[ "${MODE}" == "smoke" ]]; then
  export CODI_SAVE_TOTAL_LIMIT=1
  export CODI_POST_TRAIN_DATASETS=gsm8k
  export CODI_EVAL_BATCH_SIZE=4
  args+=(--max-steps 2)
fi
if [[ "${DRY_RUN}" == "1" ]]; then
  args+=(--dry-run)
else
  checkpoint_root="${CODI_RUN_ROOT}/${CODI_MULTIMODEL_TAG}/outputs/${CODI_MULTIMODEL_TAG}_gsm8k_llama1b_${METHOD}_latent${TOKENS}/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_${SEED}"
  if [[ -e "${checkpoint_root}" && -z "${CODI_RESUME_FROM_CHECKPOINT:-}" ]]; then
    echo "Run already exists: ${checkpoint_root}; choose an explicit resume policy." >&2
    exit 2
  fi
fi
echo "mode=${MODE} task=${TASK_ID} method=${METHOD} tokens=${TOKENS} seed=${SEED} epochs=12 global_batch=128"
cd "${REPO_ROOT}"
bash "${SCRIPT_DIR}/train_llama1b.sh" "${args[@]}"
