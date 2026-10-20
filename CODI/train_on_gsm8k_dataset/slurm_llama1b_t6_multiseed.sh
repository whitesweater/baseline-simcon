#!/usr/bin/env bash
#SBATCH --job-name=llama1b-t6-ms
#SBATCH --partition=acd_u
#SBATCH --account=yhao481
#SBATCH --qos=formal-user
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-7%4

set -Eeuo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Submit with sbatch.' >&2; exit 2; }
ROOT="${CODI_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
TAG="${LLAMA1B_T6_STAGE_TAG:-llama1b_gsm8k_t6_12ep_two_seeds_20261020_v1}"
[[ "${TAG}" =~ ^[A-Za-z0-9._-]+$ ]] || exit 2
[[ "${SLURM_ARRAY_TASK_ID:?}" =~ ^[0-7]$ ]] || exit 2
OFFSET="${LLAMA1B_T6_TASK_OFFSET:-0}"
[[ "${OFFSET}" == "0" || "${OFFSET}" == "4" ]] || exit 2
TASK=$((SLURM_ARRAY_TASK_ID + OFFSET))
[[ "${TASK}" =~ ^[0-7]$ ]] || exit 2
cd "${ROOT}"
source .venv/bin/activate
export CODI_PROJECT_ROOT="${ROOT}" LLAMA1B_T6_STAGE_TAG="${TAG}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
exec python "CODI_rebuttal_runs/rebuttal_20260325/${TAG}/launcher/train_llama1b_t6_multiseed.py" --task "${TASK}"
