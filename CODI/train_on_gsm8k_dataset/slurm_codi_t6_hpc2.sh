#!/usr/bin/env bash
#SBATCH --job-name=codi-t6-hpc2
#SBATCH --partition=i64m1tga800u
#SBATCH --account=root
#SBATCH --qos=i64m1tga800u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a800:4
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-5%4

set -Eeuo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Submit through sbatch.' >&2; exit 2; }
TASK="${SLURM_ARRAY_TASK_ID:?}"
ROOT="${CODI_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
cd "${ROOT}"
source .venv/bin/activate
export CODI_T6_STAGE_TAG=codi_qwen06b_llama3b_t6_hpc2_queue_20261019_v1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
exec python CODI/train_on_gsm8k_dataset/train_codi_t6_hpc3.py --task "${TASK}"
