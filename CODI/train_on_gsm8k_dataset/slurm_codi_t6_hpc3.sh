#!/usr/bin/env bash
#SBATCH --job-name=codi-t6
#SBATCH --partition=acd_u
#SBATCH --account=yhao481
#SBATCH --qos=formal-user
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00

set -Eeuo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Submit with sbatch; GPU work must not run on a login node.' >&2; exit 2; }
TASK="${1:?Task index 0..5 is required}"
[[ "${TASK}" =~ ^[0-5]$ ]] || exit 2
ROOT="${CODI_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
cd "${ROOT}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
exec python CODI/train_on_gsm8k_dataset/train_codi_t6_hpc3.py --task "${TASK}"
