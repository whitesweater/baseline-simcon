#!/usr/bin/env bash
#SBATCH --job-name=simcot-qc-s22
#SBATCH --partition=i64m1tga800u
#SBATCH --account=root
#SBATCH --qos=i64m1tga800u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a800:4
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00

set -Eeuo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Submit through sbatch." >&2; exit 2; }
ROOT="${CODI_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
cd "${ROOT}"
source .venv/bin/activate
export CODI_PROJECT_ROOT="${ROOT}"
export SIMCOT_QUADRATIC_STAGE_TAG="${SIMCOT_QUADRATIC_STAGE_TAG:-llama1b_simcot_quadratic_t6_s22_10ep_hpc2_slurm_20261020_v1}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
STAGE="${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/${SIMCOT_QUADRATIC_STAGE_TAG}"
printf 'job=%s host=%s visible_gpus=%s\n' "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${CUDA_VISIBLE_DEVICES:-unset}"
exec python "${STAGE}/launcher/train_simcot_quadratic.py" --run
