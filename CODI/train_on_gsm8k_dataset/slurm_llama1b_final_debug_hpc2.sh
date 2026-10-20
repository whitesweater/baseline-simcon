#!/bin/bash
#SBATCH --job-name=l1-t6-final-eval
#SBATCH --partition=debug
#SBATCH --account=root
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --array=0-3%2

set -Eeuo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Submit through sbatch." >&2; exit 2; }
ROOT="${CODI_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?}}"
cd "${ROOT}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
exec .venv/bin/python CODI_rebuttal_runs/rebuttal_20260325/llama1b_multiseed_final_eval_hpc2_debug_20261021_v1/launcher/eval_llama1b_final_hpc2_debug.py
