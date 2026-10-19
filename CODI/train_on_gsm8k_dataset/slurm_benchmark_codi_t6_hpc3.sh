#!/usr/bin/env bash
#SBATCH --job-name=codi6-speed-probe
#SBATCH --partition=acd_u
#SBATCH --account=yhao481
#SBATCH --qos=formal-user
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=200G
#SBATCH --time=00:30:00

set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv/bin/activate
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
exec python CODI/train_on_gsm8k_dataset/benchmark_codi_t6_gpu.py --steps 16
