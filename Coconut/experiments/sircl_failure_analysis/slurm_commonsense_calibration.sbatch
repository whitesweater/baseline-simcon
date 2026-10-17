#!/usr/bin/env bash
#SBATCH -p debug
#SBATCH -J coco_cs_cal
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_cs_calibration.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_cs_calibration.err
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/Coconut

set -euo pipefail

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724"
CONFIG_ROOT="${RUN_ROOT}/configs/smoke/commonsense"
source "${REPO_ROOT}/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=offline

torchrun --nnodes 1 --nproc_per_node 2 --master_port 29614 \
  run.py "${CONFIG_ROOT}/cot.yaml"
test -s "${RUN_ROOT}/checkpoints/smoke/commonsense/cot_parent/checkpoint_1"
exec torchrun --nnodes 1 --nproc_per_node 2 --master_port 29615 \
  run.py "${CONFIG_ROOT}/calibration_probe.yaml"
