#!/usr/bin/env bash
#SBATCH -p i64m1tga800ue
#SBATCH -J coco_sircl_train
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_train.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_train.err
#SBATCH -N 1
#SBATCH -n 16
#SBATCH --gres=gpu:4
#SBATCH --mem=300G
#SBATCH --time=7-00:00:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/Coconut

set -euo pipefail
: "${CONFIG_PATH:?submit with CONFIG_PATH=/absolute/path/to/config.yaml}"

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724"
source "${REPO_ROOT}/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/job_manifests"
sha256sum "${CONFIG_PATH}" \
  > "${RUN_ROOT}/job_manifests/${SLURM_JOB_ID}.config.sha256"
scontrol show job "${SLURM_JOB_ID}" \
  > "${RUN_ROOT}/job_manifests/${SLURM_JOB_ID}.slurm.txt"

exec torchrun --nnodes 1 --nproc_per_node 4 \
  run.py "${CONFIG_PATH}"
