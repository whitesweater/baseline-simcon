#!/usr/bin/env bash
#SBATCH --job-name=l1-nd-s22-r1
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --array=0-1
#SBATCH --time=48:00:00

set -Eeuo pipefail

BASELINE_ROOT="${CODI_PROJECT_ROOT:-/data/user/yhao481/proj/baseline}"
case "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}" in
  0) variant=codi ;;
  1) variant=codi_sircl ;;
  *) echo "invalid array task" >&2; exit 2 ;;
esac

export CODI_TRAIN_NNODES=1
export CODI_TRAIN_NPROC_PER_NODE=4
export CODI_NODECODER_ATTEMPT_SUFFIX=retry1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PATH="${BASELINE_ROOT}/.venv/bin:${PATH}"

cd "${BASELINE_ROOT}"
bash CODI/train_on_gsm8k_dataset/train_llama1b_nodecoder.sh \
  --variant "${variant}" --seed 22
