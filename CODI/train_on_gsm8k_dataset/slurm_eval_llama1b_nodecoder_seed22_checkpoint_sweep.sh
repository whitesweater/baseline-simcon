#!/usr/bin/env bash
#SBATCH --job-name=l1-nd-s22-sweep
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-1
#SBATCH --time=04:00:00

set -Eeuo pipefail
BASELINE_ROOT="${CODI_PROJECT_ROOT:-/data/user/yhao481/proj/baseline}"
case "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}" in
  0) variant=codi ;;
  1) variant=codi_sircl ;;
  *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
cd "${BASELINE_ROOT}"
bash CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_seed22_checkpoint_sweep.sh \
  "${variant}"
