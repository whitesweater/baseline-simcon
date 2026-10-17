#!/usr/bin/env bash
#SBATCH --job-name=l1-nd-formal-sweep
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-3
#SBATCH --time=06:00:00
#SBATCH --output=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/slurm_formal_sweeps/%x_%A_%a.out
#SBATCH --error=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/slurm_formal_sweeps/%x_%A_%a.err

set -Eeuo pipefail

baseline_root="${CODI_PROJECT_ROOT:-/data/user/yhao481/proj/baseline}"
case "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}" in
  0) args=(codi 1) ;;
  1) args=(codi_sircl 1) ;;
  2) args=(codi 22 retry1) ;;
  3) args=(codi_sircl 22 retry1) ;;
  *) exit 2 ;;
esac

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PATH="${baseline_root}/.venv/bin:${PATH}"

cd "${baseline_root}"
bash CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_formal_sweep.sh \
  "${args[@]}"
