#!/usr/bin/env bash
#SBATCH --job-name=l1-nd-r1-eval
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/slurm_retry1_eval/%x_%j.out
#SBATCH --error=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/slurm_retry1_eval/%x_%j.err

set -Eeuo pipefail

variant="${1:?usage: sbatch $0 codi|codi_sircl}"
baseline_root="${CODI_PROJECT_ROOT:-/data/user/yhao481/proj/baseline}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PATH="${baseline_root}/.venv/bin:${PATH}"

cd "${baseline_root}"
bash CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_retry1_final.sh \
  "${variant}"
