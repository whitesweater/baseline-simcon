#!/usr/bin/env bash
#SBATCH --job-name=l1-nd-svamp-fix
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-3
#SBATCH --time=02:00:00

set -Eeuo pipefail

BASELINE_ROOT="${CODI_PROJECT_ROOT:-/data/user/yhao481/proj/baseline}"
task="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
case "${task}" in
  0) variant=codi; seed=1 ;;
  1) variant=codi; seed=22 ;;
  2) variant=codi_sircl; seed=1 ;;
  3) variant=codi_sircl; seed=22 ;;
  *) echo "invalid array task: ${task}" >&2; exit 2 ;;
esac

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
cd "${BASELINE_ROOT}"
bash CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_missing_svamp.sh \
  "${variant}" "${seed}"
