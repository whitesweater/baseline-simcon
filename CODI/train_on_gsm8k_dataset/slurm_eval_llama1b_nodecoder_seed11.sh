#!/usr/bin/env bash
#SBATCH --job-name=l1-nd-s11-eval
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --array=0-1
#SBATCH --time=12:00:00
#SBATCH --output=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/seed11_eval_%A_%a.out
#SBATCH --error=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/seed11_eval_%A_%a.err

set -Eeuo pipefail

repo_root="/data/user/yhao481/proj/baseline"
cd "${repo_root}"

case "${SLURM_ARRAY_TASK_ID:-}" in
  0) variant=codi ;;
  1) variant=codi_sircl ;;
  *)
    echo "ERROR: expected SLURM_ARRAY_TASK_ID 0 or 1" >&2
    exit 2
    ;;
esac

if [[ -n "${SLURM_CPUS_PER_TASK:-}" && "${SLURM_CPUS_PER_TASK}" -ne 8 ]]; then
  echo "ERROR: expected 8 CPUs, got ${SLURM_CPUS_PER_TASK}" >&2
  exit 1
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a visible_gpus <<<"${CUDA_VISIBLE_DEVICES}"
  if [[ "${#visible_gpus[@]}" -ne 1 ]]; then
    echo "ERROR: expected one visible GPU, got ${CUDA_VISIBLE_DEVICES}" >&2
    exit 1
  fi
fi

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "[$(date --iso-8601=seconds)] variant=${variant} seed=11"
echo "job_id=${SLURM_JOB_ID:-manual} node=${SLURMD_NODENAME:-unknown}"
bash CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_seed11.sh \
  --variant "${variant}"
