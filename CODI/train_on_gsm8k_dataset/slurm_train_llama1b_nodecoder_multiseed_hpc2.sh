#!/usr/bin/env bash
#SBATCH --job-name=l1-nd-ms-hpc2
#SBATCH --partition=i64m1tga800u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --array=1-3
#SBATCH --time=2-00:00:00
#SBATCH --output=/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/slurm_hpc2/%x_%A_%a.out
#SBATCH --error=/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/slurm_hpc2/%x_%A_%a.err

set -Eeuo pipefail

repo_root="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
cd "${repo_root}"

case "${SLURM_ARRAY_TASK_ID:-}" in
  1) variant=codi; seed=22 ;;
  2) variant=codi_sircl; seed=1 ;;
  3) variant=codi_sircl; seed=22 ;;
  *)
    echo "ERROR: expected SLURM_ARRAY_TASK_ID 1, 2, or 3" >&2
    exit 2
    ;;
esac

if [[ -n "${SLURM_CPUS_PER_TASK:-}" && "${SLURM_CPUS_PER_TASK}" -ne 32 ]]; then
  echo "ERROR: expected 32 CPUs, got ${SLURM_CPUS_PER_TASK}" >&2
  exit 1
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a visible_gpus <<<"${CUDA_VISIBLE_DEVICES}"
  if [[ "${#visible_gpus[@]}" -ne 4 ]]; then
    echo "ERROR: expected four visible GPUs, got ${CUDA_VISIBLE_DEVICES}" >&2
    exit 1
  fi
fi

export CODI_PROJECT_ROOT="${repo_root}"
export CODI_TRAIN_NNODES=1
export CODI_TRAIN_NPROC_PER_NODE=4
export SLURM_LAUNCHER_PATH="${repo_root}/CODI/train_on_gsm8k_dataset/slurm_train_llama1b_nodecoder_multiseed_hpc2.sh"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "[$(date --iso-8601=seconds)] array_task=${SLURM_ARRAY_TASK_ID} variant=${variant} seed=${seed}"
echo "job_id=${SLURM_JOB_ID:-manual} node=${SLURMD_NODENAME:-unknown}"
bash CODI/train_on_gsm8k_dataset/train_llama1b_nodecoder.sh \
  --variant "${variant}" \
  --seed "${seed}"
