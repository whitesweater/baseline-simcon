#!/usr/bin/env bash
#SBATCH --job-name=l1-nd-qc-s22
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/slurm_quadratic/%x_%j.out
#SBATCH --error=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/logs/slurm_quadratic/%x_%j.err

set -Eeuo pipefail

BASELINE_ROOT="${CODI_PROJECT_ROOT:-/data/user/yhao481/proj/baseline}"

export CODI_TRAIN_NNODES=1
export CODI_TRAIN_NPROC_PER_NODE=4
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PATH="${BASELINE_ROOT}/.venv/bin:${PATH}"
export MASTER_PORT=23322
export SLURM_LAUNCHER_PATH="${BASELINE_ROOT}/CODI/train_on_gsm8k_dataset/slurm_train_llama1b_nodecoder_quadratic_seed22.sh"

gpu_inventory="$(
  nvidia-smi \
    --query-gpu=index,uuid,memory.used,memory.free \
    --format=csv,noheader,nounits
)"
echo "GPU preflight (index, uuid, used MiB, free MiB):"
printf '%s\n' "${gpu_inventory}"
gpu_count="$(awk 'NF {count++} END {print count+0}' <<<"${gpu_inventory}")"
min_free_mib="$(
  awk -F',' '
    {
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", $4)
      if (NR == 1 || $4 < min_free) min_free = $4
    }
    END {print min_free+0}
  ' <<<"${gpu_inventory}"
)"
if [[ "${gpu_count}" -ne 4 || "${min_free_mib}" -lt 60000 ]]; then
  echo "ERROR: GPU preflight failed: expected 4 visible GPUs with at least" \
       "60000 MiB free each; count=${gpu_count}, min_free=${min_free_mib}" >&2
  exit 75
fi

cd "${BASELINE_ROOT}"
bash CODI/train_on_gsm8k_dataset/train_llama1b_nodecoder.sh \
  --variant codi_quadratic \
  --seed 22
