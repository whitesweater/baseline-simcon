#!/usr/bin/env bash
#SBATCH --job-name=codi-A-lengths
#SBATCH --partition=i64m1tga800u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-7%8

set -Eeuo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_ROOT="${CODI_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}}"
else
  SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SOURCE_DIR}/../.." && pwd)"
fi
SCRIPT_DIR="${REPO_ROOT}/CODI/train_on_gsm8k_dataset"
DRY_RUN=0
[[ "${1:-}" != "--dry-run" ]] || DRY_RUN=1
TASK="${SLURM_ARRAY_TASK_ID:-${2:-}}"
if [[ "${DRY_RUN}" == "1" && -z "${TASK}" ]]; then
  for task in {0..7}; do bash "$0" --dry-run "${task}"; done
  exit 0
fi
[[ "${TASK}" =~ ^[0-7]$ ]] || { echo "Expected array task 0..7" >&2; exit 2; }
EXPERIMENTS=(A05 A06 A07 A08 A01 A02 A03 A04)
EXPERIMENT="${EXPERIMENTS[TASK]}"
export CODI_A_STAGE_TAG="${CODI_A_STAGE_TAG:-length_gap_A_12ep_seed11_2gpu_20261018_v1}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MASTER_PORT="$((24000 + ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}} % 10000 + TASK * 10))"
export SLURM_LAUNCHER_PATH="${SCRIPT_DIR}/slurm_train_llama1b_codi_length_gaps.sh"
cd "${REPO_ROOT}"

if [[ "${DRY_RUN}" == "1" ]]; then
  bash "${SCRIPT_DIR}/train_llama1b_nodecoder.sh" --experiment "${EXPERIMENT}" --dry-run
  exit 0
fi
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Use sbatch; no training on the login node" >&2; exit 2; }
source "${REPO_ROOT}/CODI/config.env"
source "${CODI_VENV_PATH:-${REPO_ROOT}/.venv/bin/activate}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python - <<'PY'
import torch

if torch.cuda.device_count() != 2:
    raise SystemExit("Expected exactly two allocated GPUs")
print("Verified two GPUs:", [torch.cuda.get_device_name(i) for i in range(2)])
PY

echo "task=${TASK} experiment=${EXPERIMENT} gpus=2 global_batch=128 epochs=12 seed=11"
# Both phases use this same two-GPU allocation. A failed smoke prevents the
# formal phase for this configuration; the eight jobs never exceed 16 GPUs.
bash "${SCRIPT_DIR}/train_llama1b_nodecoder.sh" --experiment "${EXPERIMENT}" --smoke
bash "${SCRIPT_DIR}/train_llama1b_nodecoder.sh" --experiment "${EXPERIMENT}"
