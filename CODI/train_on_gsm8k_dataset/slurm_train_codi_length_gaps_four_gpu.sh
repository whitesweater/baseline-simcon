#!/usr/bin/env bash
#SBATCH --job-name=codi-A-4gpu
#SBATCH --partition=i64m1tga800u
#SBATCH --account=root
#SBATCH --qos=i64m1tga800u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a800:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-3%4

set -Eeuo pipefail
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  ROOT="${CODI_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}}"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
DRY_RUN=0
[[ "${1:-}" != "--dry-run" ]] || DRY_RUN=1
TASK="${SLURM_ARRAY_TASK_ID:-${2:-}}"
if [[ "${DRY_RUN}" == "1" && -z "${TASK}" ]]; then
  for task in {0..3}; do bash "$0" --dry-run "${task}"; done
  exit 0
fi
[[ "${TASK}" =~ ^[0-3]$ ]] || { echo "Expected array task 0..3" >&2; exit 2; }
EXPERIMENTS=(A02 A04 A01 A03)
EXPERIMENT="${EXPERIMENTS[TASK]}"
cd "${ROOT}"
if [[ -f CODI/config.env ]]; then source CODI/config.env; fi
source "${CODI_VENV_PATH:-${ROOT}/.venv/bin/activate}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export HF_HOME="${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/hf_home"
export HF_DATASETS_CACHE="${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/hf_datasets_cache"
export SLURM_LAUNCHER_PATH="${ROOT}/CODI/train_on_gsm8k_dataset/slurm_train_codi_length_gaps_four_gpu.sh"
DRIVER="${ROOT}/CODI/train_on_gsm8k_dataset/train_codi_length_gaps_four_gpu.py"
if [[ "${DRY_RUN}" == "1" ]]; then
  python "${DRIVER}" --experiment "${EXPERIMENT}" --dry-run
  exit 0
fi
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Use sbatch; no training on the login node" >&2; exit 2; }
python - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA runtime unavailable"
assert torch.cuda.device_count() == 4, "Expected exactly four allocated GPUs"
print("Four-GPU allocation verified:", [torch.cuda.get_device_name(i) for i in range(4)])
PY
echo "experiment=${EXPERIMENT} job=${SLURM_JOB_ID} task=${TASK} gpus=4 global_batch=128 epochs=12 seed=11"
python "${DRIVER}" --experiment "${EXPERIMENT}"
