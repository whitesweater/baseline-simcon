#!/usr/bin/env bash
#SBATCH --job-name=llama1b-nodecoder-ms
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --array=0-3
#SBATCH --time=48:00:00

set -Eeuo pipefail

BASELINE_ROOT="${CODI_PROJECT_ROOT:-/data/user/yhao481/proj/baseline}"
SCRIPT_DIR="${BASELINE_ROOT}/CODI/train_on_gsm8k_dataset"
CODI_DIR="${BASELINE_ROOT}/CODI"
STAGE_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
TRAIN_LAUNCHER="${SCRIPT_DIR}/train_llama1b_nodecoder.sh"
SUBMIT_LAUNCHER="${SCRIPT_DIR}/slurm_train_llama1b_nodecoder_multiseed.sh"

DRY_RUN=0
WORKER_MODE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --worker)
      WORKER_MODE=1
      shift
      ;;
    -h|--help)
      cat <<EOF
Usage:
  bash $0                 Submit the four-task Slurm array.
  bash $0 --dry-run       Print and validate all four task commands.

Array mapping:
  0: CODI seed 1       (10 epochs)
  1: CODI seed 22      (10 epochs)
  2: CODI+SIRCL seed 1 (12 epochs)
  3: CODI+SIRCL seed 22 (12 epochs)
EOF
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      exit 2
      ;;
  esac
done

variant_for_task() {
  case "$1" in
    0|1) printf '%s\n' codi ;;
    2|3) printf '%s\n' codi_sircl ;;
    *) echo "ERROR: array task must be 0..3, got $1" >&2; return 2 ;;
  esac
}

seed_for_task() {
  case "$1" in
    0|2) printf '%s\n' 1 ;;
    1|3) printf '%s\n' 22 ;;
    *) echo "ERROR: array task must be 0..3, got $1" >&2; return 2 ;;
  esac
}

if [[ "${DRY_RUN}" == "1" ]]; then
  for task_id in 0 1 2 3; do
    variant="$(variant_for_task "${task_id}")"
    seed="$(seed_for_task "${task_id}")"
    echo "=================================================================="
    echo "[array task ${task_id}] variant=${variant} seed=${seed}"
    bash "${TRAIN_LAUNCHER}" --variant "${variant}" --seed "${seed}" --dry-run
  done
  exit 0
fi

if [[ "${WORKER_MODE}" == "0" && -z "${SLURM_JOB_ID:-}" ]]; then
  mkdir -p "${STAGE_ROOT}/logs/slurm" "${STAGE_ROOT}/submissions"
  submission_stamp="$(date +%Y%m%dT%H%M%S)"
  submit_cmd=(
    sbatch
    --output="${STAGE_ROOT}/logs/slurm/%x_%A_%a.out"
    --error="${STAGE_ROOT}/logs/slurm/%x_%A_%a.err"
    "${SUBMIT_LAUNCHER}"
    --worker
  )
  {
    printf '%q ' "${submit_cmd[@]}"
    printf '\n'
  } | tee "${STAGE_ROOT}/submissions/${submission_stamp}_sbatch_command.sh"
  "${submit_cmd[@]}" | tee "${STAGE_ROOT}/submissions/${submission_stamp}_sbatch_result.txt"
  exit 0
fi

task_id="${SLURM_ARRAY_TASK_ID:-}"
if [[ -z "${task_id}" ]]; then
  echo "ERROR: worker mode requires SLURM_ARRAY_TASK_ID" >&2
  exit 2
fi
variant="$(variant_for_task "${task_id}")"
seed="$(seed_for_task "${task_id}")"

# Slurm requests exactly four GPUs and 32 CPUs per array task. Assert scheduler
# metadata when the cluster exposes it; CUDA_VISIBLE_DEVICES is the portable
# runtime check for the allocated GPU count.
if [[ -n "${SLURM_CPUS_PER_TASK:-}" && "${SLURM_CPUS_PER_TASK}" -ne 32 ]]; then
  echo "ERROR: expected 32 CPUs, got SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}" >&2
  exit 1
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a visible_gpus <<< "${CUDA_VISIBLE_DEVICES}"
  if [[ "${#visible_gpus[@]}" -ne 4 ]]; then
    echo "ERROR: expected 4 visible GPUs, got CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
    exit 1
  fi
fi

export CODI_TRAIN_NNODES=1
export CODI_TRAIN_NPROC_PER_NODE=4
export SLURM_LAUNCHER_PATH="${SUBMIT_LAUNCHER}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "[$(date --iso-8601=seconds)] array_task=${task_id} variant=${variant} seed=${seed}"
bash "${TRAIN_LAUNCHER}" --variant "${variant}" --seed "${seed}"
