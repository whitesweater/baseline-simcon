#!/bin/bash
#SBATCH -J l1_ms
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/llama1b_multiseed/slurm_%A_%a.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/llama1b_multiseed/slurm_%A_%a.err
#SBATCH -N 1
#SBATCH -n 8
# Match the existing four-GPU LLaMA-1B formal launcher.
#SBATCH --mem=200G

set -euo pipefail

MODE="${1:-formal}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-${2:-}}"
case "${TASK_ID}" in
  0) SEED=22; METHOD=simcon ;;
  1) SEED=22; METHOD=simcon_sircl ;;
  2) SEED=1; METHOD=simcon ;;
  3) SEED=1; METHOD=simcon_sircl ;;
  *) echo "Expected task id 0..3, got: ${TASK_ID:-<empty>}"; exit 2 ;;
esac

ROOT="${CODI_PROJECT_ROOT:-/hpc2hdd/home/yhao481/jhupload/proj/baseline}"
cd "${ROOT}"

export CODI_SEED="${SEED}"
export CODI_PREPARE_ASSETS=0
export CODI_POST_TRAIN_DATASETS="gsm8k math500 aime svamp gsm-hard asdiv"
export CODI_TRAIN_NNODES=1
export CODI_SIRCL_RADIUS_THRESHOLD=2
export CODI_SIRCL_LOSS_FACTOR=0.1
# Array tasks can share one physical node. Give every task an independent
# rendezvous port so concurrent baseline/SIRCL launches cannot collide.
PORT_JOB_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}"
MASTER_PORT="$((20000 + (PORT_JOB_ID % 10000) + TASK_ID * 10))"
export MASTER_PORT
export CODI_SIRCL_MASTER_PORT="${MASTER_PORT}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

ARGS=()
[[ "${METHOD}" == "simcon_sircl" ]] && ARGS+=(--sircl)

if [[ "${MODE}" == "smoke" ]]; then
  export CODI_TRAIN_NPROC_PER_NODE=1
  export CODI_TARGET_NPROC_PER_NODE=4
  export CODI_POST_TRAIN_EVAL=0
  export CODI_EXPT_SUFFIX="multiseed_smoke_s${SEED}"
  ARGS+=(--single-gpu --per-device-batch 4 --max-steps 2)
elif [[ "${MODE}" == "formal" ]]; then
  export CODI_TRAIN_NPROC_PER_NODE=4
  export CODI_TARGET_NPROC_PER_NODE=4
  export CODI_POST_TRAIN_EVAL=1
  # Reproduce the method-specific LLaMA-1B recipes. The unregularized control
  # used ten epochs/checkpoints at global batch 512, while the standard
  # Euclidean SIRCL launcher used 14 epochs at global batch 128.
  if [[ "${METHOD}" == "simcon" ]]; then
    export CODI_GRAD_ACC="${CODI_BASELINE_GRAD_ACC:-4}"
    export CODI_NUM_EPOCHS=10
  else
    export CODI_GRAD_ACC=1
    export CODI_NUM_EPOCHS=14
  fi
else
  echo "Expected mode smoke|formal, got: ${MODE}"
  exit 2
fi

echo "mode=${MODE} task_id=${TASK_ID} seed=${SEED} method=${METHOD}"
echo "job_id=${SLURM_JOB_ID:-manual} node=${SLURMD_NODENAME:-unknown}"
echo "start=$(date --iso-8601=seconds)"
bash CODI/train_on_gsm8k_dataset/train_llama1b.sh "${ARGS[@]}"
echo "end=$(date --iso-8601=seconds)"
