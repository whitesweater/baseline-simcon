#!/usr/bin/env bash
#SBATCH --job-name=l1-sc-sircl-s22
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=16:00:00
#SBATCH --output=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/llama1b_simcot_sircl_seed22_repro/%x_%j.out
#SBATCH --error=/data/user/yhao481/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/llama1b_simcot_sircl_seed22_repro/%x_%j.err

set -Eeuo pipefail

BASELINE_ROOT="${CODI_PROJECT_ROOT:-/data/user/yhao481/proj/baseline}"
RUN_SUFFIX="${CODI_EXPT_SUFFIX:-repro_seed11_recipe_gb128_ep12}"

export CODI_SEED=22
export CODI_PREPARE_ASSETS=0
export CODI_POST_TRAIN_EVAL=1
export CODI_POST_TRAIN_DATASETS="gsm8k svamp gsm-hard asdiv"
export CODI_TRAIN_NNODES=1
export CODI_TRAIN_NPROC_PER_NODE=4
export CODI_TARGET_NPROC_PER_NODE=4
export CODI_PER_DEVICE_BATCH=32
export CODI_GRAD_ACC=1
export CODI_NUM_EPOCHS=12
export CODI_SAVE_STRATEGY=epoch
export CODI_SAVE_TOTAL_LIMIT=12
export CODI_SIRCL_SPACE_TYPE=euclidean
export CODI_SIRCL_RADIUS_THRESHOLD=2
export CODI_SIRCL_LOSS_FACTOR=0.1
export CODI_EXPT_SUFFIX="${RUN_SUFFIX}"
export CODI_EVAL_BATCH_SIZE=128
export CODI_SIRCL_MASTER_PORT="$((23000 + (${SLURM_JOB_ID:-322} % 7000)))"
export MASTER_PORT="${CODI_SIRCL_MASTER_PORT}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PATH="${BASELINE_ROOT}/.venv/bin:${PATH}"

echo "recipe=simcot_sircl_seed22_repro"
echo "seed=${CODI_SEED}"
echo "gpus=${CODI_TRAIN_NPROC_PER_NODE}"
echo "per_device_batch=${CODI_PER_DEVICE_BATCH}"
echo "gradient_accumulation=${CODI_GRAD_ACC}"
echo "global_batch=$((CODI_TRAIN_NPROC_PER_NODE * CODI_PER_DEVICE_BATCH * CODI_GRAD_ACC))"
echo "epochs=${CODI_NUM_EPOCHS}"
echo "sircl=euclidean,R=${CODI_SIRCL_RADIUS_THRESHOLD},lambda=${CODI_SIRCL_LOSS_FACTOR}"
echo "decoder=true"
echo "output_suffix=${CODI_EXPT_SUFFIX}"

if [[ "${CODI_DRY_RUN:-0}" == "1" ]]; then
  printf 'command='
  printf '%q ' \
    bash CODI/train_on_gsm8k_dataset/train_llama1b.sh \
    --variant simcon_sircl \
    --per-device-batch 32 \
    --grad-acc 1 \
    --epochs 12
  printf '\n'
  exit 0
fi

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

echo "start=$(date --iso-8601=seconds)"

cd "${BASELINE_ROOT}"
bash CODI/train_on_gsm8k_dataset/train_llama1b.sh \
  --variant simcon_sircl \
  --per-device-batch 32 \
  --grad-acc 1 \
  --epochs 12

echo "end=$(date --iso-8601=seconds)"
