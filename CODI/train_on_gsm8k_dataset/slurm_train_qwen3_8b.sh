#!/bin/bash
#SBATCH -p i64m1tga800u
#SBATCH -J qwen3_8b
#SBATCH -o logs/slurm_%j_qwen3_8b.out
#SBATCH -e logs/slurm_%j_qwen3_8b.err
#SBATCH -n 16
#SBATCH --gres=gpu:4
#SBATCH --mem=240G
#SBATCH --time=7-00:00:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI

set -euo pipefail

echo "=========================================="
echo "Job ID       : ${SLURM_JOB_ID}"
echo "Job Name     : ${SLURM_JOB_NAME}"
echo "Partition    : ${SLURM_JOB_PARTITION}"
echo "Node         : ${SLURM_NODELIST}"
echo "GPUs         : ${SLURM_GPUS_ON_NODE:-4}"
echo "Start Time   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

mkdir -p logs

source /hpc2hdd/home/yhao481/jhupload/proj/baseline/.venv/bin/activate

export CODI_TRAIN_NPROC_PER_NODE=4
export CODI_TARGET_NPROC_PER_NODE=4
export CODI_SAVE_STRATEGY=steps
export CODI_SAVE_STEPS=${CODI_SAVE_STEPS:-250}
export CODI_POST_TRAIN_EVAL=1
export CODI_EVAL_EACH_CHECKPOINT=1
export CODI_EVAL_POLL_INTERVAL=${CODI_EVAL_POLL_INTERVAL:-60}
export CODI_EVAL_BATCH_SIZE=${CODI_EVAL_BATCH_SIZE:-4}

bash train_on_gsm8k_dataset/train_qwen3_8b.sh \
  --per-device-batch 2 \
  --grad-acc 8 \
  "$@"

echo "=========================================="
echo "End Time     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
