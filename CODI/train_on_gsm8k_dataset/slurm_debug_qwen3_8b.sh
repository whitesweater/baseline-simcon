#!/bin/bash
#SBATCH -p debug
#SBATCH -J qwen3_8b_dbg
#SBATCH -o logs/slurm_%j_qwen3_8b_debug.out
#SBATCH -e logs/slurm_%j_qwen3_8b_debug.err
#SBATCH -n 16
#SBATCH --gres=gpu:4
#SBATCH --mem=160G
#SBATCH --time=00:30:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI

set -euo pipefail

echo "=========================================="
echo "Job ID       : ${SLURM_JOB_ID:-manual}"
echo "Job Name     : ${SLURM_JOB_NAME:-qwen3_8b_dbg}"
echo "Partition    : ${SLURM_JOB_PARTITION:-debug}"
echo "Node         : ${SLURM_NODELIST:-local-shell}"
echo "GPUs         : ${SLURM_GPUS_ON_NODE:-4}"
echo "Start Time   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

mkdir -p logs

source /hpc2hdd/home/yhao481/jhupload/proj/baseline/.venv/bin/activate

export CODI_TRAIN_NPROC_PER_NODE=4
export CODI_TARGET_NPROC_PER_NODE=4
export CODI_SAVE_STRATEGY=steps
export CODI_SAVE_STEPS=2
export CODI_SAVE_TOTAL_LIMIT=2
export CODI_POST_TRAIN_EVAL=1
export CODI_EVAL_EACH_CHECKPOINT=1
export CODI_EVAL_POLL_INTERVAL=15
export CODI_EVAL_BATCH_SIZE=4

bash train_on_gsm8k_dataset/train_qwen3_8b.sh \
  --per-device-batch 2 \
  --grad-acc 4 \
  --max-steps 6 \
  "$@"

echo "=========================================="
echo "End Time     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
