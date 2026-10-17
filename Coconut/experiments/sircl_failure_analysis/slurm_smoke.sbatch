#!/usr/bin/env bash
#SBATCH -p debug
#SBATCH -J coco_sircl_smoke
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_smoke.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_smoke.err
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/Coconut

set -euo pipefail

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724"
CONFIG_ROOT="${RUN_ROOT}/configs/smoke"
STATUS_DIR="${RUN_ROOT}/status"

source "${REPO_ROOT}/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=offline

mkdir -p "${RUN_ROOT}/logs" "${STATUS_DIR}"
printf 'RUNNING job=%s host=%s started=%s\n' \
  "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" \
  > "${STATUS_DIR}/smoke.status"

pytest -q \
  "${REPO_ROOT}/Coconut/test_coconut_sircl.py" \
  "${REPO_ROOT}/Coconut/test_run_eval_trajectory.py" \
  "${REPO_ROOT}/Coconut/test_analyze_paired_predictions.py"

torchrun --nnodes 1 --nproc_per_node 2 --master_port 29610 \
  run.py "${CONFIG_ROOT}/cot.yaml"
test -s "${RUN_ROOT}/checkpoints/smoke/cot_parent/checkpoint_1"

torchrun --nnodes 1 --nproc_per_node 2 --master_port 29611 \
  run.py "${CONFIG_ROOT}/baseline.yaml"
test -s "${RUN_ROOT}/checkpoints/smoke/coconut_baseline/checkpoint_10"

torchrun --nnodes 1 --nproc_per_node 2 --master_port 29612 \
  run.py "${CONFIG_ROOT}/sircl.yaml"
test -s "${RUN_ROOT}/checkpoints/smoke/coconut_sircl/checkpoint_10"

printf 'PASS job=%s host=%s finished=%s\n' \
  "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" \
  > "${STATUS_DIR}/smoke.status"
