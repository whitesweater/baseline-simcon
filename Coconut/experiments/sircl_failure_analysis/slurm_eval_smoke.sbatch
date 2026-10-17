#!/usr/bin/env bash
#SBATCH -p debug
#SBATCH -J coco_eval_smoke
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_eval_smoke.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_eval_smoke.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/Coconut

set -euo pipefail

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724"
CONFIG_ROOT="${RUN_ROOT}/configs/smoke"
ARTIFACT_ROOT="${RUN_ROOT}/predictions/smoke"

source "${REPO_ROOT}/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
mkdir -p "${ARTIFACT_ROOT}/baseline" "${ARTIFACT_ROOT}/sircl"

python run_eval.py "${CONFIG_ROOT}/baseline_eval.yaml" \
  --datasets gsm8k \
  --artifact-dir "${ARTIFACT_ROOT}/baseline" \
  --save-trajectories

python run_eval.py "${CONFIG_ROOT}/sircl_eval.yaml" \
  --datasets gsm8k \
  --artifact-dir "${ARTIFACT_ROOT}/sircl" \
  --save-trajectories

python "${REPO_ROOT}/Coconut/analyze_paired_predictions.py" \
  --pair "gsm8k@0=${ARTIFACT_ROOT}/baseline/gsm8k.predictions.jsonl,${ARTIFACT_ROOT}/sircl/gsm8k.predictions.jsonl" \
  --bootstrap-iterations 200 \
  --bootstrap-seed 20260724 \
  --min-geometry-group-size 1 \
  --output-json "${RUN_ROOT}/analysis/eval_smoke.json" \
  --output-md "${RUN_ROOT}/analysis/eval_smoke.md"
