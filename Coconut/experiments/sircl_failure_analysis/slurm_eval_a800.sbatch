#!/usr/bin/env bash
#SBATCH -p i64m1tga800ue
#SBATCH -J coco_sircl_eval
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_eval.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724/logs/slurm_%j_eval.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/Coconut

set -euo pipefail
: "${CONFIG_PATH:?submit with CONFIG_PATH=/absolute/path/to/eval config}"
: "${ARTIFACT_DIR:?submit with ARTIFACT_DIR=/absolute/output/path}"
: "${DATASETS:?submit with DATASETS='dataset1 dataset2'}"

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
source "${REPO_ROOT}/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
mkdir -p "${ARTIFACT_DIR}"

read -r -a dataset_args <<< "${DATASETS}"
exec python run_eval.py "${CONFIG_PATH}" \
  --datasets "${dataset_args[@]}" \
  --artifact-dir "${ARTIFACT_DIR}" \
  --save-trajectories
