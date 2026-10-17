#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724"
source "${REPO_ROOT}/.venv/bin/activate"

run_comparison() {
  local arm="$1"
  local output_name="$2"
  local pair_args=()
  for seed in 0 1 2; do
    for dataset in gsm8k svamp gsm_hard asdiv; do
      pair_args+=(
        --pair
        "${dataset}@${seed}=${RUN_ROOT}/predictions/gsm8k/seed${seed}/baseline/${dataset}.predictions.jsonl,${RUN_ROOT}/predictions/gsm8k/seed${seed}/${arm}/${dataset}.predictions.jsonl"
      )
    done
    pair_args+=(
      --pair
      "commonsense@${seed}=${RUN_ROOT}/predictions/commonsense/seed${seed}/baseline/commonsense_validation.predictions.jsonl,${RUN_ROOT}/predictions/commonsense/seed${seed}/${arm}/commonsense_validation.predictions.jsonl"
    )
  done

  python "${REPO_ROOT}/Coconut/analyze_paired_predictions.py" \
    "${pair_args[@]}" \
    --bootstrap-iterations 10000 \
    --bootstrap-seed 20260724 \
    --output-json "${RUN_ROOT}/analysis/${output_name}.json" \
    --output-md "${RUN_ROOT}/analysis/${output_name}.md"
}

run_comparison sircl paired_original
run_comparison calibrated paired_calibrated
