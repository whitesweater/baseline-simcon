#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724"
SCRIPT_DIR="${REPO_ROOT}/Coconut/experiments/sircl_failure_analysis"
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/status"

job_id="$(sbatch --parsable "${SCRIPT_DIR}/slurm_smoke.sbatch")"
printf '%s\n' "${job_id}" > "${RUN_ROOT}/status/smoke.job_id"
printf 'SUBMITTED job=%s submitted=%s\n' \
  "${job_id}" "$(date --iso-8601=seconds)" \
  > "${RUN_ROOT}/status/smoke.status"
printf '%s\n' "${job_id}"
