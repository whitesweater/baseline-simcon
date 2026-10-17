#!/usr/bin/env bash

set -u

repo_root="${1:-/data/user/yhao481/proj/baseline}"
job_id="${2:-441169}"
eval_job_id="${3:-441162}"
retry_job_id="${4:-444858}"
sweep_job_id="${5:-444958}"
poll_seconds="${POLL_SECONDS:-1800}"
stage_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
monitor_dir="${stage_root}/monitor"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/jobs_${job_id}_1800s.log"
slurm_log_dir="${stage_root}/logs/slurm"

mkdir -p "${monitor_dir}"

latest_progress() {
    local total="$1"
    local log_prefix="$2"
    local progress
    progress="$(
        tail -c 2000000 "${log_prefix}.out" 2>/dev/null \
            | tr '\r' '\n' \
            | grep -oE "[0-9]+/${total} \\[[^]]+\\]" \
            | tail -1
    )"
    if [[ -z "${progress}" ]]; then
        progress="$(
            tail -c 2000000 "${log_prefix}.err" 2>/dev/null \
                | tr '\r' '\n' \
                | grep -oE "[0-9]+/${total} \\[[^]]+\\]" \
                | tail -1
        )"
    fi
    printf '%s' "${progress}"
}

artifact_state() {
    local variant="$1"
    local seed="$2"
    local result_dir="${stage_root}/evaluation/${variant}/seed_${seed}/final_epoch"
    local all_results="${result_dir}/summary/all_results.csv"
    local comparison="${result_dir}/summary/comparison_matrix.csv"
    if [[ ! -s "${all_results}" || ! -s "${comparison}" ]]; then
        printf 'WAITING'
        return
    fi
    python3 - "${result_dir}" <<'PY'
import csv
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
expected = {"gsm8k", "commonsense", "svamp", "gsm-hard", "asdiv"}
summary = result_dir / "summary" / "all_results.csv"
comparison = result_dir / "summary" / "comparison_matrix.csv"
try:
    with summary.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    with comparison.open(newline="", encoding="utf-8-sig") as handle:
        matrix_rows = list(csv.DictReader(handle))
except (OSError, csv.Error):
    print("WAITING", end="")
    raise SystemExit

datasets = [row.get("dataset", "") for row in rows]
models = {row.get("model", "") for row in rows if row.get("model")}
if len(rows) != 5 or set(datasets) != expected or len(models) != 1 or len(matrix_rows) != 1:
    print(f"WAITING({len(rows)}/5)", end="")
    raise SystemExit

model = next(iter(models))
for dataset in expected:
    run_dir = result_dir / "models" / model / dataset / "run_0"
    for filename in ("predictions.json", "raw_outputs.json", "metrics.json"):
        artifact = run_dir / filename
        if not artifact.is_file() or artifact.stat().st_size == 0:
            print("WAITING(artifacts)", end="")
            raise SystemExit
print("READY", end="")
PY
}

while true; do
    timestamp="$(date --iso-8601=seconds)"
    accounting="$(timeout 30s sacct -X -n -P -j "${job_id},${eval_job_id},${retry_job_id},${sweep_job_id}" \
        --format=JobID,State,Elapsed,ExitCode 2>&1 || true)"

    codi_seed1="$(latest_progress 29990 "${slurm_log_dir}/llama1b-nodecoder-ms_${job_id}_0")"
    codi_seed22="$(latest_progress 29990 "${slurm_log_dir}/llama1b-nodecoder-ms_${job_id}_1")"
    sircl_seed1="$(latest_progress 35988 "${slurm_log_dir}/llama1b-nodecoder-ms_${job_id}_2")"
    sircl_seed22="$(latest_progress 35988 "${slurm_log_dir}/llama1b-nodecoder-ms_${job_id}_3")"

    codi_seed1_artifacts="$(artifact_state codi 1)"
    codi_seed22_artifacts="$(artifact_state codi 22)"
    sircl_seed1_artifacts="$(artifact_state codi_sircl 1)"
    sircl_seed22_artifacts="$(artifact_state codi_sircl 22)"
    codi_seed11_artifacts="$(artifact_state codi 11)"
    sircl_seed11_artifacts="$(artifact_state codi_sircl 11)"

    tmp_status="${status_file}.tmp.$$"
    {
        echo "# LLaMA-1B no-decoder multi-seed status"
        echo
        echo "Updated: ${timestamp}"
        echo
        echo "Training job: ${job_id}_[0-3]"
        echo "Seed11 evaluation job: ${eval_job_id}_[0-1]"
        echo "SVAMP retry job: ${retry_job_id}_[0-3]"
        echo "Seed22 checkpoint sweep job: ${sweep_job_id}_[0-1]"
        echo
        echo "- CODI seed1: ${codi_seed1:-NO_PROGRESS}"
        echo "- CODI seed22: ${codi_seed22:-NO_PROGRESS}"
        echo "- CODI+SIRCL seed1: ${sircl_seed1:-NO_PROGRESS}"
        echo "- CODI+SIRCL seed22: ${sircl_seed22:-NO_PROGRESS}"
        echo
        echo "- CODI seed1 artifacts: ${codi_seed1_artifacts}"
        echo "- CODI seed22 artifacts: ${codi_seed22_artifacts}"
        echo "- CODI+SIRCL seed1 artifacts: ${sircl_seed1_artifacts}"
        echo "- CODI+SIRCL seed22 artifacts: ${sircl_seed22_artifacts}"
        echo "- CODI seed11 artifacts: ${codi_seed11_artifacts}"
        echo "- CODI+SIRCL seed11 artifacts: ${sircl_seed11_artifacts}"
        echo
        echo '```text'
        printf '%s\n' "${accounting}"
        echo '```'
    } >"${tmp_status}"
    mv "${tmp_status}" "${status_file}"

    {
        echo "${timestamp}"
        sed -n '1,100p' "${status_file}"
    } >>"${monitor_log}"

    if [[ "${codi_seed1_artifacts}" == READY \
        && "${codi_seed22_artifacts}" == READY \
        && "${sircl_seed1_artifacts}" == READY \
        && "${sircl_seed22_artifacts}" == READY \
        && "${codi_seed11_artifacts}" == READY \
        && "${sircl_seed11_artifacts}" == READY ]]; then
        exit 0
    fi

    sleep "${poll_seconds}"
done
