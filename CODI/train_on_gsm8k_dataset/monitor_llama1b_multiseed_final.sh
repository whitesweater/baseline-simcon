#!/usr/bin/env bash

set -u

repo_root="${1:-/data/user/yhao481/proj/baseline}"
poll_seconds="${POLL_SECONDS:-1800}"
monitor_dir="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/monitor/llama1b_multiseed_final"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/jobs_440758_440771_1800s.log"

sircl_log_dir="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/llama1b_multiseed_hpc3_repro_gb128"
baseline_log_dir="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/llama1b_seed1_baseline_gb512_10ep"
results_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps"

sircl_results="${results_root}/multimodel_gsm8k_math500_aime_v1_gsm8k_llama1b_simcon_sircl_repro_gb128/Llama-3.2-1B-Instruct/ep_14/lr_0.0008"
baseline_results="${results_root}/multimodel_gsm8k_math500_aime_v1_gsm8k_llama1b_simcon_repro_baseline_gb512_10ep/Llama-3.2-1B-Instruct/ep_10/lr_0.0008/seed_1"

mkdir -p "${monitor_dir}"

latest_progress() {
    local total="$1"
    local log_file="$2"
    tail -c 2000000 "${log_file}" 2>/dev/null \
        | tr '\r' '\n' \
        | grep -oE "[0-9]+/${total} \\[[^]]+\\]" \
        | tail -1
}

artifact_state() {
    local run_dir="$1"
    local expected_models="$2"
    local job_id="$3"
    local matrix="${run_dir}/summary/comparison_matrix.csv"
    local all_results="${run_dir}/summary/all_results.csv"
    local job_state
    job_state="$(
        timeout 30s sacct -X -n -P -j "${job_id}" \
            --format=JobID,State 2>/dev/null \
            | awk -F'|' -v target="${job_id}" '$1 == target {print $2; exit}'
    )"
    if [[ "${job_state}" != COMPLETED* ]]; then
        printf 'WAITING(job=%s)' "${job_state:-UNKNOWN}"
        return
    fi
    if [[ ! -s "${matrix}" || ! -s "${all_results}" ]]; then
        printf 'WAITING'
        return
    fi
    python3 - "${matrix}" "${all_results}" "${expected_models}" <<'PY'
import csv
import sys
from collections import defaultdict

matrix_path, results_path, expected_text = sys.argv[1:]
expected = int(expected_text)
datasets = {"aime", "asdiv", "gsm-hard", "gsm8k", "math500", "svamp"}

try:
    with open(matrix_path, newline="", encoding="utf-8") as handle:
        matrix_rows = list(csv.DictReader(handle))
    with open(results_path, newline="", encoding="utf-8") as handle:
        result_rows = list(csv.DictReader(handle))
except (OSError, csv.Error):
    print("WAITING", end="")
    raise SystemExit

matrix_models = {row.get("model", "") for row in matrix_rows if row.get("model")}
result_datasets = defaultdict(set)
for row in result_rows:
    model = row.get("model", "")
    dataset = row.get("dataset", "")
    if model and dataset:
        result_datasets[model].add(dataset)

count_fields = [f"{dataset}_count" for dataset in datasets]
matrix_complete = (
    len(matrix_rows) == expected
    and len(matrix_models) == expected
    and all(row.get(field) == "1" for row in matrix_rows for field in count_fields)
)
results_complete = (
    len(result_rows) == expected * len(datasets)
    and set(result_datasets) == matrix_models
    and all(seen == datasets for seen in result_datasets.values())
)

if matrix_complete and results_complete:
    print("READY", end="")
else:
    print(f"WAITING({len(matrix_rows)}/{expected})", end="")
PY
}

while true; do
    timestamp="$(date --iso-8601=seconds)"
    accounting="$(timeout 30s sacct -X -n -P -j 440758,440771 \
        --format=JobIDRaw,State,Elapsed,ExitCode 2>&1 || true)"

    seed22_sircl="$(latest_progress 41986 "${sircl_log_dir}/slurm_440758_1.err")"
    seed1_sircl="$(latest_progress 41986 "${sircl_log_dir}/slurm_440758_3.err")"
    seed1_baseline="$(latest_progress 7500 "${baseline_log_dir}/slurm_440771.err")"

    seed22_artifacts="$(artifact_state "${sircl_results}/seed_22" 14 440758_1)"
    seed1_sircl_artifacts="$(artifact_state "${sircl_results}/seed_1" 14 440758_3)"
    seed1_baseline_artifacts="$(artifact_state "${baseline_results}" 10 440771)"

    tmp_status="${status_file}.tmp.$$"
    {
        echo "# LLaMA-1B final multi-seed status"
        echo
        echo "Updated: ${timestamp}"
        echo
        echo "Jobs: 440758_1, 440758_3, 440771"
        echo
        echo "- seed22 SIRCL: ${seed22_sircl:-NO_PROGRESS}"
        echo "- seed1 SIRCL: ${seed1_sircl:-NO_PROGRESS}"
        echo "- seed1 baseline: ${seed1_baseline:-NO_PROGRESS}"
        echo
        echo "- seed22 SIRCL artifacts: ${seed22_artifacts}"
        echo "- seed1 SIRCL artifacts: ${seed1_sircl_artifacts}"
        echo "- seed1 baseline artifacts: ${seed1_baseline_artifacts}"
        echo
        echo '```text'
        printf '%s\n' "${accounting}"
        echo '```'
    } >"${tmp_status}"
    mv "${tmp_status}" "${status_file}"

    {
        echo "${timestamp}"
        sed -n '1,80p' "${status_file}"
    } >>"${monitor_log}"

    if [[ "${seed22_artifacts}" == READY \
        && "${seed1_sircl_artifacts}" == READY \
        && "${seed1_baseline_artifacts}" == READY ]]; then
        exit 0
    fi

    sleep "${poll_seconds}"
done
