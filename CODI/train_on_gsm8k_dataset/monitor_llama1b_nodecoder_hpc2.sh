#!/usr/bin/env bash

set -u
export PATH="/opt/slurm/bin:${PATH}"

repo_root="${1:-/hpc2hdd/home/yhao481/jhupload/proj/baseline}"
job_id="${2:-10073546}"
poll_seconds="${POLL_SECONDS:-1800}"
stage_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
monitor_dir="${stage_root}/monitor_hpc2"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/jobs_${job_id}_1800s.log"
slurm_log_dir="${stage_root}/logs/slurm_hpc2"

mkdir -p "${monitor_dir}"

latest_progress() {
    local total="$1"
    local task="$2"
    local log_prefix="${slurm_log_dir}/l1-nd-ms-hpc2_${job_id}_${task}"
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
    if [[ -s "${result_dir}/summary/all_results.csv" \
        && -s "${result_dir}/summary/comparison_matrix.csv" ]]; then
        printf 'READY'
    else
        printf 'WAITING'
    fi
}

while true; do
    timestamp="$(date --iso-8601=seconds)"
    accounting="$(timeout 30s sacct -X -n -P -j "${job_id}" \
        --format=JobID,State,Elapsed,ExitCode 2>&1 || true)"

    codi_seed22="$(latest_progress 29990 1)"
    sircl_seed1="$(latest_progress 35988 2)"
    sircl_seed22="$(latest_progress 35988 3)"
    codi_seed22_artifacts="$(artifact_state codi 22)"
    sircl_seed1_artifacts="$(artifact_state codi_sircl 1)"
    sircl_seed22_artifacts="$(artifact_state codi_sircl 22)"

    tmp_status="${status_file}.tmp.$$"
    {
        echo "# LLaMA-1B no-decoder HPC2 status"
        echo
        echo "Updated: ${timestamp}"
        echo
        echo "Job: ${job_id}_[1-3]"
        echo
        echo "- CODI seed22: ${codi_seed22:-NO_PROGRESS}"
        echo "- CODI+SIRCL seed1: ${sircl_seed1:-NO_PROGRESS}"
        echo "- CODI+SIRCL seed22: ${sircl_seed22:-NO_PROGRESS}"
        echo
        echo "- CODI seed22 artifacts: ${codi_seed22_artifacts}"
        echo "- CODI+SIRCL seed1 artifacts: ${sircl_seed1_artifacts}"
        echo "- CODI+SIRCL seed22 artifacts: ${sircl_seed22_artifacts}"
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

    if [[ "${codi_seed22_artifacts}" == READY \
        && "${sircl_seed1_artifacts}" == READY \
        && "${sircl_seed22_artifacts}" == READY ]]; then
        exit 0
    fi
    sleep "${poll_seconds}"
done
