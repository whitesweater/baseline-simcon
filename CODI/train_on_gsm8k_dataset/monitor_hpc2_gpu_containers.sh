#!/usr/bin/env bash

set -u

repo_root="${1:-/hpc2ssd/JH_DATA/spooler/yhao481/.upload/proj/baseline}"
poll_seconds="${POLL_SECONDS:-1800}"
fetch_script="${HPC2_CONTAINER_FETCH_SCRIPT:-/hpc2hdd/home/yhao481/.codex/skills/hpc2-gpu-containers/scripts/fetch_hpc2_gpu_containers.py}"
stage_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
monitor_dir="${stage_root}/monitor_hpc2_containers"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/container_status_1800s.log"

mkdir -p "${monitor_dir}"

while true; do
    timestamp="$(date --iso-8601=seconds)"
    table_output="$(
        python3 "${fetch_script}" \
            --username yhao481 \
            --password-env HPC2_PASS \
            --status all \
            --format table 2>&1
    )"
    query_status=$?

    tmp_status="${status_file}.tmp.$$"
    {
        echo "# HPC2 GPU container status"
        echo
        echo "Updated: ${timestamp}"
        echo
        echo "Query exit code: ${query_status}"
        echo
        echo '```text'
        printf '%s\n' "${table_output}"
        echo '```'
    } >"${tmp_status}"
    mv "${tmp_status}" "${status_file}"

    {
        echo "${timestamp}"
        sed -n '1,120p' "${status_file}"
    } >>"${monitor_log}"

    sleep "${poll_seconds}"
done
