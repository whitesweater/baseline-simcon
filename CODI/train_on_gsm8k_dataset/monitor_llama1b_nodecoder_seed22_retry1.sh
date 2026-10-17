#!/usr/bin/env bash
set -u

repo_root="${1:-/data/user/yhao481/proj/baseline}"
job_id="${2:-445032}"
stage_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
monitor_dir="${stage_root}/monitor_seed22_retry1"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/jobs_${job_id}_adaptive.log"
slurm_dir="${stage_root}/logs/slurm_seed22_retry1"
mkdir -p "${monitor_dir}"

latest_step() {
  local task="$1"
  local total="$2"
  local prefix="${slurm_dir}/l1-nd-s22-r1_${job_id}_${task}"
  {
    tail -c 2000000 "${prefix}.out" 2>/dev/null
    tail -c 2000000 "${prefix}.err" 2>/dev/null
  } | tr '\r' '\n' | grep -oE "[0-9]+/${total} \[[^]]+\]" | tail -1
}

latest_metric() {
  local task="$1"
  local metric="$2"
  local prefix="${slurm_dir}/l1-nd-s22-r1_${job_id}_${task}"
  {
    tail -c 2000000 "${prefix}.out" 2>/dev/null
    tail -c 2000000 "${prefix}.err" 2>/dev/null
  } | tr '\r' '\n' | grep -E "'${metric}':" | tail -1
}

numeric_step() {
  printf '%s' "$1" | sed -nE 's#^([0-9]+)/.*#\1#p'
}

while true; do
  timestamp="$(date --iso-8601=seconds)"
  accounting="$(timeout 30s sacct -X -n -P -j "${job_id}" \
    --format=JobID,State,Elapsed,ExitCode 2>&1 || true)"
  codi_progress="$(latest_step 0 29990)"
  sircl_progress="$(latest_step 1 35988)"
  codi_step="$(numeric_step "${codi_progress}")"
  sircl_step="$(numeric_step "${sircl_progress}")"
  codi_loss="$(latest_metric 0 loss)"
  codi_grad="$(latest_metric 0 grad_norm)"
  sircl_loss="$(latest_metric 1 loss)"
  sircl_grad="$(latest_metric 1 grad_norm)"

  if grep -q '|PENDING|' <<<"${accounting}" || [[ -z "${accounting}" ]]; then
    next_poll=60
  elif [[ "${codi_step:-0}" -lt 200 || "${sircl_step:-0}" -lt 200 ]]; then
    next_poll=60
  elif [[ "${codi_step:-0}" -lt 2000 || "${sircl_step:-0}" -lt 2000 ]]; then
    next_poll=300
  else
    next_poll=1800
  fi

  tmp="${status_file}.tmp.$$"
  {
    echo "# LLaMA-1B no-decoder seed22 retry1"
    echo
    echo "Updated: ${timestamp}"
    echo "Job: ${job_id}_[0-1]"
    echo "Next poll: ${next_poll}s"
    echo
    echo "- CODI: ${codi_progress:-NO_PROGRESS}"
    echo "- CODI latest loss: ${codi_loss:-NO_METRIC}"
    echo "- CODI latest grad: ${codi_grad:-NO_METRIC}"
    echo "- SIRCL: ${sircl_progress:-NO_PROGRESS}"
    echo "- SIRCL latest loss: ${sircl_loss:-NO_METRIC}"
    echo "- SIRCL latest grad: ${sircl_grad:-NO_METRIC}"
    echo
    echo '```text'
    printf '%s\n' "${accounting}"
    echo '```'
  } >"${tmp}"
  mv "${tmp}" "${status_file}"
  {
    echo "${timestamp}"
    sed -n '1,100p' "${status_file}"
  } >>"${monitor_log}"

  if grep -qE 'FAILED|CANCELLED|OUT_OF_MEMORY|TIMEOUT|NODE_FAIL' <<<"${accounting}"; then
    exit 2
  fi
  completed_count="$(
    awk -F'|' -v prefix="${job_id}_" \
      '$1 == prefix "0" || $1 == prefix "1" {
         if ($2 ~ /^COMPLETED/) n++
       }
       END {print n+0}' <<<"${accounting}"
  )"
  if [[ "${completed_count}" -eq 2 ]]; then
    exit 0
  fi
  sleep "${next_poll}"
done
