#!/usr/bin/env bash
set -u

repo_root="${1:-/data/user/yhao481/proj/baseline}"
codi_job="${2:?CODI eval job id is required}"
sircl_job="${3:?SIRCL eval job id is required}"
stage_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
monitor_dir="${stage_root}/monitor_retry1_evals"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/evals_${codi_job}_${sircl_job}.log"
mkdir -p "${monitor_dir}"

artifact_status() {
  local variant="$1"
  local result_dir="${stage_root}/evaluation_attempts/${variant}/seed_22/retry1/final_epoch"
  local metric_count summary_rows
  metric_count="$(find "${result_dir}" -type f -name metrics.json 2>/dev/null | wc -l)"
  summary_rows=0
  if [[ -f "${result_dir}/summary/all_results.csv" ]]; then
    summary_rows="$(( $(wc -l <"${result_dir}/summary/all_results.csv") - 1 ))"
  fi
  printf 'metrics=%s/4 summary_rows=%s/4' "${metric_count}" "${summary_rows}"
}

while true; do
  timestamp="$(date --iso-8601=seconds)"
  codi_accounting="$(timeout 30s sacct -X -n -P -j "${codi_job}" \
    --format=JobID,State,Elapsed,ExitCode 2>&1 || true)"
  sircl_accounting="$(timeout 30s sacct -X -n -P -j "${sircl_job}" \
    --format=JobID,State,Elapsed,ExitCode 2>&1 || true)"
  codi_artifacts="$(artifact_status codi)"
  sircl_artifacts="$(artifact_status codi_sircl)"

  tmp="${status_file}.tmp.$$"
  {
    echo "# LLaMA-1B no-decoder retry1 final evaluations"
    echo
    echo "Updated: ${timestamp}"
    echo "Next poll: 60s"
    echo
    echo "- CODI job ${codi_job}: ${codi_artifacts}"
    echo "- SIRCL job ${sircl_job}: ${sircl_artifacts}"
    echo
    echo '```text'
    printf '%s\n' "${codi_accounting}"
    printf '%s\n' "${sircl_accounting}"
    echo '```'
  } >"${tmp}"
  mv "${tmp}" "${status_file}"
  {
    echo "${timestamp}"
    sed -n '1,100p' "${status_file}"
  } >>"${monitor_log}"

  if grep -qE 'FAILED|CANCELLED|OUT_OF_MEMORY|TIMEOUT|NODE_FAIL' \
    <<<"${codi_accounting}" && \
    [[ ! -s "${stage_root}/evaluation_attempts/codi/seed_22/retry1/final_epoch/AUDIT_COMPLETE.txt" ]]; then
    exit 2
  fi
  if grep -qE 'FAILED|CANCELLED|OUT_OF_MEMORY|TIMEOUT|NODE_FAIL' \
    <<<"${sircl_accounting}" && \
    [[ ! -s "${stage_root}/evaluation_attempts/codi_sircl/seed_22/retry1/final_epoch/AUDIT_COMPLETE.txt" ]]; then
    exit 2
  fi
  codi_done=0
  sircl_done=0
  [[ -s "${stage_root}/evaluation_attempts/codi/seed_22/retry1/final_epoch/AUDIT_COMPLETE.txt" ]] && codi_done=1
  [[ -s "${stage_root}/evaluation_attempts/codi_sircl/seed_22/retry1/final_epoch/AUDIT_COMPLETE.txt" ]] && sircl_done=1
  awk -F'|' -v id="${codi_job}" \
    '$1 == id && $2 ~ /^COMPLETED/ {found=1} END {exit !found}' \
    <<<"${codi_accounting}" && codi_done=1
  awk -F'|' -v id="${sircl_job}" \
    '$1 == id && $2 ~ /^COMPLETED/ {found=1} END {exit !found}' \
    <<<"${sircl_accounting}" && sircl_done=1
  if [[ "${codi_done}" == "1" && "${sircl_done}" == "1" ]]; then
    exit 0
  fi
  sleep 60
done
