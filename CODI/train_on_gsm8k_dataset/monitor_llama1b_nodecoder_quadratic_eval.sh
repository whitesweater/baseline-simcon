#!/usr/bin/env bash
set -u

repo_root="${1:-/data/user/yhao481/proj/baseline}"
job_id="${2:?quadratic evaluation job id is required}"
stage_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
result_dir="${stage_root}/evaluation_attempts/codi_quadratic/seed_22/retry1/final_epoch"
monitor_dir="${stage_root}/monitor_quadratic_seed22_eval"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/eval_${job_id}.log"
mkdir -p "${monitor_dir}"

while true; do
  timestamp="$(date --iso-8601=seconds)"
  accounting="$(timeout 30s sacct -X -n -P -j "${job_id}" \
    --format=JobID,State,Elapsed,ExitCode,NodeList 2>&1 || true)"
  state="$(
    awk -F'|' -v id="${job_id}" '$1 == id {print $2; exit}' \
      <<<"${accounting}"
  )"
  metric_count="$(
    find "${result_dir}" -type f -name metrics.json 2>/dev/null | wc -l
  )"
  summary_rows=0
  if [[ -f "${result_dir}/summary/all_results.csv" ]]; then
    summary_rows="$(( $(wc -l <"${result_dir}/summary/all_results.csv") - 1 ))"
  fi
  if [[ "${state}" == RUNNING* ]]; then
    poll_seconds=600
  else
    poll_seconds=60
  fi

  tmp="${status_file}.tmp.$$"
  {
    echo "# LLaMA-1B no-decoder quadratic seed22 evaluation"
    echo
    echo "Updated: ${timestamp}"
    echo "Next poll: ${poll_seconds}s"
    echo
    echo "- Job ${job_id}: ${state:-UNKNOWN}"
    echo "- Artifacts: metrics=${metric_count}/4 summary_rows=${summary_rows}/4"
    echo "- Result directory: ${result_dir}"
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

  if [[ -s "${result_dir}/AUDIT_COMPLETE.txt" ]]; then
    exit 0
  fi
  if grep -qE 'FAILED|CANCELLED|OUT_OF_MEMORY|TIMEOUT|NODE_FAIL' \
    <<<"${accounting}"; then
    exit 2
  fi
  if [[ "${state}" == COMPLETED* ]]; then
    exit 3
  fi
  sleep "${poll_seconds}"
done
