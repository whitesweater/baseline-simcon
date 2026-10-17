#!/usr/bin/env bash
set -u

repo_root="${1:-/data/user/yhao481/proj/baseline}"
job_id="${2:?quadratic sweep job id is required}"
stage_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
sweep_root="${stage_root}/diagnostics/seed22_checkpoint_sweep/codi_quadratic"
monitor_dir="${stage_root}/monitor_quadratic_seed22_sweep"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/sweep_${job_id}.log"
mkdir -p "${monitor_dir}"

while true; do
  timestamp="$(date --iso-8601=seconds)"
  accounting="$(timeout 30s sacct -X -n -P -j "${job_id}" \
    --format=JobID,State,Elapsed,ExitCode,NodeList 2>&1 || true)"
  state="$(
    awk -F'|' -v id="${job_id}" '$1 == id {print $2; exit}' \
      <<<"${accounting}"
  )"
  evaluated="$(
    find "${sweep_root}" -mindepth 3 -maxdepth 3 \
      -path '*/summary/all_results.csv' -type f 2>/dev/null | wc -l
  )"
  final_rows=0
  if [[ -f "${sweep_root}/gsm8k_checkpoint_sweep.csv" ]]; then
    final_rows="$(( $(wc -l <"${sweep_root}/gsm8k_checkpoint_sweep.csv") - 1 ))"
  fi
  if [[ "${state}" == RUNNING* ]]; then
    poll_seconds=600
  else
    poll_seconds=60
  fi

  tmp="${status_file}.tmp.$$"
  {
    echo "# LLaMA-1B no-decoder quadratic seed22 checkpoint sweep"
    echo
    echo "Updated: ${timestamp}"
    echo "Next poll: ${poll_seconds}s"
    echo
    echo "- Job ${job_id}: ${state:-UNKNOWN}"
    echo "- GSM8K checkpoints evaluated: ${evaluated}/12"
    echo "- Consolidated rows: ${final_rows}/12"
    echo "- Sweep directory: ${sweep_root}"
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

  if [[ "${final_rows}" == "12" ]]; then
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
