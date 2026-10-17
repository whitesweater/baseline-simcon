#!/usr/bin/env bash
set -u

label="${1:?experiment label is required}"
hpc2_job="${2:?HPC2 job ID is required}"
hpc3_job="${3:?HPC3 job ID is required}"
hpc2_log="${4:?HPC2 stdout path is required}"
hpc3_log="${5:?HPC3 stdout path is required}"
total_steps="${6:?expected optimizer-step count is required}"
status_dir="${7:?status directory is required}"
poll_seconds="${POLL_SECONDS:-30}"

ssh_config="/hpc2hdd/home/yhao481/.codex/skills/hpc-login-ssh/references/ssh_config_hpc"
status_file="${status_dir}/STATUS.md"
monitor_log="${status_dir}/race_${hpc2_job}_${hpc3_job}.log"
winner_file="${status_dir}/WINNER.txt"
mkdir -p "${status_dir}"

remote_state() {
  local host="$1"
  local job_id="$2"
  local output
  if [[ "${host}" == "hpc2" ]]; then
    output="$(
      timeout 30s ssh -o ConnectTimeout=15 -F "${ssh_config}" "${host}" \
        "export PATH=/opt/slurm/bin:\$PATH; sacct -X -n -P -j ${job_id} --format=JobIDRaw,State" \
        2>/dev/null || true
    )"
  else
    output="$(
      timeout 30s ssh -o ConnectTimeout=15 -F "${ssh_config}" "${host}" \
        "sacct -X -n -P -j ${job_id} --format=JobIDRaw,State" \
        2>/dev/null || true
    )"
  fi
  awk -F'|' -v id="${job_id}" '$1 == id {print $2; exit}' <<<"${output}"
}

remote_progress() {
  local host="$1"
  local stdout_path="$2"
  local expected_total="$3"
  timeout 30s ssh -o ConnectTimeout=15 -F "${ssh_config}" "${host}" \
    bash -s -- "${stdout_path}" "${expected_total}" 2>/dev/null <<'REMOTE' || true
stdout_path="$1"
expected_total="$2"
stderr_path="${stdout_path%.out}.err"
for path in "${stdout_path}" "${stderr_path}"; do
  [[ -f "${path}" ]] || continue
  tail -c 2000000 "${path}" 2>/dev/null
done \
  | tr '\r' '\n' \
  | grep -Eo "[0-9]+/${expected_total}" \
  | tail -1
REMOTE
}

cancel_job() {
  local host="$1"
  local job_id="$2"
  if [[ "${host}" == "hpc2" ]]; then
    timeout 30s ssh -o ConnectTimeout=15 -F "${ssh_config}" "${host}" \
      "export PATH=/opt/slurm/bin:\$PATH; scancel ${job_id}"
  else
    timeout 30s ssh -o ConnectTimeout=15 -F "${ssh_config}" "${host}" \
      "scancel ${job_id}"
  fi
}

is_healthy() {
  local state="$1"
  local progress="$2"
  [[ "${state}" == COMPLETED* || -n "${progress}" ]]
}

is_terminal() {
  local state="$1"
  [[ "${state}" =~ ^(COMPLETED|FAILED|CANCELLED|OUT_OF_MEMORY|TIMEOUT|NODE_FAIL) ]]
}

winner=""
if [[ -s "${winner_file}" ]]; then
  winner="$(awk -F= '$1 == "winner" {print $2; exit}' "${winner_file}")"
fi

while true; do
  timestamp="$(date --iso-8601=seconds)"
  hpc2_state="$(remote_state hpc2 "${hpc2_job}")"
  hpc3_state="$(remote_state hpc3 "${hpc3_job}")"
  hpc2_progress="$(remote_progress hpc2 "${hpc2_log}" "${total_steps}")"
  hpc3_progress="$(remote_progress hpc3 "${hpc3_log}" "${total_steps}")"

  hpc2_healthy=0
  hpc3_healthy=0
  is_healthy "${hpc2_state}" "${hpc2_progress}" && hpc2_healthy=1
  is_healthy "${hpc3_state}" "${hpc3_progress}" && hpc3_healthy=1

  action="none"
  if [[ -z "${winner}" ]]; then
    if [[ "${hpc2_healthy}" == "1" && "${hpc3_healthy}" == "1" ]]; then
      # Never interrupt work that has already started. HPC2 remains the
      # preferred result, but both healthy runs are allowed to finish.
      winner=both
    elif [[ "${hpc2_healthy}" == "1" && "${hpc3_state}" == PENDING* ]]; then
      winner=hpc2
    elif [[ "${hpc3_healthy}" == "1" && "${hpc2_state}" == PENDING* ]]; then
      winner=hpc3
    fi

    if [[ "${winner}" == "hpc2" ]]; then
      if [[ "${hpc3_state}" == PENDING* ]]; then
        cancel_job hpc3 "${hpc3_job}" && action="cancelled HPC3 ${hpc3_job}"
      fi
    elif [[ "${winner}" == "hpc3" ]]; then
      if [[ "${hpc2_state}" == PENDING* ]]; then
        cancel_job hpc2 "${hpc2_job}" && action="cancelled HPC2 ${hpc2_job}"
      fi
    fi

    if [[ -n "${winner}" ]]; then
      {
        echo "winner=${winner}"
        echo "selected_at=${timestamp}"
        echo "reason=cancel pending duplicates only; never interrupt running work; HPC2 result preferred when both run"
        echo "hpc2_job=${hpc2_job}"
        echo "hpc3_job=${hpc3_job}"
      } > "${winner_file}"
    fi
  fi

  tmp="${status_file}.tmp.$$"
  {
    echo "# Dual-cluster training race: ${label}"
    echo
    echo "Updated: ${timestamp}"
    echo "Next poll: ${poll_seconds}s"
    echo "Winner: ${winner:-not selected}"
    echo
    echo "- HPC2 job ${hpc2_job}: ${hpc2_state:-UNKNOWN}; progress=${hpc2_progress:-NO_PROGRESS}"
    echo "- HPC3 job ${hpc3_job}: ${hpc3_state:-UNKNOWN}; progress=${hpc3_progress:-NO_PROGRESS}"
    echo "- Last action: ${action}"
  } > "${tmp}"
  mv "${tmp}" "${status_file}"
  {
    echo "${timestamp}"
    sed -n '1,30p' "${status_file}"
  } >> "${monitor_log}"

  if [[ "${winner}" == "hpc2" ]] && is_terminal "${hpc2_state}"; then
    [[ "${hpc2_state}" == COMPLETED* ]] && exit 0
    exit 2
  fi
  if [[ "${winner}" == "hpc3" ]] && is_terminal "${hpc3_state}"; then
    [[ "${hpc3_state}" == COMPLETED* ]] && exit 0
    exit 2
  fi
  if [[ "${winner}" == "both" ]] \
    && is_terminal "${hpc2_state}" \
    && is_terminal "${hpc3_state}"; then
    if [[ "${hpc2_state}" == COMPLETED* || "${hpc3_state}" == COMPLETED* ]]; then
      exit 0
    fi
    exit 2
  fi

  sleep "${poll_seconds}"
done
