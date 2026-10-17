#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724"
SCRIPT_DIR="${REPO_ROOT}/Coconut/experiments/sircl_failure_analysis"
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/status"

if [[ -f "${RUN_ROOT}/status/monitor.pid" ]] \
  && kill -0 "$(cat "${RUN_ROOT}/status/monitor.pid")" 2>/dev/null; then
  echo "monitor already running: $(cat "${RUN_ROOT}/status/monitor.pid")"
  exit 0
fi

nohup "${REPO_ROOT}/.venv/bin/python" "${SCRIPT_DIR}/monitor.py" \
  > "${RUN_ROOT}/logs/monitor.log" 2>&1 &
monitor_pid=$!
printf '%s\n' "${monitor_pid}" > "${RUN_ROOT}/status/monitor.pid"
echo "${monitor_pid}"
