#!/usr/bin/env bash
set -u
STAGE="${1:?stage root is required}"
JOB="${2:?array job id is required}"
MONITOR="${STAGE}/monitor"
mkdir -p "${MONITOR}"
echo "$$" > "${MONITOR}/slurm_monitor.pid"
while true; do
  snapshot="$(timeout 20s squeue -j "${JOB}" -o '%i|%P|%j|%T|%C|%b|%M|%R' 2>&1)"
  queue_rc=$?
  accounting="$(timeout 20s sacct -X -n -P -j "${JOB}" --format=JobID,State,Elapsed,ExitCode 2>&1)"
  timestamp="$(date --iso-8601=seconds)"
  temporary="${MONITOR}/.SLURM_STATUS.$$"
  {
    echo '# HPC2 four-GPU CODI queue tasks'
    echo
    echo "Updated: ${timestamp}; job array: ${JOB}; monitor PID: $$"
    echo
    echo 'Task mapping: 0=A02, 1=A04, 2=A01, 3=A03; four GPUs per task.'
    echo
    echo '```text'
    printf '%s\n' "${snapshot}" "${accounting}"
    echo '```'
  } > "${temporary}"
  mv "${temporary}" "${MONITOR}/SLURM_STATUS.md"
  cat "${MONITOR}/SLURM_STATUS.md" >> "${MONITOR}/slurm_monitor.log"
  echo >> "${MONITOR}/slurm_monitor.log"
  if [[ "${queue_rc}" == 0 && "${snapshot}" != *"${JOB}"* ]] && [[ -n "${accounting}" ]]; then
    exit 0
  fi
  sleep 1800
done
