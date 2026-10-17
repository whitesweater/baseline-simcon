#!/bin/bash

set -euo pipefail

ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
STATE_DIR="${RUN_ROOT}/monitor/llama1b_multiseed"
STATUS="${STATE_DIR}/STATUS.md"
LOG="${STATE_DIR}/monitor.log"
JOBS_FILE="${STATE_DIR}/jobs.tsv"
mkdir -p "${STATE_DIR}"
[[ -f "${JOBS_FILE}" ]] || { echo "Missing jobs file: ${JOBS_FILE}" >&2; exit 2; }

if [[ "${1:-}" == "--watch" ]]; then
  while true; do
    bash "$0" --once
    active=0
    while IFS=$'\t' read -r _role job_id; do
      if squeue -h -j "${job_id}" 2>/dev/null | grep -q .; then
        active=1
        break
      fi
    done < "${JOBS_FILE}"
    (( active == 1 )) || exit 0
    sleep 30
  done
fi

{
  echo "# LLaMA-3.2-1B multi-seed status"
  echo
  echo "Updated: $(date --iso-8601=seconds)"
  echo
  echo "| Role | Job ID | Slurm state |"
  echo "| --- | ---: | --- |"
  while IFS=$'\t' read -r role job_id; do
    state="$(sacct -n -X -j "${job_id}" -o State 2>/dev/null | awk 'NF {print $1; exit}')"
    [[ -n "${state}" ]] || state="$(squeue -h -j "${job_id}" -o '%T' 2>/dev/null | head -1)"
    echo "| ${role} | ${job_id} | ${state:-UNKNOWN} |"
  done < "${JOBS_FILE}"
  echo
  echo "Training outputs: \`${RUN_ROOT}/outputs/multimodel_gsm8k_math500_aime_v1_gsm8k_llama1b_{simcon,simcon_sircl}/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_{22,1}\`"
  echo
  echo "Evaluation outputs: \`${RUN_ROOT}/results/checkpoint_sweeps/multimodel_gsm8k_math500_aime_v1_gsm8k_llama1b_{simcon,simcon_sircl}/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_{22,1}\`"
} > "${STATUS}"
cat "${STATUS}" >> "${LOG}"
