#!/usr/bin/env bash
set -u

repo_root="${1:-/data/user/yhao481/proj/baseline}"
job_id="${2:?job id is required}"
stage_root="${repo_root}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
monitor_dir="${stage_root}/monitor_llama1b_simcot_sircl_seed22_repro"
status_file="${monitor_dir}/STATUS.md"
monitor_log="${monitor_dir}/job_${job_id}_adaptive.log"
slurm_prefix="${stage_root}/logs/llama1b_simcot_sircl_seed22_repro/l1-sc-sircl-s22_${job_id}"
checkpoint_root="${stage_root}/outputs/multimodel_gsm8k_math500_aime_v1_gsm8k_llama1b_simcon_sircl_repro_seed11_recipe_gb128_ep12/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_22"
result_root="${stage_root}/results/checkpoint_sweeps/multimodel_gsm8k_math500_aime_v1_gsm8k_llama1b_simcon_sircl_repro_seed11_recipe_gb128_ep12/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_22"
mkdir -p "${monitor_dir}"

latest_step() {
  {
    tail -c 2000000 "${slurm_prefix}.out" 2>/dev/null
    tail -c 2000000 "${slurm_prefix}.err" 2>/dev/null
  } | tr '\r' '\n' | grep -oE '[0-9]+/35988 \[[^]]+\]' | tail -1
}

latest_metric() {
  local metric="$1"
  {
    tail -c 2000000 "${slurm_prefix}.out" 2>/dev/null
    tail -c 2000000 "${slurm_prefix}.err" 2>/dev/null
  } | tr '\r' '\n' | grep -E "'${metric}':" | tail -1
}

numeric_step() {
  printf '%s' "$1" | sed -nE 's#^([0-9]+)/.*#\1#p'
}

while true; do
  timestamp="$(date --iso-8601=seconds)"
  accounting="$(timeout 30s sacct -X -n -P -j "${job_id}" \
    --format=JobID,State,Elapsed,ExitCode 2>&1 || true)"
  progress="$(latest_step)"
  step="$(numeric_step "${progress}")"
  loss="$(latest_metric loss)"
  grad="$(latest_metric grad_norm)"
  trajectory_loss="$(latest_metric trajectory_loss)"
  checkpoint_count="$(
    find "${checkpoint_root}" -mindepth 1 -maxdepth 1 \
      -type d -name 'checkpoint-*' 2>/dev/null | wc -l
  )"
  result_rows=0
  if [[ -f "${result_root}/summary/all_results.csv" ]]; then
    result_rows="$(( $(wc -l <"${result_root}/summary/all_results.csv") - 1 ))"
  fi

  if grep -q '|PENDING|' <<<"${accounting}" || [[ -z "${accounting}" ]]; then
    next_poll=60
  elif [[ "${step:-0}" -lt 200 ]]; then
    next_poll=60
  elif [[ "${step:-0}" -lt 2000 ]]; then
    next_poll=300
  else
    next_poll=600
  fi

  tmp="${status_file}.tmp.$$"
  {
    echo "# LLaMA-1B Sim-CoT+SIRCL seed22 recipe reproduction"
    echo
    echo "Updated: ${timestamp}"
    echo "Job: ${job_id}"
    echo "Next poll: ${next_poll}s"
    echo
    echo "- Progress: ${progress:-NO_PROGRESS}"
    echo "- Latest loss: ${loss:-NO_METRIC}"
    echo "- Latest grad: ${grad:-NO_METRIC}"
    echo "- Latest weighted SIRCL loss: ${trajectory_loss:-NO_METRIC}"
    echo "- Checkpoints: ${checkpoint_count}/12"
    echo "- Evaluation rows: ${result_rows}/48"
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

  if grep -qE 'FAILED|CANCELLED|OUT_OF_MEMORY|TIMEOUT|NODE_FAIL' \
    <<<"${accounting}"; then
    exit 2
  fi
  if awk -F'|' -v id="${job_id}" \
    '$1 == id && $2 ~ /^COMPLETED/ {found=1} END {exit !found}' \
    <<<"${accounting}"; then
    exit 0
  fi
  sleep "${next_poll}"
done
