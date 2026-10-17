#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
RUN_ROOT="${REPO_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/coconut_sircl_failure_analysis_20260724"
SCRIPT_DIR="${REPO_ROOT}/Coconut/experiments/sircl_failure_analysis"
CONFIG_ROOT="${RUN_ROOT}/configs/formal"
SMOKE_STATUS="${RUN_ROOT}/status/smoke.status"
JOBS_FILE="${RUN_ROOT}/status/formal_jobs.tsv"

grep -q '^PASS ' "${SMOKE_STATUS}" || {
  echo "Smoke gate has not passed: ${SMOKE_STATUS}" >&2
  exit 1
}
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/status" "${RUN_ROOT}/predictions"
printf 'domain\tseed\tstage\tarm\tjob_id\tdependency\n' > "${JOBS_FILE}"

for domain in gsm8k commonsense; do
  for seed in 0 1 2; do
    config_dir="${CONFIG_ROOT}/${domain}/seed${seed}"
    parent_id="$(sbatch --parsable \
      --job-name="coco_${domain}_s${seed}_cot" \
      --export="ALL,CONFIG_PATH=${config_dir}/cot.yaml" \
      "${SCRIPT_DIR}/slurm_train_a800.sbatch")"
    printf '%s\t%s\tparent\tcot\t%s\t-\n' \
      "${domain}" "${seed}" "${parent_id}" >> "${JOBS_FILE}"

    for arm in baseline sircl calibrated; do
      train_id="$(sbatch --parsable \
        --dependency="afterok:${parent_id}" \
        --job-name="coco_${domain}_s${seed}_${arm}" \
        --export="ALL,CONFIG_PATH=${config_dir}/${arm}.yaml" \
        "${SCRIPT_DIR}/slurm_train_a800.sbatch")"
      printf '%s\t%s\ttrain\t%s\t%s\t%s\n' \
        "${domain}" "${seed}" "${arm}" "${train_id}" "${parent_id}" \
        >> "${JOBS_FILE}"

      if [[ "${domain}" == "gsm8k" ]]; then
        datasets="gsm8k svamp gsm_hard asdiv"
      else
        datasets="${RUN_ROOT}/data/commonsense_validation.json"
      fi
      artifact_dir="${RUN_ROOT}/predictions/${domain}/seed${seed}/${arm}"
      eval_id="$(sbatch --parsable \
        --dependency="afterok:${train_id}" \
        --job-name="coco_${domain}_s${seed}_${arm}_eval" \
        --export="ALL,CONFIG_PATH=${config_dir}/${arm}_eval.yaml,ARTIFACT_DIR=${artifact_dir},DATASETS=${datasets}" \
        "${SCRIPT_DIR}/slurm_eval_a800.sbatch")"
      printf '%s\t%s\teval\t%s\t%s\t%s\n' \
        "${domain}" "${seed}" "${arm}" "${eval_id}" "${train_id}" \
        >> "${JOBS_FILE}"
    done
  done
done

cat "${JOBS_FILE}"
