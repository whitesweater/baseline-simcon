#!/usr/bin/env bash
# Slurm debug array wrapper for commonsense checkpoint sweeps.
# Submit with:
#   sbatch --job-name=<name> --array=... --export=ALL,TARGET=... CODI/qwentrain/slurm_eval_commonsense_checkpoint_sweep_debug.sh
#SBATCH -p debug
#SBATCH -J codi_commonsense_sweep
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/commonsense_checkpoint_sweep_debug/slurm_%x_%A_%a.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/commonsense_checkpoint_sweep_debug/slurm_%x_%A_%a.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI
set -euo pipefail

ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
CODI_DIR="${CODI_DIR:-${ROOT}/CODI}"
STAGE_ROOT="${STAGE_ROOT:-${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1}"
LOG_ROOT="${LOG_ROOT:-${STAGE_ROOT}/logs/commonsense_checkpoint_sweep_debug}"
REPORT_ROOT="${REPORT_ROOT:-${ROOT}/.omx/reports}"

TARGET="${TARGET:-}"
MERGE_ONLY="${MERGE_ONLY:-0}"
SKIP_COMPLETED="${SKIP_COMPLETED:-0}"
SEED="${SEED:-11}"
DATASETS="${DATASETS:-commonsense}"
NUM_RUNS="${NUM_RUNS:-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-512}"
USE_DECODER="${USE_DECODER:-True}"
USE_PRJ="${USE_PRJ:-True}"
USE_TRAJECTORY_CONSISTENCY="${USE_TRAJECTORY_CONSISTENCY:-False}"
TRAJECTORY_RADIUS_THRESHOLD="${TRAJECTORY_RADIUS_THRESHOLD:-2}"
GREEDY="${GREEDY:-True}"
NUM_LATENT="${NUM_LATENT:-6}"
INF_LATENT_ITERATIONS="${INF_LATENT_ITERATIONS:-6}"
REMOVE_EOS="${REMOVE_EOS:-True}"
USE_LORA="${USE_LORA:-True}"
LORA_R="${LORA_R:-128}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_INIT="${LORA_INIT:-True}"
PRJ_NO_LN="${PRJ_NO_LN:-False}"
PRJ_DROPOUT="${PRJ_DROPOUT:-0.0}"
HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

if [[ -z "${TARGET}" ]]; then
  echo "[commonsense-sweep] TARGET is required" >&2
  exit 2
fi

mkdir -p "${LOG_ROOT}" "${REPORT_ROOT}"

VENV_ACTIVATE="${VENV_ACTIVATE:-/hpc2ssd/JH_DATA/spooler/yhao481/.upload/proj/baseline/.venv/bin/activate}"
FALLBACK_VENV_ACTIVATE="${FALLBACK_VENV_ACTIVATE:-${ROOT}/.venv/bin/activate}"
if [[ -f "${VENV_ACTIVATE}" ]]; then
  # shellcheck disable=SC1090
  source "${VENV_ACTIVATE}"
elif [[ -f "${FALLBACK_VENV_ACTIVATE}" ]]; then
  # shellcheck disable=SC1090
  source "${FALLBACK_VENV_ACTIVATE}"
else
  echo "[commonsense-sweep] no venv activate script found" >&2
  exit 1
fi

cd "${CODI_DIR}"

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-${STAGE_ROOT}/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${STAGE_ROOT}/hf_datasets_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${STAGE_ROOT}/modelscope_cache}"
export CODI_CACHE_DIR="${CODI_CACHE_DIR:-${STAGE_ROOT}/cache}"
export CODI_TOKENIZED_CACHE_DIR="${CODI_TOKENIZED_CACHE_DIR:-${CODI_CACHE_DIR}/tokenized}"
export CODI_GSM8K_AUG_CACHE_DIR="${CODI_GSM8K_AUG_CACHE_DIR:-${HF_DATASETS_CACHE}}"
export CODI_GSM8K_AUG_HF_ID="${CODI_GSM8K_AUG_HF_ID:-zen-E/GSM8k-Aug}"
export HF_HUB_DISABLE_XET
export HF_HUB_OFFLINE
export HF_DATASETS_OFFLINE
export TRANSFORMERS_OFFLINE

append_failure() {
  local message="$1"
  local failure_file="$2"
  {
    flock 9
    printf '%s\n' "$message" >&9
    flock -u 9
  } 9>>"${failure_file}"
}

is_dataset_complete() {
  local shard_dir="$1"
  local dataset="$2"
  local csv_path="${shard_dir}/summary/all_results.csv"
  [[ -f "${csv_path}" ]] || return 1
  awk -F, -v dataset="${dataset}" 'NR > 1 && $2 == dataset { found = 1 } END { exit found ? 0 : 1 }' "${csv_path}"
}

merge_csv() {
  local result_root="$1"
  local failure_file="$2"
  python - "$result_root" "$failure_file" <<'PY'
from __future__ import annotations

import csv
import sys
from pathlib import Path

result_root = Path(sys.argv[1])
failure_file = Path(sys.argv[2])
summary_dir = result_root / "summary"
summary_dir.mkdir(parents=True, exist_ok=True)

def step_key(path: Path) -> int:
    name = path.parent.parent.name
    try:
        return int(name.split("-")[-1])
    except Exception:
        return -1

files = sorted(result_root.glob("checkpoint-*/summary/all_results.csv"), key=step_key)
rows: list[dict[str, str]] = []
fieldnames: list[str] | None = None
for path in files:
    checkpoint = path.parent.parent.name
    with path.open(newline="") as fp:
        reader = csv.DictReader(fp)
        if not reader.fieldnames:
            continue
        current_fields = list(reader.fieldnames)
        if "checkpoint" not in current_fields:
            current_fields = ["checkpoint", *current_fields]
        if fieldnames is None:
            fieldnames = current_fields
        for row in reader:
            row = dict(row)
            row.setdefault("checkpoint", checkpoint)
            rows.append(row)

if fieldnames is None:
    raise SystemExit(f"no shard summaries found under {result_root}")

with (summary_dir / "all_results.csv").open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

trajectory_files = sorted(result_root.glob("checkpoint-*/summary/trajectory_stats_summary.csv"), key=step_key)
if trajectory_files:
    rows = []
    fieldnames = None
    for path in trajectory_files:
        checkpoint = path.parent.parent.name
        with path.open(newline="") as fp:
            reader = csv.DictReader(fp)
            if not reader.fieldnames:
                continue
            current_fields = list(reader.fieldnames)
            if "checkpoint" not in current_fields:
                current_fields = ["checkpoint", *current_fields]
            if fieldnames is None:
                fieldnames = current_fields
            for row in reader:
                row = dict(row)
                row.setdefault("checkpoint", checkpoint)
                rows.append(row)
    if fieldnames is not None:
        with (summary_dir / "trajectory_stats_summary.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

if failure_file.exists() and failure_file.stat().st_size > 0:
    raise SystemExit(f"failures recorded in {failure_file}")
PY
}

case "${TARGET}" in
  qwen3_06b_commonsense_simcot)
    MODEL_PATH="${STAGE_ROOT}/models/Qwen3-0.6B-Base"
    CHECKPOINT_ROOT="${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/outputs/simcot/commonsense_qwen3_06b__simcot/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    RESULT_ROOT="${STAGE_ROOT}/results/checkpoint_sweeps_commonsense_debug/qwen3_06b_simcot/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    EXPECTED_CKPTS=10
    PRJ_DIM=1024
    TRAJECTORY_LOSS_FACTOR=0.05
    JOB_LABEL="qwen3_06b_commonsense_sweep"
    ;;
  gpt2_commonsense_simcot)
    MODEL_PATH="${STAGE_ROOT}/models/gpt2"
    CHECKPOINT_ROOT="${STAGE_ROOT}/outputs/gpt2/simcot/commonsense_gpt2_latent_decoder-ddp__simcot/gpt2/ep_40/lr_0.003/seed_11"
    RESULT_ROOT="${STAGE_ROOT}/results/checkpoint_sweeps_commonsense_debug/gpt2_simcot/commonsense_gpt2_latent_decoder-ddp__simcot/gpt2/ep_40/lr_0.003/seed_11"
    EXPECTED_CKPTS=40
    PRJ_DIM=768
    TRAJECTORY_LOSS_FACTOR=0.1
    JOB_LABEL="gpt2_commonsense_sweep"
    ;;
  *)
    echo "[commonsense-sweep] unknown TARGET: ${TARGET}" >&2
    exit 2
    ;;
esac

FAILURE_FILE="${RESULT_ROOT}/sweep_failures.txt"

if [[ "${MERGE_ONLY}" == "1" ]]; then
  merge_csv "${RESULT_ROOT}" "${FAILURE_FILE}"
  echo "[commonsense-sweep] merged summaries for ${TARGET} -> ${RESULT_ROOT}/summary/all_results.csv"
  exit 0
fi

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[commonsense-sweep] model path is not ready: ${MODEL_PATH}" >&2
  exit 1
fi

mapfile -t CHECKPOINTS < <(find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' | sort -V)
if [[ ${#CHECKPOINTS[@]} -ne ${EXPECTED_CKPTS} ]]; then
  echo "[commonsense-sweep] expected ${EXPECTED_CKPTS} checkpoints, found ${#CHECKPOINTS[@]} under ${CHECKPOINT_ROOT}" >&2
  exit 1
fi

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
TASK_COUNT="${SLURM_ARRAY_TASK_COUNT:-1}"
if (( TASK_COUNT < 1 )); then
  echo "[commonsense-sweep] invalid task count: ${TASK_COUNT}" >&2
  exit 1
fi

start_index=$(( TASK_ID * ${#CHECKPOINTS[@]} / TASK_COUNT ))
end_index=$(( ((TASK_ID + 1) * ${#CHECKPOINTS[@]} / TASK_COUNT) - 1 ))
if (( start_index < 0 || start_index >= ${#CHECKPOINTS[@]} || end_index < start_index || end_index >= ${#CHECKPOINTS[@]} )); then
  echo "[commonsense-sweep] array task ${TASK_ID} maps outside checkpoint list" >&2
  exit 1
fi

echo "=========================================="
echo "Job ID       : ${SLURM_JOB_ID:-manual}"
echo "Array Task   : ${TASK_ID}"
echo "Task Count   : ${TASK_COUNT}"
echo "Job Name     : ${SLURM_JOB_NAME:-${JOB_LABEL}}"
echo "Partition    : ${SLURM_JOB_PARTITION:-debug}"
echo "Node         : ${SLURM_NODELIST:-local-shell}"
echo "Target       : ${TARGET}"
echo "Checkpoint root: ${CHECKPOINT_ROOT}"
echo "Result root    : ${RESULT_ROOT}"
echo "Datasets       : ${DATASETS}"
echo "Batch size     : ${BATCH_SIZE}"
echo "Assigned checkpoints:"
for ((idx = start_index; idx <= end_index; idx++)); do
  printf '  %s\n' "${CHECKPOINTS[${idx}]}"
done
echo "=========================================="

mkdir -p "${RESULT_ROOT}"
touch "${FAILURE_FILE}"

task_failed=0
for ((idx = start_index; idx <= end_index; idx++)); do
  ckpt_dir="${CHECKPOINTS[${idx}]}"
  ckpt_name="$(basename "${ckpt_dir}")"
  shard_dir="${RESULT_ROOT}/${ckpt_name}"

  if [[ "${SKIP_COMPLETED}" == "1" ]] && is_dataset_complete "${shard_dir}" "${DATASETS}"; then
    echo "[skip] ${TARGET}/${ckpt_name} already complete"
    continue
  fi

  mkdir -p "${shard_dir}"
  echo "[eval] ${TARGET}/${ckpt_name}"

  if ! python "${CODI_DIR}/test_multi_dataset.py" \
      --model_name_or_path "${MODEL_PATH}" \
      --ckpt_dir "${ckpt_dir}" \
      --datasets "${DATASETS}" \
      --num_runs "${NUM_RUNS}" \
      --result_dir "${shard_dir}" \
      --seed "${SEED}" \
      --model_max_length "${MODEL_MAX_LENGTH}" \
      --bf16 \
      --lora_r "${LORA_R}" \
      --lora_alpha "${LORA_ALPHA}" \
      --lora_init "${LORA_INIT}" \
      --batch_size "${BATCH_SIZE}" \
      --greedy "${GREEDY}" \
      --num_latent "${NUM_LATENT}" \
      --use_prj "${USE_PRJ}" \
      --prj_dim "${PRJ_DIM}" \
      --prj_no_ln "${PRJ_NO_LN}" \
      --prj_dropout "${PRJ_DROPOUT}" \
      --inf_latent_iterations "${INF_LATENT_ITERATIONS}" \
      --remove_eos "${REMOVE_EOS}" \
      --use_lora "${USE_LORA}" \
      --use_decoder "${USE_DECODER}" \
      --use_trajectory_consistency "${USE_TRAJECTORY_CONSISTENCY}" \
      --trajectory_space_type euclidean \
      --trajectory_radius_threshold "${TRAJECTORY_RADIUS_THRESHOLD}" \
      --trajectory_loss_factor "${TRAJECTORY_LOSS_FACTOR}" \
      --save_latents False; then
    append_failure "${TARGET} ${ckpt_name} failed" "${FAILURE_FILE}"
    task_failed=1
    continue
  fi

  if ! is_dataset_complete "${shard_dir}" "${DATASETS}"; then
    append_failure "${TARGET} ${ckpt_name} missing commonsense row" "${FAILURE_FILE}"
    task_failed=1
  fi
done

echo "=========================================="
echo "End Time     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Result root  : ${RESULT_ROOT}"
echo "=========================================="

exit "${task_failed}"
