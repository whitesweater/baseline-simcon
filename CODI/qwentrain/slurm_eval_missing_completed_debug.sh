#!/bin/bash
# Evaluate completed-but-missing-result CODI checkpoints on the Slurm debug queue.
#
# Submit examples:
#   sbatch --export=ALL,TARGET=qwen3_06b_simcot --array=0-9 CODI/qwentrain/slurm_eval_missing_completed_debug.sh
#   sbatch --export=ALL,TARGET=qwen3_06b_simcot_sircl --array=0-9 CODI/qwentrain/slurm_eval_missing_completed_debug.sh
#   sbatch --export=ALL,TARGET=qwen3_06b_codi --array=0-9 CODI/qwentrain/slurm_eval_missing_completed_debug.sh
#   sbatch --export=ALL,TARGET=qwen3_06b_codi_sircl --array=0-9 CODI/qwentrain/slurm_eval_missing_completed_debug.sh
#   sbatch --export=ALL,TARGET=gpt2_codi --array=0-7 CODI/qwentrain/slurm_eval_missing_completed_debug.sh
#   sbatch --export=ALL,TARGET=gpt2_codi_sircl --array=0-7 CODI/qwentrain/slurm_eval_missing_completed_debug.sh

#SBATCH -p debug
#SBATCH -J codi_missing_eval
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/missing_completed_debug_eval/slurm_%x_%A_%a.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/missing_completed_debug_eval/slurm_%x_%A_%a.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --array=0-0
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI

set -euo pipefail

BASELINE_ROOT="/hpc2hdd/home/yhao481/jhupload/proj/baseline"
CODI_DIR="${BASELINE_ROOT}/CODI"
STAGE_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
LOG_ROOT="${STAGE_ROOT}/logs/missing_completed_debug_eval"
TARGET="${TARGET:?Set TARGET to qwen3_06b_simcot, qwen3_06b_simcot_sircl, qwen3_06b_codi, qwen3_06b_codi_sircl, gpt2_codi, or gpt2_codi_sircl}"

EVAL_DATASETS="${CODI_POST_TRAIN_DATASETS:-gsm8k math500 aime svamp gsm-hard asdiv}"
SEED="${SEED:-11}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
TASK_COUNT="${EVAL_TASK_COUNT:-${SLURM_ARRAY_TASK_COUNT:-1}}"
DRY_RUN="${DRY_RUN:-0}"

case "${TARGET}" in
  qwen3_06b_simcot)
    MODEL_PATH="${STAGE_ROOT}/models/Qwen3-0.6B-Base"
    CHECKPOINT_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/outputs/qwen3_06b/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    RESULT_ROOT="${STAGE_ROOT}/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    EXPECTED_CHECKPOINT_COUNT="${EXPECTED_CHECKPOINT_COUNT:-10}"
    EVAL_BATCH_SIZE="${CODI_EVAL_BATCH_SIZE:-32}"
    PRJ_DIM=1024
    USE_DECODER=True
    USE_TRAJECTORY_CONSISTENCY=False
    TRAJECTORY_LOSS_FACTOR=0.05
    ;;
  qwen3_06b_simcot_sircl)
    MODEL_PATH="${STAGE_ROOT}/models/Qwen3-0.6B-Base"
    CHECKPOINT_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/outputs/simcot_sircl/qwen3_06b__simcot_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    RESULT_ROOT="${STAGE_ROOT}/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    EXPECTED_CHECKPOINT_COUNT="${EXPECTED_CHECKPOINT_COUNT:-10}"
    EVAL_BATCH_SIZE="${CODI_EVAL_BATCH_SIZE:-32}"
    PRJ_DIM=1024
    USE_DECODER=True
    USE_TRAJECTORY_CONSISTENCY=True
    TRAJECTORY_LOSS_FACTOR=0.05
    ;;
  qwen3_06b_codi)
    MODEL_PATH="${STAGE_ROOT}/models/Qwen3-0.6B-Base"
    CHECKPOINT_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/outputs/codi/qwen3_06b__codi/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    RESULT_ROOT="${STAGE_ROOT}/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    EXPECTED_CHECKPOINT_COUNT="${EXPECTED_CHECKPOINT_COUNT:-10}"
    EVAL_BATCH_SIZE="${CODI_EVAL_BATCH_SIZE:-32}"
    PRJ_DIM=1024
    USE_DECODER=False
    USE_TRAJECTORY_CONSISTENCY=False
    TRAJECTORY_LOSS_FACTOR=0.05
    ;;
  qwen3_06b_codi_sircl)
    MODEL_PATH="${STAGE_ROOT}/models/Qwen3-0.6B-Base"
    CHECKPOINT_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/outputs/codi_sircl/qwen3_06b__codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    RESULT_ROOT="${STAGE_ROOT}/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11"
    EXPECTED_CHECKPOINT_COUNT="${EXPECTED_CHECKPOINT_COUNT:-10}"
    EVAL_BATCH_SIZE="${CODI_EVAL_BATCH_SIZE:-32}"
    PRJ_DIM=1024
    USE_DECODER=False
    USE_TRAJECTORY_CONSISTENCY=True
    TRAJECTORY_LOSS_FACTOR=0.05
    ;;
  gpt2_codi)
    MODEL_PATH="${STAGE_ROOT}/models/gpt2"
    CHECKPOINT_ROOT="${STAGE_ROOT}/outputs/gpt2/codi/gsm8k_gpt_latent_decoder-2-ddp__codi/gpt2/ep_40/lr_0.003/seed_11"
    RESULT_ROOT="${STAGE_ROOT}/results/checkpoint_sweeps_debug_shards/gpt2_codi/gsm8k_gpt_latent_decoder-2-ddp__codi/gpt2/ep_40/lr_0.003/seed_11"
    EXPECTED_CHECKPOINT_COUNT="${EXPECTED_CHECKPOINT_COUNT:-40}"
    EVAL_BATCH_SIZE="${CODI_EVAL_BATCH_SIZE:-32}"
    PRJ_DIM=768
    USE_DECODER=False
    USE_TRAJECTORY_CONSISTENCY=False
    TRAJECTORY_LOSS_FACTOR=0.1
    ;;
  gpt2_codi_sircl)
    MODEL_PATH="${STAGE_ROOT}/models/gpt2"
    CHECKPOINT_ROOT="${STAGE_ROOT}/outputs/gpt2/codi_sircl/gsm8k_gpt_latent_decoder-2-ddp__codi_sircl/gpt2/ep_40/lr_0.003/seed_11"
    RESULT_ROOT="${STAGE_ROOT}/results/checkpoint_sweeps_debug_shards/gpt2_codi_sircl/gsm8k_gpt_latent_decoder-2-ddp__codi_sircl/gpt2/ep_40/lr_0.003/seed_11"
    EXPECTED_CHECKPOINT_COUNT="${EXPECTED_CHECKPOINT_COUNT:-40}"
    EVAL_BATCH_SIZE="${CODI_EVAL_BATCH_SIZE:-32}"
    PRJ_DIM=768
    USE_DECODER=False
    USE_TRAJECTORY_CONSISTENCY=True
    TRAJECTORY_LOSS_FACTOR=0.1
    ;;
  *)
    echo "Unknown TARGET: ${TARGET}" >&2
    exit 2
    ;;
esac

echo "=========================================="
echo "Job ID       : ${SLURM_JOB_ID:-manual}"
echo "Array Task   : ${TASK_ID}"
echo "Task Count   : ${TASK_COUNT}"
echo "Job Name     : ${SLURM_JOB_NAME:-codi_missing_eval}"
echo "Partition    : ${SLURM_JOB_PARTITION:-debug}"
echo "Node         : ${SLURM_NODELIST:-local-shell}"
echo "Target       : ${TARGET}"
echo "Start Time   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Checkpoint root: ${CHECKPOINT_ROOT}"
echo "Result root    : ${RESULT_ROOT}"
echo "Datasets       : ${EVAL_DATASETS}"
echo "Batch size     : ${EVAL_BATCH_SIZE}"
echo "use_decoder    : ${USE_DECODER}"
echo "use_traj       : ${USE_TRAJECTORY_CONSISTENCY}"
echo "=========================================="

mkdir -p "${LOG_ROOT}" "${RESULT_ROOT}"

# shellcheck disable=SC1091
source "${BASELINE_ROOT}/.venv/bin/activate"

export PYTHONUNBUFFERED=1
export HF_HOME="${STAGE_ROOT}/hf_home"
export HF_DATASETS_CACHE="${STAGE_ROOT}/hf_datasets_cache"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export MODELSCOPE_CACHE="${STAGE_ROOT}/modelscope_cache"
export CODI_CACHE_DIR="${STAGE_ROOT}/cache"
export CODI_TOKENIZED_CACHE_DIR="${CODI_CACHE_DIR}/tokenized"
export CODI_GSM8K_AUG_CACHE_DIR="${HF_DATASETS_CACHE}"
export CODI_GSM8K_AUG_HF_ID="zen-E/GSM8k-Aug"
export CODI_SAVE_DIR="${STAGE_ROOT}/outputs"
export CODI_RESULT_DIR="${STAGE_ROOT}/results"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model path is not ready: ${MODEL_PATH}" >&2
  exit 1
fi

mapfile -t CHECKPOINTS < <(
  find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' | sort -V
)

if [[ ${#CHECKPOINTS[@]} -ne ${EXPECTED_CHECKPOINT_COUNT} ]]; then
  echo "Expected ${EXPECTED_CHECKPOINT_COUNT} checkpoints, found ${#CHECKPOINTS[@]} under ${CHECKPOINT_ROOT}" >&2
  exit 1
fi

is_checkpoint_ready() {
  local ckpt_dir="$1"
  [[ -f "${ckpt_dir}/trainer_state.json" ]] || return 1
  [[ -f "${ckpt_dir}/pytorch_model.bin" || -f "${ckpt_dir}/model.safetensors" ]]
}

is_dataset_complete() {
  local shard_dir="$1"
  local dataset="$2"
  local csv_path="${shard_dir}/summary/all_results.csv"

  [[ -f "${csv_path}" ]] || return 1
  awk -F, -v dataset="${dataset}" 'NR > 1 && $2 == dataset { found = 1 } END { exit found ? 0 : 1 }' "${csv_path}"
}

is_shard_complete() {
  local shard_dir="$1"
  local dataset

  for dataset in ${EVAL_DATASETS}; do
    is_dataset_complete "${shard_dir}" "${dataset}" || return 1
  done
}

all_shards_complete() {
  local ckpt_dir ckpt_name
  for ckpt_dir in "${CHECKPOINTS[@]}"; do
    ckpt_name="$(basename "${ckpt_dir}")"
    is_shard_complete "${RESULT_ROOT}/${ckpt_name}" || return 1
  done
}

write_combined_summaries() {
  if ! all_shards_complete; then
    echo "[summary] not all shards complete yet; skip combined summary"
    return 0
  fi

  local lock_path="${RESULT_ROOT}/.summary.lock"
  (
    flock 9
    TARGET="${TARGET}" RESULT_ROOT="${RESULT_ROOT}" CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" python - <<'PY'
import csv
import json
import os
from pathlib import Path

target = os.environ["TARGET"]
result_root = Path(os.environ["RESULT_ROOT"])
checkpoint_root = Path(os.environ["CHECKPOINT_ROOT"])
summary_dir = result_root / "summary"
summary_dir.mkdir(parents=True, exist_ok=True)

checkpoints = sorted(
    [p.name for p in checkpoint_root.glob("checkpoint-*") if p.is_dir()],
    key=lambda x: int(x.split("-")[-1]),
)

out_path = summary_dir / "all_results.csv"
tmp_path = out_path.with_suffix(".csv.tmp")

fieldnames = None
rows = []
for ckpt in checkpoints:
    csv_path = result_root / ckpt / "summary" / "all_results.csv"
    if not csv_path.exists():
        continue
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if fieldnames is None:
            fieldnames = ["checkpoint"] + list(reader.fieldnames or [])
        for row in reader:
            rows.append({"checkpoint": ckpt, **row})

if fieldnames is None:
    raise SystemExit("no shard result CSVs found")

with tmp_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
tmp_path.replace(out_path)

traj_path = summary_dir / "trajectory_stats_summary.csv"
traj_tmp = traj_path.with_suffix(".csv.tmp")
traj_fields = [
    "checkpoint", "dataset", "run_id", "num_batches", "total_samples",
    "radius_threshold", "radius_max", "radius_mean", "radius_mean_std",
    "radius_std_mean", "violation_count_total", "violation_rate_mean",
    "violation_rate_max", "trajectory_stats_path",
]
traj_rows = []
for ckpt in checkpoints:
    model_dir = result_root / ckpt / "models"
    if not model_dir.exists():
        continue
    for stats_file in model_dir.glob("*/*/run_*/trajectory_stats.json"):
        # models/<model>/<dataset>/run_<id>/trajectory_stats.json
        dataset = stats_file.parents[1].name
        run_name = stats_file.parent.name
        with stats_file.open() as f:
            stats = json.load(f)
        traj_rows.append({
            "checkpoint": ckpt,
            "dataset": dataset,
            "run_id": run_name.replace("run_", ""),
            "num_batches": stats.get("num_batches", ""),
            "total_samples": stats.get("total_samples", ""),
            "radius_threshold": stats.get("radius_threshold", stats.get("threshold", "")),
            "radius_max": stats.get("radius_max", ""),
            "radius_mean": stats.get("radius_mean", ""),
            "radius_mean_std": stats.get("radius_mean_std", ""),
            "radius_std_mean": stats.get("radius_std_mean", ""),
            "violation_count_total": stats.get("violation_count_total", ""),
            "violation_rate_mean": stats.get("violation_rate_mean", ""),
            "violation_rate_max": stats.get("violation_rate_max", ""),
            "trajectory_stats_path": str(stats_file),
        })

with traj_tmp.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=traj_fields)
    writer.writeheader()
    writer.writerows(traj_rows)
traj_tmp.replace(traj_path)

print(f"[summary] target={target} rows={len(rows)} wrote {out_path}")
print(f"[summary] target={target} trajectory_rows={len(traj_rows)} wrote {traj_path}")
PY
  ) 9>"${lock_path}"
}

run_checkpoint_eval() {
  local ckpt_dir="$1"
  local ckpt_name
  local shard_dir

  ckpt_name="$(basename "${ckpt_dir}")"
  shard_dir="${RESULT_ROOT}/${ckpt_name}"

  if ! is_checkpoint_ready "${ckpt_dir}"; then
    echo "[error] Checkpoint is not ready: ${ckpt_dir}" >&2
    return 1
  fi

  if is_shard_complete "${shard_dir}"; then
    echo "[skip] complete shard exists: ${shard_dir}"
    return 0
  fi

  mkdir -p "${shard_dir}"

  echo "------------------------------------------"
  echo "Evaluating ${ckpt_name}"
  echo "Checkpoint : ${ckpt_dir}"
  echo "Shard dir  : ${shard_dir}"
  echo "------------------------------------------"

  local failed=0
  local dataset

  for dataset in ${EVAL_DATASETS}; do
    if is_dataset_complete "${shard_dir}" "${dataset}"; then
      echo "[skip] ${ckpt_name}/${dataset} already complete"
      continue
    fi

    echo "[eval] ${ckpt_name}/${dataset}"
    if ! python "${CODI_DIR}/test_multi_dataset.py" \
        --model_name_or_path "${MODEL_PATH}" \
        --ckpt_dir "${ckpt_dir}" \
        --datasets "${dataset}" \
        --num_runs 1 \
        --result_dir "${shard_dir}" \
        --seed "${SEED}" \
        --model_max_length 512 \
        --bf16 \
        --lora_r 128 \
        --lora_alpha 32 \
        --lora_init \
        --batch_size "${EVAL_BATCH_SIZE}" \
        --greedy True \
        --num_latent 6 \
        --use_prj True \
        --prj_dim "${PRJ_DIM}" \
        --prj_no_ln False \
        --prj_dropout 0.0 \
        --inf_latent_iterations 6 \
        --remove_eos True \
        --use_lora True \
        --use_decoder "${USE_DECODER}" \
        --use_trajectory_consistency "${USE_TRAJECTORY_CONSISTENCY}" \
        --trajectory_space_type euclidean \
        --trajectory_radius_threshold 2 \
        --trajectory_loss_factor "${TRAJECTORY_LOSS_FACTOR}" \
        --save_latents False; then
      echo "[error] ${ckpt_name}/${dataset} python process failed" >&2
      failed=1
      continue
    fi

    if ! is_dataset_complete "${shard_dir}" "${dataset}"; then
      echo "[error] ${ckpt_name}/${dataset} did not produce a result row" >&2
      failed=1
    fi
  done

  return "${failed}"
}

if (( TASK_COUNT < 1 )); then
  echo "Invalid task count: ${TASK_COUNT}" >&2
  exit 1
fi

start_index=$(( TASK_ID * ${#CHECKPOINTS[@]} / TASK_COUNT ))
end_index=$(( ((TASK_ID + 1) * ${#CHECKPOINTS[@]} / TASK_COUNT) - 1 ))

if (( start_index < 0 || start_index >= ${#CHECKPOINTS[@]} || end_index < start_index || end_index >= ${#CHECKPOINTS[@]} )); then
  echo "Array task ${TASK_ID} maps outside checkpoint list"
  exit 0
fi

echo "Assigned checkpoints:"
for ((idx = start_index; idx <= end_index; idx++)); do
  printf '  %s\n' "${CHECKPOINTS[${idx}]}"
done

if [[ "${DRY_RUN}" == "1" || "${DRY_RUN}" == "true" ]]; then
  echo "DRY_RUN enabled; exiting before evaluation"
  exit 0
fi

pushd "${CODI_DIR}" >/dev/null
task_failed=0
for ((idx = start_index; idx <= end_index; idx++)); do
  if ! run_checkpoint_eval "${CHECKPOINTS[${idx}]}"; then
    task_failed=1
  fi
done
popd >/dev/null

write_combined_summaries

echo "=========================================="
echo "End Time     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

exit "${task_failed}"
