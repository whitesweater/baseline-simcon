#!/bin/bash
#SBATCH -p debug
#SBATCH -J gpt2_sircl_eval
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/gpt2_simcot_sircl_debug_eval/slurm_%A_%a.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/gpt2_simcot_sircl_debug_eval/slurm_%A_%a.err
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
MODEL_PATH="${STAGE_ROOT}/models/gpt2"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${STAGE_ROOT}/outputs/gpt2/gsm8k_gpt_latent_decoder-2-ddp/gpt2/ep_40/lr_0.003/seed_11}"
RESULT_ROOT="${RESULT_ROOT:-${STAGE_ROOT}/results/checkpoint_sweeps_debug_shards/gpt2_simcot_sircl/gsm8k_gpt_latent_decoder-2-ddp/gpt2/ep_40/lr_0.003/seed_11}"
LOG_ROOT="${STAGE_ROOT}/logs/gpt2_simcot_sircl_debug_eval"

EVAL_DATASETS="${CODI_POST_TRAIN_DATASETS:-gsm8k math500 aime svamp gsm-hard asdiv}"
EVAL_BATCH_SIZE="${CODI_EVAL_BATCH_SIZE:-32}"
EXPECTED_CHECKPOINT_COUNT="${EXPECTED_CHECKPOINT_COUNT:-2}"
INF_LATENT_ITERATIONS="${INF_LATENT_ITERATIONS:-6}"
GREEDY="${GREEDY:-True}"
USE_TRAJECTORY_CONSISTENCY="${USE_TRAJECTORY_CONSISTENCY:-True}"
SEED="${SEED:-11}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
TASK_COUNT="${EVAL_TASK_COUNT:-${SLURM_ARRAY_TASK_COUNT:-1}}"

echo "=========================================="
echo "Job ID       : ${SLURM_JOB_ID:-manual}"
echo "Array Task   : ${TASK_ID}"
echo "Task Count   : ${TASK_COUNT}"
echo "Job Name     : ${SLURM_JOB_NAME:-gpt2_sircl_eval}"
echo "Partition    : ${SLURM_JOB_PARTITION:-debug}"
echo "Node         : ${SLURM_NODELIST:-local-shell}"
echo "GPUs         : ${SLURM_GPUS_ON_NODE:-1}"
echo "Start Time   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Checkpoint root: ${CHECKPOINT_ROOT}"
echo "Result root    : ${RESULT_ROOT}"
echo "Datasets       : ${EVAL_DATASETS}"
echo "Batch size     : ${EVAL_BATCH_SIZE}"
echo "Inf iterations : ${INF_LATENT_ITERATIONS}"
echo "Greedy decode  : ${GREEDY}"
echo "SIRCL flag     : ${USE_TRAJECTORY_CONSISTENCY}"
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
  local ckpt_dir
  local ckpt_name

  for ckpt_dir in "${CHECKPOINTS[@]}"; do
    ckpt_name="$(basename "${ckpt_dir}")"
    is_shard_complete "${RESULT_ROOT}/${ckpt_name}" || return 1
  done
}

write_combined_summary() {
  local summary_dir="${RESULT_ROOT}/summary"
  local out_path="${summary_dir}/all_results.csv"
  local tmp_path="${out_path}.tmp"
  local ckpt_dir
  local ckpt_name
  local csv_path

  mkdir -p "${summary_dir}"
  printf 'checkpoint,model,dataset,run_id,accuracy,total_samples,correct,elapsed_time_sec,ms_per_sample,avg_output_tokens,timestamp\n' > "${tmp_path}"

  for ckpt_dir in "${CHECKPOINTS[@]}"; do
    ckpt_name="$(basename "${ckpt_dir}")"
    csv_path="${RESULT_ROOT}/${ckpt_name}/summary/all_results.csv"
    if [[ -f "${csv_path}" ]]; then
      awk -F, -v ckpt="${ckpt_name}" 'NR > 1 { print ckpt "," $0 }' "${csv_path}" >> "${tmp_path}"
    fi
  done

  mv "${tmp_path}" "${out_path}"
  echo "[summary] wrote ${out_path}"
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
        --greedy "${GREEDY}" \
        --num_latent 6 \
        --use_prj True \
        --prj_dim 768 \
        --prj_no_ln False \
        --prj_dropout 0.0 \
        --inf_latent_iterations "${INF_LATENT_ITERATIONS}" \
        --remove_eos True \
        --use_lora True \
        --use_decoder True \
        --use_trajectory_consistency "${USE_TRAJECTORY_CONSISTENCY}" \
        --trajectory_space_type euclidean \
        --trajectory_radius_threshold 2 \
        --trajectory_loss_factor 0.1 \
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
  echo "Array task ${TASK_ID} maps outside checkpoint list" >&2
  exit 1
fi

echo "Assigned checkpoints:"
for ((idx = start_index; idx <= end_index; idx++)); do
  printf '  %s\n' "${CHECKPOINTS[${idx}]}"
done

pushd "${CODI_DIR}" >/dev/null
task_failed=0
for ((idx = start_index; idx <= end_index; idx++)); do
  if ! run_checkpoint_eval "${CHECKPOINTS[${idx}]}"; then
    task_failed=1
  fi
done
popd >/dev/null

if (( task_failed == 0 )) && all_shards_complete; then
  write_combined_summary
fi

echo "=========================================="
echo "End Time     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

exit "${task_failed}"
