#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODI_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VARIANT_OVERRIDE=""
FORCE_SINGLE_GPU=0
DRY_RUN=0
PER_DEVICE_BATCH_OVERRIDE=""
GRAD_ACC_OVERRIDE=""
NUM_EPOCHS_OVERRIDE=""
MAX_STEPS_OVERRIDE=""
NUM_LATENT_OVERRIDE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sircl)
      VARIANT_OVERRIDE="simcon_sircl"
      shift
      ;;
    --single-gpu)
      FORCE_SINGLE_GPU=1
      shift
      ;;
    --per-device-batch)
      if [[ $# -lt 2 ]]; then
        echo "Error: --per-device-batch requires an integer value"
        exit 1
      fi
      PER_DEVICE_BATCH_OVERRIDE="$2"
      shift 2
      ;;
    --grad-acc)
      if [[ $# -lt 2 ]]; then
        echo "Error: --grad-acc requires an integer value"
        exit 1
      fi
      GRAD_ACC_OVERRIDE="$2"
      shift 2
      ;;
    --epochs)
      if [[ $# -lt 2 ]]; then
        echo "Error: --epochs requires an integer value"
        exit 1
      fi
      NUM_EPOCHS_OVERRIDE="$2"
      shift 2
      ;;
    --max-steps)
      if [[ $# -lt 2 ]]; then
        echo "Error: --max-steps requires an integer value"
        exit 1
      fi
      MAX_STEPS_OVERRIDE="$2"
      shift 2
      ;;
    --num-latent)
      [[ $# -ge 2 ]] || { echo "Error: --num-latent requires a positive integer"; exit 2; }
      NUM_LATENT_OVERRIDE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --variant)
      if [[ $# -lt 2 ]]; then
        echo "Error: --variant requires a value: simcon or simcon_sircl"
        exit 1
      fi
      VARIANT_OVERRIDE="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: $0 [--sircl] [--single-gpu] [--per-device-batch N] [--grad-acc N] [--epochs N] [--max-steps N] [--num-latent N] [--dry-run] [--variant simcon|simcon_sircl]"
      exit 1
      ;;
  esac
done

if [[ -f "${CODI_DIR}/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${CODI_DIR}/config.env"
elif [[ "${DRY_RUN}" != "1" ]]; then
  echo "Error: config.env not found. Configure CODI/config.env before execution."
  exit 1
fi

VARIANT="${VARIANT_OVERRIDE:-${CODI_METHOD_VARIANT:-simcon}}"
case "${VARIANT}" in
  simcon|simcon_sircl) ;;
  *) echo "Error: --variant must be simcon or simcon_sircl"; exit 2 ;;
esac
NUM_LATENT="${NUM_LATENT_OVERRIDE:-${CODI_NUM_LATENT:-6}}"
if [[ ! "${NUM_LATENT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --num-latent must be a positive integer, got: ${NUM_LATENT}"
  exit 2
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  export CODI_ENV_CREATE_DIRS=0
fi
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] skipping environment activation and asset preparation"
else
  # shellcheck disable=SC1091
  source "${CODI_VENV_PATH}"
  if [[ "${CODI_PREPARE_ASSETS:-1}" == "0" ]]; then
    echo "[assets] skipping prepare_assets.sh because CODI_PREPARE_ASSETS=0"
  else
    bash "${SCRIPT_DIR}/prepare_assets.sh" --models llama1b --force-datasets
  fi
fi

export CODI_SAVE_DIR="${CODI_MULTIMODEL_SAVE_DIR}"
export CODI_RESULT_DIR="${CODI_MULTIMODEL_RESULT_DIR}"
export CODI_CACHE_DIR="${CODI_MULTIMODEL_CACHE_DIR}"

NNODES="${CODI_TRAIN_NNODES:-1}"
NPROC_PER_NODE="${CODI_TRAIN_NPROC_PER_NODE:-4}"
TARGET_NPROC_PER_NODE="${CODI_TARGET_NPROC_PER_NODE:-4}"
BASE_MASTER_PORT="${MASTER_PORT:-22501}"
SIRCL_MASTER_PORT="${CODI_SIRCL_MASTER_PORT:-22502}"
MODEL_PATH="${CODI_MM_LLAMA1B_PATH}"
MODEL_NAME="${MODEL_PATH##*/}"
EXPT_PREFIX="${CODI_MULTIMODEL_TAG}_gsm8k_llama1b"
EXPT_SUFFIX="${CODI_EXPT_SUFFIX:-}"
if [[ -n "${EXPT_SUFFIX}" && "${EXPT_SUFFIX}" != _* ]]; then
  EXPT_SUFFIX="_${EXPT_SUFFIX}"
fi
if [[ "${NUM_LATENT}" != "6" ]]; then
  EXPT_SUFFIX="_latent${NUM_LATENT}${EXPT_SUFFIX}"
fi
SEED="${CODI_SEED:-11}"
MODEL_MAX_LENGTH=512
PER_DEVICE_BATCH_DEFAULT=32
GRAD_ACC_DEFAULT=4
PER_DEVICE_BATCH="${PER_DEVICE_BATCH_OVERRIDE:-${CODI_PER_DEVICE_BATCH:-${PER_DEVICE_BATCH_DEFAULT}}}"
NUM_EPOCHS_DEFAULT=12
SIRCL_RADIUS_DEFAULT=2
SIRCL_LOSS_DEFAULT=0.1
case "${NUM_LATENT}" in
  16|32)
    # Preserve the historical long-chain recipes; epoch overrides can be
    # used to define a separate comparison with matched training schedules.
    GRAD_ACC_DEFAULT=1
    [[ "${VARIANT}" == "simcon" ]] && NUM_EPOCHS_DEFAULT=10
    [[ "${NUM_LATENT}" == "16" ]] && SIRCL_RADIUS_DEFAULT=6
    [[ "${NUM_LATENT}" == "32" ]] && SIRCL_RADIUS_DEFAULT=10
    SIRCL_LOSS_DEFAULT=0.05
    ;;
esac
GRAD_ACC="${GRAD_ACC_OVERRIDE:-${CODI_GRAD_ACC:-${GRAD_ACC_DEFAULT}}}"
NUM_EPOCHS="${NUM_EPOCHS_OVERRIDE:-${CODI_NUM_EPOCHS:-${NUM_EPOCHS_DEFAULT}}}"
LEARNING_RATE=0.0008
PRJ_DIM=2048
PRINT_REF_MODEL_STATS=False
SAVE_STRATEGY="${CODI_SAVE_STRATEGY:-epoch}"
SAVE_TOTAL_LIMIT="${CODI_SAVE_TOTAL_LIMIT:-${NUM_EPOCHS}}"
SAVE_STEPS="${CODI_SAVE_STEPS:-100}"
POST_TRAIN_EVAL="${CODI_POST_TRAIN_EVAL:-1}"
POST_TRAIN_DATASETS="${CODI_POST_TRAIN_DATASETS:-gsm8k math500 aime svamp gsm-hard asdiv}"
DEFAULT_EVAL_BATCH_SIZE=16
EVAL_BATCH_SIZE="${CODI_EVAL_BATCH_SIZE:-${DEFAULT_EVAL_BATCH_SIZE}}"
SIRCL_SPACE_TYPE="${CODI_SIRCL_SPACE_TYPE:-euclidean}"
SIRCL_RADIUS_THRESHOLD="${CODI_SIRCL_RADIUS_THRESHOLD:-${SIRCL_RADIUS_DEFAULT}}"
SIRCL_LOSS_FACTOR="${CODI_SIRCL_LOSS_FACTOR:-${SIRCL_LOSS_DEFAULT}}"

if [[ "${FORCE_SINGLE_GPU}" == "1" ]]; then
  NPROC_PER_NODE=1
fi

if (( TARGET_NPROC_PER_NODE <= 0 || NPROC_PER_NODE <= 0 )); then
  echo "Invalid GPU config: TARGET_NPROC_PER_NODE=${TARGET_NPROC_PER_NODE}, NPROC_PER_NODE=${NPROC_PER_NODE}"
  exit 1
fi

if (( PER_DEVICE_BATCH <= 0 || GRAD_ACC <= 0 || NUM_EPOCHS <= 0 )); then
  echo "Invalid train config: PER_DEVICE_BATCH=${PER_DEVICE_BATCH}, GRAD_ACC=${GRAD_ACC}, NUM_EPOCHS=${NUM_EPOCHS}"
  exit 1
fi

if (( TARGET_NPROC_PER_NODE % NPROC_PER_NODE != 0 )); then
  echo "Current setup is unsupported because TARGET_NPROC_PER_NODE (${TARGET_NPROC_PER_NODE}) is not divisible by NPROC_PER_NODE (${NPROC_PER_NODE})"
  exit 1
fi

GRAD_ACC_EFFECTIVE=$((GRAD_ACC * TARGET_NPROC_PER_NODE / NPROC_PER_NODE))
GLOBAL_BATCH_EFFECTIVE=$((PER_DEVICE_BATCH * NPROC_PER_NODE * GRAD_ACC_EFFECTIVE))

if [[ "${DRY_RUN}" != "1" && ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model path is not ready: ${MODEL_PATH}"
  echo "Run: bash CODI/train_on_gsm8k_dataset/prepare_assets.sh --models llama1b --force-datasets"
  exit 1
fi

is_post_train_eval_enabled() {
  case "${POST_TRAIN_EVAL}" in
    0|false|FALSE|no|NO)
      return 1
      ;;
    *)
      return 0
      ;;
  esac
}

run_post_train_eval() {
  local variant_name="$1"
  local checkpoint_root="$2"
  local sweep_result_dir="$3"
  local -a checkpoints=()
  local ckpt_dir

  if [[ "${DRY_RUN}" == "1" ]]; then
    checkpoints=("${checkpoint_root}/checkpoint-DRY_RUN")
  elif [[ ! -d "${checkpoint_root}" ]]; then
    echo "Checkpoint root does not exist for ${variant_name}: ${checkpoint_root}"
    exit 1
  fi

  if [[ "${DRY_RUN}" != "1" ]]; then
    while IFS= read -r ckpt_dir; do
      checkpoints+=("${ckpt_dir}")
    done < <(find "${checkpoint_root}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' | sort -V)
  fi

  if [[ ${#checkpoints[@]} -eq 0 ]]; then
    echo "No checkpoint-* directories found for ${variant_name} under: ${checkpoint_root}"
    exit 1
  fi

  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${sweep_result_dir}"
  fi

  echo "=================================================================="
  echo "Variant               : ${variant_name}"
  echo "Post-train datasets   : ${POST_TRAIN_DATASETS}"
  echo "Sweep result dir      : ${sweep_result_dir}"
  echo "Checkpoint count      : ${#checkpoints[@]}"
  echo "Eval batch size       : ${EVAL_BATCH_SIZE}"
  echo "=================================================================="

  pushd "${CODI_DIR}" >/dev/null
  for ckpt_dir in "${checkpoints[@]}"; do
    echo "[eval][${variant_name}] $(basename "${ckpt_dir}")"
    local -a eval_cmd=(
      python "${CODI_DIR}/test_multi_dataset.py"
      --model_name_or_path "${MODEL_PATH}"
      --ckpt_dir "${ckpt_dir}"
      --datasets "${POST_TRAIN_DATASETS}"
      --num_runs 1
      --result_dir "${sweep_result_dir}"
      --seed "${SEED}"
      --model_max_length "${MODEL_MAX_LENGTH}"
      --bf16
      --lora_r 128
      --lora_alpha 32
      --lora_init
      --batch_size "${EVAL_BATCH_SIZE}"
      --greedy True
      --num_latent "${NUM_LATENT}"
      --use_prj True
      --prj_dim "${PRJ_DIM}"
      --prj_no_ln False
      --prj_dropout 0.0
      --inf_latent_iterations "${NUM_LATENT}"
      --remove_eos True
      --use_lora True
    )
    if [[ "${DRY_RUN}" == "1" ]]; then
      printf '[dry-run][eval] '
      printf '%q ' "${eval_cmd[@]}"
      printf '\n'
    else
      "${eval_cmd[@]}"
    fi
  done
  popd >/dev/null
}

run_variant() {
  local variant_name="$1"
  local use_trajectory="$2"
  local master_port="$3"
  local expt_name="${EXPT_PREFIX}_${variant_name}${EXPT_SUFFIX}"
  local checkpoint_root="${CODI_SAVE_DIR}/${expt_name}/${MODEL_NAME}/ep_${NUM_EPOCHS}/lr_${LEARNING_RATE}/seed_${SEED}"
  local sweep_result_dir="${CODI_MULTIMODEL_RESULT_DIR}/checkpoint_sweeps/${expt_name}/${MODEL_NAME}/ep_${NUM_EPOCHS}/lr_${LEARNING_RATE}/seed_${SEED}"
  local -a train_cmd=(
    torchrun
    --nnodes "${NNODES}"
    --master_port "${master_port}"
    --nproc_per_node "${NPROC_PER_NODE}"
    "${CODI_DIR}/train.py"
    --output_dir "${CODI_SAVE_DIR}"
    --expt_name "${expt_name}"
    --logging_dir "${CODI_MULTIMODEL_LOG_DIR}/${expt_name}"
    --logging_steps 10
    --model_name_or_path "${MODEL_PATH}"
    --data_name icot
    --seed "${SEED}"
    --model_max_length "${MODEL_MAX_LENGTH}"
    --per_device_train_batch_size "${PER_DEVICE_BATCH}"
    --gradient_accumulation_steps "${GRAD_ACC_EFFECTIVE}"
    --bf16
    --num_train_epochs "${NUM_EPOCHS}"
    --learning_rate "${LEARNING_RATE}"
    --max_grad_norm 2.0
    --use_lora True
    --lora_r 128
    --lora_alpha 32
    --lora_init
    --save_strategy "${SAVE_STRATEGY}"
  )

  if [[ -n "${MAX_STEPS_OVERRIDE}" ]]; then
    train_cmd+=(--max_steps "${MAX_STEPS_OVERRIDE}")
  fi

  if [[ "${SAVE_STRATEGY}" == "steps" ]]; then
    train_cmd+=(--save_steps "${SAVE_STEPS}")
  fi

  train_cmd+=(
    --save_total_limit "${SAVE_TOTAL_LIMIT}"
    --save_safetensors False
    --weight_decay 0.1
    --warmup_ratio 0.03
    --lr_scheduler_type cosine
    --do_train
    --report_to tensorboard
    --num_latent "${NUM_LATENT}"
    --logging_strategy steps
    --use_prj True
    --prj_dim "${PRJ_DIM}"
    --prj_dropout 0.0
    --distill_loss_div_std True
    --exp_mode False
    --exp_data_num 200
    --remove_eos True
    --distill_loss_factor 20
    --print_ref_model_stats "${PRINT_REF_MODEL_STATS}"
    --max_token_num 200
    --use_decoder True
    --use_trajectory_consistency "${use_trajectory}"
    --ddp_find_unused_parameters False
  )

  if [[ "${use_trajectory}" == "True" ]]; then
    train_cmd+=(
      --trajectory_space_type "${SIRCL_SPACE_TYPE}"
      --trajectory_radius_threshold "${SIRCL_RADIUS_THRESHOLD}"
      --trajectory_loss_factor "${SIRCL_LOSS_FACTOR}"
    )
  fi

  echo "=================================================================="
  echo "Variant               : ${variant_name}"
  echo "Stage root            : ${CODI_MULTIMODEL_ROOT}"
  echo "Model path            : ${MODEL_PATH}"
  echo "Output dir            : ${CODI_SAVE_DIR}"
  echo "Result dir            : ${CODI_RESULT_DIR}"
  echo "Cache dir             : ${CODI_CACHE_DIR}"
  echo "Expt name             : ${expt_name}"
  echo "GPUs/node             : ${NPROC_PER_NODE}"
  echo "Reference GPUs/node   : ${TARGET_NPROC_PER_NODE}"
  echo "Per-device batch      : ${PER_DEVICE_BATCH}"
  echo "Grad accum (base)     : ${GRAD_ACC}"
  echo "Grad accum (effective): ${GRAD_ACC_EFFECTIVE}"
  echo "Num epochs            : ${NUM_EPOCHS}"
  echo "Train / inference T   : ${NUM_LATENT} / ${NUM_LATENT}"
  echo "Global batch effective: ${GLOBAL_BATCH_EFFECTIVE}"
  echo "Master port           : ${master_port}"
  echo "Use decoder           : True"
  echo "Use trajectory        : ${use_trajectory}"
  echo "Save strategy         : ${SAVE_STRATEGY}"
  echo "Save total limit      : ${SAVE_TOTAL_LIMIT}"
  echo "Save steps            : ${SAVE_STEPS} (used when strategy=steps)"
  echo "Post-train datasets   : ${POST_TRAIN_DATASETS}"
  echo "Checkpoint root       : ${checkpoint_root}"
  echo "Sweep result dir      : ${sweep_result_dir}"
  if [[ "${use_trajectory}" == "True" ]]; then
    echo "SIRCL space type      : ${SIRCL_SPACE_TYPE}"
    echo "SIRCL radius threshold: ${SIRCL_RADIUS_THRESHOLD}"
    echo "SIRCL loss factor     : ${SIRCL_LOSS_FACTOR}"
  fi
  echo "=================================================================="

  pushd "${CODI_DIR}" >/dev/null
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run][train] '
    printf '%q ' "${train_cmd[@]}"
    printf '\n'
  else
    "${train_cmd[@]}"
  fi
  popd >/dev/null

  if is_post_train_eval_enabled; then
    run_post_train_eval "${variant_name}" "${checkpoint_root}" "${sweep_result_dir}"
  else
    echo "Post-train checkpoint evaluation is disabled by CODI_POST_TRAIN_EVAL=${POST_TRAIN_EVAL}"
  fi
}

echo "=================================================================="
echo "Selected variant      : ${VARIANT}"
echo "Model path            : ${MODEL_PATH}"
echo "Base master port      : ${BASE_MASTER_PORT}"
echo "SIRCL master port     : ${SIRCL_MASTER_PORT}"
echo "SIRCL loss factor     : ${SIRCL_LOSS_FACTOR}"
echo "=================================================================="

case "${VARIANT}" in
  simcon)
    run_variant "simcon" "False" "${BASE_MASTER_PORT}"
    ;;
  simcon_sircl)
    run_variant "simcon_sircl" "True" "${SIRCL_MASTER_PORT}"
    ;;
  *)
    echo "Unsupported variant: ${VARIANT}"
    echo "Expected one of: simcon, simcon_sircl"
    exit 1
    ;;
esac
