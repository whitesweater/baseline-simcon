#!/usr/bin/env bash
# Slurm wrapper for commonsense SimCoT+SIRCL training on Qwen3-0.6B or GPT-2.
# Submit examples:
#   sbatch --job-name=codi_comm_qwen_sircl --export=ALL,TARGET=qwen3_06b_commonsense_simcot_sircl CODI/qwentrain/slurm_train_commonsense_sircl.sh
#   sbatch --job-name=codi_comm_gpt2_sircl --export=ALL,TARGET=gpt2_commonsense_simcot_sircl CODI/qwentrain/slurm_train_commonsense_sircl.sh
#SBATCH -p i64m1tga800u
#SBATCH -J codi_comm_sircl_train
#SBATCH -o /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/commonsense_sircl_train/slurm_%x_%j.out
#SBATCH -e /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/logs/commonsense_sircl_train/slurm_%x_%j.err
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:4
#SBATCH --mem=240G
#SBATCH --time=04:00:00
#SBATCH -D /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI
set -euo pipefail

ROOT="${ROOT:-/hpc2hdd/home/yhao481/jhupload/proj/baseline}"
CODI_DIR="${CODI_DIR:-${ROOT}/CODI}"
STAGE_ROOT="${STAGE_ROOT:-${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1}"
LOG_ROOT="${LOG_ROOT:-${STAGE_ROOT}/logs/commonsense_sircl_train}"
TARGET="${TARGET:-}"
DRY_RUN="${DRY_RUN:-0}"
ALLOW_EXISTING_OUTPUT="${ALLOW_EXISTING_OUTPUT:-0}"

if [[ -z "${TARGET}" ]]; then
  echo "[commonsense-sircl-train] TARGET is required" >&2
  exit 2
fi

mkdir -p "${LOG_ROOT}"

VENV_ACTIVATE="${VENV_ACTIVATE:-/hpc2ssd/JH_DATA/spooler/yhao481/.upload/proj/baseline/.venv/bin/activate}"
FALLBACK_VENV_ACTIVATE="${FALLBACK_VENV_ACTIVATE:-${ROOT}/.venv/bin/activate}"
if [[ -f "${VENV_ACTIVATE}" ]]; then
  # shellcheck disable=SC1090
  source "${VENV_ACTIVATE}"
elif [[ -f "${FALLBACK_VENV_ACTIVATE}" ]]; then
  # shellcheck disable=SC1090
  source "${FALLBACK_VENV_ACTIVATE}"
else
  echo "[commonsense-sircl-train] no venv activate script found" >&2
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
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-32}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
SEED="${SEED:-11}"
DATA_NAME="${DATA_NAME:-commonsense}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-512}"
NUM_LATENT="${NUM_LATENT:-6}"
INF_LATENT_ITERATIONS="${INF_LATENT_ITERATIONS:-6}"
TRAJECTORY_RADIUS_THRESHOLD="${TRAJECTORY_RADIUS_THRESHOLD:-2}"
RUN_TEST_ON_SAVE="${RUN_TEST_ON_SAVE:-False}"
PERIODIC_TEST_DATASETS="${PERIODIC_TEST_DATASETS:-commonsense}"
PERIODIC_TEST_BATCH_SIZE="${PERIODIC_TEST_BATCH_SIZE:-32}"

case "${TARGET}" in
  qwen3_06b_commonsense_simcot_sircl)
    MODEL_PATH="${STAGE_ROOT}/models/Qwen3-0.6B-Base"
    OUTPUT_DIR="${ROOT}/CODI_rebuttal_runs/rebuttal_20260325/outputs/simcot_sircl"
    EXPT_NAME="commonsense_qwen3_06b__simcot_sircl"
    MODEL_NAME_FOR_ROOT="Qwen3-0.6B-Base"
    NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-10}"
    LEARNING_RATE="${LEARNING_RATE:-0.0003}"
    MASTER_PORT="${MASTER_PORT:-29610}"
    PRJ_DIM="${PRJ_DIM:-1024}"
    DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
    MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
    SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-30}"
    TRAJECTORY_LOSS_FACTOR="${TRAJECTORY_LOSS_FACTOR:-0.05}"
    DDP_FIND_UNUSED_PARAMETERS="${DDP_FIND_UNUSED_PARAMETERS:-False}"
    PRINT_REF_MODEL_STATS="${PRINT_REF_MODEL_STATS:-False}"
    EXTRA_ARGS=(
      --lora_dropout 0.0
      --gradient_checkpointing True
      --ddp_find_unused_parameters "${DDP_FIND_UNUSED_PARAMETERS}"
      --distill_loss_factor 20
      --explain_loss_factor 1.0
      --max_token_num 200
    )
    ;;
  gpt2_commonsense_simcot_sircl)
    MODEL_PATH="${STAGE_ROOT}/models/gpt2"
    OUTPUT_DIR="${STAGE_ROOT}/outputs/gpt2/simcot_sircl"
    EXPT_NAME="commonsense_gpt2_latent_decoder-ddp__simcot_sircl"
    MODEL_NAME_FOR_ROOT="gpt2"
    NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-40}"
    LEARNING_RATE="${LEARNING_RATE:-0.003}"
    MASTER_PORT="${MASTER_PORT:-29620}"
    PRJ_DIM="${PRJ_DIM:-768}"
    DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
    MAX_GRAD_NORM="${MAX_GRAD_NORM:-2.0}"
    SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-40}"
    TRAJECTORY_LOSS_FACTOR="${TRAJECTORY_LOSS_FACTOR:-0.1}"
    PRINT_REF_MODEL_STATS="${PRINT_REF_MODEL_STATS:-True}"
    EXTRA_ARGS=(
      --overwrite_output_dir True
      --exp_data_num 2000
    )
    ;;
  *)
    echo "[commonsense-sircl-train] unknown TARGET: ${TARGET}" >&2
    exit 2
    ;;
esac

CHECKPOINT_ROOT="${OUTPUT_DIR}/${EXPT_NAME}/${MODEL_NAME_FOR_ROOT}/ep_${NUM_TRAIN_EPOCHS}/lr_${LEARNING_RATE}/seed_${SEED}"
LOG_DIR="${OUTPUT_DIR}/logs/${EXPT_NAME}-logs"

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[commonsense-sircl-train] model path is not ready: ${MODEL_PATH}" >&2
  exit 1
fi

if [[ -e "${CHECKPOINT_ROOT}" && "${ALLOW_EXISTING_OUTPUT}" != "1" ]]; then
  echo "[commonsense-sircl-train] output already exists, refusing to overwrite without ALLOW_EXISTING_OUTPUT=1: ${CHECKPOINT_ROOT}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

CMD=(
  torchrun
  --nnodes 1
  --master_port "${MASTER_PORT}"
  --nproc_per_node "${NPROC_PER_NODE}"
  "${CODI_DIR}/train.py"
  --output_dir "${OUTPUT_DIR}"
  --expt_name "${EXPT_NAME}"
  --logging_dir "${LOG_DIR}"
  --logging_steps 10
  --model_name_or_path "${MODEL_PATH}"
  --data_name "${DATA_NAME}"
  --seed "${SEED}"
  --model_max_length "${MODEL_MAX_LENGTH}"
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  --bf16
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
  --dataloader_pin_memory True
  --dataloader_persistent_workers True
  --dataloader_prefetch_factor 2
  --num_train_epochs "${NUM_TRAIN_EPOCHS}"
  --learning_rate "${LEARNING_RATE}"
  --max_grad_norm "${MAX_GRAD_NORM}"
  --use_lora True
  --lora_r 128
  --lora_alpha 32
  --lora_init
  --save_strategy epoch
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
  --print_ref_model_stats "${PRINT_REF_MODEL_STATS}"
  --use_decoder True
  --use_trajectory_consistency True
  --trajectory_space_type euclidean
  --trajectory_radius_threshold "${TRAJECTORY_RADIUS_THRESHOLD}"
  --trajectory_loss_factor "${TRAJECTORY_LOSS_FACTOR}"
  --inf_latent_iterations "${INF_LATENT_ITERATIONS}"
  --greedy True
  --run_test_on_save "${RUN_TEST_ON_SAVE}"
  --periodic_test_datasets "${PERIODIC_TEST_DATASETS}"
  --periodic_test_batch_size "${PERIODIC_TEST_BATCH_SIZE}"
  "${EXTRA_ARGS[@]}"
)

echo "=========================================="
echo "Job ID       : ${SLURM_JOB_ID:-manual}"
echo "Job Name     : ${SLURM_JOB_NAME:-codi_comm_sircl_train}"
echo "Partition    : ${SLURM_JOB_PARTITION:-i64m1tga800u}"
echo "Node         : ${SLURM_NODELIST:-local-shell}"
echo "Target       : ${TARGET}"
echo "Model path   : ${MODEL_PATH}"
echo "Output dir   : ${OUTPUT_DIR}"
echo "Checkpoint root: ${CHECKPOINT_ROOT}"
echo "Batch/grad   : per_device=${PER_DEVICE_TRAIN_BATCH_SIZE}, grad_acc=${GRADIENT_ACCUMULATION_STEPS}, nproc=${NPROC_PER_NODE}"
echo "Epochs/LR    : ${NUM_TRAIN_EPOCHS} / ${LEARNING_RATE}"
echo "SIRCL        : radius=${TRAJECTORY_RADIUS_THRESHOLD}, loss_factor=${TRAJECTORY_LOSS_FACTOR}"
echo "Run test save: ${RUN_TEST_ON_SAVE}"
echo "Start Time   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

printf '[commonsense-sircl-train] command='
printf '%q ' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[commonsense-sircl-train] DRY_RUN=1; not executing training"
  exit 0
fi

"${CMD[@]}"

status=$?
echo "=========================================="
echo "End Time     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Exit status  : ${status}"
echo "=========================================="
exit "${status}"
