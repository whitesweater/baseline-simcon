#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODI_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASELINE_ROOT="$(cd "${CODI_DIR}/.." && pwd)"

VARIANT=""
SEED=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  train_llama1b_nodecoder.sh \
    --variant codi|codi_sircl|codi_quadratic --seed 1|22 [--dry-run]

This launcher always uses four GPUs, per-GPU batch size 32, gradient
accumulation 1, six latent tokens, and no decoder. CODI trains for 10 epochs;
CODI+SIRCL trains for 12 epochs with Euclidean SIRCL (R=2, lambda=0.1).
CODI+Quadratic Center also trains for 12 epochs with Euclidean quadratic
center loss (lambda=0.1).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      [[ $# -ge 2 ]] || { echo "ERROR: --variant requires a value" >&2; exit 2; }
      VARIANT="$2"
      shift 2
      ;;
    --seed)
      [[ $# -ge 2 ]] || { echo "ERROR: --seed requires a value" >&2; exit 2; }
      SEED="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${VARIANT}" in
  codi)
    METHOD_LABEL="CODI"
    NUM_EPOCHS=10
    EXPECTED_GLOBAL_STEPS=29990
    USE_TRAJECTORY=False
    TRAJECTORY_LOSS_TYPE=sircl
    ;;
  codi_sircl)
    METHOD_LABEL="CODI+SIRCL"
    NUM_EPOCHS=12
    EXPECTED_GLOBAL_STEPS=35988
    USE_TRAJECTORY=True
    TRAJECTORY_LOSS_TYPE=sircl
    ;;
  codi_quadratic)
    METHOD_LABEL="CODI+Quadratic Center"
    NUM_EPOCHS=12
    EXPECTED_GLOBAL_STEPS=35988
    USE_TRAJECTORY=True
    TRAJECTORY_LOSS_TYPE=quadratic_center
    ;;
  *)
    echo "ERROR: --variant must be codi, codi_sircl, or codi_quadratic" >&2
    exit 2
    ;;
esac

case "${SEED}" in
  1|22) ;;
  *)
    echo "ERROR: --seed must be 1 or 22" >&2
    exit 2
    ;;
esac

# config.env supplies machine-local model and venv paths. It is intentionally
# not required for --dry-run so the experiment matrix can be audited anywhere.
if [[ -f "${CODI_DIR}/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${CODI_DIR}/config.env"
elif [[ "${DRY_RUN}" != "1" ]]; then
  echo "ERROR: missing ${CODI_DIR}/config.env" >&2
  exit 1
fi

STAGE_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
OUTPUT_ROOT="${STAGE_ROOT}/outputs"
EVALUATION_ROOT="${STAGE_ROOT}/evaluation"
ATTEMPT_SUFFIX="${CODI_NODECODER_ATTEMPT_SUFFIX:-}"
if [[ -n "${ATTEMPT_SUFFIX}" && ! "${ATTEMPT_SUFFIX}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ERROR: invalid CODI_NODECODER_ATTEMPT_SUFFIX=${ATTEMPT_SUFFIX}" >&2
  exit 2
fi
if [[ -n "${ATTEMPT_SUFFIX}" ]]; then
  RUN_DIR="${STAGE_ROOT}/runs/${VARIANT}/seed_${SEED}_${ATTEMPT_SUFFIX}"
  EVAL_DIR="${STAGE_ROOT}/evaluation_attempts/${VARIANT}/seed_${SEED}/${ATTEMPT_SUFFIX}/final_epoch"
  EXPT_NAME="llama1b_nodecoder_${VARIANT}_${ATTEMPT_SUFFIX}"
else
  RUN_DIR="${STAGE_ROOT}/runs/${VARIANT}/seed_${SEED}"
  EVAL_DIR="${EVALUATION_ROOT}/${VARIANT}/seed_${SEED}/final_epoch"
  EXPT_NAME="llama1b_nodecoder_${VARIANT}"
fi
LOG_DIR="${RUN_DIR}/logs"
COMMAND_DIR="${RUN_DIR}/commands"
METADATA_DIR="${RUN_DIR}/metadata"
FAILURE_DIR="${RUN_DIR}/failures"

MODEL_PATH="${CODI_LLAMA1B_PATH:-${STAGE_ROOT}/models/Llama-3.2-1B-Instruct}"
MODEL_NAME="${MODEL_PATH##*/}"
CHECKPOINT_ROOT="${OUTPUT_ROOT}/${EXPT_NAME}/${MODEL_NAME}/ep_${NUM_EPOCHS}/lr_0.0008/seed_${SEED}"

NPROC_PER_NODE=4
NNODES=1
PER_DEVICE_BATCH=32
GRAD_ACC=1
NUM_LATENT=6
LEARNING_RATE=0.0008
WARMUP_RATIO=0.03
LORA_R=128
LORA_ALPHA=32
DISTILL_LOSS_FACTOR=20
USE_DECODER=False
SIRCL_SPACE_TYPE=euclidean
SIRCL_RADIUS_THRESHOLD=2
SIRCL_LOSS_FACTOR=0.1
if [[ "${USE_TRAJECTORY}" == "True" ]]; then
  DEFAULT_MASTER_PORT=$((23200 + SEED))
else
  DEFAULT_MASTER_PORT=$((23100 + SEED))
fi
MASTER_PORT="${MASTER_PORT:-${DEFAULT_MASTER_PORT}}"
EVAL_BATCH_SIZE=128

EVAL_DATASETS_REQUESTED="gsm8k svamp gsm-hard asdiv"
EVAL_DATASETS_CLI="${EVAL_DATASETS_REQUESTED}"

# Start-time invariants. Keep these adjacent to the command construction so a
# future edit cannot silently change the experiment definition.
[[ "${NPROC_PER_NODE}" == "4" ]]
[[ "${PER_DEVICE_BATCH}" == "32" ]]
[[ "${GRAD_ACC}" == "1" ]]
[[ "${NUM_LATENT}" == "6" ]]
[[ "${USE_DECODER}" == "False" ]]
[[ "${SEED}" == "1" || "${SEED}" == "22" ]]
[[ "${NUM_EPOCHS}" == "10" || "${NUM_EPOCHS}" == "12" ]]
if [[ "${VARIANT}" == "codi" ]]; then
  [[ "${NUM_EPOCHS}" == "10" && "${USE_TRAJECTORY}" == "False" ]]
  [[ "${TRAJECTORY_LOSS_TYPE}" == "sircl" ]]
elif [[ "${VARIANT}" == "codi_sircl" ]]; then
  [[ "${NUM_EPOCHS}" == "12" && "${USE_TRAJECTORY}" == "True" ]]
  [[ "${TRAJECTORY_LOSS_TYPE}" == "sircl" ]]
  [[ "${SIRCL_SPACE_TYPE}" == "euclidean" ]]
  [[ "${SIRCL_RADIUS_THRESHOLD}" == "2" ]]
  [[ "${SIRCL_LOSS_FACTOR}" == "0.1" ]]
else
  [[ "${VARIANT}" == "codi_quadratic" ]]
  [[ "${NUM_EPOCHS}" == "12" && "${USE_TRAJECTORY}" == "True" ]]
  [[ "${TRAJECTORY_LOSS_TYPE}" == "quadratic_center" ]]
  [[ "${SIRCL_SPACE_TYPE}" == "euclidean" ]]
  [[ "${SIRCL_LOSS_FACTOR}" == "0.1" ]]
fi

TRAIN_CMD=(
  torchrun
  --nnodes "${NNODES}"
  --master_port "${MASTER_PORT}"
  --nproc_per_node "${NPROC_PER_NODE}"
  "${CODI_DIR}/train.py"
  --output_dir "${OUTPUT_ROOT}"
  --expt_name "${EXPT_NAME}"
  --logging_dir "${LOG_DIR}/tensorboard"
  --logging_steps 10
  --model_name_or_path "${MODEL_PATH}"
  --data_name icot
  --seed "${SEED}"
  --model_max_length 512
  --per_device_train_batch_size "${PER_DEVICE_BATCH}"
  --gradient_accumulation_steps "${GRAD_ACC}"
  --bf16
  --dataloader_num_workers 4
  --dataloader_pin_memory True
  --dataloader_persistent_workers True
  --dataloader_prefetch_factor 2
  --num_train_epochs "${NUM_EPOCHS}"
  --learning_rate "${LEARNING_RATE}"
  --max_grad_norm 2.0
  --use_lora True
  --lora_r "${LORA_R}"
  --lora_alpha "${LORA_ALPHA}"
  --lora_init
  --save_strategy epoch
  --save_total_limit "${NUM_EPOCHS}"
  --save_safetensors False
  --weight_decay 0.1
  --warmup_ratio "${WARMUP_RATIO}"
  --lr_scheduler_type cosine
  --do_train
  --report_to tensorboard
  --num_latent "${NUM_LATENT}"
  --logging_strategy steps
  --use_prj True
  --prj_dim 2048
  --prj_dropout 0.0
  --distill_loss_div_std True
  --exp_mode False
  --exp_data_num 200
  --remove_eos True
  --distill_loss_factor "${DISTILL_LOSS_FACTOR}"
  --print_ref_model_stats False
  --max_token_num 200
  --use_decoder "${USE_DECODER}"
  --use_trajectory_consistency "${USE_TRAJECTORY}"
  --trajectory_loss_type "${TRAJECTORY_LOSS_TYPE}"
  --trajectory_space_type "${SIRCL_SPACE_TYPE}"
  --trajectory_loss_factor "${SIRCL_LOSS_FACTOR}"
  --ddp_find_unused_parameters False
)
if [[ "${TRAJECTORY_LOSS_TYPE}" == "sircl" ]]; then
  TRAIN_CMD+=(--trajectory_radius_threshold "${SIRCL_RADIUS_THRESHOLD}")
fi

print_command() {
  printf '%q ' "$@"
  printf '\n'
}

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] method=${METHOD_LABEL} seed=${SEED} epochs=${NUM_EPOCHS}"
  echo "[dry-run] trajectory_loss_type=${TRAJECTORY_LOSS_TYPE} trajectory_loss_factor=${SIRCL_LOSS_FACTOR}"
  echo "[dry-run] stage_root=${STAGE_ROOT}"
  echo "[dry-run] checkpoint_root=${CHECKPOINT_ROOT}"
  echo "[dry-run] requested_eval_datasets=${EVAL_DATASETS_REQUESTED}"
  echo "[dry-run] train command:"
  print_command "${TRAIN_CMD[@]}"
  echo "[dry-run] final-only eval command template:"
  print_command \
    python "${CODI_DIR}/test_multi_dataset.py" \
    --model_name_or_path "${MODEL_PATH}" \
    --ckpt_dir "<FINAL_EPOCH_CHECKPOINT_DISCOVERED_AFTER_TRAINING>" \
    --datasets "${EVAL_DATASETS_CLI}" \
    --num_runs 1 \
    --result_dir "${EVAL_DIR}" \
    --save_latents False \
    --seed "${SEED}" \
    --model_max_length 512 \
    --bf16 \
    --lora_r "${LORA_R}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_init \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --greedy True \
    --num_latent "${NUM_LATENT}" \
    --use_prj True \
    --prj_dim 2048 \
    --prj_no_ln False \
    --prj_dropout 0.0 \
    --inf_latent_iterations 6 \
    --remove_eos True \
    --use_lora True \
    --use_decoder False
  exit 0
fi

mkdir -p \
  "${OUTPUT_ROOT}" "${EVALUATION_ROOT}" "${LOG_DIR}" "${COMMAND_DIR}" \
  "${METADATA_DIR}" "${FAILURE_DIR}" "${EVAL_DIR}"

RUN_LOG="${LOG_DIR}/launcher.log"
exec > >(tee -a "${RUN_LOG}") 2>&1

failure_record() {
  local exit_code="$?"
  local line_number="${BASH_LINENO[0]:-unknown}"
  local failed_command="${BASH_COMMAND:-unknown}"
  {
    echo "timestamp=$(date --iso-8601=seconds)"
    echo "exit_code=${exit_code}"
    echo "line=${line_number}"
    echo "command=${failed_command}"
    echo "variant=${VARIANT}"
    echo "seed=${SEED}"
    echo "slurm_job_id=${SLURM_JOB_ID:-not_slurm}"
    echo "slurm_array_task_id=${SLURM_ARRAY_TASK_ID:-not_array}"
  } > "${FAILURE_DIR}/failure_$(date +%Y%m%dT%H%M%S).txt"
  exit "${exit_code}"
}
trap failure_record ERR

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "ERROR: model is not ready: ${MODEL_PATH}" >&2
  exit 1
fi

VENV_ACTIVATE="${CODI_VENV_PATH:-${BASELINE_ROOT}/.venv/bin/activate}"
if [[ ! -f "${VENV_ACTIVATE}" ]]; then
  echo "ERROR: venv activation script not found: ${VENV_ACTIVATE}" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "${VENV_ACTIVATE}"
command -v python >/dev/null
command -v torchrun >/dev/null

cp -f "${BASH_SOURCE[0]}" "${METADATA_DIR}/train_llama1b_nodecoder.actual.sh"
if [[ -n "${SLURM_LAUNCHER_PATH:-}" && -f "${SLURM_LAUNCHER_PATH}" ]]; then
  cp -f "${SLURM_LAUNCHER_PATH}" "${METADATA_DIR}/slurm_train_llama1b_nodecoder_multiseed.actual.sh"
fi
print_command "${TRAIN_CMD[@]}" > "${COMMAND_DIR}/train_command.sh"

cat > "${RUN_DIR}/resolved_config.json" <<EOF
{
  "schema_version": 1,
  "method": "${METHOD_LABEL}",
  "variant": "${VARIANT}",
  "model": "Llama-3.2-1B-Instruct",
  "model_path": "${MODEL_PATH}",
  "seed": ${SEED},
  "resources": {"nodes": 1, "gpus": 4, "cpus": 32},
  "training": {
    "epochs": ${NUM_EPOCHS},
    "epoch_checkpoints": ${NUM_EPOCHS},
    "per_gpu_batch_size": 32,
    "gradient_accumulation_steps": 1,
    "learning_rate": 0.0008,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.03,
    "lora_r": 128,
    "lora_alpha": 32,
    "num_latent": 6,
    "distill_loss_factor": 20,
    "use_decoder": false,
    "use_trajectory_consistency": $([[ "${USE_TRAJECTORY}" == "True" ]] && echo true || echo false),
    "trajectory_loss_type": "${TRAJECTORY_LOSS_TYPE}",
    "trajectory_space_type": "euclidean",
    "trajectory_radius_threshold": $([[ "${TRAJECTORY_LOSS_TYPE}" == "sircl" ]] && echo 2 || echo null),
    "trajectory_loss_factor": 0.1
  },
  "evaluation": {
    "checkpoint_policy": "fixed_final_epoch_only",
    "requested_datasets": ["gsm8k", "svamp", "gsm-hard", "asdiv"],
    "cli_datasets": ["gsm8k", "svamp", "gsm-hard", "asdiv"],
    "save_latents": false,
    "batch_size": 128,
    "num_latent": 6,
    "inf_latent_iterations": 6
  },
  "paths": {
    "stage_root": "${STAGE_ROOT}",
    "checkpoint_root": "${CHECKPOINT_ROOT}",
    "run_dir": "${RUN_DIR}",
    "result_dir": "${EVAL_DIR}"
  }
}
EOF

{
  echo "captured_at=$(date --iso-8601=seconds)"
  echo "repo_root=${BASELINE_ROOT}"
  echo "git_commit=$(git -C "${BASELINE_ROOT}" rev-parse HEAD 2>/dev/null || echo unavailable)"
  echo "git_branch=$(git -C "${BASELINE_ROOT}" symbolic-ref --short -q HEAD 2>/dev/null || echo detached_or_unavailable)"
  echo "git_status_begin"
  git -C "${BASELINE_ROOT}" status --short 2>/dev/null || true
  echo "git_status_end"
} > "${METADATA_DIR}/git.txt"

{
  echo "captured_at=$(date --iso-8601=seconds)"
  echo "hostname=$(hostname)"
  echo "pwd=${PWD}"
  echo "python=$(command -v python)"
  python --version
  echo "torchrun=$(command -v torchrun)"
  python - <<'PY'
import torch
import transformers

print(f"torch={torch.__version__}")
print(f"transformers={transformers.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
PY
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,name,driver_version,memory.total \
      --format=csv,noheader
  fi
  env | grep -E '^(SLURM_|CUDA_VISIBLE_DEVICES=|NCCL_|PYTORCH_|HF_HOME=|HF_DATASETS_CACHE=|TRANSFORMERS_CACHE=|CODI_)' | sort || true
} > "${METADATA_DIR}/environment.txt"

{
  echo "captured_at=$(date --iso-8601=seconds)"
  env | grep '^SLURM_' | sort || true
  if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v scontrol >/dev/null; then
    scontrol show job "${SLURM_JOB_ID}" || true
  fi
} > "${METADATA_DIR}/slurm.txt"

echo "[$(date --iso-8601=seconds)] starting ${METHOD_LABEL}, seed ${SEED}"
echo "stage_root=${STAGE_ROOT}"
echo "checkpoint_root=${CHECKPOINT_ROOT}"
"${TRAIN_CMD[@]}"

mapfile -t CHECKPOINTS < <(
  find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -print | sort -V
)
if [[ "${#CHECKPOINTS[@]}" -ne "${NUM_EPOCHS}" ]]; then
  echo "ERROR: expected ${NUM_EPOCHS} epoch checkpoints, found ${#CHECKPOINTS[@]} under ${CHECKPOINT_ROOT}" >&2
  exit 1
fi
FINAL_CHECKPOINT="${CHECKPOINTS[$((${#CHECKPOINTS[@]} - 1))]}"
printf '%s\n' "${FINAL_CHECKPOINT}" > "${METADATA_DIR}/fixed_final_epoch_checkpoint.txt"

python - "${FINAL_CHECKPOINT}/trainer_state.json" "${NUM_EPOCHS}" "${EXPECTED_GLOBAL_STEPS}" <<'PY'
import json
import math
import sys
from pathlib import Path

state_path = Path(sys.argv[1])
expected_epoch = int(sys.argv[2])
expected_step = int(sys.argv[3])
state = json.loads(state_path.read_text())
epoch = float(state.get("epoch", -1))
step = int(state.get("global_step", -1))
if not math.isclose(epoch, expected_epoch, abs_tol=1e-6):
    raise SystemExit(
        f"final checkpoint epoch mismatch: expected {expected_epoch}, got {epoch}"
    )
if step != expected_step:
    raise SystemExit(
        f"final checkpoint step mismatch: expected {expected_step}, got {step}"
    )
print(f"verified final checkpoint: epoch={epoch:g}, global_step={step}")
PY

find "${FINAL_CHECKPOINT}" -maxdepth 1 -type f -print0 \
  | sort -z \
  | xargs -0 sha256sum > "${METADATA_DIR}/final_checkpoint_sha256.txt"

EVAL_CMD=(
  python "${CODI_DIR}/test_multi_dataset.py"
  --model_name_or_path "${MODEL_PATH}"
  --ckpt_dir "${FINAL_CHECKPOINT}"
  --datasets "${EVAL_DATASETS_CLI}"
  --num_runs 1
  --result_dir "${EVAL_DIR}"
  --save_latents False
  --seed "${SEED}"
  --model_max_length 512
  --bf16
  --lora_r "${LORA_R}"
  --lora_alpha "${LORA_ALPHA}"
  --lora_init
  --batch_size "${EVAL_BATCH_SIZE}"
  --greedy True
  --num_latent "${NUM_LATENT}"
  --use_prj True
  --prj_dim 2048
  --prj_no_ln False
  --prj_dropout 0.0
  --inf_latent_iterations 6
  --remove_eos True
  --use_lora True
  --use_decoder False
)
{
  printf 'cd %q\n' "${CODI_DIR}"
  print_command "${EVAL_CMD[@]}"
} > "${COMMAND_DIR}/eval_fixed_final_epoch_command.sh"

echo "[$(date --iso-8601=seconds)] evaluating fixed final checkpoint only: ${FINAL_CHECKPOINT}"
(
  cd "${CODI_DIR}"
  "${EVAL_CMD[@]}"
) 2>&1 | tee -a "${LOG_DIR}/eval_fixed_final_epoch.log"

python - "${EVAL_DIR}" "$(basename "${FINAL_CHECKPOINT}")" <<'PY'
import csv
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
model_name = sys.argv[2]
expected = {"gsm8k", "svamp", "gsm-hard", "asdiv"}
summary = result_dir / "summary" / "all_results.csv"
comparison = result_dir / "summary" / "comparison_matrix.csv"
if not summary.is_file() or not comparison.is_file():
    raise SystemExit("evaluation summary files are missing")
with summary.open(newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))
datasets = [row.get("dataset") for row in rows]
if len(rows) != 4 or set(datasets) != expected:
    raise SystemExit(
        f"evaluation dataset audit failed: expected exactly {sorted(expected)}, "
        f"got {datasets}"
    )
for dataset in expected:
    run_dir = result_dir / "models" / model_name / dataset / "run_0"
    for filename in ("predictions.json", "raw_outputs.json", "metrics.json"):
        artifact = run_dir / filename
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise SystemExit(f"missing or empty evaluation artifact: {artifact}")
print("verified four-dataset evaluation artifacts")
PY

{
  echo "status=completed"
  echo "completed_at=$(date --iso-8601=seconds)"
  echo "variant=${VARIANT}"
  echo "seed=${SEED}"
  echo "final_checkpoint=${FINAL_CHECKPOINT}"
} > "${RUN_DIR}/status.txt"
echo "[$(date --iso-8601=seconds)] completed ${METHOD_LABEL}, seed ${SEED}"
