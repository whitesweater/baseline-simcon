#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODI_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASELINE_ROOT="$(cd "${CODI_DIR}/.." && pwd)"

VARIANT="all"
DRY_RUN=0
STAGE_ROOT=""
CHECKPOINT_ROOT=""

usage() {
  cat <<'EOF'
Usage:
  eval_llama1b_nodecoder_seed11.sh \
    [--variant codi|codi_sircl|all] \
    [--stage-root PATH] \
    [--checkpoint-root PATH] \
    [--dry-run]

Runs the unified T=6 five-benchmark evaluation for the two historical
LLaMA-1B no-decoder seed11 checkpoints. The historical CODI+SIRCL checkpoint
was trained with Euclidean R=2 and lambda=0.05 (not the newer lambda=0.1).

Defaults:
  stage root:
    CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1
  checkpoint root:
    <stage-root>/original_seed11_checkpoints
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      [[ $# -ge 2 ]] || { echo "ERROR: --variant requires a value" >&2; exit 2; }
      VARIANT="$2"
      shift 2
      ;;
    --stage-root)
      [[ $# -ge 2 ]] || { echo "ERROR: --stage-root requires a value" >&2; exit 2; }
      STAGE_ROOT="$2"
      shift 2
      ;;
    --checkpoint-root)
      [[ $# -ge 2 ]] || { echo "ERROR: --checkpoint-root requires a value" >&2; exit 2; }
      CHECKPOINT_ROOT="$2"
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
  codi|codi_sircl|all) ;;
  *)
    echo "ERROR: --variant must be codi, codi_sircl, or all" >&2
    exit 2
    ;;
esac

STAGE_ROOT="${STAGE_ROOT:-${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${STAGE_ROOT}/original_seed11_checkpoints}"
PROVENANCE_ROOT="${STAGE_ROOT}/provenance/original_seed11"
EVALUATION_ROOT="${STAGE_ROOT}/evaluation"
RUN_ROOT="${STAGE_ROOT}/runs/original_seed11_eval"

SEED=11
MODEL_MAX_LENGTH=512
LORA_R=128
LORA_ALPHA=32
PRJ_DIM=2048
EVAL_BATCH_SIZE=128
NUM_LATENT=6
INF_LATENT_ITERATIONS=6
EVAL_DATASETS="gsm8k commonsense svamp gsm-hard asdiv"

if [[ "${VARIANT}" == "all" ]]; then
  SELECTED_VARIANTS=(codi codi_sircl)
else
  SELECTED_VARIANTS=("${VARIANT}")
fi

expected_step() {
  case "$1" in
    codi) printf '29990' ;;
    codi_sircl) printf '59980' ;;
    *) return 2 ;;
  esac
}

method_label() {
  case "$1" in
    codi) printf 'CODI' ;;
    codi_sircl) printf 'CODI+SIRCL' ;;
    *) return 2 ;;
  esac
}

print_command() {
  printf '%q ' "$@"
  printf '\n'
}

build_eval_command() {
  local variant="$1"
  local checkpoint="${CHECKPOINT_ROOT}/${variant}"
  local result_dir="${EVALUATION_ROOT}/${variant}/seed_11/final_epoch"
  EVAL_CMD=(
    python "${CODI_DIR}/test_multi_dataset.py"
    --model_name_or_path "${MODEL_PATH}"
    --ckpt_dir "${checkpoint}"
    --datasets "${EVAL_DATASETS}"
    --num_runs 1
    --result_dir "${result_dir}"
    --save_latents False
    --seed "${SEED}"
    --model_max_length "${MODEL_MAX_LENGTH}"
    --bf16
    --lora_r "${LORA_R}"
    --lora_alpha "${LORA_ALPHA}"
    --lora_init
    --batch_size "${EVAL_BATCH_SIZE}"
    --greedy True
    --num_latent "${NUM_LATENT}"
    --use_prj True
    --prj_dim "${PRJ_DIM}"
    --prj_no_ln False
    --prj_dropout 0.0
    --inf_latent_iterations "${INF_LATENT_ITERATIONS}"
    --remove_eos True
    --use_lora True
    --use_decoder False
  )
}

# config.env is optional for dry-run so the immutable experiment definition can
# be inspected before checkpoints, environments, or GPUs are available.
if [[ -f "${CODI_DIR}/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${CODI_DIR}/config.env"
elif [[ "${DRY_RUN}" != "1" ]]; then
  echo "ERROR: missing ${CODI_DIR}/config.env" >&2
  exit 1
fi

MODEL_PATH="${CODI_LLAMA1B_PATH:-${STAGE_ROOT}/models/Llama-3.2-1B-Instruct}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] no files will be created or changed"
  echo "[dry-run] variant=${VARIANT}"
  echo "[dry-run] stage_root=${STAGE_ROOT}"
  echo "[dry-run] checkpoint_root=${CHECKPOINT_ROOT}"
  echo "[dry-run] provenance_root=${PROVENANCE_ROOT}"
  echo "[dry-run] model_path=${MODEL_PATH}"
  echo "[dry-run] datasets=${EVAL_DATASETS}"
  for selected_variant in "${SELECTED_VARIANTS[@]}"; do
    checkpoint="${CHECKPOINT_ROOT}/${selected_variant}"
    result_dir="${EVALUATION_ROOT}/${selected_variant}/seed_11/final_epoch"
    echo "[dry-run] $(method_label "${selected_variant}"): checkpoint=${checkpoint}"
    echo "[dry-run] $(method_label "${selected_variant}"): expected_epoch=10 expected_step=$(expected_step "${selected_variant}")"
    if [[ "${selected_variant}" == "codi_sircl" ]]; then
      echo "[dry-run] CODI+SIRCL historical_trajectory=euclidean,R=2,lambda=0.05"
    fi
    build_eval_command "${selected_variant}"
    printf '[dry-run] command: cd %q && ' "${CODI_DIR}"
    print_command "${EVAL_CMD[@]}"
    echo "[dry-run] result_dir=${result_dir}"
  done
  exit 0
fi

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "ERROR: base model is not ready: ${MODEL_PATH}" >&2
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

validate_checkpoint() {
  local variant="$1"
  local checkpoint="${CHECKPOINT_ROOT}/${variant}"
  local provenance="${PROVENANCE_ROOT}/${variant}"
  local step
  step="$(expected_step "${variant}")"

  [[ -s "${checkpoint}/pytorch_model.bin" ]] || {
    echo "ERROR: missing or empty checkpoint weight: ${checkpoint}/pytorch_model.bin" >&2
    return 1
  }
  [[ -s "${checkpoint}/trainer_state.json" ]] || {
    echo "ERROR: missing or empty trainer state: ${checkpoint}/trainer_state.json" >&2
    return 1
  }
  [[ -s "${provenance}/checkpoint_provenance.json" ]] || {
    echo "ERROR: missing checkpoint provenance: ${provenance}/checkpoint_provenance.json" >&2
    return 1
  }
  [[ -s "${provenance}/weight_structure.json" ]] || {
    echo "ERROR: missing weight provenance: ${provenance}/weight_structure.json" >&2
    return 1
  }
  [[ -s "${provenance}/extracted_training_args.json" ]] || {
    echo "ERROR: missing training-argument provenance: ${provenance}/extracted_training_args.json" >&2
    return 1
  }

  python - \
    "${variant}" \
    "${checkpoint}" \
    "${provenance}" \
    "${step}" <<'PY'
import hashlib
import json
import math
import sys
from pathlib import Path

variant = sys.argv[1]
checkpoint = Path(sys.argv[2])
provenance_dir = Path(sys.argv[3])
expected_step = int(sys.argv[4])

state_path = checkpoint / "trainer_state.json"
weight_path = checkpoint / "pytorch_model.bin"
state = json.loads(state_path.read_text(encoding="utf-8"))
checkpoint_provenance = json.loads(
    (provenance_dir / "checkpoint_provenance.json").read_text(encoding="utf-8")
)
weight_structure = json.loads(
    (provenance_dir / "weight_structure.json").read_text(encoding="utf-8")
)
training_args = json.loads(
    (provenance_dir / "extracted_training_args.json").read_text(encoding="utf-8")
)

epoch = float(state.get("epoch", -1))
global_step = int(state.get("global_step", -1))
if not math.isclose(epoch, 10.0, abs_tol=1e-6):
    raise SystemExit(f"epoch mismatch for {variant}: expected 10, got {epoch}")
if global_step != expected_step:
    raise SystemExit(
        f"global-step mismatch for {variant}: expected {expected_step}, got {global_step}"
    )

if checkpoint_provenance.get("decoder_keys") != 0:
    raise SystemExit(
        f"checkpoint provenance does not certify decoder_keys=0 for {variant}"
    )
if weight_structure.get("decoder_keys_count") != 0:
    raise SystemExit(
        f"weight provenance does not certify decoder_keys=0 for {variant}"
    )

important = checkpoint_provenance.get("important_hashes", {})
expected_weight_size = int(important["pytorch_model.bin"]["size_bytes"])
actual_weight_size = weight_path.stat().st_size
if actual_weight_size != expected_weight_size:
    raise SystemExit(
        f"weight size mismatch for {variant}: expected {expected_weight_size}, "
        f"got {actual_weight_size}"
    )

expected_state_hash = important["trainer_state.json"]["sha256"]
digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
if digest != expected_state_hash:
    raise SystemExit(
        f"trainer-state hash mismatch for {variant}: copied checkpoint does not "
        "match the recorded seed11 provenance"
    )

if int(training_args.get("seed", -1)) != 11:
    raise SystemExit(f"training provenance seed mismatch for {variant}")
if int(training_args.get("num_latent", -1)) != 6:
    raise SystemExit(f"training provenance num_latent mismatch for {variant}")

if variant == "codi_sircl":
    expected = {
        "use_trajectory_consistency": True,
        "trajectory_space_type": "euclidean",
        "trajectory_radius_threshold": 2,
        "trajectory_loss_factor": 0.05,
    }
    for key, value in expected.items():
        actual = training_args.get(key)
        if isinstance(value, float):
            matches = isinstance(actual, (int, float)) and math.isclose(
                float(actual), value, abs_tol=1e-12
            )
        else:
            matches = actual == value
        if not matches:
            raise SystemExit(
                f"historical SIRCL provenance mismatch for {key}: "
                f"expected {value!r}, got {actual!r}"
            )

print(
    f"verified {variant}: epoch={epoch:g}, global_step={global_step}, "
    "decoder_keys=0"
)
if variant == "codi_sircl":
    print("verified historical SIRCL metadata: euclidean, R=2, lambda=0.05")
PY
}

audit_results() {
  local variant="$1"
  local checkpoint="${CHECKPOINT_ROOT}/${variant}"
  local result_dir="${EVALUATION_ROOT}/${variant}/seed_11/final_epoch"

  python - "${result_dir}" "$(basename "${checkpoint}")" <<'PY'
import csv
import json
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
model_name = sys.argv[2]
expected = {"gsm8k", "commonsense", "svamp", "gsm-hard", "asdiv"}

summary = result_dir / "summary" / "all_results.csv"
comparison = result_dir / "summary" / "comparison_matrix.csv"
for artifact in (summary, comparison):
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise SystemExit(f"missing or empty evaluation summary: {artifact}")

with summary.open(newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))
datasets = [row.get("dataset") for row in rows]
if len(rows) != 5 or set(datasets) != expected or len(set(datasets)) != 5:
    raise SystemExit(
        f"dataset audit failed: expected exactly one row for each of "
        f"{sorted(expected)}, got {datasets}"
    )

model_root = result_dir / "models" / model_name
actual_dataset_dirs = {
    path.name for path in model_root.iterdir() if path.is_dir()
} if model_root.is_dir() else set()
if actual_dataset_dirs != expected:
    raise SystemExit(
        f"model result directory audit failed: expected {sorted(expected)}, "
        f"got {sorted(actual_dataset_dirs)}"
    )

for dataset in sorted(expected):
    dataset_dir = model_root / dataset
    run_dirs = sorted(
        path.name for path in dataset_dir.iterdir()
        if path.is_dir() and path.name.startswith("run_")
    )
    if run_dirs != ["run_0"]:
        raise SystemExit(
            f"run-directory audit failed for {dataset}: expected ['run_0'], "
            f"got {run_dirs}"
        )
    run_dir = dataset_dir / "run_0"
    for filename in ("predictions.json", "raw_outputs.json", "metrics.json"):
        artifact = run_dir / filename
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise SystemExit(f"missing or empty evaluation artifact: {artifact}")
        try:
            json.loads(artifact.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SystemExit(f"invalid JSON artifact {artifact}: {error}") from error

print(
    "strict audit passed: exactly five datasets, one run each, and complete "
    "predictions/raw_outputs/metrics artifacts"
)
PY
}

# Fail before launching either member of --variant all if any destination is
# already present. This prevents accidental append semantics and partial reruns.
for selected_variant in "${SELECTED_VARIANTS[@]}"; do
  result_dir="${EVALUATION_ROOT}/${selected_variant}/seed_11/final_epoch"
  run_dir="${RUN_ROOT}/${selected_variant}"
  if [[ -e "${result_dir}" ]]; then
    echo "ERROR: result directory already exists; refusing to append or overwrite: ${result_dir}" >&2
    exit 1
  fi
  if [[ -e "${run_dir}" ]]; then
    echo "ERROR: run directory already exists; refusing duplicate evaluation: ${run_dir}" >&2
    exit 1
  fi
  validate_checkpoint "${selected_variant}"
done

capture_environment() {
  local destination="$1"
  {
    echo "captured_at=$(date --iso-8601=seconds)"
    echo "hostname=$(hostname)"
    echo "repo_root=${BASELINE_ROOT}"
    echo "cwd=${CODI_DIR}"
    echo "python=$(command -v python)"
    python --version
    echo "git_commit=$(git -C "${BASELINE_ROOT}" rev-parse HEAD 2>/dev/null || echo unavailable)"
    echo "git_branch=$(git -C "${BASELINE_ROOT}" symbolic-ref --short -q HEAD 2>/dev/null || echo detached_or_unavailable)"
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
  } > "${destination}"
}

run_evaluation() {
  local variant="$1"
  local checkpoint="${CHECKPOINT_ROOT}/${variant}"
  local result_dir="${EVALUATION_ROOT}/${variant}/seed_11/final_epoch"
  local run_dir="${RUN_ROOT}/${variant}"
  local log_dir="${run_dir}/logs"
  local command_dir="${run_dir}/commands"
  local metadata_dir="${run_dir}/metadata"
  local label
  label="$(method_label "${variant}")"

  mkdir -p "${result_dir}" "${log_dir}" "${command_dir}" "${metadata_dir}"
  cp -f "${BASH_SOURCE[0]}" "${metadata_dir}/eval_llama1b_nodecoder_seed11.actual.sh"
  capture_environment "${metadata_dir}/environment.txt"
  validate_checkpoint "${variant}" > "${metadata_dir}/checkpoint_validation.txt"

  build_eval_command "${variant}"
  {
    printf 'cd %q\n' "${CODI_DIR}"
    print_command "${EVAL_CMD[@]}"
  } > "${command_dir}/eval_command.sh"

  cat > "${metadata_dir}/resolved_config.json" <<EOF
{
  "schema_version": 1,
  "method": "${label}",
  "variant": "${variant}",
  "seed": 11,
  "checkpoint": "${checkpoint}",
  "model_path": "${MODEL_PATH}",
  "training_provenance": {
    "role": "historical_original_seed11",
    "use_decoder": false,
    "num_latent": 6,
    "use_trajectory_consistency": $([[ "${variant}" == "codi_sircl" ]] && echo true || echo false),
    "trajectory_space_type": $([[ "${variant}" == "codi_sircl" ]] && echo '"euclidean"' || echo null),
    "trajectory_radius_threshold": $([[ "${variant}" == "codi_sircl" ]] && echo 2 || echo null),
    "trajectory_loss_factor": $([[ "${variant}" == "codi_sircl" ]] && echo 0.05 || echo null),
    "note": "Historical seed11 metadata; this evaluation does not relabel it with the newer lambda=0.1 setting."
  },
  "evaluation": {
    "datasets": ["gsm8k", "commonsense", "svamp", "gsm-hard", "asdiv"],
    "batch_size": 128,
    "bf16": true,
    "greedy": true,
    "num_latent": 6,
    "inf_latent_iterations": 6,
    "use_decoder": false,
    "save_latents": false,
    "result_dir": "${result_dir}"
  }
}
EOF

  {
    echo "[$(date --iso-8601=seconds)] starting ${label} historical seed11 evaluation"
    echo "checkpoint=${checkpoint}"
    echo "result_dir=${result_dir}"
    if [[ "${variant}" == "codi_sircl" ]]; then
      echo "historical_trajectory=euclidean,R=2,lambda=0.05"
    fi
    echo "checkpoint_validation:"
    cat "${metadata_dir}/checkpoint_validation.txt"
    (
      cd "${CODI_DIR}"
      "${EVAL_CMD[@]}"
    ) 2>&1 | tee "${log_dir}/evaluation.log"
    audit_results "${variant}" | tee "${metadata_dir}/result_audit.txt"
    echo "[$(date --iso-8601=seconds)] completed ${label} historical seed11 evaluation"
  } 2>&1 | tee "${log_dir}/launcher.log"

  {
    echo "status=completed"
    echo "completed_at=$(date --iso-8601=seconds)"
    echo "variant=${variant}"
    echo "seed=11"
    echo "checkpoint=${checkpoint}"
    echo "result_dir=${result_dir}"
  } > "${run_dir}/status.txt"
}

for selected_variant in "${SELECTED_VARIANTS[@]}"; do
  run_evaluation "${selected_variant}"
done
