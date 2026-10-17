#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODI_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASELINE_ROOT="$(cd "${CODI_DIR}/.." && pwd)"

VARIANT="${1:?usage: $0 codi|codi_sircl 1|22}"
SEED="${2:?usage: $0 codi|codi_sircl 1|22}"
case "${VARIANT}:${SEED}" in
  codi:1|codi:22|codi_sircl:1|codi_sircl:22) ;;
  *) echo "invalid variant/seed: ${VARIANT}/${SEED}" >&2; exit 2 ;;
esac

# shellcheck disable=SC1091
source "${CODI_DIR}/config.env"
PYTHON_BIN="${BASELINE_ROOT}/.venv/bin/python"
[[ -x "${PYTHON_BIN}" ]] || { echo "missing project Python: ${PYTHON_BIN}" >&2; exit 1; }

STAGE_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
if [[ "${VARIANT}" == codi ]]; then
  EPOCHS=10
  FINAL_STEP=29990
else
  EPOCHS=12
  FINAL_STEP=35988
fi
MODEL_PATH="${CODI_LLAMA1B_PATH:-${STAGE_ROOT}/models/Llama-3.2-1B-Instruct}"
MODEL_NAME="${MODEL_PATH##*/}"
CHECKPOINT="${STAGE_ROOT}/outputs/llama1b_nodecoder_${VARIANT}/${MODEL_NAME}/ep_${EPOCHS}/lr_0.0008/seed_${SEED}/checkpoint-${FINAL_STEP}"
RESULT_DIR="${STAGE_ROOT}/evaluation/${VARIANT}/seed_${SEED}/final_epoch"
RETRY_DIR="${STAGE_ROOT}/runs/${VARIANT}/seed_${SEED}/svamp_retry"
mkdir -p "${RETRY_DIR}/logs" "${RETRY_DIR}/metadata"

python3 - "${CHECKPOINT}/trainer_state.json" "${EPOCHS}" "${FINAL_STEP}" "${RESULT_DIR}" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

state_path, expected_epoch, expected_step, result_text = sys.argv[1:]
state = json.loads(Path(state_path).read_text())
if not math.isclose(float(state.get("epoch", -1)), float(expected_epoch), abs_tol=1e-6):
    raise SystemExit("final checkpoint epoch mismatch")
if int(state.get("global_step", -1)) != int(expected_step):
    raise SystemExit("final checkpoint step mismatch")
summary = Path(result_text) / "summary" / "all_results.csv"
rows = list(csv.DictReader(summary.open(newline="", encoding="utf-8-sig")))
datasets = [row.get("dataset") for row in rows]
expected = {"gsm8k", "commonsense", "gsm-hard", "asdiv"}
if len(rows) != 4 or set(datasets) != expected:
    raise SystemExit(f"refusing retry: expected only SVAMP missing, got {datasets}")
PY

cd "${CODI_DIR}"
"${PYTHON_BIN}" test_multi_dataset.py \
  --model_name_or_path "${MODEL_PATH}" \
  --ckpt_dir "${CHECKPOINT}" \
  --datasets "svamp" \
  --num_runs 1 \
  --result_dir "${RESULT_DIR}" \
  --save_latents False \
  --seed "${SEED}" \
  --model_max_length 512 \
  --bf16 \
  --lora_r 128 \
  --lora_alpha 32 \
  --lora_init \
  --batch_size 128 \
  --greedy True \
  --num_latent 6 \
  --use_prj True \
  --prj_dim 2048 \
  --prj_no_ln False \
  --prj_dropout 0.0 \
  --inf_latent_iterations 6 \
  --remove_eos True \
  --use_lora True \
  --use_decoder False \
  2>&1 | tee "${RETRY_DIR}/logs/eval_svamp.log"

python3 - "${RESULT_DIR}" "${CHECKPOINT##*/}" <<'PY'
import csv
import json
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
model_suffix = sys.argv[2]
expected = {"gsm8k", "commonsense", "svamp", "gsm-hard", "asdiv"}
rows = list(csv.DictReader((result_dir / "summary" / "all_results.csv").open(
    newline="", encoding="utf-8-sig"
)))
datasets = [row.get("dataset") for row in rows]
if len(rows) != 5 or set(datasets) != expected:
    raise SystemExit(f"five-dataset audit failed: {datasets}")
models = {row.get("model") for row in rows}
if len(models) != 1:
    raise SystemExit(f"expected one model, got {models}")
model = next(iter(models))
if not model.endswith(model_suffix):
    raise SystemExit(f"model/checkpoint mismatch: {model}")
for dataset in expected:
    run_dir = result_dir / "models" / model / dataset / "run_0"
    for filename in ("predictions.json", "raw_outputs.json", "metrics.json"):
        artifact = run_dir / filename
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise SystemExit(f"missing artifact: {artifact}")
        json.loads(artifact.read_text(encoding="utf-8"))
print("strict five-dataset retry audit passed")
PY

{
  echo "status=completed"
  echo "completed_at=$(date --iso-8601=seconds)"
  echo "variant=${VARIANT}"
  echo "seed=${SEED}"
  echo "checkpoint=${CHECKPOINT}"
  echo "repair=missing_svamp_only"
} > "${RETRY_DIR}/status.txt"
