#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODI_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASELINE_ROOT="$(cd "${CODI_DIR}/.." && pwd)"
VARIANT="${1:?usage: $0 codi|codi_sircl|codi_quadratic}"
case "${VARIANT}" in
  codi) EPOCHS=10 ;;
  codi_sircl|codi_quadratic) EPOCHS=12 ;;
  *) echo "invalid variant: ${VARIANT}" >&2; exit 2 ;;
esac

# shellcheck disable=SC1091
source "${CODI_DIR}/config.env"
PYTHON_BIN="${BASELINE_ROOT}/.venv/bin/python"
[[ -x "${PYTHON_BIN}" ]] || { echo "missing project Python: ${PYTHON_BIN}" >&2; exit 1; }
STAGE_ROOT="${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
MODEL_PATH="${CODI_LLAMA1B_PATH:-${STAGE_ROOT}/models/Llama-3.2-1B-Instruct}"
MODEL_NAME="${MODEL_PATH##*/}"
if [[ "${VARIANT}" == codi_quadratic ]]; then
  EXPERIMENT_NAME="llama1b_nodecoder_codi_quadratic_retry1"
else
  EXPERIMENT_NAME="llama1b_nodecoder_${VARIANT}"
fi
CHECKPOINT_ROOT="${STAGE_ROOT}/outputs/${EXPERIMENT_NAME}/${MODEL_NAME}/ep_${EPOCHS}/lr_0.0008/seed_22"
SWEEP_ROOT="${STAGE_ROOT}/diagnostics/seed22_checkpoint_sweep/${VARIANT}"
mkdir -p "${SWEEP_ROOT}/logs"

declare -a CHECKPOINTS=()
mapfile -t CHECKPOINTS < <(
  find "${CHECKPOINT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' \
    -printf '%f\n' | sort -t- -k2,2n
)
if [[ "${#CHECKPOINTS[@]}" -ne "${EPOCHS}" ]]; then
  echo "expected ${EPOCHS} checkpoints, got ${#CHECKPOINTS[@]}" >&2
  exit 1
fi

cd "${CODI_DIR}"
for checkpoint_name in "${CHECKPOINTS[@]}"; do
  checkpoint="${CHECKPOINT_ROOT}/${checkpoint_name}"
  result_dir="${SWEEP_ROOT}/${checkpoint_name}"
  if [[ -s "${result_dir}/summary/all_results.csv" ]]; then
    echo "[$(date --iso-8601=seconds)] already evaluated: ${checkpoint_name}"
    continue
  fi
  if [[ -e "${result_dir}" ]]; then
    echo "refusing to append to incomplete result directory: ${result_dir}" >&2
    exit 1
  fi
  echo "[$(date --iso-8601=seconds)] evaluating ${VARIANT} ${checkpoint_name}"
  "${PYTHON_BIN}" test_multi_dataset.py \
    --model_name_or_path "${MODEL_PATH}" \
    --ckpt_dir "${checkpoint}" \
    --datasets "gsm8k" \
    --num_runs 1 \
    --result_dir "${result_dir}" \
    --save_latents False \
    --seed 22 \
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
    2>&1 | tee "${SWEEP_ROOT}/logs/${checkpoint_name}.log"
done

python3 - "${CHECKPOINT_ROOT}" "${SWEEP_ROOT}" "${EPOCHS}" <<'PY'
import csv
import json
import sys
from pathlib import Path

checkpoint_root = Path(sys.argv[1])
sweep_root = Path(sys.argv[2])
expected_text = sys.argv[3]
expected = int(expected_text)
rows = []
for checkpoint in sorted(
    checkpoint_root.glob("checkpoint-*"),
    key=lambda path: int(path.name.split("-")[-1]),
):
    result_path = sweep_root / checkpoint.name / "summary" / "all_results.csv"
    result_rows = list(csv.DictReader(result_path.open(newline="", encoding="utf-8-sig")))
    if len(result_rows) != 1 or result_rows[0].get("dataset") != "gsm8k":
        raise SystemExit(f"incomplete GSM8K result: {result_path}")
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    loss_entries = [
        item for item in state.get("log_history", [])
        if "loss" in item and "step" in item
    ]
    rows.append({
        "checkpoint": checkpoint.name,
        "epoch": state.get("epoch"),
        "global_step": state.get("global_step"),
        "last_logged_loss": loss_entries[-1]["loss"] if loss_entries else "",
        "gsm8k_accuracy": result_rows[0]["accuracy"],
    })
if len(rows) != expected:
    raise SystemExit(f"expected {expected} sweep rows, got {len(rows)}")
output = sweep_root / "gsm8k_checkpoint_sweep.csv"
with output.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(output)
PY
