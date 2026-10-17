#!/usr/bin/env bash
set -Eeuo pipefail

variant="${1:?usage: $0 codi|codi_sircl 1|22 [retry1]}"
seed="${2:?usage: $0 codi|codi_sircl 1|22 [retry1]}"
attempt_suffix="${3:-}"

case "${variant}:${seed}:${attempt_suffix}" in
  codi:1:|codi_sircl:1:|codi:22:retry1|codi_sircl:22:retry1) ;;
  *)
    echo "ERROR: unsupported formal run: ${variant}:${seed}:${attempt_suffix}" >&2
    exit 2
    ;;
esac

case "${variant}" in
  codi) epochs=10 ;;
  codi_sircl) epochs=12 ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
codi_dir="$(cd "${script_dir}/.." && pwd)"
baseline_root="$(cd "${codi_dir}/.." && pwd)"
# shellcheck disable=SC1091
source "${codi_dir}/config.env"

stage_root="${baseline_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
model_path="${CODI_LLAMA1B_PATH:-${stage_root}/models/Llama-3.2-1B-Instruct}"
model_name="${model_path##*/}"
experiment_name="llama1b_nodecoder_${variant}${attempt_suffix:+_${attempt_suffix}}"
checkpoint_root="${stage_root}/outputs/${experiment_name}/${model_name}/ep_${epochs}/lr_0.0008/seed_${seed}"
result_root="${stage_root}/results/formal_gsm8k_checkpoint_sweeps/${experiment_name}/${model_name}/ep_${epochs}/lr_0.0008/seed_${seed}"
best_result_root="${stage_root}/results/formal_gsm8k_best/${experiment_name}/${model_name}/ep_${epochs}/lr_0.0008/seed_${seed}"
log_root="${stage_root}/logs/formal_gsm8k_checkpoint_sweeps/${experiment_name}/seed_${seed}"
status_file="${result_root}/STATUS.md"
python_bin="${baseline_root}/.venv/bin/python"
batch_size="${EVAL_BATCH_SIZE:-128}"

[[ -x "${python_bin}" ]] || { echo "ERROR: missing Python: ${python_bin}" >&2; exit 1; }
[[ -d "${checkpoint_root}" ]] || { echo "ERROR: missing checkpoint root: ${checkpoint_root}" >&2; exit 1; }
mkdir -p "${result_root}" "${best_result_root}" "${log_root}"

mapfile -t checkpoints < <(
  find "${checkpoint_root}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' \
    -printf '%f\n' | sort -t- -k2,2n
)
if [[ "${#checkpoints[@]}" -ne "${epochs}" ]]; then
  echo "ERROR: expected ${epochs} checkpoints, got ${#checkpoints[@]}" >&2
  exit 1
fi

write_status() {
  local state="$1"
  local detail="$2"
  {
    echo "# No-decoder formal checkpoint sweep"
    echo
    echo "- state: ${state}"
    echo "- variant: ${variant}"
    echo "- seed: ${seed}"
    echo "- attempt: ${attempt_suffix:-original}"
    echo "- detail: ${detail}"
    echo "- updated_at: $(date --iso-8601=seconds)"
  } > "${status_file}"
}

write_status running "starting GSM8K checkpoint sweep"
cd "${codi_dir}"
for checkpoint_name in "${checkpoints[@]}"; do
  checkpoint="${checkpoint_root}/${checkpoint_name}"
  result_dir="${result_root}/${checkpoint_name}"
  summary="${result_dir}/summary/all_results.csv"
  if [[ -s "${summary}" ]]; then
    echo "[$(date --iso-8601=seconds)] already evaluated: ${checkpoint_name}"
    continue
  fi
  if [[ -e "${result_dir}" ]]; then
    echo "ERROR: refusing to append to incomplete result directory: ${result_dir}" >&2
    exit 1
  fi

  write_status running "evaluating GSM8K ${checkpoint_name}"
  "${python_bin}" test_multi_dataset.py \
    --model_name_or_path "${model_path}" \
    --ckpt_dir "${checkpoint}" \
    --datasets "gsm8k" \
    --num_runs 1 \
    --result_dir "${result_dir}" \
    --save_latents False \
    --seed "${seed}" \
    --model_max_length 512 \
    --bf16 \
    --lora_r 128 \
    --lora_alpha 32 \
    --lora_init \
    --batch_size "${batch_size}" \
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
    2>&1 | tee "${log_root}/${checkpoint_name}.log"
done

"${python_bin}" - "${checkpoint_root}" "${result_root}" "${epochs}" <<'PY'
import csv
import sys
from pathlib import Path

checkpoint_root = Path(sys.argv[1])
result_root = Path(sys.argv[2])
expected = int(sys.argv[3])
rows = []
for checkpoint in sorted(
    checkpoint_root.glob("checkpoint-*"),
    key=lambda path: int(path.name.split("-")[-1]),
):
    summary = result_root / checkpoint.name / "summary" / "all_results.csv"
    with summary.open(newline="", encoding="utf-8-sig") as handle:
        result_rows = list(csv.DictReader(handle))
    if len(result_rows) != 1 or result_rows[0].get("dataset") != "gsm8k":
        raise SystemExit(f"incomplete GSM8K result: {summary}")
    rows.append({
        "checkpoint": checkpoint.name,
        "global_step": int(checkpoint.name.split("-")[-1]),
        "gsm8k_accuracy": float(result_rows[0]["accuracy"]),
    })
if len(rows) != expected:
    raise SystemExit(f"expected {expected} sweep rows, got {len(rows)}")

sweep_csv = result_root / "gsm8k_checkpoint_sweep.csv"
with sweep_csv.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

best = sorted(rows, key=lambda row: (-row["gsm8k_accuracy"], row["global_step"]))[0]
(result_root / "best_checkpoint.txt").write_text(
    f'{best["checkpoint"]}\n', encoding="utf-8"
)
print(best["checkpoint"])
PY

best_checkpoint_name="$(tr -d '[:space:]' < "${result_root}/best_checkpoint.txt")"
best_checkpoint="${checkpoint_root}/${best_checkpoint_name}"
best_result_dir="${best_result_root}/${best_checkpoint_name}"
best_summary="${best_result_dir}/summary/all_results.csv"

if [[ ! -s "${best_summary}" ]]; then
  if [[ -e "${best_result_dir}" ]]; then
    echo "ERROR: refusing to append to incomplete best-result directory: ${best_result_dir}" >&2
    exit 1
  fi
  write_status running "evaluating four benchmarks at ${best_checkpoint_name}"
  "${python_bin}" test_multi_dataset.py \
    --model_name_or_path "${model_path}" \
    --ckpt_dir "${best_checkpoint}" \
    --datasets "gsm8k svamp gsm-hard asdiv" \
    --num_runs 1 \
    --result_dir "${best_result_dir}" \
    --save_latents False \
    --seed "${seed}" \
    --model_max_length 512 \
    --bf16 \
    --lora_r 128 \
    --lora_alpha 32 \
    --lora_init \
    --batch_size "${batch_size}" \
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
    2>&1 | tee "${log_root}/${best_checkpoint_name}_four_benchmarks.log"
fi

"${python_bin}" - "${best_result_dir}" "${best_checkpoint_name}" <<'PY'
import csv
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
checkpoint_name = sys.argv[2]
expected = {"gsm8k", "svamp", "gsm-hard", "asdiv"}
summary = result_dir / "summary" / "all_results.csv"
with summary.open(newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))
datasets = {row.get("dataset") for row in rows}
if len(rows) != 4 or datasets != expected:
    raise SystemExit(f"incomplete best-checkpoint result: {summary}: {datasets}")
(result_dir.parent / "SELECTED_CHECKPOINT.txt").write_text(
    f"{checkpoint_name}\n", encoding="utf-8"
)
print(summary)
PY

write_status complete "selected ${best_checkpoint_name}; four-benchmark evaluation complete"
