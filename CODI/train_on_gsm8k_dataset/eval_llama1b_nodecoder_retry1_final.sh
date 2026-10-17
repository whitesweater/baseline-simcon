#!/usr/bin/env bash
set -Eeuo pipefail

variant="${1:?usage: $0 codi|codi_sircl|codi_quadratic}"
case "${variant}" in
  codi)
    epochs=10
    expected_step=29990
    ;;
  codi_sircl|codi_quadratic)
    epochs=12
    expected_step=35988
    ;;
  *)
    echo "ERROR: invalid variant: ${variant}" >&2
    exit 2
    ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
codi_dir="$(cd "${script_dir}/.." && pwd)"
baseline_root="$(cd "${codi_dir}/.." && pwd)"
# shellcheck disable=SC1091
source "${codi_dir}/config.env"

stage_root="${baseline_root}/CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1"
model_path="${CODI_LLAMA1B_PATH:-${stage_root}/models/Llama-3.2-1B-Instruct}"
model_name="${model_path##*/}"
checkpoint="${stage_root}/outputs/llama1b_nodecoder_${variant}_retry1/${model_name}/ep_${epochs}/lr_0.0008/seed_22/checkpoint-${expected_step}"
result_dir="${stage_root}/evaluation_attempts/${variant}/seed_22/retry1/final_epoch"
log_dir="${stage_root}/runs/${variant}/seed_22_retry1/logs"
mkdir -p "${result_dir}" "${log_dir}"

python_bin="${baseline_root}/.venv/bin/python"
[[ -x "${python_bin}" ]] || { echo "ERROR: missing Python: ${python_bin}" >&2; exit 1; }
[[ -s "${checkpoint}/pytorch_model.bin" ]] || {
  echo "ERROR: missing checkpoint weights: ${checkpoint}" >&2
  exit 1
}

"${python_bin}" - "${checkpoint}/trainer_state.json" "${epochs}" "${expected_step}" <<'PY'
import json
import math
import sys

state = json.load(open(sys.argv[1]))
expected_epoch = int(sys.argv[2])
expected_step = int(sys.argv[3])
epoch = float(state.get("epoch", -1))
step = int(state.get("global_step", -1))
if not math.isclose(epoch, expected_epoch, abs_tol=1e-6) or step != expected_step:
    raise SystemExit(
        f"checkpoint mismatch: expected epoch={expected_epoch}, step={expected_step}; "
        f"got epoch={epoch}, step={step}"
    )
print(f"verified checkpoint: epoch={epoch:g}, step={step}")
PY

if find "${result_dir}" -type f -print -quit | grep -q .; then
  if [[ -s "${result_dir}/summary/all_results.csv" ]] && \
     [[ -s "${result_dir}/summary/comparison_matrix.csv" ]]; then
    echo "complete-looking results already exist; skipping inference and auditing"
  else
    echo "ERROR: refusing to append to incomplete result directory: ${result_dir}" >&2
    exit 1
  fi
else
  cd "${codi_dir}"
  "${python_bin}" test_multi_dataset.py \
    --model_name_or_path "${model_path}" \
    --ckpt_dir "${checkpoint}" \
    --datasets "gsm8k svamp gsm-hard asdiv" \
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
    2>&1 | tee "${log_dir}/eval_retry1_final_four_benchmarks.log"
fi

"${python_bin}" - "${result_dir}" <<'PY'
import csv
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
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
        f"expected exactly {sorted(expected)}, got {datasets}"
    )
model_dirs = [path for path in (result_dir / "models").iterdir() if path.is_dir()]
if len(model_dirs) != 1:
    raise SystemExit(f"expected exactly one model directory, got {model_dirs}")
model_dir = model_dirs[0]
for dataset in expected:
    run_dir = model_dir / dataset / "run_0"
    for filename in ("predictions.json", "raw_outputs.json", "metrics.json"):
        artifact = run_dir / filename
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise SystemExit(f"missing or empty artifact: {artifact}")
print("verified four-benchmark evaluation artifacts")
PY

{
  echo "status=complete"
  echo "variant=${variant}"
  echo "checkpoint=${checkpoint}"
  echo "audited_at=$(date --iso-8601=seconds)"
} > "${result_dir}/AUDIT_COMPLETE.txt"
