"""Run an isolated four-GPU replica without editing the active two-GPU launcher."""

import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[2]
TAG = "length_gap_A_12ep_seed11_4gpu_20261018_v1"
BASE_SHA256 = "09f135f7b7ef9bd4bbde43c3c1bd8c68f32119269d8a84c3767875eb21ce7c08"


def render():
    base = Path(__file__).with_name("train_llama1b_nodecoder.sh")
    source = base.read_text()
    if hashlib.sha256(base.read_bytes()).hexdigest() != BASE_SHA256:
        raise RuntimeError("Approved base launcher changed; review the four-GPU recipe")
    replacements = {
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"': "SCRIPT_DIR="
        + shlex.quote(str(base.parent)),
        "Approved A experiments use two GPUs, per-GPU batch 32, accumulation 2,": "Four-GPU A replicas use four GPUs, per-GPU batch 32, accumulation 1,",
        "length_gap_A_12ep_seed11_2gpu_20261018_v1": TAG,
        "  NPROC_PER_NODE=2\n  GRAD_ACC=2": "  NPROC_PER_NODE=4\n  GRAD_ACC=1",
        '[[ "${NPROC_PER_NODE}" == "2" && "${GRAD_ACC}" == "2" && "${PER_DEVICE_BATCH}" == "32" ]]': '[[ "${NPROC_PER_NODE}" == "4" && "${GRAD_ACC}" == "1" && "${PER_DEVICE_BATCH}" == "32" ]]',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError(f"Four-GPU conversion is ambiguous: {old}")
        source = source.replace(old, new)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", required=True, choices=["A01", "A02", "A03", "A04"]
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    source = render()
    env = os.environ.copy()
    env["CODI_A_STAGE_TAG"] = TAG
    env["MASTER_PORT"] = str(27100 + int(args.experiment[1:]) * 10)
    command = ["--experiment", args.experiment]
    if args.dry_run:
        return subprocess.run(
            ["bash", "-s", "--", *command, "--dry-run"],
            input=source,
            text=True,
            env=env,
        ).returncode
    stage = (
        Path(
            env.get("CODI_RUN_ROOT", str(ROOT / "CODI_rebuttal_runs/rebuttal_20260325"))
        )
        / TAG
    )
    code = stage / "code"
    code.mkdir(parents=True, exist_ok=True)
    snapshot = code / f"train_{args.experiment}_four_gpu.actual.sh"
    with snapshot.open("x") as handle:
        handle.write(source)
    with (code / f"{args.experiment}.provenance.json").open("x") as handle:
        import json

        json.dump(
            {
                "base_sha256": BASE_SHA256,
                "rendered_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "gpus": 4,
                "per_gpu_batch": 32,
                "gradient_accumulation": 1,
                "global_batch": 128,
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    return subprocess.run(
        ["bash", str(snapshot), *command], cwd=ROOT, env=env
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
