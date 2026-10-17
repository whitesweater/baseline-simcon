"""Repeat only CommonsenseQA CODI+SIRCL with lambda 0.1 and the same protocol."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

import container_codi_length_gaps as runtime
from train_codi_length_gaps_four_gpu import BASE_SHA256


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
TAG = "commonsense_codi_sircl_lambda0p1_12ep_seed11_20261018_v1"
STAGE = (
    Path(
        os.environ.get(
            "CODI_RUN_ROOT", str(ROOT / "CODI_rebuttal_runs/rebuttal_20260325")
        )
    )
    / TAG
)
PLACEMENT = {"a800_4_4": {"A07": "2,3"}, "a800_4_1": {"A08": "2,3"}}


def render():
    base = SCRIPT.with_name("train_llama1b_nodecoder.sh")
    source = base.read_text()
    if hashlib.sha256(base.read_bytes()).hexdigest() != BASE_SHA256:
        raise RuntimeError(
            "Approved base launcher changed; review the lambda-only update"
        )
    replacements = {
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"': "SCRIPT_DIR="
        + shlex.quote(str(base.parent)),
        "length_gap_A_12ep_seed11_2gpu_20261018_v1": TAG,
        "  SIRCL_LOSS_FACTOR=0.05": "  SIRCL_LOSS_FACTOR=0.1",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError(f"Ambiguous lambda-only update: {old}")
        source = source.replace(old, new)
    return source


def train(experiment, dry_run=False):
    source = render()
    env = os.environ.copy()
    env.update(CODI_A_STAGE_TAG=TAG, MASTER_PORT=str(29100 + int(experiment[1:]) * 10))
    arguments = ["--experiment", experiment]
    if dry_run:
        return subprocess.run(
            ["bash", "-s", "--", *arguments, "--dry-run"],
            input=source,
            text=True,
            env=env,
        ).returncode
    code = STAGE / "code"
    code.mkdir(parents=True, exist_ok=True)
    snapshot = code / f"train_{experiment}_lambda0p1.actual.sh"
    with snapshot.open("x") as handle:
        handle.write(source)
    runtime.write_json(
        code / f"{experiment}.provenance.json",
        {
            "base_sha256": BASE_SHA256,
            "rendered_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "changed_training_parameter": "trajectory_loss_factor",
            "old_value": 0.05,
            "new_value": 0.1,
            "baseline_policy": "reuse_A05_A06_no_training",
        },
    )
    return subprocess.run(
        ["bash", str(snapshot), *arguments], cwd=ROOT, env=env
    ).returncode


def run(container, experiment):
    cache = (
        ROOT / "CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
    )
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=PLACEMENT[container][experiment],
        CODI_A_STAGE_TAG=TAG,
        HF_HOME=str(cache / "hf_home"),
        HF_DATASETS_CACHE=str(cache / "hf_datasets_cache"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_XET="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        CODI_CONTAINER_NAME=container,
    )
    state = {
        "experiment": experiment,
        "container": container,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "devices": PLACEMENT[container][experiment],
        "started_at": runtime.now(),
        "status": "running",
        "trajectory_loss_factor": 0.1,
    }
    child = subprocess.Popen(
        [sys.executable, str(SCRIPT), "train", "--experiment", experiment],
        cwd=ROOT,
        env=env,
    )
    state["child_pid"] = child.pid
    while True:
        code = child.poll()
        state["heartbeat"] = runtime.now()
        if code is not None:
            state.update(status="completed" if code == 0 else "failed", exit_code=code)
        runtime.write_json(STAGE / "container_status" / f"{experiment}.json", state)
        if code is not None:
            return code
        time.sleep(30)


def watch():
    monitor = STAGE / "monitor"
    monitor.mkdir(parents=True, exist_ok=True)
    runtime.write_json(
        monitor / "container_monitor_handle.json",
        {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": runtime.now(),
        },
    )
    while True:
        lines = [
            "# CommonsenseQA CODI+SIRCL lambda 0.1",
            "",
            f"Updated: {runtime.now()}",
            "",
            "Only A07/A08 are retrained; A05/A06 baselines are reused.",
            "",
            "| ID | Container | Status | Progress |",
            "| --- | --- | --- | --- |",
        ]
        terminal = 0
        for container, jobs in PLACEMENT.items():
            for experiment in jobs:
                path = STAGE / "container_status" / f"{experiment}.json"
                state = json.loads(path.read_text()) if path.exists() else {}
                status = state.get("status", "not_started")
                terminal += status in {"completed", "failed"}
                lines.append(
                    f"| {experiment} | {container} | {status} | {runtime.progress(experiment)} |"
                )
        temporary = monitor / f".STATUS.{os.getpid()}.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(monitor / "STATUS.md")
        with (monitor / "monitor.log").open("a") as handle:
            handle.write("\n".join(lines) + "\n\n")
        if terminal == 2:
            return 0
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "launch", "run", "watch"])
    parser.add_argument("--container", choices=PLACEMENT)
    parser.add_argument("--experiment", choices=["A07", "A08"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    runtime.STAGE, runtime.SCRIPT, runtime.PLACEMENT = STAGE, SCRIPT, PLACEMENT
    runtime.port = lambda experiment: 29100 + int(experiment[1:]) * 10
    if args.action == "watch":
        return watch()
    if args.action == "train":
        if args.experiment is None:
            parser.error("--experiment is required")
        return train(args.experiment, args.dry_run)
    if args.container is None:
        parser.error("--container is required")
    if args.action == "launch":
        render()
        os.environ["CODI_A_STAGE_TAG"] = TAG
        os.environ["CUDA_VISIBLE_DEVICES"] = next(
            iter(PLACEMENT[args.container].values())
        )
        runtime.launch(args.container)
        return 0
    if args.experiment not in PLACEMENT[args.container]:
        parser.error("experiment does not belong to this container")
    return run(args.container, args.experiment)


if __name__ == "__main__":
    raise SystemExit(main())
