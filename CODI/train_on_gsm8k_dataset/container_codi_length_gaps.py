"""Launch and track the eight approved two-GPU experiments on HPC2 containers."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
PLACEMENT = {
    "a800_8": {"A01": "0,1", "A03": "2,3", "A02": "4,5", "A04": "6,7"},
    "a800_4_4": {"A05": "0,1", "A07": "2,3"},
    "a800_4_1": {"A06": "0,1", "A08": "2,3"},
}
STAGE = Path(
    os.environ.get("CODI_RUN_ROOT", str(ROOT / "CODI_rebuttal_runs/rebuttal_20260325"))
) / os.environ.get("CODI_A_STAGE_TAG", "length_gap_A_12ep_seed11_2gpu_20261018_v1")


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def port(experiment):
    return 25100 + int(experiment[1:]) * 10


def run(container, experiment):
    devices = PLACEMENT[container][experiment]
    environment = os.environ.copy()
    cache = (
        ROOT / "CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
    )
    environment.update(
        CUDA_VISIBLE_DEVICES=devices,
        MASTER_PORT=str(port(experiment)),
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
        "devices": devices,
        "master_port": port(experiment),
        "started_at": now(),
        "status": "running",
    }
    path = STAGE / "container_status" / f"{experiment}.json"
    command = [
        "bash",
        str(SCRIPT.parent / "train_llama1b_nodecoder.sh"),
        "--experiment",
        experiment,
    ]
    child = subprocess.Popen(command, cwd=ROOT, env=environment)
    state["child_pid"] = child.pid
    while True:
        code = child.poll()
        state["heartbeat"] = now()
        if code is not None:
            state.update(status="completed" if code == 0 else "failed", exit_code=code)
        write_json(path, state)
        if code is not None:
            return code
        time.sleep(30)


def launch(container):
    import torch

    placement = PLACEMENT[container]
    expected = len(placement) * 2
    if not torch.cuda.is_available() or torch.cuda.device_count() != expected:
        raise RuntimeError(f"{container} requires {expected} visible GPUs")
    inventory = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    if any(int(line.split(",")[-1].strip()) > 512 for line in inventory.splitlines()):
        raise RuntimeError("A GPU is already in use; refusing overlapping placement")
    handles_path = STAGE / "container_handles" / f"{container}.json"
    handles_path.parent.mkdir(parents=True, exist_ok=True)
    with handles_path.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if handles_path.exists():
            raise FileExistsError(f"Container already launched: {handles_path}")
        for experiment in placement:
            if (STAGE / "runs" / experiment / "resolved_config.json").exists():
                raise FileExistsError(f"Experiment already exists: {experiment}")
            with socket.socket() as probe:
                probe.bind(("0.0.0.0", port(experiment)))
        files = [
            "CODI/train.py",
            "CODI/src/model.py",
            str(SCRIPT.relative_to(ROOT)),
            "CODI/train_on_gsm8k_dataset/train_llama1b_nodecoder.sh",
        ]
        handles = {
            "cluster": "HPC2",
            "runtime": "container",
            "container": container,
            "hostname": socket.gethostname(),
            "started_at": now(),
            "gpu_inventory": inventory.splitlines(),
            "source_sha256": {
                p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files
            },
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "jobs": [],
        }
        for experiment, devices in placement.items():
            logfile = STAGE / "container_logs" / f"{experiment}.log"
            logfile.parent.mkdir(parents=True, exist_ok=True)
            with logfile.open("x") as output:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        str(SCRIPT),
                        "run",
                        "--container",
                        container,
                        "--experiment",
                        experiment,
                    ],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            handles["jobs"].append(
                {
                    "experiment": experiment,
                    "devices": devices,
                    "pid": child.pid,
                    "log": str(logfile),
                }
            )
            write_json(handles_path, handles)
        print(json.dumps(handles, indent=2))


def progress(experiment):
    logfile = STAGE / "container_logs" / f"{experiment}.log"
    if not logfile.exists():
        return ""
    with logfile.open("rb") as handle:
        handle.seek(max(0, logfile.stat().st_size - 65536))
        tail = handle.read().decode(errors="replace").replace("\r", "\n")
    matches = re.findall(r"\b(\d+/\d+) \[([^\]\n]+)\]", tail)
    return " ".join(matches[-1]) if matches else "initializing"


def watch():
    monitor = STAGE / "monitor"
    monitor.mkdir(parents=True, exist_ok=True)
    write_json(
        monitor / "container_monitor_handle.json",
        {"pid": os.getpid(), "hostname": socket.gethostname(), "started_at": now()},
    )
    while True:
        lines = [
            "# HPC2 A-group experiments",
            "",
            f"Updated: {now()}",
            "",
            "| ID | Container | GPUs | Status | Progress |",
            "| --- | --- | --- | --- | --- |",
        ]
        terminal = 0
        for container, placement in PLACEMENT.items():
            for experiment, devices in placement.items():
                state_path = STAGE / "container_status" / f"{experiment}.json"
                state = (
                    json.loads(state_path.read_text()) if state_path.exists() else {}
                )
                status = state.get("status", "not_started")
                terminal += status in {"failed", "completed"}
                if status == "running":
                    age = datetime.now(timezone.utc) - datetime.fromisoformat(
                        state["heartbeat"]
                    )
                    if age.total_seconds() > 180:
                        status = "heartbeat_stale"
                lines.append(
                    f"| {experiment} | {container} | {devices} | {status} | {progress(experiment)} |"
                )
        temporary = monitor / f".STATUS.{os.getpid()}.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(monitor / "STATUS.md")
        with (monitor / "container_monitor.log").open("a") as handle:
            handle.write("\n".join(lines) + "\n\n")
        if terminal == 8:
            return 0
        time.sleep(1800)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["launch", "run", "watch"])
    parser.add_argument("--container", choices=PLACEMENT)
    parser.add_argument("--experiment")
    args = parser.parse_args()
    if args.action == "watch":
        return watch()
    if args.container is None:
        parser.error("--container is required for launch/run")
    if args.action == "launch":
        launch(args.container)
        return 0
    if args.experiment not in PLACEMENT[args.container]:
        parser.error("experiment does not belong to this container")
    return run(args.container, args.experiment)


if __name__ == "__main__":
    raise SystemExit(main())
