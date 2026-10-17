"""Reuse each CommonsenseQA container after its training and evaluation finish."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from train_codi_length_gaps_four_gpu import ROOT, TAG


OLD_STAGE = (
    ROOT
    / "CODI_rebuttal_runs/rebuttal_20260325/length_gap_A_12ep_seed11_2gpu_20261018_v1"
)
STAGE = (
    Path(
        os.environ.get(
            "CODI_RUN_ROOT", str(ROOT / "CODI_rebuttal_runs/rebuttal_20260325")
        )
    )
    / TAG
)
SCHEDULE = {
    "a800_4_4": {"wait_for": ["A05", "A07"], "experiments": ["A02", "A01"]},
    "a800_4_1": {"wait_for": ["A06", "A08"], "experiments": ["A04", "A03"]},
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_state(experiment):
    path = OLD_STAGE / "container_status" / f"{experiment}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def parents_finished(experiments):
    return all(
        read_state(experiment).get("status") in {"completed", "failed"}
        for experiment in experiments
    )


def devices_idle():
    data = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    used = [int(line.strip()) for line in data.splitlines()]
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    return len(used) == 4 and max(used) <= 512 and not apps.strip()


def update(path, state):
    state["heartbeat"] = now()
    temporary = path.with_suffix(f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)
    lines = [
        "# Deferred four-GPU replicas",
        "",
        f"Updated: {state['heartbeat']}",
        "",
        f"Container: {state['container']}; dispatcher PID: {state['pid']}",
        "",
        f"State: {state['status']}",
        "",
        f"Waiting for: {', '.join(state['wait_for'])}",
        "",
        f"Priority order: {', '.join(state['experiments'])}",
        "",
        f"Current experiment: {state.get('current_experiment', '')}",
        "",
        "Each replica uses GPUs 0,1,2,3; global batch 128 = 4 x 32 x 1.",
        "",
        "Completed or skipped:",
        "",
        "```json",
        json.dumps(state["finished"], indent=2),
        "```",
    ]
    report = path.with_suffix(".md")
    temporary = report.with_suffix(f".tmp.{os.getpid()}")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", choices=SCHEDULE, required=True)
    args = parser.parse_args()
    schedule = SCHEDULE[args.container]
    monitor = STAGE / "monitor"
    monitor.mkdir(parents=True, exist_ok=True)
    state_path = monitor / f"deferred_{args.container}.json"
    with (monitor / f"{args.container}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_path.exists():
            raise FileExistsError(
                "Dispatcher already exists; inspect its state before restarting"
            )
        state = {
            "container": args.container,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": now(),
            "status": "waiting_for_commonsense",
            **schedule,
            "finished": [],
        }
        print(f"{now()} waiting for {schedule['wait_for']}", flush=True)
        while not parents_finished(schedule["wait_for"]) or not devices_idle():
            update(state_path, state)
            time.sleep(30)
        env = os.environ.copy()
        cache = (
            ROOT
            / "CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
        )
        env.update(
            CUDA_VISIBLE_DEVICES="0,1,2,3",
            HF_HOME=str(cache / "hf_home"),
            HF_DATASETS_CACHE=str(cache / "hf_datasets_cache"),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            HF_HUB_DISABLE_XET="1",
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="4",
            CODI_CONTAINER_NAME=args.container,
        )
        for experiment in schedule["experiments"]:
            # An already finished original result needs no acceleration. This decision
            # depends only on successful completion, never on test-set accuracy.
            if read_state(experiment).get("status") == "completed":
                state["finished"].append(
                    {"experiment": experiment, "status": "skipped_original_completed"}
                )
                update(state_path, state)
                continue
            if not devices_idle():
                state.update(status="blocked_gpu_busy", current_experiment=experiment)
                update(state_path, state)
                raise RuntimeError(
                    "Four GPUs are not idle; refusing overlapping training"
                )
            logfile = STAGE / "container_logs" / f"{experiment}.log"
            logfile.parent.mkdir(parents=True, exist_ok=True)
            with logfile.open("x") as output:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        str(
                            Path(__file__).with_name(
                                "train_codi_length_gaps_four_gpu.py"
                            )
                        ),
                        "--experiment",
                        experiment,
                    ],
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            state.update(
                status="running_four_gpu",
                current_experiment=experiment,
                child_pid=child.pid,
                log=str(logfile),
            )
            print(
                f"{now()} started {experiment}, pid={child.pid}, GPUs=0,1,2,3",
                flush=True,
            )
            while child.poll() is None:
                update(state_path, state)
                time.sleep(30)
            state["finished"].append(
                {
                    "experiment": experiment,
                    "exit_code": child.returncode,
                    "ended_at": now(),
                }
            )
            if child.returncode:
                state["status"] = "failed_four_gpu"
                update(state_path, state)
                return child.returncode
        state["status"] = "completed"
        update(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
