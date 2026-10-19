"""Use idle four-GPU groups for the approved six-token experiment replicas."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import train_codi_t6_hpc3 as driver


def idle(devices):
    prefix = ["nvidia-smi", "--id=" + devices, "--format=csv,noheader,nounits"]
    memory = subprocess.check_output(prefix + ["--query-gpu=memory.used"], text=True)
    processes = subprocess.check_output(
        prefix + ["--query-compute-apps=pid"], text=True
    )
    values = [int(line) for line in memory.splitlines()]
    return len(values) == 4 and max(values) <= 512 and not processes.strip()


def preference(task, container):
    if container == "a800_8":
        return 0 if task["data_name"] == "icot" else 1
    own = "qwen06b" if container == "a800_4_4" else "llama3b"
    if task["data_name"] == "commonsense" and task["model"] == own:
        return 0
    return 1 if task["data_name"] == "icot" else 2


def worker(container, devices):
    stage = driver.STAGE
    handle_path = stage / "workers" / f"{container}.json"
    if handle_path.exists():
        raise FileExistsError(handle_path)
    state = {
        "container": container,
        "devices": devices,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "started_at": driver.now(),
        "status": "waiting",
        "current_task": None,
    }
    while True:
        state["heartbeat"] = driver.now()
        driver.write(handle_path, state)
        if not idle(devices):
            time.sleep(20)
            continue
        with (stage / "claims.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            plan = json.loads(driver.PLAN.read_text())
            pending = [
                (index, task)
                for index, task in enumerate(plan["tasks"])
                if not (stage / "claims" / f"{task['id']}.json").exists()
            ]
            if not pending:
                state.update(
                    status="finished", ended_at=driver.now(), current_task=None
                )
                driver.write(handle_path, state)
                return
            index, task = min(
                pending, key=lambda item: (preference(item[1], container), item[0])
            )
            claim = {
                "task_id": task["id"],
                "task_index": index,
                "container": container,
                "devices": devices,
                "worker_pid": os.getpid(),
                "started_at": driver.now(),
                "status": "running",
            }
            driver.write(stage / "claims" / f"{task['id']}.json", claim)
        state.update(status="running", current_task=task["id"])
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = devices
        logfile = stage / "container_logs" / f"{task['id']}.log"
        logfile.parent.mkdir(exist_ok=True)
        with logfile.open("x") as output:
            child = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(driver.__file__).resolve()),
                    "--task",
                    str(index),
                ],
                cwd=driver.ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        claim["child_pid"] = child.pid
        state["child_pid"] = child.pid
        while child.poll() is None:
            state["heartbeat"] = driver.now()
            claim["heartbeat"] = state["heartbeat"]
            driver.write(handle_path, state)
            driver.write(stage / "claims" / f"{task['id']}.json", claim)
            time.sleep(20)
        claim.update(
            status="completed" if child.returncode == 0 else "failed",
            exit_code=child.returncode,
            ended_at=driver.now(),
        )
        driver.write(stage / "claims" / f"{task['id']}.json", claim)
        state.update(status="waiting", current_task=None, child_pid=None)


def snapshot():
    stage = driver.STAGE
    plan = json.loads(driver.PLAN.read_text())
    rows = []
    for task in plan["tasks"]:
        claim_path = stage / "claims" / f"{task['id']}.json"
        claim = (
            json.loads(claim_path.read_text())
            if claim_path.exists()
            else {"status": "pending"}
        )
        status_path = stage / "runs" / task["id"] / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        superseded = stage / "runs" / task["id"] / "superseded.json"
        if superseded.exists() and claim["status"] in {"failed", "completed"}:
            claim = {**claim, "status": "superseded"}
            status = {
                **status,
                "status": "superseded",
                "replacement": json.loads(superseded.read_text()),
            }
        resource_path = stage / "runs" / task["id"] / "resource_usage.json"
        resources = (
            json.loads(resource_path.read_text()) if resource_path.exists() else {}
        )
        progress = {}
        for name in ["smoke.log", "train.log"]:
            logfile = stage / "runs" / task["id"] / name
            if logfile.exists():
                with logfile.open("rb") as handle:
                    handle.seek(max(0, logfile.stat().st_size - 131072))
                    text = handle.read().decode(errors="replace")
                matches = re.findall(
                    r"\b(\d+)/(\d+)\s*\[([^\]\n]+)\]", text.replace("\r", "\n")
                )
                progress[name] = matches[-1] if matches else None
        rows.append(
            {
                "task": task,
                "claim": claim,
                "runtime": status,
                "progress": progress,
                "resources": resources,
            }
        )
    driver.write(
        stage / "monitor/progress.json", {"checked_at": driver.now(), "tasks": rows}
    )
    lines = [
        "# HPC2 container four-GPU replicas",
        "",
        f"Checked: {driver.now()}",
        "",
        "| Task | Model | Dataset | Method | Container | State | Runtime |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        task = row["task"]
        claim = row["claim"]
        lines.append(
            "| "
            + " | ".join(
                [
                    task["id"],
                    task["model"],
                    task["data_name"],
                    task["method"],
                    claim.get("container", "--"),
                    claim["status"],
                    row["runtime"].get("status", "not_started"),
                ]
            )
            + " |"
        )
    (stage / "monitor/STATUS.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "checked_at": driver.now(),
                "states": [(r["task"]["id"], r["claim"]["status"]) for r in rows],
            }
        ),
        flush=True,
    )
    return all(
        row["claim"]["status"] in {"completed", "failed", "superseded"} for row in rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", choices=["a800_4_4", "a800_4_1", "a800_8"])
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=1800)
    args = parser.parse_args()
    assert args.interval_seconds >= 30
    assert "hpc2_containers" in driver.STAGE.name, driver.STAGE
    if args.watch or args.once:
        if args.watch:
            driver.write(
                driver.STAGE / "monitor/handle.json",
                {
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "started_at": driver.now(),
                    "interval_seconds": args.interval_seconds,
                },
            )
        while True:
            if snapshot() or args.once:
                break
            subprocess.run(["sleep", str(args.interval_seconds)], check=True)
    elif args.container:
        worker(args.container, args.devices)
    else:
        parser.error("Choose --container, --watch or --once")


if __name__ == "__main__":
    main()
