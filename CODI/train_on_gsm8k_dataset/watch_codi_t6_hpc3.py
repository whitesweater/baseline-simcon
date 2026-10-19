"""Monitor the six approved HPC3 jobs without submitting or restarting work."""

import argparse
from collections import Counter
import json
import os
import re
import socket
import subprocess

from train_codi_t6_hpc3 import STAGE, now, write


def scheduler_rows(text):
    """Expand compressed Slurm array records into their individual task IDs."""
    rows = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        identifier, *fields = line.strip().split("|")
        match = re.fullmatch(r"(\d+)_\[([\d,%-]+)\]", identifier)
        if not match:
            rows[identifier] = fields
            continue
        for part in match[2].split("%", 1)[0].split(","):
            bounds = list(map(int, part.split("-")))
            for index in range(bounds[0], bounds[-1] + 1):
                rows[f"{match[1]}_{index}"] = fields
    return rows


def snapshot():
    jobs = json.loads((STAGE / "submission.json").read_text())["jobs"]
    identifiers = ",".join(job["job_id"] for job in jobs)
    accounting_ids = ",".join(
        dict.fromkeys(job["job_id"].split("_", 1)[0] for job in jobs)
    )
    queue = subprocess.run(
        ["squeue", "--array", "-h", "-j", identifiers, "-o", "%i|%T|%M|%R"],
        capture_output=True,
        text=True,
        check=True,
    )
    accounting = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            accounting_ids,
            "--format=JobID,State,Elapsed,ExitCode",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    live = scheduler_rows(queue.stdout)
    history = scheduler_rows(accounting.stdout)
    rows = []
    for job in jobs:
        path = STAGE / "runs" / job["task_id"]
        status_file = path / "status.json"
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        resources_file = path / "resource_usage.json"
        resources = (
            json.loads(resources_file.read_text()) if resources_file.exists() else {}
        )
        state = live.get(job["job_id"], history.get(job["job_id"], ["UNKNOWN"]))[0]
        progress = {}
        for name in ["smoke.log", "train.log"]:
            logfile = path / name
            if logfile.exists():
                with logfile.open("rb") as handle:
                    handle.seek(max(0, logfile.stat().st_size - 131072))
                    text = handle.read().decode(errors="replace").replace("\r", "\n")
                steps = re.findall(r"\b(\d+)/(\d+)\s*\[([^\]\n]+)\]", text)
                errors = [
                    line[:400]
                    for line in text.splitlines()
                    if re.search(
                        r"Traceback|CUDA out of memory|RuntimeError:|ValueError:|"
                        r"(?:loss|grad_norm)['\"\s:]+(?:nan|inf)\b",
                        line,
                        re.I,
                    )
                ]
                progress[name] = {
                    "latest": steps[-1] if steps else None,
                    "errors": errors[-4:],
                }
        rows.append(
            {
                **job,
                "scheduler_state": state,
                "live_queue": live.get(job["job_id"]),
                "accounting": history.get(job["job_id"]),
                "runtime": status,
                "resources": resources,
                "progress": progress,
            }
        )
    report = {
        "checked_at": now(),
        "jobs": rows,
        "queue": queue.stdout,
        "accounting": accounting.stdout,
        "counts": dict(Counter(r["scheduler_state"] for r in rows)),
    }
    write(STAGE / "monitor/progress.json", report)
    lines = [
        "# Four-GPU six-token CODI jobs",
        "",
        f"Checked: {report['checked_at']}",
        "",
        "Each job: 4 GPUs, 32 CPUs, 200G. Six-token, seed 11. No additional seeds.",
        "",
        "| Task | Job | Model | Dataset | Method | Epoch | Scheduler | Runtime |",
        "| --- | --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for row in rows:
        task = row["task"]
        lines.append(
            "| "
            + " | ".join(
                map(
                    str,
                    [
                        row["task_id"],
                        row["job_id"],
                        task["model"],
                        task["data_name"],
                        task["method"],
                        task["epochs"],
                        row["scheduler_state"],
                        row["runtime"].get("status", "not_started"),
                    ],
                )
            )
            + " |"
        )
    (STAGE / "monitor/STATUS.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps({"checked_at": report["checked_at"], "counts": report["counts"]}),
        flush=True,
    )
    terminal = {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "BOOT_FAIL",
    }
    return not live and all(
        row["scheduler_state"].split()[0] in terminal for row in rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=1800)
    args = parser.parse_args()
    assert args.interval_seconds >= 30
    if not args.once:
        write(
            STAGE / "monitor/handle.json",
            {
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "started_at": now(),
                "interval_seconds": args.interval_seconds,
                "mode": "read_only_monitor",
            },
        )
    while True:
        if snapshot() or args.once:
            break
        subprocess.run(["sleep", str(args.interval_seconds)], check=True)


if __name__ == "__main__":
    main()
