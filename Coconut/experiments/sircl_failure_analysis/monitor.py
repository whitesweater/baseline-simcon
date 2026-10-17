#!/usr/bin/env python3
"""Durable Slurm monitor and smoke-to-formal promotion controller."""

import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time


REPO_ROOT = Path("/hpc2hdd/home/yhao481/jhupload/proj/baseline")
RUN_ROOT = (
    REPO_ROOT
    / "CODI_rebuttal_runs/rebuttal_20260325"
    / "coconut_sircl_failure_analysis_20260724"
)
SCRIPT_DIR = REPO_ROOT / "Coconut/experiments/sircl_failure_analysis"
STATUS_DIR = RUN_ROOT / "status"
STATUS_PATH = STATUS_DIR / "STATUS.md"
FORMAL_JOBS_PATH = STATUS_DIR / "formal_jobs.tsv"
SMOKE_ID_PATH = STATUS_DIR / "smoke.job_id"
SMOKE_STATUS_PATH = STATUS_DIR / "smoke.status"
ANALYSIS_PATH = RUN_ROOT / "analysis/paired_original.json"
CALIBRATED_ANALYSIS_PATH = RUN_ROOT / "analysis/paired_calibrated.json"
TERMINAL_FAILURES = {
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "TIMEOUT",
}


def run(command, check=True):
    return subprocess.run(
        command,
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ).stdout


def read_jobs():
    jobs = []
    if SMOKE_ID_PATH.exists():
        jobs.append(
            {
                "domain": "-",
                "seed": "-",
                "stage": "smoke",
                "arm": "all",
                "job_id": SMOKE_ID_PATH.read_text().strip(),
                "dependency": "-",
            }
        )
    if FORMAL_JOBS_PATH.exists():
        with FORMAL_JOBS_PATH.open(encoding="utf-8") as in_f:
            jobs.extend(csv.DictReader(in_f, delimiter="\t"))
    return [job for job in jobs if job.get("job_id")]


def job_states(job_ids):
    if not job_ids:
        return {}
    output = run(
        [
            "sacct",
            "-n",
            "-P",
            "-j",
            ",".join(job_ids),
            "--format=JobIDRaw,State,Elapsed,ExitCode",
        ],
        check=False,
    )
    states = {}
    requested = set(job_ids)
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) < 4 or fields[0] not in requested:
            continue
        states[fields[0]] = {
            "state": fields[1].split()[0].rstrip("+"),
            "elapsed": fields[2],
            "exit_code": fields[3],
        }
    active_output = run(
        [
            "squeue",
            "-h",
            "-j",
            ",".join(job_ids),
            "-o",
            "%i|%T|%M|%R",
        ],
        check=False,
    )
    for line in active_output.splitlines():
        fields = line.split("|", 3)
        if len(fields) == 4:
            states[fields[0]] = {
                "state": fields[1].upper(),
                "elapsed": fields[2],
                "exit_code": "-",
                "reason": fields[3],
            }
    return states


def promote_if_ready():
    if FORMAL_JOBS_PATH.exists():
        return
    if not SMOKE_STATUS_PATH.exists():
        return
    if not SMOKE_STATUS_PATH.read_text().startswith("PASS "):
        return
    output = run(["bash", str(SCRIPT_DIR / "submit_formal.sh")])
    (STATUS_DIR / "formal_submit.log").write_text(output, encoding="utf-8")


def write_status(jobs, states):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# COCONUT+SIRCL failure-analysis status",
        "",
        f"Updated: `{now}`",
        "",
        "| Domain | Seed | Stage | Arm | Job | State | Elapsed | Dependency / reason |",
        "|---|---:|---|---|---:|---|---:|---|",
    ]
    for job in jobs:
        state = states.get(job["job_id"], {})
        reason = state.get("reason", job.get("dependency", "-"))
        lines.append(
            f"| {job.get('domain', '-')} | {job.get('seed', '-')} | "
            f"{job.get('stage', '-')} | {job.get('arm', '-')} | "
            f"{job['job_id']} | {state.get('state', 'UNKNOWN')} | "
            f"{state.get('elapsed', '-')} | {reason} |"
        )
    smoke_status = (
        SMOKE_STATUS_PATH.read_text().strip()
        if SMOKE_STATUS_PATH.exists()
        else "not submitted"
    )
    lines.extend(
        [
            "",
            f"Smoke gate: `{smoke_status}`",
            "",
            "Analysis ready: "
            f"`original={ANALYSIS_PATH.exists()}, "
            f"calibrated={CALIBRATED_ANALYSIS_PATH.exists()}`",
            "",
        ]
    )
    temp_path = STATUS_PATH.with_suffix(".tmp")
    temp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temp_path, STATUS_PATH)


def maybe_analyze(jobs, states):
    eval_jobs = [job for job in jobs if job.get("stage") == "eval"]
    if not eval_jobs or (
        ANALYSIS_PATH.exists() and CALIBRATED_ANALYSIS_PATH.exists()
    ):
        return
    if all(
        states.get(job["job_id"], {}).get("state") == "COMPLETED"
        for job in eval_jobs
    ):
        run(["bash", str(SCRIPT_DIR / "run_analysis.sh")])


def main():
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        promote_if_ready()
        jobs = read_jobs()
        states = job_states([job["job_id"] for job in jobs])
        write_status(jobs, states)
        maybe_analyze(jobs, states)

        formal_jobs = [job for job in jobs if job.get("stage") != "smoke"]
        if formal_jobs:
            formal_states = [
                states.get(job["job_id"], {}).get("state")
                for job in formal_jobs
            ]
            if all(state == "COMPLETED" for state in formal_states):
                write_status(jobs, states)
                return
            if any(state in TERMINAL_FAILURES for state in formal_states):
                (STATUS_DIR / "NEEDS_ATTENTION").write_text(
                    datetime.now().astimezone().isoformat() + "\n",
                    encoding="utf-8",
                )
        else:
            smoke_jobs = [job for job in jobs if job.get("stage") == "smoke"]
            if smoke_jobs:
                smoke_state = states.get(
                    smoke_jobs[0]["job_id"],
                    {},
                ).get("state")
                if smoke_state in TERMINAL_FAILURES:
                    (STATUS_DIR / "NEEDS_ATTENTION").write_text(
                        f"smoke={smoke_state}\n",
                        encoding="utf-8",
                    )
                    return
        time.sleep(60)


if __name__ == "__main__":
    main()
