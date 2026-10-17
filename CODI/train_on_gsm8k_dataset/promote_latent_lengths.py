#!/usr/bin/env python3
"""Verify length smokes, submit the declared matrix, and record Slurm progress."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time


FAILED = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"}


def smoke_results(smoke_stage):
    results = []
    for tokens in (16, 32):
        suffix = (
            f"{smoke_stage.name}_gsm8k_llama1b_simcon_sircl_latent{tokens}"
            "/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_11"
        )
        checkpoint = smoke_stage / "outputs" / suffix / "checkpoint-2"
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        if state["global_step"] != 2:
            raise ValueError(
                f"Smoke did not complete two optimizer steps: {checkpoint}"
            )
        if (checkpoint / "pytorch_model.bin").stat().st_size == 0:
            raise ValueError(f"Empty smoke weights: {checkpoint}")
        evaluation = smoke_stage / "results/checkpoint_sweeps" / suffix
        with (evaluation / "summary/all_results.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 1 or rows[0]["dataset"] != "gsm8k":
            raise ValueError(f"Expected exactly one GSM8K result: {evaluation}")
        row = rows[0]
        accuracy = float(row["accuracy"])
        if int(row["total_samples"]) != 1319 or not math.isfinite(accuracy):
            raise ValueError(f"Incomplete or invalid smoke evaluation: {evaluation}")
        if not 0 <= accuracy <= 1:
            raise ValueError(f"Invalid smoke accuracy: {evaluation}")
        runs = list((evaluation / "models").glob("*/gsm8k/run_0"))
        if len(runs) != 1:
            raise ValueError(f"Ambiguous smoke evaluation artifacts: {evaluation}")
        for name in ("metrics.json", "predictions.json", "raw_outputs.json"):
            if (runs[0] / name).stat().st_size == 0:
                raise ValueError(f"Empty smoke artifact: {runs[0] / name}")
        results.append(
            {"tokens": tokens, "accuracy": accuracy, "checkpoint": str(checkpoint)}
        )
    return results


def run(args):
    return subprocess.run(args, capture_output=True, text=True, timeout=45, check=True)


def job_states(job_id):
    output = run(
        ["sacct", "-X", "-n", "-P", "-j", job_id, "--format=JobID,State,ExitCode"]
    ).stdout
    states = {}
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) >= 3 and fields[1].strip():
            states[fields[0]] = {
                "state": fields[1].split()[0].rstrip("+"),
                "exit_code": fields[2],
            }
    return states


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def promote(stage, handles, protocol):
    if (stage / "monitor/APPROVAL_REQUIRED.txt").exists():
        raise PermissionError(
            "User approval is required before submitting this experiment stage"
        )
    root = Path(protocol["project_root"])
    for name, expected in protocol["source_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed after smoke preparation: {name}")
    smoke = smoke_results(Path(handles["smoke_stage"]))
    save_json(stage / "monitor/smoke_artifact_audit.json", smoke)
    snapshot = run(
        ["sinfo", "-p", protocol["formal_partition"], "-N", "-o", "%N|%T|%G"]
    )
    queue = run(["squeue", "-p", protocol["formal_partition"], "-o", "%i|%T|%j|%R"])
    (stage / "monitor/formal_queue_snapshot.txt").write_text(
        snapshot.stdout + "\n" + queue.stdout
    )
    # An exclusive marker prevents a restarted watcher from double-submitting
    # if it crashes between sbatch succeeding and jobs.json being updated.
    marker = stage / "monitor/promotion.started"
    with marker.open("x") as handle:
        handle.write(datetime.now(timezone.utc).isoformat() + "\n")
    command = [
        "sbatch",
        "--parsable",
        "--partition=" + protocol["formal_partition"],
        "--array=0-11%2",
        "--export=ALL,CODI_PROJECT_ROOT=" + str(root),
        "--chdir=" + str(root),
        "--output=" + str(stage / "logs/slurm/%x_%A_%a.out"),
        "--error=" + str(stage / "logs/slurm/%x_%A_%a.err"),
        protocol["worker"],
        "formal",
    ]
    result = run(command)
    (stage / "monitor/formal_sbatch_output.txt").write_text(
        result.stdout + result.stderr
    )
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise ValueError("Unrecognized sbatch response; audit before retrying")
    handles["formal_job_id"] = job_id
    handles["formal_command"] = command
    save_json(stage / "monitor/jobs.json", handles)
    details = run(["scontrol", "show", "job", job_id])
    (stage / "monitor/formal_submission_details.txt").write_text(details.stdout)


def monitor(stage, poll_seconds, max_hours):
    protocol = json.loads((stage / "manifests/protocol.json").read_text())
    monitor_dir = stage / "monitor"
    deadline = time.monotonic() + max_hours * 3600
    previous = None
    errors = 0
    while time.monotonic() < deadline:
        try:
            handles = json.loads((monitor_dir / "jobs.json").read_text())
            formal = handles.get("formal_job_id")
            phase = "formal" if formal else "smoke"
            job_id = formal or handles["smoke_job_id"]
            expected = protocol["formal_tasks"] if formal else protocol["smoke_tasks"]
            states = job_states(job_id)
            selected = [
                states.get(f"{job_id}_{task}", {"state": "PENDING", "exit_code": ""})
                for task in expected
            ]
            failed = any(
                item["state"] in FAILED
                or (item["state"] == "COMPLETED" and item["exit_code"] != "0:0")
                for item in selected
            )
            complete = all(
                item["state"] == "COMPLETED" and item["exit_code"] == "0:0"
                for item in selected
            )
            now = datetime.now(timezone.utc).isoformat()
            lines = [
                "# Latent-length experiment status",
                "",
                f"Updated: {now}",
                f"Phase: {phase}",
                f"Smoke array: {handles['smoke_job_id']}",
                f"Formal array: {formal or 'not submitted'}",
                "",
                "| Task | State | Exit |",
                "| --- | --- | --- |",
            ]
            lines += [
                f"| {task} | {item['state']} | {item['exit_code']} |"
                for task, item in zip(expected, selected)
            ]
            lines += ["", f"Run root: `{stage}`", ""]
            (monitor_dir / "STATUS.md").write_text("\n".join(lines))
            signature = (phase, json.dumps(selected, sort_keys=True))
            if signature != previous:
                with (monitor_dir / "monitor.log").open("a") as handle:
                    handle.write(now + " " + repr(signature) + "\n")
                previous = signature
            errors = 0
            if failed:
                raise RuntimeError(f"{phase} job failed; automatic promotion stopped")
            if complete and not formal:
                promote(stage, handles, protocol)
                continue
            if complete and formal:
                (monitor_dir / "COMPLETE.txt").write_text(now + "\n")
                return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            errors += 1
            with (monitor_dir / "monitor.log").open("a") as handle:
                handle.write(
                    datetime.now(timezone.utc).isoformat() + " ERROR " + str(exc) + "\n"
                )
            if errors >= 3 or isinstance(exc, (OSError, ValueError, RuntimeError)):
                (monitor_dir / "STOPPED.txt").write_text(str(exc) + "\n")
                return
        time.sleep(poll_seconds)
    (monitor_dir / "STOPPED.txt").write_text(
        "Monitor runtime limit reached; inspect jobs before resuming\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--max-hours", type=float, default=336)
    args = parser.parse_args()
    if args.poll_seconds <= 0 or args.max_hours <= 0:
        parser.error("Polling interval and runtime limit must be positive")
    monitor(args.stage_root.resolve(), args.poll_seconds, args.max_hours)
