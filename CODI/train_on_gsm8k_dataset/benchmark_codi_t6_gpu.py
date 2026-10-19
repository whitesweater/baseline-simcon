"""Measure four-GPU CODI throughput and memory before choosing a batch shape."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
import re
import statistics
import subprocess
import time

import train_codi_t6_hpc3 as driver


STAGE = (
    driver.ROOT
    / "CODI_rebuttal_runs/rebuttal_20260325/codi_t6_h100_speed_probe_20261019_v1"
)


def replace(command, option, value):
    command[command.index("--" + option) + 1] = str(value)


def command_for(task, name, batch, accumulation, checkpointing, steps):
    task = {**task, "per_gpu_batch": batch, "accumulation": accumulation}
    assert batch * accumulation * 4 == 128
    command = driver.train_command(task, smoke=True)
    for key, value in {
        "output_dir": STAGE / "trials" / name / "outputs",
        "logging_dir": STAGE / "trials" / name / "tensorboard",
        "expt_name": name,
        "per_device_train_batch_size": batch,
        "gradient_accumulation_steps": accumulation,
        "gradient_checkpointing": checkpointing,
        "max_steps": steps,
    }.items():
        replace(command, key, value)
    return command


def gpu_sample(devices):
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=" + devices,
            "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    return [
        [float(field.strip()) for field in line.split(",")]
        for line in output.splitlines()
        if line.strip()
    ]


def run_case(task, name, batch, accumulation, checkpointing, steps, devices):
    directory = STAGE / "trials" / name
    directory.mkdir(parents=True, exist_ok=False)
    command = command_for(task, name, batch, accumulation, checkpointing, steps)
    result = {
        "name": name,
        "started_at": driver.now(),
        "per_gpu_batch": batch,
        "accumulation": accumulation,
        "global_batch": 128,
        "gpus": 4,
        "gradient_checkpointing": checkpointing,
        "steps": steps,
        "command": command,
    }
    driver.write(directory / "config.json", result)
    samples = []
    logfile = directory / "train.log"
    with logfile.open("w") as output:
        child = subprocess.Popen(
            command,
            cwd=driver.CODE,
            env=driver.environment(),
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        while child.poll() is None:
            try:
                sample = {
                    "time": datetime.now(timezone.utc).isoformat(),
                    "gpus": gpu_sample(devices),
                }
                with logfile.open("rb") as handle:
                    handle.seek(max(0, logfile.stat().st_size - 4096))
                    tail = handle.read().decode(errors="replace")
                progress = re.findall(r"\b(\d+)/" + str(steps) + r"\s*\[", tail)
                sample["training"] = bool(progress and 0 < int(progress[-1]) < steps)
                samples.append(sample)
            except (subprocess.SubprocessError, ValueError):
                pass
            time.sleep(1)
    result.update(ended_at=driver.now(), returncode=child.returncode)
    driver.write(directory / "gpu_samples.json", samples)
    result["peak_used_mib"] = max(
        (gpu[1] for sample in samples for gpu in sample["gpus"]), default=None
    )
    result["gpu_total_mib"] = min(
        (gpu[2] for sample in samples for gpu in sample["gpus"]), default=None
    )
    active = [
        gpu[3] for sample in samples if sample["training"] for gpu in sample["gpus"]
    ]
    result["mean_training_gpu_utilization"] = (
        statistics.mean(active) if active else None
    )
    if child.returncode == 0:
        states = list((directory / "outputs").rglob("trainer_state.json"))
        assert states
        state = json.loads(states[-1].read_text())
        assert state["global_step"] == steps
        assert all(
            math.isfinite(value)
            for row in state["log_history"]
            for value in row.values()
            if isinstance(value, (int, float))
        )
        final = next(
            row for row in reversed(state["log_history"]) if "train_runtime" in row
        )
        result.update(
            status="passed",
            training_runtime_seconds=final["train_runtime"],
            seconds_per_optimizer_step=final["train_runtime"] / steps,
            estimated_23992_step_training_hours=final["train_runtime"]
            / steps
            * 23992
            / 3600,
        )
    else:
        result.update(
            status="failed", error_tail=logfile.read_text(errors="replace")[-4000:]
        )
    driver.write(directory / "result.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    task = next(
        task
        for task in json.loads(driver.PLAN.read_text())["tasks"]
        if task["id"] == "M02"
    )
    cases = [
        ("gc_b8_a4", 8, 4, True),
        ("no_gc_b8_a4", 8, 4, False),
        ("no_gc_b16_a2", 16, 2, False),
        ("no_gc_b32_a1", 32, 1, False),
    ]
    if args.dry_run:
        print(
            json.dumps(
                [command_for(task, *case, args.steps) for case in cases], indent=2
            )
        )
        return
    assert os.environ.get("SLURM_JOB_ID"), "Use a dedicated four-GPU Slurm allocation"
    driver.verify_source()
    devices = os.environ["CUDA_VISIBLE_DEVICES"]
    assert len(devices.split(",")) == 4
    import torch

    assert torch.cuda.device_count() == 4
    uuids = [
        str(getattr(torch.cuda.get_device_properties(index), "uuid", ""))
        for index in range(4)
    ]
    if all(value.startswith("GPU-") for value in uuids):
        devices = ",".join(uuids)
    STAGE.mkdir(parents=True, exist_ok=True)
    with (STAGE / "started.json").open("x") as handle:
        json.dump(
            {"job_id": os.environ["SLURM_JOB_ID"], "started_at": driver.now()}, handle
        )
    results = []
    for name, batch, accumulation, checkpointing in cases:
        result = run_case(
            task, name, batch, accumulation, checkpointing, args.steps, devices
        )
        results.append(result)
        driver.write(
            STAGE / "results.json", {"updated_at": driver.now(), "cases": results}
        )
        if result["status"] == "failed" and not checkpointing:
            break
    eligible = [
        row
        for row in results
        if row["status"] == "passed" and not row["gradient_checkpointing"]
    ]
    best = (
        min(eligible, key=lambda row: row["seconds_per_optimizer_step"])
        if eligible
        else None
    )
    driver.write(
        STAGE / "recommendation.json",
        {
            "checked_at": driver.now(),
            "best": best,
            "selection_rule": "Fastest completed four-GPU no-GC training with finite loss. User accepts low memory headroom; do not reject a successful run by a memory-percentage threshold.",
        },
    )


if __name__ == "__main__":
    main()
