"""Verify resource-only changes and the deferred container release gate."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

import defer_codi_four_gpu as deferred


def train_command(output):
    lines = output.splitlines()
    return shlex.split(lines[lines.index("[dry-run] train command:") + 1])


def flags(command):
    options = {}
    i = command.index("--output_dir")
    while i < len(command):
        name = command[i]
        if i + 1 < len(command) and not command[i + 1].startswith("--"):
            options[name] = command[i + 1]
            i += 2
        else:
            options[name] = True
            i += 1
    return options


@pytest.mark.parametrize("experiment", ["A01", "A02", "A03", "A04"])
def test_four_gpu_changes_resources_and_outputs_only(tmp_path, experiment):
    scripts = tmp_path / "CODI/train_on_gsm8k_dataset"
    scripts.mkdir(parents=True)
    for filename in [
        "train_llama1b_nodecoder.sh",
        "train_codi_length_gaps_four_gpu.py",
    ]:
        shutil.copyfile(Path(__file__).with_name(filename), scripts / filename)
    env = {
        key: val
        for key, val in os.environ.items()
        if not key.startswith(("CODI_", "SLURM_", "HF_"))
    }
    env["CODI_LLAMA1B_PATH"] = "/assets/Llama-3.2-1B-Instruct"
    two = subprocess.run(
        [
            "bash",
            str(scripts / "train_llama1b_nodecoder.sh"),
            "--experiment",
            experiment,
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    four = subprocess.run(
        [
            os.sys.executable,
            str(scripts / "train_codi_length_gaps_four_gpu.py"),
            "--experiment",
            experiment,
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    before_command, after_command = train_command(two.stdout), train_command(
        four.stdout
    )
    assert after_command[after_command.index("--nproc_per_node") + 1] == "4"
    before, after = flags(before_command), flags(after_command)
    assert before.pop("--gradient_accumulation_steps") == "2"
    assert after.pop("--gradient_accumulation_steps") == "1"
    assert after["--per_device_train_batch_size"] == "32"
    for name in ["--output_dir", "--logging_dir"]:
        assert "_2gpu_" in before.pop(name)
        assert "_4gpu_" in after.pop(name)
    assert before == after
    assert not (tmp_path / "CODI_rebuttal_runs").exists()


def test_deferred_gate_waits_until_both_parent_jobs_are_terminal(monkeypatch):
    states = {"A05": {"status": "completed"}, "A07": {"status": "running"}}
    monkeypatch.setattr(deferred, "read_state", lambda job: states.get(job, {}))
    assert not deferred.parents_finished(["A05", "A07"])
    states["A07"]["status"] = "completed"
    assert deferred.parents_finished(["A05", "A07"])
    assert not deferred.parents_finished(["A05", "missing"])


@pytest.mark.parametrize(
    "memory,apps,expected",
    [
        ("0\n0\n0\n0\n", "", True),
        ("0\n700\n0\n0\n", "", False),
        ("0\n0\n0\n0\n", "1234\n", False),
        ("0\n0\n", "", False),
    ],
)
def test_release_gate_requires_four_idle_gpus_and_no_compute_processes(
    monkeypatch, memory, apps, expected
):
    monkeypatch.setattr(
        deferred.subprocess,
        "check_output",
        lambda command, **kwargs: (
            memory if "--query-gpu=memory.used" in command else apps
        ),
    )
    assert deferred.devices_idle() is expected
