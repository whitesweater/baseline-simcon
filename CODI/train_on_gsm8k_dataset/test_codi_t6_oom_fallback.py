"""Only a real training CUDA OOM may reduce the requested microbatch."""

import json
import subprocess

import pytest

import train_codi_t6_hpc3 as driver


@pytest.mark.parametrize(
    "phase,message,should_retry",
    [
        ("training", "torch.OutOfMemoryError: CUDA out of memory", True),
        ("smoke_running", "CUDA out of memory", True),
        ("training", "RuntimeError: unused parameters", False),
        ("evaluating", "CUDA out of memory", False),
    ],
)
def test_fallback_preserves_artifacts_and_only_retries_cuda_training_oom(
    tmp_path, monkeypatch, phase, message, should_retry
):
    task = {
        "id": "M02",
        "gpus": 4,
        "global_batch": 128,
        "per_gpu_batch": 32,
        "accumulation": 1,
        "oom_fallback_per_gpu_batch": 16,
        "epochs": 8,
        "seed": 11,
        "tokens": 6,
        "lambda": 0.1,
        "radius": 2,
    }
    plan = tmp_path / "plan.json"
    driver.write(plan, {"tasks": [task]})
    monkeypatch.setattr(driver, "STAGE", tmp_path)
    monkeypatch.setattr(driver, "PLAN", plan)
    calls = []

    def attempt(config, dry_run=False):
        calls.append(config)
        if len(calls) == 1:
            run = tmp_path / "runs/M02"
            driver.write(run / "status.json", {"failed_phase": phase})
            (run / "train.log").write_text(message)
            raise subprocess.CalledProcessError(1, ["torchrun"])

    monkeypatch.setattr(driver, "run", attempt)
    if should_retry:
        driver.run_with_oom_fallback(task)
        assert len(calls) == 2
        assert calls[-1]["per_gpu_batch"] == 16
        assert calls[-1]["accumulation"] == 2
        for key in [
            "gpus",
            "global_batch",
            "epochs",
            "seed",
            "tokens",
            "lambda",
            "radius",
        ]:
            assert calls[-1][key] == task[key]
        archived = list((tmp_path / "profile_trials").glob("*/train.log"))
        assert len(archived) == 1 and archived[0].read_text() == message
        assert json.loads(plan.read_text())["tasks"][0]["per_gpu_batch"] == 16
    else:
        with pytest.raises(subprocess.CalledProcessError):
            driver.run_with_oom_fallback(task)
        assert len(calls) == 1
        assert not (tmp_path / "profile_trials").exists()


def test_small_memory_headroom_does_not_trigger_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "STAGE", tmp_path)
    calls = []
    monkeypatch.setattr(driver, "run", lambda task, dry_run=False: calls.append(task))
    driver.run_with_oom_fallback(
        {"per_gpu_batch": 32, "oom_fallback_per_gpu_batch": 16}
    )
    assert len(calls) == 1
    assert calls[0]["per_gpu_batch"] == 32
