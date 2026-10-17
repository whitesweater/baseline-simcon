"""Check launch plans without activating a runtime or allocating GPUs."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest


@pytest.fixture
def launcher(tmp_path):
    script_dir = tmp_path / "CODI" / "train_on_gsm8k_dataset"
    script_dir.mkdir(parents=True)
    for name in ("train_llama1b.sh", "env.sh"):
        shutil.copyfile(Path(__file__).parent / name, script_dir / name)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("CODI_", "HF_", "TRANSFORMERS_", "MODELSCOPE_"))
    }
    env["CODI_RUN_ROOT"] = str(tmp_path / "runs")
    env["CODI_VENV_PATH"] = str(tmp_path / "missing-activation-script")
    env["CODI_MM_LLAMA1B_PATH"] = str(tmp_path / "canonical" / "Llama-3.2-1B-Instruct")

    def run(*args):
        return subprocess.run(
            ["bash", str(script_dir / "train_llama1b.sh"), "--dry-run", *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    return run, tmp_path / "runs"


def command(output, stage):
    prefix = f"[dry-run][{stage}] "
    return shlex.split(
        next(
            line[len(prefix) :]
            for line in output.splitlines()
            if line.startswith(prefix)
        )
    )


def option(args, name):
    return args[args.index(name) + 1]


@pytest.mark.parametrize("tokens", [6, 16, 32])
@pytest.mark.parametrize("sircl", [False, True])
def test_length_plan_preserves_recipe_and_has_no_runtime_side_effects(
    launcher, tokens, sircl
):
    run, run_root = launcher
    result = run("--num-latent", str(tokens), *(["--sircl"] if sircl else []))
    assert result.returncode == 0, result.stderr
    train = command(result.stdout, "train")
    evaluate = command(result.stdout, "eval")
    assert option(train, "--num_latent") == str(tokens)
    assert option(train, "--model_name_or_path") == option(
        evaluate, "--model_name_or_path"
    )
    assert "/canonical/" in option(train, "--model_name_or_path")
    assert option(evaluate, "--num_latent") == str(tokens)
    assert option(evaluate, "--inf_latent_iterations") == str(tokens)
    assert option(train, "--use_trajectory_consistency") == str(sircl)
    assert option(train, "--gradient_accumulation_steps") == (
        "4" if tokens == 6 else "1"
    )
    assert option(train, "--num_train_epochs") == (
        "12" if tokens == 6 or sircl else "10"
    )
    if tokens != 6:
        assert f"_latent{tokens}" in option(train, "--expt_name")
    if sircl:
        assert option(train, "--trajectory_radius_threshold") == str(
            {6: 2, 16: 6, 32: 10}[tokens]
        )
        assert option(train, "--trajectory_loss_factor") == (
            "0.1" if tokens == 6 else "0.05"
        )
    assert not run_root.exists()


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "../16"])
def test_invalid_length_fails_before_creating_outputs(launcher, value):
    run, run_root = launcher
    result = run("--num-latent", value)
    assert result.returncode == 2
    assert "positive integer" in result.stdout
    assert not run_root.exists()


def test_sbatch_worker_finds_project_when_slurm_spools_its_script(tmp_path):
    project = tmp_path / "project"
    scripts = project / "CODI/train_on_gsm8k_dataset"
    scripts.mkdir(parents=True)
    worker = "slurm_train_llama1b_latent_lengths.sh"
    for name in ("train_llama1b.sh", "env.sh", worker):
        shutil.copyfile(Path(__file__).parent / name, scripts / name)
    spool = tmp_path / "spool/job123"
    spool.mkdir(parents=True)
    shutil.copyfile(scripts / worker, spool / "slurm_script")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(
            ("CODI_", "HF_", "TRANSFORMERS_", "MODELSCOPE_", "SLURM_")
        )
    }
    env.update(
        SLURM_JOB_ID="123",
        SLURM_ARRAY_TASK_ID="4",
        SLURM_SUBMIT_DIR=str(project),
        CODI_RUN_ROOT=str(project / "runs"),
    )
    result = subprocess.run(
        ["bash", str(spool / "slurm_script"), "--dry-run"],
        cwd=spool,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    train = command(result.stdout, "train")
    assert option(train, "--seed") == "11"
    assert option(train, "--num_latent") == "16"
    assert option(train, "--use_trajectory_consistency") == "True"
    assert not (project / "runs").exists()
