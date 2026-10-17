"""Check approved A-group plans and the Slurm spool boundary without GPUs."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

from container_codi_length_gaps import PLACEMENT, port


def clean_env():
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("CODI_", "SLURM_", "HF_", "TRANSFORMERS_"))
    }


@pytest.fixture
def project(tmp_path):
    scripts = tmp_path / "CODI/train_on_gsm8k_dataset"
    scripts.mkdir(parents=True)
    for name in (
        "train_llama1b_nodecoder.sh",
        "slurm_train_llama1b_codi_length_gaps.sh",
    ):
        shutil.copyfile(Path(__file__).parent / name, scripts / name)
    return tmp_path, scripts


def commands(output):
    lines = output.splitlines()
    train = shlex.split(lines[lines.index("[dry-run] train command:") + 1])
    evaluate = shlex.split(
        lines[lines.index("[dry-run] final-only eval command template:") + 1]
    )
    return train, evaluate


def value(command, name):
    return command[command.index(name) + 1]


def test_container_placement_uses_all_sixteen_gpus_without_overlap():
    experiments = []
    for container, jobs in PLACEMENT.items():
        devices = [int(device) for pair in jobs.values() for device in pair.split(",")]
        assert sorted(devices) == list(range(8 if container == "a800_8" else 4))
        assert len(set(devices)) == len(devices)
        experiments.extend(jobs)
    assert sorted(experiments) == [f"A{index:02}" for index in range(1, 9)]
    assert len({port(experiment) for experiment in experiments}) == 8
    assert set(PLACEMENT["a800_4_4"]) == {"A05", "A07"}
    assert set(PLACEMENT["a800_4_1"]) == {"A06", "A08"}


@pytest.mark.parametrize("index", range(1, 9))
@pytest.mark.parametrize("smoke", [False, True])
def test_approved_matrix_uses_two_gpus_and_the_right_dataset(project, index, smoke):
    root, scripts = project
    experiment = f"A{index:02}"
    result = subprocess.run(
        [
            "bash",
            str(scripts / "train_llama1b_nodecoder.sh"),
            "--experiment",
            experiment,
            "--dry-run",
            *(["--smoke"] if smoke else []),
        ],
        env=clean_env(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    train, evaluate = commands(result.stdout)
    tokens = 16 if index % 2 else 32
    sircl = index in {3, 4, 7, 8}
    assert value(train, "--nproc_per_node") == "2"
    assert value(train, "--per_device_train_batch_size") == "32"
    assert value(train, "--gradient_accumulation_steps") == "2"
    assert value(train, "--num_train_epochs") == "12"
    assert value(train, "--seed") == "11"
    assert value(train, "--use_decoder") == "False"
    assert value(evaluate, "--use_decoder") == "False"
    assert value(train, "--num_latent") == str(tokens)
    assert value(evaluate, "--num_latent") == str(tokens)
    assert value(evaluate, "--inf_latent_iterations") == str(tokens)
    assert value(train, "--data_name") == ("icot" if index < 5 else "commonsense")
    assert value(evaluate, "--datasets") == (
        "gsm8k svamp gsm-hard asdiv" if index < 5 else "commonsense"
    )
    assert value(train, "--use_trajectory_consistency") == str(sircl)
    assert value(train, "--trajectory_loss_factor") == "0.05"
    assert value(train, "--trajectory_radius_threshold") == (
        "6" if tokens == 16 else "10"
    )
    assert value(train, "--expt_name").startswith(experiment + "_")
    if smoke:
        assert value(train, "--max_steps") == "2"
        assert "_smoke/outputs" in value(train, "--output_dir")
    else:
        assert "--max_steps" not in train
    assert not (root / "CODI_rebuttal_runs").exists()


@pytest.mark.parametrize("variant", ["codi", "codi_sircl", "codi_quadratic"])
def test_legacy_six_token_recipe_keeps_its_original_resources(project, variant):
    _, scripts = project
    result = subprocess.run(
        [
            "bash",
            str(scripts / "train_llama1b_nodecoder.sh"),
            "--variant",
            variant,
            "--seed",
            "22",
            "--dry-run",
        ],
        env=clean_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    train, evaluate = commands(result.stdout)
    assert value(train, "--nproc_per_node") == "4"
    assert value(train, "--gradient_accumulation_steps") == "1"
    assert (
        value(train, "--num_latent")
        == value(evaluate, "--inf_latent_iterations")
        == "6"
    )
    assert value(train, "--num_train_epochs") == ("10" if variant == "codi" else "12")


@pytest.mark.parametrize("experiment", ["A00", "A09", "B01", "../A01"])
def test_only_approved_experiment_ids_are_accepted(project, experiment):
    _, scripts = project
    result = subprocess.run(
        [
            "bash",
            str(scripts / "train_llama1b_nodecoder.sh"),
            "--experiment",
            experiment,
            "--dry-run",
        ],
        env=clean_env(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2


def test_spooled_worker_uses_submit_root_and_prioritizes_commonsense(project, tmp_path):
    root, scripts = project
    spool = tmp_path / "slurm_spool"
    spool.mkdir()
    shutil.copyfile(
        scripts / "slurm_train_llama1b_codi_length_gaps.sh", spool / "slurm_script"
    )
    env = clean_env()
    env.update(SLURM_JOB_ID="123", SLURM_ARRAY_TASK_ID="0", SLURM_SUBMIT_DIR=str(root))
    result = subprocess.run(
        ["bash", str(spool / "slurm_script"), "--dry-run"],
        cwd=spool,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    train, _ = commands(result.stdout)
    assert value(train, "--expt_name").startswith("A05_")
    assert value(train, "--data_name") == "commonsense"
    assert not (root / "CODI_rebuttal_runs").exists()


def test_array_tasks_use_distinct_rendezvous_ports_even_with_reversed_child_ids(
    project,
):
    root, scripts = project
    ports = set()
    for task in range(8):
        env = clean_env()
        env.update(
            SLURM_ARRAY_JOB_ID="123",
            SLURM_JOB_ID=str(130 - task),
            SLURM_ARRAY_TASK_ID=str(task),
            SLURM_SUBMIT_DIR=str(root),
        )
        result = subprocess.run(
            [
                "bash",
                str(scripts / "slurm_train_llama1b_codi_length_gaps.sh"),
                "--dry-run",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        train, _ = commands(result.stdout)
        ports.add(value(train, "--master_port"))
    assert len(ports) == 8
