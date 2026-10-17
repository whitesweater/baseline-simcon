import csv
import json
from types import SimpleNamespace

import pytest

from promote_latent_lengths import smoke_results
import promote_latent_lengths


def prepare_smoke(stage, tokens):
    suffix = (
        f"{stage.name}_gsm8k_llama1b_simcon_sircl_latent{tokens}"
        "/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_11"
    )
    checkpoint = stage / "outputs" / suffix / "checkpoint-2"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 2}))
    (checkpoint / "pytorch_model.bin").write_bytes(b"fixture")
    evaluation = stage / "results/checkpoint_sweeps" / suffix
    summary = evaluation / "summary"
    summary.mkdir(parents=True)
    with (summary / "all_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["dataset", "accuracy", "total_samples"]
        )
        writer.writeheader()
        writer.writerow({"dataset": "gsm8k", "accuracy": 0.1, "total_samples": 1319})
    run = evaluation / "models/fixture/gsm8k/run_0"
    run.mkdir(parents=True)
    for name in ("metrics.json", "predictions.json", "raw_outputs.json"):
        (run / name).write_text("{}")
    return checkpoint, run


def test_gate_requires_training_and_complete_evaluation_for_both_lengths(tmp_path):
    stage = tmp_path / "smoke"
    prepare_smoke(stage, 16)
    with pytest.raises(FileNotFoundError):
        smoke_results(stage)
    _, run = prepare_smoke(stage, 32)
    assert [r["tokens"] for r in smoke_results(stage)] == [16, 32]
    (run / "predictions.json").write_text("")
    with pytest.raises(ValueError, match="Empty smoke artifact"):
        smoke_results(stage)


def test_gate_rejects_a_checkpoint_without_two_optimizer_steps(tmp_path):
    stage = tmp_path / "smoke"
    checkpoint, _ = prepare_smoke(stage, 16)
    prepare_smoke(stage, 32)
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 0}))
    with pytest.raises(ValueError, match="two optimizer steps"):
        smoke_results(stage)


def test_promotion_marker_prevents_duplicate_formal_submissions(tmp_path, monkeypatch):
    smoke = tmp_path / "smoke"
    prepare_smoke(smoke, 16)
    prepare_smoke(smoke, 32)
    stage = tmp_path / "formal"
    (stage / "monitor").mkdir(parents=True)
    submissions = []

    def run(command):
        if command[0] == "sbatch":
            submissions.append(command)
        return SimpleNamespace(stdout="1234\n", stderr="")

    monkeypatch.setattr(promote_latent_lengths, "run", run)
    protocol = {
        "project_root": str(tmp_path),
        "source_sha256": {},
        "formal_partition": "acd_u",
        "worker": str(tmp_path / "worker.sh"),
    }
    handles = {"smoke_stage": str(smoke), "formal_job_id": None}
    promote_latent_lengths.promote(stage, handles, protocol)
    assert handles["formal_job_id"] == "1234"
    with pytest.raises(FileExistsError):
        promote_latent_lengths.promote(stage, handles, protocol)
    assert len(submissions) == 1


def test_user_approval_hold_blocks_submission_before_other_checks(
    tmp_path, monkeypatch
):
    (tmp_path / "monitor").mkdir()
    (tmp_path / "monitor/APPROVAL_REQUIRED.txt").write_text(
        "Await explicit user approval"
    )
    monkeypatch.setattr(
        promote_latent_lengths,
        "run",
        lambda _: pytest.fail("Slurm must not be called while approval is pending"),
    )
    with pytest.raises(PermissionError, match="User approval"):
        promote_latent_lengths.promote(tmp_path, {}, {})
