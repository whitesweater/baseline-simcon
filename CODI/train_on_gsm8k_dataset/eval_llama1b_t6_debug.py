"""Single-GPU debug evaluation batches for the retained LLaMA-1B runs."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path.cwd()
STAGE = (
    ROOT
    / "CODI_rebuttal_runs/rebuttal_20260325/llama1b_gsm8k_t6_12ep_two_seeds_20261020_v1"
)
DEBUG = STAGE / "debug_eval"
os.environ["CODI_PROJECT_ROOT"] = str(ROOT)
os.environ["LLAMA1B_T6_STAGE_TAG"] = STAGE.name
sys.path.insert(0, str(STAGE / "launcher"))
sys.path.insert(0, str(DEBUG))
import train_llama1b_t6_multiseed as launch  # noqa: E402
from audit_predictions import audit_csv  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["final", "early", "late"], required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    launch.bind()
    runtime = launch.runtime
    runtime.verify_source()
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    assert 0 <= index < 4
    task = json.loads((STAGE / "plan.json").read_text())["tasks"][index]
    run = STAGE / "runs" / task["id"]
    checkpoints = sorted(
        (run / "outputs").rglob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    assert len(checkpoints) == 12
    state = json.loads((checkpoints[-1] / "trainer_state.json").read_text())
    assert state["global_step"] == state["max_steps"] == 35988 and state["epoch"] == 12
    selected = {
        "final": checkpoints[-1:],
        "early": checkpoints[:6],
        "late": checkpoints[6:-1],
    }[args.phase]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "task": task["id"],
                    "phase": args.phase,
                    "checkpoints": [p.name for p in selected],
                    "example": launch.eval_command(
                        task, selected[0], "RESULT_DIRECTORY"
                    ),
                }
            )
        )
        return
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
    directory = DEBUG / task["id"]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (args.phase + "_started.json")).open("x") as handle:
        json.dump(
            {"job_id": os.environ["SLURM_JOB_ID"], "started_at": runtime.now()}, handle
        )
    status_path = directory / (args.phase + "_status.json")
    status = {
        "task": task["id"],
        "phase": args.phase,
        "status": "evaluating",
        "started_at": runtime.now(),
        "job_id": os.environ["SLURM_JOB_ID"],
    }
    runtime.write(status_path, status)
    start = time.monotonic()
    try:
        audits = []
        for checkpoint in selected:
            destination = run / "evaluation_debug" / checkpoint.name
            runtime.execute(
                launch.eval_command(task, checkpoint, destination),
                directory / (args.phase + ".log"),
                runtime.environment(),
            )
            rows = audit_csv(
                destination / "summary/all_results.csv",
                STAGE / "code/CODI/test_multi_dataset.py",
            )
            assert {r["dataset"] for r in rows} == set(task["datasets"])
            assert all(r["verified"] for r in rows)
            for row in rows:
                row["checkpoint"] = checkpoint.name
            audits.extend(rows)
            runtime.write(directory / (args.phase + "_raw_audit.json"), audits)
        if args.phase == "final":
            with (
                run
                / "evaluation_debug"
                / checkpoints[-1].name
                / "summary/all_results.csv"
            ).open() as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                row["checkpoint"] = checkpoints[-1].name
            runtime.write(
                directory / "final_summary.json",
                {
                    "task": task,
                    "completed_at": runtime.now(),
                    "final_checkpoint": checkpoints[-1].name,
                    "final_checkpoint_results": rows,
                    "selection_policy": "fixed_epoch_12",
                    "initialization_controlled": False,
                },
            )
        if args.phase == "late":
            rows = []
            for checkpoint in checkpoints:
                with (
                    run
                    / "evaluation_debug"
                    / checkpoint.name
                    / "summary/all_results.csv"
                ).open() as handle:
                    values = list(csv.DictReader(handle))
                assert {r["dataset"] for r in values} == set(task["datasets"])
                for row in values:
                    row["checkpoint"] = checkpoint.name
                rows.extend(values)
            best = max(
                (r for r in rows if r["dataset"] == "gsm8k"),
                key=lambda r: float(r["accuracy"]),
            )
            runtime.write(
                directory / "summary.json",
                {
                    "task": task,
                    "completed_at": runtime.now(),
                    "best_checkpoint": best["checkpoint"],
                    "final_checkpoint": checkpoints[-1].name,
                    "best_checkpoint_results": [
                        r for r in rows if r["checkpoint"] == best["checkpoint"]
                    ],
                    "final_checkpoint_results": [
                        r for r in rows if r["checkpoint"] == checkpoints[-1].name
                    ],
                    "selection_dataset": "gsm8k",
                    "initialization_controlled": False,
                },
            )
        status.update(
            status="completed",
            completed_at=runtime.now(),
            elapsed_seconds=time.monotonic() - start,
            verified_rows=len(audits),
        )
        runtime.write(status_path, status)
    except BaseException as error:
        status.update(status="failed", failed_at=runtime.now(), error=repr(error))
        runtime.write(status_path, status)
        raise


if __name__ == "__main__":
    main()
