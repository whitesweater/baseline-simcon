"""Evaluate the four transferred final checkpoints in the HPC2 debug queue."""

import csv
import json
import os
from pathlib import Path
import sys

import train_codi_t6_hpc3 as runtime


ROOT = Path.cwd()
STAGE = (
    ROOT
    / "CODI_rebuttal_runs/rebuttal_20260325/llama1b_multiseed_final_eval_hpc2_debug_20261021_v1"
)
sys.path.insert(0, str(STAGE / "launcher"))
from audit_predictions import audit_csv  # noqa: E402


def main():
    runtime.ROOT = ROOT
    runtime.STAGE = STAGE
    runtime.CODE = STAGE / "code/CODI"
    runtime.PLAN = STAGE / "plan.json"
    runtime.verify_source()
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    task = json.loads(runtime.PLAN.read_text())["tasks"][index]
    checkpoint = Path(task["checkpoint_path"])
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert state["global_step"] == 35988 and state["epoch"] == 12
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
    run = STAGE / "runs" / task["id"]
    run.mkdir(parents=True, exist_ok=True)
    with (run / "started.json").open("x") as handle:
        json.dump(
            {"job": os.environ["SLURM_JOB_ID"], "started_at": runtime.now()}, handle
        )
    status = {
        "task": task,
        "job_id": os.environ["SLURM_JOB_ID"],
        "status": "evaluating",
        "started_at": runtime.now(),
    }
    runtime.write(run / "status.json", status)
    try:
        command = runtime.eval_command(task, checkpoint, run / "evaluation")
        for key, value in {
            "seed": task["seed"],
            "use_decoder": task["use_decoder"],
        }.items():
            command[command.index("--" + key) + 1] = str(value)
        runtime.write(run / "command.json", {"command": command})
        runtime.execute(command, run / "evaluation.log", runtime.environment())
        csv_path = run / "evaluation/summary/all_results.csv"
        audit = audit_csv(csv_path, runtime.CODE / "test_multi_dataset.py")
        assert {row["dataset"] for row in audit} == set(task["datasets"])
        assert all(row["verified"] for row in audit)
        runtime.write(run / "raw_audit.json", audit)
        with csv_path.open() as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["checkpoint"] = checkpoint.name
        runtime.write(
            run / "summary.json",
            {
                "task": task,
                "completed_at": runtime.now(),
                "selection_policy": "fixed_epoch_12",
                "initialization_controlled": False,
                "final_checkpoint": checkpoint.name,
                "final_checkpoint_results": rows,
            },
        )
        status.update(status="completed", completed_at=runtime.now())
        runtime.write(run / "status.json", status)
    except BaseException as error:
        status.update(status="failed", failed_at=runtime.now(), error=repr(error))
        runtime.write(run / "status.json", status)
        raise


if __name__ == "__main__":
    main()
