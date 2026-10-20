"""Evaluate retained checkpoints without restarting completed training."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import sys


ROOT = Path.cwd()
STAGE = (
    ROOT
    / "CODI_rebuttal_runs/rebuttal_20260325"
    / "llama1b_gsm8k_t6_12ep_two_seeds_20261020_v1"
)
os.environ["CODI_PROJECT_ROOT"] = str(ROOT)
os.environ["LLAMA1B_T6_STAGE_TAG"] = STAGE.name
sys.path.insert(0, str(STAGE / "launcher"))
import train_llama1b_t6_multiseed as launch  # noqa: E402


def main():
    launch.bind()
    runtime = launch.runtime
    runtime.verify_source()
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    task = json.loads((STAGE / "plan.json").read_text())["tasks"][index]
    run = STAGE / "runs" / task["id"]
    checkpoints = sorted(
        (run / "outputs").rglob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    assert len(checkpoints) == task["epochs"] == 12
    final = json.loads((checkpoints[-1] / "trainer_state.json").read_text())
    assert final["epoch"] == 12 and final["global_step"] == final["max_steps"] == 35988
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(visible) == 4
    old_status = json.loads((run / "status.json").read_text())
    runtime.write(run / "evaluation_recovery_original_status.json", old_status)
    recovery = {
        "started_at": runtime.now(),
        "job_id": os.environ["SLURM_JOB_ID"],
        "status": "evaluating",
        "training_restarted": False,
    }
    runtime.write(run / "evaluation_recovery_status.json", recovery)
    # Get final-epoch results first; retain every epoch for diagnostic comparison.
    ordered = [checkpoints[-1], *checkpoints[:-1]]

    def lane(number):
        env = runtime.environment()
        env["CUDA_VISIBLE_DEVICES"] = visible[number]
        rows = []
        for checkpoint in ordered[number::4]:
            output = run / "evaluation_recovery" / checkpoint.name
            runtime.execute(
                launch.eval_command(task, checkpoint, output),
                run / f"recovery_eval_gpu{number}.log",
                env,
            )
            with (output / "summary/all_results.csv").open() as handle:
                results = list(csv.DictReader(handle))
            assert {row["dataset"] for row in results} == set(task["datasets"])
            for row in results:
                assert math.isclose(
                    float(row["accuracy"]),
                    int(row["correct"]) / int(row["total_samples"]),
                    abs_tol=1e-12,
                )
                row["checkpoint"] = checkpoint.name
            rows.extend(results)
        return rows

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [row for group in pool.map(lane, range(4)) for row in group]
        best = max(
            (row for row in rows if row["dataset"] == "gsm8k"),
            key=lambda row: float(row["accuracy"]),
        )
        summary = {
            "completed_at": runtime.now(),
            "task": task,
            "selection_dataset": "gsm8k",
            "best_checkpoint": best["checkpoint"],
            "final_checkpoint": checkpoints[-1].name,
            "best_checkpoint_results": [
                row for row in rows if row["checkpoint"] == best["checkpoint"]
            ],
            "final_checkpoint_results": [
                row for row in rows if row["checkpoint"] == checkpoints[-1].name
            ],
            "evaluation_directory": "evaluation_recovery",
            "recovery_job": os.environ["SLURM_JOB_ID"],
        }
        runtime.write(run / "summary.json", summary)
        with (run / "all_checkpoint_results.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        recovery.update(status="completed", completed_at=runtime.now())
        runtime.write(run / "evaluation_recovery_status.json", recovery)
        runtime.write(
            run / "status.json",
            {
                **old_status,
                "status": "completed",
                "completed_at": runtime.now(),
                "error": None,
                "failed_phase": None,
                "evaluation_recovery": recovery,
            },
        )
    except BaseException as error:
        recovery.update(status="failed", error=repr(error), failed_at=runtime.now())
        runtime.write(run / "evaluation_recovery_status.json", recovery)
        raise


if __name__ == "__main__":
    main()
