"""Verify newly completed runs and refresh the unified patrol result table."""

import argparse
import ast
import csv
import json
import math
from pathlib import Path

import commonsense_sircl_search as search


SIZES = {
    "commonsense": 1221,
    "gsm8k": 1319,
    "svamp": 200,
    "gsm-hard": 1319,
    "asdiv": 2305,
}


def review_boundary_activity(plan):
    reviewed = []
    for trial in plan["trials"]:
        if trial.get(
            "design"
        ) != "trajectory_max_median_boundary_pilot" or not trial.get("lambda_locked"):
            continue
        logfile = search.STAGE / "logs" / f"{trial['id']}.log"
        if not logfile.exists():
            continue
        observed = []
        for line in (
            logfile.read_text(errors="replace").replace("\r", "\n").splitlines()
        ):
            if "'trajectory_loss':" not in line:
                continue
            try:
                value = float(
                    ast.literal_eval(line[line.index("{") :])["trajectory_loss"]
                )
                if math.isfinite(value):
                    observed.append(value)
            except (ValueError, SyntaxError, TypeError, KeyError):
                continue
        if any(value > 0 for value in observed):
            trial["lambda_locked"] = False
            trial["constraint_activity_review"] = {
                "reviewed_at": search.now(),
                "positive_logged_loss": True,
                "logged_terms": len(observed),
                "maximum_weighted_loss": max(observed),
                "source_log": str(logfile),
                "training_parameters_changed": False,
            }
            reviewed.append(trial["id"])
    if reviewed:
        search.write(search.PLAN, plan)
    return reviewed


def verify(directory, experiment, expected=None):
    run = directory / "runs" / experiment
    config = json.loads((run / "resolved_config.json").read_text())
    training = config["training"]
    assert not config.get("smoke"), "Smoke output cannot count as formal completion"
    assert (
        training["global_batch"]
        == config["resources"]["gpus"]
        * training["per_gpu_batch_size"]
        * training["gradient_accumulation_steps"]
        == 128
    )
    if expected:
        assert config["seed"] == expected["seed"]
        assert training["epochs"] == expected["epochs"]
        assert training["num_latent"] == expected["tokens"]
        assert training["use_decoder"] == (expected["method"] == "simcot")
        assert training["use_trajectory_consistency"] is True
        assert math.isclose(
            training["trajectory_loss_factor"],
            expected["lambda"],
            rel_tol=1e-10,
            abs_tol=1e-12,
        )
        assert math.isclose(
            training["trajectory_radius_threshold"],
            expected["radius"],
            rel_tol=1e-10,
            abs_tol=1e-12,
        )
    checkpoint = Path(
        (run / "metadata/fixed_final_epoch_checkpoint.txt").read_text().strip()
    )
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert math.isclose(state["epoch"], training["epochs"], abs_tol=1e-6)
    assert state["global_step"] == state["max_steps"] > 0
    assert checkpoint.name == f"checkpoint-{state['global_step']}"
    weight = checkpoint / "pytorch_model.bin"
    assert weight.stat().st_size > 1000000000
    result = directory / "evaluation" / experiment / "final_epoch"
    with (result / "summary/all_results.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["dataset"] for row in rows} == set(
        config["evaluation"]["requested_datasets"]
    )
    assert len(rows) == len(config["evaluation"]["requested_datasets"])
    for row in rows:
        size = SIZES[row["dataset"]]
        assert 0 <= int(row["correct"]) <= size
        assert row["model"].endswith(checkpoint.name)
        assert int(row["total_samples"]) == size
        assert math.isclose(
            float(row["accuracy"]), int(row["correct"]) / size, abs_tol=1e-12
        )
        artifacts = result / "models" / row["model"] / row["dataset"] / "run_0"
        metrics = json.loads((artifacts / "metrics.json").read_text())
        predictions = json.loads((artifacts / "predictions.json").read_text())
        raw = json.loads((artifacts / "raw_outputs.json").read_text())
        assert (
            metrics["correct"] == int(row["correct"])
            and metrics["total_samples"] == size
        )
        assert math.isclose(metrics["accuracy"], float(row["accuracy"]), abs_tol=1e-12)
        for key in ["predictions", "ground_truth"]:
            assert len(predictions[key]) == size and predictions[key] == raw[key]
        assert len(raw["raw_outputs"]) == size
        if row["dataset"] == "commonsense":
            actual_correct = sum(
                str(pred).strip().upper() == str(gold).strip().upper()
                for pred, gold in zip(
                    predictions["predictions"], predictions["ground_truth"]
                )
            )
            assert (
                metrics["correct"] == actual_correct
            ), "Correct count differs from predictions"
    return {
        "checkpoint": str(checkpoint),
        "epoch": state["epoch"],
        "step": state["global_step"],
        "weight_bytes": weight.stat().st_size,
        "datasets": [
            {
                "dataset": row["dataset"],
                "correct": int(row["correct"]),
                "total": int(row["total_samples"]),
                "accuracy": float(row["accuracy"]),
            }
            for row in rows
        ],
        "verified_at": search.now(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    monitor = search.STAGE / "monitor"
    manifest_path = monitor / "verified_artifacts.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    new, failures = {}, []
    plan = json.loads(search.PLAN.read_text())
    for trial in plan["trials"]:
        key = "search/" + trial["id"]
        if search.state(trial)["status"] != "completed" or key in manifest:
            continue
        try:
            new[key] = verify(
                search.STAGE / "trials" / trial["id"],
                "A07" if trial["tokens"] == 16 else "A08",
                trial,
            )
        except Exception as error:
            failures.append({"run": key, "error": f"{type(error).__name__}: {error}"})
    base = search.ROOT / "CODI_rebuttal_runs/rebuttal_20260325"
    for tag in [
        "length_gap_A_12ep_seed11_2gpu_20261018_v1",
        "length_gap_A_12ep_seed11_4gpu_20261018_v1",
        "commonsense_codi_sircl_lambda0p1_12ep_seed11_20261018_v1",
    ]:
        directory = base / tag
        for status_path in sorted((directory / "runs").glob("*/status.txt")):
            status = dict(
                line.split("=", 1)
                for line in status_path.read_text().splitlines()
                if "=" in line
            )
            key = tag + "/" + status_path.parent.name
            if status.get("status") != "completed" or key in manifest:
                continue
            try:
                new[key] = verify(directory, status_path.parent.name)
            except Exception as error:
                failures.append(
                    {"run": key, "error": f"{type(error).__name__}: {error}"}
                )
    manifest.update(new)
    search.write(manifest_path, manifest)
    search.write(
        monitor / "verified_trial_ids.json",
        sorted(key.split("/", 1)[1] for key in manifest if key.startswith("search/")),
    )
    with search.locked():
        plan = json.loads(search.PLAN.read_text())
        activity_reviewed = review_boundary_activity(plan)
        counts = search.report(plan)
        search.audit_external_runs()
        search.aggregate_completed_results(plan)
    report = {
        "checked_at": search.now(),
        "counts": counts,
        "new_verified": new,
        "total_verified_runs": len(manifest),
        "verification_failures": failures,
        "boundary_activity_reviewed": activity_reviewed,
    }
    search.write(monitor / f"patrol_{args.label}_artifacts.json", report)
    if failures:
        alerts_path = monitor / "alerts.json"
        alerts = json.loads(alerts_path.read_text())
        search.write(
            alerts_path,
            alerts
            + [{"stage": "artifact_verification", **error} for error in failures],
        )
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
