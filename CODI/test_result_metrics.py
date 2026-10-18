"""Regression coverage for exact saved counts on CommonsenseQA-sized evaluations."""

import csv
import json

import pytest

from test_multi_dataset import ResultsManager, compute_accuracy


@pytest.mark.parametrize("correct", [0, 827, 828, 1221])
def test_saved_correct_count_matches_predictions(tmp_path, correct):
    answers = ["A"] * 1221
    predictions = ["A"] * correct + ["B"] * (1221 - correct)
    accuracy = compute_accuracy(answers, predictions)
    manager = ResultsManager(str(tmp_path))

    metrics = manager.save_run_results(
        "model",
        "commonsense",
        0,
        predictions,
        accuracy,
        ["question"] * 1221,
        answers,
        elapsed_time=1.0,
    )
    manager.finalize()

    assert metrics["correct"] == correct
    assert metrics["accuracy"] == correct / 1221
    saved = json.loads(
        (tmp_path / "models/model/commonsense/run_0/metrics.json").read_text()
    )
    assert saved["correct"] == correct
    with (tmp_path / "summary/all_results.csv").open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert int(row["correct"]) == correct
    with (tmp_path / "models/model/model_summary.csv").open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert int(row["total_correct"]) == correct
