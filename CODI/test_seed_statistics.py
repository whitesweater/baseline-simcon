import pytest

from train_on_gsm8k_dataset.seed_statistics import summarize_seed_results


def trial(name, phase, seed, accuracy, **overrides):
    item = {
        "id": name,
        "phase": phase,
        "seed": seed,
        "method": "codi",
        "tokens": 16,
        "epochs": 15,
        "lambda": 0.2,
        "radius": 8.5,
        **overrides,
    }
    return item, {"status": "completed", "accuracy": accuracy}


def summarize(*items):
    return summarize_seed_results(
        [item for item, _ in items], {item["id"]: state for item, state in items}
    )


def test_replication_scores_do_not_choose_parameters_or_include_tuning_seed():
    rows = summarize(
        trial("chosen", "coarse", 11, 0.72),
        trial("other", "coarse", 11, 0.71, radius=6),
        trial("rep1", "seed", 1, 0.70),
        trial("rep22", "seed", 22, 0.69),
        trial("other_rep", "seed", 1, 0.90, radius=6),
    )
    row = rows[0]
    assert row["selection_trial"] == "chosen"
    assert row["selection_accuracy"] == 0.72
    assert row["replication_n"] == 2
    assert row["replication_mean_accuracy"] == pytest.approx(0.695)
    assert row["replication_std_accuracy"] == pytest.approx(0.007071067811865475)


def test_repeated_seed_is_one_unit_and_tuning_seed_is_excluded():
    row = summarize(
        trial("chosen", "coarse", 11, 0.724),
        trial("same_tuning_seed", "seed", 11, 0.80),
        trial("rep1a", "seed", 1, 0.70),
        trial("rep1b", "seed", 1, 0.72),
    )[0]
    assert row["replication_seeds"] == [1]
    assert row["replication_runs"] == 2
    assert row["replication_n"] == 1
    assert row["replication_mean_accuracy"] == pytest.approx(0.71)
    assert row["replication_std_accuracy"] is None


def test_no_replications_has_no_numeric_estimate():
    row = summarize(trial("chosen", "fine", 11, 0.724))[0]
    assert row["replication_n"] == 0
    assert row["replication_mean_accuracy"] is None
    assert row["replication_std_accuracy"] is None


def test_epochs_datasets_and_incomplete_runs_are_not_mixed():
    unfinished = trial("unfinished", "seed", 3, 0.99)
    unfinished[1]["status"] = "running"
    row = summarize(
        trial("chosen", "coarse", 11, 0.72),
        trial("old_budget", "seed", 1, 0.95, epochs=12),
        trial("other_data", "seed", 1, 0.95, dataset="other"),
        trial("rep22", "seed", 22, 0.70),
        unfinished,
    )[0]
    assert row["replication_seeds"] == [22]
    assert row["replication_mean_accuracy"] == pytest.approx(0.70)
