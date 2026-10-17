import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_paired_predictions import (  # noqa: E402
    analyze_pair,
    bh_adjust,
    hierarchical_bootstrap,
    holm_adjust,
)


def write_rows(path, correctness):
    with path.open("w", encoding="utf-8") as out_f:
        for sample_id, correct in enumerate(correctness):
            row = {
                "sample_id": sample_id,
                "gold": "A",
                "pred": "A" if correct else "B",
                "correct": correct,
                "trajectory_metrics": {
                    "n_latents": 6,
                    "radius_mean": float(sample_id + int(correct)),
                },
            }
            out_f.write(json.dumps(row) + "\n")


def test_paired_transition_accounting_and_bootstrap(tmp_path):
    baseline_path = tmp_path / "baseline.jsonl"
    sircl_path = tmp_path / "sircl.jsonl"
    write_rows(baseline_path, [True, True, False, False])
    write_rows(sircl_path, [True, False, True, False])

    result = analyze_pair(
        "toy",
        "0",
        baseline_path,
        sircl_path,
        bootstrap_iterations=200,
        bootstrap_seed=3,
        min_geometry_group_size=1,
    )

    assert result["transitions"] == {"CC": 1, "CW": 1, "WC": 1, "WW": 1}
    assert result["delta_accuracy"] == 0
    assert result["mcnemar_exact_p"] == 1
    assert result["trajectory_by_transition"]["CC"]["status"] == "ok"


def test_hierarchical_bootstrap_and_holm_are_deterministic(tmp_path):
    results = []
    for seed in range(2):
        baseline_path = tmp_path / f"baseline_{seed}.jsonl"
        sircl_path = tmp_path / f"sircl_{seed}.jsonl"
        write_rows(baseline_path, [True] * 8)
        write_rows(sircl_path, [True] * 6 + [False] * 2)
        results.append(
            analyze_pair(
                "toy",
                str(seed),
                baseline_path,
                sircl_path,
                bootstrap_iterations=100,
                bootstrap_seed=seed,
                min_geometry_group_size=30,
            )
        )

    first = hierarchical_bootstrap(results, 200, 9)
    second = hierarchical_bootstrap(results, 200, 9)

    assert first == second
    assert np.isclose(first[0]["mean_delta"], -0.25)
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert all(0 <= value <= 1 for value in adjusted)


def test_trajectory_contrasts_report_effect_size_ci_and_bh(tmp_path):
    baseline_path = tmp_path / "baseline_geometry.jsonl"
    sircl_path = tmp_path / "sircl_geometry.jsonl"
    baseline_correct = [False, False, False, False, True, True, True, True]
    sircl_correct = [True, True, False, False, False, False, True, True]
    write_rows(baseline_path, baseline_correct)
    write_rows(sircl_path, sircl_correct)

    result = analyze_pair(
        "toy",
        "0",
        baseline_path,
        sircl_path,
        bootstrap_iterations=200,
        bootstrap_seed=11,
        min_geometry_group_size=2,
    )

    recovery = result["trajectory_contrasts"][
        "recovery_vs_persistent_error"
    ]
    regression = result["trajectory_contrasts"][
        "regression_vs_stable_correct"
    ]
    assert recovery["status"] == "ok"
    assert regression["status"] == "ok"
    for contrast in (recovery, regression):
        radius = contrast["metrics"]["radius_mean"]
        assert len(radius["difference_95ci"]) == 2
        assert -1 <= radius["cliffs_delta"] <= 1
        assert 0 <= radius["bh_adjusted_p"] <= 1


def test_bh_adjust_is_monotone_in_ranked_p_values():
    p_values = [0.04, 0.001, 0.02, 0.2]
    adjusted = bh_adjust(p_values)
    ranked = sorted(zip(p_values, adjusted))

    assert all(0 <= value <= 1 for value in adjusted)
    assert all(
        ranked[index][1] <= ranked[index + 1][1]
        for index in range(len(ranked) - 1)
    )
