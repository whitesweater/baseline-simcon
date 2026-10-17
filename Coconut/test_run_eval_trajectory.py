from pathlib import Path
import math
import sys

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_eval import (  # noqa: E402
    add_deranged_centroid_metrics,
    compute_trajectory_metrics,
)


def test_compute_trajectory_metrics_for_six_token_chain():
    trajectory = torch.arange(6, dtype=torch.float32).view(6, 1, 1)
    mask = torch.ones(6, 1, dtype=torch.bool)

    metrics = compute_trajectory_metrics(trajectory, mask)

    assert metrics["n_latents"] == 6
    assert math.isclose(metrics["path_length"], 5.0)
    assert math.isclose(metrics["within_stage_step_mean"], 1.0)
    assert math.isclose(metrics["boundary_step_mean"], 1.0)
    assert math.isclose(metrics["stage_fragmentation_ratio"], 1.0)
    assert math.isclose(metrics["early_to_late_contraction"], 0.0)
    assert metrics["effective_rank"] >= 1.0


def test_compute_trajectory_metrics_respects_mask():
    trajectory = torch.tensor([0.0, 1.0, 99.0]).view(3, 1, 1)
    mask = torch.tensor([[True], [True], [False]])

    metrics = compute_trajectory_metrics(trajectory, mask)

    assert metrics["n_latents"] == 2
    assert math.isclose(metrics["path_length"], 1.0)
    assert math.isclose(metrics["radius_mean"], 0.5)


def test_deranged_centroid_ratio_is_added_deterministically():
    prediction_rows = [
        {"sample_id": 0, "trajectory_metrics": {}},
        {"sample_id": 1, "trajectory_metrics": {}},
    ]
    trajectory_rows = [
        {
            "sample_id": 0,
            "latent_embeddings": torch.tensor([0.0, 2.0]).view(2, 1, 1),
            "latent_mask": torch.ones(2, 1, dtype=torch.bool),
        },
        {
            "sample_id": 1,
            "latent_embeddings": torch.tensor([10.0, 12.0]).view(2, 1, 1),
            "latent_mask": torch.ones(2, 1, dtype=torch.bool),
        },
    ]

    add_deranged_centroid_metrics(prediction_rows, trajectory_rows)

    assert math.isclose(
        prediction_rows[0]["trajectory_metrics"][
            "deranged_to_own_centroid_distance_ratio"
        ],
        10.0,
    )
    assert math.isclose(
        prediction_rows[1]["trajectory_metrics"][
            "deranged_to_own_centroid_distance_ratio"
        ],
        10.0,
    )
