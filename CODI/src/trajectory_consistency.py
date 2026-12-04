"""Euclidean SIRCL for latent trajectories."""

import torch
from torch import nn


class TrajectoryConsistencyLoss(nn.Module):
    """Penalize distances beyond the radius of each sequence's centroid."""

    def __init__(self, radius_threshold: float = 2.0):
        super().__init__()
        self.radius_threshold = radius_threshold

    def forward(self, latent_states: torch.Tensor) -> torch.Tensor:
        """Compute the mean penalty on a [steps, batch, hidden] tensor."""
        trajectories = latent_states.transpose(0, 1)
        centroid = trajectories.mean(dim=1, keepdim=True)
        distances = torch.linalg.norm(trajectories - centroid, dim=-1)
        return (distances - self.radius_threshold).clamp_min(0).mean()
