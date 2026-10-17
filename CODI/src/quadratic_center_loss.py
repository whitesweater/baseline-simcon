"""
Quadratic center loss for latent-token regularization.

For each sample, the loss uses the same sample-specific geometric center as
TrajectoryConsistencyLoss, but penalizes every squared distance to that center:

    L_center = mean_t d(z_t, mu)^2

There is no radius threshold and therefore no inactive region.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn

from .trajectory_consistency import TrajectoryConsistencyCore


class QuadraticCenterCore:
    """Core computation for the quadratic center objective."""

    def __init__(
        self,
        space_type: str = "euclidean",
        curvature: float = -1.0,
        eps: float = 1e-8,
    ):
        self.trajectory_core = TrajectoryConsistencyCore(
            space_type=space_type,
            curvature=curvature,
            eps=eps,
        )

    def center_and_dist(
        self, X: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute one geometric center per sample and token-to-center distances.

        Args:
            X: [B,T,D] batch of latent trajectories.

        Returns:
            center: [B,D] sample-specific geometric centers.
            dist: [B,T] distances from latent tokens to their sample center.
        """
        return self.trajectory_core.center_and_dist(X)

    def loss(self, X: torch.Tensor) -> torch.Tensor:
        """
        Compute mean squared distance to each sample-specific center.

        Args:
            X: [B,T,D] batch of latent trajectories.

        Returns:
            Scalar loss = mean(d(z_t, mu)^2).
        """
        _, dist = self.center_and_dist(X)
        return dist.square().mean()


class QuadraticCenterLoss(nn.Module):
    """
    Training-time quadratic center loss.

    The public input layout matches TrajectoryConsistencyLoss:
    [T,B,D], where T is the number of latent tokens, B is batch size, and D is
    hidden size. Euclidean mode computes
    mean(||z_t - mean_t(z_t)||_2^2). Hyperbolic mode computes the analogous
    squared geodesic-distance objective using the existing geometry backend.
    """

    def __init__(
        self,
        space_type: str = "euclidean",
        curvature: float = -1.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.core = QuadraticCenterCore(
            space_type=space_type,
            curvature=curvature,
            eps=eps,
        )

    def forward(self, latent_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute quadratic center loss.

        Args:
            latent_embeddings: [T,B,D] latent-token tensor.

        Returns:
            Scalar loss tensor.
        """
        if latent_embeddings.dim() != 3:
            raise ValueError(
                f"Expected 3D tensor [T,B,D], got {latent_embeddings.dim()}D. "
                f"Shape: {latent_embeddings.shape}"
            )

        X = latent_embeddings.transpose(0, 1)
        return self.core.loss(X)

    @torch.no_grad()
    def compute_stats(
        self, latent_embeddings: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute center-distance diagnostics without affecting gradients.

        Returns:
            A dictionary containing the center, distances, squared distances,
            radius summaries, and the unweighted quadratic center loss.
        """
        if latent_embeddings.dim() != 3:
            raise ValueError(
                f"Expected 3D tensor [T,B,D], got {latent_embeddings.dim()}D. "
                f"Shape: {latent_embeddings.shape}"
            )

        X = latent_embeddings.transpose(0, 1)
        center, dist = self.core.center_and_dist(X)
        squared_dist = dist.square()

        return {
            "center": center,
            "dist": dist,
            "squared_dist": squared_dist,
            "center_loss": squared_dist.mean(),
            "radius_max": dist.max(),
            "radius_mean": dist.mean(),
            "radius_std": dist.std(unbiased=False),
        }
