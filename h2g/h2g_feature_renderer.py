"""
Feature renderer for normalized embeddings along rays.
"""

import torch
import torch.nn as nn
from torchtyping import TensorType


class FeatureRenderer(nn.Module):
    """Render feature embeddings along a ray and normalize the result to unit norm"""

    @classmethod
    def forward(
        cls,
        embeds: TensorType["bs":..., "num_samples", "num_classes"],
        weights: TensorType["bs":..., "num_samples", 1],
    ) -> TensorType["bs":..., "num_classes"]:
        """Weighted sum of the embeddings along the ray, normalized to unit norm."""
        output = torch.sum(weights * embeds, dim=-2)
        output = output / (torch.linalg.norm(output, dim=-1, keepdim=True) + 1e-8)
        return output
