"""
H2G: Affinity field in hyperbolic space.

Key differences from original GARField:
1. No scale conditioning - hierarchy is implicit in hyperbolic distance
2. MLP output projected to Lorentz hyperboloid
3. Distance computed using hyperbolic geometry
4. Uses the Lorentz model
"""

from typing import Dict, Optional, Tuple, Any, Type
from dataclasses import dataclass, field

import numpy as np
import torch
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.field_components.spatial_distortions import SceneContraction
from nerfstudio.fields.base_field import Field
from torchtyping import TensorType

try:
    import tinycudann as tcnn
except ImportError:
    pass

from .hyperbolic import LorentzModel


@dataclass
class H2GFieldConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: H2GField)
    """The field class to instantiate."""

    n_instance_dims: int = 256
    """Dimension of instance embeddings."""

    curvature: float = 1.0
    """Curvature parameter c. Higher c = more curvature."""

    hashgrid_cfg: Dict[str, Any] = field(
        default_factory=lambda: {
            "resolution_range": [(16, 256), (256, 2048)],
            "level": [12, 12],
        }
    )
    """HashGrid encoding configuration."""


class H2GField(Field):
    """
    Hyperbolic affinity field for hierarchical grouping.

    Maps the hash grid encoding to features on the Lorentz hyperboloid.
    """

    config: H2GFieldConfig

    def __init__(self, config: H2GFieldConfig):
        super().__init__()
        self.config = config
        self.spatial_distortion: SceneContraction = SceneContraction()

        hashgrid_cfg = self.config.hashgrid_cfg
        instance_n_dims = self.config.n_instance_dims
        curvature = self.config.curvature

        # Multi-resolution HashGrid encodings
        self.enc_list = torch.nn.ModuleList([
            self._get_encoding(
                hashgrid_cfg["resolution_range"][i],
                hashgrid_cfg["level"][i],
            )
            for i in range(len(hashgrid_cfg["level"]))
        ])
        tot_out_dims = sum([e.n_output_dims for e in self.enc_list])

        # MLP: hash → instance_dims (Euclidean output)
        self.instance_net = tcnn.Network(
            n_input_dims=tot_out_dims,  # hash encoding
            n_output_dims=instance_n_dims,
            network_config={
                "otype": "CutlassMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": 256,
                "n_hidden_layers": 4,
            },
        )

        # Lorentz manifold for hyperbolic geometry
        self.manifold = LorentzModel(
            dim=instance_n_dims,
            c=curvature,
        )

        # Statistics for monitoring (updated during forward pass)
        self._euclidean_norm_stats: Optional[Dict[str, float]] = None

    @staticmethod
    def _get_encoding(
        res_range: Tuple[int, int], levels: int, indim=3, hash_size=19
    ) -> tcnn.Encoding:
        """Helper function to create a HashGrid encoding.

        Computed in fp32 for numerical stability.
        """
        start_res, end_res = res_range
        growth = np.exp((np.log(end_res) - np.log(start_res)) / (levels - 1))
        enc = tcnn.Encoding(
            n_input_dims=indim,
            encoding_config={
                "otype": "HashGrid",
                "n_levels": levels,
                "n_features_per_level": 8,
                "log2_hashmap_size": hash_size,
                "base_resolution": start_res,
                "per_level_scale": growth,
            },
            dtype=torch.float32,
        )
        return enc

    def get_outputs(self, ray_samples: RaySamples) -> Dict[str, TensorType]:
        """
        Not supported - use get_hash() and get_hyperbolic_features() instead.
        """
        raise NotImplementedError(
            "Use get_hash() and get_hyperbolic_features() instead of get_outputs()"
        )

    def get_hash(self, ray_samples: RaySamples) -> TensorType:
        """
        Get the hashgrid encoding of the ray samples.
        """
        positions = ray_samples.frustums.get_positions().detach()
        positions = self.spatial_distortion(positions)
        positions = (positions + 2.0) / 4.0

        xs = [e(positions.view(-1, 3)) for e in self.enc_list]
        x = torch.concat(xs, dim=-1)
        hash = x.view(*ray_samples.frustums.shape, -1)
        return hash

    def get_hyperbolic_features(self, hash: TensorType) -> TensorType:
        """
        Map normalized hash to Lorentz embeddings.

        Args:
            hash: Normalized hash features, shape (..., hash_dim)

        Returns:
            Lorentz embeddings, shape (..., n_instance_dims + 1)
        """
        # MLP: hash → Euclidean embedding (unbounded)
        euclidean_features = self.instance_net(hash)

        # Store stats for logging (only during training)
        if self.training:
            with torch.no_grad():
                norm = torch.norm(euclidean_features, dim=-1)  # (N,)
                self._euclidean_norm_stats = {
                    "embedding/euclidean_norm_mean": norm.mean().item(),
                    "embedding/euclidean_norm_std": norm.std().item(),
                    "embedding/euclidean_norm_min": norm.min().item(),
                    "embedding/euclidean_norm_max": norm.max().item(),
                }

        # Project to hyperboloid
        return self.manifold(euclidean_features)

    def compute_distance(self, x: TensorType, y: TensorType) -> TensorType:
        """
        Compute hyperbolic distance between features x and y.

        Args:
            x: Lorentz features, shape (..., dim+1)
            y: Lorentz features, shape (..., dim+1)

        Returns:
            Distances, shape (...)
        """
        return self.manifold.distance(x, y)

    def get_curvature(self) -> float:
        """Get the curvature value."""
        return self.manifold.c.item()
