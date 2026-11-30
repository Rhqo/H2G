"""
H2G Model

Grouping model with hyperbolic affinity fields and hierarchy losses.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Type

import torch
from torch.nn import Parameter
from torchtyping import TensorType

from nerfstudio.cameras.rays import RayBundle, RaySamples
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.model_components.losses import scale_gradients_by_distance_squared
from nerfstudio.models.nerfacto import NerfactoModel, NerfactoModelConfig

from h2g.h2g_feature_renderer import FeatureRenderer

from .h2g_field import (
    H2GField,
    H2GFieldConfig,
)
from .h2g_loss import (
    compute_mask_prototypes,
    compute_hierarchy_loss,
)
from .hyperbolic.lorentz import lorentz_space_norm


@dataclass
class H2GModelConfig(NerfactoModelConfig):
    _target: Type = field(default_factory=lambda: H2GModel)

    instance_field: H2GFieldConfig = field(
        default_factory=lambda: H2GFieldConfig()
    )

    num_feat_samples: int = 24
    """Number of samples per ray to use for grouping supervision."""

    freeze_rgb: bool = True
    """Freeze the RGB networks (field, proposal_networks, camera_opt) so that only
    the grouping field is trained."""

    instance_loss_weight: float = 0.1
    """Overall multiplier applied to the hierarchy loss."""

    # Prototype parameters
    prototype_min_points: int = 2
    """Minimum number of rays required to compute a mask prototype.
    Masks with fewer rays are excluded from prototype computation."""

    # Norm regularization parameters
    use_norm_regularization: bool = True
    """Enable max norm regularization to prevent features from drifting too far from origin."""

    norm_regularization_weight: float = 1.0
    """Weight for norm regularization loss."""

    norm_regularization_max_radius: float = 5.0
    """Maximum allowed x_0 (time component) value.
    Features with x_0 > this will be penalized with linear loss."""

    use_pre_projection_norm_regularization: bool = False
    """Enable max norm regularization on the Euclidean features before Lorentz projection."""

    pre_projection_norm_regularization_weight: float = 1.0
    """Weight for pre-projection norm regularization loss."""

    pre_projection_norm_regularization_max_radius: float = 0.5
    """Maximum allowed Euclidean norm before Lorentz projection.
    Features with ||z|| > this will be penalized with linear loss."""

    # ==========================================================================
    # Hierarchy Loss Parameters (Angle + Compactness + LCA order + Root coarse)
    # ==========================================================================
    angle_temperature: float = 0.07
    """Temperature for angle-based contrastive loss.
    Lower = sharper softmax (more confident predictions)."""

    angle_loss_weight: float = 1.0
    """Weight for the angle contrastive loss."""

    compactness_weight: float = 0.1
    """Weight for margin compactness loss.
    Prevents radial smearing by keeping same-mask rays near prototype."""

    compactness_margin: float = 0.05
    """Allowed hyperbolic radius around each leaf prototype for compactness.
    The compactness loss is max(distance - margin, 0)^2."""

    lca_order_weight: float = 0.0
    """Weight for prototype-level LCA ordering loss.
    Encourages same-branch prototype pairs to have deeper shared ancestors than
    cross-branch pairs, improving coarse hierarchy consistency."""

    lca_temperature: float = 0.2
    """Temperature for softmax LCA ordering loss."""

    lca_max_triplets_per_parent: int = 4
    """Max sibling-branch negatives sampled per positive leaf pair for LCA ordering.
    Use <= 0 to include all available negatives."""

    root_coarse_weight: float = 0.0
    """Weight for root-level coarse CE over leaf prototypes.
    Classifies each leaf prototype against root/object prototypes built from
    all rays under the same root."""

    root_coarse_temperature: float = 0.23
    """Temperature for root-level coarse CE."""


class H2GModel(NerfactoModel):
    """
    H2G model (Lorentz manifold).

    Key properties:
    1. Uses Lorentz hyperboloid (no scale conditioning)
    2. Uses angle-based hyperbolic hierarchy losses
    3. Coarse hierarchy is learned through prototype-level LCA ordering and
       root-level classification
    """

    config: H2GModelConfig
    grouping_field: H2GField

    def populate_modules(self):
        super().populate_modules()
        self.renderer_feat = FeatureRenderer()
        self.grouping_field = self.config.instance_field.setup()

        # Freeze the RGB networks so that only the grouping field is trained
        if self.config.freeze_rgb:
            self._freeze_rgb_networks()
        else:
            print("[H2G] Warning: freeze_rgb=False is not recommended. Use standard Nerfacto for RGB training.")

    def _freeze_rgb_networks(self):
        """Freeze RGB networks for grouping-only training (Phase 2)."""
        # Freeze main NeRF field (RGB + density)
        for param in self.field.parameters():
            param.requires_grad = False

        # Freeze proposal networks (density samplers)
        if hasattr(self, 'proposal_networks'):
            for network in self.proposal_networks:
                for param in network.parameters():
                    param.requires_grad = False

        # Freeze camera optimization
        if hasattr(self, 'camera_optimizer') and self.camera_optimizer is not None:
            for param in self.camera_optimizer.parameters():
                param.requires_grad = False

        # Grouping field stays trainable (default)
        print(f"[H2G] Frozen RGB networks: "
              f"field={sum(p.numel() for p in self.field.parameters())} params, "
              f"Trainable grouping: {sum(p.numel() for p in self.grouping_field.parameters() if p.requires_grad)} params")

    def get_outputs(self, ray_bundle: RayBundle) -> Dict[str, TensorType]:
        outputs = super().get_outputs(ray_bundle)

        # Recalculate ray samples and weights
        ray_samples: RaySamples
        if self.training:
            ray_samples, weights = outputs["ray_samples_list"][-1], outputs["weights_list"][-1]
        else:
            ray_samples, weights_list, ray_samples_list = self.proposal_sampler(
                ray_bundle, density_fns=self.density_fns
            )
            field_outputs = self.field.forward(ray_samples, compute_normals=self.config.predict_normals)
            if self.config.use_gradient_scaling:
                field_outputs = scale_gradients_by_distance_squared(field_outputs, ray_samples)
            weights = ray_samples.get_weights(field_outputs[FieldHeadNames.DENSITY])

        # Choose top k samples with highest weights
        def gather_fn(tens):
            return torch.gather(
                tens, -2, best_ids.expand(*best_ids.shape[:-1], tens.shape[-1])
            )

        dataclass_fn = lambda dc: dc._apply_fn_to_fields(gather_fn, dataclass_fn)
        grouping_weights, best_ids = torch.topk(
            weights, self.config.num_feat_samples, dim=-2, sorted=False
        )
        grouping_samples: RaySamples = ray_samples._apply_fn_to_fields(
            gather_fn, dataclass_fn
        )

        # Hash grid encoding of the selected samples, rendered along the ray
        hash = self.grouping_field.get_hash(grouping_samples)

        hash_rendered = self.renderer_feat(
            embeds=hash, weights=grouping_weights.detach()
        )

        # Get hyperbolic features
        outputs["instance"] = self.grouping_field.get_hyperbolic_features(hash_rendered).float()

        return outputs

    @torch.no_grad()
    def get_grouping_at_points(self, positions: TensorType) -> TensorType:
        """
        Get the grouping features at a set of points.

        Args:
            positions: 3D positions, shape (..., 3)

        Returns:
            Hyperbolic features
        """
        # Apply distortion and normalize
        positions = self.grouping_field.spatial_distortion(positions)
        positions = (positions + 2.0) / 4.0

        # Calculate hash values
        xs = [e(positions.view(-1, 3)) for e in self.grouping_field.enc_list]
        x = torch.concat(xs, dim=-1)
        x = x / x.norm(dim=-1, keepdim=True)

        # Get hyperbolic features
        return self.grouping_field.get_hyperbolic_features(x)

    def get_loss_dict_group(self, outputs, batch, metrics_dict=None):
        """
        Hyperbolic hierarchy loss for grouping.
        """
        if not self.training:
            return {}

        # Early return if the batch has no mask labels or no grouping features
        if "mask_id" not in batch or "instance" not in outputs:
            return {}

        loss_dict = {}

        # Get rendered features and labels
        features = outputs["instance"]
        labels = batch["mask_id"]

        # Hyperbolic distance function
        distance_fn = lambda x, y: self.grouping_field.compute_distance(x, y)

        # Leaf-only prototypes
        prototypes, proto_labels, label_to_proto = compute_mask_prototypes(
            features=features,
            labels=labels,
            c=self.grouping_field.get_curvature(),
            min_points=self.config.prototype_min_points,
        )

        # Per-mask parent array (leaf + virtual nodes) for LCA/root losses
        mask_parent_per_mask = batch.get("full_mask_parent", None)

        # Compute hierarchy loss
        loss, stats = compute_hierarchy_loss(
            features=features,
            labels=labels,
            prototypes=prototypes,
            proto_labels=proto_labels,
            label_to_proto=label_to_proto,
            c=self.grouping_field.get_curvature(),
            distance_fn=distance_fn,
            # Angle contrastive parameters
            angle_temperature=self.config.angle_temperature,
            angle_loss_weight=self.config.angle_loss_weight,
            # Compactness parameters
            compactness_weight=self.config.compactness_weight,
            compactness_margin=self.config.compactness_margin,
            # Tree structure data (per-mask parent IDs)
            mask_parent_per_mask=mask_parent_per_mask,
            # Coarse hierarchy consistency via prototype LCA ordering
            lca_order_weight=self.config.lca_order_weight,
            lca_temperature=self.config.lca_temperature,
            lca_max_triplets_per_parent=self.config.lca_max_triplets_per_parent,
            # Root-level coarse object CE over leaf prototypes
            root_coarse_weight=self.config.root_coarse_weight,
            root_coarse_temperature=self.config.root_coarse_temperature,
        )

        loss_dict["instance_loss"] = loss * self.config.instance_loss_weight

        # Add statistics to metrics
        if metrics_dict is not None:
            metrics_dict.update(stats)
            self._add_hyperbolic_metrics(features, metrics_dict)

        # Max norm regularization
        if self.config.use_norm_regularization:
            x_0 = features[:, 0]  # Time component (first dimension)
            excess = torch.relu(x_0 - self.config.norm_regularization_max_radius)
            norm_reg_loss = excess.mean()
            loss_dict["norm_regularization_loss"] = norm_reg_loss * self.config.norm_regularization_weight

            if metrics_dict is not None:
                metrics_dict["norm_reg/x0_max"] = x_0.max().item()
                metrics_dict["norm_reg/x0_mean"] = x_0.mean().item()
                metrics_dict["norm_reg/excess_count"] = (x_0 > self.config.norm_regularization_max_radius).sum().item()

        # Pre-projection max norm regularization, recovered from Lorentz space norm.
        # For project_to_lorentz([z]), the Lorentz space norm equals ||z|| exactly.
        if self.config.use_pre_projection_norm_regularization:
            z_norm = lorentz_space_norm(features)
            excess = torch.relu(z_norm - self.config.pre_projection_norm_regularization_max_radius)
            pre_norm_reg_loss = excess.mean()
            loss_dict["pre_projection_norm_regularization_loss"] = (
                pre_norm_reg_loss * self.config.pre_projection_norm_regularization_weight
            )

            if metrics_dict is not None:
                metrics_dict["pre_norm_reg/z_norm_max"] = z_norm.max().item()
                metrics_dict["pre_norm_reg/z_norm_mean"] = z_norm.mean().item()
                metrics_dict["pre_norm_reg/excess_count"] = (
                    z_norm > self.config.pre_projection_norm_regularization_max_radius
                ).sum().item()

        return loss_dict

    def _add_hyperbolic_metrics(
        self,
        features: torch.Tensor,
        metrics_dict: Dict[str, Any]
    ):
        """
        Add embedding metrics to the metrics dict.

        Args:
            features: Lorentz embeddings, shape (N, d+1)
            metrics_dict: Dictionary to add metrics to
        """
        with torch.no_grad():
            # Add curvature
            curvature = self.grouping_field.get_curvature()
            metrics_dict["hyperbolic/curvature"] = curvature

            # Add euclidean norm stats (before projection)
            if self.grouping_field._euclidean_norm_stats is not None:
                metrics_dict.update(self.grouping_field._euclidean_norm_stats)

            # Add Lorentz x_0 (time component) stats
            x0 = features[:, 0]  # Time component
            metrics_dict["embedding/lorentz_x0_mean"] = x0.mean().item()
            metrics_dict["embedding/lorentz_x0_std"] = x0.std().item()
            metrics_dict["embedding/lorentz_x0_min"] = x0.min().item()
            metrics_dict["embedding/lorentz_x0_max"] = x0.max().item()

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        param_groups = super().get_param_groups()

        # Grouping field parameters
        param_groups["h2g"] = list(self.grouping_field.parameters())

        return param_groups

    @torch.no_grad()
    def get_outputs_for_camera_ray_bundle(self, camera_ray_bundle: RayBundle) -> Dict[str, torch.Tensor]:
        """
        Render a full camera ray bundle in chunks.
        """
        input_device = camera_ray_bundle.directions.device
        num_rays_per_chunk = self.config.eval_num_rays_per_chunk
        image_height, image_width = camera_ray_bundle.origins.shape[:2]
        num_rays = len(camera_ray_bundle)
        outputs_lists = defaultdict(list)

        for i in range(0, num_rays, num_rays_per_chunk):
            start_idx = i
            end_idx = i + num_rays_per_chunk
            ray_bundle = camera_ray_bundle.get_row_major_sliced_ray_bundle(start_idx, end_idx)
            ray_bundle = ray_bundle.to(self.device)
            outputs = self.forward(ray_bundle=ray_bundle)

            for output_name, output in outputs.items():
                if not isinstance(output, torch.Tensor):
                    continue
                outputs_lists[output_name].append(output.to(input_device))

        outputs = {}
        for output_name, outputs_list in outputs_lists.items():
            try:
                outputs[output_name] = torch.cat(outputs_list).view(image_height, image_width, -1)
            except:
                pass

        return outputs
