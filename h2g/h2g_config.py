"""
H2G Configuration

Provides nerfstudio method configurations for H2G.
Uses the Lorentz hyperboloid model.

Two-phase training:
  Phase 1 (h2g-rgb): Train RGB network (nerfacto-based)
  Phase 2 (h2g): Load Phase 1 checkpoint, train grouping field (RGB frozen)
"""

from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.plugins.types import MethodSpecification
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.models.nerfacto import NerfactoModelConfig


from h2g.h2g_datamanager import H2GDataManagerConfig
from h2g.h2g_pixel_sampler import H2GPixelSamplerConfig
from h2g.h2g_sam_model import ImgGroupModelConfig

from .h2g_pipeline import H2GPipelineConfig
from .h2g_model import H2GModelConfig
from .h2g_field import H2GFieldConfig


# =============================================================================
# Phase 1: h2g-rgb (RGB network training, nerfacto-based)
# =============================================================================
h2g_rgb_method = MethodSpecification(
    config=TrainerConfig(
        method_name="h2g-rgb",
        steps_per_eval_image=500,
        steps_per_eval_batch=500,
        steps_per_save=2000,
        steps_per_eval_all_images=25000,
        max_num_iterations=30000,
        mixed_precision=True,
        pipeline=VanillaPipelineConfig(
            datamanager=VanillaDataManagerConfig(
                dataparser=NerfstudioDataParserConfig(train_split_fraction=0.99),
                train_num_rays_per_batch=4096,
                eval_num_rays_per_batch=4096,
            ),
            model=NerfactoModelConfig(
                eval_num_rays_per_chunk=1 << 15,
            ),
        ),
        optimizers={
            "proposal_networks": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=0.0001, max_steps=200000),
            },
            "fields": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=0.0001, max_steps=200000),
            },
            "camera_opt": {
                "optimizer": AdamOptimizerConfig(lr=1e-3, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(lr_final=1e-4, max_steps=5000),
            },
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
        vis="viewer",
    ),
    description="H2G stage 1: RGB field training (nerfacto field, same as GARField)",
)


# =============================================================================
# Phase 2: h2g (Hyperbolic hierarchy learning, load Phase 1 checkpoint)
# =============================================================================
# Loss Structure:
#   L_total = L_angle + λ_compact * L_compact + λ_lca * L_lca + λ_root * L_root
#
h2g_method = MethodSpecification(
    config=TrainerConfig(
        method_name="h2g",
        steps_per_eval_image=100,
        steps_per_eval_batch=100,
        steps_per_save=2000,
        steps_per_eval_all_images=100000,
        save_only_latest_checkpoint=True,
        max_num_iterations=20000,
        mixed_precision=False,
        pipeline=H2GPipelineConfig(
            start_grouping_step=0,

            datamanager=H2GDataManagerConfig(
                dataparser=NerfstudioDataParserConfig(train_split_fraction=0.99),
                train_num_rays_per_batch=4096*2,
                eval_num_rays_per_batch=4096*2,
                pixel_sampler=H2GPixelSamplerConfig(
                    num_rays_per_image=4096*2,
                ),
                img_group_model=ImgGroupModelConfig(
                    model_type="sam_fb",
                    # sam_model_type="vit_h",
                    # sam_model_ckpt="models/sam_vit_h_4b8939.pth",
                    # device="cuda",
                    # sam_kwargs={
                    #     "points_per_side": 32,
                    #     "pred_iou_thresh": 0.90,
                    #     "stability_score_thresh": 0.90,
                    #     "box_nms_thresh": 0.95,
                    # },
                ),
                flatten_threshold=0.18,
            ),
            model=H2GModelConfig(
                freeze_rgb=True,
                instance_field=H2GFieldConfig(
                    n_instance_dims=256,
                    curvature=1.0,
                ),
                # ===== Loss: leaf angle + compact + LCA order + root angle =====
                # L_angle: Angle-based contrastive (cross-entropy)
                angle_temperature=0.22,
                angle_loss_weight=1.0,

                # L_compact: Compactness (pulls rays toward prototype)
                compactness_weight=1.0,
                compactness_margin=0.1,

                # L_lca: Prototype-level LCA ordering for coarse hierarchy
                lca_order_weight=0.05,
                lca_temperature=0.5,
                lca_max_triplets_per_parent=2,  # negatives per positive leaf pair

                # Root-level coarse CE over leaf prototypes
                root_coarse_weight=2.0,
                root_coarse_temperature=0.2,

                # Instance loss weight (overall multiplier)
                instance_loss_weight=0.5,

                use_norm_regularization = True,                                                                                                                                                                                                       
                norm_regularization_weight = 1.0,
                norm_regularization_max_radius = 3.0,

                use_pre_projection_norm_regularization = True,
                pre_projection_norm_regularization_weight = 1.0,
                pre_projection_norm_regularization_max_radius = 3.0,

                # Prototype settings
                prototype_min_points=2,
            ),
        ),
        optimizers={
            "proposal_networks": {
                "optimizer": AdamOptimizerConfig(lr=0.0, eps=1e-15, max_norm=1.0),
                "scheduler": None,
            },
            "fields": {
                "optimizer": AdamOptimizerConfig(lr=0.0, eps=1e-15, max_norm=1.0),
                "scheduler": None,
            },
            "h2g": {
                "optimizer": AdamOptimizerConfig(
                    lr=1e-3, eps=1e-15, weight_decay=1e-6, max_norm=1.0
                ),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=1e-4, max_steps=20000, warmup_steps=1000
                ),
            },
            "camera_opt": {
                "optimizer": AdamOptimizerConfig(lr=0.0, eps=1e-15),
                "scheduler": None,
            },
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
        vis="viewer",
    ),
    description="H2G: leaf angle + compactness + LCA order + root angle",
)
