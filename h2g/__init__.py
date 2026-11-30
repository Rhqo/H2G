"""
H2G: Hierarchy-Aware Hyperbolic Grouping

Uses hyperbolic geometry to represent hierarchical grouping structures
without explicit scale conditioning.

Key features:
- Lorentz hyperboloid model
- Angle-based hyperbolic hierarchy losses
- Compatible with nerfstudio framework

Usage:
    # Train the grouping field on top of a stage 1 RGB checkpoint
    python ns-train-fix.py h2g --data path/to/data --load-checkpoint path/to/phase1.ckpt
"""

__version__ = "0.1.0"

from .h2g_field import H2GField, H2GFieldConfig
from .h2g_model import H2GModel, H2GModelConfig
from .h2g_pipeline import H2GPipeline, H2GPipelineConfig
from .h2g_datamanager import H2GDataManager, H2GDataManagerConfig
from .h2g_loss import compute_hierarchy_loss

# Base components
from .h2g_sam_model import ImgGroupModel, ImgGroupModelConfig
from .h2g_pixel_sampler import H2GPixelSampler, H2GPixelSamplerConfig
from .h2g_feature_renderer import FeatureRenderer

__all__ = [
    # Main hyperbolic components
    "H2GField",
    "H2GFieldConfig",
    "H2GModel",
    "H2GModelConfig",
    "H2GPipeline",
    "H2GPipelineConfig",
    "H2GDataManager",
    "H2GDataManagerConfig",
    # Loss functions
    "compute_hierarchy_loss",
    # Base components
    "ImgGroupModel",
    "ImgGroupModelConfig",
    "H2GPixelSampler",
    "H2GPixelSamplerConfig",
    "FeatureRenderer",
]
