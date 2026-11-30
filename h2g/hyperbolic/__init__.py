"""
Hyperbolic geometry operations for neural networks.

Uses the Lorentz (Hyperboloid) model.
"""

from .lorentz import (
    LorentzModel,
    lorentz_distance,
    lorentz_logmap_0,
    project_to_lorentz,
    lorentz_to_poincare,
)

from .common import (
    arcosh,
    clamp_for_stability,
    safe_norm,
)

__all__ = [
    # Lorentz model
    "LorentzModel",
    "lorentz_distance",
    "lorentz_logmap_0",
    "project_to_lorentz",
    "lorentz_to_poincare",
    # Common utilities
    "arcosh",
    "clamp_for_stability",
    "safe_norm",
]
