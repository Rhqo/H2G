"""
Lorentz (Hyperboloid) model of hyperbolic space.

The Lorentz model represents hyperbolic space as the upper sheet of a
two-sheeted hyperboloid in Minkowski space R^{d,1}.

Key properties:
- Points satisfy: -x_0^2 + x_1^2 + ... + x_d^2 = -1/c
- Minkowski inner product: <x, y> = -x_0*y_0 + x_1*y_1 + ... + x_d*y_d

ATMG in the comments below refers to "Accept the Modality Gap: An Exploration
in the Hyperbolic Space".
"""

import torch
import torch.nn as nn
from typing import Union
from .common import arcosh, safe_norm


class LorentzModel(nn.Module):
    """
    Lorentz (Hyperboloid) model.

    Args:
        dim: Embedding dimension (d). Points live in R^{d+1}
        c: Curvature parameter (c > 0). Default: 1.0
    """

    def __init__(self, dim: int, c: float = 1.0):
        super().__init__()
        self.dim = dim  # Spatial dimension
        self.ambient_dim = dim + 1  # Including time dimension

        self.register_buffer("c", torch.tensor([c]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project Euclidean points to Lorentz manifold."""
        return project_to_lorentz(x, c=self.c)

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute the Lorentz distance between x and y."""
        return lorentz_distance(x, y, c=self.c)


def minkowski_inner_product(x: torch.Tensor, y: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    """
    Compute Minkowski inner product in Lorentz model.

    Formula: <x, y> = -x_0*y_0 + x_1*y_1 + ... + x_d*y_d

    Args:
        x: Points in Lorentz model, shape (..., d+1)
        y: Points in Lorentz model, shape (..., d+1)
        keepdim: Whether to keep the last dimension

    Returns:
        Inner products, shape (...) or (..., 1) if keepdim
    """
    # Split time and space components
    time_prod = -x[..., 0:1] * y[..., 0:1]
    space_prod = torch.sum(x[..., 1:] * y[..., 1:], dim=-1, keepdim=True)

    inner = time_prod + space_prod

    if not keepdim:
        return inner.squeeze(-1)
    return inner


def lorentz_distance(x: torch.Tensor, y: torch.Tensor, c: Union[float, torch.Tensor] = 1.0, eps: float = 1e-7) -> torch.Tensor:
    """
    Compute Lorentz distance between points x and y.

    Formula: d(x, y) = (1/sqrt(c)) * arcosh(-sqrt(c) * <x, y>)

    where <x, y> is the Minkowski inner product.

    Args:
        x: Points in Lorentz model, shape (..., d+1)
        y: Points in Lorentz model, shape (..., d+1)
        c: Curvature parameter
        eps: Epsilon for numerical stability (default 1e-7)
             CRITICAL: Controls gradient magnitude cap via arcosh derivative.
             - eps=1e-8 → max_grad ≈ 7071
             - eps=1e-7 → max_grad ≈ 2236 (default)
             - eps=1e-6 → max_grad ≈ 707
             Trade-off: Larger eps → minimum distance bounded at arcosh(1+eps)
             arcosh(1.0000001) ≈ 0.00045.

    Returns:
        Distances, shape (...)
    """
    if isinstance(c, torch.Tensor):
        sqrt_c = torch.sqrt(c)
    else:
        sqrt_c = torch.sqrt(torch.tensor(c, device=x.device))

    # Compute Minkowski inner product
    inner = minkowski_inner_product(x, y, keepdim=True)

    # Argument to arcosh: -sqrt(c) * <x, y>
    # Should be >= 1 for valid points on hyperboloid
    arg = -sqrt_c * inner
    arg = torch.clamp(arg, min=1.0 + eps)

    # Distance
    dist = (1.0 / sqrt_c) * arcosh(arg, eps=eps)

    return dist.squeeze(-1)


def lorentz_logmap_0(x: torch.Tensor, c: Union[float, torch.Tensor] = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """
    Logarithmic map at the origin of Lorentz model.

    Maps points on the hyperboloid to tangent vectors at origin.

    Args:
        x: Points on Lorentz hyperboloid, shape (..., d+1)
        c: Curvature parameter
        eps: Epsilon for numerical stability

    Returns:
        Tangent vectors at origin, shape (..., d)
    """
    if isinstance(c, torch.Tensor):
        sqrt_c = torch.sqrt(c)
    else:
        sqrt_c = torch.sqrt(torch.tensor(c, device=x.device))

    # Split time and space components
    x_time = x[..., 0:1]  # (..., 1)
    x_space = x[..., 1:]  # (..., d)

    # Compute the distance from origin
    # Origin is [1/sqrt(c), 0, ..., 0]
    origin = torch.zeros_like(x)
    origin[..., 0] = 1.0 / sqrt_c

    # Minkowski inner product with origin
    inner = minkowski_inner_product(x, origin, keepdim=True)
    arg = -sqrt_c * inner
    arg = torch.clamp(arg, min=1.0 + eps)
    dist = arcosh(arg, eps=eps)

    # Compute scale factor
    # scale = dist / ||x_space||
    space_norm = safe_norm(x_space, dim=-1, keepdim=True, eps=eps)
    scale = dist / (space_norm + eps)

    # Tangent vector
    v = scale * x_space

    return v


def project_to_lorentz(x: torch.Tensor, c: Union[float, torch.Tensor] = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """
    Project Euclidean vectors to Lorentz hyperboloid.

    Projects d-dimensional vectors to the (d+1)-dimensional hyperboloid
    satisfying -x_0^2 + ||x_space||^2 = -1/c.

    Args:
        x: Euclidean vectors, shape (..., d)
        c: Curvature parameter
        eps: Epsilon for numerical stability

    Returns:
        Points on Lorentz hyperboloid, shape (..., d+1)
    """
    if isinstance(c, torch.Tensor):
        c_val = c
    else:
        c_val = c

    # Compute spatial norm squared
    x_norm_sq = torch.sum(x * x, dim=-1, keepdim=True)

    # Time component: sqrt(1/c + ||x||^2)
    time_comp = torch.sqrt(1.0 / c_val + x_norm_sq + eps)

    # Space components: keep as is
    space_comp = x

    # Concatenate [time, space]
    result = torch.cat([time_comp, space_comp], dim=-1)

    return result


def lorentz_to_poincare(x: torch.Tensor, c: Union[float, torch.Tensor] = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """
    Convert from Lorentz coordinates to Poincaré ball coordinates.

    Args:
        x: Points on Lorentz hyperboloid, shape (..., d+1)
        c: Curvature parameter
        eps: Epsilon for numerical stability

    Returns:
        Points in Poincaré ball, shape (..., d)
    """
    if isinstance(c, torch.Tensor):
        sqrt_c = torch.sqrt(c)
    else:
        sqrt_c = torch.sqrt(torch.tensor(c, device=x.device))

    # Split components
    x_time = x[..., 0:1]
    x_space = x[..., 1:]

    # Project to Poincaré ball
    # Formula: x_space / (sqrt(c) * (x_time + 1/sqrt(c)))
    denominator = sqrt_c * (x_time + 1.0 / sqrt_c)
    denominator = torch.clamp(denominator, min=eps)

    poincare = x_space / denominator

    return poincare


def lorentz_to_klein(
    x: torch.Tensor,
    c: Union[float, torch.Tensor] = 1.0,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Project Lorentz hyperboloid point to Klein ball coordinates.

    Based on ATMG Eq. 5: k = x_space / x_time

    Args:
        x: Lorentz vectors, shape (..., D+1) where x[..., 0] is time component
        c: Positive scalar denoting negative hyperboloid curvature
        eps: Small float for numerical stability

    Returns:
        Klein coordinates, shape (..., D)
    """
    # Extract time and space components
    x_time = x[..., 0:1]  # (..., 1)
    x_space = x[..., 1:]  # (..., D)

    # Project: k = x_space / x_time
    klein = x_space / (x_time + eps)

    return klein


# -----------------------------------------------------------------------------
# Pairwise LCA depth: reference implementation, not called during training.
#
# The two functions below write out the LCA depth formula for all pairs at once,
# as a dense (N, N) matrix. They are kept here so that the formula sits next to
# the other Lorentz operations. Training does not call them: the LCA ordering
# loss (`prototype_lca_order_loss` in h2g/h2g_loss.py) evaluates the same
# formula in `lca_depth_lorentz_pairs`, vectorized over the sampled triplet
# pairs only, because the dense matrix runs out of memory on scenes with many
# SAM masks.
# -----------------------------------------------------------------------------
def pairwise_lca_depth_klein(
    k: torch.Tensor,
    c: Union[float, torch.Tensor] = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute pairwise hyperbolic LCA depths from Klein coordinates.

    In the Klein model, geodesics are straight line segments. For each pair
    (k_i, k_j), the pairwise LCA surrogate is defined as the point on the
    segment connecting them that is closest to the origin. This function returns
    the hyperbolic distance from the origin to that point.

    Args:
        k: Klein coordinates, shape (N, D)
        c: Positive scalar denoting negative hyperboloid curvature
        eps: Numerical stability

    Returns:
        Tensor of shape (N, N) containing pairwise LCA depths.
    """
    if isinstance(c, torch.Tensor):
        c_val = c.item() if c.numel() == 1 else c
    else:
        c_val = c

    start = k.unsqueeze(1)  # (N, 1, D)
    end = k.unsqueeze(0)    # (1, N, D)
    seg = end - start       # (N, N, D)
    seg_norm_sq = torch.sum(seg * seg, dim=-1, keepdim=True)  # (N, N, 1)

    # Orthogonal projection of the origin onto each segment, clamped to [0, 1].
    numer = -torch.sum(start * seg, dim=-1, keepdim=True)  # (N, N, 1)
    t = numer / seg_norm_sq.clamp(min=eps)
    t = torch.where(seg_norm_sq > eps, t, torch.zeros_like(t))
    t = t.clamp(0.0, 1.0)

    lca_klein = start + t * seg  # (N, N, D)
    lca_norm_sq = torch.sum(lca_klein * lca_klein, dim=-1)  # (N, N)
    lca_norm_sq = lca_norm_sq.clamp(min=0.0, max=1.0 - eps)

    sqrt_c = c_val ** 0.5
    arg = 1.0 / torch.sqrt((1.0 - lca_norm_sq).clamp(min=eps))
    depth = torch.acosh(arg.clamp(min=1.0 + eps)) / sqrt_c
    return depth


def pairwise_lca_depth_lorentz(
    x: torch.Tensor,
    c: Union[float, torch.Tensor] = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute pairwise hyperbolic LCA depths from Lorentz coordinates.

    Args:
        x: Lorentz coordinates, shape (N, D+1)
        c: Positive scalar denoting negative hyperboloid curvature
        eps: Numerical stability

    Returns:
        Tensor of shape (N, N) containing pairwise LCA depths.
    """
    klein = lorentz_to_klein(x, c=c, eps=eps)
    return pairwise_lca_depth_klein(klein, c=c, eps=eps)


def klein_to_lorentz(
    k: torch.Tensor,
    c: Union[float, torch.Tensor] = 1.0,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Project Klein ball coordinates to Lorentz hyperboloid.

    Based on ATMG Eq. 5: x = (1, k) / sqrt(c(1 - ||k||²))

    Args:
        k: Klein coordinates, shape (..., D)
        c: Positive scalar denoting negative hyperboloid curvature
        eps: Small float for numerical stability

    Returns:
        Lorentz vectors, shape (..., D+1)
    """
    if isinstance(c, torch.Tensor):
        c_val = c.item() if c.numel() == 1 else c
    else:
        c_val = c

    # Compute ||k||²
    k_norm_sq = torch.sum(k ** 2, dim=-1, keepdim=True)  # (..., 1)

    # Denominator: sqrt(c(1 - ||k||²))
    # Clamp to avoid division by zero or negative sqrt
    denom = torch.sqrt(c_val * torch.clamp(1.0 - k_norm_sq, min=eps))  # (..., 1)

    # Time component: 1 / denom
    x_time = 1.0 / denom  # (..., 1)

    # Space component: k / denom
    x_space = k / denom  # (..., D)

    # Concatenate: (time, space)
    x = torch.cat([x_time, x_space], dim=-1)  # (..., D+1)

    return x


def lorentz_space_norm(
    x: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Compute the norm of the space components of Lorentz vectors.

    For a point produced by project_to_lorentz(z), this equals the Euclidean
    norm ||z|| before projection.

    Args:
        x: Lorentz vectors, shape (..., D+1) where x[..., 0] is time component
        eps: Small float for numerical stability

    Returns:
        Space norms, shape (...)
    """
    x_space = x[..., 1:]  # (..., D)
    return torch.norm(x_space, dim=-1)


def pairwise_oxy_angle(
    x: torch.Tensor,
    y: torch.Tensor,
    c: Union[float, torch.Tensor] = 1.0,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Compute pairwise exterior angles at x in hyperbolic triangle Oxy.

    Given N vectors x and M vectors y, compute an (N, M) matrix of angles
    where element (i, j) is the angle at x[i] in triangle O-x[i]-y[j].

    Implements the exterior angle of Desai et al., "Hyperbolic Image-Text
    Representations" (ICML 2023), Eq. (11), for all pairs:

        ext(x, y) = arccos( (y_time + x_time * c<x, y>_L)
                            / (||x_space|| * sqrt((c<x, y>_L)^2 - 1)) )

    with the Lorentzian inner product <x, y>_L = <x_space, y_space> - x_time * y_time
    (Eq. 1) and the time component x_time = sqrt(1/c + ||x_space||^2) (Eq. 3).

    This is used for angle-based contrastive loss where the angle encodes
    similarity (small angle = similar).

    Args:
        x: Space components of Lorentz vectors, shape (N, D)
        y: Space components of Lorentz vectors, shape (M, D)
        c: Positive scalar denoting negative hyperboloid curvature
        eps: Small float for numerical stability

    Returns:
        Tensor of shape (N, M) giving angles in (0, π)
    """
    curv = c.item() if isinstance(c, torch.Tensor) and c.numel() == 1 else c

    # Time components on the hyperboloid, recovered from the space components (Eq. 3)
    x_sq = torch.sum(x**2, dim=-1)  # (N,)
    y_sq = torch.sum(y**2, dim=-1)  # (M,)
    x_time = torch.sqrt(1.0 / curv + x_sq)  # (N,)
    y_time = torch.sqrt(1.0 / curv + y_sq)  # (M,)

    # c * <x, y>_L for every pair (Eq. 1)
    lorentz_inner = x @ y.t() - x_time[:, None] * y_time[None, :]  # (N, M)
    k = curv * lorentz_inner

    # Argument of the arccos in Eq. 11. The radicand, the division and the
    # arccos domain are guarded with eps.
    numer = y_time[None, :] + x_time[:, None] * k
    denom = torch.sqrt(x_sq)[:, None] * torch.sqrt(torch.clamp(k**2 - 1, min=eps))
    cos_ext = torch.clamp(numer / (denom + eps), min=-1 + eps, max=1 - eps)

    return torch.acos(cos_ext)  # (N, M)


# -----------------------------------------------------------------------------
# Einstein midpoint: reference implementation, not called during training.
#
# The function below writes out the hyperbolic centroid of one set of points. It
# is kept here so that the formula sits next to the other Lorentz operations.
# Training does not call it: h2g/h2g_loss.py computes the same midpoint for all
# masks in one vectorized pass, in `compute_mask_prototypes` (leaf prototypes)
# and in `prototype_root_coarse_ce_loss` (root prototypes).
# -----------------------------------------------------------------------------
def compute_centroid_lorentz(
    features: torch.Tensor,
    c: Union[float, torch.Tensor] = 1.0,
    eps: float = 1e-5
) -> torch.Tensor:
    """
    Compute Einstein midpoint (centroid) of points on the Lorentz hyperboloid.

    Based on ATMG Eq. 6:
    1. Convert all points to Klein coordinates
    2. Compute weighted average in Klein space (with Lorentz factors as weights)
    3. Convert result back to Lorentz coordinates

    Args:
        features: Lorentz vectors, shape (N, D+1) or (..., N, D+1)
        c: Positive scalar denoting negative hyperboloid curvature
        eps: Small float for numerical stability

    Returns:
        Centroid in Lorentz coordinates, shape (D+1,) or (..., D+1)
    """
    if isinstance(c, torch.Tensor):
        c_val = c.item() if c.numel() == 1 else c
    else:
        c_val = c

    # Convert to Klein coordinates
    klein_coords = lorentz_to_klein(features, c=c_val, eps=eps)  # (N, D) or (..., N, D)

    # Compute Lorentz factors: γ_j = 1 / sqrt(1 - c||k_j||²)
    klein_norm_sq = torch.sum(klein_coords ** 2, dim=-1, keepdim=True)  # (N, 1) or (..., N, 1)
    lorentz_factors = 1.0 / torch.sqrt(
        torch.clamp(1.0 - c_val * klein_norm_sq, min=eps)
    )  # (N, 1) or (..., N, 1)

    # Weighted average in Klein space
    # numerator = Σ γ_j * k_j
    numerator = torch.sum(lorentz_factors * klein_coords, dim=-2, keepdim=False)  # (D,) or (..., D)

    # denominator = Σ γ_j
    denominator = torch.sum(lorentz_factors, dim=-2, keepdim=False)  # (1,) or (..., 1)

    # Average: k_avg = numerator / denominator
    klein_centroid = numerator / (denominator + eps)  # (D,) or (..., D)

    # Convert back to Lorentz
    lorentz_centroid = klein_to_lorentz(klein_centroid, c=c_val, eps=eps)  # (D+1,) or (..., D+1)

    return lorentz_centroid
