"""
Common utilities for hyperbolic geometry operations.

Provides numerical stability functions.
"""

import torch
from typing import Optional


def artanh(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Numerically stable arctanh.

    Args:
        x: Input tensor with values in (-1, 1)
        eps: Small epsilon for numerical stability

    Returns:
        arctanh(x) = 0.5 * log((1 + x) / (1 - x))
    """
    x = torch.clamp(x, min=-1 + eps, max=1 - eps)
    return 0.5 * torch.log((1 + x) / (1 - x))


def arcosh(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Numerically stable arccosh.

    CRITICAL: eps controls gradient magnitude cap.
    - arcosh'(x) = 1/sqrt(x^2 - 1)
    - When x ≈ 1 + eps: gradient ≈ 1/sqrt(2*eps)
    - eps=1e-8 → max_grad ≈ 7071
    - eps=1e-7 → max_grad ≈ 2236 (default)
    - eps=1e-6 → max_grad ≈ 707

    Args:
        x: Input tensor with values >= 1
        eps: Small epsilon for numerical stability (default 1e-7)

    Returns:
        arccosh(x) = log(x + sqrt(x^2 - 1))
    """
    x = torch.clamp(x, min=1.0 + eps)
    return torch.log(x + torch.sqrt(x * x - 1))


def tanh(x: torch.Tensor, clamp: float = 15.0) -> torch.Tensor:
    """
    Numerically stable tanh with clamping to avoid overflow.

    Args:
        x: Input tensor
        clamp: Maximum absolute value before applying tanh

    Returns:
        tanh(x)
    """
    return torch.tanh(torch.clamp(x, min=-clamp, max=clamp))


def clamp_for_stability(
    x: torch.Tensor,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    eps: float = 1e-7
) -> torch.Tensor:
    """
    Clamp values for numerical stability in hyperbolic operations.

    Args:
        x: Input tensor
        min_val: Minimum value (if None, uses -inf)
        max_val: Maximum value (if None, uses inf)
        eps: Epsilon to back off from the boundary

    Returns:
        Clamped tensor
    """
    if min_val is not None:
        x = torch.clamp(x, min=min_val + eps)
    if max_val is not None:
        x = torch.clamp(x, max=max_val - eps)
    return x


def safe_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute norm with numerical stability.

    Args:
        x: Input tensor
        dim: Dimension along which to compute norm
        keepdim: Whether to keep the dimension
        eps: Small epsilon to avoid division by zero

    Returns:
        Norm of x along specified dimension
    """
    return torch.sqrt(torch.sum(x * x, dim=dim, keepdim=keepdim) + eps)
