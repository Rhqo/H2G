"""
Hyperbolic hierarchy losses for H2G.

Prototype computation and the angle, compactness, LCA-order and root-coarse
losses used by the h2g method.
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Union

from h2g.hyperbolic.lorentz import (
    pairwise_oxy_angle,
    lorentz_to_klein,
    klein_to_lorentz,
)


def _build_target_proto_indices(
    labels: torch.Tensor,
    label_to_proto: Dict[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Map each ray label to its prototype index; invalid/missing labels map to -1."""
    labels_long = labels.long()
    target_proto_idx = torch.full(
        labels_long.shape, -1, dtype=torch.long, device=device
    )

    if not label_to_proto or labels_long.numel() == 0:
        return target_proto_idx

    valid_label_mask = labels_long >= 0
    if not valid_label_mask.any():
        return target_proto_idx

    proto_items = [
        (int(mask_id), int(proto_idx))
        for mask_id, proto_idx in label_to_proto.items()
    ]
    proto_items = [(mask_id, proto_idx) for mask_id, proto_idx in proto_items if mask_id >= 0]
    if not proto_items:
        return target_proto_idx

    max_key = max(mask_id for mask_id, _ in proto_items)
    max_label = int(labels_long[valid_label_mask].max().item())
    lookup_size = max(max_key, max_label) + 1
    lookup = torch.full((lookup_size,), -1, dtype=torch.long, device=device)

    key_tensor = torch.tensor(
        [mask_id for mask_id, _ in proto_items], dtype=torch.long, device=device
    )
    value_tensor = torch.tensor(
        [proto_idx for _, proto_idx in proto_items], dtype=torch.long, device=device
    )
    lookup[key_tensor] = value_tensor

    safe_labels = labels_long.clamp(0, lookup_size - 1)
    target_proto_idx[valid_label_mask] = lookup[safe_labels[valid_label_mask]]
    return target_proto_idx


def compute_mask_prototypes(
    features: torch.Tensor,
    labels: torch.Tensor,
    c: Union[float, torch.Tensor] = 1.0,
    min_points: int = 2,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, int]]:
    """
    Compute prototype (centroid) for each mask as the Einstein midpoint
    (hyperbolic centroid) of its rays.

    Args:
        features: (N, d+1) Lorentz features
        labels: (N,) mask IDs for each ray (-1 = invalid)
        c: Curvature parameter
        min_points: Minimum number of points required to compute prototype
        eps: Numerical stability

    Returns:
        prototypes: (C, d+1) prototype for each valid mask
        proto_labels: (C,) mask IDs corresponding to each prototype
        label_to_proto: Dict mapping mask_id -> prototype index
    """
    device = features.device

    labels_long = labels.long()

    # Get unique valid labels with counts
    valid_mask = labels_long >= 0
    valid_labels = labels_long[valid_mask]

    if valid_labels.numel() == 0:
        # No valid labels
        return (
            torch.zeros((0, features.shape[1]), device=device),
            torch.zeros((0,), dtype=torch.long, device=device),
            {}
        )

    unique_all, inverse_all, counts_all = torch.unique(
        valid_labels, return_inverse=True, return_counts=True
    )

    # Filter by min_points
    valid_clusters = counts_all >= min_points
    unique_labels = unique_all[valid_clusters]

    if unique_labels.numel() == 0:
        return (
            torch.zeros((0, features.shape[1]), device=device),
            torch.zeros((0,), dtype=torch.long, device=device),
            {}
        )

    # Scatter per-ray features into mask centroids without building an N x C
    # membership matrix. This is important for SAM-heavy scenes.
    valid_features_all = features[valid_mask]
    cluster_remap = torch.full(
        (unique_all.shape[0],), -1, dtype=torch.long, device=device
    )
    cluster_remap[valid_clusters] = torch.arange(
        unique_labels.shape[0], device=device, dtype=torch.long
    )
    valid_point_mask = valid_clusters[inverse_all]
    valid_features = valid_features_all[valid_point_mask]
    inverse = cluster_remap[inverse_all[valid_point_mask]]
    num_clusters = unique_labels.shape[0]

    klein = lorentz_to_klein(valid_features, c=c, eps=eps)
    x_time = valid_features[..., 0:1]
    x_space = valid_features[..., 1:]
    kn_sq = (x_space / x_time.clamp(min=eps)).pow(2).sum(-1, keepdim=True)
    gamma = 1.0 / torch.sqrt(torch.clamp(1.0 - kn_sq, min=eps))

    weighted = klein * gamma
    weighted_sums = torch.zeros(
        (num_clusters, klein.shape[1]), device=device, dtype=klein.dtype
    )
    gamma_sums = torch.zeros(
        (num_clusters, 1), device=device, dtype=gamma.dtype
    )
    weighted_sums.index_add_(0, inverse, weighted)
    gamma_sums.index_add_(0, inverse, gamma)
    klein_centroids = weighted_sums / gamma_sums.clamp(min=eps)
    prototypes = klein_to_lorentz(klein_centroids, c=c, eps=eps)

    proto_labels = unique_labels.long()  # (C,)
    label_to_proto = {int(mask_id.item()): idx for idx, mask_id in enumerate(proto_labels)}

    return prototypes, proto_labels, label_to_proto


# =============================================================================
# Hyperbolic Hierarchy Learning (Angle + Compactness + LCA order + Root coarse)
# =============================================================================


def angle_contrastive_loss(
    ray_features: torch.Tensor,
    proto_features: torch.Tensor,
    labels: torch.Tensor,
    proto_labels: torch.Tensor,
    label_to_proto: Dict[int, int],
    c: Union[float, torch.Tensor],
    temperature: float = 0.07,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Leaf-only angle-based contrastive loss.

    Uses the exterior angle at the prototype in the hyperbolic triangle O-proto-ray
    to measure similarity. Smaller angle = more similar.

    L_angle = CrossEntropy(-angles/temperature)

    Args:
        ray_features: (N, D+1) Lorentz features for rays
        proto_features: (C, D+1) Lorentz features for prototypes
        labels: (N,) mask IDs for each ray (-1 = invalid)
        proto_labels: (C,) mask IDs for each prototype
        label_to_proto: Dict mapping mask_id -> prototype index
        c: Hyperbolic curvature
        temperature: Temperature for softmax (lower = sharper)
        eps: Numerical stability

    Returns:
        loss: Scalar angle contrastive loss
        stats: Dictionary of statistics
    """
    device = ray_features.device
    N = ray_features.shape[0]
    C = proto_features.shape[0]

    # Handle edge case
    if C == 0 or N == 0:
        zero_loss = ray_features.new_zeros(1).squeeze()
        stats = {
            "angle/loss": 0.0,
            "angle/mean_pos_angle": 0.0,
            "angle/mean_neg_angle": 0.0,
        }
        return zero_loss, stats

    # Extract space components (exclude time component)
    ray_space = ray_features[..., 1:]  # (N, D)
    proto_space = proto_features[..., 1:]  # (C, D)

    # Compute pairwise angles: (N, C)
    # angles[i, j] = angle at proto[j] in triangle O-proto[j]-ray[i]
    # Note: We compute angle at PROTO, so it's pairwise_oxy_angle(proto, ray)
    angles = pairwise_oxy_angle(proto_space, ray_space, c=c, eps=eps).t()  # (N, C)

    # Convert to logits (negative angle / temperature)
    logits = -angles / temperature

    # Build positive mask: (N, C) where True = ray belongs to its leaf prototype.
    labels_long = labels.long()
    valid_mask = labels_long >= 0
    target_proto_idx = _build_target_proto_indices(labels, label_to_proto, device)

    positive_mask = torch.zeros((N, C), dtype=torch.bool, device=device)
    valid_rays = valid_mask & (target_proto_idx != -1)
    if valid_rays.any():
        ray_indices = torch.where(valid_rays)[0]
        positive_mask[ray_indices, target_proto_idx[valid_rays]] = True

    # Compute cross-entropy loss for valid rays
    # Target: index of positive prototype for each ray
    targets = target_proto_idx[valid_rays]  # (num_valid,)
    valid_logits = logits[valid_rays]  # (num_valid, C)

    if len(targets) == 0:
        zero_loss = ray_features.new_zeros(1).squeeze()
        stats = {
            "angle/loss": 0.0,
            "angle/mean_pos_angle": 0.0,
            "angle/mean_neg_angle": 0.0,
        }
        return zero_loss, stats

    loss = F.cross_entropy(valid_logits, targets, reduction='mean')

    # Statistics
    with torch.no_grad():
        pos_angles = angles[positive_mask]
        neg_mask = ~positive_mask & valid_mask.unsqueeze(1).expand(-1, C)
        neg_angles = angles[neg_mask]

        stats = {
            "angle/loss": loss.item(),
            "angle/mean_pos_angle": pos_angles.mean().item() if len(pos_angles) > 0 else 0.0,
            "angle/mean_neg_angle": neg_angles.mean().item() if len(neg_angles) > 0 else 0.0,
            "angle/num_valid_rays": len(targets),
        }

    return loss, stats


def compactness_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
    proto_labels: torch.Tensor,
    label_to_proto: Dict[int, int],
    distance_fn: callable,
    c: Union[float, torch.Tensor],
    margin: float = 0.05,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Margin Compactness Loss: keep rays within a radius of their own prototype.

    Each ray is penalized only when its distance to the leaf prototype exceeds
    ``margin``.

    Args:
        features: (N, D+1) Lorentz features for rays
        labels: (N,) mask IDs for each ray (-1 = invalid)
        prototypes: (C, D+1) Lorentz prototypes
        proto_labels: (C,) mask IDs for prototypes
        label_to_proto: Dict mapping mask_id -> prototype index
        distance_fn: Function to compute hyperbolic distance
        c: Hyperbolic curvature
        margin: Allowed radius around each prototype
        eps: Numerical stability

    Returns:
        loss: Scalar compactness loss
        stats: Dictionary of statistics
    """
    device = features.device
    N = features.shape[0]
    C = prototypes.shape[0]

    # Handle edge case
    if C == 0 or N == 0:
        zero_loss = features.new_zeros(1).squeeze() if features.numel() > 0 else torch.tensor(0.0)
        stats = {
            "compact/loss": 0.0,
            "compact/mean_distance": 0.0,
            "compact/max_distance": 0.0,
            "compact/std_distance": 0.0,
            "compact/margin": float(margin),
            "compact/active_ratio": 0.0,
            "compact/mean_violation": 0.0,
        }
        return zero_loss, stats

    # Build mapping from ray to prototype index without a per-ray Python loop.
    proto_indices = _build_target_proto_indices(labels, label_to_proto, device)
    valid_mask = proto_indices >= 0

    if not valid_mask.any():
        zero_loss = features.new_zeros(1).squeeze()
        stats = {
            "compact/loss": 0.0,
            "compact/mean_distance": 0.0,
            "compact/max_distance": 0.0,
            "compact/std_distance": 0.0,
            "compact/margin": float(margin),
            "compact/active_ratio": 0.0,
            "compact/mean_violation": 0.0,
        }
        return zero_loss, stats

    # Get valid rays only
    valid_features = features[valid_mask]  # (N_valid, D+1)
    valid_proto_indices = proto_indices[valid_mask]  # (N_valid,)

    # Get each ray's prototype
    ray_prototypes = prototypes[valid_proto_indices]  # (N_valid, D+1)

    # Compute Lorentz distance between each ray and its prototype.
    distances = distance_fn(valid_features, ray_prototypes)  # (N_valid,)
    violations = F.relu(distances - margin)
    loss = (violations ** 2).mean()

    # Statistics
    with torch.no_grad():
        active_mask = distances > margin
        stats = {
            "compact/loss": loss.item(),
            "compact/mean_distance": distances.mean().item(),
            "compact/max_distance": distances.max().item(),
            "compact/std_distance": distances.std().item() if len(distances) > 1 else 0.0,
            "compact/margin": float(margin),
            "compact/active_ratio": active_mask.float().mean().item(),
            "compact/mean_violation": violations.mean().item(),
            "compact/num_valid_rays": valid_mask.sum().item(),
        }

    return loss, stats


def sample_prototype_lca_triplets(
    proto_labels: torch.Tensor,
    mask_parent_per_mask: Optional[torch.Tensor],
    max_triplets_per_parent: int = 4,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Sample prototype triplets (i, j, k) with target relation {i, j | k}.

    Triplets are sampled per internal split node:
    - Restrict anchors to true leaf prototypes currently present in the batch.
    - For each internal split node, pick i, j from the same child branch.
    - Pick k from a different child branch under that split node.
    - This works with leaf-only prototypes; internal tree nodes are used only as
      metadata from ``mask_parent_per_mask``.

    Args:
        proto_labels: (C,) mask IDs for currently present prototypes
        mask_parent_per_mask: (num_masks,) parent id per mask, -1 for root
        max_triplets_per_parent: max negatives sampled per positive pair. Use
            <= 0 to include all sibling-branch negatives.

    Returns:
        Tuple of index tensors (i_idx, j_idx, k_idx), each shape (T,)
        or None if no valid triplets are available.
    """
    if mask_parent_per_mask is None or proto_labels.numel() == 0:
        return None

    parent_list = [int(pid) for pid in mask_parent_per_mask.detach().cpu().tolist()]
    num_nodes = len(parent_list)
    label_to_idx = {
        int(mid.item()): idx
        for idx, mid in enumerate(proto_labels)
        if 0 <= int(mid.item()) < num_nodes
    }
    if not label_to_idx:
        return None

    children_map: Dict[int, List[int]] = {}
    for child_id, parent_id in enumerate(parent_list):
        if parent_id >= 0:
            children_map.setdefault(parent_id, []).append(child_id)

    present_leaf_labels = {
        label for label in label_to_idx.keys()
        if label not in children_map
    }
    if len(present_leaf_labels) < 3:
        return None

    descendant_cache: Dict[int, List[int]] = {}

    def _present_leaf_descendants(node_id: int) -> List[int]:
        if node_id in descendant_cache:
            return descendant_cache[node_id]
        if node_id in present_leaf_labels:
            descendant_cache[node_id] = [node_id]
            return descendant_cache[node_id]

        leaves: List[int] = []
        for child_id in children_map.get(node_id, []):
            leaves.extend(_present_leaf_descendants(child_id))
        leaves = sorted(set(leaves))
        descendant_cache[node_id] = leaves
        return leaves

    triplets: List[Tuple[int, int, int]] = []

    for child_ids in children_map.values():
        branch_leaf_groups = [
            _present_leaf_descendants(child_id)
            for child_id in child_ids
        ]
        branch_leaf_groups = [group for group in branch_leaf_groups if group]
        if len(branch_leaf_groups) < 2:
            continue

        for group_idx, pos_leaf_ids in enumerate(branch_leaf_groups):
            if len(pos_leaf_ids) < 2:
                continue

            neg_candidates = [
                leaf_id
                for other_idx, other_group in enumerate(branch_leaf_groups)
                if other_idx != group_idx
                for leaf_id in other_group
            ]
            if not neg_candidates:
                continue

            n_child = len(pos_leaf_ids)
            for a in range(n_child):
                for b in range(a + 1, n_child):
                    i_label = pos_leaf_ids[a]
                    j_label = pos_leaf_ids[b]
                    pair_neg_candidates = neg_candidates
                    if max_triplets_per_parent > 0:
                        pair_neg_candidates = pair_neg_candidates[:max_triplets_per_parent]

                    for k_label in pair_neg_candidates:
                        triplets.append(
                            (
                                label_to_idx[i_label],
                                label_to_idx[j_label],
                                label_to_idx[k_label],
                            )
                        )

    if not triplets:
        return None

    idx_i, idx_j, idx_k = zip(*triplets)
    device = proto_labels.device
    return (
        torch.tensor(idx_i, device=device, dtype=torch.long),
        torch.tensor(idx_j, device=device, dtype=torch.long),
        torch.tensor(idx_k, device=device, dtype=torch.long),
    )


def lca_depth_lorentz_pairs(
    x: torch.Tensor,
    y: torch.Tensor,
    c: Union[float, torch.Tensor],
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute LCA depth only for provided prototype pairs."""
    if isinstance(c, torch.Tensor):
        c_val = c.item() if c.numel() == 1 else c
    else:
        c_val = c

    kx = lorentz_to_klein(x, c=c, eps=eps)
    ky = lorentz_to_klein(y, c=c, eps=eps)
    seg = ky - kx
    seg_norm_sq = torch.sum(seg * seg, dim=-1, keepdim=True)

    numer = -torch.sum(kx * seg, dim=-1, keepdim=True)
    t = numer / seg_norm_sq.clamp(min=eps)
    t = torch.where(seg_norm_sq > eps, t, torch.zeros_like(t))
    t = t.clamp(0.0, 1.0)

    lca_klein = kx + t * seg
    lca_norm_sq = torch.sum(lca_klein * lca_klein, dim=-1)
    lca_norm_sq = lca_norm_sq.clamp(min=0.0, max=1.0 - eps)

    sqrt_c = c_val ** 0.5
    arg = 1.0 / torch.sqrt((1.0 - lca_norm_sq).clamp(min=eps))
    return torch.acosh(arg.clamp(min=1.0 + eps)) / sqrt_c


def prototype_lca_order_loss(
    prototypes: torch.Tensor,
    proto_labels: torch.Tensor,
    mask_parent_per_mask: Optional[torch.Tensor],
    c: Union[float, torch.Tensor],
    temperature: float = 0.2,
    max_triplets_per_parent: int = 4,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Prototype-level LCA ordering loss for coarse hierarchy consistency.

    For a sampled triplet (i, j, k) with target relation {i, j | k}, enforce
    that the LCA depth d_o(i∨j) is deeper than d_o(i∨k) and d_o(j∨k) using a
    softmax ranking objective inspired by HypHC.
    """
    zero = prototypes.new_zeros(1).squeeze()
    zero_stats = {
        "lca/loss": 0.0,
        "lca/num_triplets": 0,
        "lca/mean_pos_depth": 0.0,
        "lca/mean_neg_depth": 0.0,
        "lca/order_accuracy": 0.0,
    }

    if prototypes.shape[0] < 3 or mask_parent_per_mask is None:
        return zero, zero_stats

    triplets = sample_prototype_lca_triplets(
        proto_labels=proto_labels,
        mask_parent_per_mask=mask_parent_per_mask,
        max_triplets_per_parent=max_triplets_per_parent,
    )
    if triplets is None:
        return zero, zero_stats

    idx_i, idx_j, idx_k = triplets

    # Compute only the sampled triplet pairs. The dense C x C x D LCA tensor is
    # unnecessary here and can OOM on SAM-heavy scenes.
    d_ij = lca_depth_lorentz_pairs(prototypes[idx_i], prototypes[idx_j], c=c, eps=eps)
    d_ik = lca_depth_lorentz_pairs(prototypes[idx_i], prototypes[idx_k], c=c, eps=eps)
    d_jk = lca_depth_lorentz_pairs(prototypes[idx_j], prototypes[idx_k], c=c, eps=eps)

    logits = torch.stack([d_ij, d_ik, d_jk], dim=1) / max(temperature, eps)
    targets = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.long)
    loss = F.cross_entropy(logits, targets, reduction="mean")

    with torch.no_grad():
        neg_depth = torch.cat([d_ik, d_jk], dim=0)
        pred = logits.argmax(dim=1)
        stats = {
            "lca/loss": loss.item(),
            "lca/num_triplets": int(logits.shape[0]),
            "lca/mean_pos_depth": d_ij.mean().item(),
            "lca/mean_neg_depth": neg_depth.mean().item() if neg_depth.numel() > 0 else 0.0,
            "lca/order_accuracy": (pred == 0).float().mean().item(),
        }

    return loss, stats


def prototype_root_coarse_ce_loss(
    features: torch.Tensor,
    prototypes: torch.Tensor,
    proto_labels: torch.Tensor,
    labels: torch.Tensor,
    mask_parent_per_mask: Optional[torch.Tensor],
    c: Union[float, torch.Tensor],
    temperature: float = 0.23,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Root-level coarse classification over leaf prototypes.

    Each leaf prototype is classified against root/object prototypes built from
    all rays whose leaf labels descend from the same root.
    """
    zero = prototypes.new_zeros(1).squeeze()
    zero_stats = {
        "root_coarse/loss": 0.0,
        "root_coarse/num_leaf_protos": 0,
        "root_coarse/num_roots": 0,
        "root_coarse/mean_pos_angle": 0.0,
        "root_coarse/mean_neg_angle": 0.0,
        "root_coarse/accuracy": 0.0,
    }

    if (
        features.shape[0] == 0
        or
        prototypes.shape[0] == 0
        or proto_labels.numel() == 0
        or labels.numel() == 0
        or mask_parent_per_mask is None
    ):
        return zero, zero_stats

    # Compute root id for each mask once. This avoids per-ray parent traversal.
    parent_list = mask_parent_per_mask.detach().cpu().tolist()
    root_lookup_list: List[int] = []
    for mask_id in range(len(parent_list)):
        cur = mask_id
        visited = set()
        root_id = -1
        while 0 <= cur < len(parent_list) and cur not in visited:
            visited.add(cur)
            parent = int(parent_list[cur])
            if parent < 0:
                root_id = cur
                break
            cur = parent
        root_lookup_list.append(root_id)

    root_lookup = torch.tensor(root_lookup_list, device=labels.device, dtype=torch.long)

    valid_ray_mask = labels >= 0
    if not valid_ray_mask.any():
        return zero, zero_stats

    valid_ray_labels = labels[valid_ray_mask].long()
    valid_ray_labels = valid_ray_labels.clamp(0, len(root_lookup) - 1)
    ray_root_ids = root_lookup[valid_ray_labels]
    valid_root_ray_mask = ray_root_ids >= 0
    if not valid_root_ray_mask.any():
        return zero, zero_stats

    ray_features = features[valid_ray_mask][valid_root_ray_mask]
    ray_root_ids = ray_root_ids[valid_root_ray_mask]

    # Treat only prototypes that correspond to leaf masks observed in this batch.
    leaf_labels = labels[labels >= 0].unique()
    proto_is_leaf = (proto_labels.unsqueeze(1) == leaf_labels.unsqueeze(0)).any(dim=1)
    if not proto_is_leaf.any() or proto_is_leaf.sum().item() < 2:
        return zero, zero_stats

    leaf_proto_idx_t = torch.where(proto_is_leaf)[0]
    proto_mask_ids = proto_labels[leaf_proto_idx_t].long().clamp(0, len(root_lookup) - 1)
    proto_root_ids = root_lookup[proto_mask_ids]
    valid_proto_root_mask = proto_root_ids >= 0
    if not valid_proto_root_mask.any() or valid_proto_root_mask.sum().item() < 2:
        return zero, zero_stats

    leaf_proto_idx_t = leaf_proto_idx_t[valid_proto_root_mask]
    proto_root_ids = proto_root_ids[valid_proto_root_mask]

    # Keep roots that have both ray support and at least one leaf prototype query.
    common_root_ids = torch.unique(proto_root_ids)
    ray_root_present = torch.unique(ray_root_ids)
    common_root_ids = common_root_ids[
        (common_root_ids.unsqueeze(1) == ray_root_present.unsqueeze(0)).any(dim=1)
    ]
    if common_root_ids.numel() < 2:
        return zero, zero_stats
    common_root_ids, _ = torch.sort(common_root_ids)

    proto_keep = (proto_root_ids.unsqueeze(1) == common_root_ids.unsqueeze(0)).any(dim=1)
    leaf_proto_idx_t = leaf_proto_idx_t[proto_keep]
    proto_root_ids = proto_root_ids[proto_keep]
    if leaf_proto_idx_t.numel() < 2:
        return zero, zero_stats

    # Vectorized Einstein midpoint per root using all descendant rays.
    ray_root_class = (ray_root_ids.unsqueeze(1) == common_root_ids.unsqueeze(0)).float()
    klein = lorentz_to_klein(ray_features, c=c, eps=eps)  # (N, D)
    ray_space = ray_features[..., 1:]
    ray_time = ray_features[..., 0:1].clamp(min=eps)
    klein_norm_sq = (ray_space / ray_time).pow(2).sum(-1, keepdim=True)
    gamma = 1.0 / torch.sqrt(torch.clamp(1.0 - klein_norm_sq, min=eps))  # (N, 1)
    weights = ray_root_class * gamma  # (N, R)
    weight_sums = weights.sum(dim=0).clamp(min=eps)  # (R,)
    klein_centroids = (klein.T @ weights / weight_sums).T  # (R, D)
    root_centroids = klein_to_lorentz(klein_centroids, c=c, eps=eps)  # (R, D+1)

    leaf_protos = prototypes[leaf_proto_idx_t]  # (L, D+1)
    targets = (proto_root_ids.unsqueeze(1) == common_root_ids.unsqueeze(0)).float().argmax(dim=1)

    leaf_space = leaf_protos[..., 1:]
    root_space = root_centroids[..., 1:]
    angles = pairwise_oxy_angle(root_space, leaf_space, c=c, eps=eps).t()  # (L, R)
    logits = -angles / max(temperature, eps)
    loss = F.cross_entropy(logits, targets, reduction="mean")

    with torch.no_grad():
        pos_angles = angles[torch.arange(angles.shape[0], device=angles.device), targets]
        neg_mask = torch.ones_like(angles, dtype=torch.bool)
        neg_mask[torch.arange(angles.shape[0], device=angles.device), targets] = False
        neg_angles = angles[neg_mask]
        pred = logits.argmax(dim=1)
        stats = {
            "root_coarse/loss": loss.item(),
            "root_coarse/num_leaf_protos": int(leaf_protos.shape[0]),
            "root_coarse/num_roots": int(root_centroids.shape[0]),
            "root_coarse/mean_pos_angle": pos_angles.mean().item() if pos_angles.numel() > 0 else 0.0,
            "root_coarse/mean_neg_angle": neg_angles.mean().item() if neg_angles.numel() > 0 else 0.0,
            "root_coarse/accuracy": (pred == targets).float().mean().item(),
        }

    return loss, stats


def compute_hierarchy_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
    proto_labels: torch.Tensor,
    label_to_proto: Dict[int, int],
    c: Union[float, torch.Tensor],
    distance_fn: callable,
    # Angle contrastive parameters
    angle_temperature: float = 0.07,
    angle_loss_weight: float = 1.0,
    # Compactness parameters
    compactness_weight: float = 0.1,
    compactness_margin: float = 0.05,
    # Tree structure data (per-mask parent IDs, for LCA/root losses)
    mask_parent_per_mask: Optional[torch.Tensor] = None,
    # Prototype-level LCA ordering (coarse hierarchy consistency)
    lca_order_weight: float = 0.0,
    lca_temperature: float = 0.2,
    lca_max_triplets_per_parent: int = 4,
    # Root-level coarse object CE over leaf prototypes
    root_coarse_weight: float = 0.0,
    root_coarse_temperature: float = 0.23,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Hyperbolic hierarchy learning loss.

    The loss has four components:
    1. L_angle: leaf-only angle contrastive loss
    2. L_compact: leaf compactness loss
    3. L_lca: prototype-level LCA ordering loss
    4. L_root: root-level coarse angle classification

    Args:
        features: (N, D+1) Lorentz features for rays
        labels: (N,) mask IDs for each ray
        prototypes: (C, D+1) Lorentz prototypes
        proto_labels: (C,) mask IDs for prototypes
        label_to_proto: Dict mapping mask_id -> prototype index
        c: Hyperbolic curvature
        distance_fn: Distance function for compactness
        angle_temperature: Temperature for angle contrastive
        compactness_weight: Weight for compactness loss
        compactness_margin: Allowed radius around each compactness target
        mask_parent_per_mask: (num_masks,) parent ID for each mask (-1 = root)
        eps: Numerical stability

    Returns:
        total_loss: Combined scalar loss
        stats: Dictionary of all statistics
    """
    all_stats = {}

    # ==========================================================================
    # 1. Angle Contrastive Loss: leaf-only single-label cross-entropy
    # ==========================================================================
    loss_angle, angle_stats = angle_contrastive_loss(
        ray_features=features,
        proto_features=prototypes,
        labels=labels,
        proto_labels=proto_labels,
        label_to_proto=label_to_proto,
        c=c,
        temperature=angle_temperature,
        eps=eps,
    )
    all_stats.update(angle_stats)

    total_loss = angle_loss_weight * loss_angle
    all_stats["angle/loss_weight"] = float(angle_loss_weight)

    # ==========================================================================
    # 2. Compactness Loss: keeps rays within a margin of their leaf prototype
    # ==========================================================================
    if compactness_weight > 0:
        # Prototypes are detached, so this term only moves the rays.
        compact_prototypes = prototypes.detach()

        loss_compact, compact_stats = compactness_loss(
            features=features,
            labels=labels,
            prototypes=compact_prototypes,
            proto_labels=proto_labels,
            label_to_proto=label_to_proto,
            distance_fn=distance_fn,
            c=c,
            margin=compactness_margin,
            eps=eps,
        )
        all_stats.update(compact_stats)
        total_loss = total_loss + compactness_weight * loss_compact
    else:
        all_stats["compact/loss"] = 0.0
        all_stats["compact/mean_distance"] = 0.0
        all_stats["compact/margin"] = float(compactness_margin)
        all_stats["compact/active_ratio"] = 0.0
        all_stats["compact/mean_violation"] = 0.0

    # ==========================================================================
    # 3. LCA Ordering Loss: coarse shared-ancestor consistency
    # ==========================================================================
    if lca_order_weight > 0 and mask_parent_per_mask is not None:
        loss_lca, lca_stats = prototype_lca_order_loss(
            prototypes=prototypes,
            proto_labels=proto_labels,
            mask_parent_per_mask=mask_parent_per_mask,
            c=c,
            temperature=lca_temperature,
            max_triplets_per_parent=lca_max_triplets_per_parent,
            eps=eps,
        )
        all_stats.update(lca_stats)
        total_loss = total_loss + lca_order_weight * loss_lca
    else:
        all_stats["lca/loss"] = 0.0
        all_stats["lca/num_triplets"] = 0
        all_stats["lca/mean_pos_depth"] = 0.0
        all_stats["lca/mean_neg_depth"] = 0.0
        all_stats["lca/order_accuracy"] = 0.0

    # ==========================================================================
    # 4. Root-Level Coarse CE: object-family supervision
    # ==========================================================================
    if root_coarse_weight > 0 and mask_parent_per_mask is not None:
        loss_root_coarse, root_coarse_stats = prototype_root_coarse_ce_loss(
            features=features,
            prototypes=prototypes,
            proto_labels=proto_labels,
            labels=labels,
            mask_parent_per_mask=mask_parent_per_mask,
            c=c,
            temperature=root_coarse_temperature,
            eps=eps,
        )
        all_stats.update(root_coarse_stats)
        total_loss = total_loss + root_coarse_weight * loss_root_coarse
    else:
        all_stats["root_coarse/loss"] = 0.0
        all_stats["root_coarse/num_leaf_protos"] = 0
        all_stats["root_coarse/num_roots"] = 0
        all_stats["root_coarse/mean_pos_angle"] = 0.0
        all_stats["root_coarse/mean_neg_angle"] = 0.0
        all_stats["root_coarse/accuracy"] = 0.0

    # Add total loss to stats
    all_stats["hierarchy/total_loss"] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss

    return total_loss, all_stats
