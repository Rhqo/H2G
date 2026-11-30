"""
H2G DataManager

Adds SAM mask generation, top-down mask hierarchy construction and HDF5
caching of the grouping data to the nerfstudio VanillaDataManager.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
from typing_extensions import TypeVar

import torch
import torch.nn.functional as F
from nerfstudio.data.datasets.base_dataset import InputDataset
from rich.progress import Console

CONSOLE = Console(width=120)

import h5py
import os
import os.path as osp
import time


import numpy as np
import cv2
from nerfstudio.data.datamanagers.base_datamanager import (
    VanillaDataManager,
    VanillaDataManagerConfig,
)

from h2g.h2g_sam_model import ImgGroupModelConfig, ImgGroupModel
from h2g.h2g_pixel_sampler import H2GPixelSampler


@dataclass
class H2GDataManagerConfig(VanillaDataManagerConfig):
    _target: Type = field(default_factory=lambda: H2GDataManager)
    """The datamanager class to use."""
    img_group_model: ImgGroupModelConfig = field(default_factory=lambda: ImgGroupModelConfig())
    """The SAM model to use. This can be any other model that outputs masks..."""

    # DINO configuration for the top-down hierarchy
    # (DINO feature-based spectral bisection within each object family)
    dino_repo: str = "dinov3"
    """Path to local DINOv3 repository (relative to project root)."""
    dino_weights: str = "models/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    """Path to DINOv3 pretrained weights (relative to project root)."""
    dino_model_name: str = "dinov3_vitb16"
    """DINOv3 model architecture name."""
    flatten_threshold: float = 0.18
    """Height threshold for flattening binary tree to multi-way tree.
    Nodes with height difference < threshold are merged into parent.
    Set to 0.0 to keep binary tree structure."""
    profile_grouping: bool = False
    """If True, print per-image timing breakdown for SAM/DINO/hierarchy preprocessing."""


TDataset = TypeVar("TDataset", bound=InputDataset, default=InputDataset)


class H2GDataManager(VanillaDataManager):  # pylint: disable=abstract-method
    """
    Tacking on grouping info to the normal VanillaDataManager.
    """

    config: H2GDataManagerConfig
    train_pixel_sampler: Optional[H2GPixelSampler]

    def __init__(
        self,
        config: H2GDataManagerConfig,
        device: Union[torch.device, str] = "cpu",
        test_mode: Literal["test", "val", "inference"] = "val",
        world_size: int = 1,
        local_rank: int = 0,
        **kwargs,  # pylint: disable=unused-argument
    ):
        super().__init__(
            config=config,
            device=device,
            test_mode=test_mode,
            world_size=world_size,
            local_rank=local_rank,
            **kwargs,
        )
        self.img_group_model: ImgGroupModel = self.config.img_group_model.setup(device=self.device)

        # Cache file for the per-pixel mask labels and mask hierarchy of all
        # training images.
        cache_dir = f"outputs/{self.config.dataparser.data.name}"
        self.sam_data_path = Path(cache_dir) / "sam_data.hdf5"

        self.pixel_level_keys = None

        # Load DINO model for the top-down hierarchy
        self._load_dino_model()

    def load_sam_data(self) -> bool:
        """
        Loads the per-pixel mask labels and mask hierarchy from the hdf5 cache.
        If the file doesn't exist, returns False.
        """
        prefix = self.img_group_model.config.model_type
        if osp.exists(self.sam_data_path):
            sam_data = h5py.File(self.sam_data_path, "r")
            if prefix not in sam_data.keys():
                return False

            sam_data = sam_data[prefix]

            num_entries = len(sam_data["pixel_level_keys"].keys())

            # Only the first slot (the finest mask covering each pixel) is used.
            pixel_level_keys_list = []
            for i in range(num_entries):
                pixel_level_keys_list.append(
                    torch.from_numpy(sam_data["pixel_level_keys"][str(i)][..., :1])
                )
            self.pixel_level_keys = torch.nested.nested_tensor(pixel_level_keys_list)
            del pixel_level_keys_list

            # Load the mask hierarchy (parent of every leaf and virtual node)
            try:
                mask_parent_list = []
                for i in range(num_entries):
                    mask_parent_list.append(torch.from_numpy(sam_data["mask_parent"][str(i)][...]))
                self.mask_parent = torch.nested.nested_tensor(mask_parent_list)
                del mask_parent_list
            except KeyError:
                CONSOLE.print("[yellow]Warning: HDF5 file does not contain hierarchy data.[/yellow]")
                self.mask_parent = None

            return True

        return False

    def save_sam_data(self, pixel_level_keys, mask_parent):
        """Save the SAM grouping data to hdf5."""
        prefix = self.img_group_model.config.model_type
        # make the directory if it doesn't exist
        if not osp.exists(self.sam_data_path.parent):
            os.makedirs(self.sam_data_path.parent)

        # Append, not overwrite -- in case of multiple runs with different settings.
        with h5py.File(self.sam_data_path, "a") as f:
            for i in range(len(pixel_level_keys)):
                f.create_dataset(f"{prefix}/pixel_level_keys/{i}", data=pixel_level_keys[i])
                f.create_dataset(f"{prefix}/mask_parent/{i}", data=mask_parent[i])

    # =========================================================================
    # DINO Feature Extraction Methods (for top-down hierarchy)
    # =========================================================================

    def _load_dino_model(self):
        """Load DINOv3 model for feature extraction."""
        from torchvision import transforms

        CONSOLE.print("[cyan]Loading DINOv3 model for top-down hierarchy...[/cyan]")

        self.dino_model = torch.hub.load(
            self.config.dino_repo,
            self.config.dino_model_name,
            source='local',
            weights=self.config.dino_weights
        )
        self.dino_model.to(self.device).eval()

        self.dino_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.dino_patch_size = 14 if 'vitl' in self.config.dino_model_name else 16

        CONSOLE.print(f"[green]DINOv3 loaded: {self.config.dino_model_name}, patch_size={self.dino_patch_size}[/green]")

    def _get_dino_feature_map(self, image: np.ndarray) -> Tuple[torch.Tensor, int, int, int, int]:
        """
        Extract DINO patch-level feature map from an image.

        Args:
            image: RGB image (H, W, 3) in [0, 255]

        Returns:
            feat_map: (H_patch, W_patch, feat_dim) tensor on self.device
            H_patch: number of patches in height
            W_patch: number of patches in width
            h: original image height
            w: original image width
        """
        from PIL import Image

        img_pil = Image.fromarray(image)
        w, h = img_pil.size

        # Align to patch boundary
        new_w = (w // self.dino_patch_size) * self.dino_patch_size
        new_h = (h // self.dino_patch_size) * self.dino_patch_size

        img_tensor = self.dino_transform(img_pil.resize((new_w, new_h))).unsqueeze(0).to(self.device)

        # Hook to capture features
        hook = {}
        def hook_fn(m, i, o):
            hook['feat'] = o
        h_handle = self.dino_model.norm.register_forward_hook(hook_fn)

        with torch.no_grad():
            self.dino_model(img_tensor)
        h_handle.remove()

        # Reshape feature map
        H_patch, W_patch = new_h // self.dino_patch_size, new_w // self.dino_patch_size
        n_patches = H_patch * W_patch
        feat_map = hook['feat'][:, -n_patches:, :]
        feat_map = feat_map.reshape(H_patch, W_patch, -1).detach()

        return feat_map, H_patch, W_patch, h, w

    @staticmethod
    def _mask_stack_chunk_size(
        num_pixels: int,
        max_elements: int = 32_000_000,
        max_chunk: int = 128,
    ) -> int:
        """Choose a mask chunk size that keeps temporary full-resolution tensors bounded."""
        return max(1, min(max_chunk, max_elements // max(num_pixels, 1)))

    def _resize_masks_to_patch_grid(
        self,
        masks: List[np.ndarray],
        H_patch: int,
        W_patch: int,
    ) -> torch.Tensor:
        """Resize all masks to DINO patch resolution in chunks."""
        if len(masks) == 0:
            return torch.zeros((0, H_patch * W_patch), dtype=torch.bool, device=self.device)

        h, w = masks[0].shape
        chunk_size = self._mask_stack_chunk_size(h * w)
        resized_chunks = []

        for start in range(0, len(masks), chunk_size):
            end = min(start + chunk_size, len(masks))
            mask_np = np.stack(
                [np.asarray(mask, dtype=np.float32) for mask in masks[start:end]],
                axis=0,
            )
            mask_t = torch.from_numpy(mask_np).to(self.device).unsqueeze(1)
            resized = F.interpolate(
                mask_t,
                size=(H_patch, W_patch),
                mode="nearest",
            )
            resized_chunks.append(resized.squeeze(1).reshape(end - start, -1) > 0.5)

        return torch.cat(resized_chunks, dim=0)

    def _pool_dino_features_from_patch_masks(
        self,
        feat_map_t: torch.Tensor,
        mask_patch: torch.Tensor,
        h: int,
        w: int,
        masks: List[np.ndarray],
    ) -> torch.Tensor:
        """Vectorized per-mask DINO average pooling at patch resolution."""
        feat_dim = feat_map_t.shape[-1]
        if mask_patch.shape[0] == 0:
            return torch.zeros((0, feat_dim), dtype=feat_map_t.dtype, device=self.device)

        H_patch, W_patch = feat_map_t.shape[:2]
        feat_flat = feat_map_t.reshape(-1, feat_dim)
        mask_f = mask_patch.float()
        counts = mask_f.sum(dim=1, keepdim=True)
        pooled = (mask_f @ feat_flat) / counts.clamp_min(1.0)

        # Fallback for masks that disappear at patch resolution.
        empty = counts.squeeze(1) == 0
        if empty.any():
            for mask_idx in torch.nonzero(empty, as_tuple=False).flatten().cpu().tolist():
                ys, xs = np.where(masks[mask_idx])
                if len(ys) > 0:
                    py = min(int(np.mean(ys) / h * H_patch), H_patch - 1)
                    px = min(int(np.mean(xs) / w * W_patch), W_patch - 1)
                    pooled[mask_idx] = feat_map_t[py, px]

        return F.normalize(pooled, dim=1, eps=1e-8)

    # =========================================================================
    # Top-Down Hierarchy Building Methods
    # =========================================================================

    def _make_masks_non_overlapping(
        self,
        masks: List[np.ndarray],
        min_area: int = 100,
        morph_kernel_size: int = 5
    ) -> Tuple[List[np.ndarray], List[int]]:
        """
        Make masks non-overlapping by assigning each pixel to its smallest containing mask.

        This creates a partition where:
        - Small masks (e.g., "hand") keep their full area
        - Larger masks (e.g., "arm") get their area minus smaller contained masks
        - Largest masks (e.g., "bear") get the remaining "torso" area

        Args:
            masks: List of binary masks (sorted by area, smallest first)
            min_area: Minimum area threshold for valid masks
            morph_kernel_size: Kernel size for morphological closing

        Returns:
            Tuple of (non_overlapping_masks, valid_indices)
        """
        if not masks:
            return [], []

        h, w = masks[0].shape

        # pixel_assignment[y, x] = mask index that owns this pixel (-1 if none)
        pixel_assignment = np.full((h, w), -1, dtype=np.int32)

        # Process masks from smallest to largest (smaller masks take precedence)
        for i, mask in enumerate(masks):
            unassigned = pixel_assignment == -1
            pixel_assignment[mask & unassigned] = i

        # Create non-overlapping masks with noise removal
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))

        non_overlapping = []
        valid_indices = []

        for i in range(len(masks)):
            raw_mask = (pixel_assignment == i).astype(np.uint8)

            if raw_mask.sum() == 0:
                continue

            # Morphological closing to fill small holes
            closed_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)

            # Connected components - keep top 3 components >= min_area
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed_mask, connectivity=8)

            if num_labels <= 1:
                continue

            component_areas = [(label_idx, stats[label_idx, cv2.CC_STAT_AREA])
                               for label_idx in range(1, num_labels)]
            component_areas.sort(key=lambda x: x[1], reverse=True)

            cleaned_mask = np.zeros_like(raw_mask, dtype=bool)
            for label_idx, area in component_areas[:3]:
                if area >= min_area:
                    cleaned_mask |= (labels == label_idx)

            if cleaned_mask.sum() == 0:
                continue

            non_overlapping.append(cleaned_mask)
            valid_indices.append(i)

        return non_overlapping, valid_indices

    def _build_containment_tree(self, masks: List[np.ndarray], areas: List[int]) -> Dict[int, Optional[int]]:
        """
        Build containment tree to identify root objects and families.

        Args:
            masks: List of boolean masks
            areas: List of mask areas

        Returns:
            parent: Dict[mask_id -> parent_id or None]
        """
        n = len(masks)
        parent = {i: None for i in range(n)}

        for i in range(n):
            best_p, best_area = None, float('inf')
            for j in range(n):
                if areas[j] <= areas[i]:
                    continue

                intersection = (masks[i] & masks[j]).sum()
                containment = intersection / areas[i] if areas[i] > 0 else 0

                if containment >= 0.8:
                    if areas[j] < best_area:
                        best_p = j
                        best_area = areas[j]

            parent[i] = best_p

        return parent

    def _get_family_indices(self, root_id: int, parent: Dict[int, Optional[int]]) -> List[int]:
        """Get all descendants of a root (including root itself)."""
        # Build children map
        children_map: Dict[int, List[int]] = {}
        for c, p in parent.items():
            if p is not None:
                children_map.setdefault(p, []).append(c)

        # BFS to collect family
        family = [root_id]
        queue = [root_id]
        while queue:
            curr = queue.pop(0)
            kids = children_map.get(curr, [])
            family.extend(kids)
            queue.extend(kids)

        return list(set(family))

    def _spectral_bisection(self, sim_matrix: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        Spectral bisection using Fiedler vector.

        Args:
            sim_matrix: (n, n) similarity matrix

        Returns:
            left_idx, right_idx: partition indices
        """
        n = sim_matrix.shape[0]
        if n <= 1:
            return [0], []

        # Normalized Laplacian
        degrees = sim_matrix.sum(axis=1)
        D = np.diag(degrees)
        L = D - sim_matrix

        degrees_safe = np.where(degrees > 1e-10, degrees, 1.0)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees_safe))
        L_norm = D_inv_sqrt @ L @ D_inv_sqrt

        try:
            eigenvalues, eigenvectors = np.linalg.eigh(L_norm)
            fiedler = eigenvectors[:, 1]
        except np.linalg.LinAlgError:
            mid = n // 2
            return list(range(mid)), list(range(mid, n))

        # Partition by sign
        left_idx = [i for i in range(n) if fiedler[i] <= 0]
        right_idx = [i for i in range(n) if fiedler[i] > 0]

        # Ensure non-empty partitions
        if len(left_idx) == 0:
            left_idx = [right_idx.pop(0)]
        elif len(right_idx) == 0:
            right_idx = [left_idx.pop()]

        return left_idx, right_idx

    def _build_tree_top_down(self, indices: List[int], features: np.ndarray, flatten_threshold: float = 0.18) -> Tuple[torch.Tensor, int]:
        """
        Build hierarchy using top-down spectral bisection with virtual nodes and optional flattening.

        Creates a tree structure where each spectral bisection creates
        a virtual node that becomes the parent of both subtrees.
        Flattening removes virtual nodes with small height gaps to create multi-way trees.

        Args:
            indices: Mask indices belonging to one family
            features: (n_total_masks, feat_dim) all features
            flatten_threshold: Height threshold for flattening (0.0 = no flattening)

        Returns:
            parent: (n + num_virtual,) parent index, -1 if root
            num_virtual: number of virtual nodes created
        """
        from dataclasses import dataclass, field as dataclass_field

        @dataclass
        class TreeNode:
            id: int  # Mask index for leaves, virtual ID for internal
            is_leaf: bool
            children: List['TreeNode'] = dataclass_field(default_factory=list)
            height: float = 0.0

        n = len(indices)
        if n <= 1:
            return torch.tensor([-1], dtype=torch.int32), 0

        # Compute similarity matrix for this family
        local_feats = features[indices]
        sim_mat = local_feats @ local_feats.T
        sim_mat = np.clip(sim_mat, 0, 1)
        np.fill_diagonal(sim_mat, 0)

        virtual_id_counter = [n]
        leaf_nodes: Dict[int, TreeNode] = {}

        # Create leaf nodes
        for i in range(n):
            leaf_nodes[i] = TreeNode(id=i, is_leaf=True, height=0.0)

        def recursive_build(local_indices: List[int], depth_level: int) -> TreeNode:
            """Build tree recursively, returning the root node of subtree."""
            if len(local_indices) == 1:
                return leaf_nodes[local_indices[0]]

            # Spectral bisection
            sub_sim = sim_mat[np.ix_(local_indices, local_indices)]
            left_sub, right_sub = self._spectral_bisection(sub_sim)

            left_local = [local_indices[i] for i in left_sub]
            right_local = [local_indices[i] for i in right_sub]

            # Recursively build subtrees
            left_node = recursive_build(left_local, depth_level + 1)
            right_node = recursive_build(right_local, depth_level + 1)

            # Create virtual node
            v_id = virtual_id_counter[0]
            virtual_id_counter[0] += 1

            # Height = 1 / (depth + 1), so root has highest height
            height = 1.0 / (depth_level + 1)

            parent_node = TreeNode(
                id=v_id,
                is_leaf=False,
                children=[left_node, right_node],
                height=height
            )

            return parent_node

        root_node = recursive_build(list(range(n)), depth_level=0)

        # Flatten tree: merge nodes with small height gaps
        def flatten_recursive(node: TreeNode):
            if node.is_leaf:
                return

            new_children = []
            for child in node.children:
                flatten_recursive(child)
                # If child is internal and height gap is small, merge grandchildren
                if not child.is_leaf and (node.height - child.height < flatten_threshold):
                    for grandchild in child.children:
                        new_children.append(grandchild)
                else:
                    new_children.append(child)
            node.children = new_children

        if flatten_threshold > 0:
            flatten_recursive(root_node)

        # Collect all nodes and reassign IDs
        all_nodes: List[TreeNode] = []
        virtual_nodes: List[TreeNode] = []

        def collect_nodes(node: TreeNode):
            if node.is_leaf:
                all_nodes.append(node)
            else:
                virtual_nodes.append(node)
                for child in node.children:
                    collect_nodes(child)

        collect_nodes(root_node)

        # Reassign virtual IDs (after flattening, some may be removed)
        for i, vnode in enumerate(virtual_nodes):
            vnode.id = n + i

        num_virtual = len(virtual_nodes)

        # Build parent array
        parent = torch.full((n + num_virtual,), -1, dtype=torch.int32)

        def assign_parent(node: TreeNode):
            for child in node.children:
                parent[child.id] = node.id
                assign_parent(child)

        # Root has no parent
        parent[root_node.id] = -1
        assign_parent(root_node)

        return parent, num_virtual

    def _build_virtual_node_masks(
        self,
        leaf_masks: List[np.ndarray],    # Non-overlapping SAM masks (num_sam,)
        parent: torch.Tensor,             # (num_sam + num_virtual,)
        num_virtual: int
    ) -> List[np.ndarray]:
        """
        Build the masks of the virtual nodes bottom-up.
        A virtual node's mask is the union of its children's masks, i.e. the
        union of the non-overlapping leaves below it.

        Args:
            leaf_masks: Non-overlapping SAM leaf masks
            parent: Parent index array (leaf + virtual)
            num_virtual: Number of virtual nodes

        Returns:
            all_masks: List[np.ndarray] (num_sam + num_virtual,)
                       [0:num_sam] = leaf masks (unchanged)
                       [num_sam:] = virtual node masks (children union)
        """
        num_sam = len(leaf_masks)
        total = num_sam + num_virtual

        # Build the children lists (parent → children mapping)
        children = [[] for _ in range(total)]
        for i in range(total):
            p = parent[i].item()
            if p >= 0:
                children[p].append(i)

        # All masks (leaf + virtual)
        all_masks = [None] * total

        # Copy the leaf masks
        for i in range(num_sam):
            all_masks[i] = leaf_masks[i].astype(np.uint8)

        # Bottom-up: build the virtual node masks from the leaves toward the root
        def compute_mask(node_id):
            if all_masks[node_id] is not None:
                return all_masks[node_id]

            # Union of the children
            child_masks = [compute_mask(c) for c in children[node_id]]
            if child_masks:
                all_masks[node_id] = np.logical_or.reduce(child_masks).astype(np.uint8)
            else:
                # Virtual node without children (shouldn't happen)
                all_masks[node_id] = np.zeros_like(leaf_masks[0], dtype=np.uint8)

            return all_masks[node_id]

        # Compute the mask of every virtual node
        for v_id in range(num_sam, total):
            compute_mask(v_id)

        return all_masks

    def _create_pixel_level_keys(
        self,
        all_masks: List[np.ndarray],  # (num_sam + num_virtual,)
    ) -> torch.Tensor:
        """
        For every pixel, store the ID of the smallest mask (leaf or virtual)
        that covers it.

        Args:
            all_masks: All masks including virtual node masks

        Returns:
            pixel_level_keys: (H, W, 1) int, -1 where no mask covers the pixel
        """
        H, W = all_masks[0].shape

        # Compute the area of every mask and sort by it
        mask_areas = np.array([m.sum() for m in all_masks])
        sorted_indices = np.argsort(mask_areas)  # smallest first

        # Walk from the largest mask to the smallest, so that every pixel ends
        # up with the first (smallest) mask in `sorted_indices` that covers it.
        pixel_level_keys_np = np.full((H, W, 1), -1, dtype=np.int32)
        for mask_id in sorted_indices[::-1]:
            pixel_level_keys_np[all_masks[mask_id] > 0, 0] = mask_id

        return torch.from_numpy(pixel_level_keys_np).int()

    def _calculate_groups(
        self,
        rgb: torch.Tensor,
    ):
        """
        Calculate the finest mask of each pixel and the mask hierarchy.
        Returns:
            - pixel_level_keys: [H, W, 1], ID of the smallest mask covering the
              pixel (-1 if none)
            - parent: [num_leaf + num_virtual], parent ID of every leaf mask and
              virtual (internal) node, -1 for roots
        Refer to the main paper for more details.
        """
        image_shape = rgb.shape[:2]

        profile_grouping = self.config.profile_grouping
        profile_start = time.perf_counter()
        profile_last = profile_start
        profile_parts: Dict[str, float] = {}

        def mark_profile(name: str):
            nonlocal profile_last
            if not profile_grouping:
                return
            if torch.cuda.is_available() and torch.device(self.device).type == "cuda":
                torch.cuda.synchronize(self.device)
            now = time.perf_counter()
            profile_parts[name] = profile_parts.get(name, 0.0) + now - profile_last
            profile_last = now

        def print_profile(num_leaf: int, num_virtual_nodes: int):
            if not profile_grouping:
                return
            total_time = time.perf_counter() - profile_start
            parts = ", ".join(
                f"{name}={seconds:.2f}s" for name, seconds in profile_parts.items()
            )
            CONSOLE.print(
                f"[cyan]Grouping profile: total={total_time:.2f}s, {parts}, "
                f"sam_masks={n_sam_masks}, leaf_masks={num_leaf}, "
                f"virtual_nodes={num_virtual_nodes}[/cyan]"
            )

        def helper_return_no_masks():
            # Fail gracefully when no masks are found.
            # Create dummy data (all -1s), which will be ignored later.
            # Labels of -1 are treated as invalid by the losses in h2g_loss.py.
            pixel_level_keys = torch.full(
                (image_shape[0], image_shape[1], 1), -1, dtype=torch.int
            )
            parent = torch.Tensor([-1]).long()
            return (pixel_level_keys, parent)

        # Calculate SAM masks
        image_np = (rgb.numpy() * 255).astype(np.uint8)
        masks = self.img_group_model(image_np)
        n_sam_masks = len(masks)
        mark_profile("sam")

        # If no masks are found, return dummy data.
        if len(masks) == 0:
            return helper_return_no_masks()

        sam_mask = []

        # For all 2D groups,
        # 1) Denoise the masks (3x3 majority filter)
        all_masks = torch.stack(
            [torch.from_numpy(_).to(self.device) for _ in masks]
        )
        # keep a pixel if at least 5 of its 3x3 neighbours are in the mask
        eroded_masks = torch.conv2d(
            all_masks.unsqueeze(1).float(),
            torch.full((3, 3), 1.0, device=self.device).view(1, 1, 3, 3),
            padding=1,
        )
        eroded_masks = (eroded_masks >= 5).squeeze(1)  # (num_masks, H, W)

        # 2) Keep all non-empty masks to allow proper parent-child relationships
        for i in range(len(masks)):
            curr_mask = eroded_masks[i]
            curr_mask = curr_mask.flatten()

            if curr_mask.sum() == 0:
                # Skip empty masks (after denoising)
                continue

            sam_mask.append(curr_mask.reshape(image_shape))

        # If no masks are found, after postprocessing, return dummy data.
        if len(sam_mask) == 0:
            return helper_return_no_masks()

        sam_mask = torch.stack(sam_mask)  # (num_masks, H, W)
        mark_profile("mask_filter")

        # Compute mask hierarchy (top-down)
        # Top-down hierarchy using DINO features and spectral bisection with virtual nodes
        # Step 1: Build containment tree with ORIGINAL masks to identify object families
        original_masks = [m.cpu().numpy() for m in sam_mask]
        areas = [m.sum().item() for m in sam_mask]
        containment_parent = self._build_containment_tree(original_masks, areas)
        roots = [i for i, p in containment_parent.items() if p is None]

        # Step 2: Make masks non-overlapping (each pixel belongs to smallest mask)
        non_overlapping_masks, valid_indices = self._make_masks_non_overlapping(original_masks)

        if len(non_overlapping_masks) == 0:
            return helper_return_no_masks()

        # Build index mapping: old_index -> new_index
        old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_indices)}

        # Step 3: The non-overlapping masks are the leaves of the hierarchy
        num_sam = len(non_overlapping_masks)

        mark_profile("topdown_masks")

        # Step 4: Extract DINO feature map (for tree building)
        dino_feat_map, dino_H_patch, dino_W_patch, dino_h, dino_w = self._get_dino_feature_map(image_np)
        mark_profile("dino_forward")
        dino_feat_map_t = torch.as_tensor(
            dino_feat_map,
            dtype=torch.float32,
            device=self.device,
        )
        dino_mask_patch = self._resize_masks_to_patch_grid(
            non_overlapping_masks,
            dino_H_patch,
            dino_W_patch,
        )
        features = self._pool_dino_features_from_patch_masks(
            dino_feat_map_t,
            dino_mask_patch,
            dino_h,
            dino_w,
            non_overlapping_masks,
        ).detach().cpu().numpy()
        mark_profile("dino_pool")

        # Step 5: Build hierarchy within each object family
        # Pre-allocate arrays with maximum possible virtual nodes
        max_total_virtual = num_sam - 1
        all_parent = torch.full((num_sam + max_total_virtual,), -1, dtype=torch.int32)

        virtual_offset = num_sam
        total_virtual = 0

        for root_id in roots:
            # Get original family indices and map to new indices
            original_family = self._get_family_indices(root_id, containment_parent)
            family_indices = [old_to_new[i] for i in original_family if i in old_to_new]

            n_family = len(family_indices)

            if n_family > 1:
                # Build tree with virtual nodes for this family
                family_parent, family_num_virtual = self._build_tree_top_down(
                    family_indices, features, flatten_threshold=self.config.flatten_threshold
                )

                # Map local family indices to global indices
                for local_i in range(n_family):
                    global_i = family_indices[local_i]
                    local_parent = family_parent[local_i].item()

                    if local_parent == -1:
                        all_parent[global_i] = -1
                    elif local_parent < n_family:
                        all_parent[global_i] = family_indices[local_parent]
                    else:
                        all_parent[global_i] = virtual_offset + (local_parent - n_family)

                # Map virtual nodes
                for v_local in range(family_num_virtual):
                    v_global = virtual_offset + v_local
                    v_local_idx = n_family + v_local

                    local_parent = family_parent[v_local_idx].item()
                    if local_parent == -1:
                        all_parent[v_global] = -1
                    elif local_parent < n_family:
                        all_parent[v_global] = family_indices[local_parent]
                    else:
                        all_parent[v_global] = virtual_offset + (local_parent - n_family)

                virtual_offset += family_num_virtual
                total_virtual += family_num_virtual

        # Trim arrays to actual size
        num_virtual = total_virtual
        parent = all_parent[:num_sam + num_virtual]
        mark_profile("tree_build")

        # Step 6: Build virtual node masks (children union)
        all_masks = self._build_virtual_node_masks(
            leaf_masks=non_overlapping_masks,  # Non-overlapping SAM masks
            parent=parent,
            num_virtual=num_virtual
        )

        # Step 7: Finest mask per pixel (among leaf + virtual masks)
        pixel_level_keys = self._create_pixel_level_keys(
            all_masks=all_masks
        )
        mark_profile("pixel_keys")
        print_profile(num_sam, num_virtual)

        return (pixel_level_keys.cpu(), parent.cpu())

    def next_group(self, batch: Dict[str, Any]):
        """Adds the rays' mask labels and hierarchy metadata to the batch.
        We add to `batch` the following:
            - "mask_id": [batch_size,]
            - "full_mask_parent": [num_leaf + num_virtual,] parent IDs of the
              sampled image's hierarchy
        """
        # Early return if the SAM data has not been loaded yet
        if not hasattr(self, 'pixel_level_keys') or self.pixel_level_keys is None:
            return

        indices = batch["indices"].long().detach().cpu()
        npximg = self.train_pixel_sampler.num_rays_per_image
        img_ind = indices[:, 0]
        x_ind = indices[:, 1]
        y_ind = indices[:, 2]

        mask_id = torch.zeros((indices.shape[0],), device=self.device)

        # Advances the global random stream. Do not remove: the sampled rays of
        # every later step depend on it.
        torch.rand((npximg, 1))

        for i in range(0, indices.shape[0], npximg):
            img_idx = img_ind[i]

            # Smallest (finest) mask covering each sampled pixel
            per_pixel_mask = self.pixel_level_keys[img_idx][
                x_ind[i : i + npximg], y_ind[i : i + npximg]
            ][:, 0]

            mask_id[i : i + npximg] = per_pixel_mask.to(self.device)

        batch["mask_id"] = mask_id

        # Full per-image parent array (leaf + virtual nodes)
        if hasattr(self, 'mask_parent') and self.mask_parent is not None:
            img_idx_0 = img_ind[0].item()
            batch["full_mask_parent"] = self.mask_parent[img_idx_0].long().to(self.device)
