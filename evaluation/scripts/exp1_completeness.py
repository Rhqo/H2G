"""
3D Completeness evaluation for H2G.

Each evaluation camera is rendered once. The query affinity is computed in the
tangent space at the origin and thresholded into a mask, and the mask is
compared with the ground-truth mask of every hierarchy level. Two threshold
selections are reported: view-wise (one threshold per camera and level) and
level-wise (one threshold per level, shared by all cameras).
"""

import json
from pathlib import Path
from typing import Literal, Dict, Tuple

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

import torch
import numpy as np

import tyro
import tqdm

from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.camera_paths import get_path_from_json

from pycocotools import mask as maskUtils
from pycocotools.coco import COCO

# H2G imports
from h2g.h2g_pipeline import H2GPipeline
from h2g.hyperbolic.lorentz import lorentz_logmap_0

# Fix PyTorch 2.6 weights_only issue
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

def load_coco_json(json_file: str, img_height: int, img_width: int) -> Tuple[list, list]:
    """
    Load COCO JSON file and extract masks as NumPy arrays, merging masks with the same label,
    and return category names.

    :param json_file: Path to the COCO JSON file
    :param img_height: Height of the image
    :param img_width: Width of the image
    :return: Tuple containing:
             - List of masks for each image, with masks merged by label and sorted by category ID
             - Sorted list of category names
    """
    coco = COCO(json_file)
    image_masks = {}  # Temporary storage for masks
    sorted_masks = []  # Final storage for sorted masks
    category_names = {}

    for ann in coco.anns.values():
        image_id = ann['image_id']
        category_id = ann['category_id']
        rle = ann['segmentation']

        if type(rle) == list:
            rle = maskUtils.frPyObjects(rle, img_height, img_width)
        m = maskUtils.decode(rle)

        if image_id not in image_masks:
            image_masks[image_id] = {}
        if category_id not in image_masks[image_id]:
            image_masks[image_id][category_id] = m
        else:
            image_masks[image_id][category_id] = np.logical_or(image_masks[image_id][category_id], m)

        if category_id not in category_names:
            category_names[category_id] = coco.cats[category_id]['name']

    # Sort images by image ID
    for image_id in sorted(image_masks):
        sorted_categories = sorted(image_masks[image_id].items())
        sorted_masks.append([mask.squeeze() for _, mask in sorted_categories])

    # Sort category names
    sorted_category_names = [name for _, name in sorted(category_names.items())]

    return sorted_masks, sorted_category_names


def calculate_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Helper function to calculate IoU between two masks."""
    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)
    iou_score = np.sum(intersection) / np.sum(union)
    return iou_score


def get_outputs(
    pipeline: H2GPipeline,
    camera: Cameras,
) -> Dict[str, torch.Tensor]:
    """Render from camera, and return outputs -- includes rgb and hyperbolic features."""
    ray_bundle = camera.generate_rays(camera_indices=0)

    # Run model
    with torch.no_grad():
        outputs = pipeline.model.get_outputs_for_camera_ray_bundle(ray_bundle)
    return outputs


def get_curvature_safe(pipeline: H2GPipeline) -> float:
    """
    Retrieve the curvature of the H2G model.

    Args:
        pipeline: H2GPipeline instance

    Returns:
        Curvature value, clamped to [0.1, 1.0] for numerical stability

    Raises:
        ValueError: If curvature is NaN or invalid
    """
    curvature = pipeline.model.grouping_field.get_curvature()

    # Check for NaN/Inf
    if np.isnan(curvature) or np.isinf(curvature):
        raise ValueError(f"Invalid curvature: {curvature}")

    # Clamp to safe range
    curvature = np.clip(curvature, 0.1, 1.0)

    print(f"Using curvature: {curvature:.4f}")
    return curvature


def compute_affinity_tangent(
    outputs: Dict[str, torch.Tensor],
    click: Tuple[int, int],
    curvature: float,
    eps: float = 1e-7
) -> torch.Tensor:
    """
    Compute the affinity to the clicked pixel from the tangent space L2 distance.

    Projects Lorentz coordinates (d+1 dims) to tangent space at origin (d dims)
    using logarithmic map, then computes Euclidean L2 distance.

    Args:
        outputs: Model outputs containing 'instance' key (H, W, d+1)
        click: Click position (x, y)
        curvature: Curvature c
        eps: Numerical stability epsilon

    Returns:
        affinity: Affinity map (H, W) in (0, 1], 1 at the clicked pixel
    """
    H, W, D = outputs["instance"].shape

    # Project Lorentz to tangent space (d+1 → d)
    features_lorentz = outputs["instance"].view(-1, D)  # (H*W, d+1)
    features_tangent = lorentz_logmap_0(features_lorentz, c=curvature, eps=eps)  # (H*W, d)

    # Extract click feature and project
    click_feat_lorentz = outputs["instance"][click[1], click[0], :]  # (d+1,)
    click_feat_tangent = lorentz_logmap_0(click_feat_lorentz.unsqueeze(0), c=curvature, eps=eps)  # (1, d)

    # Compute L2 distances in tangent space
    distances = torch.norm(features_tangent - click_feat_tangent, p=2, dim=-1)  # (H*W,)
    distances = distances.view(H, W)

    # Convert to affinity (smaller distance = higher affinity)
    affinity = torch.exp(-distances)

    return affinity


def save_completeness_figure(
    results_path: Path,
    title: str,
    base_dir: Path,
    click_positions: list,
    gt_masks: np.ndarray,
    affinity_maps: list,
    rgb_renders: list,
    masks: list,
    iou_list: np.ndarray,
    thresholds: np.ndarray,
) -> None:
    """Save one figure with a row per camera and a column per hierarchy level.

    Args:
        masks: masks[i][j] is the predicted mask of camera i at level j
        iou_list: (num_cameras, num_levels) IoU of each predicted mask
        thresholds: (num_cameras, num_levels) threshold used for each mask
    """
    from PIL import Image
    from matplotlib.lines import Line2D

    num_cameras, num_levels = iou_list.shape
    fig, axes = plt.subplots(num_cameras, num_levels + 1, figsize=(30, 20))

    # Handle single camera case
    if num_cameras == 1:
        axes = axes.reshape(1, -1)

    for i, click in enumerate(click_positions):
        # Plot RGB with click point
        saved_jpg = base_dir / f"{i:05d}.jpg"
        rgb = np.array(Image.open(saved_jpg)) / 255.0
        axes[i][0].imshow(rgb)
        axes[i][0].set_title(f"Camera {i}")
        axes[i][0].axis('off')
        axes[i][0].scatter(click[0], click[1], s=3, c='red', marker='*')

        for j in range(num_levels):
            # Plot affinity heatmap with RGB overlay
            axes[i][j+1].imshow(affinity_maps[i], cmap='viridis', vmin=0, vmax=1)
            axes[i][j+1].imshow(rgb_renders[i], alpha=0.0)
            axes[i][j+1].set_title(
                f"Level {j}, IoU {iou_list[i, j]:.2f}\n(thr={thresholds[i, j]:.3f})", fontsize=10
            )
            axes[i][j+1].axis('off')

            # Plot GT mask contour (cyan) and predicted mask contour (red)
            axes[i][j+1].contour(gt_masks[i][j], linewidths=1.5, colors='cyan', linestyles='solid')
            if masks[i][j] is not None:
                axes[i][j+1].contour(masks[i][j], linewidths=1.5, colors='red', linestyles='solid')

            axes[i][j+1].scatter(click[0], click[1], s=5, c='yellow', marker='*')

            # Add legend (only for first level to avoid clutter)
            if j == 0:
                legend_elements = [
                    Line2D([0], [0], color='cyan', linewidth=1.5, label='GT'),
                    Line2D([0], [0], color='red', linewidth=1.5, label='Pred')
                ]
                axes[i][j+1].legend(handles=legend_elements, loc='upper right', fontsize=8)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(results_path)
    plt.close(fig)


def run_completeness_exp(
    hyperbolic_config: Path,
    data: Path,
    scene_name: Literal["bouquet", "dozer_nerfgun_waldo", "keyboard", "ramen", "teatime"],
    results_path: Path,
    threshold_min: float = 0.0,
    threshold_max: float = 0.99,
    threshold_steps: int = 1000,
) -> Dict:
    """
    Run the 3D Completeness experiment for H2G.

    Every evaluation camera is rendered once from its GT camera pose, and the
    tangent-space affinity to the clicked pixel is thresholded into a mask.
    Two threshold selections are reported:

    - View-wise: for each camera and GT hierarchical level, the threshold that
      maximizes IoU.
    - Level-wise: for each GT hierarchical level, one threshold shared by all
      cameras, chosen to maximize the total IoU over the cameras.

    Note: The model must be trained on the scene data that the evaluation
    cameras were annotated for, so that the GT camera poses are in the training
    coordinate system.

    Args:
        hyperbolic_config: Path to H2G config.yml
        data: Path to evaluation data directory (e.g., evaluation/eval_data)
        scene_name: Scene name to evaluate
        results_path: Where to save the view-wise PNG (the level-wise PNG gets the suffix "_level_wise")
        threshold_min: Minimum threshold for search
        threshold_max: Maximum threshold for search
        threshold_steps: Number of threshold values to test

    Returns:
        metadata: Dict with the view-wise and level-wise mIoU per hierarchical
            level, the selected thresholds and the per-camera IoUs
    """
    print(f"Starting evaluation for scene: {scene_name}")
    print(f"Config: {hyperbolic_config}")
    print(f"Threshold search: [{threshold_min:.3f}, {threshold_max:.3f}] in {threshold_steps} steps")

    # Load pipeline
    _, pipeline, _, _ = eval_setup(config_path=hyperbolic_config, test_mode="test")
    pipeline.eval()
    curvature = get_curvature_safe(pipeline)

    base_dir = data / scene_name / "exp1_completeness"

    # Load data
    with open(base_dir / "camera_path.json", "r") as f:
        camera_poses = json.load(f)
    cameras = get_path_from_json(camera_poses).to(pipeline.device)

    gt_masks, _ = load_coco_json(
        base_dir / "groundtruth.json",
        cameras.height[0].item(),
        cameras.width[0].item()
    )
    gt_masks = np.array(gt_masks)

    with open(base_dir / "experiment_info.json", "r") as f:
        experiment_info = json.load(f)

    print(f"Number of GT cameras: {len(cameras)}")
    print(f"Number of click positions: {len(experiment_info['click_position'])}")
    print(f"Camera resolution: {cameras.height[0].item()}x{cameras.width[0].item()}")

    num_cameras = len(cameras)
    num_levels = len(experiment_info['levels'])

    # Generate threshold candidates
    threshold_candidates = np.linspace(threshold_min, threshold_max, threshold_steps)

    # ------------------------------------------------------------------
    # View-wise: best threshold for every camera and level
    # ------------------------------------------------------------------
    iou_list = np.zeros((num_cameras, num_levels))
    best_thresholds = np.zeros((num_cameras, num_levels))  # Best threshold per camera and level
    best_masks = [[None for _ in range(num_levels)] for _ in range(num_cameras)]
    affinity_maps = []  # One affinity map per camera (independent of threshold and level)
    rgb_renders = []

    for i, (gt_camera, click) in enumerate(zip(cameras, experiment_info['click_position'])):
        print(f"\n[Camera {i}] Click position: {click}")

        # Render from GT camera pose directly (once per camera)
        outputs = get_outputs(pipeline, gt_camera)
        print(f"[Camera {i}] Output shape: RGB {outputs['rgb'].shape}, Instance {outputs['instance'].shape}")

        affinity = compute_affinity_tangent(outputs, click, curvature)
        affinity_maps.append(affinity.detach().cpu().numpy())
        rgb_renders.append(outputs['rgb'].detach().cpu().numpy())

        for j in tqdm.trange(num_levels, desc=f"Cam {i}", leave=False):
            # For each level, find threshold that maximizes IoU
            best_iou = 0.0
            best_threshold = threshold_min
            best_mask = None

            for threshold in threshold_candidates:
                mask = torch.where(affinity >= threshold, 1, 0)

                # Calculate IoU
                iou = calculate_iou(mask.detach().cpu().numpy(), gt_masks[i][j])

                # Update best if this is better
                if iou > best_iou:
                    best_iou = iou
                    best_threshold = threshold
                    best_mask = mask

            # Store best results
            iou_list[i, j] = best_iou
            best_thresholds[i, j] = best_threshold
            if best_mask is not None:
                best_masks[i][j] = best_mask.detach().cpu().numpy()

    # ------------------------------------------------------------------
    # Level-wise: one threshold per level, shared by all cameras
    # ------------------------------------------------------------------
    level_thresholds = np.zeros(num_levels, dtype=np.float32)
    level_iou_list = np.zeros((num_cameras, num_levels), dtype=np.float32)
    level_masks = [[None for _ in range(num_levels)] for _ in range(num_cameras)]

    for j in tqdm.trange(num_levels, desc="Level"):
        best_threshold = float(threshold_min)
        best_total_iou = -1.0

        for threshold in threshold_candidates:
            total_iou = 0.0
            for i in range(num_cameras):
                mask = affinity_maps[i] >= threshold
                total_iou += calculate_iou(mask, gt_masks[i][j])

            if total_iou > best_total_iou:
                best_total_iou = total_iou
                best_threshold = float(threshold)

        level_thresholds[j] = best_threshold

        for i in range(num_cameras):
            mask = affinity_maps[i] >= best_threshold
            level_masks[i][j] = mask
            level_iou_list[i, j] = calculate_iou(mask, gt_masks[i][j])

    # Compute mIoU per level and the thresholds to report
    mIoU_per_level = np.mean(iou_list, axis=0)
    mIoU_per_level = np.round(mIoU_per_level, decimals=3)
    mean_best_thresholds = np.mean(best_thresholds, axis=0)
    mean_best_thresholds = np.round(mean_best_thresholds, decimals=3)

    level_mIoU_per_level = np.mean(level_iou_list, axis=0).astype(np.float64)
    level_mIoU_per_level = np.round(level_mIoU_per_level, decimals=3)
    level_thresholds_rounded = np.round(level_thresholds.astype(np.float64), decimals=3)

    level_results_path = results_path.with_name(f"{results_path.stem}_level_wise{results_path.suffix}")

    save_completeness_figure(
        results_path=results_path,
        title=(
            f"H2G Completeness (view-wise thresholds) on {scene_name}\n"
            f"mIoU(s): {mIoU_per_level.tolist()}, Best Thresholds: {mean_best_thresholds.tolist()}"
        ),
        base_dir=base_dir,
        click_positions=experiment_info['click_position'],
        gt_masks=gt_masks,
        affinity_maps=affinity_maps,
        rgb_renders=rgb_renders,
        masks=best_masks,
        iou_list=iou_list,
        thresholds=best_thresholds,
    )
    save_completeness_figure(
        results_path=level_results_path,
        title=(
            f"H2G Completeness (level-wise thresholds) on {scene_name}\n"
            f"mIoU(s): {level_mIoU_per_level.tolist()}, Thresholds: {level_thresholds_rounded.tolist()}"
        ),
        base_dir=base_dir,
        click_positions=experiment_info['click_position'],
        gt_masks=gt_masks,
        affinity_maps=affinity_maps,
        rgb_renders=rgb_renders,
        masks=level_masks,
        iou_list=level_iou_list,
        thresholds=np.tile(level_thresholds, (num_cameras, 1)),
    )

    print(f"\n{'='*60}")
    print(f"RESULTS for {scene_name}")
    print(f"{'='*60}")
    print(f"Scene: {scene_name}, view-wise mIoU(s): {mIoU_per_level.tolist()}")
    print(f"Scene: {scene_name}, level-wise mIoU(s): {level_mIoU_per_level.tolist()}")
    print(f"View-wise thresholds (mean over cameras, per level): {mean_best_thresholds.tolist()}")
    print(f"Level-wise thresholds (per level): {level_thresholds_rounded.tolist()}")
    print(f"Saved: {results_path}")
    print(f"Saved: {level_results_path}")
    print(f"{'='*60}")

    metadata = {
        "threshold_range": [threshold_min, threshold_max],
        "threshold_steps": threshold_steps,
        "view_wise": {
            "mIoU_per_level": mIoU_per_level.tolist(),
            "best_thresholds_per_level": mean_best_thresholds.tolist(),
            "best_thresholds_all": best_thresholds.tolist(),  # Per camera, per level
            "iou_all": iou_list.tolist(),  # Per camera, per level
        },
        "level_wise": {
            "mIoU_per_level": level_mIoU_per_level.tolist(),
            "thresholds_per_level": level_thresholds_rounded.tolist(),
            "iou_all": level_iou_list.tolist(),  # Per camera, per level
        },
        "curvature": float(curvature),
    }

    return metadata


if __name__ == "__main__":
    tyro.cli(run_completeness_exp)
