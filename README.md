# H2G: Hierarchy-Aware Hyperbolic Grouping for 3D Scenes

**Byungha Ko\*, Youngmin Lee\*, Dong Hwan Kim** (\* equal contribution)

Korea University, Korea Institute of Science and Technology

[![arXiv](https://img.shields.io/badge/arXiv-2605.11967-b31b1b.svg)](https://arxiv.org/abs/2605.11967)

Official training code for H2G, a hyperbolic affinity field for hierarchical 3D grouping.
H2G is implemented as a [nerfstudio](https://docs.nerf.studio/) method.

## Overview

H2G recovers scene groups across multiple granularities, from fine object parts to complete objects, without semantic labels or a fixed vocabulary.

1. **Hierarchical 2D supervision.** SAM proposals are converted into non-overlapping leaf masks. DINOv3 region descriptors define an affinity graph for each object family, and recursive spectral bisection turns the graph into a tree, following Dasgupta's objective for hierarchical clustering.
2. **Hyperbolic 3D affinity learning.** The tree supervision is distilled into a single grouping field whose rendered ray features lie on a Lorentz hyperboloid. All grouping levels share one feature space, so no scale-conditioned rendering is needed.

The training objective combines four terms.

| Term | Role |
|---|---|
| Leaf angle loss | Separates rays of different leaf masks |
| Root coarse loss | Groups leaves that belong to the same object family |
| Compactness loss | Keeps rays close to their leaf prototype |
| LCA order loss | Preserves lowest-common-ancestor ordering of the tree |

## Repository layout

| Path | Content |
|---|---|
| `h2g/h2g_config.py` | Method definitions: `h2g-rgb` and `h2g` |
| `h2g/h2g_datamanager.py` | SAM masks, top-down hierarchy construction, caching |
| `h2g/h2g_pipeline.py` | Preprocessing and training loop |
| `h2g/h2g_model.py` | Grouping model |
| `h2g/h2g_loss.py` | Prototypes and the four losses |
| `h2g/h2g_field.py` | Hyperbolic grouping field |
| `h2g/hyperbolic/` | Lorentz model operations |
| `ns-train-fix.py` | Training launcher |

## Requirements

- Linux with an NVIDIA GPU
- Python 3.10
- CUDA toolkit with `nvcc` on `PATH`, needed to build tiny-cuda-nn
- [uv](https://docs.astral.sh/uv/)

Tested with Python 3.10.12, CUDA 12.8, PyTorch 2.9.1 and nerfstudio 1.1.5 on an RTX 3090 (24 GB).

## Installation

Run all commands from the repository root.

### 1. Create the virtual environment

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
```

### 2. Install PyTorch

Install the PyTorch build that matches your CUDA driver first.
An unpinned install pulls the newest build, which may not support your driver.

```bash
uv pip install torch==2.9.1 torchvision==0.24.1 numpy==1.24.4
```

### 3. Install nerfstudio and this package

```bash
uv pip install -e . \
    nerfstudio==1.1.5 numpy==1.24.4 \
    transformers==4.57.3 h5py \
    torchtyping==0.1.5 typeguard==2.13.3 tyro==0.9.1
```

`numpy` is pinned again because nerfstudio would otherwise pull NumPy 2.
Newer versions of `typeguard` break `torchtyping` with
`RuntimeError: Cannot subclass _TensorBase directly`.

### 4. Build tiny-cuda-nn

The build needs `pkg_resources`, so `setuptools` must be older than 81.

```bash
uv pip install "setuptools<81" wheel
uv pip install --no-build-isolation \
    "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
```

If the build fails with `Error compiling objects for extension`, run the same command again.

### 5. Verify

```bash
python -c "import torch, tinycudann, h2g; print(torch.cuda.is_available())"
python ns-train-fix.py --help | grep h2g
```

The first command should print `True`. The second should list `h2g-rgb` and `h2g`.

## Pretrained weights and DINOv3

The code loads these from paths relative to the repository root.

| Path | Source |
|---|---|
| `models/sam_vit_h_4b8939.pth` | [Segment Anything](https://github.com/facebookresearch/segment-anything#model-checkpoints), ViT-H |
| `models/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | [DINOv3](https://github.com/facebookresearch/dinov3), ViT-B/16 |
| `dinov3/` | Clone of the DINOv3 repository |

```bash
mkdir -p models
wget -P models https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
git clone https://github.com/facebookresearch/dinov3.git
```

The DINOv3 weights require an access request on the DINOv3 repository page.
Place the downloaded file in `models/`.

## Data

H2G trains on scenes in the nerfstudio format.

```
<scene>/
├── transforms.json
├── images/
├── images_2/
└── ...
```

See the [nerfstudio documentation](https://docs.nerf.studio/quickstart/custom_dataset.html) for preparing your own captures.

## Training

Training has two stages. Always launch from the repository root, because weights and caches use relative paths.
Use `ns-train-fix.py` instead of `ns-train`. It lets the grouping stage start from an RGB checkpoint.

### Stage 1: RGB field

```bash
python ns-train-fix.py h2g-rgb \
    --data /path/to/scene \
    --experiment-name <scene>-rgb
```

This trains the stock nerfacto RGB field, the same RGB field as GARField, for 30,000 steps.
Checkpoints are written to `outputs/<scene>-rgb/h2g-rgb/<timestamp>/nerfstudio_models/`.

### Stage 2: hyperbolic grouping field

The RGB field is frozen and only the grouping field is trained, for 20,000 steps.
The grouping field has the same size as GARField's, about 77.5M parameters.

```bash
python ns-train-fix.py h2g \
    --data /path/to/scene \
    --load-checkpoint outputs/<scene>-rgb/h2g-rgb/<timestamp>/nerfstudio_models/step-000029999.ckpt \
    --experiment-name <scene>
```

The loss weights, temperatures, learning rate schedule and step counts are those of the paper.
Training is not bit-reproducible because the hash grid backward pass is nondeterministic, so reruns vary slightly.

### Hierarchy cache

The first stage 2 run on a scene computes the SAM mask hierarchy for every training image.
The result is cached in `outputs/<scene-folder-name>/sam_data.hdf5`, and later runs reuse it.
Preprocessing takes roughly 4 to 10 seconds per image on an RTX 3090, and the cache takes several hundred megabytes per scene.

Delete the cache file to recompute the hierarchy, for example after changing SAM or hierarchy options.

### Viewer

Training opens the nerfstudio viewer at `http://localhost:7007`.
To inspect a trained model afterwards, load its config with the nerfstudio viewer.

## Acknowledgements

This code builds on [nerfstudio](https://github.com/nerfstudio-project/nerfstudio).
The mask sampling and data pipeline are adapted from [GARField](https://github.com/chungmin99/garfield).
We use [Segment Anything](https://github.com/facebookresearch/segment-anything) and [DINOv3](https://github.com/facebookresearch/dinov3) for 2D supervision, and [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) for hash encodings.

## License

The code in this repository is released under the MIT License, see `LICENSE`.
It includes parts adapted from GARField, which is also released under the MIT License.

DINOv3 and Segment Anything are not distributed with this repository.
Their code and weights are subject to their own licenses, including the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Review them before use.

## Citation

```bibtex
@article{ko2026h2g,
  title   = {H2G: Hierarchy-Aware Hyperbolic Grouping for 3D Scenes},
  author  = {Ko, Byungha and Lee, Youngmin and Kim, Dong Hwan},
  journal = {arXiv preprint arXiv:2605.11967},
  year    = {2026}
}
```
