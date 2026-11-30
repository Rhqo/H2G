"""
H2G Pipeline

SAM mask generation and hierarchy preprocessing, grouping data caching, and
the training loop with grouping supervision.
"""

import typing
from dataclasses import dataclass, field
from typing import Literal, Type, Mapping, Any

import torch
from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig
from torch.cuda.amp.grad_scaler import GradScaler

import tqdm

from h2g.h2g_datamanager import H2GDataManagerConfig, H2GDataManager
from h2g.h2g_model import H2GModel, H2GModelConfig


@dataclass
class H2GPipelineConfig(VanillaPipelineConfig):
    """Configuration for the H2G pipeline"""

    _target: Type = field(default_factory=lambda: H2GPipeline)
    """target class to instantiate"""

    datamanager: H2GDataManagerConfig = field(default_factory=lambda: H2GDataManagerConfig())
    model: H2GModelConfig = field(default_factory=lambda: H2GModelConfig())

    start_grouping_step: int = 0  # First step at which the grouping loss is applied


class H2GPipeline(VanillaPipeline):
    config: H2GPipelineConfig
    datamanager: H2GDataManager
    model: H2GModel

    def __init__(
        self,
        config: H2GPipelineConfig,
        device: str,
        test_mode: Literal["test", "val", "inference"] = "val",
        world_size: int = 1,
        local_rank: int = 0,
        grad_scaler: typing.Optional[GradScaler] = None,
    ):
        super().__init__(
            config,
            device,
            test_mode,
            world_size,
            local_rank,
            grad_scaler,
        )

    def get_train_loss_dict(self, step: int):
        """
        One training step of the grouping phase (RGB field pre-trained and frozen).
        - On the first call, loads the SAM hierarchy cache, or computes it if missing
        - Adds the mask labels and hierarchy of the sampled image to the batch
        - Computes the hierarchy loss for the grouping field only
        """
        from rich.console import Console
        CONSOLE = Console()

        # Load or compute the SAM hierarchy once, on the first call
        if not getattr(self, '_sam_initialized', False):
            self._sam_initialized = True  # Mark as initialized

            # Always ensure datamanager has SAM data loaded
            sam_data_loaded = self.datamanager.pixel_level_keys is not None

            if not sam_data_loaded:
                # Need to load SAM data into datamanager
                loaded = self.datamanager.load_sam_data()
                if not loaded:
                    CONSOLE.print("[bold cyan]Generating SAM masks...[/bold cyan]")
                    self.populate_grouping_info()
                else:
                    CONSOLE.print("[bold green]Loaded SAM masks from cache[/bold green]")

                CONSOLE.print("[bold green]SAM data loaded[/bold green]")
            else:
                CONSOLE.print("[yellow]SAM masks already loaded[/yellow]")

            # Group the sampled rays by image, so that each sampled mask gets
            # enough rays to form a prototype.
            pixel_sampler = self.datamanager.train_pixel_sampler
            pixel_sampler.num_rays_per_image = pixel_sampler.config.num_rays_per_image
            CONSOLE.print(f"[bold green]Grouping training started (num_rays_per_image={pixel_sampler.num_rays_per_image})[/bold green]")

        # Get rays and batch
        ray_bundle, batch = self.datamanager.next_train(step)

        # Add mask labels and hierarchy data to the batch
        if step >= self.config.start_grouping_step:
            self.datamanager.next_group(batch)

        # Forward pass
        model_outputs = self._model(ray_bundle)
        metrics_dict = self.model.get_metrics_dict(model_outputs, batch)

        # Compute losses
        if step >= self.config.start_grouping_step:
            # Grouping losses
            loss_dict = self.model.get_loss_dict_group(model_outputs, batch, metrics_dict)
        else:
            # Before start_grouping_step: no grouping loss
            loss_dict = {}

        return model_outputs, loss_dict, metrics_dict

    def populate_grouping_info(self):
        """
        Calculate groups from SAM and save them in the datamanager.
        """
        # Note that pipeline is in train mode here, via the base trainer.
        self.model.eval()

        # Calculate mask hierarchy for every training image.
        pixel_level_keys_list, parent_list = [], []
        train_cameras = self.datamanager.train_dataset.cameras
        for i in tqdm.trange(len(train_cameras), desc="Calculating SAM hierarchy"):
            rgb = self.datamanager.train_dataset[i]["image"]

            pixel_level_keys, parent = self.datamanager._calculate_groups(rgb)

            pixel_level_keys_list.append(pixel_level_keys)
            parent_list.append(parent)

        # Save grouping data, and set it in the datamanager for current training.
        # This will be cached, so we don't need to calculate it again.
        self.datamanager.save_sam_data(pixel_level_keys_list, parent_list)
        self.datamanager.pixel_level_keys = torch.nested.nested_tensor(
            pixel_level_keys_list
        )
        self.datamanager.mask_parent = torch.nested.nested_tensor(parent_list)

        # Turn model back to train mode
        self.model.train()

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True):
        """
        Load checkpoint - supports both Nerfacto and H2G checkpoints.

        For Nerfacto checkpoints: Only load RGB networks, grouping field starts fresh.
        For H2G checkpoints: Load both RGB networks and grouping field.
        """
        from rich.console import Console
        CONSOLE = Console()

        # Check if this is a H2G checkpoint (has grouping field weights)
        if any(k.startswith("_model.grouping_field.") for k in state_dict):
            CONSOLE.print("[cyan]Loading H2G checkpoint...[/cyan]")
        else:
            CONSOLE.print("[cyan]Loading Nerfacto checkpoint (grouping field will start fresh)...[/cyan]")

        # Filter out size mismatches before loading
        # This handles cases where checkpoint was trained on different number of images
        current_state = self.state_dict()
        filtered_state_dict = {}
        skipped_keys = []

        for key, value in state_dict.items():
            if key in current_state:
                if current_state[key].shape == value.shape:
                    filtered_state_dict[key] = value
                else:
                    skipped_keys.append(f"{key}: {value.shape} -> {current_state[key].shape}")
            else:
                # Key not in current model (e.g., grouping_field params when loading Nerfacto)
                # Skip silently - this is expected
                pass

        if skipped_keys:
            CONSOLE.print(f"[yellow]Skipped {len(skipped_keys)} parameters due to size mismatch:[/yellow]")
            for skip_info in skipped_keys[:5]:  # Show first 5
                CONSOLE.print(f"  - {skip_info}")
            if len(skipped_keys) > 5:
                CONSOLE.print(f"  ... and {len(skipped_keys) - 5} more")

        result = super().load_state_dict(filtered_state_dict, strict=False)

        CONSOLE.print("[green]✓ Checkpoint loaded successfully[/green]")
        return result
