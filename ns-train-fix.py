#!/usr/bin/env python
"""
Fix for PyTorch 2.6 weights_only issue in nerfstudio training.

PyTorch 2.6 changed the default behavior of torch.load to weights_only=True,
which breaks checkpoint loading. This script monkey patches torch.load to use
weights_only=False before running nerfstudio training.

Also patches scheduler/optimizer loading to handle cross-model checkpoint loading
(e.g., loading Nerfacto checkpoint into H2G).

Additional fix: Reset step to 0 when loading checkpoint into h2g method
(Phase 2 grouping training starts from step 0).

Usage:
    python ns-train-fix.py h2g --data /path/to/data --load-checkpoint /path/to/checkpoint
"""

import torch

# Monkey patch torch.load to use weights_only=False
_original_load = torch.load

def patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = patched_load

# Import nerfstudio after patching torch.load
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.engine.trainer import Trainer
from nerfstudio.scripts.train import entrypoint

# Monkey patch Optimizers.load_schedulers to skip missing keys
_original_load_schedulers = Optimizers.load_schedulers

def patched_load_schedulers(self, dict_state):
    """Load schedulers, skipping any missing keys (for cross-model loading)."""
    skipped = []
    for k, v in dict_state.items():
        if k in self.schedulers:
            self.schedulers[k].load_state_dict(v)
        else:
            skipped.append(k)

    if skipped:
        print(f"[yellow]Skipped loading schedulers for: {skipped} (not in current model)[/yellow]")

Optimizers.load_schedulers = patched_load_schedulers

# Monkey patch Optimizers.load_optimizers to skip missing keys
_original_load_optimizers = Optimizers.load_optimizers

def patched_load_optimizers(self, dict_state):
    """Load optimizers, skipping any missing keys (for cross-model loading)."""
    skipped = []
    for k, v in dict_state.items():
        if k in self.optimizers:
            self.optimizers[k].load_state_dict(v)
        else:
            skipped.append(k)

    if skipped:
        print(f"[yellow]Skipped loading optimizers for: {skipped} (not in current model)[/yellow]")

Optimizers.load_optimizers = patched_load_optimizers

# Monkey patch Trainer._load_checkpoint to reset step for h2g
_original_load_checkpoint = Trainer._load_checkpoint

def patched_load_checkpoint(self):
    """Load checkpoint, but reset step to 0 for h2g method."""
    _original_load_checkpoint(self)

    # Reset step to 0 for h2g (Phase 2 grouping training)
    # This is needed when loading Nerfacto checkpoint into h2g
    method_name = getattr(self.config, 'method_name', '')
    h2g_methods = ['h2g']
    if method_name in h2g_methods and self._start_step > 0:
        print(f"[cyan]Resetting step from {self._start_step} to 0 for {method_name} grouping training[/cyan]")
        self._start_step = 0

Trainer._load_checkpoint = patched_load_checkpoint

if __name__ == "__main__":
    entrypoint()
