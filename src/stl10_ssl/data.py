from __future__ import annotations

import random
from pathlib import Path

from .runtime import configure_torch_dlls

configure_torch_dlls()
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import STL10

from .config import RAW_ROOT, RunConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def image_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])


def seeded_subset(dataset: Dataset, max_samples: int, seed: int) -> Subset:
    if max_samples < 1:
        raise ValueError("max_samples must be positive.")
    count = min(max_samples, len(dataset))
    indices = np.random.default_rng(seed).choice(len(dataset), size=count, replace=False)
    return Subset(dataset, sorted(indices.tolist()))


def make_patch_mask(
    images: torch.Tensor, patch_size: int, mask_ratio: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Return a binary pixel mask where 1 marks patches hidden from the encoder."""
    if images.ndim != 4:
        raise ValueError("Expected images shaped [batch, channels, height, width].")
    _, _, height, width = images.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Image height and width must be divisible by patch_size.")
    grid_h, grid_w = height // patch_size, width // patch_size
    num_patches = grid_h * grid_w
    masked = max(1, int(round(num_patches * mask_ratio)))
    scores = torch.rand((images.shape[0], num_patches), generator=generator, device=images.device)
    patch_mask = torch.zeros_like(scores)
    patch_mask.scatter_(1, scores.argsort(dim=1)[:, :masked], 1.0)
    pixel_mask = patch_mask.view(-1, 1, grid_h, grid_w).repeat_interleave(patch_size, 2).repeat_interleave(patch_size, 3)
    return pixel_mask


def build_dataloaders(config: RunConfig, root: Path = RAW_ROOT) -> dict[str, DataLoader]:
    transform = image_transform(config.image_size)
    unlabeled = STL10(root=str(root), split="unlabeled", transform=transform, download=False)
    labeled_train = STL10(root=str(root), split="train", folds=0, transform=transform, download=False)
    labeled_test = STL10(root=str(root), split="test", transform=transform, download=False)
    common = {"batch_size": config.batch_size, "num_workers": config.num_workers, "pin_memory": False}
    return {
        "unlabeled": DataLoader(seeded_subset(unlabeled, config.max_unlabeled, config.seed), shuffle=True, **common),
        "probe_train": DataLoader(labeled_train, shuffle=False, **common),
        "probe_test": DataLoader(labeled_test, shuffle=False, **common),
    }
