import numpy as np
import torch
from torch.utils.data import TensorDataset

from stl10_ssl.data import make_patch_mask, seeded_subset


def test_patch_mask_has_expected_shape_and_ratio() -> None:
    images = torch.zeros((2, 3, 48, 48))
    mask = make_patch_mask(images, patch_size=8, mask_ratio=0.5, generator=torch.Generator().manual_seed(42))
    assert mask.shape == (2, 1, 48, 48)
    assert mask.unique().tolist() == [0.0, 1.0]
    assert mask.mean().item() == 0.5


def test_seeded_subset_is_deterministic_and_bounded() -> None:
    dataset = TensorDataset(torch.arange(20), torch.arange(20))
    one = seeded_subset(dataset, max_samples=8, seed=42)
    two = seeded_subset(dataset, max_samples=8, seed=42)
    assert one.indices == two.indices
    assert len(seeded_subset(dataset, max_samples=99, seed=1)) == 20
