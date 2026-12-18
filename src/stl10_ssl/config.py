from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_ROOT = DATA_ROOT / "raw"
RESULTS_ROOT = PROJECT_ROOT / "results"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints"

CLASS_NAMES = [
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck",
]

STL10_URL = "https://cs.stanford.edu/~acoates/stl10/"
ARCHIVE_URL = "https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"


@dataclass(frozen=True)
class RunConfig:
    seed: int = 42
    image_size: int = 48
    patch_size: int = 8
    mask_ratio: float = 0.50
    embedding_dim: int = 128
    max_unlabeled: int = 25_000
    batch_size: int = 128
    pretrain_epochs: int = 15
    learning_rate: float = 1e-3
    num_workers: int = 0
    probe_c: float = 1.0

    def validate(self) -> None:
        if self.image_size % self.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size.")
        if not 0 < self.mask_ratio < 1:
            raise ValueError("mask_ratio must be strictly between 0 and 1.")
        if self.max_unlabeled < 1 or self.batch_size < 1 or self.pretrain_epochs < 1:
            raise ValueError("Sample size, batch size and epochs must be positive.")
