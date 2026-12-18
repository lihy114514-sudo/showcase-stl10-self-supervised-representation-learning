from __future__ import annotations

from .runtime import configure_torch_dlls

configure_torch_dlls()
import torch
from torch import nn


class MaskedConvAutoencoder(nn.Module):
    """Small image reconstruction model designed for reproducible CPU experiments."""

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, embedding_dim, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(embedding_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embedding_dim, 96, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(96, 48, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(48, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images).mean(dim=(2, 3))

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.encoder(images)
        return self.decoder(feature_map), feature_map.mean(dim=(2, 3))
