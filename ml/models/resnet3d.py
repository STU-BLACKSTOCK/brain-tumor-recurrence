"""Model 3: 3D ResNet-18 backbone and tumor-centered crop extractor for MRI recurrence modeling."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def extract_tumor_crop_with_box(
    volumes: list[np.ndarray],
    mask: Optional[np.ndarray] = None,
    crop_size: tuple[int, int, int] = (96, 96, 96),
) -> tuple[np.ndarray, dict]:
    """Extract a [C, D, H, W] crop centered on tumor mask alongside full-volume crop placement metadata."""
    ref = volumes[0]
    shape = ref.shape
    if mask is not None and (mask > 0).any():
        coords = np.argwhere(mask > 0)
        center = coords.mean(axis=0).round().astype(int)
    else:
        nz = np.argwhere(ref != 0)
        center = nz.mean(axis=0).round().astype(int) if len(nz) else np.array(shape) // 2

    src_slices = []
    dst_slices = []
    for dim in range(3):
        half = crop_size[dim] // 2
        s0 = int(center[dim]) - half
        s1 = s0 + crop_size[dim]
        d0 = max(0, -s0)
        s0_c = max(0, s0)
        s1_c = min(shape[dim], s1)
        d1 = d0 + (s1_c - s0_c)
        src_slices.append(slice(s0_c, s1_c))
        dst_slices.append(slice(d0, d1))

    cropped = []
    for v in volumes:
        out = np.zeros(crop_size, dtype=np.float32)
        out[tuple(dst_slices)] = v[tuple(src_slices)].astype(np.float32)
        cropped.append(out)
    box = {
        "vol_shape": [int(x) for x in shape],
        "src_slices": [[int(s.start), int(s.stop)] for s in src_slices],
        "dst_slices": [[int(d.start), int(d.stop)] for d in dst_slices],
    }
    return np.stack(cropped, axis=0), box


def extract_tumor_crop(
    volumes: list[np.ndarray],
    mask: Optional[np.ndarray] = None,
    crop_size: tuple[int, int, int] = (96, 96, 96),
) -> np.ndarray:
    """Extract a [C, D, H, W] crop centered on the tumor mask (or brain center if mask empty/None)."""
    crop, _ = extract_tumor_crop_with_box(volumes, mask=mask, crop_size=crop_size)
    return crop


class BasicBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.GroupNorm(8, out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.GroupNorm(8, out_ch)
        self.downsample = (
            nn.Sequential(nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.GroupNorm(8, out_ch))
            if (stride != 1 or in_ch != out_ch)
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet3D18(nn.Module):
    """Lightweight 3D ResNet-18 returning either 512-d embeddings or binary recurrence logits."""

    def __init__(self, in_channels: int = 4, proj_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(64, 64, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.proj = nn.Sequential(nn.Linear(512, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(proj_dim, 1)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock3D(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.pool(x).flatten(1)  # [B, 512]

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.forward_features(x))  # [B, proj_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_embedding(x)).squeeze(1)  # [B] logits
