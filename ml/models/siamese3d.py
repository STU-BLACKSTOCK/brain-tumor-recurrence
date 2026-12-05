"""Model 4: Longitudinal Siamese 3D CNN comparing earlier (T-1) and current (T0) MRI crops."""
from __future__ import annotations

import torch
import torch.nn as nn


class SiameseDelta3D(nn.Module):
    """Shared 3D encoder on (T-1, T0) crops -> [f0, f0-f1, |f0-f1|, days_between, has_prior] -> logit."""

    def __init__(self, encoder: nn.Module, d_enc: int = 512, d_out: int = 128, dropout: float = 0.3):
        super().__init__()
        self.encoder = encoder
        self.proj = nn.Sequential(
            nn.Linear(3 * d_enc + 2, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(d_out, 1)

    def forward_embedding(
        self,
        x_prev: torch.Tensor,
        x_t0: torch.Tensor,
        days_between: torch.Tensor,
        has_prior: torch.Tensor,
    ) -> torch.Tensor:
        f0 = self.encoder.forward_features(x_t0)
        f1 = self.encoder.forward_features(x_prev) * has_prior.unsqueeze(1).float()
        dt_scaled = (days_between.float() / 180.0) * has_prior.float()
        z = torch.cat([f0, f0 - f1, (f0 - f1).abs(), dt_scaled.unsqueeze(1), has_prior.float().unsqueeze(1)], dim=1)
        return self.proj(z)

    def forward(
        self,
        x_prev: torch.Tensor,
        x_t0: torch.Tensor,
        days_between: torch.Tensor,
        has_prior: torch.Tensor,
    ) -> torch.Tensor:
        return self.head(self.forward_embedding(x_prev, x_t0, days_between, has_prior)).squeeze(1)
