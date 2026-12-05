"""Model 5: Multimodal fusion (concatenation, gated, and late-fusion probability stacking)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression


class BranchProj(nn.Module):
    def __init__(self, d_in: int, d_out: int = 64, p: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(p))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultimodalFusion(nn.Module):
    """Fuses branch embeddings with availability masks and modality dropout during training."""

    def __init__(
        self,
        dims: dict[str, int],
        d: int = 64,
        mode: str = "concat",
        p_drop_branch: float = 0.2,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.names = list(dims)
        self.mode = mode
        self.p_drop_branch = p_drop_branch
        self.proj = nn.ModuleDict({n: BranchProj(dims[n], d) for n in self.names})
        k = len(self.names)
        if mode == "gated":
            self.gate = nn.Linear(d * k, k)
        fused_dim = d * k + k if mode == "concat" else d
        self.head = nn.Sequential(nn.Linear(fused_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, inputs: dict[str, torch.Tensor], avail: dict[str, torch.Tensor]) -> torch.Tensor:
        a_stack = torch.stack([avail[n].float() for n in self.names], dim=1)  # [B, K]
        if self.training and self.p_drop_branch > 0:
            keep = (torch.rand_like(a_stack) > self.p_drop_branch).float()
            # Ensure at least one originally-available branch stays active per sample
            all_dropped = (a_stack * keep).sum(dim=1, keepdim=True) == 0
            a_eff_mat = torch.where(all_dropped, a_stack, a_stack * keep)
        else:
            a_eff_mat = a_stack

        zs = []
        for idx, n in enumerate(self.names):
            a_col = a_eff_mat[:, idx : idx + 1]
            zs.append(self.proj[n](inputs[n]) * a_col)

        if self.mode == "concat":
            fused = torch.cat(zs + [a_eff_mat], dim=1)
        else:
            gates = torch.sigmoid(self.gate(torch.cat(zs, dim=1))) * a_eff_mat
            fused = (gates.unsqueeze(2) * torch.stack(zs, dim=1)).sum(dim=1)
        return self.head(fused).squeeze(1)


class LateFusionStacker:
    """Low-variance late-fusion baseline stacking calibrated per-branch OOF probabilities."""

    def __init__(self, c_val: float = 0.5):
        self.clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000)

    def fit(self, probs_matrix: np.ndarray, y: np.ndarray) -> "LateFusionStacker":
        self.clf.fit(np.asarray(probs_matrix, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, probs_matrix: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(np.asarray(probs_matrix, dtype=float))[:, 1]
