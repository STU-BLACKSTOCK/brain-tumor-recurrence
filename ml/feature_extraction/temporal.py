"""Longitudinal temporal tumor-volume change features (scans dated <= T0 only)."""
from __future__ import annotations

from typing import Mapping, Optional

import numpy as np


def temporal_features(
    prev: Optional[Mapping[str, float]],
    curr: Mapping[str, float],
    days_between: Optional[float] = None,
    eps_ml: float = 0.05,
) -> dict[str, float]:
    """Compute longitudinal volume deltas between an earlier scan (`prev`) and `T0` (`curr`)."""
    names = list(curr)
    if prev is None:
        return {
            "tmp_has_prior": 0.0,
            "tmp_days_between": float("nan"),
            **{f"tmp_{n}_abs_change_ml": float("nan") for n in names},
            **{f"tmp_{n}_log_ratio": float("nan") for n in names},
            **{f"tmp_{n}_rate_ml_per_30d": float("nan") for n in names},
        }
    dt = float(days_between) if days_between is not None else float("nan")
    out: dict[str, float] = {"tmp_has_prior": 1.0, "tmp_days_between": dt}
    for n in names:
        a = float(prev.get(n, 0.0))
        b = float(curr[n])
        out[f"tmp_{n}_abs_change_ml"] = b - a
        out[f"tmp_{n}_log_ratio"] = float(np.log((b + eps_ml) / (a + eps_ml)))
        out[f"tmp_{n}_rate_ml_per_30d"] = (b - a) / dt * 30.0 if (np.isfinite(dt) and dt > 0) else float("nan")
    return out
