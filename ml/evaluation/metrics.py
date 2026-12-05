"""Evaluation metrics, patient-grouped bootstrap CIs, and metrics.json serialization."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using uniform probability bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return float("nan")
    bins = np.minimum((np.clip(p, 0.0, 1.0) * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += float(m.mean() * abs(y[m].mean() - p[m].mean()))
    return float(ece)


def evaluate_binary(y, p, threshold: float = 0.5) -> dict:
    """Compute held-out binary classification and calibration metrics."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) >= 2
    return {
        "roc_auc": float(roc_auc_score(y, p)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if has_both else float("nan"),
        "accuracy": float(accuracy_score(y, yhat)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def bootstrap_ci_by_patient(
    y,
    p,
    groups,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, int]:
    """Resample PATIENTS (not rows) with replacement for valid confidence intervals."""
    rng = np.random.default_rng(seed)
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    ids = np.unique(groups)
    index_of = {g: np.flatnonzero(groups == g) for g in ids}
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([index_of[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(float(metric(y[idx], p[idx])))
    if not stats:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), len(stats)


def _thin(a: np.ndarray, b: np.ndarray, max_points: int = 200) -> tuple[list[float], list[float]]:
    idx = np.unique(np.linspace(0, len(a) - 1, min(len(a), max_points)).astype(int))
    return [float(a[i]) for i in idx], [float(b[i]) for i in idx]


def build_metrics_json(
    y,
    p,
    threshold: float = 0.5,
    *,
    model_version: str,
    split: str,
    shap_importance: Optional[list[dict]] = None,
    model_comparison: Optional[list[dict]] = None,
) -> dict:
    """Build evaluation payload matching API_DOCUMENTATION.md section 7 and Insights.tsx."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    m = evaluate_binary(y, p, threshold)
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    n_bins = max(2, min(5, len(y) // 4))
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    scalar_keys = (
        "roc_auc",
        "pr_auc",
        "accuracy",
        "precision",
        "recall",
        "sensitivity",
        "specificity",
        "f1",
        "brier",
    )
    out: dict = {
        "model_version": model_version,
        "split": split,
        "n_samples": int(len(y)),
        "scalars": {k: None if np.isnan(m[k]) else m[k] for k in scalar_keys},
        "roc": dict(zip(("fpr", "tpr"), _thin(fpr, tpr))),
        "pr": dict(zip(("recall", "precision"), _thin(recall, precision))),
        "calibration": {
            "mean_predicted": [float(v) for v in mean_pred],
            "fraction_positive": [float(v) for v in frac_pos],
        },
        "confusion_matrix": m["confusion_matrix"],
    }
    if shap_importance:
        out["shap_importance"] = shap_importance
    if model_comparison:
        out["model_comparison"] = model_comparison
    return out


def write_metrics_json(path: str | Path, metrics: dict) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return dest
