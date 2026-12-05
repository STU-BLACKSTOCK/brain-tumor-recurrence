import json
import numpy as np
import pandas as pd

from ml.evaluation.metrics import bootstrap_ci_by_patient, build_metrics_json, evaluate_binary, write_metrics_json
from ml.training.cv import grouped_oof_predictions, make_label, nested_grouped_cv


def test_make_label_horizon_and_exclusions():
    t0 = pd.Timestamp("2025-01-01")
    assert make_label(t0, pd.Timestamp("2024-12-15"), pd.Timestamp("2025-12-01")) == (None, "already_progressed_at_T0")
    assert make_label(t0, pd.Timestamp("2025-05-01"), pd.Timestamp("2025-12-01")) == (1, "event_within_horizon")
    assert make_label(t0, pd.Timestamp("2025-09-01"), pd.Timestamp("2025-12-01")) == (0, "event_free_through_horizon")
    assert make_label(t0, None, pd.Timestamp("2025-09-01")) == (0, "event_free_through_horizon")
    assert make_label(t0, None, pd.Timestamp("2025-03-01")) == (None, "censored_before_horizon")


def test_leakage_sanity_pure_noise_vs_planted_signal():
    rng = np.random.default_rng(7)
    n_patients = 60
    groups = np.repeat(np.arange(n_patients), 2)
    y_pat = rng.integers(0, 2, size=n_patients)
    y = np.repeat(y_pat, 2)

    X_noise = rng.normal(size=(len(y), 200))
    oof_noise, _ = grouped_oof_predictions(X_noise, y, groups, n_splits=5, seed=42)
    auc_noise = evaluate_binary(y, oof_noise)["roc_auc"]
    assert 0.35 <= auc_noise <= 0.65

    X_sig = X_noise.copy()
    X_sig[:, 0] += 2.0 * (y - 0.5)
    oof_sig, _ = nested_grouped_cv(X_sig, y, groups, outer_splits=5, inner_splits=3, seed=42)
    m_sig = evaluate_binary(y, oof_sig)
    assert m_sig["roc_auc"] > 0.85

    lo, hi, n_ok = bootstrap_ci_by_patient(y, oof_sig, groups, lambda yt, pt: evaluate_binary(yt, pt)["roc_auc"], n_boot=100)
    assert n_ok == 100 and lo <= m_sig["roc_auc"] <= hi


def test_metrics_json_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=40)
    p = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.15, size=40), 0.01, 0.99)
    m = build_metrics_json(
        y,
        p,
        0.5,
        model_version="test-0.1.0",
        split="oof",
        shap_importance=[{"feature": "age", "mean_abs_shap": 0.12}],
        model_comparison=[{"model": "clinical", "roc_auc": 0.75, "pr_auc": 0.65, "f1": 0.6}],
    )
    out = write_metrics_json(tmp_path / "metrics.json", m)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["model_version"] == "test-0.1.0"
    assert set(["roc_auc", "pr_auc", "accuracy", "f1", "brier"]).issubset(loaded["scalars"])
    assert len(loaded["confusion_matrix"]) == 2
