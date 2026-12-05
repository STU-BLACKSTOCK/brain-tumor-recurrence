import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "ml" / "data" / "processed" / "cfb_gbm"
CKPT = ROOT / "ml" / "checkpoints" / "radiomics_cfb-0.2.0"


def test_cfb_processed_splits_and_zero_leakage():
    assert PROCESSED.exists(), "Run ml/data/prepare_cfb_gbm.py first"
    patients = pd.read_csv(PROCESSED / "patients.csv")
    rad = pd.read_csv(PROCESSED / "radiomics_t0.csv")
    labels = pd.read_csv(PROCESSED / "labels.csv")
    splits = json.loads((PROCESSED / "splits.json").read_text(encoding="utf-8"))

    assert len(labels) == 181
    assert len(patients) == 181
    assert len(rad) == 181
    assert len(splits["dev_patients"]) == 135
    assert len(splits["test_patients"]) == 46
    assert set(splits["dev_patients"]).isdisjoint(set(splits["test_patients"]))
    assert set(splits["dev_patients"]) | set(splits["test_patients"]) == set(labels["patient_id"])

    forbidden = ("_t1_", "_t2_", "rano", "survival", "progression", "size_t1", "size_t2", "reduction_rate")
    rad_cols = [c for c in rad.columns if c not in ("patient_id", "sample_id")]
    assert len(rad_cols) == 214
    assert all(c.startswith(("rad_T1ce_GTV_", "rad_FLAIR_GTV_")) for c in rad_cols)
    for col in list(patients.columns) + rad_cols:
        low = col.lower()
        assert not any(tok in low for tok in forbidden), f"Leakage token in column {col}"


def test_cfb_model2_checkpoint_contract():
    assert CKPT.exists(), "Run ml/training/train_cfb_radiomics.py first"
    manifest = json.loads((CKPT / "manifest.json").read_text(encoding="utf-8"))
    features = json.loads((CKPT / "features.json").read_text(encoding="utf-8"))["features"]
    metrics = json.loads((CKPT / "metrics.json").read_text(encoding="utf-8"))

    assert manifest["version"] == "radiomics-cfb-0.2.0"
    assert manifest["requires_imaging"] is True
    sha = hashlib.sha256((CKPT / manifest["weights"]).read_bytes()).hexdigest()
    assert sha == manifest["weights_sha256"]

    for key in ("scalars", "roc", "pr", "calibration", "confusion_matrix", "shap_importance", "model_comparison", "dev_oof"):
        assert key in metrics, f"Missing {key} in metrics.json"
    assert 0.5 <= metrics["scalars"]["roc_auc"] <= 1.0
    assert 0.5 <= metrics["scalars"]["pr_auc"] <= 1.0

    bundle = joblib.load(CKPT / manifest["weights"])
    dummy = pd.DataFrame(np.zeros((1, len(features)), dtype=float), columns=features)
    probs = bundle["model"].predict_proba(dummy)[:, 1]
    assert probs.shape == (1,)
    assert 0.0 <= float(probs[0]) <= 1.0
