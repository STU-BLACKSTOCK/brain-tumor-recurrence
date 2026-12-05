"""Train Model 1: Clinical-Only Tabular Baselines (LogisticRegression vs XGBoost)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation.metrics import bootstrap_ci_by_patient, build_metrics_json, evaluate_binary, write_metrics_json
from ml.feature_extraction.clinical import CLINICAL_FEATURE_NAMES, encode_clinical_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
SEED = 42


def _make_logreg(c_val: float = 0.25) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])


def _make_xgb(n_pos: int, n_neg: int, max_depth: int = 2, reg_lambda: float = 8.0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("clf", xgb.XGBClassifier(
            n_estimators=120,
            learning_rate=0.03,
            max_depth=max_depth,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=reg_lambda,
            scale_pos_weight=n_neg / max(n_pos, 1),
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=1,
        )),
    ])


def _select_threshold_youden_or_f1(y: np.ndarray, p: np.ndarray) -> float:
    best_thr, best_score = 0.5, -1.0
    for thr in np.linspace(0.25, 0.75, 51):
        score = f1_score(y, (p >= thr).astype(int), zero_division=0)
        if score > best_score:
            best_score, best_thr = score, float(round(thr, 3))
    return best_thr


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_training(ckpt_name: str = "clinical_mu-0.1.0", version: str = "clinical-mu-0.1.0") -> dict:
    ckpt_dir = PROJECT_ROOT / "ml" / "checkpoints" / ckpt_name
    patients = pd.read_csv(PROCESSED_DIR / "patients.csv")
    labels = pd.read_csv(PROCESSED_DIR / "labels.csv")
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    ds_name = str(patients["dataset"].iloc[0]) if "dataset" in patients.columns else "cohort"

    df = patients.merge(labels[["sample_id", "y_6m"]], on="sample_id", how="inner")
    X_all = encode_clinical_dataframe(df)
    y_all = df["y_6m"].to_numpy()
    pids = df["patient_id"].to_numpy()

    dev_set = set(splits["dev_patients"])
    test_set = set(splits["test_patients"])
    dev_mask = df["patient_id"].isin(dev_set).to_numpy()
    test_mask = df["patient_id"].isin(test_set).to_numpy()

    # Evaluate both candidate families strictly on dev 5-fold CV
    pid_to_idx = {pid: idx for idx, pid in enumerate(pids)}
    oof_lr = np.full(len(df), np.nan)
    oof_xgb = np.full(len(df), np.nan)

    for fold_str, fold_info in splits["dev_cv_folds"].items():
        tr_idx = [pid_to_idx[p] for p in fold_info["train_patients"]]
        va_idx = [pid_to_idx[p] for p in fold_info["val_patients"]]
        assert set(pids[tr_idx]).isdisjoint(set(pids[va_idx]))

        lr = CalibratedClassifierCV(_make_logreg(0.25), cv=3, method="sigmoid")
        lr.fit(X_all.iloc[tr_idx], y_all[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X_all.iloc[va_idx])[:, 1]

        n_pos = int(y_all[tr_idx].sum())
        n_neg = int(len(tr_idx) - n_pos)
        xgbm = CalibratedClassifierCV(_make_xgb(n_pos, n_neg), cv=3, method="sigmoid")
        xgbm.fit(X_all.iloc[tr_idx], y_all[tr_idx])
        oof_xgb[va_idx] = xgbm.predict_proba(X_all.iloc[va_idx])[:, 1]

    y_dev = y_all[dev_mask]
    p_dev_lr = oof_lr[dev_mask]
    p_dev_xgb = oof_xgb[dev_mask]

    m_lr = evaluate_binary(y_dev, p_dev_lr, 0.5)
    m_xgb = evaluate_binary(y_dev, p_dev_xgb, 0.5)

    # Parsimony selection on dev OOF PR-AUC & Brier
    use_xgb = (m_xgb["pr_auc"] > m_lr["pr_auc"] + 0.02) and (m_xgb["brier"] <= m_lr["brier"] + 0.02)
    winner_name = "clinical_xgb" if use_xgb else "clinical_logreg"
    p_dev_win = p_dev_xgb if use_xgb else p_dev_lr
    win_dev_auc = m_xgb["roc_auc"] if use_xgb else m_lr["roc_auc"]
    # Only release a validated decision threshold if dev OOF discrimination exceeds chance (0.55);
    # evaluate held-out thresholded metrics at 0.50 for reporting while keeping manifest threshold null.
    validated_thr = _select_threshold_youden_or_f1(y_dev, p_dev_win) if win_dev_auc >= 0.55 else None
    eval_thr = validated_thr if validated_thr is not None else 0.5

    # Fit final calibrated model + uncalibrated explainer estimator on all 30 dev patients
    X_dev, X_test = X_all.iloc[dev_mask], X_all.iloc[test_mask]
    y_test = y_all[test_mask]

    if use_xgb:
        base = _make_xgb(int(y_dev.sum()), int(len(y_dev) - y_dev.sum()))
    else:
        base = _make_logreg(0.25)

    final_model = CalibratedClassifierCV(base, cv=5, method="sigmoid")
    final_model.fit(X_dev, y_dev)

    # Fit matching uncalibrated pipeline on X_dev solely for deterministic SHAP attributions
    explainer_pipe = _make_xgb(int(y_dev.sum()), int(len(y_dev) - y_dev.sum())) if use_xgb else _make_logreg(0.25)
    explainer_pipe.fit(X_dev, y_dev)

    # Evaluate ONCE on frozen held-out test set
    p_test = final_model.predict_proba(X_test)[:, 1]
    m_test = evaluate_binary(y_test, p_test, eval_thr)

    # Patient-grouped bootstrap 95% CI on dev OOF (larger n=30) and test (n=10)
    dev_roc_ci = bootstrap_ci_by_patient(y_dev, p_dev_win, pids[dev_mask], lambda yt, pt: evaluate_binary(yt, pt)["roc_auc"], n_boot=500)
    dev_pr_ci = bootstrap_ci_by_patient(y_dev, p_dev_win, pids[dev_mask], lambda yt, pt: evaluate_binary(yt, pt)["pr_auc"], n_boot=500)

    # Global SHAP importance on held-out test set using transformed features
    X_dev_t = explainer_pipe[:-1].transform(X_dev)
    X_test_t = explainer_pipe[:-1].transform(X_test)
    if use_xgb:
        sv = shap.TreeExplainer(explainer_pipe.named_steps["clf"]).shap_values(X_test_t)
    else:
        sv = shap.LinearExplainer(explainer_pipe.named_steps["clf"], X_dev_t).shap_values(X_test_t)
    sv = np.asarray(sv)
    mean_abs = np.abs(sv).mean(axis=0)
    shap_imp = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 5)} for f, v in zip(CLINICAL_FEATURE_NAMES, mean_abs) if v > 0],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    # Also compute held-out test comparison for the table (evaluated identically on frozen test split)
    lr_full = CalibratedClassifierCV(_make_logreg(0.25), cv=5, method="sigmoid").fit(X_dev, y_dev)
    xgb_full = CalibratedClassifierCV(_make_xgb(int(y_dev.sum()), int(len(y_dev) - y_dev.sum())), cv=5, method="sigmoid").fit(X_dev, y_dev)
    m_lr_te = evaluate_binary(y_test, lr_full.predict_proba(X_test)[:, 1], eval_thr)
    m_xgb_te = evaluate_binary(y_test, xgb_full.predict_proba(X_test)[:, 1], eval_thr)

    comparison = [
        {"model": "Model 1a: Clinical LogisticRegression (selected)" if not use_xgb else "Model 1a: Clinical LogisticRegression",
         "roc_auc": round(m_lr_te["roc_auc"], 4), "pr_auc": round(m_lr_te["pr_auc"], 4), "f1": round(m_lr_te["f1"], 4)},
        {"model": "Model 1b: Clinical XGBoost (selected)" if use_xgb else "Model 1b: Clinical XGBoost",
         "roc_auc": round(m_xgb_te["roc_auc"], 4), "pr_auc": round(m_xgb_te["pr_auc"], 4), "f1": round(m_xgb_te["f1"], 4)},
    ]

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / "model.joblib"
    bundle = {
        "model": final_model,
        "explainer_pipe": explainer_pipe,
        "model_type": winner_name,
        "feature_names": CLINICAL_FEATURE_NAMES,
        "background": X_dev_t.tolist(),
    }
    joblib.dump(bundle, weights_path)

    features_schema = {
        "features": CLINICAL_FEATURE_NAMES,
        "input_modalities": ["clinical"],
        "requires_imaging": False,
        "missing_policy": "median_imputation_with_missing_indicators",
    }
    (ckpt_dir / "features.json").write_text(json.dumps(features_schema, indent=2), encoding="utf-8")

    # Zero-refit external check on archived RHUH-GBM if available
    ext_eval = None
    rhuh_dir = PROCESSED_DIR / "rhuh_gbm"
    if ds_name == "MU-Glioma-Post" and (rhuh_dir / "patients.csv").is_file():
        ext_p = pd.read_csv(rhuh_dir / "patients.csv")
        ext_l = pd.read_csv(rhuh_dir / "labels.csv")
        ext_df = ext_p.merge(ext_l[["sample_id", "y_6m"]], on="sample_id", how="inner")
        X_ext = encode_clinical_dataframe(ext_df)
        y_ext = ext_df["y_6m"].to_numpy()
        p_ext = final_model.predict_proba(X_ext)[:, 1]
        ext_eval = evaluate_binary(y_ext, p_ext, eval_thr)

    metrics_payload = build_metrics_json(
        y_test,
        p_test,
        eval_thr,
        model_version=version,
        split=f"heldout_test ({ds_name}, n={len(y_test)}; dev_oof n={len(y_dev)})",
        shap_importance=shap_imp,
        model_comparison=comparison,
    )
    metrics_payload["dev_oof"] = {
        "n_samples": int(len(y_dev)),
        "roc_auc": round(evaluate_binary(y_dev, p_dev_win, eval_thr)["roc_auc"], 4),
        "roc_auc_95ci": [round(dev_roc_ci[0], 4), round(dev_roc_ci[1], 4)],
        "pr_auc": round(evaluate_binary(y_dev, p_dev_win, eval_thr)["pr_auc"], 4),
        "pr_auc_95ci": [round(dev_pr_ci[0], 4), round(dev_pr_ci[1], 4)],
        "brier": round(evaluate_binary(y_dev, p_dev_win, eval_thr)["brier"], 4),
        "threshold_validated": validated_thr,
    }
    if ext_eval is not None:
        metrics_payload["external_rhuh_gbm"] = ext_eval
    write_metrics_json(ckpt_dir / "metrics.json", metrics_payload)

    manifest = {
        "name": "clinical_baseline",
        "version": version,
        "horizon_months": 6,
        "threshold": validated_thr,
        "architecture": f"Calibrated {'XGBClassifier' if use_xgb else 'LogisticRegression'} (clinical-only)",
        "input_modalities": ["clinical"],
        "requires_imaging": False,
        "weights": "model.joblib",
        "weights_sha256": _sha256(weights_path),
        "feature_schema": "features.json",
        "trained_on": f"{ds_name} (dev n={len(y_dev)}, test n={len(y_test)})",
        "metrics_file": "metrics.json",
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (ckpt_dir / "requirements-lock.txt").write_text(freeze, encoding="utf-8")

    # Save raw OOF & held-out predictions for reproducibility
    pd.DataFrame({"patient_id": pids[dev_mask], "y_6m": y_dev, "p": p_dev_win}).to_csv(
        ckpt_dir / "dev_oof_predictions.csv", index=False
    )
    pd.DataFrame({"patient_id": pids[test_mask], "y_6m": y_test, "p": p_test}).to_csv(
        ckpt_dir / "test_predictions.csv", index=False
    )

    return {
        "winner": winner_name,
        "validated_threshold": validated_thr,
        "eval_threshold": eval_thr,
        "dev_oof_lr": m_lr,
        "dev_oof_xgb": m_xgb,
        "dev_oof_ci": {"roc_auc": dev_roc_ci[:2], "pr_auc": dev_pr_ci[:2]},
        "heldout_test": m_test,
        "external_rhuh_gbm": ext_eval,
        "top_shap": shap_imp[:5],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-name", default="clinical_mu-0.1.0")
    ap.add_argument("--version", default="clinical-mu-0.1.0")
    args = ap.parse_args()
    res = run_training(ckpt_name=args.ckpt_name, version=args.version)
    print(json.dumps(res, indent=2, default=float))
