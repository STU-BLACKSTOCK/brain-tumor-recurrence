"""Train & evaluate Model 2 (Clinical + PyRadiomics) on CFB-GBM (n=181, T0=t0).

Compares strictly inside patient-grouped dev CV, selects on dev OOF PR-AUC/Brier,
and evaluates ONCE on the frozen held-out test split:
  - Model 1 (CFB Clinical-only)
  - Model 2a (CFB Clinical + 3D Shape Biomarkers)
  - Model 2b (CFB Clinical + Full t0 PyRadiomics T1ce + FLAIR, selected inside CV)
"""
from __future__ import annotations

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
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation.metrics import bootstrap_ci_by_patient, build_metrics_json, evaluate_binary, write_metrics_json
from ml.feature_extraction.clinical import encode_clinical_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CFB_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "cfb_gbm"
CKPT_DIR = PROJECT_ROOT / "ml" / "checkpoints" / "radiomics_cfb-0.2.0"
SEED = 42


def _make_lr_pipe(k_features: int | str = 15, c_val: float = 0.2) -> Pipeline:
    steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("var", VarianceThreshold(1e-8)),
        ("scale", StandardScaler()),
    ]
    if k_features != "all":
        steps.append(("select", SelectKBest(f_classif, k=k_features)))
    steps.append(("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, random_state=SEED)))
    return Pipeline(steps)


def _make_xgb_pipe(n_pos: int, n_neg: int, k_features: int | str = 20) -> Pipeline:
    steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("var", VarianceThreshold(1e-8)),
        ("scale", StandardScaler()),
    ]
    if k_features != "all":
        steps.append(("select", SelectKBest(f_classif, k=k_features)))
    steps.append((
        "clf",
        xgb.XGBClassifier(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=2,
            min_child_weight=4,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=8.0,
            scale_pos_weight=n_neg / max(n_pos, 1),
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=1,
        ),
    ))
    return Pipeline(steps)


def _oof_eval(X: pd.DataFrame, y: np.ndarray, pids: np.ndarray, splits: dict, kind: str, k_features: int | str) -> np.ndarray:
    pid_to_idx = {p: i for i, p in enumerate(pids)}
    oof = np.full(len(y), np.nan)
    for fold_info in splits["dev_cv_folds"].values():
        tr = [pid_to_idx[p] for p in fold_info["train_patients"]]
        va = [pid_to_idx[p] for p in fold_info["val_patients"]]
        n_pos = int(y[tr].sum())
        pipe = _make_lr_pipe(k_features=k_features) if kind == "lr" else _make_xgb_pipe(n_pos, len(tr) - n_pos, k_features=k_features)
        cal = CalibratedClassifierCV(pipe, cv=3, method="sigmoid")
        cal.fit(X.iloc[tr], y[tr])
        oof[va] = cal.predict_proba(X.iloc[va])[:, 1]
    return oof


def run_cfb_training() -> dict:
    patients = pd.read_csv(CFB_DIR / "patients.csv")
    rad = pd.read_csv(CFB_DIR / "radiomics_t0.csv")
    labels = pd.read_csv(CFB_DIR / "labels.csv")
    splits = json.loads((CFB_DIR / "splits.json").read_text(encoding="utf-8"))

    df = patients.merge(rad.drop(columns=["patient_id"]), on="sample_id").merge(labels[["sample_id", "y_6m"]], on="sample_id")
    X_clin = encode_clinical_dataframe(df)
    X_clin["clin_bmi"] = df["bmi"].astype(float)

    rad_cols = [c for c in df.columns if c.startswith("rad_")]
    shape_cols = [c for c in rad_cols if "_shape_" in c]

    X_m1 = X_clin
    X_m2_shape = pd.concat([X_clin, df[shape_cols]], axis=1)
    X_m2_full = pd.concat([X_clin, df[rad_cols]], axis=1)

    y_all = df["y_6m"].to_numpy()
    pids = df["patient_id"].to_numpy()
    dev_mask = df["patient_id"].isin(set(splits["dev_patients"])).to_numpy()
    test_mask = df["patient_id"].isin(set(splits["test_patients"])).to_numpy()
    y_dev, y_test = y_all[dev_mask], y_all[test_mask]

    candidates = [
        ("Model 1: Clinical-only (LR)", X_m1, "lr", "all"),
        ("Model 1: Clinical-only (XGB)", X_m1, "xgb", "all"),
        ("Model 2a: Clinical + 3D Shape (LR)", X_m2_shape, "lr", 12),
        ("Model 2a: Clinical + 3D Shape (XGB)", X_m2_shape, "xgb", 12),
        ("Model 2b: Clinical + PyRadiomics (LR)", X_m2_full, "lr", 20),
        ("Model 2b: Clinical + PyRadiomics (XGB)", X_m2_full, "xgb", 20),
    ]

    dev_results = []
    for name, X_mat, kind, kf in candidates:
        oof = _oof_eval(X_mat, y_all, pids, splits, kind, kf)
        p_dev = oof[dev_mask]
        m = evaluate_binary(y_dev, p_dev, 0.5)
        roc_ci = bootstrap_ci_by_patient(y_dev, p_dev, pids[dev_mask], lambda yt, pt: evaluate_binary(yt, pt)["roc_auc"], n_boot=400)
        pr_ci = bootstrap_ci_by_patient(y_dev, p_dev, pids[dev_mask], lambda yt, pt: evaluate_binary(yt, pt)["pr_auc"], n_boot=400)
        dev_results.append((name, X_mat, kind, kf, p_dev, m, roc_ci, pr_ci))

    # Select winner strictly on dev OOF PR-AUC (with Brier tiebreaker)
    best = max(dev_results, key=lambda r: (r[5]["pr_auc"], -r[5]["brier"]))
    win_name, X_win, win_kind, win_k, p_dev_win, m_dev_win, roc_ci, pr_ci = best

    validated_thr = None
    if m_dev_win["roc_auc"] >= 0.55:
        validated_thr = max(
            (round(float(t), 3) for t in np.linspace(0.30, 0.75, 46)),
            key=lambda t: f1_score(y_dev, (p_dev_win >= t).astype(int), zero_division=0),
        )
    eval_thr = validated_thr if validated_thr is not None else 0.5

    # Fit all candidates on dev and evaluate once on frozen held-out test for ablation table
    comparison = []
    test_probs_win = None
    final_model = None
    explainer_pipe = None
    for name, X_mat, kind, kf, _, _, _, _ in dev_results:
        n_pos = int(y_dev.sum())
        pipe = _make_lr_pipe(k_features=kf) if kind == "lr" else _make_xgb_pipe(n_pos, len(y_dev) - n_pos, k_features=kf)
        cal = CalibratedClassifierCV(pipe, cv=5, method="sigmoid").fit(X_mat.iloc[dev_mask], y_dev)
        p_te = cal.predict_proba(X_mat.iloc[test_mask])[:, 1]
        m_te = evaluate_binary(y_test, p_te, eval_thr)
        label = f"{name} (selected)" if name == win_name else name
        comparison.append({"model": label, "roc_auc": round(m_te["roc_auc"], 4), "pr_auc": round(m_te["pr_auc"], 4), "f1": round(m_te["f1"], 4)})
        if name == win_name:
            test_probs_win = p_te
            final_model = cal
            explainer_pipe = (
                _make_lr_pipe(k_features=kf) if kind == "lr" else _make_xgb_pipe(n_pos, len(y_dev) - n_pos, k_features=kf)
            ).fit(X_mat.iloc[dev_mask], y_dev)

    assert test_probs_win is not None and final_model is not None and explainer_pipe is not None
    m_test = evaluate_binary(y_test, test_probs_win, eval_thr)

    # SHAP on selected features in explainer_pipe
    X_dev_t = explainer_pipe[:-1].transform(X_win.iloc[dev_mask])
    X_test_t = explainer_pipe[:-1].transform(X_win.iloc[test_mask])
    feat_names = np.array(list(X_win.columns))
    feat_names = feat_names[explainer_pipe.named_steps["var"].get_support()]
    if "select" in explainer_pipe.named_steps:
        feat_names = feat_names[explainer_pipe.named_steps["select"].get_support()]
    if win_kind == "xgb":
        sv = np.asarray(shap.TreeExplainer(explainer_pipe.named_steps["clf"]).shap_values(X_test_t))
    else:
        sv = np.asarray(shap.LinearExplainer(explainer_pipe.named_steps["clf"], X_dev_t).shap_values(X_test_t))
    shap_imp = sorted(
        [{"feature": str(f), "mean_abs_shap": round(float(v), 5)} for f, v in zip(feat_names, np.abs(sv).mean(axis=0)) if v > 0],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )[:15]

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = CKPT_DIR / "model.joblib"
    joblib.dump(
        {
            "model": final_model,
            "explainer_pipe": explainer_pipe,
            "model_type": f"radiomics_{win_kind}",
            "feature_names": feat_names.tolist(),
            "background": X_dev_t.tolist(),
        },
        weights_path,
    )
    (CKPT_DIR / "features.json").write_text(
        json.dumps({"features": list(X_win.columns), "input_modalities": ["clinical", "T1ce", "FLAIR"], "requires_imaging": True}, indent=2),
        encoding="utf-8",
    )

    h = hashlib.sha256()
    with open(weights_path, "rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)

    metrics = build_metrics_json(
        y_test,
        test_probs_win,
        eval_thr,
        model_version="radiomics-cfb-0.2.0",
        split=f"heldout_test (CFB-GBM, n={len(y_test)}; dev_oof n={len(y_dev)})",
        shap_importance=shap_imp,
        model_comparison=comparison,
    )
    metrics["dev_oof"] = {
        "n_samples": int(len(y_dev)),
        "winner": win_name,
        "roc_auc": round(m_dev_win["roc_auc"], 4),
        "roc_auc_95ci": [round(roc_ci[0], 4), round(roc_ci[1], 4)],
        "pr_auc": round(m_dev_win["pr_auc"], 4),
        "pr_auc_95ci": [round(pr_ci[0], 4), round(pr_ci[1], 4)],
        "brier": round(m_dev_win["brier"], 4),
        "threshold_validated": validated_thr,
    }
    write_metrics_json(CKPT_DIR / "metrics.json", metrics)

    manifest = {
        "name": "radiomics_cfb",
        "version": "radiomics-cfb-0.2.0",
        "horizon_months": 6,
        "threshold": validated_thr,
        "architecture": win_name,
        "input_modalities": ["clinical", "T1ce", "FLAIR"],
        "requires_imaging": True,
        "weights": "model.joblib",
        "weights_sha256": h.hexdigest(),
        "feature_schema": "features.json",
        "trained_on": f"CFB-GBM (TCIA 10.7937/v9pn-2f200, dev n={len(y_dev)}, test n={len(y_test)})",
        "metrics_file": "metrics.json",
    }
    (CKPT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (CKPT_DIR / "requirements-lock.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")

    return {
        "dev_summary": [
            {"model": r[0], "roc_auc": round(r[5]["roc_auc"], 4), "pr_auc": round(r[5]["pr_auc"], 4), "brier": round(r[5]["brier"], 4)}
            for r in dev_results
        ],
        "selected": win_name,
        "validated_threshold": validated_thr,
        "dev_oof_ci": {"roc_auc": [round(x, 4) for x in roc_ci[:2]], "pr_auc": [round(x, 4) for x in pr_ci[:2]]},
        "heldout_test": m_test,
        "comparison_table": comparison,
        "top_shap": shap_imp[:8],
    }


if __name__ == "__main__":
    print(json.dumps(run_cfb_training(), indent=2, default=float))
