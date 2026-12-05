"""Train Model 2: Clinical + Radiomics + Tumor Volume/Temporal Tabular Model.

Requires NIfTI volumes + segmentation masks under `ml/data/raw/mu_glioma_post/nifti/`
structured as `<patient_id>/Timepoint_1/{brain_t1n,brain_t1c,brain_t2w,brain_t2f,tumorMask}.nii.gz`.
All feature selection, scaling, and XGBoost regularization run strictly inside dev CV folds.
"""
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
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation.metrics import bootstrap_ci_by_patient, build_metrics_json, evaluate_binary, write_metrics_json
from ml.feature_extraction.clinical import encode_clinical_record
from ml.feature_extraction.radiomics import extract_multimodal_imaging_features
from ml.preprocessing.volume import preprocess_case, preprocess_volume
from ml.segmentation.metrics import region_volumes_ml, validate_mask_alignment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
CFG_PATH = PROJECT_ROOT / "ml" / "configs" / "preprocess.yaml"
RAD_CFG = PROJECT_ROOT / "ml" / "configs" / "radiomics.yaml"
MU_LABELS = {"NCR_NET": 1, "EDEMA_SNFH": 2, "ET": 3, "CAVITY": 4}
SEED = 42


def _find_mu_t0_files(nifti_root: Path, patient_id: str) -> tuple[dict[str, Path], Path] | None:
    tp_dir = nifti_root / patient_id / "Timepoint_1"
    if not tp_dir.is_dir():
        return None
    patterns = {"T1": "*t1n*.nii*", "T1ce": "*t1c*.nii*", "T2": "*t2w*.nii*", "FLAIR": "*t2f*.nii*"}
    mods: dict[str, Path] = {}
    for mod, pat in patterns.items():
        hits = sorted(tp_dir.glob(pat))
        if hits:
            mods[mod] = hits[0]
    masks = sorted(tp_dir.glob("*tumorMask*.nii*")) or sorted(tp_dir.glob("*mask*.nii*"))
    if not mods or not masks:
        return None
    return mods, masks[0]


def build_feature_table(nifti_root: Path, work_root: Path) -> pd.DataFrame:
    patients = pd.read_csv(PROCESSED_DIR / "patients.csv")
    labels = pd.read_csv(PROCESSED_DIR / "labels.csv")
    df = patients.merge(labels[["sample_id", "y_6m"]], on="sample_id", how="inner")

    rows: list[dict] = []
    for row in df.to_dict(orient="records"):
        pid = row["patient_id"]
        found = _find_mu_t0_files(nifti_root, pid)
        if found is None:
            continue
        mod_paths, mask_path = found
        prep_mask = work_root / pid / "preprocessed" / "tp0_mask.nii.gz"
        preproc_dir = work_root / pid / "preprocessed"
        cached_mods = {m: str(preproc_dir / f"tp0_{m.lower()}.nii.gz") for m in mod_paths if (preproc_dir / f"tp0_{m.lower()}.nii.gz").is_file()}
        if prep_mask.is_file() and len(cached_mods) == len(mod_paths):
            prep_paths = cached_mods
        else:
            ref_mod = next(iter(mod_paths.values()))
            align = validate_mask_alignment(mask_path, ref_mod)
            if not align["aligned"]:
                continue
            prep = preprocess_case(
                [(m, 0, p) for m, p in mod_paths.items()],
                cfg_path=CFG_PATH,
                out_dir=work_root / pid,
                dataset_key="mu_glioma_post",
            )
            prep_paths = {v["modality"]: v["output_path"] for v in prep["volumes"]}
            preprocess_volume(mask_path, prep_mask, modality="MASK", is_mask=True)

        import nibabel as nib

        m_img = nib.load(str(prep_mask))
        vols = region_volumes_ml(np.asanyarray(m_img.dataobj), m_img.header.get_zooms()[:3], MU_LABELS)
        img_feats = extract_multimodal_imaging_features(prep_paths, prep_mask, labels=MU_LABELS, radiomics_cfg=RAD_CFG)

        feats = encode_clinical_record(row)
        feats.update({f"vol_{k}_ml": v for k, v in vols.items()})
        feats.update(img_feats)
        feats["sample_id"] = row["sample_id"]
        feats["patient_id"] = pid
        feats["y_6m"] = int(row["y_6m"])
        rows.append(feats)

    if not rows:
        raise FileNotFoundError(
            f"No MU-Glioma-Post NIfTI + mask cases found under {nifti_root}. "
            "Download the ~11 GB NIfTI archive from TCIA and extract into that folder first."
        )
    return pd.DataFrame(rows)


def train_from_table(feat_df: pd.DataFrame, ckpt_name: str = "radiomics_mu-0.2.0", version: str = "radiomics-mu-0.2.0") -> dict:
    ckpt_dir = PROJECT_ROOT / "ml" / "checkpoints" / ckpt_name
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    feature_cols = [c for c in feat_df.columns if c not in ("sample_id", "patient_id", "y_6m")]
    X_all = feat_df[feature_cols]
    y_all = feat_df["y_6m"].to_numpy()
    pids = feat_df["patient_id"].to_numpy()

    dev_mask = feat_df["patient_id"].isin(set(splits["dev_patients"])).to_numpy()
    test_mask = feat_df["patient_id"].isin(set(splits["test_patients"])).to_numpy()
    pid_to_idx = {p: i for i, p in enumerate(pids)}

    def make_pipe(n_pos: int, n_neg: int) -> Pipeline:
        k_best = min(25, len(feature_cols))
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("var", VarianceThreshold(1e-8)),
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_classif, k=k_best)),
            ("clf", xgb.XGBClassifier(
                n_estimators=150,
                learning_rate=0.03,
                max_depth=3,
                min_child_weight=3,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_lambda=8.0,
                scale_pos_weight=n_neg / max(n_pos, 1),
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=1,
            )),
        ])

    oof = np.full(len(feat_df), np.nan)
    for fold_info in splits["dev_cv_folds"].values():
        tr_idx = [pid_to_idx[p] for p in fold_info["train_patients"] if p in pid_to_idx]
        va_idx = [pid_to_idx[p] for p in fold_info["val_patients"] if p in pid_to_idx]
        if not tr_idx or not va_idx:
            continue
        n_pos = int(y_all[tr_idx].sum())
        model = CalibratedClassifierCV(make_pipe(n_pos, len(tr_idx) - n_pos), cv=3, method="sigmoid")
        model.fit(X_all.iloc[tr_idx], y_all[tr_idx])
        oof[va_idx] = model.predict_proba(X_all.iloc[va_idx])[:, 1]

    valid_dev = dev_mask & ~np.isnan(oof)
    y_dev, p_dev = y_all[valid_dev], oof[valid_dev]
    m_dev = evaluate_binary(y_dev, p_dev, 0.5)
    thr = 0.5
    if m_dev["roc_auc"] >= 0.55:
        thr = max(
            (round(float(t), 3) for t in np.linspace(0.25, 0.75, 51)),
            key=lambda t: f1_score(y_dev, (p_dev >= t).astype(int), zero_division=0),
        )

    X_dev, y_dev_full = X_all.iloc[dev_mask], y_all[dev_mask]
    X_test, y_test = X_all.iloc[test_mask], y_all[test_mask]
    n_pos_dev = int(y_dev_full.sum())
    final_model = CalibratedClassifierCV(make_pipe(n_pos_dev, len(y_dev_full) - n_pos_dev), cv=5, method="sigmoid")
    final_model.fit(X_dev, y_dev_full)

    explainer_pipe = make_pipe(n_pos_dev, len(y_dev_full) - n_pos_dev).fit(X_dev, y_dev_full)
    p_test = final_model.predict_proba(X_test)[:, 1]
    m_test = evaluate_binary(y_test, p_test, thr)

    # SHAP on transformed selected features
    X_test_t = explainer_pipe[:-1].transform(X_test)
    sel_mask = explainer_pipe.named_steps["select"].get_support()
    var_mask = explainer_pipe.named_steps["var"].get_support()
    kept_names = np.array(feature_cols)[var_mask][sel_mask].tolist()
    sv = np.asarray(shap.TreeExplainer(explainer_pipe.named_steps["clf"]).shap_values(X_test_t))
    shap_imp = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 5)} for f, v in zip(kept_names, np.abs(sv).mean(axis=0)) if v > 0],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )[:15]

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / "model.joblib"
    joblib.dump({"model": final_model, "explainer_pipe": explainer_pipe, "model_type": "imaging_xgb", "feature_names": kept_names}, weights_path)
    (ckpt_dir / "features.json").write_text(
        json.dumps({"features": feature_cols, "input_modalities": ["clinical", "T1", "T1ce", "T2", "FLAIR"], "requires_imaging": True, "label_map": MU_LABELS}, indent=2),
        encoding="utf-8",
    )

    h = hashlib.sha256()
    with open(weights_path, "rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)

    metrics = build_metrics_json(y_test, p_test, thr, model_version=version, split=f"heldout_test (n={len(y_test)})", shap_importance=shap_imp)
    write_metrics_json(ckpt_dir / "metrics.json", metrics)
    manifest = {
        "name": "radiomics_clinical",
        "version": version,
        "horizon_months": 6,
        "threshold": thr if m_dev["roc_auc"] >= 0.55 else None,
        "architecture": "Calibrated XGBClassifier (clinical + 3D tumor volumes & radiomics)",
        "input_modalities": ["clinical", "T1", "T1ce", "T2", "FLAIR"],
        "requires_imaging": True,
        "weights": "model.joblib",
        "weights_sha256": h.hexdigest(),
        "feature_schema": "features.json",
        "trained_on": f"MU-Glioma-Post (dev n={len(y_dev_full)}, test n={len(y_test)})",
        "metrics_file": "metrics.json",
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ckpt_dir / "requirements-lock.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    return {"dev_oof": m_dev, "heldout_test": m_test, "n_features": len(feature_cols), "top_shap": shap_imp[:5]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti-root", default=str(PROJECT_ROOT / "ml" / "data" / "raw" / "mu_glioma_post" / "nifti"))
    args = ap.parse_args()
    table = build_feature_table(Path(args.nifti_root), PROJECT_ROOT / "ml" / "data" / "interim" / "mu_glioma_post")
    print(json.dumps(train_from_table(table), indent=2, default=float))
