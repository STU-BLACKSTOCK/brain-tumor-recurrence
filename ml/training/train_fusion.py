"""Train Model 5: Multimodal Fusion (LateFusionStacker + MultimodalFusion concat/gated) on MU-Glioma-Post."""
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
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation.metrics import bootstrap_ci_by_patient, build_metrics_json, evaluate_binary, write_metrics_json
from ml.feature_extraction.clinical import CLINICAL_FEATURE_NAMES, encode_clinical_dataframe
from ml.fusion.multimodal import LateFusionStacker, MultimodalFusion
from ml.models.resnet3d import ResNet3D18
from ml.training.train_imaging_tabular import build_feature_table

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
CKPT_ROOT = PROJECT_ROOT / "ml" / "checkpoints"
SEED = 42


def _make_clin_pipe() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("var", VarianceThreshold(1e-8)),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=min(10, len(CLINICAL_FEATURE_NAMES)))),
        ("clf", LogisticRegression(C=0.2, class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])


def _make_rad_pipe(n_features: int, n_pos: int, n_neg: int) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("var", VarianceThreshold(1e-8)),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=min(25, n_features))),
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


def _extract_resnet_embeddings(pids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    crop_dir = PROJECT_ROOT / "ml" / "data" / "interim" / "crops_96" / "npy_cache"
    resnet_pt = CKPT_ROOT / "resnet3d_mu-0.3.0" / "model.pt"
    model = ResNet3D18(in_channels=4, proj_dim=128)
    model.load_state_dict(torch.load(resnet_pt, map_location="cpu", weights_only=True))
    model.eval()

    embs, probs = [], []
    with torch.no_grad():
        for pid in pids:
            arr = np.load(crop_dir / f"{pid}.npy").astype(np.float32)
            xt = torch.from_numpy(arr)[None]
            z = model.forward_embedding(xt)
            logit = model.head(z).squeeze(1)
            embs.append(z.squeeze(0).numpy())
            probs.append(float(torch.sigmoid(logit).item()))
    return np.stack(embs), np.array(probs, dtype=float)


def _train_neural_fusion(
    X_clin_tr: np.ndarray,
    X_rad_tr: np.ndarray,
    X_mri_tr: np.ndarray,
    y_tr: np.ndarray,
    X_clin_va: np.ndarray,
    X_rad_va: np.ndarray,
    X_mri_va: np.ndarray,
    y_va: np.ndarray,
    mode: str,
    epochs: int = 40,
) -> tuple[MultimodalFusion, np.ndarray]:
    torch.manual_seed(SEED)
    dims = {"clin": X_clin_tr.shape[1], "rad": X_rad_tr.shape[1], "mri": X_mri_tr.shape[1]}
    net = MultimodalFusion(dims, d=32, mode=mode, p_drop_branch=0.2, dropout=0.4)
    n_pos = max(float(y_tr.sum()), 1.0)
    n_neg = max(float(len(y_tr) - n_pos), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos]))
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=5e-2)

    in_tr = {"clin": torch.tensor(X_clin_tr, dtype=torch.float32), "rad": torch.tensor(X_rad_tr, dtype=torch.float32), "mri": torch.tensor(X_mri_tr, dtype=torch.float32)}
    av_tr = {k: torch.ones(len(y_tr)) for k in dims}
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)

    in_va = {"clin": torch.tensor(X_clin_va, dtype=torch.float32), "rad": torch.tensor(X_rad_va, dtype=torch.float32), "mri": torch.tensor(X_mri_va, dtype=torch.float32)}
    av_va = {k: torch.ones(len(y_va)) for k in dims}
    y_va_t = torch.tensor(y_va, dtype=torch.float32)

    best_loss, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        loss = loss_fn(net(in_tr, av_tr), y_tr_t)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(net(in_va, av_va), y_va_t).item())
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return net, torch.sigmoid(net(in_va, av_va)).numpy()


def run_fusion(nifti_root: Path, ckpt_name: str = "fusion_mu-0.5.0") -> dict:
    patients = pd.read_csv(PROCESSED_DIR / "patients.csv")
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))

    feat_df = build_feature_table(nifti_root, PROJECT_ROOT / "ml" / "data" / "interim" / "mu_glioma_post")
    clin_df = encode_clinical_dataframe(patients)
    clin_cols = list(CLINICAL_FEATURE_NAMES)
    rad_cols = [c for c in feat_df.columns if c not in ("sample_id", "patient_id", "y_6m") and c not in clin_cols]

    X_clin_all = feat_df[clin_cols].to_numpy(dtype=float)
    X_rad_all = feat_df[rad_cols].to_numpy(dtype=float)
    y_all = feat_df["y_6m"].to_numpy(dtype=int)
    pids = feat_df["patient_id"].tolist()
    pid_arr = np.array(pids)
    pid_to_idx = {p: i for i, p in enumerate(pids)}

    X_mri_emb, p_mri_frozen = _extract_resnet_embeddings(pids)
    dev_mask = np.isin(pid_arr, splits["dev_patients"])
    test_mask = np.isin(pid_arr, splits["test_patients"])

    oof_clin = np.full(len(pids), np.nan)
    oof_rad = np.full(len(pids), np.nan)
    oof_mri = np.full(len(pids), np.nan)
    oof_concat = np.full(len(pids), np.nan)
    oof_gated = np.full(len(pids), np.nan)

    for fold_info in splits["dev_cv_folds"].values():
        tr = [pid_to_idx[p] for p in fold_info["train_patients"] if p in pid_to_idx]
        va = [pid_to_idx[p] for p in fold_info["val_patients"] if p in pid_to_idx]
        if not tr or not va:
            continue

        m1 = CalibratedClassifierCV(_make_clin_pipe(), cv=3, method="sigmoid").fit(feat_df[clin_cols].iloc[tr], y_all[tr])
        oof_clin[va] = m1.predict_proba(feat_df[clin_cols].iloc[va])[:, 1]

        n_pos = int(y_all[tr].sum())
        m2 = CalibratedClassifierCV(_make_rad_pipe(len(clin_cols) + len(rad_cols), n_pos, len(tr) - n_pos), cv=3, method="sigmoid")
        comb_cols = clin_cols + rad_cols
        m2.fit(feat_df[comb_cols].iloc[tr], y_all[tr])
        oof_rad[va] = m2.predict_proba(feat_df[comb_cols].iloc[va])[:, 1]

        emb_pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED))])
        emb_pipe.fit(X_mri_emb[tr], y_all[tr])
        oof_mri[va] = emb_pipe.predict_proba(X_mri_emb[va])[:, 1]

        imp_c = SimpleImputer(strategy="median", keep_empty_features=True)
        sc_c = StandardScaler()
        Xc_tr = sc_c.fit_transform(imp_c.fit_transform(X_clin_all[tr]))
        Xc_va = sc_c.transform(imp_c.transform(X_clin_all[va]))

        imp_r = SimpleImputer(strategy="median", keep_empty_features=True)
        sc_r = StandardScaler()
        Xr_tr = sc_r.fit_transform(imp_r.fit_transform(X_rad_all[tr]))
        Xr_va = sc_r.transform(imp_r.transform(X_rad_all[va]))

        sc_m = StandardScaler()
        Xm_tr = sc_m.fit_transform(X_mri_emb[tr])
        Xm_va = sc_m.transform(X_mri_emb[va])

        _, p_c = _train_neural_fusion(Xc_tr, Xr_tr, Xm_tr, y_all[tr], Xc_va, Xr_va, Xm_va, y_all[va], mode="concat")
        _, p_g = _train_neural_fusion(Xc_tr, Xr_tr, Xm_tr, y_all[tr], Xc_va, Xr_va, Xm_va, y_all[va], mode="gated")
        oof_concat[va] = p_c
        oof_gated[va] = p_g

    valid_dev = dev_mask & ~np.isnan(oof_clin)
    # LateFusionStacker evaluated via leave-one-fold-out on dev OOF probabilities
    oof_late = np.full(len(pids), np.nan)
    P_oof_mat = np.column_stack([oof_clin, oof_rad, oof_mri])
    for fold_info in splits["dev_cv_folds"].values():
        tr = [pid_to_idx[p] for p in fold_info["train_patients"] if p in pid_to_idx]
        va = [pid_to_idx[p] for p in fold_info["val_patients"] if p in pid_to_idx]
        if not tr or not va:
            continue
        lf = LateFusionStacker(c_val=0.5).fit(P_oof_mat[tr], y_all[tr])
        oof_late[va] = lf.predict_proba(P_oof_mat[va])

    dev_candidates = {
        "Model 1: Clinical (LR)": oof_clin[valid_dev],
        "Model 2: Radiomics+Clinical (XGB)": oof_rad[valid_dev],
        "Model 3: 3D ResNet-18 (probe)": oof_mri[valid_dev],
        "Model 5a: LateFusionStacker": oof_late[valid_dev],
        "Model 5b: Multimodal Concat": oof_concat[valid_dev],
        "Model 5c: Multimodal Gated": oof_gated[valid_dev],
    }
    dev_summary = {
        k: {
            "roc_auc": round(evaluate_binary(y_all[valid_dev], v, 0.5)["roc_auc"], 4),
            "pr_auc": round(evaluate_binary(y_all[valid_dev], v, 0.5)["pr_auc"], 4),
            "brier": round(evaluate_binary(y_all[valid_dev], v, 0.5)["brier"], 4),
        }
        for k, v in dev_candidates.items()
    }

    # Fit final branches on full dev -> predict test
    m1_full = CalibratedClassifierCV(_make_clin_pipe(), cv=5, method="sigmoid").fit(feat_df[clin_cols].iloc[dev_mask], y_all[dev_mask])
    p1_test = m1_full.predict_proba(feat_df[clin_cols].iloc[test_mask])[:, 1]

    comb_cols = clin_cols + rad_cols
    n_pos_dev = int(y_all[dev_mask].sum())
    rad_base_pipe = _make_rad_pipe(len(comb_cols), n_pos_dev, int(dev_mask.sum()) - n_pos_dev)
    m2_full = CalibratedClassifierCV(rad_base_pipe, cv=5, method="sigmoid").fit(feat_df[comb_cols].iloc[dev_mask], y_all[dev_mask])
    explainer_rad = _make_rad_pipe(len(comb_cols), n_pos_dev, int(dev_mask.sum()) - n_pos_dev).fit(feat_df[comb_cols].iloc[dev_mask], y_all[dev_mask])
    sel_mask = explainer_rad.named_steps["select"].get_support()
    var_mask = explainer_rad.named_steps["var"].get_support()
    kept_rad_names = np.array(comb_cols)[var_mask][sel_mask].tolist()
    p2_test = m2_full.predict_proba(feat_df[comb_cols].iloc[test_mask])[:, 1]

    # Notice: Model 3 frozen ResNet3D18 probe vs direct sigmoid on test
    p3_test = p_mri_frozen[test_mask]

    late_full = LateFusionStacker(c_val=0.5).fit(P_oof_mat[valid_dev], y_all[valid_dev])
    p_late_test = late_full.predict_proba(np.column_stack([p1_test, p2_test, p3_test]))

    imp_c = SimpleImputer(strategy="median", keep_empty_features=True).fit(X_clin_all[dev_mask])
    sc_c = StandardScaler().fit(imp_c.transform(X_clin_all[dev_mask]))
    imp_r = SimpleImputer(strategy="median", keep_empty_features=True).fit(X_rad_all[dev_mask])
    sc_r = StandardScaler().fit(imp_r.transform(X_rad_all[dev_mask]))
    sc_m = StandardScaler().fit(X_mri_emb[dev_mask])

    Xc_d, Xc_t = sc_c.transform(imp_c.transform(X_clin_all[dev_mask])), sc_c.transform(imp_c.transform(X_clin_all[test_mask]))
    Xr_d, Xr_t = sc_r.transform(imp_r.transform(X_rad_all[dev_mask])), sc_r.transform(imp_r.transform(X_rad_all[test_mask]))
    Xm_d, Xm_t = sc_m.transform(X_mri_emb[dev_mask]), sc_m.transform(X_mri_emb[test_mask])

    # Strictly early-stop neural fusion on dev fold_0 validation (never touch held-out test)
    fold0_va = set(splits["dev_cv_folds"]["0"]["val_patients"])
    dev_indices = np.flatnonzero(dev_mask)
    va_in_dev = np.array([pids[i] in fold0_va for i in dev_indices])
    tr_d_idx = np.flatnonzero(~va_in_dev)
    va_d_idx = np.flatnonzero(va_in_dev)

    net_c, _ = _train_neural_fusion(Xc_d[tr_d_idx], Xr_d[tr_d_idx], Xm_d[tr_d_idx], y_all[dev_mask][tr_d_idx], Xc_d[va_d_idx], Xr_d[va_d_idx], Xm_d[va_d_idx], y_all[dev_mask][va_d_idx], mode="concat", epochs=30)
    net_g, _ = _train_neural_fusion(Xc_d[tr_d_idx], Xr_d[tr_d_idx], Xm_d[tr_d_idx], y_all[dev_mask][tr_d_idx], Xc_d[va_d_idx], Xr_d[va_d_idx], Xm_d[va_d_idx], y_all[dev_mask][va_d_idx], mode="gated", epochs=30)
    in_t = {"clin": torch.tensor(Xc_t, dtype=torch.float32), "rad": torch.tensor(Xr_t, dtype=torch.float32), "mri": torch.tensor(Xm_t, dtype=torch.float32)}
    av_t = {k: torch.ones(len(Xc_t)) for k in ("clin", "rad", "mri")}
    with torch.no_grad():
        p_concat_test = torch.sigmoid(net_c(in_t, av_t)).numpy()
        p_gated_test = torch.sigmoid(net_g(in_t, av_t)).numpy()

    # Winner strictly among Model 5 variants on dev OOF ROC-AUC
    m5_keys = ["Model 5a: LateFusionStacker", "Model 5b: Multimodal Concat", "Model 5c: Multimodal Gated"]
    best_m5_key = max(m5_keys, key=lambda k: dev_summary[k]["roc_auc"])
    p_dev_win = dev_candidates[best_m5_key]
    thr = max(
        (round(float(t), 3) for t in np.linspace(0.25, 0.75, 51)),
        key=lambda t: f1_score(y_all[valid_dev], (p_dev_win >= t).astype(int), zero_division=0),
    )

    test_probs_map = {
        "Model 1: Clinical (LR)": p1_test,
        "Model 2: Radiomics+Clinical (XGB)": p2_test,
        "Model 3: 3D ResNet-18": p3_test,
        "Model 5a: LateFusionStacker": p_late_test,
        "Model 5b: Multimodal Concat": p_concat_test,
        "Model 5c: Multimodal Gated": p_gated_test,
    }
    y_test = y_all[test_mask]
    p_win_test = test_probs_map[best_m5_key]
    comparison = [
        {
            "model": f"{name}{' (selected M5)' if name == best_m5_key else ''}",
            "roc_auc": round(evaluate_binary(y_test, pt, 0.5)["roc_auc"], 4),
            "pr_auc": round(evaluate_binary(y_test, pt, 0.5)["pr_auc"], 4),
            "f1": round(evaluate_binary(y_test, pt, thr)["f1"], 4),
        }
        for name, pt in test_probs_map.items()
    ]

    ckpt_dir = CKPT_ROOT / ckpt_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / "model.joblib"
    joblib.dump(
        {
            "model": late_full,
            "late_stacker": late_full,
            "clin_model": m1_full,
            "rad_model": m2_full,
            "explainer_pipe": explainer_rad,
            "model_type": "fusion_xgb",
            "feature_names": kept_rad_names,
            "clin_cols": clin_cols,
            "comb_cols": comb_cols,
            "resnet_ckpt": "resnet3d_mu-0.3.0",
            "winner": best_m5_key,
        },
        weights_path,
    )
    (ckpt_dir / "features.json").write_text(
        json.dumps(
            {
                "features": comb_cols,
                "clin_features": clin_cols,
                "input_modalities": ["clinical", "T1", "T1ce", "T2", "FLAIR"],
                "requires_imaging": True,
                "crop_size": [96, 96, 96],
                "label_map": {"NCR_NET": 1, "EDEMA_SNFH": 2, "ET": 3, "CAVITY": 4},
                "resnet_ckpt": "resnet3d_mu-0.3.0",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    h = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    metrics = build_metrics_json(
        y_test,
        p_win_test,
        thr,
        model_version="fusion-mu-0.5.0",
        split=f"heldout_test (MU-Glioma-Post, n={len(y_test)})",
        model_comparison=comparison,
    )
    metrics["dev_oof"] = dev_summary
    write_metrics_json(ckpt_dir / "metrics.json", metrics)
    manifest = {
        "name": "multimodal_fusion",
        "version": "fusion-mu-0.5.0",
        "horizon_months": 6,
        "threshold": thr,
        "architecture": best_m5_key,
        "architecture_type": "multimodal_fusion",
        "crop_size": [96, 96, 96],
        "label_map": {"NCR_NET": 1, "EDEMA_SNFH": 2, "ET": 3, "CAVITY": 4},
        "input_modalities": ["clinical", "T1", "T1ce", "T2", "FLAIR"],
        "requires_imaging": True,
        "weights": "model.joblib",
        "weights_sha256": h,
        "feature_schema": "features.json",
        "trained_on": f"MU-Glioma-Post (dev n={int(valid_dev.sum())}, test n={len(y_test)})",
        "metrics_file": "metrics.json",
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ckpt_dir / "requirements-lock.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")

    return {
        "dev_oof_comparison": dev_summary,
        "selected_model5": best_m5_key,
        "threshold": thr,
        "heldout_test_selected": evaluate_binary(y_test, p_win_test, thr),
        "heldout_test_comparison": comparison,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti-root", default=str(PROJECT_ROOT / "PKG - MU-Glioma-Post" / "MU-Glioma-Post"))
    args = ap.parse_args()
    print(json.dumps(run_fusion(Path(args.nifti_root)), indent=2, default=float))
