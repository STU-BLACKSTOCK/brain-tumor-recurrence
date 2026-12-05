"""Train Models 3, 4, and 5 (3D ResNet-18, Siamese 3D CNN, Multimodal Fusion) on NIfTI crops.

Designed to run on CPU (small crops/batches) or GPU when available.
Writes standard checkpoints (`model.pt`, `manifest.json`, `features.json`, `metrics.json`)
compatible with `TrainedModelService` and `RealPipeline`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from ml.evaluation.metrics import bootstrap_ci_by_patient, build_metrics_json, evaluate_binary, write_metrics_json
from ml.feature_extraction.clinical import CLINICAL_FEATURE_NAMES, encode_clinical_dataframe
from ml.fusion.multimodal import MultimodalFusion
from ml.models.resnet3d import ResNet3D18, extract_tumor_crop
from ml.models.siamese3d import SiameseDelta3D
from ml.preprocessing.volume import preprocess_case, preprocess_volume

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
CFG_PATH = PROJECT_ROOT / "ml" / "configs" / "preprocess.yaml"
MODALITIES = ("T1", "T1ce", "T2", "FLAIR")


def _load_crop_for_tp(tp_dir: Path, work_dir: Path, crop_size=(96, 96, 96), preproc_dir: Path | None = None) -> np.ndarray | None:
    if preproc_dir is not None and (preproc_dir / "tp0_t1ce.nii.gz").is_file() and (preproc_dir / "tp0_mask.nii.gz").is_file():
        by_mod = {mod: str(preproc_dir / f"tp0_{mod.lower()}.nii.gz") for mod in MODALITIES if (preproc_dir / f"tp0_{mod.lower()}.nii.gz").is_file()}
        prep_mask = preproc_dir / "tp0_mask.nii.gz"
    else:
        patterns = {"T1": "*t1n*.nii*", "T1ce": "*t1c*.nii*", "T2": "*t2w*.nii*", "FLAIR": "*t2f*.nii*"}
        scans = []
        for mod in MODALITIES:
            hits = sorted(tp_dir.glob(patterns[mod]))
            if hits:
                scans.append((mod, 0, hits[0]))
        if not scans:
            return None
        prep = preprocess_case(scans, cfg_path=CFG_PATH, out_dir=work_dir, dataset_key="mu_glioma_post")
        by_mod = {v["modality"]: v["output_path"] for v in prep["volumes"]}
        masks = sorted(tp_dir.glob("*tumorMask*.nii*")) or sorted(tp_dir.glob("*mask*.nii*"))
        prep_mask = None
        if masks:
            prep_mask = work_dir / "preprocessed" / "tp0_mask.nii.gz"
            preprocess_volume(masks[0], prep_mask, modality="MASK", is_mask=True)

    ref_shape = nib.load(next(iter(by_mod.values()))).shape[:3]
    vols = []
    for mod in MODALITIES:
        if mod in by_mod:
            vols.append(np.asanyarray(nib.load(by_mod[mod]).dataobj).astype(np.float32))
        else:
            vols.append(np.zeros(ref_shape, dtype=np.float32))

    mask_arr = np.asanyarray(nib.load(str(prep_mask)).dataobj) if prep_mask is not None else None
    return extract_tumor_crop(vols, mask=mask_arr, crop_size=crop_size)


def _augment_3d(xb: torch.Tensor) -> torch.Tensor:
    """Randomly flip along spatial axes during training for regularization."""
    for axis in (-3, -2, -1):
        if torch.rand(1).item() < 0.5:
            xb = torch.flip(xb, dims=(axis,))
    return xb


def _select_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    fpr, tpr, thrs = roc_curve(y_true, probs)
    idx = int(np.argmax(tpr - fpr))
    thr = float(thrs[idx]) if np.isfinite(thrs[idx]) else 0.5
    return round(float(np.clip(thr, 0.15, 0.85)), 3)


def _fit_binary_torch(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-4,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = model.to(device)
    n_pos = max(float(y_tr.sum().item()), 1.0)
    n_neg = max(float(len(y_tr) - n_pos), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)

    best_loss, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for xb, yb in loader:
            xb = _augment_3d(xb).to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss_sum += float(loss.item()) * len(xb)
            tr_n += len(xb)

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            va_logits = model(X_va.to(device))
            va_loss = float(loss_fn(va_logits, y_va.to(device)).item())
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep}/{epochs} tr_loss={tr_loss_sum / max(tr_n, 1):.4f} va_loss={va_loss:.4f} best={best_loss:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X_va.to(device))).cpu().numpy()


def save_torch_checkpoint(
    model: nn.Module,
    ckpt_dir: Path,
    *,
    arch_type: Literal["resnet3d", "siamese3d", "multimodal_fusion"],
    version: str,
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float | None,
    trained_on: str,
    model_kwargs: dict,
    calibrator: LogisticRegression | None = None,
    crop_size: tuple[int, int, int] = (96, 96, 96),
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / "model.pt"
    torch.save(model.state_dict(), weights_path)

    h = hashlib.sha256()
    with open(weights_path, "rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)

    if calibrator is not None:
        import joblib
        joblib.dump(calibrator, ckpt_dir / "calibrator.joblib")

    features_schema = {
        "features": CLINICAL_FEATURE_NAMES,
        "input_modalities": list(MODALITIES),
        "requires_imaging": True,
        "crop_size": list(crop_size),
        "model_kwargs": model_kwargs,
    }
    (ckpt_dir / "features.json").write_text(json.dumps(features_schema, indent=2), encoding="utf-8")

    metrics = build_metrics_json(
        y_test,
        p_test,
        threshold if threshold is not None else 0.5,
        model_version=version,
        split=f"heldout_test (n={len(y_test)})",
    )
    write_metrics_json(ckpt_dir / "metrics.json", metrics)

    manifest = {
        "name": arch_type,
        "version": version,
        "horizon_months": 6,
        "threshold": threshold,
        "architecture": arch_type,
        "architecture_type": arch_type,
        "crop_size": list(crop_size),
        "input_modalities": list(MODALITIES),
        "requires_imaging": True,
        "weights": "model.pt",
        "weights_sha256": h.hexdigest(),
        "calibrator": "calibrator.joblib" if calibrator is not None else None,
        "feature_schema": "features.json",
        "trained_on": trained_on,
        "metrics_file": "metrics.json",
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ckpt_dir


def _predict_in_batches(model: nn.Module, X: torch.Tensor, batch_size: int = 8) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            probs.append(torch.sigmoid(model(X[i : i + batch_size].to(device))).cpu().numpy())
    return np.concatenate(probs) if probs else np.array([], dtype=np.float32)


def run_resnet3d(
    nifti_root: Path,
    ckpt_name: str = "resnet3d_mu-0.3.0",
    crop_size=(96, 96, 96),
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-4,
) -> dict:
    patients = pd.read_csv(PROCESSED_DIR / "patients.csv")
    labels = pd.read_csv(PROCESSED_DIR / "labels.csv")
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    df = patients.merge(labels[["sample_id", "y_6m"]], on="sample_id", how="inner")

    work_root = PROJECT_ROOT / "ml" / "data" / "interim" / "crops_96"
    cache_root = work_root / "npy_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    crops, ys, pids = [], [], []
    for row in df.to_dict(orient="records"):
        pid = row["patient_id"]
        cache_file = cache_root / f"{pid}.npy"
        if cache_file.is_file():
            crop = np.load(cache_file)
        else:
            tp_dir = nifti_root / pid / "Timepoint_1"
            if not tp_dir.is_dir():
                continue
            crop = _load_crop_for_tp(
                tp_dir,
                work_root / pid,
                crop_size=crop_size,
                preproc_dir=PROJECT_ROOT / "ml" / "data" / "interim" / "mu_glioma_post" / pid / "preprocessed",
            )
            if crop is not None:
                np.save(cache_file, crop.astype(np.float16))
        if crop is not None:
            crops.append(crop.astype(np.float32))
            ys.append(int(row["y_6m"]))
            pids.append(pid)

    if not crops:
        raise FileNotFoundError(f"No MU-Glioma-Post Timepoint_1 NIfTI folders found under {nifti_root}.")

    X = torch.from_numpy(np.stack(crops))
    y = torch.tensor(ys, dtype=torch.float32)
    pid_arr = np.array(pids)
    dev_mask = np.isin(pid_arr, splits["dev_patients"])
    test_mask = np.isin(pid_arr, splits["test_patients"])

    # Strictly keep validation & early stopping inside dev_patients (no test leakage)
    dev_idx = np.flatnonzero(dev_mask)
    fold0 = (
        splits.get("dev_cv_folds", {}).get("0")
        or splits.get("folds", {}).get("fold_0")
        or {}
    )
    fold0_val = fold0.get("val_patients", [])
    val_mask_in_dev = np.isin(pid_arr[dev_idx], fold0_val)
    if val_mask_in_dev.sum() < 5 or (~val_mask_in_dev).sum() < 5:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_rel, va_rel = next(sss.split(dev_idx, y[dev_idx].numpy()))
    else:
        tr_rel = np.flatnonzero(~val_mask_in_dev)
        va_rel = np.flatnonzero(val_mask_in_dev)
    tr_idx, va_idx = dev_idx[tr_rel], dev_idx[va_rel]

    model = ResNet3D18(in_channels=len(MODALITIES), proj_dim=128)
    p_val = _fit_binary_torch(
        model,
        X[tr_idx],
        y[tr_idx],
        X[va_idx],
        y[va_idx],
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
    )
    thr = _select_threshold(y[va_idx].numpy().astype(int), p_val)
    dev_val_metrics = evaluate_binary(y[va_idx].numpy(), p_val, thr)

    p_test = _predict_in_batches(model, X[test_mask], batch_size=batch_size)
    y_test = np.array(ys)[test_mask]
    ckpt_dir = save_torch_checkpoint(
        model.cpu(),
        PROJECT_ROOT / "ml" / "checkpoints" / ckpt_name,
        arch_type="resnet3d",
        version="resnet3d-0.3.0",
        y_test=y_test,
        p_test=p_test,
        threshold=thr,
        trained_on=f"MU-Glioma-Post (dev_tr n={len(tr_idx)}, dev_val n={len(va_idx)}, test n={len(y_test)})",
        model_kwargs={"in_channels": len(MODALITIES), "proj_dim": 128},
        crop_size=crop_size,
    )
    # Attach dev_val summary to metrics.json
    metrics_path = ckpt_dir / "metrics.json"
    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics_data["dev_val"] = dev_val_metrics
    metrics_data["threshold_selected_on_dev"] = thr
    metrics_path.write_text(json.dumps(metrics_data, indent=2), encoding="utf-8")

    return {"threshold": thr, "dev_val": dev_val_metrics, "heldout_test": evaluate_binary(y_test, p_test, thr)}


def run_siamese3d(
    nifti_root: Path,
    ckpt_name: str = "siamese3d_mu-0.4.0",
    crop_size=(96, 96, 96),
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 1e-4,
) -> dict:
    """Model 4: Train SiameseDelta3D on longitudinal progression-free pairs (Timepoint_1 -> Timepoint_2)."""
    patients = pd.read_csv(PROCESSED_DIR / "patients.csv")
    splits = json.loads((PROCESSED_DIR / "splits.json").read_text(encoding="utf-8"))
    raw_xlsx = PROJECT_ROOT / "ml" / "data" / "raw" / "mu_glioma_post" / "MU-Glioma-Post_ClinicalData-July2025.xlsx"
    clin_raw = pd.read_excel(raw_xlsx, sheet_name="MU Glioma Post")
    clin_raw.columns = [c.strip() for c in clin_raw.columns]
    clin_raw = clin_raw[clin_raw["Patient_ID"].isin(patients["patient_id"])].copy()

    t1 = pd.to_numeric(clin_raw["Number of Days from Diagnosis to 1st MRI (Timepoint_1)"], errors="coerce")
    t2 = pd.to_numeric(clin_raw["Number of Days from Diagnosis to 2nd MRI (Timepoint_2)"], errors="coerce")
    pd_d = pd.to_numeric(clin_raw["Number of days from Diagnosis to date of First Progression"], errors="coerce")
    pflag = clin_raw["Progression"] == 1
    t_cols = [f"Number of Days from Diagnosis to {i}{s} MRI (Timepoint_{i})" for i, s in [(1, "st"), (2, "nd"), (3, "rd"), (4, "th"), (5, "th"), (6, "th")]]
    last_any = clin_raw[t_cols + ["Number of days from Diagnosis to death (Days)"]].apply(pd.to_numeric, errors="coerce").max(axis=1)

    elig = clin_raw[t2.notna() & t1.notna() & (~pflag | (pd_d > t2)) & ((pflag & pd_d.notna()) | ((last_any - t2) >= 183))].copy()
    elig_y = ((elig["Progression"] == 1) & ((pd.to_numeric(elig["Number of days from Diagnosis to date of First Progression"], errors="coerce") - pd.to_numeric(elig["Number of Days from Diagnosis to 2nd MRI (Timepoint_2)"], errors="coerce")) <= 183)).astype(int)
    elig_dt = (pd.to_numeric(elig["Number of Days from Diagnosis to 2nd MRI (Timepoint_2)"], errors="coerce") - pd.to_numeric(elig["Number of Days from Diagnosis to 1st MRI (Timepoint_1)"], errors="coerce")).clip(lower=1.0)

    work_root = PROJECT_ROOT / "ml" / "data" / "interim" / "crops_96"
    c1_root = work_root / "npy_cache"
    c2_root = work_root / "npy_cache_tp2"
    c2_root.mkdir(parents=True, exist_ok=True)

    prevs, currs, dts, ys, pids = [], [], [], [], []
    for row, y_val, dt_val in zip(elig.to_dict(orient="records"), elig_y.tolist(), elig_dt.tolist()):
        pid = str(row["Patient_ID"]).strip()
        f1 = c1_root / f"{pid}.npy"
        if not f1.is_file():
            continue
        f2 = c2_root / f"{pid}.npy"
        if f2.is_file():
            c2 = np.load(f2)
        else:
            tp2_dir = nifti_root / pid / "Timepoint_2"
            if not tp2_dir.is_dir():
                continue
            c2 = _load_crop_for_tp(tp2_dir, work_root / f"{pid}_tp2", crop_size=crop_size)
            if c2 is not None:
                np.save(f2, c2.astype(np.float16))
        if c2 is None:
            continue
        prevs.append(np.load(f1).astype(np.float32))
        currs.append(c2.astype(np.float32))
        dts.append(float(dt_val))
        ys.append(int(y_val))
        pids.append(pid)

    if not currs:
        raise FileNotFoundError(f"No longitudinal pairs found under {nifti_root}.")

    X_prev = torch.from_numpy(np.stack(prevs))
    X_curr = torch.from_numpy(np.stack(currs))
    dt_t = torch.tensor(dts, dtype=torch.float32)
    prior_t = torch.ones(len(currs), dtype=torch.float32)
    y_t = torch.tensor(ys, dtype=torch.float32)
    pid_arr = np.array(pids)

    dev_mask = np.isin(pid_arr, splits["dev_patients"])
    test_mask = np.isin(pid_arr, splits["test_patients"])
    dev_idx = np.flatnonzero(dev_mask)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_rel, va_rel = next(sss.split(dev_idx, y_t[dev_idx].numpy()))
    tr_idx, va_idx = dev_idx[tr_rel], dev_idx[va_rel]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseDelta3D(ResNet3D18(in_channels=len(MODALITIES), proj_dim=128), d_enc=512, d_out=128).to(device)
    n_pos = max(float(y_t[tr_idx].sum().item()), 1.0)
    n_neg = max(float(len(tr_idx) - n_pos), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loader = DataLoader(TensorDataset(X_prev[tr_idx], X_curr[tr_idx], dt_t[tr_idx], prior_t[tr_idx], y_t[tr_idx]), batch_size=batch_size, shuffle=True)

    best_loss, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for xp, xc, dtb, prb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(_augment_3d(xp).to(device), _augment_3d(xc).to(device), dtb.to(device), prb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
            tr_sum += float(loss.item()) * len(xp)
            tr_n += len(xp)
        model.eval()
        with torch.no_grad():
            va_logits = model(X_prev[va_idx].to(device), X_curr[va_idx].to(device), dt_t[va_idx].to(device), prior_t[va_idx].to(device))
            va_loss = float(loss_fn(va_logits, y_t[va_idx].to(device)).item())
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"siamese epoch {ep}/{epochs} tr_loss={tr_sum / max(tr_n, 1):.4f} va_loss={va_loss:.4f} best={best_loss:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_val = torch.sigmoid(model(X_prev[va_idx].to(device), X_curr[va_idx].to(device), dt_t[va_idx].to(device), prior_t[va_idx].to(device))).cpu().numpy()
        p_test = torch.sigmoid(model(X_prev[test_mask].to(device), X_curr[test_mask].to(device), dt_t[test_mask].to(device), prior_t[test_mask].to(device))).cpu().numpy()

    thr = _select_threshold(y_t[va_idx].numpy().astype(int), p_val)
    dev_val_m = evaluate_binary(y_t[va_idx].numpy(), p_val, thr)
    y_test = np.array(ys)[test_mask]
    ckpt_dir = save_torch_checkpoint(
        model.cpu(),
        PROJECT_ROOT / "ml" / "checkpoints" / ckpt_name,
        arch_type="siamese3d",
        version="siamese3d-0.4.0",
        y_test=y_test,
        p_test=p_test,
        threshold=thr,
        trained_on=f"MU-Glioma-Post longitudinal (T1->T2, dev_tr n={len(tr_idx)}, dev_val n={len(va_idx)}, test n={len(y_test)})",
        model_kwargs={"in_channels": len(MODALITIES), "d_enc": 512, "d_out": 128},
        crop_size=crop_size,
    )
    m_path = ckpt_dir / "metrics.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["dev_val"] = dev_val_m
    m_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
    return {"n_pairs": len(currs), "threshold": thr, "dev_val": dev_val_m, "heldout_test": evaluate_binary(y_test, p_test, thr)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["resnet3d", "siamese3d"], default="resnet3d")
    ap.add_argument("--nifti-root", default=str(PROJECT_ROOT / "ml" / "data" / "raw" / "mu_glioma_post" / "nifti"))
    ap.add_argument("--ckpt-name", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()
    if args.arch == "siamese3d":
        print(json.dumps(run_siamese3d(Path(args.nifti_root), ckpt_name=args.ckpt_name or "siamese3d_mu-0.4.0", epochs=args.epochs, batch_size=args.batch_size, lr=args.lr), indent=2))
    else:
        print(json.dumps(run_resnet3d(Path(args.nifti_root), ckpt_name=args.ckpt_name or "resnet3d_mu-0.3.0", epochs=args.epochs, batch_size=args.batch_size, lr=args.lr), indent=2))
