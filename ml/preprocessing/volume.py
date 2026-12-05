"""Shared MRI volume loading, QC checks, resampling, and brain-mask intensity normalization."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import yaml

QUANTITATIVE_MODALITIES = {"ADC", "PERFUSION"}


def check_volume(path: str | Path) -> dict[str, Any]:
    """Cheap per-volume header and finite-value checks before processing."""
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    zooms = img.header.get_zooms()[:3]
    finite = np.isfinite(data)
    d_min = float(np.nanmin(data)) if finite.any() else float("nan")
    d_max = float(np.nanmax(data)) if finite.any() else float("nan")
    return {
        "shape": tuple(int(s) for s in img.shape),
        "spacing_mm": tuple(round(float(z), 3) for z in zooms),
        "orientation": "".join(nib.aff2axcodes(img.affine)),
        "dtype": str(data.dtype),
        "n_nan_or_inf": int((~finite).sum()),
        "intensity_min": d_min,
        "intensity_max": d_max,
        "nonzero_fraction": float((data != 0).mean()),
        "is_constant": bool(np.isfinite(d_min) and d_max == d_min),
        "qform_or_sform_set": bool(img.header["qform_code"] > 0 or img.header["sform_code"] > 0),
    }


def zscore_in_mask(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    clip_percentiles: tuple[float, float] = (0.5, 99.5),
) -> np.ndarray:
    """Per-volume z-score inside brain_mask only (background stays 0; zero cross-patient leakage)."""
    out = np.zeros_like(volume, dtype=np.float32)
    inside = brain_mask.astype(bool)
    if not inside.any():
        raise ValueError("Brain mask is empty; cannot normalize intensity.")
    vals = volume[inside].astype(np.float32)
    lo, hi = np.percentile(vals, clip_percentiles)
    vals = np.clip(vals, lo, hi)
    std = float(vals.std())
    if std < 1e-6:
        raise ValueError("Constant image intensity inside brain mask.")
    out[inside] = (vals - float(vals.mean())) / std
    return out


def resample_to_spacing(
    img: sitk.Image,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    is_mask: bool = False,
) -> sitk.Image:
    """Resample a SimpleITK 3D image to target isotropic spacing."""
    orig_size = img.GetSize()
    orig_spacing = img.GetSpacing()
    new_size = [
        max(1, int(round(osz * ospc / nspc)))
        for osz, ospc, nspc in zip(orig_size, orig_spacing, spacing)
    ]
    interp = sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear
    return sitk.Resample(
        img,
        new_size,
        sitk.Transform(),
        interp,
        img.GetOrigin(),
        spacing,
        img.GetDirection(),
        0,
        img.GetPixelID(),
    )


def preprocess_volume(
    in_path: str | Path,
    out_path: str | Path,
    *,
    modality: str,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    clip_percentiles: tuple[float, float] = (0.5, 99.5),
    skip_normalization: bool = False,
    is_mask: bool = False,
) -> dict[str, Any]:
    """Reorient to RAS, resample to target_spacing, and normalize structural MRI intensities."""
    qc = check_volume(in_path)
    if qc["n_nan_or_inf"] > 0:
        raise ValueError(f"Volume {Path(in_path).name} contains {qc['n_nan_or_inf']} NaN/Inf voxels.")
    if qc["is_constant"] and not is_mask:
        raise ValueError(f"Volume {Path(in_path).name} has constant intensity.")

    img = sitk.ReadImage(str(in_path))
    img = sitk.DICOMOrient(img, "RAS")
    if tuple(round(float(s), 3) for s in img.GetSpacing()) != tuple(round(float(s), 3) for s in target_spacing):
        img = resample_to_spacing(img, spacing=target_spacing, is_mask=is_mask)

    arr = sitk.GetArrayFromImage(img)
    if not is_mask and not skip_normalization and modality.upper() not in QUANTITATIVE_MODALITIES:
        brain_mask = arr > 0 if (arr == 0).mean() > 0.05 else np.ones_like(arr, dtype=bool)
        norm = zscore_in_mask(arr, brain_mask, clip_percentiles=clip_percentiles)
        out_img = sitk.GetImageFromArray(norm)
        out_img.CopyInformation(img)
    else:
        out_img = img

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out_img, str(dest))
    return {"qc": qc, "output_path": str(dest), "output_shape": list(out_img.GetSize())}


def preprocess_case(
    scans: Iterable[tuple[str, int, str | Path]],
    *,
    cfg_path: str | Path,
    out_dir: str | Path,
    dataset_key: Optional[str] = None,
    progress: Optional[Callable[[str, float], None]] = None,
) -> dict[str, Any]:
    """Preprocess all volumes of a case identically for training and serving."""
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    target_spacing = tuple(float(x) for x in cfg.get("target_spacing_mm", [1.0, 1.0, 1.0]))
    clip = tuple(float(x) for x in cfg.get("intensity", {}).get("clip_percentiles", [0.5, 99.5]))
    ds_cfg = cfg.get("datasets", {}).get(dataset_key, {}) if dataset_key else {}
    already_z = {m.upper() for m in ds_cfg.get("already_zscored_modalities", [])}

    scan_list = list(scans)
    out_root = Path(out_dir) / "preprocessed"
    out_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for i, (modality, tp_idx, src_path) in enumerate(scan_list):
        if progress:
            progress(f"Preprocessing {modality} (timepoint {tp_idx})", i / max(len(scan_list), 1))
        dst = out_root / f"tp{tp_idx}_{modality.lower()}.nii.gz"
        info = preprocess_volume(
            src_path,
            dst,
            modality=modality,
            target_spacing=target_spacing,
            clip_percentiles=clip,
            skip_normalization=(modality.upper() in already_z),
        )
        results.append({
            "modality": modality,
            "timepoint_index": tp_idx,
            "source_path": str(src_path),
            **info,
        })

    if progress:
        progress("Preprocessing complete", 1.0)
    return {"volumes": results, "target_spacing_mm": list(target_spacing)}
