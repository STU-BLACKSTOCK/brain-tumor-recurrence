"""Tumor segmentation validation, overlap/boundary metrics, and compartment volumes."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    pred, ref = pred.astype(bool), ref.astype(bool)
    denom = int(pred.sum() + ref.sum())
    return 1.0 if denom == 0 else float(2.0 * (pred & ref).sum() / denom)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask)


def hd95(pred: np.ndarray, ref: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> float:
    """95th percentile symmetric Hausdorff distance in mm (inf if exactly one mask is empty)."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    if not pred.any() and not ref.any():
        return 0.0
    if not pred.any() or not ref.any():
        return float("inf")
    sp, sr = _surface(pred), _surface(ref)
    d_to_ref = ndi.distance_transform_edt(~sr, sampling=spacing)
    d_to_pred = ndi.distance_transform_edt(~sp, sampling=spacing)
    return float(np.percentile(np.concatenate([d_to_ref[sp], d_to_pred[sr]]), 95))


def region_volumes_ml(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    labels: Mapping[str, int],
) -> dict[str, float]:
    """Volume per named region in millilitres (`cm^3`)."""
    voxel_ml = float(np.prod(spacing)) / 1000.0
    return {name: float((mask == val).sum()) * voxel_ml for name, val in labels.items()}


def validate_mask_alignment(
    mask_path: str | Path,
    ref_image_path: str | Path,
    expected_labels: set[int] | None = None,
) -> dict[str, Any]:
    """Verify mask shape, affine, and integer labels match the reference MRI."""
    m_img = nib.load(str(mask_path))
    r_img = nib.load(str(ref_image_path))
    m_data = np.asanyarray(m_img.dataobj)

    shape_ok = tuple(m_img.shape[:3]) == tuple(r_img.shape[:3])
    affine_ok = bool(np.allclose(m_img.affine, r_img.affine, atol=1e-3))
    unique_vals = sorted(int(round(v)) for v in np.unique(m_data))
    is_integer = bool(np.allclose(m_data, np.round(m_data)))
    labels_ok = True if expected_labels is None else set(unique_vals).issubset(expected_labels | {0})
    return {
        "aligned": shape_ok and affine_ok and is_integer and labels_ok,
        "shape_ok": shape_ok,
        "affine_ok": affine_ok,
        "is_integer": is_integer,
        "labels_ok": labels_ok,
        "unique_labels": unique_vals,
    }
