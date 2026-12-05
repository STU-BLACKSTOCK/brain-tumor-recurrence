"""Automated 3D brain tumor segmentation for Stage 3 (multimodal intensity/morphology baseline)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk


def _largest_components(mask_bin: np.ndarray, min_voxels: int = 10, max_components: int = 3) -> np.ndarray:
    """Keep compact tumor components via SimpleITK connected-component filtering."""
    if int(mask_bin.sum()) < min_voxels:
        return np.zeros_like(mask_bin, dtype=bool)
    img = sitk.GetImageFromArray(mask_bin.astype(np.uint8))
    cc = sitk.ConnectedComponent(img)
    lss = sitk.LabelShapeStatisticsImageFilter()
    lss.Execute(cc)
    sizes = sorted(
        [(lss.GetNumberOfPixels(lbl), lbl) for lbl in lss.GetLabels() if lss.GetNumberOfPixels(lbl) >= min_voxels],
        reverse=True,
    )
    if not sizes:
        return np.zeros_like(mask_bin, dtype=bool)
    cc_arr = sitk.GetArrayFromImage(cc)
    keep = np.zeros_like(mask_bin, dtype=bool)
    for _, lbl in sizes[:max_components]:
        keep |= cc_arr == lbl
    return keep


def segment_tumor_auto(
    prep_vols: dict[str, str],
    out_mask_path: str | Path,
    *,
    min_et_voxels: int = 10,
) -> dict[str, Any]:
    """Generate a 4-label (0..3) RAS-aligned segmentation mask from preprocessed MRI volumes."""
    ref_mod = "T1ce" if "T1ce" in prep_vols else next(iter(prep_vols))
    ref_img = sitk.ReadImage(str(prep_vols[ref_mod]))
    ref_arr = sitk.GetArrayFromImage(ref_img).astype(np.float32)

    brain = ref_arr != 0.0
    if not brain.any():
        raise ValueError("Preprocessed MRI brain volume is empty; cannot run automated tumor segmentation.")

    t1ce_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(prep_vols["T1ce"]))).astype(np.float32) if "T1ce" in prep_vols else ref_arr
    t1_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(prep_vols["T1"]))).astype(np.float32) if "T1" in prep_vols else None
    flair_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(prep_vols["FLAIR"]))).astype(np.float32) if "FLAIR" in prep_vols else None

    # Enhancing signal: T1ce - T1 subtraction highlights gadolinium leakage
    enh = (t1ce_arr - t1_arr) if t1_arr is not None else t1ce_arr
    enh_brain = enh[brain]
    et_thr = max(1.8, float(np.percentile(enh_brain, 99.0)))
    et_cand = sitk.GetImageFromArray((brain & (enh >= et_thr) & (t1ce_arr > 1.0)).astype(np.uint8))
    et_open = sitk.GetArrayFromImage(sitk.BinaryMorphologicalOpening(et_cand, (1, 1, 1))).astype(bool)
    et_mask = _largest_components(et_open, min_voxels=min_et_voxels, max_components=2)

    # fallback for low-contrast / synthetic volumes
    if not et_mask.any():
        et_thr_lo = float(np.percentile(enh_brain, 95.0))
        et_mask = _largest_components(brain & (enh >= et_thr_lo), min_voxels=max(4, min_et_voxels // 2), max_components=1)

    # Edema / peritumoral FLAIR hyperintensity anchored near ET
    flair_src = flair_arr if flair_arr is not None else ref_arr
    ed_thr = max(1.4, float(np.percentile(flair_src[brain], 95.0)))
    ed_cand = brain & (flair_src >= ed_thr) & (~et_mask)
    if et_mask.any():
        et_sitk = sitk.GetImageFromArray(et_mask.astype(np.uint8))
        near_tumor = sitk.GetArrayFromImage(sitk.BinaryDilate(et_sitk, (18, 18, 18))).astype(bool)
        edema_mask = _largest_components(ed_cand & near_tumor, min_voxels=10, max_components=2)
    else:
        edema_mask = _largest_components(ed_cand, min_voxels=15, max_components=2)

    # Necrotic core: only directly enclosed by or tightly adjacent to ET
    ncr_mask = np.zeros_like(et_mask, dtype=bool)
    if et_mask.any():
        near_et = sitk.GetArrayFromImage(sitk.BinaryDilate(sitk.GetImageFromArray(et_mask.astype(np.uint8)), (2, 2, 2))).astype(bool)
        ncr_mask = _largest_components(brain & near_et & (t1ce_arr < -0.5) & (~et_mask), min_voxels=6, max_components=2)

    label_arr = np.zeros_like(ref_arr, dtype=np.uint8)
    label_arr[edema_mask] = 2
    label_arr[ncr_mask] = 1
    label_arr[et_mask] = 3

    out = Path(out_mask_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mask_img = sitk.GetImageFromArray(label_arr)
    mask_img.CopyInformation(ref_img)
    sitk.WriteImage(mask_img, str(out))

    return {
        "output_path": str(out),
        "auto_generated": True,
        "method": "multimodal_intensity_morphology",
        "voxels": {
            "NCR_NET": int((label_arr == 1).sum()),
            "EDEMA_SNFH": int((label_arr == 2).sum()),
            "ET": int((label_arr == 3).sum()),
        },
    }
