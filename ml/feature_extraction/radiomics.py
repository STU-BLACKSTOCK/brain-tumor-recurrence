"""3D ROI intensity and shape feature extraction (PyRadiomics when available, SimpleITK/NumPy fallback)."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import SimpleITK as sitk


def extract_region_imaging_features(
    image_path: str | Path,
    mask_path: str | Path,
    *,
    label_id: int,
    prefix: str,
    min_voxels: int = 10,
    radiomics_cfg: Optional[str | Path] = None,
) -> dict[str, float]:
    """Extract first-order intensity + 3D shape features for one (modality, tumor-region) pair."""
    if radiomics_cfg is not None:
        try:
            from radiomics import featureextractor  # type: ignore

            ext = featureextractor.RadiomicsFeatureExtractor(str(radiomics_cfg))
            res = ext.execute(str(image_path), str(mask_path), label=int(label_id))
            return {f"rad_{prefix}_{k}": float(v) for k, v in res.items() if not k.startswith("diagnostics_")}
        except ImportError:
            pass

    img = sitk.ReadImage(str(image_path))
    msk = sitk.ReadImage(str(mask_path))
    if (
        msk.GetSize() != img.GetSize()
        or any(abs(a - b) > 1e-4 for a, b in zip(msk.GetSpacing(), img.GetSpacing()))
        or any(abs(a - b) > 1e-4 for a, b in zip(msk.GetOrigin(), img.GetOrigin()))
        or any(abs(a - b) > 1e-4 for a, b in zip(msk.GetDirection(), img.GetDirection()))
    ):
        msk = sitk.Resample(msk, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, msk.GetPixelID())
    arr = sitk.GetArrayFromImage(img).astype(np.float64)
    m_arr = sitk.GetArrayFromImage(msk) == int(label_id)
    n_vox = int(m_arr.sum())
    voxel_ml = float(np.prod(img.GetSpacing())) / 1000.0
    vol_ml = n_vox * voxel_ml

    keys = [
        "voxel_count",
        "volume_ml",
        "mean",
        "std",
        "median",
        "p10",
        "p90",
        "iqr",
        "skewness",
        "energy",
        "surface_area_mm2",
        "sphericity",
        "missing",
    ]
    if n_vox < min_voxels:
        out = {f"rad_{prefix}_{k}": float("nan") for k in keys}
        out[f"rad_{prefix}_voxel_count"] = float(n_vox)
        out[f"rad_{prefix}_volume_ml"] = vol_ml
        out[f"rad_{prefix}_missing"] = 1.0
        return out

    vals = arr[m_arr]
    mu = float(vals.mean())
    sd = float(vals.std())
    p10, p25, p50, p75, p90 = [float(x) for x in np.percentile(vals, [10, 25, 50, 75, 90])]
    skew = float(((vals - mu) ** 3).mean() / (sd**3 + 1e-8)) if sd > 1e-8 else 0.0
    energy = float(np.sum(vals**2))

    # 3D shape statistics via SimpleITK LabelShapeStatisticsImageFilter
    bin_msk = sitk.Cast(msk == int(label_id), sitk.sitkUInt8)
    lss = sitk.LabelShapeStatisticsImageFilter()
    lss.Execute(bin_msk)
    surf_mm2 = float(lss.GetPerimeter(1)) if lss.HasLabel(1) else float("nan")
    sphericity = float(lss.GetRoundness(1)) if lss.HasLabel(1) else float("nan")

    return {
        f"rad_{prefix}_voxel_count": float(n_vox),
        f"rad_{prefix}_volume_ml": vol_ml,
        f"rad_{prefix}_mean": mu,
        f"rad_{prefix}_std": sd,
        f"rad_{prefix}_median": p50,
        f"rad_{prefix}_p10": p10,
        f"rad_{prefix}_p90": p90,
        f"rad_{prefix}_iqr": p75 - p25,
        f"rad_{prefix}_skewness": skew,
        f"rad_{prefix}_energy": energy,
        f"rad_{prefix}_surface_area_mm2": surf_mm2,
        f"rad_{prefix}_sphericity": sphericity,
        f"rad_{prefix}_missing": 0.0,
    }


def extract_multimodal_imaging_features(
    modality_paths: Mapping[str, str | Path],
    mask_path: str | Path,
    *,
    labels: Mapping[str, int],
    radiomics_cfg: Optional[str | Path] = None,
) -> dict[str, float]:
    """Extract features across all available modalities and named tumor regions."""
    feats: dict[str, float] = {}
    for mod, img_path in sorted(modality_paths.items()):
        for region_name, label_id in labels.items():
            feats.update(
                extract_region_imaging_features(
                    img_path,
                    mask_path,
                    label_id=label_id,
                    prefix=f"{mod}_{region_name}",
                    radiomics_cfg=radiomics_cfg,
                )
            )
    return feats
