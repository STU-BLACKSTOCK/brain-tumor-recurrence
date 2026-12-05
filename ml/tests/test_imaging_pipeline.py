from pathlib import Path

import nibabel as nib
import numpy as np

from ml.feature_extraction.radiomics import extract_multimodal_imaging_features
from ml.feature_extraction.temporal import temporal_features
from ml.preprocessing.volume import check_volume, preprocess_case, zscore_in_mask
from ml.segmentation.metrics import dice, hd95, region_volumes_ml, validate_mask_alignment


def _write_synthetic_nifti(path: Path, arr: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> Path:
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    img = nib.Nifti1Image(arr, affine)
    nib.save(img, str(path))
    return path


def test_preprocessing_segmentation_and_imaging_features(tmp_path):
    # Create synthetic brain MRI (24x24x24) and matching 2-label tumor mask
    rng = np.random.default_rng(12)
    vol = np.zeros((24, 24, 24), dtype=np.float32)
    vol[4:20, 4:20, 4:20] = rng.normal(500.0, 40.0, size=(16, 16, 16)).astype(np.float32)
    vol[10:15, 10:15, 10:15] += 250.0  # bright lesion

    mask = np.zeros((24, 24, 24), dtype=np.int16)
    mask[10:15, 10:15, 10:15] = 3  # ET (125 voxels = 0.125 ml at 1mm^3)
    mask[8:10, 10:15, 10:15] = 2   # EDEMA (50 voxels = 0.05 ml)

    img_p = _write_synthetic_nifti(tmp_path / "t1ce.nii.gz", vol)
    msk_p = _write_synthetic_nifti(tmp_path / "mask.nii.gz", mask)

    qc = check_volume(img_p)
    assert qc["shape"] == (24, 24, 24) and qc["n_nan_or_inf"] == 0 and not qc["is_constant"]

    cfg_p = Path(__file__).resolve().parents[1] / "configs" / "preprocess.yaml"
    prep = preprocess_case([("T1ce", 0, img_p)], cfg_path=cfg_p, out_dir=tmp_path / "work")
    out_p = Path(prep["volumes"][0]["output_path"])
    assert out_p.is_file()

    # Validate mask alignment against preprocessed volume
    align = validate_mask_alignment(msk_p, out_p, expected_labels={2, 3})
    assert align["aligned"] is True

    vols = region_volumes_ml(mask, (1.0, 1.0, 1.0), {"EDEMA": 2, "ET": 3})
    assert abs(vols["ET"] - 0.125) < 1e-6 and abs(vols["EDEMA"] - 0.05) < 1e-6

    assert dice(mask == 3, mask == 3) == 1.0
    assert hd95(mask == 3, mask == 3) == 0.0

    # Temporal features: missing prior vs prior scan
    t_none = temporal_features(None, vols)
    assert t_none["tmp_has_prior"] == 0.0 and np.isnan(t_none["tmp_ET_abs_change_ml"])
    t_prev = temporal_features({"EDEMA": 0.04, "ET": 0.08}, vols, days_between=60.0)
    assert t_prev["tmp_has_prior"] == 1.0 and t_prev["tmp_ET_abs_change_ml"] > 0

    # Multimodal imaging feature extraction
    feats = extract_multimodal_imaging_features({"T1ce": out_p}, msk_p, labels={"EDEMA": 2, "ET": 3})
    assert feats["rad_T1ce_ET_voxel_count"] == 125.0
    assert feats["rad_T1ce_ET_missing"] == 0.0
    assert feats["rad_T1ce_ET_mean"] > feats["rad_T1ce_EDEMA_mean"]

    # Direct zscore_in_mask check
    z = zscore_in_mask(vol, vol > 0)
    assert abs(float(z[vol > 0].mean())) < 1e-4
