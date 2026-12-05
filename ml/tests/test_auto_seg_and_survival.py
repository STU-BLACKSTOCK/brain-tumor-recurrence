import nibabel as nib
import numpy as np

from ml.segmentation.auto_segment import segment_tumor_auto
from ml.training.train_survival import predict_patient_survival
from pathlib import Path


def test_auto_segmentation_writes_aligned_mask(tmp_path):
    rng = np.random.default_rng(1)
    t1 = np.zeros((24, 24, 24), dtype=np.float32)
    t1[2:22, 2:22, 2:22] = rng.normal(0.0, 0.4, size=(20, 20, 20))
    t1ce = t1.copy()
    t1ce[10:15, 10:15, 10:15] = 3.5
    flair = t1.copy()
    flair[8:17, 8:17, 8:17] = 2.5

    p_t1, p_t1ce, p_flair = tmp_path / "t1.nii.gz", tmp_path / "t1ce.nii.gz", tmp_path / "flair.nii.gz"
    for path, arr in [(p_t1, t1), (p_t1ce, t1ce), (p_flair, flair)]:
        nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))

    out_mask = tmp_path / "auto_mask.nii.gz"
    res = segment_tumor_auto({"T1": str(p_t1), "T1ce": str(p_t1ce), "FLAIR": str(p_flair)}, out_mask, min_et_voxels=8)
    assert out_mask.is_file() and res["auto_generated"] is True
    assert res["voxels"]["ET"] > 0


def test_survival_model_patient_prediction_if_checkpoint_present():
    ckpt = Path(__file__).resolve().parents[2] / "ml" / "checkpoints" / "survival_mu-0.1.0"
    if not (ckpt / "model.joblib").is_file():
        return
    res = predict_patient_survival({"age": 55, "sex": "male", "diagnosis": "GBM (Grade 4)"}, ckpt)
    assert res is not None and 0.0 <= res["pfs_6m"] <= 1.0 and len(res["curve"]) >= 5
