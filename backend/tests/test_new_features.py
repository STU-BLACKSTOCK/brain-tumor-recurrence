import io
import json
import zipfile

import joblib
import nibabel as nib
import numpy as np
import SimpleITK as sitk

from ml.feature_extraction.clinical import CLINICAL_FEATURE_NAMES
from ml.models.resnet3d import ResNet3D18
from ml.models.siamese3d import SiameseDelta3D
from ml.models.survival import CoxPHSurvival
from ml.training.train_deep import save_torch_checkpoint
from tests.test_api import API, mk_patient


def test_patch_patient_and_survival_endpoint(client, tmp_path, monkeypatch):
    # Prepare tiny Cox PH survival checkpoint
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, len(CLINICAL_FEATURE_NAMES)))
    t = np.exp(-0.3 * X[:, 0]) * 180.0
    e = rng.random(30) > 0.2
    cox = CoxPHSurvival(l2=2.0).fit(X, e, t)

    ckpt_root = tmp_path / "models"
    sdir = ckpt_root / "survival_mu-0.1.0"
    sdir.mkdir(parents=True)
    joblib.dump({"model": cox, "features": list(CLINICAL_FEATURE_NAMES), "horizons": [30, 183, 365]}, sdir / "model.joblib")
    (sdir / "survival_metrics.json").write_text(json.dumps({"oof_c_index": 0.6663}), encoding="utf-8")

    monkeypatch.setenv("MODEL_DIR", str(ckpt_root))
    from app.core.config import get_settings

    get_settings.cache_clear()

    pid = mk_patient(client, code="EDIT-SURV-1", age=50, sex="male")["id"]
    up = client.patch(f"{API}/patients/{pid}", json={"age": 61, "idh_status": "mutant", "radiotherapy": True})
    assert up.status_code == 200 and up.json()["age"] == 61 and up.json()["idh_status"] == "mutant"
    assert up.json()["patient_code"] == "EDIT-SURV-1"

    surv = client.get(f"{API}/patients/{pid}/survival")
    assert surv.status_code == 200
    body = surv.json()
    assert body["available"] is True and 0.0 <= body["pfs_6m"] <= 1.0 and len(body["curve"]) == 3


def test_dicom_zip_auto_converts_to_nifti(client, tmp_path):
    # Create a real 3D DICOM series via SimpleITK inside a zip archive
    vol = sitk.GetImageFromArray(np.random.default_rng(5).integers(0, 500, size=(8, 16, 16), dtype=np.int16))
    vol.SetSpacing((1.0, 1.0, 2.0))
    dcm_dir = tmp_path / "dcm"
    dcm_dir.mkdir()
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for z in range(8):
        sl = vol[:, :, z]
        sl.SetMetaData("0020|000d", "1.2.826.0.1.3680043.8.498.1")
        sl.SetMetaData("0020|000e", "1.2.826.0.1.3680043.8.498.2")
        sl.SetMetaData("0020|0013", str(z + 1))
        sl.SetMetaData("0020|0032", f"0\\0\\{z * 2.0}")
        writer.SetFileName(str(dcm_dir / f"slice_{z:03d}.dcm"))
        writer.Execute(sl)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in sorted(dcm_dir.glob("*.dcm")):
            zf.write(p, arcname=p.name)

    pid = mk_patient(client, code="DCM-CONV-1")["id"]
    resp = client.post(
        f"{API}/patients/{pid}/scans",
        data={"modality": "T1ce", "timepoint_label": "T0", "timepoint_index": 0},
        files={"file": ("series.zip", buf.getvalue())},
    )
    assert resp.status_code == 201
    scan = resp.json()
    assert scan["file_format"] == "nifti_gz"
    assert scan["header_info"]["shape"] == [16, 16, 8]
    assert any("Converted DICOM series" in w for w in scan["header_info"]["warnings"])


def test_real_siamese3d_longitudinal_serving(client, tmp_path, monkeypatch):
    enc = ResNet3D18(in_channels=4, proj_dim=128)
    siam = SiameseDelta3D(enc, d_enc=512, d_out=128)
    ckpt_dir = tmp_path / "models" / "syn_siamese"
    save_torch_checkpoint(
        siam,
        ckpt_dir,
        arch_type="siamese3d",
        version="syn-siam-0.4",
        y_test=np.array([0, 1, 0, 1]),
        p_test=np.array([0.2, 0.8, 0.3, 0.7]),
        threshold=0.5,
        trained_on="syn",
        model_kwargs={"in_channels": 4, "d_enc": 512, "d_out": 128},
        crop_size=(32, 32, 32),
    )

    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ACTIVE_MODEL", "syn_siamese")
    from app.core.config import get_settings
    from app.inference.registry import reset_inference_cache

    get_settings.cache_clear()
    reset_inference_cache()

    rng = np.random.default_rng(19)
    vol = np.zeros((32, 32, 32), dtype=np.float32)
    vol[4:28, 4:28, 4:28] = rng.normal(200.0, 20.0, size=(24, 24, 24)).astype(np.float32)
    p_nii = tmp_path / "t1ce.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(p_nii))

    pid = mk_patient(client, code="SIAM-SYN-1")["id"]
    s0 = client.post(f"{API}/patients/{pid}/scans", data={"modality": "T1ce", "timepoint_label": "Baseline", "timepoint_index": 0}, files={"file": ("t1c_0.nii.gz", p_nii.read_bytes())}).json()["id"]
    s1 = client.post(f"{API}/patients/{pid}/scans", data={"modality": "T1ce", "timepoint_label": "Followup", "timepoint_index": 1}, files={"file": ("t1c_1.nii.gz", p_nii.read_bytes())}).json()["id"]

    pred_id = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [s0, s1], "mode": "real"}).json()["id"]
    assert client.get(f"{API}/predictions/{pred_id}/status").json()["status"] == "completed"
    res = client.get(f"{API}/predictions/{pred_id}/result").json()["result"]
    assert res["model_version"] == "syn-siam-0.4"
    assert "longitudinal (T-1, T0) pair" in res["notes"]
    assert len(res["explainability"]) == 1 and res["explainability"][0]["kind"] == "gradcam"
