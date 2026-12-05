from pathlib import Path

import nibabel as nib
import numpy as np

from ml.models.resnet3d import ResNet3D18
from ml.training.train_deep import save_torch_checkpoint
from tests.test_api import API, mk_patient


def test_real_resnet3d_and_gradcam_artifact_serving(client, tmp_path, monkeypatch):
    # Create a tiny synthetic 32^3 ResNet3D18 checkpoint purely to verify PyTorch serving + Grad-CAM NIfTI artifact URLs
    net = ResNet3D18(in_channels=4, proj_dim=16)
    ckpt_dir = tmp_path / "models" / "syn_resnet"
    save_torch_checkpoint(
        net,
        ckpt_dir,
        arch_type="resnet3d",
        version="syn-resnet-0.3",
        y_test=np.array([0, 1, 0, 1]),
        p_test=np.array([0.2, 0.8, 0.3, 0.7]),
        threshold=None,
        trained_on="synthetic test",
        model_kwargs={"in_channels": 4, "proj_dim": 16},
        crop_size=(32, 32, 32),
    )

    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ACTIVE_MODEL", "syn_resnet")
    from app.core.config import get_settings
    from app.inference.registry import reset_inference_cache

    get_settings.cache_clear()
    reset_inference_cache()

    rng = np.random.default_rng(9)
    vol = np.zeros((32, 32, 32), dtype=np.float32)
    vol[4:28, 4:28, 4:28] = rng.normal(250.0, 25.0, size=(24, 24, 24)).astype(np.float32)
    img_p = tmp_path / "t1ce.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(img_p))

    pid = mk_patient(client, code="CNN-SYN-1")["id"]
    sid = client.post(
        f"{API}/patients/{pid}/scans",
        data={"modality": "T1ce", "timepoint_label": "T0", "timepoint_index": 0},
        files={"file": ("t1ce.nii.gz", img_p.read_bytes())},
    ).json()["id"]

    r = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [sid], "mode": "real"})
    assert r.status_code == 202
    pred_id = r.json()["id"]

    st = client.get(f"{API}/predictions/{pred_id}/status").json()
    assert st["status"] == "completed"

    res = client.get(f"{API}/predictions/{pred_id}/result").json()["result"]
    assert res["model_version"] == "syn-resnet-0.3"
    assert res["probability_is_synthetic"] is False
    assert len(res["explainability"]) == 1
    art = res["explainability"][0]
    assert art["kind"] == "gradcam" and art["filename"] == "gradcam_t0.nii.gz"

    # Fetch the generated Grad-CAM NIfTI artifact over HTTP
    art_resp = client.get(art["url"])
    assert art_resp.status_code == 200
    assert art_resp.content[:2] == b"\x1f\x8b"  # valid gzipped NIfTI

    # Traversal attempt rejected
    assert client.get(f"{API}/predictions/{pred_id}/artifacts/..secret").status_code == 400
