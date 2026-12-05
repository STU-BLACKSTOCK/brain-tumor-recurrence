import hashlib
import json

import joblib
import nibabel as nib
import numpy as np
from sklearn.dummy import DummyClassifier

from ml.fusion.multimodal import LateFusionStacker
from ml.models.resnet3d import ResNet3D18
from ml.training.train_deep import save_torch_checkpoint
from tests.test_api import API, mk_patient


def test_model_switcher_and_evaluation_routes(client, tmp_path, monkeypatch):
    # Prepare two tiny servable models + one survival metrics JSON + one unservable model
    root = tmp_path / "models"
    for name, req_img in [("m1_clin", False), ("m2_rad", True)]:
        d = root / name
        d.mkdir(parents=True)
        clf = DummyClassifier(strategy="prior").fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
        w = d / "model.joblib"
        joblib.dump({"model": clf}, w)
        sha = hashlib.sha256(w.read_bytes()).hexdigest()
        (d / "features.json").write_text(json.dumps({"features": ["clin_age"]}), encoding="utf-8")
        (d / "metrics.json").write_text(
            json.dumps({"model_version": name, "scalars": {"roc_auc": 0.75}}), encoding="utf-8"
        )
        (d / "manifest.json").write_text(
            json.dumps({
                "name": name,
                "version": name,
                "horizon_months": 6,
                "threshold": 0.5,
                "architecture": name,
                "requires_imaging": req_img,
                "weights": "model.joblib",
                "weights_sha256": sha,
                "feature_schema": "features.json",
                "metrics_file": "metrics.json",
            }),
            encoding="utf-8",
        )

    cfb = root / "radiomics_cfb-0.2.0"
    cfb.mkdir(parents=True)
    (cfb / "manifest.json").write_text(
        json.dumps({"name": "cfb", "version": "0.2.0", "weights": "model.joblib", "requires_imaging": True}),
        encoding="utf-8",
    )
    (cfb / "metrics.json").write_text(json.dumps({"model_version": "0.2.0", "scalars": {"roc_auc": 0.66}}), encoding="utf-8")

    surv = root / "survival_mu-0.1.0"
    surv.mkdir(parents=True)
    (surv / "survival_metrics.json").write_text(
        json.dumps({"n_patients": 124, "n_events": 94, "n_censored": 30, "oof_c_index": 0.6663}), encoding="utf-8"
    )

    monkeypatch.setenv("MODEL_DIR", str(root))
    monkeypatch.setenv("ACTIVE_MODEL", "m1_clin")
    from app.core.config import get_settings
    from app.inference.registry import reset_inference_cache

    get_settings.cache_clear()
    reset_inference_cache()

    avail = client.get(f"{API}/models/available").json()
    by_id = {m["id"]: m for m in avail}
    assert by_id["m1_clin"]["active"] is True and by_id["m1_clin"]["servable"] is True
    assert by_id["m2_rad"]["active"] is False and by_id["m2_rad"]["servable"] is True
    assert by_id["radiomics_cfb-0.2.0"]["servable"] is False

    # Switch to m2_rad via API without touching .env or restarting
    sel = client.post(f"{API}/models/select", json={"model_id": "m2_rad"})
    assert sel.status_code == 200
    assert sel.json()["real"]["model_version"] == "m2_rad"
    assert sel.json()["real"]["details"]["requires_imaging"] is True

    # Reject offline benchmark selection
    bad = client.post(f"{API}/models/select", json={"model_id": "radiomics_cfb-0.2.0"})
    assert bad.status_code == 400

    # Query evaluation for another checkpoint + check survival attached
    ev = client.get(f"{API}/models/evaluation?model_id=m1_clin").json()
    assert ev["available"] is True
    assert ev["metrics"]["model_version"] == "m1_clin"
    assert ev["survival"]["oof_c_index"] == 0.6663


def test_real_multimodal_fusion_end_to_end(client, tmp_path, monkeypatch):
    root = tmp_path / "models"
    net = ResNet3D18(in_channels=4, proj_dim=16)
    save_torch_checkpoint(
        net,
        root / "resnet3d_mu-0.3.0",
        arch_type="resnet3d",
        version="syn-resnet",
        y_test=np.array([0, 1, 0, 1]),
        p_test=np.array([0.2, 0.8, 0.3, 0.7]),
        threshold=0.5,
        trained_on="syn",
        model_kwargs={"in_channels": 4, "proj_dim": 16},
        crop_size=(32, 32, 32),
    )

    clin_clf = DummyClassifier(strategy="constant", constant=1).fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    rad_clf = DummyClassifier(strategy="constant", constant=1).fit(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0, 1]))
    stacker = LateFusionStacker().fit(
        np.array([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9], [0.2, 0.2, 0.2], [0.8, 0.8, 0.8]]),
        np.array([0, 1, 0, 1]),
    )

    fdir = root / "syn_fusion"
    fdir.mkdir(parents=True)
    w = fdir / "model.joblib"
    joblib.dump(
        {
            "model": stacker,
            "late_stacker": stacker,
            "clin_model": clin_clf,
            "rad_model": rad_clf,
            "clin_cols": ["clin_age"],
            "comb_cols": ["clin_age", "vol_ET_ml"],
            "resnet_ckpt": "resnet3d_mu-0.3.0",
        },
        w,
    )
    sha = hashlib.sha256(w.read_bytes()).hexdigest()
    (fdir / "features.json").write_text(
        json.dumps({"features": ["clin_age", "vol_ET_ml"], "crop_size": [32, 32, 32], "resnet_ckpt": "resnet3d_mu-0.3.0"}),
        encoding="utf-8",
    )
    (fdir / "metrics.json").write_text(json.dumps({"model_version": "syn-fusion-0.5", "scalars": {"roc_auc": 0.8}}), encoding="utf-8")
    (fdir / "manifest.json").write_text(
        json.dumps({
            "name": "multimodal_fusion",
            "version": "syn-fusion-0.5",
            "horizon_months": 6,
            "threshold": 0.5,
            "architecture": "LateFusionStacker",
            "architecture_type": "multimodal_fusion",
            "crop_size": [32, 32, 32],
            "label_map": {"NCR_NET": 1, "EDEMA_SNFH": 2, "ET": 3, "CAVITY": 4},
            "requires_imaging": True,
            "weights": "model.joblib",
            "weights_sha256": sha,
            "feature_schema": "features.json",
            "metrics_file": "metrics.json",
        }),
        encoding="utf-8",
    )

    monkeypatch.setenv("MODEL_DIR", str(root))
    monkeypatch.setenv("ACTIVE_MODEL", "syn_fusion")
    from app.core.config import get_settings
    from app.inference.registry import reset_inference_cache

    get_settings.cache_clear()
    reset_inference_cache()

    rng = np.random.default_rng(11)
    vol = np.zeros((32, 32, 32), dtype=np.float32)
    vol[4:28, 4:28, 4:28] = rng.normal(250.0, 20.0, size=(24, 24, 24)).astype(np.float32)
    msk = np.zeros((32, 32, 32), dtype=np.int16)
    msk[10:18, 10:18, 10:18] = 3
    img_p, msk_p = tmp_path / "t1ce.nii.gz", tmp_path / "tumorMask.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(img_p))
    nib.save(nib.Nifti1Image(msk, np.eye(4)), str(msk_p))

    pid = mk_patient(client, code="FUS-SYN-1")["id"]
    s1 = client.post(f"{API}/patients/{pid}/scans", data={"modality": "T1ce", "timepoint_label": "T0", "timepoint_index": 0}, files={"file": ("t1ce.nii.gz", img_p.read_bytes())}).json()["id"]
    s2 = client.post(f"{API}/patients/{pid}/scans", data={"modality": "OTHER", "timepoint_label": "T0", "timepoint_index": 0}, files={"file": ("tumorMask.nii.gz", msk_p.read_bytes())}).json()["id"]

    pred_id = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [s1, s2], "mode": "real"}).json()["id"]
    assert client.get(f"{API}/predictions/{pred_id}/status").json()["status"] == "completed"
    res = client.get(f"{API}/predictions/{pred_id}/result").json()["result"]
    assert res["model_version"] == "syn-fusion-0.5"
    assert "LateFusionStacker" in res["notes"]
    assert len(res["explainability"]) == 1 and res["explainability"][0]["kind"] == "gradcam"
