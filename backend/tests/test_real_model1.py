from pathlib import Path
import json
import shutil

import joblib
import pandas as pd

from tests.test_api import API, mk_patient, upload


def _activate_clinical_checkpoint(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    ckpt_root = root / "ml" / "checkpoints"
    assert (ckpt_root / "clinical_mu-0.1.0" / "manifest.json").is_file()
    monkeypatch.setenv("MODEL_DIR", str(ckpt_root))
    monkeypatch.setenv("ACTIVE_MODEL", "clinical_mu-0.1.0")
    from app.core.config import get_settings
    from app.inference.registry import reset_inference_cache
    get_settings.cache_clear()
    reset_inference_cache()
    return ckpt_root / "clinical_mu-0.1.0"


def test_real_clinical_baseline_end_to_end_and_parity(client, monkeypatch):
    ckpt = _activate_clinical_checkpoint(monkeypatch)

    # Status and evaluation endpoints report loaded Model 1 and held-out metrics
    ms = client.get(f"{API}/models/status").json()
    assert ms["real"]["model_loaded"] is True
    assert ms["real"]["model_version"] == "clinical-mu-0.1.0"
    assert ms["real"]["details"]["requires_imaging"] is False

    ev = client.get(f"{API}/models/evaluation").json()
    assert ev["available"] is True
    assert ev["metrics"]["model_version"] == "clinical-mu-0.1.0"

    # Submit a real prediction via the API
    patient_payload = {
        "patient_code": "MU-TEST-1",
        "age": 65,
        "sex": "male",
        "diagnosis": "GBM (Grade 4)",
        "idh_status": "wildtype",
        "mgmt_status": "unmethylated",
        "radiotherapy": True,
        "radiotherapy_dose_gy": 60.0,
        "chemotherapy": True,
    }
    pid = mk_patient(client, code=patient_payload.pop("patient_code"), **patient_payload)["id"]
    sid = upload(client, pid).json()["id"]

    r = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [sid], "mode": "real"})
    assert r.status_code == 202
    pred_id = r.json()["id"]

    st = client.get(f"{API}/predictions/{pred_id}/status").json()
    assert st["status"] == "completed"
    assert [s["status"] for s in st["stages"]] == ["completed"] * 8

    res = client.get(f"{API}/predictions/{pred_id}/result").json()["result"]
    assert res["is_demo"] is False
    assert res["probability_is_synthetic"] is False
    assert res["risk_category"] in ("higher risk", "lower risk")
    assert res["model_version"] == "clinical-mu-0.1.0"
    assert 0.0 <= res["probability"] <= 1.0
    assert all(f["synthetic"] is False for f in res["top_features"])

    # Offline parity check against saved joblib model
    from ml.feature_extraction.clinical import CLINICAL_FEATURE_NAMES, encode_clinical_record
    bundle = joblib.load(ckpt / "model.joblib")
    row = pd.DataFrame([encode_clinical_record(patient_payload)]).reindex(columns=CLINICAL_FEATURE_NAMES)
    offline_p = round(float(bundle["model"].predict_proba(row)[:, 1][0]), 4)
    assert abs(res["probability"] - offline_p) < 1e-4


def test_real_clinical_sha_mismatch_fails_cleanly(client, tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[2] / "ml" / "checkpoints" / "clinical_mu-0.1.0"
    dst = tmp_path / "models" / "clinical_bad"
    shutil.copytree(src, dst)
    m = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    m["weights_sha256"] = "0" * 64
    (dst / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ACTIVE_MODEL", "clinical_bad")
    from app.core.config import get_settings
    from app.inference.registry import reset_inference_cache
    get_settings.cache_clear()
    reset_inference_cache()

    ms = client.get(f"{API}/models/status").json()
    assert ms["real"]["model_loaded"] is False
    assert "SHA-256" in ms["real"]["message"]

    pid = mk_patient(client, code="BADHASH-1")["id"]
    sid = upload(client, pid).json()["id"]
    pred_id = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [sid], "mode": "real"}).json()["id"]
    st = client.get(f"{API}/predictions/{pred_id}/status").json()
    assert st["status"] == "failed"
    assert st["error"]["code"] == "MODEL_NOT_AVAILABLE"
