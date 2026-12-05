from tests.conftest import nifti_bytes

API = "/api/v1"


def mk_patient(c, code="P-001", **kw):
    r = c.post(f"{API}/patients", json={"patient_code": code, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def upload(c, pid, modality="T1ce", tp=0, name="a.nii.gz", content=None):
    content = content if content is not None else nifti_bytes(gz=name.endswith(".gz"))
    return c.post(f"{API}/patients/{pid}/scans", data={"modality": modality, "timepoint_label": f"TP{tp}",
                  "timepoint_index": tp}, files={"file": (name, content)})


def test_health(client):
    r = client.get(f"{API}/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_patient_crud_and_search(client):
    p = mk_patient(client, "ABC-1", age=55, mgmt_status="methylated")
    assert p["scan_count"] == 0
    assert client.post(f"{API}/patients", json={"patient_code": "ABC-1"}).json()["error"]["code"] == "PATIENT_EXISTS"
    assert client.post(f"{API}/patients", json={"patient_code": "bad code!"}).status_code == 422
    mk_patient(client, "XYZ-2")
    r = client.get(f"{API}/patients", params={"q": "abc"}).json()
    assert r["total"] == 1 and r["items"][0]["patient_code"] == "ABC-1"
    assert client.get(f"{API}/patients", params={"mgmt_status": "methylated"}).json()["total"] == 1
    assert client.get(f"{API}/patients/999").status_code == 404


def test_upload_valid_and_invalid(client):
    pid = mk_patient(client)["id"]
    r = upload(client, pid)
    assert r.status_code == 201
    s = r.json()
    assert s["header_info"]["shape"] == [4, 4, 4] and s["file_format"] == "nifti_gz"
    assert "stored_path" not in s
    assert upload(client, pid, name="b.nii", content=nifti_bytes()).status_code == 201
    bad = upload(client, pid, name="c.nii", content=b"not a nifti" * 50)
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "INVALID_MRI_FILE"
    assert upload(client, pid, name="d.png", content=b"x").json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"
    assert upload(client, pid, name="e.nii", content=b"").json()["error"]["code"] == "EMPTY_FILE"
    assert len(client.get(f"{API}/patients/{pid}/scans").json()) == 2


def test_demo_prediction_lifecycle(client):
    assert client.post(f"{API}/demo/seed").json()["created"] == 5
    assert client.post(f"{API}/demo/seed").json()["created"] == 0  # idempotent
    patient = client.get(f"{API}/patients", params={"q": "DEMO-001"}).json()["items"][0]
    scans = [s["id"] for s in client.get(f"{API}/patients/{patient['id']}/scans").json()]
    r = client.post(f"{API}/predictions", json={"patient_id": patient["id"], "scan_ids": scans, "mode": "demo"})
    assert r.status_code == 202
    pid = r.json()["id"]
    st = client.get(f"{API}/predictions/{pid}/status").json()
    assert st["status"] == "completed" and st["progress_pct"] == 100
    assert [s["status"] for s in st["stages"]] == ["completed"] * 8
    assert all(s["message"] for s in st["stages"])
    res = client.get(f"{API}/predictions/{pid}/result").json()["result"]
    assert res["is_demo"] and res["probability_is_synthetic"] and res["risk_category"] is None
    assert "not be used for clinical" in res["disclaimer"]
    rep = client.get(f"{API}/predictions/{pid}/report")
    assert rep.status_code == 200 and "DEMO OUTPUT" in rep.text
    hist = client.get(f"{API}/predictions", params={"patient_id": patient["id"]}).json()
    assert hist["total"] == 1 and hist["items"][0]["patient_code"] == "DEMO-001"


def test_real_mode_fails_honestly(client):
    pid = mk_patient(client)["id"]
    sid = upload(client, pid).json()["id"]
    r = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [sid], "mode": "real"})
    p = r.json()["id"]
    st = client.get(f"{API}/predictions/{p}/status").json()
    assert st["status"] == "failed"
    assert st["error"]["code"] == "STAGE_NOT_IMPLEMENTED" and st["error"]["stage"] == "mri_preprocessing"
    by = {s["key"]: s["status"] for s in st["stages"]}
    assert by["input_validation"] == "completed" and by["mri_preprocessing"] == "failed"
    assert by["result_generation"] == "skipped"
    assert client.get(f"{API}/predictions/{p}/result").status_code == 409
    assert client.get(f"{API}/predictions/{p}").json()["probability"] is None


def test_real_mode_validation_catches_missing_file(client):
    import os
    from pathlib import Path
    pid = mk_patient(client)["id"]
    s = upload(client, pid).json()
    from app.database.session import session_scope
    from app.models import Scan
    with session_scope() as db:
        os.remove(db.get(Scan, s["id"]).stored_path)
    p = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [s["id"]], "mode": "real"}).json()["id"]
    st = client.get(f"{API}/predictions/{p}/status").json()
    assert st["error"]["code"] == "INPUT_VALIDATION_FAILED" and st["error"]["stage"] == "input_validation"


def test_prediction_rejects_foreign_scans(client):
    a, b = mk_patient(client, "A-1")["id"], mk_patient(client, "B-1")["id"]
    sid = upload(client, a).json()["id"]
    r = client.post(f"{API}/predictions", json={"patient_id": b, "scan_ids": [sid], "mode": "demo"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_SCANS"
    assert client.post(f"{API}/predictions", json={"patient_id": b, "scan_ids": [], "mode": "demo"}).status_code == 422


def test_model_status_overview_stages(client):
    m = client.get(f"{API}/models/status").json()
    assert m["real"]["model_loaded"] is False and m["demo"]["is_mock"] is True
    o = client.get(f"{API}/overview").json()
    assert o["dataset"]["status"] == "not_configured" and o["model"]["model_loaded"] is False
    assert len(client.get(f"{API}/pipeline/stages").json()) == 8


def test_validation_error_does_not_echo_input(client):
    r = client.post(f"{API}/patients", json={"patient_code": "OK-1", "age": 999, "notes": "SECRET-NOTE"})
    assert r.status_code == 422 and "SECRET-NOTE" not in r.text and "999" not in r.text
