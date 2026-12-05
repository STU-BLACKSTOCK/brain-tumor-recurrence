import json

from tests.conftest import nifti_bytes
from tests.test_api import API, mk_patient, upload


def test_scan_file_served_and_errors(client):
    pid = mk_patient(client)["id"]
    sid = upload(client, pid, name="x.nii.gz").json()["id"]
    r = client.get(f"{API}/patients/{pid}/scans/{sid}/file")
    assert r.status_code == 200 and r.content == nifti_bytes(gz=True)
    assert f"scan_{sid}.nii.gz" in r.headers["content-disposition"]
    client.post(f"{API}/demo/seed")
    d = client.get(f"{API}/patients", params={"q": "DEMO-001"}).json()["items"][0]
    ds = client.get(f"{API}/patients/{d['id']}/scans").json()[0]["id"]
    r = client.get(f"{API}/patients/{d['id']}/scans/{ds}/file")
    assert r.status_code == 404 and r.json()["error"]["code"] == "NO_FILE"
    assert client.get(f"{API}/patients/{pid}/scans/{ds}/file").status_code == 404  # wrong patient


def test_history_search_and_error_code(client):
    a, b = mk_patient(client, "ALPHA-1")["id"], mk_patient(client, "BETA-1")["id"]
    for pid in (a, b):
        sid = upload(client, pid).json()["id"]
        client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [sid], "mode": "real"})
    r = client.get(f"{API}/predictions", params={"q": "alph"}).json()
    assert r["total"] == 1 and r["items"][0]["patient_code"] == "ALPHA-1"
    assert r["items"][0]["error_code"] == "STAGE_NOT_IMPLEMENTED"
    assert client.get(f"{API}/predictions", params={"status": "failed"}).json()["total"] == 2


def test_evaluation_endpoint(client, tmp_path, monkeypatch):
    e = client.get(f"{API}/models/evaluation").json()
    assert e["available"] is False and e["metrics"] is None
    (tmp_path / "models" / "m1").mkdir(parents=True)
    monkeypatch.setenv("ACTIVE_MODEL", "m1")
    from app.core.config import get_settings
    get_settings.cache_clear()
    assert client.get(f"{API}/models/evaluation").json()["available"] is False  # no metrics.json yet
    (tmp_path / "models" / "m1" / "metrics.json").write_text("not json")
    assert "unreadable" in client.get(f"{API}/models/evaluation").json()["message"]
    (tmp_path / "models" / "m1" / "metrics.json").write_text(json.dumps({"scalars": {"roc_auc": 0.5}}))
    e = client.get(f"{API}/models/evaluation").json()
    assert e["available"] and e["metrics"]["scalars"]["roc_auc"] == 0.5


def test_delete_prediction_cleans_artifacts_and_keeps_scans(client):
    pid = mk_patient(client, code="DEL-PRED-1")["id"]
    sid = upload(client, pid).json()["id"]
    pred_id = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [sid], "mode": "demo"}).json()["id"]
    assert client.get(f"{API}/predictions/{pred_id}/status").json()["status"] == "completed"
    assert client.get(f"{API}/predictions/{pred_id}/report").status_code == 200

    r = client.delete(f"{API}/predictions/{pred_id}")
    assert r.status_code == 204
    assert client.get(f"{API}/predictions/{pred_id}").status_code == 404
    # Patient and scan must remain untouched
    assert len(client.get(f"{API}/patients/{pid}/scans").json()) == 1
