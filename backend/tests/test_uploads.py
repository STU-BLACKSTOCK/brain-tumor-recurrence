import gzip
import io
import struct
import zipfile
from pathlib import Path

from tests.conftest import nifti_bytes
from tests.test_api import API, mk_patient, upload


def _dicom_like() -> bytes:
    return b"\x00" * 128 + b"DICM" + b"\x00" * 64


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_size_limit_enforced_and_partial_file_removed(client, monkeypatch, tmp_path):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    from app.core.config import get_settings
    get_settings.cache_clear()
    pid = mk_patient(client, "BIG-1")["id"]
    r = upload(client, pid, name="big.nii", content=b"\x00" * (2 * 1024 * 1024))
    assert r.status_code == 413 and r.json()["error"]["code"] == "FILE_TOO_LARGE"
    leftovers = [p for p in (tmp_path / "uploads").rglob("*") if p.is_file()]
    assert leftovers == []
    assert client.get(f"{API}/patients/{pid}/scans").json() == []


def test_dicom_zip_valid_and_invalid(client):
    pid = mk_patient(client, "DCM-1")["id"]
    ok = upload(client, pid, name="series.zip", content=_zip({"a/1.dcm": _dicom_like(), "a/2.dcm": _dicom_like()}))
    assert ok.status_code == 201 and ok.json()["file_format"] == "dicom_zip"
    assert ok.json()["header_info"]["dicom_file_count"] == 2
    assert client.get(f"{API}/patients/{pid}/scans/{ok.json()['id']}/file").json()["error"]["code"] == "VIEWER_UNSUPPORTED_FORMAT"
    no_dcm = upload(client, pid, name="x.zip", content=_zip({"readme.txt": b"hi"}))
    assert no_dcm.status_code == 422 and "No DICOM" in no_dcm.json()["error"]["message"]
    bad_pre = upload(client, pid, name="y.zip", content=_zip({"a.dcm": b"not dicom" * 40}))
    assert bad_pre.status_code == 422 and "DICM" in bad_pre.json()["error"]["message"]
    unsafe = upload(client, pid, name="z.zip", content=_zip({"../evil.dcm": _dicom_like()}))
    assert unsafe.status_code == 422 and "unsafe" in unsafe.json()["error"]["message"]
    not_zip = upload(client, pid, name="w.zip", content=b"plain text, not a zip" * 10)
    assert not_zip.status_code == 422


def test_nifti_edge_cases(client):
    pid = mk_patient(client, "NII-1")["id"]
    h = bytearray(nifti_bytes()); struct.pack_into("<i", h, 0, 540)          # NIfTI-2 header size
    r = upload(client, pid, name="n2.nii", content=bytes(h))
    assert r.status_code == 422 and "NIfTI-2" in r.json()["error"]["message"]
    r = upload(client, pid, name="fake.nii.gz", content=b"this is not gzip" * 30)
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_MRI_FILE"
    h4 = bytearray(nifti_bytes()); struct.pack_into("<8h", h4, 40, 4, 4, 4, 4, 3, 1, 1, 1)   # 4D, 3 volumes
    r = upload(client, pid, name="four_d.nii", content=bytes(h4))
    assert r.status_code == 201 and any("4D" in w for w in r.json()["header_info"]["warnings"])
    h2 = bytearray(nifti_bytes()); struct.pack_into("<8h", h2, 40, 2, 4, 4, 1, 1, 1, 1, 1)   # 2D
    assert upload(client, pid, name="two_d.nii", content=bytes(h2)).status_code == 422


def test_delete_patient_removes_files(client, tmp_path):
    pid = mk_patient(client, "DEL-1")["id"]
    assert upload(client, pid).status_code == 201
    assert [p for p in (tmp_path / "uploads" / "DEL-1").iterdir()]
    assert client.delete(f"{API}/patients/{pid}").status_code == 204
    assert not (tmp_path / "uploads" / "DEL-1").exists()
    assert client.get(f"{API}/patients/{pid}").status_code == 404


def test_delete_scan_removes_file(client, tmp_path):
    pid = mk_patient(client, "DELSCAN-1")["id"]
    sid = upload(client, pid).json()["id"]
    assert len(list((tmp_path / "uploads" / "DELSCAN-1").iterdir())) == 1
    assert client.delete(f"{API}/patients/{pid}/scans/{sid}").status_code == 204
    assert list((tmp_path / "uploads" / "DELSCAN-1").iterdir()) == []
    assert client.get(f"{API}/patients/{pid}/scans/{sid}").status_code == 404
