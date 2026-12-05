import gzip
import struct

import pytest
from fastapi.testclient import TestClient


def nifti_bytes(shape=(4, 4, 4), spacing=(1.0, 1.0, 1.0), gz=False) -> bytes:
    h = bytearray(352)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, *shape, 1, 1, 1, 1)
    struct.pack_into("<8f", h, 76, 1, *spacing, 0, 0, 0, 0)
    h[344:348] = b"n+1\x00"
    data = bytes(h) + b"\x00" * (shape[0] * shape[1] * shape[2] * 2)
    return gzip.compress(data, mtime=0) if gz else data


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ML_DATA_DIR", str(tmp_path / "ml_data"))
    monkeypatch.setenv("ACTIVE_MODEL", "")
    monkeypatch.setenv("DEMO_STAGE_DELAY_SECONDS", "0")
    from app.core.config import get_settings
    from app.inference.registry import reset_inference_cache
    get_settings.cache_clear()
    reset_inference_cache()
    from app.main import create_app
    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()
