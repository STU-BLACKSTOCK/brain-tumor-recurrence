import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from ml.feature_extraction.clinical import encode_clinical_record
from ml.feature_extraction.radiomics import extract_multimodal_imaging_features
from ml.preprocessing.volume import preprocess_case
from ml.segmentation.metrics import region_volumes_ml
from ml.training.train_imaging_tabular import train_from_table
from tests.test_api import API, mk_patient


def _nifti_gz_file(path: Path, arr: np.ndarray) -> Path:
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))
    return path


def test_real_imaging_pipeline_end_to_end_with_synthetic_checkpoint(client, tmp_path, monkeypatch):
    # Train a tiny synthetic Model 2 checkpoint purely to verify the end-to-end backend imaging pipeline
    import ml.training.train_imaging_tabular as tit

    splits_src = Path(__file__).resolve().parents[2] / "ml" / "data" / "processed" / "splits.json"
    if not splits_src.is_file():
        return  # skip if processed splits absent

    splits = json.loads(splits_src.read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    vol = np.zeros((20, 20, 20), dtype=np.float32)
    vol[3:17, 3:17, 3:17] = rng.normal(300.0, 20.0, size=(14, 14, 14)).astype(np.float32)
    vol[8:12, 8:12, 8:12] += 200.0
    msk = np.zeros((20, 20, 20), dtype=np.int16)
    msk[8:12, 8:12, 8:12] = 3

    img_path = _nifti_gz_file(tmp_path / "t1ce.nii.gz", vol)
    msk_path = _nifti_gz_file(tmp_path / "tumorMask.nii.gz", msk)
    cfg = Path(__file__).resolve().parents[2] / "ml" / "configs" / "preprocess.yaml"
    prep = preprocess_case([("T1ce", 0, img_path)], cfg_path=cfg, out_dir=tmp_path / "prep")
    out_img = prep["volumes"][0]["output_path"]
    base_rad = extract_multimodal_imaging_features({"T1ce": out_img}, msk_path, labels={"ET": 3})
    base_vols = {"vol_ET_ml": region_volumes_ml(msk, (1.0, 1.0, 1.0), {"ET": 3})["ET"]}

    rows = []
    for i, pid in enumerate(splits["dev_patients"] + splits["test_patients"]):
        r = encode_clinical_record({"age": 50 + (i % 20), "sex": "male", "idh_status": "wildtype"})
        r.update(base_vols)
        r.update(base_rad)
        r["sample_id"] = f"{pid}_T0"
        r["patient_id"] = pid
        r["y_6m"] = i % 2
        rows.append(r)

    monkeypatch.setattr(tit, "PROJECT_ROOT", tmp_path)
    (tmp_path / "ml" / "data" / "processed").mkdir(parents=True)
    (tmp_path / "ml" / "data" / "processed" / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    tit.train_from_table(pd.DataFrame(rows), ckpt_name="syn_img", version="syn-img-0.1")

    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "ml" / "checkpoints"))
    monkeypatch.setenv("ACTIVE_MODEL", "syn_img")
    from app.core.config import get_settings
    from app.inference.registry import reset_inference_cache

    get_settings.cache_clear()
    reset_inference_cache()

    pid = mk_patient(client, code="IMG-SYN-1", age=55, sex="male", idh_status="wildtype")["id"]
    s1 = client.post(
        f"{API}/patients/{pid}/scans",
        data={"modality": "T1ce", "timepoint_label": "T0", "timepoint_index": 0},
        files={"file": ("t1ce.nii.gz", img_path.read_bytes())},
    ).json()["id"]
    s2 = client.post(
        f"{API}/patients/{pid}/scans",
        data={"modality": "OTHER", "timepoint_label": "T0", "timepoint_index": 0},
        files={"file": ("tumorMask.nii.gz", msk_path.read_bytes())},
    ).json()["id"]

    # Without mask -> automated Stage 3 heuristic segmentation allows pipeline completion with warning
    r_nomask = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [s1], "mode": "real"})
    st_nm = client.get(f"{API}/predictions/{r_nomask.json()['id']}/status").json()
    assert st_nm["status"] == "completed"
    res_nm = client.get(f"{API}/predictions/{r_nomask.json()['id']}/result").json()["result"]
    assert any("Automated heuristic tumor mask" in w for w in res_nm["input_summary"].get("warnings", []))

    # With T1ce + mask -> completes full 8-stage pipeline
    r_ok = client.post(f"{API}/predictions", json={"patient_id": pid, "scan_ids": [s1, s2], "mode": "real"})
    assert r_ok.status_code == 202
    pred_id = r_ok.json()["id"]
    st = client.get(f"{API}/predictions/{pred_id}/status").json()
    assert st["status"] == "completed" and [s["status"] for s in st["stages"]] == ["completed"] * 8
    res = client.get(f"{API}/predictions/{pred_id}/result").json()["result"]
    assert res["model_version"] == "syn-img-0.1" and res["probability_is_synthetic"] is False
