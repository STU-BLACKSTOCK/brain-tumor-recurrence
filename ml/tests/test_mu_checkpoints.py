import hashlib
import json
from pathlib import Path

CKPT_ROOT = Path(__file__).resolve().parents[2] / "ml" / "checkpoints"


def test_mu_trained_checkpoints_contracts():
    expected = [
        ("clinical_mu-0.1.0", "model.joblib", False),
        ("radiomics_mu-0.2.0", "model.joblib", True),
        ("resnet3d_mu-0.3.0", "model.pt", True),
        ("siamese3d_mu-0.4.0", "model.pt", True),
        ("fusion_mu-0.5.0", "model.joblib", True),
    ]
    for name, weights_name, req_img in expected:
        d = CKPT_ROOT / name
        assert d.is_dir(), f"Missing checkpoint dir {name}"
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        assert manifest["weights"] == weights_name
        assert bool(manifest["requires_imaging"]) is req_img
        sha = hashlib.sha256((d / weights_name).read_bytes()).hexdigest()
        assert sha == manifest["weights_sha256"]
        for k in ("scalars", "roc", "pr", "calibration", "confusion_matrix"):
            assert k in metrics, f"Missing {k} in {name}/metrics.json"
