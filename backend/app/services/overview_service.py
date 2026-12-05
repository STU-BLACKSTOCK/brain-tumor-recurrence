from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.inference.registry import get_inference_service
from app.models import Patient, Prediction

CANDIDATE_DATASETS = ["UCSD-PTGBM", "CFB-GBM", "RHUH-GBM", "MU-Glioma-Post"]


def build_overview(db: Session, settings: Settings) -> dict:
    by_status = dict(db.execute(select(Prediction.status, func.count()).group_by(Prediction.status)).all())
    real = get_inference_service("real", settings).status()
    manifest = settings.ml_data_path / "processed" / "dataset_manifest.json"
    ready = manifest.is_file()
    return {
        "patients_total": db.scalar(select(func.count(Patient.id))) or 0,
        "patients_demo": db.scalar(select(func.count(Patient.id)).where(Patient.is_demo.is_(True))) or 0,
        "predictions_total": sum(by_status.values()),
        "predictions_by_status": by_status,
        "recent_predictions": [
            {"id": p.id, "patient_code": p.patient_code, "status": p.status, "mode": p.mode,
             "created_at": p.created_at} for p in
            db.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(5))],
        "recent_patients": [
            {"id": p.id, "patient_code": p.patient_code, "is_demo": p.is_demo, "created_at": p.created_at}
            for p in db.scalars(select(Patient).order_by(Patient.created_at.desc(), Patient.id.desc()).limit(5))],
        "model": {"model_loaded": real.model_loaded, "message": real.message, "model_version": real.model_version},
        "dataset": {"status": "ready" if ready else "not_configured",
                    "message": ("Processed dataset manifest found." if ready else
                                "No dataset registered yet. See DATASET_GUIDE.md."),
                    "candidates": CANDIDATE_DATASETS},
        "demo_mode_enabled": settings.demo_mode_enabled,
    }
