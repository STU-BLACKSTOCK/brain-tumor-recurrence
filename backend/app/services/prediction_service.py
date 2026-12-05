import shutil
import uuid
from pathlib import Path
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError, ConflictError, NotFoundError
from app.models import Patient, Prediction, PredictionStage, Scan
from app.schemas.enums import PredictionMode, PredictionStatus, StageStatus
from app.schemas.prediction import PredictionCreate, PredictionError, PredictionStatusRead, StageRead
from app.services.pipeline.stages import STAGE_BY_KEY, STAGE_DEFS
from app.utils.time import utcnow


def create_prediction(db: Session, payload: PredictionCreate, settings: Settings) -> Prediction:
    if payload.mode == PredictionMode.DEMO.value and not settings.demo_mode_enabled:
        raise AppError("DEMO_DISABLED", "Demo mode is disabled on this server.", 403)
    patient = db.get(Patient, payload.patient_id)
    if patient is None:
        raise NotFoundError("Patient")
    ids = list(dict.fromkeys(payload.scan_ids))
    found = {s.id for s in db.scalars(select(Scan).where(Scan.id.in_(ids), Scan.patient_id == patient.id))}
    if found != set(ids):
        raise AppError("INVALID_SCANS", "One or more scans do not exist or do not belong to this patient.", 422)
    pred = Prediction(id=uuid.uuid4().hex, patient_id=patient.id, mode=payload.mode,
                      status=PredictionStatus.QUEUED.value, horizon_months=payload.horizon_months, scan_ids=ids)
    pred.stages = [PredictionStage(key=s.key, order=i, status=StageStatus.PENDING.value)
                   for i, s in enumerate(STAGE_DEFS)]
    db.add(pred)
    db.commit()
    return pred


def get_prediction(db: Session, prediction_id: str) -> Prediction:
    p = db.get(Prediction, prediction_id)
    if p is None:
        raise NotFoundError("Prediction")
    return p


def list_predictions(db: Session, patient_id: Optional[int], status: Optional[str], mode: Optional[str],
                     skip: int, limit: int, q: Optional[str] = None):
    stmt = select(Prediction)
    if q:
        stmt = stmt.join(Patient, Patient.id == Prediction.patient_id).where(
            Patient.patient_code.ilike(f"%{q.strip()}%"))
    if patient_id is not None:
        stmt = stmt.where(Prediction.patient_id == patient_id)
    if status:
        stmt = stmt.where(Prediction.status == status)
    if mode:
        stmt = stmt.where(Prediction.mode == mode)
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    items = db.scalars(stmt.order_by(Prediction.created_at.desc()).offset(skip).limit(limit)).all()
    return items, total


def get_result(db: Session, prediction_id: str) -> Prediction:
    p = get_prediction(db, prediction_id)
    if p.status != PredictionStatus.COMPLETED.value or not p.result:
        raise ConflictError(f"Result not available (status: {p.status}).", "RESULT_NOT_READY")
    return p


def _elapsed(start, end) -> Optional[float]:
    if start is None:
        return None
    return round(((end or utcnow()) - start).total_seconds(), 1)


def build_status(p: Prediction) -> PredictionStatusRead:
    stages = []
    done = 0.0
    for st in p.stages:
        d = STAGE_BY_KEY[st.key]
        done += 1.0 if st.status == StageStatus.COMPLETED.value else (
            st.progress if st.status == StageStatus.RUNNING.value else 0.0)
        stages.append(StageRead(key=st.key, title=d.title, description=d.description, status=st.status,
                                progress=st.progress, message=st.message, started_at=st.started_at,
                                finished_at=st.finished_at, elapsed_seconds=_elapsed(st.started_at, st.finished_at)))
    pct = 100.0 if p.status == PredictionStatus.COMPLETED.value else round(done / len(p.stages) * 100, 1)
    err = (PredictionError(code=p.error_code, message=p.error_message or "", stage=p.error_stage)
           if p.status == PredictionStatus.FAILED.value and p.error_code else None)
    return PredictionStatusRead(id=p.id, status=p.status, mode=p.mode, is_demo=p.is_demo,
                                current_stage=p.current_stage, progress_pct=pct, started_at=p.started_at,
                                finished_at=p.finished_at, elapsed_seconds=_elapsed(p.started_at, p.finished_at) or 0.0,
                                error=err, stages=stages)


def delete_prediction(db: Session, prediction_id: str, settings: Settings) -> None:
    p = get_prediction(db, prediction_id)
    if p.status in (PredictionStatus.QUEUED.value, PredictionStatus.RUNNING.value):
        raise ConflictError("Cannot delete a queued or running prediction.", "PREDICTION_ACTIVE")
    report_file = Path(p.report_path) if p.report_path else None
    work_dir = settings.upload_path / "_work" / p.id
    db.delete(p)
    db.commit()
    if report_file and report_file.is_file():
        report_file.unlink(missing_ok=True)
    if work_dir.is_dir():
        shutil.rmtree(work_dir, ignore_errors=True)


def mark_interrupted(db: Session) -> int:
    """On startup, predictions left queued/running by a previous process can never finish."""
    rows = db.scalars(select(Prediction).where(
        Prediction.status.in_([PredictionStatus.QUEUED.value, PredictionStatus.RUNNING.value]))).all()
    for p in rows:
        p.status, p.finished_at = PredictionStatus.FAILED.value, utcnow()
        p.error_code, p.error_message = "INTERRUPTED", "The server restarted before this prediction finished."
        p.error_stage = p.current_stage
        for st in p.stages:
            if st.status == StageStatus.RUNNING.value:
                st.status, st.finished_at = StageStatus.FAILED.value, utcnow()
            elif st.status == StageStatus.PENDING.value:
                st.status = StageStatus.SKIPPED.value
    db.commit()
    return len(rows)
