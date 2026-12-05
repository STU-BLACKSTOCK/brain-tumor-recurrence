from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import Settings, get_db, get_settings
from app.schemas.common import Page
from app.schemas.enums import PredictionMode, PredictionStatus
from app.schemas.prediction import (PredictionCreate, PredictionRead, PredictionResultRead,
                                    PredictionStatusRead)
from app.services import prediction_service, report_service
from app.services.task_queue import enqueue_prediction

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.post("", response_model=PredictionRead, status_code=202)
def submit_prediction(payload: PredictionCreate, background_tasks: BackgroundTasks,
                      db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    """Queue a prediction. Poll GET /predictions/{id}/status for real pipeline progress."""
    pred = prediction_service.create_prediction(db, payload, settings)
    enqueue_prediction(background_tasks, pred.id)
    return pred


@router.get("", response_model=Page[PredictionRead])
def prediction_history(q: Optional[str] = Query(None, description="Search by patient identifier"),
                       patient_id: Optional[int] = None, status: Optional[PredictionStatus] = None,
                       mode: Optional[PredictionMode] = None, skip: int = Query(0, ge=0),
                       limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    items, total = prediction_service.list_predictions(
        db, patient_id, status.value if status else None, mode.value if mode else None, skip, limit, q)
    return Page[PredictionRead](items=items, total=total, skip=skip, limit=limit)


@router.get("/{prediction_id}", response_model=PredictionRead)
def get_prediction(prediction_id: str, db: Session = Depends(get_db)):
    return prediction_service.get_prediction(db, prediction_id)


@router.delete("/{prediction_id}", status_code=204)
def delete_prediction(prediction_id: str, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    prediction_service.delete_prediction(db, prediction_id, settings)


@router.get("/{prediction_id}/status", response_model=PredictionStatusRead)
def prediction_status(prediction_id: str, db: Session = Depends(get_db)):
    return prediction_service.build_status(prediction_service.get_prediction(db, prediction_id))


@router.get("/{prediction_id}/result", response_model=PredictionResultRead)
def prediction_result(prediction_id: str, db: Session = Depends(get_db)):
    p = prediction_service.get_result(db, prediction_id)
    return PredictionResultRead(id=p.id, result=p.result)


@router.get("/{prediction_id}/report")
def prediction_report(prediction_id: str, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    p = prediction_service.get_result(db, prediction_id)
    from pathlib import Path
    path = Path(p.report_path) if p.report_path else None
    if path is None or not path.is_file():
        path = report_service.generate_report(p, settings)
        p.report_path = str(path)
        db.commit()
    return FileResponse(path, media_type="text/html", filename=f"prediction_report_{p.id}.html")


@router.get("/{prediction_id}/artifacts/{artifact_name}")
def prediction_artifact(prediction_id: str, artifact_name: str, db: Session = Depends(get_db),
                        settings: Settings = Depends(get_settings)):
    """Serve a generated explainability or segmentation artifact (e.g. Grad-CAM NIfTI) safely."""
    import re
    from app.core.errors import AppError, NotFoundError

    prediction_service.get_prediction(db, prediction_id)
    if not re.fullmatch(r"[A-Za-z0-9_.\-]{1,128}", artifact_name) or ".." in artifact_name:
        raise AppError("INVALID_ARTIFACT_NAME", "Invalid artifact filename.", 400)
    art_dir = (settings.upload_path / "_work" / prediction_id / "artifacts").resolve()
    target = (art_dir / artifact_name).resolve()
    if target.parent != art_dir or not target.is_file():
        raise NotFoundError("Artifact")
    media = "image/png" if artifact_name.lower().endswith(".png") else "application/octet-stream"
    return FileResponse(target, media_type=media, filename=artifact_name)
