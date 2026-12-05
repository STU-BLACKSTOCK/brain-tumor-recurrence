from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import Settings, get_db, get_settings
from app.schemas.common import Page
from app.schemas.enums import IdhStatus, MgmtStatus, Modality
from app.schemas.patient import PatientCreate, PatientRead, PatientUpdate
from app.schemas.prediction import PredictionRead
from app.schemas.scan import ScanRead
from app.services import patient_service, prediction_service, upload_service

router = APIRouter(prefix="/patients", tags=["patients"])


@router.post("", response_model=PatientRead, status_code=201)
def create_patient(payload: PatientCreate, db: Session = Depends(get_db)):
    return patient_service.create_patient(db, payload)


@router.get("", response_model=Page[PatientRead])
def list_patients(q: Optional[str] = Query(None, description="Search by patient identifier"),
                  mgmt_status: Optional[MgmtStatus] = None, idh_status: Optional[IdhStatus] = None,
                  is_demo: Optional[bool] = None, has_predictions: Optional[bool] = None,
                  skip: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    items, total = patient_service.list_patients(
        db, q, mgmt_status.value if mgmt_status else None, idh_status.value if idh_status else None,
        is_demo, has_predictions, skip, limit)
    return Page[PatientRead](items=items, total=total, skip=skip, limit=limit)


@router.get("/{patient_id}", response_model=PatientRead)
def get_patient(patient_id: int, db: Session = Depends(get_db)):
    return patient_service.get_patient(db, patient_id)


@router.patch("/{patient_id}", response_model=PatientRead)
def update_patient(patient_id: int, payload: PatientUpdate, db: Session = Depends(get_db)):
    return patient_service.update_patient(db, patient_id, payload)


@router.get("/{patient_id}/survival")
def patient_survival(patient_id: int, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    """Per-patient progression-free survival estimate and curve using Model 6 (Cox PH)."""
    from app.services.pipeline.base import clinical_dict
    from ml.training.train_survival import predict_patient_survival

    p = patient_service.get_patient(db, patient_id)
    surv_dir = settings.model_path / "survival_mu-0.1.0"
    res = predict_patient_survival(clinical_dict(p), surv_dir)
    if res is None:
        return {"available": False, "message": "Model 6 survival checkpoint (survival_mu-0.1.0/model.joblib) not found."}
    return {"available": True, **res}


@router.delete("/{patient_id}", status_code=204)
def delete_patient(patient_id: int, db: Session = Depends(get_db)):
    patient_service.delete_patient(db, patient_id)
    return Response(status_code=204)


@router.get("/{patient_id}/predictions", response_model=Page[PredictionRead])
def patient_predictions(patient_id: int, skip: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200),
                        db: Session = Depends(get_db)):
    patient_service.get_patient(db, patient_id)
    items, total = prediction_service.list_predictions(db, patient_id, None, None, skip, limit)
    return Page[PredictionRead](items=items, total=total, skip=skip, limit=limit)


# ---- scans ----
@router.post("/{patient_id}/scans", response_model=ScanRead, status_code=201)
async def upload_scan(patient_id: int, file: UploadFile = File(...), modality: Modality = Form(...),
                      timepoint_label: str = Form(..., min_length=1, max_length=64),
                      timepoint_index: int = Form(0, ge=0, le=100),
                      acquisition_date: Optional[date] = Form(None),
                      db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    """Multipart upload of one volume: .nii, .nii.gz, or a .zip containing one DICOM series."""
    patient = patient_service.get_patient(db, patient_id)
    return await upload_service.save_scan(db, patient, file, modality.value, timepoint_label.strip(),
                                          timepoint_index, acquisition_date, settings)


@router.get("/{patient_id}/scans", response_model=list[ScanRead])
def list_scans(patient_id: int, db: Session = Depends(get_db)):
    return patient_service.get_patient(db, patient_id).scans


@router.get("/{patient_id}/scans/{scan_id}", response_model=ScanRead)
def get_scan(patient_id: int, scan_id: int, db: Session = Depends(get_db)):
    return upload_service.get_scan(db, patient_id, scan_id)


@router.get("/{patient_id}/scans/{scan_id}/file")
def scan_file(patient_id: int, scan_id: int, db: Session = Depends(get_db)):
    """Raw volume for the browser MRI viewer (NIfTI only). Served under a neutral filename."""
    from pathlib import Path

    from fastapi.responses import FileResponse

    from app.core.errors import AppError
    s = upload_service.get_scan(db, patient_id, scan_id)
    if s.file_format == "dicom_zip":
        raise AppError("VIEWER_UNSUPPORTED_FORMAT",
                       "DICOM archives cannot be shown in the viewer yet. Convert the series to NIfTI first.", 415)
    path = Path(s.stored_path) if s.stored_path else None
    if path is None or not path.is_file():
        raise AppError("NO_FILE", "No image file is stored for this scan (e.g. synthetic demo scan).", 404)
    ext = ".nii.gz" if s.file_format == "nifti_gz" else ".nii"
    return FileResponse(path, media_type="application/octet-stream", filename=f"scan_{s.id}{ext}")


@router.delete("/{patient_id}/scans/{scan_id}", status_code=204)
def delete_scan(patient_id: int, scan_id: int, db: Session = Depends(get_db)):
    upload_service.delete_scan(db, patient_id, scan_id)
    return Response(status_code=204)
