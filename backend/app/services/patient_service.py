from typing import Optional

from sqlalchemy import or_, select, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.errors import ConflictError, NotFoundError
from app.models import Patient
from app.schemas.patient import PatientCreate, PatientUpdate


def create_patient(db: Session, payload: PatientCreate) -> Patient:
    patient = Patient(**payload.model_dump())
    db.add(patient)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ConflictError("A patient with this identifier already exists.", "PATIENT_EXISTS")
    return patient


def get_patient(db: Session, patient_id: int) -> Patient:
    p = db.get(Patient, patient_id)
    if p is None:
        raise NotFoundError("Patient")
    return p


def list_patients(db: Session, q: Optional[str], mgmt_status: Optional[str], idh_status: Optional[str],
                  is_demo: Optional[bool], has_predictions: Optional[bool], skip: int, limit: int):
    stmt = select(Patient)
    if q:
        stmt = stmt.where(Patient.patient_code.ilike(f"%{q.strip()}%"))
    if mgmt_status:
        stmt = stmt.where(Patient.mgmt_status == mgmt_status)
    if idh_status:
        stmt = stmt.where(Patient.idh_status == idh_status)
    if is_demo is not None:
        stmt = stmt.where(Patient.is_demo == is_demo)
    if has_predictions is not None:
        from app.models import Prediction
        sub = select(Prediction.patient_id).distinct()
        stmt = stmt.where(Patient.id.in_(sub) if has_predictions else Patient.id.not_in(sub))
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    items = db.scalars(stmt.order_by(Patient.created_at.desc(), Patient.id.desc()).offset(skip).limit(limit)).all()
    return items, total


def update_patient(db: Session, patient_id: int, payload: PatientUpdate) -> Patient:
    p = get_patient(db, patient_id)
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(p, k, v)
    db.commit()
    db.refresh(p)
    return p


def delete_patient(db: Session, patient_id: int) -> None:
    import shutil
    p = get_patient(db, patient_id)
    folder = None
    for s in p.scans:
        if s.stored_path:
            from pathlib import Path
            folder = Path(s.stored_path).parent
    db.delete(p)
    db.commit()
    if folder and folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)
