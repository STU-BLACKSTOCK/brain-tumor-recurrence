"""MRI upload handling: stream to disk (never load whole files in memory), enforce size limit,
hash, validate, and record metadata. Files are stored under uploads/<patient_code>/<uuid><ext>."""
import hashlib
import logging
import uuid
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError, NotFoundError, UnprocessableError
from app.models import Patient, Scan
from app.preprocessing.validation import convert_dicom_zip_to_nifti, detect_format, validate_dicom_zip, validate_nifti
from app.schemas.enums import FileFormat

log = logging.getLogger(__name__)
CHUNK = 1024 * 1024
EXT = {FileFormat.NIFTI: ".nii", FileFormat.NIFTI_GZ: ".nii.gz", FileFormat.DICOM_ZIP: ".zip"}


async def save_scan(db: Session, patient: Patient, file: UploadFile, modality: str, timepoint_label: str,
                    timepoint_index: int, acquisition_date: Optional[date], settings: Settings) -> Scan:
    fmt = detect_format(file.filename or "")
    if fmt is None:
        raise UnprocessableError("UNSUPPORTED_FILE_TYPE",
                                 "Unsupported file type. Use .nii, .nii.gz, or a .zip containing a DICOM series.")
    folder = settings.upload_path / patient.patient_code
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{uuid.uuid4().hex}{EXT[fmt]}"

    sha, size = hashlib.sha256(), 0
    try:
        with open(dest, "wb") as out:
            while chunk := await file.read(CHUNK):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise AppError("FILE_TOO_LARGE", f"File exceeds the {settings.max_upload_mb} MB limit.", 413)
                sha.update(chunk)
                out.write(chunk)
        if size == 0:
            raise UnprocessableError("EMPTY_FILE", "The uploaded file is empty.")

        result = (validate_dicom_zip(dest) if fmt == FileFormat.DICOM_ZIP
                  else validate_nifti(dest, gz=fmt == FileFormat.NIFTI_GZ))
        if not result.ok:
            raise UnprocessableError("INVALID_MRI_FILE", result.message)
        if fmt == FileFormat.DICOM_ZIP:
            nii_dest = folder / f"{uuid.uuid4().hex}.nii.gz"
            conv = convert_dicom_zip_to_nifti(dest, nii_dest)
            if conv is not None and conv.ok:
                dest.unlink(missing_ok=True)
                dest = nii_dest
                fmt = FileFormat.NIFTI_GZ
                result = conv
                size = dest.stat().st_size
                h = hashlib.sha256()
                with open(dest, "rb") as f_nii:
                    while c := f_nii.read(CHUNK):
                        h.update(c)
                sha = h
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    scan = Scan(patient_id=patient.id, modality=modality, timepoint_label=timepoint_label,
                timepoint_index=timepoint_index, acquisition_date=acquisition_date, file_format=fmt.value,
                original_filename=(file.filename or "")[:255], stored_path=str(dest), size_bytes=size,
                sha256=sha.hexdigest(), validation_status="valid", validation_message=result.message,
                header_info=result.info, is_demo=False)
    db.add(scan)
    db.commit()
    log.info("scan %s stored for patient %s (%s, %d bytes)", scan.id, patient.id, fmt.value, size)
    return scan


def get_scan(db: Session, patient_id: int, scan_id: int) -> Scan:
    s = db.get(Scan, scan_id)
    if s is None or s.patient_id != patient_id:
        raise NotFoundError("Scan")
    return s


def delete_scan(db: Session, patient_id: int, scan_id: int) -> None:
    s = get_scan(db, patient_id, scan_id)
    if s.stored_path:
        Path(s.stored_path).unlink(missing_ok=True)
    db.delete(s)
    db.commit()
