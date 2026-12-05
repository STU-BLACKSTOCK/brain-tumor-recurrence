from datetime import date, datetime
from typing import Optional

from sqlalchemy import JSON, BigInteger, Boolean, Date, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base
from app.utils.time import utcnow


class Scan(Base):
    """One uploaded MRI volume (or zipped DICOM series) for a patient/timepoint/modality."""

    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    modality: Mapped[str] = mapped_column(String(16))
    timepoint_label: Mapped[str] = mapped_column(String(64))
    timepoint_index: Mapped[int] = mapped_column(Integer, default=0)
    acquisition_date: Mapped[Optional[date]] = mapped_column(Date)
    file_format: Mapped[str] = mapped_column(String(16))
    original_filename: Mapped[Optional[str]] = mapped_column(String(255))
    stored_path: Mapped[Optional[str]] = mapped_column(String(500))  # None for synthetic demo scans
    size_bytes: Mapped[Optional[int]] = mapped_column(BigInteger)
    sha256: Mapped[Optional[str]] = mapped_column(String(64))
    validation_status: Mapped[str] = mapped_column(String(16), default="valid")
    validation_message: Mapped[Optional[str]] = mapped_column(String(500))
    header_info: Mapped[Optional[dict]] = mapped_column(JSON)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    patient = relationship("Patient", back_populates="scans")
