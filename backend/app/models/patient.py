from datetime import date, datetime
from typing import Optional

from sqlalchemy import Boolean, Date, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base
from app.utils.time import utcnow


class Patient(Base):
    """Pseudonymised research record. Never store names or direct identifiers."""

    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    age: Mapped[Optional[int]] = mapped_column(Integer)
    sex: Mapped[Optional[str]] = mapped_column(String(16))
    diagnosis: Mapped[Optional[str]] = mapped_column(String(200))
    mgmt_status: Mapped[Optional[str]] = mapped_column(String(16))
    idh_status: Mapped[Optional[str]] = mapped_column(String(16))
    surgery_type: Mapped[Optional[str]] = mapped_column(String(100))
    extent_of_resection: Mapped[Optional[str]] = mapped_column(String(16))
    surgery_date: Mapped[Optional[date]] = mapped_column(Date)
    radiotherapy: Mapped[Optional[bool]] = mapped_column(Boolean)
    radiotherapy_dose_gy: Mapped[Optional[float]] = mapped_column(Float)
    chemotherapy: Mapped[Optional[bool]] = mapped_column(Boolean)
    chemotherapy_regimen: Mapped[Optional[str]] = mapped_column(String(200))
    kps: Mapped[Optional[int]] = mapped_column(Integer)
    notes: Mapped[Optional[str]] = mapped_column(Text)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    scans = relationship("Scan", back_populates="patient", cascade="all, delete-orphan",
                         order_by="(Scan.timepoint_index, Scan.id)")
    predictions = relationship("Prediction", back_populates="patient", cascade="all, delete-orphan",
                               order_by="Prediction.created_at.desc()")

    @property
    def scan_count(self) -> int:
        return len(self.scans)

    @property
    def prediction_count(self) -> int:
        return len(self.predictions)
