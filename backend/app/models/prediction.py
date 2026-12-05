from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base
from app.utils.time import utcnow


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    mode: Mapped[str] = mapped_column(String(8))  # demo | real
    status: Mapped[str] = mapped_column(String(16), index=True)
    horizon_months: Mapped[int] = mapped_column(Integer, default=6)
    scan_ids: Mapped[list] = mapped_column(JSON, default=list)
    current_stage: Mapped[Optional[str]] = mapped_column(String(32))
    model_version: Mapped[Optional[str]] = mapped_column(String(64))
    probability: Mapped[Optional[float]] = mapped_column(Float)
    probability_is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    risk_category: Mapped[Optional[str]] = mapped_column(String(32))
    result: Mapped[Optional[dict]] = mapped_column(JSON)
    report_path: Mapped[Optional[str]] = mapped_column(String(500))
    error_code: Mapped[Optional[str]] = mapped_column(String(64))
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    error_stage: Mapped[Optional[str]] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    patient = relationship("Patient", back_populates="predictions")
    stages = relationship("PredictionStage", back_populates="prediction", cascade="all, delete-orphan",
                          order_by="PredictionStage.order")

    @property
    def is_demo(self) -> bool:
        return self.mode == "demo"

    @property
    def patient_code(self) -> str:
        return self.patient.patient_code


class PredictionStage(Base):
    """Per-stage progress, written by the pipeline and read by the polling endpoint."""

    __tablename__ = "prediction_stages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[str] = mapped_column(ForeignKey("predictions.id", ondelete="CASCADE"), index=True)
    key: Mapped[str] = mapped_column(String(32))
    order: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    progress: Mapped[float] = mapped_column(Float, default=0.0)  # 0..1 within the stage
    message: Mapped[Optional[str]] = mapped_column(String(500))
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    prediction = relationship("Prediction", back_populates="stages")
