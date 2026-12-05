from typing import Any, Optional

from pydantic import BaseModel

from app.schemas.common import UTCDateTime


class RecentPrediction(BaseModel):
    id: str
    patient_code: str
    status: str
    mode: str
    created_at: UTCDateTime


class RecentPatient(BaseModel):
    id: int
    patient_code: str
    is_demo: bool
    created_at: UTCDateTime


class OverviewRead(BaseModel):
    patients_total: int
    patients_demo: int
    predictions_total: int
    predictions_by_status: dict[str, int]
    recent_predictions: list[RecentPrediction]
    recent_patients: list[RecentPatient]
    model: dict[str, Any]
    dataset: dict[str, Any]
    demo_mode_enabled: bool


class ModelStatusRead(BaseModel):
    name: str
    is_mock: bool
    model_loaded: bool
    model_version: Optional[str]
    message: str
    details: dict[str, Any]


class EvaluationRead(BaseModel):
    available: bool
    message: str
    metrics: Optional[dict[str, Any]] = None
    survival: Optional[dict[str, Any]] = None


class AvailableModelRead(BaseModel):
    id: str
    name: str
    version: Optional[str] = None
    architecture: Optional[str] = None
    architecture_type: Optional[str] = None
    requires_imaging: bool = True
    servable: bool = False
    active: bool = False
    has_metrics: bool = False
    trained_on: Optional[str] = None
    summary: dict[str, Optional[float]] = {}


class ModelSelectRequest(BaseModel):
    model_id: str


class ModelsStatusRead(BaseModel):
    real: ModelStatusRead
    demo: Optional[ModelStatusRead]
    note: str
