from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import ORMModel, UTCDateTime
from app.schemas.enums import PredictionMode


class PredictionCreate(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    patient_id: int
    scan_ids: list[int] = Field(..., min_length=1, max_length=50)
    mode: PredictionMode = Field(..., description="'demo' = simulated pipeline; 'real' = real pipeline/model")
    horizon_months: int = Field(6, ge=1, le=60)


class PredictionRead(ORMModel):
    id: str
    patient_id: int
    patient_code: str
    mode: str
    is_demo: bool
    status: str
    horizon_months: int
    model_version: Optional[str]
    probability: Optional[float]
    probability_is_synthetic: bool
    risk_category: Optional[str]
    error_code: Optional[str] = None
    error_stage: Optional[str] = None
    created_at: UTCDateTime
    started_at: Optional[UTCDateTime]
    finished_at: Optional[UTCDateTime]


class StageRead(BaseModel):
    key: str
    title: str
    description: str
    status: str
    progress: float
    message: Optional[str]
    started_at: Optional[UTCDateTime]
    finished_at: Optional[UTCDateTime]
    elapsed_seconds: Optional[float]


class PredictionError(BaseModel):
    code: str
    message: str
    stage: Optional[str]


class PredictionStatusRead(BaseModel):
    id: str
    status: str
    mode: str
    is_demo: bool
    current_stage: Optional[str]
    progress_pct: float
    started_at: Optional[UTCDateTime]
    finished_at: Optional[UTCDateTime]
    elapsed_seconds: float
    error: Optional[PredictionError]
    stages: list[StageRead]


class PredictionResultRead(BaseModel):
    id: str
    result: dict[str, Any]
