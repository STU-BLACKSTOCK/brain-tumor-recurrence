from datetime import date
from typing import Any, Optional

from app.schemas.common import ORMModel, UTCDateTime


class ScanRead(ORMModel):
    id: int
    patient_id: int
    modality: str
    timepoint_label: str
    timepoint_index: int
    acquisition_date: Optional[date]
    file_format: str
    original_filename: Optional[str]
    size_bytes: Optional[int]
    sha256: Optional[str]
    validation_status: str
    validation_message: Optional[str]
    header_info: Optional[dict[str, Any]]
    is_demo: bool
    created_at: UTCDateTime
