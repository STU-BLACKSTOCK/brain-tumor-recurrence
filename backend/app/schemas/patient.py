from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import ORMModel, UTCDateTime
from app.schemas.enums import ExtentOfResection, IdhStatus, MgmtStatus, Sex


class PatientBase(BaseModel):
    model_config = ConfigDict(use_enum_values=True, from_attributes=True)

    age: Optional[int] = Field(None, ge=0, le=120)
    sex: Optional[Sex] = None
    diagnosis: Optional[str] = Field(None, max_length=200)
    mgmt_status: Optional[MgmtStatus] = None
    idh_status: Optional[IdhStatus] = None
    surgery_type: Optional[str] = Field(None, max_length=100)
    extent_of_resection: Optional[ExtentOfResection] = None
    surgery_date: Optional[date] = None
    radiotherapy: Optional[bool] = None
    radiotherapy_dose_gy: Optional[float] = Field(None, ge=0, le=100)
    chemotherapy: Optional[bool] = None
    chemotherapy_regimen: Optional[str] = Field(None, max_length=200)
    kps: Optional[int] = Field(None, ge=0, le=100, description="Karnofsky performance status")
    notes: Optional[str] = Field(None, max_length=2000, description="Do not enter names or direct identifiers")


class PatientCreate(PatientBase):
    patient_code: str = Field(..., pattern=r"^[A-Za-z0-9_\-]{2,64}$",
                              description="Pseudonymised identifier (letters, digits, - and _)")
    is_demo: bool = False


class PatientUpdate(PatientBase):
    pass


class PatientRead(PatientBase):
    id: int
    patient_code: str
    is_demo: bool
    created_at: UTCDateTime
    scan_count: int
    prediction_count: int
