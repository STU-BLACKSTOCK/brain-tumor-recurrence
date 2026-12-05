from enum import Enum


class Modality(str, Enum):
    T1 = "T1"
    T1CE = "T1ce"
    T2 = "T2"
    FLAIR = "FLAIR"
    ADC = "ADC"
    PERFUSION = "PERFUSION"
    OTHER = "OTHER"


class FileFormat(str, Enum):
    NIFTI = "nifti"          # .nii
    NIFTI_GZ = "nifti_gz"    # .nii.gz
    DICOM_ZIP = "dicom_zip"  # .zip containing one DICOM series


class Sex(str, Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"
    UNKNOWN = "unknown"


class MgmtStatus(str, Enum):
    METHYLATED = "methylated"
    UNMETHYLATED = "unmethylated"
    UNKNOWN = "unknown"


class IdhStatus(str, Enum):
    MUTANT = "mutant"
    WILDTYPE = "wildtype"
    UNKNOWN = "unknown"


class ExtentOfResection(str, Enum):
    GROSS_TOTAL = "gross_total"
    SUBTOTAL = "subtotal"
    BIOPSY = "biopsy"
    UNKNOWN = "unknown"


class PredictionMode(str, Enum):
    DEMO = "demo"
    REAL = "real"


class PredictionStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
