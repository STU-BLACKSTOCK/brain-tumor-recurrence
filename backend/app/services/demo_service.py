"""Synthetic demo data. Every record is flagged is_demo=True and uses DEMO- identifiers."""
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Patient, Scan

DEMO_PATIENTS = [
    dict(patient_code="DEMO-001", age=58, sex="male", mgmt_status="methylated", idh_status="wildtype",
         extent_of_resection="gross_total", radiotherapy=True, radiotherapy_dose_gy=60.0, chemotherapy=True,
         chemotherapy_regimen="Temozolomide", kps=90, diagnosis="Glioblastoma (synthetic)"),
    dict(patient_code="DEMO-002", age=47, sex="female", mgmt_status="unmethylated", idh_status="wildtype",
         extent_of_resection="subtotal", radiotherapy=True, radiotherapy_dose_gy=60.0, chemotherapy=True,
         chemotherapy_regimen="Temozolomide", kps=80, diagnosis="Glioblastoma (synthetic)"),
    dict(patient_code="DEMO-003", age=63, sex="male", mgmt_status="unknown", idh_status="unknown",
         extent_of_resection="biopsy", radiotherapy=True, kps=70, diagnosis="Glioblastoma (synthetic)"),
    dict(patient_code="DEMO-004", age=39, sex="female", mgmt_status="methylated", idh_status="mutant",
         extent_of_resection="gross_total", radiotherapy=False, chemotherapy=False, diagnosis="Glioma (synthetic)"),
    dict(patient_code="DEMO-005", age=71, sex="other", mgmt_status="unmethylated", idh_status="wildtype",
         extent_of_resection="unknown", kps=60, diagnosis="Glioblastoma (synthetic)"),
]
MODS = ["T1", "T1ce", "T2", "FLAIR"]


def seed_demo(db: Session) -> int:
    created = 0
    for d in DEMO_PATIENTS:
        if db.scalar(select(Patient).where(Patient.patient_code == d["patient_code"])):
            continue
        p = Patient(is_demo=True, **d)
        for tp, label in enumerate(["Post-op baseline", "Follow-up 1"]):
            for m in MODS:
                p.scans.append(Scan(modality=m, timepoint_label=label, timepoint_index=tp, file_format="nifti_gz",
                                    original_filename=None, stored_path=None, validation_status="valid",
                                    validation_message="Synthetic demo scan record (no image file).",
                                    header_info={"shape": [240, 240, 155], "voxel_spacing_mm": [1.0, 1.0, 1.0],
                                                 "warnings": []}, is_demo=True))
        db.add(p)
        created += 1
    db.commit()
    return created


def clear_demo(db: Session) -> int:
    rows = db.scalars(select(Patient).where(Patient.is_demo.is_(True))).all()
    for p in rows:
        db.delete(p)
    db.commit()
    return len(rows)
