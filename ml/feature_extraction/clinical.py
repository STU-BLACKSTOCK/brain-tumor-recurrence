"""Shared clinical feature encoder used identically in offline training and online serving."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

CLINICAL_FEATURE_NAMES: list[str] = [
    "clin_age",
    "clin_age_missing",
    "clin_sex_male",
    "clin_is_gbm",
    "clin_idh_mutant",
    "clin_idh_unknown",
    "clin_mgmt_methylated",
    "clin_mgmt_unknown",
    "clin_eor_gross_total",
    "clin_eor_subtotal",
    "clin_eor_biopsy",
    "clin_kps",
    "clin_kps_missing",
    "clin_radiotherapy",
    "clin_radiotherapy_dose_gy",
    "clin_chemotherapy",
]


def _to_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _to_bool_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return 1.0
    if s in ("false", "0", "no"):
        return 0.0
    return float("nan")


def encode_clinical_record(record: Mapping[str, Any]) -> dict[str, float]:
    """Encode a single clinical dictionary (app Patient or curated CSV row) into numeric features."""
    age = _to_float(record.get("age"))
    kps = _to_float(record.get("kps"))
    rt = _to_bool_float(record.get("radiotherapy"))
    rt_dose = _to_float(record.get("radiotherapy_dose_gy"))
    if rt == 0.0 and np.isnan(rt_dose):
        rt_dose = 0.0
    chemo = _to_bool_float(record.get("chemotherapy"))

    sex = str(record.get("sex") or "unknown").strip().lower()
    if sex == "male":
        sex_male = 1.0
    elif sex in ("female", "other"):
        sex_male = 0.0
    else:
        sex_male = float("nan")

    diag = str(record.get("diagnosis") or "").strip().lower()
    if "gbm" in diag or "glioblastoma" in diag or "grade 4" in diag:
        is_gbm = 1.0
    elif any(k in diag for k in ("astrocytoma", "oligodendro", "pilocytic", "diffuse glioma", "grade 1", "grade 2", "grade 3")):
        is_gbm = 0.0
    else:
        is_gbm = float("nan")

    idh = str(record.get("idh_status") or "unknown").strip().lower()
    if idh == "mutant":
        idh_mut, idh_unk = 1.0, 0.0
    elif idh == "wildtype":
        idh_mut, idh_unk = 0.0, 0.0
    else:
        idh_mut, idh_unk = float("nan"), 1.0

    mgmt = str(record.get("mgmt_status") or "unknown").strip().lower()
    if mgmt == "methylated":
        mgmt_meth, mgmt_unk = 1.0, 0.0
    elif mgmt == "unmethylated":
        mgmt_meth, mgmt_unk = 0.0, 0.0
    else:
        mgmt_meth, mgmt_unk = float("nan"), 1.0

    eor = str(record.get("extent_of_resection") or "unknown").strip().lower()
    if eor == "gross_total":
        eor_gtr, eor_sub, eor_bx = 1.0, 0.0, 0.0
    elif eor == "subtotal":
        eor_gtr, eor_sub, eor_bx = 0.0, 1.0, 0.0
    elif eor == "biopsy":
        eor_gtr, eor_sub, eor_bx = 0.0, 0.0, 1.0
    else:
        eor_gtr, eor_sub, eor_bx = float("nan"), float("nan"), float("nan")

    return {
        "clin_age": age,
        "clin_age_missing": 1.0 if np.isnan(age) else 0.0,
        "clin_sex_male": sex_male,
        "clin_is_gbm": is_gbm,
        "clin_idh_mutant": idh_mut,
        "clin_idh_unknown": idh_unk,
        "clin_mgmt_methylated": mgmt_meth,
        "clin_mgmt_unknown": mgmt_unk,
        "clin_eor_gross_total": eor_gtr,
        "clin_eor_subtotal": eor_sub,
        "clin_eor_biopsy": eor_bx,
        "clin_kps": kps,
        "clin_kps_missing": 1.0 if np.isnan(kps) else 0.0,
        "clin_radiotherapy": rt,
        "clin_radiotherapy_dose_gy": rt_dose,
        "clin_chemotherapy": chemo,
    }


def encode_clinical_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply `encode_clinical_record` uniformly across a DataFrame."""
    rows = [encode_clinical_record(row) for row in df.to_dict(orient="records")]
    return pd.DataFrame(rows, columns=CLINICAL_FEATURE_NAMES, index=df.index)
