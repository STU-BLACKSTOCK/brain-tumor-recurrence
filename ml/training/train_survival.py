"""Train Model 6 (Optional): Survival analysis on all T0 progression-free MU-Glioma-Post patients (including <183d censored)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ml.feature_extraction.clinical import CLINICAL_FEATURE_NAMES, encode_clinical_dataframe, encode_clinical_record
from ml.models.survival import CoxPHSurvival, concordance_index
from ml.training.cv import HORIZON_DAYS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_XLSX = PROJECT_ROOT / "ml" / "data" / "raw" / "mu_glioma_post" / "MU-Glioma-Post_ClinicalData-July2025.xlsx"
OUT_JSON = PROJECT_ROOT / "ml" / "checkpoints" / "survival_mu-0.1.0" / "survival_metrics.json"


def run_survival() -> dict:
    df = pd.read_excel(RAW_XLSX, sheet_name="MU Glioma Post")
    df.columns = [c.strip() for c in df.columns]
    t_cols = [
        f"Number of Days from Diagnosis to {i}{suf} MRI (Timepoint_{i})"
        for i, suf in [(1, "st"), (2, "nd"), (3, "rd"), (4, "th"), (5, "th"), (6, "th")]
    ]
    t1 = pd.to_numeric(df[t_cols[0]], errors="coerce")
    prog_d = pd.to_numeric(df["Number of days from Diagnosis to date of First Progression"], errors="coerce")
    last_any = df[t_cols + ["Number of days from Diagnosis to death (Days)"]].apply(pd.to_numeric, errors="coerce").max(axis=1)
    rt_start = pd.to_numeric(df["Number of days from Diagnosis to Radiation Therapy Start date"], errors="coerce")
    ch_start = pd.to_numeric(df["Number of days from Diagnosis to Initial Chemo Therapy Start date"], errors="coerce")

    rows, events, times = [], [], []
    for idx, row in df.iterrows():
        t0 = t1.iloc[idx]
        if pd.isna(t0):
            continue
        prog_flag = row["Progression"] == 1
        pd_day = prog_d.iloc[idx]
        if prog_flag and (pd.isna(pd_day) or pd_day <= t0):
            continue
        if prog_flag:
            dt = float(pd_day - t0)
            ev = 1
        else:
            fu = last_any.iloc[idx]
            if pd.isna(fu) or fu <= t0:
                continue
            dt = float(fu - t0)
            ev = 0

        rt_ok = bool(pd.notna(rt_start.iloc[idx]) and rt_start.iloc[idx] <= t0)
        ch_ok = bool(pd.notna(ch_start.iloc[idx]) and ch_start.iloc[idx] <= t0)
        diag = f"{row.get('Primary Diagnosis') or ''} (Grade {row.get('Grade of Primary Brain Tumor') or ''})"
        rows.append({
            "age": float(row["Age at diagnosis"]),
            "sex": str(row["Sex at Birth"]).strip().lower(),
            "diagnosis": diag,
            "idh_status": "mutant" if (row["IDH1 mutation"] == 1 or row["IDH2 mutation"] == 1) else ("wildtype" if row["IDH1 mutation"] == 0 else "unknown"),
            "mgmt_status": "methylated" if row["MGMT methylation"] == 1 else ("unmethylated" if row["MGMT methylation"] == 0 else "unknown"),
            "radiotherapy": rt_ok,
            "chemotherapy": ch_ok,
        })
        events.append(ev)
        times.append(dt)

    X = encode_clinical_dataframe(pd.DataFrame(rows)).to_numpy()
    e_arr = np.array(events, dtype=int)
    t_arr = np.array(times, dtype=float)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_risk = np.full(len(e_arr), np.nan)
    oof_p6m = np.full(len(e_arr), np.nan)
    for tr, te in cv.split(X, e_arr):
        m = CoxPHSurvival(l2=2.0).fit(X[tr], e_arr[tr], t_arr[tr])
        oof_risk[te] = m.predict_risk(X[te])
        oof_p6m[te] = m.predict_event_prob_at(X[te], horizon_days=HORIZON_DAYS)

    c_idx = concordance_index(e_arr, t_arr, oof_risk)
    full_cox = CoxPHSurvival(l2=2.0).fit(X, e_arr, t_arr)
    horizons = [30, 60, 90, 120, 183, 270, 365, 548, 730]

    ckpt_dir = OUT_JSON.parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": full_cox, "features": list(CLINICAL_FEATURE_NAMES), "horizons": horizons},
        ckpt_dir / "model.joblib",
    )

    out = {
        "n_patients": int(len(e_arr)),
        "n_events": int(e_arr.sum()),
        "n_censored": int((1 - e_arr).sum()),
        "oof_c_index": round(c_idx, 4),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def predict_patient_survival(clinical: dict, ckpt_dir: str | Path) -> dict | None:
    """Compute per-patient Cox PH survival curve and 6m/12m progression-free estimates."""
    ckpt_path = Path(ckpt_dir)
    bundle_path = ckpt_path / "model.joblib"
    metrics_path = ckpt_path / "survival_metrics.json"
    if not bundle_path.is_file():
        return None
    bundle = joblib.load(bundle_path)
    cox: CoxPHSurvival = bundle["model"]
    features: list[str] = bundle["features"]
    horizons: list[int] = bundle.get("horizons", [30, 90, 183, 365, 548, 730])
    rec = encode_clinical_record(clinical)
    x = np.array([[float(rec.get(f, np.nan)) for f in features]], dtype=float)
    curve = [
        {"days": int(d), "survival_prob": round(float(1.0 - cox.predict_event_prob_at(x, horizon_days=float(d))[0]), 4)}
        for d in horizons
    ]
    p6m_event = float(cox.predict_event_prob_at(x, horizon_days=183.0)[0])
    p12m_event = float(cox.predict_event_prob_at(x, horizon_days=365.0)[0])
    meta = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    return {
        "oof_c_index": meta.get("oof_c_index"),
        "risk_score": round(float(cox.predict_risk(x)[0]), 4),
        "pfs_6m": round(1.0 - p6m_event, 4),
        "pfs_12m": round(1.0 - p12m_event, 4),
        "prog_6m": round(p6m_event, 4),
        "curve": curve,
    }


if __name__ == "__main__":
    print(json.dumps(run_survival(), indent=2))
