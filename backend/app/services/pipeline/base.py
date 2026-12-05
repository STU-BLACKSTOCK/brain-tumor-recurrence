from abc import ABC
from dataclasses import asdict

from app.inference.base import InferenceInput
from app.models import Patient
from app.services import report_service
from app.services.pipeline.checks import validate_inputs
from app.services.pipeline.context import PipelineContext, PipelineError

CLINICAL_FIELDS = ("age", "sex", "diagnosis", "mgmt_status", "idh_status", "surgery_type",
                   "extent_of_resection", "surgery_date", "radiotherapy", "radiotherapy_dose_gy",
                   "chemotherapy", "chemotherapy_regimen", "kps")

DISCLAIMER = ("Research prototype output. Not clinically validated and must not be used for clinical "
              "decisions, diagnosis or treatment planning.")


def clinical_dict(p: Patient) -> dict:
    out = {}
    for f in CLINICAL_FIELDS:
        v = getattr(p, f)
        out[f] = v.isoformat() if hasattr(v, "isoformat") else v
    return out


def scan_summary(scans) -> list[dict]:
    return [{"id": s.id, "modality": s.modality, "timepoint_label": s.timepoint_label,
             "timepoint_index": s.timepoint_index, "file_format": s.file_format,
             "shape": (s.header_info or {}).get("shape"), "is_demo": s.is_demo} for s in scans]


class PipelineBackend(ABC):
    """One handler per stage: `stage_<key>(ctx)`. Raise PipelineError to fail a stage."""

    def run_stage(self, key: str, ctx: PipelineContext) -> None:
        getattr(self, f"stage_{key}")(ctx)

    # ---- stage 1: shared, real ----
    def stage_input_validation(self, ctx: PipelineContext) -> None:
        validate_inputs(ctx)

    # ---- stage 8: shared; builds the result from what earlier stages produced ----
    def stage_result_generation(self, ctx: PipelineContext) -> None:
        out = ctx.artifacts.get("inference_output")
        if out is None:
            raise PipelineError("NO_INFERENCE_OUTPUT", "No inference output was produced by earlier stages.")
        pred, patient = ctx.prediction, ctx.patient
        ctx.report("Preparing prediction summary", 0.2)
        result = {
            "patient_code": patient.patient_code,
            "is_demo": pred.is_demo,
            "probability": out.probability,
            "probability_is_synthetic": out.is_mock,
            "risk_category": out.risk_category,
            "horizon_months": pred.horizon_months,
            "model_version": out.model_version,
            "input_summary": {**clinical_dict(patient), **ctx.artifacts.get("input_checks", {})},
            "scan_summary": scan_summary(ctx.scans),
            "top_features": [asdict(f) for f in out.top_features],
            "explainability": out.explainability_artifacts,
            "notes": out.notes,
            "disclaimer": DISCLAIMER,
        }
        ctx.report("Saving prediction record", 0.5)
        pred.result = result
        pred.probability = out.probability
        pred.probability_is_synthetic = out.is_mock
        pred.risk_category = out.risk_category
        pred.model_version = out.model_version
        ctx.db.commit()
        ctx.report("Generating report", 0.8)
        pred.report_path = str(report_service.generate_report(pred, ctx.settings))
        ctx.db.commit()
        ctx.report("Report generated", 1.0)


def build_inference_input(ctx: PipelineContext, features) -> InferenceInput:
    return InferenceInput(patient_code=ctx.patient.patient_code, clinical=clinical_dict(ctx.patient),
                          scan_summary=scan_summary(ctx.scans), features=features,
                          horizon_months=ctx.prediction.horizon_months)
