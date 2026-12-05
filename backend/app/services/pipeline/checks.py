"""Stage 1 (input validation) - genuinely implemented and shared by demo and real pipelines."""
from pathlib import Path

from app.services.pipeline.context import PipelineContext, PipelineError

CORE_SEQUENCES = ("T1", "T1ce", "T2", "FLAIR")
OPTIONAL_CLINICAL = ("age", "mgmt_status", "idh_status", "extent_of_resection",
                     "radiotherapy", "chemotherapy")


def validate_inputs(ctx: PipelineContext) -> None:
    p, scans = ctx.patient, ctx.scans
    ctx.report("Checking patient information", 0.1)
    missing = [f for f in OPTIONAL_CLINICAL if getattr(p, f) in (None, "unknown")]
    warnings = [f"Clinical field not provided: {f}" for f in missing]

    ctx.report("Validating uploaded MRI files", 0.4)
    problems = []
    for s in scans:
        if s.validation_status != "valid":
            problems.append(f"Scan {s.id}: failed upload validation")
        elif not s.is_demo:  # synthetic demo scans have no file by design
            path = Path(s.stored_path) if s.stored_path else None
            if path is None or not path.is_file():
                problems.append(f"Scan {s.id}: file missing on disk")
            elif s.size_bytes is not None and path.stat().st_size != s.size_bytes:
                problems.append(f"Scan {s.id}: file size changed since upload")
    if problems:
        raise PipelineError("INPUT_VALIDATION_FAILED", "; ".join(problems))

    ctx.report("Checking available imaging modalities", 0.8)
    modalities = sorted({s.modality for s in scans})
    timepoints = sorted({s.timepoint_index for s in scans})
    absent = [m for m in CORE_SEQUENCES if m not in modalities]
    if absent:
        warnings.append("Core sequences not provided: " + ", ".join(absent))
    if len(timepoints) < 2:
        warnings.append("Only one timepoint provided: longitudinal features will be unavailable.")
    ctx.artifacts["input_checks"] = {"modalities": modalities, "timepoints": timepoints, "warnings": warnings}
    ctx.report("Inputs validated", 1.0)
