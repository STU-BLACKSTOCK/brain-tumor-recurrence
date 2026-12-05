"""Runs a prediction through the stages, persisting state after every transition.

Executed in a background thread (FastAPI BackgroundTasks) via services/task_queue.py. Each run uses its
own DB session. To move to Celery/Redis later, call `run_prediction(prediction_id)` from a Celery task.
"""
import logging

from app.core.config import Settings, get_settings
from app.database.session import session_scope
from app.models import Prediction, Scan
from app.schemas.enums import PredictionMode, PredictionStatus, StageStatus
from app.services.pipeline.base import PipelineBackend
from app.services.pipeline.context import PipelineContext, PipelineError
from app.services.pipeline.demo import DemoPipeline
from app.services.pipeline.real import RealPipeline
from app.services.pipeline.stages import STAGE_DEFS
from app.utils.time import utcnow

log = logging.getLogger(__name__)


def get_backend(mode: str) -> PipelineBackend:
    return DemoPipeline() if mode == PredictionMode.DEMO.value else RealPipeline()


def run_prediction(prediction_id: str, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    with session_scope() as db:
        pred = db.get(Prediction, prediction_id)
        if pred is None or pred.status != PredictionStatus.QUEUED.value:
            return
        scans = db.query(Scan).filter(Scan.id.in_(pred.scan_ids)).order_by(Scan.timepoint_index, Scan.id).all()
        ctx = PipelineContext(db=db, prediction=pred, patient=pred.patient, scans=scans, settings=settings)
        backend = get_backend(pred.mode)

        pred.status, pred.started_at = PredictionStatus.RUNNING.value, utcnow()
        db.commit()
        log.info("prediction %s started (mode=%s)", pred.id, pred.mode)

        stages = {s.key: s for s in pred.stages}
        for idx, sdef in enumerate(STAGE_DEFS):
            st = stages[sdef.key]
            ctx.stage = st
            st.status, st.started_at, st.progress = StageStatus.RUNNING.value, utcnow(), 0.0
            pred.current_stage = sdef.key
            db.commit()
            try:
                backend.run_stage(sdef.key, ctx)
            except PipelineError as e:
                _fail(db, pred, stages, idx, e.code, e.message)
                return
            except Exception as e:  # noqa: BLE001 - never leak internals/PHI to the client
                log.exception("prediction %s: unexpected error in stage %s (%s)", pred.id, sdef.key, type(e).__name__)
                _fail(db, pred, stages, idx, "INTERNAL_ERROR", "An unexpected error occurred in this stage.")
                return
            st.status, st.progress, st.finished_at = StageStatus.COMPLETED.value, 1.0, utcnow()
            db.commit()

        pred.status, pred.finished_at, pred.current_stage = PredictionStatus.COMPLETED.value, utcnow(), None
        db.commit()
        log.info("prediction %s completed", pred.id)


def _fail(db, pred, stages, idx, code, message) -> None:
    failed = STAGE_DEFS[idx].key
    st = stages[failed]
    st.status, st.finished_at, st.message = StageStatus.FAILED.value, utcnow(), message[:500]
    for later in STAGE_DEFS[idx + 1:]:
        stages[later.key].status = StageStatus.SKIPPED.value
    pred.status, pred.finished_at = PredictionStatus.FAILED.value, utcnow()
    pred.error_code, pred.error_message, pred.error_stage = code, message, failed
    db.commit()
    log.warning("prediction %s failed at %s (%s)", pred.id, failed, code)
