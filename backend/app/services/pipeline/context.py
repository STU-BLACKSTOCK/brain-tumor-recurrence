from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Patient, Prediction, PredictionStage, Scan


class PipelineError(Exception):
    """Expected, user-presentable pipeline failure."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class StageNotImplementedError(PipelineError):
    def __init__(self, stage: str, hint: str):
        super().__init__("STAGE_NOT_IMPLEMENTED",
                         f"Stage '{stage}' is not implemented in real mode yet. {hint}")


@dataclass
class PipelineContext:
    """Passed to every stage. Future pipeline code reports real progress with `ctx.report(...)`."""

    db: Session
    prediction: Prediction
    patient: Patient
    scans: list[Scan]
    settings: Settings
    artifacts: dict[str, Any] = field(default_factory=dict)  # data handed from stage to stage
    stage: Optional[PredictionStage] = None

    @property
    def workdir(self) -> Path:
        p = self.settings.upload_path / "_work" / self.prediction.id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def report(self, message: str, fraction: Optional[float] = None) -> None:
        """Persist a progress message (and optional 0..1 stage fraction) so polling clients see it."""
        if self.stage is None:
            return
        self.stage.message = message[:500]
        if fraction is not None:
            self.stage.progress = max(0.0, min(1.0, fraction))
        self.db.commit()
