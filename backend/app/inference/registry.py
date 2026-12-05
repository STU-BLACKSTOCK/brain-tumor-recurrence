from app.core.config import Settings
from app.inference.base import InferenceService
from app.inference.mock import MockInferenceService
from app.inference.real import TrainedModelService
from app.schemas.enums import PredictionMode

_cache: dict[str, InferenceService] = {}


def get_inference_service(mode: str, settings: Settings) -> InferenceService:
    """Demo mode ALWAYS gets the mock; real mode ALWAYS gets the trained-model service. Never mixed."""
    key = f"{mode}:{settings.model_path}:{settings.active_model}"
    if key not in _cache:
        _cache[key] = (MockInferenceService() if mode == PredictionMode.DEMO.value
                       else TrainedModelService(settings.model_path, settings.active_model))
    return _cache[key]


def reset_inference_cache() -> None:
    _cache.clear()
