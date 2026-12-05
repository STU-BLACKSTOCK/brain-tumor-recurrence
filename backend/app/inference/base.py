"""Inference interface. Anything that produces a recurrence prediction implements InferenceService.

The API/pipeline only depends on this interface, so swapping the mock for a trained model means
implementing `TrainedModelService` (see real.py) - no route or pipeline changes required.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


class ModelNotAvailableError(Exception):
    """Raised when real inference is requested but no trained model is loaded."""


@dataclass
class FeatureContribution:
    name: str
    contribution: float          # signed; positive pushes towards recurrence
    synthetic: bool = False      # True for mock/demo placeholders


@dataclass
class InferenceInput:
    patient_code: str
    clinical: dict[str, Any]
    scan_summary: list[dict[str, Any]]
    features: Optional[dict[str, Any]] = None  # fused feature vector(s) from the real pipeline
    horizon_months: int = 6


@dataclass
class InferenceOutput:
    probability: Optional[float]
    risk_category: Optional[str]           # only set when a validated threshold is defined
    model_version: str
    is_mock: bool
    top_features: list[FeatureContribution] = field(default_factory=list)
    explainability_artifacts: list[dict[str, Any]] = field(default_factory=list)  # e.g. Grad-CAM/SHAP file refs
    notes: str = ""


@dataclass
class ModelStatus:
    name: str
    is_mock: bool
    model_loaded: bool
    model_version: Optional[str]
    message: str
    details: dict[str, Any] = field(default_factory=dict)


class InferenceService(ABC):
    @abstractmethod
    def status(self) -> ModelStatus: ...

    @abstractmethod
    def predict(self, data: InferenceInput) -> InferenceOutput: ...
