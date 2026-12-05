"""MOCK inference - DEMO MODE ONLY.

Outputs are deterministic pseudo-values derived from a hash of the inputs so the UI can be exercised.
They are NOT model predictions and carry no clinical or statistical meaning. Every output is flagged
`is_mock=True` and `synthetic=True`, and no risk category is ever produced.
"""
import hashlib

from app.inference.base import (FeatureContribution, InferenceInput, InferenceOutput,
                                InferenceService, ModelStatus)

MOCK_VERSION = "mock-demo-0.0"


class MockInferenceService(InferenceService):
    def status(self) -> ModelStatus:
        return ModelStatus(
            name="mock", is_mock=True, model_loaded=True, model_version=MOCK_VERSION,
            message="Demo-only mock service. Outputs are synthetic placeholders, not model predictions.",
        )

    def predict(self, data: InferenceInput) -> InferenceOutput:
        digest = hashlib.sha256(f"{data.patient_code}|{len(data.scan_summary)}".encode()).digest()
        prob = round(int.from_bytes(digest[:4], "big") / 2**32, 3)
        names = [k for k, v in data.clinical.items() if v is not None] or ["no clinical inputs"]
        contribs = [FeatureContribution(n, round(digest[i % 32] / 255 - 0.5, 3), synthetic=True)
                    for i, n in enumerate(names)]
        contribs.sort(key=lambda c: abs(c.contribution), reverse=True)
        return InferenceOutput(
            probability=prob, risk_category=None, model_version=MOCK_VERSION, is_mock=True,
            top_features=contribs[:8],
            notes="DEMO OUTPUT: synthetic value generated from an input hash. Not a prediction.",
        )
