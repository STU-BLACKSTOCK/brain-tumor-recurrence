"""DEMO pipeline: simulates stages 2-7 with delays so the UI can be demonstrated.

Nothing here processes images. Every message is prefixed "[DEMO]". Stage completion is still
reported by the backend (via the DB) only after the simulated work returns - the UI never invents it.
"""
import time

from app.inference.registry import get_inference_service
from app.services.pipeline.base import PipelineBackend, build_inference_input
from app.services.pipeline.context import PipelineContext
from app.services.pipeline.stages import STAGE_BY_KEY


class DemoPipeline(PipelineBackend):
    def _simulate(self, ctx: PipelineContext, key: str) -> None:
        steps = STAGE_BY_KEY[key].substeps
        per_step = ctx.settings.demo_stage_delay_seconds / max(len(steps), 1)
        for i, s in enumerate(steps):
            ctx.report(f"[DEMO] Simulated: {s}", i / len(steps))
            time.sleep(per_step)
        ctx.report("[DEMO] Simulated stage finished", 1.0)

    def stage_input_validation(self, ctx: PipelineContext) -> None:
        super().stage_input_validation(ctx)  # real checks on metadata
        time.sleep(min(ctx.settings.demo_stage_delay_seconds / 3, 1.0))

    def stage_mri_preprocessing(self, ctx): self._simulate(ctx, "mri_preprocessing")
    def stage_tumor_segmentation(self, ctx): self._simulate(ctx, "tumor_segmentation")
    def stage_feature_extraction(self, ctx): self._simulate(ctx, "feature_extraction")
    def stage_multimodal_fusion(self, ctx): self._simulate(ctx, "multimodal_fusion")

    def stage_recurrence_prediction(self, ctx: PipelineContext) -> None:
        self._simulate(ctx, "recurrence_prediction")
        svc = get_inference_service("demo", ctx.settings)
        ctx.artifacts["inference_output"] = svc.predict(build_inference_input(ctx, None))

    def stage_explainability(self, ctx: PipelineContext) -> None:
        self._simulate(ctx, "explainability")  # mock output already carries synthetic contributions
