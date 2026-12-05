from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import Settings, get_db, get_settings
from app.core.config import PROJECT_ROOT
from app.core.errors import AppError
from app.inference.registry import get_inference_service, reset_inference_cache
from app.schemas.overview import (
    AvailableModelRead,
    EvaluationRead,
    ModelSelectRequest,
    ModelsStatusRead,
    ModelStatusRead,
    OverviewRead,
)
from app.services import demo_service, overview_service
from app.services.pipeline.stages import STAGE_DEFS

router = APIRouter(tags=["meta"])


def _ms(s) -> ModelStatusRead:
    return ModelStatusRead(name=s.name, is_mock=s.is_mock, model_loaded=s.model_loaded,
                           model_version=s.model_version, message=s.message, details=s.details)


@router.get("/models/status", response_model=ModelsStatusRead)
def models_status(settings: Settings = Depends(get_settings)):
    return ModelsStatusRead(
        real=_ms(get_inference_service("real", settings).status()),
        demo=_ms(get_inference_service("demo", settings).status()) if settings.demo_mode_enabled else None,
        note="'real' is the trained-model service used in real mode. 'demo' is a mock used only in demo mode.")


def _is_servable(manifest: dict, model_dir) -> bool:
    if model_dir.name == "radiomics_cfb-0.2.0":
        return False  # requires offline PyRadiomics GLCM/GLDM texture extractor
    weights_name = manifest.get("weights", "")
    if not weights_name or not (model_dir / weights_name).is_file():
        return False
    if weights_name.endswith(".pt"):
        return manifest.get("architecture_type", "resnet3d") in ("resnet3d", "siamese3d")
    if weights_name.endswith(".joblib"):
        return bool(manifest.get("feature_schema") and (model_dir / manifest["feature_schema"]).is_file())
    return False


@router.get("/models/available", response_model=list[AvailableModelRead])
def available_models(settings: Settings = Depends(get_settings)):
    import json

    root = settings.model_path
    if not root.is_dir():
        return []
    out: list[AvailableModelRead] = []
    for d in sorted(root.iterdir()):
        mp = d / "manifest.json"
        if not d.is_dir() or not mp.is_file():
            continue
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        metrics_path = d / m.get("metrics_file", "metrics.json")
        summary: dict[str, Optional[float]] = {}
        if metrics_path.is_file():
            try:
                sc = json.loads(metrics_path.read_text(encoding="utf-8")).get("scalars", {})
                summary = {
                    "roc_auc": sc.get("roc_auc"),
                    "pr_auc": sc.get("pr_auc"),
                    "f1": sc.get("f1"),
                    "brier": sc.get("brier"),
                }
            except (OSError, ValueError):
                pass
        out.append(
            AvailableModelRead(
                id=d.name,
                name=str(m.get("name", d.name)),
                version=m.get("version"),
                architecture=m.get("architecture"),
                architecture_type=m.get("architecture_type"),
                requires_imaging=bool(m.get("requires_imaging", True)),
                servable=_is_servable(m, d),
                active=(d.name == settings.active_model),
                has_metrics=metrics_path.is_file(),
                trained_on=m.get("trained_on"),
                summary=summary,
            )
        )
    return out


@router.post("/models/select", response_model=ModelsStatusRead)
def select_active_model(payload: ModelSelectRequest, settings: Settings = Depends(get_settings)):
    import json
    from app.inference.base import ModelNotAvailableError
    from app.inference.real import TrainedModelService

    target = payload.model_id.strip()
    model_dir = settings.model_path / target
    mp = model_dir / "manifest.json"
    if not model_dir.is_dir() or not mp.is_file():
        raise AppError("MODEL_NOT_FOUND", f"Checkpoint '{target}' was not found.", 404)
    try:
        manifest = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AppError("INVALID_MANIFEST", "Model manifest is invalid.", 400) from e
    if not _is_servable(manifest, model_dir):
        raise AppError("MODEL_NOT_SERVABLE", f"Model '{target}' is an offline benchmark and cannot run live uploads.", 400)

    svc = TrainedModelService(settings.model_path, target)
    try:
        svc.ensure_loaded()
    except ModelNotAvailableError as e:
        raise AppError("MODEL_LOAD_FAILED", str(e), 400) from e

    settings.active_model = target
    reset_inference_cache()

    env_file = PROJECT_ROOT / ".env"
    if settings.model_path == (PROJECT_ROOT / "ml" / "checkpoints").resolve() and env_file.is_file():
        lines = env_file.read_text(encoding="utf-8").splitlines()
        replaced = False
        for i, line in enumerate(lines):
            if line.strip().startswith("ACTIVE_MODEL="):
                lines[i] = f"ACTIVE_MODEL={target}"
                replaced = True
                break
        if not replaced:
            lines.append(f"ACTIVE_MODEL={target}")
        env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return models_status(settings)


@router.get("/models/evaluation", response_model=EvaluationRead)
def model_evaluation(
    model_id: Optional[str] = Query(None, description="Optional checkpoint directory ID; defaults to ACTIVE_MODEL"),
    settings: Settings = Depends(get_settings),
):
    """Evaluation results written by the training code to <MODEL_DIR>/<MODEL>/metrics.json.
    Nothing is ever generated here: if the file is absent there is no evaluation data."""
    import json

    selected = model_id or settings.active_model
    if not selected:
        return EvaluationRead(available=False, message="No model configured. Evaluation data will appear after training and validation.")
    path = settings.model_path / selected / "metrics.json"
    if not path.is_file():
        return EvaluationRead(available=False, message="metrics.json not found for the selected model. Evaluation data will appear after training and validation.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError
    except (OSError, ValueError):
        return EvaluationRead(available=False, message="metrics.json is unreadable or invalid.")

    survival_data = None
    surv_path = settings.model_path / "survival_mu-0.1.0" / "survival_metrics.json"
    if surv_path.is_file():
        try:
            survival_data = json.loads(surv_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            survival_data = None

    return EvaluationRead(available=True, message="", metrics=data, survival=survival_data)


@router.get("/pipeline/stages")
def pipeline_stages():
    return [{"key": s.key, "title": s.title, "description": s.description, "substeps": list(s.substeps)}
            for s in STAGE_DEFS]


@router.get("/overview", response_model=OverviewRead)
def overview(db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    return overview_service.build_overview(db, settings)


@router.post("/demo/seed")
def seed_demo(db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    if not settings.demo_mode_enabled:
        raise AppError("DEMO_DISABLED", "Demo mode is disabled on this server.", 403)
    return {"created": demo_service.seed_demo(db), "note": "Synthetic demo patients (DEMO-xxx)."}


@router.delete("/demo/data")
def clear_demo(db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    if not settings.demo_mode_enabled:
        raise AppError("DEMO_DISABLED", "Demo mode is disabled on this server.", 403)
    return {"deleted": demo_service.clear_demo(db)}
