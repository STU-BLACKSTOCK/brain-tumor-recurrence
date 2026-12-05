from fastapi import APIRouter, Depends

from app.api.deps import Settings, get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health(settings: Settings = Depends(get_settings)):
    return {"status": "ok", "app": settings.app_name, "env": settings.app_env,
            "demo_mode_enabled": settings.demo_mode_enabled,
            "disclaimer": "Research prototype. Not clinically validated."}
