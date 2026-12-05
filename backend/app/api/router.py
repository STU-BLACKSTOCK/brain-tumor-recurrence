from fastapi import APIRouter

from app.api.routes import health, meta, patients, predictions

api_router = APIRouter()
for r in (health.router, meta.router, patients.router, predictions.router):
    api_router.include_router(r)
