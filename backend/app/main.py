import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import configure_logging
from app.database import session as dbsession
from app.services.prediction_service import mark_interrupted

log = logging.getLogger(__name__)


def _err(status: int, code: str, message: str, details=None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "details": details}})


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        dbsession.init_engine(settings)
        settings.upload_path.mkdir(parents=True, exist_ok=True)
        settings.report_path.mkdir(parents=True, exist_ok=True)
        with dbsession.session_scope() as db:
            n = mark_interrupted(db)
            if n:
                log.warning("marked %d interrupted prediction(s) as failed", n)
        yield

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan,
                  description="Research prototype backend. Not clinically validated.")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["*"],
                       allow_headers=["*"])

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        return _err(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        # only location + message: never echo submitted values (may be clinical data)
        details = [{"field": ".".join(str(x) for x in e["loc"] if x != "body"), "message": e["msg"]}
                   for e in exc.errors()]
        return _err(422, "VALIDATION_ERROR", "Request validation failed.", details)

    app.include_router(api_router, prefix=settings.api_prefix)
    return app


app = create_app()
