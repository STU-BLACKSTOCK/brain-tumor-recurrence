"""Application settings, loaded from environment variables / .env."""
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> project root is three levels above this folder
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "Brain Tumor Recurrence Prediction (Research Prototype)"
    app_env: str = "development"
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    database_url: str = "sqlite:///database/app.db"

    upload_dir: Path = Path("uploads")
    report_dir: Path = Path("reports")
    max_upload_mb: int = 2048

    model_dir: Path = Path("ml/checkpoints")
    active_model: Optional[str] = None
    ml_data_dir: Path = Path("ml/data")

    demo_mode_enabled: bool = True
    demo_stage_delay_seconds: float = 3.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        return _abs(self.upload_dir)

    @property
    def report_path(self) -> Path:
        return _abs(self.report_dir)

    @property
    def model_path(self) -> Path:
        return _abs(self.model_dir)

    @property
    def ml_data_path(self) -> Path:
        return _abs(self.ml_data_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
