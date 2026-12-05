"""Application errors and the uniform error envelope: {"error": {code, message, details}}."""
from typing import Any, Optional


class AppError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400, details: Optional[Any] = None):
        super().__init__(message)
        self.code, self.message, self.status_code, self.details = code, message, status_code, details


class NotFoundError(AppError):
    def __init__(self, what: str):
        super().__init__("NOT_FOUND", f"{what} not found", 404)


class ConflictError(AppError):
    def __init__(self, message: str, code: str = "CONFLICT"):
        super().__init__(code, message, 409)


class UnprocessableError(AppError):
    def __init__(self, code: str, message: str, details: Optional[Any] = None):
        super().__init__(code, message, 422, details)
