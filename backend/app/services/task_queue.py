"""Task dispatch abstraction. Today: FastAPI BackgroundTasks (in-process thread).

To upgrade to Celery + Redis: replace the body of `enqueue_prediction` with
`run_prediction_task.delay(prediction_id)` where the Celery task calls
`app.services.pipeline.orchestrator.run_prediction`. Routes do not change.
"""
from fastapi import BackgroundTasks

from app.services.pipeline.orchestrator import run_prediction


def enqueue_prediction(background_tasks: BackgroundTasks, prediction_id: str) -> None:
    background_tasks.add_task(run_prediction, prediction_id)
