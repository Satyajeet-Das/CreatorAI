"""
workers/celery_app.py
---------------------
Celery instance and configuration.
"""

from celery import Celery
from app.core.config import settings

celery_app = Celery(
    "video_rag",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
    include=["app.workers.tasks.transcribe"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    worker_prefetch_multiplier=1,   # one task at a time per worker (GPU-safe)
    task_routes={
        "tasks.ingest_video": {"queue": "ingestion"},
    },
)