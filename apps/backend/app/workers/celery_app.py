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
    # Serialization
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # Task execution
    task_track_started=True,
    task_acks_late=True,  # re-queue on worker crash
    worker_prefetch_multiplier=1,  # one task at a time (GPU-safe)
    # Windows compatibility
    worker_disable_rate_limits=True,
    # Task routing
    task_routes={
        "tasks.ingest_video": {"queue": "ingestion"},
    },
    # Queue config
    task_default_queue="default",
    task_default_exchange="default",
    task_default_routing_key="default",
)
