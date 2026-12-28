"""API tests for POST /ingest (Celery eager + mocked pipeline)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from test.conftest import embed_result, sample_extraction_youtube, sample_metadata

YOUTUBE_A = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
YOUTUBE_B = "https://www.youtube.com/watch?v=jNQXAC9IVRw"


@pytest.fixture
def client():
    return TestClient(app)


class TestHealth:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestUrlValidation:
    @pytest.mark.parametrize(
        "url", ["https://vimeo.com/123", "http://127.0.0.1/?x=youtube.com"]
    )
    def test_unsupported_url_is_rejected_before_queuing(self, client, url):
        with patch("app.api.routes.ingest.ingest_video.apply_async") as queued:
            resp = client.post("/ingest", json={"url_a": YOUTUBE_A, "url_b": url})
        assert resp.status_code == 422
        queued.assert_not_called()


@pytest.mark.infra
@pytest.mark.anyio
async def test_post_ingest_dispatches_tasks(
    client, celery_eager, db_tables, ensure_minio_bucket, qdrant_collection
):
    extraction = sample_extraction_youtube()
    metadata = sample_metadata()
    embed = embed_result(extraction.chunks)

    with (
        patch(
            "app.workers.tasks.transcribe.extract_transcript",
            return_value=extraction,
        ),
        patch(
            "app.workers.tasks.transcribe.fetch_metadata",
            AsyncMock(return_value=metadata),
        ),
        patch(
            "app.workers.tasks.transcribe.embed_chunks",
            AsyncMock(return_value=embed),
        ),
        patch("app.workers.tasks.transcribe._publish_progress"),
    ):
        resp = client.post(
            "/ingest",
            json={"url_a": YOUTUBE_A, "url_b": YOUTUBE_B},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"].startswith("sess_")
    assert body["task_id_a"]
    assert body["task_id_b"]
    assert "Ingestion started" in body["message"]
