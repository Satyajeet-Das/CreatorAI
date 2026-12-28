"""Unit tests for app.ingestion.metadata."""

from unittest.mock import patch

import pytest

from app.ingestion.metadata import (
    _compute_engagement,
    _format_upload_date,
    _hashtags_from_text,
    _metadata_from_ytdlp,
    _parse_iso_duration,
    fetch_metadata,
)


class TestHelpers:
    def test_compute_engagement(self):
        assert _compute_engagement(10, 5, 100) == 15.0

    def test_compute_engagement_zero_views(self):
        assert _compute_engagement(10, 5, 0) == 0.0

    @pytest.mark.parametrize("counts", [(None, 5, 100), (10, None, 100), (10, 5, None)])
    def test_compute_engagement_missing_input(self, counts):
        assert _compute_engagement(*counts) is None

    def test_format_upload_date(self):
        assert _format_upload_date("20091025") == "2009-10-25"

    def test_hashtags_from_text(self):
        assert _hashtags_from_text("Hello #magic #tutorial") == ["#magic", "#tutorial"]

    def test_parse_iso_duration(self):
        assert _parse_iso_duration("PT4M13S") == 253


class TestMetadataFromYtdlp:
    def test_youtube_mapping(self):
        info = {
            "title": "Test Video",
            "uploader": "Creator Name",
            "channel_follower_count": 1000,
            "view_count": 5000,
            "like_count": 100,
            "comment_count": 20,
            "upload_date": "20240101",
            "duration": 120,
            "tags": ["python", "tutorial"],
            "description": "Learn #python today",
            "thumbnail": "https://example.com/thumb.jpg",
        }
        meta = _metadata_from_ytdlp(info, "youtube", "abc123")

        assert meta.title == "Test Video"
        assert meta.creator == "Creator Name"
        assert meta.follower_count == 1000
        assert meta.views == 5000
        assert meta.likes == 100
        assert meta.comments == 20
        assert meta.engagement_rate == 2.4
        assert meta.upload_date == "2024-01-01"
        assert meta.duration_seconds == 120
        assert meta.thumbnail_url == "https://example.com/thumb.jpg"
        assert "#python" in meta.hashtags
        assert "#tutorial" in meta.hashtags

    def test_missing_counts_stay_unknown(self):
        info = {
            "title": "Reel title",
            "uploader": "pasmagic",
            "like_count": 100,
            "comment_count": 10,
            "description": "#magic #reel",
            "upload_date": "20260529",
            "duration": 84.5,
        }
        meta = _metadata_from_ytdlp(info, "instagram", "DY8PrjAh0hZ")

        assert meta.views is None
        assert meta.follower_count is None
        assert meta.engagement_rate is None
        assert meta.likes == 100
        assert meta.platform == "instagram"
        assert meta.creator == "pasmagic"
        assert meta.duration_seconds == 84
        assert "#magic" in meta.hashtags


class TestFetchMetadata:
    @pytest.mark.anyio
    async def test_fetch_metadata_uses_ytdlp(self):
        sample_info = {
            "title": "Reel",
            "uploader": "user",
            "like_count": 50,
            "comment_count": 5,
            "view_count": 1000,
            "upload_date": "20260101",
            "duration": 30,
        }

        async def fake_to_thread(func, url):
            assert url == "https://www.instagram.com/reels/abc/"
            return sample_info

        with patch("app.ingestion.metadata.asyncio.to_thread", side_effect=fake_to_thread):
            meta = await fetch_metadata(
                "https://www.instagram.com/reels/abc/",
                "instagram",
                "abc",
            )

        assert meta.external_id == "abc"
        assert meta.title == "Reel"
        assert meta.views == 1000
