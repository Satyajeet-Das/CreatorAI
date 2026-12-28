"""Unit tests for app.ingestion.extracter."""

from unittest.mock import MagicMock, patch

import pytest
from youtube_transcript_api._errors import NoTranscriptFound

from app.ingestion.extracter import (
    EmptyTranscriptError,
    ExtractionResult,
    TranscriptChunkRaw,
    _chunk_transcript,
    _detect_platform,
    _extract_instagram_id,
    _extract_youtube_id,
    extract_transcript,
)


class TestExtractYouTubeId:
    def test_standard_watch_url(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert _extract_youtube_id(url) == "dQw4w9WgXcQ"

    def test_short_url(self):
        url = "https://youtu.be/dQw4w9WgXcQ"
        assert _extract_youtube_id(url) == "dQw4w9WgXcQ"

    @pytest.mark.parametrize("kind", ["shorts", "live", "embed"])
    def test_path_style_urls(self, kind):
        url = f"https://www.youtube.com/{kind}/dQw4w9WgXcQ?feature=share"
        assert _extract_youtube_id(url) == "dQw4w9WgXcQ"

    def test_invalid_url_returns_none(self):
        assert _extract_youtube_id("https://example.com/video") is None


class TestDetectPlatform:
    def test_youtube_com(self):
        assert _detect_platform("https://www.youtube.com/watch?v=abc") == "youtube"

    def test_youtu_be(self):
        assert _detect_platform("https://youtu.be/abc12345678") == "youtube"

    def test_instagram(self):
        assert _detect_platform("https://www.instagram.com/reel/ABC123/") == "instagram"

    def test_unsupported_raises(self):
        with pytest.raises(ValueError, match="Unsupported platform"):
            _detect_platform("https://vimeo.com/123")

    @pytest.mark.parametrize(
        "url",
        [
            "http://169.254.169.254/?x=youtube.com",
            "https://youtube.com.evil.example/watch?v=abc",
            "https://notyoutube.com/watch?v=abc",
            "https://youtube.com@evil.example/",
            "file://youtube.com/etc/passwd",
        ],
    )
    def test_lookalike_hosts_raise(self, url):
        with pytest.raises(ValueError, match="Unsupported platform"):
            _detect_platform(url)


class TestExtractInstagramId:
    def test_reel_url(self):
        url = "https://www.instagram.com/reel/DY8PrjAh0hZ/"
        assert _extract_instagram_id(url) == "DY8PrjAh0hZ"

    def test_reels_url(self):
        url = "https://www.instagram.com/reels/DY8PrjAh0hZ/"
        assert _extract_instagram_id(url) == "DY8PrjAh0hZ"

    def test_no_match_returns_none(self):
        assert _extract_instagram_id("https://instagram.com/p/abc123/") is None


class TestChunkTranscript:
    def test_single_segment_produces_one_chunk(self):
        segments = [{"text": "Hello world", "start": 0.0, "end": 2.0}]
        chunks = _chunk_transcript(segments, window_seconds=25.0)

        assert len(chunks) == 1
        assert chunks[0] == TranscriptChunkRaw(
            text="Hello world",
            start=0.0,
            end=2.0,
            chunk_index=0,
        )

    def test_long_span_splits_into_multiple_chunks(self):
        segments = [
            {"text": "First part", "start": 0.0, "end": 15.0},
            {"text": "Second part", "start": 15.0, "end": 30.0},
        ]
        chunks = _chunk_transcript(segments, window_seconds=20.0, overlap_seconds=0.0)

        assert len(chunks) >= 2
        assert chunks[0].text == "First part"
        assert chunks[-1].text.endswith("Second part")


class TestExtractTranscript:
    @patch("app.ingestion.extracter._fetch_youtube_captions")
    def test_youtube_fast_path_uses_captions(self, mock_fetch_captions):
        mock_fetch_captions.return_value = [
            {"text": "Hello", "start": 0.0, "duration": 1.5},
            {"text": "world", "start": 1.5, "duration": 1.0},
        ]
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        result = extract_transcript(url)

        mock_fetch_captions.assert_called_once_with("dQw4w9WgXcQ")
        assert isinstance(result, ExtractionResult)
        assert result.platform == "youtube"
        assert result.video_id_external == "dQw4w9WgXcQ"
        assert result.raw_text == "Hello world"
        assert len(result.chunks) == 1
        assert result.chunks[0].text == "Hello world"

    @patch("app.ingestion.extracter._transcribe_with_whisper")
    @patch("app.ingestion.extracter._download_audio")
    @patch("app.ingestion.extracter._fetch_youtube_captions")
    def test_youtube_falls_back_to_whisper_when_no_captions(
        self,
        mock_fetch_captions,
        mock_download_audio,
        mock_transcribe,
    ):
        mock_fetch_captions.side_effect = NoTranscriptFound(
            "dQw4w9WgXcQ", ["en"], MagicMock()
        )
        mock_download_audio.return_value = MagicMock()
        mock_transcribe.return_value = [
            {"text": "Whisper transcript", "start": 0.0, "end": 3.0},
        ]
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

        result = extract_transcript(url)

        mock_download_audio.assert_called_once()
        mock_transcribe.assert_called_once()
        assert result.platform == "youtube"
        assert result.raw_text == "Whisper transcript"
        assert result.chunks[0].text == "Whisper transcript"

    @pytest.mark.parametrize("captions", [[], [{"text": "♪♪", "start": 0.0, "duration": 1.0}]])
    @patch("app.ingestion.extracter._fetch_youtube_captions")
    def test_transcript_without_words_raises(self, mock_fetch_captions, captions):
        mock_fetch_captions.return_value = captions
        with pytest.raises(EmptyTranscriptError):
            extract_transcript("https://youtu.be/dQw4w9WgXcQ")

    @patch("app.ingestion.extracter._transcribe_with_whisper")
    @patch("app.ingestion.extracter._download_audio")
    def test_instagram_uses_whisper_path(self, mock_download_audio, mock_transcribe):
        mock_download_audio.return_value = MagicMock()
        mock_transcribe.return_value = [
            {"text": "Instagram audio", "start": 0.0, "end": 2.5},
        ]
        url = "https://www.instagram.com/reels/DY8PrjAh0hZ/"

        result = extract_transcript(url)

        mock_download_audio.assert_called_once()
        mock_transcribe.assert_called_once()
        assert result.platform == "instagram"
        assert result.video_id_external == "DY8PrjAh0hZ"
        assert result.raw_text == "Instagram audio"
