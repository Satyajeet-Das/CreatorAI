"""Integration tests that fetch real transcripts and print results."""

import json
from pathlib import Path

import pytest

from app.ingestion import extracter
from app.ingestion.extracter import extract_transcript

YOUTUBE_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
INSTAGRAM_REEL_URL = "https://www.instagram.com/reels/DY8PrjAh0hZ/"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


@pytest.fixture
def cpu_whisper(monkeypatch):
    """Use a small CPU Whisper model so integration tests run without a GPU."""
    monkeypatch.setattr(extracter.settings, "WHISPER_DEVICE", "cpu")
    monkeypatch.setattr(extracter.settings, "WHISPER_MODEL_SIZE", "tiny")
    monkeypatch.setattr(extracter.settings, "WHISPER_COMPUTE_TYPE", "int8")
    extracter._whisper_model = None


def _save_result(result, filename: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / filename
    payload = {
        "platform": result.platform,
        "video_id_external": result.video_id_external,
        "raw_text": result.raw_text,
        "chunks": [
            {
                "chunk_index": chunk.chunk_index,
                "start": chunk.start,
                "end": chunk.end,
                "text": chunk.text,
            }
            for chunk in result.chunks
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def _print_summary(result, output_path: Path) -> None:
    preview = result.chunks[0].text[:200] if result.chunks else "(no chunks)"
    summary = (
        f"\n{'=' * 60}\n"
        f"Platform:     {result.platform}\n"
        f"Video ID:     {result.video_id_external}\n"
        f"Chunk count:  {len(result.chunks)}\n"
        f"Raw length:   {len(result.raw_text)} chars\n"
        f"Saved to:     {output_path}\n"
        f"{'=' * 60}\n"
        f"\n--- Preview (first chunk) ---\n"
        f"{preview}\n"
    )
    print(summary.encode("ascii", errors="replace").decode("ascii"))


@pytest.mark.integration
def test_youtube_transcript_results():
    result = extract_transcript(YOUTUBE_URL)
    output_path = _save_result(result, "transcript_result_youtube.json")
    _print_summary(result, output_path)

    assert result.platform == "youtube"
    assert result.video_id_external == "dQw4w9WgXcQ"
    assert result.raw_text.strip()
    assert result.chunks
    assert output_path.exists()


@pytest.mark.integration
@pytest.mark.slow
def test_instagram_reel_transcript_results(cpu_whisper):
    result = extract_transcript(INSTAGRAM_REEL_URL)
    output_path = _save_result(result, "transcript_result_instagram.json")
    _print_summary(result, output_path)

    assert result.platform == "instagram"
    assert result.video_id_external == "DY8PrjAh0hZ"
    assert result.raw_text.strip()
    assert result.chunks
    assert output_path.exists()
