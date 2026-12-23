"""Integration tests that fetch real metadata and save JSON output."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from app.ingestion.metadata import VideoMetadata, fetch_metadata

YOUTUBE_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
YOUTUBE_ID = "dQw4w9WgXcQ"
INSTAGRAM_REEL_URL = "https://www.instagram.com/reels/DY8PrjAh0hZ/"
INSTAGRAM_REEL_ID = "DY8PrjAh0hZ"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def _save_metadata(meta: VideoMetadata, filename: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / filename
    output_path.write_text(
        json.dumps(asdict(meta), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def _count(value: int | None) -> str:
    return "unknown" if value is None else f"{value:,}"


def _print_summary(meta: VideoMetadata, output_path: Path) -> None:
    summary = (
        f"\n{'=' * 60}\n"
        f"Platform:     {meta.platform}\n"
        f"Video ID:     {meta.external_id}\n"
        f"Title:        {meta.title[:60]}\n"
        f"Creator:      {meta.creator}\n"
        f"Views:        {_count(meta.views)}\n"
        f"Likes:        {_count(meta.likes)}\n"
        f"Comments:     {_count(meta.comments)}\n"
        f"Followers:    {_count(meta.follower_count)}\n"
        f"Engagement:   {meta.engagement_rate}%\n"
        f"Duration:     {meta.duration_seconds}s\n"
        f"Hashtags:     {len(meta.hashtags)}\n"
        f"Saved to:     {output_path}\n"
        f"{'=' * 60}\n"
    )
    print(summary.encode("ascii", errors="replace").decode("ascii"))


@pytest.mark.integration
@pytest.mark.anyio
async def test_youtube_metadata_results():
    meta = await fetch_metadata(YOUTUBE_URL, "youtube", YOUTUBE_ID)
    output_path = _save_metadata(meta, "metadata_result_youtube.json")
    _print_summary(meta, output_path)

    assert meta.platform == "youtube"
    assert meta.external_id == YOUTUBE_ID
    assert meta.title
    assert meta.views > 0
    assert output_path.exists()


@pytest.mark.integration
@pytest.mark.anyio
async def test_instagram_reel_metadata_results():
    meta = await fetch_metadata(INSTAGRAM_REEL_URL, "instagram", INSTAGRAM_REEL_ID)
    output_path = _save_metadata(meta, "metadata_result_instagram.json")
    _print_summary(meta, output_path)

    assert meta.platform == "instagram"
    assert meta.external_id == INSTAGRAM_REEL_ID
    assert meta.title
    assert meta.likes > 0
    assert output_path.exists()
