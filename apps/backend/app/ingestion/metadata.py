"""
metadata.py
-----------
Fetches platform metadata via yt-dlp (no YouTube / Instagram API keys).
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any, Optional

import yt_dlp


@dataclass
class VideoMetadata:
    platform: str
    external_id: str
    title: str
    creator: str
    follower_count: int
    views: int
    likes: int
    comments: int
    hashtags: list[str]
    upload_date: str        # ISO 8601 date string (YYYY-MM-DD)
    duration_seconds: int
    engagement_rate: float  # computed: (likes+comments)/views*100
    thumbnail_url: Optional[str] = None


def _compute_engagement(likes: int, comments: int, views: int) -> float:
    if views == 0:
        return 0.0
    return round((likes + comments) / views * 100, 4)


def _extract_info(url: str) -> dict[str, Any]:
    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def _format_upload_date(upload_date: str | None) -> str:
    if not upload_date or len(upload_date) < 8:
        return ""
    return f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"


def _hashtags_from_text(*texts: str) -> list[str]:
    found: set[str] = set()
    for text in texts:
        if text:
            found.update(re.findall(r"#\w+", text))
    return sorted(found)


def _metadata_from_ytdlp(info: dict[str, Any], platform: str, external_id: str) -> VideoMetadata:
    likes = int(info.get("like_count") or 0)
    comments = int(info.get("comment_count") or 0)
    views = info.get("view_count")
    if views is None:
        views = likes * 20 if likes else 0
    else:
        views = int(views)

    description = info.get("description") or ""
    tags = info.get("tags") or []
    tag_hashtags = [f"#{t.replace(' ', '')}" for t in tags if t]
    hashtags = list({_ for _ in (tag_hashtags + _hashtags_from_text(description))})

    creator = (
        info.get("uploader")
        or info.get("channel")
        or info.get("uploader_id")
        or ""
    )

    return VideoMetadata(
        platform=platform,
        external_id=external_id,
        title=info.get("title") or description[:80] or "",
        creator=creator,
        follower_count=int(info.get("channel_follower_count") or 0),
        views=views,
        likes=likes,
        comments=comments,
        hashtags=hashtags,
        upload_date=_format_upload_date(info.get("upload_date")),
        duration_seconds=int(info.get("duration") or 0),
        engagement_rate=_compute_engagement(likes, comments, views),
        thumbnail_url=info.get("thumbnail"),
    )


async def fetch_metadata(url: str, platform: str, external_id: str) -> VideoMetadata:
    info = await asyncio.to_thread(_extract_info, url)
    return _metadata_from_ytdlp(info, platform, external_id)


def _parse_iso_duration(duration: str) -> int:
    """Convert ISO 8601 duration (PT4M13S) to integer seconds."""
    m = re.match(
        r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", duration
    )
    if not m:
        return 0
    hours = int(m.group(1) or 0)
    minutes = int(m.group(2) or 0)
    seconds = int(m.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds
