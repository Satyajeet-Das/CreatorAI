"""
Download the eval videos' captions and stats into evals/fixtures/.

    python -m evals.fetch_fixtures            # only what is missing
    python -m evals.fetch_fixtures --refresh  # download everything again

Fixtures stay out of git. fixtures.lock.json is committed: it holds a hash of
each transcript, and the frozen stats that the metadata questions rely on.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from youtube_transcript_api._errors import RequestBlocked

from app.ingestion.extracter import (
    _detect_platform,
    _extract_youtube_id,
    _fetch_youtube_captions,
)
from app.ingestion.metadata import fetch_metadata

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
LOCK = ROOT / "fixtures.lock.json"
PAUSE_SECONDS = 5  # YouTube blocks IPs that ask for captions too quickly
VIDEOS: dict[str, dict[str, str]] = json.loads(
    (ROOT / "videos.json").read_text(encoding="utf-8")
)


def transcript_hash(segments: list[dict]) -> str:
    return hashlib.sha256(
        json.dumps(segments, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _download(url: str) -> dict:
    video_id = _extract_youtube_id(url)
    # Raw segments, not chunks, so chunking changes can be evaluated too
    segments = [
        {"text": s["text"], "start": s["start"], "end": s["start"] + s["duration"]}
        for s in _fetch_youtube_captions(video_id)
    ]
    metadata = asyncio.run(fetch_metadata(url, _detect_platform(url), video_id))
    return {"url": url, "segments": segments, "metadata": asdict(metadata)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    refresh = parser.parse_args().refresh

    FIXTURES.mkdir(exist_ok=True)
    lock = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else {}
    todo = {
        f"{pair}_{label}": url
        for pair, urls in VIDEOS.items()
        for label, url in urls.items()
        if refresh or not (FIXTURES / f"{pair}_{label}.json").exists()
    }

    for i, (name, url) in enumerate(todo.items()):
        if i:
            time.sleep(PAUSE_SECONDS)
        try:
            data = _download(url)
        except RequestBlocked:
            sys.exit(f"YouTube is rate-limiting this IP. Stopped at {name}; rerun later.")

        digest = transcript_hash(data["segments"])
        locked = lock.get(name)
        if locked:
            if locked["transcript_sha256"] != digest:
                print(f"WARNING {name}: captions changed; recheck its questions")
            # Stats drift daily, so keep the ones the questions were written for
            data["metadata"] = locked["metadata"]
        else:
            lock[name] = {"transcript_sha256": digest, "metadata": data["metadata"]}

        (FIXTURES / f"{name}.json").write_text(
            json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        LOCK.write_text(
            json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"saved {name}: {len(data['segments'])} segments", flush=True)


if __name__ == "__main__":
    main()
