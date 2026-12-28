"""
extractor.py
------------
Downloads video audio via yt-dlp and transcribes with faster-whisper.
Falls back to youtube-transcript-api for YouTube videos that have
manual captions — avoids GPU transcription when not needed.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp
from faster_whisper import WhisperModel
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound

from app.core.config import settings
from app.core.sparse import tokenise


class EmptyTranscriptError(ValueError):
    """The video has no recognisable speech, so there is nothing to index."""


@dataclass
class TranscriptChunkRaw:
    text: str
    start: float       # seconds
    end: float         # seconds
    chunk_index: int


@dataclass
class ExtractionResult:
    chunks: list[TranscriptChunkRaw]
    platform: str           # "youtube" | "instagram"
    raw_text: str           # full transcript for S3 backup
    video_id_external: str  # platform-native video ID


# Singleton: load model once per worker process
_whisper_model: WhisperModel | None = None


def _get_whisper() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(
            settings.WHISPER_MODEL_SIZE,  # e.g. "large-v3"
            device=settings.WHISPER_DEVICE,  # "cuda" | "cpu"
            compute_type=settings.WHISPER_COMPUTE_TYPE,  # "float16" | "int8"
        )
    return _whisper_model


def _extract_youtube_id(url: str) -> str | None:
    import re
    patterns = [
        r"(?:v=|youtu\.be/|/shorts/|/live/|/embed/)([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


def _detect_platform(url: str) -> str:
    """
    Checks the real hostname: the URL is handed to yt-dlp, which would fetch
    any address, so a "youtube.com" elsewhere in the URL must not pass.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()

    def is_host(domain: str) -> bool:
        return host == domain or host.endswith(f".{domain}")

    if parsed.scheme in ("http", "https"):
        if is_host("youtube.com") or is_host("youtu.be"):
            return "youtube"
        if is_host("instagram.com"):
            return "instagram"
    raise ValueError(f"Unsupported platform for URL: {url}")


def _chunk_transcript(
    segments: list[dict],  # each: {"text", "start", "end"}
    window_seconds: float = 25.0,
    overlap_seconds: float = 5.0,
    max_tokens: int = 450,
) -> list[TranscriptChunkRaw]:
    """
    Timestamp-aware sliding window chunker.
    Groups raw whisper/caption segments into windows of ~window_seconds,
    with overlap_seconds of overlap between adjacent chunks.
    Respects max_tokens per chunk (approx: 1 token ≈ 4 chars).
    """
    chunks: list[TranscriptChunkRaw] = []
    current_texts: list[str] = []
    current_start: float = 0.0
    current_end: float = 0.0
    current_chars: int = 0
    chunk_index: int = 0

    def flush(start: float, end: float, texts: list[str]) -> None:
        nonlocal chunk_index
        text = " ".join(texts).strip()
        if text:
            chunks.append(TranscriptChunkRaw(
                text=text,
                start=start,
                end=end,
                chunk_index=chunk_index,
            ))
            chunk_index += 1

    overlap_buffer: list[dict] = []

    for seg in segments:
        seg_text = seg["text"].strip()
        seg_chars = len(seg_text)
        seg_start = seg["start"]
        seg_end = seg["end"]

        # Start new chunk from overlap buffer
        if not current_texts and overlap_buffer:
            for ob in overlap_buffer:
                current_texts.append(ob["text"])
                current_chars += len(ob["text"])
            current_start = overlap_buffer[0]["start"]
            current_end = overlap_buffer[-1]["end"]

        if not current_texts:
            current_start = seg_start

        span = seg_end - current_start
        over_tokens = (current_chars + seg_chars) // 4 > max_tokens

        if span > window_seconds or over_tokens:
            flush(current_start, current_end, current_texts)
            # Build overlap buffer: last overlap_seconds worth of segments
            overlap_buffer = [
                s for s in segments
                if s["start"] >= current_end - overlap_seconds
                and s["end"] <= current_end
            ]
            current_texts = []
            current_chars = 0
            current_start = seg_start
            # Re-seed from overlap
            for ob in overlap_buffer:
                current_texts.append(ob["text"])
                current_chars += len(ob["text"])
            current_start = overlap_buffer[0]["start"] if overlap_buffer else seg_start

        current_texts.append(seg_text)
        current_chars += seg_chars
        current_end = seg_end

    if current_texts:
        flush(current_start, current_end, current_texts)

    return chunks


def _fetch_youtube_captions(video_id: str) -> list[dict]:
    fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
    return fetched.to_raw_data()


def extract_transcript(url: str) -> ExtractionResult:
    """
    Returns the chunked transcript for a video.
    Raises EmptyTranscriptError if it contains no words.
    """
    result = _extract(url)
    if not any(tokenise(c.text) for c in result.chunks):
        raise EmptyTranscriptError("No speech was found in this video.")
    return result


def _extract(url: str) -> ExtractionResult:
    """
    Tries caption API first for YouTube,
    falls back to yt-dlp + Whisper for Instagram or unavailable captions.
    """
    platform = _detect_platform(url)
    yt_id = _extract_youtube_id(url) if platform == "youtube" else None

    # --- Fast path: YouTube manual captions ---
    if yt_id:
        try:
            transcript_list = _fetch_youtube_captions(yt_id)
            # caption API returns: [{"text", "start", "duration"}, ...]
            segments = [
                {
                    "text": t["text"],
                    "start": t["start"],
                    "end": t["start"] + t["duration"],
                }
                for t in transcript_list
            ]
            chunks = _chunk_transcript(segments)
            raw_text = " ".join(s["text"] for s in segments)
            return ExtractionResult(
                chunks=chunks,
                platform=platform,
                raw_text=raw_text,
                video_id_external=yt_id,
            )
        except (TranscriptsDisabled, NoTranscriptFound):
            pass  # fall through to Whisper

    # --- Slow path: yt-dlp + Whisper ---
    with tempfile.TemporaryDirectory() as tmp_dir:
        audio_path = _download_audio(url, tmp_dir)
        segments = _transcribe_with_whisper(audio_path)

    external_id = yt_id or _extract_instagram_id(url) or url
    chunks = _chunk_transcript(segments)
    raw_text = " ".join(s["text"] for s in segments)

    return ExtractionResult(
        chunks=chunks,
        platform=platform,
        raw_text=raw_text,
        video_id_external=external_id,
    )


def _download_audio(url: str, output_dir: str) -> Path:
    out_tmpl = str(Path(output_dir) / "audio.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_tmpl,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "0",
        }],
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    wav_path = Path(output_dir) / "audio.wav"
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio download failed for {url}")
    return wav_path


def _transcribe_with_whisper(audio_path: Path) -> list[dict]:
    model = _get_whisper()
    segs, _info = model.transcribe(
        str(audio_path),
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,  # removes silence — reduces hallucinations
    )
    return [
        {
            "text": seg.text.strip(),
            "start": seg.start,
            "end": seg.end,
        }
        for seg in segs
        if seg.text.strip()
    ]


def _extract_instagram_id(url: str) -> str | None:
    import re
    m = re.search(r"/reel(?:s)?/([A-Za-z0-9_-]+)", url)
    return m.group(1) if m else None