"""Scoring that needs no LLM. Pure functions."""

from __future__ import annotations

import random
import re
import unicodedata

from evals.dataset import Evidence

# A chunk counts as finding the evidence if it holds at least this much of it
MIN_COVERAGE = 0.5

_MARKER = re.compile(r"«([^»]*)»")
_CHUNK_MARKER = re.compile(r"\s*Video\s+([AB])\s*\|\s*Chunk\s+(\d+)\s*(?:\|.*)?", re.S)
_METADATA_MARKER = re.compile(r"\s*Video\s+[AB]\s*\|\s*Metadata\s*", re.I)


def covers(chunk: dict, evidence: Evidence) -> bool:
    overlap = min(chunk["end_time"], evidence.end) - max(
        chunk["start_time"], evidence.start
    )
    return overlap >= MIN_COVERAGE * (evidence.end - evidence.start)


def rank_of(chunks: list[dict], evidence: Evidence) -> int | None:
    """1-based position of the first covering chunk among its own video's results."""
    same_video = [c for c in chunks if c["video_id"] == evidence.video]
    for rank, chunk in enumerate(same_video, start=1):
        if covers(chunk, evidence):
            return rank
    return None


def recall_at(chunks: list[dict], evidence: list[Evidence], k: int) -> float:
    """Share of evidence found in the top k results of its video."""
    ranks = [rank_of(chunks, e) for e in evidence]
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def reciprocal_rank(chunks: list[dict], evidence: list[Evidence]) -> float:
    ranks = [rank_of(chunks, e) for e in evidence]
    return sum(1 / r for r in ranks if r) / len(ranks)


def normalise(text: str) -> str:
    """Folds unicode variants and dashes, and removes thousands separators."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"(?<=\d)[,\s](?=\d{3}(?!\d))", "", text)
    return re.sub(r"\s+", " ", text)


def values_correct(answer: str, values: list[list[str]]) -> float:
    """Share of expected stats stated; each has one or more accepted spellings."""
    text = normalise(answer)

    def stated(value: str) -> bool:
        pattern = rf"(?<![\w.]){re.escape(normalise(value))}(?!\w|\.\d)"
        return re.search(pattern, text) is not None

    return sum(any(stated(v) for v in options) for options in values) / len(values)


def citation_markers(answer: str, supplied: list[dict]) -> dict[str, int]:
    """
    valid:   names a transcript chunk that was in the context
    invalid: names one that wasn't, or can't be read
    Markers for stats ("Video A | Metadata") are neither.
    """
    known = {(c["video_id"], c["chunk_index"]) for c in supplied}
    counts = {"valid": 0, "invalid": 0}
    for marker in _MARKER.findall(answer):
        if _METADATA_MARKER.fullmatch(marker):
            continue
        m = _CHUNK_MARKER.fullmatch(marker)
        ok = m is not None and (m.group(1), int(m.group(2))) in known
        counts["valid" if ok else "invalid"] += 1
    return counts


def mean_ci(values: list[float], samples: int = 2000) -> tuple[float, float, float]:
    """Mean with a 95% bootstrap confidence interval (seeded, so repeatable)."""
    n = len(values)
    mean = sum(values) / n
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(samples))
    return mean, means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]
