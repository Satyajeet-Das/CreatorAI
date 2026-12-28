"""
Compute embeddings for the eval set ahead of time.

    EMBEDDING_MODEL=BAAI/bge-m3 python -m evals.vectors
    python -m evals.vectors --run baseline   # also the router's rewritten questions

BGE-M3 and Docker do not fit in memory together on a small laptop. With the
vectors cached, evals.run needs the model only for text it has not seen.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from app.core import embeddings
from app.core.config import settings
from app.ingestion.extracter import _chunk_transcript
from evals import dataset, store
from evals.fetch_fixtures import FIXTURES, VIDEOS

CACHE = Path(__file__).resolve().parent / "runs" / "vectors"
_encode = embeddings._encode  # the real one, before evals.run patches it


def _path(suffix: str) -> Path:
    return CACHE / f"{settings.EMBEDDING_MODEL.replace('/', '_')}{suffix}"


def _load() -> dict[str, list[float]]:
    path = _path(".npz")
    if not path.exists():
        return {}
    data = np.load(path)
    return dict(zip(data["texts"].tolist(), data["vectors"].tolist()))


_vectors: dict[str, list[float]] | None = None


def cached_encode(texts: list[str]) -> list[list[float]]:
    """Drop-in for embeddings._encode that uses the cache where it can."""
    global _vectors
    if _vectors is None:
        _vectors = _load()
    missing = [t for t in dict.fromkeys(texts) if t not in _vectors]
    if missing:
        _vectors.update(zip(missing, _encode(missing)))
    return [_vectors[t] for t in texts]


def _peak_memory_gb() -> float | None:
    if sys.platform != "win32":
        return None
    command = f"(Get-Process -Id {os.getpid()}).PeakPagedMemorySize64"
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True
    )
    return round(int(out.stdout) / 1024**3, 2)


def add_rewritten_questions(run: str) -> None:
    prefix = embeddings.current_model().query_prefix
    known = _load()
    wanted = [prefix + r["resolved_query"] for r in store.read(run, "router").values()]
    missing = [t for t in dict.fromkeys(wanted) if t not in known]
    if missing:
        known.update(zip(missing, _encode(missing)))
        np.savez(
            _path(".npz"), texts=np.array(list(known)), vectors=np.array(list(known.values()))
        )
    print(f"{len(missing)} new of {len(wanted)} questions embedded")


def main() -> None:
    chunks = [
        chunk.text
        for pair, labels in VIDEOS.items()
        for label in labels
        for chunk in _chunk_transcript(
            json.loads((FIXTURES / f"{pair}_{label}.json").read_text(encoding="utf-8"))[
                "segments"
            ]
        )
    ]
    prefix = embeddings.current_model().query_prefix
    queries = [prefix + c.standalone for c in dataset.load() if c.evidence]

    _encode(["warm up"])  # keep model loading out of the timings
    started = time.perf_counter()
    vectors = _encode(chunks)
    chunk_seconds = time.perf_counter() - started

    query_seconds = []
    for query in queries:  # one at a time, as the app does
        started = time.perf_counter()
        vectors += _encode([query])
        query_seconds.append(time.perf_counter() - started)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(_path(".npz"), texts=np.array(chunks + queries), vectors=np.array(vectors))
    stats = {
        "model": settings.EMBEDDING_MODEL,
        "chunks": len(chunks),
        "chunks_per_second": round(len(chunks) / chunk_seconds, 1),
        "query_ms_median": round(sorted(query_seconds)[len(queries) // 2] * 1000),
        "peak_memory_gb": _peak_memory_gb(),
    }
    _path(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="embed the questions as rewritten in this run")
    run_name = parser.parse_args().run
    if run_name:
        add_rewritten_questions(run_name)
    else:
        main()
