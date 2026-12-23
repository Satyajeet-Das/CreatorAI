"""
core/sparse.py
--------------
Tokenising and token IDs for sparse (keyword) vectors.

Ingestion (Celery worker) and retrieval (API) run in different processes and
must agree on both. Python's built-in hash() is randomised per process, so
token IDs use CRC32 instead.
"""

from __future__ import annotations

import math
import re
import zlib

_TOKEN_RE = re.compile(r"\w+")


def tokenise(text: str) -> list[str]:
    """Lowercase word tokens, without punctuation."""
    return _TOKEN_RE.findall(text.lower())


def token_id(token: str) -> int:
    """Stable unsigned 32-bit ID, valid as a Qdrant sparse index."""
    return zlib.crc32(token.encode("utf-8"))


def idf(total_docs: int, docs_with_token: int) -> float:
    """BM25 inverse document frequency; always positive, unlike BM25Okapi's."""
    return math.log(
        1 + (total_docs - docs_with_token + 0.5) / (docs_with_token + 0.5)
    )


def query_sparse_vector(query: str) -> dict[str, list]:
    """Each unique query token gets weight 1.0; BM25 weights are on the chunks."""
    ids = sorted({token_id(t) for t in tokenise(query)})
    return {"indices": ids, "values": [1.0] * len(ids)}
