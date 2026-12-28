"""
embedder.py
-----------
Generates dense embeddings for transcript chunks.
Also builds a BM25 sparse index per video for hybrid retrieval.

Strategy:
  - Primary: BGE-M3 local model (1024 dims)
  - Batched: up to 100 chunks per API call
  - Cached: content hash → skip re-embedding identical videos
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.sparse import tokenise
from app.ingestion.extracter import TranscriptChunkRaw

EmbeddingBackend = Literal["bge"]

OPENAI_MODEL = "text-embedding-3-large"
OPENAI_DIMS = 3072
BGE_DIMS = 1024
BATCH_SIZE = 100

_BGE_MODEL = None


def dense_vector_size() -> int:
    """Vector dimension for the configured embedding backend."""
    return BGE_DIMS  # BGE-M3 always uses 1024 dimensions


@dataclass
class EmbeddedChunk:
    chunk: TranscriptChunkRaw
    dense_vector: list[float]  # BGE_DIMS (1024) floats
    content_hash: str  # sha256 of chunk.text


@dataclass
class EmbedBatchResult:
    embedded_chunks: list[EmbeddedChunk]
    bm25_index: BM25Okapi  # for sparse hybrid retrieval


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


async def embed_chunks(
    chunks: list[TranscriptChunkRaw],
    backend: EmbeddingBackend | None = None,
) -> EmbedBatchResult:
    """
    Embed all chunks for one video. Returns dense vectors + BM25 index.
    Uses BGE-M3 local model.
    """
    dense_vectors = _embed_bge_local(chunks)

    embedded = [
        EmbeddedChunk(
            chunk=c,
            dense_vector=v,
            content_hash=_content_hash(c.text),
        )
        for c, v in zip(chunks, dense_vectors)
    ]

    # Build BM25 from tokenised chunk texts
    tokenised = [tokenise(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenised)

    return EmbedBatchResult(embedded_chunks=embedded, bm25_index=bm25)


def _embed_bge_local(chunks: list[TranscriptChunkRaw]) -> list[list[float]]:
    """
    Local BGE-M3 via sentence-transformers (1024-dim vectors).
    Loads model once per process.
    """
    global _BGE_MODEL
    from sentence_transformers import SentenceTransformer

    if _BGE_MODEL is None:
        _BGE_MODEL = SentenceTransformer("BAAI/bge-m3")

    texts = [c.text for c in chunks]
    embeddings = _BGE_MODEL.encode(texts, normalize_embeddings=True, batch_size=32)
    return embeddings.tolist()
