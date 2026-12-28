"""
embedder.py
-----------
Generates dense embeddings for transcript chunks.
Also builds a BM25 sparse index per video for hybrid retrieval.

Strategy:
  - Dense: local model chosen by EMBEDDING_MODEL (core/embeddings.py)
  - Sparse: BM25 over the video's own chunks
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.core.embeddings import embed_documents
from app.core.sparse import tokenise
from app.ingestion.extracter import TranscriptChunkRaw

@dataclass
class EmbeddedChunk:
    chunk: TranscriptChunkRaw
    dense_vector: list[float]
    content_hash: str  # sha256 of chunk.text


@dataclass
class EmbedBatchResult:
    embedded_chunks: list[EmbeddedChunk]
    bm25_index: BM25Okapi  # for sparse hybrid retrieval


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


async def embed_chunks(chunks: list[TranscriptChunkRaw]) -> EmbedBatchResult:
    """
    Embed all chunks for one video. Returns dense vectors + BM25 index.
    """
    dense_vectors = embed_documents([c.text for c in chunks])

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
