"""
uploader.py
-----------
Writes ingestion results to all storage layers:
  1. Qdrant  — dense + sparse vectors with payload
  2. S3/R2   — raw transcript JSON backup
  3. Postgres — video + metadata rows (via passed-in session)

Qdrant payload per chunk:
{
    "session_id": "sess_abc",
    "video_id": "A" | "B",         # <-- required by spec
    "video_url": "https://...",
    "chunk_index": 12,
    "start_time": 45.2,
    "end_time": 60.8,
    "text": "...",
    "token_count": 87,
    "platform": "youtube",
    "creator": "@handle",
    "upload_date": "2024-11-15",
    "content_hash": "sha256...",
}
"""

from __future__ import annotations

import json
import uuid
from typing import Literal

import boto3
from botocore.exceptions import ClientError
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
)

from app.core.config import settings
from app.ingestion.embedder import EmbedBatchResult, dense_vector_size
from app.ingestion.metadata import VideoMetadata


VideoLabel = Literal["A", "B"]

COLLECTION_NAME = "video_chunks"


async def ensure_collection(client: AsyncQdrantClient) -> None:
    """Create collection if it doesn't exist. Idempotent."""
    collections = await client.get_collections()
    names = [c.name for c in collections.collections]

    if COLLECTION_NAME not in names:
        await client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": VectorParams(
                    size=dense_vector_size(),
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                )
            },
        )


async def upload_to_qdrant(
    client: AsyncQdrantClient,
    embed_result: EmbedBatchResult,
    metadata: VideoMetadata,
    session_id: str,
    video_label: VideoLabel,
) -> list[str]:
    """
    Upserts all embedded chunks into Qdrant.
    Returns list of point UUIDs for reference.
    """
    await ensure_collection(client)

    # Build BM25 sparse vectors for each chunk
    all_texts = [ec.chunk.text.lower().split() for ec in embed_result.embedded_chunks]
    bm25 = embed_result.bm25_index

    points: list[PointStruct] = []
    point_ids: list[str] = []

    for doc_idx, ec in enumerate(embed_result.embedded_chunks):
        point_id = str(uuid.uuid4())
        point_ids.append(point_id)

        # BM25 scores for this chunk's tokens against the whole corpus
        chunk_tokens = ec.chunk.text.lower().split()
        token_scores_dict = {}
        doc_freq = bm25.doc_freqs[doc_idx]
        doc_len = bm25.doc_len[doc_idx]
        for t in set(chunk_tokens):
            tf = doc_freq.get(t, 0)
            idf = bm25.idf.get(t, 0)
            score = idf * (tf * (bm25.k1 + 1) / (tf + bm25.k1 * (1 - bm25.b + bm25.b * doc_len / bm25.avgdl)))
            h = hash(t) % 30000
            token_scores_dict[h] = token_scores_dict.get(h, 0.0) + float(score)

        token_ids = list(token_scores_dict.keys())
        token_scores = list(token_scores_dict.values())

        points.append(PointStruct(
            id=point_id,
            vector={
                "dense": ec.dense_vector,
                "sparse": SparseVector(
                    indices=token_ids,
                    values=token_scores,
                ),
            },
            payload={
                "session_id": session_id,
                "video_id": video_label,           # "A" or "B"
                "video_url": str(metadata.__dict__.get("url", "")),
                "platform": metadata.platform,
                "creator": metadata.creator,
                "upload_date": metadata.upload_date,
                "chunk_index": ec.chunk.chunk_index,
                "start_time": ec.chunk.start,
                "end_time": ec.chunk.end,
                "text": ec.chunk.text,
                "token_count": len(ec.chunk.text.split()),
                "content_hash": ec.content_hash,
            },
        ))

    # Upsert in batches of 100
    for i in range(0, len(points), 100):
        await client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i : i + 100],
            wait=True,
        )

    return point_ids


def ensure_s3_bucket() -> None:
    """Create the transcript bucket if it does not exist (idempotent for MinIO)."""
    s3 = boto3.client(
        "s3",
        endpoint_url=settings.S3_ENDPOINT_URL,
        aws_access_key_id=settings.S3_ACCESS_KEY,
        aws_secret_access_key=settings.S3_SECRET_KEY,
    )
    try:
        s3.head_bucket(Bucket=settings.S3_BUCKET)
    except ClientError:
        s3.create_bucket(Bucket=settings.S3_BUCKET)


def upload_transcript_to_s3(
    raw_text: str,
    chunks: list[dict],
    session_id: str,
    video_label: VideoLabel,
) -> str:
    """
    Stores raw transcript + chunk metadata as JSON in S3/R2.
    Returns the S3 object key.
    """
    ensure_s3_bucket()
    s3 = boto3.client(
        "s3",
        endpoint_url=settings.S3_ENDPOINT_URL,
        aws_access_key_id=settings.S3_ACCESS_KEY,
        aws_secret_access_key=settings.S3_SECRET_KEY,
    )

    key = f"transcripts/{session_id}/video_{video_label}.json"
    payload = json.dumps({
        "session_id": session_id,
        "video_label": video_label,
        "raw_text": raw_text,
        "chunks": chunks,
    })

    s3.put_object(
        Bucket=settings.S3_BUCKET,
        Key=key,
        Body=payload.encode(),
        ContentType="application/json",
    )

    return key