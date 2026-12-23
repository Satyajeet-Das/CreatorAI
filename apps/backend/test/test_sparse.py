"""Unit tests for sparse vectors shared by ingestion and retrieval."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.sparse import query_sparse_vector, token_id, tokenise
from app.ingestion.extracter import TranscriptChunkRaw
from app.ingestion.uploader import upload_to_qdrant
from test.conftest import embed_result, sample_metadata

BACKEND = Path(__file__).resolve().parent.parent


def _ids_in_new_process(seed: str) -> str:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from app.core.sparse import query_sparse_vector as q;"
            "print(q('engagement hook')['indices'])",
        ],
        cwd=BACKEND,
        env={**os.environ, "PYTHONHASHSEED": seed},
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_token_ids_match_across_processes():
    assert _ids_in_new_process("1") == _ids_in_new_process("2")


def test_punctuation_and_case_are_ignored():
    assert tokenise("Hook? the HOOK!") == ["hook", "the", "hook"]


def test_query_without_words_is_empty():
    assert query_sparse_vector("?!") == {"indices": [], "values": []}


@pytest.mark.anyio
@pytest.mark.parametrize("texts", [["only chunk"], ["hook one", "hook two"]])
async def test_uploaded_weights_are_positive_and_match_query_ids(texts):
    chunks = [
        TranscriptChunkRaw(text=t, start=i, end=i + 1, chunk_index=i)
        for i, t in enumerate(texts)
    ]
    client = AsyncMock()
    client.get_collections.return_value = MagicMock(collections=[])

    await upload_to_qdrant(client, embed_result(chunks), sample_metadata(), "s", "A")

    points = client.upsert.call_args.kwargs["points"]
    for text, point in zip(texts, points):
        sparse = point.vector["sparse"]
        assert set(sparse.indices) == {token_id(t) for t in tokenise(text)}
        assert all(v > 0 for v in sparse.values)
