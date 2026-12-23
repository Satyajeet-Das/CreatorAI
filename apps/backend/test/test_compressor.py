"""Unit tests for memory compression (Groq and Postgres mocked)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.memory import compressor


def _messages(count):
    return [SimpleNamespace(role="user", content=f"m{i}") for i in range(count)]


async def _compress(messages, previous=None, replies=("new summary",)):
    """Runs compression; returns (saved [(summary, index)], prompts sent)."""

    async def get_batch(_db, _session, offset):
        return messages[offset : offset + compressor.BATCH_MESSAGES]

    create = AsyncMock(
        side_effect=[
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=r))]
            )
            for r in replies
        ]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    save = AsyncMock()
    with (
        patch.object(compressor, "async_session_factory", MagicMock()),
        patch.object(compressor, "_get_last_summary", AsyncMock(return_value=previous)),
        patch.object(compressor, "_get_batch", get_batch),
        patch.object(compressor, "_save_summary", save),
        patch.object(compressor, "_client", client),
    ):
        await compressor.compress_session("s")
    prompts = [c.kwargs["messages"][-1]["content"] for c in create.call_args_list]
    return [c.args[2:] for c in save.call_args_list], prompts


@pytest.mark.anyio
async def test_index_accumulates_and_previous_summary_is_folded_in():
    previous = SimpleNamespace(summary="old facts", last_turn_index=20)
    saved, prompts = await _compress(_messages(40), previous)

    assert saved == [("new summary", 40)]
    assert "old facts" in prompts[0]
    assert "m20" in prompts[0]
    assert "m19" not in prompts[0]


@pytest.mark.anyio
async def test_catches_up_on_missed_batches():
    saved, prompts = await _compress(_messages(45), replies=("one", "two"))
    assert saved == [("one", 20), ("two", 40)]
    assert "one" in prompts[1]


@pytest.mark.anyio
async def test_partial_batch_waits():
    saved, prompts = await _compress(_messages(19))
    assert saved == [] and prompts == []


@pytest.mark.anyio
async def test_empty_summary_is_not_saved():
    saved, _ = await _compress(_messages(20), replies=("  ",))
    assert saved == []
