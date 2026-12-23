"""Unit tests for the SSE chat stream (graph, LLM and Postgres mocked)."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.api.routes import chat

ANSWER = [
    {"type": "token", "data": "Hi"},
    {"type": "citations", "data": []},
    {"type": "done", "data": None},
]


async def _run(events, *, graph_error=None, save_error=None, compress_error=None):
    log = []

    async def fake_stream(_state):
        for event in events:
            yield event

    async def fake_persist(*_args):
        log.append("saved")
        if save_error:
            raise save_error
        return 10

    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={}, side_effect=graph_error)
    with (
        patch.object(chat, "compiled_graph", graph),
        patch.object(chat, "stream_response", fake_stream),
        patch.object(chat, "async_session_factory", MagicMock()),
        patch.object(chat, "_persist_turn", fake_persist),
        patch.object(chat, "maybe_compress", AsyncMock(side_effect=compress_error)),
    ):
        payloads = []
        async for line in chat._generate_stream("s", "q"):
            payload = json.loads(line.removeprefix("data: "))
            payloads.append(payload)
            log.append(payload["type"])
    return log, payloads


@pytest.mark.anyio
async def test_done_is_sent_after_saving():
    log, _ = await _run(ANSWER)
    assert log == ["token", "citations", "saved", "done"]


@pytest.mark.anyio
async def test_generation_error_is_sent_and_not_saved():
    log, payloads = await _run([{"type": "error", "data": "secret detail"}])
    assert log == ["error"]
    assert "secret detail" not in payloads[0]["data"]


@pytest.mark.anyio
async def test_graph_error_is_sent_and_not_saved():
    log, payloads = await _run(ANSWER, graph_error=RuntimeError("secret detail"))
    assert log == ["error"]
    assert "secret detail" not in payloads[0]["data"]


@pytest.mark.anyio
async def test_save_failure_sends_error_instead_of_done():
    log, _ = await _run(ANSWER, save_error=RuntimeError("db down"))
    assert log == ["token", "citations", "saved", "error"]


@pytest.mark.anyio
async def test_compression_failure_does_not_break_the_reply():
    log, _ = await _run(ANSWER, compress_error=RuntimeError("groq down"))
    assert log[-1] == "done"
