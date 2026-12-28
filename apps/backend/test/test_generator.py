"""Unit tests for the generator node (Groq mocked)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.rag.nodes import generator


async def _tokens(*texts):
    for text in texts:
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
        )


async def _user_message_sent(state) -> str:
    create = AsyncMock(return_value=_tokens("ok"))
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    with patch.object(generator, "_client", client):
        events = [e async for e in generator.stream_response(state)]
    assert events[-1]["type"] == "done"
    return create.call_args.kwargs["messages"][-1]["content"]


@pytest.mark.anyio
async def test_question_reaches_the_llm():
    message = await _user_message_sent(
        {"query": "Which hook is stronger?", "assembled_context": "CONTEXT"}
    )
    assert message.startswith("CONTEXT")
    assert message.endswith("[CURRENT QUESTION]\nWhich hook is stronger?")


@pytest.mark.anyio
async def test_resolved_question_is_added_when_different():
    message = await _user_message_sent(
        {
            "query": "What about its hashtags?",
            "resolved_query": "What are Video A's hashtags?",
            "assembled_context": "CONTEXT",
        }
    )
    assert "What about its hashtags?" in message
    assert "Interpreted as: What are Video A's hashtags?" in message


def test_citations_with_and_without_time_range():
    chunks = [
        {"video_id": "A", "chunk_index": 7, "text": "seven"},
        {"video_id": "B", "chunk_index": 0, "text": "zero"},
    ]
    response = (
        "x «Video A | Chunk 7 | 2:16–2:41» y «Video B | Chunk\u202f0» "
        "z «Video A | Chunk 7» «Video B | Metadata» «Video A | Chunk 99»"
    )
    citations = generator._extract_citations(response, chunks)
    assert [(c["video_id"], c["chunk_index"]) for c in citations] == [("A", 7), ("B", 0)]
