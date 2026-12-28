"""Unit tests for the recording Groq client."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evals.groq_client import RecordingClient

REQUEST = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def _client():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="fresh"))],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
    )
    create = AsyncMock(return_value=response)
    inner = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return RecordingClient(inner), create


@pytest.mark.anyio
async def test_identical_call_is_replayed():
    client, create = _client()
    client.start_case(replay={**REQUEST, "output": "saved", "seconds": 1})
    response = await client.chat.completions.create(**REQUEST, temperature=0)
    assert response.choices[0].message.content == "saved"
    assert client.calls[0]["output"] == "saved"
    create.assert_not_called()


@pytest.mark.anyio
async def test_different_call_is_not_replayed():
    client, create = _client()
    client.start_case(replay={"model": "m", "messages": [], "output": "saved"})
    response = await client.chat.completions.create(**REQUEST)
    assert response.choices[0].message.content == "fresh"
    assert client.calls[0]["prompt_tokens"] == 3
    create.assert_awaited_once()
