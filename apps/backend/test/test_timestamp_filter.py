"""Unit tests for the timestamp filter (Qdrant and Postgres mocked)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.rag.nodes import timestamp_filter as tf
from app.rag.nodes.timestamp_filter import TimeWindow, _parse_time_window


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Compare the first 5 seconds", TimeWindow(0, 5)),
        ("the first 2 minutes of Video A", TimeWindow(0, 120)),
        ("What happens at 2:30?", TimeWindow(140, 160)),
        ("What is said at 30s?", TimeWindow(20, 40)),
        ("What does B say at the 2-minute mark?", TimeWindow(110, 130)),
        ("the 90 second mark", TimeWindow(80, 100)),
        ("at 1:02:30", TimeWindow(3740, 3760)),
        ("at 0:05", TimeWindow(0, 15)),
        ("between 1:00 and 2:00", TimeWindow(60, 120)),
        ("from 1:00-2:00", TimeWindow(60, 120)),
        ("Compare the hooks", TimeWindow(0, 15)),
        ("Describe the intro", TimeWindow(0, 15)),
        ("the opening of Video B", TimeWindow(0, 15)),
        ("Describe the outro", TimeWindow(30, from_end=True)),
        ("How does the ending work?", TimeWindow(30, from_end=True)),
        ("the last 20 seconds", TimeWindow(20, from_end=True)),
        ("Which video is funnier?", None),
        ("When was it started?", None),
    ],
)
def test_parse_time_window(query, expected):
    assert _parse_time_window(query) == expected


class FakeQdrant:
    """Applies the range filters to in-memory chunks, in reverse time order."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.close = AsyncMock()

    async def scroll(self, *, scroll_filter, **_):
        def matches(payload):
            for cond in scroll_filter.must:
                value = payload[cond.key]
                if cond.match and value != cond.match.value:
                    return False
                if cond.range:
                    if cond.range.gt is not None and not value > cond.range.gt:
                        return False
                    if cond.range.lt is not None and not value < cond.range.lt:
                        return False
            return True

        points = [
            SimpleNamespace(id=c["chunk_index"], payload=c)
            for c in reversed(self.chunks)
            if matches(c)
        ]
        return points, None


def _chunks(count, length=20):
    return [
        {
            "session_id": "s",
            "video_id": "A",
            "chunk_index": i,
            "start_time": i * length,
            "end_time": (i + 1) * length,
            "text": f"chunk {i}",
        }
        for i in range(count)
    ]


async def _indexes(query, chunks, duration=None):
    meta = {"A": {"duration_seconds": duration}} if duration else {}
    with (
        patch.object(tf, "AsyncQdrantClient", return_value=FakeQdrant(chunks)),
        patch.object(tf, "async_session_factory", MagicMock()),
        patch.object(tf, "_fetch_both_videos", AsyncMock(return_value=meta)),
    ):
        state = await tf.timestamp_filter_node(
            {"session_id": "s", "resolved_query": query}
        )
    return [c["chunk_index"] for c in state["retrieved_chunks"]]


@pytest.mark.anyio
async def test_point_in_time_returns_only_overlapping_chunks():
    # 140–160 s is exactly chunk 7
    assert await _indexes("at 2:30", _chunks(20)) == [7]


@pytest.mark.anyio
async def test_sorted_by_time_before_cap():
    assert await _indexes("first 10 minutes", _chunks(20)) == list(range(8))


@pytest.mark.anyio
async def test_outro_uses_duration():
    assert await _indexes("the outro", _chunks(10), duration=200) == [8, 9]


@pytest.mark.anyio
async def test_outro_without_duration_uses_last_chunk():
    assert await _indexes("the outro", _chunks(10)) == [8, 9]


@pytest.mark.anyio
async def test_falls_back_to_hybrid_without_a_time():
    result = {"retrieved_chunks": [], "metadata_context": {}}
    with patch.object(
        tf, "hybrid_retriever_node", AsyncMock(return_value=result)
    ) as hybrid:
        state = {"session_id": "s", "resolved_query": "Which is funnier?"}
        assert await tf.timestamp_filter_node(state) is result
    hybrid.assert_awaited_once_with(state)
