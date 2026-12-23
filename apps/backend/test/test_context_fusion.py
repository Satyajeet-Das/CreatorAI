"""Unit tests for metadata formatting in the LLM context."""

from app.rag.nodes.context_fusion import context_fusion_node


def _context(**metadata) -> str:
    return context_fusion_node({"metadata_context": {"A": metadata}})[
        "assembled_context"
    ]


def test_missing_metrics_are_unknown():
    context = _context(
        views=None, likes=100, comments=0, follower_count=None, engagement_rate=None
    )
    assert "Views:           unknown" in context
    assert "Follower count:  unknown" in context
    assert "Engagement rate: unknown" in context
    assert "Likes:           100" in context
    assert "Comments:        0" in context


def test_known_engagement_rate_is_formatted():
    assert "Engagement rate: 2.4000%" in _context(engagement_rate=2.4)
