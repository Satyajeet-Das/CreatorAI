"""
rag/nodes/context_fusion.py
----------------------------
Node 4: Context Fusion

Assembles the final LLM prompt context from:
  - Structured metadata block (both videos)
  - Retrieved transcript chunks (ranked, token-budgeted)
  - Memory: recent history + summary
  - Citation markers embedded in each chunk block

This node enforces the token budget. It ranks chunks by score,
includes as many as fit within MAX_CONTEXT_TOKENS, and discards the rest.

Why a dedicated fusion node?
  Keeping assembly logic here — not in the generator — means the generator
  only sees a clean, ready-to-use context string. It never manipulates
  chunks directly. This makes the generator testable in isolation.

Citation format injected per chunk:
  [Video A | Chunk 12 | 0:45–1:05]
  "...chunk text here..."

The generator is prompted to reference these markers inline as «Video A | Chunk 12»
which the citation parser then extracts into structured CitationObject JSON.
"""

from __future__ import annotations

import tiktoken

from app.rag.state import GraphState, RetrievedChunk

MAX_CONTEXT_TOKENS = 10_000    # leaves ~6k for system prompt + response
MIN_SCORE_THRESHOLD = 0.0      # keep all RRF-returned chunks (already filtered)
ENCODER = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(ENCODER.encode(text))


def context_fusion_node(state: GraphState) -> dict:
    """
    Synchronous node — pure assembly, no I/O.
    Returns: { assembled_context, cited_chunks }
    """
    metadata = state.get("metadata_context", {})
    chunks = state.get("retrieved_chunks", [])
    history = state.get("chat_history", [])
    summary = state.get("memory_summary", "")

    parts: list[str] = []
    token_budget = MAX_CONTEXT_TOKENS

    # ── 1. Memory summary ────────────────────────────────────────────────────
    if summary:
        summary_block = f"[CONVERSATION SUMMARY]\n{summary}"
        parts.append(summary_block)
        token_budget -= _count_tokens(summary_block)

    # ── 2. Recent chat history ───────────────────────────────────────────────
    if history:
        history_lines = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history
        )
        history_block = f"[RECENT CONVERSATION]\n{history_lines}"
        parts.append(history_block)
        token_budget -= _count_tokens(history_block)

    # ── 3. Metadata block ────────────────────────────────────────────────────
    meta_block = _format_metadata(metadata)
    parts.append(meta_block)
    token_budget -= _count_tokens(meta_block)

    # ── 4. Transcript chunks — ranked by score, token-budgeted ───────────────
    # Sort by score descending, interleave A and B for fair representation
    chunks_a = sorted([c for c in chunks if c["video_id"] == "A"],
                      key=lambda x: x["score"], reverse=True)
    chunks_b = sorted([c for c in chunks if c["video_id"] == "B"],
                      key=lambda x: x["score"], reverse=True)

    included: list[RetrievedChunk] = []
    # Interleave: A, B, A, B, ... up to budget
    for a, b in zip(chunks_a, chunks_b):
        for chunk in (a, b):
            block = _format_chunk(chunk)
            cost = _count_tokens(block)
            if cost <= token_budget:
                parts.append(block)
                included.append(chunk)
                token_budget -= cost

    # Include any remaining A or B chunks if the lists are uneven
    for chunk in (*chunks_a[len(chunks_b):], *chunks_b[len(chunks_a):]):
        block = _format_chunk(chunk)
        cost = _count_tokens(block)
        if cost <= token_budget:
            parts.append(block)
            included.append(chunk)
            token_budget -= cost

    assembled = "\n\n".join(parts)

    return {
        "assembled_context": assembled,
        "cited_chunks": included,
    }


def _format_count(value: int | None) -> str:
    """None means the platform did not report it, which is not the same as 0."""
    return f"{value:,}" if value is not None else "unknown"


def _format_metadata(metadata: dict) -> str:
    if not metadata:
        return "[METADATA]\nNo metadata available."

    lines = ["[VIDEO METADATA]"]
    for label in ("A", "B"):
        m = metadata.get(label)
        if not m:
            continue
        er = m.get("engagement_rate")
        er_str = f"{er:.4f}%" if er is not None else "unknown"
        dur = m.get("duration_seconds", 0)
        dur_str = f"{dur // 60}m {dur % 60}s" if dur else "unknown"
        hashtags = ", ".join(m.get("hashtags", [])[:10]) or "none"

        lines.append(f"""
Video {label}:
  Creator:         {m.get("creator", "unknown")}
  Follower count:  {_format_count(m.get("follower_count"))}
  Views:           {_format_count(m.get("views"))}
  Likes:           {_format_count(m.get("likes"))}
  Comments:        {_format_count(m.get("comments"))}
  Engagement rate: {er_str}
  Upload date:     {m.get("upload_date", "unknown")}
  Duration:        {dur_str}
  Hashtags:        {hashtags}
  Platform:        {m.get("platform", "unknown")}""")

    return "\n".join(lines)


def _format_chunk(chunk: RetrievedChunk) -> str:
    """
    Formats a chunk with its citation marker.
    The generator is instructed to reference these markers inline.
    """
    return (
        f"[{chunk['citation_label']}]\n"
        f"{chunk['text']}"
    )