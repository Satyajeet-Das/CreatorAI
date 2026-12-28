"""
rag/nodes/generator.py
----------------------
Node 5: Generator

Streams LLM responses token-by-token using Groq's streaming API.
Parses citations from the response using the markers embedded in context.

Citation format in response:
  «Video A | Chunk 12» references a previously cited chunk from context_fusion.
  The generator is prompted to use these markers inline.
  We parse them post-generation into structured CitationObject JSON.

Streaming flow:
  1. Get assembled context from state
  2. Stream response tokens from Groq
  3. Collect full response
  4. Parse citations from full text
  5. Yield tokens and citations as separate SSE events
"""

from __future__ import annotations

import re

from groq import AsyncGroq

from app.rag.state import GraphState
from app.core.config import settings

_client = AsyncGroq(api_key=settings.GROQ_API_KEY)


async def stream_response(state: GraphState):
    """
    Streams LLM response tokens and emits citations.
    Yields events: {"type": "token", "data": "..."}
                   {"type": "citations", "data": [...]}
                   {"type": "done", "data": null}
    """
    cited_chunks = state.get("cited_chunks", [])

    # Build messages for LLM
    system_prompt = _build_system_prompt(cited_chunks)
    user_message = _build_user_message(state)

    # Stream from Groq
    full_response = ""
    try:
        stream = await _client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            max_tokens=2500,  # includes reasoning tokens
            stream=True,
        )

        async for chunk in stream:
            text = getattr(chunk.choices[0].delta, "content", None) or ""
            if text:
                full_response += text
                yield {"type": "token", "data": text}
    except Exception as exc:
        yield {"type": "error", "data": str(exc)}
        return

    if not full_response.strip():
        yield {
            "type": "error",
            "data": "Groq returned an empty completion. Check the prompt/context or API response.",
        }
        return

    # Parse citations from full response
    citations = _extract_citations(full_response, cited_chunks)
    yield {"type": "citations", "data": citations}

    yield {"type": "done", "data": None}


def _build_user_message(state: GraphState) -> str:
    """Assembled context followed by the question the LLM must answer."""
    query = state["query"]
    resolved = state.get("resolved_query") or query

    question = f"[CURRENT QUESTION]\n{query}"
    if resolved != query:
        question += f"\nInterpreted as: {resolved}"

    context = state.get("assembled_context", "")
    return f"{context}\n\n{question}" if context else question


def _build_system_prompt(cited_chunks: list) -> str:
    """Build system prompt instructing the LLM on citation format."""
    return """You are a helpful assistant comparing two videos.

When referencing specific parts of the videos in your response, use the citation markers from the context:
  «Video A | Chunk 12» or «Video B | Chunk 5»

These markers refer to specific transcript excerpts. Always cite when making claims about the video content.

Be concise, informative, and always reference the videos using the provided markers."""


def _extract_citations(response: str, cited_chunks: list) -> list[dict]:
    """
    Extract citation markers from response and map to actual chunks.
    Format: «Video X | Chunk Y», optionally followed by the time range, which
    is part of the marker in the context: «Video X | Chunk Y | 0:45–1:05»
    Whitespace is matched loosely: some models emit no-break spaces.
    Each chunk is returned once, in order of first mention.
    """
    pattern = r"«\s*Video\s+([AB])\s*\|\s*Chunk\s+(\d+)\s*(?:\|[^»]*)?»"
    matches = dict.fromkeys(re.findall(pattern, response))

    citations = []
    for video_id, chunk_idx_str in matches:
        chunk_idx = int(chunk_idx_str)
        for chunk in cited_chunks:
            if (
                chunk.get("video_id") == video_id
                and chunk.get("chunk_index") == chunk_idx
            ):
                citations.append(
                    {
                        "video_id": video_id,
                        "chunk_index": chunk_idx,
                        "start_time": chunk.get("start_time", 0),
                        "end_time": chunk.get("end_time", 0),
                        "text": chunk.get("text", ""),
                    }
                )
                break

    return citations
