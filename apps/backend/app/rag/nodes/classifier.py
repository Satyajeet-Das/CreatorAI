"""
rag/nodes/classifier.py
-----------------------
Node 2: Query Classifier

Classifies the user's query into one of three intent classes:
  - "metadata"  → direct SQL lookup, no vector search
  - "temporal"  → Qdrant payload filter on start_time, no semantic search
  - "synthesis" → full hybrid retrieval from both videos

Also resolves pronouns using chat history so follow-up questions work:
  "What about its hashtags?" → "What are Video A's hashtags?"

Uses GPT-4o-mini (~$0.0001 per call) — not the full model.
This single cheap call prevents expensive retrieval for simple lookups.
"""

from __future__ import annotations

import json

from groq import AsyncGroq

from app.rag.state import GraphState, QueryIntent
from app.core.config import settings

_client = AsyncGroq(api_key=settings.GROQ_API_KEY)


async def classifier_node(state: GraphState) -> dict:
    """
    Classifies intent and resolves pronouns.
    Returns: { intent, resolved_query }
    """
    query = state["query"]
    history = state["chat_history"]

    # Build compact history string for context
    history_str = _format_history(history[-6:])  # last 3 turns is enough

    prompt = _build_prompt(query, history_str)

    response = await _client.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=1024,  # includes reasoning tokens
    )

    raw = response.choices[0].message.content or "{}"
    parsed = _parse_response(raw, query)

    return {
        "intent": parsed["intent"],
        "resolved_query": parsed["resolved_query"],
    }


def _build_prompt(query: str, history: str) -> str:
    return f"""You are a query router for a video comparison assistant.

Classify the user's query into exactly one intent:
- "metadata"  : asks for structured facts — engagement rate, views, likes, comments, creator name, follower count, hashtags, upload date, duration. No transcript analysis needed.
- "temporal"  : asks about a specific time range in the video — "first 5 seconds", "opening hook", "intro", "outro", "at 2:30".
- "synthesis" : asks for comparison, analysis, explanation, improvement suggestions, or anything requiring understanding of the transcript content.

Also rewrite the query to resolve any pronouns or references using the conversation history.

CONVERSATION HISTORY:
{history}

CURRENT QUERY: {query}

Respond with JSON only:
{{
  "intent": "metadata" | "temporal" | "synthesis",
  "resolved_query": "<rewritten query with pronouns resolved>"
}}"""


def _parse_response(raw: str, fallback_query: str) -> dict:
    try:
        data = json.loads(raw)
        intent = data.get("intent", "synthesis")
        if intent not in ("metadata", "temporal", "synthesis"):
            intent = "synthesis"
        resolved = data.get("resolved_query") or fallback_query
        return {"intent": intent, "resolved_query": resolved}
    except (json.JSONDecodeError, KeyError):
        # On parse failure, default to synthesis (most capable path)
        return {"intent": "synthesis", "resolved_query": fallback_query}


def _format_history(history: list) -> str:
    if not history:
        return "(no prior conversation)"
    lines = []
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content'][:200]}")
    return "\n".join(lines)


# ── Routing function used by LangGraph conditional edge ──────────────────────


def route_by_intent(state: GraphState) -> str:
    """
    Called by LangGraph after classifier_node to determine next node.
    Returns the node name to branch to.
    """
    intent = state.get("intent", "synthesis")
    return {
        "metadata": "sql_lookup",
        "temporal": "timestamp_filter",
        "synthesis": "hybrid_retriever",
    }.get(intent, "hybrid_retriever")
