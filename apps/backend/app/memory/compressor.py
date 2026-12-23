"""
memory/compressor.py
--------------------
Compresses older chat turns into a summary to prevent context blowout.

Strategy (sliding window):
  - Runs after every 10th assistant turn in a session
  - Folds the next 10 turns and the previous summary into a new MemorySummary
    row, so the newest row always covers the whole conversation so far
  - Future context = summary + raw last 10 turns
  - Each compression reduces context by ~60%

Called from:
  - api/routes/chat.py after persisting each assistant message
  - (Or as a Celery beat task for background compression)
"""

from __future__ import annotations

import logging

from groq import AsyncGroq
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import async_session_factory

logger = logging.getLogger(__name__)

_client = AsyncGroq(api_key=settings.GROQ_API_KEY)

COMPRESS_EVERY_N_TURNS = 10  # compress after every N assistant messages
BATCH_MESSAGES = COMPRESS_EVERY_N_TURNS * 2  # user + assistant pairs


async def maybe_compress(session_id: str, assistant_turn_count: int) -> None:
    """
    Called after each assistant response.
    Triggers compression when turn count hits the threshold.
    """
    if assistant_turn_count % COMPRESS_EVERY_N_TURNS != 0:
        return
    await compress_session(session_id)


async def compress_session(session_id: str) -> None:
    """
    Folds each waiting batch of turns into the running summary. Loops so that
    a batch missed by an earlier failure is picked up on the next run.
    """
    async with async_session_factory() as db:
        previous = await _get_last_summary(db, session_id)
        summary = previous.summary if previous else ""
        covered = previous.last_turn_index if previous else 0

        while True:
            batch = await _get_batch(db, session_id, covered)
            if len(batch) < BATCH_MESSAGES:
                return

            new_summary = await _summarise_turns(batch, summary)
            if not new_summary.strip():
                # Saving this would drop everything summarised so far
                logger.warning("Empty memory summary for session %s", session_id)
                return

            summary = new_summary
            covered += len(batch)
            await _save_summary(db, session_id, summary, covered)


async def _get_last_summary(db: AsyncSession, session_id: str):
    from app.models.memory import MemorySummary

    result = await db.execute(
        select(MemorySummary)
        .where(MemorySummary.session_id == session_id)
        .order_by(MemorySummary.last_turn_index.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def _get_batch(db: AsyncSession, session_id: str, offset: int) -> list:
    """Next batch of messages after the ones already summarised."""
    from app.models.session import ChatMessage

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .offset(offset)
        .limit(BATCH_MESSAGES)
    )
    return list(result.scalars().all())


async def _summarise_turns(turns: list, previous_summary: str = "") -> str:
    conversation = "\n".join(f"{t.role.upper()}: {t.content}" for t in turns)
    if previous_summary:
        conversation = (
            f"[SUMMARY SO FAR]\n{previous_summary}\n\n"
            f"[NEW MESSAGES]\n{conversation}"
        )
    resp = await _client.chat.completions.create(
        model=settings.GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarise the following conversation about two videos "
                    "in 3–8 sentences. Preserve key facts discussed: "
                    "video names, engagement metrics, content comparisons, "
                    "and any conclusions reached. If a summary so far is "
                    "given, return one updated summary that keeps its facts "
                    "and adds the new messages."
                ),
            },
            {"role": "user", "content": conversation},
        ],
        temperature=0,
        max_tokens=1500,  # includes reasoning tokens
    )
    return resp.choices[0].message.content or ""


async def _save_summary(
    db: AsyncSession,
    session_id: str,
    summary: str,
    last_turn_index: int,
) -> None:
    from app.models.memory import MemorySummary

    db.add(
        MemorySummary(
            session_id=session_id,
            summary=summary,
            last_turn_index=last_turn_index,  # messages covered since the start
        )
    )
    await db.commit()
