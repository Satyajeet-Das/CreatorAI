"""
memory/compressor.py
--------------------
Compresses older chat turns into a summary to prevent context blowout.

Strategy (sliding window):
  - Runs after every 10th assistant turn in a session
  - Summarises turns [1–10] into a MemorySummary row
  - Future context = summary + raw last 10 turns
  - Each compression reduces context by ~60%

Called from:
  - api/routes/chat.py after persisting each assistant message
  - (Or as a Celery beat task for background compression)
"""

from __future__ import annotations

from groq import AsyncGroq
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import async_session_factory

_client = AsyncGroq(api_key=settings.GROQ_API_KEY)

COMPRESS_EVERY_N_TURNS = 10  # compress after every N assistant messages
SUMMARY_MODEL = "llama-3.3-70b-versatile"  # free Groq model for summarisation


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
    Summarises the oldest uncompressed turns in this session.
    """
    async with async_session_factory() as db:
        turns_to_compress = await _get_uncompressed_turns(db, session_id)
        if len(turns_to_compress) < COMPRESS_EVERY_N_TURNS:
            return

        summary = await _summarise_turns(turns_to_compress)
        await _save_summary(db, session_id, summary, turns_to_compress)


async def _get_uncompressed_turns(
    db: AsyncSession,
    session_id: str,
) -> list:
    from app.models.session import ChatMessage
    from app.models.memory import MemorySummary

    # Find the last compressed turn index
    last_summary = await db.execute(
        select(MemorySummary)
        .where(MemorySummary.session_id == session_id)
        .order_by(MemorySummary.created_at.desc())
        .limit(1)
    )
    last = last_summary.scalar_one_or_none()
    last_turn = last.last_turn_index if last else 0

    # Fetch next batch of turns after the last compressed one
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .offset(last_turn)
        .limit(COMPRESS_EVERY_N_TURNS * 2)  # user + assistant pairs
    )
    return result.scalars().all()


async def _summarise_turns(turns: list) -> str:
    conversation = "\n".join(f"{t.role.upper()}: {t.content}" for t in turns)
    resp = await _client.chat.completions.create(
        model=SUMMARY_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarise the following conversation about two videos "
                    "in 3–5 sentences. Preserve key facts discussed: "
                    "video names, engagement metrics, content comparisons, "
                    "and any conclusions reached."
                ),
            },
            {"role": "user", "content": conversation},
        ],
        temperature=0,
        max_tokens=300,
    )
    return resp.choices[0].message.content or ""


async def _save_summary(
    db: AsyncSession,
    session_id: str,
    summary: str,
    turns: list,
) -> None:
    from app.models.memory import MemorySummary

    row = MemorySummary(
        session_id=session_id,
        summary=summary,
        last_turn_index=len(turns),
    )
    db.add(row)
    await db.commit()
