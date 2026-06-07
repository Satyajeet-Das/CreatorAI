"""Create Postgres tables from SQLAlchemy models."""

import asyncio
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import engine
from app.models.video import Base
from app.models.session import ChatSession, ChatMessage  # noqa: F401
from app.models.memory import MemorySummary  # noqa: F401


async def main() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Database tables created successfully.")


if __name__ == "__main__":
    asyncio.run(main())
