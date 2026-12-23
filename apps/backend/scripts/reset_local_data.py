"""
Delete and recreate all local app data: Postgres tables and the Qdrant collection.

    python scripts/reset_local_data.py --yes

Refuses to run against anything other than localhost.
"""

import argparse
import asyncio
import os
import sys
from urllib.parse import urlparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_client import AsyncQdrantClient

from app.core.config import settings
from app.core.database import engine
from app.ingestion.uploader import COLLECTION_NAME, ensure_collection
from app.models.memory import MemorySummary  # noqa: F401
from app.models.session import ChatMessage, ChatSession  # noqa: F401
from app.models.video import Base

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def check_local() -> None:
    for name in ("DATABASE_URL", "QDRANT_URL"):
        host = urlparse(getattr(settings, name)).hostname
        if host not in LOCAL_HOSTS:
            sys.exit(f"Refusing to run: {name} points to {host!r}, not localhost.")


async def main() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()
    print("Postgres tables recreated.")

    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
    try:
        if await qdrant.collection_exists(COLLECTION_NAME):
            await qdrant.delete_collection(COLLECTION_NAME)
        await ensure_collection(qdrant)
    finally:
        await qdrant.close()
    print(f"Qdrant collection '{COLLECTION_NAME}' recreated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yes", action="store_true", help="confirm that all local data is deleted"
    )
    if not parser.parse_args().yes:
        sys.exit("This deletes all local sessions, chats and videos. Re-run with --yes.")
    check_local()
    asyncio.run(main())
