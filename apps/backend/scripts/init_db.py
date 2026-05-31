"""Create Postgres tables from SQLAlchemy models."""

import asyncio

from app.core.database import engine
from app.models.video import Base


async def main() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Database tables created.")


if __name__ == "__main__":
    asyncio.run(main())
