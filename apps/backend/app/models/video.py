"""
models/video.py
---------------
SQLAlchemy ORM models for the videos and video_metadata tables.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import (
    BigInteger, Date, Float, ForeignKey,
    String, Text, ARRAY, Enum as PgEnum, func,
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    session_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    video_label: Mapped[str] = mapped_column(String(1), nullable=False)  # "A" | "B"
    url: Mapped[str] = mapped_column(Text, nullable=False)
    platform: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending"
    )
    created_at: Mapped[datetime] = mapped_column(
        server_default=func.now(), nullable=False
    )

    metadata_row: Mapped[VideoMetadataModel] = relationship(
        "VideoMetadataModel", back_populates="video", uselist=False
    )


class VideoMetadataModel(Base):
    __tablename__ = "video_metadata"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("videos.id"), nullable=False, unique=True
    )
    # NULL = not reported by the platform
    views: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    likes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    comments: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    creator: Mapped[str] = mapped_column(Text, nullable=True)
    follower_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    hashtags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    upload_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    duration_seconds: Mapped[int] = mapped_column(default=0)
    engagement_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    thumbnail_url: Mapped[str | None] = mapped_column(Text, nullable=True)

    video: Mapped[Video] = relationship("Video", back_populates="metadata_row")