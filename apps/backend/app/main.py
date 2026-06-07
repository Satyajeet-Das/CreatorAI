"""
main.py
-------
FastAPI application entry point.
Includes all routers: ingest, chat, sessions, health.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.ingest import router as ingest_router
from app.api.routes.chat import router as chat_router
from app.api.routes.sessions import router as sessions_router
from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the LangGraph compiled graph on startup
    from app.rag.graph import compiled_graph  # noqa: F401
    yield


app = FastAPI(
    title="Video RAG Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest_router)
app.include_router(chat_router)
app.include_router(sessions_router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}