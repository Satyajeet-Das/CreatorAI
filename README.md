# CreatorAI — Video Comparison RAG Assistant

> CreatorAI helps compare and summarize information across videos using a Retrieval-Augmented Generation (RAG) pipeline: ingest transcripts, index semantic chunks, retrieve relevant context, and generate citation-aware comparisons.

## Highlights
- RAG pipeline for video comparison and citation-aware answers
- FastAPI backend with async SQLAlchemy (Postgres) and Qdrant vector store
- Local embeddings via SentenceTransformers (BGE or configurable), generative responses via Groq API
- Celery + Redis for ingestion tasks and background processing
- Next.js frontend for chat, history, and ingestion UI

## Table of Contents
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Development](#development)
  - [Backend](#backend)
  - [Frontend](#frontend)
  - [Celery workers](#celery-workers)
- [Environment variables](#environment-variables)
- [Docker / Deployment](#docker--deployment)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## Quick start
Requirements: Python 3.11+, Node 18+, Docker (optional), Postgres, Redis, Qdrant (or use docker-compose).

1. Clone the repo:

   git clone <repo-url> && cd CreatorAI

2. Backend: create and activate a virtual environment, then install Python deps:

   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   pip install -r apps/backend/requirements.txt

3. Create your `.env` or set environment variables (see [Environment variables](#environment-variables)).

4. Initialize the database tables:

   python apps/backend/scripts/init_db.py

5. Run the backend (development):

   cd apps/backend
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

6. Run the frontend (development):

   cd apps/frontend
   pnpm install
   pnpm dev

7. (Optional) Start Celery worker for ingestion tasks (Windows):

   # From apps/backend
   celery -A app.workers.celery_app worker -l info -P solo --without-gossip --without-mingle --without-heartbeat

## Architecture

High level flow:

- Ingest: video/audio -> transcription -> chunking -> embed -> store in Qdrant + metadata in Postgres
- Query: user prompt -> hybrid retriever (dense + sparse) -> context fusion -> generator -> streamed or sync response with citations
- Persistence: conversations stored in Postgres (`chat_sessions`, `chat_messages`), memories in `memory_*` tables

The app uses a LangGraph-like state graph in `app/rag/` to orchestrate retrieval and generation.

## Tech stack
- Backend: FastAPI, Uvicorn, SQLAlchemy (async), Alembic optional
- Queue: Celery, Redis
- Vector DB: Qdrant
- Embeddings: SentenceTransformers (configurable; BGE recommended for quality but large)
- LLM / Generation: Groq API (streaming supported). Can be adapted to other providers.
- Frontend: Next.js 16 + TypeScript

## Repository layout (top-level)

- `apps/backend` — FastAPI app, rag nodes, ingestion workers, DB models, scripts
- `apps/frontend` — Next.js frontend and UI components
- `infra` — docker-compose manifests

See `apps/backend/app/` for routing and `apps/backend/app/rag/` for retrieval/generation nodes.

## Backend

From `apps/backend`:

- Install dependencies: `pip install -r requirements.txt`
- Run DB init: `python scripts/init_db.py`
- Start dev server: `uvicorn app.main:app --reload`
- API highlights:
  - `POST /api/ingest` — start ingestion (also available as a Celery task)
  - `POST /api/chat` — streaming chat (SSE)
  - `POST /api/chat/sync` — non-streaming (returns full JSON response; useful for Postman)
  - `GET /api/sessions` — session listing and history

## Frontend

From `apps/frontend`:

- Install: `pnpm install`
- Dev: `pnpm dev` (default on port 3000)
- The chat UI consumes the SSE `/api/chat` for streaming and falls back to `/api/chat/sync`.

## Celery workers

The ingestion pipeline (transcription, embedding, Qdrant upload) runs as Celery tasks. Worker startup examples are in `apps/backend/CELERY_SETUP.md` and `start_celery.ps1` (Windows helpers).

Important: heavy embedding models (e.g., `BAAI/bge-m3`) can be very large — for development use a lightweight model such as `all-MiniLM` to avoid long downloads and high memory usage.

## Environment variables
Create a `.env` in `apps/backend` or export variables in your environment. Key variables:

- `DATABASE_URL` — Postgres DSN, e.g. `postgresql+asyncpg://user:pass@localhost:5432/creatorai`
- `REDIS_URL` — Redis broker for Celery, e.g. `redis://localhost:6379/0`
- `QDRANT_URL` — Qdrant HTTP URL
- `QDRANT_API_KEY` — optional API key
- `GROQ_API_KEY` — Groq API key for generation
- `EMBEDDING_MODEL` — HF model id or local model to use (configurable in `app/core/config.py`)

## Docker / Deployment

There are compose manifests under `infra/`:

- `infra/docker-compose.base.yml` — minimal stack (Postgres, Redis, Qdrant, backend/frontend)
- `infra/docker-compose.full.yml` — extended with workers and additional services

Quick deploy (example):

   docker compose -f infra/docker-compose.base.yml up --build

Adjust environment variables in `.env` or the compose files.

## Troubleshooting
- Celery appears to hang while starting: large HF models download at startup. Use a smaller embedding model during development or preload models outside Celery tasks.
- Qdrant validation errors: ensure prefetch/query payloads match Qdrant client expectations; re-index if schema changed.
- FK errors when inserting messages: run `python apps/backend/scripts/init_db.py` to ensure all tables exist; sessions are auto-created by the chat route if missing.

## Testing
- Unit and integration tests live under `apps/backend/test/`.
- Run backend tests with `pytest -q apps/backend/test`

## Contributing
- Please open issues and PRs. Follow small, focused commits and include tests for new behavior.
- For major changes (model swaps, schema updates), open an issue to discuss migration plans.

## License
This project is provided under the MIT License — see `LICENSE`.

---

If you'd like, I can also add a `docs/` folder with a detailed env example, or a short `DEVELOPER.md` that walks through a full ingest → query demo using a sample video.
