"""
Run the eval questions through the real pipeline.

    python -m evals.run --name baseline                  # full run (uses Groq)
    python -m evals.run --name baseline --resume         # continue a stopped run
    python -m evals.run --name bge-m3 --only retrieval   # no LLM calls

If the embedding model and Docker do not fit in memory together, split it up:

    python -m evals.run --name baseline --only router    # Docker not needed
    python -m evals.vectors --run baseline               # Docker not needed
    python -m evals.run --name baseline                  # reuses both

Needs Postgres and Qdrant from infra/docker-compose.base.yml.
Next: python -m evals.judge --run baseline
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
from unittest.mock import patch

from qdrant_client import AsyncQdrantClient

from app.core import embeddings
from app.core.config import settings
from app.core.database import engine
from app.core.embeddings import embed_query
from app.core.sparse import query_sparse_vector
from app.rag.graph import compiled_graph
from app.rag.nodes import classifier, generator, memory_loader
from app.rag.nodes.hybrid_retriever import search_video
from app.rag.nodes.timestamp_filter import timestamp_filter_node
from evals import dataset, store, vectors
from evals.dataset import Case
from evals.groq_client import RecordingClient
from evals.seed import seed

MODES = ("hybrid", "dense", "sparse")
RETRIEVAL_LIMIT = 5
ALL_CHUNKS = 1000


def _slim(chunks: list[dict]) -> list[dict]:
    keys = ("video_id", "chunk_index", "start_time", "end_time", "text")
    return [{k: c[k] for k in keys} for c in chunks]


# ── Retrieval only ───────────────────────────────────────────────────────────


async def retrieval_case(qdrant: AsyncQdrantClient, case: Case) -> dict:
    record = {"id": case.id, "model": settings.EMBEDDING_MODEL, "results": {}}

    if case.type == "temporal":
        state = await timestamp_filter_node(
            {"session_id": case.session_id, "resolved_query": case.standalone}
        )
        record["results"]["time_filter"] = _slim(state["retrieved_chunks"])
        return record

    dense = embed_query(case.standalone)
    sparse = query_sparse_vector(case.standalone)

    async def search(mode: str, limit: int) -> list[dict]:
        found: list[dict] = []
        for label in ("A", "B"):
            found += await search_video(
                qdrant, case.session_id, label, dense, sparse, mode=mode, limit=limit
            )
        return _slim(found)

    for mode in MODES:
        record["results"][mode] = await search(mode, RETRIEVAL_LIMIT)

    # Reference point: the same video's chunks in random order
    everything = await search("dense", ALL_CHUNKS)
    random.Random(case.id).shuffle(everything)
    record["results"]["random"] = [
        c
        for label in ("A", "B")
        for c in [x for x in everything if x["video_id"] == label][:RETRIEVAL_LIMIT]
    ]
    return record


# ── Full pipeline ────────────────────────────────────────────────────────────


async def router_case(client: RecordingClient, case: Case) -> dict:
    client.start_case()
    record: dict = {"id": case.id, "error": None}
    with patch.object(classifier, "_client", client):
        try:
            record |= await classifier.classifier_node(
                {
                    "query": case.question,
                    "chat_history": [t.model_dump() for t in case.history],
                }
            )
        except Exception as exc:
            record["error"] = repr(exc)
            return record
    record["call"] = client.calls[0]
    return record


async def pipeline_case(
    client: RecordingClient, case: Case, routed: dict | None = None
) -> dict:
    client.start_case(replay=routed["call"] if routed else None)
    history = [t.model_dump() for t in case.history]

    async def load_history(*_):
        return history

    async def load_summary(*_):
        return ""

    record: dict = {"id": case.id, "answer": "", "citations": [], "error": None}
    with (
        patch.object(classifier, "_client", client),
        patch.object(generator, "_client", client),
        patch.object(memory_loader, "_load_recent_history", load_history),
        patch.object(memory_loader, "_load_memory_summary", load_summary),
    ):
        try:
            state = await compiled_graph.ainvoke(
                {
                    "session_id": case.session_id,
                    "query": case.question,
                    "resolved_query": case.question,
                }
            )
        except Exception as exc:
            record["error"] = repr(exc)
            return record

        async for event in generator.stream_response(state):
            if event["type"] == "token":
                record["answer"] += event["data"]
            elif event["type"] == "citations":
                record["citations"] = event["data"]
            elif event["type"] == "error":
                record["error"] = event["data"]

    record.update(
        intent=state["intent"],
        resolved_query=state["resolved_query"],
        context=state["assembled_context"],
        chunks=_slim(state["cited_chunks"]),
        calls=client.calls,
        embedding_model=settings.EMBEDDING_MODEL,
    )
    return record


# ── Command line ─────────────────────────────────────────────────────────────


async def main(args: argparse.Namespace) -> None:
    cases = dataset.load()
    if args.split:
        cases = [c for c in cases if c.split == args.split]
    if args.only == "retrieval":
        cases = [c for c in cases if c.evidence]
    if args.limit:
        cases = cases[: args.limit]

    file = args.only or "answers"
    done = store.read(args.name, file)
    if done and not args.resume:
        sys.exit(f"Run '{args.name}' already has results. Use --resume or a new name.")
    todo = [c for c in cases if c.id not in done]
    if not todo:
        print("Nothing left to run.")
        return

    if file != "router":
        await seed({c.pair for c in todo})
    routed = store.read(args.name, "router")

    qdrant = AsyncQdrantClient(url=settings.QDRANT_URL)
    # No hidden retries: their waits would count as LLM time
    client = RecordingClient(classifier._client.with_options(max_retries=0))
    failed = 0
    try:
        for i, case in enumerate(todo, start=1):
            if file == "retrieval":
                record = await retrieval_case(qdrant, case)
            elif file == "router":
                record = await router_case(client, case)
            else:
                record = await pipeline_case(client, case, routed.get(case.id))
            if client.daily_limit_hit:
                sys.exit("Groq daily limit reached. Continue later with --resume.")
            if record.get("error"):
                # Not saved, so --resume tries it again
                failed += 1
                print(f"[{i}/{len(todo)}] {case.id} FAILED: {record['error'][:200]}")
                continue
            store.append(args.name, file, record)
            print(f"[{i}/{len(todo)}] {case.id}", flush=True)
    finally:
        await qdrant.close()
        await engine.dispose()
    if failed:
        sys.exit(f"{failed} question(s) failed. Retry them with --resume.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="folder under evals/runs/")
    parser.add_argument("--only", choices=["retrieval", "router"])
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, help="first N questions, for a quick check")
    parser.add_argument("--resume", action="store_true")
    with patch.object(embeddings, "_encode", vectors.cached_encode):
        asyncio.run(main(parser.parse_args()))
