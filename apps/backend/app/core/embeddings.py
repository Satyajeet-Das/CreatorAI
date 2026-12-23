"""
core/embeddings.py
------------------
The dense embedding model, shared by ingestion (Celery worker) and retrieval (API).

Set EMBEDDING_MODEL to switch. Each model has its own Qdrant collection because
vector sizes differ, so videos must be re-ingested after switching.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import settings


@dataclass(frozen=True)
class EmbeddingModel:
    dims: int
    collection: str
    query_prefix: str = ""  # instruction the model expects before queries only


MODELS: dict[str, EmbeddingModel] = {
    # Multilingual, needs over 2 GB of RAM per process
    "BAAI/bge-m3": EmbeddingModel(dims=1024, collection="video_chunks"),
    # English only
    "BAAI/bge-small-en-v1.5": EmbeddingModel(
        dims=384,
        collection="video_chunks_bge_small_en_v1_5",
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
}

_loaded: dict = {}


def current_model() -> EmbeddingModel:
    try:
        return MODELS[settings.EMBEDDING_MODEL]
    except KeyError:
        raise ValueError(
            f"Unknown EMBEDDING_MODEL {settings.EMBEDDING_MODEL!r}. "
            f"Choose one of: {', '.join(MODELS)}"
        ) from None


def collection_name() -> str:
    """Qdrant collection holding vectors from the configured model."""
    return current_model().collection


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _encode(texts)


def embed_query(query: str) -> list[float]:
    return _encode([current_model().query_prefix + query])[0]


def _encode(texts: list[str]) -> list[list[float]]:
    current_model()  # fail clearly before downloading an unsupported model
    name = settings.EMBEDDING_MODEL
    if name not in _loaded:
        from sentence_transformers import SentenceTransformer

        _loaded[name] = SentenceTransformer(name)
    return _loaded[name].encode(
        texts, normalize_embeddings=True, batch_size=32
    ).tolist()
