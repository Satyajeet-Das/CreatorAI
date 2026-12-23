"""Unit tests for the configurable embedding model (no model loaded)."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core import embeddings
from app.core.config import settings

SMALL = "BAAI/bge-small-en-v1.5"


@pytest.fixture
def small_model(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", SMALL)
    model = MagicMock()
    model.encode.side_effect = lambda texts, **_: np.zeros((len(texts), 384))
    monkeypatch.setitem(embeddings._loaded, SMALL, model)
    return model


def test_default_model_is_registered():
    assert settings.EMBEDDING_MODEL in embeddings.MODELS


def test_models_do_not_share_a_collection():
    names = [m.collection for m in embeddings.MODELS.values()]
    assert len(set(names)) == len(names)


def test_prefix_is_added_to_queries_only(small_model):
    assert len(embeddings.embed_query("best hook?")) == 384
    embeddings.embed_documents(["a chunk"])
    query, documents = (c.args[0] for c in small_model.encode.call_args_list)
    assert query[0].startswith("Represent this sentence")
    assert query[0].endswith("best hook?")
    assert documents == ["a chunk"]


def test_unknown_model_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "nope")
    with pytest.raises(ValueError, match="Unknown EMBEDDING_MODEL"):
        embeddings.collection_name()
