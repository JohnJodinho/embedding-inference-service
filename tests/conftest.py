"""Pytest fixtures for fast unit tests and the HF-build smoke suite."""

from __future__ import annotations

from dataclasses import replace
from typing import Final

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.embeddings_api as embeddings_api_module
import app.models as models_module
import app.rerank_ner_api as rerank_ner_api_module
import app.routes as routes_module
import app.security as security_module
from app.config import settings
from app.scheduler import InferenceResult

_TEST_RAG_KEY: Final[str] = "rag-test-key"
_TEST_ZIT_KEY: Final[str] = "zit-test-key"
_TEST_NEXUS_KEY: Final[str] = "nexus-test-key"


def _fake_rerank_scores(query, documents, batch_size):  # noqa: ARG001
    return [round(1.0 - index * 0.1, 2) for index in range(len(documents))]


def _fake_extract_entities(text):
    entities = []
    for name, label in (
        ("John Ibrahim", "PERSON"),
        ("Zibeh Institute of Technology", "ORG"),
    ):
        start = text.find(name)
        if start >= 0:
            entities.append(
                {
                    "text": name,
                    "label": label,
                    "start_char": start,
                    "end_char": start + len(name),
                }
            )
    return entities


class _FakeModel:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    def encode(self, texts, **kwargs):  # noqa: ARG002
        import numpy as np

        return np.zeros((len(texts), self.dimensions), dtype=np.float32)


class _FakeScheduler:
    def __init__(self) -> None:
        self.started = False
        self.queues: dict = {}

    def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        pass

    def ready(self) -> bool:
        return self.started

    async def submit(
        self,
        alias,
        texts,
        normalize_embeddings=False,
        input_type=None,
        request_id="unknown",
        client_label="unknown",
    ):
        dims = 384 if alias == "minilm-384-v1" else 768
        return InferenceResult(
            vectors=[[0.1] * dims for _ in texts],
            queue_wait_ms=0.1,
            inference_ms=0.2,
        )


@pytest.fixture(autouse=True)
def _set_test_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.security import rate_limiter

    rate_limiter._buckets.clear()
    monkeypatch.setattr(
        security_module,
        "settings",
        replace(
            settings,
            rag_api_key=_TEST_RAG_KEY,
            zit_api_key=_TEST_ZIT_KEY,
            nexus_api_key=_TEST_NEXUS_KEY,
        ),
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    """A TestClient with faked models, scheduler and loaded cache."""
    fake_scheduler = _FakeScheduler()
    fake_scheduler.start()
    monkeypatch.setattr(main_module, "load_model", lambda alias: None)
    monkeypatch.setattr(main_module, "load_reranker", lambda: None)
    monkeypatch.setattr(main_module, "load_ner", lambda: None)
    monkeypatch.setattr(main_module, "scheduler", fake_scheduler)
    monkeypatch.setattr(embeddings_api_module, "scheduler", fake_scheduler)
    monkeypatch.setattr(routes_module, "scheduler", fake_scheduler)
    monkeypatch.setattr(
        embeddings_api_module,
        "count_tokens",
        lambda alias, text: len(text.split()),
    )
    monkeypatch.setattr(
        rerank_ner_api_module,
        "count_reranker_tokens",
        lambda query, document: len(query.split()) + len(document.split()),
    )
    monkeypatch.setattr(
        rerank_ner_api_module, "rerank_scores", _fake_rerank_scores
    )
    monkeypatch.setattr(
        rerank_ner_api_module, "extract_entities", _fake_extract_entities
    )
    monkeypatch.setattr(models_module, "_RERANKER_HANDLE", object())
    monkeypatch.setattr(models_module, "_NER_HANDLE", object())
    monkeypatch.setitem(
        models_module._MODEL_CACHE,
        "minilm-384-v1",
        _FakeModel(384),
    )
    monkeypatch.setitem(
        models_module._MODEL_CACHE,
        "bge-base-768-v1",
        _FakeModel(768),
    )
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.fixture
def nexus_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_TEST_NEXUS_KEY}"}


@pytest.fixture
def rag_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_TEST_RAG_KEY}"}


@pytest.fixture
def zit_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_TEST_ZIT_KEY}"}
