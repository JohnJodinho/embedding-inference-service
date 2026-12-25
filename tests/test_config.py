"""Model registry and configuration tests."""

import pytest

from app.config import (
    BGE_DIMENSIONS,
    BGE_MODEL_ID,
    BGE_QUERY_INSTRUCTION,
    BGE_REVISION,
    MINILM_DIMENSIONS,
    MINILM_MODEL_ID,
    MINILM_REVISION,
    MODEL_REGISTRY,
    NER_LABELS,
    NER_MODEL_ID,
    NER_MODEL_VERSION,
    RERANKER_MODEL_ID,
    RERANKER_REVISION,
    get_model_config,
)


def test_model_registry_contains_both_aliases():
    assert set(MODEL_REGISTRY) == {"minilm-384-v1", "bge-base-768-v1"}


def test_minilm_registry_values():
    assert MINILM_MODEL_ID == "sentence-transformers/all-MiniLM-L6-v2"
    assert MINILM_DIMENSIONS == 384
    assert len(MINILM_REVISION) == 40  # full SHA-1


def test_bge_registry_values():
    assert BGE_MODEL_ID == "BAAI/bge-base-en-v1.5"
    assert BGE_DIMENSIONS == 768
    assert len(BGE_REVISION) == 40
    assert BGE_QUERY_INSTRUCTION == "Represent this sentence for searching relevant passages: "


def test_reranker_registry_values():
    assert RERANKER_MODEL_ID == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert len(RERANKER_REVISION) == 40  # full SHA-1
    assert RERANKER_REVISION == "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def test_ner_registry_values():
    assert NER_MODEL_ID == "en_core_web_sm"
    assert NER_MODEL_VERSION == "3.8.0"
    assert NER_LABELS == ("PERSON", "ORG")


def test_nexus_key_and_limits_have_defaults():
    from app.config import settings

    assert settings.nexus_rate_limit_per_min == 60
    assert settings.max_rerank_candidates_per_request == 50
    assert settings.rerank_batch_size == 16
    assert settings.max_ner_chars_per_text == 2048


def test_get_model_config_unknown_alias():
    try:
        get_model_config("does-not-exist")
    except KeyError:
        return
    raise AssertionError("expected KeyError for unknown alias")


def test_get_model_config_returns_dimensions():
    assert get_model_config("minilm-384-v1")["dimensions"] == 384
    assert get_model_config("bge-base-768-v1")["dimensions"] == 768


def test_token_limit_cannot_exceed_model_sequence_length():
    from dataclasses import replace

    from app.config import settings

    with pytest.raises(ValueError, match="model limit"):
        replace(settings, max_tokens_per_text=513)


def test_request_batch_limits_fit_scheduler_capacity():
    from dataclasses import replace

    from app.config import settings

    with pytest.raises(ValueError, match="max_batch_size"):
        replace(settings, max_texts_per_request=9, max_batch_size=8)

    with pytest.raises(ValueError, match="max_texts_per_request"):
        replace(settings, max_bge_texts_per_request=9)
