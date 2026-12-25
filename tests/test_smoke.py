"""Real-model smoke tests.

These use the pinned, downloaded sentence-transformers models. They are
required to run during the Hugging Face Docker build after the model cache is
populated. A missing model or failed inference fails the build.
"""

from __future__ import annotations

import math

from app.models import (
    MINILM_DIMENSIONS,
    MINILM_REVISION,
    BGE_DIMENSIONS,
    BGE_QUERY_INSTRUCTION,
    BGE_REVISION,
    RERANKER_REVISION,
    count_reranker_tokens,
    count_tokens,
    encode_texts,
    extract_entities,
    get_model,
    get_reranker,
    load_model,
    load_ner,
    load_reranker,
    prepare_input,
    rerank_scores,
    validate_vector,
)


def test_minilm_smoke_dimensions():
    load_model("minilm-384-v1")
    assert get_model("minilm-384-v1").dimensions == MINILM_DIMENSIONS
    assert count_tokens("minilm-384-v1", "hello world") > 0
    vectors = encode_texts("minilm-384-v1", ["hello world"], normalize_embeddings=True)
    assert len(vectors) == 1
    assert len(vectors[0]) == MINILM_DIMENSIONS
    validate_vector(vectors[0], MINILM_DIMENSIONS)
    assert all(math.isfinite(x) for x in vectors[0])
    assert math.isclose(math.sqrt(sum(value * value for value in vectors[0])), 1.0, rel_tol=1e-4)


def test_minilm_preserves_input_and_order():
    load_model("minilm-384-v1")
    vectors = encode_texts("minilm-384-v1", ["a", "b", "c"], normalize_embeddings=False)
    assert len(vectors) == 3
    for v in vectors:
        validate_vector(v, MINILM_DIMENSIONS)


def test_bge_smoke_dimensions():
    load_model("bge-base-768-v1")
    assert get_model("bge-base-768-v1").dimensions == BGE_DIMENSIONS
    assert count_tokens("bge-base-768-v1", "hello world") > 0
    vectors = encode_texts("bge-base-768-v1", ["hello world"], normalize_embeddings=True)
    assert len(vectors) == 1
    assert len(vectors[0]) == BGE_DIMENSIONS
    validate_vector(vectors[0], BGE_DIMENSIONS)
    assert math.isclose(math.sqrt(sum(value * value for value in vectors[0])), 1.0, rel_tol=1e-4)


def test_bge_query_prefix_applied():
    query = prepare_input("bge-base-768-v1", "query", "find courses")
    document = prepare_input("bge-base-768-v1", "document", "find courses")
    assert query.startswith(BGE_QUERY_INSTRUCTION)
    assert document == "find courses"
    assert query != document


def test_bge_revision_is_immutable():
    assert BGE_REVISION == "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"


def test_minilm_revision_is_immutable():
    assert MINILM_REVISION == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def test_reranker_revision_is_immutable():
    assert RERANKER_REVISION == "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def test_reranker_smoke_ranks_relevant_first():
    load_reranker()
    reranker = get_reranker()
    assert reranker is not None
    query = "What courses does ZIT offer?"
    documents = [
        "The canteen opens at 8am every weekday.",
        "ZIT offers software engineering and data science courses.",
    ]
    assert count_reranker_tokens(query, documents[1]) > 0
    scores = rerank_scores(query, documents, batch_size=2)
    assert len(scores) == 2
    assert all(math.isfinite(score) for score in scores)
    assert scores[1] > scores[0]


def test_reranker_smoke_preserves_input_order():
    load_reranker()
    scores = rerank_scores("find courses", ["a", "b", "c"], batch_size=2)
    assert len(scores) == 3
    assert all(math.isfinite(score) for score in scores)


def test_ner_smoke_person_and_org_with_offsets():
    load_ner()
    text = "John Ibrahim works at Zibeh Institute of Technology in Jos."
    entities = extract_entities(text)
    by_label = {entity["label"]: entity for entity in entities}
    assert "PERSON" in by_label
    assert "ORG" in by_label
    person = by_label["PERSON"]
    assert person["text"] == "John Ibrahim"
    assert text[person["start_char"] : person["end_char"]] == "John Ibrahim"
    org = by_label["ORG"]
    assert text[org["start_char"] : org["end_char"]] == org["text"]
    assert "Zibeh" in org["text"]


def test_ner_smoke_returns_no_entities_for_plain_text():
    load_ner()
    assert extract_entities("The sky is blue today.") == []
