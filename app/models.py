"""Model loading, validation and encoding.

Each model is loaded exactly once (in FastAPI lifespan) and kept in memory for
the life of the process. Encoding runs on CPU only. The reranker
(cross-encoder) and the NER pipeline (spaCy) follow the same load-once rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from .config import (
    BGE_DIMENSIONS,
    BGE_MODEL_ID,
    BGE_QUERY_INSTRUCTION,
    BGE_REVISION,
    MAX_SEQ_LENGTH,
    MODEL_REGISTRY,
    MINILM_DIMENSIONS,
    MINILM_MODEL_ID,
    MINILM_REVISION,
    NER_LABELS,
    NER_MODEL_ID,
    NER_MODEL_VERSION,
    RERANKER_MAX_SEQ_LENGTH,
    RERANKER_MODEL_ID,
    RERANKER_REVISION,
    get_model_config,
    settings,
)
from .logging import log

# CPU-only inference. Limit PyTorch thread contention.
torch.set_num_threads(settings.torch_num_threads)
torch.set_num_interop_threads(settings.torch_num_interop_threads)


@dataclass
class ModelHandle:
    alias: str
    model: SentenceTransformer
    dimensions: int


_MODEL_CACHE: Final[dict[str, ModelHandle]] = {}
_RERANKER_HANDLE: CrossEncoder | None = None
_NER_HANDLE: object | None = None


class ModelNotReadyError(RuntimeError):
    """Raised when a model has not finished loading."""


def models_ready() -> bool:
    """Return whether every registered model has been loaded successfully."""
    return (
        all(alias in _MODEL_CACHE for alias in MODEL_REGISTRY)
        and _RERANKER_HANDLE is not None
        and _NER_HANDLE is not None
    )


def load_model(alias: str) -> ModelHandle:
    """Load *alias* once, verify its output dimension, and cache the handle."""
    cfg = get_model_config(alias)
    model_id: str = cfg["model_id"]
    revision: str = cfg["revision"]
    expected_dims: int = cfg["dimensions"]

    if alias in _MODEL_CACHE:
        return _MODEL_CACHE[alias]

    log.info("model.loading", alias=alias, model_id=model_id, revision=revision)
    try:
        model = SentenceTransformer(
            model_id,
            revision=revision,
            device="cpu",
            local_files_only=True,
        )
        model.max_seq_length = MAX_SEQ_LENGTH

        # Probe the model to confirm it produces the expected dimension.
        probe = model.encode(["dimension check"], normalize_embeddings=False)
        probe_vector = _to_vector(probe)
        actual_dims = len(probe_vector)
        if actual_dims != expected_dims:
            raise ValueError(
                f"Model {alias} produced dimension {actual_dims}; expected {expected_dims}"
            )

        handle = ModelHandle(alias=alias, model=model, dimensions=actual_dims)
        _MODEL_CACHE[alias] = handle
        log.info(
            "model.loaded",
            alias=alias,
            model_id=model_id,
            revision=revision,
            dimensions=actual_dims,
        )
        return handle
    except Exception as exc:  # noqa: BLE001 - startup must report any load failure
        log.error("model.load_failed", alias=alias, error_code="model_load_failed")
        raise ModelNotReadyError(f"Failed to load model {alias}") from exc


def get_model(alias: str) -> ModelHandle:
    """Return a loaded model handle, or raise if not yet loaded."""
    if alias not in _MODEL_CACHE:
        raise ModelNotReadyError(f"Model {alias} is not loaded")
    return _MODEL_CACHE[alias]


def load_reranker() -> CrossEncoder:
    """Load the cross-encoder reranker once and cache it."""
    global _RERANKER_HANDLE
    if _RERANKER_HANDLE is not None:
        return _RERANKER_HANDLE
    log.info(
        "model.loading",
        alias="reranker",
        model_id=RERANKER_MODEL_ID,
        revision=RERANKER_REVISION,
    )
    try:
        reranker = CrossEncoder(
            RERANKER_MODEL_ID,
            revision=RERANKER_REVISION,
            device="cpu",
            local_files_only=True,
        )
        reranker.max_seq_length = RERANKER_MAX_SEQ_LENGTH
        probe = reranker.predict(
            [("dimension check query", "dimension check text")],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        probe_score = float(probe[0])
        if not math.isfinite(probe_score):
            raise ValueError("Reranker probe returned a non-finite score")
        _RERANKER_HANDLE = reranker
        log.info(
            "model.loaded",
            alias="reranker",
            model_id=RERANKER_MODEL_ID,
            revision=RERANKER_REVISION,
            dimensions=None,
        )
        return reranker
    except Exception as exc:  # noqa: BLE001 - startup must report any load failure
        log.error("model.load_failed", alias="reranker", error_code="model_load_failed")
        raise ModelNotReadyError("Failed to load reranker") from exc


def get_reranker() -> CrossEncoder:
    """Return the loaded reranker, or raise if not yet loaded."""
    if _RERANKER_HANDLE is None:
        raise ModelNotReadyError("Reranker is not loaded")
    return _RERANKER_HANDLE


def load_ner() -> object:
    """Load the spaCy NER pipeline once and cache it."""
    global _NER_HANDLE
    if _NER_HANDLE is not None:
        return _NER_HANDLE
    log.info(
        "model.loading",
        alias="ner",
        model_id=NER_MODEL_ID,
        revision=NER_MODEL_VERSION,
    )
    try:
        import spacy

        nlp = spacy.load(NER_MODEL_ID)
        probe = nlp("London")
        if probe is None:
            raise ValueError("NER probe returned no document")
        _NER_HANDLE = nlp
        log.info(
            "model.loaded",
            alias="ner",
            model_id=NER_MODEL_ID,
            revision=NER_MODEL_VERSION,
            dimensions=None,
        )
        return nlp
    except Exception as exc:  # noqa: BLE001 - startup must report any load failure
        log.error("model.load_failed", alias="ner", error_code="model_load_failed")
        raise ModelNotReadyError("Failed to load NER pipeline") from exc


def get_ner() -> object:
    """Return the loaded NER pipeline, or raise if not yet loaded."""
    if _NER_HANDLE is None:
        raise ModelNotReadyError("NER pipeline is not loaded")
    return _NER_HANDLE


def _to_vector(value) -> list[float]:
    """Normalise a tensor/ndarray result into a list of floats."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, (list, tuple)):
        value = [value]
    if len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    return [float(x) for x in value]


def prepare_input(alias: str, input_type: str | None, text: str) -> str:
    """Apply model-specific input formatting without altering MiniLM text."""
    cfg = get_model_config(alias)
    if cfg["adds_query_instruction"]:
        if input_type not in ("query", "document"):
            raise ValueError(f"Model {alias} requires input_type 'query' or 'document'")
        if input_type == "query":
            return BGE_QUERY_INSTRUCTION + text
        return text
    # MiniLM: input passed unchanged. input_type may be omitted or 'text'.
    if input_type not in (None, "text"):
        raise ValueError(f"Model {alias} does not support input_type '{input_type}'")
    return text


def count_tokens(alias: str, text: str) -> int:
    """Count tokenizer tokens, including special tokens and without truncation."""
    handle = get_model(alias)
    tokenizer = getattr(handle.model[0], "tokenizer", None)
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise ModelNotReadyError(f"Tokenizer for model {alias} is unavailable")
    token_ids = encode(text, add_special_tokens=True, truncation=False)
    return len(token_ids)


def encode_texts(
    alias: str,
    texts: list[str],
    normalize_embeddings: bool,
) -> list[list[float]]:
    """Encode *texts* for *alias*, preserving order.

    BGE query documents are prepended with the retrieval instruction inside
    prepare_input; callers should pass already-prepared texts.
    """
    handle = get_model(alias)
    vectors = handle.model.encode(
        texts,
        batch_size=min(len(texts), settings.max_batch_size),
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [list(map(float, v)) for v in vectors]


def validate_vector(vector: list[float], expected_dimensions: int) -> None:
    """Raise if *vector* is the wrong length or contains non-finite values."""
    if len(vector) != expected_dimensions:
        raise ValueError(
            f"Embedding dimension {len(vector)} != expected {expected_dimensions}"
        )
    if not all(math.isfinite(x) for x in vector):
        raise ValueError("Embedding contains non-finite value")


def rerank_scores(
    query: str,
    documents: list[str],
    batch_size: int,
) -> list[float]:
    """Score each (query, document) pair, preserving input order.

    Scores are raw cross-encoder logits. Higher means more relevant. Callers
    must sort by score; the service never reorders the input list itself.
    """
    reranker = get_reranker()
    pairs = [(query, document) for document in documents]
    raw = reranker.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    scores = [float(value) for value in raw]
    if len(scores) != len(documents):
        raise ValueError("Reranker returned an unexpected number of scores")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Reranker returned a non-finite score")
    return scores


def count_reranker_tokens(query: str, document: str) -> int:
    """Count tokenizer tokens for one (query, document) pair, no truncation."""
    reranker = get_reranker()
    tokenizer = getattr(reranker, "tokenizer", None)
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise ModelNotReadyError("Tokenizer for reranker is unavailable")
    try:
        token_ids = encode(query, document, add_special_tokens=True, truncation=False)
    except TypeError:
        token_ids = encode(query, add_special_tokens=True, truncation=False) + encode(
            document, add_special_tokens=True, truncation=False
        )
    return len(token_ids)


def extract_entities(text: str) -> list[dict[str, object]]:
    """Return PERSON and ORG spans with character offsets for *text*."""
    nlp = get_ner()
    entities: list[dict[str, object]] = []
    for ent in nlp(text).ents:
        if ent.label_ not in NER_LABELS:
            continue
        entities.append(
            {
                "text": ent.text,
                "label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
            }
        )
    return entities


def download_models() -> None:
    """Download all pinned models into the caches (used at build time)."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    SentenceTransformer(MINILM_MODEL_ID, revision=MINILM_REVISION, device="cpu")
    SentenceTransformer(BGE_MODEL_ID, revision=BGE_REVISION, device="cpu")
    CrossEncoder(RERANKER_MODEL_ID, revision=RERANKER_REVISION, device="cpu")
    import spacy

    spacy.load(NER_MODEL_ID)
    log.info(
        "models.downloaded",
        minilm=MINILM_MODEL_ID,
        bge=BGE_MODEL_ID,
        reranker=RERANKER_MODEL_ID,
        ner=NER_MODEL_ID,
    )
