"""Rerank and NER request parsing, validation, and inference routes.

Both routes follow the embeddings route conventions: Bearer auth, the same
rate limiter, the same structured error codes (400/401/413/415/429/503/504),
and the same logging and metrics style. Inference runs off the event loop.
"""

from __future__ import annotations

import asyncio
import time
from typing import Final

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .api_errors import APIError, reject_request
from .config import (
    NER_ALIAS,
    RERANKER_ALIAS,
    RERANKER_MAX_SEQ_LENGTH,
    settings,
)
from .embeddings_api import _read_payload
from .logging import log
from .metrics import metrics
from .models import ModelNotReadyError, count_reranker_tokens, extract_entities, rerank_scores
from .schemas import (
    NER_REQUEST_SCHEMA,
    RERANK_REQUEST_SCHEMA,
    DetailErrorResponse,
    ErrorResponse,
    NerRequest,
    NerResponse,
    RerankRequest,
    RerankResponse,
)
from .security import authenticate, bearer_auth, rate_limiter

router: Final[APIRouter] = APIRouter()

# Rerank scoring is CPU heavy and shares the Space with the embedding worker,
# so at most one rerank call scores at a time. The semaphore is keyed by the
# running event loop because test clients and the server use different loops.
_RERANK_SEMAPHORES: dict[int, asyncio.Semaphore] = {}


def _rerank_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    semaphore = _RERANK_SEMAPHORES.get(id(loop))
    if semaphore is None:
        semaphore = asyncio.Semaphore(1)
        _RERANK_SEMAPHORES[id(loop)] = semaphore
    return semaphore


def _validate_rerank_payload(payload: dict[str, object]) -> RerankRequest:
    try:
        rerank_request = RerankRequest.model_validate(payload)
    except ValidationError as exc:
        raise APIError(400, "invalid_input", "rerank.invalid_input") from exc
    if rerank_request.model != RERANKER_ALIAS:
        raise APIError(400, "unknown_model", "rerank.unknown_model", RERANKER_ALIAS)
    if not rerank_request.query.strip():
        raise APIError(400, "empty_input", "rerank.validation_failed", RERANKER_ALIAS)
    if not rerank_request.documents:
        raise APIError(400, "empty_input", "rerank.validation_failed", RERANKER_ALIAS)
    if len(rerank_request.documents) > settings.max_rerank_candidates_per_request:
        raise APIError(400, "too_many_texts", "rerank.validation_failed", RERANKER_ALIAS)
    for document in rerank_request.documents:
        if not document.strip():
            raise APIError(
                400, "empty_input", "rerank.validation_failed", RERANKER_ALIAS
            )
        if len(document) > settings.max_chars_per_text:
            raise APIError(
                400, "text_too_long", "rerank.validation_failed", RERANKER_ALIAS
            )
    if len(rerank_request.query) > settings.max_chars_per_text:
        raise APIError(400, "text_too_long", "rerank.validation_failed", RERANKER_ALIAS)
    return rerank_request


def _validate_rerank_token_limits_sync(request: RerankRequest) -> None:
    for document in request.documents:
        try:
            token_count = count_reranker_tokens(request.query, document)
        except ModelNotReadyError as exc:
            raise APIError(
                503,
                "model_not_ready",
                "rerank.model_not_ready",
                RERANKER_ALIAS,
                len(request.documents),
            ) from exc
        except (UnicodeError, ValueError) as exc:
            raise APIError(
                400,
                "invalid_input",
                "rerank.tokenization_failed",
                RERANKER_ALIAS,
                len(request.documents),
            ) from exc
        if token_count > RERANKER_MAX_SEQ_LENGTH:
            raise APIError(
                400,
                "too_many_tokens",
                "rerank.too_many_tokens",
                RERANKER_ALIAS,
                len(request.documents),
            )


async def _validate_rerank_token_limits(request: RerankRequest) -> None:
    await asyncio.to_thread(_validate_rerank_token_limits_sync, request)


async def _score_candidates(request: RerankRequest) -> tuple[list[float], float]:
    semaphore = _rerank_semaphore()
    try:
        await asyncio.wait_for(
            semaphore.acquire(), timeout=settings.request_timeout_seconds
        )
    except TimeoutError as exc:
        raise APIError(
            504,
            "request_timeout",
            "rerank.timeout",
            RERANKER_ALIAS,
            len(request.documents),
        ) from exc
    try:
        started_at = time.monotonic()
        try:
            scores = await asyncio.wait_for(
                asyncio.to_thread(
                    rerank_scores,
                    request.query,
                    request.documents,
                    settings.rerank_batch_size,
                ),
                timeout=settings.inference_timeout_seconds,
            )
        except TimeoutError as exc:
            raise APIError(
                504,
                "inference_timeout",
                "rerank.timeout",
                RERANKER_ALIAS,
                len(request.documents),
                inference_ms=settings.inference_timeout_seconds * 1000,
            ) from exc
        return scores, (time.monotonic() - started_at) * 1000
    finally:
        semaphore.release()


def _validate_ner_payload(payload: dict[str, object]) -> NerRequest:
    try:
        ner_request = NerRequest.model_validate(payload)
    except ValidationError as exc:
        raise APIError(400, "invalid_input", "ner.invalid_input") from exc
    if not ner_request.text.strip():
        raise APIError(400, "empty_input", "ner.validation_failed", NER_ALIAS)
    if len(ner_request.text) > settings.max_ner_chars_per_text:
        raise APIError(400, "text_too_long", "ner.validation_failed", NER_ALIAS)
    return ner_request


@router.post(
    "/v1/rerank",
    response_model=RerankResponse,
    dependencies=[Depends(bearer_auth)],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid JSON or rerank request"},
        401: {
            "model": DetailErrorResponse,
            "description": "Missing or invalid Bearer API key",
        },
        413: {
            "model": ErrorResponse,
            "description": "Request body exceeds the configured size limit",
        },
        415: {"model": ErrorResponse, "description": "Expected application/json"},
        429: {"model": ErrorResponse, "description": "Client rate limit exceeded"},
        503: {
            "model": ErrorResponse,
            "description": "Service is not ready or reranker is busy",
        },
        504: {"model": ErrorResponse, "description": "Request or inference timeout"},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": RERANK_REQUEST_SCHEMA,
                    "examples": {
                        "rerank": {
                            "summary": "Rerank candidates for a query",
                            "value": {
                                "model": "ms-marco-minilm-reranker-v1",
                                "query": "What courses does ZIT offer?",
                                "documents": [
                                    "ZIT offers software engineering courses.",
                                    "The canteen opens at 8am.",
                                ],
                            },
                        },
                    },
                }
            },
        }
    },
)
async def rerank(request: Request) -> dict[str, object] | JSONResponse:
    """Score candidate texts against a query, in input order. Authenticated."""
    started_at = time.monotonic()
    request_id = request.state.request_id
    client_label = authenticate(request, None)
    if not rate_limiter.check(client_label):
        return reject_request(
            APIError(
                429,
                "rate_limited",
                "rerank.rate_limited",
                retry_after=60,
            ),
            request_id,
            client_label,
            started_at,
        )
    try:
        payload = await _read_payload(request)
        rerank_request = _validate_rerank_payload(payload)
        await _validate_rerank_token_limits(rerank_request)
        try:
            scores, inference_ms = await _score_candidates(rerank_request)
        except ModelNotReadyError as exc:
            raise APIError(
                503,
                "inference_unavailable",
                "rerank.inference_failed",
                RERANKER_ALIAS,
                len(rerank_request.documents),
            ) from exc
    except APIError as exc:
        return reject_request(exc, request_id, client_label, started_at)

    total_ms = (time.monotonic() - started_at) * 1000
    metrics.inc_request(ok=True)
    metrics.observe_request_duration(RERANKER_ALIAS, total_ms)
    metrics.inc_rerank(len(rerank_request.documents))
    log.info(
        "rerank.ok",
        request_id=request_id,
        client_label=client_label,
        model_alias=RERANKER_ALIAS,
        batch_size=len(rerank_request.documents),
        queue_wait_ms=0,
        inference_ms=round(inference_ms, 2),
        total_ms=round(total_ms, 2),
        status="ok",
        error_code=None,
    )
    return {
        "object": "list",
        "model": RERANKER_ALIAS,
        "data": [
            {"object": "result", "index": index, "score": score}
            for index, score in enumerate(scores)
        ],
        "usage": {"candidates": len(scores)},
    }


@router.post(
    "/v1/ner",
    response_model=NerResponse,
    dependencies=[Depends(bearer_auth)],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid JSON or NER request"},
        401: {
            "model": DetailErrorResponse,
            "description": "Missing or invalid Bearer API key",
        },
        413: {
            "model": ErrorResponse,
            "description": "Request body exceeds the configured size limit",
        },
        415: {"model": ErrorResponse, "description": "Expected application/json"},
        429: {"model": ErrorResponse, "description": "Client rate limit exceeded"},
        503: {
            "model": ErrorResponse,
            "description": "Service is not ready or NER is unavailable",
        },
        504: {"model": ErrorResponse, "description": "Request or inference timeout"},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": NER_REQUEST_SCHEMA,
                    "examples": {
                        "ner": {
                            "summary": "Extract people and organisations",
                            "value": {
                                "text": "John Ibrahim works at Zibeh Institute of Technology in Jos."
                            },
                        },
                    },
                }
            },
        }
    },
)
async def ner(request: Request) -> dict[str, object] | JSONResponse:
    """Extract PERSON and ORG spans from one text. Authenticated."""
    started_at = time.monotonic()
    request_id = request.state.request_id
    client_label = authenticate(request, None)
    if not rate_limiter.check(client_label):
        return reject_request(
            APIError(
                429,
                "rate_limited",
                "ner.rate_limited",
                retry_after=60,
            ),
            request_id,
            client_label,
            started_at,
        )
    try:
        payload = await _read_payload(request)
        ner_request = _validate_ner_payload(payload)
        started_inference = time.monotonic()
        try:
            entities = await asyncio.wait_for(
                asyncio.to_thread(extract_entities, ner_request.text),
                timeout=settings.inference_timeout_seconds,
            )
        except TimeoutError as exc:
            raise APIError(
                504,
                "inference_timeout",
                "ner.timeout",
                NER_ALIAS,
                inference_ms=settings.inference_timeout_seconds * 1000,
            ) from exc
        except ModelNotReadyError as exc:
            raise APIError(
                503,
                "inference_unavailable",
                "ner.inference_failed",
                NER_ALIAS,
            ) from exc
        inference_ms = (time.monotonic() - started_inference) * 1000
    except APIError as exc:
        return reject_request(exc, request_id, client_label, started_at)

    total_ms = (time.monotonic() - started_at) * 1000
    metrics.inc_request(ok=True)
    metrics.observe_request_duration(NER_ALIAS, total_ms)
    metrics.inc_ner(len(entities))
    log.info(
        "ner.ok",
        request_id=request_id,
        client_label=client_label,
        model_alias=NER_ALIAS,
        batch_size=1,
        queue_wait_ms=0,
        inference_ms=round(inference_ms, 2),
        total_ms=round(total_ms, 2),
        status="ok",
        error_code=None,
    )
    return {
        "object": "list",
        "model": NER_ALIAS,
        "data": entities,
        "usage": {"entities": len(entities)},
    }
