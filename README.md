---
sdk: docker
app_port: 7860
---

# Embedding Inference Service

Shared CPU embedding inference API served from the existing Hugging Face Space
`JohnAlbarkaIbrahim/SentimentScope`.

For consumer integrations, see the [API Integration Handbook](API_INTEGRATION_HANDBOOK.md)
for authentication, endpoints, input limits, request/response formats, examples,
and retry guidance.

## Model registry

| Alias | Model | Revision | Dimensions | Licence |
|-------|-------|----------|------------|---------|
| `minilm-384-v1` | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | 384 | Apache-2.0 |
| `bge-base-768-v1` | `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | 768 | MIT |

Both revisions are immutable commit hashes. CPU inference only; each model is
loaded once at startup.

MiniLM is deprecated. New clients must use BGE. MiniLM stays fully working
until the real-estate backend migrates off it. Its removal is gated on that
migration being verified live, because live production still calls
`minilm-384-v1` for RAG queries, tool discovery and ingestion.

## Reranker and NER

| Alias | Model | Revision | Licence |
|-------|-------|----------|---------|
| `ms-marco-minilm-reranker-v1` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Apache-2.0 |
| `spacy-en-core-web-sm-v1` | `en_core_web_sm` 3.8.0 | wheel sha256 `1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85` | MIT |

The reranker is a 22.7M parameter cross-encoder trained on MS MARCO passage
ranking. It was chosen over the larger BGE reranker (278M parameters) because
it scores 50 candidates in about 0.4 seconds on CPU, so a rerank call stays
well inside the inference timeout without stalling embedding traffic. The NER
pipeline is spaCy `en_core_web_sm` 3.8.0 (12MB). It was chosen over a
zero-shot GLiNER model because the service only needs PERSON and ORG labels,
and the small spaCy pipeline returns those with character offsets in about
0.1 seconds for a full length text.

## Endpoints

- `GET /health/live`: process liveness (no auth)
- `GET /health/ready`: model + worker readiness (no auth)
- `GET /v1/models`: supported embedding aliases, dimensions, and per-model input limits
  (auth required)
- `POST /v1/embeddings`: embed one or many texts (auth required)
- `POST /v1/rerank`: score candidate texts against a query, in input order
  (auth required)
- `POST /v1/ner`: extract PERSON and ORG spans with character offsets
  (auth required)
- `GET /metrics`: process-local metrics (auth required)

For `/v1/embeddings`, BGE requires `input_type` to be `query` or `document`.
MiniLM accepts an omitted `input_type` or `text`; unsupported values return 400.
Input text is checked against both the character limit and the model tokenizer's
token limit (including special tokens and the BGE query instruction); over-limit
input is rejected rather than silently truncated.

Batch requests accept at most 8 texts for MiniLM and 8 for BGE by default.
The BGE limit was raised from 4 to 8 on 25 Dec 2026 after measurement on a
4 vCPU machine with the service thread settings: a batch of 8 short texts
took 347ms median and a batch of 8 long texts (about 1,160 characters each)
took 4,907ms median, with process memory rising only 35MB from batch 4 to
batch 8. Both are far inside the 60 second inference timeout, and 8 equals
the scheduler maximum batch size, so one BGE request still fits a single
scheduler batch. These limits also fit within the scheduler's maximum
inference batch size, so large requests cannot bypass its batching and
fairness bounds. Requests above the configured per-model limit return
`400 too_many_texts`; clients should split large document collections into
bounded batches and retry failed batches independently. `/v1/models`
reports the active text, token, and character limits so clients can adapt
without duplicating server settings.

The BGE queue capacity stays at 32. A drain probe of 8 concurrent batch-8
long requests took 39.5 seconds end to end, with the last request waiting
34 seconds in the queue. A full 32 deep queue of worst case requests would
take about 160 seconds to drain, past the 90 second request timeout, so a
larger queue would only admit requests that cannot finish in time. The
per-request raise to 8 already doubles the texts a full queue can hold,
from 128 to 256. The per-client rate limit stays at 60 requests per minute
for all three clients.

For `/v1/rerank`, one call accepts a query plus up to 50 candidate texts.
Scores are raw cross-encoder logits in input order with an index per
candidate; the caller sorts by score. Each query plus candidate pair must
fit the 512 token cross-encoder limit. At most one rerank call scores at a
time, so concurrent rerank calls wait for the slot within the request
timeout. For `/v1/ner`, one call accepts a single text of up to 2,048
characters and returns only PERSON and ORG spans, each with the span text,
label, and character offsets into the input.

## Authentication

Three distinct client secrets are configured as Hugging Face Space Secrets:

- `RAG_API_KEY`: for the existing RAG application (MiniLM)
- `ZIT_API_KEY`: for the ZIT assistant (BGE)
- `NEXUS_API_KEY`: for the Nexus audit system (BGE, rerank, NER)

All configured keys currently authenticate to all protected endpoints and all
model aliases; the names identify clients for rate limiting and logs, not
model-level access restrictions.

Requests present `Authorization: Bearer <key>`. Health endpoints are unauthenticated.
In `/docs`, click **Authorize** and enter either API key; Swagger UI adds the
`Bearer` prefix for requests to protected endpoints.

An embeddings request must include a JSON body, for example:

```bash
curl -X POST "https://<space-host>/v1/embeddings" \
  -H "Authorization: Bearer <RAG_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"minilm-384-v1","input":"hello world","normalize_embeddings":true}'
```

For BGE retrieval queries, set `input_type` explicitly:

```bash
curl -X POST "https://<space-host>/v1/embeddings" \
  -H "Authorization: Bearer <ZIT_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-base-768-v1","input":"What courses does ZIT offer?","input_type":"query","normalize_embeddings":true}'
```

Rerank candidates for a query:

```bash
curl -X POST "https://<space-host>/v1/rerank" \
  -H "Authorization: Bearer <NEXUS_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"ms-marco-minilm-reranker-v1","query":"What courses does ZIT offer?","documents":["ZIT offers software engineering courses.","The canteen opens at 8am."]}'
```

Extract people and organisations from a text:

```bash
curl -X POST "https://<space-host>/v1/ner" \
  -H "Authorization: Bearer <NEXUS_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"text":"John Ibrahim works at Zibeh Institute of Technology in Jos."}'
```

The response contains one ordered vector per input, along with the model alias,
dimension and `usage.input_texts`. The API returns 400 for invalid input, 401
for invalid credentials, 413 for an oversized body, 415 for non-JSON bodies,
429 for rate limits, 503 for unavailable/full inference queues, and 504 for
request or inference timeouts.

The request timeout is 90 seconds total and the model-inference timeout is 60
seconds. Queue capacity, batch limits, and inference-thread counts can be tuned
with the variables in `.env.example`; an overloaded queue returns 503, and a
timed-out request returns 504. `/metrics` exposes per-model request, queue-wait,
and inference latency histograms plus queue-depth gauges. `/v1/models` and
`/v1/embeddings` publish typed request and response schemas in `/docs`.

## Deployment

This repository is synced to the Hugging Face Space `JohnAlbarkaIbrahim/SentimentScope`
via GitHub Actions on every push to `main`. The Space's `main` branch is an
intentional deployment mirror: the workflow force-replaces its tree with GitHub
`main` so no merges or stale Space files are retained. The token is sent through
a masked Git HTTP authorization header, not embedded in a remote URL.

The `Keep Hugging Face Space warm` workflow checks liveness and readiness every
30 minutes and can also be run manually. It uses only the public health routes,
so no API key or Hugging Face token is needed. This is best-effort: GitHub
scheduled runs may be delayed, and Hugging Face may still sleep free hardware.
For continuously available compute, use paid Space hardware as described in
[Hugging Face's lifecycle documentation](https://huggingface.co/docs/hub/spaces-overview#lifecycle-management).

The Hugging Face Docker build installs pinned runtime dependencies, downloads
the pinned embedding models, the pinned reranker and the pinned spaCy NER
pipeline, runs all tests with real-model smoke checks (none are skipped), and
only deploys if all tests pass. Application-source changes do not invalidate
the cached model-download layer.

Runtime and test dependencies are declared in `pyproject.toml` and pinned
transitively in `uv.lock`. Update direct pins and regenerate the lock with
`uv lock --python 3.11` before pushing dependency changes; the Docker build installs the
frozen runtime graph and keeps test-only packages out of the final image.
