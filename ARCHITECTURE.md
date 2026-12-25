# Architecture: Embedding Inference Service

## Deployment topology

```text
Existing RAG application (Render)
        |
        | POST /v1/embeddings
        | model=minilm-384-v1
        | RAG_API_KEY
        v
Hugging Face Docker Space
        |
        +-- FastAPI API
        |
        +-- Authentication / validation / rate limits
        |
        +-- Bounded MiniLM queue
        |       |
        |       +-- all-MiniLM-L6-v2 (384 dimensions)
        |
        +-- Bounded BGE queue
                |
                +-- BAAI/bge-base-en-v1.5 (768 dimensions)

ZIT assistant backend
        |
        | POST /v1/embeddings
        | model=bge-base-768-v1
        | ZIT_API_KEY
        v
Same Hugging Face API
        ^
        | POST /v1/embeddings, /v1/rerank, /v1/ner
        | NEXUS_API_KEY
        |
Nexus audit query layer
```

## Process model

One application process, one Uvicorn worker, four model instances, one
controlled CPU inference worker for embeddings. Do not start multiple Uvicorn
workers because that duplicates model memory and in-process queue state.

Load models in FastAPI lifespan startup. Readiness remains false until all
four models and the inference worker are ready.

## Scheduling

Use two bounded queues and one inference worker. BGE gets preferential scheduling because it serves the public-facing ZIT assistant, while MiniLM traffic is expected to be low. Use a fairness rule so MiniLM cannot starve.

Batch multiple texts from a request. The default request cap is 8 MiniLM texts
and 8 BGE texts; each cap must not exceed the scheduler's maximum inference
batch size. Micro-batch across waiting requests for a short, configurable
collection window without exceeding that batch size. Set strict queue capacity,
per-request batch limits and timeouts. The total request deadline includes queue
wait and inference; model inference has its own deadline. When capacity is
exhausted, reject quickly with HTTP 503 and a retry hint. Do not create an
unbounded backlog.

Rerank does not use the embedding queues. It runs off the event loop in a
thread, scores its pairs in internal batches of 16, and at most one rerank
call scores at a time, so a heavy rerank call cannot run in parallel with
another rerank call. It still shares CPU with the embedding worker while it
runs. NER is lightweight and runs off the event loop in a thread with no
queue and no concurrency cap. Both use the same request and inference
timeouts as embeddings.

The single inference thread runs model encoding outside the async event loop. Timed-out Python thread work cannot be forcibly cancelled, so the worker waits for it to finish before starting another batch; this preserves the one-inference-at-a-time guarantee. Limit PyTorch intra-op and inter-op CPU threads to configured values. Benchmark these values on the actual Space after deployment; do not assume local performance.

## Model registry

| Alias | Repository | Output dimension |
|---|---|---:|
| `minilm-384-v1` | `sentence-transformers/all-MiniLM-L6-v2` | 384 |
| `bge-base-768-v1` | `BAAI/bge-base-en-v1.5` | 768 |

Both model revisions must be immutable commit hashes. The service rejects unknown aliases. The API never accepts arbitrary model repository names.

MiniLM is deprecated. New clients must use BGE. MiniLM stays fully working
until the real-estate backend migrates off it; its removal is gated on that
migration being verified live.

| Alias | Repository | Purpose |
|---|---|---|
| `ms-marco-minilm-reranker-v1` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Rerank candidates for a query |
| `spacy-en-core-web-sm-v1` | `en_core_web_sm` 3.8.0 | PERSON and ORG extraction |

The reranker revision is an immutable commit hash, like the embedding
revisions. The NER pipeline is a pinned wheel release with a sha256 checked
by pip at build time.

## Request semantics

- MiniLM input is passed unchanged. Normalization is controlled by the request to preserve existing RAG behaviour.
- BGE query input receives the model's documented retrieval query instruction.
- BGE document input receives no query instruction.
- BGE document and query vectors must use the same model revision and compatible normalization.
- Input order is preserved in the response.
- Oversized batches are rejected with `400`; callers should split document
  collections into bounded requests rather than create an unbounded server-side
  fan-out or response.
- Validate the model-tokenizer count on the final formatted input (including special tokens and the BGE query prefix), without truncation. The configured token ceiling cannot exceed the models' 512-token sequence limit.
- Rerank returns one raw cross-encoder score per candidate, in input order.
  The service never reorders candidates; the caller sorts by score. Each
  query plus candidate pair is checked against the 512 token limit and
  rejected, not truncated, when over it.
- NER returns only PERSON and ORG spans, each with the span text, label, and
  character offsets into the input. Other entity types are dropped.
- Every response reports the model alias and dimensions.

## Reliability

- Liveness reports whether the process is alive.
- Readiness reports whether all four models and the worker are ready.
- A model load failure prevents readiness and is logged with a safe error message.
- Requests are rejected while not ready.
- A single model inference error must not silently return a fabricated vector.
- Do not silently switch models or dimensions.
- Structured logs include request ID, client label, model alias, input count, queue wait, inference duration, total duration and status.
- Metrics include fixed-bucket per-model request, queue-wait and inference
  histograms, plus queue-depth gauges. Labels are limited to registered model
  aliases to avoid high-cardinality telemetry.
- Never log raw input, API keys, authorization headers or embeddings.

## Resource expectations

The existing Space is the fixed deployment target. Its currently allocated CPU and memory must be verified in its settings before deployment. The design uses CPU inference and one worker to avoid duplicate model memory and uncontrolled contention.

Measured locally on 25 Dec 2026 on a 4 vCPU machine with the service thread
settings: all four models resident use about 1.0GB of process memory, and a
50 candidate rerank call takes about 0.4 seconds while NER on a full length
text takes about 0.1 seconds. The Space has 16GB, so there is wide headroom.
Re-measure on the Space after deployment; do not assume local performance.

The architecture improves throughput through batching and admission control; it cannot create additional CPU capacity. If sustained demand exceeds the Space's inference capacity, requests must be rejected or the Space must be upgraded. Do not disguise overload by allowing queues to grow without bound.
