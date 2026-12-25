# ---------------------------------------------------------------------------
# Stage 1: build + test
#   - installs pinned dependencies
#   - downloads pinned embedding models, the pinned reranker and the pinned
#     spaCy NER pipeline into the caches
#   - runs the full pytest suite (fails the build if any test fails)
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /build

RUN python -m pip install --no-cache-dir uv==0.13.9
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-default-groups

# Keep model revisions in the Python registry as the single source of truth.
COPY app/__init__.py app/config.py ./app/

# Download pinned embedding models during the Hugging Face build (not locally).
RUN python -c "from sentence_transformers import SentenceTransformer; \
    from app.config import MODEL_REGISTRY; \
    [SentenceTransformer(cfg['model_id'], revision=cfg['revision'], device='cpu') \
     for cfg in MODEL_REGISTRY.values()]"

# Download the pinned cross-encoder reranker the same way.
RUN python -c "from sentence_transformers import CrossEncoder; \
    from app.config import RERANKER_MODEL_ID, RERANKER_REVISION; \
    CrossEncoder(RERANKER_MODEL_ID, revision=RERANKER_REVISION, device='cpu')"

# Install the pinned spaCy NER pipeline wheel. The sha256 fragment is checked
# by pip, so rebuilds cannot silently pick up a different pipeline release.
RUN python -m pip install --no-cache-dir \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl#sha256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"

# Keep test tooling out of the runtime environment.
RUN uv export --frozen --only-group test --no-emit-project \
      --format requirements.txt --output-file /tmp/requirements-test.txt \
    && /opt/venv/bin/python -m pip install --no-cache-dir \
      --target=/opt/test-deps -r /tmp/requirements-test.txt

COPY app ./app
COPY tests ./tests

# Run the complete test suite; a failure fails the Docker build.
RUN PYTHONPATH=/opt/test-deps /opt/venv/bin/python -m pytest

# ---------------------------------------------------------------------------
# Stage 2: runtime
#   - copies tested app, installed dependencies and model cache
#   - runs as non-root UID 1000
#   - one Uvicorn worker on port 7860
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN useradd -m -u 1000 appuser

COPY --from=build /opt/venv /opt/venv
COPY --from=build --chown=1000:1000 /root/.cache/huggingface /home/appuser/.cache/huggingface
COPY --from=build --chown=1000:1000 /build/app ./app

USER appuser
EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
