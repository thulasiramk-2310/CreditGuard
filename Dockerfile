# syntax=docker/dockerfile:1
# CreditGuard-MLOps scoring API
#
# Local build (uses models/model_pipeline.joblib + model_meta.json if present):
#   docker build -t creditguard-api .
#   docker run -p 8000:8000 creditguard-api
#
# CI / Railway build (model is not in git): pass a URL and checksum and the
# model is downloaded and verified at build time.
#   docker build --build-arg MODEL_URL=https://.../model_pipeline.joblib \
#                --build-arg MODEL_SHA256=<sha256> \
#                --build-arg MODEL_META_URL=https://.../model_meta.json -t creditguard-api .
# For a private repo add a read-only token as a build secret (see below).
# The joblib file is a pickle — loading an unverified one can run arbitrary
# code — so a URL without a matching MODEL_SHA256 fails the build.
#
# With no model at all the image still builds and starts; /health reports
# model_loaded=false and /predict returns 503.
#
# To serve a different artifact without rebuilding, mount it (with its
# model_meta.json) and point MODEL_PATH at it:
#   docker run -p 8000:8000 -v "$PWD/models:/models" -e MODEL_PATH=/models/model_pipeline.joblib creditguard-api

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=60 \
    PIP_RETRIES=10 \
    PORT=8000

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/
COPY scripts/fetch_model.py scripts/fetch_model.py
# Model lock file, plus the verified model CI stages here before `railway up`.
COPY deploy/ deploy/
# Local artifacts, if any (.dockerignore keeps only the serving files).
COPY models/ models/

ARG MODEL_URL=""
ARG MODEL_SHA256=""
ARG MODEL_META_URL=""
# A token for private release assets comes in as a build secret, never an ARG:
# ARG values are recorded in the image history, secrets are not.
#   docker build --secret id=MODEL_TOKEN,env=MODEL_TOKEN ...
RUN --mount=type=secret,id=MODEL_TOKEN,env=MODEL_TOKEN,required=false \
    python scripts/fetch_model.py

RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)" || exit 1

# sh -c so $PORT (set by Railway at deploy time) is expanded; exec keeps
# uvicorn as PID 1 so it receives SIGTERM and shuts down cleanly.
CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT}"]
