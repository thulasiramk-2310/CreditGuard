# CreditGuard-MLOps scoring API
#
# Build (model must exist at models/model_pipeline.joblib — run training first):
#   docker build -t creditguard-api .
# Run:
#   docker run -p 8000:8000 creditguard-api
#
# The model is baked into the image. To serve a different artifact without
# rebuilding, mount it (with its model_meta.json) and point MODEL_PATH at it:
#   docker run -p 8000:8000 -v "$PWD/models:/models" -e MODEL_PATH=/models/model_pipeline.joblib creditguard-api

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/
# model_meta.jso[n] is a glob so the build still works before the threshold
# is tuned (the API then falls back to 0.5).
COPY models/model_pipeline.joblib models/model_meta.jso[n] models/

RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)" || exit 1

# sh -c so $PORT (set by Railway at deploy time) is expanded; exec keeps
# uvicorn as PID 1 so it receives SIGTERM and shuts down cleanly.
CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT}"]
