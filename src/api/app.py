"""CreditGuard FastAPI service.

Endpoints:
- GET  /health   model status, version, feature count, active threshold
- POST /predict  score one applicant -> probability, APPROVE/DECLINE, risk band, SHAP
- GET  /metrics  Prometheus metrics (see src/api/metrics.py)
- GET  /         demo UI: score an applicant, model card, drift, retraining,
                 2021-2026 simulation, fairness (src/api/static/)
- POST /predict/simple  plain-language form -> same scoring (src/api/simple.py)
- GET  /dashboard  aggregate report data behind the UI (no applicant rows)

The model is loaded once at startup. If the artifact is missing (model not yet
trained) the app still starts and /health reports ``model_loaded: false`` — so
container health checks and CI can run without a model present.
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.config import RISK_BAND_HIGH, RISK_BAND_LOW
from src.api import metrics
from src.api.model_service import ModelService
from src.api.simple import FEATURE_LABELS, SimpleApplicant, to_features
from src.api.schemas import (
    Explanation,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

service = ModelService()
STATIC_DIR = Path(__file__).parent / "static"


def risk_label(prob: float) -> str:
    if prob >= RISK_BAND_HIGH:
        return "HIGH"
    if prob >= RISK_BAND_LOW:
        return "MEDIUM"
    return "LOW"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        service.load()
    except Exception as exc:  # noqa: BLE001 - startup must not crash on missing model
        print(f"[startup] model not loaded: {exc}")
    metrics.MODEL_LOADED.set(1 if service.is_loaded else 0)
    metrics.THRESHOLD.set(service.threshold)
    yield


app = FastAPI(
    title="CreditGuard-MLOps",
    description="Explainable loan-default risk scoring.",
    version="0.2.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def record_request(request: Request, call_next):
    endpoint = metrics.endpoint_label(request.url.path)
    start = time.perf_counter()
    response = await call_next(request)
    metrics.LATENCY.labels(endpoint).observe(time.perf_counter() - start)
    metrics.REQUESTS.labels(endpoint, str(response.status_code)).inc()
    return response


@app.get("/metrics")
def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=service.is_loaded,
        model_source=str(service.model_path) if service.is_loaded else None,
        n_features_in=service.n_features_in,
        threshold=service.threshold,
        threshold_source=service.threshold_source,
    )


def score(applicant: dict[str, Any]) -> PredictResponse:
    """Score one applicant (shared by /predict and /predict/simple)."""
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Train first.")
    try:
        prob = service.predict_proba(applicant)
        explanation = service.explain(applicant)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Scoring failed: {exc}") from exc

    decision = "DECLINE" if prob >= service.threshold else "APPROVE"
    metrics.SCORES.observe(prob)
    metrics.DECISIONS.labels(decision).inc()
    metrics.MISSING_SHARE.observe(service.missing_share(applicant))
    return PredictResponse(
        default_probability=round(prob, 4),
        decision=decision,
        risk_label=risk_label(prob),
        threshold=service.threshold,
        explanation=Explanation(**explanation),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    return score(req.applicant)


@app.get("/predict", include_in_schema=False)
def predict_help() -> JSONResponse:
    # Browsers send GET; scoring needs a POST with the applicant's data.
    return JSONResponse({
        "detail": "POST an applicant here: {\"applicant\": {feature: value, ...}}. "
                  "Try the demo UI at / or the interactive docs at /docs.",
    })


@app.post("/predict/simple", response_model=PredictResponse)
def predict_simple(req: SimpleApplicant) -> PredictResponse:
    """Score a plain-language applicant (maps onto the model's key features)."""
    return score(to_features(req))


@app.get("/feature-labels", include_in_schema=False)
def feature_labels() -> dict[str, str]:
    return FEATURE_LABELS


@app.get("/dashboard", include_in_schema=False)
def dashboard() -> dict:
    path = STATIC_DIR / "dashboard.json"
    return json.loads(path.read_text()) if path.exists() else {}


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
