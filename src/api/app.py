"""CreditGuard FastAPI service.

Endpoints:
- GET  /health   model status, version, feature count, active threshold
- POST /predict  score one applicant -> probability, APPROVE/DECLINE, risk band, SHAP
- GET  /metrics  Prometheus metrics (see src/api/metrics.py)

The model is loaded once at startup. If the artifact is missing (model not yet
trained) the app still starts and /health reports ``model_loaded: false`` — so
container health checks and CI can run without a model present.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.config import RISK_BAND_HIGH, RISK_BAND_LOW
from src.api import metrics
from src.api.model_service import ModelService
from src.api.schemas import (
    Explanation,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

service = ModelService()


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


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Train first.")
    try:
        prob = service.predict_proba(req.applicant)
        explanation = service.explain(req.applicant)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Scoring failed: {exc}") from exc

    decision = "DECLINE" if prob >= service.threshold else "APPROVE"
    metrics.SCORES.observe(prob)
    metrics.DECISIONS.labels(decision).inc()
    metrics.MISSING_SHARE.observe(service.missing_share(req.applicant))
    return PredictResponse(
        default_probability=round(prob, 4),
        decision=decision,
        risk_label=risk_label(prob),
        threshold=service.threshold,
        explanation=Explanation(**explanation),
    )
