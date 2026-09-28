"""Prometheus metrics for the CreditGuard API (scraped at GET /metrics).

Operational: request count and latency per endpoint and status.
Model: distribution of predicted default probability (a live score-drift
signal), APPROVE/DECLINE counts (approval-rate drift), and the share of the
model's input features missing per request (data-quality drift: an upstream
system that stops sending a field shows up here first).
"""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "creditguard_requests_total", "HTTP requests.", ["endpoint", "status"]
)
LATENCY = Histogram(
    "creditguard_request_latency_seconds", "Request latency.", ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
SCORES = Histogram(
    "creditguard_default_probability", "Predicted default probability.",
    buckets=(0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0),
)
DECISIONS = Counter(
    "creditguard_decisions_total", "Credit decisions.", ["decision"]
)
MISSING_SHARE = Histogram(
    "creditguard_missing_feature_share", "Share of model features missing per request.",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0),
)
MODEL_LOADED = Gauge("creditguard_model_loaded", "1 if a model is loaded.")
THRESHOLD = Gauge("creditguard_decision_threshold", "Active decision threshold.")

# Only these paths get their own label; anything else is grouped, so random
# URLs cannot blow up label cardinality.
KNOWN_ENDPOINTS = {"/", "/health", "/predict", "/predict/simple", "/metrics", "/dashboard"}


def endpoint_label(path: str) -> str:
    return path if path in KNOWN_ENDPOINTS else "other"
