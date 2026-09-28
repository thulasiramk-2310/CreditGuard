"""API tests — hermetic: a tiny model is trained on synthetic fixtures and
pointed at the service, so no real artifact or dataset is required."""
import json
import math

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.api import app as appmod
from src.api.model_service import ModelService
from src.features.pipeline import build_training_pipeline, split_feature_columns


def _json_safe(d):
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


@pytest.fixture
def trained_model_path(tmp_path, train_df):
    num, cat = split_feature_columns(train_df)
    y = train_df["TARGET"]
    X = train_df.drop(columns=["TARGET"])
    pipe = build_training_pipeline(num, cat, LogisticRegression(max_iter=200))
    pipe.fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump(pipe, path)
    return path, X


def test_predict_returns_score_and_label(trained_model_path):
    path, X = trained_model_path
    appmod.service.model_path = path
    with TestClient(appmod.app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        row = _json_safe(X.iloc[0].to_dict())
        resp = client.post("/predict", json={"applicant": row})
        assert resp.status_code == 200
        body = resp.json()
        assert 0.0 <= body["default_probability"] <= 1.0
        assert body["risk_label"] in {"LOW", "MEDIUM", "HIGH"}
        assert body["decision"] in {"APPROVE", "DECLINE"}
        assert "explanation" in body


def test_json_null_scores_same_as_nan(trained_model_path):
    """A JSON null must be treated as missing, exactly like NaN in training.
    Regression: None categoricals were target-encoded as an unseen category."""
    path, X = trained_model_path
    service = ModelService(model_path=path)
    service.load()
    frame = X.iloc[[0]].copy()
    frame[["CODE_GENDER", "NAME_INCOME_TYPE", "AMT_ANNUITY"]] = np.nan
    expected = service.pipeline.predict_proba(frame)[0, 1]

    applicant = _json_safe(frame.iloc[0].to_dict())
    assert applicant["CODE_GENDER"] is None
    assert service.predict_proba(applicant) == pytest.approx(expected, abs=1e-12)


def test_tuned_threshold_from_meta_drives_decision(trained_model_path):
    path, X = trained_model_path
    row = {"applicant": _json_safe(X.iloc[0].to_dict())}
    appmod.service.model_path = path
    meta = path.with_name("model_meta.json")

    for threshold, expected in ((0.0001, "DECLINE"), (0.9999, "APPROVE")):
        meta.write_text(json.dumps({"decision_threshold": threshold}))
        with TestClient(appmod.app) as client:
            health = client.get("/health").json()
            assert health["threshold"] == threshold
            assert health["threshold_source"] == str(meta)
            body = client.post("/predict", json=row).json()
            assert body["threshold"] == threshold
            assert body["decision"] == expected


def test_default_threshold_without_meta(trained_model_path):
    path, _ = trained_model_path
    appmod.service.model_path = path
    with TestClient(appmod.app) as client:
        health = client.get("/health").json()
        assert health["threshold"] == 0.5
        assert health["threshold_source"] == "default"


def test_predict_tolerates_missing_history_columns(trained_model_path):
    path, X = trained_model_path
    appmod.service.model_path = path
    with TestClient(appmod.app) as client:
        # Send only a handful of columns; the rest are reindexed to NaN + imputed.
        partial = _json_safe(X.iloc[0].to_dict())
        partial = dict(list(partial.items())[:5])
        resp = client.post("/predict", json={"applicant": partial})
        assert resp.status_code == 200


def test_predict_shap_explanation_names_real_features(tmp_path, train_df):
    """Tree model -> SHAP path runs; every factor names a real input column."""
    pytest.importorskip("shap")
    from lightgbm import LGBMClassifier

    num, cat = split_feature_columns(train_df)
    X = train_df.drop(columns=["TARGET"])
    pipe = build_training_pipeline(num, cat, LGBMClassifier(n_estimators=20, verbose=-1))
    pipe.fit(X, train_df["TARGET"])
    path = tmp_path / "tree.joblib"
    joblib.dump(pipe, path)

    appmod.service.model_path = path
    with TestClient(appmod.app) as client:
        resp = client.post("/predict", json={"applicant": _json_safe(X.iloc[0].to_dict())})
        assert resp.status_code == 200
        expl = resp.json()["explanation"]
        assert expl["note"] is None
        factors = expl["top_risk_factors"] + expl["top_protective_factors"]
        assert factors
        assert {f["feature"] for f in factors} <= set(num + cat)


def test_health_ok_when_model_missing(tmp_path):
    appmod.service.model_path = tmp_path / "does_not_exist.joblib"
    with TestClient(appmod.app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is False
        # Predict should refuse cleanly, not crash.
        assert client.post("/predict", json={"applicant": {}}).status_code == 503


def test_metrics_endpoint_exposes_request_and_model_metrics(trained_model_path):
    path, X = trained_model_path
    appmod.service.model_path = path
    with TestClient(appmod.app) as client:
        client.post("/predict", json={"applicant": _json_safe(X.iloc[0].to_dict())})
        resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text
    for name in ("creditguard_requests_total", "creditguard_request_latency_seconds",
                 "creditguard_default_probability", "creditguard_decisions_total",
                 "creditguard_missing_feature_share", "creditguard_model_loaded"):
        assert name in body
    assert 'endpoint="/predict",status="200"' in body


def test_missing_share_counts_absent_and_null_features(trained_model_path):
    path, X = trained_model_path
    service = ModelService(model_path=path)
    service.load()
    full = X.iloc[0].to_dict()
    assert service.missing_share({}) == 1.0
    half = {k: v for i, (k, v) in enumerate(full.items()) if i % 2 == 0}
    assert 0.3 < service.missing_share(half) < 0.7


def test_simple_form_maps_to_model_features():
    from src.api.simple import SimpleApplicant, to_features

    f = to_features(SimpleApplicant(age_years=40, loan_amount=30000, monthly_instalment=2500,
                                    n_instalments=12, avg_days_late=10, months_since_rejection=2))
    assert f["birth_259D_min"] == pytest.approx(-40 * 365.25)
    assert f["pmts_dpd_303P_mean"] == 10 and f["maxdpdtolerance_577P_mean"] == 20
    assert f["lastrejectdate_50D"] < 0
    assert "residualamount_856A_mean" not in f  # left empty -> treated as no record


def test_predict_simple_scores_and_validates(trained_model_path):
    path, _ = trained_model_path
    appmod.service.model_path = path
    with TestClient(appmod.app) as client:
        ok = client.post("/predict/simple", json={"age_years": 40, "loan_amount": 30000,
                                                  "monthly_instalment": 2500, "n_instalments": 12})
        assert ok.status_code == 200 and ok.json()["decision"] in {"APPROVE", "DECLINE"}
        bad = client.post("/predict/simple", json={"age_years": 12, "loan_amount": 1,
                                                   "monthly_instalment": 1, "n_instalments": 12})
        assert bad.status_code == 422


def test_ui_pages_served(trained_model_path):
    path, _ = trained_model_path
    appmod.service.model_path = path
    with TestClient(appmod.app) as client:
        root = client.get("/")
        assert root.status_code == 200 and "CreditGuard" in root.text
        assert client.get("/predict").status_code == 200  # browser GET gets guidance, not 405
        assert isinstance(client.get("/dashboard").json(), dict)
        assert client.get("/feature-labels").json()["annuity_780A"] == "Monthly instalment"
