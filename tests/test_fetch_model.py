"""Build-time model download must verify the checksum before writing the pickle."""
import hashlib
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_model.py"


@pytest.fixture
def fetch(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fetch_model", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    monkeypatch.setattr(mod, "DEPLOY", tmp_path / "no-deploy")
    for var in ("MODEL_URL", "MODEL_SHA256", "MODEL_META_URL"):
        monkeypatch.delenv(var, raising=False)
    return mod


@pytest.fixture
def artifact(tmp_path):
    src = tmp_path / "src.joblib"
    src.write_bytes(b"fake model bytes")
    return src.as_uri(), hashlib.sha256(b"fake model bytes").hexdigest()


def test_no_url_is_a_noop(fetch, tmp_path):
    assert fetch.main() == 0
    assert not (tmp_path / "models").exists()


def test_matching_checksum_writes_model(fetch, artifact, tmp_path, monkeypatch):
    url, sha = artifact
    monkeypatch.setenv("MODEL_URL", url)
    monkeypatch.setenv("MODEL_SHA256", sha)
    assert fetch.main() == 0
    assert (tmp_path / "models" / "model_pipeline.joblib").read_bytes() == b"fake model bytes"


def test_wrong_checksum_fails_and_writes_nothing(fetch, artifact, tmp_path, monkeypatch):
    url, _ = artifact
    monkeypatch.setenv("MODEL_URL", url)
    monkeypatch.setenv("MODEL_SHA256", "0" * 64)
    assert fetch.main() == 1
    assert not (tmp_path / "models" / "model_pipeline.joblib").exists()


def test_url_without_checksum_is_refused(fetch, artifact, monkeypatch):
    url, _ = artifact
    monkeypatch.setenv("MODEL_URL", url)
    assert fetch.main() == 1


def test_staged_model_installed_when_lock_matches(fetch, tmp_path, monkeypatch):
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    (deploy / "model_pipeline.bin").write_bytes(b"staged model")
    (deploy / "model_meta.json").write_text('{"decision_threshold": 0.1}')
    (deploy / "model.lock.json").write_text(
        '{"release_tag": "model-x", "sha256": "%s"}' % hashlib.sha256(b"staged model").hexdigest())
    monkeypatch.setattr(fetch, "DEPLOY", deploy)
    assert fetch.main() == 0
    assert (tmp_path / "models" / "model_pipeline.joblib").read_bytes() == b"staged model"
    assert (tmp_path / "models" / "model_meta.json").exists()


def test_staged_model_rejected_on_checksum_mismatch(fetch, tmp_path, monkeypatch):
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    (deploy / "model_pipeline.bin").write_bytes(b"tampered")
    (deploy / "model.lock.json").write_text('{"release_tag": "model-x", "sha256": "%s"}' % ("0" * 64))
    monkeypatch.setattr(fetch, "DEPLOY", deploy)
    assert fetch.main() == 1
    assert not (tmp_path / "models" / "model_pipeline.joblib").exists()
