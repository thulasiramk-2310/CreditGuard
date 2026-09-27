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
