"""Download the serving model at Docker build time, verified by SHA-256.

Reads build args from the environment:
  MODEL_URL       URL of model_pipeline.joblib (optional)
  MODEL_SHA256    required when MODEL_URL is set
  MODEL_META_URL  URL of model_meta.json (optional; tuned threshold)
  MODEL_TOKEN     bearer token for private GitHub release assets (optional);
                  use the API asset URLs printed by scripts/publish_model.py

No MODEL_URL: if CI staged a model in deploy/ (see .github/workflows/ci.yml),
verify it against deploy/model.lock.json and install it; otherwise do nothing
(local builds copy models/ instead).
A checksum mismatch or a URL without a checksum fails the build: the file is a
pickle, and unpickling an unverified file can run arbitrary code.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DEPLOY = ROOT / "deploy"


class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """GitHub redirects asset downloads to a signed storage URL. Forwarding the
    token there leaks it and is rejected (two auth mechanisms), so drop it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.remove_header("Authorization")
        return new


def download(url: str) -> bytes:
    token = os.environ.get("MODEL_TOKEN", "").strip()
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/octet-stream")
    opener = urllib.request.build_opener(_StripAuthOnRedirect)
    with opener.open(req, timeout=120) as resp:
        return resp.read()


def install_staged() -> int:
    """Install a model CI placed in deploy/, verified against the lock file."""
    staged = DEPLOY / "model_pipeline.bin"
    if not staged.exists():
        print("fetch_model: no MODEL_URL and no staged model, using models/ from the build context")
        return 0
    lock = json.loads((DEPLOY / "model.lock.json").read_text())
    data = staged.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != lock["sha256"]:
        print(f"fetch_model: staged model checksum {actual} != lock {lock['sha256']}",
              file=sys.stderr)
        return 1
    MODELS.mkdir(exist_ok=True)
    (MODELS / "model_pipeline.joblib").write_bytes(data)
    meta = DEPLOY / "model_meta.json"
    if meta.exists():
        (MODELS / "model_meta.json").write_bytes(meta.read_bytes())
    print(f"fetch_model: staged model {lock['release_tag']} verified and installed")
    return 0


def main() -> int:
    url = os.environ.get("MODEL_URL", "").strip()
    if not url:
        return install_staged()
    expected = os.environ.get("MODEL_SHA256", "").strip().lower()
    if not expected:
        print("fetch_model: MODEL_URL given without MODEL_SHA256 — refusing to load "
              "an unverified pickle", file=sys.stderr)
        return 1

    data = download(url)
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        print(f"fetch_model: checksum mismatch: expected {expected}, got {actual}",
              file=sys.stderr)
        return 1
    MODELS.mkdir(exist_ok=True)
    (MODELS / "model_pipeline.joblib").write_bytes(data)
    print(f"fetch_model: model verified ({len(data):,} bytes, sha256 {actual[:12]}...)")

    meta_url = os.environ.get("MODEL_META_URL", "").strip()
    if meta_url:
        (MODELS / "model_meta.json").write_bytes(download(meta_url))
        print("fetch_model: model_meta.json downloaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
