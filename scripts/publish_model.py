"""Publish the trained model as a GitHub Release for deployment.

Uploads models/model_pipeline.joblib and models/model_meta.json to a release
tagged ``model-<YYYYMMDD-HHMM>`` using the GitHub CLI, and writes
``deploy/model.lock.json`` (release tag + SHA-256). Commit the lock file: CI
downloads exactly that release, verifies the checksum and ships the model with
the Railway deploy. (It also prints MODEL_URL/MODEL_SHA256/MODEL_META_URL for
building an image by hand.)

The model is trained on data whose license forbids redistribution. The model
file itself is not the data, but keep the repository private if in doubt.

Run (needs `gh auth login`):
    python scripts/publish_model.py
    python scripts/publish_model.py --dry-run   # checksum + planned tag only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "model_pipeline.joblib"
META = ROOT / "models" / "model_meta.json"
LOCK = ROOT / "deploy" / "model.lock.json"


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for path in (MODEL, META):
        if not path.exists():
            print(f"missing {path} — train first", file=sys.stderr)
            return 1
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    meta = json.loads(META.read_text())
    tag = f"model-{datetime.now():%Y%m%d-%H%M}"
    auc = meta.get("holdout_metrics", {}).get("auc")
    notes = (f"{meta.get('model_type')} on {meta.get('dataset', 'unknown data')}; "
             f"holdout AUC {auc:.4f}; threshold {meta['decision_threshold']:.4f}; "
             f"sha256 {sha}")
    print(f"tag {tag}\n{notes}")
    if args.dry_run:
        return 0

    gh("release", "create", tag, str(MODEL), str(META), "--title", tag, "--notes", notes)
    LOCK.parent.mkdir(exist_ok=True)
    LOCK.write_text(json.dumps({"release_tag": tag, "sha256": sha,
                                "model_type": meta.get("model_type"),
                                "dataset": meta.get("dataset"),
                                "holdout_auc": auc}, indent=2) + "\n")
    print(f"wrote {LOCK.relative_to(ROOT)} - commit it to deploy this model")
    repo = gh("repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner")
    private = gh("repo", "view", "--json", "visibility", "-q", ".visibility") == "PRIVATE"
    if private:
        # Private assets are only reachable through the API with a token.
        assets = json.loads(gh("api", f"repos/{repo}/releases/tags/{tag}"))["assets"]
        urls = {a["name"]: a["url"] for a in assets}
    else:
        base = f"https://github.com/{repo}/releases/download/{tag}"
        urls = {p.name: f"{base}/{p.name}" for p in (MODEL, META)}
    print("\nCI deploy: commit the lock file and push - nothing else needed.")
    print("Manual image build instead: pass these build args")
    print(f"  MODEL_URL={urls[MODEL.name]}")
    print(f"  MODEL_SHA256={sha}")
    print(f"  MODEL_META_URL={urls[META.name]}")
    if private:
        print("  (private repo: MODEL_URL needs MODEL_TOKEN in the build environment -")
        print("   prefer the CI path, which needs no extra token)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
