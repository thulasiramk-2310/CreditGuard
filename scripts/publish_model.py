"""Publish the trained model as a GitHub Release for deployment.

Uploads models/model_pipeline.joblib and models/model_meta.json to a release
tagged ``model-<YYYYMMDD-HHMM>`` using the GitHub CLI, then prints the three
Railway service variables the Docker build needs (MODEL_URL, MODEL_SHA256,
MODEL_META_URL).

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
    repo = gh("repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner")
    base = f"https://github.com/{repo}/releases/download/{tag}"
    print("\nSet these Railway service variables, then redeploy:")
    print(f"  MODEL_URL={base}/{MODEL.name}")
    print(f"  MODEL_SHA256={sha}")
    print(f"  MODEL_META_URL={base}/{META.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
