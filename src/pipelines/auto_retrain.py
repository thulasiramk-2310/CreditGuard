"""Automated retraining job — what the weekly scheduler runs, no human steps.

1. **New data?** Finds the newest labelled week in the feature table and
   compares it with the weeks the champion was trained on
   (``trained_through_week`` in its model_meta.json) and with the last week an
   earlier run already checked. Fewer than ``--min-new-weeks`` new labelled
   weeks -> nothing to do.
2. **Plans the windows** itself: the evaluation window is the newest
   ``--eval-len`` weeks the champion never saw; the drift reference is the last
   ``--ref-len`` weeks the champion was trained on.
3. **Runs the Phase 6 loop** (``src.pipelines.retrain``): drift check -> no
   drift, stop; drift -> challenger, head-to-head, promotion gates.
4. **Ships a promotion**: publishes the model as a GitHub Release
   (``scripts/publish_model.py`` writes ``deploy/model.lock.json``), commits
   only the lock file and pushes. CI then tests, builds and deploys it to
   Railway. ``--no-push`` stops after publishing (lock file left for review).

Every run appends to ``logs/auto_retrain.log`` and writes a decision record to
``reports/auto_retrain_<time>.json``. A lock file stops overlapping runs.

Scheduled weekly by ``scripts/schedule_retrain.ps1`` (Windows Task Scheduler);
the training data may not leave this machine (competition license), so the job
runs where the data is.

Run:
    python -m src.pipelines.auto_retrain                  # what the scheduler runs
    python -m src.pipelines.auto_retrain --plan-only      # show the decision inputs
    # replay on history: 2019 champion, data "as of" May 2020 (never promotes)
    python -m src.pipelines.auto_retrain --champion-path models/backtest/model_pipeline.joblib --as-of-week 73
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from src.config import MODEL_META_FILENAME, MODEL_PIPELINE_PATH, PROJECT_ROOT

LOG_PATH = PROJECT_ROOT / "logs" / "auto_retrain.log"
STATE_PATH = PROJECT_ROOT / "reports" / "auto_retrain_state.json"
LOCK_PATH = PROJECT_ROOT / "reports" / "auto_retrain.lock"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOCK_FILE = "deploy/model.lock.json"
STALE_LOCK_HOURS = 12


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def plan_windows(trained_through: int, latest: int, last_checked: int | None,
                 *, eval_len: int, ref_len: int, min_new: int) -> dict:
    """Decide whether there is enough new labelled data and which weeks to use.

    Weeks after ``trained_through`` are unseen by the champion. Weeks up to
    ``last_checked`` were already evaluated by an earlier run, so they do not
    count as new again (otherwise the job would retrain every week on the
    same window).
    """
    seen = max(trained_through, last_checked if last_checked is not None else -1)
    new = latest - seen
    if new < min_new:
        return {"run": False, "new_weeks": max(new, 0),
                "reason": f"{max(new, 0)} new labelled week(s) since week {seen}; "
                          f"need {min_new}"}
    eval_start = max(trained_through + 1, latest - eval_len + 1)
    return {"run": True, "new_weeks": new,
            "eval_weeks": [eval_start, latest],
            "reference_weeks": [max(0, trained_through - ref_len + 1), trained_through]}


def latest_labelled_week() -> int:
    import polars as pl
    from src.features.crms_build import load_config
    return int(pl.scan_parquet(PROJECT_ROOT / load_config()["output"])
               .select(pl.col("WEEK_NUM").max()).collect().item())


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def ship(push: bool) -> str:
    """Publish the promoted model and hand it to CI; returns what was done."""
    out = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "publish_model.py")],
                         cwd=PROJECT_ROOT, check=True, capture_output=True, text=True).stdout
    tag = next((ln.split()[1] for ln in out.splitlines() if ln.startswith("tag ")), "?")
    log(f"published release {tag}")
    if not push:
        return f"published {tag}; {LOCK_FILE} updated, not pushed (--no-push)"
    if git("rev-parse", "--abbrev-ref", "HEAD") != "main":
        return f"published {tag}; not on main, lock file left uncommitted"
    git("pull", "--ff-only", "--quiet")
    git("add", LOCK_FILE)
    # Commit only the lock file, whatever else is modified in the work tree.
    git("commit", "--quiet", "-m", f"deploy: auto-promoted model {tag}", "--", LOCK_FILE)
    git("push", "--quiet")
    return f"published {tag}; lock file committed and pushed - CI deploys it"


def run(args) -> dict:
    champion_path = Path(args.champion_path)
    meta = json.loads(champion_path.with_name(MODEL_META_FILENAME).read_text())
    if "trained_through_week" not in meta:
        raise SystemExit(f"{champion_path.with_name(MODEL_META_FILENAME)} has no "
                         "trained_through_week - retrain with src.models.train_crms")
    production = champion_path.resolve() == MODEL_PIPELINE_PATH.resolve()
    simulate = args.as_of_week is not None or not production
    latest = args.as_of_week if args.as_of_week is not None else latest_labelled_week()
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() and not simulate else {}

    plan = plan_windows(meta["trained_through_week"], latest, state.get("last_checked_week"),
                        eval_len=args.eval_len, ref_len=args.ref_len, min_new=args.min_new_weeks)
    record = {"started_at": datetime.now().isoformat(timespec="seconds"),
              "champion_path": str(champion_path), "simulation": simulate,
              "champion_trained_through_week": meta["trained_through_week"],
              "latest_labelled_week": latest, "plan": plan}
    log(f"champion trained through week {meta['trained_through_week']}, "
        f"newest labelled week {latest}" + (" (simulation)" if simulate else ""))
    if not plan["run"]:
        record["decision"] = "skipped: " + plan["reason"]
        log(record["decision"])
        return record
    log(f"{plan['new_weeks']} new week(s): evaluate weeks {plan['eval_weeks']}, "
        f"drift reference weeks {plan['reference_weeks']}")
    if args.plan_only:
        record["decision"] = "plan only"
        return record

    from src.pipelines import retrain  # MLflow / training stack only when needed
    result = retrain.run(SimpleNamespace(
        eval_weeks=plan["eval_weeks"], reference_weeks=plan["reference_weeks"],
        train_sample=args.train_sample, drift_sample=args.drift_sample, folds=args.folds,
        min_gain=args.min_gain, stability_tol=args.stability_tol, force=False,
        dry_run=args.dry_run or simulate, no_register=args.dry_run or simulate,
        champion_path=str(champion_path)))
    record["retrain"] = result
    record["decision"] = result["decision"]
    log(f"decision: {result['decision']}")

    if not simulate:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps({"last_checked_week": latest,
                                          "checked_at": record["started_at"]}, indent=2))
    promoted = result["decision"].startswith("promoted") and not args.dry_run and not simulate
    if promoted:
        record["shipped"] = ship(push=not args.no_push)
        log(record["shipped"])
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated drift-triggered retraining job.")
    ap.add_argument("--champion-path", default=str(MODEL_PIPELINE_PATH))
    ap.add_argument("--as-of-week", type=int, default=None,
                    help="Pretend the newest labelled week is this one (history replay).")
    ap.add_argument("--min-new-weeks", type=int, default=4)
    ap.add_argument("--eval-len", type=int, default=13, help="Weeks in the evaluation window.")
    ap.add_argument("--ref-len", type=int, default=26, help="Weeks in the drift reference window.")
    ap.add_argument("--train-sample", type=int, default=400_000)
    ap.add_argument("--drift-sample", type=int, default=20_000)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--min-gain", type=float, default=0.002)
    ap.add_argument("--stability-tol", type=float, default=0.01)
    ap.add_argument("--plan-only", action="store_true", help="Decide windows, train nothing.")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate but never promote or ship.")
    ap.add_argument("--no-push", action="store_true", help="On promotion publish, but do not push.")
    args = ap.parse_args()

    # One run at a time: a scheduled run must not overlap a manual one. A lock
    # older than STALE_LOCK_HOURS is left over from a run that was killed
    # (e.g. the laptop shut down mid-training) and is taken over.
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists() and time.time() - LOCK_PATH.stat().st_mtime > STALE_LOCK_HOURS * 3600:
        log(f"removing stale {LOCK_PATH.name}")
        LOCK_PATH.unlink(missing_ok=True)
    try:
        fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        log(f"another run holds {LOCK_PATH.name}; exiting")
        return 0
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        import warnings
        import mlflow
        from src.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI
        warnings.filterwarnings("ignore", category=UserWarning)
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        log("=== automated retraining run ===")
        record = run(args)
        REPORTS_DIR.mkdir(exist_ok=True)
        out = REPORTS_DIR / f"auto_retrain_{datetime.now():%Y%m%d-%H%M%S}.json"
        out.write_text(json.dumps(record, indent=2, default=str))
        log(f"decision record: {out.relative_to(PROJECT_ROOT)}")
        return 0
    except Exception as exc:  # noqa: BLE001 - the scheduler only sees the log
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
