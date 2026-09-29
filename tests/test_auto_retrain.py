"""Automated retraining job: window planning, skip logic and shipping."""
import json
import sys
import types
from types import SimpleNamespace

import pytest

from src.pipelines import auto_retrain as ar


def plan(trained, latest, checked=None):
    return ar.plan_windows(trained, latest, checked, eval_len=13, ref_len=26, min_new=4)


def test_no_new_weeks_skips():
    p = plan(91, 91)
    assert p["run"] is False and p["new_weeks"] == 0


def test_too_few_new_weeks_skips():
    assert plan(91, 94)["run"] is False


def test_windows_only_use_weeks_the_champion_never_saw():
    p = plan(51, 73)  # 2019 champion, data up to May 2020 (the backtest)
    assert p["run"] is True and p["new_weeks"] == 22
    assert p["eval_weeks"] == [61, 73]          # newest 13 weeks
    assert p["reference_weeks"] == [26, 51]     # last 26 training weeks


def test_eval_window_never_overlaps_training():
    p = plan(88, 93)  # only 5 unseen weeks
    assert p["eval_weeks"] == [89, 93]


def test_already_checked_weeks_are_not_new_again():
    assert plan(51, 73, checked=73)["run"] is False
    assert plan(51, 78, checked=73)["run"] is True


def _args(tmp_path, **kw):
    base = dict(champion_path=str(tmp_path / "model_pipeline.joblib"), as_of_week=None,
                min_new_weeks=4, eval_len=13, ref_len=26, train_sample=0, drift_sample=10,
                folds=2, min_gain=0.002, stability_tol=0.01, plan_only=False,
                dry_run=False, no_push=False)
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Production-like champion in tmp_path; logs/state/reports redirected."""
    monkeypatch.setattr(ar, "LOG_PATH", tmp_path / "auto.log")
    monkeypatch.setattr(ar, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(ar, "MODEL_PIPELINE_PATH", tmp_path / "model_pipeline.joblib")
    (tmp_path / "model_meta.json").write_text(json.dumps({"trained_through_week": 91}))
    return tmp_path


def test_run_skips_without_new_data(sandbox, monkeypatch):
    monkeypatch.setattr(ar, "latest_labelled_week", lambda: 91)
    record = ar.run(_args(sandbox))
    assert record["decision"].startswith("skipped")
    assert "retrain" not in record
    assert "0 new labelled week" in (sandbox / "auto.log").read_text()


def test_promotion_is_shipped_and_state_saved(sandbox, monkeypatch):
    monkeypatch.setattr(ar, "latest_labelled_week", lambda: 104)
    calls = {}
    fake = types.ModuleType("src.pipelines.retrain")
    fake.run = lambda a: calls.setdefault("args", a) and {"decision": "promoted: +0.004 AUC"}
    monkeypatch.setitem(sys.modules, "src.pipelines.retrain", fake)
    monkeypatch.setattr(ar, "ship", lambda push: f"shipped push={push}")

    record = ar.run(_args(sandbox))
    a = calls["args"]
    assert a.eval_weeks == [92, 104] and a.reference_weeks == [66, 91]
    assert a.dry_run is False and a.force is False
    assert record["shipped"] == "shipped push=True"
    assert json.loads((sandbox / "state.json").read_text())["last_checked_week"] == 104


def test_rejected_challenger_is_not_shipped(sandbox, monkeypatch):
    monkeypatch.setattr(ar, "latest_labelled_week", lambda: 104)
    fake = types.ModuleType("src.pipelines.retrain")
    fake.run = lambda a: {"decision": "kept champion: AUC gain 0.0010 < 0.002"}
    monkeypatch.setitem(sys.modules, "src.pipelines.retrain", fake)
    monkeypatch.setattr(ar, "ship", lambda push: pytest.fail("must not ship"))
    assert "shipped" not in ar.run(_args(sandbox))


def test_simulation_never_promotes_or_saves_state(sandbox, monkeypatch):
    fake = types.ModuleType("src.pipelines.retrain")
    seen = {}
    fake.run = lambda a: seen.setdefault("a", a) and {"decision": "promoted: +0.003 AUC"}
    monkeypatch.setitem(sys.modules, "src.pipelines.retrain", fake)
    monkeypatch.setattr(ar, "ship", lambda push: pytest.fail("simulation must not ship"))
    (sandbox / "model_meta.json").write_text(json.dumps({"trained_through_week": 51}))

    record = ar.run(_args(sandbox, as_of_week=73))
    assert seen["a"].dry_run is True and seen["a"].eval_weeks == [61, 73]
    assert record["simulation"] is True and "shipped" not in record
    assert not (sandbox / "state.json").exists()


def test_ship_commits_only_the_lock_file(monkeypatch):
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        out = "tag model-20261004-0200\nnotes" if "publish_model.py" in cmd[-1] else ""
        return SimpleNamespace(stdout="main" if cmd[1:3] == ["rev-parse", "--abbrev-ref"] else out)

    monkeypatch.setattr(ar.subprocess, "run", fake_run)
    monkeypatch.setattr(ar, "log", lambda m: None)
    result = ar.ship(push=True)
    git_cmds = [c[1:] for c in cmds if c[0] == "git"]
    commit = next(c for c in git_cmds if c[0] == "commit")
    assert commit[-2:] == ["--", ar.LOCK_FILE]
    assert ["push", "--quiet"] in git_cmds
    assert "model-20261004-0200" in result


def test_ship_without_push_does_not_touch_git(monkeypatch):
    cmds = []
    monkeypatch.setattr(ar.subprocess, "run",
                        lambda cmd, **kw: cmds.append(cmd) or SimpleNamespace(stdout="tag t1\n"))
    monkeypatch.setattr(ar, "log", lambda m: None)
    assert "not pushed" in ar.ship(push=False)
    assert all(c[0] != "git" for c in cmds)
