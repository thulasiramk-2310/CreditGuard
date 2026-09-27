"""Dashboard and alert rules must only reference metrics the API exports."""
import json
import re
from pathlib import Path

import yaml
from prometheus_client import REGISTRY

import src.api.metrics  # noqa: F401 - registers the metrics

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = ("_bucket", "_count", "_sum", "_total", "_created")


def exported_names() -> set[str]:
    names = set()
    for family in REGISTRY.collect():
        names.add(family.name)
        names.update(family.name + s for s in SUFFIXES)
    return names


def referenced(text: str) -> set[str]:
    return set(re.findall(r"creditguard_[a-z_]+", text))


def test_dashboard_metrics_exist():
    dash = (ROOT / "monitoring/grafana/dashboards/creditguard.json").read_text()
    json.loads(dash)  # valid JSON
    assert referenced(dash) <= exported_names()


def test_alert_rule_metrics_exist():
    rules = yaml.safe_load((ROOT / "monitoring/prometheus/alerts.yml").read_text())
    exprs = " ".join(r["expr"] for g in rules["groups"] for r in g["rules"])
    assert referenced(exprs) and referenced(exprs) <= exported_names()
