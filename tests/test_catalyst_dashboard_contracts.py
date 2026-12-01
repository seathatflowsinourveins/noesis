"""Unit and contract tests for ADR-0043 M5 declarative dashboard & telemetry exports."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import subprocess
from datetime import UTC, datetime
from decimal import Decimal

import pytest
import yaml

from tier0_sota import catalysts as cat
from tier0_sota.live import performance as perf
from tier0_sota.tv import tickets as tv_tickets

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_DEFAULT_AS_OF_NS = int(datetime(2026, 10, 14, 20, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
_POSTWALL_NS = cat.MAX_PREWALL_NS + 1_000_000_000
_TIER0_METRIC_RE = re.compile(r"\btier0_[a-z0-9_]+\b")


def test_finos_catalyst_schedule_export_offline_baseline_and_categories(
    tmp_path: pathlib.Path,
) -> None:
    out_file = tmp_path / "finos_catalyst_schedule.json"
    payload = perf.build_finos_catalyst_schedule_export(
        as_of_ns=_DEFAULT_AS_OF_NS,
        output_path=out_file,
    )
    assert out_file.is_file()
    disk_doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload == disk_doc
    assert payload["schema_version"] == "tier0.finos-catalyst-schedule.v1"
    assert payload["as_of_ns"] == _DEFAULT_AS_OF_NS
    assert payload["prewall_enforced"] is True

    required_cats = {c.value for c in cat.CatalystCategory}
    present_cats = {row["category"] for row in payload["openbb_rows"]}
    assert present_cats == required_cats
    assert set(payload["category_counts"]) == required_cats
    assert payload["incentive_factors"]
    assert payload["research_insights"]
    assert payload["upstream_citations"]

    for cit in payload["upstream_citations"]:
        assert cit["source_repo_or_api"]
        assert cit["spdx_license"]
        assert cat.is_allowed_spdx_and_source(cit["spdx_license"], cit["source_repo_or_api"])


def test_finos_catalyst_schedule_export_pit_and_lwc_markers_strictly_ascending() -> None:
    payload = perf.build_finos_catalyst_schedule_export(as_of_ns=_DEFAULT_AS_OF_NS)
    for row in payload["openbb_rows"]:
        assert isinstance(row["known_at_ns"], int)
        assert 0 < row["known_at_ns"] <= _DEFAULT_AS_OF_NS

    markers = payload["lwc_markers"]
    assert len(markers) >= len(cat.CatalystCategory)
    prev_ts = 0
    for marker in markers:
        ts = marker["time"]
        assert isinstance(ts, int)
        assert 0 < ts < 10_000_000_000
        assert ts > prev_ts
        prev_ts = ts

    with pytest.raises(cat.PreWallViolationError):
        perf.build_finos_catalyst_schedule_export(as_of_ns=_POSTWALL_NS)


def test_openbb_catalyst_widget_specs_strictly_native() -> None:
    specs = perf.build_openbb_catalyst_widget_specs()
    assert len(specs) >= 5
    allowed_types = {
        "aggrid-table",
        "aggrid-livegrid",
        "table",
        "metric",
        "iframe",
        "catalyst-timeline",
    }
    for widget_id, spec in specs.items():
        assert widget_id == spec["widgetId"]
        assert spec["type"] in allowed_types
        assert spec["type"] not in {"markdown", "mermaid", "reactflow"}
        assert spec["endpoint"]


def test_catalyst_prometheus_and_otel_metrics_parity(tmp_path: pathlib.Path) -> None:
    prom_path = tmp_path / "catalyst_metrics.prom"
    prom_text = perf.export_catalyst_prometheus_metrics(
        feed_staleness_seconds={"fda_openfda": 7200.0, "sec_edgar": 120.0},
        output_path=prom_path,
    )
    assert isinstance(prom_text, str)
    assert prom_path.is_file()
    for metric in (
        "tier0_catalyst_events_total",
        "tier0_catalyst_feed_staleness_seconds",
        "tier0_catalyst_incentive_leverage_cap",
    ):
        assert metric in prom_text
    assert "7200" in prom_text

    otel_rep = perf.record_otel_metrics(
        {
            "per_lane": {},
            "summary": {},
            "catalyst_feed_staleness_seconds": {"fda_openfda": 7200.0},
        }
    )
    otel_names = set(otel_rep["otel_metric_names"])
    assert {
        "tier0.catalyst.events_total",
        "tier0.catalyst.feed_staleness_seconds",
        "tier0.catalyst.incentive_leverage_cap",
    } <= otel_names


def test_grafana_dashboard_and_prometheus_rules_1to1_parity() -> None:
    dash_path = REPO_ROOT / "docker" / "grafana" / "dashboards" / "tier0_catalyst_intelligence.json"
    rules_path = REPO_ROOT / "docker" / "prometheus_rules.yml"
    assert dash_path.is_file()
    assert rules_path.is_file()

    dash_doc = json.loads(dash_path.read_text(encoding="utf-8"))
    assert dash_doc["schemaVersion"] == 39
    assert dash_doc["uid"] == "tier0-catalyst-intel"

    panel_metrics: set[str] = set()
    for panel in dash_doc["panels"]:
        assert panel["datasource"]["uid"] == "tier0-prometheus"
        for target in panel["targets"]:
            panel_metrics.update(_TIER0_METRIC_RE.findall(target["expr"]))

    _, base_prom = perf.export_prometheus_metrics({"per_lane": {}, "summary": {}})
    cat_prom = perf.export_catalyst_prometheus_metrics()
    non_comment_prom = "\n".join(
        line
        for line in (base_prom + "\n" + cat_prom).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    emitted_metrics = set(_TIER0_METRIC_RE.findall(non_comment_prom))
    assert panel_metrics
    assert panel_metrics <= emitted_metrics, (
        f"Phantom Grafana panel metrics: {sorted(panel_metrics - emitted_metrics)}"
    )

    rules_doc = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    alert_names = {
        rule["alert"]
        for grp in rules_doc.get("groups", [])
        for rule in grp.get("rules", [])
        if "alert" in rule
    }
    assert "Tier0DailyDrawdownBreakerTripped" in alert_names
    assert "Tier0ExtendedHoursProtectionDrop" in alert_names
    assert "Tier0CatalystFeedStale" in alert_names
    assert "Tier0CatalystScheduleEmpty" in alert_names


def test_tv_cockpit_integrates_catalyst_schedule_lwc_v5() -> None:
    sched_payload = perf.build_finos_catalyst_schedule_export(as_of_ns=_DEFAULT_AS_OF_NS)
    cockpit = tv_tickets.build_finos_tv_cockpit(
        {"tickets": [], "standby_presets": [], "active_session": "RTH"},
        compounding={"tickets_count": 0},
        catalyst_schedule=sched_payload,
    )
    assert cockpit["schema_version"] == "tier0.finos-openbb-tv-cockpit.v1"
    assert cockpit["lightweight_charts_v5"]["api_version"] == "5"
    assert cockpit["lightweight_charts_v5"]["catalyst_markers"] == sched_payload["lwc_markers"]
    assert cockpit["catalyst_schedule_summary"]["events_count"] == len(sched_payload["openbb_rows"])
    assert Decimal("0.0200") > Decimal("0")


def test_docs_zensical_and_risk_sha256_invariants(tmp_path: pathlib.Path) -> None:
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256

    sota_manifest = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert sota_manifest["tv_ecosystem_convergence_wave11"]["openbb_backend_widgets_count"] == 24
    assert sota_manifest["adr0043_catalyst_intelligence"]["catalyst_categories_count"] == 6

    assert (REPO_ROOT / "docs" / "catalyst_schedule.md").is_file()
    zensical_bin = shutil.which("zensical")
    if zensical_bin is None:
        pytest.skip("zensical CLI unavailable")

    ws = tmp_path / "zensical_ws"
    ws.mkdir()
    shutil.copytree(REPO_ROOT / "docs", ws / "docs")
    cfg = ws / "zensical.toml"
    cfg.write_text((REPO_ROOT / "zensical.toml").read_text(encoding="utf-8"), encoding="utf-8")
    proc = subprocess.run(
        [zensical_bin, "build", "-f", str(cfg), "--clean", "--strict"],
        cwd=ws,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"zensical build failed: {proc.stderr}\n{proc.stdout}"
    assert (ws / "site" / "adr" / "ADR-0043" / "index.html").is_file()
    assert (ws / "site" / "catalyst_schedule" / "index.html").is_file()
