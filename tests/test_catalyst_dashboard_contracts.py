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
from tests.test_catalyst_schedule import _build_m2_fixture_dir

from tier0_sota import catalysts as cat
from tier0_sota.live import performance as perf
from tier0_sota.tv import tickets as tv_tickets

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_DEFAULT_AS_OF_NS = int(datetime(2026, 10, 14, 20, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
_POSTWALL_NS = cat.MAX_PREWALL_NS + 1_000_000_000
_TIER0_METRIC_RE = re.compile(r"\btier0_[a-z0-9_]+\b")


def test_finos_catalyst_schedule_export_offline_baseline_and_categories(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    from functools import partial
    from types import SimpleNamespace

    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import Gauge, InMemoryMetricReader

    from tier0_sota.live import compounding_feedback, paper_farm, runner
    from tier0_sota.openbb_backend import main as dashboard

    monkeypatch.setattr(
        compounding_feedback,
        "read_json_retry",
        partial(compounding_feedback.read_json_retry, retry_secs=0.0),
    )
    monkeypatch.setattr(perf, "collect_workstation_resource_telemetry", lambda **_: {})
    for case in ("full", "missing", "broken", "unusable", "none"):
        with subtests.test(case):
            root = tmp_path / case
            manifests = root / "manifests"
            manifests.mkdir(parents=True)
            monkeypatch.setenv("TIER0_DATA_ROOT", str(root))
            monkeypatch.setattr(dashboard, "MANIFEST_DIR", manifests)
            lake = root / "prewall-lake" / "public-tables"
            if case == "unusable":
                lake.mkdir(parents=True)
                (lake / "sec_filings.parquet").write_bytes(b"broken")
            elif case != "none":
                _build_m2_fixture_dir(lake)
                fda = lake / "fda_catalysts.parquet"
                if case == "missing":
                    fda.unlink()
                elif case == "broken":
                    fda.write_bytes(b"broken")
            exported = perf.build_finos_catalyst_schedule_export()
            assert "EVT_BASE_" not in json.dumps(exported)
            reader = InMemoryMetricReader()
            provider = MeterProvider(metric_readers=[reader])
            try:
                farm = paper_farm.PaperFarmCoordinator(
                    manifests,
                    alpaca_clients={
                        acct: SimpleNamespace(paper=True) for acct in perf.ALPACA_LANE_PROFILES
                    },
                )
                for lane in farm.lanes.values():
                    with paper_farm.open_bounded_duckdb(lane.duckdb_path) as conn:
                        paper_farm.ensure_tca_table(conn)
                        paper_farm.ensure_wire_table(conn)
                monkeypatch.setattr(
                    runner,
                    "aggregate_paper_farm_performance",
                    partial(perf.aggregate_paper_farm_performance, meter_provider=provider),
                )
                runner.publish_matched_observer_manifests(
                    manifests,
                    farm=farm,
                    inventory_checks={},
                    publication_generation_id=case,
                    deferred_status_writes={acct: {"observation": True} for acct in farm.lanes},
                    prom_output_path=manifests / "metrics.prom",
                )
                assert perf.verify_matched_publication_pair(manifests)["ok"]
                data = reader.get_metrics_data()
                assert data
                gauges = {
                    m.name: m.data.data_points
                    for r in data.resource_metrics
                    for s in r.scope_metrics
                    for m in s.metrics
                    if isinstance(m.data, Gauge)
                }
            finally:
                provider.shutdown()
            assert "tier0.host.tmp.used_pct" in gauges
            assert "tier0.catalyst.incentive_leverage_cap" in gauges
            assert "tier0.catalyst.feed_staleness_seconds" in gauges
            paper = json.loads(
                (manifests / "paper_farm_live_performance_manifest.json").read_text()
            )
            page = dashboard.get_catalyst_schedule_full()
            assert exported == paper["catalyst_schedule"] == page
            rows = dashboard.get_catalyst_schedule()
            assert len(rows) == sum(p.value for p in gauges["tier0.catalyst.events_total"])
            prom = (manifests / "metrics.prom").read_text()
            assert "tier0_catalyst_events_total{" in prom
            summary = page["summary"]
            assert summary["sec_window_start"] == "2026-09-25"
            assert summary["sec_window_end"] == "2026-10-01"
            assert summary["metadata"] == page["metadata"]
            counts = page["metadata"]
            [source_summary] = dashboard.get_catalyst_schedule("SUMMARY")
            assert counts.items() <= source_summary.items()
            assert source_summary["reason"] == summary["reason"]
            assert source_summary["sec_window_end"] == "2026-10-01"
            if case in ("none", "unusable"):
                if case == "unusable":
                    assert source_summary["sec_filings_unavailable"] == 1
                assert 'tier0_catalyst_events_total{category="",direction=""} 0.0' in prom
                assert 'tier0_catalyst_incentive_leverage_cap{archetype="",symbol=""} NaN' in prom
                for key in ("feed_staleness_seconds", "incentive_leverage_cap"):
                    points = gauges[f"tier0.catalyst.{key}"]
                    assert all(
                        p.value == -1 and (p.attributes or {}).get("status") == "unknown"
                        for p in points
                    )
                assert not rows and summary["reason"] and summary["status"] == "unavailable"
                assert not dashboard.get_catalyst_incentive_factors()
                assert not dashboard.get_catalyst_research_insights()
                continue
            assert counts["sec_filings_unreadable_count"] == counts["unreadable_time_count"] == 1
            assert counts["unreadable_items_count"] == 0
            assert (
                counts.get("fda_catalysts_unavailable")
                == {"full": 0, "missing": None, "broken": 1}[case]
            )
            assert bool(dashboard.get_catalyst_schedule("FDA_CATALYST")) == (case == "full")
            sec = dashboard.get_catalyst_schedule("SEC_FILING")
            assert sec and all(
                "2026-09-25" <= row["scheduled_date_utc"][:10] <= "2026-10-01" for row in sec
            )
            assert all(n <= 16 for n in page["category_counts"].values())
            assert 0 < len(dashboard.get_catalyst_incentive_factors()) <= 16
            assert not dashboard.get_catalyst_research_insights()
            assert any(row["scheduled_date_utc"].startswith("2027") for row in rows)
            if case == "full":
                assert {row["category"] for row in rows} == {c.value for c in cat.CatalystCategory}
                for cit in page["upstream_citations"]:
                    assert cat.is_allowed_spdx_and_source(
                        cit["spdx_license"], cit["source_repo_or_api"]
                    )
    with subtests.test("direct"):
        assert cat.build_finos_catalyst_schedule_payload()["openbb_rows"] == []


def test_finos_catalyst_schedule_export_pit_and_lwc_markers_strictly_ascending(
    tmp_path: pathlib.Path,
) -> None:
    _build_m2_fixture_dir(tmp_path / "public-tables")
    payload = perf.build_finos_catalyst_schedule_export(data_root=tmp_path)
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
