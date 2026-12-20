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

import polars as pl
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
                if case == "full":
                    path = lake / "sec_filings.parquet"
                    filings = pl.read_parquet(path)
                    more = pl.DataFrame(
                        [
                            (9100001, "2026-10-01", f"2026-10-01T23:59:{i:02d}Z", "SC 13D", "")
                            for i in range(25)
                        ],
                        schema=filings.schema,
                        orient="row",
                    )
                    pl.concat([filings, more]).write_parquet(path)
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
            assert "tier0.catalyst.feed_staleness_seconds" not in gauges
            paper = json.loads(
                (manifests / "paper_farm_live_performance_manifest.json").read_text()
            )
            page = dashboard.get_catalyst_schedule_full()
            assert exported == paper["catalyst_schedule"] == page
            rows = dashboard.get_catalyst_schedule()
            prom = (manifests / "metrics.prom").read_text()
            assert not re.search(r"^tier0_catalyst_feed_staleness_seconds", prom, re.M)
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
                assert not re.search(r"^tier0_catalyst_", prom, re.M)
                assert not any(name.startswith("tier0.catalyst.") for name in gauges)
                assert not rows and summary["reason"] and summary["status"] == "unavailable"
                assert not dashboard.get_catalyst_incentive_factors()
                assert not dashboard.get_catalyst_research_insights()
                continue
            assert len(rows) == sum(p.value for p in gauges["tier0.catalyst.events_total"])
            assert "tier0.catalyst.incentive_leverage_cap" in gauges
            assert "tier0_catalyst_events_total{" in prom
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
                assert len(sec) == 16
                assert {row["category"] for row in rows} == {c.value for c in cat.CatalystCategory}
                for cit in page["upstream_citations"]:
                    assert cat.is_allowed_spdx_and_source(
                        cit["spdx_license"], cit["source_repo_or_api"]
                    )
    with subtests.test("direct"):
        assert cat.build_finos_catalyst_schedule_payload()["openbb_rows"] == []

    # Round-trip a partial lake with numeric identifiers and post-seal plans.
    lake = tmp_path / "numbers" / "public-tables"
    lake.mkdir(parents=True)
    titles = [
        "ACME NDA 20261005 approval",
        "ACME Clinical Trial NCT20261005 Phase 3",
        "ACME Contract 2026-1005 Award",
        "ACME 20261005 shares offering",
        "ACME NDA 20261016 approval",
        "ACME Reference 2026/10-05",
        "ACME NCT2026-10-05 and 2026-10-05B",
    ]
    fda_path = lake / "fda_catalysts.parquet"
    plans = pl.DataFrame({"headline": titles}).with_columns(
        event_id=pl.Series([f"EVT_20261005_{i:02d}" for i in range(len(titles))]),
        symbol=pl.lit("ACME"),
        target_date_utc=pl.lit("2026-11-02T14:00:00Z"),
        known_at_ns=pl.lit(1790800000000000000),
        spdx_license=pl.lit("CC0-1.0"),
        citation_source=pl.lit("openfda"),
    )
    with subtests.test("numeric titles"):
        plans.write_parquet(fda_path)
        doc = perf.build_finos_catalyst_schedule_export(data_root=lake.parent)
        assert {r["title"] for r in doc["openbb_rows"]} == set(titles)
        assert cat.read_finos_catalyst_schedule(doc) == doc

    with subtests.test("insight beyond the first sixteen"):
        ids = [f"EVT_{i:02d}" for i in range(25)]
        pl.concat([plans.head(1)] * len(ids)).with_columns(
            event_id=pl.Series(ids), headline=pl.lit("ACME advisory meeting")
        ).write_parquet(fda_path)
        doc = perf.build_finos_catalyst_schedule_export(
            data_root=lake.parent, research_insights=[{"cited_event_ids": [ids[0], ids[-1]]}]
        )
        assert {r["event_id"] for r in doc["openbb_rows"]} == {*ids[:16], ids[-1]}
        assert cat.read_finos_catalyst_schedule(doc) == doc


def test_finos_catalyst_schedule_export_pit_and_lwc_markers_strictly_ascending(
    tmp_path: pathlib.Path,
) -> None:
    """Equal marker times stack on one bar. Keep the historical test ID for shard timing."""
    paths = _build_m2_fixture_dir(tmp_path / "public-tables")
    pl.DataFrame(
        {
            "cik": [9100001, 9100002],
            "form": ["10-K"] * 2,
            "filed": ["2026-10-01"] * 2,
            "accepted": ["2026-10-01T23:59:59Z"] * 2,
        }
    ).write_parquet(paths["sec_filings"])
    payload = perf.build_finos_catalyst_schedule_export(data_root=tmp_path)
    assert [m["time"] for m in payload["lwc_markers"] if m["category"] == "SEC_FILING"] == [
        1790899199
    ] * 2
    assert cat.read_finos_catalyst_schedule(payload) == payload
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
        assert ts >= prev_ts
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

    # Reuse the registry just as an in-process caller can across publication cycles.
    from prometheus_client import CollectorRegistry

    registry = CollectorRegistry()
    first = perf.export_catalyst_prometheus_metrics(
        registry=registry, feed_staleness_seconds={"sec_edgar": 120.0}
    )
    assert 'tier0_catalyst_feed_staleness_seconds{feed="sec_edgar"} 120.0' in first
    second = perf.export_catalyst_prometheus_metrics(registry=registry)
    assert not re.search(r"^tier0_catalyst_", second, re.M)

    otel_rep = perf.record_otel_metrics(
        {
            "per_lane": {},
            "summary": {},
            "catalyst_feed_staleness_seconds": {"fda_openfda": 7200.0},
        }
    )
    otel_names = set(otel_rep["otel_metric_names"])
    assert "tier0.catalyst.feed_staleness_seconds" in otel_names
    assert "tier0.catalyst.events_total" not in otel_names
    assert "tier0.catalyst.incentive_leverage_cap" not in otel_names


def test_grafana_dashboard_and_prometheus_rules_1to1_parity(
    tmp_path: pathlib.Path, subtests: pytest.Subtests
) -> None:
    from collections import Counter

    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import Gauge, InMemoryMetricReader
    from prometheus_client.parser import text_string_to_metric_families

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
    rules = {
        r["alert"]: r["expr"]
        for g in rules_doc["groups"]
        for r in g["rules"]
        if r.get("alert", "").startswith("Tier0Catalyst")
    }
    panels = {p["id"]: p["targets"][0]["expr"] for p in dash_doc["panels"]}
    events, age, cap = (
        "tier0_catalyst_" + suffix
        for suffix in ("events_total", "feed_staleness_seconds", "incentive_leverage_cap")
    )
    assert panel_metrics == {events, age, cap}
    _build_m2_fixture_dir(tmp_path / "public-tables")
    full = perf.build_finos_catalyst_schedule_export(data_root=tmp_path)
    full["metadata"] = dict.fromkeys(full["metadata"], 0)
    empty = cat.build_finos_catalyst_schedule_payload()
    empty["metadata"] = full["metadata"]
    unavailable = cat.build_finos_catalyst_schedule_payload()
    refused = {**full, "metadata": {}}
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    meter = provider.get_meter("catalyst-test")
    try:
        perf._emit_catalyst_otel_gauges(
            {"catalyst_feed_staleness_seconds": {"sec_edgar": 120.0}}, meter
        )
        assert reader.get_metrics_data()
        for case, payload in (
            ("full", full),
            ("unavailable", unavailable),
            ("empty", empty),
            ("refused", refused),
        ):
            with subtests.test(case):
                manifest = {"catalyst_schedule": payload}
                _, text = perf.export_prometheus_metrics(manifest)
                samples = [
                    (s.name, s.labels, s.value)
                    for family in text_string_to_metric_families(text)
                    for s in family.samples
                    if s.name in panel_metrics
                ]
                perf._emit_catalyst_otel_gauges(manifest, meter)
                data = reader.get_metrics_data()
                points = [
                    (m.name.replace(".", "_"), dict(p.attributes or {}), p.value)
                    for r in (data.resource_metrics if data else [])
                    for scope in r.scope_metrics
                    for m in scope.metrics
                    if isinstance(m.data, Gauge)
                    for p in m.data.data_points
                ]
                assert points == samples
                series = {name: [v for n, _, v in samples if n == name] for name in panel_metrics}
                ev, ages, caps = series[events], series[age], series[cap]
                assert not ages
                assert bool(caps) == (case == "full")
                assert bool(ev) == (case in ("empty", "full"))
                if case == "empty":
                    assert samples == [(events, {}, 0)]
                # Evaluate the exact configured expressions. Empty vectors stay absent.
                by_category = Counter()
                by_direction = Counter(
                    (row["category"], row["direction"]) for row in payload["openbb_rows"]
                )
                for name, labels, value in samples:
                    if name == events:
                        by_category[labels.get("category")] += int(value)
                results = {
                    **series,
                    f"sum({events})": sum(ev) if ev else None,
                    f"max({age})": max(ages, default=None),
                    f"max({cap})": max(caps, default=None),
                    f"count({cap})": len(caps) if caps else None,
                    f"sum by (category) ({events})": by_category,
                    f"max by (feed) ({age}) > 3600": any(a > 3600 for a in ages),
                    f"absent({events}) or sum({events}) == 0": not ev or sum(ev) == 0,
                    f"min by (symbol) ({cap}) < 1.0": any(c < 1 for c in caps),
                }
                rows = full["openbb_rows"] if case == "full" else []
                factors = full["incentive_factors"] if case == "full" else []
                limits = [float(f["auto_leverage_multiplier_cap"]) for f in factors]
                assert {name: results[expr] for name, expr in rules.items()} == {
                    "Tier0CatalystScheduleEmpty": case != "full",
                    "Tier0CatalystLeverageCapDelevered": any(c < 1 for c in limits),
                    "Tier0CatalystFeedStale": False,
                }
                assert {i: results[expr] for i, expr in panels.items()} == {
                    1: len(rows) if case in ("full", "empty") else None,
                    2: None,
                    3: max(limits, default=None),
                    4: len(limits) or None,
                    5: Counter(row["category"] for row in rows),
                    6: [],
                    7: limits,
                    8: list(by_direction.values())
                    if case == "full"
                    else ([0] if case == "empty" else []),
                }
    finally:
        provider.shutdown()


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
    guide = (REPO_ROOT / "docs/catalyst_schedule.md").read_text()
    assert "ascending; events in the same second share a time" in guide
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
