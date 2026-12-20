"""Item 1217 synthetic controls and regression tests for live protective-hold metric export.

Drives the real live executor hold path (``run_execution`` + ``audit_coverage``) using
synthetic ``FaultInjectingAlpacaSim`` fakes and reads metrics through the exact exporter
pipeline (``aggregate_paper_farm_performance`` -> ``record_paper_farm_telemetry`` /
``export_prometheus_metrics``).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from alpaca.common.exceptions import APIError
from prometheus_client.parser import text_string_to_metric_families
from tests import test_live_tiers as tiers

from tier0_sota.live import performance
from tier0_sota.live.performance import (
    aggregate_paper_farm_performance,
    export_prometheus_metrics,
    record_paper_farm_telemetry,
)


def _prom_samples(prom_text: str) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Parse Prometheus text exposition into ``(sample_name, sorted_labels) -> float``."""
    out: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for family in text_string_to_metric_families(prom_text):
        for sample in family.samples:
            labels = tuple(sorted((str(k), str(v)) for k, v in sample.labels.items()))
            out[(sample.name, labels)] = float(sample.value)
    return out


def _write_flat_observer(
    shared_dir: Path,
    *,
    generated_at_utc: datetime,
    entry_hold: dict[str, Any] | None = None,
) -> Path:
    """Write a synthetic Tier-1 observer snapshot asserting 0 open and 0 unprotected shares."""
    doc: dict[str, Any] = {
        "schema_version": "tier0.live-account-tier1-telemetry.v1",
        "generated_at_utc": generated_at_utc.isoformat(),
        "active_session": "RTH",
        "read_only": True,
        "live_execution_enabled": False,
        "live_open_positions_count": 0,
        "live_total_open_shares": 0,
        "live_protected_shares_count": 0,
        "live_unprotected_shares_count": 0,
        "all_live_shares_protected": True,
        "open_positions": [],
    }
    if entry_hold is not None:
        doc["entry_hold"] = entry_hold
    path = shared_dir / "live_account_tier1_telemetry_manifest.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _wash_trade_403() -> APIError:
    err = APIError(
        '{"code":40310000,"message":"potential wash trade detected"}',
        SimpleNamespace(response=SimpleNamespace(status_code=403)),
    )
    assert err.status_code == 403 and err.code == 40310000
    return err


def _check_coverage_table(root: Path) -> None:
    """Review 553 §2(b). A stale observer cannot establish a positive coverage claim."""
    live = root / "live" / "manifests"
    live.mkdir(parents=True)
    now = datetime.now(UTC)
    fresh, stale = ((now - timedelta(seconds=s)).isoformat() for s in (30, 600))
    nvda = {"symbol": "NVDA", "qty": 1, "protected_shares": 1, "unprotected_shares": 0}
    ant = {"symbol": "ANT", "qty": 5, "protected_shares": 0, "unprotected_shares": 5}
    clean = {"open_positions": [nvda], "entry_hold": {"held": False}}
    gap = {"open_positions": [nvda, ant]}
    active = {"entry_hold": {"held": True}}
    obs = {
        "-": {},
        "flat": {"generated_at_utc": fresh, "open_positions": []},
        "clean": dict(clean, generated_at_utc=fresh),
        "old_clean": dict(clean, generated_at_utc=stale),
        "gap": dict(gap, generated_at_utc=fresh),
        "old_gap": dict(gap, generated_at_utc=stale),
        "old_hold": dict(active, generated_at_utc=stale),
    }
    clear = {"unprotected_shares_count": 0, "complete": True, "all_shares_protected": True}
    bad = dict(active, unprotected_shares_count=10)
    executor = {
        "-": {},
        "clean": dict(clear, generated_at_utc=fresh, entry_hold={"held": False}),
        "old_clean": dict(clear, generated_at_utc=stale, entry_hold={"held": False}),
        "gap": dict(bad, generated_at_utc=fresh),
        "old_gap": dict(bad, generated_at_utc=stale),
        "old_hold": dict(active, generated_at_utc=stale, unprotected_shares_count=0),
    }
    nv, both, exposed = {"NVDA": 0}, {"NVDA": 0, "ANT": 5}, {"ANT": 5}
    # Observer, executor, state, gap, all protected, hold, present, stale, symbol gaps.
    rows = [
        ("-", "-", "unknown", None, None, None, 0, 0, {}),
        ("flat", "-", "protected", 0, 1, None, 1, 0, {}),
        ("clean", "-", "protected", 0, 1, 0, 1, 0, nv),
        ("old_clean", "-", "unknown", None, None, None, 0, 1, {}),
        ("gap", "-", "unprotected", 5, 0, None, 1, 0, both),
        ("old_gap", "-", "unprotected", 5, 0, None, 0, 1, exposed),
        ("old_hold", "-", "unknown", None, 0, 1, 0, 1, {}),
        ("clean", "clean", "protected", 0, 1, 0, 1, 0, nv),
        ("old_clean", "clean", "unknown", None, None, 0, 0, 1, {}),
        ("clean", "old_clean", "protected", 0, 1, None, 1, 0, nv),
        ("old_clean", "old_clean", "unknown", None, None, None, 0, 1, {}),
        ("clean", "gap", "source_disagreement", None, None, 1, 1, 0, nv),
        ("clean", "old_gap", "protected", 0, 1, 0, 1, 0, nv),
        ("clean", "old_hold", "protected", 0, 1, 0, 1, 0, nv),
        ("old_clean", "gap", "hold_unprotected", 10, 0, 1, 0, 1, {}),
        ("old_clean", "old_gap", "hold_unprotected", 10, 0, 1, 0, 1, {}),
        ("gap", "clean", "unprotected", 5, 0, 0, 1, 0, both),
        ("old_gap", "clean", "unknown", None, None, 0, 0, 1, {}),
        ("gap", "old_clean", "unprotected", 5, 0, None, 1, 0, both),
        ("old_gap", "old_clean", "unprotected", 5, 0, None, 0, 1, exposed),
        ("gap", "gap", "hold_unprotected", 10, 0, 1, 1, 0, both),
        ("old_gap", "old_gap", "hold_unprotected", 10, 0, 1, 0, 1, exposed),
        ("-", "clean", "unknown", None, None, 0, 0, 0, {}),
        ("-", "gap", "hold_unprotected", 10, 0, 1, 0, 0, {}),
        ("-", "old_gap", "hold_unprotected", 10, 0, 1, 0, 1, {}),
        ("flat", "old_gap", "unknown", None, 0, 1, 1, 1, {}),
    ]
    observer_path = root / "live_account_tier1_telemetry_manifest.json"
    coverage = live / "lossless_coverage_manifest.json"
    fields = (
        "unprotected_shares_count",
        "all_shares_protected",
        "protective_hold_active",
        "telemetry_present",
        "telemetry_stale",
    )

    def read() -> tuple[Any, ...]:
        manifest = {"live_tier1_telemetry": performance._collect_live_tier1_telemetry(root)}
        values, state, _ = performance._live_coverage_metrics(manifest)
        symbols = {
            p["symbol"]: p["unprotected_shares"] for p in performance._live_position_rows(manifest)
        }
        return (state, *(None if math.isnan(values[k]) else values[k] for k in fields), symbols)

    mismatches = []
    for i, (observer, source, *expected) in enumerate(rows, 1):
        observer_path.write_text(json.dumps(obs[observer]))
        coverage.write_text(json.dumps(executor[source]))
        actual = read()
        if actual != tuple(expected):
            mismatches.append((i, actual))
    assert not mismatches

    (live / "paper_farm_execution_status.json").write_text(json.dumps(executor["old_hold"]))
    coverage.write_text(json.dumps(dict(clear, generated_at_utc=fresh)))
    observer_path.write_text(json.dumps(obs["flat"]))
    assert read() == ("unknown", None, 0, 1, 1, 1, {})
    observer_path.write_text(json.dumps(obs["clean"]))
    assert read() == ("protected", 0, 1, 0, 1, 0, nv)
    observer_path.write_text(json.dumps(obs["old_gap"]))
    coverage.write_text(json.dumps(dict(executor["clean"], complete=False)))
    assert read() == ("unprotected", 5, 0, 0, 0, 1, exposed)

    # The two executor files publish one hold. A newer gap must stay numeric even
    # when the status file or the observer still reports a clean reading.
    def stamp(age: int) -> str:
        return (now - timedelta(seconds=age)).isoformat()

    status = live / "paper_farm_execution_status.json"
    observer_path.write_text("{}")
    coverage.write_text(json.dumps(dict(bad, generated_at_utc=stamp(15))))
    status.write_text(json.dumps({"generated_at_utc": stamp(18), "entry_hold": {"held": False}}))
    assert read() == ("hold_unprotected", 10, 0, 1, 0, 0, {})
    status.unlink()
    coverage.write_text(json.dumps(dict(bad, generated_at_utc=stamp(10))))
    observer_path.write_text(json.dumps(dict(clean, generated_at_utc=stamp(20))))
    assert read() == ("hold_unprotected", 10, 0, 1, 1, 0, nv)
    observer_path.write_text(json.dumps(dict(clean, generated_at_utc=stamp(5))))
    assert read() == ("source_disagreement", None, None, 1, 1, 0, nv)
    coverage.write_text(json.dumps(executor["old_gap"]))
    observer_path.write_text(json.dumps(obs["clean"] | active))
    assert read() == ("hold_unprotected", 10, 0, 1, 1, 1, nv)


def test_control_a_refused_stop_attach_hold_never_exports_zero_unprotected(
    tmp_path: Path,
) -> None:
    """Control (a): refused 40310000 stop attach opens a hold; exported gauge never reads 0.

    Verifies both Case A subcases against the live executor's published manifests:
    1. Stale pre-hold broker observer (``obs_ts < hold_ts``) reports 0 open / 0 unprotected:
       exporter must report the executor's unprotected share count (``10.0``), never ``0.0``.
    2. Contemporaneous broker-flat observer (``obs_ts >= hold_ts``) disagrees with the open hold:
       exporter must report unknown (``NaN``) + ``source_disagreement`` state, never ``0.0``.
    """
    from tier0_sota.live.performance import _live_coverage_metrics

    _check_coverage_table(tmp_path / "matrix")
    for timestamp in ("2026-01-01T00:00:00Z", None, "invalid", "2099-01-01T00:00:00Z"):
        gauges, state, _ = _live_coverage_metrics(
            {
                "live_tier1_telemetry": {
                    "present": True,
                    "generated_at_utc": timestamp,
                    "unprotected_shares_count": 0,
                    "all_shares_protected": True,
                    "open_positions_count": 0,
                }
            }
        )
        assert state == "unknown"
        assert math.isnan(gauges["unprotected_shares_count"])
        assert math.isnan(gauges["all_shares_protected"])

    root = tmp_path / "case_a"
    shared_dir = root / "manifests"
    shared_dir.mkdir(parents=True, exist_ok=True)
    # A stale flat observer alone cannot establish coverage, even before any executor exists.
    stale_obs_ts = datetime.now(UTC) - timedelta(seconds=181)
    _write_flat_observer(shared_dir, generated_at_utc=stale_obs_ts, entry_hold={"held": False})

    with patch("tier0_sota.live.performance.datetime", wraps=datetime) as clock:
        clock.now.return_value = stale_obs_ts + timedelta(seconds=65)
        current = aggregate_paper_farm_performance(shared_dir)
        _, prom = export_prometheus_metrics(current)
        assert "tier0_live_protective_hold_active 0.0" in prom
        clock.now.return_value = stale_obs_ts + timedelta(seconds=181)
        _, prom = export_prometheus_metrics(current)
        assert "tier0_live_protective_hold_active NaN" in prom
        assert "tier0_live_telemetry_present 0.0" in prom
        _assert_one_hot_state(_prom_samples(prom), "unknown")

    stale = aggregate_paper_farm_performance(shared_dir)
    assert stale["live_tier1_telemetry"]["all_shares_protected"] is None
    assert stale["live_tier1_telemetry"]["open_positions_count"] is None
    _, prom = export_prometheus_metrics(stale)
    _assert_one_hot_state(_prom_samples(prom), "unknown")
    snapshot = stale["live_tier1_telemetry"]
    assert snapshot["executor_hold"]["hold_active"] is None
    assert snapshot["active_session"] is None and snapshot["present"] is False
    assert "tier0_live_telemetry_present 0.0" in prom
    assert "tier0_live_protective_hold_active NaN" in prom

    _write_flat_observer(shared_dir, generated_at_utc=stale_obs_ts, entry_hold={"held": True})
    held = aggregate_paper_farm_performance(shared_dir)
    _, prom = export_prometheus_metrics(held)
    assert "tier0_live_protective_hold_active 1.0" in prom
    assert "tier0_live_telemetry_stale 1.0" in prom
    assert "tier0_live_all_shares_protected 1.0" not in prom
    _write_flat_observer(shared_dir, generated_at_utc=stale_obs_ts)

    live_sim = tiers._live_sim(session="RTH")
    live_sim.open_position("NVDA", 10, "100.00")
    # First stop attach attempts are refused with HTTP 403 / 40310000 (wash-trade refusal),
    # keeping the protective hold open across tick 2 so we scrape strictly inside the hold.
    live_sim.fail_next("submit_order", _wash_trade_403(), times=6)

    captured: dict[str, Any] = {}

    def scrape_inside_hold(ctx: SimpleNamespace) -> None:
        cov_docs = ctx.drive.docs[tiers._COVERAGE_MANIFEST]
        status_docs = ctx.drive.docs[tiers._EXECUTION_STATUS]
        assert cov_docs and cov_docs[-1]["entry_hold"]["held"] is True
        assert cov_docs[-1]["unprotected_shares_count"] == 10
        assert status_docs[-1]["status"] == "ENTRY_HELD"

        # Subcase (a1): stale pre-hold observer (obs_ts < hold_ts) says 0 open / 0 unprotected.
        m_stale = aggregate_paper_farm_performance(shared_dir)
        tel_stale = record_paper_farm_telemetry(m_stale)
        captured["stale_samples"] = _prom_samples(tel_stale["prometheus_text"])
        captured["stale_otel"] = set(tel_stale["otel_metric_names"])

        # Subcase (a2): contemporaneous broker-flat observer (obs_ts >= hold_ts) disagrees.
        hold_ts = datetime.fromisoformat(cov_docs[-1]["generated_at_utc"])
        _write_flat_observer(shared_dir, generated_at_utc=hold_ts + timedelta(seconds=1))
        m_disagree = aggregate_paper_farm_performance(shared_dir)
        tel_disagree = record_paper_farm_telemetry(m_disagree)
        captured["disagree_samples"] = _prom_samples(tel_disagree["prometheus_text"])
        captured["disagree_otel"] = set(tel_disagree["otel_metric_names"])

    tiers._run_p3_supervisor(
        root,
        live_sim,
        session="RTH",
        ticks=3,
        script={2: scrape_inside_hold},
    )

    # Subcase (a1): stale observer -> executor's unprotected share count (never 0).
    s1 = captured["stale_samples"]
    assert s1[("tier0_live_unprotected_shares_count", ())] == 10.0
    assert s1[("tier0_live_open_positions_count", ())] == 1.0
    assert s1[("tier0_live_all_shares_protected", ())] == 0.0
    assert s1[("tier0_live_protective_hold_active", ())] == 1.0
    assert s1[("tier0_live_protective_holds_total", ())] == 1.0
    assert s1[("tier0_live_coverage_state", (("state", "hold_unprotected"),))] == 1.0
    assert s1[("tier0_live_coverage_state", (("state", "protected"),))] == 0.0
    assert "tier0.live.protective_hold_active" in captured["stale_otel"]
    assert "tier0.live.protective_holds_total" in captured["stale_otel"]
    assert "tier0.live.coverage_state" in captured["stale_otel"]

    # Subcase (a2): contemporaneous broker-flat observer disagrees -> explicit unknown (never 0).
    s2 = captured["disagree_samples"]
    assert math.isnan(s2[("tier0_live_unprotected_shares_count", ())])
    assert math.isnan(s2[("tier0_live_open_positions_count", ())])
    assert math.isnan(s2[("tier0_live_all_shares_protected", ())])
    assert s2[("tier0_live_protective_hold_active", ())] == 1.0
    assert s2[("tier0_live_protective_holds_total", ())] == 1.0
    assert s2[("tier0_live_coverage_state", (("state", "source_disagreement"),))] == 1.0
    assert s2[("tier0_live_coverage_state", (("state", "protected"),))] == 0.0


def test_control_b_brief_hold_between_reads_shows_in_monotonic_counter(
    tmp_path: Path,
) -> None:
    """Control (b): a fill triggers a brief hold that opens and clears between two reads.

    Read 1 occurs before the fill/hold; Read 2 occurs after the hold has cleared and the
    position is fully protected. The exported monotonic counter must increase from 0 to 1
    so PromQL ``increase(tier0_live_protective_holds_total[...])`` catches sub-scrape holds.
    """
    root = tmp_path / "case_b"
    shared_dir = root / "manifests"
    shared_dir.mkdir(parents=True, exist_ok=True)
    _write_flat_observer(shared_dir, generated_at_utc=datetime.now(UTC) - timedelta(seconds=30))

    live_sim = tiers._live_sim(session="RTH")
    reads: dict[str, Any] = {}

    def read_before_hold(_ctx: SimpleNamespace) -> None:
        m1 = aggregate_paper_farm_performance(shared_dir)
        _, prom1 = export_prometheus_metrics(m1)
        reads["before"] = _prom_samples(prom1)

    def inject_fill_that_opens_brief_hold(_ctx: SimpleNamespace) -> None:
        # New broker fill arrives with no resting stop -> next audit opens ENTRY_HELD,
        # reconciler immediately attaches the native stop, and the following audit clears it.
        live_sim.open_position("NVDA", 1, "100.00")

    run = tiers._run_p3_supervisor(
        root,
        live_sim,
        session="RTH",
        ticks=5,
        script={
            1: read_before_hold,
            2: inject_fill_that_opens_brief_hold,
        },
    )

    # Confirm the executor genuinely entered and then cleared a brief hold between the two reads.
    assert "ENTRY_HELD" in run.drive.statuses()
    assert run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 1
    assert run.coverage["entry_hold"]["held"] is False
    assert run.coverage["unprotected_shares_count"] == 0

    # Observer now reflects the protected position (0 unprotected shares), just as after a clear.
    obs_after = {
        "schema_version": "tier0.live-account-tier1-telemetry.v1",
        "generated_at_utc": (datetime.now(UTC) + timedelta(seconds=1)).isoformat(),
        "active_session": "RTH",
        "read_only": True,
        "live_execution_enabled": False,
        "live_open_positions_count": 1,
        "live_total_open_shares": 1,
        "live_protected_shares_count": 1,
        "live_unprotected_shares_count": 0,
        "all_live_shares_protected": True,
        "open_positions": [
            {
                "symbol": "NVDA",
                "qty": 1,
                "protected_shares": 1,
                "unprotected_shares": 0,
                "extended_hours_protective_stop_shares": 1,
            }
        ],
    }
    (shared_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(obs_after), encoding="utf-8"
    )
    m2 = aggregate_paper_farm_performance(shared_dir)
    tel2 = record_paper_farm_telemetry(m2)
    after = _prom_samples(tel2["prometheus_text"])
    before = reads["before"]

    # Gauge returns to 0 unprotected / 0 active hold, yet counter proves the hold occurred.
    assert before[("tier0_live_protective_holds_total", ())] == 0.0
    assert after[("tier0_live_protective_holds_total", ())] == 1.0
    assert (
        after[("tier0_live_protective_holds_total", ())]
        - before[("tier0_live_protective_holds_total", ())]
        == 1.0
    )
    assert after[("tier0_live_protective_hold_active", ())] == 0.0
    assert after[("tier0_live_unprotected_shares_count", ())] == 0.0
    assert after[("tier0_live_coverage_state", (("state", "protected"),))] == 1.0
    assert "tier0.live.protective_holds_total" in set(tel2["otel_metric_names"])


def _assert_one_hot_state(
    samples: dict[tuple[str, tuple[tuple[str, str], ...]], float], expected: str
) -> None:
    states = {
        labels[0][1]: val
        for (name, labels), val in samples.items()
        if name == "tier0_live_coverage_state"
    }
    assert set(states) == {
        "protected",
        "unprotected",
        "hold_unprotected",
        "source_disagreement",
        "unknown",
    }
    assert sum(states.values()) == 1.0
    assert states[expected] == 1.0


def test_active_hold_with_absent_observer_reports_executor_unprotected(tmp_path: Path) -> None:
    """When Tier-1 observer is absent, an open executor hold still reports unprotected shares."""
    shared_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    shared_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    now = datetime(2026, 12, 16, 14, 26, 40, tzinfo=UTC)
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now.isoformat(),
                "environment": "LIVE",
                "paper_only": False,
                "complete": True,
                "position_shares_total": 5,
                "natively_protected_shares": 0,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 5,
                "all_shares_protected": False,
                "share_protection_table": [{"account": "ALPACA_LIVE1", "symbol": "NVDA"}],
                "entry_hold": {
                    "held": True,
                    "cause": "PROTECTION_GAP",
                    "positions": ["ALPACA_LIVE1:NVDA"],
                    "holds_total": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    manifest = aggregate_paper_farm_performance(shared_dir)
    _, prom = export_prometheus_metrics(manifest)
    samples = _prom_samples(prom)
    assert samples[("tier0_live_telemetry_present", ())] == 0.0
    assert samples[("tier0_live_unprotected_shares_count", ())] == 5.0
    assert samples[("tier0_live_open_positions_count", ())] == 1.0
    assert samples[("tier0_live_all_shares_protected", ())] == 0.0
    assert samples[("tier0_live_extended_hours_protected_ratio", ())] == 0.0
    assert samples[("tier0_live_protective_hold_active", ())] == 1.0
    assert samples[("tier0_live_protective_holds_total", ())] == 2.0
    _assert_one_hot_state(samples, "hold_unprotected")


def test_active_hold_without_positive_share_count_reports_nan_not_zero(tmp_path: Path) -> None:
    """An active hold before audit counts shares (e.g. protection_pending) never emits 0."""
    shared_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    shared_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    now = datetime(2026, 12, 16, 14, 26, 40, tzinfo=UTC)
    _write_flat_observer(shared_dir, generated_at_utc=now - timedelta(seconds=30))
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "paper_only": False,
                "status": "ENTRY_HELD",
                "entry_fault": True,
                "entry_hold": {
                    "held": True,
                    "cause": "PYRAMID_PROTECTION_PENDING",
                    "positions": ["ALPACA_LIVE1:NVDA"],
                    "holds_total": 3,
                },
            }
        ),
        encoding="utf-8",
    )
    manifest = aggregate_paper_farm_performance(shared_dir)
    _, prom = export_prometheus_metrics(manifest)
    samples = _prom_samples(prom)
    assert math.isnan(samples[("tier0_live_unprotected_shares_count", ())])
    assert samples[("tier0_live_open_positions_count", ())] == 1.0
    assert samples[("tier0_live_all_shares_protected", ())] == 0.0
    assert samples[("tier0_live_protective_hold_active", ())] == 1.0
    assert samples[("tier0_live_protective_holds_total", ())] == 3.0
    _assert_one_hot_state(samples, "unknown")


def test_observer_embedded_entry_hold_disagreement_and_paper_doc_rejection(tmp_path: Path) -> None:
    """Observer-embedded active hold with 0 unprotected signals disagreement; paper docs ignored."""
    shared_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    shared_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    now = datetime.now(UTC)
    # Paper-only coverage file placed in live_dir must be ignored (reject path).
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "unprotected_shares_count": 99,
                "entry_hold": {"held": True, "holds_total": 77},
            }
        ),
        encoding="utf-8",
    )
    _write_flat_observer(
        shared_dir,
        generated_at_utc=now,
        entry_hold={"held": True, "cause": "PROTECTION_GAP", "positions": [], "holds_total": 4},
    )
    manifest = aggregate_paper_farm_performance(shared_dir)
    _, prom = export_prometheus_metrics(manifest)
    samples = _prom_samples(prom)
    assert math.isnan(samples[("tier0_live_unprotected_shares_count", ())])
    assert samples[("tier0_live_protective_hold_active", ())] == 1.0
    assert samples[("tier0_live_protective_holds_total", ())] == 4.0
    _assert_one_hot_state(samples, "source_disagreement")

    # Malformed holds_total (bool / negative) is rejected cleanly to 0 without raising.
    _write_flat_observer(
        shared_dir,
        generated_at_utc=now,
        entry_hold={"held": False, "cause": None, "positions": [], "holds_total": True},
    )
    manifest_bad = aggregate_paper_farm_performance(shared_dir)
    _, prom_bad = export_prometheus_metrics(manifest_bad)
    samples_bad = _prom_samples(prom_bad)
    assert samples_bad[("tier0_live_protective_holds_total", ())] == 0.0
    assert samples_bad[("tier0_live_unprotected_shares_count", ())] == 0.0
    _assert_one_hot_state(samples_bad, "protected")
