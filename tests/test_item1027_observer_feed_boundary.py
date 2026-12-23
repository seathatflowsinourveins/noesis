"""Synthetic observer feed transitions and the shared scanner publication contract."""

from __future__ import annotations

import contextlib
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest
from alpaca.data.timeframe import TimeFrame
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota.live import execution, paper_farm, runner, scanner

MOVERS = "live_whole_market_movers_manifest.json"
RANKING = "grand_market_ranking_manifest.json"
REASON = "FEED_BOUNDARY_FIRST_MINUTE_NO_BARS"


def _utc(local: str) -> datetime:
    return (
        datetime.fromisoformat(local).replace(tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)
    )


@pytest.fixture
def bars(monkeypatch):
    upgrade = Mock(wraps=scanner._apply_closed_bar_true_avwap_upgrades)
    monkeypatch.setattr(scanner, "_apply_closed_bar_true_avwap_upgrades", upgrade)
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner,
        "_discover_raw",
        lambda *a, **kw: {"ZZTEST": {"price": 20, "move": 0, "volume": 0, "tags": []}},
    )
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner,
        "_sweep_full_market_movers",
        lambda *a, qualifying_out, persist_all_market_parquets, **kw: (
            [],
            [],
            {},
            {"ZZTEST": {"last_price": 20, "prev_close": 19}},
        ),
    )
    return Mock(return_value={"ZZTEST": []})


def _scanner(now, bars):
    return scanner.ExtremeMoverScanner(
        observer=scanner.ObserverCycle(now, time.monotonic(), []),
        data_client=SimpleNamespace(get_stock_bars=bars),
        pin_symbols=(),
    )


@pytest.mark.parametrize(
    ("local", "feed"),
    [
        ("2026-12-07 20:00:00", "BOATS"),
        ("2026-12-07 20:00:59.999999", "BOATS"),
        ("2026-12-07 21:00:00", "SIP"),
        ("2026-12-07 21:00:59.999999", "SIP"),
        ("2026-12-06 20:00:00", "BOATS"),
        ("2026-12-06 21:00:00", "SIP"),
        ("2026-12-03 20:00:00", "BOATS"),
        ("2026-07-06 20:00:30", "BOATS"),
    ],
)
def test_empty_boundary_records_reason_without_publication(tmp_path, bars, local, feed):
    now = _utc(local)
    scan = _scanner(now, bars)
    for name in (MOVERS, RANKING):
        (tmp_path / name).write_text('{"generated_at_utc":"2026-01-01T00:00:00+00:00"}')
    prior = {p: p.read_bytes() for p in tmp_path.iterdir()}
    result = scan.scan(now_utc=now, output_path=tmp_path / MOVERS)
    bars.assert_called_once()
    request = bars.call_args.args[0]
    assert request.feed.name == feed
    assert request.timeframe.value == TimeFrame.Minute.value
    naive = now.replace(tzinfo=None)
    assert request.start == naive - timedelta(hours=6)
    assert request.end == naive.replace(second=0, microsecond=0) - timedelta(minutes=1)
    assert result["reason"] == REASON
    assert result["feed"] == feed
    assert result["status"] == "UNAVAILABLE"
    assert result["ranked_count"] is None
    assert 0 not in (result.get("ranked_count"), result.get("scan_rows"))
    assert "entries" not in result and "generated_at_utc" not in result
    assert scan.observer is not None
    assert scan.observer.status["sip"] == REASON
    assert scan.observer.visible == {}
    assert isinstance(scanner._apply_closed_bar_true_avwap_upgrades, Mock)
    scanner._apply_closed_bar_true_avwap_upgrades.assert_not_called()
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == prior


@pytest.mark.parametrize(
    ("local", "session", "feed"),
    [
        ("2026-12-07 20:01", "OVERNIGHT", "BOATS"),
        ("2026-12-07 20:59", "OVERNIGHT", "BOATS"),
        ("2026-12-07 21:01", "OVERNIGHT", "SIP"),
        ("2026-12-07 23:00", "OVERNIGHT", "SIP"),
        ("2026-12-08 00:00", "OVERNIGHT", "SIP"),
        ("2026-12-03 21:00", "OVERNIGHT", "BOATS"),
        ("2026-12-07 06:30", "PRE_MARKET", "SIP"),
        ("2026-12-07 12:00", "RTH", "SIP"),
        ("2026-12-07 19:59", "AFTER_HOURS", "SIP"),
        ("2026-12-11 20:00", "CLOSED", "SIP"),
        ("2026-12-24 21:00", "CLOSED", "SIP"),
        ("2026-12-24 17:00", "CLOSED", "SIP"),
    ],
)
def test_other_empty_bars_raise_for_selected_feed(tmp_path, bars, local, session, feed):
    now = _utc(local)
    assert scanner.eng.classify_us_equity_session_et(int(now.timestamp() * 1e9)) == session
    if session == "CLOSED":
        _check_closed_publication(tmp_path, now, bars)
        return
    scan = _scanner(now, bars)
    with pytest.raises(RuntimeError, match=f"^Required {feed} bars unavailable$"):
        scan.scan(now_utc=now, output_path=tmp_path / MOVERS)
    assert bars.call_args.args[0].feed.name == feed
    assert scan.observer is not None and scan.observer.status["sip"] == "unavailable"
    assert not (tmp_path / MOVERS).exists()


@pytest.mark.parametrize(
    ("local", "feed"),
    [("2026-12-07 20:00", "BOATS"), ("2026-12-07 21:00", "SIP"), ("2026-12-11 20:00", "SIP")],
)
def test_missing_snapshots_still_raise(tmp_path, monkeypatch, bars, local, feed):
    now = _utc(local)
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner,
        "_sweep_full_market_movers",
        lambda *a, qualifying_out, persist_all_market_parquets, **kw: ([], [], {}, {}),
    )
    if scanner.eng.classify_us_equity_session_et(int(now.timestamp() * 1e9)) == "CLOSED":
        _check_closed_publication(tmp_path, now, bars)
        return
    with pytest.raises(RuntimeError, match=f"Required whole-market snapshots unavailable.*{feed}"):
        _scanner(now, bars).scan(now_utc=now)
    bars.assert_not_called()


def _check_closed_publication(tmp_path, now, bars):
    scan = _scanner(now, bars)
    result = scan.scan(now_utc=now, output_path=tmp_path / MOVERS)
    assert scan.observer.status["sweep"] == scan.observer.status["sip"] == "ok"
    assert {"movers", "ranking"} <= scan.observer.visible.keys()
    movers = json.loads((tmp_path / MOVERS).read_text())
    ranking = json.loads((tmp_path / RANKING).read_text())
    assert movers["generated_at_utc"] == ranking["generated_at_utc"] == now.isoformat()
    assert movers["grand_market_ranking"] == ranking
    assert ranking["active_session"] == "CLOSED"
    assert movers["market_data_feed"] == "sip"
    assert movers["ranked_count"] == result["ranked_count"] == len(movers["entries"])
    assert not any(row["extreme_mover_eligible"] for row in movers["entries"])


@pytest.mark.parametrize("missing", ["client", "symbols", "request"])
def test_boundary_requires_a_completed_bars_request(monkeypatch, bars, missing):
    now = _utc("2026-12-07 20:00")
    scan = _scanner(now, bars)
    if missing == "client":
        scan = scanner.ExtremeMoverScanner(observer=scan.observer)
    if missing == "symbols":
        monkeypatch.setattr(scanner.ExtremeMoverScanner, "_discover_raw", lambda *a, **kw: {})
    if missing == "request":
        bars.side_effect = RuntimeError("request failed")
    with pytest.raises(
        RuntimeError, match="request failed" if missing == "request" else "bars unavailable"
    ):
        scan.scan(now_utc=now)


def test_boundary_with_bars_continues(monkeypatch, bars):
    now = _utc("2026-12-07 21:00")
    bars.return_value = {"ZZTEST": [SimpleNamespace(timestamp=now - timedelta(hours=2))]}
    next_stage = Mock(side_effect=RuntimeError("reached enrichment"))
    monkeypatch.setattr(scanner, "_apply_closed_bar_true_avwap_upgrades", next_stage)
    with pytest.raises(RuntimeError, match="reached enrichment"):
        _scanner(now, bars).scan(now_utc=now)
    next_stage.assert_called_once()


def test_no_observer_keeps_existing_enrichment_path(monkeypatch, bars):
    now = _utc("2026-12-07 20:00")
    scan = scanner.ExtremeMoverScanner(data_client=SimpleNamespace(get_stock_bars=bars))
    next_stage = Mock(side_effect=RuntimeError("reached enrichment"))
    monkeypatch.setattr(scanner, "_apply_closed_bar_true_avwap_upgrades", next_stage)
    with pytest.raises(RuntimeError, match="reached enrichment"):
        scan.scan(now_utc=now)
    next_stage.assert_called_once()


def test_boundary_preserves_preset_bundle(tmp_path, monkeypatch, bars):
    now = _utc("2026-12-07 20:00")
    scan = _scanner(now, bars)
    boundary = scan.scan(now_utc=now)
    factory = Mock(return_value=SimpleNamespace(scan=Mock(return_value=boundary)))
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "from_env", factory)
    bundle = tmp_path / "live_lane_order_preset_bundle.json"
    prior = b'{"presets":["synthetic"]}'
    bundle.write_bytes(prior)

    result = scanner.scan_extreme_movers(observer=scan.observer, output_path=tmp_path / MOVERS)

    assert factory.call_args.kwargs["observer"] is scan.observer
    assert bundle.read_bytes() == prior
    assert result is boundary and result["ranked_count"] is None


@pytest.mark.parametrize("funded", [False, True], ids=["paper", "funded-off"])
def test_observer_boundary_is_missing_data_to_execution(
    tmp_path: Path, monkeypatch, bars, funded, capsys
):
    now = _utc("2026-12-07 21:00:35")
    shared = tmp_path / "manifests"

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    with monkeypatch.context() as mp:
        mp.setattr(runner, "verify_paper_environment", lambda: None)
        mp.setattr(runner, "PaperFarmCoordinator", lambda _: SimpleNamespace(lanes={}, ibkr=None))
        mp.setattr(runner, "ibkr_health", lambda _: False)
        mp.setattr(runner, "refresh_accounts", lambda *a, **kw: {})
        mp.setattr(runner, "open_bounded_duckdb", lambda *a, **kw: contextlib.nullcontext())
        mp.setattr(runner, "datetime", Clock)
        mp.setattr(scanner, "datetime", Clock)
        mp.setattr(scanner, "capture_scan_clock_evidence", lambda **kw: {})
        mp.setattr(
            scanner.ExtremeMoverScanner,
            "from_env",
            lambda **kw: scanner.ExtremeMoverScanner(
                data_client=SimpleNamespace(get_stock_bars=bars), **kw
            ),
        )
        mp.setattr(sys, "argv", ["runner", "--observe", "--manifest-dir", str(shared)])
        runner.main()
        result = json.loads(capsys.readouterr().out)
    assert result["reason"] == REASON
    assert result["status"] == "UNAVAILABLE"
    assert result["scan_rows"] is None
    assert 0 not in (result.get("ranked_count"), result.get("scan_rows"))
    assert result["observer"]["stage_status"]["sip"] == REASON
    assert not (shared / "observer_failed_intervals.jsonl").exists()
    assert not (shared / MOVERS).exists() and not (shared / RANKING).exists()
    assert not (shared / "live_lane_order_preset_bundle.json").exists()
    assert json.loads((shared / "paper_farm_live_auto_entry_status.json").read_text()) == result
    assert not (shared / "paper_farm_live_performance_manifest.json").exists()

    monkeypatch.setenv("TIER0_VALKEY_ENABLED", "0")
    monkeypatch.setenv("TIER0_IBKR_NATIVE_SUBMITTER_ENABLED", "0")
    merge = Mock(wraps=execution._merge_scanner_candidate_rows)
    monkeypatch.setattr(execution, "_merge_scanner_candidate_rows", merge)
    brokers = (
        tiers._live_sim(session="OVERNIGHT", start=now)
        if funded
        else {
            acct: FaultInjectingAlpacaSim(session="OVERNIGHT", start=now)
            for acct in paper_farm.ALPACA_LANE_PROFILES
        }
    )
    run = tiers._run_p3_supervisor(
        tmp_path,
        brokers,
        session="OVERNIGHT",
        ticks=3,
        now_utc=now,
    )
    assert run.shared_dir == shared
    assert run.status["paper_only"] is not funded
    assert run.status["live_execution_enabled"] is False
    assert run.status["reconcile_health"]["last_error_type"] == "FileNotFoundError"
    assert run.status["supervision_faults"]["reconcile"] == 0
    merge.assert_not_called()
    assert run.status["managed_symbols"] == []
    assert run.status["pending_reverse_queue"] == []
    assert run.status["auto_reverses_dispatched_total"] == 0
    sims = brokers.values() if isinstance(brokers, dict) else [brokers]
    assert all(not sim.calls("submit_order") for sim in sims)


@pytest.mark.usefixtures("last_closes_in_time")
def test_boundary_writes_nothing_until_first_closed_bar(tmp_path: Path, monkeypatch):
    from tier0_sota.live import all_market_sector_ranker as ranker

    now = _utc("2026-12-07 20:00")
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_MANIFEST_DIR", str(manifests))
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner, "_load_nms_universe", lambda *_: {"ZZTEST": "NASDAQ"}
    )
    snapshot = SimpleNamespace(
        latest_trade=SimpleNamespace(price=21.0, timestamp=now),
        daily_bar=SimpleNamespace(
            close=21.0, open=20.0, volume=1_500_000, timestamp=_utc("2026-12-08 00:00")
        ),
        previous_daily_bar=SimpleNamespace(
            timestamp=_utc("2026-12-07 00:00"), close=20.0, volume=300_000
        ),
    )
    bars = []
    client = SimpleNamespace(
        get_stock_snapshot=lambda _: {"ZZTEST": snapshot},
        get_stock_bars=lambda req: (
            {"ZZTEST": bars} if req.timeframe.value == TimeFrame.Minute.value else {}
        ),
    )

    def scan_at(instant):
        return scanner.ExtremeMoverScanner(
            observer=scanner.ObserverCycle(instant, time.monotonic(), []),
            data_client=client,
            pin_symbols=("ZZTEST",),
            enable_sec_pit_catalysts=False,
        ).scan(now_utc=instant, output_path=manifests / MOVERS)

    result = scan_at(now)
    assert result["status"] == "UNAVAILABLE" and result["reason"] == REASON
    assert result["ranked_count"] is None
    assert list(tmp_path.rglob("*")) == [manifests]

    # The same real sweep and writable output directory must publish on the next minute.
    bars.append(
        SimpleNamespace(timestamp=now, open=20.0, high=21.0, low=20.0, close=21.0, volume=50000)
    )
    # Supply a real second-minute price pair. An unverified empty observation
    # is not a successful publication after the feed handoff.
    next_minute = now + timedelta(minutes=1)
    snapshot.latest_trade.timestamp = next_minute
    snapshot.latest_quote = SimpleNamespace(timestamp=next_minute, bid_price=20.99, ask_price=21.01)
    scan_at(next_minute)
    for name in (
        MOVERS,
        ranker.LIVE_5PILLAR_PARQUET_FILENAME,
        ranker.LIVE_SECTOR_BOARD_PARQUET_FILENAME,
    ):
        assert (manifests / name).stat().st_size > 0
