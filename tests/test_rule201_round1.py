"""Regression checks for scan timing, evidence isolation and short order supervision."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests import test_live_tiers as tiers
from tests import test_rule201 as rule
from tests import test_scanner_feedback_policy_snapshot as fixtures

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as farm
from tier0_sota.live import scanner as scan

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
NOW = rule.NOW


@pytest.mark.parametrize("source", ["trade", "minute", "unchanged"])
def test_opening_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    start = datetime(2026, 9, 24, 13, 30, 5, tzinfo=UTC)
    clock = start
    scanner = replace(
        fixtures._offline_scanner(tmp_path, start),
        enable_full_market_sweep=True,
        snapshot_clock=lambda: clock,
    )
    monkeypatch.setattr(scan, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scan, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    data = scanner.data_client
    assert data
    snapshots, history = data.get_stock_snapshot, data.get_stock_bars
    calls = []

    def receive(req):
        nonlocal clock
        clock += timedelta(milliseconds=400)
        snaps = snapshots(req)
        if stock := snaps.get("CBRS"):
            price = 112 * 0.88 if source == "trade" else 112
            stamp = clock - timedelta(milliseconds=120)
            stock.latest_trade = SimpleNamespace(timestamp=stamp, price=price)
            stock.latest_quote = SimpleNamespace(
                timestamp=stamp, bid_price=price - 0.01, ask_price=price + 0.01
            )
            if source == "minute":
                stock.minute_bar = SimpleNamespace(
                    timestamp=start.replace(second=0), low=112 * 0.88, close=price, volume=100
                )
        return snaps

    def bars(req):
        if (
            str(req.timeframe) == "1Day"
            or req.start.date() < start.date()
            and str(req.timeframe) == "1Min"
        ):
            calls.append("history")
            return SimpleNamespace(
                data={
                    "CBRS": [
                        SimpleNamespace(timestamp=req.start.replace(tzinfo=UTC), close=112, low=112)
                    ]
                }
            )
        return history(req)

    borrow = scan.lookup_alpaca_paper_borrow

    def lookup(*args, **kwargs):
        calls.append("borrow")
        return borrow(*args, **kwargs)

    monkeypatch.setattr(scan, "lookup_alpaca_paper_borrow", lookup)
    monkeypatch.setattr(data, "get_stock_snapshot", receive)
    monkeypatch.setattr(data, "get_stock_bars", bars)
    path = tmp_path / tiers._SCAN_MANIFEST
    scanner.scan(output_path=path, now_utc=start)
    doc = json.loads(path.read_text())
    record = doc["ssr_by_symbol"]["CBRS"]
    expected = "clear" if source == "unchanged" else "active"
    assert clock > start and record["ssr_status"] == expected, record
    assert record["ssr_windows"][1]["minutes"] == 0
    assert farm.resolve_ssr_status("CBRS", root=tmp_path, now=clock) == expected
    if source == "unchanged":
        assert calls[-2:] == ["history", "history"] and "borrow" in calls[:-2], calls


@pytest.mark.parametrize(
    "raw,daily,expected",
    [(100, 110, "unknown"), (110, 100, "unknown"), (99, 100, "clear"), (110, 111, "active")],
)
def test_conflicting_close(raw, daily, expected):
    class Pair(rule.Bars):
        def get_stock_bars(self, req):
            data = super().get_stock_bars(req)
            if str(req.timeframe) == "1Day":
                data["ABC"].append(SimpleNamespace(timestamp=rule.FRIDAY, close=daily))
            return data

    assert rule.evidence(Pair(), raw)["ssr_status"] == expected


def test_wrong_daily_session():
    class OffDay(rule.Bars):
        def get_stock_bars(self, req):
            data = super().get_stock_bars(req)
            if str(req.timeframe) == "1Day":
                data["ABC"][0].timestamp = rule.FRIDAY
            return data

    assert rule.evidence(OffDay())["ssr_status"] == "unknown"


def test_overnight_reference(tmp_path, monkeypatch):
    received = []
    original = scan.ExtremeMoverScanner._ssr_evidence

    def evidence(self, symbols, now, closes, *args):
        received.append(closes)
        return original(self, symbols, now, closes, *args)

    monkeypatch.setattr(scan.ExtremeMoverScanner, "_ssr_evidence", evidence)
    fixtures._session_document(
        tmp_path, monkeypatch, clock="21:00", day="2026-09-24", prior_day="2026-09-23"
    )
    assert received == [None]


@pytest.mark.parametrize("case", ["secondary", "duplicate", "midnight", "corrupt", "expiry"])
def test_incomplete_clear(tmp_path, case):
    when = datetime(2025, 12, 2, 4, 59, 30, tzinfo=UTC) if case == "midnight" else NOW
    doc = tiers._clear_ssr(when)
    row = {}
    if case == "duplicate":
        doc["entries"] = [{"symbol": "NVDA", "ssr_status": "unknown"}]
    if case == "corrupt":
        doc["ssr_state_corrupt"] = True
    if case == "expiry":
        row["ssr_active_until_date"] = "bad"
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
    primary = tmp_path / "other" if case == "secondary" else tmp_path
    assert (
        farm.resolve_ssr_status(
            "NVDA", root=primary, secondary=tmp_path, now=when + timedelta(seconds=40), row=row
        )
        == "unknown"
    )


@pytest.mark.parametrize("mode", ["writable", "readonly", "write_failure", "shared"])
def test_supervisor_status_isolation(tmp_path, monkeypatch, mode):
    shared = tmp_path / "manifests"
    own = tmp_path / "live" / "manifests"
    status = SimpleNamespace(
        symbol="NVDA",
        tape="A",
        status_code="E",
        status_message="Short Sale Restriction",
        reason_code="",
        reason_message="",
        timestamp=NOW - timedelta(seconds=1),
    )
    observed = []
    delivered = []
    original = ex.is_row_ssr_active
    before = tiers._dir_bytes

    def observe(row, **kwargs):
        result = original(row, **kwargs)
        if (
            row is None
            and kwargs.get("symbol") == "NVDA"
            and "ssr_active_until_by_symbol" in kwargs
        ):
            observed.append(result)
        return result

    def protect(path):
        result = before(path)
        if path == shared and mode == "readonly":
            shared.chmod(0o555)
        return result

    def fail(*args, **kwargs):
        raise PermissionError("state unavailable")

    class Stream(tiers._ScriptedTradeStream):
        def subscribe_trading_statuses(self, cb, *symbols):
            self.status = cb
            self._handlers = {}

        def unsubscribe_trading_statuses(self, *symbols):
            pass

    class Drive(tiers._SupervisorDrive):
        def wait(self, *args, **kwargs):
            if not self.loop_ticks and not delivered and mode != "shared":
                asyncio.run(self.streams[self.feed].status(status))
                delivered.append(True)
            return super().wait(*args, **kwargs)

    monkeypatch.setattr(tiers, "_ScriptedTradeStream", Stream)
    monkeypatch.setattr(tiers, "_SupervisorDrive", Drive)
    monkeypatch.setattr(tiers, "_dir_bytes", protect)
    monkeypatch.setattr(ex, "is_row_ssr_active", observe)
    if mode == "write_failure":
        monkeypatch.setattr(ex, "save_persisted_ssr_active_map", fail)
    if mode == "shared":
        shared.mkdir()
        scan.save_persisted_ssr_active_map(
            shared / scan.DEFAULT_SSR_STATE_FILENAME, {"NVDA": NOW.date()}, as_of_date=NOW.date()
        )

    def drive():
        try:
            run = tiers._drive_live_supervisor(
                tmp_path, opt_in=False, session="RTH", side="LONG", now_utc=NOW
            )
            tiers._assert_live_supervisor_held_quietly(run)
        finally:
            shared.chmod(0o755)
        assert observed and all(observed)
        observed.clear()

    drive()
    if mode != "shared":
        assert delivered == [True]
    if mode != "write_failure":
        if mode != "shared":
            assert scan.load_persisted_ssr_active_map(
                own / scan.DEFAULT_SSR_STATE_FILENAME, as_of_date=NOW.date()
            )["NVDA"] == NOW.date() + timedelta(days=1)
        drive()
        (shared / tiers._SCAN_MANIFEST).write_text(json.dumps(tiers._clear_ssr(NOW)))
        assert farm.resolve_ssr_status("NVDA", root=shared, secondary=own, now=NOW) == "active"
