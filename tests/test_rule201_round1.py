"""Regression checks for scan timing, evidence isolation and short order supervision."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import duckdb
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
    [
        (100, 110, "unknown"),
        (110, 100, "unknown"),
        (105.55, 105.56, "unknown"),
        (99, 100, "clear"),
        (110, 111, "active"),
    ],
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


@pytest.mark.usefixtures("last_closes_in_time")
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


@pytest.mark.parametrize("mode", ["writable", "readonly", "write_failure", "shared", "both"])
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
            if mode == "both":
                observed.append(kwargs["ssr_active_until_by_symbol"]["NVDA"] == "2025-12-02")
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
                stream = self.streams[self.feed]
                assert isinstance(stream, Stream)
                asyncio.run(stream.status(status))
                delivered.append(True)
            return super().wait(*args, **kwargs)

    monkeypatch.setattr(tiers, "_ScriptedTradeStream", Stream)
    monkeypatch.setattr(tiers, "_SupervisorDrive", Drive)
    monkeypatch.setattr(tiers, "_dir_bytes", protect)
    monkeypatch.setattr(ex, "is_row_ssr_active", observe)
    if mode == "write_failure":
        monkeypatch.setattr(ex, "save_persisted_ssr_active_map", fail)
    if mode in ("shared", "both"):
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


def test_paper_batch_quote_timestamp(tmp_path):
    brokers = {name: rule.Broker() for name in farm.ALPACA_LANE_PROFILES}
    paper = farm.PaperFarmCoordinator(
        tmp_path, alpaca_clients=brokers, auto_wire_ibkr_submitter=False
    )
    doc, symbol, _ = tiers._scan_with_one_mover("RTH", "SHORT", now_utc=NOW)
    row = doc["entries"][0] | {
        "best_bid": 100,
        "best_ask": 100.02,
        "latest_quote_timestamp_utc": NOW.isoformat(),
    }
    receipts = paper.dispatch_movers([row], macro_regime=-1, session="RTH", now_utc=NOW)
    assert len(receipts) == 1 and receipts[0]["ssr_tag"] == "SSR_STATUS_UNKNOWN"
    sent = [order for broker in brokers.values() for order in broker.sent]
    assert len(sent) == 1 and sent[0].symbol == symbol and sent[0].limit_price > 100


def test_paper_entry_ledger_tag(tmp_path):
    lane = tiers._paper_lane(tmp_path, rule.Broker())
    assert lane.submit_guarded_entry(
        symbol="ABC",
        side="SHORT",
        ref_price=Decimal("90"),
        now_s=NOW.timestamp(),
        best_bid=Decimal("90"),
        best_ask=Decimal("90.02"),
        quote_time=NOW,
    )
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        [(payload,)] = db.execute(
            "SELECT reconcile_reverse_state FROM paper_entry_decisions"
        ).fetchall()
    assert json.loads(payload)["ssr_tag"] == "SSR_STATUS_UNKNOWN"


def test_paper_one_unpriceable_order(tmp_path):
    doc, symbol, _ = tiers._scan_with_one_mover("RTH", "SHORT", now_utc=NOW)
    doc.pop("ssr_by_symbol")
    sims = tiers._paper_sims()
    for sim in sims.values():
        sim.set_price(symbol, "100.00")
        sim.set_asset(symbol, shortable=True, easy_to_borrow=True)
    quotes = SimpleNamespace(get_stock_latest_quote=lambda _: {})
    script: dict[int, Callable[[SimpleNamespace], None]] = {
        tick: lambda ctx: ctx.sip.deliver(symbol, "100.00", NOW) for tick in range(3, 13)
    }
    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        ticks=14,
        scan_doc=doc,
        data_client=quotes,
        script=script,
        now_utc=NOW,
    )
    assert not any(sim.calls("submit_order") for sim in sims.values())
    assert run.status["tick_admission_skips"]["QUOTE_MICROSTRUCTURE_OR_STALE_BEFORE_READ"] == 10
    for key in ("SSR_NO_QUOTE", "SSR_NO_QUOTE:2025-12-01"):
        assert sum(lane.counters.get(key, 0) for lane in run.farm.lanes.values()) == 1


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("missing", [True, False])
def test_repeg_budget(tmp_path, monkeypatch, live, active, missing):
    monkeypatch.setattr(ex, "is_live_micro_1share_enabled", lambda: True)
    broker = tiers._live_sim(session="RTH", start=NOW) if live else rule.Broker()
    lane = (tiers._live_lane if live else tiers._paper_lane)(tmp_path, broker)
    reads = []
    quotes = []

    def read(order_id):
        reads.append(order_id)
        return rule.Broker().get_order_by_id(order_id)

    def quote(req):
        quotes.append(req)
        return (
            {}
            if missing
            else {"ABC": SimpleNamespace(bid_price=97, ask_price=97.01, timestamp=NOW)}
        )

    monkeypatch.setattr(broker, "get_order_by_id", read)
    monkeypatch.setattr(
        broker, "replace_order_by_id", lambda *a, **kw: pytest.fail("unexpected replace")
    )
    repeg = ex.PendingEntryRepeg(
        lane=lane,
        symbol="ABC",
        side="SHORT",
        client_order_id="cid",
        broker_order_id="order",
        session="RTH",
        initial_limit_price=Decimal("96.05"),
        current_limit_price=Decimal("96.05"),
        hard_limit_price=Decimal("95.80"),
        cadence_secs=0,
        last_repeg_mono=0,
        max_repegs=3,
        ssr_active=active,
    )
    for step in range(10):
        ex.reconcile_pending_entry_repeg(
            repeg,
            data=SimpleNamespace(get_stock_latest_quote=quote),
            feed=scan.DataFeed.SIP,
            now_mono=10 + step * max(1, repeg.cadence_secs),
            now_s=NOW.timestamp(),
        )
    assert repeg.completed and repeg.repeg_count == len(reads) == len(quotes) == 3
    assert lane.counters["SSR_REPRICE_SKIPPED"] == 3
    assert not lane.counters.get("ssr_short_entry_blocks")


@pytest.mark.parametrize("venue", ["paper", "live", "ibkr"])
def test_restricted_quote_age(tmp_path, venue):
    if venue == "ibkr":
        lane = farm.IbkrPaperAdapter(tmp_path)
    else:
        lane = (
            tiers._live_lane(tmp_path, tiers._live_sim(session="RTH", start=NOW))
            if venue == "live"
            else tiers._paper_lane(tmp_path, rule.Broker())
        )
    for age in (5, 6):
        result = farm.ssr_short_limit(
            lane,
            "ABC",
            "active",
            Decimal("90.01"),
            Decimal("90"),
            Decimal("90.02"),
            NOW - timedelta(seconds=age),
            NOW,
        )
        assert result.allowed == (age == 5)
        if age > 5:
            assert result.reason == "SSR_NO_QUOTE"


def test_no_quote_order_identity(tmp_path):
    lane = tiers._paper_lane(tmp_path, rule.Broker())
    for cid in ("first", "first", "second"):
        assert (
            lane.submit_guarded_entry(
                symbol="ABC",
                side="SHORT",
                ref_price=Decimal("90"),
                client_order_id=cid,
                now_s=NOW.timestamp(),
            )
            is None
        )
    assert lane.counters["SSR_NO_QUOTE"] == 2
    assert lane.submit_guarded_entry(
        symbol="ABC",
        side="SHORT",
        ref_price=Decimal("90"),
        client_order_id="first",
        now_s=NOW.timestamp(),
        best_bid=Decimal("90"),
        best_ask=Decimal("90.02"),
        quote_time=NOW,
    )
    assert lane.counters["SSR_STATUS_UNKNOWN"] == 1


def test_reverse_checks_own_state(tmp_path):
    from tests.test_item960_pending_entry import _dispatch, _reverse

    sim = tiers._live_sim(session="RTH", start=NOW)
    args = _reverse(tmp_path, sim)
    shared = tmp_path / "shared"
    shared.mkdir()
    for name in (tiers._SCAN_MANIFEST, tiers._TCA_MANIFEST):
        (tmp_path / name).rename(shared / name)
    args["manifest_dir"] = shared
    scan.save_persisted_ssr_active_map(
        tmp_path / scan.DEFAULT_SSR_STATE_FILENAME, {"NVDA": NOW.date()}, as_of_date=NOW.date()
    )
    assert _dispatch(args) == (False, "REROUTED_TO_NVDS")
    assert not sim.calls("submit_order")


def test_live_batch_old_bid(tmp_path, monkeypatch):
    sim = tiers._live_sim(session="RTH", start=NOW)
    live, lane = tiers._live_farm(tmp_path, sim)
    monkeypatch.setattr(farm.AlpacaPaperLane, "entry_hold_reason", lambda *a, **kw: None)
    scan.save_persisted_ssr_active_map(
        tmp_path / scan.DEFAULT_SSR_STATE_FILENAME, {"NVDA": NOW.date()}, as_of_date=NOW.date()
    )
    doc, _, _ = tiers._scan_with_one_mover("RTH", "SHORT", now_utc=NOW)
    row = doc["entries"][0] | {
        "best_bid": 94,
        "best_ask": 94.02,
        "last_price": 95.25,
        "latest_quote_timestamp_utc": (NOW - timedelta(hours=1)).isoformat(),
    }
    assert not live.dispatch_movers([row], macro_regime=-1, session="RTH", now_utc=NOW)
    assert not sim.calls("submit_order")
    assert lane.counters["SSR_NO_QUOTE"] == 1


def test_new_minute_cannot_clear_history():
    class PreviousOnly(rule.Bars):
        def get_stock_bars(self, req):
            if req.start.date() == NOW.date():
                return {}
            return super().get_stock_bars(req)

    scanner = scan.ExtremeMoverScanner(data_client=PreviousOnly())
    for low, expected in ((95, "unknown"), (90, "active")):
        snapshot = {"ABC": {"minute_bar_timestamp_utc": NOW.isoformat(), "minute_bar_low": low}}
        record = scanner._ssr_evidence(["ABC"], NOW, {"ABC": 100}, {}, False, snapshots=snapshot)[
            "ABC"
        ]
        assert record["ssr_status"] == expected
        assert not record["ssr_windows"][1]["complete"]
        assert record["ssr_windows"][1]["minutes"] == 0


def test_scanner_status_write_failure(tmp_path):
    path = tmp_path / scan.DEFAULT_SSR_STATE_FILENAME
    path.mkdir()
    scanner = scan.ExtremeMoverScanner(ssr_state_path=path)
    event = scan.TradingStatus("ABC", {"sc": "E", "rc": "", "sm": "", "rm": "", "z": "A", "t": NOW})
    scanner.observe_trading_status(event, received=NOW)
    row = scanner._ssr_evidence(["ABC"], NOW, {}, {}, True)["ABC"]
    assert row["ssr_status"] == "active" and row["ssr_source"] == "official"
