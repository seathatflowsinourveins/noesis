"""Unit & E2E FSM tests for flatten-first auto-reverse dispatch & 60s rapid re-entry gating."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import DEFAULT, Mock
from uuid import uuid4

import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.trading.requests import LimitOrderRequest
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim

from tier0_sota import engine, risk
from tier0_sota.live import execution
from tier0_sota.live.paper_farm import (
    INVERSE_HEDGE_SYMBOLS,
    SINGLE_STOCK_INVERSE_ETF_MAP,
    AlpacaLiveVenueCoordinator,
    PaperFarmCoordinator,
    _ensure_entry_decisions_table,
    open_bounded_duckdb,
    select_short_or_inverse_fallback,
)

# Legitimate pre-cutover OVERNIGHT BOATS instant: Thu 2026-12-03 22:00 ET.
_PRE_CUTOVER_OVERNIGHT_BOATS_UTC = datetime(2026, 12, 4, 3, 0, 0, tzinfo=UTC)


def _utc_ns(moment: datetime) -> int:
    utc = moment.astimezone(UTC)
    return (
        int((utc - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds()) * 1_000_000_000
        + utc.microsecond * 1_000
    )


class _AnchoredDateTimeMeta(type):
    def __instancecheck__(cls, obj: object) -> bool:
        return isinstance(obj, datetime)


def _anchor_execution_clock(monkeypatch: pytest.MonkeyPatch, fixed_now: datetime) -> None:
    """Anchor ``execution`` wall-clock reads to ``fixed_now`` without stubbing feed selection."""
    utc_now = fixed_now.astimezone(UTC)
    fixed_ns = _utc_ns(utc_now)
    fixed_s = utc_now.timestamp()

    class _AnchoredDateTime(datetime, metaclass=_AnchoredDateTimeMeta):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Any:
            return utc_now.astimezone(tz) if tz is not None else utc_now.replace(tzinfo=None)

    clock = SimpleNamespace(
        time_ns=lambda: fixed_ns,
        time=lambda: fixed_s,
        monotonic=time.monotonic,
        sleep=time.sleep,
    )
    monkeypatch.setattr(execution, "time", clock)
    monkeypatch.setattr(execution, "datetime", _AnchoredDateTime)


def _write_clean_tca_manifest(manifest_dir: Path, *, allow: bool = True) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "parity_within_2x_envelope": allow,
                "liquid_ge10_within_2x_envelope": allow,
                "liquid_ge10_tca_rows": 25,
                "min_liquid_entry_price_usd": 10.0,
            }
        ),
        encoding="utf-8",
    )


class _FakePaperBroker:
    """In-memory paper-only Alpaca broker mock tracking positions, OTO orders & borrow state."""

    def __init__(
        self,
        *,
        positions: list[SimpleNamespace] | None = None,
        etb_symbols: set[str] | None = None,
        overnight_symbols: set[str] | None = None,
        clock_open: bool = True,
        equity: str = "100000",
        last_equity: str = "100000",
    ) -> None:
        self._base_url = "https://paper-api.alpaca.markets"
        self.identity = uuid4()
        self.positions: dict[str, SimpleNamespace] = {
            p.symbol.upper(): p for p in (positions or [])
        }
        self.etb_symbols = {s.upper() for s in (etb_symbols or set())}
        self.overnight_symbols = {s.upper() for s in (overnight_symbols or set())}
        self.clock_open = clock_open
        self.equity = equity
        self.last_equity = last_equity
        self.submitted_requests: list[Any] = []
        self._orders_by_id: dict[str, SimpleNamespace] = {}
        self._orders_by_cid: dict[str, SimpleNamespace] = {}
        self._seq = 0

    def get_account(self) -> SimpleNamespace:
        return SimpleNamespace(
            id=self.identity,
            status=SimpleNamespace(value="ACTIVE"),
            account_blocked=False,
            trading_blocked=False,
            trade_suspended_by_user=False,
            equity=self.equity,
            last_equity=self.last_equity,
            cash=self.equity,
            buying_power="200000",
        )

    def get_clock(self) -> SimpleNamespace:
        return SimpleNamespace(is_open=self.clock_open)

    def get_all_positions(self) -> list[SimpleNamespace]:
        return list(self.positions.values())

    def get_open_position(self, symbol: str) -> SimpleNamespace:
        sym = symbol.upper()
        if sym not in self.positions:
            raise APIError(json.dumps({"code": 40410000, "message": "not found"}))
        return self.positions[sym]

    def get_asset(self, symbol: str) -> SimpleNamespace:
        sym = symbol.upper()
        attrs = ["overnight_tradable"] if sym in self.overnight_symbols else []
        return SimpleNamespace(
            symbol=sym,
            tradable=True,
            shortable=sym in self.etb_symbols,
            easy_to_borrow=sym in self.etb_symbols,
            attributes=attrs,
        )

    def get_orders(self, *_a: Any, **_kw: Any) -> list[SimpleNamespace]:
        return [
            o
            for o in self._orders_by_id.values()
            if getattr(getattr(o, "status", None), "value", "") not in execution.TERMINAL
        ]

    def get_order_by_id(self, order_id: str, *_a: Any, **_kw: Any) -> SimpleNamespace:
        if order_id not in self._orders_by_id:
            err = APIError(json.dumps({"code": 40410000, "message": "order not found"}))
            err._http_error = SimpleNamespace(response=SimpleNamespace(status_code=404))
            raise err
        return self._orders_by_id[order_id]

    def get_order_by_client_id(self, client_order_id: str) -> SimpleNamespace:
        if client_order_id not in self._orders_by_cid:
            err = APIError(json.dumps({"code": 40410000, "message": "client order not found"}))
            err._http_error = SimpleNamespace(response=SimpleNamespace(status_code=404))
            raise err
        return self._orders_by_cid[client_order_id]

    def cancel_order_by_id(self, order_id: str) -> None:
        if order_id in self._orders_by_id:
            self._orders_by_id[order_id].status = SimpleNamespace(value="canceled")

    def submit_order(self, req: Any) -> SimpleNamespace:
        self._seq += 1
        oid = f"ord-{self._seq}"
        self.submitted_requests.append(req)
        sym = str(req.symbol).upper()
        side_val = str(getattr(req.side, "value", req.side)).lower()
        cid = str(getattr(req, "client_order_id", "") or f"cid-{oid}")
        legs: list[SimpleNamespace] = []
        stop_loss = getattr(req, "stop_loss", None)
        if stop_loss is not None and getattr(stop_loss, "stop_price", None) is not None:
            child_id = f"child-{oid}"
            exit_side = "sell" if side_val == "buy" else "buy"
            child = SimpleNamespace(
                id=child_id,
                symbol=sym,
                side=SimpleNamespace(value=exit_side),
                type=SimpleNamespace(value="stop"),
                order_type=SimpleNamespace(value="stop"),
                time_in_force=SimpleNamespace(value="gtc"),
                qty=str(req.qty),
                status=SimpleNamespace(value="new"),
                stop_price=str(stop_loss.stop_price),
                replaced_by=None,
                filled_qty="0",
            )
            self._orders_by_id[child_id] = child
            legs.append(child)
        fill_px = getattr(req, "limit_price", None) or getattr(req, "stop_price", None) or 100.0
        order = SimpleNamespace(
            id=oid,
            client_order_id=cid,
            symbol=sym,
            side=SimpleNamespace(value=side_val),
            status=SimpleNamespace(value="filled"),
            filled_qty=str(req.qty),
            filled_avg_price=str(fill_px),
            stop_price=str(getattr(req, "stop_price", "") or ""),
            legs=legs,
            replaced_by=None,
            submitted_at=datetime.now(UTC),
            filled_at=datetime.now(UTC) - timedelta(seconds=30),
        )
        self._orders_by_id[oid] = order
        self._orders_by_cid[cid] = order
        if isinstance(req, LimitOrderRequest):
            qty_signed = str(req.qty if side_val == "buy" else -float(req.qty))
            self.positions[sym] = SimpleNamespace(
                symbol=sym,
                qty=qty_signed,
                qty_available=str(req.qty),
                side="long" if side_val == "buy" else "short",
                avg_entry_price=str(fill_px),
                current_price=str(fill_px),
            )
        return order


class _FakeDataClient:
    def __init__(self, quotes: dict[str, tuple[float, float]]) -> None:
        self.quotes = quotes
        self.now_override: datetime | None = None
        self.requested_feeds: list[Any] = []

    def get_stock_latest_quote(self, req: Any) -> dict[str, SimpleNamespace]:
        self.requested_feeds.append(getattr(req, "feed", None))
        sym = str(req.symbol_or_symbols).upper()
        bid, ask = self.quotes[sym]
        ts = self.now_override or datetime.now(UTC)
        return {sym: SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=ts)}


def _make_farm(
    tmp_path: Path,
    *,
    pa1: _FakePaperBroker | None = None,
    pa2: _FakePaperBroker | None = None,
    pa3: _FakePaperBroker | None = None,
) -> tuple[PaperFarmCoordinator, dict[str, _FakePaperBroker]]:
    brokers = {
        "ALPACA_PA1": pa1 or _FakePaperBroker(),
        "ALPACA_PA2": pa2 or _FakePaperBroker(),
        "ALPACA_PA3": pa3 or _FakePaperBroker(),
    }
    _write_clean_tca_manifest(tmp_path, allow=True)
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)
    return farm, brokers


def _make_closed_or_open_guard(
    farm: PaperFarmCoordinator,
    *,
    account: str = "ALPACA_PA1",
    symbol: str = "NVDA",
    side: risk.Side = "LONG",
    entry_px: str = "140.00",
    stop_px: str = "137.20",
    session: str = "RTH",
    parent_status: str = "filled",
    child_status: str = "filled",
    reverse_flatten: bool = True,
    now_utc: datetime | None = None,
) -> execution.Guard:
    now = now_utc or datetime.now(UTC)
    lane = farm.lanes[account]
    child = SimpleNamespace(
        id=f"child-{symbol}",
        symbol=symbol,
        side=SimpleNamespace(value="sell" if side == "LONG" else "buy"),
        status=SimpleNamespace(value=child_status),
        stop_price=stop_px,
        replaced_by=None,
        filled_qty="10" if child_status == "filled" else "0",
    )
    parent = SimpleNamespace(
        id=f"parent-{symbol}",
        client_order_id=f"cid-{symbol.lower()}-1",
        symbol=symbol,
        status=SimpleNamespace(value=parent_status),
        filled_qty="10",
        filled_avg_price=entry_px,
        legs=[child],
        submitted_at=now - timedelta(minutes=5),
        filled_at=now - timedelta(minutes=5),
    )
    guard = execution.Guard(
        lane=lane,
        client_id=f"cid-{symbol.lower()}-1",
        symbol=symbol,
        side=side,
        initial=Decimal(stop_px),
        stop=Decimal(stop_px),
        natr=Decimal("0.020"),
        entered_session=session,
        triggered=True,
        parent=parent,
        child=child,
        reverse_flatten=reverse_flatten,
    )
    if reverse_flatten:
        spec = guard._trail_spec(session, Decimal(entry_px))
        guard._record_reverse_candidate(Decimal(entry_px), session, spec, now_utc=now)
        guard.reentry_eligible_after_utc = (now + timedelta(seconds=60)).isoformat()
    return guard


def test_restore_reverse_queue_skips_ledger_without_queue_column(tmp_path: Path) -> None:
    farm, _ = _make_farm(tmp_path)
    lane = farm.lanes["ALPACA_PA1"]
    with open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute("CREATE TABLE paper_entry_decisions (client_order_id VARCHAR PRIMARY KEY)")
    pending: dict[str, execution.PendingReverseCandidate] = {}
    execution._restore_reverse_queue(farm, pending, now_utc=datetime.now(UTC))
    assert not pending
    with open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert [col[0] for col in db.execute("DESCRIBE paper_entry_decisions").fetchall()] == [
            "client_order_id"
        ]


def test_guard_reconcile_metadata_owns_journal_until_tick_expiry(tmp_path: Path) -> None:
    now = datetime(2026, 10, 15, 15, tzinfo=UTC)
    farm, _ = _make_farm(tmp_path)
    guard = _make_closed_or_open_guard(farm, now_utc=now)
    guard.reconcile_reverse_decision = {"flatten_first": True}
    with open_bounded_duckdb(guard.lane.duckdb_path) as db:
        _ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, closed_at) VALUES (?, ?)",
            [guard.client_id, now],
        )
    pending: dict[str, execution.PendingReverseCandidate] = {}
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={acct: {} for acct in farm.lanes},
        pending_reverses=pending,
        reentry_cooldowns={},
        session="RTH",
        now_utc=now,
    )
    assert pending["NVDA"].journal_account == guard.lane.account
    query = "SELECT reverse_queue_state FROM paper_entry_decisions WHERE client_order_id=?"
    with open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        assert db.execute(query, [guard.client_id]).fetchall() == [
            (execution._REVERSE_QUEUE.dump_json(pending["NVDA"]).decode(),)
        ]
    expired = now + timedelta(seconds=execution.PENDING_REVERSE_TTL_SECS + 1)
    assert execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=_FakeDataClient({}),
        trade=SimpleNamespace(symbol="NVDA", price=140, timestamp=expired),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=pending,
        reentry_cooldowns={},
        now_utc=expired,
    ) == (False, "PENDING_REVERSE_EXPIRED")
    assert not pending
    with open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        assert db.execute(query, [guard.client_id]).fetchone() == (None,)


def test_flatten_first_ordering_never_simultaneous_opposing_legs(tmp_path: Path) -> None:
    """Reverse candidate is NOT enqueued or dispatched until broker-side flat is confirmed."""
    now = datetime.now(UTC)
    nvda_pos = SimpleNamespace(
        symbol="NVDA",
        qty="10",
        qty_available="10",
        side="long",
        avg_entry_price="140.00",
        current_price="143.00",
    )
    pa1 = _FakePaperBroker(positions=[nvda_pos], etb_symbols={"NVDA"})
    farm, _ = _make_farm(tmp_path, pa1=pa1)
    farm.symbol_lock.try_claim("NVDA", "ALPACA_PA1")

    # 1. While NVDA LONG position is still open on broker, flatten-first blocks queueing & dispatch.
    guard = _make_closed_or_open_guard(
        farm,
        symbol="NVDA",
        side="LONG",
        session="RTH",
        parent_status="filled",
        child_status="new",
        reverse_flatten=True,
        now_utc=now,
    )
    pending_reverses: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec_open = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={"ALPACA_PA1": {"NVDA": nvda_pos}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now,
    )
    assert rec_open["closed_symbols"] == []
    assert rec_open["enqueued_reverses"] == []
    assert pending_reverses == {}
    assert "NVDA" in farm.symbol_lock.snapshot()

    # Even if a pending reverse were forcibly placed while position still open, admission refuses!
    fake_pending = execution.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="LONG",
        source_client_id=guard.client_id,
        reverse_symbol="NVDA",
        reverse_side="SHORT",
        reverse_origin="DIRECT_SHORT_ETB",
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.020"),
        spread_bps=Decimal("5"),
        trigger_px=Decimal("143.00"),
        armed_at_utc=now.isoformat(),
        enqueued_at_utc=now.isoformat(),
        preferred_account="ALPACA_PA1",
    )
    data = _FakeDataClient({"NVDA": (142.98, 143.02)})
    data.now_override = now
    trade = SimpleNamespace(symbol="NVDA", price=143.00, timestamp=now)
    ok_still_open, reason_open = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=trade,
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses={"NVDA": fake_pending},
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert ok_still_open is False
    assert reason_open == "NOT_CONFIRMED_FLAT"
    assert pa1.submitted_requests == []

    # 2. Broker confirms flat: position gone, child order filled -> lock released, reverse enqueued.
    pa1.positions.clear()
    guard.child.status = SimpleNamespace(value="filled")
    # The exit spent two minutes awaiting settlement after its first stop trigger.
    guard.reentry_eligible_after_utc = (now - timedelta(seconds=60)).isoformat()
    incomplete = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={"ALPACA_PA2": {}},
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now,
    )
    assert incomplete["closed_symbols"] == [] and cooldowns == {} and pending_reverses == {}
    rec_flat = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now,
    )
    assert rec_flat["closed_symbols"] == ["NVDA"]
    assert rec_flat["enqueued_reverses"] == ["NVDA"]
    assert "NVDA" not in farm.symbol_lock.snapshot()
    assert "NVDA" in pending_reverses
    assert pending_reverses["NVDA"].reverse_side == "SHORT"
    assert pending_reverses["NVDA"].reverse_origin == "DIRECT_SHORT_ETB"
    assert cooldowns["NVDA"].closed_side == "LONG"
    assert not cooldowns["NVDA"].is_ready(now + timedelta(seconds=29))
    assert cooldowns["NVDA"].is_ready(now + timedelta(seconds=30))

    # 3. Immediate tick within opposite-side cooldown is blocked; fresh tick after 60s dispatches
    # NVDA SHORT with native OTO stop & increments counter.
    active_guards: dict[str, execution.Guard] = {}
    ok_early, reason_early = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=trade,
        feed=DataFeed.SIP,
        session="RTH",
        guards=active_guards,
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert (ok_early, reason_early) == (False, "OPPOSITE_SIDE_COOLDOWN_ACTIVE")
    now_after_opp_cd = now + timedelta(seconds=61)
    data.now_override = now_after_opp_cd
    trade_after_cd = SimpleNamespace(symbol="NVDA", price=143.00, timestamp=now_after_opp_cd)
    ok_rev, reason_rev = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=trade_after_cd,
        feed=DataFeed.SIP,
        session="RTH",
        guards=active_guards,
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        now_utc=now_after_opp_cd,
    )
    assert ok_rev is True
    assert reason_rev == "AUTO_REVERSE_DISPATCHED"
    assert pending_reverses == {}
    assert farm.lanes["ALPACA_PA1"].counters["auto_reverses_dispatched"] == 1
    assert "NVDA" in active_guards
    assert active_guards["NVDA"].side == "SHORT"
    assert active_guards["NVDA"].child is not None
    assert len(pa1.submitted_requests) == 1
    assert pa1.submitted_requests[0].side.value == "sell"


def test_overnight_alpaca_inverse_etf_substitution_soxs_and_sqqq(tmp_path: Path) -> None:
    """OVERNIGHT Alpaca reverses substitute SOXS/SQQQ LONG and respect opposing pair guard."""
    # Green tape requires a confirmed peak for both fallback and direct inverse legs.
    green = {"mtf_sync_state": "PULLBACK_LONG_DIP", "benchmark_daily_pct": {"QQQ": 3.25}}
    for symbol in ("AAPL", "MSFT", "META", "TSLA", "NVDA", *sorted(INVERSE_HEDGE_SYMBOLS)):
        direct = symbol in INVERSE_HEDGE_SYMBOLS
        side = "BUY" if direct else "SELL"
        inverse = symbol if direct else SINGLE_STOCK_INVERSE_ETF_MAP[symbol]
        for confirmed in (False, True):
            route = select_short_or_inverse_fallback(
                symbol,
                market_regime=-1,
                borrow_meta={"side": side, "peak_confirmed": confirmed},
                session="OVERNIGHT",
                mtf_sync=green,
            )
            expected = (inverse, "LONG", f"INVERSE_HEDGE_{inverse}") if confirmed else None
            assert route == expected, (symbol, confirmed)

    now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    pa1 = _FakePaperBroker(overnight_symbols={"SOXS", "SQQQ", "AMD", "QQQ"})
    pa3 = _FakePaperBroker(overnight_symbols={"SOXS", "SQQQ", "AMD", "QQQ"})
    farm, _ = _make_farm(tmp_path, pa1=pa1, pa3=pa3)

    # Case A: AMD (semi sector) LONG climax reverse in OVERNIGHT -> SOXS LONG via BOATS.
    amd_guard = _make_closed_or_open_guard(
        farm,
        account="ALPACA_PA1",
        symbol="AMD",
        side="LONG",
        entry_px="150.00",
        stop_px="148.50",
        session="OVERNIGHT",
        reverse_flatten=True,
        now_utc=now,
    )
    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"AMD": amd_guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        now_utc=now,
    )
    assert rec["enqueued_reverses"] == ["SOXS"]
    assert pending["SOXS"].reverse_side == "LONG"
    assert pending["SOXS"].reverse_origin == "INVERSE_HEDGE_SOXS"

    data = _FakeDataClient(
        {"SOXS": (24.99, 25.01), "SQQQ": (12.99, 13.01), "QQQ": (499.98, 500.02)}
    )
    data.now_override = now
    active_guards: dict[str, execution.Guard] = {}
    ok_soxs, reason_soxs = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="SOXS", price=25.00, timestamp=now),
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert ok_soxs is True
    assert reason_soxs == "AUTO_REVERSE_DISPATCHED"
    assert "SOXS" in active_guards
    assert active_guards["SOXS"].side == "LONG"
    assert farm.lanes["ALPACA_PA1"].counters["auto_reverses_dispatched"] == 1
    assert pa1.submitted_requests[0].symbol == "SOXS"
    assert pa1.submitted_requests[0].side.value == "buy"
    assert pa1.submitted_requests[0].extended_hours is True

    # Case B: QQQ reverse staged in AFTER_HOURS as QQQ SHORT transitions to OVERNIGHT -> SQQQ LONG.
    qqq_guard = _make_closed_or_open_guard(
        farm,
        account="ALPACA_PA3",
        symbol="QQQ",
        side="LONG",
        entry_px="500.00",
        stop_px="495.00",
        session="AFTER_HOURS",
        reverse_flatten=True,
        now_utc=now,
    )
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"QQQ": qqq_guard},
        active_guards=active_guards,
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="AFTER_HOURS",
        now_utc=now,
    )
    assert "QQQ" in pending and pending["QQQ"].reverse_side == "SHORT"

    # Tick arrives during OVERNIGHT on BOATS -> re-routed from QQQ SHORT to SQQQ LONG.
    ok_reroute, reason_reroute = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="QQQ", price=500.00, timestamp=now),
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert ok_reroute is False
    assert reason_reroute == "REROUTED_TO_SQQQ"
    assert "QQQ" not in pending
    assert "SQQQ" in pending and pending["SQQQ"].reverse_origin == "INVERSE_HEDGE_SQQQ"

    # Case C: Opposing inverse pair guard blocks SQQQ LONG while TQQQ LONG is open on another lane.
    tqqq_pos = SimpleNamespace(
        symbol="TQQQ",
        qty="5",
        qty_available="5",
        side="long",
        avg_entry_price="80.00",
        current_price="80.00",
    )
    farm.lanes["ALPACA_PA2"].trading_client.positions["TQQQ"] = tqqq_pos
    ok_conflict, reason_conflict = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="SQQQ", price=13.00, timestamp=now),
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert ok_conflict is False
    assert reason_conflict == "OPPOSING_INVERSE_PAIR_CONFLICT"

    # Once TQQQ closes, SQQQ dispatches cleanly on the next BOATS tick!
    farm.lanes["ALPACA_PA2"].trading_client.positions.clear()
    ok_sqqq, reason_sqqq = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="SQQQ", price=13.00, timestamp=now),
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert ok_sqqq is True
    assert reason_sqqq == "AUTO_REVERSE_DISPATCHED"
    assert "SQQQ" in active_guards
    assert farm.lanes["ALPACA_PA3"].counters["auto_reverses_dispatched"] == 1


def test_htb_short_reverse_reroutes_to_inverse_etf_and_direct_long_reversal(tmp_path: Path) -> None:
    """RTH HTB short reverse falls back to SOXS; SHORT guard reverses to DIRECT_LONG_REVERSAL."""
    now = datetime.now(UTC)
    # AMD is NOT in etb_symbols (HTB), PLTR is regular equity.
    pa1 = _FakePaperBroker(etb_symbols=set())
    farm, _ = _make_farm(tmp_path, pa1=pa1)
    data = _FakeDataClient(
        {"AMD": (149.98, 150.02), "SOXS": (24.99, 25.01), "PLTR": (60.00, 60.02)}
    )
    data.now_override = now
    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    active_guards: dict[str, execution.Guard] = {}

    # 1. HTB AMD LONG -> AMD SHORT reroutes cleanly to SOXS LONG.
    amd_guard = _make_closed_or_open_guard(
        farm, symbol="AMD", side="LONG", session="RTH", reverse_flatten=True, now_utc=now
    )
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"AMD": amd_guard},
        active_guards=active_guards,
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now,
    )
    now_rev = now + timedelta(seconds=61)
    data.now_override = now_rev
    ok_htb, reason_htb = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="AMD", price=150.00, timestamp=now_rev),
        feed=DataFeed.SIP,
        session="RTH",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now_rev,
    )
    assert ok_htb is False
    assert reason_htb == "HTB_REROUTED_TO_SOXS"
    assert "SOXS" in pending and pending["SOXS"].reverse_origin == "INVERSE_HEDGE_SOXS"

    ok_soxs, reason_soxs = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="SOXS", price=25.00, timestamp=now_rev),
        feed=DataFeed.SIP,
        session="RTH",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now_rev,
    )
    assert ok_soxs is True
    assert reason_soxs == "AUTO_REVERSE_DISPATCHED"

    # 2. SHORT guard on PLTR reverses to DIRECT_LONG_REVERSAL.
    pltr_guard = _make_closed_or_open_guard(
        farm,
        symbol="PLTR",
        side="SHORT",
        entry_px="60.00",
        stop_px="61.20",
        session="RTH",
        reverse_flatten=True,
        now_utc=now,
    )
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"PLTR": pltr_guard},
        active_guards=active_guards,
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now,
    )
    assert pending["PLTR"].reverse_side == "LONG"
    assert pending["PLTR"].reverse_origin == "DIRECT_LONG_REVERSAL"
    ok_long, reason_long = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="PLTR", price=60.01, timestamp=now_rev),
        feed=DataFeed.SIP,
        session="RTH",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now_rev,
    )
    assert ok_long is True
    assert reason_long == "AUTO_REVERSE_DISPATCHED"
    assert active_guards["PLTR"].side == "LONG"
    assert farm.lanes["ALPACA_PA1"].counters["auto_reverses_dispatched"] == 2


def test_fail_closed_breaker_exit_reserve_tca_quote_and_live_refusal(tmp_path: Path) -> None:
    """Fail-closed blocking on -1.50% breaker, exit RPM reserve, adverse TCA, wide quote, & live."""
    # Pin to 10:00 ET RTH so refresh_accounts evaluates the settled daily fuse rather than the
    # 00:00-04:00 ET pre-settlement interim baseline window.
    now = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    pa1 = _FakePaperBroker(etb_symbols={"NVDA"})
    farm, _ = _make_farm(tmp_path, pa1=pa1)
    data = _FakeDataClient({"NVDA": (140.00, 140.02)})
    data.now_override = now

    cooldown = execution.RapidReentryCooldown(
        symbol="NVDA",
        closed_side="LONG",
        reentry_eligible_after_utc=(now + timedelta(seconds=60)).isoformat(),
        closed_at_utc=now.isoformat(),
        source_client_id="cid-1",
        account="ALPACA_PA1",
    )

    # 1. Premature same-side churn (< 60s) blocked; >= 60s admitted.
    ok_early, r_early = execution.is_rapid_reentry_ready_for_lane(
        farm.lanes["ALPACA_PA1"], cooldown, side="LONG", now_utc=now + timedelta(seconds=30)
    )
    assert (ok_early, r_early) == (False, "REENTRY_COOLDOWN_ACTIVE")

    ok_ready, r_ready = execution.is_rapid_reentry_ready_for_lane(
        farm.lanes["ALPACA_PA1"], cooldown, side="LONG", now_utc=now + timedelta(seconds=60)
    )
    assert (ok_ready, r_ready) == (True, "RAPID_REENTRY_READY")

    # Opposite side is NOT blocked by same-side rapid re-entry cooldown.
    ok_opp, r_opp = execution.is_rapid_reentry_ready_for_lane(
        farm.lanes["ALPACA_PA1"], cooldown, side="SHORT", now_utc=now + timedelta(seconds=10)
    )
    assert (ok_opp, r_opp) == (True, "NO_SAME_SIDE_COOLDOWN")

    # 2. -1.50% daily drawdown breaker: PAPER is record-only (Owner 2026-12-08 20:08 EST, Item 736),
    # while LIVE remains strictly fail-closed and blocks BOTH reverse & re-entry.
    for lane in farm.lanes.values():
        lane.trading_client.equity = "98400"
        lane.breaker.update(realized_pnl=Decimal("-1600"))
        assert lane.breaker.allow_entry() is False
        assert lane.is_under_paper_breaker_override is True

    ok_brk_paper, r_brk_paper = execution.is_rapid_reentry_ready_for_lane(
        farm.lanes["ALPACA_PA1"], cooldown, side="LONG", now_utc=now + timedelta(seconds=65)
    )
    assert (ok_brk_paper, r_brk_paper) == (True, "RAPID_REENTRY_READY")

    pending = {
        "NVDA": execution.PendingReverseCandidate(
            source_symbol="NVDA",
            source_side="LONG",
            source_client_id="cid-1",
            reverse_symbol="NVDA",
            reverse_side="SHORT",
            reverse_origin="DIRECT_SHORT_ETB",
            fallback_inverse_symbol="NVDS",
            session="RTH",
            natr_pct=Decimal("0.02"),
            spread_bps=Decimal("5"),
            trigger_px=Decimal("140.00"),
            armed_at_utc=now.isoformat(),
            enqueued_at_utc=now.isoformat(),
            preferred_account="ALPACA_PA1",
        )
    }
    paper_rev_guards: dict[str, execution.Guard] = {}
    ok_rev_paper, r_rev_paper = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="NVDA", price=140.00, timestamp=now),
        feed=DataFeed.SIP,
        session="RTH",
        guards=paper_rev_guards,
        pending_reverses=dict(pending),
        reentry_cooldowns={},
        now_utc=now,
    )
    assert (ok_rev_paper, r_rev_paper) == (True, "AUTO_REVERSE_DISPATCHED")
    with open_bounded_duckdb(farm.lanes["ALPACA_PA1"].duckdb_path, read_only=True) as conn:
        ovr_rows = conn.execute(
            "SELECT taken_under_paper_breaker_override FROM paper_entry_decisions "
            "WHERE symbol = 'NVDA'"
        ).fetchall()
    assert ovr_rows and all(row[0] is True for row in ovr_rows)

    live_brk_dir = tmp_path / "live_breaker_hard_block"
    live_brk_dir.mkdir(parents=True, exist_ok=True)
    _write_clean_tca_manifest(live_brk_dir, allow=True)
    (live_brk_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({"generated_at_utc": now.isoformat()})
    )
    live_sim = FaultInjectingAlpacaSim(paper=False, start=now, equity="250000")
    live_sim._cash = Decimal("246000")
    live_sim._last_equity = Decimal("250000")
    live_sim.set_asset("NVDA", shortable=True, marginable=True)
    live_sim.set_price("NVDA", "140.00")
    live_farm = AlpacaLiveVenueCoordinator(live_brk_dir, trading_client=live_sim)
    live_lane = live_farm.lanes["ALPACA_LIVE1"]
    live_lane.breaker.update(realized_pnl=Decimal("-4000"))
    assert live_lane.paper_breaker_record_only is False
    assert live_lane.breaker.allow_entry() is False

    ok_brk, r_brk = execution.is_rapid_reentry_ready_for_lane(
        live_lane, cooldown, side="LONG", now_utc=now + timedelta(seconds=65)
    )
    assert (ok_brk, r_brk) == (False, "BREAKER_TRIPPED")

    live_pending = {
        "NVDA": execution.PendingReverseCandidate(
            source_symbol="NVDA",
            source_side="LONG",
            source_client_id="cid-live-1",
            reverse_symbol="NVDA",
            reverse_side="SHORT",
            reverse_origin="DIRECT_SHORT_ETB",
            fallback_inverse_symbol="NVDS",
            session="RTH",
            natr_pct=Decimal("0.02"),
            spread_bps=Decimal("5"),
            trigger_px=Decimal("140.00"),
            armed_at_utc=now.isoformat(),
            enqueued_at_utc=now.isoformat(),
            preferred_account="ALPACA_LIVE1",
            paper_only=False,
            entry_authority="OWNER_LINEAGE",
        )
    }
    ok_rev_brk, r_rev_brk = execution.admit_pending_reverse_on_tick(
        farm=live_farm,
        manifest_dir=live_brk_dir,
        data=data,
        trade=SimpleNamespace(symbol="NVDA", price=140.00, timestamp=now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=dict(live_pending),
        reentry_cooldowns={},
        now_utc=now,
    )
    assert (ok_rev_brk, r_rev_brk) == (False, "BREAKER_TRIPPED")

    # 3. Exhausting entry RPM (leaving >= 10% exit reserve) blocks BOTH reverse & re-entry.
    farm2, _ = _make_farm(tmp_path / "rpm_exhaust", pa1=_FakePaperBroker(etb_symbols={"NVDA"}))
    t_after_cd = now + timedelta(seconds=65)
    ts_now = t_after_cd.timestamp()
    for lane in farm2.lanes.values():
        entry_cap = lane.rate_budget.max_rpm - lane.rate_budget.exit_reserve_rpm
        for _ in range(entry_cap):
            assert lane.rate_budget.try_consume(ts_now, is_exit=False) is True
        # Confirm entry slot refused while protective exit slot still permitted!
        assert lane.rate_budget.try_consume(ts_now, is_exit=False) is False

    ok_rpm, r_rpm = execution.is_rapid_reentry_ready_for_lane(
        farm2.lanes["ALPACA_PA1"], cooldown, side="LONG", now_utc=t_after_cd
    )
    assert (ok_rpm, r_rpm) == (False, "EXIT_RESERVE_EXHAUSTED")

    data2 = _FakeDataClient({"NVDA": (140.00, 140.02)})
    data2.now_override = t_after_cd
    ok_rev_rpm, r_rev_rpm = execution.admit_pending_reverse_on_tick(
        farm=farm2,
        manifest_dir=tmp_path / "rpm_exhaust",
        data=data2,
        trade=SimpleNamespace(symbol="NVDA", price=140.00, timestamp=t_after_cd),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=dict(pending),
        reentry_cooldowns={},
        now_utc=t_after_cd,
    )
    assert (ok_rev_rpm, r_rev_rpm) == (False, "EXIT_RESERVE_EXHAUSTED")
    # Exit reserve slots remain usable for protective exits!
    assert farm2.lanes["ALPACA_PA1"].rate_budget.try_consume(ts_now, is_exit=True) is True

    # 4. Adverse TCA manifest is observational-only in PAPER, fail-closed in LIVE; wide spread
    # fails closed.
    farm3, _ = _make_farm(tmp_path / "tca_quote", pa1=_FakePaperBroker(etb_symbols={"NVDA"}))
    _write_clean_tca_manifest(tmp_path / "tca_quote", allow=False)
    paper_cal = execution.evaluate_cost_calibration_gate(
        tmp_path / "tca_quote", environment="PAPER"
    )
    assert paper_cal["allowed"] is True
    assert paper_cal["observational_only"] is True
    assert paper_cal["would_block"] is True
    live_cal = execution.evaluate_cost_calibration_gate(tmp_path / "tca_quote", environment="LIVE")
    assert live_cal["allowed"] is False
    assert live_cal["reason"] == "TCA_RECALIBRATION_REQUIRED"
    assert (
        execution._cost_calibration_allows_runtime_entry(tmp_path / "tca_quote", environment="LIVE")
        is False
    )

    _write_clean_tca_manifest(tmp_path / "tca_quote", allow=True)
    wide_data = _FakeDataClient({"NVDA": (139.00, 141.00)})  # ~143 bps > 12 bps RTH limit
    wide_data.now_override = now
    ok_q, r_q = execution.admit_pending_reverse_on_tick(
        farm=farm3,
        manifest_dir=tmp_path / "tca_quote",
        data=wide_data,
        trade=SimpleNamespace(symbol="NVDA", price=140.00, timestamp=now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=dict(pending),
        reentry_cooldowns={},
        now_utc=now,
    )
    assert (ok_q, r_q) == (False, "QUOTE_MICROSTRUCTURE_REJECTED")

    # A tight book alone cannot grant the early PAPER cut to a scarce symbol.
    with pytest.MonkeyPatch.context() as env:
        env.setenv(execution.PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENV, "true")
        guard = _make_closed_or_open_guard(
            farm3, child_status="new", reverse_flatten=False, now_utc=now
        )
        guard.triggered = False
        guard.last_trade_ts = now
        guard.non_noise_min_trail_pct = Decimal("0.003")

        def cut(price: str) -> bool:
            return guard._evaluate_adverse_below_entry_cut(
                Decimal(price), Decimal("140"), eff_lock_tier=0, filled=Decimal("10")
            )

        for tier in ("TIER_3", "TIER_3_SMALL_CAP_OR_WIDE_SPREAD", "TIER_10", ""):
            guard.symbol_quality_tier = tier
            assert guard.note_nbbo_quote("139.91", "139.93")
            assert not cut("139.92") and not cut("139.92")
            assert guard.adverse_below_entry_ticks == 0
            assert guard.to_position_snapshot("RTH")["early_below_entry_reason"] == (
                "SCARCE_TIER_3" if tier.startswith("TIER_3") else "UNKNOWN_QUALITY_TIER"
            )
            # The wider, three-print protective cut is still available.
            assert not cut("139.50") and not cut("139.50") and cut("139.50")
            assert guard._adverse_cut_candidate is not None
            assert guard._adverse_cut_candidate["mode"] == execution.ADVERSE_CUT_MODE_LEGACY

        for tier, reason in (
            ("TIER_1", "HIGH_LIQUIDITY_TIER_1"),
            ("TIER_1_MEGA_FLAGSHIP_LIQUID", "HIGH_LIQUIDITY_TIER_1"),
            ("TIER_2", "HIGH_LIQUIDITY_TIER_2"),
            ("TIER_2_MID_INSTITUTIONAL_LIQUID", "HIGH_LIQUIDITY_TIER_2"),
        ):
            guard.symbol_quality_tier = tier
            assert guard.note_nbbo_quote("140.01", "140.03")
            assert not cut("139.50")  # A contradictory fresh bid vetoes even a sharp print.
            assert guard.note_nbbo_quote("139.91", "139.93")
            assert not cut("139.92") and cut("139.92")
            assert guard._adverse_cut_candidate is not None
            assert guard._adverse_cut_candidate["mode"] == execution.ADVERSE_CUT_MODE_EARLY_V1
            assert guard.to_position_snapshot("RTH")["early_below_entry_reason"] == reason

        # A restrictive entry plan wins over the scan. Never pool ticks across modes.
        plan = execution.resolve_lane_entry_plan(
            farm3.lanes,
            symbol="NVDA",
            side="LONG",
            session="RTH",
            market_rows={"NVDA": {"last_price": 140, "natr_pct": "0.02"}},
        )
        assert plan is not None
        guard.strategy_assignment = plan.model_copy(update={"symbol_quality_tier": "TIER_3"})
        assert not cut("139.50") and guard.adverse_below_entry_ticks == 1
        assert guard.early_below_entry_reason == "SCARCE_TIER_3"
        guard.strategy_assignment = plan.model_copy(update={"symbol_quality_tier": "TIER_2"})
        guard.symbol_quality_tier = None
        assert not cut("139.92") and guard.adverse_below_entry_ticks == 1
        assert guard.early_below_entry_reason == "HIGH_LIQUIDITY_TIER_2"
        assert guard.stop == Decimal("137.20")

    # 5. Non-paper / live_execution_enabled=True raises PermissionError fail-closed.
    bad_pending = execution.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="LONG",
        source_client_id="cid-1",
        reverse_symbol="NVDA",
        reverse_side="SHORT",
        reverse_origin="DIRECT_SHORT_ETB",
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.02"),
        spread_bps=Decimal("5"),
        trigger_px=Decimal("140.00"),
        armed_at_utc=now.isoformat(),
        enqueued_at_utc=now.isoformat(),
        preferred_account="ALPACA_PA1",
        paper_only=False,
        live_execution_enabled=False,
    )
    with pytest.raises(PermissionError, match="paper_only=True"):
        execution.admit_pending_reverse_on_tick(
            farm=farm3,
            manifest_dir=tmp_path / "tca_quote",
            data=data,
            trade=SimpleNamespace(symbol="NVDA", price=140.00, timestamp=now),
            feed=DataFeed.SIP,
            session="RTH",
            guards={},
            pending_reverses={"NVDA": bad_pending},
            reentry_cooldowns={},
            now_utc=now,
        )


def test_run_execution_e2e_a_position_gone_before_the_flatten_order_queues_no_reverse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regime flip arms AMD to flatten and the position is gone before any order went out.

    Item 835, a difference from main. This is the sequence the end-to-end reverse test below
    used to stage: the broker's position disappears as soon as the guard is armed, before the
    supervisor has sent its flatten order. On main that closed the guard and queued the
    reverse. On this build a reverse is queued only where the regime flip's own flatten
    order was sent: here the guard is dropped, the cooldown of AMD is recorded as for any
    close, and nothing is queued or dispatched (counted,
    ``reverse_not_queued_no_flatten_order_total``).
    """
    rev_dir = tmp_path / "e2e_no_reverse"
    amd_pos = SimpleNamespace(
        symbol="AMD",
        qty="10",
        qty_available="10",
        side="long",
        avg_entry_price="150.00",
        current_price="150.00",
    )
    pa1 = _FakePaperBroker(positions=[amd_pos], overnight_symbols={"AMD", "SOXS"})
    pa2 = _FakePaperBroker(overnight_symbols={"AMD", "SOXS"})
    pa3 = _FakePaperBroker(overnight_symbols={"AMD", "SOXS"})
    farm, _ = _make_farm(rev_dir, pa1=pa1, pa2=pa2, pa3=pa3)
    stop_evt = threading.Event()
    amd_subscribed = threading.Event()
    subscribed: set[str] = set()
    armed_seen: list[bool] = []

    def settle_armed_reverse(snapshot: dict[str, Any]) -> None:
        if any(p["symbol"] == "AMD" and p["reverse_flatten"] for p in snapshot["active_positions"]):
            armed_seen.append(True)
            pa1.positions.clear()  # gone as soon as the guard is armed, before any order

    publisher = Mock(spec_set=execution.ValkeyExecutionPublisher)
    publisher.publish.side_effect = settle_armed_reverse

    fixed_now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    (rev_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": fixed_now.isoformat(),
                "macro_regime": {"regime": -1},
                "entries": [
                    {
                        "symbol": "AMD",
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        "last_price": 150.00,
                        "prior_close": 150.00,
                        "natr_pct": 0.02,
                        "extreme_mover_eligible": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    data_client = _FakeDataClient({"AMD": (149.98, 150.02), "SOXS": (24.99, 25.01)})
    data_client.now_override = fixed_now

    class _Stream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed

        def subscribe_trades(self, _callback: Any, *symbols: str) -> None:
            subscribed.update(symbols)
            if "AMD" in symbols:
                amd_subscribed.set()

        def unsubscribe_trades(self, *_symbols: str) -> None:
            return None

        def run(self) -> None:
            assert stop_evt.wait(15)

        def stop(self) -> None:
            stop_evt.set()

    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _d: farm)
    monkeypatch.setattr(execution, "StockDataStream", _Stream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=data_client),
    )
    # Bounded by reconciliations, as below: the flat position is found and its close handed
    # off within the first passes; the run ends some passes after that.
    wait_for_stream = execution.wait
    polls = 0

    def poll_streams(futures: Any, *, timeout: float, return_when: str) -> Any:
        nonlocal polls
        polls += 1
        if polls > 6:
            stop_evt.set()
        return wait_for_stream(
            futures, timeout=0 if polls <= 6 else timeout, return_when=return_when
        )

    with monkeypatch.context() as reverse:
        _anchor_execution_clock(reverse, fixed_now)
        reverse.setattr(execution, "wait", poll_streams)
        reverse.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0.0)
        execution.run_execution(rev_dir, stop=stop_evt, valkey_publisher=publisher)

    status_doc = json.loads(
        (rev_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    assert armed_seen and amd_subscribed.is_set()
    # The guard is dropped and the cooldown recorded, as for any close.
    assert not any(p["symbol"] == "AMD" for p in status_doc["active_positions"])
    assert status_doc["reentry_cooldowns"]["AMD"]["closed_side"] == "LONG"
    # No flatten order of the supervisor went out, so no reverse: none queued, none sent.
    assert not any(
        str(getattr(r, "client_order_id", "") or "").startswith(execution._HARNESS_EXIT_PREFIX)
        for r in pa1.submitted_requests
    )
    counters = farm.lanes["ALPACA_PA1"].counters
    assert counters["reverse_not_queued_no_flatten_order_total"] == 1
    assert status_doc["pending_reverse_count"] == 0 and not status_doc["pending_reverse_queue"]
    assert status_doc["auto_reverses_dispatched_total"] == 0
    assert counters.get("auto_reverses_dispatched", 0) == 0
    assert "SOXS" not in subscribed
    assert not any(str(getattr(r, "symbol", "")) == "SOXS" for r in pa1.submitted_requests)


def test_run_execution_e2e_on_close_auto_reverse_and_60s_reentry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E run_execution(): on-close flatten-first SOXS reverse & <60s block -> >=60s re-entry."""
    # --- Subtest 1: Flatten-first OVERNIGHT auto-reverse AMD LONG -> SOXS LONG ---
    rev_dir = tmp_path / "e2e_reverse"
    amd_pos = SimpleNamespace(
        symbol="AMD",
        qty="10",
        qty_available="10",
        side="long",
        avg_entry_price="150.00",
        current_price="150.00",
    )
    pa1 = _FakePaperBroker(positions=[amd_pos], overnight_symbols={"AMD", "SOXS"})
    pa2 = _FakePaperBroker(overnight_symbols={"AMD", "SOXS"})
    pa3 = _FakePaperBroker(overnight_symbols={"AMD", "SOXS"})
    farm, _ = _make_farm(rev_dir, pa1=pa1, pa2=pa2, pa3=pa3)
    stop_evt = threading.Event()
    soxs_subscribed = threading.Event()
    amd_subscribed = threading.Event()

    # Item 835: a reverse is queued only where the regime flip's own flatten order was sent
    # (a position that closes before that order goes out queues none). The broker therefore
    # settles AMD when the supervisor's flatten order arrives, not when the guard is armed:
    # this fake fills every order at once and sets the position to the order's own quantity,
    # so the flatten's fill is made to leave the lane flat.
    submit_to_broker = pa1.submit_order

    def submit_and_settle_the_flatten(req: Any) -> SimpleNamespace:
        order = submit_to_broker(req)
        if str(getattr(req, "client_order_id", "") or "").startswith(
            execution._HARNESS_EXIT_PREFIX
        ):
            pa1.positions.clear()
        return order

    pa1.submit_order = submit_and_settle_the_flatten  # type: ignore[method-assign]

    publisher = Mock(spec_set=execution.ValkeyExecutionPublisher)

    # Bearish macro regime (-1) flips AMD LONG guard into reverse_flatten=True on first refresh.
    fixed_now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    now_iso = fixed_now.isoformat()
    (rev_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "scan_code_digest": "broken",
                "ssr_active_symbols": {"AMD": fixed_now.date().isoformat()},
                "macro_regime": {"regime": -1},
                "entries": [
                    {
                        "symbol": "AMD",
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        "last_price": 150.00,
                        "prior_close": 150.00,
                        "natr_pct": 0.02,
                        "extreme_mover_eligible": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    data_client = _FakeDataClient({"AMD": (149.98, 150.02), "SOXS": (24.99, 25.01)})
    data_client.now_override = fixed_now

    class _ReverseStream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed
            self.callback: Any = None

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            self.callback = callback
            if "AMD" in symbols:
                amd_subscribed.set()
            if "SOXS" in symbols and self.feed == DataFeed.BOATS:
                soxs_subscribed.set()

        def unsubscribe_trades(self, *_symbols: str) -> None:
            return None

        def run(self) -> None:
            if self.feed == DataFeed.BOATS:
                assert amd_subscribed.is_set()  # Initial subscription precedes stream startup.
                soxs_subscribed.wait()  # Subscription or supervisor teardown, not a CPU deadline.
                if stop_evt.is_set():
                    return
                for price in (24.99, 25.00):
                    asyncio.run(
                        self.callback(
                            SimpleNamespace(symbol="SOXS", price=price, timestamp=fixed_now)
                        )
                    )
                stop_evt.set()
            assert stop_evt.wait(15)

        def stop(self) -> None:
            stop_evt.set()
            soxs_subscribed.set()  # Wake the stream on failed supervisor assertions, too.

    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _d: farm)
    monkeypatch.setattr(execution, "StockDataStream", _ReverseStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=data_client),
    )

    # Bound progress by reconciliations rather than seconds: the first arms/settles AMD,
    # the second must discover the flat position and subscribe its replacement.
    wait_for_stream = execution.wait
    polls = 0

    def poll_streams(futures: Any, *, timeout: float, return_when: str) -> Any:
        nonlocal polls
        polls += 1
        if polls > 2:
            assert soxs_subscribed.is_set(), "no SOXS subscription after flat reconciliation"
        return wait_for_stream(
            futures, timeout=0 if polls <= 2 else timeout, return_when=return_when
        )

    with monkeypatch.context() as reverse:
        _anchor_execution_clock(reverse, fixed_now)
        reverse.setattr(execution, "wait", poll_streams)
        # Inject a Rule 201 hold at the dispatch boundary, then run real dispatch on retry.
        admit = execution.admit_pending_reverse_on_tick
        attempts = Mock(
            side_effect=[(False, "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"), DEFAULT], wraps=admit
        )
        reverse.setattr(execution, "admit_pending_reverse_on_tick", attempts)
        # Item 835: a flat close is seen by the coverage pass, not by a rebuild on every tick.
        # A pass on every tick keeps this test bounded by reconciliations rather than seconds.
        reverse.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0.0)
        execution.run_execution(rev_dir, stop=stop_evt, valkey_publisher=publisher)

    status_doc = json.loads(
        (rev_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    assert status_doc["auto_reverses_dispatched_total"] == 1
    assert status_doc["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"
    assert status_doc["entry_hold_changes_total"]["REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"] == 1
    assert "SOXS" not in status_doc["entry_holds"]
    # Rule 201 can restrict a short after flattening, never the sell that closes the long.
    assert any(
        r.symbol == "AMD"
        and r.side.value == "sell"
        and str(r.client_order_id).startswith(execution._HARNESS_EXIT_PREFIX)
        for r in pa1.submitted_requests
    )
    assert farm.lanes["ALPACA_PA1"].counters["auto_reverses_dispatched"] == 1
    assert any(r.symbol == "SOXS" and r.side.value == "buy" for r in pa1.submitted_requests)
    assert "AMD" in status_doc["reentry_cooldowns"]
    assert status_doc["reentry_cooldowns"]["AMD"]["closed_side"] == "LONG"

    # --- Subtest 2: Strict 60s Rapid Re-Entry (<60s blocked, >=60s admitted) in run_execution() ---
    re_dir = tmp_path / "e2e_reentry"
    pa1_r = _FakePaperBroker(etb_symbols={"NVDA"})
    farm_r, _ = _make_farm(re_dir, pa1=pa1_r)
    lane_r = farm_r.lanes["ALPACA_PA1"]

    # Seed a recently closed NVDA LONG decision in DuckDB (closed 5s ago -> inside 60s window).
    lane_r.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with open_bounded_duckdb(lane_r.duckdb_path) as db:
        _ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id,symbol,side,decision_price,arrival_price,session,origin,"
            "annual_rate,prior_close,initial_stop,natr_pct,closed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, current_timestamp)",
            (
                "cid-prior-nvda",
                "NVDA",
                "LONG",
                Decimal("140.00"),
                Decimal("140.00"),
                "RTH",
                "AUTO_ENTRY",
                Decimal("0"),
                Decimal("139.00"),
                Decimal("137.20"),
                Decimal("0.025"),
            ),
        )

    now_r = datetime.now(UTC)
    (re_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_r.isoformat(),
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "NVDA",
                        "side": "BUY",
                        "session": "RTH",
                        "bar_close_utc": now_r.isoformat(),
                        "last_price": 141.00,
                        "prior_close": 139.00,
                        "natr_pct": 0.035,
                        "rvol_normalized": 4.0,
                        "extreme_mover_eligible": True,
                        "shortable": True,
                        "easy_to_borrow": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    data_r = _FakeDataClient({"NVDA": (140.98, 141.02)})
    stop_r = threading.Event()
    nvda_sub_r = threading.Event()

    class _ReentryStream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed
            self.callback: Any = None

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            self.callback = callback
            if "NVDA" in symbols and self.feed == DataFeed.SIP:
                nvda_sub_r.set()

        def unsubscribe_trades(self, *_symbols: str) -> None:
            return None

        def run(self) -> None:
            if self.feed == DataFeed.SIP:
                assert nvda_sub_r.wait(10)
                # Tick 1 (< 60s since closed_at): blocked as premature churn!
                asyncio.run(
                    self.callback(
                        SimpleNamespace(symbol="NVDA", price=141.00, timestamp=datetime.now(UTC))
                    )
                )
                assert pa1_r.submitted_requests == []
                assert lane_r.counters.get("reentry_cooldown_blocks", 0) == 1

                # Advance closed_at > 60s into past (>= 60s elapsed) -> Tick 2 admits!
                with open_bounded_duckdb(lane_r.duckdb_path) as db_u:
                    db_u.execute(
                        "UPDATE paper_entry_decisions "
                        "SET closed_at = current_timestamp - INTERVAL '65 seconds' "
                        "WHERE client_order_id = 'cid-prior-nvda'"
                    )
                asyncio.run(
                    self.callback(
                        SimpleNamespace(symbol="NVDA", price=141.00, timestamp=datetime.now(UTC))
                    )
                )
                stop_r.set()
            assert stop_r.wait(15)

        def stop(self) -> None:
            stop_r.set()

    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _d: farm_r)
    monkeypatch.setattr(execution, "StockDataStream", _ReentryStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=data_r),
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "RTH")

    execution.run_execution(re_dir, stop=stop_r)

    status_r = json.loads((re_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8"))
    assert lane_r.counters["reentry_cooldown_blocks"] == 1
    assert lane_r.counters["rapid_reentries_admitted"] == 1
    assert status_r["reentry_cooldown_blocks_total"] == 1
    assert status_r["rapid_reentries_admitted_total"] == 1
    entry_reqs = [
        r
        for r in pa1_r.submitted_requests
        if not str(getattr(r, "client_order_id", "")).startswith("stop-")
    ]
    assert len(entry_reqs) == 1
    assert entry_reqs[0].symbol == "NVDA"
    assert entry_reqs[0].side.value == "buy"


def test_pending_reverse_preserves_calibrated_min_trailing_pct_on_reversed_guard(
    tmp_path: Path,
) -> None:
    """Flatten-first reverse preserves calibrated per-symbol min_trailing_pct on new Guard."""
    now = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)
    pa1 = _FakePaperBroker(etb_symbols={"NVDA"}, overnight_symbols={"NVDA"}, clock_open=True)
    farm_dir = tmp_path / "rev_cal_farm"
    farm, _ = _make_farm(farm_dir, pa1=pa1)
    lane = farm.lanes["ALPACA_PA1"]
    prev_guard = execution.Guard(
        lane=lane,
        client_id="cid-nvda-cal",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("138.00"),
        stop=Decimal("141.00"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=True,
        parent=SimpleNamespace(
            id="p-nvda-1",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="140.00",
        ),
        child=SimpleNamespace(id="c-nvda-1", status=SimpleNamespace(value="filled")),
        reverse_flatten=True,
        calibrated_min_trailing_pct=Decimal("0.0055"),
        spread_bps=Decimal("4"),
    )
    pending_reverses: dict[str, execution.PendingReverseCandidate] = {}
    reentry_cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": prev_guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending_reverses,
        reentry_cooldowns=reentry_cooldowns,
        session="RTH",
        now_utc=now,
    )
    assert rec["enqueued_reverses"] == ["NVDA"]
    assert pending_reverses["NVDA"].calibrated_min_trailing_pct == Decimal("0.0055")

    guards: dict[str, execution.Guard] = {}
    now_rev = now + timedelta(seconds=61)
    data = _FakeDataClient({"NVDA": (140.95, 141.00)})
    data.now_override = now_rev
    ok, reason = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=farm_dir,
        data=data,
        trade=SimpleNamespace(symbol="NVDA", price=140.98, timestamp=now_rev),
        feed=DataFeed.SIP,
        session="RTH",
        guards=guards,
        pending_reverses=pending_reverses,
        reentry_cooldowns=reentry_cooldowns,
        now_utc=now_rev,
    )
    assert ok is True and reason == "AUTO_REVERSE_DISPATCHED"
    assert guards["NVDA"].side == "SHORT"
    assert guards["NVDA"].calibrated_min_trailing_pct == Decimal("0.0055")
    assert guards["NVDA"].non_noise_min_trail_pct == Decimal("0.005500")


@pytest.mark.parametrize(
    ("label", "fixed_now", "expected_dark", "expected_feed", "wrong_feed"),
    [
        (
            "pre_cutover_2026_12_03_2200_et",
            datetime(2026, 12, 4, 3, 0, 0, tzinfo=UTC),
            False,
            DataFeed.BOATS,
            DataFeed.SIP,
        ),
        (
            "dark_window_2026_12_06_2000_et",
            datetime(2026, 12, 7, 1, 0, 0, tzinfo=UTC),
            True,
            DataFeed.BOATS,
            DataFeed.SIP,
        ),
        (
            "dark_window_2026_12_06_2030_et",
            datetime(2026, 12, 7, 1, 30, 0, tzinfo=UTC),
            True,
            DataFeed.BOATS,
            DataFeed.SIP,
        ),
        (
            "dark_window_2026_12_06_2059_et",
            datetime(2026, 12, 7, 1, 59, 0, tzinfo=UTC),
            True,
            DataFeed.BOATS,
            DataFeed.SIP,
        ),
        (
            "post_cutover_sip_2026_12_06_2100_et",
            datetime(2026, 12, 7, 2, 0, 0, tzinfo=UTC),
            False,
            DataFeed.SIP,
            DataFeed.BOATS,
        ),
        (
            "post_cutover_sip_2026_12_07_0100_et",
            datetime(2026, 12, 7, 6, 0, 0, tzinfo=UTC),
            False,
            DataFeed.SIP,
            DataFeed.BOATS,
        ),
    ],
    ids=lambda val: val if isinstance(val, str) else None,
)
def test_sip_23x5_cutover_feed_regimes_admit_pending_reverse_on_tick(
    tmp_path: Path,
    label: str,
    fixed_now: datetime,
    expected_dark: bool,
    expected_feed: DataFeed,
    wrong_feed: DataFeed,
) -> None:
    """Real feed selection governs OVERNIGHT reverse admission across pre/dark/SIP-23x5 regimes."""
    del label
    ts_ns = _utc_ns(fixed_now)
    assert engine.classify_us_equity_session_et(ts_ns) == "OVERNIGHT"
    assert engine.is_sip_dark_boats_overnight_window_et(ts_ns) is expected_dark
    assert execution.resolve_session_market_feed("OVERNIGHT", ts_ns) == expected_feed

    pa1 = _FakePaperBroker(overnight_symbols={"SOXS", "AMD"})
    farm, _ = _make_farm(tmp_path, pa1=pa1)
    amd_guard = _make_closed_or_open_guard(
        farm,
        account="ALPACA_PA1",
        symbol="AMD",
        side="LONG",
        entry_px="150.00",
        stop_px="148.50",
        session="OVERNIGHT",
        reverse_flatten=True,
        now_utc=fixed_now,
    )
    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"AMD": amd_guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        now_utc=fixed_now,
    )
    assert rec["enqueued_reverses"] == ["SOXS"]

    data = _FakeDataClient({"SOXS": (24.99, 25.01)})
    data.now_override = fixed_now
    active_guards: dict[str, execution.Guard] = {}

    # Negative control: wrong feed is rejected fail-closed with zero orders and preserved queue.
    ok_wrong, reason_wrong = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="SOXS", price=25.00, timestamp=fixed_now),
        feed=wrong_feed,
        session="OVERNIGHT",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=fixed_now,
    )
    assert (ok_wrong, reason_wrong) == (False, "SESSION_OR_FEED_MISMATCH")
    assert pa1.submitted_requests == []
    assert data.requested_feeds == []
    assert "SOXS" in pending

    # Positive control: expected production feed admits and fetches its NBBO on expected_feed.
    ok_right, reason_right = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="SOXS", price=25.00, timestamp=fixed_now),
        feed=expected_feed,
        session="OVERNIGHT",
        guards=active_guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=fixed_now,
    )
    assert (ok_right, reason_right) == (True, "AUTO_REVERSE_DISPATCHED")
    assert len(pa1.submitted_requests) == 1
    assert data.requested_feeds == [expected_feed]
    assert "SOXS" in active_guards


@pytest.mark.parametrize(
    ("label", "fixed_now"),
    [
        ("sunday_2026_12_06_0015_et", datetime(2026, 12, 6, 5, 15, 0, tzinfo=UTC)),
        ("sunday_2026_12_06_1959_et", datetime(2026, 12, 7, 0, 59, 0, tzinfo=UTC)),
    ],
    ids=lambda val: val if isinstance(val, str) else None,
)
def test_sip_23x5_sunday_closed_windows_reject_reverse_admission(
    tmp_path: Path, label: str, fixed_now: datetime
) -> None:
    """Actual Sunday CLOSED windows on 2026-12-06 reject both BOATS and SIP reverse ticks."""
    del label
    ts_ns = _utc_ns(fixed_now)
    session = engine.classify_us_equity_session_et(ts_ns)
    assert session == "CLOSED"
    assert engine.is_sip_dark_boats_overnight_window_et(ts_ns) is False

    pa1 = _FakePaperBroker(overnight_symbols={"SOXS", "AMD"})
    farm, _ = _make_farm(tmp_path, pa1=pa1)
    amd_guard = _make_closed_or_open_guard(
        farm,
        account="ALPACA_PA1",
        symbol="AMD",
        side="LONG",
        entry_px="150.00",
        stop_px="148.50",
        session="OVERNIGHT",
        reverse_flatten=True,
        now_utc=fixed_now,
    )
    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"AMD": amd_guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        now_utc=fixed_now,
    )
    assert "SOXS" in pending

    data = _FakeDataClient({"SOXS": (24.99, 25.01)})
    data.now_override = fixed_now
    for feed in (DataFeed.BOATS, DataFeed.SIP):
        ok, reason = execution.admit_pending_reverse_on_tick(
            farm=farm,
            manifest_dir=tmp_path,
            data=data,
            trade=SimpleNamespace(symbol="SOXS", price=25.00, timestamp=fixed_now),
            feed=feed,
            session=session,
            guards={},
            pending_reverses=pending,
            reentry_cooldowns=cooldowns,
            now_utc=fixed_now,
        )
        assert (ok, reason) == (False, "SESSION_OR_FEED_MISMATCH")
    assert pa1.submitted_requests == []
    assert data.requested_feeds == []
