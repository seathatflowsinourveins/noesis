"""Phase A order-lifecycle regression tests (R26, R28, R29, R30, R38 seq 1, R39 half 1)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal, NamedTuple
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from nautilus_trader import model as nm
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig, LogLevel
from nautilus_trader.execution import MakerTakerFeeModel, StaticLatencyModel

from tier0_sota.discovery import df_to_equity_and_bars
from tier0_sota.engine import (
    EXIT_TAG,
    VENUE_XNAS,
    SignalExecutionConfig,
    SignalExecutionStrategy,
    build_venue_risk_engine_config,
)

_NY_TZ = ZoneInfo("America/New_York")
MIN_NS = 60_000_000_000
_HOUR_NS = 3_600_000_000_000
_MKT, _ST = nm.OrderType.MARKET, nm.OrderStatus
_REFUSED = (nm.OrderStatus.REJECTED, nm.OrderStatus.DENIED)


def _et_ns(y: int, m: int, d: int, hh: int, mm: int) -> int:
    return int(datetime(y, m, d, hh, mm, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * 1e9)


T0_RTH = _et_ns(2026, 9, 16, 10, 0)
T0_RTH_TO_AH = _et_ns(2026, 9, 16, 15, 56)  # bars 0-2 RTH (15:57..15:59), bar 3+ AH (16:00+)
T0_AH = _et_ns(2026, 9, 16, 17, 0)


class _Recorder(SignalExecutionStrategy):
    """Records closes, cancels, opened sides and any exception a handler raises."""

    def __init__(self, cfg: SignalExecutionConfig) -> None:
        super().__init__(cfg)
        self.closes: list[tuple[int, int, Any]] = []
        self.opened: list[str] = []
        self.errors: list[str] = []
        self.cancels_of_working_close = 0

    def _call(self, name: str, *a: Any) -> Any:
        try:
            return getattr(SignalExecutionStrategy, name)(self, *a)
        except Exception as exc:
            self.errors.append(f"{name}: {type(exc).__name__}: {exc}")
            raise

    def on_bar(self, bar: nm.Bar) -> None:
        self._call("on_bar", bar)

    def on_order_rejected(self, event: Any) -> None:
        self._call("on_order_rejected", event)

    def on_order_denied(self, event: Any) -> None:
        self._call("on_order_denied", event)

    def on_order_accepted(self, event: Any) -> None:
        self._call("on_order_accepted", event)

    def on_order_updated(self, event: Any) -> None:
        self._call("on_order_updated", event)

    def on_position_closed(self, event: nm.PositionClosed) -> None:
        self._call("on_position_closed", event)

    def on_position_opened(self, event: nm.PositionOpened) -> None:
        self.opened.append("LONG" if event.entry == nm.OrderSide.BUY else "SHORT")
        self._call("on_position_opened", event)

    def on_order_canceled(self, event: nm.OrderCanceled) -> None:
        self._call("on_order_canceled", event)

    def cancel_all_orders(self, instrument_id: nm.InstrumentId, *a: Any, **k: Any) -> Any:
        working = [o for o in self._active_stops(instrument_id) if o.order_type == _MKT]
        self.cancels_of_working_close += bool(working)
        return super().cancel_all_orders(instrument_id, *a, **k)

    def close_all_positions(self, instrument_id: nm.InstrumentId, *a: Any, **k: Any) -> Any:
        q = (None, instrument_id, self.strategy_id)
        mine = [o for o in self.cache.orders(*q) if not o.is_closed]
        self.closes.append(
            (self._last_ts_ns, len({o.client_order_id for o in mine}), k.get("reduce_only"))
        )
        return super().close_all_positions(instrument_id, *a, **k)


def _exit_stops(s: Any, iid: nm.InstrumentId) -> list[Any]:
    mine = s.cache.orders(None, iid, s.strategy_id)
    return [o for o in mine if EXIT_TAG in (o.tags or ()) and o.order_type != _MKT]


def _history(o: Any) -> list[str]:
    return [type(e).__name__ for e in o.events()]


def _run(
    cls: type[_Recorder],
    signals: dict[int, int],
    *,
    n_bars: int = 6,
    px: list[float] | None = None,
    t0: int = T0_RTH,
    vol: float = 1e4,
    lat_ns: int = 0,
    cancel_lat_ns: int = 0,
    half_range: float = 0.1,
    rth_entry_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"] = "MARKET",
    enable_adaptive_lossless_be: bool = False,
) -> tuple[Any, list[dict[str, Any]], bool, list[int]]:
    px = px or [100.0] * n_bars
    n_bars = len(px)
    d: dict[str, Any] = {
        "symbol": ["AAPL"] * n_bars,
        "t_ns": [t0 + i * MIN_NS for i in range(n_bars)],
        "o": px,
        "h": [p + half_range for p in px],
        "l": [p - half_range for p in px],
        "c": px,
        "v": [vol] * n_bars,
    }
    inst, bt, bars, prec = df_to_equity_and_bars(pl.DataFrame(d), "AAPL")
    usd = nm.Currency.from_str("USD")
    lg = LoggerConfig(stdout_level=LogLevel.OFF, bypass_logging=True)
    re_cfg = build_venue_risk_engine_config("IBKR_PAPER_4002")
    eng = BacktestEngine(BacktestEngineConfig(logging=lg, risk_engine=re_cfg, run_analysis=False))
    try:
        fm = MakerTakerFeeModel(Decimal("0.0004"), Decimal("0.0004"))
        lm = (
            StaticLatencyModel(base_latency_nanos=lat_ns, cancel_latency_nanos=cancel_lat_ns)
            if (lat_ns or cancel_lat_ns)
            else None
        )
        eng.add_venue(
            VENUE_XNAS,
            nm.OmsType.NETTING,
            nm.AccountType.MARGIN,
            [nm.Money(100_000.0, usd)],
            usd,
            fee_model=fm,
            latency_model=lm,
            use_reduce_only=False,
        )
        eng.add_instrument(inst)
        eng.add_data(bars, client_id=nm.ClientId("SIM"))
        sig = {int(bars[i].ts_event): v for i, v in signals.items()}
        cfg = SignalExecutionConfig(
            bt,
            sig,
            Decimal("100000"),
            prec,
            venue_profile="IBKR_PAPER_4002",
            rth_entry_mode=rth_entry_mode,
            enable_adaptive_lossless_be=enable_adaptive_lossless_be,
        )
        s = cls(cfg)
        eng.add_strategy(s)
        eng.run()
        assert not s.errors, s.errors
        rows = [
            {
                "type": o.order_type,
                "status": o.status,
                "exit": EXIT_TAG in (o.tags or ()),
                "ts_last": int(o.ts_last),
                "tags": list(o.tags or ()),
            }
            for o in eng.cache.orders()
        ]
        ts = [int(b.ts_event) for b in bars]
        return s, rows, bool(eng.portfolio.is_net_flat(inst.id)), ts
    finally:
        eng.dispose()


class _Exits(_Recorder):
    by_exit = 0
    seen: tuple[Any, ...] = ()

    def on_bar(self, bar: nm.Bar) -> None:
        super().on_bar(bar)
        st = _exit_stops(self, bar.bar_type.instrument_id)
        self.seen = tuple((o.order_type, _history(o), o.trigger_price) for o in st)

    def on_position_opened(self, event: nm.PositionOpened) -> None:
        o = self.cache.order(event.opening_order_id)
        self.by_exit += EXIT_TAG in (getattr(o, "tags", None) or ())
        super().on_position_opened(event)


@pytest.mark.parametrize("cancel_lat_ns", [0, _HOUR_NS], ids=["answered", "never"])
def test_r26_replacement_whose_cancel_is_not_answered_never_lets_both_stops_fill(
    cancel_lat_ns: int,
) -> None:
    """R26: switching RTH STOP_MARKET -> AFTER_HOURS STOP_LIMIT never attaches before cancel ack."""
    # Bar 0 (15:57 RTH): +1, Bar 1 (15:58 RTH): fill, Bar 2 (15:59 RTH): hold,
    # Bar 3 (16:00 AH): cancel RTH STOP_MARKET, Bar 4 (16:01 AH): ack cancel & attach STOP_LIMIT,
    # Bar 5 (16:02 AH): drop through both stops (97.0).
    px = [100.0, 100.0, 100.0, 100.6, 100.6, 97.0, 97.0]
    s, _, flat, _ = _run(
        _Exits,
        {0: 1},
        px=px,
        t0=T0_RTH_TO_AH,
        lat_ns=50_000_000,
        cancel_lat_ns=cancel_lat_ns,
    )
    first, trig = next((x[1:] for x in s.seen if x[0] == nm.OrderType.STOP_MARKET), ([], None))
    assert s.session_transitions >= 1 and "OrderPendingCancel" in first, (
        s.session_transitions,
        s.seen,
    )
    assert ("OrderCanceled" in first) is (cancel_lat_ns == 0), first
    assert s.opened[:1] == ["LONG"] and flat, (s.opened, flat)
    assert trig is not None and float(str(trig)) > px[-1], (trig, px[-1])
    assert s.by_exit == 0, f"exit order opened opposite position: {s.opened}, {s.seen}"


@pytest.mark.parametrize("second_exit", [False, True])
def test_r28_reversal_entry_never_adds_to_a_position_a_leftover_exit_opened(
    second_exit: bool,
) -> None:
    """R28 case 1: reverse only when the cache shows no open orders or position."""

    class _SizeHeld(_Recorder):
        peak, entry_max, by_exit = 0, 0, 0

        def _note(self, iid: nm.InstrumentId) -> None:
            q = (None, iid, self.strategy_id)
            own = [o for o in self.cache.orders(*q) if EXIT_TAG not in (o.tags or ())]
            self.entry_max = max([self.entry_max, *(int(o.quantity.as_double()) for o in own)])
            if pos := self._open_pos(iid):
                self.peak = max(self.peak, abs(int(pos.signed_qty)))

        def on_bar(self, bar: nm.Bar) -> None:
            super().on_bar(bar)
            iid = bar.bar_type.instrument_id
            if second_exit and self.bars_processed == 3 and (pos := self._open_pos(iid)):
                kw: dict[str, Any] = {
                    "instrument_id": iid,
                    "quantity": pos.quantity,
                    "order_side": nm.OrderSide.SELL,
                    "trigger_price": nm.Price.from_str("97.00"),
                    "tags": ["SESSION=RTH", EXIT_TAG],
                }
                self.submit_order(self.order_factory.stop_market(**kw))

        def on_position_opened(self, event: nm.PositionOpened) -> None:
            o = self.cache.order(event.opening_order_id)
            self.by_exit += EXIT_TAG in (getattr(o, "tags", None) or ())
            super().on_position_opened(event)
            self._note(event.instrument_id)

        def on_position_changed(self, event: nm.PositionChanged) -> None:
            super().on_position_changed(event)
            self._note(event.instrument_id)

    px = [100.0] * 5 + [95.0] * 7
    s, rows, flat, _ = _run(_SizeHeld, {0: 1, 4: -1}, px=px, lat_ns=50_000_000)
    stops = [r["status"] for r in rows if r["exit"] and r["type"] != _MKT]
    seen = (stops, s.opened, s.by_exit, s.auto_reverses, s.peak, s.entry_max, flat)
    assert s.opened == ["LONG", "SHORT"] and s.entry_max > 0, seen
    if second_exit:
        assert stops == [_ST.FILLED] * 2 and s.by_exit == 1, seen
        # Without the guard, nautilus-trader 2.0.0rc11 reaches 397 shares against the
        # 200-share cap. Pinned rc10 stays within the cap with or without the guard.
        assert s.auto_reverses == 0 and flat, seen
    else:
        assert stops[:1] == [_ST.FILLED] and s.by_exit == 0 and s.auto_reverses == 1, seen
    assert s.peak <= s.entry_max, seen


@pytest.mark.parametrize("close_working", [False, True])
def test_r28_flatten_cancels_an_order_resting_beside_its_working_close(
    close_working: bool,
) -> None:
    """R28 case 2: _flatten cancels non-keep resting orders even while a MARKET close is active."""

    class _Beside(_Recorder):
        beside: Any = None
        after: Any = None
        close_seen: Any = None

        def _place(self, iid: nm.InstrumentId) -> None:
            q, low = nm.Quantity.from_int(1), nm.Price.from_str("50.00")
            self.beside = self.order_factory.limit(iid, nm.OrderSide.BUY, q, low)
            self.submit_order(self.beside)

        def on_bar(self, bar: nm.Bar) -> None:
            super().on_bar(bar)
            iid = bar.bar_type.instrument_id
            if (
                not close_working
                and self.bars_processed == 3
                and self._open_pos(iid)
                and self.beside is None
            ):
                self._place(iid)

        def close_all_positions(self, instrument_id: nm.InstrumentId, *a: Any, **k: Any) -> Any:
            out = super().close_all_positions(instrument_id, *a, **k)
            if close_working and self.beside is None:
                self._place(instrument_id)
            return out

        def _flatten(self, *a: Any, **k: Any) -> None:
            first = self.beside is not None and self.after is None
            from_bar = (a[2] if len(a) > 2 else k.get("ack")) is None
            mine = [o for o in self._active_orders(a[0]) if EXIT_TAG in (o.tags or ())]
            working = any(o.order_type == _MKT for o in mine)
            super()._flatten(*a, **k)
            closes = [o.status for o in self._active_orders(a[0]) if o.order_type == _MKT]
            self.cancels_of_working_close += closes.count(_ST.PENDING_CANCEL)
            if first and from_bar:
                self.close_seen = working
                self.after = getattr(self.cache.order(self.beside.client_order_id), "status", None)

    s, rows, flat, _ = _run(_Beside, {0: 1, 3: 0}, n_bars=9, lat_ns=50_000_000)
    other = [r["status"] for r in rows if r["type"] == nm.OrderType.LIMIT]
    seen = (other, s.after, s.close_seen, s.closes, s.cancels_of_working_close, flat)
    assert s.after is not None and s.close_seen is close_working, seen
    assert other == [_ST.CANCELED] and len(s.closes) == 1 and flat, seen
    assert s.cancels_of_working_close == 0, seen
    assert s.after in (_ST.PENDING_CANCEL, _ST.CANCELED), seen


@pytest.mark.parametrize("dip", [4, 2], ids=["acknowledged", "in-flight"])
def test_r29_no_update_is_requested_for_a_stop_the_venue_has_not_acknowledged(dip: int) -> None:
    """R29: _replace_stop waits for OrderAccepted before modifying an unacknowledged stop."""

    class _SecondFill(_Recorder):
        at_fill: tuple[Any, ...] = ()
        seen: tuple[Any, ...] = ()

        def on_bar(self, bar: nm.Bar) -> None:
            super().on_bar(bar)
            iid, of = bar.bar_type.instrument_id, self.order_factory
            if self.bars_processed == 1:
                q, tags = nm.Quantity.from_int(5), ["SESSION=RTH"]
                self.submit_order(of.market(iid, nm.OrderSide.BUY, q, tags=tags))
                low = nm.Price.from_str("99.85")
                self.submit_order(of.limit(iid, nm.OrderSide.BUY, q, low, tags=tags))
            if self.bars_processed == 8 and (pos := self._open_pos(iid)):
                st = _exit_stops(self, iid)
                live = [int(o.quantity) for o in st if not o.is_closed]
                self.seen = (int(pos.quantity.as_double()), live, [_history(o) for o in st])

        def on_position_changed(self, event: Any) -> None:
            if not self.at_fill:
                live = [o for o in _exit_stops(self, event.instrument_id) if not o.is_closed]
                self.at_fill = tuple(o.status for o in live)
            self._call("on_position_changed", event)

    px = [100.0] * 12
    px[dip] = 99.9
    s, _, flat, _ = _run(_SecondFill, {9: 0}, px=px, lat_ns=50_000_000)
    assert s.at_fill == ((_ST.SUBMITTED if dip == 2 else _ST.ACCEPTED),), s.at_fill
    assert s.seen and s.seen[:2] == (10, [10]), s.seen
    assert len(s.closes) == 1 and s.opened == ["LONG"] and flat
    for h in s.seen[2]:
        acked = h.index("OrderAccepted") if "OrderAccepted" in h else len(h)
        assert "OrderPendingUpdate" not in h[:acked], h
    assert [h[-1] for h in s.seen[2]] == ["OrderUpdated"], s.seen[2]


@pytest.mark.parametrize("vol", [1e4, 3.0], ids=["one-fill", "two-fills"])
def test_r29_old_stop_that_fills_inside_its_cancel_round_trip_is_the_only_exit(
    vol: float,
) -> None:
    """R29: old stop filling in parts while PENDING_CANCEL does not trigger a double stop."""
    # Bar 0 (15:57 RTH): +1, Bar 1 (15:58 RTH): fill, Bar 2 (15:59 RTH): hold,
    # Bar 3 (16:00 AH): cancel STOP_MARKET, Bar 4 (16:01 AH): gap down to 90.0 (2 parts if vol=3.0).
    px = [100.0, 100.0, 100.0, 100.0, 90.0, 90.0, 90.0, 90.0]
    s, _, flat, _ = _run(_Exits, {0: 1}, px=px, t0=T0_RTH_TO_AH, lat_ns=50_000_000, vol=vol)
    stop = nm.OrderType.STOP_MARKET
    old = [h for t, h, _ in s.seen if t == stop and "OrderPendingCancel" in h]
    assert len(old) == 1 and old[0].count("OrderFilled") == (1 if vol > 100 else 2), s.seen
    assert old[0].index("OrderPendingCancel") < old[0].index("OrderFilled"), old
    assert s.by_exit == 0 and s.closes == [], (s.by_exit, s.closes)
    assert s.opened == ["LONG"] and flat
    for _, h, _ in s.seen:
        acked = h.index("OrderAccepted") if "OrderAccepted" in h else len(h)
        assert "OrderPendingUpdate" not in h[:acked], h


def test_r29_modify_and_cancel_denial_and_rejection_handlers_flatten_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R29: modify/cancel denials & rejections wire to _guard_unprotected and flatten."""
    d = {
        "symbol": ["AAPL"] * 3,
        "t_ns": [T0_RTH + i * MIN_NS for i in range(3)],
        "o": [100.0] * 3,
        "h": [100.1] * 3,
        "l": [99.9] * 3,
        "c": [100.0] * 3,
        "v": [1e4] * 3,
    }
    _, bt, _, prec = df_to_equity_and_bars(pl.DataFrame(d), "AAPL")
    cfg = SignalExecutionConfig(bt, {}, Decimal("100000"), prec, fixed_qty=10)
    for handler_name in (
        "on_order_modify_denied",
        "on_order_modify_rejected",
        "on_order_cancel_denied",
        "on_order_cancel_rejected",
    ):
        strat = SignalExecutionStrategy(cfg)
        stop_cid = nm.ClientOrderId("STOP-1")
        stop_ord = type(
            "FakeStop",
            (),
            {"client_order_id": stop_cid, "tags": (EXIT_TAG,), "status": _ST.ACCEPTED},
        )()
        flattens: list[Any] = []
        monkeypatch.setattr(strat, "_open_pos", lambda iid: object())
        monkeypatch.setattr(strat, "_active_orders", lambda iid, exits=None, _o=stop_ord: [_o])
        monkeypatch.setattr(
            strat,
            "_flatten",
            lambda iid, sess, ack=None, _f=flattens: _f.append((iid, sess, ack)),
        )
        ev = type("FakeEvent", (), {"client_order_id": stop_cid})()
        getattr(strat, handler_name)(ev)
        assert len(flattens) == 1, handler_name


@pytest.mark.parametrize("vol", [1e4, 3.0], ids=["one-fill", "two-fills"])
def test_r30_stop_that_fills_in_parts_is_not_resized_between_its_fills(vol: float) -> None:
    """R30: partially filled stop is not resized down between its fills."""

    class _Parts(_Recorder):
        seen: tuple[Any, ...] = ()

        def on_bar(self, bar: nm.Bar) -> None:
            super().on_bar(bar)
            if self.bars_processed == 8:
                st = _exit_stops(self, bar.bar_type.instrument_id)
                self.seen = tuple(_history(o) for o in st if o.status == _ST.FILLED)

    s, _, flat, _ = _run(_Parts, {0: 1}, px=[100.0] * 4 + [90.0] * 6, vol=vol)
    assert len(s.seen) == 1, s.seen
    h = s.seen[0]
    assert h.count("OrderFilled") == (1 if vol > 100 else 2), h
    assert s.closes == [] and s.opened == ["LONG"] and flat, (s.closes, s.opened, flat)
    assert "OrderPendingUpdate" not in h[h.index("OrderFilled") :], h


class _Ask(NamedTuple):
    how: str
    life: int
    long: bool
    trigger: Decimal | None


class _Asked(_Recorder):
    def __init__(self, cfg: SignalExecutionConfig) -> None:
        super().__init__(cfg)
        self.asked: list[_Ask] = []
        self._last_asked: dict[Any, Any] = {}

    def _note(self, how: str, o: Any, trigger: Any) -> None:
        own = getattr(o, "trigger_price", None)
        trig_raw = self._last_asked.get(o.client_order_id, own) if trigger is None else trigger
        self._last_asked[o.client_order_id] = trig_raw
        trig = None if trig_raw is None else Decimal(str(trig_raw))
        self.asked.append(_Ask(how, len(self.opened), o.side == nm.OrderSide.SELL, trig))

    def submit_order(self, order: Any, *a: Any, **k: Any) -> Any:
        if EXIT_TAG in (order.tags or ()) and order.order_type != _MKT:
            self._note("new", order, None)
        return super().submit_order(order, *a, **k)

    def modify_order(self, client_order_id: Any, *a: Any, **k: Any) -> Any:
        o = self.cache.order(client_order_id)
        if o is not None and EXIT_TAG in (o.tags or ()):
            named = dict(zip(("quantity", "price", "trigger_price"), a, strict=False)) | k
            self._note("update", o, named.get("trigger_price"))
        return super().modify_order(client_order_id, *a, **k)


@pytest.mark.parametrize(
    ("side", "bars", "lat_ns"),
    [
        pytest.param(1, 1, 0, id="long-in-one-bar"),
        pytest.param(1, 1, 50_000_000, id="long-in-one-bar-under-latency"),
        pytest.param(1, 2, 70_000_000_000, id="long-a-bar-apart-on-its-way"),
        pytest.param(-1, 2, 70_000_000_000, id="short-a-bar-apart-on-its-way"),
        pytest.param(1, 2, 0, id="long-a-bar-apart-answered"),
        pytest.param(-1, 2, 0, id="short-a-bar-apart-answered"),
        pytest.param(-1, 1, 0, id="short-in-one-bar-other-order"),
    ],
)
def test_r38_seq1_no_stop_request_is_looser_than_an_earlier_one_for_the_position(
    side: int, bars: int, lat_ns: int
) -> None:
    """R38 seq 1: in-flight PENDING_UPDATE sync keeps stop trigger requests monotonic."""
    far, near = ("100.30", "99.70") if side > 0 else ("99.70", "100.30")

    class _TwoAdds(_Asked):
        base: int | None = None
        acked: tuple[Any, ...] = ()
        moves: tuple[tuple[int, Decimal], ...] = ()

        def on_position_changed(self, event: nm.PositionChanged) -> None:
            self.moves += ((int(event.quantity.as_double()), Decimal(str(event.avg_px_open))),)
            self._call("on_position_changed", event)

        def on_bar(self, bar: nm.Bar) -> None:
            super().on_bar(bar)
            iid, of = bar.bar_type.instrument_id, self.order_factory
            pos, st = self._open_pos(iid), _exit_stops(self, iid)
            if bar.bar_type != self.bar_type or self.base is not None or pos is None:
                return
            if [o.status for o in st] != [_ST.ACCEPTED]:
                return
            self.base, self.acked = int(pos.quantity.as_double()), (str(st[0].trigger_price),)
            more = nm.OrderSide.BUY if side > 0 else nm.OrderSide.SELL
            tags = ["SESSION=RTH"]
            q1, q2 = nm.Quantity.from_int(self.base), nm.Quantity.from_int(2 * self.base)
            self.submit_order(of.stop_market(iid, more, q1, nm.Price.from_str(far), tags=tags))
            self.submit_order(of.limit(iid, more, q2, nm.Price.from_str(near), tags=tags))

    if bars == 1:
        px, half = [100.0] * 12, 0.3
    else:
        px, half = [100.0] * 9 + [100.0 + side * 0.1, 100.0 - side * 0.1] + [100.0] * 4, 0.21
    s, rows, flat, _ = _run(_TwoAdds, {0: side}, px=px, half_range=half, vol=1e9, lat_ns=lat_ns)
    assert s.opened == ["LONG" if side > 0 else "SHORT"] and not flat, (s.opened, flat)
    assert s.base == 200 and s.acked == ("98.00" if side > 0 else "102.00",), (s.base, s.acked)
    assert not [r for r in rows if r["status"] in _REFUSED], rows
    assert len(s.moves) == 2 and len(s.asked) >= 2
    tightest: dict[int, Decimal] = {}
    tighter = max if side > 0 else min
    for a in s.asked:
        best = tightest.get(a.life)
        assert a.trigger is not None, a
        if best is not None:
            assert (a.trigger - best) * side >= 0, (a, best, s.asked)
        tightest[a.life] = a.trigger if best is None else tighter(best, a.trigger)


class _Held(_Recorder):
    def __init__(self, cfg: SignalExecutionConfig) -> None:
        super().__init__(cfg)
        self.sizes: list[Decimal] = []
        self.held: list[Decimal] = []
        self.entries: list[tuple[Any, bool, Decimal]] = []

    def submit_order(self, order: Any, *a: Any, **k: Any) -> Any:
        if EXIT_TAG not in (order.tags or ()):
            q = Decimal(str(order.quantity))
            self.entries.append((order.order_type, order.side == nm.OrderSide.BUY, q))
            self.sizes.append(q)
        return super().submit_order(order, *a, **k)

    def submit_order_list(self, order_list: Any, *a: Any, **k: Any) -> Any:
        for order in getattr(order_list, "orders", order_list):
            if EXIT_TAG not in (order.tags or ()):
                q = Decimal(str(order.quantity))
                self.entries.append((order.order_type, order.side == nm.OrderSide.BUY, q))
                self.sizes.append(q)
        return super().submit_order_list(order_list, *a, **k)

    def on_position_opened(self, event: nm.PositionOpened) -> None:
        self.held.append(Decimal(str(event.quantity)))
        super().on_position_opened(event)

    def on_position_changed(self, event: nm.PositionChanged) -> None:
        self.held.append(Decimal(str(event.quantity)))
        self._call("on_position_changed", event)


# Entry price for AH collared limit is c * 1.0035 (~100.35 -> 100.95).
# With 50ms insert latency, a bar-1 move keeps bar 0's entry resting until canceled & replaced.
_UP = [100.00, 100.10, 99.95, 99.95, 99.95, 99.95]
_UP_LATER = [100.00, 100.10, 100.42, 99.95, 99.95, 99.95]
_STAYS = [100.00, 100.00, 99.97, 99.97, 99.97, 99.97]


@pytest.mark.parametrize(
    ("side", "px", "t0", "rth_mode", "cancel_lat_s", "lat_ns"),
    [
        pytest.param(1, _UP, T0_AH, "MARKET", 70, 50_000_000, id="ah-long-old-fills-inside-cancel"),
        pytest.param(
            -1, _UP, T0_AH, "MARKET", 70, 50_000_000, id="ah-short-old-fills-inside-cancel"
        ),
        pytest.param(
            1, _UP_LATER, T0_AH, "MARKET", 130, 50_000_000, id="ah-long-old-fills-bar-after"
        ),
        pytest.param(1, _UP, T0_AH, "MARKET", 0, 50_000_000, id="ah-long-replaced-small-latency"),
        pytest.param(
            1,
            _UP,
            T0_RTH,
            "COLLARED_LIMIT_OTO",
            70,
            50_000_000,
            id="rth-oto-old-fills-inside-cancel",
        ),
        pytest.param(
            1, _UP, T0_RTH, "MARKET", 0, 70_000_000_000, id="rth-long-by-market-under-latency"
        ),
    ],
)
def test_r39_half1_position_is_never_larger_than_the_largest_entry_asked_for(
    side: int,
    px: list[float],
    t0: int,
    rth_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"],
    cancel_lat_s: int,
    lat_ns: int,
) -> None:
    """R39 half 1: replacement waits for OrderCanceled so old & new entries never both fill."""
    sec = 1_000_000_000
    closes = px if side > 0 else [round(200.0 - p, 2) for p in px]
    if t0 == T0_AH or rth_mode == "COLLARED_LIMIT_OTO":
        if px is _UP:
            closes = [100.00, 100.60, 100.10, 100.10, 100.10, 100.10]
        else:
            # Bar 0 (100.00) -> BUY limit @100.35. Bar 1 (100.60) -> rests, cancels @100.35,
            # wants @100.95. Bar 2 (100.70) -> would fill @100.95 if sent early.
            # Bar 3 (100.10) -> fills @100.35 if 130s cancel still active.
            closes = [100.00, 100.60, 100.70, 100.10, 100.10, 100.10]
        if side < 0:
            closes = [round(200.0 - p, 2) for p in closes]
    s, rows, flat, _ = _run(
        _Held,
        dict.fromkeys(range(len(closes)), side),
        px=closes,
        t0=t0,
        half_range=0.01,
        vol=1e9,
        lat_ns=lat_ns,
        cancel_lat_ns=cancel_lat_s * sec,
        rth_entry_mode=rth_mode,
    )
    assert s.entries and s.held, (s.entries, s.held)
    assert s.opened == ["LONG" if side > 0 else "SHORT"] and not flat, (s.opened, flat)
    assert not [r for r in rows if r["status"] in _REFUSED], rows
    assert max(s.held) <= max(s.sizes), (s.held, s.sizes, s.entries)
