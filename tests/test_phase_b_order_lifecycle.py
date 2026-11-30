"""Phase B: event/command races on the native Nautilus netting venue (no reduce-only net)."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from typing import Any

import polars as pl
import pytest
from nautilus_trader import model as nm
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.core import UUID4
from nautilus_trader.trading import ExecutionAlgorithm
from tests.test_phase_a_order_lifecycle import (
    MIN_NS,
    T0_RTH,
    T0_RTH_TO_AH,
    _Asked,
    _Recorder,
    _run,
)

from tier0_sota import engine
from tier0_sota.engine import EXIT_TAG

_ST = nm.OrderStatus
_D = Decimal


def _bars(px: list[float], *, volume: int = 10000) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["AAPL"] * len(px),
            "t_ns": [T0_RTH + i * MIN_NS for i in range(len(px))],
            "o": px,
            "h": px,
            "l": px,
            "c": px,
            "v": [volume] * len(px),
        }
    )


@pytest.mark.parametrize(
    "fault", ["late_stop", "late_stop_fills", "stuck_close", "denied_close", "late_close"]
)
def test_r27_lost_submit_and_dropped_cancel(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    """The algorithm holds the actual primary before submission; no cache status is fabricated."""

    class Hold(ExecutionAlgorithm):
        def on_order(self, order: Any) -> None:
            pass  # Fault: no submit command reaches the execution client.

    hold = Hold()
    instances = []
    stop_id = close_id = None
    cancellations = []
    late = []
    final_status = {}
    next_session = T0_RTH + 24 * 60 * MIN_NS
    stall_market = fault in ("stuck_close", "denied_close", "late_close")

    def with_hold(config: Any) -> BacktestEngine:
        bt = BacktestEngine(config)
        bt.add_exec_algorithm(hold)
        return bt

    class Stalls(_Recorder):
        def on_start(self) -> None:
            super().on_start()
            instances.append(self)

        def submit_order(self, order: Any, *a: Any, **kw: Any) -> Any:
            nonlocal stop_id
            if EXIT_TAG in (order.tags or ()) and stop_id is None:
                order = self.order_factory.stop_market(
                    order.instrument_id,
                    order.side,
                    order.quantity,
                    order.trigger_price,
                    tags=order.tags,
                    exec_algorithm_id=hold.exec_algorithm_id,
                )
                stop_id = order.client_order_id
            return super().submit_order(order, *a, **kw)

        def close_all_positions(self, instrument_id: nm.InstrumentId, *a: Any, **kw: Any) -> Any:
            nonlocal close_id
            if stall_market and close_id is None:
                pos = self._open_pos(instrument_id)
                order = self.order_factory.market(
                    instrument_id,
                    nm.OrderSide.SELL,
                    pos.quantity,
                    tags=kw["tags"],
                    exec_algorithm_id=hold.exec_algorithm_id,
                )
                close_id = order.client_order_id
                return self.submit_order(order)
            return super().close_all_positions(instrument_id, *a, **kw)

        def cancel_order(self, client_order_id: nm.ClientOrderId, *a: Any, **kw: Any) -> Any:
            o = self.cache.order(client_order_id)
            if client_order_id in (stop_id, close_id):
                assert o is not None
                cancellations.append((client_order_id, o.status, self.clock.timestamp_ns()))
                if o.status == _ST.INITIALIZED or fault == "late_stop_fills":
                    return  # Fault: cancel lost; a late submit is still possible.
            return super().cancel_order(client_order_id, *a, **kw)

        def on_bar(self, bar: nm.Bar) -> None:
            super().on_bar(bar)
            if bar.bar_type != self.bar_type or int(bar.ts_event) != next_session:
                return
            if fault == "stuck_close":
                return
            if fault == "denied_close" and close_id is not None:
                # Terminal acknowledgment: the primary will never reach the venue.
                hold.deny_order(self.cache.order(close_id), "abandoned before submission")
            cid = close_id if fault == "late_close" else stop_id
            if cid is not None:
                late.append(cid)
                hold.submit_order(self.cache.order(cid))

        def on_stop(self) -> None:
            super().on_stop()
            final_status.update(
                (o.client_order_id, o.status)
                for o in self.cache.orders()
                if EXIT_TAG in (o.tags or ())
            )

    monkeypatch.setattr(engine, "BacktestEngine", with_hold)
    monkeypatch.setattr(engine, "SignalExecutionStrategy", Stalls)
    df = _bars([100.0] * 8 + ([97.0] if fault == "late_stop_fills" else [100.0]) * 4)
    df = df.with_columns(
        pl.Series(
            "t_ns",
            [T0_RTH + i * MIN_NS if i < 7 else next_session + (i - 8) * MIN_NS for i in range(12)],
        )
    )
    result = engine.run_nautilus_signal_backtest(
        df, {T0_RTH + MIN_NS: 1, next_session: -1}, fixed_qty=5, enable_native_5m_bars=False
    )
    (s,) = instances
    assert result.halt_triggered and s._halt_triggered
    assert result.stuck_exit_count == s.stuck_exit_count == (2 if stall_market else 1)
    assert {cid for cid, status, _ in cancellations if status == _ST.INITIALIZED} == (
        {stop_id, close_id} if stall_market else {stop_id}
    )
    assert min(ts for _, _, ts in cancellations) == T0_RTH + 2 * MIN_NS
    flipped = fault == "late_stop_fills"
    assert s.opened == (["LONG", "SHORT"] if flipped else ["LONG"])
    assert result.rth_market_entries == 1
    if fault == "stuck_close":
        # A missing market-close cancel ack is not license to send another market order.
        assert not s.closes and result.unprotected_shares_count == 5
    else:
        assert late and result.unprotected_shares_count == 0
        assert len(result.trade_returns) == (2 if flipped else 1)
        assert result.fills_total == (4 if flipped else 2)
        assert list(final_status.values()).count(_ST.FILLED) == result.fills_total - 1
        assert final_status[late[0]] in (_ST.CANCELED, _ST.FILLED)
        assert any(
            cid == late[0] and st in (_ST.SUBMITTED, _ST.ACCEPTED) for cid, st, _ in cancellations
        )


def test_r27_emulated_oto_is_protection_not_a_lost_submit() -> None:
    result = engine.run_nautilus_signal_backtest(
        _bars([100.0] * 8),
        {T0_RTH + MIN_NS: 1},
        fixed_qty=5,
        emulate_oto_stop=True,
        rth_entry_mode="COLLARED_LIMIT_OTO",
    )
    assert result.oto_emulated_stops == 1 and result.fills_total == 1
    assert not result.halt_triggered
    assert result.stuck_exit_count == result.unprotected_shares_count == 0


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
@pytest.mark.parametrize("reverse", [False, True], ids=["oldest-first", "newest-first"])
@pytest.mark.parametrize("fault", ["delay", "denied", "rejected"])
def test_r38_seq2_tightest_of_two_survives_cancel_barrier(
    side: int, reverse: bool, fault: str
) -> None:
    tight = _D("99.70" if side == 1 else "100.30")
    snapshots = []
    requests = []
    refusals = []

    class TwoStops(_Asked):
        loose_id = None

        def _active_orders(self, iid: nm.InstrumentId, *, exits: bool | None = None) -> list[Any]:
            orders = super()._active_orders(iid, exits=exits)
            return sorted(orders, key=lambda o: str(o.client_order_id), reverse=reverse)

        def submit_order(self, order: Any, *a: Any, **kw: Any) -> Any:
            if EXIT_TAG in (order.tags or ()):
                snapshots.append(
                    tuple(o.status for o in self._active_orders(order.instrument_id, exits=True))
                )
            return super().submit_order(order, *a, **kw)

        def cancel_order(self, client_order_id: nm.ClientOrderId, *a: Any, **kw: Any) -> Any:
            if client_order_id == self.loose_id and fault != "delay" and self.bars_processed < 7:
                o = self.cache.order(client_order_id)
                assert o is not None
                t = self.clock.timestamp_ns()
                args = (
                    o.trader_id,
                    self.strategy_id,
                    o.instrument_id,
                    client_order_id,
                    "injected refusal",
                    UUID4(),
                    t,
                    t,
                )
                refusals.append(self.bars_processed)
                if fault == "denied":
                    self.on_order_cancel_denied(nm.OrderCancelDenied(*args))
                else:
                    self.on_order_cancel_rejected(
                        nm.OrderCancelRejected(*args, reconciliation=False)
                    )
                return
            return super().cancel_order(client_order_id, *a, **kw)

        def on_bar(self, bar: nm.Bar) -> None:
            super().on_bar(bar)
            if bar.bar_type != self.bar_type:
                return
            iid = bar.bar_type.instrument_id
            pos = self._open_pos(iid)
            if self.bars_processed == 2:
                (loose,) = self._active_orders(iid, exits=True)
                self.loose_id = loose.client_order_id
                order = self.order_factory.stop_market(
                    iid,
                    nm.OrderSide.SELL if side == 1 else nm.OrderSide.BUY,
                    pos.quantity,
                    self._fmt(tight),
                    tags=["SESSION=RTH", EXIT_TAG],
                )
                self.submit_order(order)
            if self.bars_processed == 3:
                old = self._active_orders(iid, exits=True)
                requests.extend(_D(str(o.trigger_price)) for o in old if o.status == _ST.ACCEPTED)
                self._replace_stop(pos, "RTH", int(bar.ts_event), trailing=False)

    s, rows, flat, _ = _run(
        TwoStops,
        {0: side},
        t0=T0_RTH_TO_AH,
        n_bars=12,
        cancel_lat_ns=2 * MIN_NS if fault == "delay" else 0,
    )
    loose = _D("98" if side == 1 else "102")
    assert requests == ([tight, loose] if reverse else [loose, tight])
    assert bool(refusals) == (fault != "delay")
    assert snapshots == [(), (_ST.ACCEPTED,), ()], (snapshots, s.asked)
    assert s.asked[-1].trigger == tight and not flat and not s.closes
    assert [(r["type"], r["status"]) for r in rows if r["exit"]] == [
        (nm.OrderType.STOP_MARKET, _ST.CANCELED),
        (nm.OrderType.STOP_MARKET, _ST.CANCELED),
        (nm.OrderType.STOP_LIMIT, _ST.ACCEPTED),
    ]


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
@pytest.mark.parametrize("earned_be", [False, True], ids=["not-yet-locked", "already-locked"])
def test_r39_half2_one_partial_entry_reanchors_without_spending_an_old_extreme(
    monkeypatch: pytest.MonkeyPatch, side: int, earned_be: bool
) -> None:
    marks = []
    fills = []

    class Partial(_Asked):
        def on_bar(self, bar: nm.Bar) -> None:
            super().on_bar(bar)
            if bar.bar_type != self.bar_type:
                return
            iid = bar.bar_type.instrument_id
            if self.bars_processed == 1:
                self.submit_order(
                    self.order_factory.limit(
                        iid,
                        nm.OrderSide.BUY if side == 1 else nm.OrderSide.SELL,
                        nm.Quantity.from_int(2),
                        self._fmt(_D(100) + side * _D("0.20")),
                    )
                )
            if self.bars_processed == 2 and not earned_be:
                # Reprice only the resting remainder: same client ID, no second entry.
                (order,) = self._active_orders(iid, exits=False)
                assert order.status == _ST.PARTIALLY_FILLED
                self.modify_order(
                    order.client_order_id, price=self._fmt(_D(100) - side * _D(".40"))
                )
            orders = self._active_orders(iid, exits=True)
            if pos := self._open_pos(iid):
                marks.append(
                    (
                        self.bars_processed,
                        int(pos.quantity),
                        _D(str(pos.avg_px_open)),
                        self._fav_ext,
                        self._cur_trade_lock_tier,
                        [_D(str(o.trigger_price)) for o in orders],
                    )
                )

        def on_position_opened(self, event: nm.PositionOpened) -> None:
            fills.append((event.opening_order_id, int(event.quantity), _D(str(event.avg_px_open))))
            super().on_position_opened(event)

        def on_position_changed(self, event: nm.PositionChanged) -> None:
            fills.append((event.opening_order_id, int(event.quantity), _D(str(event.avg_px_open))))
            super().on_position_changed(event)

    monkeypatch.setattr(engine, "SignalExecutionStrategy", Partial)
    # One share trades at 100. Old BE+fees is earned, then the remaining share fills at
    # 100 +/- .20. Reusing the old excursion would snap to *new* BE (at/through the close).
    # Without an earlier lock, improving the average would instead retroactively
    # qualify the earlier .30 excursion for the first BE tier. Neither is earned.
    excursion, fill, settle = (0.60, 0.20, 0.18) if earned_be else (0.30, -0.40, -0.38)
    offsets = [0.0, excursion, excursion, excursion, fill, settle, settle, settle, 2.50, 2.50, 2.50]
    df = _bars([round(100 + side * x, 2) for x in offsets], volume=4)
    # The fill bar itself opens at the old extreme before trading into the limit.
    df = df.with_columns(
        pl.when(pl.col("t_ns") == T0_RTH + 4 * MIN_NS)
        .then(100 + side * excursion)
        .otherwise(pl.col(col))
        .alias(col)
        for col in ("o", "h" if side == 1 else "l")
    )
    profile = replace(engine.SESSION_PROTECTION_24X5["RTH"], min_trail_pct=_D(".01"))
    result = engine.run_nautilus_signal_backtest(
        df,
        enable_native_5m_bars=False,
        enable_adaptive_lossless_be=False,
        session_protection_24x5=engine.SESSION_PROTECTION_24X5 | {"RTH": profile},
    )
    basis = _D(100) + side * (_D(".10") if earned_be else _D("-.20"))
    floor = _D(100) + side * (_D(".10") if earned_be else _D("-2"))
    tier = int(earned_be)
    assert len(fills) == 2 and fills[0][0] == fills[1][0]
    assert [f[1:] for f in fills] == [(1, _D(100)), (2, basis)]
    assert marks[2][1:] == (1, _D(100), _D(100) + side * _D(str(excursion)), tier, [floor])
    settled = next(m for m in marks if m[0] == 8)
    assert settled[1] == 2 and settled[2] == basis and settled[4:] == (tier, [floor])
    assert (settled[3] - basis) * side <= _D(".10")
    assert result.max_lock_tier >= 2 and (marks[-1][-1][0] - floor) * side > 0
    assert result.fills_total == 1 and result.unprotected_shares_count == 0
