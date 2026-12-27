"""Item 736 / Item 665: PAPER early-entry below-entry auto-sell (``EARLY_BELOW_ENTRY_V1``).

Frozen spec ``early-entry-below-entry-autosell-spec-v1.md`` (SHA-256 ``a99fcc0f…``), Owner
2026-12-08 20:08 EST: *"paper is never gated, and with lossless foundation we can proceed with
auto sell if below entry price, as we are focusing only on the early entry"*.

Section 1 (the cut) and Section 3.1 (``trigger_cause`` + structured attribution) are covered:

* flag default off keeps ``LEGACY_NON_NOISE_TRAIL``; LIVE lanes ignore the flag (fail-closed);
* adopted positions and pre-breakeven-exited winners (``lock_tier >= 1`` / ``fast_sell_armed``)
  never take the early cut;
* 5 s grace from ``parent.filled_at``; RTH / extended tolerance clamp and fallback; fresh NBBO
  side corroboration; reset on recovery inside tolerance;
* all three causal triggers for LONG and SHORT;
* ``STOP_BREACH`` precedence, ``is_exit_in_profit() is False`` with the loser cooldown, and the
  five attribution fields in the guard, the status snapshot and ``paper_entry_decisions``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from uuid import uuid4

import duckdb
import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, StopLossRequest
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim
from tests.test_execution_auto_reverse_reentry import (
    _FakeDataClient,
    _FakePaperBroker,
    _make_farm,
)

from tier0_sota import risk
from tier0_sota.engine import LIVE_TIERED_VENUE_ID
from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

D = Decimal
_FLAG = execution.PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENV
_V1 = execution.ADVERSE_CUT_MODE_EARLY_V1
_LEGACY = execution.ADVERSE_CUT_MODE_LEGACY
_RISK_PY_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_ENTRY = D("100.00")
_Side = Literal["LONG", "SHORT"]


def _mirror(px: str, side: str) -> Decimal:
    """The LONG price ``px`` reflected through the entry price for a SHORT."""
    return D(px) if side == "LONG" else _ENTRY * 2 - D(px)


def _paper_lane(tmp_path: Path, sim: FaultInjectingAlpacaSim | None = None) -> pf.AlpacaPaperLane:
    directory = tmp_path / "pa1"
    directory.mkdir(parents=True, exist_ok=True)
    broker = sim if sim is not None else FaultInjectingAlpacaSim(session="RTH")
    return pf.AlpacaPaperLane("ALPACA_PA1", directory, broker, pf.CrossLaneSymbolLock())


def _live_lane(tmp_path: Path) -> pf.AlpacaPaperLane:
    directory = tmp_path / "live1"
    directory.mkdir(parents=True, exist_ok=True)
    return pf.AlpacaPaperLane(
        "ALPACA_LIVE1",
        directory,
        FaultInjectingAlpacaSim(paper=False, session="RTH"),
        pf.CrossLaneSymbolLock(),
        paper_only=False,
        venue_profile=LIVE_TIERED_VENUE_ID,
    )


def _guard(
    lane: pf.AlpacaPaperLane,
    *,
    side: _Side = "LONG",
    fill_age_secs: float | None = 30.0,
    symbol: str = "NVDA",
    client_id: str | None = None,
    **overrides: Any,
) -> execution.Guard:
    """A filled, harness-opened entry at $100.00 with its initial stop 2 % away."""
    client_id = client_id or f"auto-{symbol.lower()}-{uuid4().hex[:8]}"
    filled_at = (
        datetime.now(UTC) - timedelta(seconds=fill_age_secs) if fill_age_secs is not None else None
    )
    parent = SimpleNamespace(
        id=uuid4(),
        client_order_id=client_id,
        symbol=symbol,
        filled_qty="10",
        filled_avg_price=str(_ENTRY),
        status=SimpleNamespace(value="filled"),
        legs=[],
        submitted_at=filled_at,
        filled_at=filled_at,
    )
    stop = D("98.00") if side == "LONG" else D("102.00")
    overrides.setdefault("entry_origin", "AUTO_ENTRY")
    guard = execution.Guard(
        lane=lane,
        client_id=client_id,
        symbol=symbol,
        side=side,
        initial=stop,
        stop=stop,
        natr=D("0.020"),
        entered_session="RTH",
        triggered=False,
        parent=parent,
        child=None,
        **overrides,
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as conn:
        pf._ensure_entry_decisions_table(conn)
        conn.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, session, origin) "
            "VALUES (?, ?, ?, 'RTH', 'AUTO_ENTRY') ON CONFLICT DO NOTHING",
            [client_id, symbol, side],
        )
    return guard


def _evaluate(guard: execution.Guard, px: Decimal, session: str = "RTH") -> bool:
    return guard._evaluate_adverse_below_entry_cut(
        px,
        guard._reference_entry_price(),
        eff_lock_tier=0,
        filled=D("10"),
        session=session,
    )


def _candidate(guard: execution.Guard) -> dict[str, Any]:
    cand = guard._adverse_cut_candidate
    assert cand is not None
    return cand


@pytest.fixture
def flag_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_FLAG, "true")


# ---------------------------------------------------------------------------
# Flag & fail-closed gating
# ---------------------------------------------------------------------------


def test_flag_default_false_preserves_legacy_non_noise_trail(tmp_path, monkeypatch):
    monkeypatch.delenv(_FLAG, raising=False)
    lane = _paper_lane(tmp_path)
    assert execution.paper_early_below_entry_autosell_enabled(lane) is False
    guard = _guard(lane)
    assert guard._early_below_entry_v1_eligible() is False
    nn = guard.non_noise_min_trail_pct
    assert nn > D("0.0035")  # legacy tolerance is wider than any V1 tolerance
    # Two prints 12 bps under entry would cut under V1; legacy ignores them.
    assert _evaluate(guard, D("99.88")) is False
    assert _evaluate(guard, D("99.88")) is False
    assert guard.adverse_below_entry_ticks == 0
    # Legacy: three prints past non_noise_min_trail_pct.
    legacy_px = (_ENTRY * (D("1") - nn) - D("0.01")).quantize(D("0.01"))
    assert _evaluate(guard, legacy_px) is False
    assert _evaluate(guard, legacy_px) is False
    assert _evaluate(guard, legacy_px) is True
    assert _candidate(guard)["mode"] == _LEGACY


@pytest.mark.parametrize("raw", ["", "false", "0", "no", "off", "garbage"])
def test_flag_values_other_than_true_keep_v1_off(tmp_path, monkeypatch, raw):
    monkeypatch.setenv(_FLAG, raw)
    assert execution.paper_early_below_entry_autosell_enabled(_paper_lane(tmp_path)) is False


def test_live_lane_hard_ignores_flag_even_when_true(tmp_path, flag_on):
    lane = _live_lane(tmp_path)
    assert lane.environment == "LIVE"
    assert execution.paper_early_below_entry_autosell_enabled(lane) is False
    guard = _guard(lane)
    assert guard._early_below_entry_v1_eligible() is False
    assert _evaluate(guard, D("99.80")) is False  # a V1 sharp failure: ignored on LIVE
    assert guard.adverse_below_entry_ticks == 0


@pytest.mark.parametrize(
    "lane_attrs",
    [
        {"environment": "PAPER", "paper_only": True, "live_execution_enabled": True},
        {"environment": "LIVE", "paper_only": True, "live_execution_enabled": False},
        {"environment": "PAPER", "paper_only": False, "live_execution_enabled": False},
        {"environment": "SIM", "paper_only": True, "live_execution_enabled": False},
        {"environment": "PAPER", "paper_only": True},  # live flag unknown: fail closed
        {"paper_only": True, "live_execution_enabled": False},  # environment unknown
    ],
)
def test_flag_hard_ignored_unless_paper_and_not_live_enabled(flag_on, lane_attrs):
    assert (
        execution.paper_early_below_entry_autosell_enabled(SimpleNamespace(**lane_attrs)) is False
    )
    assert execution.paper_early_below_entry_autosell_enabled(None) is False
    ok = SimpleNamespace(environment="PAPER", paper_only=True, live_execution_enabled=False)
    assert execution.paper_early_below_entry_autosell_enabled(ok) is True


def test_paper_lane_with_live_execution_enabled_is_hard_ignored(tmp_path, flag_on):
    lane = _paper_lane(tmp_path)
    guard = _guard(lane)
    assert guard._early_below_entry_v1_eligible() is True
    lane.live_execution_enabled = True
    assert guard._early_below_entry_v1_eligible() is False
    assert _evaluate(guard, D("99.80")) is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"adopted_external": True},
        {"_synthetic_parent": True},
        {"entry_origin": "ADOPTED_EXTERNAL_POSITION"},
        {"adoption_anchor_price": D("100.00")},
    ],
)
def test_adopted_external_positions_are_excluded(tmp_path, flag_on, overrides):
    guard = _guard(_paper_lane(tmp_path), **overrides)
    assert guard._early_below_entry_v1_eligible() is False
    assert _evaluate(guard, D("99.80")) is False


def test_adopted_client_id_prefix_is_excluded(tmp_path, flag_on):
    guard = _guard(_paper_lane(tmp_path))
    guard.client_id = "adopted-ALPACA_PA1-NVDA-1"
    assert guard._early_below_entry_v1_eligible() is False


def test_winners_past_breakeven_are_excluded(tmp_path, flag_on):
    guard = _guard(_paper_lane(tmp_path))
    assert (
        guard._evaluate_adverse_below_entry_cut(
            D("99.50"), _ENTRY, eff_lock_tier=1, filled=D("10"), session="RTH"
        )
        is False
    )
    guard.fast_sell_armed = True
    assert _evaluate(guard, D("99.50")) is False
    assert guard.adverse_below_entry_ticks == 0

    # A lock tier is not a profitable exit: the price the exit gets must be strictly past entry.
    # Rows are LONG prices around a $1.00 entry; SHORT is their reflection through it.
    unusable = ("NaN", "sNaN", "Infinity", "-Infinity", "0", "-1.00")
    bad_entries = (None, "", "bad", "1.0.0", [], True, 0, *unusable, *map(D, unusable))

    def ref(px: str, side: str) -> Decimal:
        return D(px) if px in unusable or side == "LONG" else D("2.00") - D(px)

    for side in ("LONG", "SHORT"):
        guard.side = side
        for tier, stop, child_fill, exit_px, expected in (
            # No exit price and no child fill: the stop decides, whatever the tier.
            (2, "0.99", None, None, False),  # tick-rounded / behind-market lock left at a loss
            (1, "1.00", None, None, False),  # break-even is not profit
            (1, "1.01", None, None, True),
            (0, "1.01", None, None, True),
            # An explicit exit price decides over the stop and the child fill, both ways.
            (2, "1.01", None, "0.99", False),  # print gapped through a locked stop
            (2, "1.01", "1.01", "1.00", False),
            (2, "0.99", None, "1.02", True),
            (2, "0.99", "0.99", "1.02", True),
            # Without one, the child's fill decides over the stop, both ways.
            (2, "1.01", "0.99", None, False),  # stop slipped below entry
            (2, "0.99", "1.01", None, True),
            (1, "1.01", "0", None, True),  # not filled: the stop decides
            (1, "0.99", "0", None, False),
            # An unusable price never proves profit.
            *((2, "1.01", "1.01", bad, False) for bad in unusable),
            *((2, bad, None, None, False) for bad in unusable),
        ):
            guard.lock_tier = tier
            guard.stop = ref(stop, side)
            guard.child = (
                SimpleNamespace(filled_avg_price=str(ref(child_fill, side))) if child_fill else None
            )
            price = ref(exit_px, side) if exit_px else None
            guard.parent.filled_avg_price = "1.00"
            row = (side, tier, stop, child_fill, exit_px)
            assert guard.is_exit_in_profit(price) is expected, row
            for bad_entry in bad_entries:
                guard.parent.filled_avg_price = bad_entry
                assert guard.is_exit_in_profit(price) is False, (*row, bad_entry)
            guard.parent.filled_avg_price = "1.00"
            for bad_side in ("long", "short", "", "Buy", "Sell", None):
                guard.side = cast(Any, bad_side)
                assert guard.is_exit_in_profit(price) is False, (*row, bad_side)
            guard.side = side

    # A known loss: the locked stop alone never makes it a gain, at the flat check or in the
    # close cause. The stop leg's own fill does, unless an exit order was sent as well.
    guard.side, guard.lock_tier, guard.stop = "LONG", 1, D("1.01")
    for child_fill, ladder_sent, stop_leg_fill, gain, close_cause in (
        (None, 0.0, None, False, "STOP_BREACH"),
        ("1.01", 0.0, None, True, "EXTERNAL"),
        ("1.01", 5.0, None, False, "STOP_BREACH"),
        ("0.99", 0.0, None, False, "STOP_BREACH"),
        ("1.01", 0.0, "0.99", True, "STOP_BREACH"),  # the newer read of the stop leg decides
        ("0.99", 0.0, "sNaN", False, "STOP_BREACH"),
    ):
        guard.trigger_cause, guard.last_exit_submit_mono = "STOP_BREACH", ladder_sent
        guard.child = SimpleNamespace(filled_avg_price=child_fill)
        newer = SimpleNamespace(filled_avg_price=stop_leg_fill)
        row = (child_fill, ladder_sent, stop_leg_fill)
        assert guard.is_exit_in_profit() is gain, row
        assert guard._close_cause("EXTERNAL", newer) == close_cause, row
    # Whatever armed the exit, a price that lost is noted only where a gain was claimed.
    guard.child, guard.last_exit_submit_mono = None, 0.0
    for cause, stop, px, noted in (
        ("FAST_SELL_GAIN_PROTECT", "0.99", "1.00", "STOP_BREACH"),
        ("FAST_SELL_GAIN_PROTECT", "1.01", "1.02", "FAST_SELL_GAIN_PROTECT"),
        ("REVERSE_FLATTEN", "1.01", "0.99", "STOP_BREACH"),
        ("REVERSE_FLATTEN", "0.98", "0.99", "REVERSE_FLATTEN"),
        ("ADVERSE_BELOW_ENTRY_CUT", "1.01", "0.99", "ADVERSE_BELOW_ENTRY_CUT"),
    ):
        guard.trigger_cause, guard.stop = cause, D(stop)
        guard._note_losing_exit(D(px))
        assert (guard.trigger_cause, guard.close_loss_seen) == (noted, False), (cause, stop, px)

    # Once triggered, the locked stop alone proves nothing. The exit orders must be read to have
    # sold every share at a gain, or the entry's own stop leg must read filled.
    guard.triggered, guard.stop = True, D("1.01")
    for sold, due, synthetic, child_status, cause, gain, close_cause in (
        ((), 0, False, "canceled", "FAST_SELL_GAIN_PROTECT", False, "STOP_BREACH"),
        ((), 10, False, "canceled", "FAST_SELL_GAIN_PROTECT", False, "STOP_BREACH"),
        ((9,), 10, False, "canceled", "FAST_SELL_GAIN_PROTECT", False, "STOP_BREACH"),
        ((6, 4), 10, False, "canceled", "FAST_SELL_GAIN_PROTECT", True, "FAST_SELL_GAIN_PROTECT"),
        ((10,), 10, True, "canceled", "STOP_BREACH", True, "EXTERNAL"),
        ((), 0, False, "canceled", "REVERSE_FLATTEN", False, "REVERSE_FLATTEN"),
        ((), 0, False, "canceled", "", False, "EXTERNAL"),  # a cause an older row never saved
        ((), 0, False, "filled", "FAST_SELL_GAIN_PROTECT", True, "FAST_SELL_GAIN_PROTECT"),
        ((), 0, True, "filled", "FAST_SELL_GAIN_PROTECT", False, "STOP_BREACH"),
    ):
        guard.close_gain_fills = {f"exit-{n}": D(qty) for n, qty in enumerate(sold)}
        guard.close_qty_due, guard._synthetic_parent = D(due), synthetic
        guard.trigger_cause = cause
        guard.child = SimpleNamespace(status=SimpleNamespace(value=child_status))
        row = (sold, due, synthetic, child_status, cause)
        assert guard.is_exit_in_profit() is gain, row
        assert guard._close_cause("EXTERNAL") == close_cause, row
    guard.child, guard._synthetic_parent = None, False
    guard.close_gain_fills, guard.close_qty_due = {}, D(0)

    # One losing fill is a loss for good, also where the stop never read as a gain, and also when
    # the ledger cannot be written. A rebuild and a restart both keep it, with the cause.
    guard.trigger_cause, guard.stop = "REVERSE_FLATTEN", D("1.00")
    assert guard._note_exit_fill("exit-0", SimpleNamespace(filled_avg_price=None)) is False
    with pytest.MonkeyPatch.context() as patch:

        def _locked_ledger() -> None:
            raise duckdb.IOException("ledger locked")

        patch.setattr(guard, "save", _locked_ledger)
        guard._note_exit_fill("exit-0", SimpleNamespace(filled_avg_price="0.99", filled_qty="4"))
    guard._note_exit_fill("exit-1", SimpleNamespace(filled_avg_price="1.05", filled_qty="6"))
    guard.close_qty_due = D(6)
    assert (guard.trigger_cause, guard.close_loss_seen) == ("REVERSE_FLATTEN", True)
    assert guard.close_gain_fills == {"exit-1": D(6)}
    guard.stop = D("1.01")
    assert guard.is_exit_in_profit() is False
    rebuilt = _guard(guard.lane, client_id=guard.client_id)
    execution._merge_guard_runtime_state(rebuilt, guard)
    for name in ("trigger_cause", "close_loss_seen", "close_gain_fills", "close_qty_due"):
        assert getattr(rebuilt, name) == getattr(guard, name), name
    restarted = _guard(guard.lane, client_id=guard.client_id)
    restarted._apply_reconcile_state_payload(guard._reconcile_state_payload())
    assert (restarted.trigger_cause, restarted.close_loss_seen) == ("REVERSE_FLATTEN", True)
    guard.triggered, guard.close_loss_seen, guard.trigger_cause = False, False, ""
    guard.close_gain_fills, guard.close_qty_due, guard.stop = {}, D(0), D("1.01")
    assert guard._reconcile_state_payload() is None

    # A row that is flat at a restart with no guard to ask, and one closed for a side flip, have
    # only what was saved on the row: a triggered exit or a saved loss is no gain.
    external = "NATIVE_STOP_OR_EXTERNAL_CLOSE"
    for n, (triggered, state, cause, verdict) in enumerate(
        (
            (False, None, external, None),
            (False, '{"trigger_cause":"FAST_SELL_GAIN_PROTECT"}', external, None),
            (False, '{"trigger_cause":"STOP_BREACH"}', "STOP_BREACH", "false"),
            (False, '{"close_loss_seen":true}', external, "false"),
            (True, None, external, "false"),
            (True, "not json", external, "false"),
            (True, '{"trigger_cause":"FAST_SELL_GAIN_PROTECT"}', "STOP_BREACH", "false"),
            (True, '{"trigger_cause":"REVERSE_FLATTEN"}', "REVERSE_FLATTEN", "false"),
        )
    ):
        for flipped in (False, True):
            cid = _guard(guard.lane, client_id=f"row-{n}-{flipped}").client_id
            with pf.open_bounded_duckdb(guard.lane.duckdb_path) as conn:
                conn.execute(
                    "UPDATE paper_entry_decisions SET exit_triggered=?, reconcile_reverse_state=? "
                    "WHERE client_order_id=?",
                    [triggered, state, cid],
                )
            if flipped:
                execution._close_flipped_lifecycle(
                    guard.lane, cid, "NVDA", "LONG", child=None, open_orders=[]
                )
            else:
                execution._close_flat_entry_decision(guard.lane, sym="NVDA", cid=cid, prev_map={})
            expected = "SIDE_FLIP_REBUILD" if flipped else cause
            assert _closed_row(guard.lane, cid)[::2] == (expected, verdict), (triggered, state)

    # An unusable adoption anchor falls back to the fill, and never raises. A usable one decides.
    for bad_anchor in bad_entries:
        guard.adoption_anchor_price = cast(Any, bad_anchor)
        assert guard._reference_entry_price() == D("1.00"), bad_anchor
        assert guard.is_exit_in_profit(D("1.01")) is True, bad_anchor
        assert guard.is_exit_in_profit(D("1.00")) is False, bad_anchor
    guard.adoption_anchor_price = D("0.90")
    assert guard._reference_entry_price() == D("0.90")

    # A confirmed deferred breach is saved, whatever the parent's average price has become.
    for n, bad_entry in enumerate((D("sNaN"), "sNaN", "bad", None)):
        sim, breached = _sim_guard(tmp_path / f"deferred{n}")
        breached.stop, breached.fast_sell_armed = D("101.00"), True
        breached._synthetic_parent = True
        breached.deferred_breach_stop_gone = True
        breached.deferred_breach_child_id = "owner-stop"
        breached.deferred_breach_price = D("99.00")
        breached.parent.filled_avg_price = bad_entry
        breached.last_exit_check = execution.time.monotonic()  # hold the exit ladder
        sim.set_price("NVDA", "102.00")
        breached.on_price(D("102.00"), "RTH")
        assert (breached.triggered, breached.trigger_cause) == (True, "STOP_BREACH"), bad_entry
        with pf.open_bounded_duckdb(breached.lane.duckdb_path, read_only=True) as conn:
            saved = conn.execute("SELECT exit_triggered FROM paper_entry_decisions").fetchall()
        assert saved == [(True,)], bad_entry


def test_unfilled_or_triggered_guards_are_excluded(tmp_path, flag_on):
    guard = _guard(_paper_lane(tmp_path))
    assert (
        guard._evaluate_adverse_below_entry_cut(
            D("99.50"), _ENTRY, eff_lock_tier=0, filled=D("0"), session="RTH"
        )
        is False
    )
    guard.triggered = True
    assert _evaluate(guard, D("99.50")) is False
    guard.triggered = False
    guard.parent.filled_avg_price = "0"
    assert (
        guard._evaluate_adverse_below_entry_cut(
            D("99.50"), _ENTRY, eff_lock_tier=0, filled=D("10"), session="RTH"
        )
        is False
    )


# ---------------------------------------------------------------------------
# Grace period, tolerance, NBBO corroboration, reset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_grace_period_under_5s_never_fires(tmp_path, flag_on, side):
    guard = _guard(_paper_lane(tmp_path), side=side, fill_age_secs=2.0)
    for _ in range(3):
        assert _evaluate(guard, _mirror("99.00", side)) is False  # 100 bps: sharp past grace
    assert guard.adverse_below_entry_ticks == 0
    guard.parent.filled_at = datetime.now(UTC) - timedelta(seconds=5.5)
    assert _evaluate(guard, _mirror("99.00", side)) is True


def test_grace_measured_from_print_exchange_time(tmp_path, flag_on):
    guard = _guard(_paper_lane(tmp_path), fill_age_secs=None)
    fill = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    guard.parent.filled_at = fill
    guard.last_trade_ts = fill + timedelta(seconds=4.999)
    assert _evaluate(guard, D("99.00")) is False
    guard.last_trade_ts = fill + timedelta(seconds=5)
    assert _evaluate(guard, D("99.00")) is True


@pytest.mark.parametrize("filled_at", [None, "2026-12-08T15:00:00Z", "naive"])
def test_unknown_fill_time_never_fires(tmp_path, flag_on, filled_at):
    guard = _guard(_paper_lane(tmp_path))
    guard.parent.filled_at = datetime(2026, 12, 8, 15, 0) if filled_at == "naive" else filled_at
    assert _evaluate(guard, D("99.00")) is False
    # A fill time after the print (clock disagreement) is not past the grace either.
    guard.parent.filled_at = datetime.now(UTC) + timedelta(seconds=60)
    assert _evaluate(guard, D("99.00")) is False


@pytest.mark.parametrize(
    ("session", "bid", "ask", "spread_bps", "expected"),
    [
        # RTH: 5 bps floor, 1.0x spread, 20 bps cap; 10 bps fallback.
        ("RTH", None, None, None, D("0.0010")),
        ("RTH", D("99.995"), D("100.005"), None, D("0.0005")),
        ("RTH", D("99.94"), D("100.06"), None, D("0.0012")),
        ("RTH", D("99.85"), D("100.15"), None, D("0.0020")),
        ("RTH", None, None, D("15"), D("0.0015")),
        ("RTH", None, None, D("5"), D("0.0010")),  # the guard default is not a measurement
        # Extended: 10 bps floor, 1.0x spread, 35 bps cap; 20 bps fallback.
        ("PRE_MARKET", None, None, None, D("0.0020")),
        ("AFTER_HOURS", D("99.99"), D("100.01"), None, D("0.0010")),
        ("OVERNIGHT", D("99.75"), D("100.25"), None, D("0.0035")),
        ("OVERNIGHT", D("99.875"), D("100.125"), None, D("0.0025")),
        ("AFTER_HOURS", None, None, D("60"), D("0.0035")),
    ],
)
def test_tolerance_clamp_and_fallback(tmp_path, session, bid, ask, spread_bps, expected):
    guard = _guard(_paper_lane(tmp_path))
    if spread_bps is not None:
        guard.spread_bps = spread_bps
    nbbo = (bid, ask) if bid is not None and ask is not None else None
    assert guard._early_below_entry_tolerance_pct(session, nbbo) == expected


def test_tolerance_never_exceeds_non_noise_trail_or_risk_cap(tmp_path):
    guard = _guard(_paper_lane(tmp_path))
    guard.non_noise_min_trail_pct = D("0.0003")
    assert guard._early_below_entry_tolerance_pct("RTH", None) == D("0.0003")
    assert guard._early_below_entry_tolerance_pct("OVERNIGHT", None) == D("0.0003")
    guard.non_noise_min_trail_pct = D("0.0500")
    tol = guard._early_below_entry_tolerance_pct("OVERNIGHT", (D("90"), D("110")))
    assert tol == D("0.0035") <= risk.MAX_STOP_LOSS_PCT


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_fresh_nbbo_contradicting_print_is_rejected(tmp_path, flag_on, side):
    guard = _guard(_paper_lane(tmp_path), side=side)
    # The book is still on the right side of entry: the adverse print is off-market.
    if side == "LONG":
        guard.note_nbbo_quote(D("100.01"), D("100.03"))
    else:
        guard.note_nbbo_quote(D("99.97"), D("99.99"))
    for _ in range(3):
        assert _evaluate(guard, _mirror("99.50", side)) is False
    assert guard.adverse_below_entry_ticks == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_fresh_nbbo_corroborating_print_fires(tmp_path, flag_on, side):
    guard = _guard(_paper_lane(tmp_path), side=side)
    if side == "LONG":
        guard.note_nbbo_quote(D("99.85"), D("99.87"))
    else:
        guard.note_nbbo_quote(D("100.13"), D("100.15"))
    # Spread 2 bps -> 5 bps floor; a 16 bps excursion is past 2x tolerance.
    assert _evaluate(guard, _mirror("99.84", side)) is True
    assert _candidate(guard)["tolerance_pct"] == D("0.0005")


def test_stale_nbbo_is_not_used(tmp_path, flag_on):
    guard = _guard(_paper_lane(tmp_path))
    guard.note_nbbo_quote(D("100.01"), D("100.03"), now_mono=execution.time.monotonic() - 10.0)
    assert guard._fresh_nbbo() is None
    assert _evaluate(guard, D("99.80")) is True  # fallback 10 bps, 20 bps = sharp failure
    # Exchange-time gap to the print over 5 s also makes the quote stale.
    fresh = _guard(_paper_lane(tmp_path / "b"))
    print_ts = datetime.now(UTC)
    fresh.last_trade_ts = print_ts
    fresh.note_nbbo_quote(D("100.01"), D("100.03"), quote_ts=print_ts - timedelta(seconds=6))
    assert fresh._fresh_nbbo() is None
    fresh.note_nbbo_quote(D("100.01"), D("100.03"), quote_ts=print_ts - timedelta(seconds=4))
    assert fresh._fresh_nbbo() == (D("100.01"), D("100.03"))


@pytest.mark.parametrize(("bid", "ask"), [("0", "1"), ("1.02", "1.01"), (None, "1"), ("x", "1")])
def test_invalid_nbbo_is_not_cached(tmp_path, bid, ask):
    guard = _guard(_paper_lane(tmp_path))
    assert guard.note_nbbo_quote(bid, ask) is False
    assert guard.nbbo_quote is None


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_recovery_inside_tolerance_resets_ticks(tmp_path, flag_on, side):
    guard = _guard(_paper_lane(tmp_path), side=side)
    assert _evaluate(guard, _mirror("99.88", side)) is False
    assert guard.adverse_below_entry_ticks == 1
    assert _evaluate(guard, _mirror("99.95", side)) is False  # inside 10 bps
    assert guard.adverse_below_entry_ticks == 0
    assert _evaluate(guard, _mirror("99.88", side)) is False
    assert guard.adverse_below_entry_ticks == 1
    assert _evaluate(guard, _mirror("100.30", side)) is False  # favourable
    assert guard.adverse_below_entry_ticks == 0


def test_rest_quote_mark_neither_confirms_nor_resets(tmp_path, flag_on):
    guard = _guard(_paper_lane(tmp_path))
    assert _evaluate(guard, D("99.88")) is False
    guard.last_price_source = "REST_QUOTE"
    assert _evaluate(guard, D("99.50")) is False
    assert _evaluate(guard, D("100.00")) is False
    assert guard.adverse_below_entry_ticks == 1
    guard.last_price_source = "STREAM"
    assert _evaluate(guard, D("99.88")) is True


# ---------------------------------------------------------------------------
# The three causal triggers, LONG and SHORT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_trigger_two_consecutive_adverse_prints(tmp_path, flag_on, side):
    guard = _guard(_paper_lane(tmp_path), side=side)
    assert _evaluate(guard, _mirror("99.88", side)) is False  # 12 bps: past 10, under 20
    assert _evaluate(guard, _mirror("99.89", side)) is True
    cand = _candidate(guard)
    assert cand["mode"] == _V1
    assert cand["entry_px"] == _ENTRY
    assert cand["adverse_pct"] == D("0.0011")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_trigger_one_print_with_opposing_macro_regime(tmp_path, flag_on, side):
    guard = _guard(_paper_lane(tmp_path), side=side)
    guard.adverse_macro_regime = 1 if side == "LONG" else -1  # with the position
    assert _evaluate(guard, _mirror("99.88", side)) is False
    guard.adverse_below_entry_ticks = 0
    guard.adverse_macro_regime = -1 if side == "LONG" else 1  # against the position
    assert _evaluate(guard, _mirror("99.88", side)) is True
    assert guard.adverse_below_entry_ticks == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_trigger_one_print_sharp_failure_at_twice_tolerance(tmp_path, flag_on, side):
    guard = _guard(_paper_lane(tmp_path), side=side)
    assert _evaluate(guard, _mirror("99.81", side)) is False  # 19 bps < 2 x 10 bps
    guard.adverse_below_entry_ticks = 0
    assert _evaluate(guard, _mirror("99.80", side)) is True  # 20 bps == 2 x 10 bps
    assert guard.adverse_below_entry_ticks == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_extended_hours_uses_wider_tolerance(tmp_path, flag_on, side):
    guard = _guard(_paper_lane(tmp_path), side=side)
    assert _evaluate(guard, _mirror("99.85", side), "OVERNIGHT") is False  # 15 bps < 20
    assert guard.adverse_below_entry_ticks == 0
    assert _evaluate(guard, _mirror("99.60", side), "OVERNIGHT") is True  # 40 bps = 2 x 20


# ---------------------------------------------------------------------------
# Through on_price: precedence, latch, attribution, cooldown, persistence
# ---------------------------------------------------------------------------


def _sim_guard(tmp_path: Path, side: _Side = "LONG") -> tuple[FaultInjectingAlpacaSim, Any]:
    sim = FaultInjectingAlpacaSim(session="RTH", auto_fill=True)
    sim.open_position("NVDA", 10 if side == "LONG" else -10, str(_ENTRY))
    sim.set_price("NVDA", str(_ENTRY))
    lane = _paper_lane(tmp_path, sim)
    return sim, _guard(lane, side=side)


def _closed_row(lane: pf.AlpacaPaperLane, client_id: str) -> tuple[Any, ...]:
    """``(close cause, active stop, "false" when the close is on record as no gain)``."""
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        row = conn.execute(
            "SELECT close_cause, active_stop, json_extract_string("
            "try_cast(reconcile_reverse_state AS JSON), '$.exit_in_profit') "
            "FROM paper_entry_decisions WHERE client_order_id=? AND closed_at IS NOT NULL",
            [client_id],
        ).fetchone()
    assert row is not None, client_id
    return row


def _locked_guard(
    farm: Any,
    sim: FaultInjectingAlpacaSim,
    symbol: str,
    side: _Side,
    *,
    stop: str = "101.00",
    decision: str = "100.00",
) -> Any:
    """A $100.00 entry the harness sent, filled, its native stop ratcheted to ``stop``."""
    lane = farm.lanes["ALPACA_PA1"]
    client_id = f"auto-{symbol.lower()}"
    long = side == "LONG"
    sim.set_price(symbol, "100.00")
    entry = sim.submit_order(
        LimitOrderRequest(
            symbol=symbol,
            qty=10,
            side=OrderSide.BUY if long else OrderSide.SELL,
            limit_price=100.0,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_id,
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=float(_mirror("98.00", side))),
        )
    )
    sim.fill(entry.id, "100.00")
    sim.set_price(symbol, _mirror("103.00", side))
    guard = _guard(lane, side=side, symbol=symbol, client_id=client_id)
    guard.parent.id = entry.id
    guard.fetch()
    guard.stop, guard.lock_tier, guard.fast_sell_armed = _mirror(stop, side), 1, True
    sim.replace_order_by_id(
        guard.child.id, execution.ReplaceOrderRequest(stop_price=float(guard.stop))
    )
    sim.complete_replace()
    guard.fetch()
    assert (guard.child.status.value, D(str(guard.child.stop_price))) == ("new", guard.stop)
    guard.peak_favorable_px = _mirror("103.00", side)
    with pf.open_bounded_duckdb(lane.duckdb_path) as conn:
        conn.execute(
            "UPDATE paper_entry_decisions SET decision_price=?, initial_stop=?, active_stop=?, "
            "natr_pct=0.02, entry_qty=10 WHERE client_order_id=?",
            [_mirror(decision, side), guard.initial, guard.stop, client_id],
        )
    return guard


def _tick(guard: Any, sim: FaultInjectingAlpacaSim, px: str, *, ladder: bool = True) -> None:
    price = _mirror(px, guard.side)
    sim.set_price(guard.symbol, price)
    guard.last_exit_check = 0.0 if ladder else execution.time.monotonic()
    guard.on_price(price, "RTH")


def _reenter_after_restart(
    root: Path, ages: dict[str, int], side: _Side
) -> tuple[set[str], set[str]]:
    """Restart ``run_execution`` on the ledger under ``root``: (symbols refused, symbols entered).

    Each symbol prints once, ``ages[symbol]`` seconds after its close. No in-memory cooldown
    survives the restart, so the durable gate alone decides.
    """
    symbols = list(ages)
    broker = _FakePaperBroker(etb_symbols=set(symbols))
    farm, _ = _make_farm(root, pa1=broker)
    ledger = farm.lanes["ALPACA_PA1"].duckdb_path
    now = datetime.now(UTC).isoformat()
    (root / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "macro_regime": {"regime": 1 if side == "LONG" else -1},
                "entries": [
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": symbol,
                        "side": "BUY" if side == "LONG" else "SELL",
                        "session": "RTH",
                        "bar_close_utc": now,
                        "last_price": 100.00,
                        "prior_close": 99.00 if side == "LONG" else 101.00,
                        "natr_pct": 0.035,
                        "rvol_normalized": 4.0,
                        "peak_confirmed": side == "SHORT",
                        "extreme_mover_eligible": True,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "borrow_source": "alpaca_paper_asset",
                    }
                    for symbol in symbols
                ],
            }
        ),
        encoding="utf-8",
    )
    stop, subscribed = threading.Event(), threading.Event()
    blocked: set[str] = set()

    def blocks() -> int:
        return sum(lane.counters.get("reentry_cooldown_blocks", 0) for lane in farm.lanes.values())

    class _Stream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed, self.callback = feed, cast(Any, None)

        def subscribe_trades(self, callback: Any, *names: str) -> None:
            self.callback = callback
            if self.feed == DataFeed.SIP and set(symbols) <= set(names):
                subscribed.set()

        def unsubscribe_trades(self, *_names: str) -> None:
            return None

        def run(self) -> None:
            if self.feed == DataFeed.SIP:
                try:
                    assert subscribed.wait(10)
                    for symbol in symbols:
                        with pf.open_bounded_duckdb(ledger) as conn:
                            conn.execute(
                                "UPDATE paper_entry_decisions SET closed_at=current_timestamp "
                                "- to_seconds(?) WHERE symbol=? AND closed_at IS NOT NULL",
                                [ages[symbol], symbol],
                            )
                        before = blocks()
                        trade = SimpleNamespace(
                            symbol=symbol, price=100.00, timestamp=datetime.now(UTC)
                        )
                        asyncio.run(self.callback(trade))
                        if blocks() > before:
                            blocked.add(symbol)
                finally:
                    stop.set()
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()

    data = _FakeDataClient(dict.fromkeys(symbols, (99.98, 100.02)))
    root_log = logging.getLogger()
    log_state = (list(root_log.handlers), root_log.level)
    with pytest.MonkeyPatch.context() as patch:
        # The run's own log file would stay open on the root logger, and raise its level.
        patch.setattr(execution, "_configure_execution_file_logging", lambda _path: None)
        patch.setattr(execution, "verify_paper_environment", lambda: None)
        patch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
        patch.setattr(execution, "PaperFarmCoordinator", lambda _d: farm)
        patch.setattr(execution, "StockDataStream", _Stream)
        patch.setattr(
            execution.ExtremeMoverScanner,
            "from_env",
            lambda *_a, **_kw: SimpleNamespace(data_client=data),
        )
        patch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "RTH")
        execution.run_execution(root, stop=stop)
    assert (list(root_log.handlers), root_log.level) == log_state
    return blocked, {str(req.symbol) for req in broker.submitted_requests}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_on_price_latches_v1_cut_with_attribution_and_loser_cooldown(
    tmp_path, flag_on, monkeypatch, side
):
    sim, guard = _sim_guard(tmp_path, side)
    lane = guard.lane
    # Hold the exit ladder for this tick: the latch itself must not touch any broker order.
    guard.last_exit_check = execution.time.monotonic()
    before = len(sim.call_log)
    px = _mirror("99.88", side)
    sim.set_price("NVDA", str(px))
    guard.on_price(px, "RTH")
    assert guard.triggered is False
    px2 = _mirror("99.87", side)
    sim.set_price("NVDA", str(px2))
    now = datetime.now(UTC)
    guard.on_price(px2, "RTH")
    assert guard.triggered is True
    assert guard.trigger_cause == "ADVERSE_BELOW_ENTRY_CUT"
    assert guard.adverse_below_entry_cut is True
    assert sim.calls(kind="mutating")[before:] == []  # no cancel before _run_exit_ladder
    assert guard.adverse_cut_mode == _V1
    assert guard.adverse_cut_tolerance_bps == D("10.0000")
    assert guard.adverse_cut_entry_px == _ENTRY
    assert guard.adverse_cut_trigger_px == px2
    assert guard.adverse_cut_excursion_bps == D("13.0000")
    assert guard.adverse_cut_elapsed_secs is not None
    assert guard.adverse_cut_elapsed_secs >= execution.EARLY_BELOW_ENTRY_GRACE_SECS
    assert lane.counters["adverse_below_entry_cuts"] == 1
    assert lane.counters["early_below_entry_v1_cuts"] == 1
    # Never counted as a profitable exit: the strict loser cooldown (>= 30 s) applies.
    assert guard.is_exit_in_profit(px2) is False
    assert guard.reentry_eligible_after_utc is not None
    cooldown = datetime.fromisoformat(guard.reentry_eligible_after_utc) - now
    assert cooldown >= timedelta(seconds=29)
    assert execution._lane_reentry_cooldown_secs(lane, exit_in_profit=False) >= 30.0
    assert guard.is_rapid_reentry_ready(now + timedelta(seconds=8)) is False
    # Status snapshot (paper_farm_execution_status.json) carries the attribution.
    snap = guard.to_position_snapshot("RTH")
    assert snap["adverse_below_entry_cut"] is True
    assert snap["adverse_cut_mode"] == _V1
    assert snap["adverse_cut_tolerance_bps"] == 10.0
    assert snap["adverse_cut_entry_px"] == 100.0
    assert snap["adverse_cut_trigger_px"] == float(px2)
    assert snap["adverse_cut_excursion_bps"] == 13.0
    assert snap["adverse_cut_elapsed_secs"] >= 5.0
    # paper_entry_decisions row carries it too.
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        row = conn.execute(
            "SELECT exit_triggered, adverse_cut_mode, adverse_cut_tolerance_bps, "
            "adverse_cut_entry_px, adverse_cut_trigger_px, adverse_cut_excursion_bps, "
            "adverse_cut_elapsed_secs FROM paper_entry_decisions WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone()
    assert row[0] is True
    assert row[1] == _V1
    assert row[2] == D("10")
    assert row[3] == _ENTRY
    assert row[4] == px2
    assert row[5] == D("13")
    assert row[6] >= D("5")
    # The next tick exits through the one existing ``_run_exit_ladder`` path (no parallel exit).
    ladder_calls: list[dict[str, Any]] = []

    def _record_ladder(price: Decimal, session: str, **kwargs: Any) -> None:
        ladder_calls.append({"price": price, "session": session, **kwargs})

    monkeypatch.setattr(guard, "_run_exit_ladder", _record_ladder)
    guard.last_exit_check = 0.0
    guard.on_price(px2, "RTH")
    assert len(ladder_calls) == 1
    assert ladder_calls[0]["price"] == px2
    assert ladder_calls[0]["session"] == "RTH"
    assert guard.trigger_cause == "ADVERSE_BELOW_ENTRY_CUT"
    assert lane.counters["early_below_entry_v1_cuts"] == 1  # latched once, not re-counted


def test_stop_breach_keeps_precedence_over_early_cut(tmp_path, flag_on):
    sim, guard = _sim_guard(tmp_path)
    guard.stop = D("99.90")  # a tightened protective stop the print crosses
    guard.last_exit_check = execution.time.monotonic()
    sim.set_price("NVDA", "99.70")
    guard.on_price(D("99.70"), "RTH")  # 30 bps: also a V1 sharp failure
    assert guard.triggered is True
    assert guard.trigger_cause == "STOP_BREACH"
    assert guard.adverse_below_entry_cut is False
    assert guard.adverse_cut_mode is None
    assert guard.lane.counters.get("early_below_entry_v1_cuts", 0) == 0
    assert guard.to_position_snapshot("RTH")["adverse_cut_mode"] is None

    # A stop that had locked a gain never makes a winner of a losing close, neither at the flat
    # reconcile nor, after a restart, in the durable gate (ADR-0039). Real closes on the
    # simulator, in LONG prices around the 100.00 entry; SHORT is their reflection through it:
    # (symbol, prints, who sold, fills, how the close was seen, close cause, seconds to re-entry).
    #
    # Fills: "9@99.00" sells nine shares, which a tick then reads on the working order; "cancel"
    # ends that order and a tick sends the next; a bare price sells what is left. Seen by: a
    # "tick" of the ladder, a "rebuild" or a "restart" (reads the stop leg, never the exit
    # order), a restart while the exit is "working" and then a rebuild, the guard's own "direct"
    # close, or "unread".
    sides: tuple[_Side, ...] = ("LONG", "SHORT")
    fast, breach = "FAST_SELL_GAIN_PROTECT", "STOP_BREACH"
    external, reverse = "NATIVE_STOP_OR_EXTERNAL_CLOSE", "REVERSE_FLATTEN"
    closes: tuple[tuple[str, tuple[str, ...], str, str, str, str, int], ...] = (
        ("NVDA", ("99.00",), "ladder", "99.00", "tick", breach, 30),  # gap below entry
        ("AMD", ("100.50",), "ladder", "99.00", "tick", breach, 30),  # the exit order slipped
        ("MU", ("100.50", "99.50"), "ladder", "99.40", "rebuild", breach, 30),  # sent at a loss
        # Sent at a gain, and the close is seen before the whole fill is.
        ("QCOM", ("100.50",), "ladder", "99.00", "rebuild", breach, 30),
        ("TXN", ("100.50",), "ladder", "9@99.00 100.90", "rebuild", breach, 30),
        ("AMAT", ("100.50",), "ladder", "5@100.40 99.00", "rebuild", breach, 30),
        ("LRCX", ("100.50",), "ladder", "100.40", "rebuild", breach, 30),  # a gain, never read
        # A restart keeps the losing trigger, or knows that the exit is unresolved.
        ("PANW", ("99.00",), "ladder", "99.00", "restart", breach, 30),
        ("CRWD", ("100.50",), "ladder", "99.00", "restart", breach, 30),
        ("SNOW", ("99.00",), "ladder", "99.00", "working", breach, 30),
        ("ADBE", ("100.50", "99.50"), "ladder", "100.40", "working", breach, 30),
        ("NOW", ("100.50",), "ladder", "9@99.00 100.90", "working", breach, 30),
        # The stop is a gain against the decision price only: the entry filled worse.
        ("DELL", ("100.50",), "reverse", "99.90", "tick", reverse, 30),
        ("HPE", ("100.50",), "reverse", "99.90", "rebuild", reverse, 30),
        ("TSLA", ("100.50",), "stop", "99.00", "rebuild", breach, 30),  # the stop slipped
        ("AAPL", ("99.00",), "stop", "99.00", "rebuild", breach, 30),
        ("SMCI", ("100.50",), "stop", "99.00", "direct", breach, 30),
        ("NFLX", ("99.00", "100.50"), "stop", "99.00", "unread", breach, 30),
        ("MSFT", (), "stop", "99.00", "restart", breach, 30),
        ("META", (), "stop", "100.00", "restart", breach, 30),  # break-even is no gain
        # Ordinary winners: a losing print that the fills corrected, or no print at all.
        ("GOOGL", ("99.00",), "stop", "100.80", "rebuild", external, 10),
        ("PLTR", ("99.00",), "stop", "100.80", "direct", external, 10),
        ("ORCL", (), "stop", "100.80", "restart", external, 10),
        ("MRVL", ("99.00",), "ladder", "100.40", "tick", external, 10),
        # Fast winners.
        ("AVGO", ("100.50",), "stop", "100.80", "rebuild", fast, 5),
        ("COIN", ("100.50",), "stop", "100.80", "restart", fast, 5),
        ("INTC", ("100.50",), "ladder", "100.40", "tick", fast, 5),
        ("UBER", ("100.50",), "ladder", "6@100.40 cancel 100.30", "tick", fast, 5),
    )
    for side in sides:
        root = tmp_path / side.lower()
        sim = FaultInjectingAlpacaSim(session="RTH", auto_fill=False)
        farm, _ = _make_farm(root, pa1=cast(Any, sim))
        lane = farm.lanes["ALPACA_PA1"]
        flat: dict[str, dict[str, Any]] = {account: {} for account in farm.lanes}
        for symbol, prints, seller, fills, seen, cause, secs in closes:
            row = (side, symbol)
            stop_px, decision = ("100.00", "99.98") if seller == "reverse" else ("101.00", "100.00")
            guard = _locked_guard(farm, sim, symbol, side, stop=stop_px, decision=decision)
            order_id = guard.child.id
            if seller != "stop":
                sim.external_cancel(order_id)  # no native stop: the supervisor sells
                guard.fetch()
            if seller == "reverse":
                guard.peak_favorable_px = _mirror("100.50", side)  # no giveback: no gain protect
                guard._set_reverse_flatten()
            for n, px in enumerate(prints, start=1):
                _tick(guard, sim, px, ladder=n == len(prints))  # one ladder run, on the last print
            assert guard.triggered is (seller != "stop"), row
            if seen == "working":
                held = {**flat, "ALPACA_PA1": {symbol: sim.get_open_position(symbol)}}
                cause_before = guard.trigger_cause
                guard = execution.restore_guards(farm, held)[symbol]
                assert (guard.triggered, guard.trigger_cause) == (True, cause_before), row
            for step in fills.split():
                if seller != "stop":
                    (order_id,) = (o.id for o in sim.get_orders() if o.symbol == symbol)
                qty, _, px = step.rpartition("@")
                if step == "cancel":
                    sim.external_cancel(order_id)
                elif qty:
                    sim.fill_partial(order_id, qty, _mirror(px, side))
                else:
                    sim.fill(order_id, _mirror(px, side))
                    break
                _tick(guard, sim, "100.50")
                # What the working order has sold at a loss is kept at once.
                assert guard.close_loss_seen is (qty != "" and D(px) < _ENTRY), row
            if seen == "tick":
                _tick(guard, sim, "99.00" if secs == 30 else "100.50")
                assert guard.lifecycle_closed is True, row
            elif seen == "direct":
                guard.fetch()
                guard._end_lifecycle_when_flat()
                assert guard.lifecycle_closed is True, row
            elif seen == "unread":
                guard.child = None  # the stop is gone by ID
                execution._close_flat_entry_decision(
                    lane, sym=symbol, cid=guard.client_id, prev_map={symbol: guard}
                )
            else:
                existing = None if seen == "restart" else {symbol: guard}
                assert execution.restore_guards(farm, flat, existing_guards=existing) == {}, row
            verdict = "false" if secs == 30 else None
            assert _closed_row(lane, guard.client_id) == (cause, _mirror(stop_px, side), verdict), (
                row
            )
            # The supervisor hands the guards it had before the rebuild straight to the
            # reconcile. One whose stop leg still reads as working there gets no cooldown in
            # memory: the ledger alone holds it, like every close seen at a restart.
            cooldowns: dict[str, execution.RapidReentryCooldown] = {}
            now = datetime.now(UTC)
            execution.reconcile_closed_guards_for_reverse_and_reentry(
                farm,
                prev_guards={} if seen == "restart" else {symbol: guard},
                active_guards={},
                positions=flat,
                pending_reverses={},
                reentry_cooldowns=cooldowns,
                session="RTH",
                now_utc=now,
            )
            ledger_only = seen == "restart" or (seller, seen) == ("stop", "rebuild")
            assert {
                sym: (cd.cooldown_remaining_secs(now), cd.exit_in_profit, cd.fast_sell_exit)
                for sym, cd in cooldowns.items()
            } == ({} if ledger_only else {symbol: (secs, secs < 30, secs == 5)}), row
        with pf.open_bounded_duckdb(lane.duckdb_path) as conn:
            # A row closed before the verdict was kept: its cause alone still refuses it.
            conn.execute(
                "UPDATE paper_entry_decisions SET reconcile_reverse_state=NULL WHERE symbol='NVDA'"
            )
        # At 7 s a fast winner (5 s) is let in and an ordinary one (10 s) is not; at 12 s both
        # are, and no loser (30 s) is.
        ages = {symbol: 7 if secs == 5 or symbol == "ORCL" else 12 for symbol, *_, secs in closes}
        refused = {symbol for symbol, *_, secs in closes if ages[symbol] < secs}
        assert _reenter_after_restart(root, ages, side) == (refused, set(ages) - refused), side


def test_legacy_cut_records_legacy_mode_through_on_price(tmp_path, monkeypatch):
    monkeypatch.delenv(_FLAG, raising=False)
    sim, guard = _sim_guard(tmp_path)
    guard.last_exit_check = execution.time.monotonic()
    guard.adverse_macro_regime = -1
    nn = guard.non_noise_min_trail_pct
    px = (_ENTRY * (D("1") - nn) - D("0.01")).quantize(D("0.01"))
    assert px > guard.stop
    sim.set_price("NVDA", str(px))
    guard.on_price(px, "RTH")
    assert guard.trigger_cause == "ADVERSE_BELOW_ENTRY_CUT"
    assert guard.adverse_cut_mode == _LEGACY
    assert guard.adverse_cut_tolerance_bps == (nn * 10000).quantize(D("0.0001"))
    assert guard.adverse_cut_entry_px == _ENTRY
    assert guard.lane.counters.get("early_below_entry_v1_cuts", 0) == 0


def test_no_cut_leaves_attribution_null_in_ledger(tmp_path, flag_on):
    sim, guard = _sim_guard(tmp_path)
    sim.set_price("NVDA", "100.10")
    guard.on_price(D("100.10"), "RTH")
    guard.save()
    assert guard.triggered is False
    assert all(v is None for v in guard.adverse_cut_attribution().values())
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as conn:
        row = conn.execute(
            "SELECT adverse_cut_mode, adverse_cut_excursion_bps FROM paper_entry_decisions "
            "WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone()
    assert row == (None, None)


def test_guard_rebuild_carries_attribution_and_nbbo(tmp_path, flag_on):
    lane = _paper_lane(tmp_path)
    prev = _guard(lane)
    prev.note_nbbo_quote(D("99.98"), D("100.02"))
    assert _evaluate(prev, D("99.80")) is True
    prev.triggered = True
    prev.trigger_cause = "ADVERSE_BELOW_ENTRY_CUT"
    prev.adverse_below_entry_cut = True
    prev._latch_adverse_cut_attribution(D("99.80"))
    rebuilt = _guard(lane, client_id=prev.client_id)
    merged = execution._merge_guard_runtime_state(rebuilt, prev)
    assert merged.adverse_cut_attribution() == prev.adverse_cut_attribution()
    assert merged.adverse_cut_mode == _V1
    assert merged.nbbo_quote == prev.nbbo_quote


def test_entry_decisions_migration_is_idempotent_and_backward_compatible(tmp_path):
    db_path = tmp_path / "legacy.duckdb"
    with pf.open_bounded_duckdb(db_path) as conn:
        conn.execute(
            "CREATE TABLE paper_entry_decisions (client_order_id VARCHAR PRIMARY KEY, "
            "symbol VARCHAR, side VARCHAR, decision_price DECIMAL(18,6), "
            "arrival_price DECIMAL(18,6), session VARCHAR, origin VARCHAR, "
            "annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "initial_stop DECIMAL(18,6), natr_pct DECIMAL(18,8), closed_at TIMESTAMPTZ, "
            "active_stop DECIMAL(18,6), exit_triggered BOOLEAN DEFAULT false, "
            "decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        conn.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol) VALUES ('old', 'NVDA')"
        )
        pf._ensure_entry_decisions_table(conn)
        pf._ensure_entry_decisions_table(conn)
        cols = {r[0] for r in conn.execute("DESCRIBE paper_entry_decisions").fetchall()}
        row = conn.execute(
            "SELECT adverse_cut_mode, adverse_cut_elapsed_secs FROM paper_entry_decisions"
        ).fetchone()
    assert {
        "adverse_cut_mode",
        "adverse_cut_tolerance_bps",
        "adverse_cut_entry_px",
        "adverse_cut_trigger_px",
        "adverse_cut_excursion_bps",
        "adverse_cut_elapsed_secs",
    } <= cols
    assert row == (None, None)


def test_risk_py_is_byte_identical():
    path = Path(execution.__file__).resolve().parents[1] / "risk.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == _RISK_PY_SHA256
