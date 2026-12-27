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

import hashlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from uuid import uuid4

import pytest
from tests.alpaca_sim import FaultInjectingAlpacaSim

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
            for bad_entry in (None, "NaN", "Infinity", "0", "-1.00"):
                guard.parent.filled_avg_price = bad_entry
                assert guard.is_exit_in_profit(price) is False, (*row, bad_entry)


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
