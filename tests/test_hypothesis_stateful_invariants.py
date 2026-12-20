"""Stateful Hypothesis invariant tests for immutable risk, pool ledger, and pre-gate boundaries.

Exercises real production modules (zero mocks) via ``hypothesis.stateful.RuleBasedStateMachine``:
1. ``ImmutableRiskKernelStateMachine``: Rule-612 quantization, <= 2% capped stops, integer risk
   sizing, and immutable ``src/tier0_sota/risk.py`` SHA-256.
2. ``BankedApiPoolLedgerStateMachine``: ``PoolLedger`` reservation/settlement/release/adjustment
   conservation, fail-closed ``min($20/day, monthly_cap)`` caps, and 80% soft-alert telemetry.
3. ``DetPreGateAndTvAlertStateMachine``: ``DetPreGate`` + ``TvAlertV1`` / ``tv.bridge`` checks
   across sealed holdout UTC & ``America/New_York`` timestamps, forbidden live ports, stop
   distances, and immutable ``order_eligible=False`` / ``semi_auto_confirmed=False`` flags.
"""

from __future__ import annotations

import hashlib
import tempfile
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from evals.banked_api_pool_ledger import (
    BANKED_API_POOL_DAILY_CAP_USD,
    POOL_SOFT_ALERT_RATIO,
    PoolLedger,
    PoolLedgerCapExceededError,
    PoolLedgerError,
    Reservation,
    compute_pool_rotation_telemetry,
    resolve_pool_daily_cap_usd,
)
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule
from pydantic import ValidationError

from tier0_sota.live.alert_pregate import (
    ALLOWED_PAPER_LANE,
    ALLOWED_PAPER_PORT,
    FORBIDDEN_LIVE_PORTS,
    PREWALL_MAX_UTC,
    PROSPECTIVE_PAPER_START_UTC,
    AlertTelemetryPacketV3,
    DetPreGate,
    PreGateDecision,
    PreGateMode,
    is_sealed_holdout_timestamp,
)
from tier0_sota.risk import (
    MAX_STOP_LOSS_BPS,
    MAX_STOP_LOSS_PCT,
    SUB_DOLLAR_THRESHOLD,
    TICK_DOLLAR,
    TICK_SUB_DOLLAR,
    Side,
    compute_capped_stop_price,
    quantize_rule_612,
    size_position_by_risk,
    tick_size_for,
)
from tier0_sota.tv.bridge import (
    FORBIDDEN_LIVE_PORTS as TV_FORBIDDEN_LIVE_PORTS,
)
from tier0_sota.tv.bridge import (
    TvAlertV1,
    refuse_live_endpoints,
    validate_tv_alert_payload,
)

_RISK_PY_PATH = Path(__file__).resolve().parents[1] / "src" / "tier0_sota" / "risk.py"
_EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_NY_TZ = ZoneInfo("America/New_York")
_ALL_FORBIDDEN_PORTS = (4001, 7496, 8796, 8798, 9223)
_STATEFUL_SETTINGS = settings(max_examples=40, stateful_step_count=15, deadline=None)

_BOUNDARY_DATETIMES_UTC: tuple[datetime, ...] = (
    # Valid pre-wall PIT timestamps (<= 2026-10-01T23:59:59.999999Z).
    datetime(2026, 9, 15, 14, 30, 0, tzinfo=UTC),
    datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC),
    # Sealed holdout Oct 2-15, 2026 in UTC and America/New_York boundary instants.
    datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC),
    datetime(2026, 10, 2, 3, 59, 59, tzinfo=UTC),  # 2026-10-01 23:59:59 EDT (UTC is Oct 2)
    datetime(2026, 10, 5, 13, 30, 0, tzinfo=UTC),
    datetime(2026, 10, 15, 23, 59, 59, tzinfo=UTC),
    datetime(2026, 10, 16, 3, 59, 59, tzinfo=UTC),  # 2026-10-15 23:59:59 EDT (ET is still Oct 15)
    # First instant outside sealed holdout in both UTC and EDT.
    datetime(2026, 10, 16, 4, 0, 0, tzinfo=UTC),
    # Post-holdout gap (rejected by both prewall_pit and prospective_paper).
    datetime(2026, 10, 20, 14, 0, 0, tzinfo=UTC),
    datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC),
    # Valid prospective paper timestamps (>= 2026-12-01T00:00:00Z).
    datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2026, 12, 18, 14, 30, 0, tzinfo=UTC),
)


def _valid_pregate_payload(ts_utc: datetime, *, use_ny_tz: bool) -> dict[str, Any]:
    rendered_ts = ts_utc.astimezone(_NY_TZ).isoformat() if use_ny_tz else ts_utc.isoformat()
    return {
        "schema": "tier0.alert-after-perf-h128.v3",
        "case_id": "W88-STATEFUL-CASE",
        "symbol": "NVDA",
        "filed_at_utc": rendered_ts,
        "bar_ts_utc": rendered_ts,
        "session_bucket": "RTH_CORE",
        "trigger_family": "EARLY_EP_MOMENTUM_BURST",
        "lane": ALLOWED_PAPER_LANE,
        "xs_pct_rank_1m": 0.72,
        "xs_rank_jump_3m": 0.15,
        "xs_rank_jump": 0.15,
        "xs_pct_rank_sec": 0.68,
        "rvol_at_time": 2.4,
        "vwap_dist_atr": 0.8,
        "spread_bps": 4.5,
        "sec_flag": "NONE",
        "halt_proximity_flag": False,
        "day_event_crowding_count": 1,
        "barstate_isconfirmed": True,
        "alert_age_sec": 5.0,
        "clock_skew_sec": 0.2,
        "coverage_manifest_readable": True,
        "port": ALLOWED_PAPER_PORT,
        "daily_change_pct": 0.04,
        "ret_from_open_pct": 0.02,
        "upper_wick_frac": 0.18,
        "rule612_risk_pct": "1.25",
        "daily_dd_pct": "-0.40",
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "order_eligible": False,
    }


def _valid_tv_alert_payload(
    *, side: str, trigger_price: Decimal, stop_price: Decimal
) -> dict[str, Any]:
    return {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": "NVDA",
        "ts_utc_ms": 1_792_098_000_000,
        "bar_confirmed": True,
        "side": side,
        "qty": 1,
        "venue": "IBKR",
        "session": "PRE_MARKET",
        "order_type": "STOP_LIMIT",
        "trigger_price": str(trigger_price),
        "stop_price": str(stop_price),
        "limit_collar_bps": 35.0,
        "trailing_schedule": "tight_near_lossless",
        "natr_pct": "0.012",
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
        "macro_regime": 1,
        "rvol": 3.4,
        "is_leveraged_or_inverse": False,
        "data_source": "tradingview_pine_v6",
    }


class ImmutableRiskKernelStateMachine(RuleBasedStateMachine):
    """Stateful fuzzer over real ``tier0_sota.risk`` invariants and file immutability."""

    def __init__(self) -> None:
        super().__init__()
        self.quantized_checks: list[tuple[Decimal, Decimal, Decimal]] = []
        self.stop_size_checks: list[
            tuple[Decimal, Decimal, Side, Decimal, int, Decimal, Decimal, Decimal]
        ] = []

    @rule(
        price_ticks=st.integers(min_value=500, max_value=9999),
        side=st.sampled_from(["LONG", "SHORT"]),
        is_stop=st.booleans(),
    )
    def quantize_sub_dollar(self, price_ticks: int, side: Side, is_stop: bool) -> None:
        price = Decimal(price_ticks) / Decimal("10000")
        tick = tick_size_for(price)
        assert tick == TICK_SUB_DOLLAR
        quantized = quantize_rule_612(price, side=side, is_stop=is_stop)
        assert quantized == price
        self.quantized_checks.append((price, tick, quantized))

    @rule(
        price_cents=st.integers(min_value=100, max_value=1_000_000),
        extra_ticks=st.integers(min_value=0, max_value=99),
        side=st.sampled_from(["LONG", "SHORT"]),
        is_stop=st.booleans(),
    )
    def quantize_dollar(
        self, price_cents: int, extra_ticks: int, side: Side, is_stop: bool
    ) -> None:
        # Stay within [$1.00, $10000.00].
        capped_extra = 0 if price_cents == 1_000_000 else extra_ticks
        price = Decimal(price_cents * 100 + capped_extra) / Decimal("10000")
        tick = tick_size_for(price)
        assert tick == TICK_DOLLAR
        quantized = quantize_rule_612(price, side=side, is_stop=is_stop)
        round_up = (side == "LONG" and is_stop) or (side == "SHORT" and not is_stop)
        expected = price.quantize(TICK_DOLLAR, rounding=ROUND_CEILING if round_up else ROUND_FLOOR)
        assert quantized == expected
        self.quantized_checks.append((price, tick, quantized))

    @rule(
        is_sub_dollar=st.booleans(),
        sub_ticks=st.integers(min_value=500, max_value=9999),
        dollar_cents=st.integers(min_value=100, max_value=1_000_000),
        side=st.sampled_from(["LONG", "SHORT"]),
        cap_bps=st.integers(min_value=1, max_value=MAX_STOP_LOSS_BPS),
        equity_dollars=st.integers(min_value=1_000, max_value=1_000_000),
        risk_bps=st.integers(min_value=1, max_value=200),
        notional_bps=st.integers(min_value=100, max_value=10_000),
    )
    def compute_stop_and_size(
        self,
        is_sub_dollar: bool,
        sub_ticks: int,
        dollar_cents: int,
        side: Side,
        cap_bps: int,
        equity_dollars: int,
        risk_bps: int,
        notional_bps: int,
    ) -> None:
        entry = (
            Decimal(sub_ticks) / Decimal("10000")
            if is_sub_dollar
            else Decimal(dollar_cents) / Decimal("100")
        )
        cap = Decimal(cap_bps) / Decimal("10000")
        equity = Decimal(equity_dollars)
        risk_pct = Decimal(risk_bps) / Decimal("10000")
        notional_pct = Decimal(notional_bps) / Decimal("10000")

        try:
            stop = compute_capped_stop_price(entry, side, max_loss_pct=cap)
        except ValueError as exc:
            # Near $1.00 with a tiny cap_bps (e.g. $1.01 with 1 bps), no Rule-612 tick can fit.
            assert "No feasible" in str(exc) or "Cannot place" in str(exc)
            return

        qty = size_position_by_risk(
            equity=equity,
            entry_price=entry,
            stop_price=stop,
            risk_per_trade_pct=risk_pct,
            max_notional_pct=notional_pct,
        )
        self.stop_size_checks.append((entry, stop, side, cap, qty, equity, risk_pct, notional_pct))

    @rule(
        excess_bps=st.integers(min_value=MAX_STOP_LOSS_BPS + 1, max_value=1000),
        side=st.sampled_from(["LONG", "SHORT"]),
    )
    def reject_excessive_cap(self, excess_bps: int, side: Side) -> None:
        with pytest.raises(ValueError, match="violates hard Tier-0 cap"):
            compute_capped_stop_price(
                Decimal("100.00"), side, max_loss_pct=Decimal(excess_bps) / Decimal("10000")
            )

    @invariant()
    def risk_invariants_and_sha256_hold(self) -> None:
        digest = hashlib.sha256(_RISK_PY_PATH.read_bytes()).hexdigest()
        assert digest == _EXPECTED_RISK_SHA256

        for price, tick, quantized in self.quantized_checks:
            expected_tick = TICK_DOLLAR if price >= SUB_DOLLAR_THRESHOLD else TICK_SUB_DOLLAR
            assert tick == expected_tick
            assert quantized > Decimal("0")
            assert quantized % tick_size_for(quantized) == Decimal("0")

        for entry, stop, side, cap, qty, equity, risk_pct, notional_pct in self.stop_size_checks:
            assert stop > Decimal("0")
            assert stop % tick_size_for(stop) == Decimal("0")
            if side == "LONG":
                assert stop < entry
            else:
                assert stop > entry
            loss_pct = abs(entry - stop) / entry
            assert loss_pct <= cap
            assert loss_pct <= MAX_STOP_LOSS_PCT
            assert type(qty) is int
            assert qty >= 0
            assert Decimal(qty) * abs(entry - stop) <= equity * risk_pct
            assert Decimal(qty) * entry <= equity * notional_pct


class BankedApiPoolLedgerStateMachine(RuleBasedStateMachine):
    """Stateful fuzzer over ``evals.banked_api_pool_ledger.PoolLedger`` in an isolated temp dir."""

    def __init__(self) -> None:
        super().__init__()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="noesis-w88-pool-ledger-")
        self.ledger: PoolLedger | None = None
        self.monthly_cap = Decimal("25.00")
        self.daily_cap = Decimal("20.00")
        self.month_total = Decimal("0.00")
        self.day_totals: dict[tuple[date, str], Decimal] = {}
        self.pending: dict[str, tuple[Reservation, date]] = {}
        self.settled_reservations: dict[str, Reservation] = {}
        self.current_day = date(2026, 12, 10)
        self.seq = 0
        self.saw_positive_adjust = False

    def _next_now(self) -> datetime:
        self.seq += 1
        return datetime(
            self.current_day.year,
            self.current_day.month,
            self.current_day.day,
            12,
            0,
            0,
            tzinfo=UTC,
        ) + timedelta(seconds=self.seq)

    def _current_day_total(self) -> Decimal:
        return sum(
            (amt for (d, _job), amt in self.day_totals.items() if d == self.current_day),
            Decimal("0.00"),
        )

    @initialize(
        monthly_cap_cents=st.sampled_from([1000, 1500, 2000, 2500, 4000]),
        opening_cents=st.integers(min_value=0, max_value=500),
    )
    def open_ledger(self, monthly_cap_cents: int, opening_cents: int) -> None:
        self.monthly_cap = (Decimal(monthly_cap_cents) / Decimal("100")).quantize(Decimal("0.01"))
        self.daily_cap = resolve_pool_daily_cap_usd(env={}, monthly_cap_usd=self.monthly_cap)
        assert self.daily_cap == min(BANKED_API_POOL_DAILY_CAP_USD, self.monthly_cap)
        opening = (Decimal(opening_cents) / Decimal("100")).quantize(Decimal("0.01"))
        pool_name = "w88-stateful-pool"
        ledger_path = (
            Path(self._tmpdir.name) / "manifests" / f"banked_api_pool_ledger.{pool_name}.jsonl"
        )
        self.ledger = PoolLedger(
            path=ledger_path,
            pool=pool_name,
            monthly_cap_usd=self.monthly_cap,
            pool_daily_cap_usd=self.daily_cap,
        )
        self.ledger.open(
            month_to_date_spend_usd=opening,
            reason="w88-stateful-init",
            now=self._next_now(),
        )
        self.month_total = opening
        self.day_totals = {}
        self.pending = {}
        self.settled_reservations = {}
        self.saw_positive_adjust = False

    @rule(
        job=st.sampled_from(["edgar_catalyst", "promptfoo_reg"]),
        amount_cents=st.integers(min_value=1, max_value=2500),
        advance_day=st.booleans(),
    )
    def reserve_call(self, job: str, amount_cents: int, advance_day: bool) -> None:
        assert self.ledger is not None
        if advance_day and self.current_day.day < 28:
            self.current_day += timedelta(days=1)
        amount = (Decimal(amount_cents) / Decimal("100")).quantize(Decimal("0.01"))
        projected_month = self.month_total + amount
        projected_day = self._current_day_total() + amount
        ts = self._next_now()
        if projected_month > self.monthly_cap or projected_day > self.daily_cap:
            with pytest.raises(PoolLedgerCapExceededError):
                self.ledger.reserve(
                    job=job,
                    provider="anthropic",
                    model="claude-test",
                    worst_case_usd=amount,
                    now=ts,
                )
            return

        res = self.ledger.reserve(
            job=job,
            provider="anthropic",
            model="claude-test",
            worst_case_usd=amount,
            now=ts,
        )
        assert res.month_total_after_usd == projected_month
        telemetry = res.to_dict()
        assert telemetry["soft_alert_triggered"] == (
            projected_month >= self.monthly_cap * POOL_SOFT_ALERT_RATIO
        )
        self.month_total = projected_month
        key = (self.current_day, job)
        self.day_totals[key] = self.day_totals.get(key, Decimal("0.00")) + amount
        self.pending[res.entry_id] = (res, self.current_day)

    @precondition(lambda self: bool(self.pending))
    @rule(data=st.data())
    def settle_provider_usage(self, data: st.DataObject) -> None:
        assert self.ledger is not None
        reserve_id = data.draw(st.sampled_from(list(self.pending)))
        res, res_day = self.pending[reserve_id]
        max_cents = int((res.amount_usd * Decimal("100")).to_integral_value())
        settled_cents = data.draw(st.integers(min_value=0, max_value=max_cents))
        settled = (Decimal(settled_cents) / Decimal("100")).quantize(Decimal("0.01"))
        settlement = self.ledger.settle(
            res,
            amount_usd=settled,
            usage_source="provider_usage",
            now=self._next_now(),
        )
        assert settlement.above_reserve is False
        assert settlement.amount_usd == settled
        delta = settled - res.amount_usd
        self.month_total += delta
        key = (res_day, res.job)
        self.day_totals[key] = self.day_totals[key] + delta
        del self.pending[reserve_id]
        self.settled_reservations[reserve_id] = res

    @precondition(lambda self: bool(self.pending))
    @rule(data=st.data())
    def release_zero(self, data: st.DataObject) -> None:
        assert self.ledger is not None
        reserve_id = data.draw(st.sampled_from(list(self.pending)))
        res, res_day = self.pending[reserve_id]
        # PoolLedger models release as a provider_usage settlement at $0.00.
        settlement = self.ledger.settle(
            res,
            amount_usd=Decimal("0.00"),
            usage_source="provider_usage",
            now=self._next_now(),
        )
        assert settlement.amount_usd == Decimal("0.00")
        assert settlement.above_reserve is False
        self.month_total -= res.amount_usd
        key = (res_day, res.job)
        self.day_totals[key] = self.day_totals[key] - res.amount_usd
        del self.pending[reserve_id]
        self.settled_reservations[reserve_id] = res

    @precondition(lambda self: bool(self.pending))
    @rule(data=st.data())
    def settle_worst_case(self, data: st.DataObject) -> None:
        assert self.ledger is not None
        reserve_id = data.draw(st.sampled_from(list(self.pending)))
        res, _res_day = self.pending[reserve_id]
        settlement = self.ledger.settle(
            res,
            amount_usd=res.amount_usd,
            usage_source="reserved_worst_case",
            now=self._next_now(),
        )
        assert settlement.amount_usd == res.amount_usd
        assert settlement.above_reserve is False
        del self.pending[reserve_id]
        self.settled_reservations[reserve_id] = res

    @precondition(lambda self: bool(self.settled_reservations))
    @rule(data=st.data())
    def reject_duplicate_settle(self, data: st.DataObject) -> None:
        assert self.ledger is not None
        reserve_id = data.draw(st.sampled_from(list(self.settled_reservations)))
        res = self.settled_reservations[reserve_id]
        with pytest.raises(PoolLedgerError, match="already settled"):
            self.ledger.settle(
                res,
                amount_usd=Decimal("0.00"),
                usage_source="provider_usage",
                now=self._next_now(),
            )

    @rule(delta_cents=st.integers(min_value=-500, max_value=500))
    def adjust_spend(self, delta_cents: int) -> None:
        assert self.ledger is not None
        delta = (Decimal(delta_cents) / Decimal("100")).quantize(Decimal("0.01"))
        self.ledger.adjust(amount_usd=delta, reason="w88-stateful-adjust", now=self._next_now())
        self.month_total += delta
        if delta > Decimal("0"):
            self.saw_positive_adjust = True
            key = (self.current_day, "manual")
            self.day_totals[key] = self.day_totals.get(key, Decimal("0")) + delta

    @invariant()
    def ledger_conservation_and_telemetry_hold(self) -> None:
        if self.ledger is None:
            return
        now = self._next_now()
        state = self.ledger.read()
        summary = self.ledger.summarize(now=now, monthly_cap_usd=self.monthly_cap)

        assert self.daily_cap == min(BANKED_API_POOL_DAILY_CAP_USD, self.monthly_cap)
        assert Decimal(summary["pool_daily_cap_usd"]) == self.daily_cap
        assert state.month_total_usd(now) == self.month_total
        assert Decimal(summary["month_total_usd"]) == self.month_total
        assert Decimal(summary["remaining_under_cap_usd"]) == self.monthly_cap - self.month_total

        if not self.saw_positive_adjust:
            assert Decimal(summary["remaining_under_cap_usd"]) >= Decimal("0")
            assert self.month_total <= self.monthly_cap

        expected_day_total = self._current_day_total()
        assert Decimal(summary["pool_day_total_usd"]) == expected_day_total
        # An operator may record spend beyond the cap. A reservation cannot take us over.
        assert (
            expected_day_total - self.day_totals.get((self.current_day, "manual"), Decimal("0"))
            <= self.daily_cap
        )

        unsettled = state.unsettled_reserves()
        assert len(unsettled) == len(self.pending)
        assert {entry.entry_id for entry in unsettled} == set(self.pending)
        expected_pending_usd = sum(
            (res.amount_usd for res, _d in self.pending.values()), Decimal("0")
        )
        assert sum((entry.amount_usd for entry in unsettled), Decimal("0")) == expected_pending_usd
        assert Decimal(summary["unsettled_reserve_usd"]) == expected_pending_usd

        expected_alert = self.month_total >= self.monthly_cap * POOL_SOFT_ALERT_RATIO
        assert summary["soft_alert_triggered"] is expected_alert
        standalone = compute_pool_rotation_telemetry(
            month_total_usd=self.month_total,
            monthly_cap_usd=self.monthly_cap,
        )
        assert standalone["soft_alert_triggered"] is expected_alert
        assert standalone["utilization_pct"] == summary["utilization_pct"]
        assert standalone["soft_alert_threshold_usd"] == summary["soft_alert_threshold_usd"]

    def teardown(self) -> None:
        self._tmpdir.cleanup()


class DetPreGateAndTvAlertStateMachine(RuleBasedStateMachine):
    """Stateful fuzzer over ``DetPreGate`` + ``TvAlertV1`` / ``tv.bridge`` safety boundaries."""

    def __init__(self) -> None:
        super().__init__()
        self.pregate_records: list[tuple[PreGateMode, datetime, int, bool, PreGateDecision]] = []
        self.tv_records: list[tuple[int, bool, Decimal, bool, dict[str, Any] | None]] = []

    @initialize()
    def seed_valid_liveness_baselines(self) -> None:
        """Seed valid 4002 baselines so safety invariants can never pass vacuously."""
        for mode, ts_utc in (
            ("prewall_pit", datetime(2026, 9, 15, 14, 30, 0, tzinfo=UTC)),
            ("prospective_paper", datetime(2026, 12, 18, 14, 30, 0, tzinfo=UTC)),
        ):
            payload = _valid_pregate_payload(ts_utc, use_ny_tz=False)
            decision = DetPreGate(mode=mode).evaluate(payload)
            assert decision.blocked is False
            assert decision.packet is not None
            assert decision.order_eligible is False
            assert decision.packet.order_eligible is False
            assert decision.packet.semi_auto_confirmed is False
            assert decision.packet.live_execution_enabled is False
            self.pregate_records.append((mode, ts_utc, ALLOWED_PAPER_PORT, False, decision))

        trigger = Decimal("140.00")
        stop = quantize_rule_612(Decimal("138.25"), side="LONG", is_stop=True)
        stop_pct = abs(trigger - stop) / trigger
        tv_payload = _valid_tv_alert_payload(side="BUY", trigger_price=trigger, stop_price=stop)
        tv_payload["venue_profile"] = "IBKR_PAPER_4002"
        refuse_live_endpoints(tv_payload)
        receipt = validate_tv_alert_payload(tv_payload, venue="IBKR", live_intake=False)
        assert receipt["semi_auto_confirmed"] is False
        assert receipt["venue_profile"] == "IBKR_PAPER_4002"
        self.tv_records.append((ALLOWED_PAPER_PORT, False, stop_pct, True, receipt))

    @rule(
        mode=st.sampled_from(["prewall_pit", "prospective_paper"]),
        ts_utc=st.sampled_from(_BOUNDARY_DATETIMES_UTC),
        use_ny_tz=st.booleans(),
        port=st.sampled_from([ALLOWED_PAPER_PORT, *_ALL_FORBIDDEN_PORTS]),
        risk_bps=st.integers(min_value=0, max_value=400),
        try_order_eligible_true=st.booleans(),
        try_semi_auto_true=st.booleans(),
        try_live_exec_true=st.booleans(),
        sec_flag=st.sampled_from(["NONE", "STRAIGHT_DEBT_424B5", "ATM_424B5_DILUTION"]),
    )
    def evaluate_pregate(
        self,
        mode: PreGateMode,
        ts_utc: datetime,
        use_ny_tz: bool,
        port: int,
        risk_bps: int,
        try_order_eligible_true: bool,
        try_semi_auto_true: bool,
        try_live_exec_true: bool,
        sec_flag: str,
    ) -> None:
        payload = _valid_pregate_payload(ts_utc, use_ny_tz=use_ny_tz)
        payload["port"] = port
        payload["rule612_risk_pct"] = str(
            (Decimal(risk_bps) / Decimal("100")).quantize(Decimal("0.01"))
        )
        payload["order_eligible"] = try_order_eligible_true
        payload["semi_auto_confirmed"] = try_semi_auto_true
        payload["live_execution_enabled"] = try_live_exec_true
        payload["sec_flag"] = sec_flag

        if try_order_eligible_true:
            with pytest.raises(ValidationError):
                AlertTelemetryPacketV3.model_validate(payload)

        decision = DetPreGate(mode=mode).evaluate(payload)
        self.pregate_records.append((mode, ts_utc, port, try_order_eligible_true, decision))

    @rule(
        port=st.sampled_from([ALLOWED_PAPER_PORT, *_ALL_FORBIDDEN_PORTS]),
        endpoint_key=st.sampled_from(["broker_port", "endpoint_url"]),
        side=st.sampled_from(["BUY", "SELL"]),
        stop_bps=st.integers(min_value=10, max_value=500),
        try_semi_auto_true=st.booleans(),
    )
    def evaluate_tv_alert(
        self,
        port: int,
        endpoint_key: str,
        side: str,
        stop_bps: int,
        try_semi_auto_true: bool,
    ) -> None:
        trigger = Decimal("140.00")
        raw_delta = trigger * (Decimal(stop_bps) / Decimal("10000"))
        raw_stop = trigger - raw_delta if side == "BUY" else trigger + raw_delta
        route_side: Side = "LONG" if side == "BUY" else "SHORT"
        q_stop = quantize_rule_612(raw_stop, side=route_side, is_stop=True)
        actual_stop_pct = abs(trigger - q_stop) / trigger

        payload = _valid_tv_alert_payload(side=side, trigger_price=trigger, stop_price=q_stop)
        payload["venue_profile"] = "IBKR_PAPER_4002"
        # TvAlertV1 sets extra="forbid"; only inject extra endpoint fields to fuzz forbidden ports.
        if port in _ALL_FORBIDDEN_PORTS:
            if endpoint_key == "broker_port":
                payload[endpoint_key] = port
            else:
                payload[endpoint_key] = f"127.0.0.1:{port}"
        if try_semi_auto_true:
            payload["semi_auto_confirmed"] = True
            with pytest.raises(ValidationError):
                TvAlertV1.model_validate(payload)

        if port in TV_FORBIDDEN_LIVE_PORTS:
            with pytest.raises(ValueError, match="Refused live broker endpoint"):
                refuse_live_endpoints(payload)

        try:
            receipt = validate_tv_alert_payload(payload, venue="IBKR", live_intake=False)
        except ValueError:
            self.tv_records.append((port, try_semi_auto_true, actual_stop_pct, False, None))
            return
        self.tv_records.append((port, try_semi_auto_true, actual_stop_pct, True, receipt))

    @invariant()
    def holdout_port_and_eligibility_invariants_hold(self) -> None:
        for mode, ts_utc, port, tried_eligible, decision in self.pregate_records:
            assert decision.order_eligible is False
            if decision.packet is not None:
                assert decision.packet.order_eligible is False
                assert decision.packet.semi_auto_confirmed is False
                assert decision.packet.live_execution_enabled is False
            if is_sealed_holdout_timestamp(ts_utc):
                assert decision.blocked is True
                assert "SEALED_HOLDOUT_VIOLATION" in decision.reason_codes
            if port in _ALL_FORBIDDEN_PORTS:
                assert decision.blocked is True
                if port in FORBIDDEN_LIVE_PORTS:
                    assert "FORBIDDEN_LIVE_PORT" in decision.reason_codes
                else:
                    assert "INVALID_PAPER_PORT" in decision.reason_codes
            if tried_eligible:
                assert decision.blocked is True
                assert "ORDER_ELIGIBLE_MUST_BE_FALSE" in decision.reason_codes
            if mode == "prewall_pit" and ts_utc > PREWALL_MAX_UTC:
                assert decision.blocked is True
            if mode == "prospective_paper" and ts_utc < PROSPECTIVE_PAPER_START_UTC:
                assert decision.blocked is True

        assert any(
            not decision.blocked and mode == "prewall_pit" and port == ALLOWED_PAPER_PORT
            for mode, _ts, port, _tried, decision in self.pregate_records
        )
        assert any(
            not decision.blocked and mode == "prospective_paper" and port == ALLOWED_PAPER_PORT
            for mode, _ts, port, _tried, decision in self.pregate_records
        )
        assert any(
            passed and port == ALLOWED_PAPER_PORT
            for port, _tried, _stop_pct, passed, _receipt in self.tv_records
        )

        for port, tried_semi_auto, actual_stop_pct, passed, receipt in self.tv_records:
            if port in _ALL_FORBIDDEN_PORTS:
                assert passed is False
            if tried_semi_auto:
                assert passed is False
            if actual_stop_pct > MAX_STOP_LOSS_PCT:
                assert passed is False
            if passed:
                assert receipt is not None
                assert receipt["semi_auto_confirmed"] is False


ImmutableRiskKernelStateMachine.TestCase.settings = _STATEFUL_SETTINGS
BankedApiPoolLedgerStateMachine.TestCase.settings = _STATEFUL_SETTINGS
DetPreGateAndTvAlertStateMachine.TestCase.settings = _STATEFUL_SETTINGS

TestImmutableRiskKernelStateMachine = ImmutableRiskKernelStateMachine.TestCase
TestBankedApiPoolLedgerStateMachine = BankedApiPoolLedgerStateMachine.TestCase
TestDetPreGateAndTvAlertStateMachine = DetPreGateAndTvAlertStateMachine.TestCase
