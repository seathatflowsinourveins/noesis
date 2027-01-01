"""Native NautilusTrader v2 US-Equities SimulationModules & coordinated microstructure FillModel.

Implements four deterministic, zero-new-dependency `nautilus_trader.backtest.SimulationModule`
subclasses and a coordinated `nautilus_trader.execution.FillModel` subclass for institutional
US-equities backtest fidelity inside `BacktestEngine` and `BacktestNode`:

1. `RegShoRule201SsrModule`: SEC Reg SHO Rule 201 Short Sale Restriction (-10% vs prior close)
   active for remainder of trigger session + entire next trading session, rejecting or repricing
   aggressive short sales at/below National Best Bid (NBB).
2. `LuldHaltReopenModule`: SEC Limit-Up/Limit-Down (LULD) 5-minute trading pauses (explicit halt
   windows or causal rolling 5-min reference band breaches) freezing stop/trailing fills during
   halts and executing queued exits at the reopening cross with configurable collar/gap slippage.
3. `ShortBorrowCtbRecallModule`: Local cost-to-borrow (CTB) assumptions include a default
   100-share lot, a 360-day year and three days of accrual on Friday. The simulation also
   models per-symbol locate caps and hard-to-borrow (HTB) recall penalties.
4. `PitCorporateActionsModule`: Point-in-time split, reverse-split, and cash-dividend adjustments
   across multi-month 1-minute SIP replays (both Polars PIT bar normalization and live replay
   ex-date dividend credits/debits + split continuity) preventing phantom split stop-outs.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Any, Literal
from zoneinfo import ZoneInfo

import polars as pl
from nautilus_trader import model as nm
from nautilus_trader.backtest import SimulationModule, SimulationModuleContext
from nautilus_trader.execution import FillModel
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tier0_sota.discovery import DISCOVERY_WALL_ISO, assert_pre_wall_date, get_xnys_calendar

__all__ = [
    "CorporateActionEvent",
    "LuldHaltReopenConfig",
    "LuldHaltReopenModule",
    "PitCorporateActionsConfig",
    "PitCorporateActionsModule",
    "RegShoRule201SsrConfig",
    "RegShoRule201SsrModule",
    "ShortBorrowCtbRecallConfig",
    "ShortBorrowCtbRecallModule",
    "SsrOrderEvaluation",
    "UsEquitiesMicrostructureFillModel",
    "adjust_bars_df_pit",
    "build_us_equities_sim_modules",
]

_NY_TZ = ZoneInfo("America/New_York")
_USD = nm.Currency.from_str("USD")
_ZERO = Decimal("0")
_ONE = Decimal("1")
_RULE612_PENNY_TICK = Decimal("0.01")
_BPS_DIV = Decimal("10000")
_BORROW_DAY_COUNT = Decimal("360")
_RTH_OPEN_ET = time(9, 30)
_RTH_CLOSE_ET = time(16, 0)
_SYNTH_BOOK_QTY = 10_000_000_000  # NautilusTrader's size for unlimited books


def _ns_to_et_datetime(ts_ns: int) -> datetime:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC).astimezone(_NY_TZ)


def _is_rth_et(dt_et: datetime) -> bool:
    if dt_et.weekday() >= 5:
        return False
    t = dt_et.time()
    return _RTH_OPEN_ET <= t < _RTH_CLOSE_ET


def _next_trading_day(session_day: date) -> date:
    """Resolve the next US equity trading session date (XNYS calendar with weekday fallback)."""
    try:
        cal = get_xnys_calendar()
        next_sess = cal.next_session(session_day.isoformat())
        return date(next_sess.year, next_sess.month, next_sess.day)
    except Exception:  # noqa: BLE001
        nxt = session_day + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return nxt


def _extract_symbol(obj: Any) -> str | None:
    """Extract normalized uppercase ticker symbol from a Nautilus Bar/Tick/Instrument/Position."""
    iid = getattr(obj, "instrument_id", None)
    if iid is None:
        bt = getattr(obj, "bar_type", None)
        iid = getattr(bt, "instrument_id", None) if bt is not None else None
    if iid is None:
        iid = getattr(obj, "id", None)
    if iid is None:
        return None
    sym = getattr(iid, "symbol", None)
    return str(sym).upper() if sym is not None else str(iid).split(".")[0].upper()


def _extract_event_ts_ns(data: Any) -> int | None:
    ts = getattr(data, "ts_event", None)
    return int(ts) if ts is not None else None


def _effective_rule612_tick(ref_price: Decimal, base_tick: Decimal) -> Decimal:
    """Enforce Reg-NMS Rule 612 minimum $0.01 tick at/above $1.00 even on prec=4 instruments."""
    tick = base_tick if base_tick > _ZERO else Decimal("0.01")
    if ref_price >= _ONE:
        return max(tick, Decimal("0.01"))
    return tick


def _quantize_price(px: Decimal, tick: Decimal, *, round_up: bool) -> Decimal:
    if tick <= _ZERO:
        return px
    steps = (px / tick).to_integral_value(rounding=ROUND_CEILING if round_up else ROUND_FLOOR)
    return max(tick, steps * tick)


def _round_lot_up(qty: Decimal, lot_size: int = 100) -> int:
    if qty <= _ZERO:
        return 0
    lot = max(1, int(lot_size))
    whole = int(qty) if qty == qty.to_integral_value() else int(qty) + 1
    return ((whole + lot - 1) // lot) * lot


def _borrow_accrual_days(session_day: date) -> int:
    """Friday short holds accrue 3 calendar days (Fri/Sat/Sun settlement); Mon-Thu accrue 1."""
    return 3 if session_day.weekday() == 4 else 1


# ---------------------------------------------------------------------------
# 1. SEC Reg SHO Rule 201 (Short Sale Restriction / Alternative Uptick Rule)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SsrOrderEvaluation:
    """Deterministic evaluation result for a short-sale order under Reg SHO Rule 201."""

    allowed: bool
    repriced_price: Decimal | None
    reason: str


class RegShoRule201SsrConfig(BaseModel):
    """Pydantic v2 config for SEC Reg SHO Rule 201 SSR simulation."""

    model_config = ConfigDict(frozen=True)

    prior_close_by_symbol: dict[str, Decimal] = Field(default_factory=dict)
    trigger_drop_pct: Decimal = Field(default=Decimal("0.10"), gt=_ZERO, lt=_ONE)
    enforce_mode: Literal["REPRICE_UPTICK", "REJECT_AT_OR_BELOW_NBB"] = "REPRICE_UPTICK"
    reprice_aggressive_limits: bool = False

    @field_validator("prior_close_by_symbol", mode="before")
    @classmethod
    def _normalize_prior_closes(cls, val: Any) -> dict[str, Decimal]:
        if not val:
            return {}
        out: dict[str, Decimal] = {}
        for k, v in dict(val).items():
            dv = Decimal(str(v))
            if dv <= _ZERO:
                raise ValueError(f"prior_close for {k!r} must be > 0, got {v!r}")
            out[str(k).strip().upper()] = dv
        return out


class RegShoRule201SsrModule(SimulationModule):
    """SEC Reg SHO Rule 201 Short Sale Restriction (SSR) SimulationModule.

    Triggers when an equity's intraday low (or trade price) drops >= 10% below prior session
    close. Once triggered on session date `D`, SSR remains active for the remainder of `D`
    plus the entire next US trading session `D_next`, enforcing the alternative uptick rule
    (short sales cannot aggressively execute at or below the National Best Bid).
    """

    def __init__(self, config: RegShoRule201SsrConfig | None = None) -> None:
        super().__init__()
        self.config = config or RegShoRule201SsrConfig()
        self._prior_close: dict[str, Decimal] = dict(self.config.prior_close_by_symbol)
        self._last_close: dict[str, Decimal] = {}
        self._last_et_date: dict[str, date] = {}
        self._ssr_active_from_ns: dict[str, int] = {}
        self._ssr_active_until_date: dict[str, date] = {}
        self._long_qty_by_symbol: dict[str, Decimal] = {}
        self._current_ts_ns: int = 0
        self.triggered_events: list[dict[str, Any]] = []
        self.rejected_short_orders: int = 0
        self.repriced_short_orders: int = 0

    def reset(self) -> None:
        self._prior_close = dict(self.config.prior_close_by_symbol)
        self._last_close.clear()
        self._last_et_date.clear()
        self._ssr_active_from_ns.clear()
        self._ssr_active_until_date.clear()
        self._long_qty_by_symbol.clear()
        self._current_ts_ns = 0
        self.triggered_events.clear()
        self.rejected_short_orders = 0
        self.repriced_short_orders = 0

    def apply_split_ratio(self, symbol: str, split_ratio: Decimal) -> None:
        """Adjust tracked prior close on a PIT corporate split to prevent false SSR triggers."""
        sym = symbol.upper()
        if split_ratio > _ZERO and sym in self._prior_close:
            self._prior_close[sym] = self._prior_close[sym] / split_ratio
        if split_ratio > _ZERO and sym in self._last_close:
            self._last_close[sym] = self._last_close[sym] / split_ratio

    def prior_close_for(self, symbol: str) -> Decimal | None:
        return self._prior_close.get(symbol.upper())

    def is_ssr_active(self, symbol: str, ts_ns: int | None = None) -> bool:
        sym = symbol.upper()
        until_day = self._ssr_active_until_date.get(sym)
        from_ns = self._ssr_active_from_ns.get(sym)
        if until_day is None or from_ns is None:
            return False
        eff_ts = self._current_ts_ns if ts_ns is None else int(ts_ns)
        if eff_ts < from_ns:
            return False
        cur_day = _ns_to_et_datetime(eff_ts).date()
        return cur_day <= until_day

    def is_closing_long(self, symbol: str, sell_qty: Decimal) -> bool:
        held_long = self._long_qty_by_symbol.get(symbol.upper(), _ZERO)
        return held_long > _ZERO and sell_qty <= held_long

    def pre_process(self, _data: Any) -> None:
        sym = _extract_symbol(_data)
        ts_ns = _extract_event_ts_ns(_data)
        if sym is None or ts_ns is None:
            return
        self._current_ts_ns = max(self._current_ts_ns, ts_ns)
        cur_date = _ns_to_et_datetime(ts_ns).date()

        low_px: Decimal | None = None
        close_px: Decimal | None = None
        if isinstance(_data, nm.Bar):
            low_px = _data.low.as_decimal()
            close_px = _data.close.as_decimal()
        elif isinstance(_data, nm.TradeTick):
            low_px = close_px = _data.price.as_decimal()
        elif isinstance(_data, nm.QuoteTick):
            low_px = _data.bid_price.as_decimal()
            close_px = low_px

        prev_date = self._last_et_date.get(sym)
        if prev_date is not None and cur_date > prev_date and sym in self._last_close:
            self._prior_close[sym] = self._last_close[sym]
        self._last_et_date[sym] = cur_date
        if close_px is not None and close_px > _ZERO:
            self._last_close[sym] = close_px

        ref_close = self._prior_close.get(sym)
        if ref_close is None or ref_close <= _ZERO or low_px is None or low_px <= _ZERO:
            return
        threshold_px = ref_close * (_ONE - self.config.trigger_drop_pct)
        if low_px <= threshold_px:
            until_day = _next_trading_day(cur_date)
            prev_until = self._ssr_active_until_date.get(sym)
            if prev_until is None or until_day > prev_until:
                self._ssr_active_from_ns[sym] = min(self._ssr_active_from_ns.get(sym, ts_ns), ts_ns)
                self._ssr_active_until_date[sym] = until_day
                drop_pct = ((ref_close - low_px) / ref_close) * Decimal("100")
                self.triggered_events.append(
                    {
                        "symbol": sym,
                        "trigger_ts_ns": ts_ns,
                        "trigger_date": cur_date.isoformat(),
                        "active_until_date": until_day.isoformat(),
                        "prior_close": float(ref_close),
                        "trigger_low": float(low_px),
                        "drop_pct": round(float(drop_pct), 4),
                    }
                )

    def process(self, _ts_now: int, _context: SimulationModuleContext) -> list[nm.Money]:
        self._current_ts_ns = max(self._current_ts_ns, int(_ts_now))
        self._long_qty_by_symbol.clear()
        for pos in _context.positions:
            if getattr(pos, "is_open", False) and getattr(pos, "is_long", False):
                sym = _extract_symbol(pos)
                if sym is not None:
                    self._long_qty_by_symbol[sym] = Decimal(str(pos.quantity.as_double()))
        return []

    def evaluate_short_order(
        self,
        *,
        symbol: str,
        ts_ns: int | None,
        best_bid: Decimal,
        order_price: Decimal | None,
        tick_size: Decimal,
        is_market: bool = False,
        is_long_close: bool = False,
        record_stats: bool = True,
    ) -> SsrOrderEvaluation:
        """Evaluate whether a short order complies with Reg SHO Rule 201 uptick constraint."""
        if is_long_close or not self.is_ssr_active(symbol, ts_ns):
            return SsrOrderEvaluation(allowed=True, repriced_price=None, reason="OK")

        tick = _effective_rule612_tick(best_bid, tick_size)
        uptick_px = _quantize_price(best_bid + tick, tick, round_up=True)

        # Passive short limit strictly above NBB complies with Rule 201.
        if not is_market and order_price is not None and order_price >= uptick_px:
            return SsrOrderEvaluation(
                allowed=True,
                repriced_price=None,
                reason="REG_SHO_201_PASSIVE_ABOVE_NBB",
            )

        if self.config.enforce_mode == "REJECT_AT_OR_BELOW_NBB":
            if record_stats:
                self.rejected_short_orders += 1
            return SsrOrderEvaluation(
                allowed=False,
                repriced_price=None,
                reason="REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB",
            )

        # REPRICE_UPTICK: market short (or aggressive limit when reprice_aggressive_limits=True)
        # reprices to NBB + 1 tick; otherwise aggressive limit <= NBB is rejected.
        if (
            not is_market
            and not self.config.reprice_aggressive_limits
            and order_price is not None
            and order_price <= best_bid
        ):
            if record_stats:
                self.rejected_short_orders += 1
            return SsrOrderEvaluation(
                allowed=False,
                repriced_price=uptick_px,
                reason="REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB",
            )
        if record_stats:
            self.repriced_short_orders += 1
        return SsrOrderEvaluation(
            allowed=True,
            repriced_price=uptick_px,
            reason="REG_SHO_201_SSR_REPRICED_UPTICK",
        )

    def acknowledge(self, _outcomes: Any) -> None:
        return None

    def log_diagnostics(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 2. SEC LULD 5-Minute Trading Pause & Reopening-Cross Auction Module
# ---------------------------------------------------------------------------


class LuldHaltReopenConfig(BaseModel):
    """Pydantic v2 config for SEC LULD trading pause and reopening-cross simulation."""

    model_config = ConfigDict(frozen=True)

    explicit_halt_windows: dict[str, tuple[tuple[int, int], ...]] = Field(default_factory=dict)
    auto_detect_band_breach: bool = True
    tier1_band_pct: Decimal = Field(default=Decimal("0.05"), gt=_ZERO, lt=_ONE)
    band_pct_by_symbol: dict[str, Decimal] = Field(default_factory=dict)
    halt_duration_ns: int = Field(default=5 * 60 * 1_000_000_000, gt=0)
    reopen_collar_slippage_bps: Decimal = Field(default=Decimal("25.0"), ge=_ZERO)
    reference_window_bars: int = Field(default=5, ge=1)
    reference_window_ns: int | None = Field(default=None, gt=0)
    rth_only: bool = True

    @field_validator("explicit_halt_windows", mode="before")
    @classmethod
    def _normalize_windows(cls, val: Any) -> dict[str, tuple[tuple[int, int], ...]]:
        if not val:
            return {}
        out: dict[str, tuple[tuple[int, int], ...]] = {}
        for sym, wins in dict(val).items():
            parsed: list[tuple[int, int]] = []
            for start_ns, end_ns in wins:
                s_i, e_i = int(start_ns), int(end_ns)
                if e_i <= s_i:
                    raise ValueError(f"LULD halt window end {e_i} must exceed start {s_i}")
                parsed.append((s_i, e_i))
            out[str(sym).strip().upper()] = tuple(sorted(parsed))
        return out

    @field_validator("band_pct_by_symbol", mode="before")
    @classmethod
    def _normalize_bands(cls, val: Any) -> dict[str, Decimal]:
        if not val:
            return {}
        return {str(k).strip().upper(): Decimal(str(v)) for k, v in dict(val).items()}


class LuldHaltReopenModule(SimulationModule):
    """LULD 5-minute halt freeze and reopening-cross auction SimulationModule.

    Detects LULD pauses from explicit `[start_ns, end_ns)` halt windows or causal rolling
    5-minute reference band breaches. While halted, the coordinated FillModel returns an
    empty `OrderBook` so stop/trailing fills freeze; on the first bar at or after `end_ns`
    (the reopening cross), queued exits fill with configurable collar/gap slippage.
    """

    def __init__(self, config: LuldHaltReopenConfig | None = None) -> None:
        super().__init__()
        self.config = config or LuldHaltReopenConfig()
        self._ref_prices: dict[str, deque[Decimal]] = {}
        self._ref_ts_prices: dict[str, deque[tuple[int, Decimal]]] = {}
        self._active_halts: dict[str, list[tuple[int, int]]] = {
            sym: list(wins) for sym, wins in self.config.explicit_halt_windows.items()
        }
        self._reopen_ts_by_symbol: dict[str, int] = {}
        self._consumed_reopen_ends: dict[str, set[int]] = {}
        self._current_ts_ns: int = 0
        self.halt_events: list[dict[str, Any]] = []
        self.frozen_order_attempts: int = 0
        self.reopen_cross_fills: int = 0

    def reset(self) -> None:
        self._ref_prices.clear()
        self._ref_ts_prices.clear()
        self._active_halts = {
            sym: list(wins) for sym, wins in self.config.explicit_halt_windows.items()
        }
        self._reopen_ts_by_symbol.clear()
        self._consumed_reopen_ends.clear()
        self._current_ts_ns = 0
        self.halt_events.clear()
        self.frozen_order_attempts = 0
        self.reopen_cross_fills = 0

    def _band_for(self, sym: str) -> Decimal:
        return self.config.band_pct_by_symbol.get(sym, self.config.tier1_band_pct)

    def is_halted(self, symbol: str, ts_ns: int | None = None) -> bool:
        sym = symbol.upper()
        eff_ts = self._current_ts_ns if ts_ns is None else int(ts_ns)
        for start_ns, end_ns in self._active_halts.get(sym, ()):
            if start_ns <= eff_ts < end_ns:
                return True
        return False

    def is_reopen_cross(self, symbol: str, ts_ns: int | None = None) -> bool:
        sym = symbol.upper()
        eff_ts = self._current_ts_ns if ts_ns is None else int(ts_ns)
        if self.is_halted(sym, eff_ts):
            return False
        reopen_ts = self._reopen_ts_by_symbol.get(sym)
        return reopen_ts is not None and eff_ts == reopen_ts

    def compute_reopen_cross_price(
        self,
        *,
        reference_price: Decimal,
        order_side: nm.OrderSide,
        tick_size: Decimal,
    ) -> Decimal:
        """Apply adverse LULD reopening-cross auction collar/gap slippage."""
        collar = self.config.reopen_collar_slippage_bps / _BPS_DIV
        if order_side == nm.OrderSide.SELL:
            raw = reference_price * (_ONE - collar)
            tick = _effective_rule612_tick(
                max(reference_price, raw) if raw >= _ONE else reference_price, tick_size
            )
            return _quantize_price(max(tick, raw), tick, round_up=False)
        raw = reference_price * (_ONE + collar)
        tick = _effective_rule612_tick(
            max(reference_price, raw) if raw >= _ONE else reference_price, tick_size
        )
        return _quantize_price(raw, tick, round_up=True)

    def pre_process(self, _data: Any) -> None:
        sym = _extract_symbol(_data)
        ts_ns = _extract_event_ts_ns(_data)
        if sym is None or ts_ns is None:
            return
        self._current_ts_ns = max(self._current_ts_ns, ts_ns)

        # Check whether this timestamp marks the first post-halt reopening cross bar.
        if not self.is_halted(sym, ts_ns):
            consumed = self._consumed_reopen_ends.setdefault(sym, set())
            for _start_ns, end_ns in self._active_halts.get(sym, ()):
                if ts_ns >= end_ns and end_ns not in consumed:
                    consumed.add(end_ns)
                    self._reopen_ts_by_symbol[sym] = ts_ns

        if not isinstance(_data, nm.Bar):
            return
        hi_px = _data.high.as_decimal()
        lo_px = _data.low.as_decimal()
        cl_px = _data.close.as_decimal()
        is_sub_minute = _data.bar_type.spec.aggregation == nm.BarAggregation.SECOND
        use_time_win = self.config.reference_window_ns is not None or is_sub_minute

        if use_time_win:
            win_ns = (
                int(self.config.reference_window_ns)
                if self.config.reference_window_ns is not None
                else int(self.config.reference_window_bars) * 60 * 1_000_000_000
            )
            ts_buf = self._ref_ts_prices.setdefault(sym, deque())
            while ts_buf and ts_buf[0][0] < ts_ns - win_ns:
                ts_buf.popleft()
            has_ref = len(ts_buf) >= self.config.reference_window_bars
            ref_px = sum((p for _, p in ts_buf), _ZERO) / Decimal(len(ts_buf)) if has_ref else _ZERO
        else:
            buf = self._ref_prices.setdefault(sym, deque(maxlen=self.config.reference_window_bars))
            has_ref = len(buf) >= self.config.reference_window_bars
            ref_px = sum(buf, _ZERO) / Decimal(len(buf)) if has_ref else _ZERO

        # Strictly causal check against prior rolling reference window BEFORE appending current bar.
        if (
            self.config.auto_detect_band_breach
            and has_ref
            and not self.is_halted(sym, ts_ns)
            and (not self.config.rth_only or _is_rth_et(_ns_to_et_datetime(ts_ns)))
            and ref_px > _ZERO
        ):
            band = self._band_for(sym)
            up_band = ref_px * (_ONE + band)
            lo_band = ref_px * (_ONE - band)
            if hi_px >= up_band or lo_px <= lo_band:
                end_ns = ts_ns + self.config.halt_duration_ns
                self._active_halts.setdefault(sym, []).append((ts_ns, end_ns))
                self.halt_events.append(
                    {
                        "symbol": sym,
                        "halt_start_ns": ts_ns,
                        "halt_end_ns": end_ns,
                        "reference_price": float(ref_px),
                        "band_pct": float(band),
                        "direction": "LIMIT_UP" if hi_px >= up_band else "LIMIT_DOWN",
                        "trigger_price": float(hi_px if hi_px >= up_band else lo_px),
                    }
                )
        if cl_px > _ZERO:
            if use_time_win:
                self._ref_ts_prices.setdefault(sym, deque()).append((ts_ns, cl_px))
            else:
                self._ref_prices.setdefault(
                    sym, deque(maxlen=self.config.reference_window_bars)
                ).append(cl_px)

    def process(self, _ts_now: int, _context: SimulationModuleContext) -> list[nm.Money]:
        self._current_ts_ns = max(self._current_ts_ns, int(_ts_now))
        return []

    def acknowledge(self, _outcomes: Any) -> None:
        return None

    def log_diagnostics(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 3. Dynamic Short-Borrow CTB Accrual, Locate Cap & HTB Recall Module
# ---------------------------------------------------------------------------


class ShortBorrowCtbRecallConfig(BaseModel):
    """Pydantic configuration for simulated borrow fees, locate caps and HTB recalls."""

    model_config = ConfigDict(frozen=True)

    default_annual_ctb_rate: Decimal = Field(default=Decimal("0.005"), ge=_ZERO)
    annual_ctb_rate_by_symbol: dict[str, Decimal] = Field(default_factory=dict)
    borrow_tier_by_symbol: dict[str, Literal["ETB", "HTB", "NONE"]] = Field(default_factory=dict)
    locate_cap_shares_by_symbol: dict[str, int] = Field(default_factory=dict)
    default_locate_cap_shares: int | None = Field(default=None, ge=0)
    recall_timestamps_ns_by_symbol: dict[str, tuple[int, ...]] = Field(default_factory=dict)
    recall_htb_rate_threshold: Decimal = Field(default=Decimal("0.50"), gt=_ZERO)
    recall_buyin_penalty_bps: Decimal = Field(default=Decimal("50.0"), ge=_ZERO)
    round_lot_size: int = Field(default=100, ge=1)
    accrue_same_day_intraday: bool = True

    @field_validator("annual_ctb_rate_by_symbol", mode="before")
    @classmethod
    def _norm_rates(cls, val: Any) -> dict[str, Decimal]:
        if not val:
            return {}
        return {str(k).strip().upper(): Decimal(str(v)) for k, v in dict(val).items()}

    @field_validator("borrow_tier_by_symbol", mode="before")
    @classmethod
    def _norm_tiers(cls, val: Any) -> dict[str, Literal["ETB", "HTB", "NONE"]]:
        if not val:
            return {}
        return {str(k).strip().upper(): v for k, v in dict(val).items()}

    @field_validator("locate_cap_shares_by_symbol", mode="before")
    @classmethod
    def _norm_caps(cls, val: Any) -> dict[str, int]:
        if not val:
            return {}
        out: dict[str, int] = {}
        for k, v in dict(val).items():
            iv = int(v)
            if iv < 0:
                raise ValueError(f"locate cap for {k!r} must be >= 0, got {v!r}")
            out[str(k).strip().upper()] = iv
        return out

    @field_validator("recall_timestamps_ns_by_symbol", mode="before")
    @classmethod
    def _norm_recalls(cls, val: Any) -> dict[str, tuple[int, ...]]:
        if not val:
            return {}
        return {
            str(k).strip().upper(): tuple(sorted(int(t) for t in ts_list))
            for k, ts_list in dict(val).items()
        }


class ShortBorrowCtbRecallModule(SimulationModule):
    """Short-borrow CTB accrual, locate inventory cap, and HTB recall SimulationModule.

    Return simulated cash adjustments via `SimulationModule.process()`. The local fee
    model uses the quantity rounded up to the configured lot size, the mark price,
    the annual rate and the assumed accrual days divided by 360. Recall events and
    penalties depend on the configured inputs. FINRA Rule 4560 covers reporting of
    short interest (https://www.finra.org/rules-guidance/rulebooks/finra-rules/4560).
    """

    def __init__(self, config: ShortBorrowCtbRecallConfig | None = None) -> None:
        super().__init__()
        self.config = config or ShortBorrowCtbRecallConfig()
        self._last_price: dict[str, Decimal] = {}
        self._active_short_qty: dict[str, Decimal] = {}
        self._active_long_qty: dict[str, Decimal] = {}
        self._accrued_days: set[tuple[str, date]] = set()
        self._prepaid_lots: dict[tuple[str, date, int], int] = {}
        self._recalled_symbols: set[str] = set()
        self._recall_penalties_charged: set[tuple[str, int]] = set()
        self._current_ts_ns: int = 0
        self.ctb_accruals: list[dict[str, Any]] = []
        self.recall_events: list[dict[str, Any]] = []
        self.locate_rejections: int = 0
        self.total_ctb_fee_usd: Decimal = _ZERO
        self.total_recall_penalty_usd: Decimal = _ZERO
        self.adjustment_outcomes: list[tuple[bool, str | None]] = []

    def reset(self) -> None:
        self._last_price.clear()
        self._active_short_qty.clear()
        self._active_long_qty.clear()
        self._accrued_days.clear()
        self._prepaid_lots.clear()
        self._recalled_symbols.clear()
        self._recall_penalties_charged.clear()
        self._current_ts_ns = 0
        self.ctb_accruals.clear()
        self.recall_events.clear()
        self.locate_rejections = 0
        self.total_ctb_fee_usd = _ZERO
        self.total_recall_penalty_usd = _ZERO
        self.adjustment_outcomes.clear()

    def annual_rate_for(self, symbol: str) -> Decimal:
        sym = symbol.upper()
        if self.config.borrow_tier_by_symbol.get(sym) == "NONE":
            return _ZERO
        return self.config.annual_ctb_rate_by_symbol.get(sym, self.config.default_annual_ctb_rate)

    def locate_cap_for(self, symbol: str) -> int | None:
        sym = symbol.upper()
        if self.config.borrow_tier_by_symbol.get(sym) == "NONE":
            return 0
        if sym in self.config.locate_cap_shares_by_symbol:
            return self.config.locate_cap_shares_by_symbol[sym]
        return self.config.default_locate_cap_shares

    def is_recalled(self, symbol: str) -> bool:
        return symbol.upper() in self._recalled_symbols

    def is_closing_long(self, symbol: str, sell_qty: Decimal) -> bool:
        held_long = self._active_long_qty.get(symbol.upper(), _ZERO)
        return held_long > _ZERO and sell_qty <= held_long

    def can_locate_short(
        self, symbol: str, additional_qty: Decimal, *, record_stats: bool = True
    ) -> bool:
        """Check whether `additional_qty` short shares fit within locate cap and recall state."""
        sym = symbol.upper()
        if sym in self._recalled_symbols:
            if record_stats:
                self.locate_rejections += 1
            return False
        cap = self.locate_cap_for(sym)
        if cap is None:
            return True
        cur_short = self._active_short_qty.get(sym, _ZERO)
        if cur_short + additional_qty > Decimal(cap):
            if record_stats:
                self.locate_rejections += 1
            return False
        return True

    def compute_daily_ctb_usd(
        self, *, symbol: str, short_qty: Decimal, mark_price: Decimal, session_day: date
    ) -> tuple[Decimal, int]:
        """Compute the simulated borrow fee in Decimal and round to cents."""
        rate = self.annual_rate_for(symbol)
        days = _borrow_accrual_days(session_day)
        if short_qty <= _ZERO or mark_price <= _ZERO or rate <= _ZERO:
            return _ZERO, days
        lot_qty = Decimal(_round_lot_up(short_qty, self.config.round_lot_size))
        fee = ((lot_qty * mark_price * rate) / _BORROW_DAY_COUNT) * Decimal(days)
        return fee.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), days

    def pre_process(self, _data: Any) -> None:
        sym = _extract_symbol(_data)
        ts_ns = _extract_event_ts_ns(_data)
        if sym is None or ts_ns is None:
            return
        self._current_ts_ns = max(self._current_ts_ns, ts_ns)
        if isinstance(_data, nm.Bar):
            self._last_price[sym] = _data.close.as_decimal()
        elif isinstance(_data, nm.TradeTick):
            self._last_price[sym] = _data.price.as_decimal()
        elif isinstance(_data, nm.QuoteTick):
            self._last_price[sym] = (
                _data.bid_price.as_decimal() + _data.ask_price.as_decimal()
            ) / Decimal("2")

    def process(self, _ts_now: int, _context: SimulationModuleContext) -> list[nm.Money]:
        self._current_ts_ns = max(self._current_ts_ns, int(_ts_now))
        session_day = _ns_to_et_datetime(self._current_ts_ns).date()
        self._active_short_qty.clear()
        self._active_long_qty.clear()
        adjustments: list[nm.Money] = []
        ccy = _context.base_currency or _USD

        # Activate any scheduled recalls whose timestamp has elapsed.
        for sym, recall_times in self.config.recall_timestamps_ns_by_symbol.items():
            for r_ts in recall_times:
                if self._current_ts_ns >= r_ts:
                    self._recalled_symbols.add(sym)

        for pos in _context.positions:
            if not getattr(pos, "is_open", False):
                continue
            sym = _extract_symbol(pos)
            if sym is None:
                continue
            qty = Decimal(str(pos.quantity.as_double()))
            if getattr(pos, "is_long", False):
                self._active_long_qty[sym] = qty
                continue
            if not getattr(pos, "is_short", False):
                continue

            self._active_short_qty[sym] = qty
            mark_px = self._last_price.get(sym) or Decimal(str(pos.avg_px_open))

            # 1. Daily CTB accrual (once per symbol per ET trading date). Friday's fee pays for
            #    Saturday and Sunday in advance, for the round lots that this position has then.
            day_key = (sym, session_day)
            due_qty = qty - self._prepaid_lots.get((sym, session_day, pos.ts_opened), 0)
            if (
                self.config.accrue_same_day_intraday
                and due_qty > _ZERO
                and day_key not in self._accrued_days
            ):
                due_lots = _round_lot_up(due_qty, self.config.round_lot_size)
                fee_usd, accrual_days = self.compute_daily_ctb_usd(
                    symbol=sym,
                    short_qty=due_qty,
                    mark_price=mark_px,
                    session_day=session_day,
                )
                self._accrued_days.add(day_key)
                for ahead in range(1, accrual_days):
                    paid_day = session_day + timedelta(days=ahead)
                    self._prepaid_lots[sym, paid_day, pos.ts_opened] = due_lots
                if fee_usd > _ZERO:
                    self.total_ctb_fee_usd += fee_usd
                    adjustments.append(nm.Money(-float(fee_usd), ccy))
                    self.ctb_accruals.append(
                        {
                            "symbol": sym,
                            "session_date": session_day.isoformat(),
                            "short_qty": float(due_qty),
                            "round_lot_qty": due_lots,
                            "mark_price": float(mark_px),
                            "annual_ctb_rate": float(self.annual_rate_for(sym)),
                            "accrual_days": accrual_days,
                            "fee_usd": float(fee_usd),
                        }
                    )

            # 2. Deterministic HTB recall forced buy-in simulation.
            for r_ts in self.config.recall_timestamps_ns_by_symbol.get(sym, ()):
                r_key = (sym, r_ts)
                if self._current_ts_ns >= r_ts and r_key not in self._recall_penalties_charged:
                    self._recall_penalties_charged.add(r_key)
                    self._recalled_symbols.add(sym)
                    penalty_usd = (
                        qty * mark_px * self.config.recall_buyin_penalty_bps / _BPS_DIV
                    ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    if penalty_usd > _ZERO:
                        self.total_recall_penalty_usd += penalty_usd
                        adjustments.append(nm.Money(-float(penalty_usd), ccy))
                    self.recall_events.append(
                        {
                            "symbol": sym,
                            "recall_ts_ns": r_ts,
                            "executed_ts_ns": self._current_ts_ns,
                            "short_qty": float(qty),
                            "mark_price": float(mark_px),
                            "buyin_penalty_bps": float(self.config.recall_buyin_penalty_bps),
                            "buyin_penalty_usd": float(penalty_usd),
                            "forced_buyin_triggered": True,
                        }
                    )
        return adjustments

    def acknowledge(self, _outcomes: Any) -> None:
        for outcome in _outcomes or ():
            self.adjustment_outcomes.append(
                (bool(getattr(outcome, "applied", False)), getattr(outcome, "error", None))
            )

    def log_diagnostics(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 4. Point-in-Time Corporate Actions Module (Splits / Reverse-Splits / Dividends)
# ---------------------------------------------------------------------------


class CorporateActionEvent(BaseModel):
    """Point-in-time corporate action contract (split, reverse-split, or cash dividend)."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    ex_date_iso: str
    action_type: Literal["SPLIT", "REVERSE_SPLIT", "CASH_DIVIDEND"]
    split_ratio: Decimal = Field(default=_ONE, gt=_ZERO)
    cash_dividend_per_share: Decimal = Field(default=_ZERO, ge=_ZERO)

    @field_validator("symbol", mode="before")
    @classmethod
    def _norm_sym(cls, val: Any) -> str:
        s = str(val).strip().upper()
        if not s:
            raise ValueError("CorporateActionEvent.symbol must be non-empty")
        return s

    @field_validator("ex_date_iso")
    @classmethod
    def _validate_date(cls, val: str) -> str:
        date.fromisoformat(val)
        return val


class PitCorporateActionsConfig(BaseModel):
    """Pydantic v2 config for PIT corporate actions across multi-month 1m SIP replays."""

    model_config = ConfigDict(frozen=True)

    actions: tuple[CorporateActionEvent, ...] = ()
    as_of_date_iso: str | None = None
    enforce_prewall: bool = True

    @field_validator("as_of_date_iso")
    @classmethod
    def _check_as_of(cls, val: str | None) -> str | None:
        if val is not None:
            date.fromisoformat(val)
        return val


def adjust_bars_df_pit(
    bars_df: pl.DataFrame,
    actions: Sequence[CorporateActionEvent],
    *,
    as_of_date_iso: str | None = None,
    enforce_prewall: bool = True,
) -> pl.DataFrame:
    """Apply causal PIT split / reverse-split continuity adjustments to 1m SIP OHLCV bars.

    Eliminates artificial split-date price discontinuities (e.g. 10-for-1 NVDA split dropping
    price by -90% overnight) so stops and trailing ratchets never trigger phantom stop-outs,
    while strictly refusing future actions past `as_of_date_iso` (or `DISCOVERY_WALL_ISO`).
    """
    if bars_df.is_empty() or not actions:
        return bars_df

    cutoff_iso = as_of_date_iso or DISCOVERY_WALL_ISO
    if enforce_prewall:
        assert_pre_wall_date(cutoff_iso)
    cutoff_day = date.fromisoformat(cutoff_iso)

    eligible = [
        a
        for a in actions
        if a.action_type in ("SPLIT", "REVERSE_SPLIT")
        and a.split_ratio != _ONE
        and date.fromisoformat(a.ex_date_iso) <= cutoff_day
    ]
    if not eligible:
        return bars_df

    # Compute ET calendar date for each bar so ex-date boundaries match US equity settlement.
    work = bars_df.with_columns(
        pl.from_epoch(pl.col("t_ns"), time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
        .dt.date()
        .alias("_et_date"),
        pl.col("symbol").str.to_uppercase().alias("_sym_u"),
        pl.lit(1.0).alias("_px_div"),
    )

    for act in sorted(eligible, key=lambda x: (x.symbol, x.ex_date_iso)):
        ex_day = date.fromisoformat(act.ex_date_iso)
        ratio_f = float(act.split_ratio)
        # Pre-ex-date bars are divided by split_ratio (prices) & multiplied by split_ratio (vol)
        # so the series is continuous onto the post-split basis at `ex_day`.
        cond = (pl.col("_sym_u") == act.symbol) & (pl.col("_et_date") < ex_day)
        work = work.with_columns(
            pl.when(cond)
            .then(pl.col("_px_div") * ratio_f)
            .otherwise(pl.col("_px_div"))
            .alias("_px_div")
        )

    return work.with_columns(
        (pl.col("o") / pl.col("_px_div")).alias("o"),
        (pl.col("h") / pl.col("_px_div")).alias("h"),
        (pl.col("l") / pl.col("_px_div")).alias("l"),
        (pl.col("c") / pl.col("_px_div")).alias("c"),
        (pl.col("v") * pl.col("_px_div")).alias("v"),
    ).drop(["_et_date", "_sym_u", "_px_div"])


class PitCorporateActionsModule(SimulationModule):
    """Point-in-time split, reverse-split, and cash-dividend SimulationModule.

    On split / reverse-split ex-dates:
    - Updates cumulative split continuity scale per symbol (coordinating with
      `UsEquitiesMicrostructureFillModel` so open pre-split positions and stops are evaluated
      on a consistent pre-split basis, preventing phantom stop-outs on unadjusted 1m SIP bars).
    - Coordinates with `RegShoRule201SsrModule` (if linked) so prior-close references adjust
      by the split ratio instead of triggering a false -90% SSR event.

    On cash-dividend ex-dates:
    - Credits `+qty * cash_dividend_per_share` to open LONG positions and debits
      `-qty * cash_dividend_per_share` from open SHORT positions via native `Money` adjustments.
    """

    def __init__(
        self,
        config: PitCorporateActionsConfig | None = None,
        *,
        ssr_module: RegShoRule201SsrModule | None = None,
    ) -> None:
        super().__init__()
        self.config = config or PitCorporateActionsConfig()
        self._ssr_module = ssr_module
        self._applied_split_keys: set[tuple[str, str, str]] = set()
        self._applied_div_keys: set[tuple[str, str]] = set()
        self._cumulative_split_factor: dict[str, Decimal] = {}
        self._entry_split_factor_by_symbol: dict[str, Decimal] = {}
        self._current_ts_ns: int = 0
        self.split_events: list[dict[str, Any]] = []
        self.dividend_events: list[dict[str, Any]] = []
        self.total_dividend_adjustment_usd: Decimal = _ZERO

    def reset(self) -> None:
        self._applied_split_keys.clear()
        self._applied_div_keys.clear()
        self._cumulative_split_factor.clear()
        self._entry_split_factor_by_symbol.clear()
        self._current_ts_ns = 0
        self.split_events.clear()
        self.dividend_events.clear()
        self.total_dividend_adjustment_usd = _ZERO

    def _eligible_actions(self, symbol: str) -> list[CorporateActionEvent]:
        sym = symbol.upper()
        cutoff_day = (
            date.fromisoformat(self.config.as_of_date_iso)
            if self.config.as_of_date_iso is not None
            else (date.fromisoformat(DISCOVERY_WALL_ISO) if self.config.enforce_prewall else None)
        )
        out: list[CorporateActionEvent] = []
        for act in self.config.actions:
            if act.symbol != sym:
                continue
            if cutoff_day is not None and date.fromisoformat(act.ex_date_iso) > cutoff_day:
                continue
            out.append(act)
        return out

    def cumulative_split_factor(self, symbol: str) -> Decimal:
        return self._cumulative_split_factor.get(symbol.upper(), _ONE)

    def position_price_multiplier(self, symbol: str) -> Decimal:
        """Convert post-split raw market price to the open position's entry basis."""
        sym = symbol.upper()
        entry_fac = self._entry_split_factor_by_symbol.get(sym)
        if entry_fac is None or entry_fac <= _ZERO:
            return _ONE
        cur_fac = self._cumulative_split_factor.get(sym, _ONE)
        return cur_fac / entry_fac

    def adjust_stop_price_for_split(self, symbol: str, pre_split_stop: Decimal) -> Decimal:
        """Translate a pre-split stop price onto the current post-split quote basis."""
        fac = self.position_price_multiplier(symbol)
        return pre_split_stop / fac if fac > _ZERO else pre_split_stop

    def pre_process(self, _data: Any) -> None:
        sym = _extract_symbol(_data)
        ts_ns = _extract_event_ts_ns(_data)
        if sym is None or ts_ns is None:
            return
        self._current_ts_ns = max(self._current_ts_ns, ts_ns)
        cur_day = _ns_to_et_datetime(ts_ns).date()

        for act in self._eligible_actions(sym):
            if act.action_type not in ("SPLIT", "REVERSE_SPLIT"):
                continue
            ex_day = date.fromisoformat(act.ex_date_iso)
            key = (sym, act.ex_date_iso, act.action_type)
            if cur_day >= ex_day and key not in self._applied_split_keys:
                self._applied_split_keys.add(key)
                prev_fac = self._cumulative_split_factor.get(sym, _ONE)
                new_fac = prev_fac * act.split_ratio
                self._cumulative_split_factor[sym] = new_fac
                if self._ssr_module is not None:
                    self._ssr_module.apply_split_ratio(sym, act.split_ratio)
                self.split_events.append(
                    {
                        "symbol": sym,
                        "ex_date_iso": act.ex_date_iso,
                        "action_type": act.action_type,
                        "split_ratio": float(act.split_ratio),
                        "cumulative_split_factor": float(new_fac),
                        "applied_ts_ns": ts_ns,
                    }
                )

    def process(self, _ts_now: int, _context: SimulationModuleContext) -> list[nm.Money]:
        self._current_ts_ns = max(self._current_ts_ns, int(_ts_now))
        cur_day = _ns_to_et_datetime(self._current_ts_ns).date()
        ccy = _context.base_currency or _USD
        adjustments: list[nm.Money] = []

        open_syms: set[str] = set()
        for pos in _context.positions:
            if not getattr(pos, "is_open", False):
                continue
            sym = _extract_symbol(pos)
            if sym is None:
                continue
            open_syms.add(sym)
            # Capture split factor at position open so subsequent ex-date splits stay continuous.
            self._entry_split_factor_by_symbol.setdefault(
                sym, self._cumulative_split_factor.get(sym, _ONE)
            )
            qty = Decimal(str(pos.quantity.as_double()))
            is_long = bool(getattr(pos, "is_long", False))
            for act in self._eligible_actions(sym):
                if act.action_type != "CASH_DIVIDEND" or act.cash_dividend_per_share <= _ZERO:
                    continue
                ex_day = date.fromisoformat(act.ex_date_iso)
                d_key = (sym, act.ex_date_iso)
                if cur_day >= ex_day and d_key not in self._applied_div_keys:
                    self._applied_div_keys.add(d_key)
                    gross = (qty * act.cash_dividend_per_share).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    signed_usd = gross if is_long else -gross
                    if signed_usd != _ZERO:
                        self.total_dividend_adjustment_usd += signed_usd
                        adjustments.append(nm.Money(float(signed_usd), ccy))
                    self.dividend_events.append(
                        {
                            "symbol": sym,
                            "ex_date_iso": act.ex_date_iso,
                            "side": "LONG" if is_long else "SHORT",
                            "qty": float(qty),
                            "dividend_per_share": float(act.cash_dividend_per_share),
                            "cash_adjustment_usd": float(signed_usd),
                            "applied_ts_ns": self._current_ts_ns,
                        }
                    )

        # Clear entry split basis for symbols that are now flat.
        for flat_sym in list(self._entry_split_factor_by_symbol):
            if flat_sym not in open_syms:
                del self._entry_split_factor_by_symbol[flat_sym]
        return adjustments

    def acknowledge(self, _outcomes: Any) -> None:
        return None

    def log_diagnostics(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Coordinated US-Equities Microstructure FillModel
# ---------------------------------------------------------------------------


class UsEquitiesMicrostructureFillModel(FillModel):
    """Deterministic FillModel integrating calibrated slippage/limit fills with SimulationModules.

    Enforces:
    - LULD halt freeze (empty `OrderBook`) & reopening-cross collar slippage
    - Short locate inventory caps & HTB recall blocks (`ShortBorrowCtbRecallModule`)
    - SEC Reg SHO Rule 201 uptick repricing / NBB rejection (`RegShoRule201SsrModule`)
    - PIT split-basis continuity on unadjusted bars (`PitCorporateActionsModule`)
    - TCA-calibrated probabilistic limit fill & slippage (`prob_fill_on_limit`, `prob_slippage`)
    """

    def __init__(
        self,
        *,
        prob_fill_on_limit: float = 0.85,
        prob_slippage: float = 0.35,
        slippage_bps: Decimal = _ZERO,
        random_seed: int = 42,
        ssr_module: RegShoRule201SsrModule | None = None,
        luld_module: LuldHaltReopenModule | None = None,
        borrow_module: ShortBorrowCtbRecallModule | None = None,
        corp_actions_module: PitCorporateActionsModule | None = None,
        stops_at_market_price: bool = False,
    ) -> None:
        super().__init__()
        if not (0.0 <= prob_fill_on_limit <= 1.0):
            raise ValueError(f"prob_fill_on_limit must be in [0, 1], got {prob_fill_on_limit}")
        if not (0.0 <= prob_slippage <= 1.0):
            raise ValueError(f"prob_slippage must be in [0, 1], got {prob_slippage}")
        self.prob_fill_on_limit = float(prob_fill_on_limit)
        self.prob_slippage = float(prob_slippage)
        self.slippage_bps = Decimal(str(slippage_bps))
        self.random_seed = int(random_seed)
        self._rng = random.Random(self.random_seed)  # noqa: S311
        self.ssr_module = ssr_module
        self.luld_module = luld_module
        self.borrow_module = borrow_module
        self.corp_actions_module = corp_actions_module
        self.stops_at_market_price = bool(stops_at_market_price)
        self._suppress_next_nautilus_tick_slip = False

    def is_limit_filled(self) -> bool:
        if self.prob_fill_on_limit >= 1.0:
            return True
        if self.prob_fill_on_limit <= 0.0:
            return False
        return self._rng.random() < self.prob_fill_on_limit

    def is_slipped(self) -> bool:
        if self._suppress_next_nautilus_tick_slip:
            self._suppress_next_nautilus_tick_slip = False
            return False
        if self.prob_slippage <= 0.0:
            return False
        if self.prob_slippage >= 1.0:
            return True
        return self._rng.random() < self.prob_slippage

    def fill_limit_inside_spread(self) -> bool:
        return False

    @staticmethod
    def _make_single_level_book(instrument: Any, bid_px: Decimal, ask_px: Decimal) -> nm.OrderBook:
        prec = int(instrument.price_precision)
        ob = nm.OrderBook(instrument.id, nm.BookType.L2_MBP)
        qty = nm.Quantity.from_int(_SYNTH_BOOK_QTY)
        bid_p = nm.Price.from_str(f"{bid_px:.{prec}f}")
        ask_p = nm.Price.from_str(f"{ask_px:.{prec}f}")
        ob.add(nm.BookOrder(nm.OrderSide.BUY, bid_p, qty, 1), 0, 1, 0)
        ob.add(nm.BookOrder(nm.OrderSide.SELL, ask_p, qty, 2), 0, 2, 0)
        return ob

    def get_orderbook_for_fill_simulation(
        self,
        _instrument: Any,
        _order: Any,
        _best_bid: nm.Price | None = None,
        _best_ask: nm.Price | None = None,
    ) -> nm.OrderBook | None:
        instrument, order, best_bid, best_ask = _instrument, _order, _best_bid, _best_ask
        self._suppress_next_nautilus_tick_slip = False
        sym = str(instrument.id.symbol).upper()
        prec = int(instrument.price_precision)
        tick = instrument.price_increment.as_decimal()
        bid_dec = best_bid.as_decimal() if best_bid is not None else None
        ask_dec = best_ask.as_decimal() if best_ask is not None else bid_dec
        if bid_dec is None and ask_dec is not None:
            bid_dec = ask_dec
        above_dollar_on_subpenny = prec >= 4 and (
            (bid_dec is not None and bid_dec >= _ONE) or (ask_dec is not None and ask_dec >= _ONE)
        )
        if above_dollar_on_subpenny:
            self._suppress_next_nautilus_tick_slip = True

        # 1. LULD halt freeze & reopening-cross auction collar slippage.
        if self.luld_module is not None:
            if self.luld_module.is_halted(sym):
                self.luld_module.frozen_order_attempts += 1
                return nm.OrderBook(instrument.id, nm.BookType.L2_MBP)
            if (
                self.luld_module.is_reopen_cross(sym)
                and bid_dec is not None
                and ask_dec is not None
            ):
                ref_px = bid_dec if order.side == nm.OrderSide.SELL else ask_dec
                cross_px = self.luld_module.compute_reopen_cross_price(
                    reference_price=ref_px,
                    order_side=order.side,
                    tick_size=_effective_rule612_tick(ref_px, tick),
                )
                if prec >= 4 and cross_px >= _ONE:
                    self._suppress_next_nautilus_tick_slip = True
                self.luld_module.reopen_cross_fills += 1
                if order.side == nm.OrderSide.SELL:
                    q_ask = (
                        _quantize_price(ask_dec, _RULE612_PENNY_TICK, round_up=True)
                        if (prec >= 4 and ask_dec >= _ONE)
                        else ask_dec
                    )
                    return self._make_single_level_book(instrument, cross_px, max(cross_px, q_ask))
                q_bid = (
                    _quantize_price(bid_dec, _RULE612_PENNY_TICK, round_up=False)
                    if (prec >= 4 and bid_dec >= _ONE)
                    else bid_dec
                )
                return self._make_single_level_book(instrument, min(cross_px, q_bid), cross_px)

        order_qty = Decimal(str(order.quantity.as_double()))
        is_sell = order.side == nm.OrderSide.SELL
        is_exit_tag = "ROLE=EXIT" in tuple(getattr(order, "tags", ()) or ())

        # 2. Short locate inventory cap & HTB recall gate (only on short-opening sells).
        if (
            is_sell
            and not is_exit_tag
            and self.borrow_module is not None
            and not self.borrow_module.is_closing_long(sym, order_qty)
            and not self.borrow_module.can_locate_short(sym, order_qty)
        ):
            return nm.OrderBook(instrument.id, nm.BookType.L2_MBP)

        # 3. SEC Reg SHO Rule 201 SSR uptick rule (only on short-opening sells).
        if is_sell and not is_exit_tag and self.ssr_module is not None and bid_dec is not None:
            is_long_close = self.ssr_module.is_closing_long(sym, order_qty)
            ord_px_obj = getattr(order, "price", None)
            ord_px = ord_px_obj.as_decimal() if ord_px_obj is not None else None
            is_mkt = order.order_type in (nm.OrderType.MARKET, nm.OrderType.STOP_MARKET)
            decision = self.ssr_module.evaluate_short_order(
                symbol=sym,
                ts_ns=None,
                best_bid=bid_dec,
                order_price=ord_px,
                tick_size=_effective_rule612_tick(bid_dec, tick),
                is_market=is_mkt,
                is_long_close=is_long_close,
            )
            if not decision.allowed:
                return nm.OrderBook(instrument.id, nm.BookType.L2_MBP)
            if decision.repriced_price is not None:
                up_px = decision.repriced_price
                if prec >= 4 and up_px >= _ONE:
                    self._suppress_next_nautilus_tick_slip = True
                raw_ask = ask_dec if ask_dec is not None else up_px
                q_ask = (
                    _quantize_price(raw_ask, _RULE612_PENNY_TICK, round_up=True)
                    if (prec >= 4 and raw_ask >= _ONE)
                    else raw_ask
                )
                eff_ask = max(up_px, q_ask)
                return self._make_single_level_book(instrument, up_px, eff_ask)

        # 4. PIT corporate-action split continuity for open pre-split positions on raw bars.
        if self.corp_actions_module is not None and bid_dec is not None and ask_dec is not None:
            split_mult = self.corp_actions_module.position_price_multiplier(sym)
            if split_mult != _ONE:
                raw_bid = bid_dec * split_mult
                raw_ask = ask_dec * split_mult
                adj_bid = _quantize_price(
                    raw_bid, _effective_rule612_tick(raw_bid, tick), round_up=False
                )
                adj_ask = _quantize_price(
                    raw_ask, _effective_rule612_tick(raw_ask, tick), round_up=True
                )
                if prec >= 4 and (adj_bid >= _ONE or adj_ask >= _ONE):
                    self._suppress_next_nautilus_tick_slip = True
                return self._make_single_level_book(instrument, adj_bid, max(adj_bid, adj_ask))

        # 5. Optional explicit bps adverse slippage on aggressive market/stop orders.
        if (
            self.slippage_bps > _ZERO
            and bid_dec is not None
            and ask_dec is not None
            and order.order_type in (nm.OrderType.MARKET, nm.OrderType.STOP_MARKET)
        ):
            slip_frac = self.slippage_bps / _BPS_DIV
            if is_sell:
                raw_bid = bid_dec * (_ONE - slip_frac)
                eff_tk = _effective_rule612_tick(max(bid_dec, raw_bid), tick)
                slipped_bid = _quantize_price(max(eff_tk, raw_bid), eff_tk, round_up=False)
                q_ask = (
                    _quantize_price(ask_dec, _RULE612_PENNY_TICK, round_up=True)
                    if (prec >= 4 and ask_dec >= _ONE)
                    else ask_dec
                )
                if prec >= 4 and (slipped_bid >= _ONE or q_ask >= _ONE):
                    self._suppress_next_nautilus_tick_slip = True
                return self._make_single_level_book(
                    instrument, slipped_bid, max(slipped_bid, q_ask)
                )
            raw_ask = ask_dec * (_ONE + slip_frac)
            eff_tk = _effective_rule612_tick(max(ask_dec, raw_ask), tick)
            slipped_ask = _quantize_price(raw_ask, eff_tk, round_up=True)
            q_bid = (
                _quantize_price(bid_dec, _RULE612_PENNY_TICK, round_up=False)
                if (prec >= 4 and bid_dec >= _ONE)
                else bid_dec
            )
            if prec >= 4 and (q_bid >= _ONE or slipped_ask >= _ONE):
                self._suppress_next_nautilus_tick_slip = True
            return self._make_single_level_book(instrument, min(q_bid, slipped_ask), slipped_ask)

        # 6. Reg-NMS Rule 612: on prec>=4 instruments at/above $1.00, always return a
        #    $0.01-quantized single-level OrderBook and suppress Nautilus's 0.0001 tick slip.
        if above_dollar_on_subpenny and bid_dec is not None and ask_dec is not None:
            q_bid = (
                _quantize_price(bid_dec, _RULE612_PENNY_TICK, round_up=False)
                if bid_dec >= _ONE
                else bid_dec
            )
            q_ask = (
                _quantize_price(ask_dec, _RULE612_PENNY_TICK, round_up=True)
                if ask_dec >= _ONE
                else ask_dec
            )
            if (
                self.prob_slippage > 0.0
                and order.order_type in (nm.OrderType.MARKET, nm.OrderType.STOP_MARKET)
                and (self.prob_slippage >= 1.0 or self._rng.random() < self.prob_slippage)
            ):
                if is_sell and q_bid >= _ONE:
                    slipped_bid = q_bid - _RULE612_PENNY_TICK
                    if slipped_bid >= _ONE:
                        q_bid = slipped_bid
                elif not is_sell and q_ask >= _ONE:
                    q_ask = q_ask + _RULE612_PENNY_TICK
            return self._make_single_level_book(instrument, q_bid, max(q_bid, q_ask))

        # 7. Optional: a stop trades at the best price, as in step 6 and with NautilusTrader's
        #    `BestPriceFillModel`. Otherwise it gets its own price if the bar moves through it.
        if (
            self.stops_at_market_price
            and order.order_type == nm.OrderType.STOP_MARKET
            and best_bid is not None
            and best_ask is not None
        ):
            return self._make_single_level_book(
                instrument, best_bid.as_decimal(), best_ask.as_decimal()
            )
        return None


def build_us_equities_sim_modules(
    *,
    ssr_config: RegShoRule201SsrConfig | None = None,
    luld_config: LuldHaltReopenConfig | None = None,
    borrow_config: ShortBorrowCtbRecallConfig | None = None,
    corp_actions_config: PitCorporateActionsConfig | None = None,
    enable_ssr: bool = True,
    enable_luld: bool = True,
    enable_borrow: bool = True,
    enable_corp_actions: bool = True,
) -> tuple[SimulationModule, ...]:
    """Assemble the configured US-equities NautilusTrader v2 SimulationModule suite.

    Orders `PitCorporateActionsModule` ahead of `RegShoRule201SsrModule` so split ex-dates
    adjust prior-close references before Rule 201 drop thresholds are checked.
    """
    modules: list[SimulationModule] = []
    ssr_mod = RegShoRule201SsrModule(ssr_config) if enable_ssr else None
    if enable_corp_actions:
        modules.append(PitCorporateActionsModule(corp_actions_config, ssr_module=ssr_mod))
    if ssr_mod is not None:
        modules.append(ssr_mod)
    if enable_luld:
        modules.append(LuldHaltReopenModule(luld_config))
    if enable_borrow:
        modules.append(ShortBorrowCtbRecallModule(borrow_config))
    return tuple(modules)
