"""TDD & adversarial regression suite for Wave 32 Real-SIP Alert-Time NBBO + 1m Forward Bar Capture
and Collared-Stop Execution Engine (P0-1 through P0-5 + Opus 5.5 R1 2 P0 / 17 P1 hardening).

Run under both normal Python and ``python -O`` to prove zero ``assert``-only invariants.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
from alpaca.common.enums import Sort
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.timeframe import TimeFrame
from pydantic import ValidationError

import tier0_sota.tv.sip_alert_outcome_capture as sip_cap
from tier0_sota.discovery import get_xnys_calendar
from tier0_sota.tv.post_alert_grader import compute_monotonic_optuna_objective_bps
from tier0_sota.tv.sip_alert_outcome_capture import (
    ALLOWED_PROMOTION_DATA_ORIGINS,
    ALLOWED_SIP_FEEDS,
    EXPECTED_RISK_KERNEL_SHA256,
    LIVE_EXECUTION_ENABLED,
    MAC_BROKER_PORTS,
    MAX_CPCV_PBO_EXCLUSIVE,
    MIN_PER_TRACK_COVERAGE,
    MIN_PER_TRACK_MATURE_N,
    MIN_PER_TRACK_NYSE_SESSIONS,
    MIN_SYMBOL_QUARANTINE_N,
    NEAR_DUPLICATE_WINDOW_SEC,
    ORDER_ELIGIBLE,
    PAPER_ONLY,
    SEMI_AUTO_CONFIRMED,
    TRACK_1_STOP_LIMIT_COLLAR_BPS,
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
    TRACK_2_STOP_LIMIT_COLLAR_BPS,
    AlpacaReadTokenBucket,
    AlpacaSipCaptureAdapter,
    CanonicalAlertEvent,
    EntrySipQuote,
    ForwardSipBar,
    IntegerShareAllocationError,
    MissingExitQuoteError,
    NbboQuote,
    PaperLaneQuarantinePolicy,
    PromotionGateRejectedError,
    RiskKernelImmutabilityError,
    SealedHoldoutViolationError,
    ShortEligibilityError,
    SipCaptureStore,
    SipHorizonOutcomeRecord,
    SymbolQuarantineEntry,
    XnysCalendarLookupResult,
    allocate_integer_tranches,
    assert_not_sealed_holdout,
    assert_promotion_dataset_accepted,
    ceil_minute_utc,
    compute_canonical_event_id,
    compute_dataset_sha256,
    compute_et_rth_close_utc,
    compute_per_event_content_fingerprints,
    compute_realized_execution_costs,
    compute_wilson_ci,
    evaluate_horizon_outcome,
    evaluate_paper_lane_entry_gate,
    evaluate_per_track_readiness,
    evaluate_promotion_dataset_gate,
    evaluate_symbol_quarantines,
    is_stressed_lossless_breakeven,
    lookup_previous_xnys_session,
    resample_forward_bars_polars,
    resolve_event_side_from_parent_config,
    resolve_stop_limit_collar_bps,
    select_session_feed_plan,
    simulate_collared_stop_execution,
    validate_entry_nbbo_quote,
    verify_risk_kernel_sha256,
)


class _FakeClock:
    """Deterministic monotonic clock & sleeper for zero-sleep rate-pacing tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@dataclass
class _StubQuoteObj:
    bid_price: float
    ask_price: float
    timestamp: datetime
    bid_size: int = 100
    ask_size: int = 100


@dataclass
class _StubTradeObj:
    price: float
    timestamp: datetime
    size: int = 100


@dataclass
class _StubBarObj:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: float | None = None
    trade_count: int = 10


@dataclass
class _StubAssetObj:
    symbol: str
    shortable: bool
    easy_to_borrow: bool


class _StubDataClient:
    """Records alpaca-py request objects without performing any network I/O."""

    def __init__(
        self,
        *,
        quotes: dict[str, list[Any]] | None = None,
        trades: dict[str, list[Any]] | None = None,
        bars: dict[str, list[Any]] | None = None,
        daily_bars: dict[str, list[Any]] | None = None,
        latest_quotes: dict[str, Any] | None = None,
    ) -> None:
        self.quotes = quotes or {}
        self.trades = trades or {}
        self.bars = bars or {}
        self.daily_bars = daily_bars or {}
        self.latest_quotes = latest_quotes or {}
        self.quote_requests: list[Any] = []
        self.trade_requests: list[Any] = []
        self.bar_requests: list[Any] = []
        self.latest_quote_requests: list[Any] = []

    def get_stock_quotes(self, request: Any) -> Any:
        self.quote_requests.append(request)
        syms = (
            [request.symbol_or_symbols]
            if isinstance(request.symbol_or_symbols, str)
            else list(request.symbol_or_symbols)
        )
        req_end = request.end.replace(tzinfo=UTC) if request.end is not None else None
        req_start = request.start.replace(tzinfo=UTC) if request.start is not None else None
        out: dict[str, list[Any]] = {}
        for s in syms:
            cands = list(self.quotes.get(s, ()))
            if req_start is not None and req_end is not None:
                cands = [q for q in cands if req_start <= q.timestamp.astimezone(UTC) <= req_end]
            cands.sort(key=lambda q: q.timestamp, reverse=(request.sort == Sort.DESC))
            if request.limit is not None:
                cands = cands[: request.limit]
            out[s] = cands
        return type("_Resp", (), {"data": out})()

    def get_stock_trades(self, request: Any) -> Any:
        self.trade_requests.append(request)
        syms = (
            [request.symbol_or_symbols]
            if isinstance(request.symbol_or_symbols, str)
            else list(request.symbol_or_symbols)
        )
        return type("_Resp", (), {"data": {s: list(self.trades.get(s, ())) for s in syms}})()

    def get_stock_bars(self, request: Any) -> Any:
        self.bar_requests.append(request)
        syms = (
            [request.symbol_or_symbols]
            if isinstance(request.symbol_or_symbols, str)
            else list(request.symbol_or_symbols)
        )
        is_day = str(request.timeframe) == str(TimeFrame.Day)
        source_map = self.daily_bars if is_day else self.bars
        req_start = request.start.replace(tzinfo=UTC) if request.start is not None else None
        req_end = request.end.replace(tzinfo=UTC) if request.end is not None else None
        out: dict[str, list[Any]] = {}
        for s in syms:
            cands = list(source_map.get(s, ()))
            if not is_day and req_start is not None and req_end is not None:
                cands = [b for b in cands if req_start <= b.timestamp.astimezone(UTC) <= req_end]
            out[s] = cands
        return type("_Resp", (), {"data": out})()

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        self.latest_quote_requests.append(request)
        syms = (
            [request.symbol_or_symbols]
            if isinstance(request.symbol_or_symbols, str)
            else list(request.symbol_or_symbols)
        )
        return {s: self.latest_quotes[s] for s in syms if s in self.latest_quotes}


class _StubTradingClient:
    def __init__(self, assets: dict[str, _StubAssetObj]) -> None:
        self.assets = assets
        self.requested_symbols: list[str] = []

    def get_asset(self, symbol: str) -> _StubAssetObj:
        self.requested_symbols.append(symbol)
        return self.assets[symbol]


def _make_event_id(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _xnys_prior_daily_bars(
    *,
    prior_sessions: list[tuple[int, int, int]],
    high: float = 102.0,
    low: float = 99.0,
    close: float = 101.0,
) -> list[_StubBarObj]:
    return [
        _StubBarObj(
            timestamp=datetime(y, m, d, 14, 30, 0, tzinfo=UTC),
            open=100.0,
            high=high,
            low=low,
            close=close,
            volume=1_000_000,
        )
        for y, m, d in prior_sessions
    ]


# 16 consecutive XNYS trading days ending 2026-12-15 (prior to 2026-12-16)
_XNYS_16_DAYS_TO_DEC15: list[tuple[int, int, int]] = [
    (2026, 11, 23),
    (2026, 11, 24),
    (2026, 11, 25),
    (2026, 11, 27),
    (2026, 11, 30),
    (2026, 12, 1),
    (2026, 12, 2),
    (2026, 12, 3),
    (2026, 12, 4),
    (2026, 12, 7),
    (2026, 12, 8),
    (2026, 12, 9),
    (2026, 12, 10),
    (2026, 12, 11),
    (2026, 12, 14),
    (2026, 12, 15),
]


def _make_bar(
    symbol: str,
    open_ts: datetime,
    *,
    o: str,
    h: str,
    lo: str,
    c: str,
    v: int = 1000,
    feed: str = "sip",
    attested: bool = True,
    exit_bid: str | None = None,
    exit_ask: str | None = None,
) -> ForwardSipBar:
    eb = Decimal(exit_bid) if exit_bid is not None else None
    ea = Decimal(exit_ask) if exit_ask is not None else None
    return ForwardSipBar(
        symbol=symbol,
        bar_open_ts_utc=open_ts,
        bar_interval_sec=60,
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(lo),
        close=Decimal(c),
        volume=v,
        vwap=Decimal(c),
        exit_bid=eb,
        exit_ask=ea,
        feed=feed,
        attested=attested,
    )


# ---------------------------------------------------------------------------
# 0. Safety, Immutable Risk Kernel, and Sealed Holdout Invariants (P1-1, P1-2)
# ---------------------------------------------------------------------------


def test_immutable_safety_locks_and_risk_kernel_sha256(tmp_path: Path) -> None:
    assert PAPER_ONLY is True
    assert LIVE_EXECUTION_ENABLED is False
    assert ORDER_ELIGIBLE is False
    assert SEMI_AUTO_CONFIRMED is False
    assert MAC_BROKER_PORTS == 0

    digest = verify_risk_kernel_sha256()
    assert digest == EXPECTED_RISK_KERNEL_SHA256

    tampered = tmp_path / "risk.py"
    tampered.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RiskKernelImmutabilityError):
        verify_risk_kernel_sha256(tampered)

    # P1-2: Promotion gate MUST NOT accept a risk_kernel_path override
    sig_gate = inspect.signature(evaluate_promotion_dataset_gate)
    sig_assert = inspect.signature(assert_promotion_dataset_accepted)
    assert "risk_kernel_path" not in sig_gate.parameters
    assert "risk_kernel_path" not in sig_assert.parameters


def test_sealed_holdout_ban_boundaries_utc_and_et() -> None:
    assert_not_sealed_holdout(datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC), context="prewall")
    assert_not_sealed_holdout(datetime(2026, 10, 16, 4, 0, 0, tzinfo=UTC), context="post_holdout")
    assert_not_sealed_holdout(datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC), context="prospective")

    for bad_ts in (
        datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC),
        datetime(2026, 10, 15, 23, 59, 59, tzinfo=UTC),
        datetime(2026, 10, 16, 0, 0, 0, tzinfo=UTC),
    ):
        with pytest.raises(SealedHoldoutViolationError):
            assert_not_sealed_holdout(bad_ts, context="holdout_probe")


# ---------------------------------------------------------------------------
# P0-1: 4 DuckDB Tables, Holdout SQL CHECK, Immutability, ffill Persistence,
# Alpaca Entry/Exit NBBO Capture, Watermark Grace, Parent Side Binding, 10rpm
# ---------------------------------------------------------------------------


def test_p0_1_four_duckdb_tables_sql_holdout_checks_immutability_and_parquet_mirror(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sip_capture.duckdb"
    parquet_root = tmp_path / "parquet"
    con = duckdb.connect(str(db_path))
    try:
        store = SipCaptureStore(con)
        tables = {
            row[0]
            for row in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert {
            "alert_events_canonical",
            "alert_entry_sip_quotes",
            "alert_forward_sip_bars",
            "alert_sip_outcomes",
        }.issubset(tables)

        # Verify SQL CHECK constraints (side, track, bar_interval_sec, and UTC+ET holdout ban!)
        with pytest.raises(duckdb.ConstraintException):
            con.execute(
                "INSERT INTO alert_events_canonical "
                "(event_id, source, symbol, side, track, fired_at_utc, session, data_origin) "
                "VALUES ('bad1', 'src', 'NVDA', 'BUY', 1, "
                "TIMESTAMPTZ '2026-12-16 15:00:00+00', 'RTH', 'LIVE_SIP_PROSPECTIVE')"
            )
        with pytest.raises(duckdb.ConstraintException):
            con.execute(
                "INSERT INTO alert_events_canonical "
                "(event_id, source, symbol, side, track, fired_at_utc, session, data_origin) "
                "VALUES ('bad2', 'src', 'NVDA', 'LONG', 3, "
                "TIMESTAMPTZ '2026-12-16 15:00:00+00', 'RTH', 'LIVE_SIP_PROSPECTIVE')"
            )
        # P1-1: Raw SQL insert of holdout event (both UTC and ET tail) rejected by DuckDB CHECK!
        with pytest.raises(duckdb.ConstraintException):
            con.execute(
                "INSERT INTO alert_events_canonical "
                "(event_id, source, symbol, side, track, fired_at_utc, session, data_origin) "
                "VALUES ('hold1', 'src', 'NVDA', 'LONG', 1, "
                "TIMESTAMPTZ '2026-10-08 15:00:00+00', 'RTH', 'LIVE_SIP_PROSPECTIVE')"
            )
        with pytest.raises(duckdb.ConstraintException):
            con.execute(
                "INSERT INTO alert_events_canonical "
                "(event_id, source, symbol, side, track, fired_at_utc, session, data_origin) "
                "VALUES ('hold2', 'src', 'NVDA', 'LONG', 1, "
                "TIMESTAMPTZ '2026-10-16 00:00:00+00', 'RTH', 'LIVE_SIP_PROSPECTIVE')"
            )
        with pytest.raises(duckdb.ConstraintException):
            con.execute(
                "INSERT INTO alert_forward_sip_bars "
                "(symbol, bar_open_ts_utc, bar_interval_sec, open, high, low, close, "
                "volume, feed, attested) "
                "VALUES ('NVDA', TIMESTAMPTZ '2026-12-16 15:01:00+00', 300, "
                "10, 11, 9, 10, 100, 'sip', true)"
            )

        # P1-14: Omitting data_origin on CanonicalAlertEvent MUST fail closed!
        with pytest.raises(ValidationError):
            CanonicalAlertEvent.model_validate(
                {
                    "event_id": _make_event_id("NO_ORIGIN"),
                    "source": "tv_cloud",
                    "symbol": "NVDA",
                    "side": "LONG",
                    "track": 1,
                    "fired_at_utc": datetime(2026, 12, 16, 15, 0, 15, tzinfo=UTC),
                }
            )

        # P2: Unsafe source partition name rejected at model validation
        with pytest.raises(ValidationError):
            CanonicalAlertEvent(
                event_id=_make_event_id("TRAVERSAL"),
                source="../../etc",
                symbol="NVDA",
                side="LONG",
                track=1,
                fired_at_utc=datetime(2026, 12, 16, 15, 0, 15, tzinfo=UTC),
                data_origin="LIVE_SIP_PROSPECTIVE",
            )

        fired_at = datetime(2026, 12, 16, 15, 0, 15, tzinfo=UTC)
        ev = CanonicalAlertEvent(
            event_id=_make_event_id("NVDA|2026-12-16T15:00:15Z"),
            source="tv_cloud_alerts_live_cache",
            symbol="NVDA",
            side="LONG",
            track=1,
            fired_at_utc=fired_at,
            intake_ts_utc=fired_at + timedelta(seconds=2),
            confirm_delay_sec=42.0,
            preset_id="preset_nvda_1",
            parent_alert_id="6251444736",
            condition_type="moving_up_percents",
            data_origin="LIVE_SIP_PROSPECTIVE",
        )
        assert ev.resolved_session == "RTH"
        store.upsert_alert_event(ev)

        quote = validate_entry_nbbo_quote(
            event_id=ev.event_id,
            feed="sip",
            bid=Decimal("140.00"),
            ask=Decimal("140.04"),
            quote_ts_utc=fired_at - timedelta(seconds=3),
            alert_ts_utc=fired_at,
            last=Decimal("140.02"),
            natr_pct=Decimal("0.0210"),
            ssr_active=False,
            shortable=True,
            easy_to_borrow=True,
            htb_borrow_bps=Decimal("30"),
        )
        store.upsert_entry_sip_quote(quote)

        first_bar_open = ceil_minute_utc(fired_at)
        assert first_bar_open == datetime(2026, 12, 16, 15, 1, 0, tzinfo=UTC)
        assert ceil_minute_utc(first_bar_open) == first_bar_open

        bars = [
            _make_bar(
                "NVDA",
                first_bar_open + timedelta(minutes=i),
                o="140.05",
                h="141.00",
                lo="139.90",
                c="140.80",
                exit_bid="140.78",
                exit_ask="140.82",
            )
            for i in range(5)
        ]
        assert store.upsert_forward_sip_bars(bars) == 5
        assert store.upsert_forward_sip_bars(bars) == 0  # idempotent count

        pending = evaluate_horizon_outcome(
            event=ev,
            entry_quote=quote,
            forward_bars=bars[:2],
            horizon="5m",
            now_utc=first_bar_open + timedelta(minutes=3),
        )
        assert pending.maturity_state == "PENDING_MATURITY"
        assert pending.fwd_return_bps is None
        store.upsert_sip_outcome(pending)

        mature = evaluate_horizon_outcome(
            event=ev,
            entry_quote=quote,
            forward_bars=bars,
            horizon="5m",
            now_utc=first_bar_open + timedelta(minutes=6),
        )
        assert mature.maturity_state == "MATURE_GRADED"
        assert mature.fwd_return_bps is not None and mature.fwd_return_bps > Decimal("0")
        assert mature.net_return_bps is not None
        store.upsert_sip_outcome(mature)

        # Terminal row immutability check + SipHorizonOutcomeRecord model invariant (P2 #2)
        with pytest.raises(ValidationError, match="requires non-null net_return_bps"):
            SipHorizonOutcomeRecord(
                event_id=ev.event_id,
                horizon="5m",
                maturity_state="MATURE_GRADED",
                bars_evaluated=5,
                expected_bars=5,
                execution_state="HELD_TO_HORIZON",
                net_return_bps=None,
                graded_at=first_bar_open + timedelta(minutes=6),
            )
        attempted_overwrite = mature.model_copy(
            update={
                "maturity_state": "MISSING_DATA_SHORTFALL",
                "fwd_return_bps": None,
                "net_return_bps": None,
            }
        )
        store.upsert_sip_outcome(attempted_overwrite)

        row = con.execute(
            "SELECT maturity_state, fwd_return_bps, ffill_no_trade FROM alert_sip_outcomes "
            "WHERE event_id = ? AND horizon = '5m'",
            [ev.event_id],
        ).fetchone()
        assert row is not None
        assert row[0] == "MATURE_GRADED"
        assert row[1] is not None
        assert row[2] is False

        mirrored = store.mirror_to_parquet(parquet_root)
        assert set(mirrored.keys()) == {
            "alert_events_canonical",
            "alert_entry_sip_quotes",
            "alert_forward_sip_bars",
            "alert_sip_outcomes",
        }
        for table_name, paths in mirrored.items():
            assert len(paths) >= 1, f"expected parquet files for {table_name}"
            for p in paths:
                assert p.is_file()
                assert pl.read_parquet(p).height >= 1
        assert list(parquet_root.rglob("*.tmp")) == []
    finally:
        con.close()


def test_p0_2_end_to_end_capture_then_evaluate_no_injected_exit_quotes_jbl_gap() -> None:
    """P0-2 + P1-7 end-to-end: capture -> evaluate with ZERO hand-injected exit quotes."""
    # JBL fires at 08:23:10 ET (13:23:10 UTC) PRE_MARKET, session omitted -> auto-derives PRE_MARKET
    jbl_ts = datetime(2026, 12, 16, 13, 23, 10, tzinfo=UTC)
    ev = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="staged_tv_presets",
            symbol="JBL",
            side="LONG",
            fired_at_utc=jbl_ts,
        ),
        source="staged_tv_presets",
        symbol="JBL",
        side="LONG",
        track=1,
        fired_at_utc=jbl_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    assert ev.resolved_session == "PRE_MARKET"

    # P1-7: Passing contradictory session="RTH" for 08:23 ET alert MUST fail closed!
    with pytest.raises(ValidationError, match="contradicts fired_at_utc"):
        CanonicalAlertEvent(
            event_id=ev.event_id,
            source="staged_tv_presets",
            symbol="JBL",
            side="LONG",
            track=1,
            fired_at_utc=jbl_ts,
            session="RTH",
            data_origin="LIVE_SIP_PROSPECTIVE",
        )

    first_open = ceil_minute_utc(jbl_ts)  # 13:24:00Z
    bar_close_1m = first_open + timedelta(minutes=1)  # 13:25:00Z
    daily = _xnys_prior_daily_bars(prior_sessions=_XNYS_16_DAYS_TO_DEC15)
    raw_1m = [
        _StubBarObj(
            timestamp=first_open,
            open=272.35,
            high=273.00,
            low=271.80,
            close=272.80,
            volume=5000,
        )
    ]
    client = _StubDataClient(
        quotes={
            "JBL": [
                _StubQuoteObj(
                    bid_price=280.90,
                    ask_price=281.00,
                    timestamp=jbl_ts - timedelta(seconds=3),
                ),
                _StubQuoteObj(
                    bid_price=272.70,
                    ask_price=272.90,
                    timestamp=bar_close_1m - timedelta(seconds=2),
                ),
            ]
        },
        trades={"JBL": [_StubTradeObj(price=280.95, timestamp=jbl_ts - timedelta(seconds=2))]},
        daily_bars={"JBL": daily},
        bars={"JBL": raw_1m},
    )
    clock = _FakeClock()
    bucket = AlpacaReadTokenBucket(
        max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
    )
    adapter = AlpacaSipCaptureAdapter(
        data_client=client,
        trading_client=_StubTradingClient(
            {"JBL": _StubAssetObj(symbol="JBL", shortable=True, easy_to_borrow=True)}
        ),
        token_bucket=bucket,
    )

    entry_q = adapter.capture_entry_sip_quote(
        event_id=ev.event_id,
        symbol="JBL",
        alert_ts_utc=jbl_ts,
        htb_borrow_bps=Decimal("0"),
    )
    assert entry_q.quote_book_state == "TWO_SIDED_VALID"
    assert entry_q.natr_pct is not None

    # Capture forward bars WITHOUT hand-injected exit quotes; attach exit NBBO via adapter!
    now_eval = first_open + timedelta(minutes=5)
    bars_map = adapter.capture_forward_sip_bars(
        symbols=["JBL"],
        start_utc=jbl_ts,
        now_utc=now_eval,
        attach_exit_nbbo_at_minutes=(1,),
    )
    assert len(bars_map["JBL"]) == 1
    assert bars_map["JBL"][0].exit_bid == Decimal("272.700000")
    assert bars_map["JBL"][0].exit_ask == Decimal("272.900000")
    assert bars_map["JBL"][0].exit_spread_bps is not None

    outcome = evaluate_horizon_outcome(
        event=ev,
        entry_quote=entry_q,
        forward_bars=bars_map["JBL"],
        horizon="1m",
        now_utc=now_eval,
        capture_watermark_utc=now_eval,
        exit_quote_resolver=adapter.resolve_bar_exit_nbbo,
    )
    assert outcome.maturity_state == "MATURE_GRADED"
    assert outcome.execution_state == "UNFILLED_COLLAR_EXPOSURE"
    assert outcome.unfilled_collar_exposure is True
    assert outcome.net_return_bps is not None and outcome.net_return_bps < Decimal("-250")

    # Without exit NBBO (neither on bar nor via resolver), MUST degrade to MISSING_DATA_SHORTFALL!
    bare_bars = adapter.capture_forward_sip_bars(
        symbols=["JBL"],
        start_utc=jbl_ts,
        now_utc=now_eval,
        attach_exit_nbbo_at_minutes=(),
    )
    missing_exit_outcome = evaluate_horizon_outcome(
        event=ev,
        entry_quote=entry_q,
        forward_bars=bare_bars["JBL"],
        horizon="1m",
        now_utc=now_eval,
        capture_watermark_utc=now_eval,
        exit_quote_resolver=None,
    )
    assert missing_exit_outcome.maturity_state == "MISSING_DATA_SHORTFALL"
    assert missing_exit_outcome.net_return_bps is None


def test_p0_1_p1_10_alpaca_adapter_same_day_ssr_and_stale_daily_session_gap() -> None:
    """P1-10: Same-day RTH -10% drop triggers SSR; stale daily gap yields ssr_active=None."""
    rth_ts = datetime(2026, 12, 16, 15, 30, 0, tzinfo=UTC)  # 10:30 ET RTH
    assert select_session_feed_plan(rth_ts) == ("RTH", (DataFeed.SIP,))
    assert select_session_feed_plan(datetime(2026, 12, 17, 1, 30, 0, tzinfo=UTC)) == (
        "OVERNIGHT",
        (DataFeed.BOATS,),
    )
    assert select_session_feed_plan(datetime(2026, 12, 17, 3, 0, 0, tzinfo=UTC)) == (
        "OVERNIGHT",
        (DataFeed.SIP, DataFeed.BOATS),
    )

    # Prior close is $10.00; today's 10:15 ET RTH bar hits low $8.80 (<= $9.00) -> same-day SSR!
    daily_ok = _xnys_prior_daily_bars(
        prior_sessions=_XNYS_16_DAYS_TO_DEC15, high=10.20, low=9.80, close=10.00
    )
    same_day_drop = [
        _StubBarObj(
            timestamp=datetime(2026, 12, 16, 15, 15, 0, tzinfo=UTC),
            open=9.50,
            high=9.60,
            low=8.80,
            close=8.95,
            volume=200_000,
        )
    ]
    clock = _FakeClock()
    client = _StubDataClient(
        quotes={
            "AG": [
                _StubQuoteObj(
                    bid_price=8.94, ask_price=8.96, timestamp=rth_ts - timedelta(seconds=2)
                )
            ]
        },
        trades={"AG": [_StubTradeObj(price=8.95, timestamp=rth_ts - timedelta(seconds=1))]},
        daily_bars={"AG": daily_ok},
        bars={"AG": same_day_drop},
    )
    adapter = AlpacaSipCaptureAdapter(
        data_client=client,
        trading_client=_StubTradingClient(
            {"AG": _StubAssetObj(symbol="AG", shortable=True, easy_to_borrow=True)}
        ),
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )
    q_ssr = adapter.capture_entry_sip_quote(
        event_id=_make_event_id("AG|SSR"),
        symbol="AG",
        alert_ts_utc=rth_ts,
        htb_borrow_bps=Decimal("30"),
    )
    assert q_ssr.ssr_active is True
    assert q_ssr.natr_pct is not None and q_ssr.natr_pct > Decimal("0")

    # Stale daily bars (missing Dec 15 session!) -> ssr_active MUST be None (fail-closed for SHORT)
    stale_daily = _xnys_prior_daily_bars(prior_sessions=_XNYS_16_DAYS_TO_DEC15[:-1])
    client_stale = _StubDataClient(
        quotes=client.quotes,
        trades=client.trades,
        daily_bars={"AG": stale_daily},
        bars={"AG": []},
    )
    adapter_stale = AlpacaSipCaptureAdapter(
        data_client=client_stale,
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )
    q_stale = adapter_stale.capture_entry_sip_quote(
        event_id=_make_event_id("AG|STALE_DAILY"),
        symbol="AG",
        alert_ts_utc=rth_ts,
    )
    assert q_stale.ssr_active is None


def test_p0_1_p1_3_entry_quote_invariants_freshness_recheck_and_event_id_match() -> None:
    alert_ts = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)
    ev_id = _make_event_id("TEST|Q")

    # P1-3: EntrySipQuote model validator rejects TWO_SIDED_VALID with missing quote_ts_utc!
    with pytest.raises(ValidationError, match="requires quote_ts_utc"):
        EntrySipQuote(
            event_id=ev_id,
            feed="sip",
            bid=Decimal("10.00"),
            ask=Decimal("10.02"),
            mid=Decimal("10.01"),
            spread_bps=Decimal("19.98"),
            quote_book_state="TWO_SIDED_VALID",
            quote_ts_utc=None,
        )

    # Valid quote at 60s; stale at 61s; future -> lookahead
    ok = validate_entry_nbbo_quote(
        event_id=ev_id,
        feed="sip",
        bid=Decimal("10.00"),
        ask=Decimal("10.02"),
        quote_ts_utc=alert_ts - timedelta(seconds=60),
        alert_ts_utc=alert_ts,
    )
    assert ok.quote_book_state == "TWO_SIDED_VALID"

    stale = validate_entry_nbbo_quote(
        event_id=ev_id,
        feed="sip",
        bid=Decimal("10.00"),
        ask=Decimal("10.02"),
        quote_ts_utc=alert_ts - timedelta(seconds=61),
        alert_ts_utc=alert_ts,
    )
    assert stale.quote_book_state == "STALE"

    future = validate_entry_nbbo_quote(
        event_id=ev_id,
        feed="sip",
        bid=Decimal("10.00"),
        ask=Decimal("10.02"),
        quote_ts_utc=alert_ts + timedelta(seconds=1),
        alert_ts_utc=alert_ts,
    )
    assert future.quote_book_state == "CAUSAL_LOOKAHEAD_REJECTED"

    # P1-3: Re-check freshness against event.fired_at_utc & enforce event_id match in evaluator!
    ev = CanonicalAlertEvent(
        event_id=ev_id,
        source="tv_grand_rank_alerts",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=alert_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    # Quote valid at alert_ts - 10m, falsely paired with alert_ts
    stale_paired = validate_entry_nbbo_quote(
        event_id=ev_id,
        feed="sip",
        bid=Decimal("10.00"),
        ask=Decimal("10.02"),
        quote_ts_utc=alert_ts - timedelta(minutes=10),
        alert_ts_utc=alert_ts - timedelta(minutes=10),
        natr_pct=Decimal("0.02"),
    )
    res_stale = evaluate_horizon_outcome(
        event=ev,
        entry_quote=stale_paired,
        forward_bars=[],
        horizon="1m",
        now_utc=alert_ts + timedelta(minutes=10),
    )
    assert res_stale.maturity_state == "MISSING_DATA_SHORTFALL"

    wrong_id_quote = ok.model_copy(update={"event_id": _make_event_id("OTHER_EVENT")})
    with pytest.raises(ValueError, match="does not match"):
        evaluate_horizon_outcome(
            event=ev,
            entry_quote=wrong_id_quote,
            forward_bars=[],
            horizon="1m",
            now_utc=alert_ts + timedelta(minutes=10),
        )


def test_p0_1_p1_5_p1_6_p1_8_p1_12_shared_store_bars_watermark_short_gate_and_ffill() -> None:
    alert_ts = datetime(2026, 12, 16, 15, 20, 5, tzinfo=UTC)
    first_open = ceil_minute_utc(alert_ts)  # 15:21:00Z
    ev = CanonicalAlertEvent(
        event_id=_make_event_id("NVDA|B"),
        source="tv_grand_rank_alerts",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=alert_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    quote = validate_entry_nbbo_quote(
        event_id=ev.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=alert_ts - timedelta(seconds=2),
        alert_ts_utc=alert_ts,
        natr_pct=Decimal("0.02"),
        ssr_active=False,
        shortable=True,
        easy_to_borrow=True,
        htb_borrow_bps=Decimal("30"),
    )

    # P1-5: Shared store bars from an earlier 15:01 alert are filtered out cleanly (NOT lookahead!)
    earlier_store_bars = [
        _make_bar(
            "NVDA",
            datetime(2026, 12, 16, 15, 1, 0, tzinfo=UTC) + timedelta(minutes=i),
            o="119.00",
            h="119.50",
            lo="118.80",
            c="119.20",
            exit_bid="119.18",
            exit_ask="119.22",
        )
        for i in range(5)
    ]
    forward_5m = [
        _make_bar(
            "NVDA",
            first_open + timedelta(minutes=i),
            o="120.05",
            h="120.50",
            lo="119.90",
            c="120.30",
            exit_bid="120.28",
            exit_ask="120.32",
        )
        for i in range(5)
    ]
    ok = evaluate_horizon_outcome(
        event=ev,
        entry_quote=quote,
        forward_bars=[*earlier_store_bars, *forward_5m],
        horizon="5m",
        now_utc=first_open + timedelta(minutes=10),
        capture_watermark_utc=first_open + timedelta(minutes=10),
    )
    assert ok.maturity_state == "MATURE_GRADED"
    assert ok.bars_evaluated == 5

    # R4 P1-2: Unclosed bar INSIDE [first_open, window_end_open) returns right-censored PENDING
    # (never sealing terminal lookahead on sweep/capture concurrency races!)
    unclosed_in_window = evaluate_horizon_outcome(
        event=ev,
        entry_quote=quote,
        forward_bars=forward_5m,
        horizon="5m",
        now_utc=first_open + timedelta(minutes=4, seconds=30),
    )
    assert unclosed_in_window.maturity_state == "PENDING_MATURITY"

    # P2 #4: Post-horizon bar OUTSIDE [first_open, window_end_open) does NOT poison backdated 5m!
    post_horizon_bar = _make_bar(
        "NVDA",
        first_open + timedelta(minutes=10),
        o="121.00",
        h="121.50",
        lo="120.90",
        c="121.20",
    )
    backdated_ok = evaluate_horizon_outcome(
        event=ev,
        entry_quote=quote,
        forward_bars=[*forward_5m, post_horizon_bar],
        horizon="5m",
        now_utc=first_open + timedelta(minutes=10),
        capture_watermark_utc=first_open + timedelta(minutes=10),
    )
    assert backdated_ok.maturity_state == "MATURE_GRADED"

    # P1-6: Missing bars while capture watermark lags horizon -> stays PENDING_MATURITY!
    lagging = evaluate_horizon_outcome(
        event=ev,
        entry_quote=quote,
        forward_bars=forward_5m[:4],
        horizon="5m",
        now_utc=first_open + timedelta(minutes=7),
        capture_watermark_utc=first_open + timedelta(minutes=4),
    )
    assert lagging.maturity_state == "PENDING_MATURITY"

    # Once watermark catches up past window_end_open and bar 5 is still absent -> shortfall!
    caught_up = evaluate_horizon_outcome(
        event=ev,
        entry_quote=quote,
        forward_bars=forward_5m[:4],
        horizon="5m",
        now_utc=first_open + timedelta(minutes=10),
        capture_watermark_utc=first_open + timedelta(minutes=6),
    )
    assert caught_up.maturity_state == "MISSING_DATA_SHORTFALL"

    # P1-8: SHORT with ssr_active=True AND natr_pct=None MUST STILL get REJECTED_EXECUTION_GATE!
    ev_short = ev.model_copy(update={"event_id": _make_event_id("NVDA|SHORT_SSR"), "side": "SHORT"})
    quote_ssr_no_natr = validate_entry_nbbo_quote(
        event_id=ev_short.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=alert_ts - timedelta(seconds=2),
        alert_ts_utc=alert_ts,
        natr_pct=None,
        ssr_active=True,
        shortable=True,
        easy_to_borrow=True,
        htb_borrow_bps=Decimal("30"),
    )
    ssr_res = evaluate_horizon_outcome(
        event=ev_short,
        entry_quote=quote_ssr_no_natr,
        forward_bars=forward_5m,
        horizon="5m",
        now_utc=first_open + timedelta(minutes=10),
        capture_watermark_utc=first_open + timedelta(minutes=10),
    )
    assert ssr_res.execution_state == "REJECTED_EXECUTION_GATE"
    assert ssr_res.net_return_bps is None

    # P1-12: Ext-hours ffill rejects < 50% observed bars (e.g. 1 bar of 5 -> shortfall!)
    pre_ts = datetime(2026, 12, 16, 13, 0, 5, tzinfo=UTC)
    pre_open = ceil_minute_utc(pre_ts)
    ev_pre = CanonicalAlertEvent(
        event_id=_make_event_id("PRE|FFILL"),
        source="tv_cloud_alerts_live_cache",
        symbol="GGR",
        side="LONG",
        track=2,
        fired_at_utc=pre_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q_pre = validate_entry_nbbo_quote(
        event_id=ev_pre.event_id,
        feed="sip",
        bid=Decimal("2.90"),
        ask=Decimal("2.92"),
        quote_ts_utc=pre_ts - timedelta(seconds=2),
        alert_ts_utc=pre_ts,
        natr_pct=Decimal("0.04"),
    )
    sparse_bar = [
        _make_bar(
            "GGR",
            pre_open,
            o="2.91",
            h="2.95",
            lo="2.90",
            c="2.94",
            exit_bid="2.93",
            exit_ask="2.95",
        )
    ]
    sparse_res = evaluate_horizon_outcome(
        event=ev_pre,
        entry_quote=q_pre,
        forward_bars=sparse_bar,
        horizon="5m",
        now_utc=pre_open + timedelta(minutes=10),
        capture_watermark_utc=pre_open + timedelta(minutes=10),
        allow_ext_no_trade_ffill=True,
        exit_quote_resolver=lambda _s, _t: NbboQuote(bid=Decimal("2.93"), ask=Decimal("2.95")),
    )
    assert sparse_res.maturity_state == "MISSING_DATA_SHORTFALL"

    # Polars resampling over 60m bars
    bars_60 = [
        _make_bar(
            "AMD",
            first_open + timedelta(minutes=i),
            o="120.00",
            h="120.20",
            lo="119.90",
            c="120.10",
            exit_bid="120.08",
            exit_ask="120.12",
        )
        for i in range(60)
    ]
    resampled = resample_forward_bars_polars(bars_60)
    assert resampled["5m"].height == 12
    assert resampled["15m"].height == 4
    assert resampled["30m"].height == 2
    assert resampled["60m"].height == 1


def test_p0_1_p1_4_parent_alert_id_side_binding_no_dangling_fallback() -> None:
    parent_configs = [
        {
            "alert_id": 6251444736,
            "condition_type": "moving_up_percents",
            "resolution": "1",
            "symbol": "WATCHLIST:357504680",
        },
        {
            "alert_id": 6251444999,
            "condition_type": "moving_down_percents",
            "resolution": "5",
            "symbol": "WATCHLIST:999",
        },
    ]
    watchlists = {"357504680": ["NXL", "GGR", "HCAI"], "999": ["GGR"]}

    assert resolve_event_side_from_parent_config(
        {"symbol": "NASDAQ:NXL", "parent_alert_id": "6251444736", "resolution": "1"},
        parent_configs=parent_configs,
        watchlist_entries=watchlists,
    ) == ("LONG", None)

    assert resolve_event_side_from_parent_config(
        {"symbol": "GGR", "parent_alert_id": 6251444999, "resolution": "5"},
        parent_configs=parent_configs,
        watchlist_entries=watchlists,
    ) == ("SHORT", None)

    # P1-4 Counterexample A: Dangling parent_alert_id MUST NOT fall through to watchlist!
    assert resolve_event_side_from_parent_config(
        {"symbol": "GGR", "parent_alert_id": "99999999", "resolution": "1"},
        parent_configs=parent_configs,
        watchlist_entries=watchlists,
    ) == ("UNKNOWN_SIDE", "SIDE_PARENT_NOT_FOUND")

    # P1-4 Counterexample B: Duplicate parent alert_id MUST fail closed even if one has None cond!
    dup_parents = [
        {"alert_id": 7, "side": "SELL"},
        {"alert_id": 7, "condition_type": "crossing"},
    ]
    assert resolve_event_side_from_parent_config(
        {"symbol": "GGR", "parent_alert_id": 7},
        parent_configs=dup_parents,
        watchlist_entries=watchlists,
    ) == ("UNKNOWN_SIDE", "SIDE_AMBIGUOUS_DUPLICATE_PARENT_ID")

    # Parent config with conflicting explicit side vs condition_type -> fail closed
    assert resolve_event_side_from_parent_config(
        {"symbol": "GGR", "parent_alert_id": 42},
        parent_configs=[{"alert_id": 42, "side": "LONG", "condition_type": "moving_down_percents"}],
    ) == ("UNKNOWN_SIDE", "SIDE_PARENT_CONDITION_UNRESOLVED")

    # Unique watchlist binding ONLY when parent_alert_id is absent
    assert resolve_event_side_from_parent_config(
        {"symbol": "NXL", "resolution": "1"},
        parent_configs=parent_configs,
        watchlist_entries=watchlists,
    ) == ("LONG", None)

    # Conflicting event side vs parent -> fail closed
    assert resolve_event_side_from_parent_config(
        {"symbol": "NXL", "side": "SHORT", "parent_alert_id": "6251444736"},
        parent_configs=parent_configs,
        watchlist_entries=watchlists,
    ) == ("UNKNOWN_SIDE", "SIDE_CONFLICT_EVENT_VS_PARENT")


def test_p0_1_token_bucket_sliding_60s_window_never_exceeds_10_rpm() -> None:
    with pytest.raises(ValueError):
        AlpacaReadTokenBucket(max_rpm=Decimal("10.1"))
    with pytest.raises(ValueError):
        AlpacaReadTokenBucket(max_rpm=Decimal("0"))

    clock = _FakeClock(start=100.0)
    bucket = AlpacaReadTokenBucket(
        max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
    )

    # First 10 requests succeed at t=100.0; 11th request MUST wait a full 60.0s so no 60s window
    # ever contains > 10 requests (fixes P2 19-20/min burst flaw!).
    for _ in range(10):
        assert bucket.acquire() == 0.0
    assert bucket.try_acquire() is False

    waited_11 = bucket.acquire()
    assert waited_11 == pytest.approx(60.0, abs=1e-6)
    assert clock.now == pytest.approx(160.0, abs=1e-6)
    assert bucket.requests_acquired == 11


# ---------------------------------------------------------------------------
# P0-2: Collared STOP_LIMIT Non-Fill, Cost-Aware Ratchet (P1-11), & Integer Qty
# ---------------------------------------------------------------------------


def test_p0_2_jbl_35bp_vs_track2_50bp_recovery_short_mirror_and_cost_aware_ratchet() -> None:
    assert Decimal("35") == TRACK_1_STOP_LIMIT_COLLAR_BPS
    assert Decimal("50") == TRACK_2_STOP_LIMIT_COLLAR_BPS
    assert resolve_stop_limit_collar_bps("PRE_MARKET", 1) == ("STOP_LIMIT", Decimal("35"))
    assert resolve_stop_limit_collar_bps("PRE_MARKET", 2) == ("STOP_LIMIT", Decimal("50"))
    with pytest.raises(ValueError, match="prohibited outside RTH"):
        resolve_stop_limit_collar_bps("PRE_MARKET", 1, order_mode="STOP_MARKET")

    t0 = datetime(2026, 12, 16, 13, 23, 0, tzinfo=UTC)
    jbl_bar = _make_bar(
        "JBL",
        t0,
        o="272.35",
        h="273.00",
        lo="271.80",
        c="272.80",
        exit_bid="272.70",
        exit_ask="272.90",
    )
    res_jbl = simulate_collared_stop_execution(
        symbol="JBL",
        side="LONG",
        track=1,
        session="PRE_MARKET",
        entry_price=Decimal("280.95"),
        stop_price=Decimal("276.74"),
        qty=1,
        forward_bars=[jbl_bar],
        entry_quote=NbboQuote(bid=Decimal("280.90"), ask=Decimal("281.00")),
        natr_pct=Decimal("0.0250"),
    )
    assert res_jbl.execution_state == "UNFILLED_COLLAR_EXPOSURE"
    assert res_jbl.unfilled_collar_exposure is True
    assert res_jbl.stop_limit_price == Decimal("275.77")
    assert res_jbl.mark_to_market_exit_price == Decimal("272.80")
    assert res_jbl.gross_return_bps < Decimal("-250")

    # Track 1 (35bp) vs Track 2 (50bp) collar separation on 40bp gap
    gap_bar = _make_bar(
        "SMCP", t0, o="9.805", h="9.808", lo="9.79", c="9.80", exit_bid="9.79", exit_ask="9.81"
    )
    res_t1 = simulate_collared_stop_execution(
        symbol="SMCP",
        side="LONG",
        track=1,
        session="PRE_MARKET",
        entry_price=Decimal("10.00"),
        stop_price=Decimal("9.85"),
        qty=2,
        forward_bars=[gap_bar],
        entry_quote=NbboQuote(bid=Decimal("9.99"), ask=Decimal("10.01")),
        natr_pct=Decimal("0.03"),
    )
    assert res_t1.execution_state == "UNFILLED_COLLAR_EXPOSURE"

    res_t2 = simulate_collared_stop_execution(
        symbol="SMCP",
        side="LONG",
        track=2,
        session="PRE_MARKET",
        entry_price=Decimal("10.00"),
        stop_price=Decimal("9.85"),
        qty=2,
        forward_bars=[gap_bar],
        entry_quote=NbboQuote(bid=Decimal("9.99"), ask=Decimal("10.01")),
        natr_pct=Decimal("0.03"),
    )
    assert res_t2.execution_state == "FILLED_STOP_LIMIT"

    # P1-11: Wide-spread GGR (~68.7bp) wires real spread into BE ratchet so stop clears cost!
    rth_t0 = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)  # 10:00 ET (RTH)
    ggr_run = [
        _make_bar(
            "GGR",
            rth_t0,
            o="2.91",
            h="3.10",
            lo="2.90",
            c="3.08",
            exit_bid="3.07",
            exit_ask="3.09",
        ),
        _make_bar(
            "GGR",
            rth_t0 + timedelta(minutes=1),
            o="3.08",
            h="3.12",
            lo="3.05",
            c="3.10",
            exit_bid="3.09",
            exit_ask="3.11",
        ),
    ]
    res_ggr = simulate_collared_stop_execution(
        symbol="GGR",
        side="LONG",
        track=2,
        session="RTH",
        entry_price=Decimal("2.91"),
        stop_price=None,
        qty=1,
        forward_bars=ggr_run,
        entry_quote=NbboQuote(bid=Decimal("2.90"), ask=Decimal("2.92")),
        natr_pct=Decimal("0.03"),
    )
    assert res_ggr.max_r_lock_tier >= 1
    assert res_ggr.stressed_lossless_be_verified is True
    # Final active stop MUST exceed entry by more than observed 68.7bp spread!
    assert ((res_ggr.final_active_stop - Decimal("2.91")) / Decimal("2.91")) * Decimal(
        "10000"
    ) > res_ggr.spread_cost_bps

    # SHORT mirror with easy_to_borrow=True on Alpaca
    short_gap = _make_bar(
        "SHRT",
        t0,
        o="103.50",
        h="104.00",
        lo="103.00",
        c="103.80",
        exit_bid="103.75",
        exit_ask="103.85",
    )
    res_short = simulate_collared_stop_execution(
        symbol="SHRT",
        side="SHORT",
        track=1,
        session="PRE_MARKET",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.50"),
        qty=1,
        forward_bars=[short_gap],
        entry_quote=NbboQuote(bid=Decimal("99.98"), ask=Decimal("100.02")),
        natr_pct=Decimal("0.02"),
        shortable=True,
        ssr_active=False,
        easy_to_borrow=True,
        htb_borrow_bps=Decimal("30"),
    )
    assert res_short.execution_state == "UNFILLED_COLLAR_EXPOSURE"
    assert res_short.gross_return_bps == Decimal("-380.0000")


def test_p0_2_integer_share_floors_forbid_fractional_splits() -> None:
    with pytest.raises(IntegerShareAllocationError):
        allocate_integer_tranches(
            1, (Decimal("0.50"), Decimal("0.50")), single_share_policy="FAIL_CLOSED"
        )

    alloc_1 = allocate_integer_tranches(
        1, (Decimal("0.50"), Decimal("0.50")), single_share_policy="SINGLE_TRANCHE"
    )
    assert alloc_1.tranche_shares == (1,)
    assert alloc_1.partial_tp_shares == 0
    assert alloc_1.runner_shares == 1

    alloc_3 = allocate_integer_tranches(
        3, (Decimal("0.50"), Decimal("0.50")), single_share_policy="FAIL_CLOSED"
    )
    assert alloc_3.tranche_shares == (1, 2)

    bad_qtys: list[Any] = [0, -2, True, 1.5, Decimal("1.5")]
    for bad_qty in bad_qtys:
        with pytest.raises((IntegerShareAllocationError, ValueError, TypeError)):
            allocate_integer_tranches(bad_qty, (Decimal("1.0"),))


# ---------------------------------------------------------------------------
# P0-3: Ban Synthetic-Duplicate & Re-Stamped Receipts + Ledger Required (P1-13, P1-14)
# ---------------------------------------------------------------------------


def test_p0_3_promotion_gate_rejects_duplicates_restamps_synthetics_and_missing_ledger() -> None:
    assert frozenset({"LIVE_SIP_PROSPECTIVE", "PREWALL_SIP_PIT"}) == ALLOWED_PROMOTION_DATA_ORIGINS
    t1 = datetime(2026, 8, 26, 15, 0, 0, tzinfo=UTC)  # 11:00:00 EDT
    t2 = datetime(2026, 8, 26, 15, 5, 0, tzinfo=UTC)  # 11:05:00 EDT

    ev1 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t1
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1,
        data_origin="PREWALL_SIP_PIT",
    )
    ev2 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_grand_rank_alerts", symbol="AMD", side="LONG", fired_at_utc=t2
        ),
        source="tv_grand_rank_alerts",
        symbol="AMD",
        side="LONG",
        track=1,
        fired_at_utc=t2,
        data_origin="PREWALL_SIP_PIT",
    )
    q1 = validate_entry_nbbo_quote(
        event_id=ev1.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1 - timedelta(seconds=2),
        alert_ts_utc=t1,
    )

    # P1-14 + R2 P1-2(a): Omitting or passing None for ANY prior ledger MUST fail closed!
    no_ledger = evaluate_promotion_dataset_gate(
        [ev1, ev2],
        prior_dataset_digests=None,
        prior_event_ids=None,
        prior_content_fingerprints=None,
    )
    assert no_ledger.passed is False
    assert "PRIOR_RECEIPT_LEDGER_UNAVAILABLE" in no_ledger.rejection_reasons

    missing_fp_ledger = evaluate_promotion_dataset_gate(
        [ev1, ev2],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=None,
    )
    assert missing_fp_ledger.passed is False
    assert "PRIOR_RECEIPT_LEDGER_UNAVAILABLE" in missing_fp_ledger.rejection_reasons

    # Clean cohort with explicit genesis ledgers passes
    b1 = _make_bar(
        "NVDA",
        ceil_minute_utc(t1),
        o="120.02",
        h="120.50",
        lo="119.95",
        c="120.40",
        v=15000,
        exit_bid="120.38",
        exit_ask="120.42",
    )
    clean = assert_promotion_dataset_accepted(
        [ev1, ev2],
        quotes=[q1],
        bars=[b1],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert clean.passed is True
    assert len(clean.dataset_sha256) == 64
    # Only ev1 carries market evidence (q1 + b1); evidence-free ev2 does not emit a per-event fp
    assert len(clean.event_content_fingerprints) == 1
    assert clean.dataset_sha256 == compute_dataset_sha256([ev2, ev1], quotes=[q1], bars=[b1])

    # P1-13 + P2 #1: Tampering with quote bid/ask OR ssr_active changes dataset_sha256!
    q1_tampered = validate_entry_nbbo_quote(
        event_id=ev1.event_id,
        feed="sip",
        bid=Decimal("120.10"),
        ask=Decimal("120.14"),
        quote_ts_utc=t1 - timedelta(seconds=2),
        alert_ts_utc=t1,
    )
    assert (
        compute_dataset_sha256([ev1, ev2], quotes=[q1_tampered], bars=[b1]) != clean.dataset_sha256
    )
    q1_ssr = validate_entry_nbbo_quote(
        event_id=ev1.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1 - timedelta(seconds=2),
        alert_ts_utc=t1,
        ssr_active=True,
    )
    assert compute_dataset_sha256([ev1, ev2], quotes=[q1_ssr], bars=[b1]) != clean.dataset_sha256

    # R2 P1-2(b): Re-stamped replay (Aug 26 -> Dec 8, +1s ToD shift, PLUS 1 genuine extra event!)
    # MUST STILL be caught via per-event content fingerprint (DUPLICATE_RESTAMPED_EVENT_CONTENT)!
    t1_dec_shifted = datetime(2026, 12, 8, 16, 0, 1, tzinfo=UTC)  # +1s ToD shift!
    t3_genuine = datetime(2026, 12, 8, 16, 15, 0, tzinfo=UTC)
    ev1_dec = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache",
            symbol="NVDA",
            side="LONG",
            fired_at_utc=t1_dec_shifted,
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1_dec_shifted,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    ev3_genuine = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_grand_rank_alerts", symbol="MSFT", side="LONG", fired_at_utc=t3_genuine
        ),
        source="tv_grand_rank_alerts",
        symbol="MSFT",
        side="LONG",
        track=1,
        fired_at_utc=t3_genuine,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q1_dec = validate_entry_nbbo_quote(
        event_id=ev1_dec.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1_dec_shifted - timedelta(seconds=2),
        alert_ts_utc=t1_dec_shifted,
    )
    b1_dec = _make_bar(
        "NVDA",
        ceil_minute_utc(t1_dec_shifted),
        o="120.02",
        h="120.50",
        lo="119.95",
        c="120.40",
        v=15000,
        exit_bid="120.38",
        exit_ask="120.42",
    )
    assert (
        compute_per_event_content_fingerprints([ev1_dec], quotes=[q1_dec], bars=[b1_dec])[
            ev1_dec.event_id
        ]
        == compute_per_event_content_fingerprints([ev1], quotes=[q1], bars=[b1])[ev1.event_id]
    )
    restamped_plus_one = evaluate_promotion_dataset_gate(
        [ev1_dec, ev3_genuine],
        quotes=[q1_dec],
        bars=[b1_dec],
        prior_dataset_digests=frozenset({clean.dataset_sha256}),
        prior_event_ids=frozenset({ev1.event_id, ev2.event_id}),
        prior_content_fingerprints=clean.ledger_content_fingerprints,
    )
    assert restamped_plus_one.passed is False
    assert "DUPLICATE_RESTAMPED_EVENT_CONTENT" in restamped_plus_one.rejection_reasons

    # R2 P1-6: Arbitrary non-canonical hex64 event_id MUST be rejected (NON_CANONICAL_EVENT_ID)!
    ev_bad_id = CanonicalAlertEvent(
        event_id=_make_event_id("ARBITRARY_NON_CANONICAL"),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1,
        data_origin="PREWALL_SIP_PIT",
    )
    bad_id_res = evaluate_promotion_dataset_gate(
        [ev_bad_id],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert bad_id_res.passed is False
    assert "NON_CANONICAL_EVENT_ID" in bad_id_res.rejection_reasons

    # R2 P1-6 + R3 P2 #1: Cross-source near-duplicate (180ms apart, <= 5s) MUST be rejected!
    assert Decimal("5") == NEAR_DUPLICATE_WINDOW_SEC
    t1_jitter = t1 + timedelta(milliseconds=180)
    ev1_cross_source_jitter = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_grand_rank_alerts", symbol="NVDA", side="LONG", fired_at_utc=t1_jitter
        ),
        source="tv_grand_rank_alerts",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1_jitter,
        data_origin="PREWALL_SIP_PIT",
    )
    jitter_res = evaluate_promotion_dataset_gate(
        [ev1, ev1_cross_source_jitter],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert jitter_res.passed is False
    assert "NEAR_DUPLICATE_SYMBOL_SIDE" in jitter_res.rejection_reasons
    assert len(jitter_res.near_duplicate_symbol_sides) == 1

    # P2 #1: Orphan quote event_id MUST be rejected!
    orphan_q = validate_entry_nbbo_quote(
        event_id=_make_event_id("ORPHAN_QUOTE"),
        feed="sip",
        bid=Decimal("50.00"),
        ask=Decimal("50.02"),
        quote_ts_utc=t1 - timedelta(seconds=1),
        alert_ts_utc=t1,
    )
    orphan_res = evaluate_promotion_dataset_gate(
        [ev1],
        quotes=[q1, orphan_q],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert orphan_res.passed is False
    assert "ORPHAN_QUOTE_OR_OUTCOME_EVENT_ID" in orphan_res.rejection_reasons

    # Duplicate triple & synthetic provenance rejected
    with pytest.raises(PromotionGateRejectedError):
        assert_promotion_dataset_accepted(
            [ev1, ev1],
            prior_dataset_digests=frozenset(),
            prior_event_ids=frozenset(),
            prior_content_fingerprints=frozenset(),
        )
    ev_synth = ev1.model_copy(update={"data_origin": "SYNTHETIC_FIXTURE"})
    synth_res = evaluate_promotion_dataset_gate(
        [ev_synth],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert "SYNTHETIC_OR_REPLAYED_PROVENANCE" in synth_res.rejection_reasons


# ---------------------------------------------------------------------------
# P0-4: Per-Track Horizon-Scoped Readiness, Non-Self-Renewing Per-(Track, Sym)
# Quarantine, Holdout Guards, and Live/Record-Only Hard Blocks (P0-1, P1-1, P1-15..17)
# ---------------------------------------------------------------------------


def test_p0_4_wilson_ci_horizon_deduped_readiness_and_holdout_rejection() -> None:
    assert MIN_PER_TRACK_MATURE_N == 30
    assert Decimal("0.60") == MIN_PER_TRACK_COVERAGE
    assert MIN_SYMBOL_QUARANTINE_N == 3

    lo_4_7, hi_4_7 = compute_wilson_ci(4, 7)
    assert Decimal("0.24") < lo_4_7 < Decimal("0.26")
    assert Decimal("0.83") < hi_4_7 < Decimal("0.85")
    assert compute_wilson_ci(15, 30)[0] < Decimal("0.40")
    assert compute_wilson_ci(20, 30)[0] > Decimal("0.40")

    base_ts = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)

    # P1-15: 6 events x 5 horizons MUST count as mature_n=6 (NOT 30!)
    multi_horizon_rows = [
        {
            "event_id": _make_event_id(f"EV|{i}"),
            "track": 1,
            "horizon": h,
            "fired_at_utc": base_ts + timedelta(minutes=i),
            "graded_at": base_ts + timedelta(minutes=i + 65),
            "maturity_state": "MATURE_GRADED",
            "classification": "POST_INCENTIVE_CHASE_TRAP",
        }
        for i in range(6)
        for h in ("1m", "5m", "15m", "30m", "60m")
    ]
    r_multi = evaluate_per_track_readiness(
        multi_horizon_rows, horizon="5m", track_baselines_sec={1: 80, 2: 75}
    )
    assert r_multi[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].mature_n == 6
    assert r_multi[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].optuna_ready is False

    # P1-1: Holdout row (2026-10-08) in readiness MUST raise SealedHoldoutViolationError!
    holdout_rows = [
        {
            "event_id": _make_event_id("HOLDOUT_ROW"),
            "track": 1,
            "horizon": "5m",
            "fired_at_utc": datetime(2026, 10, 8, 15, 0, 0, tzinfo=UTC),
            "maturity_state": "MATURE_GRADED",
        }
    ]
    with pytest.raises(SealedHoldoutViolationError):
        evaluate_per_track_readiness(holdout_rows, horizon="5m", track_baselines_sec={1: 80, 2: 75})

    # P1-12 + P1-8 + W48D: ffill_no_trade & REJECTED_EXECUTION_GATE excluded; require >=20 NYSE
    # sessions, positive net & chase-penalized expectancy, and verified CPCV PBO < 0.50.
    nyse_20_sessions = [
        ts.date() for ts in get_xnys_calendar().sessions_in_range("2026-11-02", "2026-12-16")
    ][:20]
    assert len(nyse_20_sessions) == 20
    rows: list[dict[str, Any]] = []
    for i in range(30):
        sess_day = nyse_20_sessions[i % 20]
        fired_dt = datetime(sess_day.year, sess_day.month, sess_day.day, 15, i, 0, tzinfo=UTC)
        rows.append(
            {
                "event_id": _make_event_id(f"T1|M|{i}"),
                "track": 1,
                "horizon": "15m",
                "fired_at_utc": fired_dt,
                "graded_at": fired_dt + timedelta(minutes=20),
                "maturity_state": "MATURE_GRADED",
                "classification": (
                    "POST_INCENTIVE_CHASE_TRAP" if i < 20 else "TRUE_EARLY_META_TREND"
                ),
                "net_return_bps": Decimal("80"),
                "ffill_no_trade": False,
            }
        )
    rows.append(
        {
            "event_id": _make_event_id("T1|FFILL"),
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": base_ts + timedelta(minutes=31),
            "maturity_state": "MATURE_GRADED",
            "ffill_no_trade": True,
        }
    )
    rows.append(
        {
            "event_id": _make_event_id("T1|REJ_EXEC"),
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": base_ts + timedelta(minutes=32),
            "maturity_state": "MATURE_GRADED",
            "execution_state": "REJECTED_EXECUTION_GATE",
        }
    )
    for i in range(36):
        rows.append(
            {
                "event_id": _make_event_id(f"T2|MISS|{i}"),
                "track": 2,
                "horizon": "15m",
                "fired_at_utc": base_ts + timedelta(minutes=i),
                "maturity_state": "MISSING_DATA_SHORTFALL",
            }
        )

    verdicts = evaluate_per_track_readiness(
        rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.22, 2: 0.22},
    )
    t1 = verdicts[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    t2 = verdicts[TRACK_2_SMALL_CAP_EARLY_EXTREME]
    assert t1.optuna_ready is True
    assert t1.mature_n == 30
    assert t1.nyse_sessions_observed == 20
    assert t1.mean_net_return_bps == Decimal("80.0000")
    assert t1.optuna_objective_bps == Decimal("53.3333")
    assert t1.cpcv_pbo == 0.22
    assert t1.xnys_calendar_status == "OK"
    assert t1.ffill_excluded_n == 1
    assert t1.execution_rejected_n == 1
    assert t1.direction == "TIGHTEN_ANTI_CHASE"
    assert t1.delta_sec == -15
    assert t2.optuna_ready is False
    assert t2.direction == "HOLD_INSUFFICIENT_DATA"


def test_p0_4_p0_1_quarantine_non_self_renewing_per_track_and_live_lane_first_block() -> None:
    t0 = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)

    # P1-17: AMD has 2 Track-1 + 1 Track-2 rows -> MUST NOT pool to n=3!
    # JBL has 3 Track-1 rows -> quarantined on Track 1 with anchored TTL = latest fired_at + 120h!
    outcomes = [
        {
            "event_id": _make_event_id("AMD|T1|1"),
            "symbol": "AMD",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": t0,
            "graded_at": t0 + timedelta(minutes=20),
            "maturity_state": "MATURE_GRADED",
            "classification": "POST_INCENTIVE_CHASE_TRAP",
            "net_return_bps": Decimal("-185"),
            "stopped_out_before_be": True,
        },
        {
            "event_id": _make_event_id("AMD|T1|2"),
            "symbol": "AMD",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": t0 + timedelta(minutes=10),
            "graded_at": t0 + timedelta(minutes=30),
            "maturity_state": "MATURE_GRADED",
            "classification": "POST_INCENTIVE_CHASE_TRAP",
            "net_return_bps": Decimal("-140"),
            "stopped_out_before_be": True,
        },
        {
            "event_id": _make_event_id("AMD|T2|1"),
            "symbol": "AMD",
            "track": 2,
            "horizon": "15m",
            "fired_at_utc": t0 + timedelta(minutes=20),
            "graded_at": t0 + timedelta(minutes=40),
            "maturity_state": "MATURE_GRADED",
            "classification": "POST_INCENTIVE_CHASE_TRAP",
            "net_return_bps": Decimal("-200"),
            "stopped_out_before_be": True,
        },
        *[
            {
                "event_id": _make_event_id(f"JBL|T1|{i}"),
                "symbol": "JBL",
                "track": 1,
                "horizon": "15m",
                "fired_at_utc": t0 + timedelta(minutes=i * 5),
                "graded_at": t0 + timedelta(minutes=i * 5 + 20),
                "maturity_state": "MATURE_GRADED",
                "classification": "POST_INCENTIVE_CHASE_TRAP",
                "net_return_bps": Decimal("-190"),
                "stopped_out_before_be": True,
            }
            for i in range(3)
        ],
    ]

    as_of = t0 + timedelta(hours=1)
    entries = evaluate_symbol_quarantines(outcomes, horizon="15m", as_of_utc=as_of, ttl_hours=120)
    by_sym = {e.symbol: e for e in entries}
    assert "AMD" not in by_sym  # Zero cross-track pooling!
    assert "JBL" in by_sym
    jbl_q: SymbolQuarantineEntry = by_sym["JBL"]
    latest_jbl_fired = t0 + timedelta(minutes=10)
    # P1-16: Anchored to latest contributing fired_at_utc (NOT as_of_utc!)
    assert jbl_q.quarantined_at_utc == latest_jbl_fired
    assert jbl_q.expires_at_utc == latest_jbl_fired + timedelta(hours=120)

    # P1-16: Re-evaluating at T + 121h on the SAME rows produces NO active self-renewed quarantine!
    re_eval = evaluate_symbol_quarantines(
        outcomes,
        horizon="15m",
        as_of_utc=latest_jbl_fired + timedelta(hours=121),
        ttl_hours=120,
    )
    assert re_eval == ()

    # Policy forbids record_only / paper_breaker_record_only / live lanes
    with pytest.raises(ValidationError):
        PaperLaneQuarantinePolicy.model_validate({"record_only": True})
    with pytest.raises(ValidationError):
        PaperLaneQuarantinePolicy.model_validate({"paper_breaker_record_only": True})

    policy = PaperLaneQuarantinePolicy()
    for lane in ("ALPACA_PA1", "ALPACA_PA3"):
        blocked = evaluate_paper_lane_entry_gate(
            lane_account=lane,
            symbol="JBL",
            as_of_utc=as_of,
            quarantine_entries=entries,
            policy=policy,
        )
        assert blocked.allowed is False
        assert blocked.reason == "SYMBOL_QUARANTINED_ACTIVE"

        unblocked = evaluate_paper_lane_entry_gate(
            lane_account=lane,
            symbol="JBL",
            as_of_utc=latest_jbl_fired + timedelta(hours=121),
            quarantine_entries=entries,
            policy=policy,
        )
        assert unblocked.allowed is True
        assert unblocked.action == "ALLOW_EXPIRED_QUARANTINE"

        for ro_cfg in (
            {"paper_breaker_record_only": True},
            {"record_only": "true"},
            {"mode": "record_only"},
        ):
            ro_blocked = evaluate_paper_lane_entry_gate(
                lane_account=lane,
                symbol="NVDA",
                as_of_utc=as_of,
                quarantine_entries=entries,
                policy=policy,
                raw_lane_config=ro_cfg,
            )
            assert ro_blocked.allowed is False
            assert ro_blocked.reason == "PAPER_BREAKER_RECORD_ONLY_FORBIDDEN"

        exit_ok = evaluate_paper_lane_entry_gate(
            lane_account=lane,
            symbol="JBL",
            as_of_utc=as_of,
            quarantine_entries=entries,
            policy=policy,
            is_protective_exit=True,
        )
        assert exit_ok.allowed is True

    # P0-1 REGRESSION: Live & unrecognized lanes MUST be blocked EVEN AFTER quarantine expiry
    # AND EVEN when is_protective_exit=True!
    for bad_lane in ("ALPACA_LIVE_PRO", "IBKR_LIVE_U123", "", "ALPACA_PA9"):
        after_expiry = evaluate_paper_lane_entry_gate(
            lane_account=bad_lane,
            symbol="JBL",
            as_of_utc=latest_jbl_fired + timedelta(hours=121),
            quarantine_entries=entries,
            policy=policy,
        )
        assert after_expiry.allowed is False

        prot_on_bad_lane = evaluate_paper_lane_entry_gate(
            lane_account=bad_lane,
            symbol="JBL",
            as_of_utc=as_of,
            quarantine_entries=entries,
            policy=policy,
            is_protective_exit=True,
        )
        assert prot_on_bad_lane.allowed is False


# ---------------------------------------------------------------------------
# P0-5 + P1-9: Real NBBO Spread / HTB Borrow / Alpaca ETB / SSR Fail-Closed
# ---------------------------------------------------------------------------


def test_p0_5_p1_9_real_nbbo_spread_htb_borrow_alpaca_etb_and_ssr_fail_closed() -> None:
    ggr_entry = NbboQuote(bid=Decimal("2.9000"), ask=Decimal("2.9200"))
    ggr_exit = NbboQuote(bid=Decimal("2.9500"), ask=Decimal("2.9700"))
    cost_ggr = compute_realized_execution_costs(
        side="LONG",
        entry_quote=ggr_entry,
        exit_quote=ggr_exit,
        holding_seconds=Decimal("1800"),
        natr_pct=Decimal("0.0450"),
    )
    assert cost_ggr.entry_spread_bps > Decimal("68")
    with localcontext() as ctx:
        ctx.prec = 50
        expected_sp = (cost_ggr.entry_spread_bps + cost_ggr.exit_spread_bps) / Decimal("2")
    assert cost_ggr.spread_cost_bps == expected_sp
    assert is_stressed_lossless_breakeven(Decimal("10"), cost_ggr.total_cost_bps) is False
    assert is_stressed_lossless_breakeven(Decimal("80"), cost_ggr.total_cost_bps) is True

    # P1-9: ALPACA refuses HTB (easy_to_borrow=False or None), while IBKR models HTB borrow drag!
    with pytest.raises(ShortEligibilityError, match="ALPACA_SHORT_REQUIRES_EASY_TO_BORROW"):
        compute_realized_execution_costs(
            side="SHORT",
            entry_quote=NbboQuote(bid=Decimal("50.00"), ask=Decimal("50.02")),
            exit_quote=NbboQuote(bid=Decimal("49.50"), ask=Decimal("49.52")),
            holding_seconds=Decimal("86400"),
            natr_pct=Decimal("0.0200"),
            shortable=True,
            ssr_active=False,
            easy_to_borrow=False,
            htb_borrow_bps=Decimal("3650"),
            venue="ALPACA",
        )

    short_ibkr = compute_realized_execution_costs(
        side="SHORT",
        entry_quote=NbboQuote(bid=Decimal("50.00"), ask=Decimal("50.02")),
        exit_quote=NbboQuote(bid=Decimal("49.50"), ask=Decimal("49.52")),
        holding_seconds=Decimal("86400"),
        natr_pct=Decimal("0.0200"),
        shortable=True,
        ssr_active=False,
        easy_to_borrow=False,
        htb_borrow_bps=Decimal("3650"),
        venue="IBKR",
    )
    assert short_ibkr.borrow_cost_bps == Decimal("10")

    # BMNZ non-shortable & AG SSR active both fail closed
    with pytest.raises(ShortEligibilityError, match="NON_SHORTABLE"):
        compute_realized_execution_costs(
            side="SHORT",
            entry_quote=ggr_entry,
            exit_quote=ggr_exit,
            holding_seconds=Decimal("300"),
            natr_pct=Decimal("0.03"),
            shortable=False,
            ssr_active=False,
            easy_to_borrow=True,
            htb_borrow_bps=Decimal("30"),
        )
    with pytest.raises(ShortEligibilityError, match="SSR_ACTIVE"):
        compute_realized_execution_costs(
            side="SHORT",
            entry_quote=ggr_entry,
            exit_quote=ggr_exit,
            holding_seconds=Decimal("300"),
            natr_pct=Decimal("0.00256"),
            shortable=True,
            ssr_active=True,
            easy_to_borrow=True,
            htb_borrow_bps=Decimal("30"),
        )

    # Missing NATR or > 1.0 NATR fails closed (zero 1.5% fallback)
    missing_natr: Any = None
    with pytest.raises(ValueError, match="natr_pct"):
        compute_realized_execution_costs(
            side="LONG",
            entry_quote=ggr_entry,
            exit_quote=ggr_exit,
            holding_seconds=Decimal("300"),
            natr_pct=missing_natr,
        )
    with pytest.raises(ValueError, match="natr_pct"):
        compute_realized_execution_costs(
            side="LONG",
            entry_quote=ggr_entry,
            exit_quote=ggr_exit,
            holding_seconds=Decimal("300"),
            natr_pct=Decimal("1.5"),
        )


# ---------------------------------------------------------------------------
# Opus 5.5 Round 2 Regression Suite (P1-1 through P1-6 + Key P2 Hardening)
# ---------------------------------------------------------------------------


def test_r2_p1_1_widened_policy_and_ibkr_live_lane_blocked_with_normalized_record_only() -> None:
    """R2 P1-1 + P2 #5/#8: Policy cannot widen past PA1/PA3; extra & record-only lanes blocked."""
    with pytest.raises(ValidationError, match="ENFORCED_PAPER_LANES"):
        PaperLaneQuarantinePolicy(enforced_lanes=("ALPACA_PA1", "ALPACA_PA3", "IBKR_PRO_ACCT"))

    policy = PaperLaneQuarantinePolicy()
    with pytest.raises(ValidationError, match="ENFORCED_PAPER_LANES"):
        policy.model_copy(update={"enforced_lanes": ("ALPACA_PA1", "ALPACA_PA3", "IBKR_PRO_ACCT")})

    as_of = datetime(2026, 12, 16, 15, 30, 0, tzinfo=UTC)
    for extra_lane in ("IBKR_PRO_ACCT", "U99999"):
        for is_exit in (False, True):
            dec = evaluate_paper_lane_entry_gate(
                lane_account=extra_lane,
                symbol="NVDA",
                as_of_utc=as_of,
                quarantine_entries=(),
                policy=policy,
                is_protective_exit=is_exit,
            )
            assert dec.allowed is False
            assert dec.action == "BLOCK"
            assert dec.reason == "UNRECOGNIZED_PAPER_LANE_FAIL_CLOSED"

    for ro_cfg in (
        {"mode": "record-only"},
        {"mode": "recordonly"},
        {"breaker_mode": "Record Only"},
        {"record-only": True},
        {"paper-breaker-record-only": "true"},
    ):
        ro_dec = evaluate_paper_lane_entry_gate(
            lane_account="ALPACA_PA1",
            symbol="NVDA",
            as_of_utc=as_of,
            quarantine_entries=(),
            policy=policy,
            raw_lane_config=ro_cfg,
        )
        assert ro_dec.allowed is False
        assert ro_dec.reason == "PAPER_BREAKER_RECORD_ONLY_FORBIDDEN"


def test_r2_p1_3_live_intake_clock_alignment_feeds_evaluator_without_lookahead_poison() -> None:
    """R2 P1-3 + P2 #7: Live intake aligns quotes to fired_at_utc & falls back on lag/tick jump."""
    t_fire = datetime(2026, 12, 16, 15, 0, 10, tzinfo=UTC)
    first_open = ceil_minute_utc(t_fire)  # 15:01:00Z

    # P2 #7: CLOCK_SKEW_CLAMPED cannot accept unbounded negative quote_age_sec (-10s rejected!)
    with pytest.raises(ValidationError, match="CLOCK_SKEW_CLAMPED requires"):
        EntrySipQuote(
            event_id=_make_event_id("BAD_SKEW"),
            feed="sip",
            bid=Decimal("100.00"),
            ask=Decimal("100.04"),
            mid=Decimal("100.020000"),
            spread_bps=Decimal("3.9992"),
            quote_age_sec=Decimal("-10.0000"),
            quote_book_state="CLOCK_SKEW_CLAMPED",
            quote_ts_utc=t_fire + timedelta(seconds=10),
        )

    ev_fresh = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t_fire
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t_fire,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    ev_delayed = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="AMD", side="LONG", fired_at_utc=t_fire
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="AMD",
        side="LONG",
        track=1,
        fired_at_utc=t_fire,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    ev_jumped = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="MSFT", side="LONG", fired_at_utc=t_fire
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="MSFT",
        side="LONG",
        track=1,
        fired_at_utc=t_fire,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )

    ev_fresh_short = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="META", side="SHORT", fired_at_utc=t_fire
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="META",
        side="SHORT",
        track=1,
        fired_at_utc=t_fire,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )

    daily_ok = _xnys_prior_daily_bars(prior_sessions=_XNYS_16_DAYS_TO_DEC15)
    client = _StubDataClient(
        latest_quotes={
            # Fresh within 2s NTP skew (t_fire + 1.0s)
            "NVDA": _StubQuoteObj(
                bid_price=140.00, ask_price=140.04, timestamp=t_fire + timedelta(seconds=1)
            ),
            # Fresh SHORT with full borrow & daily context (R3 P1-A)
            "META": _StubQuoteObj(
                bid_price=500.00, ask_price=500.10, timestamp=t_fire - timedelta(milliseconds=500)
            ),
            # Latest quote already 14s after alert (for delayed intake)
            "AMD": _StubQuoteObj(
                bid_price=125.00, ask_price=125.04, timestamp=t_fire + timedelta(seconds=14)
            ),
            # Latest quote jumped 4s past t_fire even though now_utc is t_fire + 1.5s
            "MSFT": _StubQuoteObj(
                bid_price=420.00, ask_price=420.04, timestamp=t_fire + timedelta(seconds=4)
            ),
        },
        quotes={
            "AMD": [
                _StubQuoteObj(
                    bid_price=124.80, ask_price=124.84, timestamp=t_fire - timedelta(seconds=2)
                )
            ],
            "MSFT": [
                _StubQuoteObj(
                    bid_price=419.80, ask_price=419.84, timestamp=t_fire - timedelta(seconds=1)
                )
            ],
        },
        daily_bars={"NVDA": daily_ok, "META": daily_ok, "AMD": daily_ok, "MSFT": daily_ok},
        bars={
            sym: [
                _StubBarObj(
                    timestamp=datetime(2026, 12, 16, 14, 45, 0, tzinfo=UTC),
                    open=100.0,
                    high=101.0,
                    low=99.5,
                    close=100.5,
                    volume=50_000,
                )
            ]
            for sym in ("NVDA", "META", "AMD", "MSFT")
        },
    )
    trading_stub = _StubTradingClient(
        {
            "NVDA": _StubAssetObj(symbol="NVDA", shortable=True, easy_to_borrow=True),
            "META": _StubAssetObj(symbol="META", shortable=True, easy_to_borrow=True),
            "AMD": _StubAssetObj(symbol="AMD", shortable=True, easy_to_borrow=True),
            "MSFT": _StubAssetObj(symbol="MSFT", shortable=True, easy_to_borrow=True),
        }
    )
    clock = _FakeClock()
    adapter = AlpacaSipCaptureAdapter(
        data_client=client,
        trading_client=trading_stub,
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )

    # Case 1 (R3 P1-A): Fresh intake populates NATR/SSR/borrow/HTB with ZERO model_copy!
    live_fresh = adapter.capture_live_entry_quotes(
        symbol_events={
            "NVDA": (ev_fresh.event_id, t_fire),
            "META": (ev_fresh_short.event_id, t_fire),
            "MSFT": (ev_jumped.event_id, t_fire),
        },
        now_utc=t_fire + timedelta(seconds=1, milliseconds=500),
        include_daily_context=True,
        include_same_day_ssr=True,
        include_borrow_status=True,
        htb_borrow_bps_by_symbol={"META": Decimal("30"), "AMD": Decimal("30")},
        pit_borrow_provider=lambda _sym, _dt: (True, True),
    )
    assert live_fresh["NVDA"].quote_book_state == "CLOCK_SKEW_CLAMPED"
    assert live_fresh["NVDA"].quote_age_sec == Decimal("-1.0000")
    assert live_fresh["NVDA"].natr_pct is not None
    assert live_fresh["META"].quote_book_state == "TWO_SIDED_VALID"
    assert live_fresh["META"].natr_pct is not None
    assert live_fresh["META"].shortable is True
    assert live_fresh["META"].easy_to_borrow is True
    assert live_fresh["META"].ssr_active is False
    assert live_fresh["META"].htb_borrow_bps == Decimal("30")
    assert live_fresh["MSFT"].quote_book_state == "TWO_SIDED_VALID"
    assert live_fresh["MSFT"].quote_age_sec == Decimal("1.0000")

    # Case 2: Delayed intake (now = t_fire + 15s, e.g. post-confirm window) -> routes to historical!
    live_delayed = adapter.capture_live_entry_quotes(
        symbol_events={"AMD": (ev_delayed.event_id, t_fire)},
        now_utc=t_fire + timedelta(seconds=15),
        include_daily_context=True,
        include_borrow_status=True,
        htb_borrow_bps_by_symbol={"AMD": Decimal("30")},
    )
    assert live_delayed["AMD"].quote_book_state == "TWO_SIDED_VALID"
    assert live_delayed["AMD"].quote_age_sec == Decimal("2.0000")
    assert live_delayed["AMD"].htb_borrow_bps == Decimal("30")

    # Feed fresh NVDA LONG, fresh META SHORT, and delayed AMD directly to evaluator (no model_copy)
    nvda_bar = _make_bar(
        "NVDA",
        first_open,
        o="140.05",
        h="140.50",
        lo="139.90",
        c="140.40",
        exit_bid="140.38",
        exit_ask="140.42",
    )
    meta_bar = _make_bar(
        "META",
        first_open,
        o="500.00",
        h="500.20",
        lo="498.50",
        c="498.80",
        exit_bid="498.75",
        exit_ask="498.85",
    )
    amd_bar = _make_bar(
        "AMD",
        first_open,
        o="124.85",
        h="125.20",
        lo="124.75",
        c="125.10",
        exit_bid="125.08",
        exit_ask="125.12",
    )
    now_eval = first_open + timedelta(minutes=5)
    nvda_out = evaluate_horizon_outcome(
        event=ev_fresh,
        entry_quote=live_fresh["NVDA"],
        forward_bars=[nvda_bar],
        horizon="1m",
        now_utc=now_eval,
        capture_watermark_utc=now_eval,
    )
    meta_out = evaluate_horizon_outcome(
        event=ev_fresh_short,
        entry_quote=live_fresh["META"],
        forward_bars=[meta_bar],
        horizon="1m",
        now_utc=now_eval,
        capture_watermark_utc=now_eval,
    )
    amd_out = evaluate_horizon_outcome(
        event=ev_delayed,
        entry_quote=live_delayed["AMD"],
        forward_bars=[amd_bar],
        horizon="1m",
        now_utc=now_eval,
        capture_watermark_utc=now_eval,
    )
    assert nvda_out.maturity_state == "MATURE_GRADED"
    assert meta_out.maturity_state == "MATURE_GRADED"
    assert meta_out.execution_state != "REJECTED_EXECUTION_GATE"
    assert meta_out.net_return_bps is not None and meta_out.net_return_bps > Decimal("0")
    assert amd_out.maturity_state == "MATURE_GRADED"


def test_r2_p1_4_session_crossing_horizons_never_fill_stop_market_in_after_hours() -> None:
    """R2 P1-4: 15:45 ET RTH 30m crossing into 16:05 ET AFTER_HOURS uses STOP_LIMIT."""
    # 15:45:10 EST = 20:45:10 UTC (RTH); 30m window runs 15:46..16:15 EST (crosses 16:00 RTH close!)
    rth_late = datetime(2026, 12, 16, 20, 45, 10, tzinfo=UTC)
    first_open = ceil_minute_utc(rth_late)  # 20:46:00Z (15:46 EST)

    ev = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=rth_late
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=rth_late,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    assert ev.resolved_session == "RTH"
    entry_q = validate_entry_nbbo_quote(
        event_id=ev.event_id,
        feed="sip",
        bid=Decimal("100.00"),
        ask=Decimal("100.04"),
        quote_ts_utc=rth_late - timedelta(seconds=2),
        alert_ts_utc=rth_late,
        natr_pct=Decimal("0.02"),
    )

    # Bars 0..18 (15:46..16:04 EST) hold flat near $100; bar 19 (16:05 EST AFTER_HOURS) gaps to $94!
    bars_30m: list[ForwardSipBar] = []
    for i in range(30):
        ts = first_open + timedelta(minutes=i)
        if i < 19:
            bars_30m.append(
                _make_bar(
                    "NVDA",
                    ts,
                    o="100.02",
                    h="100.15",
                    lo="99.90",
                    c="100.05",
                    exit_bid="100.03",
                    exit_ask="100.07",
                )
            )
        else:
            bars_30m.append(
                _make_bar(
                    "NVDA",
                    ts,
                    o="94.00",
                    h="94.20",
                    lo="93.80",
                    c="94.10",
                    exit_bid="94.05",
                    exit_ask="94.15",
                )
            )

    now_eval = first_open + timedelta(minutes=35)
    outcome = evaluate_horizon_outcome(
        event=ev,
        entry_quote=entry_q,
        forward_bars=bars_30m,
        horizon="30m",
        now_utc=now_eval,
        capture_watermark_utc=now_eval,
    )
    assert outcome.maturity_state == "MATURE_GRADED"
    assert outcome.execution_state == "UNFILLED_COLLAR_EXPOSURE"
    assert outcome.unfilled_collar_exposure is True
    assert outcome.net_return_bps is not None and outcome.net_return_bps < Decimal("-550")

    sim = simulate_collared_stop_execution(
        symbol="NVDA",
        side="LONG",
        track=1,
        session="RTH",
        entry_price=Decimal("100.02"),
        stop_price=None,
        qty=1,
        forward_bars=bars_30m,
        entry_quote=NbboQuote(bid=Decimal("100.00"), ask=Decimal("100.04")),
        natr_pct=Decimal("0.02"),
        alert_ts_utc=rth_late,
    )
    assert sim.session_crossed is True
    assert sim.order_mode == "STOP_LIMIT"
    assert sim.collar_bps == Decimal("35")
    assert sim.execution_state == "UNFILLED_COLLAR_EXPOSURE"
    # Strictest initial_max_loss_pct across RTH (2.5%) & AFTER_HOURS (1.5%) caps stop at 1.5%
    assert sim.effective_initial_stop == Decimal("98.52")

    # Explicit STOP_MARKET across extended hours MUST raise fail-closed!
    with pytest.raises(ValueError, match="STOP_MARKET is prohibited"):
        simulate_collared_stop_execution(
            symbol="NVDA",
            side="LONG",
            track=1,
            session="RTH",
            entry_price=Decimal("100.02"),
            stop_price=None,
            qty=1,
            forward_bars=bars_30m,
            entry_quote=NbboQuote(bid=Decimal("100.00"), ask=Decimal("100.04")),
            natr_pct=Decimal("0.02"),
            order_mode="STOP_MARKET",
        )

    # AFTER_HOURS (19:30 EST) crossing into OVERNIGHT (20:00 EST) widens collar to OVERNIGHT 50bp!
    ah_late = datetime(2026, 12, 17, 0, 58, 10, tzinfo=UTC)  # 19:58:10 EST (AFTER_HOURS)
    ah_open = ceil_minute_utc(ah_late)  # 19:59 EST (AH), next bar 20:00 EST (OVERNIGHT)
    ah_to_on_bars = [
        _make_bar(
            "NVDA",
            ah_open,
            o="100.00",
            h="100.10",
            lo="99.90",
            c="100.00",
            exit_bid="99.98",
            exit_ask="100.02",
        ),
        # 20:00 EST OVERNIGHT bar gaps -65bp below 98.50 stop -> UNFILLED with 50bp OVERNIGHT collar
        _make_bar(
            "NVDA",
            ah_open + timedelta(minutes=1),
            o="97.50",
            h="97.60",
            lo="97.40",
            c="97.55",
            exit_bid="97.50",
            exit_ask="97.60",
        ),
    ]
    sim_on = simulate_collared_stop_execution(
        symbol="NVDA",
        side="LONG",
        track=1,
        session="AFTER_HOURS",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("98.50"),
        qty=1,
        forward_bars=ah_to_on_bars,
        entry_quote=NbboQuote(bid=Decimal("99.98"), ask=Decimal("100.02")),
        natr_pct=Decimal("0.02"),
        alert_ts_utc=ah_late,
    )
    assert sim_on.session_crossed is True
    assert sim_on.order_mode == "STOP_LIMIT"
    assert sim_on.collar_bps == Decimal("50")
    assert sim_on.execution_state == "UNFILLED_COLLAR_EXPOSURE"


def test_r2_p1_5_overnight_pre_midnight_same_day_rule201_ssr_blocks_ibkr_short() -> None:
    """R2 P1-5 + P2 #10: 20:30 ET Dec 16 OVERNIGHT IBKR SHORT catches Dec 16 RTH SSR."""
    # Dec 16 20:30:00 EST = Dec 17 01:30:00 UTC (OVERNIGHT, before midnight ET!)
    overnight_ts = datetime(2026, 12, 17, 1, 30, 0, tzinfo=UTC)
    ev = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache",
            symbol="AG",
            side="SHORT",
            fired_at_utc=overnight_ts,
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="AG",
        side="SHORT",
        track=2,
        fired_at_utc=overnight_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    assert ev.resolved_session == "OVERNIGHT"

    # Prior sessions Dec 14 & Dec 15 had no -10% drop (close=$10.00); Dec 16 14:15 ET RTH hit $8.80!
    daily_ok = _xnys_prior_daily_bars(
        prior_sessions=_XNYS_16_DAYS_TO_DEC15, high=10.20, low=9.80, close=10.00
    )
    dec16_rth_drop = [
        _StubBarObj(
            timestamp=datetime(2026, 12, 16, 19, 15, 0, tzinfo=UTC),  # 14:15 EST Dec 16 RTH
            open=9.40,
            high=9.50,
            low=8.80,
            close=8.95,
            volume=300_000,
        )
    ]
    clock = _FakeClock()
    client = _StubDataClient(
        quotes={
            "AG": [
                _StubQuoteObj(
                    bid_price=8.94, ask_price=8.96, timestamp=overnight_ts - timedelta(seconds=3)
                )
            ]
        },
        trades={"AG": [_StubTradeObj(price=8.95, timestamp=overnight_ts - timedelta(seconds=2))]},
        daily_bars={"AG": daily_ok},
        bars={"AG": dec16_rth_drop},
    )
    adapter = AlpacaSipCaptureAdapter(
        data_client=client,
        trading_client=_StubTradingClient(
            {"AG": _StubAssetObj(symbol="AG", shortable=True, easy_to_borrow=False)}
        ),
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )

    q_on = adapter.capture_entry_sip_quote(
        event_id=ev.event_id,
        symbol="AG",
        alert_ts_utc=overnight_ts,
        htb_borrow_bps=Decimal("1500"),
    )
    assert q_on.ssr_active is True

    # Even on IBKR (which allows OVERNIGHT HTB shorts), SSR blocks opening the short!
    first_open = ceil_minute_utc(overnight_ts)
    on_bar = _make_bar(
        "AG",
        first_open,
        o="8.95",
        h="8.98",
        lo="8.90",
        c="8.92",
        feed="boats",
        exit_bid="8.91",
        exit_ask="8.93",
    )
    out = evaluate_horizon_outcome(
        event=ev,
        entry_quote=q_on,
        forward_bars=[on_bar],
        horizon="1m",
        now_utc=first_open + timedelta(minutes=5),
        capture_watermark_utc=first_open + timedelta(minutes=5),
        venue="IBKR",
    )
    assert out.maturity_state == "MATURE_GRADED"
    assert out.execution_state == "REJECTED_EXECUTION_GATE"
    assert out.net_return_bps is None

    # P2 #10: Post-holdout Oct 20 alert with Oct 15 holdout bar + Oct 16 & Oct 19 clean sessions
    # STILL resolves ssr_active=False cleanly while keeping natr_pct=None (zero holdout leakage)!
    oct20_ts = datetime(2026, 10, 20, 15, 0, 0, tzinfo=UTC)
    post_holdout_daily = _xnys_prior_daily_bars(
        prior_sessions=[(2026, 10, 15), (2026, 10, 16), (2026, 10, 19)],
        high=50.5,
        low=49.5,
        close=50.0,
    )
    client_oct = _StubDataClient(
        quotes={
            "AG": [
                _StubQuoteObj(
                    bid_price=50.00, ask_price=50.02, timestamp=oct20_ts - timedelta(seconds=2)
                )
            ]
        },
        daily_bars={"AG": post_holdout_daily},
        bars={
            "AG": [
                _StubBarObj(
                    timestamp=datetime(2026, 10, 20, 14, 0, 0, tzinfo=UTC),
                    open=50.0,
                    high=50.2,
                    low=49.8,
                    close=50.1,
                    volume=50_000,
                )
            ]
        },
    )
    adapter_oct = AlpacaSipCaptureAdapter(
        data_client=client_oct,
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )
    q_oct = adapter_oct.capture_entry_sip_quote(
        event_id=_make_event_id("OCT20|SSR"),
        symbol="AG",
        alert_ts_utc=oct20_ts,
    )
    assert q_oct.ssr_active is False
    assert q_oct.natr_pct is None


def test_r2_p2_ffill_consistency_bar_enrichment_upsert_and_strict_inputs(tmp_path: Path) -> None:
    """P2 #2/#3/#6/#11/#14: ffill MTM consistency, bar enrichment upsert, strict inputs."""
    # P2 #6: ffill HELD_TO_HORIZON marks net_return_bps to horizon_exit_override.mid!
    pre_ts = datetime(2026, 12, 16, 13, 0, 10, tzinfo=UTC)  # 08:00:10 EST PRE_MARKET
    first_open = ceil_minute_utc(pre_ts)  # 13:01:00Z
    ev = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="GGR", side="LONG", fired_at_utc=pre_ts
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="GGR",
        side="LONG",
        track=2,
        fired_at_utc=pre_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    entry_q = validate_entry_nbbo_quote(
        event_id=ev.event_id,
        feed="sip",
        bid=Decimal("10.00"),
        ask=Decimal("10.02"),
        quote_ts_utc=pre_ts - timedelta(seconds=2),
        alert_ts_utc=pre_ts,
        natr_pct=Decimal("0.03"),
    )
    # 3 observed bars of 5 (60% >= 50%) staying above stop (HELD_TO_HORIZON),
    # last observed close=10.03, horizon-end NBBO mid=10.20 (tight spread 19.6bp)
    bars_3_of_5 = [
        _make_bar(
            "GGR",
            first_open + timedelta(minutes=i),
            o="10.01",
            h="10.04",
            lo="10.00",
            c="10.03",
            exit_bid="10.02",
            exit_ask="10.04",
        )
        for i in range(3)
    ]
    horizon_end_nbbo = NbboQuote(bid=Decimal("10.19"), ask=Decimal("10.21"))
    out_ffill = evaluate_horizon_outcome(
        event=ev,
        entry_quote=entry_q,
        forward_bars=bars_3_of_5,
        horizon="5m",
        now_utc=first_open + timedelta(minutes=10),
        capture_watermark_utc=first_open + timedelta(minutes=10),
        allow_ext_no_trade_ffill=True,
        exit_quote_resolver=lambda _s, _t: horizon_end_nbbo,
    )
    assert out_ffill.maturity_state == "MATURE_GRADED"
    assert out_ffill.execution_state == "HELD_TO_HORIZON"
    assert out_ffill.ffill_no_trade is True
    assert out_ffill.fwd_return_bps is not None
    assert out_ffill.net_return_bps is not None
    assert out_ffill.eff_spread_bps is not None
    # Gross MTM matches fwd_return_bps (both use horizon_end_nbbo.mid = 10.20, NOT bar close 10.07!)
    assert abs(
        (out_ffill.fwd_return_bps - out_ffill.eff_spread_bps) - out_ffill.net_return_bps
    ) <= Decimal("0.0002")

    # Mid-window stop on ffill window uses stop bar's OWN wide exit NBBO (NOT horizon_end_nbbo)!
    bars_mid_stop = [
        _make_bar(
            "GGR",
            first_open,
            o="10.02",
            h="10.12",
            lo="10.00",
            c="10.10",
            exit_bid="10.09",
            exit_ask="10.11",
        ),
        _make_bar(
            "GGR",
            first_open + timedelta(minutes=1),
            o="10.05",
            h="10.06",
            lo="9.95",
            c="9.98",
            exit_bid="9.90",
            exit_ask="10.10",  # 200bp exit spread on stop bar!
        ),
        _make_bar(
            "GGR",
            first_open + timedelta(minutes=2),
            o="10.00",
            h="10.05",
            lo="9.99",
            c="10.04",
            exit_bid="10.03",
            exit_ask="10.05",
        ),
    ]
    out_mid_stop = evaluate_horizon_outcome(
        event=ev,
        entry_quote=entry_q,
        forward_bars=bars_mid_stop,
        horizon="5m",
        now_utc=first_open + timedelta(minutes=10),
        capture_watermark_utc=first_open + timedelta(minutes=10),
        allow_ext_no_trade_ffill=True,
        exit_quote_resolver=lambda _s, _t: horizon_end_nbbo,
    )
    assert out_mid_stop.execution_state == "FILLED_STOP_LIMIT"
    assert out_mid_stop.eff_spread_bps is not None
    # Effective spread averages ~20bp entry + 200bp stop-bar exit (~110bp), NOT ~20bp horizon-end!
    assert out_mid_stop.eff_spread_bps > Decimal("100")

    # P2 #3: Dedicated MissingExitQuoteError raised on missing exit quote
    with pytest.raises(MissingExitQuoteError):
        simulate_collared_stop_execution(
            symbol="GGR",
            side="LONG",
            track=2,
            session="PRE_MARKET",
            entry_price=Decimal("10.01"),
            stop_price=None,
            qty=1,
            forward_bars=[
                _make_bar("GGR", first_open, o="10.02", h="10.10", lo="10.00", c="10.05")
            ],
            entry_quote=NbboQuote(bid=Decimal("10.00"), ask=Decimal("10.02")),
            natr_pct=Decimal("0.03"),
        )

    # P2 #11: upsert_forward_sip_bars enriches NULL exit NBBO; evaluator merges bare+enriched bar!
    bare_bar = _make_bar("GGR", first_open, o="10.02", h="10.12", lo="10.00", c="10.10")
    enriched_bar = _make_bar(
        "GGR",
        first_open,
        o="10.02",
        h="10.12",
        lo="10.00",
        c="10.10",
        exit_bid="10.09",
        exit_ask="10.11",
    )
    con = duckdb.connect(str(tmp_path / "enrich.duckdb"))
    try:
        store = SipCaptureStore(con)
        assert store.upsert_forward_sip_bars([bare_bar]) == 1
        assert store.upsert_forward_sip_bars([enriched_bar]) == 0
        row = con.execute(
            "SELECT exit_bid, exit_ask FROM alert_forward_sip_bars WHERE symbol = 'GGR'"
        ).fetchone()
        assert row is not None and row[0] == Decimal("10.090000") and row[1] == Decimal("10.110000")
    finally:
        con.close()

    merged_out = evaluate_horizon_outcome(
        event=ev,
        entry_quote=entry_q,
        forward_bars=[bare_bar, enriched_bar],
        horizon="1m",
        now_utc=first_open + timedelta(minutes=5),
        capture_watermark_utc=first_open + timedelta(minutes=5),
    )
    assert merged_out.maturity_state == "MATURE_GRADED"

    # P2 #2 + #14: "true" ffill_no_trade excluded; float 1.0 track rejected; crossing ok
    base_ts = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)
    readiness_str_ffill = evaluate_per_track_readiness(
        [
            {
                "event_id": _make_event_id("STR_FFILL"),
                "track": 1,
                "horizon": "5m",
                "fired_at_utc": base_ts,
                "maturity_state": "MATURE_GRADED",
                "ffill_no_trade": "true",
            }
        ],
        horizon="5m",
        track_baselines_sec={1: 80, 2: 75},
    )
    assert readiness_str_ffill[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].ffill_excluded_n == 1
    assert readiness_str_ffill[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].mature_n == 0

    for bad_track in (1.0, Decimal("1"), True):
        with pytest.raises(ValueError, match="Unsupported track"):
            evaluate_per_track_readiness(
                [
                    {
                        "event_id": _make_event_id(f"BAD_T|{bad_track}"),
                        "track": bad_track,
                        "horizon": "5m",
                        "fired_at_utc": base_ts,
                        "maturity_state": "MATURE_GRADED",
                    }
                ],
                horizon="5m",
                track_baselines_sec={1: 80, 2: 75},
            )

    assert resolve_event_side_from_parent_config(
        {"symbol": "NVDA", "parent_alert_id": 55},
        parent_configs=[{"alert_id": 55, "side": "LONG", "condition_type": "crossing"}],
    ) == ("LONG", None)
    assert resolve_event_side_from_parent_config(
        {"symbol": "NVDA", "parent_alert_id": 56},
        parent_configs=[{"alert_id": 56, "condition_type": "crossing"}],
    ) == ("UNKNOWN_SIDE", "SIDE_PARENT_CONDITION_UNRESOLVED")


# ---------------------------------------------------------------------------
# Opus 5.5 Round 3 Regression Suite (P1-A through P1-E + Key P2 Hardening)
# ---------------------------------------------------------------------------


def test_r3_p1_b_host_clock_skew_returns_pending_and_advances_in_store(tmp_path: Path) -> None:
    """R3 P1-B: fired_at = now + 1.5s returns PENDING_MATURITY (not terminal lookahead)."""
    now_intake = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)
    fired_at = now_intake + timedelta(seconds=1, milliseconds=500)
    first_open = ceil_minute_utc(fired_at)

    ev = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=fired_at
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=fired_at,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    bare_quote = validate_entry_nbbo_quote(
        event_id=ev.event_id,
        feed="sip",
        bid=Decimal("140.00"),
        ask=Decimal("140.04"),
        quote_ts_utc=now_intake,
        alert_ts_utc=fired_at,
    )
    enriched_quote = bare_quote.model_copy(update={"natr_pct": Decimal("0.02")})

    con = duckdb.connect(str(tmp_path / "skew.duckdb"))
    try:
        store = SipCaptureStore(con)
        store.upsert_alert_event(ev)
        # R3 P1-A store check: upsert_entry_sip_quote fills NULL context columns cleanly!
        store.upsert_entry_sip_quote(bare_quote)
        store.upsert_entry_sip_quote(enriched_quote)
        q_row = con.execute(
            "SELECT natr_pct FROM alert_entry_sip_quotes WHERE event_id = ?", [ev.event_id]
        ).fetchone()
        assert q_row is not None and q_row[0] == Decimal("0.020000")

        pending = evaluate_horizon_outcome(
            event=ev,
            entry_quote=enriched_quote,
            forward_bars=[],
            horizon="1m",
            now_utc=now_intake,
        )
        assert pending.maturity_state == "PENDING_MATURITY"
        store.upsert_sip_outcome(pending)

        bar = _make_bar(
            "NVDA",
            first_open,
            o="140.05",
            h="140.40",
            lo="139.95",
            c="140.30",
            exit_bid="140.28",
            exit_ask="140.32",
        )
        mature = evaluate_horizon_outcome(
            event=ev,
            entry_quote=enriched_quote,
            forward_bars=[bar],
            horizon="1m",
            now_utc=first_open + timedelta(minutes=5),
            capture_watermark_utc=first_open + timedelta(minutes=5),
        )
        assert mature.maturity_state == "MATURE_GRADED"
        store.upsert_sip_outcome(mature)

        stored = con.execute(
            "SELECT maturity_state, net_return_bps FROM alert_sip_outcomes "
            "WHERE event_id = ? AND horizon = '1m'",
            [ev.event_id],
        ).fetchone()
        assert stored is not None
        assert stored[0] == "MATURE_GRADED"
        assert stored[1] is not None
    finally:
        con.close()


def test_r3_p1_c_friday_close_and_weekday_1959_exit_nbbo_and_allowed_feeds() -> None:
    """R3 P1-C + P2 #3: Fri 20:00 ET close never crashes; weekday 19:59 bar uses SIP; IEX banned."""
    assert frozenset({"sip", "boats"}) == ALLOWED_SIP_FEEDS

    # Fri 2026-12-18 19:58:30 EST = Sat 2026-12-19 00:58:30 UTC (AFTER_HOURS)
    # 1m bar opens 19:59:00 EST (00:59:00Z), closes 20:00:00 EST (01:00:00Z = Fri close / CLOSED!)
    fri_ts = datetime(2026, 12, 19, 0, 58, 30, tzinfo=UTC)
    fri_open = ceil_minute_utc(fri_ts)  # 00:59:00Z
    fri_close = fri_open + timedelta(minutes=1)  # 01:00:00Z (Fri 20:00 ET)

    ev_fri = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=fri_ts
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=fri_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    assert ev_fri.resolved_session == "AFTER_HOURS"

    fri_client = _StubDataClient(
        quotes={
            "NVDA": [
                _StubQuoteObj(
                    bid_price=140.00, ask_price=140.04, timestamp=fri_ts - timedelta(seconds=2)
                ),
                _StubQuoteObj(
                    bid_price=140.40, ask_price=140.44, timestamp=fri_close - timedelta(seconds=1)
                ),
            ]
        },
        bars={
            "NVDA": [
                _StubBarObj(
                    timestamp=fri_open,
                    open=140.05,
                    high=140.50,
                    low=140.00,
                    close=140.42,
                    volume=5000,
                )
            ]
        },
        daily_bars={"NVDA": _xnys_prior_daily_bars(prior_sessions=_XNYS_16_DAYS_TO_DEC15)},
    )
    clock = _FakeClock()
    fri_adapter = AlpacaSipCaptureAdapter(
        data_client=fri_client,
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )

    now_post_close = fri_close + timedelta(minutes=5)
    fri_bars = fri_adapter.capture_forward_sip_bars(
        symbols=["NVDA"],
        start_utc=fri_ts,
        now_utc=now_post_close,
        attach_exit_nbbo_at_minutes=(1,),
    )
    assert len(fri_bars["NVDA"]) == 1
    assert fri_bars["NVDA"][0].exit_bid == Decimal("140.400000")
    assert fri_client.quote_requests[-1].feed == DataFeed.SIP

    # Evaluate using adapter.resolve_bar_exit_nbbo directly (no crash on Friday 20:00 ET!)
    q_fri = validate_entry_nbbo_quote(
        event_id=ev_fri.event_id,
        feed="sip",
        bid=Decimal("140.00"),
        ask=Decimal("140.04"),
        quote_ts_utc=fri_ts - timedelta(seconds=2),
        alert_ts_utc=fri_ts,
        natr_pct=Decimal("0.02"),
    )
    fri_out = evaluate_horizon_outcome(
        event=ev_fri,
        entry_quote=q_fri,
        forward_bars=fri_bars["NVDA"],
        horizon="1m",
        now_utc=now_post_close,
        capture_watermark_utc=now_post_close,
        exit_quote_resolver=fri_adapter.resolve_bar_exit_nbbo,
    )
    assert fri_out.maturity_state == "MATURE_GRADED"

    # Fri 19:59:30 ET rounds up to Fri 20:00:00 ET (CLOSED) -> returns empty dict cleanly (no raise)
    fri_195930 = datetime(2026, 12, 19, 0, 59, 30, tzinfo=UTC)
    assert fri_adapter.capture_forward_sip_bars(
        symbols=["NVDA"],
        start_utc=fri_195930,
        now_utc=fri_195930 + timedelta(minutes=10),
    ) == {"NVDA": []}

    # Weekday Wed 2026-12-16 19:59 ET bar closes at 20:00 ET (BOATS dark window starts AT 20:00 ET):
    # exit quote MUST be queried on DataFeed.SIP (the 19:59 AH bar's own session), NOT BOATS!
    wed_close_2000 = datetime(2026, 12, 17, 1, 0, 0, tzinfo=UTC)  # Wed 20:00:00 EST
    wed_client = _StubDataClient(
        quotes={
            "NVDA": [
                _StubQuoteObj(
                    bid_price=141.00,
                    ask_price=141.04,
                    timestamp=wed_close_2000 - timedelta(seconds=2),
                )
            ]
        }
    )
    wed_adapter = AlpacaSipCaptureAdapter(
        data_client=wed_client,
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )
    wed_exit = wed_adapter.resolve_bar_exit_nbbo("NVDA", wed_close_2000)
    assert wed_exit is not None and wed_exit.bid == Decimal("141.000000")
    assert wed_client.quote_requests[-1].feed == DataFeed.SIP

    # Friday 19:29 ET 60m ffill (window ends 20:30 ET CLOSED) clamps exit quote to Fri 20:00 ET!
    fri_1929 = datetime(2026, 12, 19, 0, 29, 10, tzinfo=UTC)
    ev_fri_60 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=fri_1929
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=fri_1929,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q_fri_60 = validate_entry_nbbo_quote(
        event_id=ev_fri_60.event_id,
        feed="sip",
        bid=Decimal("140.00"),
        ask=Decimal("140.04"),
        quote_ts_utc=fri_1929 - timedelta(seconds=2),
        alert_ts_utc=fri_1929,
        natr_pct=Decimal("0.02"),
    )
    # 30 unique bars (19:30..19:59 ET, 50% of 60m); resolver receives clamped Fri 20:00 ET!
    seen_resolver_ts: list[datetime] = []

    def _recording_resolver(sym: str, ts: datetime) -> NbboQuote | None:
        seen_resolver_ts.append(ts)
        return fri_adapter.resolve_bar_exit_nbbo(sym, ts)

    fri_30_bars = [
        _make_bar(
            "NVDA",
            ceil_minute_utc(fri_1929) + timedelta(minutes=i),
            o="140.05",
            h="140.30",
            lo="139.95",
            c="140.20",
            exit_bid="140.18",
            exit_ask="140.22",
        )
        for i in range(30)
    ]
    out_fri_ffill = evaluate_horizon_outcome(
        event=ev_fri_60,
        entry_quote=q_fri_60,
        forward_bars=fri_30_bars,
        horizon="60m",
        now_utc=datetime(2026, 12, 19, 2, 0, 0, tzinfo=UTC),
        capture_watermark_utc=datetime(2026, 12, 19, 2, 0, 0, tzinfo=UTC),
        allow_ext_no_trade_ffill=True,
        exit_quote_resolver=_recording_resolver,
    )
    assert out_fri_ffill.maturity_state == "MATURE_GRADED"
    assert seen_resolver_ts == [fri_close]

    # P2 #3: Non-SIP/BOATS feeds (e.g. IEX) rejected fail-closed!
    with pytest.raises(ValidationError, match="Unsupported feed"):
        EntrySipQuote(event_id=_make_event_id("IEX_Q"), feed="iex", quote_book_state="MISSING")
    with pytest.raises(ValidationError, match="Unsupported feed"):
        _make_bar("NVDA", fri_open, o="10", h="11", lo="9", c="10", feed="iex")
    with pytest.raises(ValueError, match="Unsupported forward bar feed"):
        fri_adapter.capture_forward_sip_bars(
            symbols=["NVDA"],
            start_utc=fri_ts,
            now_utc=now_post_close,
            feed=DataFeed.IEX,
        )


def test_r3_p1_d_promotion_gate_requires_mature_evidence_and_allows_distinct_shortfalls() -> None:
    """R3 P1-D + P2 #15: MATURE outcomes need quote+bars; shortfall rows never false-collide."""
    t1 = datetime(2026, 8, 26, 15, 0, 0, tzinfo=UTC)
    t1_dec = datetime(2026, 12, 8, 16, 0, 0, tzinfo=UTC)
    t2_dec = datetime(2026, 12, 9, 16, 0, 0, tzinfo=UTC)

    ev1 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t1
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1,
        data_origin="PREWALL_SIP_PIT",
    )
    q1 = validate_entry_nbbo_quote(
        event_id=ev1.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1 - timedelta(seconds=2),
        alert_ts_utc=t1,
        natr_pct=Decimal("0.02"),
    )
    b1 = _make_bar(
        "NVDA",
        ceil_minute_utc(t1),
        o="120.02",
        h="120.60",
        lo="119.95",
        c="120.50",
        exit_bid="120.48",
        exit_ask="120.52",
    )
    o1 = SipHorizonOutcomeRecord(
        event_id=ev1.event_id,
        horizon="1m",
        maturity_state="MATURE_GRADED",
        bars_evaluated=1,
        expected_bars=1,
        fwd_return_bps=Decimal("40.0000"),
        net_return_bps=Decimal("36.0000"),
        execution_state="HELD_TO_HORIZON",
        graded_at=t1 + timedelta(minutes=5),
    )

    # Cohort 1 with genuine MATURE event + genuine MISSING_DATA_SHORTFALL event passes!
    ev_miss_1 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_grand_rank_alerts",
            symbol="AMD",
            side="LONG",
            fired_at_utc=t1 + timedelta(minutes=2),
        ),
        source="tv_grand_rank_alerts",
        symbol="AMD",
        side="LONG",
        track=1,
        fired_at_utc=t1 + timedelta(minutes=2),
        data_origin="PREWALL_SIP_PIT",
    )
    q_miss_1 = EntrySipQuote(event_id=ev_miss_1.event_id, feed="sip", quote_book_state="MISSING")
    o_miss_1 = SipHorizonOutcomeRecord(
        event_id=ev_miss_1.event_id,
        horizon="1m",
        maturity_state="MISSING_DATA_SHORTFALL",
        bars_evaluated=0,
        expected_bars=1,
        graded_at=t1 + timedelta(minutes=5),
    )
    cohort1 = assert_promotion_dataset_accepted(
        [ev1, ev_miss_1],
        quotes=[q1, q_miss_1],
        bars=[b1],
        outcomes=[o1, o_miss_1],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert len(cohort1.event_content_fingerprints) == 1

    # False-negative attack: re-stamp ev1 + copied MATURE outcome WITHOUT quotes/bars -> REJECTED!
    ev1_dec = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t1_dec
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1_dec,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    o1_evade = o1.model_copy(
        update={"event_id": ev1_dec.event_id, "graded_at": t1_dec + timedelta(minutes=5)}
    )
    evade_res = evaluate_promotion_dataset_gate(
        [ev1_dec],
        quotes=(),
        bars=(),
        outcomes=[o1_evade],
        prior_dataset_digests=frozenset({cohort1.dataset_sha256}),
        prior_event_ids=frozenset({ev1.event_id, ev_miss_1.event_id}),
        prior_content_fingerprints=cohort1.ledger_content_fingerprints,
    )
    assert evade_res.passed is False
    assert "UNSUPPORTED_MATURE_OUTCOME_EVIDENCE" in evade_res.rejection_reasons

    # False-positive prevention: genuine Cohort 2 with another AMD LONG T1 RTH shortfall PASSES!
    ev_miss_2 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_grand_rank_alerts", symbol="AMD", side="LONG", fired_at_utc=t2_dec
        ),
        source="tv_grand_rank_alerts",
        symbol="AMD",
        side="LONG",
        track=1,
        fired_at_utc=t2_dec,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q_miss_2 = EntrySipQuote(event_id=ev_miss_2.event_id, feed="sip", quote_book_state="MISSING")
    o_miss_2 = SipHorizonOutcomeRecord(
        event_id=ev_miss_2.event_id,
        horizon="1m",
        maturity_state="MISSING_DATA_SHORTFALL",
        bars_evaluated=0,
        expected_bars=1,
        graded_at=t2_dec + timedelta(minutes=5),
    )
    cohort2 = assert_promotion_dataset_accepted(
        [ev_miss_2],
        quotes=[q_miss_2],
        bars=(),
        outcomes=[o_miss_2],
        prior_dataset_digests=frozenset({cohort1.dataset_sha256}),
        prior_event_ids=frozenset({ev1.event_id, ev_miss_1.event_id}),
        prior_content_fingerprints=cohort1.ledger_content_fingerprints,
    )
    assert cohort2.passed is True

    # P2 #15: REJECTED_EXECUTION_GATE cannot carry non-null net_return_bps
    with pytest.raises(ValidationError, match="REJECTED_EXECUTION_GATE"):
        SipHorizonOutcomeRecord(
            event_id=ev1.event_id,
            horizon="1m",
            maturity_state="MATURE_GRADED",
            bars_evaluated=0,
            expected_bars=1,
            execution_state="REJECTED_EXECUTION_GATE",
            net_return_bps=Decimal("10.0000"),
            graded_at=t1 + timedelta(minutes=5),
        )


def test_r3_p1_e_split_adjusted_requests_and_pre_to_rth_stop_limit_and_record_only() -> None:
    """R3 P1-E + P2 #10 + P2 #12: Adjustment.SPLIT on daily/SSR bars; PRE->RTH stays STOP_LIMIT."""
    rth_ts = datetime(2026, 12, 16, 15, 30, 0, tzinfo=UTC)  # 10:30 EST RTH
    # 1:10 reverse split effective Dec 16: split-adjusted prior close = $10.00 (raw was $1.00);
    # same-day RTH drops to $8.50 (-15%) -> triggers Rule 201 SSR!
    split_adj_daily = _xnys_prior_daily_bars(
        prior_sessions=_XNYS_16_DAYS_TO_DEC15, high=10.30, low=9.70, close=10.00
    )
    same_day_split_drop = [
        _StubBarObj(
            timestamp=datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC),
            open=9.80,
            high=9.90,
            low=8.50,
            close=8.60,
            volume=150_000,
        )
    ]
    clock = _FakeClock()
    client = _StubDataClient(
        quotes={
            "RSPL": [
                _StubQuoteObj(
                    bid_price=8.58, ask_price=8.62, timestamp=rth_ts - timedelta(seconds=2)
                )
            ]
        },
        trades={"RSPL": [_StubTradeObj(price=8.60, timestamp=rth_ts - timedelta(seconds=1))]},
        daily_bars={"RSPL": split_adj_daily},
        bars={"RSPL": same_day_split_drop},
    )
    adapter = AlpacaSipCaptureAdapter(
        data_client=client,
        trading_client=_StubTradingClient(
            {"RSPL": _StubAssetObj(symbol="RSPL", shortable=True, easy_to_borrow=True)}
        ),
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )

    q_rspl = adapter.capture_entry_sip_quote(
        event_id=_make_event_id("RSPL|SPLIT_SSR"),
        symbol="RSPL",
        alert_ts_utc=rth_ts,
        htb_borrow_bps=Decimal("30"),
    )
    assert len(client.bar_requests) == 2
    assert all(req.adjustment == Adjustment.SPLIT for req in client.bar_requests)
    assert q_rspl.ssr_active is True

    # P2 #10: PRE_MARKET entry crossing into 09:30 ET RTH open gap keeps STOP_LIMIT (never MARKET)!
    pre_0928 = datetime(2026, 12, 16, 14, 28, 10, tzinfo=UTC)  # 09:28:10 EST PRE_MARKET
    pre_open = ceil_minute_utc(pre_0928)  # 09:29 EST (PRE), next bar 09:30 EST (RTH!)
    pre_to_rth_bars = [
        _make_bar(
            "JBL",
            pre_open,
            o="100.00",
            h="100.10",
            lo="99.90",
            c="100.00",
            exit_bid="99.98",
            exit_ask="100.02",
        ),
        _make_bar(
            "JBL",
            pre_open + timedelta(minutes=1),  # 09:30 EST RTH open gaps -5% below 98.50 stop!
            o="95.00",
            h="95.20",
            lo="94.80",
            c="95.10",
            exit_bid="95.05",
            exit_ask="95.15",
        ),
    ]
    sim_pre_rth = simulate_collared_stop_execution(
        symbol="JBL",
        side="LONG",
        track=1,
        session="PRE_MARKET",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("98.50"),
        qty=1,
        forward_bars=pre_to_rth_bars,
        entry_quote=NbboQuote(bid=Decimal("99.98"), ask=Decimal("100.02")),
        natr_pct=Decimal("0.02"),
        alert_ts_utc=pre_0928,
    )
    assert sim_pre_rth.session_crossed is True
    assert sim_pre_rth.order_mode == "STOP_LIMIT"
    assert sim_pre_rth.execution_state == "UNFILLED_COLLAR_EXPOSURE"

    # P2 #12: Arbitrary config key containing normalized "RECORDONLY" string value is blocked!
    dec_ro = evaluate_paper_lane_entry_gate(
        lane_account="ALPACA_PA3",
        symbol="NVDA",
        as_of_utc=rth_ts,
        quarantine_entries=(),
        raw_lane_config={"custom_policy_label": "shadow-record-only-v2"},
    )
    assert dec_ro.allowed is False
    assert dec_ro.reason == "PAPER_BREAKER_RECORD_ONLY_FORBIDDEN"


# ---------------------------------------------------------------------------
# Opus 5.5 Round 4 Regression Suite (R4 P1-1, P1-2, P1-3 + Key P2 Hardening)
# ---------------------------------------------------------------------------


def test_r4_p1_1_per_bar_evidence_tokens_block_evasion_and_prevent_quote_only_collisions() -> None:
    """R4 P1-1 + P2 #5: Outcome-free per-bar tokens catch replays; quote-only shortfalls pass."""
    t1 = datetime(2026, 8, 26, 15, 0, 0, tzinfo=UTC)
    t1_dec = datetime(2026, 12, 8, 16, 0, 0, tzinfo=UTC)
    t_ggr_1 = datetime(2026, 12, 16, 13, 10, 0, tzinfo=UTC)  # 08:10 EST PRE_MARKET
    t_ggr_2 = datetime(2026, 12, 17, 13, 10, 0, tzinfo=UTC)  # Next day same quote, 0 bars

    ev1 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t1
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1,
        data_origin="PREWALL_SIP_PIT",
    )
    q1 = validate_entry_nbbo_quote(
        event_id=ev1.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1 - timedelta(seconds=2),
        alert_ts_utc=t1,
        natr_pct=Decimal("0.02"),
    )
    bars_5m_orig = [
        _make_bar(
            "NVDA",
            ceil_minute_utc(t1) + timedelta(minutes=i),
            o="120.02",
            h="120.60",
            lo="119.95",
            c="120.50",
            v=1000 + i,
            exit_bid="120.48",
            exit_ask="120.52",
        )
        for i in range(5)
    ]
    o1 = SipHorizonOutcomeRecord(
        event_id=ev1.event_id,
        horizon="1m",
        maturity_state="MATURE_GRADED",
        bars_evaluated=1,
        expected_bars=1,
        fwd_return_bps=Decimal("40.0000"),
        net_return_bps=Decimal("36.0000"),
        execution_state="HELD_TO_HORIZON",
        graded_at=ceil_minute_utc(t1) + timedelta(minutes=5),
    )
    cohort1 = assert_promotion_dataset_accepted(
        [ev1],
        quotes=[q1],
        bars=bars_5m_orig,
        outcomes=[o1],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert len(cohort1.event_content_fingerprints) == 5

    # Evasion A1: Re-stamp + keep ONLY 1 of 5 bars + append extra PENDING_MATURITY 60m row -> CAUGHT
    ev1_dec = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t1_dec
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1_dec,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q1_dec = validate_entry_nbbo_quote(
        event_id=ev1_dec.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1_dec - timedelta(seconds=2),
        alert_ts_utc=t1_dec,
        natr_pct=Decimal("0.02"),
    )
    b1_dec_only = _make_bar(
        "NVDA",
        ceil_minute_utc(t1_dec),
        o="120.02",
        h="120.60",
        lo="119.95",
        c="120.50",
        v=1000,
        exit_bid="120.48",
        exit_ask="120.52",
    )
    o1_dec = o1.model_copy(
        update={
            "event_id": ev1_dec.event_id,
            "graded_at": ceil_minute_utc(t1_dec) + timedelta(minutes=5),
        }
    )
    p60 = SipHorizonOutcomeRecord(
        event_id=ev1_dec.event_id,
        horizon="60m",
        maturity_state="PENDING_MATURITY",
        bars_evaluated=0,
        expected_bars=60,
        graded_at=ceil_minute_utc(t1_dec) + timedelta(minutes=5),
    )
    evade_pending = evaluate_promotion_dataset_gate(
        [ev1_dec],
        quotes=[q1_dec],
        bars=[b1_dec_only],
        outcomes=[o1_dec, p60],
        prior_dataset_digests=frozenset({cohort1.dataset_sha256}),
        prior_event_ids=frozenset({ev1.event_id}),
        prior_content_fingerprints=cohort1.ledger_content_fingerprints,
    )
    assert evade_pending.passed is False
    assert "DUPLICATE_RESTAMPED_EVENT_CONTENT" in evade_pending.rejection_reasons

    # Evasion A2: Re-stamp + fee regrade changing net_return_bps (36 -> 31) -> CAUGHT!
    o1_regraded = o1_dec.model_copy(update={"net_return_bps": Decimal("31.0000")})
    evade_regrade = evaluate_promotion_dataset_gate(
        [ev1_dec],
        quotes=[q1_dec],
        bars=[b1_dec_only],
        outcomes=[o1_regraded],
        prior_dataset_digests=frozenset({cohort1.dataset_sha256}),
        prior_event_ids=frozenset({ev1.event_id}),
        prior_content_fingerprints=cohort1.ledger_content_fingerprints,
    )
    assert evade_regrade.passed is False
    assert "DUPLICATE_RESTAMPED_EVENT_CONTENT" in evade_regrade.rejection_reasons

    # False-Positive B: Identical quote-only (0 bars) GGR shortfall on Dec 16 AND Dec 17 -> PASSES!
    ev_ggr_1 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="GGR", side="LONG", fired_at_utc=t_ggr_1
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="GGR",
        side="LONG",
        track=2,
        fired_at_utc=t_ggr_1,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q_ggr_1 = validate_entry_nbbo_quote(
        event_id=ev_ggr_1.event_id,
        feed="sip",
        bid=Decimal("2.90"),
        ask=Decimal("2.92"),
        quote_ts_utc=t_ggr_1 - timedelta(seconds=2),
        alert_ts_utc=t_ggr_1,
    )
    o_ggr_1 = SipHorizonOutcomeRecord(
        event_id=ev_ggr_1.event_id,
        horizon="5m",
        maturity_state="MISSING_DATA_SHORTFALL",
        bars_evaluated=0,
        expected_bars=5,
        graded_at=t_ggr_1 + timedelta(minutes=10),
    )
    ggr_cohort_1 = assert_promotion_dataset_accepted(
        [ev_ggr_1],
        quotes=[q_ggr_1],
        bars=(),
        outcomes=[o_ggr_1],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert ggr_cohort_1.event_content_fingerprints == ()

    ev_ggr_2 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="GGR", side="LONG", fired_at_utc=t_ggr_2
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="GGR",
        side="LONG",
        track=2,
        fired_at_utc=t_ggr_2,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q_ggr_2 = validate_entry_nbbo_quote(
        event_id=ev_ggr_2.event_id,
        feed="sip",
        bid=Decimal("2.90"),
        ask=Decimal("2.92"),
        quote_ts_utc=t_ggr_2 - timedelta(seconds=2),
        alert_ts_utc=t_ggr_2,
    )
    o_ggr_2 = SipHorizonOutcomeRecord(
        event_id=ev_ggr_2.event_id,
        horizon="5m",
        maturity_state="MISSING_DATA_SHORTFALL",
        bars_evaluated=0,
        expected_bars=5,
        graded_at=t_ggr_2 + timedelta(minutes=10),
    )
    ggr_cohort_2 = assert_promotion_dataset_accepted(
        [ev_ggr_2],
        quotes=[q_ggr_2],
        bars=(),
        outcomes=[o_ggr_2],
        prior_dataset_digests=frozenset({ggr_cohort_1.dataset_sha256}),
        prior_event_ids=frozenset({ev_ggr_1.event_id}),
        prior_content_fingerprints=ggr_cohort_1.ledger_content_fingerprints,
    )
    assert ggr_cohort_2.passed is True

    # P2 #5: Stale cross-day quote paired with MATURE outcome fails evidence gate
    stale_q_paired = validate_entry_nbbo_quote(
        event_id=ev1_dec.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1_dec - timedelta(days=1),
        alert_ts_utc=t1_dec - timedelta(days=1),
    )
    stale_ev_res = evaluate_promotion_dataset_gate(
        [ev1_dec],
        quotes=[stale_q_paired],
        bars=[b1_dec_only],
        outcomes=[o1_dec],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert stale_ev_res.passed is False
    assert "UNSUPPORTED_MATURE_OUTCOME_EVIDENCE" in stale_ev_res.rejection_reasons


def test_r4_p1_2_sweep_capture_race_unclosed_bar_returns_pending_then_matures(
    tmp_path: Path,
) -> None:
    """R4 P1-2: Sweep/capture concurrency race returns PENDING, then advances to MATURE in store."""
    alert_ts = datetime(2026, 12, 16, 15, 20, 5, tzinfo=UTC)
    first_open = ceil_minute_utc(alert_ts)  # 15:21:00Z
    ev = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_grand_rank_alerts", symbol="NVDA", side="LONG", fired_at_utc=alert_ts
        ),
        source="tv_grand_rank_alerts",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=alert_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    quote = validate_entry_nbbo_quote(
        event_id=ev.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=alert_ts - timedelta(seconds=2),
        alert_ts_utc=alert_ts,
        natr_pct=Decimal("0.02"),
    )
    forward_5m = [
        _make_bar(
            "NVDA",
            first_open + timedelta(minutes=i),
            o="120.05",
            h="120.50",
            lo="119.90",
            c="120.30",
            exit_bid="120.28",
            exit_ask="120.32",
        )
        for i in range(5)
    ]

    con = duckdb.connect(str(tmp_path / "race.duckdb"))
    try:
        store = SipCaptureStore(con)
        store.upsert_alert_event(ev)
        store.upsert_entry_sip_quote(quote)
        store.upsert_forward_sip_bars(forward_5m)

        # Sweep captured now_eval = first_open + 3m59s while capture worker already wrote bar[3]
        # (closing at first_open + 4m > now_eval) -> MUST return PENDING_MATURITY, not lookahead!
        race_res = evaluate_horizon_outcome(
            event=ev,
            entry_quote=quote,
            forward_bars=forward_5m[:4],
            horizon="5m",
            now_utc=first_open + timedelta(minutes=3, seconds=59),
        )
        assert race_res.maturity_state == "PENDING_MATURITY"
        store.upsert_sip_outcome(race_res)

        # Later evaluation after maturity transitions PENDING -> MATURE_GRADED cleanly in store!
        matured_res = evaluate_horizon_outcome(
            event=ev,
            entry_quote=quote,
            forward_bars=forward_5m,
            horizon="5m",
            now_utc=first_open + timedelta(minutes=6),
            capture_watermark_utc=first_open + timedelta(minutes=6),
        )
        assert matured_res.maturity_state == "MATURE_GRADED"
        store.upsert_sip_outcome(matured_res)

        stored = con.execute(
            "SELECT maturity_state, net_return_bps FROM alert_sip_outcomes "
            "WHERE event_id = ? AND horizon = '5m'",
            [ev.event_id],
        ).fetchone()
        assert stored is not None
        assert stored[0] == "MATURE_GRADED"
        assert stored[1] is not None
    finally:
        con.close()


def test_r4_p1_3_ssr_fails_closed_when_skipped_and_checks_alert_minute_price(
    tmp_path: Path,
) -> None:
    """R4 P1-3 + P2 #3/#7/#8: Skipped same-day SSR -> None; alert-minute <=0.90*close -> True."""
    rth_ts = datetime(2026, 12, 16, 15, 30, 40, tzinfo=UTC)  # 10:30:40 EST RTH
    daily_10 = _xnys_prior_daily_bars(
        prior_sessions=_XNYS_16_DAYS_TO_DEC15, high=10.20, low=9.80, close=10.00
    )
    bars_above_910 = [
        _StubBarObj(
            timestamp=datetime(2026, 12, 16, 15, 15, 0, tzinfo=UTC),
            open=9.40,
            high=9.50,
            low=9.15,  # All closed RTH bars >= 9.10 (> 9.00 threshold!)
            close=9.20,
            volume=100_000,
        )
    ]
    bars_below_900 = [
        _StubBarObj(
            timestamp=datetime(2026, 12, 16, 15, 15, 0, tzinfo=UTC),
            open=9.40,
            high=9.50,
            low=8.80,
            close=8.95,
            volume=100_000,
        )
    ]

    # Counterexample A: include_same_day_ssr=False during RTH MUST yield ssr_active=None
    clock = _FakeClock()
    client_a = _StubDataClient(
        quotes={
            "AG": [
                _StubQuoteObj(
                    bid_price=9.40, ask_price=9.42, timestamp=rth_ts - timedelta(seconds=2)
                )
            ]
        },
        trades={"AG": [_StubTradeObj(price=9.41, timestamp=rth_ts - timedelta(seconds=1))]},
        daily_bars={"AG": daily_10},
        bars={"AG": bars_below_900},
    )
    adapter_a = AlpacaSipCaptureAdapter(
        data_client=client_a,
        trading_client=_StubTradingClient(
            {"AG": _StubAssetObj(symbol="AG", shortable=True, easy_to_borrow=True)}
        ),
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )
    q_skipped = adapter_a.capture_entry_sip_quote(
        event_id=_make_event_id("AG|SKIPPED_SSR"),
        symbol="AG",
        alert_ts_utc=rth_ts,
        include_same_day_ssr=False,
        htb_borrow_bps=Decimal("30"),
    )
    assert q_skipped.ssr_active is None

    # Counterexample B: All closed bars >= 9.10, alert fires at 10:30:40 ET at bid 8.94 / last 8.95
    # (<= 0.90 * 10.00 = 9.00) -> MUST detect ssr_active=True on BOTH historical & live fresh paths!
    client_b = _StubDataClient(
        quotes={
            "AG": [
                _StubQuoteObj(
                    bid_price=8.94, ask_price=8.96, timestamp=rth_ts - timedelta(seconds=2)
                )
            ]
        },
        latest_quotes={
            "AG": _StubQuoteObj(
                bid_price=8.94, ask_price=8.96, timestamp=rth_ts - timedelta(seconds=1)
            )
        },
        trades={"AG": [_StubTradeObj(price=8.95, timestamp=rth_ts - timedelta(seconds=1))]},
        daily_bars={"AG": daily_10},
        bars={"AG": bars_above_910},
    )
    adapter_b = AlpacaSipCaptureAdapter(
        data_client=client_b,
        trading_client=_StubTradingClient(
            {"AG": _StubAssetObj(symbol="AG", shortable=True, easy_to_borrow=True)}
        ),
        token_bucket=AlpacaReadTokenBucket(
            max_rpm=Decimal("10"), clock_fn=clock.clock, sleep_fn=clock.sleep
        ),
    )
    q_hist = adapter_b.capture_entry_sip_quote(
        event_id=_make_event_id("AG|ALERT_MIN_HIST"),
        symbol="AG",
        alert_ts_utc=rth_ts,
        htb_borrow_bps=Decimal("30"),
    )
    assert q_hist.ssr_active is True

    q_live = adapter_b.capture_live_entry_quotes(
        symbol_events={"AG": (_make_event_id("AG|ALERT_MIN_LIVE"), rth_ts)},
        now_utc=rth_ts + timedelta(seconds=1),
        htb_borrow_bps_by_symbol={"AG": Decimal("30")},
    )["AG"]
    assert q_live.ssr_active is True

    # P2 #7: Constructor caps live_clock_skew_sec at DEFAULT_LIVE_CLOCK_SKEW_SEC (2s)
    with pytest.raises(ValueError, match="live_clock_skew_sec"):
        AlpacaSipCaptureAdapter(data_client=client_b, live_clock_skew_sec=Decimal("5"))

    # P2 #8: Recursive record-only scan catches nested {"breaker": {"mode": "record_only"}}
    nested_ro = evaluate_paper_lane_entry_gate(
        lane_account="ALPACA_PA1",
        symbol="NVDA",
        as_of_utc=rth_ts,
        quarantine_entries=(),
        raw_lane_config={"breaker": {"mode": "record_only"}},
    )
    assert nested_ro.allowed is False
    assert nested_ro.reason == "PAPER_BREAKER_RECORD_ONLY_FORBIDDEN"

    # P2 #3: Quote upsert does NOT enrich context when stored quote NBBO fields disagree!
    ev_prov = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=rth_ts
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=rth_ts,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q_missing = EntrySipQuote(event_id=ev_prov.event_id, feed="sip", quote_book_state="MISSING")
    q_diff_nbbo = validate_entry_nbbo_quote(
        event_id=ev_prov.event_id,
        feed="sip",
        bid=Decimal("140.00"),
        ask=Decimal("140.04"),
        quote_ts_utc=rth_ts - timedelta(seconds=2),
        alert_ts_utc=rth_ts,
        natr_pct=Decimal("0.02"),
    )
    con = duckdb.connect(str(tmp_path / "prov.duckdb"))
    try:
        store = SipCaptureStore(con)
        store.upsert_alert_event(ev_prov)
        store.upsert_entry_sip_quote(q_missing)
        store.upsert_entry_sip_quote(q_diff_nbbo)
        row = con.execute(
            "SELECT quote_book_state, natr_pct FROM alert_entry_sip_quotes WHERE event_id = ?",
            [ev_prov.event_id],
        ).fetchone()
        assert row is not None
        assert row[0] == "MISSING"
        assert row[1] is None
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Opus 5.5 Round 5 Regression Suite (R5 P1-1, R5 P1-2 + P2 #2/#3/#5/#6/#9)
# ---------------------------------------------------------------------------


def test_r5_p1_1_and_p1_2_canonical_decimal_label_invariance_and_intra_cohort_ban(
    tmp_path: Path,
) -> None:
    """R5 P1-1 + P1-2: DuckDB scale round-trip, label shifts & intra-cohort twins banned."""
    t1 = datetime(2026, 8, 26, 15, 0, 0, tzinfo=UTC)  # RTH
    t1_dec_rth = datetime(2026, 12, 8, 16, 0, 0, tzinfo=UTC)  # RTH
    t1_dec_pre = datetime(2026, 12, 8, 13, 10, 0, tzinfo=UTC)  # 08:10 EST PRE_MARKET!

    ev1 = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t1
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1,
        data_origin="PREWALL_SIP_PIT",
    )
    q1 = validate_entry_nbbo_quote(
        event_id=ev1.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1 - timedelta(seconds=2),
        alert_ts_utc=t1,
        natr_pct=Decimal("0.02"),
        ssr_active=False,
    )
    b1 = _make_bar(
        "NVDA",
        ceil_minute_utc(t1),
        o="120.02",
        h="120.60",
        lo="119.95",
        c="120.50",
        v=1500,
        exit_bid="120.48",
        exit_ask="120.52",
    )
    o1 = SipHorizonOutcomeRecord(
        event_id=ev1.event_id,
        horizon="1m",
        maturity_state="MATURE_GRADED",
        bars_evaluated=1,
        expected_bars=1,
        fwd_return_bps=Decimal("40.0000"),
        net_return_bps=Decimal("36.0000"),
        execution_state="HELD_TO_HORIZON",
        graded_at=ceil_minute_utc(t1) + timedelta(minutes=5),
    )

    cohort1 = assert_promotion_dataset_accepted(
        [ev1],
        quotes=[q1],
        bars=[b1],
        outcomes=[o1],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )

    # R5 P1-1(a): DuckDB DECIMAL(18,6) round-trip replay ("120.020000" vs "120.02") -> REJECTED!
    con = duckdb.connect(str(tmp_path / "roundtrip.duckdb"))
    try:
        store = SipCaptureStore(con)
        store.upsert_alert_event(ev1)
        store.upsert_entry_sip_quote(q1)
        store.upsert_forward_sip_bars([b1])
        cur = con.execute("SELECT * FROM alert_forward_sip_bars WHERE symbol = 'NVDA'")
        cols = [d[0] for d in (cur.description or ())]
        db_row = dict(zip(cols, cur.fetchone() or (), strict=True))
        # Confirm DuckDB returned 6-decimal scale while original b1 had 2-decimal scale
        assert str(b1.open) == "120.02"
        assert str(db_row["open"]) == "120.020000"

        # R5 P2 #2: compute_dataset_sha256 is also scale-invariant!
        b1_from_db_same_ts = ForwardSipBar.model_validate(db_row)
        assert compute_dataset_sha256([ev1], quotes=[q1], bars=[b1_from_db_same_ts]) == (
            compute_dataset_sha256([ev1], quotes=[q1], bars=[b1])
        )

        # R5 P2 #5: OR semantics for ssr_active upgrades False -> True on matching NBBO!
        q1_ssr_true = q1.model_copy(update={"ssr_active": True})
        store.upsert_entry_sip_quote(q1_ssr_true)
        ssr_row = con.execute(
            "SELECT ssr_active FROM alert_entry_sip_quotes WHERE event_id = ?", [ev1.event_id]
        ).fetchone()
        assert ssr_row is not None and ssr_row[0] is True
    finally:
        con.close()

    ev1_dec = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t1_dec_rth
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1_dec_rth,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    q1_dec_2dp = EntrySipQuote(
        event_id=ev1_dec.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        mid=Decimal("120.02"),
        spread_bps=Decimal("3.3328"),
        quote_age_sec=Decimal("2"),
        quote_book_state="TWO_SIDED_VALID",
        quote_ts_utc=t1_dec_rth - timedelta(seconds=2),
        natr_pct=Decimal("0.02"),
    )
    b1_db_restamped = ForwardSipBar.model_validate(
        db_row | {"bar_open_ts_utc": ceil_minute_utc(t1_dec_rth)}
    )
    o1_dec = o1.model_copy(
        update={
            "event_id": ev1_dec.event_id,
            "graded_at": ceil_minute_utc(t1_dec_rth) + timedelta(minutes=5),
        }
    )
    db_replay = evaluate_promotion_dataset_gate(
        [ev1_dec],
        quotes=[q1_dec_2dp],
        bars=[b1_db_restamped],
        outcomes=[o1_dec],
        prior_dataset_digests=frozenset({cohort1.dataset_sha256}),
        prior_event_ids=frozenset({ev1.event_id}),
        prior_content_fingerprints=cohort1.ledger_content_fingerprints,
    )
    assert db_replay.passed is False
    assert "DUPLICATE_RESTAMPED_EVENT_CONTENT" in db_replay.rejection_reasons

    # R5 P1-1(b): Track relabel replay (track=1 -> track=2) -> REJECTED!
    ev1_track2 = ev1_dec.model_copy(update={"track": 2})
    track_relabel = evaluate_promotion_dataset_gate(
        [ev1_track2],
        quotes=[q1_dec_2dp],
        bars=[b1_db_restamped],
        outcomes=[o1_dec],
        prior_dataset_digests=frozenset({cohort1.dataset_sha256}),
        prior_event_ids=frozenset({ev1.event_id}),
        prior_content_fingerprints=cohort1.ledger_content_fingerprints,
    )
    assert track_relabel.passed is False
    assert "DUPLICATE_RESTAMPED_EVENT_CONTENT" in track_relabel.rejection_reasons

    # R5 P1-1(c): Session-shift replay (RTH -> PRE_MARKET) -> REJECTED!
    ev1_pre = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="tv_cloud_alerts_live_cache", symbol="NVDA", side="LONG", fired_at_utc=t1_dec_pre
        ),
        source="tv_cloud_alerts_live_cache",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=t1_dec_pre,
        data_origin="LIVE_SIP_PROSPECTIVE",
    )
    assert ev1_pre.resolved_session == "PRE_MARKET"
    q1_pre = validate_entry_nbbo_quote(
        event_id=ev1_pre.event_id,
        feed="sip",
        bid=Decimal("120.00"),
        ask=Decimal("120.04"),
        quote_ts_utc=t1_dec_pre - timedelta(seconds=2),
        alert_ts_utc=t1_dec_pre,
        natr_pct=Decimal("0.02"),
    )
    b1_pre = ForwardSipBar.model_validate(db_row | {"bar_open_ts_utc": ceil_minute_utc(t1_dec_pre)})
    o1_pre = o1.model_copy(
        update={
            "event_id": ev1_pre.event_id,
            "graded_at": ceil_minute_utc(t1_dec_pre) + timedelta(minutes=5),
        }
    )
    sess_shift = evaluate_promotion_dataset_gate(
        [ev1_pre],
        quotes=[q1_pre],
        bars=[b1_pre],
        outcomes=[o1_pre],
        prior_dataset_digests=frozenset({cohort1.dataset_sha256}),
        prior_event_ids=frozenset({ev1.event_id}),
        prior_content_fingerprints=cohort1.ledger_content_fingerprints,
    )
    assert sess_shift.passed is False
    assert "DUPLICATE_RESTAMPED_EVENT_CONTENT" in sess_shift.rejection_reasons

    # R5 P1-2: Intra-cohort re-stamped twin inside ONE first-receipt cohort (empty genesis ledgers)!
    intra_twin = evaluate_promotion_dataset_gate(
        [ev1, ev1_dec],
        quotes=[q1, q1_dec_2dp],
        bars=[b1, b1_db_restamped],
        outcomes=[o1, o1_dec],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert intra_twin.passed is False
    assert "DUPLICATE_INTRA_COHORT_EVENT_CONTENT" in intra_twin.rejection_reasons

    # R5 P2 #3 & #6: Duplicate quote/outcome, conflicting bar, & MATURE with natr_pct=None rejected
    dup_q_res = evaluate_promotion_dataset_gate(
        [ev1],
        quotes=[q1, q1],
        bars=[b1],
        outcomes=[o1, o1],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert "DUPLICATE_QUOTE_EVENT_ID" in dup_q_res.rejection_reasons
    assert "DUPLICATE_OUTCOME_EVENT_HORIZON" in dup_q_res.rejection_reasons

    q1_no_natr = q1.model_copy(update={"natr_pct": None})
    no_natr_res = evaluate_promotion_dataset_gate(
        [ev1],
        quotes=[q1_no_natr],
        bars=[b1],
        outcomes=[o1],
        prior_dataset_digests=frozenset(),
        prior_event_ids=frozenset(),
        prior_content_fingerprints=frozenset(),
    )
    assert "UNSUPPORTED_MATURE_OUTCOME_EVIDENCE" in no_natr_res.rejection_reasons

    # R5 P2 #9: Cyclic raw_lane_config returns explicit fail-closed reason (no RecursionError!)
    cyclic_cfg: dict[str, Any] = {}
    cyclic_cfg["self_ref"] = cyclic_cfg
    cyc_dec = evaluate_paper_lane_entry_gate(
        lane_account="ALPACA_PA1",
        symbol="NVDA",
        as_of_utc=t1_dec_rth,
        quarantine_entries=(),
        raw_lane_config=cyclic_cfg,
    )
    assert cyc_dec.allowed is False
    assert cyc_dec.reason == "CYCLIC_LANE_CONFIG_FAIL_CLOSED"


# ---------------------------------------------------------------------------
# Wave 48D Hardening: Zero Legacy Grader Coupling, Narrow XNYS Telemetry,
# and >=20 NYSE Sessions + Positive Expectancy + CPCV PBO < 0.50 Readiness
# ---------------------------------------------------------------------------


def test_w48d_zero_legacy_sip_outcome_grader_coupling_and_et_rth_close_parity() -> None:
    """W48D-1: Decoupled off retiring sip_outcome_grader onto canonical #468 post_alert_grader."""
    src_path = Path(sip_cap.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    banned_modules = (
        "sip_outcome_grader",
        "durable_alert_grader",
        "after_alert_manifest",
        "alert_after_manifest",
    )
    imported_modules: set[str] = set()
    post_alert_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported_modules.add(mod)
            if mod == "tier0_sota.tv.post_alert_grader":
                post_alert_names.update(alias.name for alias in node.names)

    for banned in banned_modules:
        assert not any(banned in m for m in imported_modules), (
            f"Retiring legacy module {banned!r} still imported by sip_alert_outcome_capture.py"
        )
    assert {
        "MAX_CPCV_PBO_EXCLUSIVE",
        "MIN_COVERAGE_RATIO_PER_TRACK",
        "MIN_MATURE_ALERTS_PER_TRACK",
        "MIN_NYSE_SESSIONS_PER_TRACK",
        "compute_monotonic_optuna_objective_bps",
    }.issubset(post_alert_names)

    assert MIN_PER_TRACK_MATURE_N == 30
    assert MIN_PER_TRACK_NYSE_SESSIONS == 20
    assert Decimal("0.60") == MIN_PER_TRACK_COVERAGE
    assert MAX_CPCV_PBO_EXCLUSIVE == 0.50

    # EST (UTC-5): 16:00 ET == 21:00 UTC
    assert compute_et_rth_close_utc(datetime(2026, 12, 16, 15, 30, 0, tzinfo=UTC)) == datetime(
        2026, 12, 16, 21, 0, 0, tzinfo=UTC
    )
    # EDT (UTC-4): 16:00 ET == 20:00 UTC
    assert compute_et_rth_close_utc(datetime(2026, 9, 16, 15, 30, 0, tzinfo=UTC)) == datetime(
        2026, 9, 16, 20, 0, 0, tzinfo=UTC
    )
    # UTC-midnight boundary (2026-12-17 01:30Z == 2026-12-16 20:30 EST -> 2026-12-16 21:00Z)
    assert compute_et_rth_close_utc(datetime(2026, 12, 17, 1, 30, 0, tzinfo=UTC)) == datetime(
        2026, 12, 16, 21, 0, 0, tzinfo=UTC
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        compute_et_rth_close_utc(datetime(2026, 12, 16, 15, 30, 0))


def test_w48d_xnys_calendar_degraded_telemetry_and_no_silent_broad_swallow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W48D-2: Narrow typed XNYS exceptions + explicit degraded telemetry (0 silent swallows)."""
    src_path = Path(sip_cap.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    # Every broad `except Exception` or bare `except:` MUST re-raise unconditionally.
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
            )
            if is_broad:
                has_reraise = any(isinstance(stmt, ast.Raise) for stmt in node.body)
                assert has_reraise, (
                    f"Silent broad except at line {node.lineno} in sip_alert_outcome_capture.py"
                )

    ok_res = lookup_previous_xnys_session(date(2026, 12, 16))
    assert isinstance(ok_res, XnysCalendarLookupResult)
    assert ok_res.status == "OK"
    assert ok_res.prior_session == date(2026, 12, 15)
    assert ok_res.error_type is None

    oor_res = lookup_previous_xnys_session(date(1900, 1, 1))
    assert oor_res.status == "DEGRADED_OUT_OF_RANGE"
    assert oor_res.prior_session is None
    assert oor_res.error_type is not None
    assert oor_res.error_detail is not None

    def _raise_import() -> Any:
        raise ImportError("exchange_calendars missing")

    def _raise_os() -> Any:
        raise OSError("calendar tzdb unavailable")

    def _raise_runtime() -> Any:
        raise RuntimeError("unexpected programming bug")

    monkeypatch.setattr(sip_cap, "get_xnys_calendar", _raise_import)
    imp_res = lookup_previous_xnys_session(date(2026, 12, 16))
    assert imp_res.status == "DEGRADED_CALENDAR_UNAVAILABLE"
    assert imp_res.prior_session is None
    assert imp_res.error_type == "ImportError"

    monkeypatch.setattr(sip_cap, "get_xnys_calendar", _raise_os)
    os_res = lookup_previous_xnys_session(date(2026, 12, 16))
    assert os_res.status == "DEGRADED_CALENDAR_UNAVAILABLE"
    assert os_res.prior_session is None
    assert os_res.error_type == "OSError"

    # Unexpected bugs must NEVER be silently swallowed into None!
    monkeypatch.setattr(sip_cap, "get_xnys_calendar", _raise_runtime)
    with pytest.raises(RuntimeError, match="unexpected programming bug"):
        lookup_previous_xnys_session(date(2026, 12, 16))

    # End-to-end adapter telemetry: degraded calendar -> ssr_active=None fail-closed + telemetry
    monkeypatch.setattr(sip_cap, "get_xnys_calendar", _raise_os)
    fired_dt = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)
    ev = CanonicalAlertEvent(
        event_id=compute_canonical_event_id(
            source="TV_WEBHOOK",
            symbol="NVDA",
            side="LONG",
            fired_at_utc=fired_dt,
            parent_alert_id="W48D-CAL-1",
        ),
        source="TV_WEBHOOK",
        symbol="NVDA",
        side="LONG",
        track=1,
        fired_at_utc=fired_dt,
        data_origin="LIVE_SIP_PROSPECTIVE",
        parent_alert_id="W48D-CAL-1",
    )
    fake_quote = _StubQuoteObj(
        timestamp=fired_dt - timedelta(seconds=1),
        bid_price=140.0,
        ask_price=140.05,
        bid_size=100,
        ask_size=100,
    )
    daily_bars = [
        _StubBarObj(
            timestamp=datetime(2026, 12, 14, 21, 0, 0, tzinfo=UTC),
            open=138.0,
            high=141.0,
            low=137.0,
            close=140.0,
            volume=10_000_000,
            vwap=139.5,
            trade_count=100_000,
        ),
        _StubBarObj(
            timestamp=datetime(2026, 12, 15, 21, 0, 0, tzinfo=UTC),
            open=139.0,
            high=142.0,
            low=120.0,
            close=139.0,
            volume=12_000_000,
            vwap=138.5,
            trade_count=120_000,
        ),
    ]
    client = _StubDataClient(
        quotes={"NVDA": [fake_quote]},
        daily_bars={"NVDA": daily_bars},
    )
    clock = _FakeClock()
    adapter = AlpacaSipCaptureAdapter(
        data_client=client,
        token_bucket=AlpacaReadTokenBucket(clock_fn=clock.clock, sleep_fn=clock.sleep),
    )
    entry_q = adapter.capture_entry_sip_quote(
        event_id=ev.event_id,
        symbol=ev.symbol,
        alert_ts_utc=ev.fired_at_utc,
        include_daily_context=True,
        include_same_day_ssr=False,
        include_borrow_status=False,
    )
    assert entry_q.ssr_active is None
    assert adapter.last_xnys_calendar_lookup is not None
    assert adapter.last_xnys_calendar_lookup.status == "DEGRADED_CALENDAR_UNAVAILABLE"
    assert adapter.last_xnys_calendar_lookup.error_type == "OSError"

    # Subsequent call with include_daily_context=False clears prior telemetry (zero stale leak)
    adapter.capture_entry_sip_quote(
        event_id=ev.event_id,
        symbol=ev.symbol,
        alert_ts_utc=ev.fired_at_utc,
        include_daily_context=False,
        include_same_day_ssr=False,
        include_borrow_status=False,
    )
    assert adapter.last_xnys_calendar_lookup is None


def test_w48d_readiness_fail_closed_sessions_expectancy_chase_penalty_and_cpcv_pbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W48D-3: Enforce >=20 NYSE sessions, positive net & chase-penalized edge, and PBO < 0.50."""
    nyse_sessions = [
        ts.date() for ts in get_xnys_calendar().sessions_in_range("2026-11-02", "2026-12-16")
    ]
    assert len(nyse_sessions) >= 25

    def _build_track1_rows(
        *,
        session_days: list[date],
        n_rows: int = 30,
        net_return_bps: Any = Decimal("80"),
        chase_count: int = 0,
        omit_net_index: int | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(n_rows):
            d = session_days[i % len(session_days)]
            fired_dt = datetime(d.year, d.month, d.day, 15, i % 60, 0, tzinfo=UTC)
            row: dict[str, Any] = {
                "event_id": _make_event_id(f"W48D|{d.isoformat()}|{i}|{chase_count}"),
                "track": 1,
                "horizon": "15m",
                "fired_at_utc": fired_dt,
                "graded_at": fired_dt + timedelta(minutes=20),
                "maturity_state": "MATURE_GRADED",
                "classification": (
                    "POST_INCENTIVE_CHASE_TRAP" if i < chase_count else "TRUE_EARLY_META_TREND"
                ),
                "ffill_no_trade": False,
            }
            if omit_net_index != i:
                row["net_return_bps"] = net_return_bps
            out.append(row)
        return out

    # 1. Baseline green pass: 20 NYSE sessions, positive net + objective, CPCV PBO < 0.50
    v_ok = evaluate_per_track_readiness(
        _build_track1_rows(session_days=nyse_sessions[:20]),
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.25},
    )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_ok.optuna_ready is True
    assert v_ok.nyse_sessions_observed == 20
    assert v_ok.mean_net_return_bps == Decimal("80.0000")
    assert v_ok.optuna_objective_bps == Decimal("80.0000")
    assert v_ok.cpcv_pbo == 0.25
    assert v_ok.xnys_calendar_status == "OK"
    assert v_ok.failure_reasons == ()

    # 2. <20 NYSE sessions (19 real sessions) AND weekend-only dates fail closed
    v_19 = evaluate_per_track_readiness(
        _build_track1_rows(session_days=nyse_sessions[:19]),
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.25},
    )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_19.optuna_ready is False
    assert v_19.nyse_sessions_observed == 19
    assert "NYSE_SESSIONS_BELOW_20" in v_19.failure_reasons

    weekend_days = [
        date(2026, 7, 4) + timedelta(days=offset)
        for offset in range(180)
        if (date(2026, 7, 4) + timedelta(days=offset)).weekday() in (5, 6)
        and not (
            date(2026, 10, 2) <= (date(2026, 7, 4) + timedelta(days=offset)) <= date(2026, 10, 15)
        )
    ][:20]
    v_wknd = evaluate_per_track_readiness(
        _build_track1_rows(session_days=weekend_days),
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.25},
    )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_wknd.optuna_ready is False
    assert v_wknd.nyse_sessions_observed == 0
    assert "NYSE_SESSIONS_BELOW_20" in v_wknd.failure_reasons

    # 3. Missing / non-finite / float-overflow net_return_bps fails closed
    for bad_net, omit_idx in ((Decimal("80"), 7), (Decimal("1e400"), None), (True, None)):
        v_missing = evaluate_per_track_readiness(
            _build_track1_rows(
                session_days=nyse_sessions[:20], net_return_bps=bad_net, omit_net_index=omit_idx
            ),
            horizon="15m",
            track_baselines_sec={1: 80, 2: 75},
            cpcv_pbo_by_track={1: 0.25},
        )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
        assert v_missing.optuna_ready is False
        assert "MISSING_NET_RETURN_EXPECTANCY" in v_missing.failure_reasons

    # 4. Zero & negative expectancy + monotonic chase-trap worsening (no sign inversion!)
    v_zero = evaluate_per_track_readiness(
        _build_track1_rows(session_days=nyse_sessions[:20], net_return_bps=Decimal("0")),
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.25},
    )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_zero.optuna_ready is False
    assert "NON_POSITIVE_MEAN_NET_EXPECTANCY" in v_zero.failure_reasons
    assert "NON_POSITIVE_CHASE_PENALIZED_EXPECTANCY" in v_zero.failure_reasons

    v_neg_low_chase = evaluate_per_track_readiness(
        _build_track1_rows(
            session_days=nyse_sessions[:20], net_return_bps=Decimal("-150"), chase_count=0
        ),
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.25},
    )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    v_neg_hi_chase = evaluate_per_track_readiness(
        _build_track1_rows(
            session_days=nyse_sessions[:20], net_return_bps=Decimal("-150"), chase_count=20
        ),
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.25},
    )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_neg_low_chase.optuna_ready is False
    assert v_neg_hi_chase.optuna_ready is False
    assert v_neg_low_chase.optuna_objective_bps == Decimal("-150.0000")
    assert v_neg_hi_chase.optuna_objective_bps == Decimal(
        str(compute_monotonic_optuna_objective_bps(-150.0, float(Decimal(20) / Decimal(30))))
    ).quantize(Decimal("0.0001"))
    assert v_neg_hi_chase.optuna_objective_bps is not None
    assert v_neg_low_chase.optuna_objective_bps is not None
    assert v_neg_hi_chase.optuna_objective_bps < v_neg_low_chase.optuna_objective_bps

    # 5. Positive raw mean (+12 bps) flipped negative (-8 bps) by 80% chase-trap rate fails closed
    v_chase_killed = evaluate_per_track_readiness(
        _build_track1_rows(
            session_days=nyse_sessions[:20], net_return_bps=Decimal("12"), chase_count=24
        ),
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.25},
    )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_chase_killed.optuna_ready is False
    assert v_chase_killed.mean_net_return_bps == Decimal("12.0000")
    assert v_chase_killed.optuna_objective_bps == Decimal("-8.0000")
    assert "NON_POSITIVE_MEAN_NET_EXPECTANCY" not in v_chase_killed.failure_reasons
    assert "NON_POSITIVE_CHASE_PENALIZED_EXPECTANCY" in v_chase_killed.failure_reasons

    # 6. CPCV PBO fail-closed boundaries (missing/invalid vs >=0.50 vs valid <0.50)
    ready_rows = _build_track1_rows(session_days=nyse_sessions[:20])
    for bad_pbo in (None, True, False, float("nan"), float("inf"), -0.01, 1.01):
        v_pbo_bad = evaluate_per_track_readiness(
            ready_rows,
            horizon="15m",
            track_baselines_sec={1: 80, 2: 75},
            cpcv_pbo_by_track={1: bad_pbo},  # type: ignore[dict-item]
        )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
        assert v_pbo_bad.optuna_ready is False
        assert "CPCV_PBO_MISSING_OR_INVALID" in v_pbo_bad.failure_reasons

    for hi_pbo in (0.50, 0.75):
        v_pbo_hi = evaluate_per_track_readiness(
            ready_rows,
            horizon="15m",
            track_baselines_sec={1: 80, 2: 75},
            cpcv_pbo_by_track={TRACK_1_TECHNICAL_SECTOR_MID_LARGE: hi_pbo},
        )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
        assert v_pbo_hi.optuna_ready is False
        assert "CPCV_PBO_NOT_BELOW_THRESHOLD" in v_pbo_hi.failure_reasons

    for ok_pbo in (0.0, 0.4999):
        v_pbo_ok = evaluate_per_track_readiness(
            ready_rows,
            horizon="15m",
            track_baselines_sec={1: 80, 2: 75},
            cpcv_pbo_by_track={TRACK_1_TECHNICAL_SECTOR_MID_LARGE: ok_pbo},
        )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
        assert v_pbo_ok.optuna_ready is True
        assert math.isclose(v_pbo_ok.cpcv_pbo or 0.0, ok_pbo)

    # 7. Bool key aliasing, conflicting PBO keys, and threshold relaxations rejected loudly
    bool_pbo_map: Any = {True: 0.10}
    with pytest.raises(ValueError, match="Boolean key"):
        evaluate_per_track_readiness(
            ready_rows,
            horizon="15m",
            track_baselines_sec={1: 80, 2: 75},
            cpcv_pbo_by_track=bool_pbo_map,
        )
    bool_baselines: Any = {True: 80, 2: 75}
    with pytest.raises(ValueError, match="Boolean keys"):
        evaluate_per_track_readiness(
            ready_rows,
            horizon="15m",
            track_baselines_sec=bool_baselines,
            cpcv_pbo_by_track={1: 0.10},
        )
    with pytest.raises(ValueError, match="Conflicting cpcv_pbo_by_track"):
        evaluate_per_track_readiness(
            ready_rows,
            horizon="15m",
            track_baselines_sec={1: 80, 2: 75},
            cpcv_pbo_by_track={1: 0.15, TRACK_1_TECHNICAL_SECTOR_MID_LARGE: 0.25},
        )
    for bad_sessions in (19, True):
        with pytest.raises(ValueError, match="min_nyse_sessions"):
            evaluate_per_track_readiness(
                ready_rows,
                horizon="15m",
                track_baselines_sec={1: 80, 2: 75},
                min_nyse_sessions=bad_sessions,  # type: ignore[arg-type]
                cpcv_pbo_by_track={1: 0.15},
            )
    for bad_max_pbo in (0.55, 0.0, -0.1, float("nan"), True):
        with pytest.raises(ValueError, match="max_cpcv_pbo"):
            evaluate_per_track_readiness(
                ready_rows,
                horizon="15m",
                track_baselines_sec={1: 80, 2: 75},
                max_cpcv_pbo=bad_max_pbo,  # type: ignore[arg-type]
                cpcv_pbo_by_track={1: 0.15},
            )

    # 8. XNYS calendar degraded during readiness fails closed with explicit status
    def _raise_cal_os() -> Any:
        raise OSError("calendar offline")

    monkeypatch.setattr(sip_cap, "get_xnys_calendar", _raise_cal_os)
    v_deg = evaluate_per_track_readiness(
        ready_rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.15},
    )[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_deg.optuna_ready is False
    assert v_deg.xnys_calendar_status == "DEGRADED_CALENDAR_UNAVAILABLE"
    assert v_deg.xnys_calendar_error_detail is not None
    assert "XNYS_CALENDAR_DEGRADED" in v_deg.failure_reasons
    assert "NYSE_SESSIONS_BELOW_20" in v_deg.failure_reasons
