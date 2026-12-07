"""Tier 2 E2E Boundary, Corner-Case & Negative/Error-Handling Tests (33 tests across F1-F6)."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from datetime import UTC, date, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, StopOrderRequest
from pydantic import ValidationError
from scripts import build_persymbol_e2e_manifest as ps_manifest
from scripts import nautilus_mcp_server as mcp_srv
from scripts import sync_manifest
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.e2e_extreme_mover import _helpers

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import research as res
from tier0_sota import risk as rk
from tier0_sota import sim_modules as sm
from tier0_sota.live import execution as exe
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import scanner as scn
from tier0_sota.tv import bridge as tv_br
from tier0_sota.tv import tickets as tv_tix

_NY_TZ = ZoneInfo("America/New_York")


def _make_paper_farm(sim: FaultInjectingAlpacaSim, tmp_path: Path) -> pf.PaperFarmCoordinator:
    paper_dir = tmp_path / "paper_farm"
    paper_dir.mkdir(parents=True, exist_ok=True)
    return pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(paper=True, equity=Decimal("100000")),
            "ALPACA_PA3": FaultInjectingAlpacaSim(paper=True, equity=Decimal("100000")),
        },
    )


# ---------------------------------------------------------------------------
# Feature F1 — Boundary & Error Handling (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f1_01_429_retry_after_preserves_exit_rate_budget(
    fake_market_data_transport: Any,
) -> None:
    """429 Retry-After & X-RateLimit-Reset backoff never steals ProtectiveExitRateBudget."""
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    fetch_bars = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_stock_bars_paginated", owner="M1"
    )

    wall_now = [1_760_500_000.0]
    mono_now = [100.0]
    waits: list[float] = []

    def _wait(sec: float) -> None:
        waits.append(sec)
        wall_now[0] += sec
        mono_now[0] += sec

    budgeter = budgeter_cls(
        limit_rpm=10_000,
        mono_fn=lambda: mono_now[0],
        wall_fn=lambda: wall_now[0],
        wait_fn=_wait,
    )
    exit_budget = rk.ProtectiveExitRateBudget(max_rpm=100)
    for idx in range(90):
        assert exit_budget.try_consume(10.0 + idx * 0.001, is_exit=False) is True

    client = fake_market_data_transport.stock_client
    client.set_rate_limit_state(limit=10_000, remaining=1, reset_epoch=int(wall_now[0]) + 2)
    client.inject_429(count=1, retry_after_s=2)
    req = StockBarsRequest(
        symbol_or_symbols="MRNA",
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2026, 8, 19, 13, 30, tzinfo=UTC),
        end=datetime(2026, 8, 19, 14, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
    )

    with pytest.raises(APIError) as exc_info:
        fetch_bars(client, req, budgeter=budgeter)
    assert "too many requests" in str(exc_info.value).lower()

    resp_headers = client.last_headers
    budgeter.update_from_headers(resp_headers, status_code=429, now_wall_s=wall_now[0])
    assert budgeter.rate_limit_429_count == 1
    assert budgeter.remaining == 0

    waited = budgeter.acquire(cost=1)
    assert waited >= 2.0
    assert len(waits) == 1

    # Subsequent non-429 call succeeds and trading exit reserve remains 100% intact.
    recovered = fetch_bars(client, req, budgeter=budgeter)
    assert len(recovered["MRNA"]) > 0
    for idx in range(10):
        assert exit_budget.try_consume(15.0 + idx * 0.001, is_exit=True) is True


def test_t2_f1_02_exact_10000_point_page_boundary_and_empty_page(
    fake_market_data_transport: Any,
) -> None:
    """Exact 10,000-pt single page, 10,001-pt two-page split, and empty page behave cleanly."""
    fetch_bars = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_stock_bars_paginated", owner="M1"
    )
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    local_budgeter = budgeter_cls(limit_rpm=10_000)
    client = fake_market_data_transport.stock_client
    base_ns = _helpers.et_to_utc_ns("2026-08-19", "09:30:00")
    raw_10001 = [
        {
            "t": datetime.fromtimestamp((base_ns + i * 1_000_000_000) / 1e9, tz=UTC)
            .isoformat()
            .replace("+00:00", "Z"),
            "o": 120.0,
            "h": 120.5,
            "l": 119.5,
            "c": 120.2,
            "v": 500,
            "n": 5,
            "vw": 120.1,
        }
        for i in range(10_001)
    ]

    client.seed_bars("EXACT10K", raw_10001[:10_000])
    client.request_log.clear()
    req_exact = StockBarsRequest(
        symbol_or_symbols="EXACT10K",
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2026, 8, 19, 13, 30, tzinfo=UTC),
        end=datetime(2026, 8, 19, 18, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
    )
    res_exact = fetch_bars(client, req_exact, budgeter=local_budgeter)
    assert len(res_exact["EXACT10K"]) == 10_000
    assert len(client.request_log) == 1

    client.seed_bars("BOUNDARY10K1", raw_10001)
    client.request_log.clear()
    req_split = StockBarsRequest(
        symbol_or_symbols="BOUNDARY10K1",
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2026, 8, 19, 13, 30, tzinfo=UTC),
        end=datetime(2026, 8, 19, 18, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
    )
    res_split = fetch_bars(client, req_split, budgeter=local_budgeter)
    assert len(res_split["BOUNDARY10K1"]) == 10_001
    assert len(client.request_log) == 2

    req_empty = StockBarsRequest(
        symbol_or_symbols="NONEXISTENT_SYM",
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2026, 8, 19, 13, 30, tzinfo=UTC),
        end=datetime(2026, 8, 19, 18, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
    )
    assert fetch_bars(client, req_empty, budgeter=local_budgeter) == {}


def test_t2_f1_03_future_reverse_split_zero_leakage() -> None:
    """Future ReverseSplit (ex_date > as_of) causes zero retroactive adjustment."""
    event = sm.CorporateActionEvent(
        symbol="SLGL",
        ex_date_iso="2025-05-05",
        action_type="REVERSE_SPLIT",
        split_ratio=Decimal("0.1"),
    )
    bars = pl.DataFrame(
        {
            "symbol": ["SLGL"],
            "t_ns": [_helpers.et_to_utc_ns("2025-05-02", "15:59:00")],
            "o": [0.7748],
            "h": [0.8200],
            "l": [0.7110],
            "c": [0.7300],
            "v": [145_030.0],
        }
    )
    # Query at 2025-05-02 BEFORE ex_date=2025-05-05 -> raw values untouched!
    adj = sm.adjust_bars_df_pit(bars, [event], as_of_date_iso="2025-05-02", enforce_prewall=True)
    assert adj["c"][0] == pytest.approx(0.7300)
    assert adj["v"][0] == pytest.approx(145_030.0)


def test_t2_f1_04_postwall_contamination_raises_prewall_violation_error() -> None:
    """Post-wall > 2026-10-15 contamination raises PreWallViolationError loudly."""
    build_mtf = _helpers.require_contract(
        "tier0_sota.live.scanner", "build_mtf_sync_frame", owner="M1"
    )
    with pytest.raises(disc.PreWallViolationError):
        disc.assert_pre_wall_date("2026-10-16")

    post_ns = int(datetime(2026, 10, 16, 13, 30, tzinfo=UTC).timestamp()) * 1_000_000_000
    bad_df = pl.DataFrame(
        {
            "symbol": ["SLGL"],
            "t_ns": [post_ns],
            "o": [4.40],
            "h": [4.60],
            "l": [4.30],
            "c": [4.50],
            "v": [10_000.0],
        }
    )
    with pytest.raises(disc.PreWallViolationError):
        build_mtf(bad_df, intervals=("1m",), enforce_prewall=True)


def test_t2_f1_05_nan_inf_and_missing_column_parquet_schema_rejection() -> None:
    """Missing required columns or NaN/Inf prices are rejected fail-closed."""
    build_mtf = _helpers.require_contract(
        "tier0_sota.live.scanner", "build_mtf_sync_frame", owner="M1"
    )

    missing_ts_df = pl.DataFrame({"symbol": ["MRNA"], "o": [100.0], "c": [101.0]})
    with pytest.raises(ValueError, match="timestamp"):
        build_mtf(missing_ts_df, intervals=("1m",))

    ts0 = _helpers.et_to_utc_ns("2026-08-19", "09:30:00")
    nan_inf_df = pl.DataFrame(
        {
            "symbol": ["MRNA", "MRNA"],
            "t_ns": [ts0, ts0 + 60_000_000_000],
            "o": [116.0, float("nan")],
            "h": [117.0, float("inf")],
            "l": [115.0, 115.0],
            "c": [float("nan"), float("inf")],
            "v": [1_000.0, 1_000.0],
        }
    )
    out = build_mtf(nan_inf_df, intervals=("1m",), enforce_prewall=True)
    assert out.height == 0

    with pytest.raises(ValueError, match="missing"):
        disc.validate_causal_bars(missing_ts_df)


def test_t2_f1_06_apierror_401_403_422_5xx_fail_closed_surfacing() -> None:
    """HTTP 401/403/422/500 APIError failures propagate explicitly without silent empty returns."""
    fetch_bars = _helpers.require_contract(
        "tier0_sota.live.scanner", "fetch_stock_bars_paginated", owner="M1"
    )
    budgeter_cls = _helpers.require_contract(
        "tier0_sota.live.scanner", "AlgoTraderPlusBudgeter", owner="M1"
    )
    local_budgeter = budgeter_cls(limit_rpm=10_000)
    req = StockBarsRequest(
        symbol_or_symbols="MRNA",
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=datetime(2026, 8, 19, 13, 30, tzinfo=UTC),
        end=datetime(2026, 8, 19, 14, 0, tzinfo=UTC),
        feed=DataFeed.SIP,
    )

    for status in (401, 403, 422, 500):

        class _FailClient:
            def __init__(self, code: int) -> None:
                self._code = code

            def get(self, *_a: Any, **_kw: Any) -> Any:
                http_err = SimpleNamespace(
                    response=SimpleNamespace(status_code=self._code, text="err", headers={}),
                    request=SimpleNamespace(method="GET", url="sim://fail"),
                )
                msg = json.dumps({"code": self._code, "message": f"HTTP {self._code}"})
                raise APIError(msg, http_err)

        with pytest.raises(APIError):
            fetch_bars(_FailClient(status), req, budgeter=local_budgeter)


# ---------------------------------------------------------------------------
# Feature F2 — Boundary & Error Handling (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f2_01_omitted_feed_and_silent_iex_default_refused(
    fake_stock_data_stream_factory: Any,
) -> None:
    """Production feed resolver & StockDataStream call sites forbid omitted/IEX feeds."""
    resolve_feed = _helpers.require_contract(
        "tier0_sota.live.scanner", "resolve_session_market_feed", owner="M1"
    )
    # 1. Production resolve_session_market_feed never returns DataFeed.IEX across any US session.
    moments = (
        datetime(2026, 10, 15, 10, 0, tzinfo=_NY_TZ),  # pre-wall RTH
        datetime(2026, 12, 1, 22, 0, tzinfo=_NY_TZ),  # pre-cutover OVERNIGHT
        datetime(2026, 12, 6, 20, 30, tzinfo=_NY_TZ),  # post-cutover dark-SIP window
        datetime(2026, 12, 6, 21, 0, tzinfo=_NY_TZ),  # post-cutover SIP 23x5 OVERNIGHT
        datetime(2026, 12, 7, 10, 0, tzinfo=_NY_TZ),  # post-cutover RTH
    )
    sessions = ("PRE_MARKET", "EARLY_RTH", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED")
    for dt_ny in moments:
        ts_ns = int(dt_ny.astimezone(UTC).timestamp()) * 1_000_000_000
        for sess in sessions:
            feed = resolve_feed(sess, ts_ns)
            assert feed in (DataFeed.SIP, DataFeed.BOATS)
            assert feed != DataFeed.IEX

    # 2. AST scan across src/tier0_sota/: every StockDataStream(...) call sets feed= and != IEX.
    src_root = _helpers.REPO_ROOT / "src" / "tier0_sota"
    stream_calls: list[tuple[Path, int, ast.Call]] = []
    iex_refs: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "IEX"
                and isinstance(node.value, ast.Name)
                and node.value.id == "DataFeed"
            ):
                iex_refs.append(f"{path}:{node.lineno}")
            elif isinstance(node, ast.Call):
                fn = node.func
                is_stream_ctor = (isinstance(fn, ast.Name) and fn.id == "StockDataStream") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "StockDataStream"
                )
                if is_stream_ctor:
                    stream_calls.append((path, node.lineno, node))

    assert len(stream_calls) >= 1, "Expected >=1 StockDataStream(...) call site in src/tier0_sota"
    assert iex_refs == [], f"Forbidden DataFeed.IEX references in src/tier0_sota: {iex_refs}"
    for path, lineno, call_node in stream_calls:
        feed_kws = [kw for kw in call_node.keywords if kw.arg == "feed"]
        assert len(feed_kws) == 1, f"{path}:{lineno} StockDataStream(...) must set explicit feed="
        feed_val = feed_kws[0].value
        if isinstance(feed_val, ast.Constant) and str(feed_val.value).strip().lower() == "iex":
            raise AssertionError(f"{path}:{lineno} StockDataStream(...) passes literal 'iex'")
        if isinstance(feed_val, ast.Attribute) and feed_val.attr == "IEX":
            raise AssertionError(f"{path}:{lineno} StockDataStream(...) passes DataFeed.IEX")

    # 3. Harness guard refuses omitted feed and explicit DataFeed.IEX fail-closed.
    with pytest.raises(ValueError, match="DataFeed.IEX"):
        fake_stock_data_stream_factory()
    with pytest.raises(ValueError, match="rejected"):
        fake_stock_data_stream_factory(feed=DataFeed.IEX)


def test_t2_f2_02_crypto_pair_rejection_preserves_usd_sol_mstr() -> None:
    """Crypto pairs (BTC/USD, ETH-USD, SOLUSD) are refused while USD, SOL, MSTR pass."""
    for crypto in ("BTC/USD", "ETH-USD", "SOLUSD", "BTC-USD", "ETHUSDT"):
        assert ps_manifest.is_crypto_symbol(crypto) is True
        with pytest.raises(ValueError, match="Crypto symbol refused"):
            ps_manifest.assert_non_crypto_symbol(crypto)

    for equity in ("USD", "SOL", "MSTR", "MRNA", "SLGL", "TQQQ"):
        assert ps_manifest.is_crypto_symbol(equity) is False
        assert ps_manifest.assert_non_crypto_symbol(equity) == equity


def test_t2_f2_03_2026_12_06_dark_sip_pause_failover_and_12_24_early_close(
    fake_stock_data_stream_factory: Any,
) -> None:
    """2026-12-06 20:00..20:59 ET uses BOATS; 2026-12-24 closes early at 13:00/17:00 ET."""
    resolve_feed = _helpers.require_contract(
        "tier0_sota.live.scanner", "resolve_session_market_feed", owner="M1"
    )
    stream = fake_stock_data_stream_factory(feed=DataFeed.BOATS)

    # 20:00..20:59 ET dark-SIP pause window -> BOATS active
    t_pause = datetime(2026, 12, 6, 20, 30, tzinfo=_NY_TZ)
    ts_pause_ns = int(t_pause.astimezone(UTC).timestamp()) * 1_000_000_000
    stream.set_clock(t_pause.astimezone(UTC))
    assert eng.is_sip_dark_boats_overnight_window_et(ts_pause_ns) is True
    assert resolve_feed("OVERNIGHT", ts_pause_ns) == DataFeed.BOATS
    assert stream.active_overnight_feed() == DataFeed.BOATS

    # 2026-12-24 Christmas Eve early close: 13:00 RTH close, 17:00 AH close
    bounds = eng.us_equity_session_bounds_et(date(2026, 12, 24))
    assert bounds is not None
    assert bounds.regular_close.strftime("%H:%M") == "13:00"
    assert bounds.post_close.strftime("%H:%M") == "17:00"
    assert (
        eng.classify_us_equity_session_et(
            int(datetime(2026, 12, 24, 13, 0, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * 1e9)
        )
        == "AFTER_HOURS"
    )
    assert (
        eng.classify_us_equity_session_et(
            int(datetime(2026, 12, 24, 17, 0, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * 1e9)
        )
        == "CLOSED"
    )


def test_t2_f2_04_overnight_direct_short_refused_routes_inverse_hedge() -> None:
    """OVERNIGHT direct short is refused on Alpaca and routed to INVERSE_HEDGE_* or BLOCKED."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")
    ovn_rev = conv.evaluate_extreme_volume_reconcile_reverse(
        conv.ExtremeVolumeReconcileInput(
            symbol="NVDA",
            position_side="LONG",
            session="OVERNIGHT",
            current_price=Decimal("135.00"),
            vwap_price=Decimal("128.00"),
            reconcile_level_px=Decimal("135.50"),
            natr_pct=Decimal("0.015"),
            favorable_r_multiple=Decimal("3.0"),
            vwap_extension_natr=Decimal("3.2"),
            climax_bar_vol_ratio=Decimal("4.5"),
            tod_rvol=Decimal("3.5"),
            climax_vol_zscore=Decimal("3.5"),
            rejection_wick_ratio=Decimal("0.55"),
            failed_continuation=True,
            at_session_extreme=True,
            n_reconcile_events=25,
            reconcile_reversal_hit_rate=Decimal("0.65"),
            etb_available=True,
            as_of_ns=as_of_ns,
        )
    )
    assert ovn_rev.route_type != "DIRECT_SHORT_ETB"
    assert ovn_rev.route_type in ("INVERSE_HEDGE_ETF", "BLOCKED")
    if ovn_rev.route_type == "INVERSE_HEDGE_ETF":
        assert ovn_rev.is_inverse_hedge is True
        assert ovn_rev.execution_side == "LONG"

    inv_route = pf.select_short_or_inverse_fallback(
        "NVDA",
        market_regime=-1,
        borrow_meta={"side": "SHORT", "peak_confirmed": True, "easy_to_borrow": True},
        session="OVERNIGHT",
    )
    assert inv_route is not None
    inv_sym, inv_side, inv_tag = inv_route
    assert inv_tag.startswith("INVERSE_HEDGE_")
    assert inv_side == "LONG"
    assert inv_sym in pf.INVERSE_HEDGE_SYMBOLS


def test_t2_f2_05_lookahead_trade_bar_and_unaligned_partial_bucket_rejection() -> None:
    """Lookahead bars (t_close_ns > as_of_ns) and partial buckets emit zero closed signals."""
    detector = _helpers.require_contract(
        "tier0_sota.discovery", "detect_early_second_breaking_points", owner="M2"
    )
    ticks_df = _helpers.build_mrna_trade_ticks(
        day="2026-08-19", count=40, step_ms=500, spike_at_idx=10
    )
    mtf_df = scn.build_mtf_sync_frame(
        ticks_df, symbol="MRNA", intervals=("1s", "5s", "15s"), source_kind="trades"
    )
    as_of_ns = int(str(mtf_df["t_close_ns"].min())) + 5_000_000_000
    causal_only = mtf_df.filter(pl.col("t_close_ns") <= as_of_ns)
    assert int(str(causal_only["t_close_ns"].max())) <= as_of_ns

    signals = detector(mtf_df, symbol="MRNA", as_of_ns=as_of_ns)
    for sig in signals:
        assert sig.as_of_ns is None or sig.as_of_ns <= as_of_ns


# ---------------------------------------------------------------------------
# Feature F3 — Boundary & Error Handling (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f3_01_subdollar_rule612_inward_stop_rounding_boundary() -> None:
    """Rule-612 $0.9999 <-> $1.0000 <-> $1.0100 rounds inward (CEILING LONG, FLOOR SHORT)."""
    # Direct quantize_rule_612 inward check across $1.00 boundary.
    long_sub = rk.quantize_rule_612(Decimal("0.99991"), side="LONG", is_stop=True)
    assert long_sub == Decimal("0.99991").quantize(Decimal("0.0001"), rounding=ROUND_CEILING)
    long_pen = rk.quantize_rule_612(Decimal("1.001"), side="LONG", is_stop=True)
    assert long_pen == Decimal("1.001").quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    short_sub = rk.quantize_rule_612(Decimal("0.99999"), side="SHORT", is_stop=True)
    assert short_sub == Decimal("0.99999").quantize(Decimal("0.0001"), rounding=ROUND_FLOOR)
    short_pen = rk.quantize_rule_612(Decimal("1.009"), side="SHORT", is_stop=True)
    assert short_pen == Decimal("1.009").quantize(Decimal("0.01"), rounding=ROUND_FLOOR)

    for px_str in ("0.9999", "1.0000", "1.0100"):
        entry = Decimal(px_str)
        for side in ("LONG", "SHORT"):
            stop = rk.compute_capped_stop_price(entry, side)
            assert abs(entry - stop) / entry <= rk.MAX_STOP_LOSS_PCT


def test_t2_f3_02_bit_identical_pre_t_perturbation_invariance() -> None:
    """+50% vs -50% post-T perturbation yields bit-identical pre-T signals & playback metrics."""
    detector = _helpers.require_contract(
        "tier0_sota.discovery", "detect_early_second_breaking_points", owner="M2"
    )
    bars = _helpers.build_rule612_crossing_bars("SLGL", day="2024-12-23", count=40).select(
        ["symbol", "t_ns", "o", "h", "l", "c", "v"]
    )
    cutoff_idx = 20
    t_cut = int(bars["t_ns"][cutoff_idx - 1])

    pre = bars.head(cutoff_idx)
    post = bars.slice(cutoff_idx)
    post_up = post.with_columns(
        (pl.col("o") * 1.5), (pl.col("h") * 1.5), (pl.col("l") * 1.5), (pl.col("c") * 1.5)
    )
    post_dn = post.with_columns(
        (pl.col("o") * 0.5), (pl.col("h") * 0.5), (pl.col("l") * 0.5), (pl.col("c") * 0.5)
    )
    df_up = pl.concat([pre, post_up])
    df_dn = pl.concat([pre, post_dn])

    pb_up = disc.evaluate_symbol_mtf_volume_playback(
        df_up.filter(pl.col("t_ns") <= t_cut), symbol="SLGL"
    )
    pb_dn = disc.evaluate_symbol_mtf_volume_playback(
        df_dn.filter(pl.col("t_ns") <= t_cut), symbol="SLGL"
    )
    assert pb_up == pb_dn

    mtf_up = scn.build_mtf_sync_frame(df_up, symbol="SLGL", intervals=("1m", "5m"))
    mtf_dn = scn.build_mtf_sync_frame(df_dn, symbol="SLGL", intervals=("1m", "5m"))
    sigs_up = detector(mtf_up, symbol="SLGL", as_of_ns=t_cut)
    sigs_dn = detector(mtf_dn, symbol="SLGL", as_of_ns=t_cut)
    assert [s.model_dump() for s in sigs_up] == [s.model_dump() for s in sigs_dn]


def test_t2_f3_03_hftbacktest_partial_l1_fail_closed() -> None:
    """Gate 1 fails closed when L1 passive fills < 16 or quotes/trades are partial."""
    rets = _helpers.build_synthetic_trade_returns(n_per_leg=60, mean_bps=45.0, std_bps=35.0)
    bars = _helpers.build_rule612_crossing_bars("MRNA", day="2026-08-19", count=30).select(
        ["symbol", "t_ns", "o", "h", "l", "c", "v"]
    )
    bt_1x = SimpleNamespace(trade_returns=rets["COMBINED"], total_return_pct=10.0, trades_count=120)
    bt_2x = SimpleNamespace(
        trade_returns=rets["COMBINED"] - 0.0004, total_return_pct=7.0, trades_count=120
    )

    # Fewer than 16 L1 passive fills -> Gate 1 MUST fail
    rep_15 = res.evaluate_six_gate_falsification(
        bars_df=bars,
        signals_by_ts=None,
        n_trials_total=10,
        pbo=0.10,
        min_l1_fills=16,
        precomputed_bt_1x=bt_1x,
        precomputed_bt_2x=bt_2x,
        precomputed_l1_markout={
            "passive_order_submitted": True,
            "passive_fills": 15,
            "markout_bps": 2.0,
        },
    )
    assert rep_15["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep_15["promoted"] is False

    # Partial L1 (quotes without trades) -> Gate 1 MUST fail
    quotes_only, _ = _helpers.build_l1_queue_slice("MRNA")
    rep_partial = res.evaluate_six_gate_falsification(
        bars_df=bars,
        signals_by_ts=None,
        n_trials_total=10,
        pbo=0.10,
        l1_quotes_df=quotes_only,
        l1_trades_df=None,
        precomputed_bt_1x=bt_1x,
        precomputed_bt_2x=bt_2x,
    )
    assert rep_partial["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep_partial["promoted"] is False


def test_t2_f3_04_six_gate_47_vs_48_sample_floor_on_short_leg() -> None:
    """47-trade SHORT leg fails sample floor even when 120-trade LONG leg passes."""
    rets_long = _helpers.build_synthetic_trade_returns(n_per_leg=120, mean_bps=45.0, std_bps=35.0)[
        "LONG"
    ]
    rets_short_47 = _helpers.build_synthetic_trade_returns(
        n_per_leg=47, mean_bps=60.0, std_bps=25.0
    )["SHORT"]
    rets_short_48 = _helpers.build_synthetic_trade_returns(
        n_per_leg=48, mean_bps=60.0, std_bps=25.0
    )["SHORT"]

    rep_long = res.falsify_trade_returns(rets_long, n_trials_total=10, pbo=0.10)
    rep_47 = res.falsify_trade_returns(rets_short_47, n_trials_total=10, pbo=0.10)
    rep_48 = res.falsify_trade_returns(rets_short_48, n_trials_total=10, pbo=0.10)

    assert rep_long["promoted"] is True
    assert rep_47["promoted"] is False
    assert "DISCARD" in rep_47["verdict"]
    assert rep_47["cpcv_oos_paths"] == 0
    assert rep_48["cpcv_oos_paths"] == 21


def test_t2_f3_05_1x_positive_2x_negative_cost_rejection() -> None:
    """Strategy positive at 1x cost but negative at 2x cost fails Gate 2."""
    rets_1x = _helpers.build_synthetic_trade_returns(n_per_leg=60, mean_bps=30.0, std_bps=25.0)[
        "COMBINED"
    ]
    rets_2x_neg = rets_1x - 0.0050  # -50 bps penalty turns 2x negative
    bars = _helpers.build_rule612_crossing_bars("MRNA", day="2026-08-19", count=30).select(
        ["symbol", "t_ns", "o", "h", "l", "c", "v"]
    )
    rep = res.evaluate_six_gate_falsification(
        bars_df=bars,
        signals_by_ts=None,
        n_trials_total=10,
        pbo=0.10,
        precomputed_bt_1x=SimpleNamespace(
            trade_returns=rets_1x, total_return_pct=5.0, trades_count=120
        ),
        precomputed_bt_2x=SimpleNamespace(
            trade_returns=rets_2x_neg, total_return_pct=-2.0, trades_count=120
        ),
        precomputed_l1_markout={
            "passive_order_submitted": True,
            "passive_fills": 24,
            "markout_bps": 1.0,
        },
    )
    assert rep["gates"]["2_cost_1x_2x_survival"] is False
    assert rep["promoted"] is False
    assert rep["verdict"] == "DISCARD"


def test_t2_f3_06_luld_halt_and_regsho_rule201_ssr_uptick() -> None:
    """LULD halt freezes bars and RegSHO Rule 201 SSR rejects aggressive shorts at/below NBB."""
    t0 = _helpers.et_to_utc_ns("2026-08-19", "09:35:00")
    ssr = sm.RegShoRule201SsrModule(
        sm.RegShoRule201SsrConfig(
            prior_close_by_symbol={"MRNA": Decimal("100.00")},
            enforce_mode="REJECT_AT_OR_BELOW_NBB",
        )
    )
    drop_df = pl.DataFrame(
        {
            "symbol": ["MRNA"],
            "t_ns": [t0],
            "o": [92.0],
            "h": [92.5],
            "l": [89.0],  # -11% drop triggers Rule 201 SSR
            "c": [90.0],
            "v": [500_000.0],
        }
    )
    usd = sm.nm.Currency.from_str("USD")
    _, _, bars, _ = disc.df_to_equity_and_bars(drop_df, "MRNA", usd)
    ssr.pre_process(bars[0])
    assert ssr.is_ssr_active("MRNA", bars[0].ts_event) is True

    agg = ssr.evaluate_short_order(
        symbol="MRNA",
        ts_ns=bars[0].ts_event,
        best_bid=Decimal("90.00"),
        order_price=Decimal("90.00"),
        tick_size=Decimal("0.01"),
        is_market=False,
    )
    uptick = ssr.evaluate_short_order(
        symbol="MRNA",
        ts_ns=bars[0].ts_event,
        best_bid=Decimal("90.00"),
        order_price=Decimal("90.01"),
        tick_size=Decimal("0.01"),
        is_market=False,
    )
    assert agg.allowed is False
    assert uptick.allowed is True

    luld = sm.LuldHaltReopenModule(
        sm.LuldHaltReopenConfig(
            explicit_halt_windows={"SLGL": ((t0, t0 + 300_000_000_000),)},
            auto_detect_band_breach=False,
        )
    )
    assert luld.is_halted("SLGL", t0 + 60_000_000_000) is True
    assert luld.is_halted("SLGL", t0 + 360_000_000_000) is False


# ---------------------------------------------------------------------------
# Feature F4 — Boundary & Error Handling (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f4_01_postwall_short_interest_leakage_refusal(
    prewall_extreme_mover_lake: Path,
) -> None:
    """Post-wall short_interest (known_from=2026-10-27) is refused by validator & filtered out."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "15:00:00")
    with pytest.raises(ValueError, match="Post-wall"):
        conv.validate_pit_timestamps(
            as_of_ns=as_of_ns,
            as_of_date="2026-10-15",
            known_from_date="2026-10-27",
            enforce_prewall=True,
        )

    pub = prewall_extreme_mover_lake / "public-tables"
    si_df = pl.read_parquet(pub / "short_interest.parquet")
    assert "2026-10-27" in si_df["known_from"].to_list()
    fund, _ = conv.build_pit_fundamental_and_liquidity_profiles_from_frames(
        symbol="MRNA",
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
        sec_symbols_df=pl.read_parquet(pub / "sec_symbols.parquet"),
        sec_shares_df=pl.read_parquet(pub / "sec_shares.parquet"),
        short_interest_df=si_df,
    )
    assert fund.known_from_date == "2026-10-12"


def test_t2_f4_02_s3_424b5_dilution_risk_downgrade_vs_mrna() -> None:
    """S-3/424B5 dilution filing flags dilution_risk_flag and downgrades quality vs clean MRNA."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")
    clean_fund = conv.compute_fundamental_quality_profile(
        filer_category="Large accelerated filer",
        entity_type="operating",
        public_float_usd=Decimal("9900000000"),
        shares_outstanding=Decimal("399235889"),
        sec_pit_filings_count=20,
        recent_filing_forms=["10-K", "10-Q", "8-K"],
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    dilutive_fund = conv.compute_fundamental_quality_profile(
        filer_category="Large accelerated filer",
        entity_type="operating",
        public_float_usd=Decimal("9900000000"),
        shares_outstanding=Decimal("399235889"),
        sec_pit_filings_count=20,
        recent_filing_forms=["10-K", "S-3", "424B5"],
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    assert clean_fund.dilution_risk_flag is False
    assert dilutive_fund.dilution_risk_flag is True
    assert clean_fund.fundamental_quality_score > dilutive_fund.fundamental_quality_score

    liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("3500000000"),
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("250000"),
    )
    dilutive_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="DILU",
            session="RTH",
            trigger_interval="1s",
            breaking_point_stage="EARLY_IGNITION",
            volume_impulse_ratio=Decimal("6.5"),
            mtf_alignment_score=Decimal("100"),
            n_ignition_events=500,
            ignition_1r_hit_rate=Decimal("0.45"),
            hit_2r_rate=Decimal("0.25"),
            ignition_stop_survival_rate=Decimal("0.30"),
            session_count=500,
            fundamental_quality=dilutive_fund,
            liquidity_quality=liq,
            as_of_ns=as_of_ns,
            as_of_date="2026-10-15",
        )
    )
    assert dilutive_conf.dilution_risk_flag is True
    assert dilutive_conf.leverage_tier != "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"


def test_t2_f4_03_ultra_scarce_session_count_3_derated_below_half_x() -> None:
    """Ultra-scarce (session_count=3) is penalized to SCARCE_OR_LOW_CONFIDENCE <= 0.50x."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")
    fund = conv.compute_fundamental_quality_profile(
        filer_category="Accelerated filer",
        entity_type="operating",
        public_float_usd=Decimal("500000000"),
        shares_outstanding=Decimal("40000000"),
        sec_pit_filings_count=10,
        recent_filing_forms=["10-K", "10-Q"],
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("500000000"),
        spread_bps=Decimal("4.0"),
        l1_depth_usd=Decimal("150000"),
    )
    conf = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="SCAR",
            session="RTH",
            trigger_interval="1s",
            breaking_point_stage="EARLY_IGNITION",
            volume_impulse_ratio=Decimal("7.0"),
            mtf_alignment_score=Decimal("100"),
            n_ignition_events=20,
            ignition_1r_hit_rate=Decimal("0.85"),
            hit_2r_rate=Decimal("0.70"),
            ignition_stop_survival_rate=Decimal("0.80"),
            session_count=3,
            fundamental_quality=fund,
            liquidity_quality=liq,
            as_of_ns=as_of_ns,
            as_of_date="2026-10-15",
        )
    )
    assert conf.scarcity_penalized is True
    assert conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"

    dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="SCAR",
            as_of_ns=as_of_ns,
            entry_price=Decimal("45.00"),
            research_conviction_score=Decimal("85.0"),
            session="RTH",
        ),
        conf,
        prefer_etf_proxy=False,
    )
    assert dec.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert dec.max_permitted_leverage <= Decimal("0.50")


def test_t2_f4_04_daily_drawdown_breaker_latched_at_minus_150bps() -> None:
    """DailyDrawdownBreaker stays latched after -1.50% drawdown even if PnL rebounds."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")
    breaker = rk.DailyDrawdownBreaker(Decimal("100000"))
    assert breaker.update(realized_pnl=Decimal("-1500")) is False
    assert breaker.tripped is True

    # Rebound to -0.40% must NOT clear the latched fuse.
    assert breaker.update(realized_pnl=Decimal("-400"), unrealized_pnl=Decimal("0")) is False
    assert breaker.tripped is True
    assert breaker.allow_entry() is False

    conf = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="MRNA",
            session="RTH",
            mtf_alignment_score=Decimal("95"),
            n_ignition_events=200,
            as_of_ns=as_of_ns,
        )
    )
    dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=as_of_ns,
            entry_price=Decimal("174.38"),
            research_conviction_score=Decimal("85.0"),
            session="RTH",
        ),
        conf,
        drawdown_breaker=breaker,
        prefer_etf_proxy=False,
    )
    assert dec.tier == "DISARMED"
    assert dec.entry_allowed is False
    assert dec.sized_shares == 0


def test_t2_f4_05_pydantic_extra_forbid_malformed_input_validation_error() -> None:
    """All M3 Pydantic contracts reject extra fields and non-finite inputs with ValidationError."""
    with pytest.raises(ValidationError):
        conv.FundamentalQualityProfile.model_validate(
            {"fundamental_quality_score": Decimal("75"), "bogus_field": 123}
        )
    with pytest.raises(ValidationError):
        conv.LiquidityQualityProfile.model_validate(
            {
                "dollar_vol_20d_usd": Decimal("1000000"),
                "spread_bps": Decimal("5.0"),
                "liquidity_quality_score": Decimal("50"),
                "bogus_field": "x",
            }
        )
    with pytest.raises(ValidationError):
        conv.EarlySecondBreakingPointSignal.model_validate(
            {
                "symbol": "MRNA",
                "volume_impulse_ratio": Decimal("5.0"),
                "mtf_alignment_count": 5,
                "hit_1r_rate": Decimal("0.4"),
                "stop_survival_rate": Decimal("0.2"),
                "bogus_field": True,
            }
        )
    with pytest.raises(ValidationError):
        conv.SymbolPlaybackQualityInput.model_validate({"symbol": "MRNA", "bogus_field": True})


def test_t2_f4_06_insufficient_buying_power_and_zero_margin_stacking_3x_etf(
    fault_injecting_paper_sim: FaultInjectingAlpacaSim,
) -> None:
    """Insufficient buying power blocks excess and 3x ETF bans margin stacking."""
    low_bp_snap = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("10000"),
        buying_power_usd=Decimal("500"),
        effective_buying_power_usd=Decimal("500"),
        regt_buying_power_usd=Decimal("500"),
        non_marginable_buying_power_usd=Decimal("500"),
        multiplier=Decimal("1"),
    )
    tqqq_pol = conv.extract_asset_margin_policy(
        fault_injecting_paper_sim.get_asset("TQQQ"), side="LONG"
    )
    assert tqqq_pol.is_leveraged_or_inverse is True
    assert tqqq_pol.finra_floor_mmr >= Decimal("0.75")

    afford = conv.evaluate_broker_margin_affordability(
        snapshot=low_bp_snap,
        asset_policy=tqqq_pol,
        session="RTH",
        entry_price=Decimal("76.80"),
        requested_qty=100,
    )
    assert afford.allowed is False or afford.max_affordable_qty < 100

    # Even with full 4x account, leveraged 3x ETF bans > 1.00x margin stacking.
    full_snap = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("400000"),
        effective_buying_power_usd=Decimal("400000"),
        regt_buying_power_usd=Decimal("200000"),
        non_marginable_buying_power_usd=Decimal("100000"),
        multiplier=Decimal("4"),
    )
    etf_stack = conv.evaluate_broker_margin_affordability(
        snapshot=full_snap,
        asset_policy=tqqq_pol,
        session="RTH",
        entry_price=Decimal("76.80"),
        requested_qty=1_500,  # > $100k equity
        disallow_leveraged_etf_margin=True,
    )
    assert etf_stack.allowed is False


# ---------------------------------------------------------------------------
# Feature F5 — Boundary & Error Handling (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f5_01_fractional_remainder_rth_protection_refuses_ext_and_slgl(
    fault_injecting_paper_sim: FaultInjectingAlpacaSim,
    tmp_path: Path,
) -> None:
    """Fractional remainder <1 share exits via DAY in RTH only; refuses ext & non-fractionable."""
    fault_injecting_paper_sim.set_asset("MRNA", fractionable=True)
    fault_injecting_paper_sim.open_position("MRNA", "10.5", "116.02")
    lane = _make_paper_farm(fault_injecting_paper_sim, tmp_path).lanes["ALPACA_PA1"]

    ext_res = exe.close_fractional_remainder_rth(
        lane, "MRNA", side="LONG", qty=Decimal("0.5"), session="PRE_MARKET"
    )
    assert ext_res["ok"] is False
    assert ext_res["reason"] == "FRACTIONAL_REQUIRES_RTH_DAY"

    fault_injecting_paper_sim.open_position("SLGL", "10", "0.45")
    slgl_res = exe.close_fractional_remainder_rth(
        lane, "SLGL", side="LONG", qty=Decimal("0.5"), session="RTH"
    )
    assert slgl_res["ok"] is False
    assert slgl_res["reason"] == "ASSET_NOT_FRACTIONABLE"

    rth_res = exe.close_fractional_remainder_rth(
        lane, "MRNA", side="LONG", qty=Decimal("0.5"), session="RTH"
    )
    assert rth_res["ok"] is True
    assert rth_res["submitted"] is True


def test_t2_f5_02_partial_fill_cancelled_oto_leg_attaches_guard_stop(
    fault_injecting_paper_sim: FaultInjectingAlpacaSim,
    tmp_path: Path,
) -> None:
    """Partial fill or cancelled OTO child leg immediately gets native Guard protective stop."""
    fault_injecting_paper_sim.set_session("RTH")
    farm = _make_paper_farm(fault_injecting_paper_sim, tmp_path)
    lane = farm.lanes["ALPACA_PA1"]

    parent = fault_injecting_paper_sim.submit_order(
        LimitOrderRequest(
            symbol="MRNA",
            qty=10,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            limit_price=115.00,
            client_order_id="partial-mrna-1",
        )
    )
    fault_injecting_paper_sim.fill_partial(parent.id, 4, "115.00")
    fault_injecting_paper_sim.external_cancel(parent.id)
    assert int(Decimal(str(fault_injecting_paper_sim.get_open_position("MRNA").qty))) == 4

    init_stop = rk.compute_capped_stop_price(Decimal("115.00"), "LONG")
    guard = exe.Guard(
        lane=lane,
        client_id="partial-mrna-1",
        symbol="MRNA",
        side="LONG",
        initial=Decimal("115.00"),
        stop=init_stop,
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=fault_injecting_paper_sim.get_order_by_id(parent.id),
    )
    guards = {"MRNA": guard}
    actions = exe.ensure_native_protective_stops(
        farm, guards, session="RTH", now_utc=fault_injecting_paper_sim.now
    )
    assert any("MRNA" in act for act in actions)
    open_stops = [
        o
        for o in fault_injecting_paper_sim.get_orders()
        if str(o.symbol) == "MRNA" and str(getattr(o.side, "value", o.side)).lower() == "sell"
    ]
    assert sum(int(Decimal(str(o.qty))) for o in open_stops) == 4


def test_t2_f5_03_extended_hours_stop_market_rejected() -> None:
    """Extended/overnight sessions reject naked STOP_MARKET and mandate collared STOP_LIMIT."""
    base_payload = {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": "MRNA",
        "ts_utc_ms": 1_760_535_000_000,
        "bar_confirmed": True,
        "side": "BUY",
        "qty": 1,
        "session": "PRE_MARKET",
        "order_type": "STOP_MARKET",
        "trigger_price": 116.50,
        "stop_price": 114.20,
        "limit_collar_bps": 25,
        "trailing_schedule": "tight_near_lossless",
        "natr_pct": 0.015,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "tier0-test",
    }
    for ext_sess in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        with pytest.raises(ValueError, match="STOP_LIMIT"):
            tv_br.validate_tv_alert_payload({**base_payload, "session": ext_sess}, venue="ALPACA")
        spec = eng.build_venue_order_handle_spec("ALPACA_PAPER_1000", session=ext_sess)
        assert spec["session_order_mode"] == "STOP_LIMIT"
        assert spec["outside_rth"] is True


def test_t2_f5_04_tv_payload_rejects_qty_ne_1_semi_auto_true_zero_cdp_false_non_us(
    tmp_path: Path,
) -> None:
    """TV payload rejects qty!=1, semi_auto_confirmed=True, zero_cdp=False/CDP, and crypto."""
    valid_payload = {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": "MRNA",
        "ts_utc_ms": 1_760_535_000_000,
        "bar_confirmed": True,
        "side": "BUY",
        "qty": 1,
        "session": "RTH",
        "order_type": "STOP_LIMIT",
        "trigger_price": 116.50,
        "stop_price": 114.20,
        "limit_collar_bps": 25,
        "trailing_schedule": "tight_near_lossless",
        "natr_pct": 0.015,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "tier0-test",
        "semi_auto_confirmed": False,
    }
    with pytest.raises(ValueError):
        tv_br.validate_tv_alert_payload({**valid_payload, "qty": 5})
    with pytest.raises(ValueError):
        tv_br.validate_tv_alert_payload({**valid_payload, "semi_auto_confirmed": True})
    # TvAlertV1 / schema_v1.json (additionalProperties=false) reject unpinned zero_cdp=False
    # and refuse_live_endpoints blocks explicit CDP port markers (9223).
    with pytest.raises(ValidationError):
        tv_br.TvAlertV1.model_validate({**valid_payload, "zero_cdp": False})
    with pytest.raises(ValueError):
        tv_br.validate_tv_alert_payload({**valid_payload, "zero_cdp": False})
    with pytest.raises(ValueError, match="Refused live broker endpoint or port marker"):
        tv_br.validate_tv_alert_payload({**valid_payload, "cdp_port": 9223})

    schema_v1 = json.loads(
        (_helpers.REPO_ROOT / "src" / "tier0_sota" / "tv" / "schema_v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema_v1["additionalProperties"] is False
    assert schema_v1["properties"]["qty"]["const"] == 1
    assert schema_v1["properties"]["semi_auto_confirmed"]["const"] is False

    # Watchlist sync payload pins zero_cdp=True, qty=1, semi_auto_confirmed=False, live=False
    # even when hostile overrides (zero_cdp=False, qty=5, semi_auto_confirmed=True) are supplied.
    wl_payload = tv_tix.build_tv_watchlist_sync_payload(
        {
            "active_session": "RTH",
            "venue": "ALPACA",
            "zero_cdp": False,
            "qty": 5,
            "semi_auto_confirmed": True,
            "live_execution_enabled": True,
            "tickets": [],
            "standby_presets": [],
        }
    )
    assert wl_payload["zero_cdp"] is True
    assert wl_payload["qty"] == 1
    assert wl_payload["semi_auto_confirmed"] is False
    assert wl_payload["live_execution_enabled"] is False

    bad_stage = mcp_srv.stage_semi_auto_order_preset(
        payload={**valid_payload, "qty": 2},
        staged_path=str(tmp_path / "staged.json"),
        watchlist_path=str(tmp_path / "wl.json"),
    )
    assert bad_stage["ok"] is False

    # Non-US / crypto symbol must be rejected in staged TV preset & watchlist sync.
    bad_crypto = mcp_srv.stage_semi_auto_order_preset(
        payload={**valid_payload, "symbol": "BTC/USD"},
        staged_path=str(tmp_path / "staged2.json"),
        watchlist_path=str(tmp_path / "wl2.json"),
    )
    assert bad_crypto["ok"] is False


def test_t2_f5_05_guard_preserves_working_stop_on_broker_422_reject(
    fault_injecting_paper_sim: FaultInjectingAlpacaSim,
    tmp_path: Path,
) -> None:
    """Guard keeps its existing working protective stop intact when replace returns HTTP 422."""
    fault_injecting_paper_sim.set_session("RTH")
    parent = fault_injecting_paper_sim.open_position("MRNA", 10, "116.02")
    lane = _make_paper_farm(fault_injecting_paper_sim, tmp_path).lanes["ALPACA_PA1"]

    init_stop = rk.compute_capped_stop_price(Decimal("116.02"), "LONG")
    stop_order = fault_injecting_paper_sim.submit_order(
        StopOrderRequest(
            symbol="MRNA",
            qty=10,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=float(init_stop),
            client_order_id="stop-mrna-keep",
        )
    )
    guard = exe.Guard(
        lane=lane,
        client_id="cid-mrna-422",
        symbol="MRNA",
        side="LONG",
        initial=Decimal("116.02"),
        stop=init_stop,
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=parent,
        child=stop_order,
    )

    fault_injecting_paper_sim.fail_next("replace_order_by_id", 422, times=1)
    guard.on_price(Decimal("130.00"), "RTH")

    open_stops = [o for o in fault_injecting_paper_sim.get_orders() if str(o.symbol) == "MRNA"]
    assert len(open_stops) == 1
    assert str(open_stops[0].id) == str(stop_order.id)
    assert int(Decimal(str(open_stops[0].qty))) == 10


# ---------------------------------------------------------------------------
# Feature F6 — Boundary & Error Handling (5 tests)
# ---------------------------------------------------------------------------


def _banned_ast_imports(path: Path, source: str) -> list[str]:
    allowed = (
        "from requests import Response",
        "from requests.adapters import HTTPAdapter",
        "from requests.exceptions import RequestException, Timeout",
    )
    banned = {
        "yfinance",
        "backtrader",
        "backtesting",
        "mlfinlab",
        "tcapy",
        "vollib",
        "py_vollib",
        "abides",
        "tradingview_ta",
        "pandas_datareader",
        "talib",
        "vectorbt",
        "zipline",
        "requests",
        "httpx",
        "aiohttp",
        "ib_async",
    }
    violations: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in banned:
                    violations.append(f"{path}:{node.lineno}:{top}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if (
                path == _helpers.REPO_ROOT / "src/tier0_sota/live/scanner.py"
                and node.level == 0
                and top == "requests"
                and ast.get_source_segment(source, node) in allowed
            ):
                continue
            if top in banned:
                violations.append(f"{path}:{node.lineno}:{top}")
    return violations


def test_t2_f6_01_banned_library_and_self_invention_ast_check() -> None:
    """AST scan across src/tier0_sota and tests/e2e_extreme_mover finds zero banned imports."""
    roots = [
        *(_helpers.REPO_ROOT / "src" / "tier0_sota").rglob("*.py"),
        *(_helpers.REPO_ROOT / "tests" / "e2e_extreme_mover").rglob("*.py"),
    ]
    violations = [
        hit for path in roots for hit in _banned_ast_imports(path, path.read_text(encoding="utf-8"))
    ]
    assert violations == []


def test_t2_f6_02_gitleaks_zero_secret_home_path_broker_id_leaks() -> None:
    """Repository E2E suite & src/tier0_sota have zero matches for .gitleaks.toml custom rules."""
    cfg = tomllib.loads((_helpers.REPO_ROOT / ".gitleaks.toml").read_text(encoding="utf-8"))
    patterns = [
        (rule["id"], re.compile(rule["regex"])) for rule in cfg.get("rules", []) if "regex" in rule
    ]
    assert len(patterns) >= 2

    targets = [
        *(_helpers.REPO_ROOT / "src" / "tier0_sota").rglob("*.py"),
        *(_helpers.REPO_ROOT / "tests" / "e2e_extreme_mover").rglob("*.py"),
    ]
    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for rule_id, pat in patterns:
            if pat.search(text):
                hits.append(f"{path.name}:{rule_id}")
    assert hits == []


def test_t2_f6_03_missing_fitness_check_or_broken_anchor_madr_validation_fails(
    tmp_path: Path,
) -> None:
    """MADR validator fails loudly on broken anchor or missing fitness check."""
    broken_adr = tmp_path / "ADR-9999.md"
    broken_adr.write_text(
        "# ADR-9999: Broken\n\n"
        "| Upstream | Pinned version | Pinned where | Native entry point "
        "| Code anchor | Fitness check | Verified |\n"
        "|---|---|---|---|---|---|---|\n"
        "| polars | 2.2.0 | pyproject.toml | polars.DataFrame "
        "| `src/tier0_sota/does_not_exist.py` | `tests/test_missing.py::test_none` "
        "| 2026-11-30 |\n",
        encoding="utf-8",
    )
    fm = sync_manifest.AdrFrontmatter(
        schema_version="tier0.adr.v1",
        id="ADR-9999",
        title="Broken ADR Anchor Test",
        status="accepted",
        date=date(2026, 11, 30),
        last_verified=date(2026, 11, 30),
        evidence_grade="E2",
        decision_makers=["noesis"],
        sole_source_of_truth="sota-upstream-convergence-per-core-trading-philosophy",
        layers=["L6"],
        lanes=["sim-backtest"],
        tags=["adr"],
        code_anchors=["src/tier0_sota/does_not_exist.py"],
        fitness_checks=sync_manifest.AdrFitnessChecks(pytest=["tests/test_missing.py::test_none"]),
        review_triggers=["on-drift"],
    )
    with pytest.raises((AssertionError, ValueError, FileNotFoundError)):
        sync_manifest.validate_adr_anchors_and_fitness_bindings(
            _helpers.REPO_ROOT, {"ADR-9999": (fm, broken_adr.read_text(encoding="utf-8"))}
        )


def test_t2_f6_04_zero_live_execution_true_or_live_endpoint_outside_allowed_site() -> None:
    """Zero hardcoded live_execution_enabled=True or live broker URLs in src & E2E tests."""
    live_host = "api." + "alpaca.markets"
    live_builder = "build_alpaca_" + "live_clients"
    roots = [
        *(_helpers.REPO_ROOT / "src" / "tier0_sota").rglob("*.py"),
        *(_helpers.REPO_ROOT / "tests" / "e2e_extreme_mover").rglob("*.py"),
    ]
    for path in roots:
        text = path.read_text(encoding="utf-8")
        if path.name != "paper_farm.py":
            assert live_host not in text, path
            assert live_builder not in text, path
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "live_execution_enabled"
                        and isinstance(node.value, ast.Constant)
                        and node.value.value is True
                    ):
                        raise AssertionError(f"Forbidden live_execution_enabled=True in {path}")


def test_t2_f6_05_anti_stub_zero_fake_passing_across_f1_to_f5() -> None:
    """Distinct F1-F5 inputs (MRNA vs SLGL vs postwall vs tripped_breaker) diverge cleanly."""
    as_of_ns = _helpers.et_to_utc_ns("2026-10-15", "10:00:00")

    # MRNA vs SLGL must diverge strictly across fundamental/liquidity/confidence/leverage.
    mrna_fund = conv.compute_fundamental_quality_profile(
        filer_category="Large accelerated filer",
        entity_type="operating",
        public_float_usd=Decimal("9900000000"),
        shares_outstanding=Decimal("399235889"),
        sec_pit_filings_count=50,
        recent_filing_forms=["10-K", "10-Q", "8-K"],
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    slgl_fund = conv.compute_fundamental_quality_profile(
        filer_category="Non-accelerated filer",
        entity_type="other",
        public_float_usd=None,
        shares_outstanding=Decimal("2786158"),
        sec_pit_filings_count=20,
        recent_filing_forms=["20-F", "424B5"],
        as_of_ns=as_of_ns,
        as_of_date="2026-10-15",
    )
    assert mrna_fund.fundamental_quality_score != slgl_fund.fundamental_quality_score

    mrna_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="MRNA",
            session="RTH",
            trigger_interval="1s",
            breaking_point_stage="EARLY_IGNITION",
            volume_impulse_ratio=Decimal("6.5"),
            mtf_alignment_score=Decimal("100"),
            n_ignition_events=1350,
            ignition_1r_hit_rate=Decimal("0.3874"),
            hit_2r_rate=Decimal("0.2452"),
            ignition_stop_survival_rate=Decimal("0.1948"),
            session_count=700,
            fundamental_quality=mrna_fund,
            liquidity_quality=conv.compute_liquidity_quality_profile(
                dollar_vol_20d_usd=Decimal("3562973525.82"),
                spread_bps=Decimal("5.0"),
                l1_depth_usd=Decimal("250000"),
            ),
            as_of_ns=as_of_ns,
            as_of_date="2026-10-15",
        )
    )
    slgl_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="SLGL",
            session="RTH",
            trigger_interval="1m",
            breaking_point_stage="POST_CRITICAL_CONTINUATION",
            volume_impulse_ratio=Decimal("4.0"),
            mtf_alignment_score=Decimal("60"),
            n_ignition_events=216,
            ignition_1r_hit_rate=Decimal("0.3981"),
            hit_2r_rate=Decimal("0.2315"),
            ignition_stop_survival_rate=Decimal("0.0741"),
            rule612_boundary_crossed=True,
            session_count=699,
            fundamental_quality=slgl_fund,
            liquidity_quality=conv.compute_liquidity_quality_profile(
                dollar_vol_20d_usd=Decimal("2284412.42"),
                spread_bps=Decimal("25.0"),
                l1_depth_usd=Decimal("8000"),
            ),
            as_of_ns=as_of_ns,
            as_of_date="2026-10-15",
        )
    )
    assert mrna_conf.leverage_tier != slgl_conf.leverage_tier
    assert mrna_conf.confidence_score > slgl_conf.confidence_score

    # Tripped breaker vs healthy breaker diverge strictly.
    healthy_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=as_of_ns,
            entry_price=Decimal("174.38"),
            research_conviction_score=Decimal("85.0"),
            session="RTH",
        ),
        mrna_conf,
        prefer_etf_proxy=False,
    )
    tripped = rk.DailyDrawdownBreaker(Decimal("100000"))
    tripped.update(realized_pnl=Decimal("-1600"))
    tripped_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=as_of_ns,
            entry_price=Decimal("174.38"),
            research_conviction_score=Decimal("85.0"),
            session="RTH",
        ),
        mrna_conf,
        drawdown_breaker=tripped,
        prefer_etf_proxy=False,
    )
    assert healthy_dec.entry_allowed is True and healthy_dec.sized_shares > 0
    assert tripped_dec.entry_allowed is False and tripped_dec.sized_shares == 0


def test_observer_ast_import_controls() -> None:
    scanner = _helpers.REPO_ROOT / "src/tier0_sota/live/scanner.py"
    forms = (
        "from requests import Response",
        "from requests.adapters import HTTPAdapter",
        "from requests.exceptions import RequestException, Timeout",
    )
    for line in forms:
        assert not _banned_ast_imports(scanner, line)
        for other in ("src/tier0_sota/live/other.py", "tests/e2e_extreme_mover/scanner.py"):
            assert _banned_ast_imports(_helpers.REPO_ROOT / other, line)
    for line in (
        "import requests",
        "from requests import Response, Session",
        "from requests.adapters import HTTPAdapter as Adapter",
        "import httpx",
    ):
        assert _banned_ast_imports(scanner, line)
