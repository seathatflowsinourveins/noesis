"""Milestone M2 tests: early-second MTF detection, Rule-612, Nautilus v2 & 6-gate."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest
from nautilus_trader import model as nm
from nautilus_trader.persistence import ParquetDataCatalog

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import research as res
from tier0_sota import sim_modules as sm
from tier0_sota.live import scanner as scn

_NY = ZoneInfo("America/New_York")


def _et_ns(day_iso: str, time_hms: str) -> int:
    dt = datetime.fromisoformat(f"{day_iso}T{time_hms}").replace(tzinfo=_NY)
    return int(dt.astimezone(UTC).timestamp()) * 1_000_000_000


def _make_surge_trades(
    symbol: str,
    *,
    day: str = "2026-08-19",
    start_px: float = 116.02,
    end_px: float = 174.38,
    count: int = 180,
    step_ms: int = 500,
    spike_at_idx: int = 30,
    seed: int = 7,
) -> pl.DataFrame:
    base_ns = _et_ns(day, "09:30:00")
    step_ns = step_ms * 1_000_000
    rng = np.random.default_rng(seed)
    anchors = np.linspace(start_px, end_px, count)
    rows: list[dict[str, object]] = []
    for i in range(count):
        px = float(anchors[i]) * (1.0 + float(rng.normal(0.0, 0.0005)))
        px = round(max(0.05, px), 4 if px < 1.0 else 2)
        sz = float(rng.integers(150, 450))
        if i >= spike_at_idx:
            sz *= 60.0 if i < spike_at_idx + 12 else 20.0
        rows.append(
            {
                "symbol": symbol,
                "t_ns": base_ns + i * step_ns,
                "p": px,
                "s": sz,
            }
        )
    return pl.DataFrame(rows)


def _make_flat_noise_trades(
    symbol: str = "NOISE", *, day: str = "2026-08-19", count: int = 120
) -> pl.DataFrame:
    base_ns = _et_ns(day, "09:30:00")
    rng = np.random.default_rng(99)
    rows = []
    for i in range(count):
        px = round(50.0 + float(rng.normal(0.0, 0.02)), 2)
        sz = float(rng.integers(200, 350))
        rows.append({"symbol": symbol, "t_ns": base_ns + i * 500_000_000, "p": px, "s": sz})
    return pl.DataFrame(rows)


def test_detect_early_second_breaking_points_symbol_invariance_and_stages() -> None:
    """Detector classifies all 3 stages purely causally and is invariant to symbol name."""
    t_slgl = _make_surge_trades(
        "SLGL", day="2024-12-23", start_px=0.4060, end_px=1.65, count=180, spike_at_idx=30
    )
    t_alias = t_slgl.with_columns(pl.lit("ALIX").alias("symbol"))

    mtf_a = scn.build_mtf_sync_frame(
        t_slgl, symbol="SLGL", intervals=("1s", "5s", "15s", "1m"), source_kind="trades"
    )
    mtf_b = scn.build_mtf_sync_frame(
        t_alias, symbol="ALIX", intervals=("1s", "5s", "15s", "1m"), source_kind="trades"
    )

    sigs_a = disc.detect_early_second_breaking_points(mtf_a, symbol="SLGL", prior_20d_high=0.90)
    sigs_b = disc.detect_early_second_breaking_points(mtf_b, symbol="ALIX", prior_20d_high=0.90)

    assert len(sigs_a) == len(sigs_b) >= 3
    stages = {s.breaking_point_stage for s in sigs_a}
    assert stages == {"EARLY_IGNITION", "CRITICAL_BREAKOUT", "POST_CRITICAL_CONTINUATION"}
    assert any(s.rule612_boundary_crossed for s in sigs_a)

    for sa, sb in zip(sigs_a, sigs_b, strict=True):
        da = sa.model_dump()
        db = sb.model_dump()
        da.pop("symbol")
        db.pop("symbol")
        assert da == db

        conf = conv.evaluate_symbol_opportunity_confidence(
            conv.early_second_signal_to_playback_input(sa)
        )
        assert conf.disarmed is False
        assert conf.confidence_score > Decimal("0")
        assert conf.early_extreme_volume_confirmed is True


def test_detect_early_second_breaking_points_fail_closed_and_noise_rejection() -> None:
    """Fails closed on missing schema / post-wall rows; returns [] on empty or flat noise."""
    with pytest.raises(ValueError, match="missing required columns"):
        disc.detect_early_second_breaking_points(pl.DataFrame({"symbol": ["MRNA"], "t_ns": [1]}))

    empty_mtf = scn.build_mtf_sync_frame(
        _make_flat_noise_trades(),
        symbol="NOISE",
        intervals=("1s", "5s", "15s"),
        source_kind="trades",
    ).head(0)
    assert disc.detect_early_second_breaking_points(empty_mtf) == []

    flat_mtf = scn.build_mtf_sync_frame(
        _make_flat_noise_trades(),
        symbol="NOISE",
        intervals=("1s", "5s", "15s"),
        source_kind="trades",
    )
    assert disc.detect_early_second_breaking_points(flat_mtf, symbol="NOISE") == []

    post_ns = disc.DISCOVERY_WALL_UTC_NS + 120_000_000_000
    pre_row = flat_mtf.head(1)
    post_row = pre_row.with_columns(
        pl.lit(post_ns - 1_000_000_000).alias("timestamp_ns"),
        pl.lit(post_ns).alias("t_close_ns"),
    )
    mixed = pl.concat([flat_mtf, post_row])
    with pytest.raises(disc.PreWallViolationError):
        disc.detect_early_second_breaking_points(
            mixed,
            symbol="NOISE",
            as_of_ns=int(str(flat_mtf["t_close_ns"].max())),
            enforce_prewall=True,
        )


def test_evaluate_symbol_mtf_volume_playback_with_early_second_extension() -> None:
    """Extended evaluate_symbol_mtf_volume_playback keeps legacy keys & emits 1s signals."""
    trades_df = _make_surge_trades("MRNA", day="2026-08-19", count=180, spike_at_idx=24)
    mtf = scn.build_mtf_sync_frame(
        trades_df, symbol="MRNA", intervals=("1s", "5s", "15s", "1m"), source_kind="trades"
    )
    bars_1m = mtf.filter(pl.col("interval") == "1m").select(
        pl.col("symbol"),
        pl.col("timestamp_ns").alias("t_ns"),
        pl.col("open").alias("o"),
        pl.col("high").alias("h"),
        pl.col("low").alias("l"),
        pl.col("close").alias("c"),
        pl.col("volume").cast(pl.Float64).alias("v"),
    )
    legacy = disc.evaluate_symbol_mtf_volume_playback(bars_1m, symbol="MRNA")
    assert "early_second_signals" not in legacy
    assert "n_ignition_events" in legacy

    extended = disc.evaluate_symbol_mtf_volume_playback(
        bars_1m,
        symbol="MRNA",
        mtf_sync_df=mtf,
        emit_early_second_signals=True,
    )
    assert extended["n_ignition_events"] == legacy["n_ignition_events"]
    assert extended["n_early_second_signals"] >= 1
    assert extended["trigger_interval"] in ("1s", "5s", "15s", "1m")


def test_rule612_tick_enforcement_across_sim_modules_and_trailing_table() -> None:
    """Above $1.00 on prec=4 instruments, SSR/LULD enforce $0.01 ticks; table preserves <$1."""
    ssr = sm.RegShoRule201SsrModule(
        sm.RegShoRule201SsrConfig(prior_close_by_symbol={"SLGL": Decimal("0.80")})
    )
    t_evt = _et_ns("2024-12-23", "09:31:00")
    ssr.pre_process(
        nm.TradeTick(
            instrument_id=nm.InstrumentId.from_str("SLGL.XNAS"),
            price=nm.Price.from_str("0.7000"),
            size=nm.Quantity.from_int(100),
            aggressor_side=nm.AggressorSide.SELL,
            trade_id=nm.TradeId("R612-1"),
            ts_event=t_evt,
            ts_init=t_evt,
        )
    )
    eval_sub = ssr.evaluate_short_order(
        symbol="SLGL",
        ts_ns=t_evt + 1_000_000,
        best_bid=Decimal("0.7000"),
        order_price=Decimal("0.6900"),
        tick_size=Decimal("0.0001"),
    )
    assert eval_sub.repriced_price == Decimal("0.7001")

    eval_above = ssr.evaluate_short_order(
        symbol="SLGL",
        ts_ns=t_evt + 2_000_000,
        best_bid=Decimal("1.5000"),
        order_price=Decimal("1.4900"),
        tick_size=Decimal("0.0001"),
    )
    assert eval_above.repriced_price == Decimal("1.51")

    luld = sm.LuldHaltReopenModule()
    reopen_above = luld.compute_reopen_cross_price(
        reference_price=Decimal("1.5000"),
        order_side=nm.OrderSide.SELL,
        tick_size=Decimal("0.0001"),
    )
    assert (reopen_above / Decimal("0.01")) == int(reopen_above / Decimal("0.01"))

    tbl = res.compute_per_symbol_min_trailing_table(
        [
            {
                "symbol": "SLGL",
                "first_detect_price": 0.4060,
                "session_peak_move_pct": 300.0,
                "natr_pct_at_detect": 0.02,
            }
        ]
    )
    assert tbl[0]["reference_price"] == pytest.approx(0.4060, abs=1e-4)


def test_sub_minute_luld_reference_window_and_engine_5m_aggregation(tmp_path: Path) -> None:
    """Sub-minute LULD uses time-based window and engine subscribes 5m@1s + BacktestNode."""
    luld_1s = sm.LuldHaltReopenModule(
        sm.LuldHaltReopenConfig(
            reference_window_bars=5,
            reference_window_ns=5 * 60 * 1_000_000_000,
            tier1_band_pct=Decimal("0.10"),
        )
    )
    base_ns = _et_ns("2026-08-19", "09:35:00")
    bt_1s = nm.BarType.from_str("MRNA.XNAS-1-SECOND-LAST-EXTERNAL")
    for i in range(6):
        c_px = 100.0 if i < 5 else 115.0
        bar = nm.Bar(
            bar_type=bt_1s,
            open=nm.Price.from_str(f"{c_px:.2f}"),
            high=nm.Price.from_str(f"{c_px + 0.2:.2f}"),
            low=nm.Price.from_str(f"{c_px - 0.2:.2f}"),
            close=nm.Price.from_str(f"{c_px:.2f}"),
            volume=nm.Quantity.from_int(1000),
            ts_event=base_ns + (i + 1) * 1_000_000_000,
            ts_init=base_ns + (i + 1) * 1_000_000_000,
        )
        luld_1s.pre_process(bar)
    assert len(luld_1s.halt_events) == 1
    assert luld_1s.is_halted("MRNA", base_ns + 6 * 1_000_000_000) is True

    # Build 620 1s bars (> 10 min) and verify native 5m internal bars + BacktestNode 1s catalog.
    t_ns_list = [base_ns + i * 1_000_000_000 for i in range(620)]
    px_arr = np.linspace(116.0, 130.0, 620)
    bars_1s = pl.DataFrame(
        {
            "symbol": ["MRNA"] * 620,
            "t_ns": t_ns_list,
            "o": px_arr,
            "h": px_arr * 1.002,
            "l": px_arr * 0.998,
            "c": px_arr * 1.0005,
            "v": [5000.0] * 620,
        }
    )
    sigs = {t_ns_list[10] + 1_000_000_000: 1}
    bt_res = eng.run_nautilus_signal_backtest(
        bars_1s,
        sigs,
        bar_duration_ns=1_000_000_000,
        bar_spec="1-SECOND-LAST-EXTERNAL",
        enable_native_5m_bars=True,
        semi_auto_confirmed=True,
    )
    assert bt_res.bars_processed == 620
    assert bt_res.bars_5m_processed >= 1
    assert bt_res.stops_attached >= 1
    assert bt_res.unprotected_shares_count == 0

    cat_dir = tmp_path / "cat_1s"
    cat_dir.mkdir(parents=True, exist_ok=True)
    cat = ParquetDataCatalog(str(cat_dir))
    inst, _bt, nbars, _prec = disc.df_to_equity_and_bars(
        bars_1s.head(120),
        "MRNA",
        bar_duration_ns=1_000_000_000,
        bar_spec="1-SECOND-LAST-EXTERNAL",
    )
    cat.write_instruments([inst])
    cat.write_bars(nbars)
    node_res = eng.run_nautilus_catalog_backtest_node(
        cat_dir,
        symbols=["MRNA"],
        signals_by_symbol={"MRNA": {t_ns_list[10] + 1_000_000_000: 1}},
        strategy_kwargs={"semi_auto_confirmed": True},
        bar_spec_suffix="1-SECOND-LAST-EXTERNAL",
    )
    assert node_res["per_strategy"]["MRNA"]["bars_processed"] == 120
    assert node_res["unprotected_shares_count"] == 0


def test_replay_early_second_mover_and_pit_reverse_split_continuity() -> None:
    """Sub-minute Nautilus v2 playback and PIT reverse-split continuity avoid phantom stop-outs."""
    trades_mrna = _make_surge_trades(
        "MRNA", day="2026-08-19", start_px=116.00, end_px=121.20, count=180, spike_at_idx=30
    )
    rep_mrna = res.replay_early_second_mover_with_nautilus_v2(
        trades_mrna,
        symbol="MRNA",
        trigger_interval="1s",
        source_kind="trades",
        enable_default_sim_modules=True,
    )
    assert rep_mrna["engine"] == "NautilusTrader v2 BacktestEngine"
    assert rep_mrna["bar_spec"] == "1-SECOND-LAST-EXTERNAL"
    assert rep_mrna["early_second_signals_count"] >= 1
    assert rep_mrna["nautilus_1x_4bps"]["fills_total"] >= 1
    assert rep_mrna["nautilus_1x_4bps"]["stops_attached"] >= 1
    assert rep_mrna["nautilus_1x_4bps"]["unprotected_shares_count"] == 0
    assert rep_mrna["paper_only"] is True
    assert rep_mrna["live_execution_enabled"] is False

    trades_slgl = _make_surge_trades(
        "SLGL", day="2024-12-23", start_px=0.4060, end_px=1.65, count=180, spike_at_idx=30
    )
    rep = res.replay_early_second_mover_with_nautilus_v2(
        trades_slgl,
        symbol="SLGL",
        trigger_interval="1s",
        source_kind="trades",
        prior_20d_high=0.90,
        enable_default_sim_modules=False,
    )
    assert rep["early_second_signals_count"] >= 2
    assert rep["nautilus_1x_4bps"]["fills_total"] >= 1
    assert rep["nautilus_1x_4bps"]["stops_attached"] >= 1
    assert rep["nautilus_1x_4bps"]["unprotected_shares_count"] == 0

    # Reverse split 1-for-10 on 2025-05-05: 2025-05-02 at 0.73 -> 2025-05-05 at 7.30 continuous.
    d1 = _et_ns("2025-05-02", "15:50:00")
    d2 = _et_ns("2025-05-05", "09:30:00")
    rows = []
    for i in range(10):
        rows.append(
            {
                "symbol": "SLGL",
                "t_ns": d1 + i * 60_000_000_000,
                "o": 0.72,
                "h": 0.74,
                "l": 0.71,
                "c": 0.73,
                "v": 50_000.0,
            }
        )
    for i in range(10):
        rows.append(
            {
                "symbol": "SLGL",
                "t_ns": d2 + i * 60_000_000_000,
                "o": 7.20,
                "h": 7.45,
                "l": 7.15,
                "c": 7.30,
                "v": 5_000.0,
            }
        )
    split_bars = pl.DataFrame(rows)
    act = sm.CorporateActionEvent(
        symbol="SLGL",
        ex_date_iso="2025-05-05",
        action_type="REVERSE_SPLIT",
        split_ratio=Decimal("0.1"),
    )
    adj = sm.adjust_bars_df_pit(split_bars, [act], as_of_date_iso="2025-05-05")
    assert float(adj["c"][0]) == pytest.approx(7.30, abs=1e-6)
    assert float(adj["c"][-1]) == pytest.approx(7.30, abs=1e-6)


def test_evaluate_early_second_six_gate_falsification_multi_leg_and_fail_closed() -> None:
    """6-gate falsification validates LONG/SHORT/COMBINED with trial_returns and fails closed."""
    rng = np.random.default_rng(2026)
    long_r = 0.0060 + rng.normal(0.0, 0.0020, size=60)
    short_r = 0.0055 + rng.normal(0.0, 0.0020, size=60)
    trials = [0.0050 + rng.normal(0.0, 0.0025, size=60) for _ in range(8)]
    trials[0] = long_r.copy()

    # Build L1 slice with BOTH bid and ask trades ensuring >= 16 passive GTX fills per direction.
    base_ns = _et_ns("2026-08-19", "09:30:00")
    q_rows = []
    t_rows = []
    for i in range(400):
        tns = base_ns + i * 100_000_000
        bp = 116.00 + (i // 40) * 0.01
        q_rows.append({"t_ns": tns, "bp": bp, "bs": 500.0, "ap": bp + 0.02, "as": 500.0})
    for i in range(200):
        tns = base_ns + (i * 2 + 1) * 100_000_000
        bp = 116.00 + ((i * 2) // 40) * 0.01
        t_rows.append({"t_ns": tns, "p": bp, "s": 1000.0})
        t_rows.append({"t_ns": tns + 50_000_000, "p": bp + 0.02, "s": 1000.0})
    q_df = pl.DataFrame(q_rows)
    t_df = pl.DataFrame(t_rows)

    rep = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_r,
        short_returns_1x=short_r,
        n_trials_total=8,
        trial_returns=trials,
        l1_quotes_df=q_df,
        l1_trades_df=t_df,
        l1_symbol="MRNA",
        l1_side="BOTH",
        min_l1_fills=16,
    )
    assert rep["gate1_l1_markout_passed"] is True
    assert rep["gate1_passive_fills"] >= 32
    assert rep["promoted"] is True
    for leg in ("LONG", "SHORT", "COMBINED"):
        assert rep["legs"][leg]["promoted"] is True
        assert rep["legs"][leg]["falsification_1x"]["pbo"] is not None
        assert rep["legs"][leg]["falsification_1x"]["pbo"] < 0.50
        assert rep["legs"][leg]["falsification_1x"]["cpcv_oos_paths"] == 21

    # Missing L1 evidence MUST fail closed.
    rep_no_l1 = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_r,
        short_returns_1x=short_r,
        n_trials_total=8,
        trial_returns=trials,
    )
    assert rep_no_l1["gate1_l1_markout_passed"] is False
    assert rep_no_l1["promoted"] is False

    # Short leg < 48 trades MUST fail even when LONG >= 48 and both directional L1 receipts pass.
    rep_short47 = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_r,
        short_returns_1x=short_r[:47],
        n_trials_total=8,
        trial_returns=trials,
        precomputed_l1_markout_by_leg={
            "LONG": {
                "side": "BUY",
                "passive_order_submitted": True,
                "passive_fills": 20,
                "events_replayed": 64,
                "markout_bps": 1.0,
            },
            "SHORT": {
                "side": "SELL",
                "passive_order_submitted": True,
                "passive_fills": 20,
                "events_replayed": 64,
                "markout_bps": 1.0,
            },
        },
    )
    assert rep_short47["legs"]["LONG"]["promoted"] is True
    assert rep_short47["legs"]["SHORT"]["promoted"] is False
    assert rep_short47["promoted"] is False


def test_detect_early_second_breaking_points_short_breakdown_path() -> None:
    """Bearish high-volume breakdown triggers SHORT-side early-second breaking points cleanly."""
    trades_short = _make_surge_trades(
        "BEAR", day="2025-05-05", start_px=7.10, end_px=4.42, count=160, spike_at_idx=24
    )
    mtf_short = scn.build_mtf_sync_frame(
        trades_short, symbol="BEAR", intervals=("1s", "5s", "15s", "1m"), source_kind="trades"
    )
    sigs = disc.detect_early_second_breaking_points(mtf_short, symbol="BEAR", prior_20d_high=6.00)
    assert len(sigs) >= 1
    assert all(s.side == "SHORT" for s in sigs)
    assert any(s.breaking_point_stage == "EARLY_IGNITION" for s in sigs)


def test_rule612_backtest_engine_zero_subpenny_fills_above_dollar_on_prec4() -> None:
    """Crossing $0.40 -> $1.88 on prec=4 emits zero sub-penny fills >= $1.00 (0 & 5 bps)."""
    t0 = _et_ns("2024-12-23", "09:30:00")
    step = 60_000_000_000
    closes = [
        0.4012,
        0.4234,
        0.5567,
        0.7487,
        0.9012,
        1.0123,
        1.1747,
        1.4831,
        1.3219,
        1.1914,
        1.5512,
        1.8814,
    ]
    bars_df = pl.DataFrame(
        {
            "symbol": ["SLGL"] * len(closes),
            "t_ns": [t0 + i * step for i in range(len(closes))],
            "o": [max(0.01, c - 0.0043) for c in closes],
            "h": [c + 0.0147 for c in closes],
            "l": [max(0.01, c - 0.0147) for c in closes],
            "c": closes,
            "v": [50_000.0] * len(closes),
        }
    )
    inst, btype, nbars, prec = disc.df_to_equity_and_bars(bars_df, "SLGL")
    assert prec == 4
    # Bars >= $1.00 must be quantized onto $0.01 grid while < $1.00 keeps 4 decimals.
    for bar in nbars:
        for px_obj in (bar.open, bar.high, bar.low, bar.close):
            px_d = px_obj.as_decimal()
            if px_d >= Decimal("1.00"):
                assert (px_d * 100) == int(px_d * 100), f"Bar price >= $1 off penny grid: {px_d}"
    assert any(
        b.close.as_decimal() < Decimal("1.00")
        and (b.close.as_decimal() * 100) != int(b.close.as_decimal() * 100)
        for b in nbars
    )

    sigs = {
        t0 + 1 * step: 1,  # enter sub-dollar < $1.00 (bar 0 close=0.4012)
        t0 + 3 * step: 0,  # flatten sub-dollar < $1.00 (bar 2 close=0.5567)
        t0 + 6 * step: 1,  # re-enter >= $1.00 (bar 5 close=1.01)
        t0 + 8 * step: -1,  # reverse SHORT >= $1.00 (bar 7 close=1.48 -> 1.19)
        t0 + 10 * step: 1,  # reverse LONG >= $1.00 (bar 9 close=1.19 -> 1.88)
        t0 + 12 * step: 0,  # flatten >= $1.00 (bar 11 close=1.88)
    }

    for slip_bps, p_slip in ((Decimal("0"), 0.3435), (Decimal("5"), 0.25)):
        mods = (
            sm.build_us_equities_sim_modules(
                luld_config=sm.LuldHaltReopenConfig(auto_detect_band_breach=False)
            )
            if slip_bps > 0
            else ()
        )
        fill_m, lat_m, fee_m, _ = eng.build_sota_fill_and_latency_models(
            venue_profile="ALPACA_PAPER_1000",
            prob_fill_on_limit=1.0,
            prob_slippage=p_slip,
            slippage_bps=slip_bps,
            modules=mods,
        )
        engine = eng.BacktestEngine(
            eng.BacktestEngineConfig(
                logging=eng._QL,
                risk_engine=eng.build_venue_risk_engine_config("ALPACA_PAPER_1000"),
                run_analysis=False,
            )
        )
        try:
            engine.add_venue(
                eng.VENUE_XNAS,
                nm.OmsType.NETTING,
                nm.AccountType.MARGIN,
                [nm.Money(100_000.0, nm.Currency.from_str("USD"))],
                nm.Currency.from_str("USD"),
                fill_model=fill_m,
                fee_model=fee_m,
                latency_model=lat_m,
                modules=list(mods) if mods else None,
                support_contingent_orders=True,
            )
            engine.add_instrument(inst)
            engine.add_data(nbars, client_id=nm.ClientId("SIM"))
            st = eng.SignalExecutionStrategy(
                eng.SignalExecutionConfig(
                    btype,
                    sigs,
                    Decimal("100000"),
                    prec,
                    Decimal("4.0"),
                    venue_profile="ALPACA_PAPER_1000",
                    semi_auto_confirmed=True,
                    shortable=True,
                    auto_reverse=True,
                    auto_reentry=True,
                    reentry_cooldown_secs=0,
                    max_reentries=5,
                )
            )
            engine.add_strategy(st)
            engine.run()
            filled_orders = [o for o in engine.cache.orders() if o.filled_qty.as_double() > 0]
            assert len(filled_orders) >= 4
            sub_dollar_pxs = [
                Decimal(str(o.avg_px))
                for o in filled_orders
                if Decimal(str(o.avg_px)) < Decimal("1.00")
            ]
            above_dollar_pxs = [
                Decimal(str(o.avg_px))
                for o in filled_orders
                if Decimal(str(o.avg_px)) >= Decimal("1.00")
            ]
            assert sub_dollar_pxs, "Expected sub-dollar fills"
            assert above_dollar_pxs, "Expected >= $1.00 fills"
            assert any((p * 100) != int(p * 100) for p in sub_dollar_pxs), (
                f"Sub-dollar $0.0001 precision lost: {sub_dollar_pxs}"
            )
            bad = [str(p) for p in above_dollar_pxs if (p * 100) != int(p * 100)]
            assert not bad, f"Sub-penny fills >= $1.00 for slippage_bps={slip_bps}: {bad}"
        finally:
            engine.dispose()


def test_replay_early_second_pit_split_before_mtf_and_module_reset() -> None:
    """Fix C: PIT split runs before MTF build; Fix D: explicit modules reset before bt_2x."""
    # Multi-day bars spanning 2025-05-05 1-for-10 reverse split (0.72 -> 7.20 on ex-date).
    d1 = _et_ns("2025-05-02", "15:50:00")
    d2 = _et_ns("2025-05-05", "09:30:00")
    rows: list[dict[str, object]] = []
    for i in range(10):
        rows.append(
            {
                "symbol": "SLGL",
                "t_ns": d1 + i * 60_000_000_000,
                "o": 0.72,
                "h": 0.73,
                "l": 0.71,
                "c": 0.72,
                "v": 20_000.0,
            }
        )
    for i in range(15):
        px = 7.20 + i * 0.25
        vol = 40_000.0 if i >= 8 else 2_000.0
        rows.append(
            {
                "symbol": "SLGL",
                "t_ns": d2 + i * 60_000_000_000,
                "o": px - 0.05,
                "h": px + 0.10,
                "l": px - 0.10,
                "c": px,
                "v": vol,
            }
        )
    raw_df = pl.DataFrame(rows)
    act = sm.CorporateActionEvent(
        symbol="SLGL",
        ex_date_iso="2025-05-05",
        action_type="REVERSE_SPLIT",
        split_ratio=Decimal("0.1"),
    )
    rep_split = res.replay_early_second_mover_with_nautilus_v2(
        raw_df,
        symbol="SLGL",
        trigger_interval="1m",
        source_kind="bars",
        corporate_actions=[act],
        enable_default_sim_modules=False,
    )
    assert rep_split["pit_split_adjusted"] is True
    # Adjusted 2025-05-02 prices are ~7.20 (never < $1.00), so no false Rule-612 crossing.
    assert rep_split["detection_summary"]["rule612_boundary_crossed"] is False
    assert rep_split["early_second_signals_count"] >= 1
    assert rep_split["nautilus_1x_4bps"]["fills_total"] >= 1

    # Fix D: Explicit LuldHaltReopenModule reset before bt_2x prevents bt_1x state leakage.
    t_base = _et_ns("2026-08-19", "10:00:00")
    luld_rows = []
    for i in range(12):
        c_px = 100.0 if i < 6 else 112.0  # breach at bar 6 triggers 1 halt per run
        luld_rows.append(
            {
                "symbol": "NVDA",
                "t_ns": t_base + i * 60_000_000_000,
                "o": c_px - 0.05,
                "h": c_px + 0.10,
                "l": c_px - 0.10,
                "c": c_px,
                "v": 50_000.0,
            }
        )
    luld_df = pl.DataFrame(luld_rows)
    luld_mod = sm.LuldHaltReopenModule(
        sm.LuldHaltReopenConfig(
            auto_detect_band_breach=True,
            tier1_band_pct=Decimal("0.05"),
            halt_duration_ns=10 * 60_000_000_000,
            reference_window_bars=5,
        )
    )
    res.replay_mover_with_nautilus_v2(
        luld_df,
        symbol="NVDA",
        modules=[luld_mod],
        enable_default_sim_modules=False,
    )
    # After reset before bt_2x, luld_mod holds ONLY bt_2x's single fresh halt event (not 2).
    assert len(luld_mod.halt_events) == 1
    assert luld_mod.halt_events[0]["reference_price"] == pytest.approx(100.0)


def test_detect_early_second_prewall_cutoff_date_enforced_on_zero_signal_frame() -> None:
    """prewall_cutoff_date fails closed even on zero-signal flat noise frames."""
    flat_mtf = scn.build_mtf_sync_frame(
        _make_flat_noise_trades(day="2026-08-19"),
        symbol="NOISE",
        intervals=("1s", "5s", "15s"),
        source_kind="trades",
    )
    with pytest.raises(disc.PreWallViolationError):
        disc.detect_early_second_breaking_points(
            flat_mtf,
            symbol="NOISE",
            enforce_prewall=True,
            prewall_cutoff_date="2025-01-01",
        )
