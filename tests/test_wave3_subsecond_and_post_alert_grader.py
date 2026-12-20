"""Offline unit & synthetic SIM replay tests for PR-T3 sub-second ignition & post-alert grader."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import polars as pl
import pytest

from tier0_sota import risk as risk_kernel
from tier0_sota.tv import post_alert_grader as grader
from tier0_sota.tv import subsecond_ignition as subsec

_NS = 1_000_000_000


def _utc_ns(iso: str) -> int:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(UTC)
    return int(dt.timestamp() * _NS)


def _make_buy_burst(
    base_ns: int,
    *,
    base_price: float = 100.0,
    n_trades: int = 8,
    size: float = 500.0,
    spread: float = 0.04,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    quotes = []
    trades = []
    for i in range(n_trades):
        q_ts = base_ns + i * 500_000_000
        t_ts = q_ts + 200_000_000
        bid = base_price + i * 0.01
        ask = bid + spread
        quotes.append(
            {
                "ts_ns": q_ts,
                "bid": bid,
                "ask": ask,
                "bid_size": 1000.0 + i * 250.0,
                "ask_size": max(100.0, 500.0 - i * 40.0),
            }
        )
        trades.append(
            {
                "ts_ns": t_ts,
                "price": ask,
                "size": size,
            }
        )
    return pl.DataFrame(trades), pl.DataFrame(quotes)


def test_lee_ready_strict_pit_and_bad_quote_rejection(subtests: pytest.Subtests) -> None:
    """Lee-Ready enforces strict quote_ts < trade_ts and rejects locked/crossed/stale books."""
    t0 = _utc_ns("2026-09-25T14:00:00Z")
    quotes = pl.DataFrame(
        [
            {"ts_ns": t0, "bid": 100.00, "ask": 100.04, "bid_size": 500.0, "ask_size": 500.0},
            # Locked quote at t0 + 1s (must be rejected)
            {
                "ts_ns": t0 + 1 * _NS,
                "bid": 100.05,
                "ask": 100.05,
                "bid_size": 500.0,
                "ask_size": 500.0,
            },
            # Crossed quote at t0 + 2s (must be rejected)
            {
                "ts_ns": t0 + 2 * _NS,
                "bid": 100.10,
                "ask": 100.08,
                "bid_size": 500.0,
                "ask_size": 500.0,
            },
            # Valid quote at t0 + 3s
            {
                "ts_ns": t0 + 3 * _NS,
                "bid": 100.10,
                "ask": 100.14,
                "bid_size": 600.0,
                "ask_size": 400.0,
            },
        ]
    )
    trades = pl.DataFrame(
        [
            # Simultaneous with quote[0] -> strictly NO prior quote (quote_ts < trade_ts fails!)
            {"ts_ns": t0, "price": 100.04, "size": 100.0},
            # Valid buy above midpoint of quote[0]
            {"ts_ns": t0 + 500_000_000, "price": 100.04, "size": 100.0},
            # Trade after locked quote[1] -> rejected
            {"ts_ns": t0 + 1_500_000_000, "price": 100.05, "size": 100.0},
            # Trade after crossed quote[2] -> rejected
            {"ts_ns": t0 + 2_500_000_000, "price": 100.09, "size": 100.0},
            # Midpoint trade after valid quote[3] -> tick-test tiebreak (+1 since 100.12 > 100.09)
            {"ts_ns": t0 + 3_500_000_000, "price": 100.12, "size": 100.0},
            # Stale trade 10s later (> 5s max_quote_age_ns) -> rejected
            {"ts_ns": t0 + 13_500_000_000, "price": 100.14, "size": 100.0},
        ]
    )
    res = subsec.classify_lee_ready_strict_pit(trades, quotes, max_quote_age_ns=5 * _NS)
    assert res["quote_valid"].to_list() == [False, True, False, False, True, False]
    assert res["aggressor_sign"].to_list() == [0, 1, 0, 0, 1, 0]

    start = _utc_ns("2026-10-02T00:00:00Z")
    end = _utc_ns("2026-10-16T04:00:00Z")
    for clock in (start, start + 60 * _NS, end - 1):
        with subtests.test(sealed_clock=clock), pytest.raises(ValueError, match="sealed"):
            subsec.evaluate_subsecond_ignition(
                symbol="ABC",
                trades=trades.clear(),
                quotes=quotes.clear(),
                as_of_ns=clock,
                baseline_5s_volume=1.0,
            )
    with subtests.test(boundary="sealed trade"):
        sealed = trades.head(1).with_columns(ts_ns=pl.lit(start))
        assert subsec.classify_lee_ready_strict_pit(sealed, quotes).is_empty()
    with subtests.test(boundary="sealed quote"):
        first = trades.head(1).with_columns(ts_ns=pl.lit(end))
        prior = quotes.head(1).with_columns(ts_ns=pl.lit(end - 1))
        assert subsec.classify_lee_ready_strict_pit(first, prior)["quote_ts_ns"][0] is None


def test_subsecond_ignition_track_split_chase_reject_nonblocking_mtf_and_rank_parity(
    subtests: pytest.Subtests,
) -> None:
    """Verify Track 1/2 split, POST_INCENTIVE_CHASE_REJECT, MTF non-blocking, and <1e-9 parity."""
    t0 = _utc_ns("2026-09-25T14:00:00Z")
    as_of = t0 + 4 * _NS

    # 1. Track 1 early meta-trend (NVDA) — test with aligned vs divergent MTF
    t_nvda, q_nvda = _make_buy_burst(t0, base_price=140.0, n_trades=8, size=600.0, spread=0.04)
    snap_aligned = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=t_nvda,
        quotes=q_nvda,
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=450_000_000.0,
        daily_change_pct=3.2,
        vwap_z=0.9,
        mtf_direction=1,
    )
    snap_divergent = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=t_nvda,
        quotes=q_nvda,
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=450_000_000.0,
        daily_change_pct=3.2,
        vwap_z=0.9,
        mtf_direction=-1,
    )
    assert snap_aligned.track == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert snap_aligned.ignition_fired is True
    assert snap_aligned.signal_side == "LONG"
    assert snap_aligned.chase_status == "EARLY_IGNITION_PASS"
    assert snap_aligned.mtf_agreement == "MTF_ALIGNED"
    assert snap_aligned.delays_ignition is False
    assert snap_aligned.order_eligible is False
    assert snap_aligned.paper_only is True
    assert snap_aligned.live_execution_enabled is False
    assert snap_aligned.semi_auto_confirmed is False
    assert snap_aligned.max_buy_sweep_streak >= 6
    assert snap_aligned.ofi_norm_5s > 0.25
    assert 0.0 < snap_aligned.vpin <= 1.0

    # Critical invariant: MTF divergence NEVER blocks or delays ignition!
    assert snap_divergent.ignition_fired is True
    assert snap_divergent.signal_side == "LONG"
    assert snap_divergent.chase_status == "EARLY_IGNITION_PASS"
    assert snap_divergent.mtf_agreement == "MTF_DIVERGENT_NONBLOCK"
    assert snap_divergent.delays_ignition is False

    # 2. Track 2 small-cap early extreme mover (SMCP)
    t_smcp, q_smcp = _make_buy_burst(t0, base_price=4.50, n_trades=8, size=3000.0, spread=0.02)
    snap_t2 = subsec.evaluate_subsecond_ignition(
        symbol="SMCP",
        trades=t_smcp,
        quotes=q_smcp,
        as_of_ns=as_of,
        baseline_5s_volume=3000.0,
        session_dollar_vol=6_000_000.0,
        daily_change_pct=8.5,
        vwap_z=1.1,
        mtf_direction=None,
    )
    assert snap_t2.track == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert snap_t2.ignition_fired is True
    assert snap_t2.chase_status == "EARLY_IGNITION_PASS"
    assert snap_t2.mtf_agreement == "OPTIONAL_UNAVAILABLE"

    # 3. Extended post-incentive chase candidate -> POST_INCENTIVE_CHASE_REJECT
    snap_chase = subsec.evaluate_subsecond_ignition(
        symbol="LATE",
        trades=t_nvda,
        quotes=q_nvda,
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=300_000_000.0,
        daily_change_pct=15.4,
        vwap_z=2.8,
    )
    assert snap_chase.ignition_fired is False
    assert snap_chase.signal_side == "NONE"
    assert snap_chase.chase_status == "POST_INCENTIVE_CHASE_REJECT"
    assert snap_chase.chase_reason is not None

    params: dict[str, Any] = dict(
        trades=t_nvda,
        quotes=q_nvda,
        symbol="NVDA",
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=450_000_000.0,
    )
    for source in ("trades", "quotes"):
        for column in ("symbol", "ticker"):
            foreign = params[source].with_columns(pl.lit("ZZZ").alias(column))
            with (
                subtests.test(source=source, column=column),
                pytest.raises(ValueError, match="symbol"),
            ):
                subsec.evaluate_subsecond_ignition(**(params | {source: foreign}))
    for field, value in (
        ("baseline_5s_volume", 0),
        ("baseline_5s_volume", None),
        ("baseline_5s_volume", float("nan")),
        ("baseline_5s_volume", True),
        ("vwap_z", float("nan")),
        ("daily_change_pct", float("nan")),
        ("session_dollar_vol", float("inf")),
        ("adv_dollar_vol", "bad"),
    ):
        with subtests.test(field=field, value=value):
            invalid: dict[str, Any] = {**params, field: value}
            snap = subsec.evaluate_subsecond_ignition(**invalid)
            assert not snap.ignition_fired and snap.signal_side == "NONE"
            assert snap.chase_reason and field in snap.chase_reason

    # 4. Cross-sectional Polars vs DuckDB SQL ranking parity (< 1e-9)
    snaps = [snap_aligned, snap_t2, snap_chase]
    pl_rank = subsec.rank_subsecond_ignition_polars(snaps)
    db_rank = subsec.rank_subsecond_ignition_duckdb(snaps)
    assert subsec.compute_rank_parity_max_abs_diff(pl_rank, db_rank) < 1e-9
    # Chase-rejected symbol must be ranked last
    assert pl_rank["symbol"][-1] == "LATE"
    assert pl_rank["order_eligible"].to_list() == [False, False, False]

    # 5. Rule-612 stop preview delegates directly to immutable risk.py
    stop = subsec.estimate_decimal_stop_preview(entry_price=Decimal("140.00"), side="LONG")
    assert stop == risk_kernel.compute_capped_stop_price(Decimal("140.00"), "LONG")


def test_subsecond_river_adwin_and_skchange_regime_changepoints() -> None:
    """Causal river ADWIN + skchange detect signed order-flow regime shifts strictly <= as_of_ns."""
    t0 = _utc_ns("2026-09-25T14:00:00Z")
    quotes: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []

    # 30 quiet sell-leaning ticks followed by 30 intense buy-sweep ticks -> sharp regime shift
    for i in range(60):
        q_ts = t0 + i * 500_000_000
        t_ts = q_ts + 100_000_000
        bid = 100.00 + (0.0 if i < 30 else (i - 30) * 0.02)
        ask = bid + 0.04
        quotes.append(
            {
                "ts_ns": q_ts,
                "bid": bid,
                "ask": ask,
                "bid_size": 500.0 if i < 30 else 1500.0,
                "ask_size": 1200.0 if i < 30 else 300.0,
            }
        )
        trades.append(
            {
                "ts_ns": t_ts,
                "price": bid if i < 30 else ask,
                "size": 120.0 if i < 30 else 1800.0,
            }
        )

    as_of = t0 + 60 * 500_000_000
    snap = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=pl.DataFrame(trades),
        quotes=pl.DataFrame(quotes),
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=500_000_000.0,
        daily_change_pct=2.5,
        vwap_z=0.7,
    )
    assert snap.river_adwin_changepoint is True
    assert snap.skchange_regime_break is True
    assert snap.skchange_backend_status == "RAN_SKCHANGE"
    assert snap.skchange_backend_detail is not None
    assert "skchange=" in snap.skchange_backend_detail
    assert snap.ignition_fired is True
    assert snap.delays_ignition is False
    assert snap.order_eligible is False


def test_compounding_tuner_monotonic_objective_no_sign_inversion() -> None:
    """Chase-trap penalty strictly worsens optuna_objective_bps for negative, zero, & positive."""
    trap_rates = (0.0, 0.2, 0.481, 0.8, 1.0)
    for mean_net in (-198.94, -50.0, -1.0, 0.0, 10.0, 150.0):
        scores = [grader.compute_monotonic_optuna_objective_bps(mean_net, tr) for tr in trap_rates]
        assert scores[0] == round(mean_net, 4)
        for lo, hi in zip(scores, scores[1:], strict=False):
            assert hi < lo, f"Expected strictly decreasing objective for mean_net={mean_net}"

    # Verify W46C empirical case (-198.94 bps, 48.1% trap rate): strictly worse than -198.94!
    w46c_obj = grader.compute_monotonic_optuna_objective_bps(-198.94, 0.481)
    assert w46c_obj == pytest.approx(-246.7851, abs=1e-4)
    assert w46c_obj < -198.94

    # Strictly increasing in mean_net_bps across all fixed trap rates
    means = (-200.0, -50.0, -1.0, 0.0, 1.0, 50.0, 200.0)
    for tr in (0.0, 0.25, 0.5, 1.0):
        vals = [grader.compute_monotonic_optuna_objective_bps(m, tr) for m in means]
        for lo, hi in zip(vals, vals[1:], strict=False):
            assert hi > lo, f"Expected strictly increasing objective for trap_rate={tr}"

    # Invalid / bool / non-finite / out-of-range inputs fail closed with ValueError
    for bad_mean in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            grader.compute_monotonic_optuna_objective_bps(bad_mean, 0.2)  # type: ignore[arg-type]
    for bad_trap in (True, False, -0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            grader.compute_monotonic_optuna_objective_bps(10.0, bad_trap)  # type: ignore[arg-type]


def test_early_rth_time_of_day_track_routing_and_adv_handling() -> None:
    """Early-RTH TOD normalization routes liquid >=$10 movers to Track 1 while preserving <$10."""
    # EDT (UTC-4): 2026-09-25 09:35 EDT == 13:35Z; EST (UTC-5): 2026-12-16 09:35 EST == 14:35Z
    ts_0935_edt = _utc_ns("2026-09-25T13:35:00Z")
    ts_0935_est = _utc_ns("2026-12-16T14:35:00Z")
    ts_093005_edt = _utc_ns("2026-09-25T13:30:05Z")
    ts_premarket = _utc_ns("2026-09-25T12:30:00Z")  # 08:30 EDT
    ts_weekend = _utc_ns("2026-09-26T14:00:00Z")  # Saturday

    expected_5m_frac = 5.0 / 390.0
    assert subsec.compute_rth_elapsed_fraction(ts_0935_edt) == pytest.approx(expected_5m_frac)
    assert subsec.compute_rth_elapsed_fraction(ts_0935_est) == pytest.approx(expected_5m_frac)
    # 5-second opening print clamped to 5-minute floor to prevent microsecond inflation
    assert subsec.compute_rth_elapsed_fraction(ts_093005_edt) == pytest.approx(expected_5m_frac)
    assert subsec.compute_rth_elapsed_fraction(ts_premarket) == 1.0
    assert subsec.compute_rth_elapsed_fraction(ts_weekend) == 1.0
    assert subsec.compute_rth_elapsed_fraction(ts_0935_edt, session="PREMARKET") == 1.0

    # Liquid $140 tech stock at 09:35 ET with $2.5M intraday vol ($195M pace) -> Track 1
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=2_500_000.0,
            spread_bps=4.0,
            as_of_ns=ts_0935_edt,
        )
        == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    )
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=2_500_000.0,
            spread_bps=4.0,
            as_of_ns=ts_0935_est,
        )
        == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    )

    # Without as_of_ns or adv_dollar_vol, raw $2.5M remains fail-closed Track 2
    assert (
        subsec.classify_symbol_track(last_price=140.0, dollar_vol=2_500_000.0, spread_bps=4.0)
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )

    # Thin $15 stock at 09:35 ET with $50k vol ($3.9M pace < $15M) stays Track 2
    assert (
        subsec.classify_symbol_track(
            last_price=15.0,
            dollar_vol=50_000.0,
            spread_bps=8.0,
            as_of_ns=ts_0935_edt,
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )

    # Sub-$10 small-cap ALWAYS stays Track 2 even with high early-RTH vol or high ADV
    assert (
        subsec.classify_symbol_track(
            last_price=6.50,
            dollar_vol=5_000_000.0,
            spread_bps=4.0,
            adv_dollar_vol=100_000_000.0,
            as_of_ns=ts_0935_edt,
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )

    # Premarket uses adv_dollar_vol cleanly (and fails closed to Track 2 without it)
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=1_000_000.0,
            spread_bps=6.0,
            as_of_ns=ts_premarket,
            session="PREMARKET",
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=1_000_000.0,
            spread_bps=6.0,
            adv_dollar_vol=50_000_000.0,
            as_of_ns=ts_premarket,
            session="PREMARKET",
        )
        == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    )

    # Known low-ADV ($3M) stock with $400k 5m burst stays Track 2 (ADV anchors structural tier)
    assert (
        subsec.classify_symbol_track(
            last_price=12.0,
            dollar_vol=400_000.0,
            spread_bps=8.0,
            adv_dollar_vol=3_000_000.0,
            as_of_ns=ts_0935_edt,
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )

    # End-to-end evaluate_subsecond_ignition at 09:35 EDT routes $140 / $2.5M to Track 1
    t_early, q_early = _make_buy_burst(
        ts_0935_edt - 4 * _NS, base_price=140.0, n_trades=8, size=600.0, spread=0.04
    )
    snap_early = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=t_early,
        quotes=q_early,
        as_of_ns=ts_0935_edt,
        baseline_5s_volume=800.0,
        session_dollar_vol=2_500_000.0,
        daily_change_pct=2.1,
        vwap_z=0.6,
    )
    assert snap_early.track == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert snap_early.rth_elapsed_fraction == pytest.approx(expected_5m_frac, abs=1e-5)
    assert snap_early.ignition_fired is True
    assert snap_early.order_eligible is False

    # Fail-closed on bool / NaN / negative spread / bad fraction
    assert (
        subsec.classify_symbol_track(last_price=True, dollar_vol=50_000_000.0, spread_bps=4.0)
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )
    assert (
        subsec.classify_symbol_track(last_price=140.0, dollar_vol=50_000_000.0, spread_bps=-1.0)
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=50_000_000.0,
            spread_bps=4.0,
            adv_dollar_vol=float("nan"),
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=2_500_000.0,
            spread_bps=4.0,
            rth_elapsed_fraction=0.0,
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )


def test_skchange_explicit_backend_status_no_silent_import_swallow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit skchange status distinguishes skipped, ran, and unavailable ImportError."""
    import builtins

    t0 = _utc_ns("2026-09-25T14:00:00Z")

    # 1. Insufficient trades (< 10) reports SKIPPED_INSUFFICIENT_TRADES explicitly
    t_short, q_short = _make_buy_burst(t0, base_price=140.0, n_trades=8, size=600.0, spread=0.04)
    snap_short = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=t_short,
        quotes=q_short,
        as_of_ns=t0 + 4 * _NS,
        baseline_5s_volume=800.0,
        session_dollar_vol=450_000_000.0,
    )
    assert snap_short.skchange_regime_break is False
    assert snap_short.skchange_backend_status == "SKIPPED_INSUFFICIENT_TRADES"
    assert snap_short.skchange_backend_detail == "valid_trades=8<min_required=10"

    # 2. Simulate missing skchange ImportError -> explicit UNAVAILABLE_IMPORT_ERROR (never silent!)
    quotes: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    for i in range(60):
        q_ts = t0 + i * 500_000_000
        t_ts = q_ts + 100_000_000
        bid = 100.00 + (0.0 if i < 30 else (i - 30) * 0.02)
        ask = bid + 0.04
        quotes.append(
            {
                "ts_ns": q_ts,
                "bid": bid,
                "ask": ask,
                "bid_size": 500.0 if i < 30 else 1500.0,
                "ask_size": 1200.0 if i < 30 else 300.0,
            }
        )
        trades.append(
            {
                "ts_ns": t_ts,
                "price": bid if i < 30 else ask,
                "size": 120.0 if i < 30 else 1800.0,
            }
        )

    real_import = builtins.__import__

    def _block_skchange(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "skchange" or name.startswith("skchange."):
            raise ImportError("No module named 'skchange'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_skchange)
    snap_missing = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=pl.DataFrame(trades),
        quotes=pl.DataFrame(quotes),
        as_of_ns=t0 + 60 * 500_000_000,
        baseline_5s_volume=800.0,
        session_dollar_vol=500_000_000.0,
        daily_change_pct=2.5,
        vwap_z=0.7,
    )
    assert snap_missing.river_adwin_changepoint is True
    assert snap_missing.skchange_regime_break is False
    assert snap_missing.skchange_backend_status == "UNAVAILABLE_IMPORT_ERROR"
    assert snap_missing.skchange_backend_detail is not None
    assert "ImportError" in snap_missing.skchange_backend_detail
    assert "skchange" in snap_missing.skchange_backend_detail

    # 3. Invalid bool hyperparameters fail closed with ValueError
    classified_short = subsec.classify_lee_ready_strict_pit(t_short, q_short)
    with pytest.raises(ValueError):
        subsec.detect_subsecond_changepoints_with_status(
            classified_short,
            adwin_delta=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        subsec.detect_subsecond_changepoints_with_status(
            classified_short,
            skchange_min_segment_length=True,  # type: ignore[arg-type]
        )
