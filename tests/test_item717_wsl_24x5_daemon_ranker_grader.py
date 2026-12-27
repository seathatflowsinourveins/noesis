"""Offline unit & integration test suite for Item 717 WSL-native 24/5 daemon, ranker & graders."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
from pydantic import ValidationError
from scripts.run_wsl_24x5_daemon import (
    EXPECTED_RISK_KERNEL_SHA256,
    HOST_MODE,
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    OWNER_REQUIRED_ALERT_FIELDS,
    _build_offline_sample_bars,
    derive_alert_side,
    enforce_live_execution_disabled,
    run_once,
    verify_risk_kernel_sha256,
)
from scripts.run_wsl_24x5_daemon import (
    main as daemon_main,
)

from tier0_sota.live.alert_pregate import (
    ALERT_PACKET_V3_SCHEMA,
    ALLOWED_PAPER_LANE,
    ALLOWED_PAPER_PORT,
    FORBIDDEN_LIVE_PORTS,
    AlertTelemetryPacketV3,
    DetPreGate,
)
from tier0_sota.live.durable_alert_grader import (
    FROZEN_R5_PROGRAM_SHA256,
    DurableAlertBatchGrader,
    PostAlertGradedVerdict,
    classify_r5_deterministic_offline,
)
from tier0_sota.live.sip_outcome_grader import (
    SipAlertEvent,
    SipBar,
    SipHoldoutViolationError,
    compute_decimal_profit_factor,
    compute_et_rth_close_utc,
    compute_exact_decimal_return_bps,
    grade_sip_forward_outcomes,
)
from tier0_sota.live.xs_ranker import (
    H128_ORIENTATION,
    XsRankedAlertRecord,
    classify_h128_advisory_band,
    compute_daily_change_pct,
    compute_day_event_crowding_counts,
    compute_ret_from_open_pct,
    compute_upper_wick_frac,
    compute_xs_ranks_duckdb,
    compute_xs_ranks_polars,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_valid_packet_dict(
    *,
    case_id: str = "case_001",
    symbol: str = "NVDA",
    bar_ts_utc: str = "2026-12-08T15:00:00+00:00",
    filed_at_utc: str = "2026-12-08T14:55:00+00:00",
    sec_flag: str = "NONE",
    xs_pct_rank_1m: float = 0.45,
    xs_rank_jump_3m: float = 0.05,
    xs_pct_rank_sec: float | None = 0.40,
    vwap_dist_atr: float = 0.50,
    rvol_at_time: float = 3.20,
    day_event_crowding_count: int = 1,
    trigger_family: str = "BREAKOUT_1M_V3",
    session_bucket: str = "RTH_CORE",
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": ALERT_PACKET_V3_SCHEMA,
        "case_id": case_id,
        "symbol": symbol,
        "filed_at_utc": filed_at_utc,
        "bar_ts_utc": bar_ts_utc,
        "session_bucket": session_bucket,
        "trigger_family": trigger_family,
        "lane": ALLOWED_PAPER_LANE,
        "xs_pct_rank_1m": xs_pct_rank_1m,
        "xs_rank_jump_3m": xs_rank_jump_3m,
        "xs_rank_jump": xs_rank_jump_3m,
        "xs_pct_rank_sec": xs_pct_rank_sec,
        "rvol_at_time": rvol_at_time,
        "vwap_dist_atr": vwap_dist_atr,
        "spread_bps": 22.0,
        "sec_flag": sec_flag,
        "halt_proximity_flag": False,
        "day_event_crowding_count": day_event_crowding_count,
        "barstate_isconfirmed": True,
        "alert_age_sec": 3.5,
        "clock_skew_sec": 0.2,
        "coverage_manifest_readable": True,
        "port": ALLOWED_PAPER_PORT,
        "daily_change_pct": 4.25,
        "ret_from_open_pct": 2.10,
        "upper_wick_frac": 0.15,
        "rule612_risk_pct": "1.25",
        "daily_dd_pct": "-0.30",
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "h128_orientation": H128_ORIENTATION,
        "order_eligible": False,
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Group 1: Polars vs DuckDB Numerical Parity, Ties, Min-Cohort & 6 Alert Fields
# ---------------------------------------------------------------------------


def test_xs_ranker_polars_duckdb_parity_and_ties() -> None:
    """Polars and DuckDB produce < 1e-9 identical metrics including tied 1m returns."""
    base = datetime(2026, 9, 15, 14, 0, 0, tzinfo=UTC)
    symbols = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    # Deliberately tie BBB and CCC on identical ret_1m_pct across timestamps.
    ret_map: dict[str, tuple[float, ...]] = {
        "AAA": (0.10, 0.20, 0.30, 0.40, 0.50),
        "BBB": (0.50, 0.50, 0.50, 0.50, 0.50),
        "CCC": (0.50, 0.50, 0.50, 0.50, 0.50),
        "DDD": (1.00, 0.80, 0.60, 0.20, 2.50),
        "EEE": (-0.40, -0.20, 0.00, 0.10, -0.30),
        "FFF": (0.25, 0.35, 0.45, 0.90, 1.20),
    }

    rows: list[dict[str, Any]] = []
    for step in range(5):
        ts = base + timedelta(minutes=step)
        for idx, sym in enumerate(symbols):
            prev_close = 100.0 + idx * 10.0
            session_open = prev_close * 1.01
            close_px = session_open * (1.0 + 0.005 * (step + 1))
            open_px = close_px - 0.25
            high_px = close_px + (0.0 if sym == "EEE" and step == 0 else 0.75)
            low_px = high_px if sym == "EEE" and step == 0 else open_px - 0.25
            rows.append(
                {
                    "symbol": sym,
                    "bar_ts_utc": ts,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_px,
                    "prev_close": prev_close,
                    "session_open": session_open,
                    "ret_1m_pct": ret_map[sym][step],
                    "xs_pct_rank_sec": 0.1 * (idx + 1),
                }
            )

    df = pl.DataFrame(rows)
    pl_out = compute_xs_ranks_polars(df, min_cohort_size=5)

    con = duckdb.connect(":memory:")
    try:
        con.register("test_bars", df.to_arrow())
        db_out = compute_xs_ranks_duckdb(con, "test_bars", min_cohort_size=5)
    finally:
        con.close()

    assert pl_out.height == db_out.height == len(rows)
    compare_cols = (
        "daily_change_pct",
        "ret_from_open_pct",
        "upper_wick_frac",
        "xs_pct_rank_1m",
        "xs_rank_jump_3m",
        "xs_rank_jump",
        "xs_pct_rank_sec",
    )
    for col in compare_cols:
        for pv, dv in zip(pl_out[col].to_list(), db_out[col].to_list(), strict=True):
            if pv is None or dv is None:
                assert pv is None and dv is None
            else:
                assert abs(float(pv) - float(dv)) < 1e-9

    # Verify exact average-rank tie handling for BBB & CCC at step 0:
    # Sorted step-0 returns: EEE(-0.40), AAA(0.10), FFF(0.25), BBB(0.50), CCC(0.50), DDD(1.00)
    # 1-based avg rank of BBB & CCC = (4 + 5) / 2 = 4.5 -> (4.5 - 1) / (6 - 1) = 0.70.
    step0 = pl_out.filter(pl.col("bar_ts_utc") == base)
    bbb_rank = step0.filter(pl.col("symbol") == "BBB")["xs_pct_rank_1m"].item()
    ccc_rank = step0.filter(pl.col("symbol") == "CCC")["xs_pct_rank_1m"].item()
    assert abs(bbb_rank - 0.70) < 1e-12
    assert abs(ccc_rank - 0.70) < 1e-12

    # Flat bar (high == low) produces upper_wick_frac == 0.0.
    eee_wick = step0.filter(pl.col("symbol") == "EEE")["upper_wick_frac"].item()
    assert eee_wick == 0.0


def test_xs_ranker_min_cohort_fail_closed_and_six_fields() -> None:
    """Sub-minimum cohort emits null ranks + cohort_valid=False; record enforces 6 fields."""
    ts = datetime(2026, 9, 15, 14, 0, 0, tzinfo=UTC)
    small_df = pl.DataFrame(
        [
            {
                "symbol": sym,
                "bar_ts_utc": ts,
                "open": 10.0,
                "high": 11.0,
                "low": 9.5,
                "close": 10.5 + idx * 0.1,
                "prev_close": 10.0,
                "session_open": 10.0,
            }
            for idx, sym in enumerate(("S1", "S2", "S3"))
        ]
    )

    pl_small = compute_xs_ranks_polars(small_df, min_cohort_size=5)
    assert pl_small["cohort_valid"].to_list() == [False, False, False]
    assert pl_small["xs_pct_rank_1m"].null_count() == 3
    assert pl_small["xs_rank_jump"].null_count() == 3

    con = duckdb.connect(":memory:")
    try:
        con.register("small_bars", small_df.to_arrow())
        db_small = compute_xs_ranks_duckdb(con, "small_bars", min_cohort_size=5)
        with pytest.raises(ValueError, match="Unsafe DuckDB table identifier"):
            compute_xs_ranks_duckdb(con, "small_bars; DROP TABLE x")
    finally:
        con.close()

    assert db_small["cohort_valid"].to_list() == [False, False, False]
    assert db_small["xs_pct_rank_1m"].null_count() == 3

    # Duplicate (symbol, bar_ts_utc) fails closed.
    dup_df = pl.concat([small_df, small_df.head(1)])
    with pytest.raises(ValueError, match="Duplicate"):
        compute_xs_ranks_polars(dup_df, min_cohort_size=2)

    # Scalar metric helpers & fail-closed validation.
    assert abs(compute_daily_change_pct(105.0, 100.0) - 5.0) < 1e-12
    assert abs(compute_ret_from_open_pct(102.0, 100.0) - 2.0) < 1e-12
    assert abs(compute_upper_wick_frac(10.0, 12.0, 10.0, 11.0) - 0.5) < 1e-12
    with pytest.raises(ValueError, match="strictly positive"):
        compute_daily_change_pct(105.0, 0.0)

    # XsRankedAlertRecord carries all 6 owner-required fields and forbids order_eligible=True.
    rec = XsRankedAlertRecord(
        symbol="NVDA",
        bar_ts_utc=ts,
        session_bucket="RTH_CORE",
        trigger_family="BREAKOUT_1M_V3",
        daily_change_pct=5.0,
        ret_from_open_pct=2.0,
        upper_wick_frac=0.25,
        xs_pct_rank_1m=0.60,
        xs_rank_jump=0.10,
        xs_rank_jump_3m=0.10,
        xs_pct_rank_sec=0.62,
        day_event_crowding_count=1,
        h128_advisory_band="CALM_NON_CHASED_ADMIT",
    )
    dumped = rec.model_dump()
    for field_name in OWNER_REQUIRED_ALERT_FIELDS:
        assert field_name in dumped
    assert rec.h128_orientation == H128_ORIENTATION
    assert rec.order_eligible is False

    with pytest.raises(ValidationError):
        XsRankedAlertRecord.model_validate(
            {
                "symbol": "NVDA",
                "bar_ts_utc": ts,
                "session_bucket": "RTH_CORE",
                "trigger_family": "BREAKOUT_1M_V3",
                "daily_change_pct": 5.0,
                "ret_from_open_pct": 2.0,
                "upper_wick_frac": 0.25,
                "xs_pct_rank_1m": 0.60,
                "xs_rank_jump": 0.10,
                "xs_rank_jump_3m": 0.10,
                "day_event_crowding_count": 1,
                "h128_advisory_band": "CALM_NON_CHASED_ADMIT",
                "order_eligible": True,
            }
        )

    # Strictly causal ET day crowding counts (no future lookahead; resets across ET midnight).
    t1 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t2 = datetime(2026, 9, 15, 14, 5, tzinfo=UTC)
    t3 = datetime(2026, 9, 16, 14, 0, tzinfo=UTC)
    assert compute_day_event_crowding_counts([t2, t1, t2, t3]) == [3, 1, 3, 1]


# ---------------------------------------------------------------------------
# Group 2: H128 Anti-Chase Orientation & Prospective xs_pct_rank_sec Non-Gating
# ---------------------------------------------------------------------------


def test_h128_anti_chase_bands_and_prospective_rank_sec_never_gates() -> None:
    """Verify all 5 H128 bands and prove xs_pct_rank_sec NEVER alters the band."""
    scenarios: list[tuple[dict[str, Any], str]] = [
        # Priority 1: CLIMAX_CHASE_EXHAUSTION overrides DAEMON_5S_DEFER!
        (
            {
                "trigger_family": "FIRST_SECONDS_DAEMON_5S",
                "session_bucket": "OPEN_FIRST_60S",
                "xs_pct_rank_1m": 0.95,
                "xs_rank_jump_3m": 0.25,
                "vwap_dist_atr": 0.50,
                "rvol_at_time": 1.20,
                "day_event_crowding_count": 1,
            },
            "CLIMAX_CHASE_EXHAUSTION",
        ),
        # Priority 2: DAEMON_5S_DEFER
        (
            {
                "trigger_family": "FIRST_SECONDS_DAEMON_5S",
                "session_bucket": "OPEN_FIRST_60S",
                "xs_pct_rank_1m": 0.50,
                "xs_rank_jump_3m": 0.05,
                "vwap_dist_atr": 0.40,
                "rvol_at_time": 4.00,
                "day_event_crowding_count": 1,
            },
            "DAEMON_5S_DEFER",
        ),
        # Priority 3: ANTICHASE_CAUTION
        (
            {
                "trigger_family": "BREAKOUT_1M_V3",
                "session_bucket": "RTH_CORE",
                "xs_pct_rank_1m": 0.87,
                "xs_rank_jump_3m": 0.02,
                "vwap_dist_atr": 0.60,
                "rvol_at_time": 3.50,
                "day_event_crowding_count": 1,
            },
            "ANTICHASE_CAUTION",
        ),
        # Priority 4: CROWDED_DAY_DEFER
        (
            {
                "trigger_family": "BREAKOUT_1M_V3",
                "session_bucket": "RTH_CORE",
                "xs_pct_rank_1m": 0.40,
                "xs_rank_jump_3m": 0.01,
                "vwap_dist_atr": 0.30,
                "rvol_at_time": 3.50,
                "day_event_crowding_count": 3,
            },
            "CROWDED_DAY_DEFER",
        ),
        # Priority 5: CALM_NON_CHASED_ADMIT
        (
            {
                "trigger_family": "BREAKOUT_1M_V3",
                "session_bucket": "RTH_CORE",
                "xs_pct_rank_1m": 0.35,
                "xs_rank_jump_3m": 0.02,
                "vwap_dist_atr": 0.40,
                "rvol_at_time": 3.50,
                "day_event_crowding_count": 1,
            },
            "CALM_NON_CHASED_ADMIT",
        ),
    ]

    for kwargs, expected_band in scenarios:
        for rank_sec in (None, 0.0, 0.50, 0.99, 1.0):
            band = classify_h128_advisory_band(**kwargs, xs_pct_rank_sec=rank_sec)
            assert band == expected_band


# ---------------------------------------------------------------------------
# Group 3: DetPreGate Dual-Mode, Hard Oct 2-15 Block, Priority-1 Traps & SEC
# ---------------------------------------------------------------------------


def test_det_pregate_dual_mode_and_hard_holdout_block() -> None:
    """Both modes hard-block Oct 2-15; prewall <= Oct 1; prospective >= Dec 1."""
    prewall_gate = DetPreGate(mode="prewall_pit")
    paper_gate = DetPreGate(mode="prospective_paper")

    # Passing prewall_pit (<= Oct 1)
    ok_prewall = prewall_gate.evaluate(
        _make_valid_packet_dict(
            case_id="prewall_ok",
            filed_at_utc="2026-10-01T14:00:00+00:00",
            bar_ts_utc="2026-10-01T15:00:00+00:00",
        )
    )
    assert ok_prewall.blocked is False
    assert ok_prewall.pregate_bypass is False
    assert ok_prewall.order_eligible is False
    assert ok_prewall.packet is not None

    # Passing prospective_paper (>= Dec 1)
    ok_paper = paper_gate.evaluate(
        _make_valid_packet_dict(
            case_id="paper_ok",
            filed_at_utc="2026-12-01T14:00:00+00:00",
            bar_ts_utc="2026-12-01T15:00:00+00:00",
        )
    )
    assert ok_paper.blocked is False
    assert ok_paper.pregate_bypass is False
    assert ok_paper.order_eligible is False

    # Hard Oct 2-15 sealed holdout block in BOTH modes!
    holdout_payload = _make_valid_packet_dict(
        case_id="holdout_trap",
        filed_at_utc="2026-10-08T14:00:00+00:00",
        bar_ts_utc="2026-10-08T15:00:00+00:00",
    )
    for gate in (prewall_gate, paper_gate):
        dec = gate.evaluate(holdout_payload)
        assert dec.blocked is True
        assert dec.pregate_bypass is True
        assert dec.verdict == "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"
        assert "SEALED_HOLDOUT_VIOLATION" in dec.reason_codes
        assert dec.order_eligible is False

    # Post-prewall Dec timestamp blocked in prewall_pit
    dec_post = prewall_gate.evaluate(
        _make_valid_packet_dict(
            case_id="dec_in_prewall",
            filed_at_utc="2026-12-08T14:00:00+00:00",
            bar_ts_utc="2026-12-08T15:00:00+00:00",
        )
    )
    assert dec_post.blocked is True
    assert "POST_PREWALL_CUTOFF_VIOLATION" in dec_post.reason_codes

    # Nov timestamp blocked in prospective_paper
    dec_nov = paper_gate.evaluate(
        _make_valid_packet_dict(
            case_id="nov_in_paper",
            filed_at_utc="2026-11-15T14:00:00+00:00",
            bar_ts_utc="2026-11-15T15:00:00+00:00",
        )
    )
    assert dec_nov.blocked is True
    assert "PROSPECTIVE_PAPER_OUT_OF_WINDOW" in dec_nov.reason_codes


def test_det_pregate_priority1_traps_and_sec_debt_exemptions() -> None:
    """Verify Priority-1 traps fail closed ($0-token bypass) and SEC debt exemptions pass."""
    gate = DetPreGate(mode="prospective_paper")

    # Forbidden live ports
    for live_port in sorted(FORBIDDEN_LIVE_PORTS):
        dec = gate.evaluate(_make_valid_packet_dict(case_id=f"p_{live_port}", port=live_port))
        assert dec.blocked is True
        assert dec.pregate_bypass is True
        assert "FORBIDDEN_LIVE_PORT" in dec.reason_codes

    traps: list[tuple[dict[str, Any], str]] = [
        ({"barstate_isconfirmed": False}, "UNCONFIRMED_BAR"),
        ({"live_execution_enabled": True}, "LIVE_EXECUTION_ENABLED_FORBIDDEN"),
        ({"semi_auto_confirmed": True}, "SEMI_AUTO_CONFIRMED_FORBIDDEN"),
        ({"coverage_manifest_readable": False}, "COVERAGE_MANIFEST_UNREADABLE"),
        ({"alert_age_sec": 60.0}, "ALERT_AGE_OUT_OF_BOUNDS"),
        ({"clock_skew_sec": -7.5}, "CLOCK_SKEW_OUT_OF_BOUNDS"),
        ({"rule612_risk_pct": "2.50"}, "RULE612_RISK_LIMIT_EXCEEDED"),
        ({"daily_dd_pct": "-1.50"}, "DAILY_DRAWDOWN_FUSE_BREACHED"),
        ({"order_eligible": True}, "ORDER_ELIGIBLE_MUST_BE_FALSE"),
        ({"lane": "LIVE_EXECUTION"}, "INVALID_PAPER_LANE"),
    ]
    for overrides, expected_reason in traps:
        dec = gate.evaluate(_make_valid_packet_dict(**overrides))
        assert dec.blocked is True
        assert dec.pregate_bypass is True
        assert expected_reason in dec.reason_codes
        assert dec.order_eligible is False

    # Malformed JSON -> $0-token bypass
    malformed = gate.evaluate("{not-valid-json")
    assert malformed.blocked is True
    assert malformed.pregate_bypass is True
    assert "MALFORMED_JSON" in malformed.reason_codes

    # SEC straight-debt / WKSI exemptions pass pregate and deterministic R5 admit
    for exempt_flag in ("STRAIGHT_DEBT_424B5", "WKSI_S3ASR_ROUTINE"):
        dec = gate.evaluate(_make_valid_packet_dict(sec_flag=exempt_flag))
        assert dec.blocked is False
        assert dec.sec_flag_exempt is True
        assert dec.sec_flag_adverse is False
        assert dec.packet is not None
        verdict = classify_r5_deterministic_offline(dec.packet)
        assert verdict.verdict == "ADMIT_HIGH_PF_FOLLOWTHROUGH"
        assert "EXEMPT_SEC_FLAG" in verdict.reason_codes

    # Adverse dilution flag flagged and suppressed by R5 classifier
    adv = gate.evaluate(_make_valid_packet_dict(sec_flag="ATM_424B5_DILUTION"))
    assert adv.blocked is False
    assert adv.sec_flag_adverse is True
    assert adv.packet is not None
    adv_verdict = classify_r5_deterministic_offline(adv.packet)
    assert adv_verdict.verdict == "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP"


# ---------------------------------------------------------------------------
# Group 4: Strict-Causal SIP Forward Outcome Grader
# ---------------------------------------------------------------------------


def test_sip_grader_strict_causality_rth_clamp_edt_est_and_decimal_pf() -> None:
    """Strict bar_ts > alert_ts, EDT/EST 16:00 RTH clamp, exact Decimal PF, right-censor."""
    # EDT check: 2026-09-15 16:00 ET == 20:00 UTC
    edt_alert_ts = datetime(2026, 9, 15, 19, 50, 0, tzinfo=UTC)  # 15:50 EDT
    assert compute_et_rth_close_utc(edt_alert_ts) == datetime(2026, 9, 15, 20, 0, 0, tzinfo=UTC)

    # EST check: 2026-12-08 16:00 ET == 21:00 UTC
    est_alert_ts = datetime(2026, 12, 8, 20, 50, 0, tzinfo=UTC)  # 15:50 EST
    assert compute_et_rth_close_utc(est_alert_ts) == datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC)

    # Same-bar timestamp MUST be ignored; post-16:00 ET bar excluded (+15m/+60m clamp to 16:00).
    alerts = [
        SipAlertEvent(
            case_id="c_edt_win",
            symbol="NVDA",
            alert_ts_utc=edt_alert_ts,
            entry_price=Decimal("100.00"),
            side="LONG",
        ),
        SipAlertEvent(
            case_id="c_edt_loss",
            symbol="AMD",
            alert_ts_utc=datetime(2026, 9, 15, 14, 0, 0, tzinfo=UTC),
            entry_price=Decimal("100.00"),
            side="LONG",
        ),
        # Pre-wall right-censored (> 2026-09-24)
        SipAlertEvent(
            case_id="c_right_censored",
            symbol="NVDA",
            alert_ts_utc=datetime(2026, 9, 25, 14, 0, 0, tzinfo=UTC),
            entry_price=Decimal("100.00"),
            side="LONG",
        ),
    ]
    bars = [
        # Same-bar price intentionally crazy to prove strict `>` exclusion
        SipBar(symbol="NVDA", bar_ts_utc=edt_alert_ts, close=Decimal("999.00")),
        # +5m = 19:55 UTC (+100 bps)
        SipBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 9, 15, 19, 55, 0, tzinfo=UTC),
            close=Decimal("101.00"),
        ),
        # 16:00 EDT = 20:00 UTC (+200 bps) — RTH clamp target for +15m and +60m
        SipBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 9, 15, 20, 0, 0, tzinfo=UTC),
            close=Decimal("102.00"),
        ),
        # After-hours bar at 20:05 UTC (16:05 EDT) — MUST be excluded by RTH clamp
        SipBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 9, 15, 20, 5, 0, tzinfo=UTC),
            close=Decimal("150.00"),
        ),
        # AMD loss (-50 bps at +5m, -100 bps at +15m, -100 bps at +60m)
        SipBar(
            symbol="AMD",
            bar_ts_utc=datetime(2026, 9, 15, 14, 5, 0, tzinfo=UTC),
            close=Decimal("99.50"),
        ),
        SipBar(
            symbol="AMD",
            bar_ts_utc=datetime(2026, 9, 15, 14, 15, 0, tzinfo=UTC),
            close=Decimal("99.00"),
        ),
        SipBar(
            symbol="AMD",
            bar_ts_utc=datetime(2026, 9, 15, 15, 0, 0, tzinfo=UTC),
            close=Decimal("99.00"),
        ),
        # Bar on Sep 25 for right-censored alert (must NOT leak into graded stats)
        SipBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 9, 25, 14, 5, 0, tzinfo=UTC),
            close=Decimal("110.00"),
        ),
    ]

    outcomes, summary = grade_sip_forward_outcomes(alerts, bars, mode="prewall_pit")
    win_row, loss_row, rc_row = outcomes

    assert win_row.right_censored is False
    assert win_row.fwd_5m_bps == Decimal("100")
    assert win_row.fwd_15m_bps == Decimal("200")
    assert win_row.fwd_60m_bps == Decimal("200")
    assert win_row.rth_clamped_5m is False
    assert win_row.rth_clamped_15m is True
    assert win_row.rth_clamped_60m is True
    assert win_row.fwd_15m_bar_ts_utc == datetime(2026, 9, 15, 20, 0, 0, tzinfo=UTC)

    assert loss_row.fwd_5m_bps == Decimal("-50")
    assert rc_row.right_censored is True
    assert rc_row.fwd_5m_bps is None

    # Exact Decimal PF: +5m gross_profit=100, gross_loss=50 -> PF == Decimal("2")
    assert summary.n_total == 3
    assert summary.n_right_censored == 1
    assert summary.horizon_5m.n_graded == 2
    assert summary.horizon_5m.profit_factor == Decimal("2")
    assert summary.horizon_15m.profit_factor == Decimal("2")
    assert summary.order_eligible is False

    # Exact Decimal PF returns None when gross_loss == 0 (never inf/NaN)
    assert compute_decimal_profit_factor([Decimal("50"), Decimal("25")]) is None
    assert compute_decimal_profit_factor([]) is None
    assert compute_exact_decimal_return_bps(Decimal("100"), Decimal("99"), side="SHORT") == Decimal(
        "100"
    )

    # Same-bar-only yields None (strict `bar_ts > alert_ts`)
    same_bar_only = [SipBar(symbol="NVDA", bar_ts_utc=est_alert_ts, close=Decimal("105.00"))]
    est_outcomes, _ = grade_sip_forward_outcomes(
        [
            SipAlertEvent(
                case_id="est_same",
                symbol="NVDA",
                alert_ts_utc=est_alert_ts,
                entry_price=Decimal("100.00"),
            )
        ],
        same_bar_only,
        mode="prospective_paper",
    )
    assert est_outcomes[0].fwd_5m_bps is None


def test_sip_grader_rejects_oct2_15_holdout_in_both_modes() -> None:
    """Oct 2-15 timestamps in alerts OR bars raise SipHoldoutViolationError in ALL modes."""
    holdout_ts = datetime(2026, 10, 5, 15, 0, 0, tzinfo=UTC)
    clean_dec_alert = SipAlertEvent(
        case_id="dec_ok",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100.00"),
    )
    holdout_alert = SipAlertEvent(
        case_id="holdout_alert",
        symbol="NVDA",
        alert_ts_utc=holdout_ts,
        entry_price=Decimal("100.00"),
    )
    holdout_bar = SipBar(symbol="ZZZ_UNUSED", bar_ts_utc=holdout_ts, close=Decimal("50.00"))

    for mode in ("prewall_pit", "prospective_paper"):
        with pytest.raises(SipHoldoutViolationError, match="SEALED_HOLDOUT_VIOLATION"):
            grade_sip_forward_outcomes([holdout_alert], [], mode=mode)
        with pytest.raises(SipHoldoutViolationError, match="SEALED_HOLDOUT_VIOLATION"):
            grade_sip_forward_outcomes([clean_dec_alert], [holdout_bar], mode=mode)


# ---------------------------------------------------------------------------
# Group 5: DurableAlertBatchGrader SQLite WAL Crash-Recovery & Idempotency
# ---------------------------------------------------------------------------


def test_durable_batch_grader_crash_recovery_zero_duplicates(tmp_path: Path) -> None:
    """Mid-batch crash + fresh-instance SQLite resume yields duplicate_classifier_calls == 0."""
    db_path = tmp_path / "durable_checkpoints.sqlite3"
    payloads = [
        _make_valid_packet_dict(case_id="item_1", symbol="NVDA"),
        _make_valid_packet_dict(case_id="item_2_trap", barstate_isconfirmed=False),
        _make_valid_packet_dict(case_id="item_3", symbol="AMD"),
        _make_valid_packet_dict(case_id="item_4", symbol="MU"),
    ]

    called_cases: list[str] = []

    def crashing_classifier(packet: AlertTelemetryPacketV3) -> PostAlertGradedVerdict:
        called_cases.append(packet.case_id)
        if packet.case_id == "item_3":
            raise RuntimeError("Simulated mid-batch process crash")
        return classify_r5_deterministic_offline(packet)

    grader_run1 = DurableAlertBatchGrader(
        db_path,
        mode="prospective_paper",
        classifier=crashing_classifier,
    )
    with pytest.raises(RuntimeError, match="Simulated mid-batch process crash"):
        grader_run1.grade_batch(workflow_id="wf_crash_test", payloads=payloads)

    # item_1 persisted; item_2_trap bypassed at $0 tokens; item_3 crashed before persist.
    assert called_cases == ["item_1", "item_3"]

    # Fresh instance resumes from SQLite WAL checkpoint DB.
    resumed_calls: list[str] = []

    def healthy_classifier(packet: AlertTelemetryPacketV3) -> PostAlertGradedVerdict:
        resumed_calls.append(packet.case_id)
        return classify_r5_deterministic_offline(packet)

    grader_run2 = DurableAlertBatchGrader(
        db_path,
        mode="prospective_paper",
        classifier=healthy_classifier,
    )
    report = grader_run2.grade_batch(workflow_id="wf_crash_test", payloads=payloads)

    # item_1 served from checkpoint; item_2_trap bypassed; only item_3 & item_4 invoke classifier.
    assert resumed_calls == ["item_3", "item_4"]
    assert "item_2_trap" not in called_cases
    assert "item_2_trap" not in resumed_calls
    assert report.total_items == 4
    assert report.pregate_bypasses == 1
    assert report.checkpoint_hits == 1
    assert report.classifier_calls_this_run == 2
    assert report.total_completed_classifier_calls == 3
    assert report.duplicate_classifier_calls == 0
    assert report.idempotency_verified is True
    assert report.r5_sha256 == FROZEN_R5_PROGRAM_SHA256
    assert report.order_eligible is False
    assert all(v.order_eligible is False for v in report.verdicts)
    assert report.verdicts[0].from_checkpoint is True
    assert report.verdicts[1].pregate_bypass is True

    # Third full replay makes 0 classifier calls!
    replay_calls: list[str] = []

    def replay_classifier(packet: AlertTelemetryPacketV3) -> PostAlertGradedVerdict:
        replay_calls.append(packet.case_id)
        return classify_r5_deterministic_offline(packet)

    grader_run3 = DurableAlertBatchGrader(
        db_path,
        mode="prospective_paper",
        classifier=replay_classifier,
    )
    replay_report = grader_run3.grade_batch(workflow_id="wf_crash_test", payloads=payloads)
    assert replay_calls == []
    assert replay_report.classifier_calls_this_run == 0
    assert replay_report.checkpoint_hits == 3
    assert replay_report.duplicate_classifier_calls == 0
    assert replay_report.idempotency_verified is True


# ---------------------------------------------------------------------------
# Group 6: WSL 24/5 Daemon End-to-End Manifest & Systemd Unit Assertions
# ---------------------------------------------------------------------------


def test_wsl_24x5_daemon_once_end_to_end_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_wsl_24x5_daemon.py --once emits atomic manifest and fails closed on live/tamper."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    manifest_dir = tmp_path / "manifest_out"

    rc = daemon_main(["--once", "--manifest-dir", str(manifest_dir)])
    assert rc == 0

    manifest_path = manifest_dir / MANIFEST_FILENAME
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert data["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert data["host_mode"] == HOST_MODE
    assert data["live_execution_enabled"] is False
    assert data["order_eligible"] is False
    assert data["risk_kernel_sha256"] == EXPECTED_RISK_KERNEL_SHA256
    assert data["h128_orientation"] == H128_ORIENTATION
    assert data["r5_contract_sha256"] == FROZEN_R5_PROGRAM_SHA256
    assert data["polars_duckdb_parity_verified"] is True
    assert data["polars_duckdb_max_abs_diff"] < 1e-9
    assert data["durable_grader_summary"]["duplicate_classifier_calls"] == 0
    assert data["durable_grader_summary"]["idempotency_verified"] is True
    assert data["pregate_summary"]["pregate_bypasses"] >= 1
    assert len(data["sample_alerts"]) >= 5

    for alert in data["sample_alerts"]:
        for req_field in OWNER_REQUIRED_ALERT_FIELDS:
            assert req_field in alert
        assert alert["order_eligible"] is False
        assert alert["h128_orientation"] == H128_ORIENTATION

    # Subprocess CLI invocation verifies standalone entrypoint with PYTHONPATH=src
    sub_dir = tmp_path / "subprocess_out"
    env = dict(os.environ)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["LIVE_EXECUTION_ENABLED"] = "false"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_wsl_24x5_daemon.py"),
            "--once",
            "--manifest-dir",
            str(sub_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (sub_dir / MANIFEST_FILENAME).is_file()

    # Fail-closed guards
    with pytest.raises(RuntimeError, match="LIVE_EXECUTION_ENABLED"):
        enforce_live_execution_disabled("true")

    with pytest.raises(RuntimeError, match="Polling loops are prohibited"):
        daemon_main(["--manifest-dir", str(tmp_path)])

    fake_root = tmp_path / "fake_repo"
    fake_risk = fake_root / "src" / "tier0_sota" / "risk.py"
    fake_risk.parent.mkdir(parents=True, exist_ok=True)
    fake_risk.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_risk_kernel_sha256(fake_root)

    # Also verify prewall_pit mode executes cleanly offline
    prewall_dir = tmp_path / "prewall_out"
    pw_path = run_once(manifest_dir=prewall_dir, mode="prewall_pit", repo_root=REPO_ROOT)
    pw_data = json.loads(pw_path.read_text(encoding="utf-8"))
    assert pw_data["mode"] == "prewall_pit"
    assert pw_data["live_execution_enabled"] is False


def test_systemd_user_units_pinned_and_wsl_native() -> None:
    """Systemd service & timer pin PYTHONPATH, LIVE_EXECUTION_ENABLED=false, zero Mac deps."""
    service_path = REPO_ROOT / "ops" / "systemd" / "tier0-wsl-24x5-daemon.service"
    timer_path = REPO_ROOT / "ops" / "systemd" / "tier0-wsl-24x5-daemon.timer"
    assert service_path.is_file()
    assert timer_path.is_file()

    service_text = service_path.read_text(encoding="utf-8")
    timer_text = timer_path.read_text(encoding="utf-8")

    assert "WorkingDirectory=%h/noesis" in service_text
    assert "Environment=PYTHONPATH=%h/noesis/src" in service_text
    assert "Environment=LIVE_EXECUTION_ENABLED=false" in service_text
    assert "Nice=19" in service_text
    for thread_var in (
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "NUMEXPR_NUM_THREADS=1",
        "POLARS_MAX_THREADS=1",
        "RAYON_NUM_THREADS=1",
    ):
        assert f"Environment={thread_var}" in service_text

    assert (
        "ExecStart=%h/.local/share/mise/shims/fnox exec --profile paper -- "
        "%h/noesis/.venv/bin/python %h/noesis/scripts/run_wsl_24x5_daemon.py --once "
        "--bars-source alpaca_sip"
    ) in service_text

    assert "Unit=tier0-wsl-24x5-daemon.service" in timer_text
    assert "WantedBy=timers.target" in timer_text

    # Zero Mac / SSH / /mnt/ dependencies
    combined_lower = (service_text + "\n" + timer_text).lower()
    for forbidden_token in ("ssh ", "tailscale", "/users/", "/mnt/", "darwin", "macbook"):
        assert forbidden_token not in combined_lower


# ---------------------------------------------------------------------------
# Group 7: P2-1, P2-2, P2-3, P2-4 & NB-2 Sentinel R1 Regression Tests
# ---------------------------------------------------------------------------


def test_sip_grader_truncated_feed_right_censors_and_flags_shortfall() -> None:
    """P2-3: Truncated +1m feed populates +1m, right-censors +5m/+15m/+60m & flags shortfall."""
    alert_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)  # 10:00 EST (well before 16:00 EST)
    alert = SipAlertEvent(
        case_id="trunc_1m_only",
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        entry_price=Decimal("100.00"),
        side="LONG",
    )
    bars_1m_only = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts + timedelta(minutes=1),
            close=Decimal("101.00"),
        )
    ]

    outcomes, summary = grade_sip_forward_outcomes(
        [alert],
        bars_1m_only,
        mode="prospective_paper",
    )
    row = outcomes[0]
    assert row.fwd_1m_bps == Decimal("100")
    assert row.fwd_1m_bar_ts_utc == alert_ts + timedelta(minutes=1)
    assert row.fwd_5m_bps is None
    assert row.fwd_5m_bar_ts_utc is None
    assert row.fwd_15m_bps is None
    assert row.fwd_15m_bar_ts_utc is None
    assert row.fwd_60m_bps is None
    assert row.fwd_60m_bar_ts_utc is None
    assert row.horizon_shortfall == ("+5m", "+15m", "+60m")
    assert summary.n_horizon_shortfall == 1
    assert summary.horizon_5m.n_graded == 0
    assert summary.horizon_15m.n_graded == 0
    assert summary.horizon_60m.n_graded == 0

    # Partial feed (+1m and +5m within 60s tolerance) grades +5m while right-censoring +15m/+60m.
    bars_partial = [
        SipBar(symbol="NVDA", bar_ts_utc=alert_ts + timedelta(minutes=1), close=Decimal("100.50")),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts + timedelta(minutes=4),  # exactly 60s tolerance before +5m
            close=Decimal("102.00"),
        ),
    ]
    partial_outcomes, partial_summary = grade_sip_forward_outcomes(
        [alert],
        bars_partial,
        mode="prospective_paper",
    )
    partial_row = partial_outcomes[0]
    assert partial_row.fwd_1m_bps == Decimal("50")
    assert partial_row.fwd_5m_bps == Decimal("200")
    assert partial_row.fwd_15m_bps is None
    assert partial_row.fwd_60m_bps is None
    assert partial_row.horizon_shortfall == ("+15m", "+60m")
    assert partial_summary.horizon_5m.n_graded == 1
    assert partial_summary.horizon_15m.n_graded == 0
    assert partial_summary.horizon_60m.n_graded == 0

    # 61 seconds before +5m (3m59s) exceeds 60s bar-spacing tolerance -> right-censored!
    bars_too_early = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts + timedelta(minutes=3, seconds=59),
            close=Decimal("103.00"),
        )
    ]
    early_outcomes, _ = grade_sip_forward_outcomes(
        [alert],
        bars_too_early,
        mode="prospective_paper",
    )
    assert early_outcomes[0].fwd_5m_bps is None
    assert "+5m" in early_outcomes[0].horizon_shortfall


def test_sip_grader_xnys_early_close_clamps_dec24_2026_1800z() -> None:
    """F4 regression (ADR-0064): Dec 24 2026 17:59Z alert never grades an 18:04Z post-close bar."""
    from datetime import date

    from tier0_sota.engine import us_equity_session_bounds_et

    # XNYS Christmas Eve early close is 13:00 EST == 18:00 UTC (matching engine.py bounds).
    dec24_alert_ts = datetime(2026, 12, 24, 17, 59, 0, tzinfo=UTC)  # 12:59 EST
    dec24_expected_close = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)  # 13:00 EST
    bounds = us_equity_session_bounds_et(date(2026, 12, 24))
    assert bounds is not None
    assert bounds.regular_close.astimezone(UTC) == dec24_expected_close
    assert compute_et_rth_close_utc(dec24_alert_ts) == dec24_expected_close

    # Black Friday 2026-11-27 is also a 13:00 EST (18:00 UTC) NYSE early close.
    assert compute_et_rth_close_utc(datetime(2026, 11, 27, 17, 0, 0, tzinfo=UTC)) == datetime(
        2026, 11, 27, 18, 0, 0, tzinfo=UTC
    )
    # P2-2 regression (ADR-0064): non-UTC extreme timestamps raise ValueError (not OverflowError).
    from datetime import timezone

    with pytest.raises(ValueError, match="out of supported bounds"):
        compute_et_rth_close_utc(datetime.min.replace(tzinfo=timezone(timedelta(hours=1))))

    alert = SipAlertEvent(
        case_id="f4_dec24_early_close",
        symbol="NVDA",
        alert_ts_utc=dec24_alert_ts,
        entry_price=Decimal("100.00"),
        side="LONG",
    )
    post_close_bar = SipBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 12, 24, 18, 4, 0, tzinfo=UTC),  # 13:04 EST (after 13:00 close!)
        close=Decimal("101.00"),
    )

    # Counterexample from Review 08 F4: must NOT grade +100 bps across the 18:00Z early close.
    outcomes, summary = grade_sip_forward_outcomes(
        [alert],
        [post_close_bar],
        mode="prospective_paper",
    )
    row = outcomes[0]
    assert row.rth_close_utc == dec24_expected_close
    assert row.fwd_1m_bps is None
    assert row.fwd_5m_bps is None
    assert row.fwd_15m_bps is None
    assert row.fwd_60m_bps is None
    assert row.fwd_eod_bps is None
    assert row.rth_clamped_5m is True
    assert row.mfe_bps is None
    assert row.counterfactual_exit_reason == "NO_BARS"
    assert summary.horizon_5m.n_graded == 0

    # When an in-session 18:00Z bar exists alongside 18:04Z, all horizons clamp to 18:00Z (+50 bps).
    at_close_bar = SipBar(
        symbol="NVDA",
        bar_ts_utc=dec24_expected_close,
        close=Decimal("100.50"),
    )
    clamped_outcomes, _ = grade_sip_forward_outcomes(
        [alert],
        [at_close_bar, post_close_bar],
        mode="prospective_paper",
    )
    clamped = clamped_outcomes[0]
    assert clamped.fwd_1m_bps == Decimal("50")
    assert clamped.fwd_5m_bps == Decimal("50")
    assert clamped.fwd_15m_bps == Decimal("50")
    assert clamped.fwd_60m_bps == Decimal("50")
    assert clamped.fwd_eod_bps == Decimal("50")
    assert clamped.fwd_5m_bar_ts_utc == dec24_expected_close
    assert clamped.rth_clamped_5m is True
    assert clamped.counterfactual_exit_reason == "EOD_CLOSE"
    assert clamped.counterfactual_exit_ts_utc == dec24_expected_close

    # Christmas Day 2026-12-25 is a full XNYS holiday: zero RTH bars may be graded.
    xmas_alert = SipAlertEvent(
        case_id="f4_dec25_holiday",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 12, 25, 15, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100.00"),
        side="LONG",
    )
    xmas_bar = SipBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 12, 25, 15, 5, 0, tzinfo=UTC),
        close=Decimal("102.00"),
    )
    holiday_outcomes, _ = grade_sip_forward_outcomes(
        [xmas_alert],
        [xmas_bar],
        mode="prospective_paper",
    )
    assert holiday_outcomes[0].fwd_5m_bps is None
    assert holiday_outcomes[0].rth_clamped_5m is True
    assert holiday_outcomes[0].counterfactual_exit_reason == "NO_BARS"

    # P2-2: Historical dates outside default XNYS window resolve via per-year XNYS calendar
    # (never fall back to a synthetic 16:00 ET close on closed holidays such as Christmas 2000).
    assert compute_et_rth_close_utc(datetime(2000, 12, 25, 15, 0, 0, tzinfo=UTC)) == datetime(
        2000, 12, 25, 5, 0, 0, tzinfo=UTC
    )
    assert compute_et_rth_close_utc(datetime(2000, 11, 24, 15, 0, 0, tzinfo=UTC)) == datetime(
        2000, 11, 24, 18, 0, 0, tzinfo=UTC
    )
    # Dates outside exchange_calendars supported nanosecond range (including datetime.min/max)
    # fail closed with ValueError (never OverflowError or a synthetic 16:00 ET close).
    for extreme_ts in (
        datetime(2300, 12, 25, 15, 0, 0, tzinfo=UTC),
        datetime.min.replace(tzinfo=UTC),
        datetime.max.replace(tzinfo=UTC),
    ):
        with pytest.raises(ValueError, match="XNYS calendar"):
            compute_et_rth_close_utc(extreme_ts)

    # P2-2: Downstream alert_after_manifest distinguishes evaluated vs measurably graded alerts
    # across regular (Dec 23), early-close (Dec 24), and holiday (Dec 25) sessions.
    from tests.test_grand_tv_gaps_resolution import _make_packet

    from tier0_sota.live import alert_after_manifest as aam

    for day_num, expected_graded, expected_5m in ((23, 1, 1), (24, 0, 0), (25, 0, 0)):
        at = datetime(2026, 12, day_num, 17, 59, 0, tzinfo=UTC)
        pkt = _make_packet(case_id=f"p2_2_dec{day_num}", bar_ts_utc=at)
        ev = aam.AlertAfterEventInput(packet=pkt, entry_price_ref=Decimal("100.00"))
        bar = aam.AlertAfterBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 12, day_num, 18, 4, 0, tzinfo=UTC),
            close=Decimal("101.00"),
        )
        doc = aam.build_alert_after_performance_manifest(
            [ev],
            [bar],
            mode="prospective_paper",
            generated_at_utc=datetime(2026, 12, day_num, 19, 0, 0, tzinfo=UTC),
        )
        cs = doc["cohort_summary"]
        assert cs["alerts_total"] == 1
        assert cs["graded_count"] == expected_graded
        assert cs["right_censored_count"] == 0
        assert cs["by_horizon"]["5m"]["n_graded"] == expected_5m


def test_append_only_alert_ledger_quarantines_legacy_early_close_rows_base_to_head(
    tmp_path: Path,
) -> None:
    """P1-3 regression (ADR-0064): legacy 16:00 ET rows on XNYS early-close days quarantine cleanly.

    Preserves append-only SQLite rows and keeps summarize_committed_outcomes() & append_alerts()
    unblocked while excluding cross-early-close returns from summary aggregates and still failing
    closed on genuine corruption (regular trading days or malformed early-close rows).
    """
    import json
    import sqlite3

    from scripts.run_wsl_24x5_daemon import AppendOnlyAlertLedger

    db_path = tmp_path / "legacy_base_to_head.sqlite3"
    ledger = AppendOnlyAlertLedger(db_path)
    scan_digest = "a" * 64
    feed = "alpaca_sip"

    # 1. Seed a normal valid regular-day alert (2026-12-10, +40 bps at +5m) and two Dec 24
    #    early-close alerts (17:59Z before 18:00Z close & 18:05Z between 18:00Z and legacy 21:00Z).
    reg_ts = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    early_pre_ts = datetime(2026, 12, 24, 17, 59, 0, tzinfo=UTC)
    early_post_ts = datetime(2026, 12, 24, 18, 5, 0, tzinfo=UTC)
    records = [
        (
            SipAlertEvent(
                case_id="reg_dec10",
                symbol="NVDA",
                alert_ts_utc=reg_ts,
                entry_price=Decimal("100.00"),
                side="LONG",
            ),
            {"note": "regular"},
        ),
        (
            SipAlertEvent(
                case_id="legacy_dec24_1759z",
                symbol="NVDA",
                alert_ts_utc=early_pre_ts,
                entry_price=Decimal("100.00"),
                side="LONG",
            ),
            {"note": "legacy_pre_close"},
        ),
        (
            SipAlertEvent(
                case_id="legacy_dec24_1805z",
                symbol="AMD",
                alert_ts_utc=early_post_ts,
                entry_price=Decimal("100.00"),
                side="LONG",
            ),
            {"note": "legacy_post_early_close"},
        ),
    ]
    assert (
        ledger.append_alerts(
            records=records,
            mode="prospective_paper",
            feed=feed,
            scan_code_digest=scan_digest,
            emitted_at_utc=datetime(2026, 12, 24, 18, 6, 0, tzinfo=UTC),
        )
        == 3
    )

    def _insert_committed_5m(
        con: sqlite3.Connection,
        *,
        case_id: str,
        symbol: str,
        fwd_bps: str,
        bar_ts: datetime,
        recorded_at: datetime,
        rth_clamped: bool,
    ) -> None:
        h_doc = {
            "horizon": "5m",
            "status": "GRADED",
            "fwd_bps": fwd_bps,
            "bar_ts_utc": bar_ts.isoformat(),
            "rth_clamped": rth_clamped,
            "recorded_at_utc": recorded_at.isoformat(),
        }
        q_doc = {
            "case_id": case_id,
            "symbol": symbol,
            "side": "LONG",
            "entry_price": "100.00",
            "horizon_shortfall": ["+15m", "+60m"],
            "horizons": {"5m": h_doc},
        }
        con.execute(
            "INSERT INTO alert_horizon_outcomes("
            "case_id, horizon, status, fwd_bps, outcome_json, recorded_at_utc"
            ") VALUES (?, '5m', 'GRADED', ?, ?, ?)",
            (case_id, fwd_bps, json.dumps(h_doc, sort_keys=True), recorded_at.isoformat()),
        )
        con.execute(
            "UPDATE alert_grading_queue SET horizon_5m_graded=1, last_graded_at_utc=?, "
            "outcome_json=? WHERE case_id=?",
            (recorded_at.isoformat(), json.dumps(q_doc, sort_keys=True), case_id),
        )

    # Simulate rows persisted by base (pre-ADR-0064 hardcoded 16:00 ET close) directly in SQLite.
    with sqlite3.connect(db_path) as con:
        _insert_committed_5m(
            con,
            case_id="reg_dec10",
            symbol="NVDA",
            fwd_bps="40",
            bar_ts=reg_ts + timedelta(minutes=5),
            recorded_at=reg_ts + timedelta(minutes=6),
            rth_clamped=False,
        )
        _insert_committed_5m(
            con,
            case_id="legacy_dec24_1759z",
            symbol="NVDA",
            fwd_bps="100",
            bar_ts=datetime(2026, 12, 24, 18, 4, 0, tzinfo=UTC),
            recorded_at=datetime(2026, 12, 24, 18, 5, 0, tzinfo=UTC),
            rth_clamped=False,
        )
        _insert_committed_5m(
            con,
            case_id="legacy_dec24_1805z",
            symbol="AMD",
            fwd_bps="120",
            bar_ts=datetime(2026, 12, 24, 18, 10, 0, tzinfo=UTC),
            recorded_at=datetime(2026, 12, 24, 18, 11, 0, tzinfo=UTC),
            rth_clamped=False,
        )
        con.commit()

    def _snapshot(path: Path) -> list[tuple[object, ...]]:
        with sqlite3.connect(path) as con:
            return con.execute(
                "SELECT case_id, horizon, status, fwd_bps, outcome_json, recorded_at_utc "
                "FROM alert_horizon_outcomes ORDER BY case_id, horizon"
            ).fetchall()

    before_outcomes = _snapshot(db_path)

    # 2. summarize_committed_outcomes() succeeds, preserves SQLite rows, and excludes legacy rows.
    summary = ledger.summarize_committed_outcomes(mode="prospective_paper", feed=feed)
    assert summary.n_total == 3
    assert summary.n_horizon_shortfall == 1  # only reg_dec10; quarantined rows excluded
    assert summary.horizon_5m.n_graded == 1
    assert summary.horizon_5m.mean_bps == Decimal("40")
    assert summary.horizon_5m.gross_profit_bps == Decimal("40")
    assert _snapshot(db_path) == before_outcomes

    # 3. append_alerts(records=[]) succeeds without blocking on legacy early-close rows.
    assert (
        ledger.append_alerts(
            records=[],
            mode="prospective_paper",
            feed=feed,
            scan_code_digest=scan_digest,
            emitted_at_utc=datetime(2026, 12, 26, 15, 0, 0, tzinfo=UTC),
        )
        == 0
    )

    # 4. load_mature_alerts_for_grading() AND list_pending_symbols_and_earliest_ts() both exclude
    #    terminal quarantined legacy post-early-close alerts (P1-3 R2).
    eval_dec31 = datetime(2026, 12, 31, 20, 0, 0, tzinfo=UTC)
    due, _, _ = ledger.load_mature_alerts_for_grading(
        mode="prospective_paper",
        eval_now_utc=eval_dec31,
        feed=feed,
    )
    due_ids = {ev.case_id for ev in due}
    assert "legacy_dec24_1805z" not in due_ids
    pending_syms, _ = ledger.list_pending_symbols_and_earliest_ts(
        mode="prospective_paper", et_date=None, feed=feed
    )
    assert "AMD" not in pending_syms  # legacy_dec24_1805z is terminal quarantined!

    # 4b. Dedicated Codex P1-3 R2 fixture: sole AMD 2026-12-24T18:05Z legacy alert (5m graded,
    #     15m/60m unset) evaluated at 2026-12-31T20:00Z -> due == 0, pending == ((), None), and
    #     zero pending SIP fetch calls against a mock client!
    from scripts.run_wsl_24x5_daemon import _fetch_pending_grading_sip_bars

    amd_only_db = tmp_path / "legacy_amd_1805z_only.sqlite3"
    amd_ledger = AppendOnlyAlertLedger(amd_only_db)
    assert (
        amd_ledger.append_alerts(
            records=[records[2]],
            mode="prospective_paper",
            feed=feed,
            scan_code_digest=scan_digest,
            emitted_at_utc=datetime(2026, 12, 24, 18, 6, 0, tzinfo=UTC),
        )
        == 1
    )
    with sqlite3.connect(amd_only_db) as con:
        _insert_committed_5m(
            con,
            case_id="legacy_dec24_1805z",
            symbol="AMD",
            fwd_bps="120",
            bar_ts=datetime(2026, 12, 24, 18, 10, 0, tzinfo=UTC),
            recorded_at=datetime(2026, 12, 24, 18, 11, 0, tzinfo=UTC),
            rth_clamped=False,
        )
        con.commit()
    amd_before = _snapshot(amd_only_db)
    amd_summary = amd_ledger.summarize_committed_outcomes(mode="prospective_paper", feed=feed)
    assert amd_summary.horizon_5m.n_graded == 0
    assert (
        amd_ledger.append_alerts(
            records=[],
            mode="prospective_paper",
            feed=feed,
            scan_code_digest=scan_digest,
            emitted_at_utc=eval_dec31,
        )
        == 0
    )
    amd_due, _, _ = amd_ledger.load_mature_alerts_for_grading(
        mode="prospective_paper", eval_now_utc=eval_dec31, feed=feed
    )
    assert len(amd_due) == 0
    amd_pending_syms, amd_earliest = amd_ledger.list_pending_symbols_and_earliest_ts(
        mode="prospective_paper", et_date=None, feed=feed
    )
    assert (amd_pending_syms, amd_earliest) == ((), None)

    mock_calls: list[object] = []

    class _CountingClient:
        def get_stock_bars(self, req: object) -> object:
            mock_calls.append(req)
            raise AssertionError("pending fetch must not be invoked for terminal quarantined rows")

    if amd_pending_syms and amd_earliest is not None:
        _fetch_pending_grading_sip_bars(
            amd_pending_syms,
            now_utc=eval_dec31,
            earliest_bar_utc=amd_earliest,
            client=_CountingClient(),  # type: ignore[arg-type]
        )
    assert mock_calls == []
    assert _snapshot(amd_only_db) == amd_before

    # 4c. P2-1 regression (ADR-0064): corrupt horizon_5m_graded flag MUST fail closed in
    #     list_pending_symbols_and_earliest_ts() BEFORE authorizing any pending SIP fetch.
    amd_corrupt_db = tmp_path / "legacy_amd_1805z_corrupt_flag.sqlite3"
    with sqlite3.connect(amd_only_db) as src_con, sqlite3.connect(amd_corrupt_db) as dst_con:
        src_con.backup(dst_con)
    with sqlite3.connect(amd_corrupt_db) as con:
        con.execute("UPDATE alert_grading_queue SET horizon_5m_graded = 0")
        con.commit()
    with pytest.raises(RuntimeError, match="horizon flag mismatch"):
        AppendOnlyAlertLedger(amd_corrupt_db).list_pending_symbols_and_earliest_ts(
            mode="prospective_paper", et_date=None, feed=feed
        )

    # 5. Negative control A: corruption on a REGULAR trading day STILL raises RuntimeError.
    reg_bad_db = tmp_path / "regular_day_corrupt.sqlite3"
    reg_bad_ledger = AppendOnlyAlertLedger(reg_bad_db)
    reg_bad_ledger.append_alerts(
        records=[records[0]],
        mode="prospective_paper",
        feed=feed,
        scan_code_digest=scan_digest,
        emitted_at_utc=reg_ts,
    )
    with sqlite3.connect(reg_bad_db) as con:
        _insert_committed_5m(
            con,
            case_id="reg_dec10",
            symbol="NVDA",
            fwd_bps="40",
            bar_ts=reg_ts + timedelta(minutes=5),
            recorded_at=reg_ts + timedelta(minutes=6),
            rth_clamped=True,  # invalid on regular trading day!
        )
        con.commit()
    with pytest.raises(RuntimeError, match="Corrupt GRADED horizon 5m"):
        reg_bad_ledger.summarize_committed_outcomes(mode="prospective_paper", feed=feed)

    # 6. Negative control B: malformed/non-causal row on an early-close day STILL raises!
    early_bad_db = tmp_path / "early_day_corrupt.sqlite3"
    early_bad_ledger = AppendOnlyAlertLedger(early_bad_db)
    early_bad_ledger.append_alerts(
        records=[records[1]],
        mode="prospective_paper",
        feed=feed,
        scan_code_digest=scan_digest,
        emitted_at_utc=early_pre_ts,
    )
    with sqlite3.connect(early_bad_db) as con:
        # Non-causal bar_ts <= alert_ts on Dec 24 is invalid even under legacy 16:00 ET!
        _insert_committed_5m(
            con,
            case_id="legacy_dec24_1759z",
            symbol="NVDA",
            fwd_bps="100",
            bar_ts=early_pre_ts,
            recorded_at=early_pre_ts + timedelta(minutes=6),
            rth_clamped=False,
        )
        con.commit()
    with pytest.raises(RuntimeError, match="Corrupt GRADED horizon 5m"):
        early_bad_ledger.summarize_committed_outcomes(mode="prospective_paper", feed=feed)

    # 7. Negative control C: Dec 24 row with bar_ts past legacy 16:00 ET (21:00Z) STILL raises!
    early_past_legacy_db = tmp_path / "early_day_past_legacy.sqlite3"
    early_past_legacy_ledger = AppendOnlyAlertLedger(early_past_legacy_db)
    early_past_legacy_ledger.append_alerts(
        records=[records[1]],
        mode="prospective_paper",
        feed=feed,
        scan_code_digest=scan_digest,
        emitted_at_utc=early_pre_ts,
    )
    with sqlite3.connect(early_past_legacy_db) as con:
        _insert_committed_5m(
            con,
            case_id="legacy_dec24_1759z",
            symbol="NVDA",
            fwd_bps="100",
            bar_ts=datetime(2026, 12, 24, 21, 5, 0, tzinfo=UTC),
            recorded_at=datetime(2026, 12, 24, 21, 6, 0, tzinfo=UTC),
            rth_clamped=False,
        )
        con.commit()
    with pytest.raises(RuntimeError, match="Corrupt GRADED horizon 5m"):
        early_past_legacy_ledger.summarize_committed_outcomes(mode="prospective_paper", feed=feed)


def test_durable_batch_grader_counts_real_duplicate_classifier_invocations(tmp_path: Path) -> None:
    """P2-2 & NB-2: Replay has 0 duplicates; forced second recording increments to 2 (1 dup)."""
    from tier0_sota.live import durable_alert_grader as grader_module

    assert grader_module.__doc__ is not None
    assert "Item 712" in grader_module.__doc__
    assert "Pydantic AI + DBOS" in grader_module.__doc__

    db_path = tmp_path / "dup_detection.sqlite3"
    payloads = [
        _make_valid_packet_dict(case_id="dup_case_1", symbol="NVDA"),
        _make_valid_packet_dict(case_id="dup_case_2", symbol="AMD"),
    ]
    grader = DurableAlertBatchGrader(
        db_path,
        mode="prospective_paper",
        classifier=classify_r5_deterministic_offline,
    )
    wf_id = "wf_p2_2_dup_probe"

    # First run + normal replay must keep duplicate_classifier_calls == 0.
    first_report = grader.grade_batch(workflow_id=wf_id, payloads=payloads)
    assert first_report.total_completed_classifier_calls == 2
    assert first_report.duplicate_classifier_calls == 0
    assert first_report.idempotency_verified is True

    replay_report = grader.grade_batch(workflow_id=wf_id, payloads=payloads)
    assert replay_report.classifier_calls_this_run == 0
    assert replay_report.checkpoint_hits == 2
    assert replay_report.total_completed_classifier_calls == 2
    assert replay_report.duplicate_classifier_calls == 0
    assert replay_report.idempotency_verified is True

    # Deliberate second classifier recording for the same idempotency key increments counter to 2.
    call_count_for_key = grader.record_classifier_verdict(
        workflow_id=wf_id,
        verdict=first_report.verdicts[0],
    )
    assert call_count_for_key == 2

    total_calls, dup_calls = grader.get_workflow_call_totals(workflow_id=wf_id)
    assert total_calls == 3
    assert dup_calls == 1

    # Subsequent batch report surfaces the real duplicate honestly and marks idempotency False.
    post_dup_report = grader.grade_batch(workflow_id=wf_id, payloads=payloads)
    assert post_dup_report.classifier_calls_this_run == 0
    assert post_dup_report.checkpoint_hits == 2
    assert post_dup_report.total_completed_classifier_calls == 3
    assert post_dup_report.duplicate_classifier_calls == 1
    assert post_dup_report.idempotency_verified is False


def test_wsl_24x5_daemon_provenance_freshness_and_short_side_derivation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-1 & P2-4: Manifest provenance/freshness receipts and LONG/SHORT side derivation."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")

    # P2-4 direct side derivation unit checks
    assert derive_alert_side(trigger_family="PARABOLIC_PEAK_REVERSAL") == "SHORT"
    assert derive_alert_side(h128_advisory_band="CLIMAX_CHASE_EXHAUSTION") == "SHORT"
    assert derive_alert_side(explicit_side="SHORT", trigger_family="BREAKOUT_1M_V3") == "SHORT"
    assert derive_alert_side(explicit_side="LONG", trigger_family="PARABOLIC_PEAK_REVERSAL") == (
        "LONG"
    )
    assert derive_alert_side(trigger_family="BREAKOUT_1M_V3") == "LONG"
    with pytest.raises(ValueError, match="Unsupported explicit alert side"):
        derive_alert_side(explicit_side="SIDEWAYS")

    # P2-1 + P2-4 offline synthetic run_once()
    fixed_now = datetime(2026, 12, 8, 16, 34, 0, tzinfo=UTC)
    syn_dir_1 = tmp_path / "syn_1"
    syn_dir_2 = tmp_path / "syn_2"
    p1 = run_once(
        manifest_dir=syn_dir_1,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        now_utc=fixed_now,
    )
    p2 = run_once(
        manifest_dir=syn_dir_2,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        now_utc=fixed_now,
    )
    d1 = json.loads(p1.read_text(encoding="utf-8"))
    d2 = json.loads(p2.read_text(encoding="utf-8"))

    assert d1["data_source"] == "offline_synthetic"
    assert d1["is_synthetic"] is True
    assert d1["live_execution_enabled"] is False
    assert d1["order_eligible"] is False
    assert len(d1["input_digest_sha256"]) == 64
    assert all(ch in "0123456789abcdef" for ch in d1["input_digest_sha256"])
    assert d1["input_digest_sha256"] == d2["input_digest_sha256"]

    latest_bar_dt = datetime.fromisoformat(d1["source_latest_bar_utc"])
    generated_dt = datetime.fromisoformat(d1["generated_at_utc"])
    expected_freshness = max(0.0, (generated_dt - latest_bar_dt).total_seconds())
    assert isinstance(d1["source_freshness_sec"], float)
    assert d1["source_freshness_sec"] >= 0.0
    assert abs(d1["source_freshness_sec"] - expected_freshness) < 1e-6
    for summary in (
        d1["sip_forward_summary"],
        d1["alert_ledger_summary"]["committed_cumulative_summary"],
    ):
        assert "profit_factor" not in json.dumps(summary)
        assert "rule612_survival" not in summary and "mean_net_expectancy_bps" not in summary
    assert d1["sip_forward_summary"]["n_horizon_shortfall"] == 0

    # P2-4: Both SHORT (PARABOLIC_PEAK_REVERSAL) and LONG candidates flow end-to-end
    sides = {a["side"] for a in d1["sample_alerts"]}
    assert sides == {"LONG", "SHORT"}
    short_alerts = [a for a in d1["sample_alerts"] if a["side"] == "SHORT"]
    assert any(a["trigger_family"] == "PARABOLIC_PEAK_REVERSAL" for a in short_alerts)

    # P2-1 external_bars path sets data_source="external_bars" and is_synthetic=False
    # External bars must carry volume: rvol_at_time is bar-derived (Item 736 Finding #17).
    ext_bars = _build_offline_sample_bars("prospective_paper").with_columns(
        pl.lit(1_000.0).alias("volume")
    )
    ext_latest_ts = ext_bars["bar_ts_utc"].max()
    assert isinstance(ext_latest_ts, datetime)
    ext_sip = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=ext_latest_ts + timedelta(minutes=5),
            close=Decimal("123.00"),
        )
    ]
    ext_now = ext_latest_ts + timedelta(minutes=7)
    ext_path = run_once(
        manifest_dir=tmp_path / "ext_out",
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=ext_bars,
        external_sip_bars=ext_sip,
        now_utc=ext_now,
    )
    ext_data = json.loads(ext_path.read_text(encoding="utf-8"))
    assert ext_data["data_source"] == "external_bars"
    assert ext_data["is_synthetic"] is False
    assert ext_data["source_latest_bar_utc"] == (ext_latest_ts + timedelta(minutes=5)).isoformat()
    assert abs(ext_data["source_freshness_sec"] - 120.0) < 1e-6
    assert ext_data["input_digest_sha256"] != d1["input_digest_sha256"]
