"""Wave 1A regression & behavioral contract tests.

Covers live calibration pin isolation, directional side-quarantine + inverse routing,
24/5 daemon multi-tick checkpoints / real telemetry / per-symbol multi-horizon grading,
strict extra="forbid" H128 + DetPreGate projection & radar parity, and fail-closed
docker/systemd unit verification.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import os
import shlex
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest
from pydantic import ValidationError
from scripts.run_wsl_24x5_daemon import (
    DEFAULT_NMS_FALLBACK_SYMBOLS,
    EXPECTED_RISK_KERNEL_SHA256,
    AppendOnlyAlertLedger,
    build_daemon_case_id,
    build_daemon_workflow_id,
    derive_alert_side,
    fetch_alpaca_sip_nbbo_quotes,
    measure_alert_age_sec,
    measure_clock_skew_sec,
    resolve_advisory_symbols,
    resolve_pit_sec_flags,
    run_once,
)

from tier0_sota.live import (
    alert_pregate,
    compounding_feedback,
    execution,
    paper_farm,
    scanner,
)
from tier0_sota.live.sip_outcome_grader import SipAlertEvent, SipBar, grade_sip_forward_outcomes
from tier0_sota.live.xs_ranker import H128_ORIENTATION
from tier0_sota.terminal.manifest import build_terminal_generation_manifest
from tier0_sota.terminal.radar import (
    _load_movers_telemetry_index,
    build_linked_radar_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_calibration_pin(
    *,
    data_cutoff_date: str = "2026-10-01",
    fit_end_exclusive_utc: str = "2026-10-02T00:00:00+00:00",
    long_qualified: bool = True,
    short_qualified: bool = False,
) -> tuple[dict[str, Any], bytes, str]:
    cohorts: list[dict[str, Any]] = []
    idx = 0
    for sess in ("PREMARKET", "RTH_OPEN", "RTH_CORE", "RTH_CLOSE", "AFTERHOURS"):
        for tier in (
            "TIER_1_MEGA_FLAGSHIP_LIQUID",
            "TIER_2_MID_INSTITUTIONAL_LIQUID",
            "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
        ):
            idx += 1
            cohorts.append(
                {
                    "cohort_id": f"LONG_C{idx}",
                    "direction": "LONG",
                    "kind": "BREAKOUT",
                    "session": sess,
                    "quality_tier": tier,
                    "qualified": bool(long_qualified and idx == 1),
                }
            )
            cohorts.append(
                {
                    "cohort_id": f"SHORT_C{idx}",
                    "direction": "SHORT",
                    "kind": "BREAKOUT",
                    "session": sess,
                    "quality_tier": tier,
                    "qualified": bool(short_qualified and idx == 1),
                }
            )
    doc: dict[str, Any] = {
        "schema_version": "tier0.calibration-pin.v1",
        "evidence_id": "cal_pin_20261001_wave1a",
        "data_cutoff_date": data_cutoff_date,
        "fit_end_exclusive_utc": fit_end_exclusive_utc,
        "cohorts": cohorts,
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return doc, raw, hashlib.sha256(raw).hexdigest()


def _sample_nms_candidates(
    symbols: tuple[str, ...] = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA"),
    *,
    include_full_telemetry: bool = True,
    bar_ts_utc: str = "2026-12-08T15:29:00+00:00",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, sym in enumerate(symbols):
        px = 100.0 + idx * 10.0
        row: dict[str, Any] = {
            "symbol": sym,
            "exchange": "NASDAQ",
            "side": "BUY" if idx % 2 == 0 else "SELL",
            "price": px,
            "last_price": px,
            "open": px * 0.96,
            "high": px * 1.001 if idx % 2 == 0 else px * 1.04,
            "low": px * 0.955 if idx % 2 == 0 else px * 0.999,
            "vwap": px * 0.985 if idx % 2 == 0 else px * 1.015,
            "vwap_dist_pct": 1.5 if idx % 2 == 0 else -1.5,
            "mtf_mega_trend": True,
            "prev_close": px * 0.96,
            "daily_change_pct": 8.5 + idx * 0.6 if idx % 2 == 0 else -(8.5 + idx * 0.6),
            "dollar_vol": 250_000_000.0,
            "tod_rvol": 4.8 + idx * 0.2,
            "bar_vol_ratio": 3.5,
            "vol_zscore": 4.0,
            "natr_pct": 0.025,
            "vwap_dist_atr": 0.4 + idx * 0.1,
            "sec_flag": "NONE",
            "mtf_summary": {
                "mtf_alignment_score": 92.0 if idx % 2 == 0 else 8.0,
                "intervals_aligned_long": 5 if idx % 2 == 0 else 0,
                "intervals_aligned_short": 0 if idx % 2 == 0 else 5,
            },
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        }
        if include_full_telemetry:
            row.update(
                {
                    "ret_1m_pct": 0.25 + idx * 0.18,
                    "xs_rank_jump_3m": 0.08 + idx * 0.02,
                    "spread_bps": 4.0 + idx * 0.5,
                    "clock_skew_sec": 0.12,
                    "day_event_crowding_count": 1,
                    "bar_ts_utc": bar_ts_utc,
                    "barstate_isconfirmed": True,
                    "coverage_manifest_readable": True,
                    "sec_pit_safe": True,
                }
            )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Task 1: Live calibration pin propagation & strict <= 2026-10-15 isolation
# ---------------------------------------------------------------------------


def test_task1_live_calibration_pin_verified_prewall_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verified <=2026-10-15 pin clears abstain; tampering/lying fit_end/non-bool fail closed."""
    pin_doc, pin_bytes, pin_sha = _make_calibration_pin(
        data_cutoff_date="2026-10-01",
        fit_end_exclusive_utc="2026-10-02T00:00:00+00:00",
        long_qualified=True,
        short_qualified=False,
    )
    pin_path = tmp_path / "calibration_pin.json"
    pin_path.write_bytes(pin_bytes)

    cands = _sample_nms_candidates()
    live_as_of = "2026-12-08T15:30:00+00:00"

    # 1. Verified pre-wall pin by path + SHA-256 -> AVAILABLE (LONG open, SHORT abstained).
    gmr_ok = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_pin_path=pin_path,
        calibration_expected_sha256=pin_sha,
    )
    gate_ok = gmr_ok["calibration_gate"]
    assert gate_ok["status"] == "AVAILABLE"
    assert gate_ok["evidence_matches_pin"] is True
    assert gate_ok["abstain_by_side"] == {"LONG": False, "SHORT": True}
    assert gate_ok["qualified_by_side"] == {"LONG": True, "SHORT": False}

    # 2. Hermetic default: ambient env vars must NOT leak into direct calls (allow_env=False).
    monkeypatch.setenv(scanner.CALIBRATION_PIN_PATH_ENV, str(pin_path))
    monkeypatch.setenv(scanner.CALIBRATION_PIN_SHA256_ENV, pin_sha)
    gmr_hermetic = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
    )
    assert gmr_hermetic["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_hermetic["calibration_gate"]["reason"] == "CALIBRATION_EVIDENCE_NOT_SUPPLIED"

    # 3. Tampered SHA-256 or missing expected SHA-256 fails closed.
    gmr_tampered = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_pin_path=pin_path,
        calibration_expected_sha256="0" * 64,
    )
    assert gmr_tampered["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_tampered["calibration_gate"]["abstain_by_side"] == {"LONG": True, "SHORT": True}

    gmr_unpinned = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_pin_path=pin_path,
        calibration_expected_sha256=None,
    )
    assert gmr_unpinned["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_unpinned["calibration_gate"]["diagnostic"] == "CALIBRATION_PIN_SHA256_MISSING"

    # 4. Lying data_cutoff_date (<= 2026-10-15) with post-wall fit_end_exclusive_utc fails closed.
    _, lying_bytes, lying_sha = _make_calibration_pin(
        data_cutoff_date="2026-10-01",
        fit_end_exclusive_utc="2026-11-16T00:00:00+00:00",
        long_qualified=True,
        short_qualified=True,
    )
    gmr_lying = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_raw_bytes=lying_bytes,
        calibration_expected_sha256=lying_sha,
    )
    assert gmr_lying["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_lying["calibration_gate"]["diagnostic"] == "CALIBRATION_CUTOFF_FIT_END_INCONSISTENT"

    # 5. Post-wall cutoff rejected by default AND rejects non-bool string "false" (strict True).
    _, postwall_bytes, postwall_sha = _make_calibration_pin(
        data_cutoff_date="2026-11-15",
        fit_end_exclusive_utc="2026-11-16T00:00:00+00:00",
        long_qualified=True,
        short_qualified=True,
    )
    gmr_postwall_blocked = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_raw_bytes=postwall_bytes,
        calibration_expected_sha256=postwall_sha,
    )
    assert gmr_postwall_blocked["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_postwall_blocked["calibration_gate"]["diagnostic"] == "POST_PREWALL_CUTOFF_VIOLATION"

    gmr_str_false = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_raw_bytes=postwall_bytes,
        calibration_expected_sha256=postwall_sha,
        calibration_allow_rolling_postwall=cast(Any, "false"),
    )
    assert gmr_str_false["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_str_false["calibration_gate"]["diagnostic"] == "POST_PREWALL_CUTOFF_VIOLATION"

    # 6. Rolling post-wall allowed ONLY with strict bool True in Dec 2026+ (never in pre-wall).
    gmr_rolling_live = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_raw_bytes=postwall_bytes,
        calibration_expected_sha256=postwall_sha,
        calibration_allow_rolling_postwall=True,
    )
    assert gmr_rolling_live["calibration_gate"]["status"] == "AVAILABLE"
    assert gmr_rolling_live["calibration_gate"]["abstain_by_side"] == {
        "LONG": False,
        "SHORT": False,
    }

    # 7. Missing path & symlink path fail closed without following symlinks.
    gmr_missing = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_pin_path=tmp_path / "does_not_exist.json",
        calibration_expected_sha256=pin_sha,
    )
    assert gmr_missing["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_missing["calibration_gate"]["diagnostic"] == "CALIBRATION_PIN_FILE_MISSING"

    link_path = tmp_path / "pin_symlink.json"
    link_path.symlink_to(pin_path)
    gmr_symlink = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=live_as_of,
        scan_code_digest="a" * 64,
        calibration_pin_path=link_path,
        calibration_expected_sha256=pin_sha,
    )
    assert gmr_symlink["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_symlink["calibration_gate"]["diagnostic"] == "CALIBRATION_PIN_NOT_REGULAR_FILE"

    # 8. ExtremeMoverScanner.from_env + scan() forwards calibration_pin + H128 projection.
    monkeypatch.setenv("ALPACA_PA1_API_KEY", "PKTEST")
    monkeypatch.setenv("ALPACA_PA1_SECRET", "SKTEST")

    class _FakeScreener:
        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                gainers=[
                    SimpleNamespace(
                        symbol=s,
                        price=100.0 + i * 5.0,
                        percent_change=5.0 + i * 0.5,
                        change=5.0,
                    )
                    for i, s in enumerate(("NVDA", "AMD", "MU", "PLTR", "SMCI"))
                ],
                losers=[],
            )

        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(symbol="NVDA", volume=15_000_000.0, trade_count=40_000)
                ]
            )

    class _FakeTrading:
        def get_all_assets(self, _req: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    symbol=s,
                    tradable=True,
                    shortable=True,
                    easy_to_borrow=True,
                    exchange=SimpleNamespace(value="NASDAQ"),
                )
                for s in ("NVDA", "AMD", "MU", "PLTR", "SMCI")
            ]

    class _FakeData:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            t0 = datetime(2026, 12, 8, 15, 29, tzinfo=UTC)
            out: dict[str, Any] = {}
            for i, sym in enumerate(req.symbol_or_symbols):
                px = 100.0 + i * 5.0
                out[sym] = SimpleNamespace(
                    latest_trade=SimpleNamespace(price=px, timestamp=t0),
                    latest_quote=SimpleNamespace(
                        bid_price=px - 0.02, ask_price=px + 0.02, timestamp=t0
                    ),
                    daily_bar=SimpleNamespace(
                        open=px * 0.96,
                        high=px * 1.01,
                        low=px * 0.95,
                        close=px,
                        volume=5_000_000.0,
                        vwap=px * 0.98,
                        timestamp=t0,
                    ),
                    previous_daily_bar=SimpleNamespace(
                        timestamp=t0 - timedelta(days=1), close=px * 0.95
                    ),
                    minute_bar=SimpleNamespace(
                        open=px * 0.995,
                        high=px * 1.002,
                        low=px * 0.994,
                        close=px,
                        volume=120_000.0,
                        timestamp=t0,
                    ),
                )
            return out

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            base = datetime(2026, 12, 8, 15, 20, tzinfo=UTC)
            data: dict[str, list[Any]] = {}
            for i, sym in enumerate(req.symbol_or_symbols):
                bars = []
                for m in range(10):
                    p = 99.0 + i * 5.0 + m * 0.1
                    bars.append(
                        SimpleNamespace(
                            timestamp=base + timedelta(minutes=m),
                            open=p - 0.05,
                            high=p + 0.08,
                            low=p - 0.08,
                            close=p,
                            volume=50_000.0,
                            vwap=p - 0.02,
                        )
                    )
                data[sym] = bars
            return SimpleNamespace(data=data)

    sc_env = scanner.ExtremeMoverScanner.from_env(
        enable_sec_pit_catalysts=False,
        enable_full_market_sweep=False,
    )
    assert sc_env.calibration_pin_path == pin_path
    assert sc_env.calibration_expected_sha256 == pin_sha
    sc = scanner.ExtremeMoverScanner(
        screener_client=_FakeScreener(),
        data_client=_FakeData(),
        trading_client=_FakeTrading(),
        pin_symbols=("NVDA", "AMD", "MU", "PLTR", "SMCI"),
        enable_sec_pit_catalysts=False,
        enable_full_market_sweep=False,
        calibration_pin_path=sc_env.calibration_pin_path,
        calibration_expected_sha256=sc_env.calibration_expected_sha256,
        grand_market_ranking_path=tmp_path / "grand_market_ranking_manifest.json",
    )
    monkeypatch.setattr(scanner, "resolve_running_code_digest", lambda: "b" * 64)

    sc.scan(
        output_path=tmp_path / "live_whole_market_movers_manifest.json",
        now_utc=datetime(2026, 12, 8, 15, 30, 10, tzinfo=UTC),
    )
    scan_gmr = json.loads(
        (tmp_path / "grand_market_ranking_manifest.json").read_text(encoding="utf-8")
    )
    assert scan_gmr["calibration_gate"]["status"] == "AVAILABLE"
    assert scan_gmr["calibration_gate"]["abstain_by_side"] == {"LONG": False, "SHORT": True}
    assert (
        scan_gmr["h128_detpregate_schema_version"]
        == alert_pregate.H128_DETPREGATE_PROJECTION_SCHEMA
    )
    assert scan_gmr["h128_detpregate_summary"]["cohort_valid"] is True
    assert scan_gmr["h128_detpregate_summary"]["order_eligible"] is False
    assert pin_doc["evidence_id"] == "cal_pin_20261001_wave1a"


# ---------------------------------------------------------------------------
# Task 2: Directional side-quarantine forwarding, conflicts, & inverse routing
# ---------------------------------------------------------------------------


def test_task2_directional_side_quarantine_live_strict_vs_paper_observational(
    tmp_path: Path,
) -> None:
    """SHORT quarantine blocks LIVE SHORT/conflicts, routes inverse ETFs; PAPER observational."""
    policy = {
        "schema_version": compounding_feedback.COMPOUNDING_FEEDBACK_SCHEMA,
        "generated_at_utc": "2026-12-08T15:00:00+00:00",
        "symbol_rules": {
            "NVDA": {
                "status": "NEUTRAL",
                "notional_multiplier": "1.0",
                "auto_leverage_allowed": True,
                "side_overrides": {"LONG": "NEUTRAL", "SHORT": "QUARANTINED"},
                "lane_overrides": {},
            },
            "NVD": {
                "status": "NEUTRAL",
                "notional_multiplier": "1.0",
                "auto_leverage_allowed": True,
                "side_overrides": {"LONG": "NEUTRAL", "SHORT": "QUARANTINED"},
                "lane_overrides": {},
            },
            "SQQQ": {
                "status": "NEUTRAL",
                "notional_multiplier": "1.0",
                "auto_leverage_allowed": True,
                "side_overrides": {"LONG": "QUARANTINED", "SHORT": "NEUTRAL"},
                "lane_overrides": {},
            },
        },
        "lane_rules": {},
    }
    compounding_feedback.atomic_write_json(
        tmp_path / compounding_feedback.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME,
        policy,
    )

    row_long = {
        "symbol": "NVDA",
        "side": "LONG",
        "last_price": 140.0,
        "dollar_vol": 400_000_000.0,
        "spread_bps": 3.0,
        "tod_rvol": 4.2,
        "daily_change_pct": 5.5,
        "mtf_summary": {
            "mtf_alignment_score": 0.95,
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 0,
        },
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
    }
    row_short = {
        **row_long,
        "side": "SHORT",
        "daily_change_pct": -5.5,
        "mtf_summary": {
            "mtf_alignment_score": -0.95,
            "intervals_aligned_long": 0,
            "intervals_aligned_short": 5,
        },
    }

    # 1. Conflicting side hints fail closed on LIVE and stay observational+would_block on PAPER.
    strict_conflict = compounding_feedback.resolve_feedback_side_strict("SELL", "BUY")
    assert strict_conflict == "CONFLICT"
    g_live_conflict = compounding_feedback.evaluate_symbol_feedback_gate(
        tmp_path, "NVDA", side=strict_conflict, environment="LIVE"
    )
    assert g_live_conflict["allowed"] is False
    assert g_live_conflict["would_block"] is True
    assert "SIDE_CONFLICT_WITH_QUARANTINE" in g_live_conflict["reasons"]

    g_paper_conflict = compounding_feedback.evaluate_symbol_feedback_gate(
        tmp_path,
        "NVDA",
        side=compounding_feedback.paper_side("SELL", "BUY"),
        environment="PAPER",
    )
    assert g_paper_conflict["allowed"] is True
    assert g_paper_conflict["observational_only"] is True
    assert g_paper_conflict["would_block"] is True

    # 2. scanner.classify_symbol_liquidity_quality & evaluate_decisive_moment_and_quality
    q_live_long = scanner.classify_symbol_liquidity_quality(
        row_long, manifest_dir=tmp_path, side="LONG", environment="LIVE"
    )
    q_live_short = scanner.classify_symbol_liquidity_quality(
        row_short, manifest_dir=tmp_path, side="SHORT", environment="LIVE"
    )
    q_live_sell_short = scanner.classify_symbol_liquidity_quality(
        {**row_long, "side": "SELL_SHORT"},
        manifest_dir=tmp_path,
        side="SELL_SHORT",
        environment="LIVE",
    )
    q_live_conflict = scanner.classify_symbol_liquidity_quality(
        row_long, manifest_dir=tmp_path, side="SHORT", environment="LIVE"
    )
    q_paper_short = scanner.classify_symbol_liquidity_quality(
        row_short, manifest_dir=tmp_path, side="SHORT", environment="PAPER"
    )
    assert q_live_long[0] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert q_live_short[0] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert q_live_sell_short[0] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert q_live_conflict[0] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert q_paper_short[0] == "TIER_1_MEGA_FLAGSHIP_LIQUID"

    scan_dec_sell_short = scanner.evaluate_decisive_moment_and_quality(
        {**row_long, "side": "SELL_SHORT"},
        manifest_dir=tmp_path,
        side="SELL_SHORT",
        environment="LIVE",
    )
    assert scan_dec_sell_short["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    scan_dec_conflict = scanner.evaluate_decisive_moment_and_quality(
        row_short, manifest_dir=tmp_path, side="BUY", environment="LIVE"
    )
    assert scan_dec_conflict["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"

    # 3. paper_farm.classify_symbol_liquidity_quality & evaluate_mtf_decisive_entry
    pf_live_long = paper_farm.classify_symbol_liquidity_quality(
        row_long,
        manifest_dir=tmp_path,
        lane_account="ALPACA_LIVE1",
        environment="LIVE",
        side="LONG",
    )
    pf_live_short = paper_farm.classify_symbol_liquidity_quality(
        row_short,
        manifest_dir=tmp_path,
        lane_account="ALPACA_LIVE1",
        environment="LIVE",
        side="SHORT",
    )
    pf_live_conflict = paper_farm.classify_symbol_liquidity_quality(
        row_long,
        manifest_dir=tmp_path,
        lane_account="ALPACA_LIVE1",
        environment="LIVE",
        side="SHORT",
    )
    pf_paper_short = paper_farm.classify_symbol_liquidity_quality(
        row_short,
        manifest_dir=tmp_path,
        lane_account="ALPACA_PA1",
        environment="PAPER",
        side="SHORT",
    )
    assert pf_live_long["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert pf_live_short["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert pf_live_conflict["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert pf_paper_short["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert pf_paper_short["compounding_feedback_observational_would_block"] is True

    dec_live_long = paper_farm.evaluate_mtf_decisive_entry(
        row_long,
        side="LONG",
        manifest_dir=tmp_path,
        lane_account="ALPACA_LIVE1",
        environment="LIVE",
    )
    dec_live_short = paper_farm.evaluate_mtf_decisive_entry(
        row_short,
        side="SHORT",
        manifest_dir=tmp_path,
        lane_account="ALPACA_LIVE1",
        environment="LIVE",
    )
    dec_live_conflict = paper_farm.evaluate_mtf_decisive_entry(
        row_long,
        side="SHORT",
        manifest_dir=tmp_path,
        lane_account="ALPACA_LIVE1",
        environment="LIVE",
    )
    dec_paper_short = paper_farm.evaluate_mtf_decisive_entry(
        row_short,
        side="SHORT",
        manifest_dir=tmp_path,
        lane_account="ALPACA_PA1",
        environment="PAPER",
    )
    assert dec_live_long["admitted"] is True
    assert dec_live_short["admitted"] is False
    assert dec_live_conflict["admitted"] is False
    assert dec_paper_short["admitted"] is True
    assert dec_paper_short["compounding_feedback_observational_would_block"] is True
    assert compounding_feedback.PAPER_POLICY_OBSERVATION in dec_paper_short
    assert compounding_feedback.PAPER_POLICY_OBSERVATION not in dec_live_long

    # 4. Inverse-instrument routing in resolve_dynamic_confidence_sizing:
    #    SHORT thesis on NVDA routed to LONG inverse ETF NVD checks NVD LONG policy (NEUTRAL),
    #    while routing into LONG SQQQ evaluates SQQQ's LONG policy (QUARANTINED -> blocked!).
    source_short_decision = {
        **dec_live_long,
        "symbol": "NVDA",
        "side": "SHORT",
        "admitted": True,
    }
    live_dyn_env = {"TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": "true"}
    dyn_nvd_ok = paper_farm.resolve_dynamic_confidence_sizing(
        source_short_decision,
        environment="LIVE",
        lane_profile={"account": "ALPACA_LIVE1"},
        equity=Decimal("10000"),
        env=live_dyn_env,
        manifest_dir=tmp_path,
        symbol="NVD",
        lane_account="ALPACA_LIVE1",
        side="LONG",
    )
    assert dyn_nvd_ok["admitted"] is True

    dyn_sqqq_blocked = paper_farm.resolve_dynamic_confidence_sizing(
        source_short_decision,
        environment="LIVE",
        lane_profile={"account": "ALPACA_LIVE1"},
        equity=Decimal("10000"),
        env=live_dyn_env,
        manifest_dir=tmp_path,
        symbol="SQQQ",
        lane_account="ALPACA_LIVE1",
        side="LONG",
    )
    assert dyn_sqqq_blocked["admitted"] is False

    # 5. execution.py forwards explicit side into EVERY feedback gate & dynamic sizing call.
    exec_src = inspect.getsource(execution)
    for fn_name in (
        "execute_house_money_pyramid_tranche",
        "admit_pending_reverse_on_tick",
        "run_execution",
    ):
        fn_src = inspect.getsource(getattr(execution, fn_name))
        idx = 0
        calls = 0
        while True:
            pos = fn_src.find("evaluate_symbol_feedback_gate(", idx)
            if pos < 0:
                break
            calls += 1
            snippet = fn_src[pos : pos + 450]
            assert "paper_side_kwargs" in snippet or "side=" in snippet, (
                f"{fn_name} missing side forwarding in evaluate_symbol_feedback_gate"
            )
            idx = pos + 1
        assert calls >= 1
    assert exec_src.count("resolve_feedback_side_strict(") >= 6
    for fn_name in ("admit_pending_reverse_on_tick", "run_execution"):
        fn_src = inspect.getsource(getattr(execution, fn_name))
        pos = fn_src.find("resolve_dynamic_confidence_sizing(")
        assert pos >= 0
        assert "side=" in fn_src[pos : pos + 420]


# ---------------------------------------------------------------------------
# Task 3: Item 717 daemon multi-tick checkpoints, real telemetry, mature grading
# ---------------------------------------------------------------------------


def _build_multi_tick_bars(
    start_utc: datetime,
    minutes: int,
    symbols: tuple[str, ...],
) -> tuple[pl.DataFrame, list[SipBar]]:
    rows: list[dict[str, Any]] = []
    sip_bars: list[SipBar] = []
    for sym_i, sym in enumerate(symbols):
        base_px = 100.0 + sym_i * 15.0
        prev_close = base_px - 1.0
        sess_open = base_px
        for step in range(minutes):
            ts = start_utc + timedelta(minutes=step)
            drift = 0.08 * step + (0.04 * sym_i if step >= 3 else 0.0)
            open_px = base_px + drift
            close_px = open_px + (0.12 if sym != "SMCI" else 0.35)
            high_px = close_px + 0.05
            low_px = open_px - 0.05
            rows.append(
                {
                    "symbol": sym,
                    "bar_ts_utc": ts,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_px,
                    "volume": 2_000.0
                    + 150.0 * step
                    + (5_000.0 if sym == "SMCI" and step == minutes - 1 else 0.0),
                    "vwap": close_px - 0.02,
                    "prev_close": prev_close,
                    "session_open": sess_open,
                }
            )
            sip_bars.append(
                SipBar(
                    symbol=sym,
                    bar_ts_utc=ts,
                    close=Decimal(f"{close_px:.4f}"),
                )
            )
    return pl.DataFrame(rows), sip_bars


def test_task3_multi_tick_checkpoint_non_collision_and_mature_sip_grading(
    tmp_path: Path,
) -> None:
    """Multi-tick checkpoints never collide; grading is per-symbol, causal, and multi-horizon."""
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
    start_utc = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    digest_v1 = "1" * 64
    # Distinct digest sharing the first 16 hex chars to prove full 64-hex digest non-collision.
    digest_v2 = ("1" * 16) + ("2" * 48)
    out_dir = tmp_path / "daemon_state"

    # Real scanner-generated ranking output with BUY/SELL sides (P0-1 regression test).
    scanner_dir = tmp_path / "scanner_manifests"
    scanner_dir.mkdir()
    gmr_for_daemon = scanner.build_grand_market_ranking(
        _sample_nms_candidates(syms, bar_ts_utc="2026-12-08T15:04:00+00:00"),
        generated_at_utc="2026-12-08T15:05:00+00:00",
        scan_code_digest=digest_v1,
        output_path=scanner_dir / "grand_market_ranking_manifest.json",
    )
    assert {r["side"] for r in gmr_for_daemon["top_candidates"]} == {"BUY", "SELL"}
    disc_syms, disc_src, enriched_rows = resolve_advisory_symbols(
        None,
        scanner_manifest_dir=scanner_dir,
        as_of_utc=datetime(2026, 12, 8, 15, 5, 10, tzinfo=UTC),
    )
    assert set(disc_syms) == set(syms)
    assert disc_src == "enriched_nms:grand_market_ranking_manifest"
    assert derive_alert_side(explicit_side="BUY") == "LONG"
    assert derive_alert_side(explicit_side="SELL") == "SHORT"

    # Offline cached SEC filings: SMCI has PIT ATM_424B5, NVDA has ONLY a future filing.
    sec_filings = {
        "SMCI": [
            {
                "form": "424B5",
                "accepted_at_utc": "2026-12-08T14:30:00+00:00",
                "description": "At-The-Market equity offering prospectus supplement",
            }
        ],
        "NVDA": [
            {
                "form": "424B5",
                "accepted_at_utc": "2026-12-08T18:00:00+00:00",
                "description": "Senior Notes fixed rate debenture",
            }
        ],
    }

    # Tick #1: bar open 15:04 -> close 15:05 -> evaluated at 15:05:10 (alert_age=10s).
    bars_t1, sip_t1 = _build_multi_tick_bars(start_utc, 5, syms)
    t1_bar_open = start_utc + timedelta(minutes=4)
    t1_eval_now = t1_bar_open + timedelta(minutes=1, seconds=10)  # 15:05:10Z
    nbbo_t1 = {s: 3.5 + i for i, s in enumerate(syms)}
    quote_ts_t1 = {s: t1_eval_now - timedelta(milliseconds=150) for s in syms}

    p1 = run_once(
        manifest_dir=out_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t1,
        external_sip_bars=sip_t1,
        external_nbbo_spreads_bps=nbbo_t1,
        external_quote_timestamps_utc=quote_ts_t1,
        enriched_nms_rows=enriched_rows,
        sec_offline_filings=sec_filings,
        scan_code_digest=digest_v1,
        now_utc=t1_eval_now,
        bars_source="alpaca_sip",
    )
    m1 = json.loads(p1.read_text(encoding="utf-8"))
    assert m1["durable_grader_summary"]["workflow_id"] == build_daemon_workflow_id(
        mode="prospective_paper",
        bar_ts_utc=t1_bar_open,
        scan_code_digest=digest_v1,
        feed="alpaca_sip",
    )
    assert digest_v1 in m1["durable_grader_summary"]["workflow_id"]
    assert m1["durable_grader_summary"]["checkpoint_hits"] == 0
    assert m1["durable_grader_summary"]["classifier_calls_this_run"] == len(syms)
    # t=0 alerts are persisted in ledger & await +5m maturity (0 graded at t=0).
    assert m1["alert_ledger_summary"]["newly_emitted_count"] == len(syms)
    assert m1["alert_ledger_summary"]["mature_evaluated_count"] == 0
    assert m1["alert_ledger_summary"]["pending_immature_count"] == len(syms)
    assert m1["sip_forward_summary"]["horizon_5m"]["n_graded"] == 0

    alerts_by_sym = {a["symbol"]: a for a in m1["sample_alerts"]}
    # BUY/SELL from scanner manifest normalized cleanly to LONG/SHORT without crashing!
    assert {a["side"] for a in m1["sample_alerts"]} == {"LONG", "SHORT"}
    assert alerts_by_sym["NVDA"]["spread_bps"] == pytest.approx(3.5)
    assert alerts_by_sym["NVDA"]["spread_bps_source"] == "alpaca_sip_nbbo"
    assert alerts_by_sym["NVDA"]["sec_flag"] == "NONE"
    assert alerts_by_sym["SMCI"]["sec_flag"] == "ATM_424B5_DILUTION"
    assert alerts_by_sym["NVDA"]["bar_confirmed"] is True
    assert alerts_by_sym["NVDA"]["alert_age_sec"] == pytest.approx(10.0)
    assert alerts_by_sym["NVDA"]["day_event_crowding_count"] == 1
    assert alerts_by_sym["NVDA"]["clock_skew_sec"] == pytest.approx(-0.15)
    assert m1["telemetry_provenance"]["clock_skew_source"] == "sip_quote_timestamps"

    # Verify PR #374 watched.sqlite3 6-column schema + alert_horizon_outcomes table exist.
    ledger_db = Path(m1["alert_ledger_summary"]["ledger_db_path"])
    with sqlite3.connect(ledger_db) as con:
        cols = [r[1] for r in con.execute("PRAGMA table_info(alerts)").fetchall()]
        assert cols == ["seq", "identity", "emitted", "feed", "pool", "payload"]
        assert con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == len(syms)

    # Tick #2 (+6m -> bars 15:00..15:10; eval at 15:11:10Z), WITH future bars at 15:25Z injected
    # AND TSLA omitted from sip_t2 to verify per-symbol coverage + future-bar truncation!
    bars_t2, sip_t2_all = _build_multi_tick_bars(start_utc, 11, syms)
    t2_bar_open = start_utc + timedelta(minutes=10)
    t2_eval_now = t2_bar_open + timedelta(minutes=1, seconds=10)  # 15:11:10Z
    # Inject a future bar at 15:25Z for NVDA (must be truncated away!) and drop TSLA > 15:05Z.
    sip_t2 = [
        b
        for b in sip_t2_all
        if not (b.symbol == "TSLA" and b.bar_ts_utc > start_utc + timedelta(minutes=5))
    ]
    sip_t2.append(
        SipBar(
            symbol="NVDA",
            bar_ts_utc=start_utc + timedelta(minutes=25),
            close=Decimal("199.0000"),
        )
    )
    quote_ts_t2 = {s: t2_eval_now - timedelta(milliseconds=120) for s in syms}

    p2 = run_once(
        manifest_dir=out_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t2,
        external_sip_bars=sip_t2,
        external_nbbo_spreads_bps=nbbo_t1,
        external_quote_timestamps_utc=quote_ts_t2,
        sec_offline_filings=sec_filings,
        scan_code_digest=digest_v1,
        now_utc=t2_eval_now,
        bars_source="alpaca_sip",
    )
    m2 = json.loads(p2.read_text(encoding="utf-8"))
    assert (
        m2["durable_grader_summary"]["workflow_id"] != m1["durable_grader_summary"]["workflow_id"]
    )
    assert m2["durable_grader_summary"]["checkpoint_hits"] == 0
    assert m2["durable_grader_summary"]["classifier_calls_this_run"] == len(syms)
    # Causal same-ET-day crowding incremented from 1 -> 2 on Tick #2.
    t2_by_sym = {a["symbol"]: a for a in m2["sample_alerts"]}
    assert t2_by_sym["NVDA"]["day_event_crowding_count"] == 2
    # 5/6 Tick #1 alerts have +5m bars (TSLA dropped -> stays pending, no proxy grading).
    # Future 15:25Z bar for NVDA was truncated so +15m is NOT prematurely graded!
    assert m2["sip_forward_summary"]["horizon_5m"]["n_graded"] == len(syms) - 1
    assert m2["sip_forward_summary"]["horizon_15m"]["n_graded"] == 0
    assert m2["alert_ledger_summary"]["newly_graded_count"] == len(syms) - 1

    # Re-running Tick #2 with full 64-hex digest_v2 (sharing first 16 chars with digest_v1!)
    # gets a distinct workflow_id & zero duplicate grade counts for already-committed +5m outcomes!
    p2_v2 = run_once(
        manifest_dir=out_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t2,
        external_sip_bars=sip_t2,
        external_nbbo_spreads_bps=nbbo_t1,
        external_quote_timestamps_utc=quote_ts_t2,
        sec_offline_filings=sec_filings,
        scan_code_digest=digest_v2,
        now_utc=t2_eval_now,
        bars_source="alpaca_sip",
    )
    m2_v2 = json.loads(p2_v2.read_text(encoding="utf-8"))
    assert (
        m2_v2["durable_grader_summary"]["workflow_id"]
        != m2["durable_grader_summary"]["workflow_id"]
    )
    assert m2_v2["durable_grader_summary"]["checkpoint_hits"] == 0
    assert m2_v2["alert_ledger_summary"]["newly_graded_count"] == 0

    # Tick #3 (+16m) & Tick #4 (+62m): verify +15m and +60m horizons commit WITHOUT erasing +5m!
    bars_t3, sip_t3 = _build_multi_tick_bars(start_utc, 21, syms)
    t3_eval = start_utc + timedelta(minutes=21, seconds=10)
    p3 = run_once(
        manifest_dir=out_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t3,
        external_sip_bars=sip_t3,
        external_nbbo_spreads_bps=nbbo_t1,
        external_quote_timestamps_utc={s: t3_eval for s in syms},
        sec_offline_filings=sec_filings,
        scan_code_digest=digest_v1,
        now_utc=t3_eval,
        bars_source="alpaca_sip",
    )
    m3 = json.loads(p3.read_text(encoding="utf-8"))
    assert m3["sip_forward_summary"]["horizon_15m"]["n_graded"] >= len(syms)

    bars_t4, sip_t4 = _build_multi_tick_bars(start_utc, 67, syms)
    t4_eval = start_utc + timedelta(minutes=67, seconds=10)
    p4 = run_once(
        manifest_dir=out_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t4,
        external_sip_bars=sip_t4,
        external_nbbo_spreads_bps=nbbo_t1,
        external_quote_timestamps_utc={s: t4_eval for s in syms},
        sec_offline_filings=sec_filings,
        scan_code_digest=digest_v1,
        now_utc=t4_eval,
        bars_source="alpaca_sip",
    )
    m4 = json.loads(p4.read_text(encoding="utf-8"))
    assert m4["sip_forward_summary"]["horizon_60m"]["n_graded"] >= len(syms)

    # Confirm NVDA Tick #1 retains ALL THREE immutable horizons (+5m, +15m, +60m) in SQLite!
    nvda_t1_cid = build_daemon_case_id(
        mode="prospective_paper",
        symbol="NVDA",
        bar_ts_utc=t1_bar_open,
        scan_code_digest=digest_v1,
        feed="alpaca_sip",
    )
    with sqlite3.connect(ledger_db) as con:
        horizons = {
            r[0]: r[2]
            for r in con.execute(
                "SELECT horizon, status, fwd_bps FROM alert_horizon_outcomes WHERE case_id = ?",
                (nvda_t1_cid,),
            ).fetchall()
        }
        assert set(horizons.keys()) == {"5m", "15m", "60m"}
        assert all(v is not None for v in horizons.values())
        q_row = con.execute(
            "SELECT horizon_5m_graded, horizon_15m_graded, horizon_60m_graded, outcome_json "
            "FROM alert_grading_queue WHERE case_id = ?",
            (nvda_t1_cid,),
        ).fetchone()
        assert q_row[:3] == (1, 1, 1)
        merged_out = json.loads(q_row[3])
        assert set(merged_out["horizons"].keys()) == {"5m", "15m", "60m"}


def test_task3_nms_universe_discovery_nbbo_sec_and_ledger_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validates NMS provenance, strict NBBO/clock/SEC telemetry, and ledger isolation."""
    assert len(DEFAULT_NMS_FALLBACK_SYMBOLS) >= 20

    # 1. Scanner manifest without valid generated_at_utc + 64-hex digest is rejected fail-closed.
    bad_dir = tmp_path / "bad_scanner"
    bad_dir.mkdir()
    (bad_dir / "grand_market_ranking_manifest.json").write_text(
        json.dumps(
            {"top_candidates": [{"symbol": s} for s in ("NVDA", "AMD", "MU", "PLTR", "SMCI")]}
        ),
        encoding="utf-8",
    )
    syms_fb, src_fb, _ = resolve_advisory_symbols(None, scanner_manifest_dir=bad_dir)
    assert syms_fb == DEFAULT_NMS_FALLBACK_SYMBOLS
    assert src_fb == "nms_liquid_fallback"

    # 2. NBBO quote fetching requires valid non-stale timestamps (missing or stale rejected).
    class _FakeQuoteClient:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            now_dt = datetime(2026, 12, 8, 15, 30, tzinfo=UTC)
            return {
                "NVDA": SimpleNamespace(bid_price=100.0, ask_price=100.05, timestamp=now_dt),
                "AMD": SimpleNamespace(bid_price=100.0, ask_price=100.05, timestamp=None),
                "MU": SimpleNamespace(
                    bid_price=100.0,
                    ask_price=100.05,
                    timestamp=now_dt - timedelta(minutes=20),
                ),
            }

    now_ref = datetime(2026, 12, 8, 15, 30, 1, tzinfo=UTC)
    spreads, q_ts = fetch_alpaca_sip_nbbo_quotes(
        ("NVDA", "AMD", "MU", "PLTR", "SMCI"),
        client=_FakeQuoteClient(),
        now_utc=now_ref,
        max_quote_age_sec=120.0,
    )
    assert spreads["NVDA"] == pytest.approx(4.9988, abs=1e-3)
    assert "AMD" not in spreads  # Missing quote timestamp rejected fail-closed!
    assert "MU" not in spreads  # Stale quote timestamp rejected fail-closed!
    assert "NVDA" in q_ts

    # 3. Clock skew does NOT clamp historical timestamps 90s behind eval_now to 0.0.
    skew_hist, skew_src = measure_clock_skew_sec(
        eval_now_utc=now_ref,
        server_timestamps_utc=[now_ref - timedelta(seconds=90)],
        is_synthetic=False,
    )
    assert skew_hist == pytest.approx(-90.0)
    assert skew_src == "sip_quote_timestamps"
    skew_none, skew_none_src = measure_clock_skew_sec(
        eval_now_utc=now_ref,
        server_timestamps_utc=[],
        is_synthetic=False,
    )
    assert skew_none is None and skew_none_src == "unavailable"

    # 4. Bar-open vs bar-close confirmation boundary.
    bar_open = datetime(2026, 12, 8, 15, 4, 0, tzinfo=UTC)
    age_unconf, conf_early, _ = measure_alert_age_sec(
        bar_ts_utc=bar_open,
        eval_now_utc=bar_open + timedelta(seconds=10),
        is_synthetic=False,
    )
    assert conf_early is False and age_unconf == pytest.approx(10.0)
    age_conf, conf_ok, dec_ts = measure_alert_age_sec(
        bar_ts_utc=bar_open,
        eval_now_utc=bar_open + timedelta(minutes=1, seconds=10),
        is_synthetic=False,
    )
    assert conf_ok is True and age_conf == pytest.approx(10.0)
    assert dec_ts == bar_open + timedelta(minutes=1)

    # 5. SEC provenance: undated scanner SEC flag fails PIT check; Edgar error sets pit_safe=False.
    flags_undated, meta_undated = resolve_pit_sec_flags(
        ("NVDA",),
        as_of_utc=now_ref,
        mode="prospective_paper",
        sec_offline_filings={},
        enriched_nms_rows={"NVDA": {"symbol": "NVDA", "sec_flag": "ATM_424B5_DILUTION"}},
    )
    assert flags_undated["NVDA"][0] == "NONE"
    assert meta_undated["pit_safe"] is False
    assert "NVDA" in meta_undated["unverified_symbols"]

    from tier0_sota import discovery as disc_mod

    monkeypatch.setattr(
        disc_mod,
        "load_causal_sec_catalysts",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("io")),
    )
    _, meta_err = resolve_pit_sec_flags(
        ("NVDA",),
        as_of_utc=now_ref,
        mode="prospective_paper",
    )
    assert meta_err["pit_safe"] is False
    assert meta_err["edgar_loader_ok"] is False

    # 6. Protected OpenBB state directory is refused fail-closed.
    with pytest.raises(RuntimeError, match="noesis-openbb"):
        AppendOnlyAlertLedger(tmp_path / "noesis-openbb" / "watched.sqlite3")

    # 7. Ledger immutable replay refuses BOTH entry_price drift AND advisory band drift!
    ledger = AppendOnlyAlertLedger(tmp_path / "ledger.sqlite3")
    ev = SipAlertEvent(
        case_id=build_daemon_case_id(
            mode="prospective_paper",
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 12, 8, 15, 5, tzinfo=UTC),
            scan_code_digest="a" * 64,
        ),
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 12, 8, 15, 5, tzinfo=UTC),
        entry_price=Decimal("100.0"),
        side="LONG",
    )
    assert (
        ledger.append_alerts(
            records=[
                (
                    ev,
                    {
                        "symbol": "NVDA",
                        "h128_advisory_band": "CALM_NON_CHASED_ADMIT",
                        "xs_pct_rank_1m": 0.4,
                    },
                )
            ],
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
            emitted_at_utc=datetime(2026, 12, 8, 15, 5, 10, tzinfo=UTC),
        )
        == 1
    )
    # Drift on entry_price -> RuntimeError
    ev_bad_px = SipAlertEvent(
        case_id=ev.case_id,
        symbol="NVDA",
        alert_ts_utc=ev.alert_ts_utc,
        entry_price=Decimal("105.0"),
        side="LONG",
    )
    with pytest.raises(RuntimeError, match="conflicting alert replay"):
        ledger.append_alerts(
            records=[
                (
                    ev_bad_px,
                    {
                        "symbol": "NVDA",
                        "h128_advisory_band": "CALM_NON_CHASED_ADMIT",
                        "xs_pct_rank_1m": 0.4,
                    },
                )
            ],
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
            emitted_at_utc=datetime(2026, 12, 8, 15, 5, 11, tzinfo=UTC),
        )
    # Drift on advisory band -> RuntimeError (no forked second alert!)
    with pytest.raises(RuntimeError, match="conflicting alert replay"):
        ledger.append_alerts(
            records=[
                (
                    ev,
                    {
                        "symbol": "NVDA",
                        "h128_advisory_band": "CLIMAX_CHASE_EXHAUSTION",
                        "xs_pct_rank_1m": 0.4,
                    },
                )
            ],
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
            emitted_at_utc=datetime(2026, 12, 8, 15, 5, 12, tzinfo=UTC),
        )
    with sqlite3.connect(ledger.db_path) as con:
        assert con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM alert_grading_queue").fetchone()[0] == 1

    # Double-grading identical outcomes does NOT double-count.
    sb = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 12, 8, 15, 10, tzinfo=UTC),
            close=Decimal("101.0"),
        )
    ]
    outs, _ = grade_sip_forward_outcomes([ev], sb, mode="prospective_paper")
    assert ledger.record_graded_outcomes(outs, graded_at_utc=now_ref) == 1
    assert ledger.record_graded_outcomes(outs, graded_at_utc=now_ref) == 0


# ---------------------------------------------------------------------------
# Task 4: xs_ranker H128 + $0-token DetPreGate in scanner & terminal/radar.py
# ---------------------------------------------------------------------------


def test_task4_h128_detpregate_projection_extra_forbid_and_radar_parity(tmp_path: Path) -> None:
    """grand_market_ranking_manifest.json and radar.py enforce strict semantic H128/DetPreGate."""
    cands = _sample_nms_candidates(include_full_telemetry=True)
    as_of_prospective = "2026-12-08T15:30:10+00:00"
    gmr = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc=as_of_prospective,
        scan_code_digest="c" * 64,
        output_path=tmp_path / "grand_market_ranking_manifest.json",
    )
    assert gmr["schema_version"] == "tier0.grand-market-ranking.v1"
    assert gmr["h128_detpregate_schema_version"] == alert_pregate.H128_DETPREGATE_PROJECTION_SCHEMA

    # 1. Complete real telemetry -> strict models validate and pass cleanly.
    summary_obj = alert_pregate.H128DetPreGateSummaryV1.model_validate(
        gmr["h128_detpregate_summary"]
    )
    assert summary_obj.cohort_valid is True
    assert summary_obj.order_eligible is False
    assert summary_obj.h128_orientation == H128_ORIENTATION
    assert summary_obj.pregate_mode == "prospective_paper"
    assert summary_obj.pregate_passed_count == len(cands)

    with pytest.raises(ValidationError):
        alert_pregate.H128DetPreGateSummaryV1.model_validate(
            {**gmr["h128_detpregate_summary"], "unexpected_extra": 1}
        )
    # Semantic validator rejects contradictory pass/verdict combinations.
    with pytest.raises(ValidationError):
        alert_pregate.H128DetPreGateRowProjectionV1.model_validate(
            {
                **gmr["top_candidates"][0]["h128_detpregate"],
                "pregate_passed": False,
                "pregate_verdict": None,
                "pregate_reason_codes": (),
            }
        )

    # 2. Missing mandatory telemetry fails closed (never manufactures passing DetPreGate!).
    incomplete_cands = _sample_nms_candidates(include_full_telemetry=False)
    gmr_incomplete = scanner.build_grand_market_ranking(
        incomplete_cands,
        generated_at_utc=as_of_prospective,
        scan_code_digest="c" * 64,
    )
    assert gmr_incomplete["h128_detpregate_summary"]["pregate_passed_count"] == 0
    assert gmr_incomplete["h128_detpregate_summary"]["pregate_blocked_count"] == len(cands)

    # 3. Invalid decision timestamp fails closed (never defaults to 1970 prewall_pit!).
    bad_ts_projs, bad_ts_summary = alert_pregate.evaluate_nms_cross_section_h128_pregate(
        candidates=cands,
        as_of_utc="not-a-timestamp",
        scan_code_digest="c" * 64,
    )
    assert bad_ts_summary["cohort_valid"] is False
    assert bad_ts_summary["pregate_passed_count"] == 0
    assert bad_ts_projs["NVDA"]["pregate_reason_codes"] == ["INVALID_DECISION_TIMESTAMP"]

    # 4. Holdout timestamp (2026-10-15) hard-blocks DetPreGate fail-closed.
    holdout_cands = _sample_nms_candidates(
        include_full_telemetry=True, bar_ts_utc="2026-10-15T15:29:00+00:00"
    )
    gmr_holdout = scanner.build_grand_market_ranking(
        holdout_cands,
        generated_at_utc="2026-10-15T15:30:10+00:00",
        scan_code_digest="c" * 64,
    )
    assert gmr_holdout["h128_detpregate_summary"]["pregate_passed_count"] == 0
    assert (
        "SEALED_HOLDOUT_VIOLATION"
        in gmr_holdout["top_candidates"][0]["h128_detpregate"]["pregate_reason_codes"]
    )

    # 5. terminal/radar.py projects valid precomputed H128 + DetPreGate cleanly.
    manifest = build_terminal_generation_manifest(
        manifest_dir=tmp_path,
        focused_symbol="NVDA",
        asof_utc=as_of_prospective,
        ranking_manifest=gmr,
    )
    radar = build_linked_radar_rows(
        manifest=manifest,
        manifest_dir=tmp_path,
        ranking_manifest=gmr,
    )
    assert (
        radar["h128_detpregate_schema_version"] == alert_pregate.H128_DETPREGATE_PROJECTION_SCHEMA
    )
    assert radar["h128_detpregate_summary"]["cohort_valid"] is True
    assert radar["h128_detpregate_summary"]["order_eligible"] is False
    for r in radar["rows"]:
        assert r["h128_orientation"] == H128_ORIENTATION
        assert r["pregate_passed"] is True
        assert r["pregate_verdict"] == "PASS"
        assert r["h128_order_eligible"] is False

    # 6. Radar refuses malformed / symbol-mismatched precomputed projections fail-closed!
    gmr_bad_sym = copy.deepcopy(gmr)
    gmr_bad_sym["top_candidates"][0]["h128_detpregate"]["symbol"] = "WRONG"
    radar_bad = build_linked_radar_rows(
        manifest=manifest,
        manifest_dir=tmp_path,
        ranking_manifest=gmr_bad_sym,
    )
    assert radar_bad["h128_detpregate_summary"]["cohort_valid"] is False
    assert radar_bad["h128_detpregate_summary"]["pregate_passed_count"] == 0
    assert all(r["pregate_passed"] is False for r in radar_bad["rows"])
    assert all(
        r["pregate_verdict"] == "BLOCK_GOVERNANCE_OR_PIT_VIOLATION" for r in radar_bad["rows"]
    )

    # 7. Legacy fallback: no movers -> fail-closed; matching complete movers -> live computation.
    def _strip_h128(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _strip_h128(v)
                for k, v in obj.items()
                if k
                not in (
                    "h128_detpregate",
                    "h128_detpregate_summary",
                    "h128_detpregate_schema_version",
                )
            }
        if isinstance(obj, list):
            return [_strip_h128(v) for v in obj]
        return obj

    gmr_raw = _strip_h128(copy.deepcopy(gmr))
    radar_no_tel = build_linked_radar_rows(
        manifest=manifest,
        manifest_dir=tmp_path,
        ranking_manifest=gmr_raw,
    )
    assert radar_no_tel["h128_detpregate_summary"]["cohort_valid"] is False

    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": as_of_prospective,
                "scan_code_digest": "c" * 64,
                "entries": cands,
            }
        ),
        encoding="utf-8",
    )
    radar_fallback = build_linked_radar_rows(
        manifest=manifest,
        manifest_dir=tmp_path,
        ranking_manifest=gmr_raw,
    )
    assert radar_fallback["h128_detpregate_summary"]["cohort_valid"] is True
    assert radar_fallback["h128_detpregate_summary"]["pregate_passed_count"] == len(cands)
    assert radar_fallback["h128_detpregate_summary"]["order_eligible"] is False


def test_task4_zero_llm_or_dbos_imports_in_live_package() -> None:
    """Hard invariant: zero LLM / DBOS imports anywhere under src/tier0_sota/live/."""
    forbidden = frozenset(
        {
            "dbos",
            "pydantic_ai",
            "openai",
            "anthropic",
            "google",
            "litellm",
            "dspy",
            "inspect_ai",
            "fastmcp",
        }
    )
    live_dir = REPO_ROOT / "src" / "tier0_sota" / "live"
    for py_file in sorted(live_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {alias.name!r} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"Forbidden import {node.module!r} in {py_file}"


# ---------------------------------------------------------------------------
# Task 5: Tracked docker/systemd/ service & timer + parsed ExecStartPre execution
# ---------------------------------------------------------------------------


def test_task5_docker_systemd_wsl_24x5_daemon_units(tmp_path: Path) -> None:
    """Single canonical ops/systemd units verify risk.py SHA-256 & zero live broker ports."""
    service = REPO_ROOT / "ops" / "systemd" / "tier0-wsl-24x5-daemon.service"
    timer = REPO_ROOT / "ops" / "systemd" / "tier0-wsl-24x5-daemon.timer"
    assert service.is_file()
    assert timer.is_file()
    # Zero duplicate docker/systemd unit definitions for the same 24/5 daemon.
    assert not (REPO_ROOT / "docker" / "systemd" / "tier0-wsl-24x5-daemon.service").exists()
    assert not (REPO_ROOT / "docker" / "systemd" / "tier0-wsl-24x5-daemon.timer").exists()

    svc_text = service.read_text(encoding="utf-8")
    tmr_text = timer.read_text(encoding="utf-8")

    assert "Environment=LIVE_EXECUTION_ENABLED=false" in svc_text
    assert "Environment=TIER0_WSL_24X5_BARS_SOURCE=alpaca_sip" in svc_text
    assert "Type=oneshot" in svc_text
    assert "OnBootSec=30s" in tmr_text
    assert "OnUnitActiveSec=60s" in tmr_text
    assert "Unit=tier0-wsl-24x5-daemon.service" in tmr_text

    exec_pre = [
        ln.removeprefix("ExecStartPre=")
        for ln in svc_text.splitlines()
        if ln.startswith("ExecStartPre=")
    ]
    assert len(exec_pre) == 2
    # Zero backslashes so systemd escape parsing can never mangle ExecStartPre expressions.
    for cmd in exec_pre:
        assert "\\" not in cmd

    risk_cmd = next(c for c in exec_pre if EXPECTED_RISK_KERNEL_SHA256 in c)
    port_cmd = next(c for c in exec_pre if "LIVE_BROKER_PORTS_OPEN" in c)
    assert "|| true" not in port_cmd

    # Behavioral test 1: execute parsed risk.py SHA-256 ExecStartPre against real & tampered roots.
    risk_argv = shlex.split(risk_cmd)
    risk_argv[0] = sys.executable
    ok_risk = subprocess.run(
        risk_argv,
        env={**os.environ, "TIER0_REPO_ROOT": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_risk.returncode == 0, ok_risk.stderr

    bad_repo = tmp_path / "tampered_repo"
    bad_risk_file = bad_repo / "src" / "tier0_sota" / "risk.py"
    bad_risk_file.parent.mkdir(parents=True)
    bad_risk_file.write_text("# tampered\n", encoding="utf-8")
    bad_risk = subprocess.run(
        risk_argv,
        env={**os.environ, "TIER0_REPO_ROOT": str(bad_repo)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_risk.returncode != 0
    assert "RISK_SHA256_MISMATCH" in bad_risk.stderr

    # Behavioral test 2: execute parsed live-port interlock ExecStartPre with mocked `ss`.
    port_argv = shlex.split(port_cmd)
    port_argv[0] = sys.executable

    def _run_port_check(fake_ss_body: str | None) -> subprocess.CompletedProcess[str]:
        bin_dir = tmp_path / f"bin_{abs(hash(fake_ss_body))}"
        bin_dir.mkdir(exist_ok=True)
        if fake_ss_body is not None:
            ss_path = bin_dir / "ss"
            ss_path.write_text(f"#!/bin/sh\n{fake_ss_body}\n", encoding="utf-8")
            ss_path.chmod(0o755)
        return subprocess.run(
            port_argv,
            env={"PATH": str(bin_dir)},
            capture_output=True,
            text=True,
            check=False,
        )

    # Safe ports (4002 paper, 14001 non-broker) -> exit 0
    safe_res = _run_port_check(
        "printf 'LISTEN 0 128 127.0.0.1:4002 0.0.0.0:*\\nLISTEN 0 128 127.0.0.1:14001 0.0.0.0:*\\n'"
    )
    assert safe_res.returncode == 0, safe_res.stderr

    # Occupied IPv4 live broker port 4001 -> fails closed non-zero
    occ4_res = _run_port_check("printf 'LISTEN 0 128 127.0.0.1:4001 0.0.0.0:*\\n'")
    assert occ4_res.returncode != 0
    assert "LIVE_BROKER_PORTS_OPEN:[4001]" in occ4_res.stderr

    # Occupied IPv6 live broker port 9223 -> fails closed non-zero
    occ6_res = _run_port_check("printf 'LISTEN 0 128 [::1]:9223 [::]:*\\n'")
    assert occ6_res.returncode != 0
    assert "LIVE_BROKER_PORTS_OPEN:[9223]" in occ6_res.stderr

    # `ss` failure -> fails closed non-zero (never collapsed by || true!)
    fail_ss = _run_port_check("exit 1")
    assert fail_ss.returncode != 0

    # Missing `ss` binary -> fails closed non-zero
    missing_ss = _run_port_check(None)
    assert missing_ss.returncode != 0

    exec_start = [
        ln.removeprefix("ExecStart=") for ln in svc_text.splitlines() if ln.startswith("ExecStart=")
    ]
    assert len(exec_start) == 1
    assert "fnox exec --profile paper" in exec_start[0]
    assert "scripts/run_wsl_24x5_daemon.py" in exec_start[0]
    assert "--bars-source alpaca_sip" in exec_start[0]

    # Case-insensitive forbidden pattern check (both sides lowercased!).
    for forbidden in (
        "--profile live",
        "APCA_API",
        "EnvironmentFile=",
        "/mnt/",
        "tailscale",
        "ssh ",
    ):
        assert forbidden.lower() not in svc_text.lower()
        assert forbidden.lower() not in tmr_text.lower()


def test_wave1a_round2_adversarial_edge_cases(tmp_path: Path) -> None:
    """Behavioral coverage for all Round 2 adversarial findings (P1-1..P1-11, P2-1..P2-2)."""
    from tier0_sota.live.durable_alert_grader import (
        FROZEN_R5_PROGRAM_SHA256,
        DurableAlertBatchGrader,
        classify_r5_deterministic_offline,
    )

    # 1. R2-P1-1: Contradictory normalized side_overrides aliases fail closed regardless of order.
    pol_dir = tmp_path / "alias_policy"
    pol_dir.mkdir()
    compounding_feedback.atomic_write_json(
        pol_dir / compounding_feedback.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME,
        {
            "schema_version": compounding_feedback.COMPOUNDING_FEEDBACK_SCHEMA,
            "generated_at_utc": "2026-12-08T15:00:00+00:00",
            "symbol_rules": {
                "NVDA": {
                    "status": "NEUTRAL",
                    "notional_multiplier": "1.0",
                    "auto_leverage_allowed": True,
                    "side_overrides": {"SHORT": "QUARANTINED", "SELL": "NEUTRAL"},
                    "lane_overrides": {},
                }
            },
            "lane_rules": {},
        },
    )
    for test_side in (None, "CONFLICT", "SELL_SHORT", "LONG"):
        g_live = compounding_feedback.evaluate_symbol_feedback_gate(
            pol_dir, "NVDA", side=test_side, environment="LIVE"
        )
        assert g_live["allowed"] is False
        assert "CONTRADICTORY_SIDE_OVERRIDE_ALIASES" in g_live["reasons"]

    # 2. R2-P1-2: paper_farm evaluate_mtf_decisive_entry normalizes SELL_SHORT consistently.
    row_sell_short = {
        "symbol": "AMD",
        "side": "SELL_SHORT",
        "last_price": 140.0,
        "dollar_vol": 400_000_000.0,
        "spread_bps": 3.0,
        "tod_rvol": 4.2,
        "daily_change_pct": -5.5,
        "mtf_summary": {
            "mtf_alignment_score": 8.0,
            "intervals_aligned_long": 0,
            "intervals_aligned_short": 5,
        },
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
    }
    dec_ss = paper_farm.evaluate_mtf_decisive_entry(
        row_sell_short, side=cast(Any, "SELL_SHORT"), manifest_dir=pol_dir, environment="LIVE"
    )
    assert dec_ss["side"] == "SHORT"

    # 3. R2-P1-3 + Strict FIT boundary:
    #    Oct 1 data_cutoff_date + Oct 2 00:00:00Z exclusive boundary succeeds cleanly;
    #    Oct 2..15 exposed/closed holdout cutoffs fail closed even with rolling enabled;
    #    contradictory fit_end_exclusive_utc vs cutoff_utc fails closed.
    cands = _sample_nms_candidates(include_full_telemetry=True)
    doc_oct01, raw_oct01, sha_oct01 = _make_calibration_pin(
        data_cutoff_date="2026-10-01",
        fit_end_exclusive_utc="2026-10-02T00:00:00+00:00",
        long_qualified=True,
        short_qualified=False,
    )
    gmr_oct01 = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc="2026-12-08T15:30:10+00:00",
        scan_code_digest="a" * 64,
        calibration_raw_bytes=raw_oct01,
        calibration_expected_sha256=sha_oct01,
    )
    assert gmr_oct01["calibration_gate"]["status"] == "AVAILABLE"
    assert gmr_oct01["calibration_gate"]["abstain_by_side"] == {"LONG": False, "SHORT": True}

    for holdout_day, holdout_end in (
        ("2026-10-02", "2026-10-03T00:00:00+00:00"),
        ("2026-10-15", "2026-10-16T00:00:00+00:00"),
    ):
        _, raw_ho, sha_ho = _make_calibration_pin(
            data_cutoff_date=holdout_day,
            fit_end_exclusive_utc=holdout_end,
            long_qualified=True,
            short_qualified=False,
        )
        for allow_roll in (False, True):
            gmr_ho = scanner.build_grand_market_ranking(
                cands,
                generated_at_utc="2026-12-08T15:30:10+00:00",
                scan_code_digest="a" * 64,
                calibration_raw_bytes=raw_ho,
                calibration_expected_sha256=sha_ho,
                calibration_allow_rolling_postwall=allow_roll,
            )
            assert gmr_ho["calibration_gate"]["status"] == "UNAVAILABLE"
            assert gmr_ho["calibration_gate"]["diagnostic"] == "POST_PREWALL_CUTOFF_VIOLATION"

    doc_conflict = {**doc_oct01, "cutoff_utc": "2026-11-15T00:00:00+00:00"}
    raw_conflict = json.dumps(doc_conflict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    gmr_alias_bad = scanner.build_grand_market_ranking(
        cands,
        generated_at_utc="2026-12-08T15:30:10+00:00",
        scan_code_digest="a" * 64,
        calibration_raw_bytes=raw_conflict,
        calibration_expected_sha256=hashlib.sha256(raw_conflict).hexdigest(),
    )
    assert gmr_alias_bad["calibration_gate"]["status"] == "UNAVAILABLE"
    assert gmr_alias_bad["calibration_gate"]["diagnostic"] == "CALIBRATION_CUTOFF_ALIAS_CONFLICT"

    # 4. R2-P1-2 + R2-P1-8: Malformed non-string/blank explicit sides fail closed in daemon;
    #    future & timezone-naive NBBO quotes are rejected.
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
    start_utc = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    bars_5, sip_5 = _build_multi_tick_bars(start_utc, 5, syms)
    eval_now = start_utc + timedelta(minutes=5, seconds=10)
    for bad_side in ("   ", 1, True):
        with pytest.raises(
            RuntimeError, match="Invalid non-string, null, or blank explicit alert side"
        ):
            run_once(
                manifest_dir=tmp_path / f"bad_side_{type(bad_side).__name__}",
                mode="prospective_paper",
                repo_root=REPO_ROOT,
                external_bars_df=bars_5,
                external_sip_bars=sip_5,
                enriched_nms_rows={"NVDA": {"symbol": "NVDA", "side": bad_side}},
                now_utc=eval_now,
                bars_source="alpaca_sip",
            )

    class _BadQuoteClient:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {
                "NVDA": SimpleNamespace(
                    bid_price=100.0,
                    ask_price=100.05,
                    timestamp=eval_now + timedelta(seconds=3),  # Future -> reject
                ),
                "AMD": SimpleNamespace(
                    bid_price=100.0,
                    ask_price=100.05,
                    timestamp=datetime(2026, 12, 8, 15, 5, 5),  # Naive -> reject
                ),
            }

    bad_spreads, bad_qts = fetch_alpaca_sip_nbbo_quotes(
        syms, client=_BadQuoteClient(), now_utc=eval_now
    )
    assert bad_spreads == {} and bad_qts == {}

    # 5. R2-P1-7 + R2-P1-6: After-hours alert reaches terminal censored state once;
    #    re-grading with revised prices never recounts +5m in published summary.
    ah_ledger = AppendOnlyAlertLedger(tmp_path / "ah_ledger.sqlite3")
    ah_ts = datetime(2026, 12, 8, 21, 30, tzinfo=UTC)  # 16:30 ET (after 16:00 RTH close)
    ah_ev = SipAlertEvent(
        case_id=build_daemon_case_id(
            mode="prospective_paper",
            symbol="NVDA",
            bar_ts_utc=ah_ts,
            scan_code_digest="d" * 64,
        ),
        symbol="NVDA",
        alert_ts_utc=ah_ts,
        entry_price=Decimal("100.0"),
        side="LONG",
    )
    ah_ledger.append_alerts(
        records=[(ah_ev, {"symbol": "NVDA", "h128_advisory_band": "CALM_NON_CHASED_ADMIT"})],
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="d" * 64,
        emitted_at_utc=ah_ts,
    )
    m_ah, _, _ = ah_ledger.load_mature_alerts_for_grading(
        mode="prospective_paper",
        eval_now_utc=ah_ts + timedelta(minutes=10),
        max_bar_ts_by_symbol={},
    )
    assert len(m_ah) == 1
    outs_ah, _ = grade_sip_forward_outcomes(m_ah, [], mode="prospective_paper")
    n_comm, _ = ah_ledger.record_graded_outcomes_detailed(
        outs_ah, graded_at_utc=ah_ts + timedelta(minutes=10)
    )
    assert n_comm == 1
    m_ah_next, _, _ = ah_ledger.load_mature_alerts_for_grading(
        mode="prospective_paper",
        eval_now_utc=ah_ts + timedelta(days=1),
        max_bar_ts_by_symbol={},
    )
    assert m_ah_next == []

    # 6. R2-P2-2: Future SIP bars excluded from source_latest_bar_utc & freshness provenance.
    future_sip = [
        *sip_5,
        SipBar(
            symbol="NVDA",
            bar_ts_utc=eval_now + timedelta(minutes=30),
            close=Decimal("199.0"),
        ),
    ]
    p_prov = run_once(
        manifest_dir=tmp_path / "prov_out",
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_5,
        external_sip_bars=future_sip,
        external_nbbo_spreads_bps={s: 4.0 for s in syms},
        external_quote_timestamps_utc={s: eval_now for s in syms},
        now_utc=eval_now,
        bars_source="alpaca_sip",
    )
    m_prov = json.loads(p_prov.read_text(encoding="utf-8"))
    assert datetime.fromisoformat(m_prov["source_latest_bar_utc"]) <= eval_now

    # 7. R2-P1-9: Per-field telemetry mutations in alert_pregate fail closed (0/6 passing).
    as_of = "2026-12-08T15:30:10+00:00"
    mutations: list[dict[str, Any]] = [
        {"bar_ts_utc": None},
        {"bar_ts_utc": "2026-12-08T15:35:00+00:00"},
        {"bar_ts_utc": "2026-12-08T15:30:00+00:00", "alert_age_sec": 0.0},
        {"vwap_dist_atr": None, "vwap_dist_pct": None},
        {"alert_age_sec": -1.5},
        {
            "sec_flag": "STRAIGHT_DEBT_424B5",
            "sec_filing_ts_utc": "2026-12-08T15:40:00+00:00",
            "sec_pit_safe": False,
        },
    ]
    for mut in mutations:
        mut_cands = [{**c, **mut} for c in cands]
        for row in mut_cands:
            for mk, mv in mut.items():
                if mv is None:
                    row.pop(mk, None)
        _, sum_mut = alert_pregate.evaluate_nms_cross_section_h128_pregate(
            candidates=mut_cands, as_of_utc=as_of, scan_code_digest="c" * 64
        )
        assert sum_mut["pregate_passed_count"] == 0, f"Mutation passed unexpectedly: {mut}"

    # 8. R2-P1-10: Auto-discovered radar file checks contradictory summary & band counts.
    auto_dir = tmp_path / "radar_auto"
    auto_dir.mkdir()
    gmr_good = scanner.build_grand_market_ranking(
        cands, generated_at_utc=as_of, scan_code_digest="c" * 64
    )
    gmr_tampered_sum = copy.deepcopy(gmr_good)
    gmr_tampered_sum["h128_detpregate_summary"]["cohort_size"] = 0
    (auto_dir / "grand_market_ranking_manifest.json").write_text(
        json.dumps(gmr_tampered_sum), encoding="utf-8"
    )
    term_m = build_terminal_generation_manifest(
        manifest_dir=auto_dir,
        focused_symbol="NVDA",
        asof_utc=as_of,
        ranking_manifest=gmr_tampered_sum,
    )
    radar_auto = build_linked_radar_rows(manifest=term_m, manifest_dir=auto_dir)
    assert radar_auto["h128_detpregate_summary"]["cohort_valid"] is False
    assert radar_auto["h128_detpregate_summary"]["pregate_passed_count"] == 0

    # 9. R2-P1-11: Fresh DetPreGate block overrides a previously cached ADMIT checkpoint.
    grader = DurableAlertBatchGrader(
        tmp_path / "durable_stale.sqlite3",
        mode="prospective_paper",
        classifier=classify_r5_deterministic_offline,
        r5_sha256=FROZEN_R5_PROGRAM_SHA256,
    )
    base_pkt = {
        "schema": alert_pregate.ALERT_PACKET_V3_SCHEMA,
        "case_id": "stale_override_case_1",
        "symbol": "NVDA",
        "filed_at_utc": "2026-12-08T15:00:00+00:00",
        "bar_ts_utc": "2026-12-08T15:05:00+00:00",
        "session_bucket": "RTH_CORE",
        "trigger_family": "BREAKOUT_1M_V3",
        "lane": alert_pregate.ALLOWED_PAPER_LANE,
        "xs_pct_rank_1m": 0.45,
        "xs_rank_jump_3m": 0.12,
        "xs_rank_jump": 0.12,
        "xs_pct_rank_sec": None,
        "rvol_at_time": 2.8,
        "vwap_dist_atr": 0.4,
        "spread_bps": 4.0,
        "sec_flag": "NONE",
        "halt_proximity_flag": False,
        "day_event_crowding_count": 1,
        "barstate_isconfirmed": True,
        "alert_age_sec": 10.0,
        "clock_skew_sec": 0.1,
        "coverage_manifest_readable": True,
        "port": alert_pregate.ALLOWED_PAPER_PORT,
        "daily_change_pct": 3.0,
        "ret_from_open_pct": 1.2,
        "upper_wick_frac": 0.15,
        "rule612_risk_pct": "1.00",
        "daily_dd_pct": "-0.25",
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "h128_orientation": H128_ORIENTATION,
        "order_eligible": False,
    }
    r_admit = grader.grade_batch(workflow_id="wf_stale_chk", payloads=[base_pkt])
    assert r_admit.verdicts[0].verdict != "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"
    r_stale = grader.grade_batch(
        workflow_id="wf_stale_chk", payloads=[{**base_pkt, "alert_age_sec": 70.0}]
    )
    assert r_stale.pregate_bypasses == 1
    assert r_stale.verdicts[0].verdict == "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"


def test_wave1a_round3_edge_hardening_and_behavioral_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all Round 3 ledger, side, quote, rollover, radar, FIFO, and causal contracts."""
    import scripts.run_wsl_24x5_daemon as daemon

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")

    # 1. Reversed alias ordering both fail closed with CONTRADICTORY_SIDE_OVERRIDE_ALIASES.
    for overrides in (
        {"SELL": "NEUTRAL", "SHORT": "QUARANTINED"},
        {"SHORT": "QUARANTINED", "SELL": "NEUTRAL"},
        {"BUY": "NEUTRAL", "LONG": "QUARANTINED"},
        {"LONG": "QUARANTINED", "BUY": "NEUTRAL"},
    ):
        pol = {
            "symbol_rules": {
                "NVDA": {
                    "symbol": "NVDA",
                    "status": "NEUTRAL",
                    "notional_multiplier": "1.0",
                    "auto_leverage_allowed": True,
                    "side_overrides": overrides,
                    "quarantine_scope": "DIRECTIONAL",
                }
            }
        }
        gate = compounding_feedback.evaluate_symbol_feedback_gate(
            None,
            "NVDA",
            side="SHORT" if "SHORT" in overrides else "LONG",
            policy_override=pol,
            environment="LIVE",
        )
        assert gate["allowed"] is False
        assert "CONTRADICTORY_SIDE_OVERRIDE_ALIASES" in gate["reasons"]

    # 2. Malformed explicit sides fail closed in scanner, paper_farm, and daemon; SELL_SHORT works.
    base_meta = {
        "symbol": "NVDA",
        "price": 140.0,
        "daily_change_pct": 4.2,
        "dollar_vol": 250_000_000.0,
        "spread_bps": 4.0,
        "tod_rvol": 3.5,
        "mtf_summary": {
            "mtf_alignment_score": 88.0,
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 5,
        },
    }
    dec_bad = scanner.evaluate_decisive_moment_and_quality(
        {**base_meta, "side": "SIDEWAYS"}, environment="LIVE"
    )
    assert dec_bad["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert "INVALID_EXPLICIT_SIDE" in dec_bad["disarm_reasons"]

    gmr_bad = scanner.build_grand_market_ranking(
        [{**base_meta, "side": "SIDEWAYS"}],
        generated_at_utc="2026-12-08T15:00:00Z",
        scan_code_digest="a" * 64,
    )
    assert gmr_bad["top_candidates"] == []
    disarmed_nvda = [r for r in gmr_bad["disarmed_candidates"] if r["symbol"] == "NVDA"][0]
    assert disarmed_nvda["side"] == "UNKNOWN"
    assert disarmed_nvda["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert "INVALID_EXPLICIT_SIDE" in disarmed_nvda["disarm_reasons"]

    pf_bad = paper_farm.evaluate_mtf_decisive_entry(
        {**base_meta, "side": "SIDEWAYS", "mtf_aligned_count": 5}, environment="LIVE"
    )
    assert pf_bad["admitted"] is False
    assert pf_bad["side"] == "UNKNOWN"
    assert "INVALID_EXPLICIT_SIDE" in pf_bad["disarm_reasons"]

    pf_short = paper_farm.evaluate_mtf_decisive_entry(
        {**base_meta, "side": "SELL_SHORT", "mtf_aligned_count": 5}, environment="LIVE"
    )
    assert pf_short["side"] == "SHORT"
    assert (
        paper_farm.is_large_cap_opening_spike({**base_meta, "side": "SIDEWAYS"}, side=None) is False
    )

    # Daemon rejects explicit {"side": None} in enriched_nms_rows instead of inferring LONG.
    ext_bars = daemon._build_offline_sample_bars("prospective_paper").with_columns(
        pl.lit(2_500.0).alias("volume")
    )
    latest_ts = ext_bars["bar_ts_utc"].max()
    assert isinstance(latest_ts, datetime)
    with pytest.raises(RuntimeError, match="explicit alert side"):
        daemon.run_once(
            manifest_dir=tmp_path / "null_side_out",
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            external_bars_df=ext_bars,
            external_sip_bars=[],
            enriched_nms_rows={"NVDA": {"symbol": "NVDA", "side": None}},
            now_utc=latest_ts + timedelta(minutes=2),
        )

    # 3. FIFO calibration pin path fails closed immediately via O_NONBLOCK without hanging.
    fifo_path = tmp_path / "cal_pin.fifo"
    os.mkfifo(fifo_path)
    pin_doc, pin_raw, _pin_sha, pin_err = scanner._resolve_calibration_pin_inputs(
        calibration_pin_path=fifo_path,
        calibration_expected_sha256="a" * 64,
    )
    assert pin_doc is None and pin_raw is None and pin_err is not None

    # 4. Pending-only fetch preserves grading bars across session rollover.
    t_prev = datetime(2026, 12, 7, 20, 55, tzinfo=UTC)
    t_now = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    t_bar = datetime(2026, 12, 8, 14, 59, tzinfo=UTC)
    t_pending = datetime(2026, 12, 8, 14, 30, tzinfo=UTC)
    active_syms = ("NVDA", "AMD", "SMCI", "TSLA", "PLTR")
    raw_bars_map: dict[str, list[dict[str, Any]]] = {}
    for s in active_syms:
        raw_bars_map[s] = [
            {
                "t": t_prev.isoformat(),
                "o": 100.0,
                "h": 101.0,
                "l": 99.0,
                "c": 100.5,
                "v": 1000.0,
                "vw": 100.2,
            },
            {
                "t": t_bar.isoformat(),
                "o": 101.0,
                "h": 102.0,
                "l": 100.5,
                "c": 101.8,
                "v": 1500.0,
                "vw": 101.3,
            },
        ]
    # Pending symbol lacks prev_close and current-segment bars -> dropped from bars_df
    raw_bars_map["ORCL"] = [
        {
            "t": (t_pending + timedelta(minutes=m)).isoformat(),
            "o": 150.0,
            "h": 151.0,
            "l": 149.5,
            "c": 150.0 + m * 0.1,
            "v": 800.0,
            "vw": 150.0,
        }
        for m in range(10)
    ]

    class _FakeClient:
        def get_stock_bars(self, request_params: Any) -> dict[str, list[dict[str, Any]]]:
            return raw_bars_map

    monkeypatch.setattr(daemon, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token"))
    bars_df_roll, sip_bars_roll = daemon.fetch_alpaca_sip_bars(
        [*active_syms, "ORCL"],
        now_utc=t_now,
        bars_client_factory=lambda _k, _s: _FakeClient(),
        previous_close=datetime(2026, 12, 7, 21, 0, tzinfo=UTC),
    )
    assert "ORCL" not in set(bars_df_roll["symbol"].to_list())
    orcl_sip = [b for b in sip_bars_roll if b.symbol == "ORCL"]
    assert len(orcl_sip) == 10

    # 5. Forming-bar exclusion from ledger + clean confirmed replay + governance block replay.
    ledger_dir = tmp_path / "forming_and_gov"
    ledger_db = ledger_dir / "alert_ledger.sqlite3"
    chk_db = ledger_dir / "chk.sqlite3"
    ext_syms = tuple(sorted(set(ext_bars["symbol"].to_list())))
    # Tick while bar is still forming (open + 20s < open + 60s): 0 rows persisted, no poisoned chk.
    forming_now = latest_ts + timedelta(seconds=20)
    m_form = json.loads(
        daemon.run_once(
            manifest_dir=ledger_dir,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            external_bars_df=ext_bars,
            external_sip_bars=[],
            external_nbbo_spreads_bps={s: 3.0 for s in ext_syms},
            external_quote_timestamps_utc={s: forming_now - timedelta(seconds=1) for s in ext_syms},
            sec_offline_filings={s: [] for s in ext_syms},
            alert_ledger_db_path=ledger_db,
            checkpoint_db_path=chk_db,
            now_utc=forming_now,
        ).read_text(encoding="utf-8")
    )
    assert m_form["alert_ledger_summary"]["newly_emitted_count"] == 0
    assert m_form["alert_ledger_summary"]["total_ledger_alerts"] == 0
    assert m_form["durable_grader_summary"]["classifier_calls_this_run"] == 0

    # 45s later: bar confirms (open+65s -> close=open+60s, age=5s <= 45s) -> genuinely ADMITTED!
    confirm_now = latest_ts + timedelta(seconds=65)
    m_conf = json.loads(
        daemon.run_once(
            manifest_dir=ledger_dir,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            external_bars_df=ext_bars,
            external_sip_bars=[],
            external_nbbo_spreads_bps={s: 3.0 for s in ext_syms},
            external_quote_timestamps_utc={s: confirm_now - timedelta(seconds=1) for s in ext_syms},
            sec_offline_filings={s: [] for s in ext_syms},
            alert_ledger_db_path=ledger_db,
            checkpoint_db_path=chk_db,
            now_utc=confirm_now,
        ).read_text(encoding="utf-8")
    )
    assert m_conf["alert_ledger_summary"]["newly_emitted_count"] == 6
    assert m_conf["pregate_summary"]["passed_items"] == 6
    assert m_conf["durable_grader_summary"]["classifier_calls_this_run"] == 6
    assert all(
        a["graded_verdict"] != "BLOCK_GOVERNANCE_OR_PIT_VIOLATION" for a in m_conf["sample_alerts"]
    )

    # Replay 45s later (open+110s -> alert_age = 50s > MAX_ALERT_AGE_SEC=45s) -> fresh DetPreGate
    # governance block overrides ADMIT and persists durably in alert_grading_queue.
    stale_replay_now = latest_ts + timedelta(seconds=110)
    m_stale = json.loads(
        daemon.run_once(
            manifest_dir=ledger_dir,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            external_bars_df=ext_bars,
            external_sip_bars=[],
            external_nbbo_spreads_bps={s: 3.0 for s in ext_syms},
            external_quote_timestamps_utc={
                s: stale_replay_now - timedelta(seconds=1) for s in ext_syms
            },
            sec_offline_filings={s: [] for s in ext_syms},
            alert_ledger_db_path=ledger_db,
            checkpoint_db_path=chk_db,
            now_utc=stale_replay_now,
        ).read_text(encoding="utf-8")
    )
    assert m_stale["alert_ledger_summary"]["newly_emitted_count"] == 0
    assert all(
        a["graded_verdict"] == "BLOCK_GOVERNANCE_OR_PIT_VIOLATION" for a in m_stale["sample_alerts"]
    )

    # Non-monotone replay ADMIT -> BLOCK -> ADMIT must fail closed (P1-C), as must bool/int drift.
    ledger_chk = AppendOnlyAlertLedger(ledger_db)
    ev0 = SipAlertEvent(
        case_id=m_conf["sample_alerts"][0]["case_id"],
        symbol=m_conf["sample_alerts"][0]["symbol"],
        alert_ts_utc=datetime.fromisoformat(m_conf["sample_alerts"][0]["alert_decision_ts_utc"]),
        entry_price=Decimal(
            str(
                ext_bars.filter(
                    (pl.col("symbol") == m_conf["sample_alerts"][0]["symbol"])
                    & (pl.col("bar_ts_utc") == latest_ts)
                )["close"][0]
            )
        ),
        side=m_conf["sample_alerts"][0]["side"],
    )
    with pytest.raises(RuntimeError, match="conflicting alert replay"):
        ledger_chk.append_alerts(
            records=[(ev0, m_conf["sample_alerts"][0])],
            mode="prospective_paper",
            feed="external_bars",
            scan_code_digest=m_conf["scan_code_digest"],
            emitted_at_utc=stale_replay_now,
        )
    type_drift_row = {**m_stale["sample_alerts"][0], "day_event_crowding_count": True}
    with pytest.raises(RuntimeError, match="conflicting alert replay"):
        ledger_chk.append_alerts(
            records=[(ev0, type_drift_row)],
            mode="prospective_paper",
            feed="external_bars",
            scan_code_digest=m_stale["scan_code_digest"],
            emitted_at_utc=stale_replay_now,
        )

    # Exact close-stamped grading at +5m, +15m, +60m + revised-price replay immutability.
    entry_nvda = Decimal(
        str(
            ext_bars.filter((pl.col("symbol") == "NVDA") & (pl.col("bar_ts_utc") == latest_ts))[
                "close"
            ][0]
        )
    )
    # bar_close=latest_ts+1m; +5m close-stamp uses bar_open=latest_ts+5m (close +6m)
    sip_exact = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=latest_ts + timedelta(minutes=5),
            close=entry_nvda * Decimal("1.01"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=latest_ts + timedelta(minutes=15),
            close=entry_nvda * Decimal("1.02"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=latest_ts + timedelta(minutes=60),
            close=entry_nvda * Decimal("1.05"),
        ),
    ]
    grade_now = latest_ts + timedelta(minutes=62)
    m_grade = json.loads(
        daemon.run_once(
            manifest_dir=ledger_dir,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            external_bars_df=ext_bars,
            external_sip_bars=sip_exact,
            external_nbbo_spreads_bps={s: 3.0 for s in ext_syms},
            external_quote_timestamps_utc={s: grade_now - timedelta(seconds=1) for s in ext_syms},
            sec_offline_filings={s: [] for s in ext_syms},
            alert_ledger_db_path=ledger_db,
            checkpoint_db_path=chk_db,
            now_utc=grade_now,
        ).read_text(encoding="utf-8")
    )
    assert m_grade["sip_forward_summary"]["horizon_5m"]["n_graded"] == 1
    assert Decimal(m_grade["sip_forward_summary"]["horizon_5m"]["mean_bps"]) == Decimal("100")
    assert Decimal(m_grade["sip_forward_summary"]["horizon_15m"]["mean_bps"]) == Decimal("200")
    assert Decimal(m_grade["sip_forward_summary"]["horizon_60m"]["mean_bps"]) == Decimal("500")

    # Revised-price replay must NOT overwrite or recount committed horizons.
    sip_revised = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=latest_ts + timedelta(minutes=5),
            close=entry_nvda * Decimal("0.50"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=latest_ts + timedelta(minutes=15),
            close=entry_nvda * Decimal("0.50"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=latest_ts + timedelta(minutes=60),
            close=entry_nvda * Decimal("0.50"),
        ),
    ]
    m_rev = json.loads(
        daemon.run_once(
            manifest_dir=ledger_dir,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            external_bars_df=ext_bars,
            external_sip_bars=sip_revised,
            external_nbbo_spreads_bps={s: 3.0 for s in ext_syms},
            external_quote_timestamps_utc={s: grade_now - timedelta(seconds=1) for s in ext_syms},
            sec_offline_filings={s: [] for s in ext_syms},
            alert_ledger_db_path=ledger_db,
            checkpoint_db_path=chk_db,
            now_utc=grade_now,
        ).read_text(encoding="utf-8")
    )
    assert m_rev["alert_ledger_summary"]["newly_graded_count"] == 0
    assert m_rev["sip_forward_summary"]["horizon_5m"]["n_graded"] == 0
    assert Decimal(
        m_rev["alert_ledger_summary"]["committed_cumulative_summary"]["horizon_5m"]["mean_bps"]
    ) == Decimal("100")

    # 6. Synthetic replay non-recounting & causal synthetic provenance (now_utc=14:35Z).
    syn_dir = tmp_path / "syn_replay"
    syn_now_full = datetime(2026, 12, 8, 16, 34, 0, tzinfo=UTC)
    s1 = json.loads(
        daemon.run_once(
            manifest_dir=syn_dir,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            now_utc=syn_now_full,
        ).read_text(encoding="utf-8")
    )
    s2 = json.loads(
        daemon.run_once(
            manifest_dir=syn_dir,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            now_utc=syn_now_full,
        ).read_text(encoding="utf-8")
    )
    assert s1["alert_ledger_summary"]["newly_graded_count"] == 6
    assert s1["sip_forward_summary"]["horizon_5m"]["n_graded"] == 6
    assert s2["alert_ledger_summary"]["newly_graded_count"] == 0
    assert s2["sip_forward_summary"]["horizon_5m"]["n_graded"] == 0
    assert s2["alert_ledger_summary"]["committed_cumulative_summary"]["horizon_5m"]["n_graded"] == 6

    syn_early = datetime(2026, 12, 8, 14, 35, 0, tzinfo=UTC)
    s_early = json.loads(
        daemon.run_once(
            manifest_dir=tmp_path / "syn_early",
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            now_utc=syn_early,
        ).read_text(encoding="utf-8")
    )
    assert datetime.fromisoformat(s_early["source_latest_bar_utc"]) <= syn_early
    assert s_early["source_freshness_sec"] >= 0.0

    # 7. External naive & future (+3s) quote timestamps rejected in run_once -> 0/6 pre-gate passes.
    for bad_q_map in (
        {s: confirm_now.replace(tzinfo=None) for s in ext_syms},
        {s: confirm_now + timedelta(seconds=3) for s in ext_syms},
    ):
        q_out = json.loads(
            daemon.run_once(
                manifest_dir=tmp_path / f"bad_q_{len(str(bad_q_map))}_{id(bad_q_map)}",
                mode="prospective_paper",
                repo_root=REPO_ROOT,
                external_bars_df=ext_bars,
                external_sip_bars=[],
                external_nbbo_spreads_bps={s: 3.0 for s in ext_syms},
                external_quote_timestamps_utc=bad_q_map,
                sec_offline_filings={s: [] for s in ext_syms},
                now_utc=confirm_now,
            ).read_text(encoding="utf-8")
        )
        assert q_out["pregate_summary"]["passed_items"] == 0

    # External future snapshot rows truncated causally so source_latest_bar_utc <= now_utc.
    fut_eval_now = latest_ts - timedelta(minutes=1)
    m_fut = json.loads(
        daemon.run_once(
            manifest_dir=tmp_path / "fut_snap",
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            external_bars_df=ext_bars,
            external_sip_bars=[],
            now_utc=fut_eval_now,
        ).read_text(encoding="utf-8")
    )
    assert datetime.fromisoformat(m_fut["source_latest_bar_utc"]) <= fut_eval_now
    assert m_fut["source_freshness_sec"] >= 0.0

    # 8. Radar 5/6 cohort preserved; forged band count & provenance rejected.
    as_of = "2026-12-08T15:30:10+00:00"
    cands = _sample_nms_candidates(include_full_telemetry=True)
    cands_5of6 = copy.deepcopy(cands)
    cands_5of6[0].pop("bar_ts_utc")
    gmr_5of6 = scanner.build_grand_market_ranking(
        cands_5of6, generated_at_utc=as_of, scan_code_digest="d" * 64
    )
    assert gmr_5of6["h128_detpregate_summary"]["cohort_valid"] is True
    assert gmr_5of6["h128_detpregate_summary"]["pregate_passed_count"] == 5

    dir_5of6 = tmp_path / "radar_5of6"
    dir_5of6.mkdir()
    term_5of6 = build_terminal_generation_manifest(
        manifest_dir=dir_5of6,
        focused_symbol="AMD",
        asof_utc=as_of,
        ranking_manifest=gmr_5of6,
    )
    rad_5of6 = build_linked_radar_rows(
        manifest=term_5of6, manifest_dir=dir_5of6, ranking_manifest=gmr_5of6
    )
    assert rad_5of6["h128_detpregate_summary"]["cohort_valid"] is True
    assert rad_5of6["h128_detpregate_summary"]["pregate_passed_count"] == 5
    assert rad_5of6["h128_detpregate_summary"]["pregate_blocked_count"] == 1

    # Independent band-count mutation invalidates radar cohort.
    gmr_band_mut = copy.deepcopy(gmr_5of6)
    gmr_band_mut["h128_detpregate_summary"]["calm_admit_count"] = (
        gmr_band_mut["h128_detpregate_summary"]["calm_admit_count"] + 1
    )
    rad_band_mut = build_linked_radar_rows(
        manifest=term_5of6, manifest_dir=dir_5of6, ranking_manifest=gmr_band_mut
    )
    assert rad_band_mut["h128_detpregate_summary"]["cohort_valid"] is False
    assert rad_band_mut["h128_detpregate_summary"]["pregate_passed_count"] == 0

    # Manifest provenance forgery (mismatched scan_code_digest in movers_telemetry) rejected.
    forge_dir = tmp_path / "forge_provenance"
    forge_dir.mkdir()
    (forge_dir / "extreme_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": as_of,
                "scan_code_digest": "f" * 64,
                "movers": [{"symbol": "NVDA", "spread_bps": 4.0, "ret_1m_pct": 0.5}],
            }
        ),
        encoding="utf-8",
    )
    loaded_idx = _load_movers_telemetry_index(
        forge_dir,
        expected_generated_at_utc=as_of,
        expected_scan_code_digest="d" * 64,
    )
    assert loaded_idx == {}


def test_wave1a_round4_adversarial_closure(tmp_path: Path) -> None:
    """Verify Round 4 P1-A..P1-G and P2-2 fixes behaviorally end-to-end."""
    # P1-A: Explicit None, False, 0, "", "   " sides fail closed across scanner & paper_farm.
    base_meta = {
        "symbol": "NVDA",
        "price": 140.0,
        "daily_change_pct": 4.2,
        "dollar_vol": 250_000_000.0,
        "spread_bps": 4.0,
        "tod_rvol": 3.5,
        "mtf_summary": {
            "mtf_alignment_score": 88.0,
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 5,
        },
        "mtf_aligned_count": 5,
    }
    for bad_val in (None, False, 0, "", "   "):
        dec = scanner.evaluate_decisive_moment_and_quality(
            {**base_meta, "side": bad_val}, environment="LIVE"
        )
        assert dec["confidence_tier"] == "DISARMED_FALSE_ALARM", bad_val
        assert "INVALID_EXPLICIT_SIDE" in dec["disarm_reasons"], bad_val

        gmr = scanner.build_grand_market_ranking(
            [{**base_meta, "side": bad_val}],
            generated_at_utc="2026-12-08T15:00:00Z",
            scan_code_digest="a" * 64,
        )
        assert gmr["top_candidates"] == [], bad_val
        assert gmr["disarmed_candidates"][0]["side"] == "UNKNOWN", bad_val

        pf = paper_farm.evaluate_mtf_decisive_entry(
            {**base_meta, "side": bad_val}, environment="LIVE"
        )
        assert pf["admitted"] is False, bad_val
        assert pf["side"] == "UNKNOWN", bad_val
        assert paper_farm.is_large_cap_opening_spike({**base_meta, "side": bad_val}) is False

    # P1-B: Radar rejects forged partial (5 rows claiming cohort_size=6) & oversize (99) cohorts.
    as_of = "2026-12-08T15:30:10+00:00"
    cands = _sample_nms_candidates(include_full_telemetry=True)
    gmr_ok = scanner.build_grand_market_ranking(
        cands, generated_at_utc=as_of, scan_code_digest="e" * 64
    )
    rad_dir = tmp_path / "radar_r4"
    rad_dir.mkdir()
    for bad_size, drop_one in ((6, True), (99, False)):
        forged = copy.deepcopy(gmr_ok)
        drop_sym = forged["top_candidates"][-1]["symbol"] if drop_one else None
        for bucket in (
            "top_candidates",
            "landscape_extreme_movers",
            "lossless_high_liq_mid_large_caps",
            "disarmed_candidates",
        ):
            items = [
                r
                for r in (forged.get(bucket) or [])
                if drop_sym is None or r.get("symbol") != drop_sym
            ]
            for row in items:
                if isinstance(row.get("h128_detpregate"), dict):
                    row["h128_detpregate"]["cohort_size"] = bad_size
            forged[bucket] = items
        for tk, trows in (forged.get("tracks") or {}).items():
            filtered = [r for r in (trows or []) if drop_sym is None or r.get("symbol") != drop_sym]
            for row in filtered:
                if isinstance(row.get("h128_detpregate"), dict):
                    row["h128_detpregate"]["cohort_size"] = bad_size
            forged["tracks"][tk] = filtered
        forged.pop("h128_detpregate_summary", None)
        tm = build_terminal_generation_manifest(
            manifest_dir=rad_dir,
            focused_symbol="NVDA",
            asof_utc=as_of,
            ranking_manifest=forged,
        )
        rr = build_linked_radar_rows(manifest=tm, manifest_dir=rad_dir, ranking_manifest=forged)
        assert rr["h128_detpregate_summary"]["cohort_valid"] is False
        assert rr["h128_detpregate_summary"]["pregate_passed_count"] == 0

    # P1-E + P2-2: Minute-14 evaluation commits ONLY +5m (not premature +15m) & reports shortfall;
    # minute-15 evaluation commits the real -100 bps +15m return!
    t0 = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)
    led = AppendOnlyAlertLedger(tmp_path / "horizon_mat.sqlite3")
    ev = SipAlertEvent(
        case_id="case_mat_nvda",
        symbol="NVDA",
        alert_ts_utc=t0,
        entry_price=Decimal("100.00"),
        side="LONG",
    )
    led.append_alerts(
        records=[(ev, {"case_id": ev.case_id, "symbol": "NVDA", "graded_verdict": "ADMIT"})],
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=t0,
    )
    bars_m14 = [
        SipBar(symbol="NVDA", bar_ts_utc=t0 + timedelta(minutes=5), close=Decimal("101.00")),
        SipBar(symbol="NVDA", bar_ts_utc=t0 + timedelta(minutes=14), close=Decimal("102.00")),
    ]
    t14 = t0 + timedelta(minutes=14)
    out_m14, _ = grade_sip_forward_outcomes([ev], bars_m14, mode="prospective_paper")
    n14, projs14 = led.record_graded_outcomes_detailed(
        out_m14, graded_at_utc=t14, max_bar_ts_by_symbol={"NVDA": t14}
    )
    assert n14 == 1
    assert projs14[0].fwd_5m_bps == Decimal("100")
    assert projs14[0].fwd_15m_bps is None
    assert projs14[0].horizon_shortfall == ("+15m", "+60m")
    cum14 = led.summarize_committed_outcomes(mode="prospective_paper")
    assert cum14.n_horizon_shortfall == 1
    assert cum14.horizon_15m.n_graded == 0

    bars_m15 = [
        *bars_m14,
        SipBar(symbol="NVDA", bar_ts_utc=t0 + timedelta(minutes=15), close=Decimal("99.00")),
    ]
    t15 = t0 + timedelta(minutes=15)
    out_m15, _ = grade_sip_forward_outcomes([ev], bars_m15, mode="prospective_paper")
    n15, projs15 = led.record_graded_outcomes_detailed(
        out_m15, graded_at_utc=t15, max_bar_ts_by_symbol={"NVDA": t15}
    )
    assert n15 == 1
    assert projs15[0].fwd_15m_bps == Decimal("-100")
    cum15 = led.summarize_committed_outcomes(mode="prospective_paper")
    assert cum15.horizon_15m.n_graded == 1
    assert cum15.horizon_15m.mean_bps == Decimal("-100")

    # P1-F: Optimistic claimed alert_age_sec=0.0 cannot override a 550s-old bar timestamp.
    stale_cands = [
        {**c, "bar_ts_utc": "2026-12-08T15:20:00+00:00", "alert_age_sec": 0.0} for c in cands
    ]
    projs_stale, sum_stale = alert_pregate.evaluate_nms_cross_section_h128_pregate(
        candidates=stale_cands, as_of_utc=as_of, scan_code_digest="a" * 64
    )
    assert sum_stale["pregate_passed_count"] == 0
    assert all("ALERT_AGE_OUT_OF_BOUNDS" in p["pregate_reason_codes"] for p in projs_stale.values())

    # P1-G: Missing SEC source (`offline_empty_fail_closed`) marks symbols unverified, not clean.
    empty_sec_dir = tmp_path / "missing_sec_parquet"
    empty_sec_dir.mkdir()
    _, sec_meta_empty = resolve_pit_sec_flags(
        ["NVDA", "AMD"],
        as_of_utc=t0,
        mode="prospective_paper",
        sec_parquet_dir=empty_sec_dir,
        sec_offline_filings=None,
    )
    assert sec_meta_empty["source"] == "offline_empty_fail_closed"
    assert sec_meta_empty["edgar_loader_ok"] is False
    assert sec_meta_empty["pit_safe"] is False
    assert set(sec_meta_empty["unverified_symbols"]) == {"NVDA", "AMD"}


def test_wave1a_round5_final_closure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Round 5 P1-A, P1-H, P1-I, P2-A, and P2-B fixes behaviorally."""
    from tier0_sota.live.durable_alert_grader import (
        FROZEN_R5_PROGRAM_SHA256,
        DurableAlertBatchGrader,
        classify_r5_deterministic_offline,
    )

    # P1-A: _merge_first_hint_rows preserves explicit side=None & detects directional conflict.
    snap_meta = {
        "NVDA": {
            "symbol": "NVDA",
            "side": "BUY",
            "last_price": 140.0,
            "dollar_vol": 250_000_000.0,
            "spread_bps": 4.0,
            "tod_rvol": 3.5,
            "daily_change_pct": 4.2,
            "mtf_summary": {
                "mtf_alignment_score": 88.0,
                "intervals_aligned_long": 5,
                "intervals_aligned_short": 5,
            },
        }
    }
    gmr_null_merged = scanner.build_grand_market_ranking(
        [{"symbol": "NVDA", "side": None}],
        snap_meta=snap_meta,
        generated_at_utc="2026-12-08T15:00:00Z",
        scan_code_digest="a" * 64,
    )
    assert gmr_null_merged["top_candidates"] == []
    assert gmr_null_merged["disarmed_candidates"][0]["side"] == "UNKNOWN"
    assert "INVALID_EXPLICIT_SIDE" in gmr_null_merged["disarmed_candidates"][0]["disarm_reasons"]

    gmr_conflict_merged = scanner.build_grand_market_ranking(
        [{"symbol": "NVDA", "side": "SELL"}],
        snap_meta=snap_meta,
        generated_at_utc="2026-12-08T15:00:00Z",
        scan_code_digest="a" * 64,
    )
    assert gmr_conflict_merged["top_candidates"] == []
    assert gmr_conflict_merged["disarmed_candidates"][0]["side"] == "UNKNOWN"

    # P1-H: Newly asserted halt_proximity_flag=True overrides cached ADMIT without duplicate calls.
    grader = DurableAlertBatchGrader(
        tmp_path / "halt_chk.sqlite3",
        mode="prospective_paper",
        classifier=classify_r5_deterministic_offline,
        r5_sha256=FROZEN_R5_PROGRAM_SHA256,
    )
    pkt = {
        "schema": alert_pregate.ALERT_PACKET_V3_SCHEMA,
        "case_id": "halt_case_nvda",
        "symbol": "NVDA",
        "filed_at_utc": "2026-12-08T15:00:00+00:00",
        "bar_ts_utc": "2026-12-08T15:05:00+00:00",
        "session_bucket": "RTH_CORE",
        "trigger_family": "BREAKOUT_1M_V3",
        "lane": alert_pregate.ALLOWED_PAPER_LANE,
        "xs_pct_rank_1m": 0.45,
        "xs_rank_jump_3m": 0.12,
        "xs_rank_jump": 0.12,
        "xs_pct_rank_sec": None,
        "rvol_at_time": 2.8,
        "vwap_dist_atr": 0.4,
        "spread_bps": 4.0,
        "sec_flag": "NONE",
        "halt_proximity_flag": False,
        "day_event_crowding_count": 1,
        "barstate_isconfirmed": True,
        "alert_age_sec": 10.0,
        "clock_skew_sec": 0.1,
        "coverage_manifest_readable": True,
        "port": alert_pregate.ALLOWED_PAPER_PORT,
        "daily_change_pct": 3.0,
        "ret_from_open_pct": 1.2,
        "upper_wick_frac": 0.15,
        "rule612_risk_pct": "1.00",
        "daily_dd_pct": "-0.25",
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "h128_orientation": H128_ORIENTATION,
        "order_eligible": False,
    }
    r1 = grader.grade_batch(workflow_id="wf_halt", payloads=[pkt])
    assert r1.verdicts[0].verdict == "ADMIT_HIGH_PF_FOLLOWTHROUGH"
    r2 = grader.grade_batch(workflow_id="wf_halt", payloads=[{**pkt, "halt_proximity_flag": True}])
    assert r2.verdicts[0].verdict == "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP"
    assert r2.duplicate_classifier_calls == 0
    # Un-halting on replay stays suppressed (monotone).
    r3 = grader.grade_batch(workflow_id="wf_halt", payloads=[pkt])
    assert r3.verdicts[0].verdict == "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP"

    # P1-I: 10 newer Form 4s cannot hide an older 424B5; unparseable marks unverified;
    # attributable adverse scanner dilution overrides exempt SEC filing.
    as_of_dt = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)
    filings_11 = [
        {
            "form": "4",
            "filed": "2026-12-08",
            "accepted_at_utc": (as_of_dt - timedelta(hours=i + 1)).isoformat(),
            "items": "",
        }
        for i in range(10)
    ] + [
        {
            "form": "424B5",
            "filed": "2026-12-01",
            "accepted_at_utc": (as_of_dt - timedelta(days=5)).isoformat(),
            "items": "AT-THE-MARKET EQUITY OFFERING",
        }
    ]
    flags_11, meta_11 = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"NVDA": filings_11},
    )
    assert flags_11["NVDA"][0] == "ATM_424B5_DILUTION"
    assert meta_11["pit_safe"] is True

    _, meta_bad_ts = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={
            "NVDA": [{"form": "424B5", "filed": "2026-12-01", "accepted_at_utc": "NOT_A_DATE"}]
        },
    )
    assert meta_bad_ts["pit_safe"] is False
    assert "NVDA" in meta_bad_ts["unverified_symbols"]

    flags_override, meta_override = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={
            "NVDA": [
                {
                    "form": "424B5",
                    "filed": "2026-12-02",
                    "accepted_at_utc": (as_of_dt - timedelta(days=4)).isoformat(),
                    "items": "SENIOR NOTES DUE 2035",
                }
            ]
        },
        enriched_nms_rows={
            "NVDA": {
                "symbol": "NVDA",
                "sec_flag": "ATM_424B5_DILUTION",
                "sec_filing_ts_utc": (as_of_dt - timedelta(hours=2)).isoformat(),
            }
        },
    )
    assert flags_override["NVDA"][0] == "ATM_424B5_DILUTION"
    assert meta_override["pit_safe"] is True

    # P2-A: 6 valid candidates + 1 $1 snapshot-only symbol keeps scanner & radar aligned (6/6).
    as_of = "2026-12-08T15:30:10+00:00"
    cands6 = _sample_nms_candidates(include_full_telemetry=True)
    snap_with_penny = {
        "PENNY": {
            "symbol": "PENNY",
            "last_price": 1.0,
            "dollar_vol": 100_000.0,
            "daily_change_pct": 12.0,
            "ret_1m_pct": 1.0,
            "bar_ts_utc": "2026-12-08T15:29:00+00:00",
        }
    }
    gmr_p2a = scanner.build_grand_market_ranking(
        cands6,
        snap_meta=snap_with_penny,
        generated_at_utc=as_of,
        scan_code_digest="a" * 64,
    )
    assert gmr_p2a["h128_detpregate_summary"]["evaluated_count"] == 6
    assert gmr_p2a["h128_detpregate_summary"]["pregate_passed_count"] == 6
    rad_dir = tmp_path / "radar_p2a"
    rad_dir.mkdir()
    tm = build_terminal_generation_manifest(
        manifest_dir=rad_dir,
        focused_symbol="NVDA",
        asof_utc=as_of,
        ranking_manifest=gmr_p2a,
    )
    rad_p2a = build_linked_radar_rows(manifest=tm, manifest_dir=rad_dir, ranking_manifest=gmr_p2a)
    assert rad_p2a["h128_detpregate_summary"]["cohort_valid"] is True
    assert rad_p2a["h128_detpregate_summary"]["pregate_passed_count"] == 6

    # P2-B: fetch_alpaca_sip_nbbo_quotes validates against post-fetch clock when now_utc=None.
    import scripts.run_wsl_24x5_daemon as daemon_mod

    t_start = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)
    t_quote = t_start + timedelta(seconds=2)
    t_receipt = t_start + timedelta(seconds=3)
    clock_state = {"now": t_start}

    class _AdvancingQuoteClient:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, dict[str, Any]]:
            # Simulate network retrieval taking 3s while exchange quote was emitted at +2s.
            clock_state["now"] = t_receipt
            return {
                sym: {"bp": 100.0, "ap": 100.04, "t": t_quote.isoformat()}
                for sym in ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
            }

    class _MockDt(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _MockDt:
            return cls.fromtimestamp(clock_state["now"].timestamp(), tz)

    with monkeypatch.context() as mp:
        mp.setattr(daemon_mod, "datetime", _MockDt)
        sp_post, ts_post = fetch_alpaca_sip_nbbo_quotes(
            ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA"),
            client=_AdvancingQuoteClient(),
            now_utc=None,
        )
    assert len(sp_post) == 6
    assert len(ts_post) == 6
    skew_val, _ = measure_clock_skew_sec(
        eval_now_utc=t_receipt, server_timestamps_utc=list(ts_post.values())
    )
    assert skew_val == -1.0


def test_wave1a_round6_adversarial_closure(tmp_path: Path) -> None:
    """Verify Round 6 P1-H, P1-I, and P2-A precomputed fixes behaviorally."""
    from tier0_sota.live.durable_alert_grader import (
        FROZEN_R5_PROGRAM_SHA256,
        DurableAlertBatchGrader,
        PostAlertGradedVerdict,
        classify_r5_deterministic_offline,
    )

    # P1-H: record_classifier_verdict cannot overwrite SUPPRESS with ADMIT, keeps dup accounting,
    # and confirmed schema-valid governance blocks persist non-null evidence_sha256.
    chk_path = tmp_path / "r6_chk.sqlite3"
    grader = DurableAlertBatchGrader(
        chk_path,
        mode="prospective_paper",
        classifier=classify_r5_deterministic_offline,
        r5_sha256=FROZEN_R5_PROGRAM_SHA256,
    )
    pkt = {
        "schema": alert_pregate.ALERT_PACKET_V3_SCHEMA,
        "case_id": "r6_halt_case",
        "symbol": "NVDA",
        "filed_at_utc": "2026-12-08T15:00:00+00:00",
        "bar_ts_utc": "2026-12-08T15:05:00+00:00",
        "session_bucket": "RTH_CORE",
        "trigger_family": "BREAKOUT_1M_V3",
        "lane": alert_pregate.ALLOWED_PAPER_LANE,
        "xs_pct_rank_1m": 0.45,
        "xs_rank_jump_3m": 0.12,
        "xs_rank_jump": 0.12,
        "xs_pct_rank_sec": None,
        "rvol_at_time": 2.8,
        "vwap_dist_atr": 0.4,
        "spread_bps": 4.0,
        "sec_flag": "NONE",
        "halt_proximity_flag": False,
        "day_event_crowding_count": 1,
        "barstate_isconfirmed": True,
        "alert_age_sec": 10.0,
        "clock_skew_sec": 0.1,
        "coverage_manifest_readable": True,
        "port": alert_pregate.ALLOWED_PAPER_PORT,
        "daily_change_pct": 3.0,
        "ret_from_open_pct": 1.2,
        "upper_wick_frac": 0.15,
        "rule612_risk_pct": "1.00",
        "daily_dd_pct": "-0.25",
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "h128_orientation": H128_ORIENTATION,
        "order_eligible": False,
    }
    grader.grade_batch(workflow_id="wf_r6", payloads=[pkt])
    r_halt = grader.grade_batch(
        workflow_id="wf_r6", payloads=[{**pkt, "halt_proximity_flag": True}]
    )
    assert r_halt.verdicts[0].verdict == "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP"
    # Delayed out-of-order ADMIT recording cannot clobber SUPPRESS, but increments duplicate calls.
    calls = grader.record_classifier_verdict(
        workflow_id="wf_r6",
        verdict=PostAlertGradedVerdict(
            verdict="ADMIT_HIGH_PF_FOLLOWTHROUGH",
            order_eligible=False,
            rationale="Delayed stale ADMIT.",
            pregate_bypass=False,
            case_id="r6_halt_case",
            r5_sha256=FROZEN_R5_PROGRAM_SHA256,
        ),
    )
    assert calls == 2
    r_after = grader.grade_batch(
        workflow_id="wf_r6", payloads=[{**pkt, "halt_proximity_flag": True}]
    )
    assert r_after.verdicts[0].verdict == "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP"
    assert r_after.duplicate_classifier_calls == 1

    # Confirmed schema-valid governance block stores non-null 64-hex evidence_sha256.
    grader.grade_batch(
        workflow_id="wf_r6_gov",
        payloads=[{**pkt, "case_id": "r6_gov_block", "coverage_manifest_readable": False}],
    )
    with sqlite3.connect(str(chk_path)) as con:
        ev_row = con.execute(
            "SELECT evidence_sha256 FROM alert_grade_checkpoints WHERE case_id = 'r6_gov_block'"
        ).fetchone()
    assert ev_row is not None and isinstance(ev_row[0], str) and len(ev_row[0]) == 64

    # P1-I: Order-independent timestamp validation (adverse first, naive second -> pit_safe=False)
    # and attributable dilution_risk_flag=True overriding exempt sec_flag.
    as_of_dt = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)
    adv_filing = {
        "form": "424B5",
        "filed": "2026-12-01",
        "accepted_at_utc": (as_of_dt - timedelta(days=2)).isoformat(),
        "items": "AT-THE-MARKET EQUITY OFFERING",
    }
    naive_filing = {
        "form": "8-K",
        "filed": "2026-12-02",
        "accepted_at_utc": "2026-12-02T15:00:00",
        "items": "",
    }
    for ordered_filings in ([adv_filing, naive_filing], [naive_filing, adv_filing]):
        f_map, m_map = resolve_pit_sec_flags(
            ["NVDA"],
            as_of_utc=as_of_dt,
            mode="prospective_paper",
            sec_offline_filings={"NVDA": ordered_filings},
        )
        assert f_map["NVDA"][0] == "ATM_424B5_DILUTION"
        assert m_map["pit_safe"] is False

    f_dil, m_dil = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"NVDA": []},
        enriched_nms_rows={
            "NVDA": {
                "symbol": "NVDA",
                "sec_flag": "STRAIGHT_DEBT_424B5",
                "dilution_risk_flag": True,
                "sec_filing_ts_utc": (as_of_dt - timedelta(hours=1)).isoformat(),
            }
        },
    )
    assert f_dil["NVDA"][0] == "SHELF_TAKEDOWN_DILUTIVE"
    assert m_dil["pit_safe"] is True

    # P2-A: Precomputed 7-symbol H128 input (6 valid + 1 $1 snapshot-only) reconciles to 6/6.
    as_of = "2026-12-08T15:30:10+00:00"
    cands6 = _sample_nms_candidates(include_full_telemetry=True)
    snap_penny = {
        "PENNY": {
            "symbol": "PENNY",
            "last_price": 1.0,
            "dollar_vol": 100_000.0,
            "daily_change_pct": 12.0,
            "ret_1m_pct": 1.0,
            "bar_ts_utc": "2026-12-08T15:29:00+00:00",
        }
    }
    unfiltered_by_sym, unfiltered_sum = alert_pregate.evaluate_nms_cross_section_h128_pregate(
        candidates=cands6,
        snap_meta=snap_penny,
        as_of_utc=as_of,
        scan_code_digest="a" * 64,
    )
    assert unfiltered_sum["evaluated_count"] == 7
    gmr_pre = scanner.build_grand_market_ranking(
        cands6,
        snap_meta=snap_penny,
        generated_at_utc=as_of,
        scan_code_digest="a" * 64,
        h128_pregate_by_symbol=unfiltered_by_sym,
        h128_pregate_summary=unfiltered_sum,
    )
    assert gmr_pre["h128_detpregate_summary"]["evaluated_count"] == 6
    assert gmr_pre["h128_detpregate_summary"]["pregate_passed_count"] == 6
    rad_dir = tmp_path / "radar_r6_pre"
    rad_dir.mkdir()
    tm = build_terminal_generation_manifest(
        manifest_dir=rad_dir,
        focused_symbol="NVDA",
        asof_utc=as_of,
        ranking_manifest=gmr_pre,
    )
    rad_pre = build_linked_radar_rows(manifest=tm, manifest_dir=rad_dir, ranking_manifest=gmr_pre)
    assert rad_pre["h128_detpregate_summary"]["cohort_valid"] is True
    assert rad_pre["h128_detpregate_summary"]["pregate_passed_count"] == 6


def test_wave1a_round7_atomic_checkpoints_and_sec_manifest_boundary(tmp_path: Path) -> None:
    """Verify Round 7 atomic checkpoint monotonicity, evidence backfill, and SEC boundary."""
    from tier0_sota.live.durable_alert_grader import (
        FROZEN_R5_PROGRAM_SHA256,
        DurableAlertBatchGrader,
        PostAlertGradedVerdict,
        classify_r5_deterministic_offline,
    )

    # 1. In-flight classifier racing with concurrent BLOCK returns persisted BLOCK (never ADMIT).
    chk_path = tmp_path / "r7_atomic.sqlite3"
    base_pkt = {
        "schema": alert_pregate.ALERT_PACKET_V3_SCHEMA,
        "case_id": "r7_race_case",
        "symbol": "NVDA",
        "filed_at_utc": "2026-12-08T15:00:00+00:00",
        "bar_ts_utc": "2026-12-08T15:05:00+00:00",
        "session_bucket": "RTH_CORE",
        "trigger_family": "BREAKOUT_1M_V3",
        "lane": alert_pregate.ALLOWED_PAPER_LANE,
        "xs_pct_rank_1m": 0.45,
        "xs_rank_jump_3m": 0.12,
        "xs_rank_jump": 0.12,
        "xs_pct_rank_sec": None,
        "rvol_at_time": 2.8,
        "vwap_dist_atr": 0.4,
        "spread_bps": 4.0,
        "sec_flag": "NONE",
        "halt_proximity_flag": False,
        "day_event_crowding_count": 1,
        "barstate_isconfirmed": True,
        "alert_age_sec": 10.0,
        "clock_skew_sec": 0.1,
        "coverage_manifest_readable": True,
        "port": alert_pregate.ALLOWED_PAPER_PORT,
        "daily_change_pct": 3.0,
        "ret_from_open_pct": 1.2,
        "upper_wick_frac": 0.15,
        "rule612_risk_pct": "1.00",
        "daily_dd_pct": "-0.25",
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "h128_orientation": H128_ORIENTATION,
        "order_eligible": False,
    }
    grader_peer = DurableAlertBatchGrader(
        chk_path,
        mode="prospective_paper",
        classifier=classify_r5_deterministic_offline,
        r5_sha256=FROZEN_R5_PROGRAM_SHA256,
    )

    def _racing_classifier(packet: Any) -> PostAlertGradedVerdict:
        # Simulate concurrent writer persisting a BLOCK before this classifier finishes.
        grader_peer.grade_batch(
            workflow_id="wf_r7_race",
            payloads=[{**base_pkt, "alert_age_sec": 60.0}],
        )
        return classify_r5_deterministic_offline(packet)

    grader_main = DurableAlertBatchGrader(
        chk_path,
        mode="prospective_paper",
        classifier=_racing_classifier,
        r5_sha256=FROZEN_R5_PROGRAM_SHA256,
    )
    res_race = grader_main.grade_batch(workflow_id="wf_r7_race", payloads=[base_pkt])
    assert res_race.verdicts[0].verdict == "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"

    # 2. Schema-valid governance block backfills evidence_sha256 over prior null-hash block.
    grader_peer.grade_batch(
        workflow_id="wf_r7_bf",
        payloads=[{"case_id": "r7_bf_case", "symbol": "NVDA", "barstate_isconfirmed": True}],
    )
    with sqlite3.connect(str(chk_path)) as con:
        before_ev = con.execute(
            "SELECT evidence_sha256 FROM alert_grade_checkpoints WHERE case_id = 'r7_bf_case'"
        ).fetchone()
    assert before_ev is not None and before_ev[0] is None
    grader_peer.grade_batch(
        workflow_id="wf_r7_bf",
        payloads=[{**base_pkt, "case_id": "r7_bf_case", "coverage_manifest_readable": False}],
    )
    with sqlite3.connect(str(chk_path)) as con:
        after_ev = con.execute(
            "SELECT evidence_sha256 FROM alert_grade_checkpoints WHERE case_id = 'r7_bf_case'"
        ).fetchone()
    assert after_ev is not None and isinstance(after_ev[0], str) and len(after_ev[0]) == 64

    # 3. alert_pregate._derive_row_sec_flag gives dilution_risk_flag=True precedence over exempt.
    assert (
        alert_pregate._derive_row_sec_flag(
            {"sec_flag": "STRAIGHT_DEBT_424B5", "dilution_risk_flag": True}
        )
        == "SHELF_TAKEDOWN_DILUTIVE"
    )

    # 4. Ranking-shaped manifest carrying h128_detpregate.sec_flag propagates to daemon SEC check.
    as_of_dt = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)
    f_nested, m_nested = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"NVDA": []},
        enriched_nms_rows={
            "NVDA": {
                "symbol": "NVDA",
                "h128_detpregate": {"sec_flag": "ATM_424B5_DILUTION"},
                "sec_filing_ts_utc": (as_of_dt - timedelta(hours=1)).isoformat(),
            }
        },
    )
    assert f_nested["NVDA"][0] == "ATM_424B5_DILUTION"
    assert m_nested["pit_safe"] is True

    # Missing filing timestamp on nested adverse flag fails closed (pit_safe=False).
    _, m_nested_no_ts = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"NVDA": []},
        enriched_nms_rows={
            "NVDA": {
                "symbol": "NVDA",
                "h128_detpregate": {"sec_flag": "ATM_424B5_DILUTION"},
            }
        },
    )
    assert m_nested_no_ts["pit_safe"] is False

    # 5. Parquet direct scan rejects timezone-naive accepted timestamps & ignores Form 3 / dupes.
    pq_dir = tmp_path / "sec_pq"
    pq_dir.mkdir()
    pl.DataFrame({"cik": [1045810], "symbol": ["NVDA"]}).write_parquet(
        pq_dir / "sec_symbols.parquet"
    )
    pl.DataFrame(
        {
            "cik": [1045810, 1045810],
            "filed": ["2026-12-01", "2026-12-02"],
            "accepted": [
                (as_of_dt - timedelta(days=2)).isoformat(),
                "2026-12-02T15:00:00",  # naive timestamp!
            ],
            "form": ["424B5", "8-K"],
            "items": ["AT-THE-MARKET EQUITY OFFERING", ""],
        }
    ).write_parquet(pq_dir / "sec_filings.parquet")
    f_pq, m_pq = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_parquet_dir=pq_dir,
    )
    assert f_pq["NVDA"][0] == "ATM_424B5_DILUTION"
    assert m_pq["pit_safe"] is False


def test_wave1a_round8_sec_parquet_and_disarmed_manifest_closure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Round 8 P1-I.1 (parquet shortfall/missing fail-closed) & P1-I.2 (disarmed SEC)."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    as_of_dt = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)

    # P1-I.1a: Missing parquet files during raw re-verification fail closed (pit_safe=False).
    missing_dir = tmp_path / "missing_pq"
    missing_dir.mkdir()
    monkeypatch.setattr(
        daemon_mod.disc,
        "load_causal_sec_catalysts",
        lambda *_a, **_kw: {
            "source": "prewall_sec_filings_parquet",
            "edgartools_version": "5.0.0",
            "by_symbol": {
                "NVDA": {
                    "recent_filings_count": 1,
                    "excluded_unparseable_filings": 0,
                    "filings": [
                        {
                            "form": "8-K",
                            "filed": "2026-12-07",
                            "accepted_at_utc": "2026-12-07T15:00:00+00:00",
                            "items": [],
                        }
                    ],
                }
            },
        },
    )
    _, meta_missing = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_parquet_dir=missing_dir,
    )
    assert meta_missing["pit_safe"] is False
    assert "NVDA" in meta_missing["unverified_symbols"]

    # P1-I.1b: Raw rescan returning 0 rows when discovery reported 1 recent filing fails closed.
    empty_pq_dir = tmp_path / "empty_pq"
    empty_pq_dir.mkdir()
    pl.DataFrame({"cik": [1045810], "symbol": ["NVDA"]}).write_parquet(
        empty_pq_dir / "sec_symbols.parquet"
    )
    pl.DataFrame(
        {
            "cik": pl.Series([], dtype=pl.Int64),
            "filed": pl.Series([], dtype=pl.String),
            "accepted": pl.Series([], dtype=pl.String),
            "form": pl.Series([], dtype=pl.String),
            "items": pl.Series([], dtype=pl.String),
        }
    ).write_parquet(empty_pq_dir / "sec_filings.parquet")
    _, meta_shortfall = resolve_pit_sec_flags(
        ["NVDA"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_parquet_dir=empty_pq_dir,
    )
    assert meta_shortfall["pit_safe"] is False
    assert "NVDA" in meta_shortfall["unverified_symbols"]

    # P1-I.2: Disarmed candidates retain SEC evidence in enriched_nms_rows without entering
    # active advisory universe selection.
    mdir = tmp_path / "disarmed_manifest"
    mdir.mkdir()
    doc = {
        "generated_at_utc": as_of_dt.isoformat(),
        "scan_code_digest": "a" * 64,
        "top_candidates": [
            {"symbol": s, "last_price": 100.0, "spread_bps": 3.0}
            for s in ("NVDA", "AMD", "MU", "PLTR", "SMCI")
        ],
        "disarmed_candidates": [
            {
                "symbol": "AAPL",
                "last_price": 200.0,
                "sec_flag": "SHELF_TAKEDOWN_DILUTIVE",
                "sec_filing_ts_utc": (as_of_dt - timedelta(hours=2)).isoformat(),
            }
        ],
    }
    (mdir / "grand_market_ranking_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    syms, src, enriched = resolve_advisory_symbols(
        None, scanner_manifest_dir=mdir, as_of_utc=as_of_dt
    )
    assert src.startswith("enriched_nms:")
    assert "AAPL" not in syms
    assert "AAPL" in enriched
    assert enriched["AAPL"]["_disarmed_candidate"] is True
    flags_aapl, meta_aapl = resolve_pit_sec_flags(
        ["AAPL"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"AAPL": []},
        enriched_nms_rows=enriched,
    )
    assert flags_aapl["AAPL"][0] == "SHELF_TAKEDOWN_DILUTIVE"
    assert meta_aapl["pit_safe"] is True


def test_wave1a_round9_overlapping_disarmed_and_stale_primary_fallback(
    tmp_path: Path,
) -> None:
    """Verify Round 9 P1-R9.1 (duplicate disarmed merge) and P1-R9.2 (stale primary fallback)."""
    as_of_dt = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)

    # P1-R9.1: AAPL in mover collection AND later in grand_market_ranking.disarmed_candidates
    # must stay excluded from active advisory universe AND retain its adverse SEC flag.
    ov_dir = tmp_path / "overlap_manifest"
    ov_dir.mkdir()
    overlap_doc = {
        "generated_at_utc": as_of_dt.isoformat(),
        "scan_code_digest": "b" * 64,
        "early_stage_ignition_movers": [
            {"symbol": s, "last_price": 120.0, "spread_bps": 3.0}
            for s in ("AAPL", "NVDA", "AMD", "MU", "PLTR", "SMCI")
        ],
        "grand_market_ranking": {
            "top_candidates": [
                {"symbol": s, "last_price": 120.0, "spread_bps": 3.0}
                for s in ("NVDA", "AMD", "MU", "PLTR", "SMCI")
            ],
            "disarmed_candidates": [
                {
                    "symbol": "AAPL",
                    "last_price": 120.0,
                    "sec_flag": "SHELF_TAKEDOWN_DILUTIVE",
                    "sec_filing_ts_utc": (as_of_dt - timedelta(hours=1)).isoformat(),
                }
            ],
        },
    }
    (ov_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(overlap_doc), encoding="utf-8"
    )
    syms, src, enriched = resolve_advisory_symbols(
        None, scanner_manifest_dir=ov_dir, as_of_utc=as_of_dt
    )
    assert src == "enriched_nms:live_whole_market_movers_manifest"
    assert "AAPL" not in syms
    assert enriched["AAPL"]["_disarmed_candidate"] is True
    flags_ov, meta_ov = resolve_pit_sec_flags(
        ["AAPL"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"AAPL": []},
        enriched_nms_rows=enriched,
    )
    assert flags_ov["AAPL"][0] == "SHELF_TAKEDOWN_DILUTIVE"
    assert meta_ov["pit_safe"] is True

    # P1-R9.2: 901s-old stale grand_market_ranking_manifest is skipped in favor of fresh
    # live_whole_market_movers_manifest when resolved against decision clock `as_of_dt`.
    stale_dir = tmp_path / "stale_primary"
    stale_dir.mkdir()
    stale_ranking = {
        "generated_at_utc": (as_of_dt - timedelta(seconds=901)).isoformat(),
        "scan_code_digest": "c" * 64,
        "top_candidates": [
            {"symbol": s, "last_price": 100.0}
            for s in ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
        ],
    }
    (stale_dir / "grand_market_ranking_manifest.json").write_text(
        json.dumps(stale_ranking), encoding="utf-8"
    )
    (stale_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(overlap_doc), encoding="utf-8"
    )
    syms_fresh, src_fresh, enr_fresh = resolve_advisory_symbols(
        None, scanner_manifest_dir=stale_dir, as_of_utc=as_of_dt
    )
    assert src_fresh == "enriched_nms:live_whole_market_movers_manifest"
    assert "AAPL" not in syms_fresh
    fl_fr, mt_fr = resolve_pit_sec_flags(
        ["AAPL"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"AAPL": []},
        enriched_nms_rows=enr_fresh,
    )
    assert fl_fr["AAPL"][0] == "SHELF_TAKEDOWN_DILUTIVE"
    assert mt_fr["pit_safe"] is True
    syms_exp, src_exp, enr_exp = resolve_advisory_symbols(
        "AAPL,NVDA,AMD,MU,PLTR", scanner_manifest_dir=stale_dir, as_of_utc=as_of_dt
    )
    assert src_exp == "explicit_symbols"
    assert "AAPL" in syms_exp
    fl_ex, mt_ex = resolve_pit_sec_flags(
        ["AAPL"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"AAPL": []},
        enriched_nms_rows=enr_exp,
    )
    assert fl_ex["AAPL"][0] == "SHELF_TAKEDOWN_DILUTIVE"
    assert mt_ex["pit_safe"] is True


def test_wave1a_round10_atomic_sec_timestamps_and_disarmed_fallback(
    tmp_path: Path,
) -> None:
    """Verify Round 10 P1-R10.1 (cross-field timestamp collisions) & P1-R10.2 (fallback filter)."""
    as_of_dt = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)
    t_past = "2026-12-08T14:30:00+00:00"
    t_future = "2026-12-08T15:30:01+00:00"

    # Case 1: Earlier exempt (14:30) + duplicate undated adverse -> pit_safe=False, NOT promoted.
    d1 = tmp_path / "case1_undated_adv"
    d1.mkdir()
    (d1 / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": as_of_dt.isoformat(),
                "scan_code_digest": "a" * 64,
                "early_stage_ignition_movers": [
                    {
                        "symbol": "AAPL",
                        "sec_flag": "STRAIGHT_DEBT_424B5",
                        "sec_filing_ts_utc": t_past,
                    }
                ],
                "grand_market_ranking": {
                    "disarmed_candidates": [
                        {"symbol": "AAPL", "sec_flag": "SHELF_TAKEDOWN_DILUTIVE"}
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    _, _, enr1 = resolve_advisory_symbols(
        "AAPL,NVDA,AMD,MU,PLTR", scanner_manifest_dir=d1, as_of_utc=as_of_dt
    )
    fl1, mt1 = resolve_pit_sec_flags(
        ["AAPL"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"AAPL": []},
        enriched_nms_rows=enr1,
    )
    assert fl1["AAPL"][0] == "STRAIGHT_DEBT_424B5"
    assert mt1["pit_safe"] is False

    # Case 2: Earlier exempt (14:30) + future adverse (15:30:01) -> future adverse excluded.
    d2 = tmp_path / "case2_future_adv"
    d2.mkdir()
    (d2 / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": as_of_dt.isoformat(),
                "scan_code_digest": "a" * 64,
                "early_stage_ignition_movers": [
                    {
                        "symbol": "AAPL",
                        "sec_flag": "STRAIGHT_DEBT_424B5",
                        "sec_filing_ts_utc": t_past,
                    }
                ],
                "grand_market_ranking": {
                    "disarmed_candidates": [
                        {
                            "symbol": "AAPL",
                            "sec_flag": "SHELF_TAKEDOWN_DILUTIVE",
                            "sec_accepted_at_utc": t_future,
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    _, _, enr2 = resolve_advisory_symbols(
        "AAPL,NVDA,AMD,MU,PLTR", scanner_manifest_dir=d2, as_of_utc=as_of_dt
    )
    fl2, mt2 = resolve_pit_sec_flags(
        ["AAPL"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"AAPL": []},
        enriched_nms_rows=enr2,
    )
    assert fl2["AAPL"][0] == "STRAIGHT_DEBT_424B5"
    assert mt2["pit_safe"] is True

    # Case 3: Earlier future exempt (15:30:01) + duplicate causal adverse (14:30) -> adverse wins!
    d3 = tmp_path / "case3_alias_collision"
    d3.mkdir()
    (d3 / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": as_of_dt.isoformat(),
                "scan_code_digest": "a" * 64,
                "early_stage_ignition_movers": [
                    {
                        "symbol": "AAPL",
                        "sec_flag": "STRAIGHT_DEBT_424B5",
                        "sec_filing_ts_utc": t_future,
                    }
                ],
                "grand_market_ranking": {
                    "disarmed_candidates": [
                        {
                            "symbol": "AAPL",
                            "sec_flag": "SHELF_TAKEDOWN_DILUTIVE",
                            "sec_accepted_at_utc": t_past,
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    _, _, enr3 = resolve_advisory_symbols(
        "AAPL,NVDA,AMD,MU,PLTR", scanner_manifest_dir=d3, as_of_utc=as_of_dt
    )
    fl3, mt3 = resolve_pit_sec_flags(
        ["AAPL"],
        as_of_utc=as_of_dt,
        mode="prospective_paper",
        sec_offline_filings={"AAPL": []},
        enriched_nms_rows=enr3,
    )
    assert fl3["AAPL"][0] == "SHELF_TAKEDOWN_DILUTIVE"
    assert mt3["pit_safe"] is True

    # P1-R10.2: Automatic liquid fallback excludes disarmed AAPL when only 4 active remain,
    # while explicit --symbols preserves intentional AAPL inclusion.
    d4 = tmp_path / "case4_fallback_filter"
    d4.mkdir()
    (d4 / "grand_market_ranking_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": as_of_dt.isoformat(),
                "scan_code_digest": "a" * 64,
                "top_candidates": [
                    {"symbol": s, "last_price": 100.0} for s in ("NVDA", "AMD", "MU", "PLTR")
                ],
                "disarmed_candidates": [{"symbol": "AAPL", "last_price": 200.0}],
            }
        ),
        encoding="utf-8",
    )
    fb_syms, fb_src, _ = resolve_advisory_symbols(None, scanner_manifest_dir=d4, as_of_utc=as_of_dt)
    assert fb_src == "nms_liquid_fallback"
    assert "AAPL" not in fb_syms
    assert len(fb_syms) >= 5
    exp_syms, exp_src, _ = resolve_advisory_symbols(
        "AAPL,NVDA,AMD,MU,PLTR", scanner_manifest_dir=d4, as_of_utc=as_of_dt
    )
    assert exp_src == "explicit_symbols"
    assert "AAPL" in exp_syms


def test_wave1a_round11_cli_decision_clock_cohort_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 11 P1-R11.1: CLI defers auto-cohort & unlinks prior manifest on shortfall."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    as_of_dt = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    class _Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _Clock:
            return cls.fromtimestamp(as_of_dt.timestamp(), tz)

    disarm_all_but_4 = [
        {"symbol": s, "last_price": 100.0} for s in DEFAULT_NMS_FALLBACK_SYMBOLS[:-4]
    ]

    # Scenario 1: 901s-old primary leaving 4 fallback symbols + fresh secondary with 6 active
    # symbols -> CLI succeeds in resolving fresh secondary (not CONFIG_ERROR).
    s1_scan = tmp_path / "s1_scan"
    s1_out = tmp_path / "s1_out"
    s1_scan.mkdir()
    s1_out.mkdir()
    (s1_scan / "grand_market_ranking_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": (as_of_dt - timedelta(seconds=901)).isoformat(),
                "scan_code_digest": "a" * 64,
                "top_candidates": [],
                "disarmed_candidates": disarm_all_but_4,
            }
        ),
        encoding="utf-8",
    )
    fresh_syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
    (s1_scan / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": as_of_dt.isoformat(),
                "scan_code_digest": "b" * 64,
                "entries": [{"symbol": s, "last_price": 100.0} for s in fresh_syms],
            }
        ),
        encoding="utf-8",
    )
    captured_fetch: list[tuple[str, ...]] = []

    def _stop_after_resolve(symbols: Any, **_kw: Any) -> Any:
        captured_fetch.append(tuple(symbols))
        raise daemon_mod.AlpacaSipBarsError("stop", state="DATA_ERROR", reason="probe_stop")

    with monkeypatch.context() as mp:
        mp.setattr(daemon_mod, "datetime", _Clock)
        mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", _stop_after_resolve)
        rc1 = daemon_mod.main(
            [
                "--once",
                "--bars-source",
                "alpaca_sip",
                "--scanner-manifest-dir",
                str(s1_scan),
                "--manifest-dir",
                str(s1_out),
            ]
        )
    assert rc1 == 2
    assert captured_fetch == [fresh_syms]
    capsys.readouterr()

    # Scenario 2 & 3: Fresh primary (or fresh secondary behind stale primary) leaving only 4
    # non-disarmed fallback symbols -> structured fail-closed exit 2 & prior manifest unlinked.
    for idx, stale_primary in enumerate((False, True)):
        sc_dir = tmp_path / f"s{idx + 2}_scan"
        out_dir = tmp_path / f"s{idx + 2}_out"
        sc_dir.mkdir()
        out_dir.mkdir()
        prev_manifest = out_dir / daemon_mod.MANIFEST_FILENAME
        prev_manifest.write_text('{"stale": true}', encoding="utf-8")
        if stale_primary:
            (sc_dir / "grand_market_ranking_manifest.json").write_text(
                json.dumps(
                    {
                        "generated_at_utc": (as_of_dt - timedelta(seconds=901)).isoformat(),
                        "scan_code_digest": "a" * 64,
                        "top_candidates": [{"symbol": s, "last_price": 100.0} for s in fresh_syms],
                    }
                ),
                encoding="utf-8",
            )
            (sc_dir / "live_whole_market_movers_manifest.json").write_text(
                json.dumps(
                    {
                        "generated_at_utc": as_of_dt.isoformat(),
                        "scan_code_digest": "b" * 64,
                        "entries": [],
                        "grand_market_ranking": {"disarmed_candidates": disarm_all_but_4},
                    }
                ),
                encoding="utf-8",
            )
        else:
            (sc_dir / "grand_market_ranking_manifest.json").write_text(
                json.dumps(
                    {
                        "generated_at_utc": as_of_dt.isoformat(),
                        "scan_code_digest": "a" * 64,
                        "top_candidates": [],
                        "disarmed_candidates": disarm_all_but_4,
                    }
                ),
                encoding="utf-8",
            )

        def _must_not_fetch(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("must fail closed before SIP fetch")

        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _Clock)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", _must_not_fetch)
            rc = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--scanner-manifest-dir",
                    str(sc_dir),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        captured = capsys.readouterr()
        assert rc == 2
        assert not prev_manifest.exists()
        err_doc = json.loads(captured.err.strip().splitlines()[-1])
        assert err_doc["state"] == "COHORT_INCOMPLETE"
        assert err_doc["reason"] == "insufficient_non_disarmed_cohort"
        assert err_doc["manifest_published"] is False

    # Scenario 4: Invalid explicit --symbols (< 5) still fails closed as CONFIG_ERROR.
    rc_bad = daemon_mod.main(
        [
            "--once",
            "--bars-source",
            "alpaca_sip",
            "--symbols",
            "NVDA,AMD",
            "--manifest-dir",
            str(s1_out),
        ]
    )
    cap_bad = capsys.readouterr()
    assert rc_bad == 2
    err_bad = json.loads(cap_bad.err.strip().splitlines()[-1])
    assert err_bad["state"] == "CONFIG_ERROR"
    assert err_bad["stage"] == "config"


def test_wave1a_round12_nbbo_quote_deadline_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 12 P2: SIGALRM/AlpacaSipBarsError during NBBO quote fetch fails closed."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    as_of_dt = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    class _Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _Clock:
            return cls.fromtimestamp(as_of_dt.timestamp(), tz)

    class _TimeoutQuoteClient:
        def get_stock_latest_quote(self, _req: Any) -> Any:
            daemon_mod._bars_deadline(14, None)
            return {}

    # Direct unit verification: fetch_alpaca_sip_nbbo_quotes propagates DEPENDENCY_TIMEOUT.
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
    with pytest.raises(daemon_mod.AlpacaSipBarsError) as direct_exc:
        daemon_mod.fetch_alpaca_sip_nbbo_quotes(
            syms, client=_TimeoutQuoteClient(), now_utc=as_of_dt
        )
    assert direct_exc.value.state == "DEPENDENCY_TIMEOUT"
    assert direct_exc.value.reason == "bars_timeout"

    # End-to-end CLI verification: deadline during quote retrieval fails closed (exit 2),
    # unlinks prior manifest, and emits DEPENDENCY_TIMEOUT with manifest_published=False.
    out_dir = tmp_path / "r12_out"
    out_dir.mkdir()
    prev_manifest = out_dir / daemon_mod.MANIFEST_FILENAME
    prev_manifest.write_text('{"stale": true}', encoding="utf-8")

    bars_df = pl.DataFrame(
        {
            "symbol": list(syms),
            "bar_ts_utc": [as_of_dt] * len(syms),
            "close": [100.0 + i for i in range(len(syms))],
        }
    )

    def _fake_fetch_bars(
        symbols: Any,
        *,
        bars_client_factory: Any = None,
        **_kw: Any,
    ) -> tuple[pl.DataFrame, list[Any]]:
        assert callable(bars_client_factory)
        bars_client_factory("k", "s")
        return bars_df.filter(pl.col("symbol").is_in(list(symbols))), []

    with monkeypatch.context() as mp:
        mp.setattr(daemon_mod, "datetime", _Clock)
        mp.setattr(daemon_mod, "_default_bars_client", lambda _k, _s: _TimeoutQuoteClient())
        mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", _fake_fetch_bars)
        rc = daemon_mod.main(
            [
                "--once",
                "--bars-source",
                "alpaca_sip",
                "--symbols",
                ",".join(syms),
                "--manifest-dir",
                str(out_dir),
            ]
        )

    captured = capsys.readouterr()
    assert rc == 2
    assert not prev_manifest.exists()
    err_doc = json.loads(captured.err.strip().splitlines()[-1])
    assert err_doc["state"] == "DEPENDENCY_TIMEOUT"
    assert err_doc["reason"] == "bars_timeout"
    assert err_doc["manifest_published"] is False


def test_wave1a_round13_feed_partition_and_corrupt_ledger_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 13 P2-R13.1 (feed isolation) and P2-R13.2 (corrupt SQLite cleanup)."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")

    # 1. Shared explicit ledger: offline_synthetic rows MUST NOT contaminate alpaca_sip crowding,
    # pending symbol fetch, maturity selection, or committed cumulative summary.
    shared_ledger_path = tmp_path / "shared_alert_ledger.sqlite3"
    syn_dir = tmp_path / "syn_run"
    sip_dir = tmp_path / "sip_run"
    syn_dir.mkdir()
    sip_dir.mkdir()

    p_syn = run_once(
        manifest_dir=syn_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        alert_ledger_db_path=shared_ledger_path,
        bars_source="offline_synthetic",
    )
    m_syn = json.loads(p_syn.read_text(encoding="utf-8"))
    assert (
        m_syn["alert_ledger_summary"]["committed_cumulative_summary"]["horizon_5m"]["n_graded"] > 0
    )

    # Also insert one pending ungraded offline_synthetic alert on the same ET day as the SIP tick.
    sip_start = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    sip_syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
    shared_ledger = AppendOnlyAlertLedger(shared_ledger_path)
    fake_syn_ev = SipAlertEvent(
        case_id="wsl717_prospective_paper_FAKESYN_20261210T150000Z_" + ("f" * 64),
        symbol="FAKESYN",
        alert_ts_utc=sip_start,
        entry_price=Decimal("50.00"),
        side="LONG",
    )
    shared_ledger.append_alerts(
        records=[(fake_syn_ev, {"case_id": fake_syn_ev.case_id, "graded_verdict": "ADMIT"})],
        mode="prospective_paper",
        feed="offline_synthetic",
        scan_code_digest="f" * 64,
        emitted_at_utc=sip_start,
    )
    # Also insert a same-ET-day offline_synthetic NVDA alert to test crowding isolation.
    nvda_syn_ev = SipAlertEvent(
        case_id="wsl717_prospective_paper_NVDA_20261210T145500Z_" + ("e" * 64),
        symbol="NVDA",
        alert_ts_utc=sip_start - timedelta(minutes=5),
        entry_price=Decimal("100.00"),
        side="LONG",
    )
    shared_ledger.append_alerts(
        records=[(nvda_syn_ev, {"case_id": nvda_syn_ev.case_id, "graded_verdict": "ADMIT"})],
        mode="prospective_paper",
        feed="offline_synthetic",
        scan_code_digest="e" * 64,
        emitted_at_utc=sip_start - timedelta(minutes=5),
    )

    et_day = sip_start.astimezone(daemon_mod.NY_TZ).date().isoformat()
    sip_pending, _ = shared_ledger.list_pending_symbols_and_earliest_ts(
        mode="prospective_paper", et_date=et_day, feed="alpaca_sip"
    )
    syn_pending, _ = shared_ledger.list_pending_symbols_and_earliest_ts(
        mode="prospective_paper", et_date=et_day, feed="offline_synthetic"
    )
    assert sip_pending == ()
    assert set(syn_pending) == {"FAKESYN", "NVDA"}

    bars_t1, sip_t1 = _build_multi_tick_bars(sip_start, 5, sip_syms)
    t1_eval = sip_start + timedelta(minutes=5, seconds=10)
    p_sip = run_once(
        manifest_dir=sip_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        alert_ledger_db_path=shared_ledger_path,
        external_bars_df=bars_t1,
        external_sip_bars=sip_t1,
        external_nbbo_spreads_bps={s: 3.0 for s in sip_syms},
        external_quote_timestamps_utc={s: t1_eval for s in sip_syms},
        sec_offline_filings={s: [] for s in sip_syms},
        now_utc=t1_eval,
        bars_source="alpaca_sip",
    )
    m_sip = json.loads(p_sip.read_text(encoding="utf-8"))
    sip_cum = m_sip["alert_ledger_summary"]["committed_cumulative_summary"]
    assert sip_cum["n_total"] == len(sip_syms)
    assert sip_cum["horizon_5m"]["n_graded"] == 0
    assert sip_cum["horizon_5m"]["mean_bps"] is None
    assert m_sip["alert_ledger_summary"]["mature_evaluated_count"] == 0
    nvda_row = next(a for a in m_sip["sample_alerts"] if a["symbol"] == "NVDA")
    assert nvda_row["day_event_crowding_count"] == 1

    # 2. Default paths isolate offline_synthetic and alpaca_sip into distinct SQLite files.
    default_dir = tmp_path / "default_split"
    default_dir.mkdir()
    p_def_syn = run_once(
        manifest_dir=default_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        bars_source="offline_synthetic",
    )
    m_def_syn = json.loads(p_def_syn.read_text(encoding="utf-8"))
    assert Path(m_def_syn["alert_ledger_summary"]["ledger_db_path"]).name == (
        daemon_mod.ALERT_LEDGER_SYNTHETIC_FILENAME
    )
    p_def_sip = run_once(
        manifest_dir=default_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t1,
        external_sip_bars=sip_t1,
        external_nbbo_spreads_bps={s: 3.0 for s in sip_syms},
        external_quote_timestamps_utc={s: t1_eval for s in sip_syms},
        sec_offline_filings={s: [] for s in sip_syms},
        now_utc=t1_eval,
        bars_source="alpaca_sip",
    )
    m_def_sip = json.loads(p_def_sip.read_text(encoding="utf-8"))
    assert Path(m_def_sip["alert_ledger_summary"]["ledger_db_path"]).name == (
        daemon_mod.ALERT_LEDGER_FILENAME
    )
    assert (
        m_def_sip["alert_ledger_summary"]["committed_cumulative_summary"]["horizon_5m"]["n_graded"]
        == 0
    )

    # 3. Legacy DB migration: backfill `alert_grading_queue.feed` from `alerts.feed`.
    legacy_db = tmp_path / "legacy_ledger.sqlite3"
    with sqlite3.connect(legacy_db) as con:
        con.execute(
            "CREATE TABLE alerts (seq INTEGER PRIMARY KEY, identity TEXT UNIQUE NOT NULL, "
            "emitted TEXT NOT NULL, feed TEXT NOT NULL, pool TEXT NOT NULL, "
            "payload TEXT NOT NULL) STRICT"
        )
        con.execute(
            "CREATE TABLE alert_grading_queue (case_id TEXT PRIMARY KEY, "
            "identity TEXT UNIQUE NOT NULL, mode TEXT NOT NULL, symbol TEXT NOT NULL, "
            "alert_ts_utc TEXT NOT NULL, et_date TEXT NOT NULL, entry_price TEXT NOT NULL, "
            "side TEXT NOT NULL, scan_code_digest TEXT NOT NULL, emitted_at_utc TEXT NOT NULL, "
            "horizon_5m_graded INTEGER NOT NULL DEFAULT 0, "
            "horizon_15m_graded INTEGER NOT NULL DEFAULT 0, "
            "horizon_60m_graded INTEGER NOT NULL DEFAULT 0, "
            "right_censored INTEGER NOT NULL DEFAULT 0, "
            "last_graded_at_utc TEXT, outcome_json TEXT) STRICT"
        )
        legacy_payload = {
            "case_id": "case_legacy",
            "mode": "prospective_paper",
            "feed": "offline_synthetic",
            "symbol": "NVDA",
            "side": "LONG",
            "alert_ts_utc": sip_start.isoformat(),
            "entry_price": "100.0",
            daemon_mod.SCAN_CODE_DIGEST_FIELD: "a" * 64,
        }
        con.execute(
            "INSERT INTO alerts(identity, emitted, feed, pool, payload) VALUES (?, ?, ?, ?, ?)",
            (
                "id_legacy",
                sip_start.isoformat(),
                "offline_synthetic",
                daemon_mod.ALERT_LEDGER_POOL,
                json.dumps(legacy_payload),
            ),
        )
        con.execute(
            "INSERT INTO alert_grading_queue(case_id, identity, mode, symbol, alert_ts_utc, "
            "et_date, entry_price, side, scan_code_digest, emitted_at_utc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "case_legacy",
                "id_legacy",
                "prospective_paper",
                "NVDA",
                sip_start.isoformat(),
                et_day,
                "100.0",
                "LONG",
                "a" * 64,
                sip_start.isoformat(),
            ),
        )
    migrated = AppendOnlyAlertLedger(legacy_db)
    assert migrated.list_pending_symbols_and_earliest_ts(
        mode="prospective_paper", et_date=et_day, feed="alpaca_sip"
    ) == ((), None)
    assert migrated.list_pending_symbols_and_earliest_ts(
        mode="prospective_paper", et_date=et_day, feed="offline_synthetic"
    )[0] == ("NVDA",)

    # 4. P2-R13.2: Corrupt existing SQLite ledger in main() unlinks prior manifest & exits 2.
    as_of_dt = datetime(2026, 12, 10, 15, 30, 0, tzinfo=UTC)
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    class _Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _Clock:
            return cls.fromtimestamp(as_of_dt.timestamp(), tz)

    corrupt_out = tmp_path / "corrupt_ledger_out"
    corrupt_out.mkdir()
    prev_manifest = corrupt_out / daemon_mod.MANIFEST_FILENAME
    prev_manifest.write_text('{"stale": true}', encoding="utf-8")
    (corrupt_out / daemon_mod.ALERT_LEDGER_FILENAME).write_bytes(b"not a valid sqlite database")

    def _must_not_fetch(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("must fail closed before SIP fetch on corrupt ledger")

    with monkeypatch.context() as mp:
        mp.setattr(daemon_mod, "datetime", _Clock)
        mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", _must_not_fetch)
        rc_corrupt = daemon_mod.main(
            [
                "--once",
                "--bars-source",
                "alpaca_sip",
                "--symbols",
                ",".join(sip_syms),
                "--manifest-dir",
                str(corrupt_out),
            ]
        )
    cap_corrupt = capsys.readouterr()
    assert rc_corrupt == 2
    assert not prev_manifest.exists()
    err_corrupt = json.loads(cap_corrupt.err.strip().splitlines()[-1])
    assert err_corrupt["stage"] == "fetch"
    assert err_corrupt["state"] == "DATA_ERROR"
    assert err_corrupt["reason"] == "alert_ledger_unavailable"
    assert err_corrupt["manifest_published"] is False

    # 5. P2-R13.2: Corrupt checkpoint DB inside run_once() via main() also unlinks & exits 2.
    ckpt_out = tmp_path / "corrupt_ckpt_out"
    ckpt_out.mkdir()
    prev_manifest_2 = ckpt_out / daemon_mod.MANIFEST_FILENAME
    prev_manifest_2.write_text('{"stale": true}', encoding="utf-8")
    corrupt_ckpt = ckpt_out / "wsl_24x5_grader_checkpoints.sqlite3"
    corrupt_ckpt.write_bytes(b"not a valid sqlite database")

    class _ClockT1(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _ClockT1:
            return cls.fromtimestamp(t1_eval.timestamp(), tz)

    with monkeypatch.context() as mp:
        mp.setattr(daemon_mod, "datetime", _ClockT1)
        mp.setattr(
            daemon_mod,
            "fetch_alpaca_sip_bars",
            lambda _s, **_kw: (bars_t1, sip_t1),
        )
        rc_ckpt = daemon_mod.main(
            [
                "--once",
                "--bars-source",
                "alpaca_sip",
                "--symbols",
                ",".join(sip_syms),
                "--manifest-dir",
                str(ckpt_out),
            ]
        )
    cap_ckpt = capsys.readouterr()
    assert rc_ckpt == 2
    assert not prev_manifest_2.exists()
    err_ckpt = json.loads(cap_ckpt.err.strip().splitlines()[-1])
    assert err_ckpt["stage"] == "run_once"
    assert err_ckpt["manifest_published"] is False


def test_wave1a_round14_same_tick_cross_feed_and_corrupt_checkpoint_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 14 P2-R14.1 (same-tick cross-feed IDs) & P2-R14.2 (corrupt JSON cleanup)."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    shared_ledger = tmp_path / "shared_r14_ledger.sqlite3"
    shared_ckpt = tmp_path / "shared_r14_ckpt.sqlite3"
    same_digest = "d" * 64

    # Build bars at the EXACT same bar_ts_utc as offline_synthetic prospective_paper.
    syn_bars = daemon_mod._build_offline_sample_bars("prospective_paper").with_columns(
        pl.lit(100_000.0).alias("volume")
    )
    same_bar_ts = syn_bars["bar_ts_utc"].max()
    assert isinstance(same_bar_ts, datetime)
    same_syms = tuple(
        sorted(
            {
                str(s)
                for s in syn_bars.filter(pl.col("bar_ts_utc") == same_bar_ts)["symbol"].to_list()
            }
        )
    )
    same_eval_now = same_bar_ts + timedelta(minutes=1, seconds=10)
    same_sip_bars = [
        SipBar(
            symbol=str(r["symbol"]),
            bar_ts_utc=r["bar_ts_utc"],
            close=Decimal(str(r["close"])),
        )
        for r in syn_bars.to_dicts()
    ]

    # 1. Run offline_synthetic, alpaca_sip, and external_bars at the EXACT same
    # (mode, symbols, bar_ts_utc, scan_code_digest) against ONE shared ledger & checkpoint DB.
    dir_syn = tmp_path / "syn"
    dir_sip = tmp_path / "sip"
    dir_ext = tmp_path / "ext"
    for d in (dir_syn, dir_sip, dir_ext):
        d.mkdir()

    m_syn = json.loads(
        run_once(
            manifest_dir=dir_syn,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            checkpoint_db_path=shared_ckpt,
            alert_ledger_db_path=shared_ledger,
            scan_code_digest=same_digest,
            bars_source="offline_synthetic",
        ).read_text(encoding="utf-8")
    )
    m_sip = json.loads(
        run_once(
            manifest_dir=dir_sip,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            checkpoint_db_path=shared_ckpt,
            alert_ledger_db_path=shared_ledger,
            external_bars_df=syn_bars,
            external_sip_bars=same_sip_bars,
            external_nbbo_spreads_bps={s: 3.0 for s in same_syms},
            external_quote_timestamps_utc={s: same_eval_now for s in same_syms},
            sec_offline_filings={s: [] for s in same_syms},
            scan_code_digest=same_digest,
            now_utc=same_eval_now,
            bars_source="alpaca_sip",
        ).read_text(encoding="utf-8")
    )
    m_ext = json.loads(
        run_once(
            manifest_dir=dir_ext,
            mode="prospective_paper",
            repo_root=REPO_ROOT,
            checkpoint_db_path=shared_ckpt,
            alert_ledger_db_path=shared_ledger,
            external_bars_df=syn_bars,
            external_sip_bars=same_sip_bars,
            external_nbbo_spreads_bps={s: 3.0 for s in same_syms},
            external_quote_timestamps_utc={s: same_eval_now for s in same_syms},
            sec_offline_filings={s: [] for s in same_syms},
            scan_code_digest=same_digest,
            now_utc=same_eval_now,
            bars_source=None,
        ).read_text(encoding="utf-8")
    )

    wf_ids = {
        m_syn["durable_grader_summary"]["workflow_id"],
        m_sip["durable_grader_summary"]["workflow_id"],
        m_ext["durable_grader_summary"]["workflow_id"],
    }
    assert len(wf_ids) == 3
    syn_cids = {a["case_id"] for a in m_syn["sample_alerts"]}
    sip_cids = {a["case_id"] for a in m_sip["sample_alerts"]}
    ext_cids = {a["case_id"] for a in m_ext["sample_alerts"]}
    assert syn_cids.isdisjoint(sip_cids)
    assert syn_cids.isdisjoint(ext_cids)
    assert sip_cids.isdisjoint(ext_cids)
    assert m_syn["durable_grader_summary"]["checkpoint_hits"] == 0
    assert m_sip["durable_grader_summary"]["checkpoint_hits"] == 0
    assert m_ext["durable_grader_summary"]["checkpoint_hits"] == 0
    assert m_syn["alert_ledger_summary"]["committed_cumulative_summary"]["horizon_5m"][
        "n_graded"
    ] == len(same_syms)
    assert (
        m_sip["alert_ledger_summary"]["committed_cumulative_summary"]["horizon_5m"]["n_graded"] == 0
    )
    assert (
        m_ext["alert_ledger_summary"]["committed_cumulative_summary"]["horizon_5m"]["n_graded"] == 0
    )

    # 2. P2-R14.2: Corrupt checkpoint verdict_json (malformed JSON & schema-invalid JSON)
    # normalizes to RuntimeError, unlinks prior manifest, and exits 2 via main().
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    class _ClockType(type):
        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, datetime)

    class _ClockSame(datetime, metaclass=_ClockType):
        @classmethod
        def now(cls, tz: Any = None) -> _ClockSame:
            return cls.fromtimestamp(same_eval_now.timestamp(), tz)

    for idx, bad_json in enumerate(("{malformed json", '{"verdict": "NOT_A_VALID_VERDICT"}')):
        out_dir = tmp_path / f"bad_ckpt_json_{idx}"
        out_dir.mkdir()
        ckpt_path = out_dir / "wsl_24x5_grader_checkpoints.sqlite3"
        # First run a clean tick to create a real checkpoint DB & advisory manifest.
        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _ClockSame)
            mp.setattr(
                daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (syn_bars, same_sip_bars)
            )
            rc_ok = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(same_syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        assert rc_ok == 0
        capsys.readouterr()
        prev_manifest = out_dir / daemon_mod.MANIFEST_FILENAME
        assert prev_manifest.exists()
        with sqlite3.connect(ckpt_path) as con:
            con.execute("UPDATE alert_grade_checkpoints SET verdict_json = ?", (bad_json,))
            con.commit()
        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _ClockSame)
            mp.setattr(
                daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (syn_bars, same_sip_bars)
            )
            rc_bad = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(same_syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        cap_bad = capsys.readouterr()
        assert rc_bad == 2
        assert not prev_manifest.exists()
        err_doc = json.loads(cap_bad.err.strip().splitlines()[-1])
        assert err_doc["stage"] == "run_once"
        assert err_doc["error_type"] == "RuntimeError"
        assert err_doc["manifest_published"] is False

    # 3. Corrupt alerts.payload JSON inside alert ledger also unlinks prior manifest & exits 2.
    bad_ledger_dir = tmp_path / "bad_ledger_json"
    bad_ledger_dir.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(daemon_mod, "datetime", _ClockSame)
        mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (syn_bars, same_sip_bars))
        assert (
            daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(same_syms),
                    "--manifest-dir",
                    str(bad_ledger_dir),
                ]
            )
            == 0
        )
    capsys.readouterr()
    prev_m_ledger = bad_ledger_dir / daemon_mod.MANIFEST_FILENAME
    assert prev_m_ledger.exists()
    with sqlite3.connect(bad_ledger_dir / daemon_mod.ALERT_LEDGER_FILENAME) as con:
        con.execute("UPDATE alerts SET payload = '{broken json'")
        con.commit()
    with monkeypatch.context() as mp:
        mp.setattr(daemon_mod, "datetime", _ClockSame)
        mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", _reject_sip_fetch)
        mp.setattr(daemon_mod, "_fetch_pending_grading_sip_bars", _reject_sip_fetch)
        rc_bl = daemon_mod.main(
            [
                "--once",
                "--bars-source",
                "alpaca_sip",
                "--symbols",
                ",".join(same_syms),
                "--manifest-dir",
                str(bad_ledger_dir),
            ]
        )
    cap_bl = capsys.readouterr()
    assert rc_bl == 2
    assert not prev_m_ledger.exists()
    err_bl = json.loads(cap_bl.err.strip().splitlines()[-1])
    assert err_bl["stage"] == "fetch"
    assert err_bl["reason"] == "alert_ledger_unavailable"
    assert err_bl["error_type"] == "AlpacaSipBarsError"
    assert err_bl["manifest_published"] is False


def _reject_sip_fetch(*_args: Any, **_kwargs: Any) -> None:
    pytest.fail("corrupt alert ledger authorized a SIP request")


def test_wave1a_round15_strict_ledger_boundary_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 15 P2-R14.2: all corrupt ledger values fail closed & unlink prior manifest."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    syn_bars = daemon_mod._build_offline_sample_bars("prospective_paper").with_columns(
        pl.lit(100_000.0).alias("volume")
    )
    bar_ts = syn_bars["bar_ts_utc"].max()
    assert isinstance(bar_ts, datetime)
    syms = tuple(
        sorted(
            {str(s) for s in syn_bars.filter(pl.col("bar_ts_utc") == bar_ts)["symbol"].to_list()}
        )
    )
    eval_now = bar_ts + timedelta(minutes=1, seconds=10)
    sip_bars = [
        SipBar(symbol=str(r["symbol"]), bar_ts_utc=r["bar_ts_utc"], close=Decimal(str(r["close"])))
        for r in syn_bars.to_dicts()
    ]

    class _ClockType(type):
        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, datetime)

    class _Clock(datetime, metaclass=_ClockType):
        @classmethod
        def now(cls, tz: Any = None) -> _Clock:
            return cls.fromtimestamp(eval_now.timestamp(), tz)

    def _seed_clean_dir(name: str) -> tuple[Path, Path, Path]:
        out_dir = tmp_path / name
        out_dir.mkdir()
        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _Clock)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (syn_bars, sip_bars))
            rc = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        assert rc == 0
        capsys.readouterr()
        return (
            out_dir,
            out_dir / daemon_mod.MANIFEST_FILENAME,
            out_dir / daemon_mod.ALERT_LEDGER_FILENAME,
        )

    def _assert_main_fails_closed_and_unlinks(out_dir: Path, prev_manifest: Path) -> None:
        assert prev_manifest.exists()
        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _Clock)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", _reject_sip_fetch)
            mp.setattr(daemon_mod, "_fetch_pending_grading_sip_bars", _reject_sip_fetch)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_nbbo_quotes", _reject_sip_fetch)
            rc = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        cap = capsys.readouterr()
        assert rc == 2
        assert not prev_manifest.exists()
        err_doc = json.loads(cap.err.strip().splitlines()[-1])
        assert err_doc["manifest_published"] is False
        assert err_doc["stage"] == "fetch"
        assert err_doc["reason"] == "alert_ledger_unavailable"
        assert err_doc["error_type"] == "AlpacaSipBarsError"
        assert err_doc["exit_code"] == 2

    # 1-3. Corrupt alert_horizon_outcomes: GRADED with 'NaN', 'Infinity', or NULL fwd_bps.
    for label, bad_bps in (("nan", "NaN"), ("inf", "Infinity"), ("null", None)):
        d, pm, ldb = _seed_clean_dir(f"bad_bps_{label}")
        with sqlite3.connect(ldb) as con:
            cid = con.execute("SELECT case_id FROM alert_grading_queue LIMIT 1").fetchone()[0]
            con.execute(
                "INSERT INTO alert_horizon_outcomes(case_id, horizon, status, fwd_bps, "
                "outcome_json, recorded_at_utc) VALUES (?, '5m', 'GRADED', ?, '{}', ?)",
                (cid, bad_bps, eval_now.isoformat()),
            )
            con.commit()
        _assert_main_fails_closed_and_unlinks(d, pm)

    # 4. Corrupt alerts.payload with non-finite float 1e999.
    d4, pm4, ldb4 = _seed_clean_dir("bad_payload_inf")
    with sqlite3.connect(ldb4) as con:
        con.execute("UPDATE alerts SET payload = ?", ('{"x": 1e999}',))
        con.commit()
    _assert_main_fails_closed_and_unlinks(d4, pm4)

    # 5. Corrupt overflow timestamp 0001-01-01T00:00:00+01:00 in alert_grading_queue.
    d5, pm5, ldb5 = _seed_clean_dir("bad_overflow_ts")
    with sqlite3.connect(ldb5) as con:
        con.execute("UPDATE alert_grading_queue SET alert_ts_utc = '0001-01-01T00:00:00+01:00'")
        con.commit()
    _assert_main_fails_closed_and_unlinks(d5, pm5)

    # Even rows marked fully graded must be reconciled before pending-symbol discovery.
    d_flags, pm_flags, ldb_flags = _seed_clean_dir("missing_committed_horizons")
    with sqlite3.connect(ldb_flags) as con:
        con.execute(
            "UPDATE alert_grading_queue SET horizon_5m_graded=1, "
            "horizon_15m_graded=1, horizon_60m_graded=1"
        )
    _assert_main_fails_closed_and_unlinks(d_flags, pm_flags)

    # 6. Direct ledger unit check: empty outcome_json '' or non-dict {"horizons": []} fails closed
    # instead of silently replacing previously recorded horizon metadata.
    d6, _pm6, ldb6 = _seed_clean_dir("bad_outcome_json")
    ledger6 = AppendOnlyAlertLedger(ldb6)
    with sqlite3.connect(ldb6) as con:
        cid6, sym6, ts6, price6, side6 = con.execute(
            "SELECT case_id, symbol, alert_ts_utc, entry_price, side "
            "FROM alert_grading_queue LIMIT 1"
        ).fetchone()
    alert_dt6 = datetime.fromisoformat(ts6)
    rth_close6 = daemon_mod.compute_et_rth_close_utc(alert_dt6)
    out_5m = daemon_mod.SipForwardOutcome(
        case_id=cid6,
        symbol=sym6,
        alert_ts_utc=alert_dt6,
        rth_close_utc=rth_close6,
        side=side6,
        entry_price=Decimal(price6),
        right_censored=False,
        fwd_5m_bps=Decimal("10.0"),
        fwd_5m_bar_ts_utc=alert_dt6 + timedelta(minutes=5),
        horizon_shortfall=("+15m", "+60m"),
    )
    n1, _ = ledger6.record_graded_outcomes_detailed(
        [out_5m], graded_at_utc=alert_dt6 + timedelta(minutes=6), feed="alpaca_sip"
    )
    assert n1 == 1
    out_15m = daemon_mod.SipForwardOutcome(
        case_id=cid6,
        symbol=sym6,
        alert_ts_utc=alert_dt6,
        rth_close_utc=rth_close6,
        side=side6,
        entry_price=Decimal(price6),
        right_censored=False,
        fwd_5m_bps=Decimal("10.0"),
        fwd_15m_bps=Decimal("15.0"),
        fwd_5m_bar_ts_utc=alert_dt6 + timedelta(minutes=5),
        fwd_15m_bar_ts_utc=alert_dt6 + timedelta(minutes=15),
        horizon_shortfall=("+60m",),
    )
    for corrupt_oj in ("", '{"horizons": []}', None):
        with sqlite3.connect(ldb6) as con:
            con.execute(
                "UPDATE alert_grading_queue SET outcome_json = ? WHERE case_id = ?",
                (corrupt_oj, cid6),
            )
            con.commit()
        with pytest.raises(RuntimeError, match="Corrupt alert_grading_queue"):
            ledger6.record_graded_outcomes_detailed(
                [out_15m], graded_at_utc=alert_dt6 + timedelta(minutes=16), feed="alpaca_sip"
            )


def test_wave1a_round16_cohort_wide_validation_and_decimal_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 16 P2 fixes: cohort-wide JSON/flag validation, Decimal bounds & holdout."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    start_utc = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")

    class _ClockType(type):
        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, datetime)

    def _run_main_tick(
        out_dir: Path, bars_df: pl.DataFrame, sip_bars: list[SipBar], eval_now: datetime
    ) -> tuple[int, str]:
        class _Clock(datetime, metaclass=_ClockType):
            @classmethod
            def now(cls, tz: Any = None) -> _Clock:
                return cls.fromtimestamp(eval_now.timestamp(), tz)

        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _Clock)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (bars_df, sip_bars))
            rc = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        return rc, capsys.readouterr().err

    def _assert_fail_closed_unlink(
        out_dir: Path, bars_df: pl.DataFrame, sip_bars: list[SipBar], eval_now: datetime
    ) -> None:
        prev_manifest = out_dir / daemon_mod.MANIFEST_FILENAME
        assert prev_manifest.exists()
        rc, err = _run_main_tick(out_dir, bars_df, sip_bars, eval_now)
        assert rc == 2
        assert not prev_manifest.exists()
        err_doc = json.loads(err.strip().splitlines()[-1])
        assert err_doc["manifest_published"] is False

    # Build t=0, +5m (different identity), +6m (between horizons), and +61m (fully graded) ticks.
    bars_t0, sip_t0 = _build_multi_tick_bars(start_utc, 5, syms)
    eval_t0 = start_utc + timedelta(minutes=5, seconds=10)
    bars_t5, sip_t5 = _build_multi_tick_bars(start_utc, 10, syms)
    eval_t5 = start_utc + timedelta(minutes=10, seconds=10)
    bars_t6, sip_t6 = _build_multi_tick_bars(start_utc, 11, syms)
    eval_t6 = start_utc + timedelta(minutes=11, seconds=10)
    bars_t61, sip_t61 = _build_multi_tick_bars(start_utc, 66, syms)
    eval_t61 = start_utc + timedelta(minutes=66, seconds=10)
    bars_t62, sip_t62 = _build_multi_tick_bars(start_utc, 67, syms)
    eval_t62 = start_utc + timedelta(minutes=67, seconds=10)

    # 1. Payload 1e999 on DIFFERENT-identity +5m tick fails closed & unlinks manifest.
    d1 = tmp_path / "payload_1e999_diff_id"
    d1.mkdir()
    assert _run_main_tick(d1, bars_t0, sip_t0, eval_t0)[0] == 0
    with sqlite3.connect(d1 / daemon_mod.ALERT_LEDGER_FILENAME) as con:
        con.execute("UPDATE alerts SET payload = ?", ('{"x": 1e999}',))
        con.commit()
    _assert_fail_closed_unlink(d1, bars_t5, sip_t5, eval_t5)

    # 2. Malformed outcome_json ('', '{"horizons": []}', NULL) fails closed at +6m (between
    # horizons) AND at +61m (after full grading).
    for stage_label, seed_ticks, probe_tick in (
        (
            "between_horizons_6m",
            [(bars_t0, sip_t0, eval_t0), (bars_t5, sip_t5, eval_t5)],
            (bars_t6, sip_t6, eval_t6),
        ),
        (
            "fully_graded_61m",
            [(bars_t0, sip_t0, eval_t0), (bars_t61, sip_t61, eval_t61)],
            (bars_t62, sip_t62, eval_t62),
        ),
    ):
        for v_idx, bad_oj in enumerate(("", '{"horizons": []}', None)):
            d = tmp_path / f"oj_{stage_label}_{v_idx}"
            d.mkdir()
            for b_df, s_bars, ev_dt in seed_ticks:
                assert _run_main_tick(d, b_df, s_bars, ev_dt)[0] == 0
            with sqlite3.connect(d / daemon_mod.ALERT_LEDGER_FILENAME) as con:
                cid = con.execute(
                    "SELECT case_id FROM alert_grading_queue WHERE outcome_json IS NOT NULL LIMIT 1"
                ).fetchone()[0]
                con.execute(
                    "UPDATE alert_grading_queue SET outcome_json = ? WHERE case_id = ?",
                    (bad_oj, cid),
                )
                con.commit()
            _assert_fail_closed_unlink(d, *probe_tick)

    # 3. Unconfounded RIGHT_CENSORED non-null fwd_bps check: consistent NULL control passes,
    # then mutating ONLY fwd_bps='5.0' triggers the exact RIGHT_CENSORED fwd_bps rejection.
    d3 = tmp_path / "censored_non_null"
    d3.mkdir()
    assert _run_main_tick(d3, bars_t0, sip_t0, eval_t0)[0] == 0
    with sqlite3.connect(d3 / daemon_mod.ALERT_LEDGER_FILENAME) as con:
        cid3, sym3, price3, side3 = con.execute(
            "SELECT case_id, symbol, entry_price, side FROM alert_grading_queue LIMIT 1"
        ).fetchone()
        rec_ts = eval_t0.isoformat()
        h_map_cens = {
            hk: {
                "bar_ts_utc": None,
                "fwd_bps": None,
                "horizon": hk,
                "recorded_at_utc": rec_ts,
                "rth_clamped": True,
                "status": "RIGHT_CENSORED",
            }
            for hk in ("5m", "15m", "60m")
        }
        for hk, h_obj in h_map_cens.items():
            con.execute(
                "INSERT INTO alert_horizon_outcomes(case_id, horizon, status, fwd_bps, "
                "outcome_json, recorded_at_utc) VALUES (?, ?, 'RIGHT_CENSORED', NULL, ?, ?)",
                (cid3, hk, json.dumps(h_obj, sort_keys=True), rec_ts),
            )
        q_doc_cens = {
            "case_id": cid3,
            "entry_price": str(price3),
            "horizon_shortfall": [],
            "horizons": h_map_cens,
            "side": str(side3),
            "symbol": str(sym3),
        }
        con.execute(
            "UPDATE alert_grading_queue SET horizon_5m_graded=1, horizon_15m_graded=1, "
            "horizon_60m_graded=1, right_censored=1, last_graded_at_utc=?, outcome_json=? "
            "WHERE case_id=?",
            (rec_ts, json.dumps(q_doc_cens, sort_keys=True), cid3),
        )
        con.commit()
    # Consistent RIGHT_CENSORED control with fwd_bps=NULL MUST succeed cleanly (rc == 0).
    assert _run_main_tick(d3, bars_t5, sip_t5, eval_t5)[0] == 0
    # Mutating ONLY fwd_bps='5.0' triggers the exact RIGHT_CENSORED fwd_bps diagnostic.
    with sqlite3.connect(d3 / daemon_mod.ALERT_LEDGER_FILENAME) as con:
        con.execute(
            "UPDATE alert_horizon_outcomes SET fwd_bps = '5.0' "
            "WHERE case_id = ? AND horizon = '5m'",
            (cid3,),
        )
        con.commit()
    prev_m3 = d3 / daemon_mod.MANIFEST_FILENAME
    assert prev_m3.exists()
    rc3, err3 = _run_main_tick(d3, bars_t6, sip_t6, eval_t6)
    assert rc3 == 2
    assert not prev_m3.exists()
    err3_doc = json.loads(err3.strip().splitlines()[-1])
    assert err3_doc["manifest_published"] is False
    assert "RIGHT_CENSORED fwd_bps" in err3_doc["error"]

    # 4. Extreme Decimal exponents (fwd_bps='1e1000000' and entry_price='1e-1000000') fail closed.
    d4a = tmp_path / "dec_overflow_bps"
    d4a.mkdir()
    assert _run_main_tick(d4a, bars_t0, sip_t0, eval_t0)[0] == 0
    assert _run_main_tick(d4a, bars_t5, sip_t5, eval_t5)[0] == 0
    with sqlite3.connect(d4a / daemon_mod.ALERT_LEDGER_FILENAME) as con:
        con.execute("UPDATE alert_horizon_outcomes SET fwd_bps = '1e1000000'")
        con.commit()
    _assert_fail_closed_unlink(d4a, bars_t6, sip_t6, eval_t6)

    d4b = tmp_path / "dec_underflow_price"
    d4b.mkdir()
    assert _run_main_tick(d4b, bars_t0, sip_t0, eval_t0)[0] == 0
    with sqlite3.connect(d4b / daemon_mod.ALERT_LEDGER_FILENAME) as con:
        con.execute("UPDATE alert_grading_queue SET entry_price = '1e-1000000'")
        con.commit()
    _assert_fail_closed_unlink(d4b, bars_t5, sip_t5, eval_t5)

    # 5. Persisted sealed-holdout timestamp fails closed & unlinks manifest.
    d5 = tmp_path / "persisted_holdout"
    d5.mkdir()
    assert _run_main_tick(d5, bars_t0, sip_t0, eval_t0)[0] == 0
    with sqlite3.connect(d5 / daemon_mod.ALERT_LEDGER_FILENAME) as con:
        con.execute("UPDATE alert_grading_queue SET alert_ts_utc = '2026-10-05T15:00:00+00:00'")
        con.commit()
    _assert_fail_closed_unlink(d5, bars_t5, sip_t5, eval_t5)

    # 6. Invalid right_censored flags (-1 and 2) fail closed & unlink manifest.
    for bad_rc in (-1, 2):
        d6 = tmp_path / f"bad_rc_{bad_rc}"
        d6.mkdir()
        assert _run_main_tick(d6, bars_t0, sip_t0, eval_t0)[0] == 0
        with sqlite3.connect(d6 / daemon_mod.ALERT_LEDGER_FILENAME) as con:
            con.execute("UPDATE alert_grading_queue SET right_censored = ?", (bad_rc,))
            con.commit()
        _assert_fail_closed_unlink(d6, bars_t5, sip_t5, eval_t5)


def test_wave1a_round17_exact_cohort_consistency_and_copy_abs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 17 P2-R17.1 (exact cohort reconciliation) and P2-R17.2 (Decimal.copy_abs)."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    # 1. Exact Decimal.copy_abs() boundary check (no context rounding bypass on +/-1e12 + 1e-16).
    assert daemon_mod._parse_finite_decimal("1000000000000", field_name="ok") == Decimal(
        "1000000000000"
    )
    assert daemon_mod._parse_finite_decimal("-1000000000000", field_name="ok") == Decimal(
        "-1000000000000"
    )
    for over in ("1000000000000.0000000000000001", "-1000000000000.0000000000000001"):
        with pytest.raises(RuntimeError, match="exceeds bound"):
            daemon_mod._parse_finite_decimal(over, field_name="bps")

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    start_utc = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")

    class _ClockType(type):
        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, datetime)

    def _run_tick(
        out_dir: Path, bars_df: pl.DataFrame, sip_bars: list[SipBar], eval_now: datetime
    ) -> tuple[int, str]:
        class _Clock(datetime, metaclass=_ClockType):
            @classmethod
            def now(cls, tz: Any = None) -> _Clock:
                return cls.fromtimestamp(eval_now.timestamp(), tz)

        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _Clock)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (bars_df, sip_bars))
            rc = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        return rc, capsys.readouterr().err

    bars_t0, sip_t0 = _build_multi_tick_bars(start_utc, 5, syms)
    eval_t0 = start_utc + timedelta(minutes=5, seconds=10)
    bars_t61, sip_t61 = _build_multi_tick_bars(start_utc, 66, syms)
    eval_t61 = start_utc + timedelta(minutes=66, seconds=10)
    bars_t62, sip_t62 = _build_multi_tick_bars(start_utc, 67, syms)
    eval_t62 = start_utc + timedelta(minutes=67, seconds=10)

    def _seed_fully_graded(name: str) -> tuple[Path, Path, str]:
        d = tmp_path / name
        d.mkdir()
        assert _run_tick(d, bars_t0, sip_t0, eval_t0)[0] == 0
        assert _run_tick(d, bars_t61, sip_t61, eval_t61)[0] == 0
        ldb = d / daemon_mod.ALERT_LEDGER_FILENAME
        with sqlite3.connect(ldb) as con:
            cid = con.execute(
                "SELECT case_id FROM alert_grading_queue WHERE horizon_60m_graded = 1 LIMIT 1"
            ).fetchone()[0]
        return d, ldb, str(cid)

    def _assert_rejected(d: Path) -> None:
        pm = d / daemon_mod.MANIFEST_FILENAME
        assert pm.exists()
        rc, err = _run_tick(d, bars_t62, sip_t62, eval_t62)
        assert rc == 2
        assert not pm.exists()
        doc = json.loads(err.strip().splitlines()[-1])
        assert doc["manifest_published"] is False

    # 2a. Delete committed 60m outcome from fully graded case -> rejected.
    d_del, ldb_del, cid_del = _seed_fully_graded("del_60m")
    with sqlite3.connect(ldb_del) as con:
        con.execute(
            "DELETE FROM alert_horizon_outcomes WHERE case_id = ? AND horizon = '60m'",
            (cid_del,),
        )
        con.commit()
    _assert_rejected(d_del)

    # 2b. Mutate fwd_bps column without matching JSON -> rejected.
    d_bps, ldb_bps, cid_bps = _seed_fully_graded("tamper_bps")
    with sqlite3.connect(ldb_bps) as con:
        con.execute(
            "UPDATE alert_horizon_outcomes SET fwd_bps = '-500' "
            "WHERE case_id = ? AND horizon = '5m'",
            (cid_bps,),
        )
        con.commit()
    _assert_rejected(d_bps)

    # 2c. Replace committed horizons.5m with null in queue outcome_json -> rejected.
    d_null, ldb_null, cid_null = _seed_fully_graded("null_h5")
    with sqlite3.connect(ldb_null) as con:
        oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_grading_queue WHERE case_id = ?", (cid_null,)
            ).fetchone()[0]
        )
        oj["horizons"]["5m"] = None
        con.execute(
            "UPDATE alert_grading_queue SET outcome_json = ? WHERE case_id = ?",
            (json.dumps(oj, sort_keys=True), cid_null),
        )
        con.commit()
    _assert_rejected(d_null)

    # 2d. Sealed-holdout bar_ts_utc inside horizon JSON (both tables) -> rejected.
    d_ho, ldb_ho, cid_ho = _seed_fully_graded("holdout_bar_ts")
    with sqlite3.connect(ldb_ho) as con:
        h_oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_horizon_outcomes "
                "WHERE case_id = ? AND horizon = '5m'",
                (cid_ho,),
            ).fetchone()[0]
        )
        h_oj["bar_ts_utc"] = "2026-10-05T15:00:00+00:00"
        con.execute(
            "UPDATE alert_horizon_outcomes SET outcome_json = ? "
            "WHERE case_id = ? AND horizon = '5m'",
            (json.dumps(h_oj, sort_keys=True), cid_ho),
        )
        q_oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_grading_queue WHERE case_id = ?", (cid_ho,)
            ).fetchone()[0]
        )
        q_oj["horizons"]["5m"] = h_oj
        con.execute(
            "UPDATE alert_grading_queue SET outcome_json = ? WHERE case_id = ?",
            (json.dumps(q_oj, sort_keys=True), cid_ho),
        )
        con.commit()
    _assert_rejected(d_ho)

    # 2e. Corrupt last_graded_at_utc -> rejected.
    d_lg, ldb_lg, cid_lg = _seed_fully_graded("corrupt_last_graded")
    with sqlite3.connect(ldb_lg) as con:
        con.execute(
            "UPDATE alert_grading_queue SET last_graded_at_utc = 'not-a-ts' WHERE case_id = ?",
            (cid_lg,),
        )
        con.commit()
    _assert_rejected(d_lg)

    # 2f. Corrupt recorded_at_utc -> rejected.
    d_rec, ldb_rec, cid_rec = _seed_fully_graded("corrupt_recorded_at")
    with sqlite3.connect(ldb_rec) as con:
        con.execute(
            "UPDATE alert_horizon_outcomes SET recorded_at_utc = 'not-a-ts' "
            "WHERE case_id = ? AND horizon = '5m'",
            (cid_rec,),
        )
        con.commit()
    _assert_rejected(d_rec)


def test_wave1a_round18_transactional_partial_horizon_and_orphan_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 18 P2-R17.1: partial-horizon corruption cannot be concealed by later writes."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    start_utc = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")

    class _ClockType(type):
        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, datetime)

    def _run_tick(
        out_dir: Path, bars_df: pl.DataFrame, sip_bars: list[SipBar], eval_now: datetime
    ) -> tuple[int, str]:
        class _Clock(datetime, metaclass=_ClockType):
            @classmethod
            def now(cls, tz: Any = None) -> _Clock:
                return cls.fromtimestamp(eval_now.timestamp(), tz)

        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _Clock)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (bars_df, sip_bars))
            rc = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        return rc, capsys.readouterr().err

    bars_t0, sip_t0 = _build_multi_tick_bars(start_utc, 5, syms)
    eval_t0 = start_utc + timedelta(minutes=5, seconds=10)
    bars_t5, sip_t5 = _build_multi_tick_bars(start_utc, 10, syms)
    eval_t5 = start_utc + timedelta(minutes=10, seconds=10)
    bars_t16, sip_t16 = _build_multi_tick_bars(start_utc, 21, syms)
    eval_t16 = start_utc + timedelta(minutes=21, seconds=10)
    bars_t61, sip_t61 = _build_multi_tick_bars(start_utc, 66, syms)
    eval_t61 = start_utc + timedelta(minutes=66, seconds=10)
    bars_t62, sip_t62 = _build_multi_tick_bars(start_utc, 67, syms)
    eval_t62 = start_utc + timedelta(minutes=67, seconds=10)

    def _seed_5m_graded(name: str) -> tuple[Path, Path, str]:
        d = tmp_path / name
        d.mkdir()
        assert _run_tick(d, bars_t0, sip_t0, eval_t0)[0] == 0
        assert _run_tick(d, bars_t5, sip_t5, eval_t5)[0] == 0
        ldb = d / daemon_mod.ALERT_LEDGER_FILENAME
        with sqlite3.connect(ldb) as con:
            cid = con.execute(
                "SELECT case_id FROM alert_grading_queue WHERE horizon_5m_graded = 1 LIMIT 1"
            ).fetchone()[0]
        return d, ldb, str(cid)

    def _assert_rejected_without_15m_commit(d: Path, ldb: Path, cid: str) -> None:
        pm = d / daemon_mod.MANIFEST_FILENAME
        assert pm.exists()
        rc, err = _run_tick(d, bars_t16, sip_t16, eval_t16)
        assert rc == 2
        assert not pm.exists()
        doc = json.loads(err.strip().splitlines()[-1])
        assert doc["manifest_published"] is False
        # Rollback guarantee: +15m outcome MUST NOT have been written.
        with sqlite3.connect(ldb) as con:
            n_15m = con.execute(
                "SELECT COUNT(*) FROM alert_horizon_outcomes WHERE case_id = ? AND horizon = '15m'",
                (cid,),
            ).fetchone()[0]
        assert n_15m == 0

    # 1. Corrupt last_graded_at_utc after +5m MUST NOT be overwritten/concealed by +15m tick.
    d1, ldb1, cid1 = _seed_5m_graded("r18_last_graded_5m")
    with sqlite3.connect(ldb1) as con:
        con.execute(
            "UPDATE alert_grading_queue SET last_graded_at_utc = 'not-a-ts' WHERE case_id = ?",
            (cid1,),
        )
        con.commit()
    _assert_rejected_without_15m_commit(d1, ldb1, cid1)

    # 2. Mutate queue side LONG->SHORT after +5m -> rejected before +15m grading/commit.
    d2, ldb2, cid2 = _seed_5m_graded("r18_side_drift_5m")
    with sqlite3.connect(ldb2) as con:
        cur_side = con.execute(
            "SELECT side FROM alert_grading_queue WHERE case_id = ?", (cid2,)
        ).fetchone()[0]
        flip = "SHORT" if str(cur_side).upper() == "LONG" else "LONG"
        con.execute("UPDATE alert_grading_queue SET side = ? WHERE case_id = ?", (flip, cid2))
        con.commit()
    _assert_rejected_without_15m_commit(d2, ldb2, cid2)

    # 3. Mutate queue entry_price after +5m -> rejected before +15m grading/commit.
    d3, ldb3, cid3 = _seed_5m_graded("r18_price_drift_5m")
    with sqlite3.connect(ldb3) as con:
        con.execute(
            "UPDATE alert_grading_queue SET entry_price = '999.99' WHERE case_id = ?",
            (cid3,),
        )
        con.commit()
    _assert_rejected_without_15m_commit(d3, ldb3, cid3)

    # 4. Corrupt existing +5m fwd_bps column -> writer MUST roll back without committing +15m.
    d4, ldb4, cid4 = _seed_5m_graded("r18_bps_drift_5m")
    with sqlite3.connect(ldb4) as con:
        con.execute(
            "UPDATE alert_horizon_outcomes SET fwd_bps = '-500' "
            "WHERE case_id = ? AND horizon = '5m'",
            (cid4,),
        )
        con.commit()
    _assert_rejected_without_15m_commit(d4, ldb4, cid4)

    # 5. Delete fully graded queue row leaving orphan alert & 3 horizon outcomes -> rejected.
    d5 = tmp_path / "r18_orphan_delete_queue"
    d5.mkdir()
    assert _run_tick(d5, bars_t0, sip_t0, eval_t0)[0] == 0
    assert _run_tick(d5, bars_t61, sip_t61, eval_t61)[0] == 0
    ldb5 = d5 / daemon_mod.ALERT_LEDGER_FILENAME
    with sqlite3.connect(ldb5) as con:
        cid5 = con.execute(
            "SELECT case_id FROM alert_grading_queue WHERE horizon_60m_graded = 1 LIMIT 1"
        ).fetchone()[0]
        con.execute("DELETE FROM alert_grading_queue WHERE case_id = ?", (cid5,))
        con.commit()
    pm5 = d5 / daemon_mod.MANIFEST_FILENAME
    assert pm5.exists()
    rc5, err5 = _run_tick(d5, bars_t62, sip_t62, eval_t62)
    assert rc5 == 2
    assert not pm5.exists()
    doc5 = json.loads(err5.strip().splitlines()[-1])
    assert doc5["manifest_published"] is False
    assert "orphan" in doc5["error"].lower()


def test_wave1a_round19_whole_tick_rollback_feed_drift_and_snapshot_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 19 P2-R17.1 closure: whole-tick zero-mutation, feed drift & unknown batch."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    start_utc = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")

    class _ClockType(type):
        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, datetime)

    def _run_tick(
        out_dir: Path, bars_df: pl.DataFrame, sip_bars: list[SipBar], eval_now: datetime
    ) -> tuple[int, str]:
        class _Clock(datetime, metaclass=_ClockType):
            @classmethod
            def now(cls, tz: Any = None) -> _Clock:
                return cls.fromtimestamp(eval_now.timestamp(), tz)

        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _Clock)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (bars_df, sip_bars))
            rc = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        return rc, capsys.readouterr().err

    bars_t0, sip_t0 = _build_multi_tick_bars(start_utc, 5, syms)
    eval_t0 = start_utc + timedelta(minutes=5, seconds=10)
    bars_t5, sip_t5 = _build_multi_tick_bars(start_utc, 10, syms)
    eval_t5 = start_utc + timedelta(minutes=10, seconds=10)
    bars_t16, sip_t16 = _build_multi_tick_bars(start_utc, 21, syms)
    eval_t16 = start_utc + timedelta(minutes=21, seconds=10)

    def _seed_5m(name: str) -> tuple[Path, Path, str]:
        d = tmp_path / name
        d.mkdir()
        assert _run_tick(d, bars_t0, sip_t0, eval_t0)[0] == 0
        assert _run_tick(d, bars_t5, sip_t5, eval_t5)[0] == 0
        ldb = d / daemon_mod.ALERT_LEDGER_FILENAME
        with sqlite3.connect(ldb) as con:
            cid = con.execute(
                "SELECT case_id FROM alert_grading_queue WHERE horizon_5m_graded = 1 LIMIT 1"
            ).fetchone()[0]
        return d, ldb, str(cid)

    def _counts(ldb: Path) -> tuple[int, int, int]:
        with sqlite3.connect(ldb) as con:
            return (
                int(con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]),
                int(con.execute("SELECT COUNT(*) FROM alert_grading_queue").fetchone()[0]),
                int(con.execute("SELECT COUNT(*) FROM alert_horizon_outcomes").fetchone()[0]),
            )

    def _assert_zero_mutation_reject(d: Path, ldb: Path) -> None:
        before = _counts(ldb)
        pm = d / daemon_mod.MANIFEST_FILENAME
        assert pm.exists()
        rc, err = _run_tick(d, bars_t16, sip_t16, eval_t16)
        assert rc == 2
        assert not pm.exists()
        doc = json.loads(err.strip().splitlines()[-1])
        assert doc["manifest_published"] is False
        # Whole-tick zero-mutation guarantee: alerts, queue, and outcomes counts unchanged.
        assert _counts(ldb) == before

    # 1. Valid-format but shifted last_graded_at_utc (+1m from recorded_at_utc) -> rejected.
    d1, ldb1, cid1 = _seed_5m("r19_shifted_last_graded")
    with sqlite3.connect(ldb1) as con:
        cur_lg = con.execute(
            "SELECT last_graded_at_utc FROM alert_grading_queue WHERE case_id = ?", (cid1,)
        ).fetchone()[0]
        shifted = (datetime.fromisoformat(str(cur_lg)) + timedelta(minutes=1)).isoformat()
        con.execute(
            "UPDATE alert_grading_queue SET last_graded_at_utc = ? WHERE case_id = ?",
            (shifted, cid1),
        )
        con.commit()
    _assert_zero_mutation_reject(d1, ldb1)

    # 2. Queue feed drift (alpaca_sip -> offline_synthetic) -> rejected with zero mutations.
    d2, ldb2, cid2 = _seed_5m("r19_feed_drift")
    with sqlite3.connect(ldb2) as con:
        con.execute(
            "UPDATE alert_grading_queue SET feed = 'offline_synthetic' WHERE case_id = ?",
            (cid2,),
        )
        con.commit()
    _assert_zero_mutation_reject(d2, ldb2)

    # 3. Tampered partial horizon_shortfall ([]) -> rejected with zero mutations.
    d3, ldb3, cid3 = _seed_5m("r19_shortfall_tamper")
    with sqlite3.connect(ldb3) as con:
        oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_grading_queue WHERE case_id = ?", (cid3,)
            ).fetchone()[0]
        )
        oj["horizon_shortfall"] = []
        con.execute(
            "UPDATE alert_grading_queue SET outcome_json = ? WHERE case_id = ?",
            (json.dumps(oj, sort_keys=True), cid3),
        )
        con.commit()
    _assert_zero_mutation_reject(d3, ldb3)

    # 4. Mixed valid + unknown case_id batch in record_graded_outcomes_detailed rolls back all.
    d4, ldb4, cid4 = _seed_5m("r19_mixed_unknown_batch")
    ledger4 = AppendOnlyAlertLedger(ldb4)
    before4 = _counts(ldb4)
    with sqlite3.connect(ldb4) as con:
        sym4, ts4, price4, side4 = con.execute(
            "SELECT symbol, alert_ts_utc, entry_price, side "
            "FROM alert_grading_queue WHERE case_id = ?",
            (cid4,),
        ).fetchone()
    alert_dt4 = datetime.fromisoformat(str(ts4))
    rth_close4 = daemon_mod.compute_et_rth_close_utc(alert_dt4)
    valid_15m = daemon_mod.SipForwardOutcome(
        case_id=cid4,
        symbol=str(sym4),
        alert_ts_utc=alert_dt4,
        rth_close_utc=rth_close4,
        side=side4,
        entry_price=Decimal(str(price4)),
        right_censored=False,
        fwd_5m_bps=Decimal("10.0"),
        fwd_15m_bps=Decimal("20.0"),
        fwd_5m_bar_ts_utc=alert_dt4 + timedelta(minutes=5),
        fwd_15m_bar_ts_utc=alert_dt4 + timedelta(minutes=15),
        horizon_shortfall=("+60m",),
    )
    unknown_out = daemon_mod.SipForwardOutcome(
        case_id="wsl717_nonexistent_case_id",
        symbol="NVDA",
        alert_ts_utc=alert_dt4,
        rth_close_utc=rth_close4,
        side="LONG",
        entry_price=Decimal("100.0"),
        right_censored=False,
        fwd_5m_bps=Decimal("10.0"),
        fwd_5m_bar_ts_utc=alert_dt4 + timedelta(minutes=5),
        horizon_shortfall=("+15m", "+60m"),
    )
    with pytest.raises(RuntimeError, match="Unknown or cross-feed"):
        ledger4.record_graded_outcomes_detailed(
            [valid_15m, unknown_out],
            graded_at_utc=alert_dt4 + timedelta(minutes=16),
            feed="alpaca_sip",
        )
    assert _counts(ldb4) == before4


def test_wave1a_round20_out_of_order_blank_feed_mode_drift_and_horizon_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Round 20 P2-R20.1..4 + full-row equality & concurrent WAL snapshot reader."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setattr(
        daemon_mod, "resolve_alpaca_env_creds", lambda _acct: ("test_id", "test_token")
    )
    monkeypatch.setattr(daemon_mod, "_sip_closure", lambda _now, _pub: None)

    start_utc = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")

    class _ClockType(type):
        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, datetime)

    def _run_tick(
        out_dir: Path, bars_df: pl.DataFrame, sip_bars: list[SipBar], eval_now: datetime
    ) -> tuple[int, str]:
        class _Clock(datetime, metaclass=_ClockType):
            @classmethod
            def now(cls, tz: Any = None) -> _Clock:
                return cls.fromtimestamp(eval_now.timestamp(), tz)

        with monkeypatch.context() as mp:
            mp.setattr(daemon_mod, "datetime", _Clock)
            mp.setattr(daemon_mod, "fetch_alpaca_sip_bars", lambda _s, **_kw: (bars_df, sip_bars))
            rc = daemon_mod.main(
                [
                    "--once",
                    "--bars-source",
                    "alpaca_sip",
                    "--symbols",
                    ",".join(syms),
                    "--manifest-dir",
                    str(out_dir),
                ]
            )
        return rc, capsys.readouterr().err

    def _snapshot_rows(ldb: Path) -> dict[str, list[tuple[Any, ...]]]:
        with sqlite3.connect(ldb) as con:
            return {
                "alerts": con.execute(
                    "SELECT seq, identity, emitted, feed, pool, payload FROM alerts ORDER BY seq"
                ).fetchall(),
                "queue": con.execute(
                    "SELECT * FROM alert_grading_queue ORDER BY case_id"
                ).fetchall(),
                "outcomes": con.execute(
                    "SELECT * FROM alert_horizon_outcomes ORDER BY case_id, horizon"
                ).fetchall(),
            }

    bars_t0, sip_t0 = _build_multi_tick_bars(start_utc, 5, syms)
    eval_t0 = start_utc + timedelta(minutes=5, seconds=10)
    bars_t5, sip_t5 = _build_multi_tick_bars(start_utc, 10, syms)
    eval_t5 = start_utc + timedelta(minutes=10, seconds=10)
    bars_t16, sip_t16 = _build_multi_tick_bars(start_utc, 21, syms)
    eval_t16 = start_utc + timedelta(minutes=21, seconds=10)

    # 1. P2-R20.1: Out-of-order grading (+15m at 15:17 UTC, then +5m at 15:06 UTC) preserves
    # max(recorded_at_utc) in last_graded_at_utc and passes summary reconciliation.
    d1 = tmp_path / "r20_out_of_order"
    d1.mkdir()
    assert _run_tick(d1, bars_t0, sip_t0, eval_t0)[0] == 0
    ldb1 = d1 / daemon_mod.ALERT_LEDGER_FILENAME
    ledger1 = AppendOnlyAlertLedger(ldb1)
    with sqlite3.connect(ldb1) as con:
        cid1, sym1, ts1, price1, side1 = con.execute(
            "SELECT case_id, symbol, alert_ts_utc, entry_price, side "
            "FROM alert_grading_queue LIMIT 1"
        ).fetchone()
    alert_dt1 = datetime.fromisoformat(str(ts1))
    rth_close1 = daemon_mod.compute_et_rth_close_utc(alert_dt1)
    out_15m_first = daemon_mod.SipForwardOutcome(
        case_id=str(cid1),
        symbol=str(sym1),
        alert_ts_utc=alert_dt1,
        rth_close_utc=rth_close1,
        side=side1,
        entry_price=Decimal(str(price1)),
        right_censored=False,
        fwd_15m_bps=Decimal("25.0"),
        fwd_15m_bar_ts_utc=alert_dt1 + timedelta(minutes=15),
        horizon_shortfall=("+5m", "+60m"),
    )
    out_5m_second = daemon_mod.SipForwardOutcome(
        case_id=str(cid1),
        symbol=str(sym1),
        alert_ts_utc=alert_dt1,
        rth_close_utc=rth_close1,
        side=side1,
        entry_price=Decimal(str(price1)),
        right_censored=False,
        fwd_5m_bps=Decimal("10.0"),
        fwd_5m_bar_ts_utc=alert_dt1 + timedelta(minutes=5),
        horizon_shortfall=("+15m", "+60m"),
    )
    t_later = alert_dt1 + timedelta(minutes=17)
    t_earlier = alert_dt1 + timedelta(minutes=6)
    assert (
        ledger1.record_graded_outcomes_detailed(
            [out_15m_first], graded_at_utc=t_later, feed="alpaca_sip"
        )[0]
        == 1
    )
    assert (
        ledger1.record_graded_outcomes_detailed(
            [out_5m_second], graded_at_utc=t_earlier, feed="alpaca_sip"
        )[0]
        == 1
    )
    with sqlite3.connect(ldb1) as con:
        lg_ts = con.execute(
            "SELECT last_graded_at_utc FROM alert_grading_queue WHERE case_id = ?", (cid1,)
        ).fetchone()[0]
    assert datetime.fromisoformat(str(lg_ts)) == t_later
    sum1 = ledger1.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")
    assert sum1.horizon_5m.n_graded == 1
    assert sum1.horizon_15m.n_graded == 1

    # 2. P2-R20.2: Blank feed corruption persists across ledger re-init & fails closed with
    # full-row equality (never silently repaired by _init_schema()).
    d2 = tmp_path / "r20_blank_feed"
    d2.mkdir()
    assert _run_tick(d2, bars_t0, sip_t0, eval_t0)[0] == 0
    ldb2 = d2 / daemon_mod.ALERT_LEDGER_FILENAME
    with sqlite3.connect(ldb2) as con:
        con.execute("UPDATE alert_grading_queue SET feed = ''")
        con.commit()
    before2 = _snapshot_rows(ldb2)
    # Re-initializing AppendOnlyAlertLedger MUST NOT repair blank feed on an existing schema.
    _ = AppendOnlyAlertLedger(ldb2)
    assert _snapshot_rows(ldb2) == before2
    pm2 = d2 / daemon_mod.MANIFEST_FILENAME
    assert pm2.exists()
    rc2, _ = _run_tick(d2, bars_t5, sip_t5, eval_t5)
    assert rc2 == 2
    assert not pm2.exists()
    assert _snapshot_rows(ldb2) == before2

    # 3. P2-R20.3: Mode drift (prospective_paper -> prewall_pit) rejected BEFORE append_alerts
    # commits, preserving exact full-row equality across all 3 tables.
    d3 = tmp_path / "r20_mode_drift"
    d3.mkdir()
    assert _run_tick(d3, bars_t0, sip_t0, eval_t0)[0] == 0
    assert _run_tick(d3, bars_t5, sip_t5, eval_t5)[0] == 0
    ldb3 = d3 / daemon_mod.ALERT_LEDGER_FILENAME
    with sqlite3.connect(ldb3) as con:
        cid3 = con.execute("SELECT case_id FROM alert_grading_queue LIMIT 1").fetchone()[0]
        con.execute(
            "UPDATE alert_grading_queue SET mode = 'prewall_pit' WHERE case_id = ?", (cid3,)
        )
        con.commit()
    before3 = _snapshot_rows(ldb3)
    pm3 = d3 / daemon_mod.MANIFEST_FILENAME
    assert pm3.exists()
    rc3, err3 = _run_tick(d3, bars_t16, sip_t16, eval_t16)
    assert rc3 == 2
    assert not pm3.exists()
    assert json.loads(err3.strip().splitlines()[-1])["manifest_published"] is False
    assert _snapshot_rows(ldb3) == before3

    # 4. P2-R20.4: Invalid forward-bar evidence (same-bar +5m, +60m bar as +5m, missing bar_ts)
    # rejected BEFORE commit with exact full-row equality preserved.
    d4 = tmp_path / "r20_invalid_bar_ts"
    d4.mkdir()
    assert _run_tick(d4, bars_t0, sip_t0, eval_t0)[0] == 0
    ldb4 = d4 / daemon_mod.ALERT_LEDGER_FILENAME
    ledger4 = AppendOnlyAlertLedger(ldb4)
    with sqlite3.connect(ldb4) as con:
        cid4, sym4, ts4, price4, side4 = con.execute(
            "SELECT case_id, symbol, alert_ts_utc, entry_price, side "
            "FROM alert_grading_queue LIMIT 1"
        ).fetchone()
    alert_dt4 = datetime.fromisoformat(str(ts4))
    rth_close4 = daemon_mod.compute_et_rth_close_utc(alert_dt4)
    before4 = _snapshot_rows(ldb4)
    for bad_bar_ts in (
        alert_dt4,
        alert_dt4 + timedelta(minutes=60),
        alert_dt4 + timedelta(minutes=1),
        None,
    ):
        bad_out = daemon_mod.SipForwardOutcome(
            case_id=str(cid4),
            symbol=str(sym4),
            alert_ts_utc=alert_dt4,
            rth_close_utc=rth_close4,
            side=side4,
            entry_price=Decimal(str(price4)),
            right_censored=False,
            fwd_5m_bps=Decimal("10.0"),
            fwd_5m_bar_ts_utc=bad_bar_ts,
            horizon_shortfall=("+15m", "+60m"),
        )
        with pytest.raises(RuntimeError, match="Corrupt GRADED horizon 5m"):
            ledger4.record_graded_outcomes_detailed(
                [bad_out], graded_at_utc=alert_dt4 + timedelta(minutes=6), feed="alpaca_sip"
            )
        assert _snapshot_rows(ldb4) == before4

    # 5. Nit: File-backed WAL concurrent snapshot reader isolation test.
    d5 = tmp_path / "r20_wal_snapshot"
    d5.mkdir()
    assert _run_tick(d5, bars_t0, sip_t0, eval_t0)[0] == 0
    assert _run_tick(d5, bars_t5, sip_t5, eval_t5)[0] == 0
    ldb5 = d5 / daemon_mod.ALERT_LEDGER_FILENAME
    ledger5 = AppendOnlyAlertLedger(ldb5)
    reader_con = ledger5._connect()
    try:
        reader_con.isolation_level = None
        reader_con.execute("BEGIN DEFERRED")
        # Pin reader WAL snapshot via initial SELECT before concurrent +15m commit.
        pre_sum = ledger5._validate_and_summarize_on_conn(
            reader_con, mode="prospective_paper", feed="alpaca_sip"
        )
        assert pre_sum.horizon_5m.n_graded == len(syms)
        assert pre_sum.horizon_15m.n_graded == 0
        # Concurrent writer commits +15m tick on a separate connection.
        assert _run_tick(d5, bars_t16, sip_t16, eval_t16)[0] == 0
        # Same pinned reader snapshot still validates consistently without torn-read error.
        still_pre = ledger5._validate_and_summarize_on_conn(
            reader_con, mode="prospective_paper", feed="alpaca_sip"
        )
        assert still_pre.horizon_15m.n_graded == 0
    finally:
        if reader_con.in_transaction:
            reader_con.execute("ROLLBACK")
        reader_con.close()
    # Fresh snapshot sees the committed +15m grades cleanly.
    post_sum = ledger5.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")
    assert post_sum.horizon_15m.n_graded >= len(syms)


def test_wave1a_round21_naive_ts_canonical_rth_close_and_contradictory_censor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Round 21 P2.1..3 & Nit: naive ts, bad rth_close, contradictory censor roll back."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    start_utc = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
    bars_t0, sip_t0 = _build_multi_tick_bars(start_utc, 5, syms)
    eval_t0 = start_utc + timedelta(minutes=5, seconds=10)

    out_dir = tmp_path / "r21_checks"
    out_dir.mkdir()
    run_once(
        manifest_dir=out_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t0,
        external_sip_bars=sip_t0,
        external_nbbo_spreads_bps={s: 3.0 for s in syms},
        external_quote_timestamps_utc={s: eval_t0 for s in syms},
        sec_offline_filings={s: [] for s in syms},
        now_utc=eval_t0,
        bars_source="alpaca_sip",
    )
    ldb = out_dir / daemon_mod.ALERT_LEDGER_FILENAME
    ledger = AppendOnlyAlertLedger(ldb)
    with sqlite3.connect(ldb) as con:
        cid, sym, ts_raw, price_raw, side = con.execute(
            "SELECT case_id, symbol, alert_ts_utc, entry_price, side "
            "FROM alert_grading_queue LIMIT 1"
        ).fetchone()
    alert_dt = datetime.fromisoformat(str(ts_raw))
    rth_close = daemon_mod.compute_et_rth_close_utc(alert_dt)

    def _snap() -> dict[str, list[tuple[Any, ...]]]:
        with sqlite3.connect(ldb) as con:
            return {
                "alerts": con.execute("SELECT * FROM alerts ORDER BY seq").fetchall(),
                "queue": con.execute(
                    "SELECT * FROM alert_grading_queue ORDER BY case_id"
                ).fetchall(),
                "outcomes": con.execute(
                    "SELECT * FROM alert_horizon_outcomes ORDER BY case_id, horizon"
                ).fetchall(),
            }

    before = _snap()

    # 1. Naive +5m bar_ts_utc rejected BEFORE commit & never poisons ledger.
    naive_out = daemon_mod.SipForwardOutcome(
        case_id=str(cid),
        symbol=str(sym),
        alert_ts_utc=alert_dt,
        rth_close_utc=rth_close,
        side=side,
        entry_price=Decimal(str(price_raw)),
        right_censored=False,
        fwd_5m_bps=Decimal("10.0"),
        fwd_5m_bar_ts_utc=(alert_dt + timedelta(minutes=5)).replace(tzinfo=None),
        horizon_shortfall=("+15m", "+60m"),
    )
    with pytest.raises(RuntimeError, match="naive"):
        ledger.record_graded_outcomes_detailed(
            [naive_out], graded_at_utc=alert_dt + timedelta(minutes=6), feed="alpaca_sip"
        )
    assert _snap() == before

    # 2. Incorrect supplied rth_close_utc (premature 15:06 UTC) rejected BEFORE commit.
    bad_close_out = daemon_mod.SipForwardOutcome(
        case_id=str(cid),
        symbol=str(sym),
        alert_ts_utc=alert_dt,
        rth_close_utc=alert_dt + timedelta(minutes=1),
        side=side,
        entry_price=Decimal(str(price_raw)),
        right_censored=False,
        fwd_5m_bps=Decimal("10.0"),
        fwd_5m_bar_ts_utc=alert_dt + timedelta(minutes=5),
        horizon_shortfall=("+15m", "+60m"),
    )
    with pytest.raises(RuntimeError, match="rth_close_utc"):
        ledger.record_graded_outcomes_detailed(
            [bad_close_out], graded_at_utc=alert_dt + timedelta(minutes=1), feed="alpaca_sip"
        )
    assert _snap() == before

    # 3. Contradictory right_censored=True with non-null +5m return rejected BEFORE commit.
    contradict_out = daemon_mod.SipForwardOutcome(
        case_id=str(cid),
        symbol=str(sym),
        alert_ts_utc=alert_dt,
        rth_close_utc=rth_close,
        side=side,
        entry_price=Decimal(str(price_raw)),
        right_censored=True,
        fwd_5m_bps=Decimal("10.0"),
        fwd_5m_bar_ts_utc=alert_dt + timedelta(minutes=5),
        horizon_shortfall=(),
    )
    with pytest.raises(RuntimeError, match="right_censored contradicts"):
        ledger.record_graded_outcomes_detailed(
            [contradict_out], graded_at_utc=alert_dt + timedelta(minutes=6), feed="alpaca_sip"
        )
    assert _snap() == before

    # Ledger remains completely healthy for summary and subsequent legitimate grading.
    summary = ledger.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")
    assert summary.n_total == len(syms)
    assert summary.horizon_5m.n_graded == 0


def test_wave1a_round22_1m_censor_contradiction_and_persisted_ts_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Round 22 P2.1 (1m censor contradiction) & P2.2 (censored bar_ts & bar<=recorded)."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    start_utc = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    syms = ("NVDA", "AMD", "MU", "PLTR", "SMCI", "TSLA")
    bars_t0, sip_t0 = _build_multi_tick_bars(start_utc, 5, syms)
    eval_t0 = start_utc + timedelta(minutes=5, seconds=10)

    out_dir = tmp_path / "r22_checks"
    out_dir.mkdir()
    run_once(
        manifest_dir=out_dir,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t0,
        external_sip_bars=sip_t0,
        external_nbbo_spreads_bps={s: 3.0 for s in syms},
        external_quote_timestamps_utc={s: eval_t0 for s in syms},
        sec_offline_filings={s: [] for s in syms},
        now_utc=eval_t0,
        bars_source="alpaca_sip",
    )
    ldb = out_dir / daemon_mod.ALERT_LEDGER_FILENAME
    ledger = AppendOnlyAlertLedger(ldb)
    with sqlite3.connect(ldb) as con:
        cid, sym, ts_raw, price_raw, side = con.execute(
            "SELECT case_id, symbol, alert_ts_utc, entry_price, side "
            "FROM alert_grading_queue LIMIT 1"
        ).fetchone()
    alert_dt = datetime.fromisoformat(str(ts_raw))
    rth_close = daemon_mod.compute_et_rth_close_utc(alert_dt)

    def _snap() -> dict[str, list[tuple[Any, ...]]]:
        with sqlite3.connect(ldb) as con:
            return {
                "alerts": con.execute("SELECT * FROM alerts ORDER BY seq").fetchall(),
                "queue": con.execute(
                    "SELECT * FROM alert_grading_queue ORDER BY case_id"
                ).fetchall(),
                "outcomes": con.execute(
                    "SELECT * FROM alert_horizon_outcomes ORDER BY case_id, horizon"
                ).fetchall(),
            }

    before = _snap()

    # 1a & 1b. P2-R22.1: fwd_1m_bps or fwd_1m_bar_ts_utc combined with right_censored=True
    # rejected BEFORE mutation with full-row equality preserved.
    for b1m, t1m in (
        (Decimal("5.0"), None),
        (None, alert_dt + timedelta(minutes=1)),
    ):
        bad_1m = daemon_mod.SipForwardOutcome(
            case_id=str(cid),
            symbol=str(sym),
            alert_ts_utc=alert_dt,
            rth_close_utc=rth_close,
            side=side,
            entry_price=Decimal(str(price_raw)),
            right_censored=True,
            fwd_1m_bps=b1m,
            fwd_1m_bar_ts_utc=t1m,
            horizon_shortfall=(),
        )
        with pytest.raises(RuntimeError, match="right_censored contradicts"):
            ledger.record_graded_outcomes_detailed(
                [bad_1m], graded_at_utc=alert_dt + timedelta(minutes=6), feed="alpaca_sip"
            )
        assert _snap() == before

    # 2a. P2-R22.2: Persisted GRADED bar_ts_utc > recorded_at_utc (even synchronized across both
    # JSON copies) is rejected by summary reconciliation.
    good_5m = daemon_mod.SipForwardOutcome(
        case_id=str(cid),
        symbol=str(sym),
        alert_ts_utc=alert_dt,
        rth_close_utc=rth_close,
        side=side,
        entry_price=Decimal(str(price_raw)),
        right_censored=False,
        fwd_5m_bps=Decimal("10.0"),
        fwd_5m_bar_ts_utc=alert_dt + timedelta(minutes=5),
        horizon_shortfall=("+15m", "+60m"),
    )
    assert (
        ledger.record_graded_outcomes_detailed(
            [good_5m], graded_at_utc=alert_dt + timedelta(minutes=6), feed="alpaca_sip"
        )[0]
        == 1
    )
    early_rec = (alert_dt + timedelta(minutes=2)).isoformat()
    with sqlite3.connect(ldb) as con:
        h_oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_horizon_outcomes "
                "WHERE case_id = ? AND horizon = '5m'",
                (cid,),
            ).fetchone()[0]
        )
        h_oj["recorded_at_utc"] = early_rec
        con.execute(
            "UPDATE alert_horizon_outcomes SET recorded_at_utc = ?, outcome_json = ? "
            "WHERE case_id = ? AND horizon = '5m'",
            (early_rec, json.dumps(h_oj, sort_keys=True), cid),
        )
        q_oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_grading_queue WHERE case_id = ?", (cid,)
            ).fetchone()[0]
        )
        q_oj["horizons"]["5m"] = h_oj
        con.execute(
            "UPDATE alert_grading_queue SET last_graded_at_utc = ?, outcome_json = ? "
            "WHERE case_id = ?",
            (early_rec, json.dumps(q_oj, sort_keys=True), cid),
        )
        con.commit()
    with pytest.raises(RuntimeError, match="> recorded_at_utc"):
        ledger.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")

    # 2b. P2-R22.2: Persisted RIGHT_CENSORED row with non-null bar_ts_utc (even synchronized
    # across both JSON copies) is rejected by summary reconciliation.
    out_dir2 = tmp_path / "r22_censored_bar_ts"
    out_dir2.mkdir()
    run_once(
        manifest_dir=out_dir2,
        mode="prospective_paper",
        repo_root=REPO_ROOT,
        external_bars_df=bars_t0,
        external_sip_bars=sip_t0,
        external_nbbo_spreads_bps={s: 3.0 for s in syms},
        external_quote_timestamps_utc={s: eval_t0 for s in syms},
        sec_offline_filings={s: [] for s in syms},
        now_utc=eval_t0,
        bars_source="alpaca_sip",
    )
    ldb2 = out_dir2 / daemon_mod.ALERT_LEDGER_FILENAME
    ledger2 = AppendOnlyAlertLedger(ldb2)
    with sqlite3.connect(ldb2) as con:
        cid2, sym2, ts2, price2, side2 = con.execute(
            "SELECT case_id, symbol, alert_ts_utc, entry_price, side "
            "FROM alert_grading_queue LIMIT 1"
        ).fetchone()
    alert_dt2 = datetime.fromisoformat(str(ts2))
    rth_close2 = daemon_mod.compute_et_rth_close_utc(alert_dt2)
    rec_ts2 = (alert_dt2 + timedelta(minutes=6)).isoformat()
    bar_ts2 = (alert_dt2 + timedelta(minutes=5)).isoformat()
    h_map2 = {
        hk: {
            "bar_ts_utc": bar_ts2 if hk == "5m" else None,
            "fwd_bps": None,
            "horizon": hk,
            "recorded_at_utc": rec_ts2,
            "rth_clamped": True,
            "status": "RIGHT_CENSORED",
        }
        for hk in ("5m", "15m", "60m")
    }
    with sqlite3.connect(ldb2) as con:
        for hk, h_obj in h_map2.items():
            con.execute(
                "INSERT INTO alert_horizon_outcomes(case_id, horizon, status, fwd_bps, "
                "outcome_json, recorded_at_utc) VALUES (?, ?, 'RIGHT_CENSORED', NULL, ?, ?)",
                (cid2, hk, json.dumps(h_obj, sort_keys=True), rec_ts2),
            )
        q_doc2 = {
            "case_id": str(cid2),
            "entry_price": str(price2),
            "horizon_shortfall": [],
            "horizons": h_map2,
            "side": str(side2),
            "symbol": str(sym2),
        }
        con.execute(
            "UPDATE alert_grading_queue SET horizon_5m_graded=1, horizon_15m_graded=1, "
            "horizon_60m_graded=1, right_censored=1, last_graded_at_utc=?, outcome_json=? "
            "WHERE case_id=?",
            (rec_ts2, json.dumps(q_doc2, sort_keys=True), cid2),
        )
        con.commit()
    assert rth_close2 > alert_dt2
    with pytest.raises(RuntimeError, match="RIGHT_CENSORED bar_ts_utc"):
        ledger2.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")


def test_wave1a_round23_after_hours_lower_bound_and_persisted_maturity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Round 23 P2-R23.1 (eval/record >= alert_ts) & P2-R23.2 (recorded >= maturity)."""
    import scripts.run_wsl_24x5_daemon as daemon_mod

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")

    # 1. P2-R23.1: After-hours alert at 21:05 UTC MUST NOT load or record at 21:04 UTC.
    ldb1 = tmp_path / "r23_after_hours.sqlite3"
    ledger1 = AppendOnlyAlertLedger(ldb1)
    ah_alert_ts = datetime(2026, 12, 10, 21, 5, 0, tzinfo=UTC)
    ah_ev = SipAlertEvent(
        case_id="wsl717_prospective_paper_alpaca_sip_NVDA_20261210T210500Z_" + ("a" * 64),
        symbol="NVDA",
        alert_ts_utc=ah_alert_ts,
        entry_price=Decimal("100.00"),
        side="LONG",
    )
    ledger1.append_alerts(
        records=[(ah_ev, {"case_id": ah_ev.case_id, "graded_verdict": "ADMIT"})],
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=ah_alert_ts,
    )
    before_alert = ah_alert_ts - timedelta(minutes=1)
    loaded_early, pend_early, _ = ledger1.load_mature_alerts_for_grading(
        mode="prospective_paper", eval_now_utc=before_alert, feed="alpaca_sip"
    )
    assert loaded_early == []
    assert pend_early == 1

    ah_outs, _ = grade_sip_forward_outcomes([ah_ev], [], mode="prospective_paper")
    n_early, _ = ledger1.record_graded_outcomes_detailed(
        ah_outs, graded_at_utc=before_alert, feed="alpaca_sip"
    )
    assert n_early == 0

    # At real alert time (21:05 UTC), after-hours alert matures & censors cleanly.
    loaded_ok, pend_ok, _ = ledger1.load_mature_alerts_for_grading(
        mode="prospective_paper", eval_now_utc=ah_alert_ts, feed="alpaca_sip"
    )
    assert [e.case_id for e in loaded_ok] == [ah_ev.case_id]
    assert pend_ok == 0
    n_ok, _ = ledger1.record_graded_outcomes_detailed(
        ah_outs, graded_at_utc=ah_alert_ts, feed="alpaca_sip"
    )
    assert n_ok == 1

    # Persisted after-hours outcome backdated to 21:04 UTC (< alert_ts) is rejected.
    early_iso = before_alert.isoformat()
    with sqlite3.connect(ldb1) as con:
        q_oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_grading_queue WHERE case_id = ?",
                (ah_ev.case_id,),
            ).fetchone()[0]
        )
        for hk in ("5m", "15m", "60m"):
            q_oj["horizons"][hk]["recorded_at_utc"] = early_iso
            con.execute(
                "UPDATE alert_horizon_outcomes SET recorded_at_utc = ?, outcome_json = ? "
                "WHERE case_id = ? AND horizon = ?",
                (early_iso, json.dumps(q_oj["horizons"][hk], sort_keys=True), ah_ev.case_id, hk),
            )
        con.execute(
            "UPDATE alert_grading_queue SET last_graded_at_utc = ?, outcome_json = ? "
            "WHERE case_id = ?",
            (early_iso, json.dumps(q_oj, sort_keys=True), ah_ev.case_id),
        )
        con.commit()
    with pytest.raises(RuntimeError, match="< alert_ts_utc"):
        ledger1.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")

    # 2. P2-R23.2: Synchronized backdate of a +5m GRADED outcome to +4m (< maturity) is rejected.
    ldb2 = tmp_path / "r23_maturity.sqlite3"
    ledger2 = AppendOnlyAlertLedger(ldb2)
    rth_ts = datetime(2026, 12, 10, 15, 0, 0, tzinfo=UTC)
    rth_ev = SipAlertEvent(
        case_id="wsl717_prospective_paper_alpaca_sip_AMD_20261210T150000Z_" + ("b" * 64),
        symbol="AMD",
        alert_ts_utc=rth_ts,
        entry_price=Decimal("100.00"),
        side="LONG",
    )
    ledger2.append_alerts(
        records=[(rth_ev, {"case_id": rth_ev.case_id, "graded_verdict": "ADMIT"})],
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="b" * 64,
        emitted_at_utc=rth_ts,
    )
    rth_close = daemon_mod.compute_et_rth_close_utc(rth_ts)
    out_4m_bar = daemon_mod.SipForwardOutcome(
        case_id=rth_ev.case_id,
        symbol="AMD",
        alert_ts_utc=rth_ts,
        rth_close_utc=rth_close,
        side="LONG",
        entry_price=Decimal("100.00"),
        right_censored=False,
        fwd_5m_bps=Decimal("100.00"),
        fwd_5m_bar_ts_utc=rth_ts + timedelta(minutes=4),
        horizon_shortfall=("+15m", "+60m"),
    )
    # Writer refuses at +4m, accepts at +5m.
    assert (
        ledger2.record_graded_outcomes_detailed(
            [out_4m_bar], graded_at_utc=rth_ts + timedelta(minutes=4), feed="alpaca_sip"
        )[0]
        == 0
    )
    assert (
        ledger2.record_graded_outcomes_detailed(
            [out_4m_bar], graded_at_utc=rth_ts + timedelta(minutes=5), feed="alpaca_sip"
        )[0]
        == 1
    )
    # Synchronized backdate of recorded_at_utc & last_graded_at_utc to +4m is rejected.
    backdated_iso = (rth_ts + timedelta(minutes=4)).isoformat()
    with sqlite3.connect(ldb2) as con:
        h_oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_horizon_outcomes "
                "WHERE case_id = ? AND horizon = '5m'",
                (rth_ev.case_id,),
            ).fetchone()[0]
        )
        h_oj["recorded_at_utc"] = backdated_iso
        con.execute(
            "UPDATE alert_horizon_outcomes SET recorded_at_utc = ?, outcome_json = ? "
            "WHERE case_id = ? AND horizon = '5m'",
            (backdated_iso, json.dumps(h_oj, sort_keys=True), rth_ev.case_id),
        )
        q_oj = json.loads(
            con.execute(
                "SELECT outcome_json FROM alert_grading_queue WHERE case_id = ?",
                (rth_ev.case_id,),
            ).fetchone()[0]
        )
        q_oj["horizons"]["5m"] = h_oj
        con.execute(
            "UPDATE alert_grading_queue SET last_graded_at_utc = ?, outcome_json = ? "
            "WHERE case_id = ?",
            (backdated_iso, json.dumps(q_oj, sort_keys=True), rth_ev.case_id),
        )
        con.commit()
    with pytest.raises(RuntimeError, match="< maturity"):
        ledger2.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")

    # A legacy post-close grade stays on disk but cannot authorize more grading or SIP calls.
    ledger = AppendOnlyAlertLedger(tmp_path / "early_close.sqlite3")
    eve = datetime(2026, 12, 24, 18, 5, tzinfo=UTC)
    legacy = rth_ev.model_copy(update={"case_id": "legacy", "alert_ts_utc": eve})
    holiday = ah_ev.model_copy(update={"case_id": "holiday", "alert_ts_utc": eve.replace(day=25)})
    ledger.append_alerts(
        records=[(legacy, {}), (holiday, {})],
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=holiday.alert_ts_utc,
    )
    old_close = eve.replace(hour=21, minute=0)
    old_grade = out_4m_bar.model_copy(
        update={
            "case_id": legacy.case_id,
            "alert_ts_utc": eve,
            "rth_close_utc": old_close,
            "fwd_5m_bar_ts_utc": eve + timedelta(minutes=5),
        }
    )
    with monkeypatch.context() as mp:
        # Reproduce the old writer's cutoff only while seeding the database.
        mp.setattr(daemon_mod, "compute_et_rth_close_utc", lambda _ts: old_close)
        assert (
            ledger.record_graded_outcomes_detailed(
                [old_grade], graded_at_utc=eve + timedelta(minutes=5), feed="alpaca_sip"
            )[0]
            == 1
        )
    summary = ledger.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")
    assert summary.n_total == 2 and summary.horizon_5m.n_graded == 0
    assert summary.n_horizon_shortfall == 0
    assert ledger.list_pending_symbols_and_earliest_ts(
        mode="prospective_paper", feed="alpaca_sip"
    ) == ((), None)
    assert ledger.load_mature_alerts_for_grading(
        mode="prospective_paper", feed="alpaca_sip", eval_now_utc=eve.replace(day=31)
    ) == ([], 0, 2)
    with sqlite3.connect(ledger.db_path) as con:
        assert con.execute("SELECT case_id, horizon FROM alert_horizon_outcomes").fetchall() == [
            ("legacy", "5m")
        ]
        con.execute("UPDATE alert_grading_queue SET horizon_5m_graded=0 WHERE case_id='legacy'")
    with pytest.raises(RuntimeError, match="horizon flag mismatch"):
        ledger.list_pending_symbols_and_earliest_ts(mode="prospective_paper", feed="alpaca_sip")


def test_pr398_codex_threads_reversal_disarmed_replay_spread_and_multiday_recovery(
    tmp_path: Path,
) -> None:
    """Regressions for all 4 Codex threads on PR #398."""
    # Thread 1 (P1): BUY mover at decisive SHORT reversal must not trip CONFLICTING_EXPLICIT_SIDE.
    rev_cands = _sample_nms_candidates(include_full_telemetry=True)
    target_sym = rev_cands[0]["symbol"]
    rev_cands[0] = {**rev_cands[0], "side": "BUY", "daily_change_pct": 12.5}
    gmr_rev = scanner.build_grand_market_ranking(
        rev_cands,
        generated_at_utc="2026-12-08T15:30:10+00:00",
        scan_code_digest="a" * 64,
        reversal_by_symbol={
            target_sym: {
                "reversal_stage": "AT_DECISIVE_REVERSAL",
                "reversal_direction": "SHORT",
                "confidence": 0.92,
                "reversal_score": 88.0,
            }
        },
    )
    all_rows = list(gmr_rev.get("top_candidates") or []) + list(
        gmr_rev.get("disarmed_candidates") or []
    )
    matched = [r for r in all_rows if r.get("symbol") == target_sym]
    assert matched, "Target symbol must remain ranked or present"
    assert "CONFLICTING_EXPLICIT_SIDE" not in (matched[0].get("disarm_reasons") or [])
    assert matched[0]["side"] == "SELL"

    # Thread 2 (P2): Top-level disarmed_symbols excluded even when omitted from disarmed_candidates.
    mf_dir = tmp_path / "mf_disarm"
    mf_dir.mkdir()
    now_dt = datetime(2026, 12, 8, 15, 30, tzinfo=UTC)
    excluded_fallback = DEFAULT_NMS_FALLBACK_SYMBOLS[0]
    (mf_dir / "grand_market_ranking_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "scan_code_digest": "b" * 64,
                "top_candidates": [
                    {"symbol": "AAA", "scan_code_digest": "b" * 64},
                ],
                "disarmed_candidates": [],
                "disarmed_symbols": [excluded_fallback],
            }
        ),
        encoding="utf-8",
    )
    picked_syms, _, _ = resolve_advisory_symbols(
        None, scanner_manifest_dir=mf_dir, as_of_utc=now_dt
    )
    assert excluded_fallback not in picked_syms

    # Thread 3 (P2): Refreshed NBBO spread (3 -> 4 bps) on idempotent replay succeeds cleanly.
    ldb = tmp_path / "spread_replay.sqlite3"
    ledger = AppendOnlyAlertLedger(ldb)
    ev = SipAlertEvent(
        case_id="case-spread-replay-1",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 12, 8, 15, 5, tzinfo=UTC),
        entry_price=Decimal("100.5"),
        side="LONG",
    )
    base_row = {
        "case_id": ev.case_id,
        "symbol": "NVDA",
        "bar_ts_utc": "2026-12-08T15:04:00+00:00",
        "bar_close_utc": "2026-12-08T15:05:00+00:00",
        "alert_decision_ts_utc": "2026-12-08T15:05:00+00:00",
        "bar_confirmed": True,
        "spread_bps": 3.0,
        "spread_bps_source": "alpaca_sip_nbbo",
        "alert_age_sec": 5.0,
        "clock_skew_sec": 0.2,
        "telemetry_complete": True,
        "h128_advisory_band": "CALM_NON_CHASED_ADMIT",
        "graded_verdict": "ADMIT_HIGH_PF_FOLLOWTHROUGH",
        "order_eligible": False,
    }
    assert (
        ledger.append_alerts(
            records=[(ev, base_row)],
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
            emitted_at_utc=datetime(2026, 12, 8, 15, 5, 5, tzinfo=UTC),
        )
        == 1
    )
    refreshed_row = {**base_row, "spread_bps": 4.0, "alert_age_sec": 15.0}
    assert (
        ledger.append_alerts(
            records=[(ev, refreshed_row)],
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
            emitted_at_utc=datetime(2026, 12, 8, 15, 5, 15, tzinfo=UTC),
        )
        == 0
    )

    # Thread 4 (P2): Pending grading work recovered across ET date boundaries with earliest_ts.
    prior_ev = SipAlertEvent(
        case_id="case-prior-day-1",
        symbol="SMCI",
        alert_ts_utc=datetime(2026, 12, 7, 20, 50, tzinfo=UTC),
        entry_price=Decimal("42.0"),
        side="LONG",
    )
    assert (
        ledger.append_alerts(
            records=[
                (
                    prior_ev,
                    {
                        **base_row,
                        "case_id": prior_ev.case_id,
                        "symbol": "SMCI",
                        "bar_ts_utc": "2026-12-07T20:49:00+00:00",
                        "bar_close_utc": "2026-12-07T20:50:00+00:00",
                        "alert_decision_ts_utc": "2026-12-07T20:50:00+00:00",
                    },
                )
            ],
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
            emitted_at_utc=datetime(2026, 12, 7, 20, 50, 5, tzinfo=UTC),
        )
        == 1
    )
    all_pending, earliest_ts = ledger.list_pending_symbols_and_earliest_ts(
        mode="prospective_paper", et_date=None, feed="alpaca_sip"
    )
    assert "SMCI" in all_pending and "NVDA" in all_pending
    assert earliest_ts == datetime(2026, 12, 7, 20, 50, tzinfo=UTC)

    # Astra R1 P2-1: Spread refresh ADMIT -> SUPPRESS is accepted as monotone downgrade,
    # whereas a permissive SUPPRESS -> ADMIT flip is rejected fail-closed.
    wide_spread_row = {
        **base_row,
        "spread_bps": 151.0,
        "graded_verdict": "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP",
    }
    assert (
        ledger.append_alerts(
            records=[(ev, wide_spread_row)],
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
            emitted_at_utc=datetime(2026, 12, 8, 15, 5, 25, tzinfo=UTC),
        )
        == 0
    )
    with pytest.raises(RuntimeError, match="non-monotone governance"):
        ledger.append_alerts(
            records=[(ev, base_row)],
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
            emitted_at_utc=datetime(2026, 12, 8, 15, 5, 35, tzinfo=UTC),
        )

    # Astra R1 P2-2: _fetch_pending_grading_sip_bars fetches strictly for pending symbols in chunks
    # without inflating the active 100-symbol universe.
    from scripts.run_wsl_24x5_daemon import _fetch_pending_grading_sip_bars

    captured_batches: list[list[str]] = []

    class _FakePendingClient:
        def get_stock_bars(self, req: Any) -> dict[str, list[dict[str, Any]]]:
            syms = list(req.symbol_or_symbols)
            captured_batches.append(syms)
            return {
                s: [
                    {
                        "t": "2026-12-07T20:55:00Z",
                        "o": 42.0,
                        "h": 42.5,
                        "l": 41.8,
                        "c": 42.2,
                        "v": 1000,
                    }
                ]
                for s in syms
            }

    p_bars = _fetch_pending_grading_sip_bars(
        ("SMCI", "NVDA", "AMD"),
        now_utc=datetime(2026, 12, 8, 15, 30, tzinfo=UTC),
        earliest_bar_utc=datetime(2026, 12, 7, 20, 50, tzinfo=UTC),
        client=_FakePendingClient(),
        chunk_size=2,
    )
    assert captured_batches == [["SMCI", "NVDA"], ["AMD"]]
    assert {b.symbol for b in p_bars} == {"SMCI", "NVDA", "AMD"}

    # Astra R1 P1: Ordinary SELL row routed LONG without peak_confirmed=True must NOT bypass
    # side-aware SHORT quarantine in resolve_lane_entry_plan or _plan_situation.
    from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE
    from tests.test_execution_auto_reverse_reentry import _make_farm
    from tests.test_paper_lane_strategy_assignment import signal as _pf_signal

    from tier0_sota.live.paper_farm import resolve_lane_entry_plan

    quarantine_policy = {
        "schema_version": compounding_feedback.COMPOUNDING_FEEDBACK_SCHEMA,
        "symbol_rules": {
            "IBM": {
                "status": "NEUTRAL",
                "notional_multiplier": "1.0",
                "auto_leverage_allowed": True,
                "side_overrides": {"LONG": "NEUTRAL", "SHORT": "QUARANTINED"},
                "lane_overrides": {},
            }
        },
        "lane_rules": {},
    }
    farm = _make_farm(tmp_path)[0]
    (tmp_path / "compounding_feedback_policy.json").write_text(
        json.dumps(quarantine_policy), encoding="utf-8"
    )
    conflict_row = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "IBM",
        "side": "SELL",
        "peak_confirmed": False,
        "last_price": Decimal("200"),
        "natr_pct": Decimal("0.025"),
        "min_trailing_pct": Decimal("0.008"),
        "spread_bps": Decimal("4"),
        "dollar_vol_20d_usd": Decimal("5000000000"),
        "session": "RTH",
        "extreme_mover_eligible": True,
        "compounding_feedback_policy": quarantine_policy,
    }
    plan_conflict = resolve_lane_entry_plan(
        farm.lanes,
        symbol="IBM",
        side="LONG",
        session="RTH",
        market_rows={"IBM": conflict_row},
        signal=_pf_signal("IBM", side="LONG"),
        symbol_lock=farm.symbol_lock,
        manifest_dir=tmp_path,
        environment="PAPER",
    )
    assert plan_conflict is not None
    assert plan_conflict.compounding_feedback_status == "QUARANTINED"
    assert plan_conflict.compounding_feedback_observational_would_block is True

    confirmed_rev_row = dict(conflict_row) | {"peak_confirmed": True}
    plan_confirmed_rev = resolve_lane_entry_plan(
        farm.lanes,
        symbol="IBM",
        side="LONG",
        session="RTH",
        market_rows={"IBM": confirmed_rev_row},
        signal=_pf_signal("IBM", side="LONG"),
        symbol_lock=farm.symbol_lock,
        manifest_dir=tmp_path,
        environment="PAPER",
    )
    assert plan_confirmed_rev is not None
    assert plan_confirmed_rev.compounding_feedback_status == "NEUTRAL"
    assert plan_confirmed_rev.compounding_feedback_observational_would_block is False

    # Same invariant in _plan_situation -> evaluate_mtf_decisive_entry: unconfirmed conflict
    # preserves row side='SELL' (tripping side-quarantine would_block), whereas peak_confirmed=True
    # reconciles the reversal to LONG.
    buy_item = {
        **conflict_row,
        "side": "BUY",
        "conviction_signal": _pf_signal("IBM", side="LONG").model_dump(),
    }
    captured_decisive_rows: list[dict[str, Any]] = []
    orig_eval_mtf = paper_farm.evaluate_mtf_decisive_entry

    def _spy_eval_mtf(row_in: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_decisive_rows.append(dict(row_in))
        return orig_eval_mtf(row_in, *args, **kwargs)

    import unittest.mock

    with unittest.mock.patch.object(paper_farm, "evaluate_mtf_decisive_entry", _spy_eval_mtf):
        farm._plan_situation(
            buy_item,
            {"IBM": conflict_row},
            macro_regime=1,
            session="RTH",
            fallback_index=0,
            ibkr_ready=False,
            now_s=100.0,
            adverse_watch_symbols=None,
            market_indicator_mtf_sync=None,
            entry_collar_override=None,
        )
        farm._plan_situation(
            buy_item,
            {"IBM": confirmed_rev_row},
            macro_regime=1,
            session="RTH",
            fallback_index=0,
            ibkr_ready=False,
            now_s=100.0,
            adverse_watch_symbols=None,
            market_indicator_mtf_sync=None,
            entry_collar_override=None,
        )
    assert len(captured_decisive_rows) == 2
    assert captured_decisive_rows[0]["side"] == "SELL"
    assert captured_decisive_rows[1]["side"] == "LONG"

    # Astra R2 P2-1: Embedded mismatched row['symbol'] must NOT suppress ordinary side-conflict
    # when target == source, whereas true proxy substitution (target != source) reconciles.
    spoofed_sym_row = dict(conflict_row) | {"symbol": "OTHER"}
    plan_spoofed = resolve_lane_entry_plan(
        farm.lanes,
        symbol="IBM",
        side="LONG",
        session="RTH",
        market_rows={"IBM": spoofed_sym_row},
        signal=_pf_signal("IBM", side="LONG"),
        symbol_lock=farm.symbol_lock,
        manifest_dir=tmp_path,
        environment="PAPER",
    )
    assert plan_spoofed is not None
    assert plan_spoofed.compounding_feedback_status == "QUARANTINED"
    assert plan_spoofed.compounding_feedback_observational_would_block is True

    # Astra R2 P2-2: Transport ConnectionError in _fetch_pending_grading_sip_bars translates to
    # AlpacaSipBarsError so fail-closed manifest cleanup catches it cleanly.
    from scripts.run_wsl_24x5_daemon import AlpacaSipBarsError

    class _BoomPendingClient:
        def get_stock_bars(self, _req: Any) -> Any:
            raise ConnectionError("simulated tcp drop")

    with pytest.raises(AlpacaSipBarsError, match="ConnectionError"):
        _fetch_pending_grading_sip_bars(
            ("SMCI",),
            now_utc=datetime(2026, 12, 8, 15, 30, tzinfo=UTC),
            earliest_bar_utc=datetime(2026, 12, 7, 20, 50, tzinfo=UTC),
            client=_BoomPendingClient(),
        )

    # Astra R2 P2-3: Multi-day pending backlog slices by bounded time windows and adaptively
    # subdivides symbol/time slices whenever a batch hits max_bars.
    sub_calls: list[tuple[list[str], datetime, datetime]] = []

    class _AdaptiveSliceClient:
        def get_stock_bars(self, req: Any) -> dict[str, list[dict[str, Any]]]:
            syms = list(req.symbol_or_symbols)
            sub_calls.append((syms, req.start, req.end))
            # Return 2 bars per symbol per request; with max_bars=4, a 2-symbol batch hits cap (4)
            # and must adaptively split down to 1-symbol requests (2 bars < 4).
            t0 = req.start.replace(tzinfo=UTC) if req.start.tzinfo is None else req.start
            t1 = t0.isoformat().replace("+00:00", "Z")
            t2 = (t0 + timedelta(minutes=1)).isoformat().replace("+00:00", "Z")
            return {
                s: [
                    {"t": t1, "o": 10.0, "h": 10.5, "l": 9.8, "c": 10.2, "v": 100},
                    {"t": t2, "o": 10.2, "h": 10.6, "l": 10.0, "c": 10.4, "v": 100},
                ]
                for s in syms
            }

    sub_bars = _fetch_pending_grading_sip_bars(
        ("SMCI", "NVDA"),
        now_utc=datetime(2026, 12, 10, 15, 30, tzinfo=UTC),
        earliest_bar_utc=datetime(2026, 12, 7, 15, 30, tzinfo=UTC),
        client=_AdaptiveSliceClient(),
        max_bars=4,
        chunk_size=2,
        max_window_hours=24,
    )
    assert any(len(c[0]) == 1 for c in sub_calls)
    assert all((c[2] - c[1]) <= timedelta(hours=24) for c in sub_calls)
    assert {b.symbol for b in sub_bars} == {"SMCI", "NVDA"}
