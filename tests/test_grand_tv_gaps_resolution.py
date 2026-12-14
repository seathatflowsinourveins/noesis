"""Focused unit tests for Grand TV Gaps Resolution (GAP-TV-03/04/07/08/09/11 + ADR-0050)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pytest
from alpaca.data.enums import DataFeed

from tier0_sota import engine as eng
from tier0_sota.live import alert_after_manifest as aam
from tier0_sota.live import ranking_contract as rc
from tier0_sota.live import scanner
from tier0_sota.live.alert_pregate import AlertTelemetryPacketV3
from tier0_sota.live.durable_alert_grader import FROZEN_R5_PROGRAM_SHA256
from tier0_sota.live.sip_outcome_grader import SipHoldoutViolationError
from tier0_sota.tv import bridge as tv_bridge
from tier0_sota.tv import publisher as tv_pub
from tier0_sota.tv import tickets as tv_tickets

REPO_ROOT = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _make_packet(
    *,
    case_id: str,
    symbol: str = "NVDA",
    bar_ts_utc: datetime,
    xs_pct_rank_1m: float = 0.45,
    xs_rank_jump_3m: float = 0.10,
    xs_pct_rank_sec: float | None = 0.60,
    rvol_at_time: float = 4.2,
    vwap_dist_atr: float = 0.8,
    spread_bps: float = 12.0,
    sec_flag: str = "NONE",
    halt_proximity_flag: bool = False,
    day_event_crowding_count: int = 2,
    barstate_isconfirmed: bool = True,
    alert_age_sec: float = 4.0,
    clock_skew_sec: float = 0.2,
    trigger_family: str = "EARLY_EXTREME_VOL_BREAKPOINT",
    session_bucket: str = "RTH_CORE",
) -> AlertTelemetryPacketV3:
    return AlertTelemetryPacketV3(
        case_id=case_id,
        symbol=symbol,
        filed_at_utc=bar_ts_utc + timedelta(seconds=2),
        bar_ts_utc=bar_ts_utc,
        session_bucket=session_bucket,
        trigger_family=trigger_family,
        lane="PAPER_OBSERVATIONAL_UNGATED",
        xs_pct_rank_1m=xs_pct_rank_1m,
        xs_rank_jump_3m=xs_rank_jump_3m,
        xs_pct_rank_sec=xs_pct_rank_sec,
        rvol_at_time=rvol_at_time,
        vwap_dist_atr=vwap_dist_atr,
        spread_bps=spread_bps,
        sec_flag=sec_flag,
        halt_proximity_flag=halt_proximity_flag,
        day_event_crowding_count=day_event_crowding_count,
        barstate_isconfirmed=barstate_isconfirmed,
        alert_age_sec=alert_age_sec,
        clock_skew_sec=clock_skew_sec,
        coverage_manifest_readable=True,
        port=4002,
        daily_change_pct=6.5,
        ret_from_open_pct=4.1,
        upper_wick_frac=0.15,
        xs_rank_jump=xs_rank_jump_3m,
        rule612_risk_pct=Decimal("1.50"),
        daily_dd_pct=Decimal("-0.25"),
        live_execution_enabled=False,
        semi_auto_confirmed=False,
        order_eligible=False,
    )


# --------------------------------------------------------------------------------------
# GAP-TV-03 & GAP-TV-04: Full-universe ranking separation & one-sided quote fail-closed
# --------------------------------------------------------------------------------------


def test_gap_tv_03_and_04_sweep_separates_pure_movers_fails_closed_one_sided_and_partitions_halted(
    tmp_path: Path,
) -> None:
    """Pure signed % movers stay un-conflated, one-sided/crossed fail closed, halted/stale shown."""
    now_utc = datetime(2026, 12, 14, 15, 30, 0, tzinfo=UTC)  # 10:30 ET RTH
    fresh_ts = now_utc - timedelta(seconds=2)
    stale_quote_ts = now_utc - timedelta(seconds=12)
    stale_trade_ts = now_utc - timedelta(seconds=95)

    def _snap(
        px: float,
        prev_c: float,
        dvol: float,
        bid: float,
        ask: float,
        *,
        q_ts: datetime = fresh_ts,
        t_ts: datetime = fresh_ts,
        luld_halted: bool = False,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(price=px, timestamp=t_ts),
            latest_quote=SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=q_ts),
            daily_bar=SimpleNamespace(open=prev_c, close=px, volume=dvol, vwap=px * 0.99),
            previous_daily_bar=SimpleNamespace(close=prev_c, volume=100_000.0),
            luld_halted=luld_halted,
        )

    snaps: dict[str, Any] = {
        # Clean qualified liquid gainer (+12%, tight two-sided quote)
        "CLNG": _snap(22.40, 20.00, 1_500_000.0, 22.39, 22.41),
        # Low dollar-vol pure +80% gainer (excluded from composite is_qual, MUST stay in Stream A)
        "MICRO": _snap(1.80, 1.00, 10_000.0, 1.79, 1.81),
        # Pure -40% loser (MUST rank #1 in top_losers)
        "DROP": _snap(6.00, 10.00, 800_000.0, 5.99, 6.01),
        # One-sided ask-only quote (bid=0): MUST fail closed from top_full & top_early!
        "ASKO": _snap(15.00, 10.00, 3_000_000.0, 0.0, 15.05),
        # One-sided bid-only quote (ask=0): MUST fail closed!
        "BIDO": _snap(14.00, 10.00, 3_000_000.0, 13.95, 0.0),
        # Crossed quote (ask < bid): MUST fail closed!
        "CROS": _snap(13.00, 10.00, 3_000_000.0, 13.20, 12.90),
        # Stale quote (>5s) and stale trade (>60s)
        "STLQ": _snap(11.00, 10.00, 500_000.0, 10.99, 11.01, q_ts=stale_quote_ts),
        "STLT": _snap(10.80, 10.00, 500_000.0, 10.79, 10.81, t_ts=stale_trade_ts),
        # LULD halted symbol
        "LULD": _snap(12.00, 10.00, 400_000.0, 11.99, 12.01, luld_halted=True),
        # Missing prev_close (IPO / missing ref): MUST NOT be silently dropped!
        "IPOX": SimpleNamespace(
            latest_trade=SimpleNamespace(price=25.00, timestamp=fresh_ts),
            latest_quote=SimpleNamespace(bid_price=24.98, ask_price=25.02, timestamp=fresh_ts),
            daily_bar=SimpleNamespace(open=20.0, close=25.0, volume=1_000_000.0, vwap=23.0),
            previous_daily_bar=SimpleNamespace(close=0.0, volume=0.0),
        ),
    }

    class _Trading:
        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            rows = [SimpleNamespace(symbol=s, tradable=True, exchange="NASDAQ") for s in snaps]
            rows.append(SimpleNamespace(symbol="NTRD", tradable=False, exchange="NYSE"))
            rows.append(
                SimpleNamespace(
                    symbol="OVNH", tradable=True, overnight_halted=True, exchange="NASDAQ"
                )
            )
            return rows

    class _Data:
        def get_stock_snapshot(self, _req: Any) -> dict[str, Any]:
            return snaps

        def get_stock_bars(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    sc = scanner.ExtremeMoverScanner(
        data_client=_Data(),
        trading_client=_Trading(),
        universe_cache_path=tmp_path / "u.json",
    )
    top_full, top_early, summary, snap_meta = sc._sweep_full_market_movers(
        now_utc, "RTH", DataFeed.SIP
    )

    full_syms = {r["symbol"] for r in top_full}
    early_syms = {r["symbol"] for r in top_early}

    # GAP-TV-04: One-sided and crossed quotes MUST fail closed out of composite & early pools!
    for fault_sym, expected_state in (
        ("ASKO", "ONE_SIDED_ASK_ONLY"),
        ("BIDO", "ONE_SIDED_BID_ONLY"),
        ("CROS", "CROSSED_OR_LOCKED_QUOTE"),
    ):
        assert fault_sym not in full_syms
        assert fault_sym not in early_syms
        assert snap_meta[fault_sym]["quote_book_state"] == expected_state
        assert snap_meta[fault_sym]["quote_book_fault"] is True
        assert snap_meta[fault_sym]["spread_bps"] is None

    assert summary["one_sided_quote_filtered_count"] == 3
    assert summary["spread_filtered_count"] >= 3
    assert "CLNG" in full_syms

    # GAP-TV-03: Pure signed % movers include MICRO (+80%) & DROP (-40%) in strict signed order.
    pure = summary["pure_signed_pct_movers"]
    gainer_syms = [r["symbol"] for r in pure["top_gainers"]]
    loser_syms = [r["symbol"] for r in pure["top_losers"]]
    assert gainer_syms[0] == "MICRO"
    assert pure["top_gainers"][0]["daily_change_pct"] == pytest.approx(80.0)
    assert loser_syms[0] == "DROP"
    assert pure["top_losers"][0]["daily_change_pct"] == pytest.approx(-40.0)
    assert "MICRO" not in full_syms  # Composite filter did not alter Stream A

    # Stream D explicitly records halted, non-tradable, IPO/missing-prev-close, one-sided & stale.
    part_by_sym = {r["symbol"]: r["visibility_status"] for r in summary["halted_stale_partition"]}
    assert part_by_sym["ASKO"] == "ONE_SIDED_ASK_ONLY"
    assert part_by_sym["BIDO"] == "ONE_SIDED_BID_ONLY"
    assert part_by_sym["CROS"] == "CROSSED_OR_LOCKED_QUOTE"
    assert part_by_sym["STLQ"] == "STALE_QUOTE_GT_5S"
    assert part_by_sym["STLT"] == "STALE_TRADE_GT_60S"
    assert part_by_sym["LULD"] == "HALTED_LULD"
    assert part_by_sym["IPOX"] == "MISSING_PREV_CLOSE_OR_IPO"
    assert part_by_sym["NTRD"] == "NON_TRADABLE"
    assert part_by_sym["OVNH"] == "OVERNIGHT_HALTED"

    # Contract builder annotates TRF coverage scope cleanly and propagates into tv/tickets.py.
    contract = scanner.build_full_universe_movers_ranking_contract(
        generated_at_utc=now_utc.isoformat(),
        active_session="RTH",
        market_data_feed="sip",
        sweep_summary=summary,
        full_market_top=top_full,
        early_stage_top=top_early,
        first_hint_movers=(),
        entries=(),
        trf_enriched_symbols={"CLNG"},
    )
    assert contract["schema_version"] == "tier0.full-universe-movers-ranking.v1"
    assert contract["order_eligible"] is False
    gainers_by_sym = {
        r["symbol"]: r for r in contract["streams"]["A_PURE_SIGNED_PCT_MOVERS"]["top_gainers"]
    }
    assert gainers_by_sym["CLNG"]["trf_coverage_scope"] == "ENRICHED_TOP32"
    assert gainers_by_sym["MICRO"]["trf_coverage_scope"] == "NOT_IN_TRF_WINDOW"

    extracted = tv_tickets.extract_full_universe_movers_ranking(
        {"full_universe_movers_ranking": contract}
    )
    assert extracted["streams"]["D_HALTED_LULD_AND_STALE_LEDGER"]["never_silently_dropped"] is True
    assert extracted["streams"]["D_HALTED_LULD_AND_STALE_LEDGER"]["total_count"] == len(part_by_sym)


def test_gap_tv_04_subminute_receipts_1s_5s_15s_and_1m_schema_pins_intact(tmp_path: Path) -> None:
    """Sub-minute 1s/5s/15s receipts verify alignment, H128 defer, one-sided refusal & SHA pins."""
    # Existing 1m schema pins stay byte-for-byte untouched.
    tv_pub.verify_schema_pins(Path(tv_pub.__file__).parent)

    base = datetime(2026, 12, 14, 14, 30, 15, tzinfo=UTC)  # exact 15s/5s/1s boundary
    for tf in ("1s", "5s", "15s"):
        receipt = tv_pub.build_subminute_alert_receipt(
            symbol="NVDA",
            side="BUY",
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            bar_timeframe=tf,
            bar_close_utc=base,
            emitted_at_utc=base + timedelta(seconds=1.5),
            session_bucket="OPEN_FIRST_60S",
            rvol_at_time=4.0,
            xs_pct_rank_sec=0.95,
            quote_book_state="TWO_SIDED_VALID",
            event_disposition="DIAGNOSTIC",
        )
        assert receipt.bar_timeframe == tf
        assert receipt.order_eligible is False
        assert receipt.semi_auto_confirmed is False
        assert receipt.live_execution_enabled is False
        assert receipt.h128_advisory_band == "DAEMON_5S_DEFER"
        assert receipt.t_close_ns == receipt.bar_close_utc_ms * 1_000_000
        # Event ID is disjoint from 1m event IDs
        id_1m = rc.compute_tv_alert_event_id(
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            symbol="NVDA",
            side="BUY",
            bar_timeframe="1m",
            bar_close_utc_ms=receipt.bar_close_utc_ms,
            event_disposition="DIAGNOSTIC",
        )
        assert receipt.event_id != id_1m

        written = tv_pub.write_subminute_alert_receipt(receipt, tmp_path / f"sub_{tf}.json")
        assert written["readback_sha256"] == written["document_sha256"]
        assert written["bar_timeframe"] == tf

    # Unaligned 5s timestamp (14:30:17) MUST fail closed.
    with pytest.raises(ValueError, match="not aligned to 5s"):
        tv_pub.build_subminute_alert_receipt(
            symbol="NVDA",
            side="BUY",
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            bar_timeframe="5s",
            bar_close_utc=datetime(2026, 12, 14, 14, 30, 17, tzinfo=UTC),
            emitted_at_utc=datetime(2026, 12, 14, 14, 30, 18, tzinfo=UTC),
            session_bucket="RTH_CORE",
            rvol_at_time=3.5,
        )

    # One-sided quote MUST fail closed for ENTRY and allow quarantined DIAGNOSTIC only.
    with pytest.raises(ValueError, match="fails closed for ENTRY"):
        tv_pub.build_subminute_alert_receipt(
            symbol="NVDA",
            side="BUY",
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            bar_timeframe="5s",
            bar_close_utc=base,
            emitted_at_utc=base + timedelta(seconds=1),
            session_bucket="RTH_CORE",
            rvol_at_time=3.5,
            quote_book_state="ONE_SIDED_ASK_ONLY",
            event_disposition="ENTRY",
        )
    fault_receipt = tv_pub.build_subminute_alert_receipt(
        symbol="NVDA",
        side="BUY",
        alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
        bar_timeframe="5s",
        bar_close_utc=base,
        emitted_at_utc=base + timedelta(seconds=1),
        session_bucket="RTH_CORE",
        rvol_at_time=3.5,
        quote_book_state="ONE_SIDED_ASK_ONLY",
        event_disposition="DIAGNOSTIC",
    )
    assert fault_receipt.fault_delivery_quarantined is True


# --------------------------------------------------------------------------------------
# GAP-TV-07 & GAP-TV-08: 24/5 overnight split & ALPACA_PAPER_1000 default parity
# --------------------------------------------------------------------------------------


def test_gap_tv_07_overnight_boats_vs_sip_23x5_split_in_pine_and_tickets() -> None:
    """Pine v6 scripts and tickets.py split 20:00-21:00 BOATS from 21:00-04:00 SIP 23x5."""
    for fname in ("tier0_omni_sota_24x5.pine", "tier0_sota_strategy_24x5.pine"):
        src = (REPO_ROOT / "pine" / fname).read_text(encoding="utf-8")
        assert "is_post_sip_23x5" in src
        assert "20261206" in src
        assert "is_overnight_boats_only" in src
        assert "is_overnight_sip_23x5" in src
        assert "SYNTHETIC_SIP_23X5_COLLARED_LIMIT" in src
        assert "SYNTHETIC_BOATS_COLLARED_LIMIT" in src
        assert "barmerge.lookahead_on" not in src

    # Pre-cutover (2026-12-05 22:00 ET) -> BOATS
    pre_cutover_utc = datetime(2026, 12, 5, 22, 0, tzinfo=NY_TZ).astimezone(UTC)
    # Post-cutover 20:30 ET (2026-12-14 20:30 ET) -> BOATS-only maintenance pause
    boats_window_utc = datetime(2026, 12, 14, 20, 30, tzinfo=NY_TZ).astimezone(UTC)
    # Post-cutover 21:30 ET (2026-12-14 21:30 ET) -> Consolidated SIP 23x5
    sip23x5_window_utc = datetime(2026, 12, 14, 21, 30, tzinfo=NY_TZ).astimezone(UTC)

    for ts_utc, expected_mech, expected_sub in (
        (pre_cutover_utc, "SYNTHETIC_BOATS_COLLARED_LIMIT", "PRE_CUTOVER_BOATS_ONLY"),
        (boats_window_utc, "SYNTHETIC_BOATS_COLLARED_LIMIT", "BOATS_ONLY_2000_2100_ET"),
        (sip23x5_window_utc, "SYNTHETIC_SIP_23X5_COLLARED_LIMIT", "SIP_23X5_2100_0400_ET"),
    ):
        mech, _exit_ord, _lbl, sub = tv_tickets.resolve_overnight_execution_mechanism(
            "OVERNIGHT", ts_utc=ts_utc
        )
        assert mech == expected_mech
        assert sub == expected_sub
        bridge_meta = tv_bridge.build_session_broker_metadata(
            "OVERNIGHT", venue="ALPACA", ts_utc_ms=int(ts_utc.timestamp() * 1000)
        )
        assert mech == bridge_meta["execution_mechanism"]
        assert eng.is_sip_dark_boats_overnight_window_et(int(ts_utc.timestamp() * 1e9)) == (
            sub == "BOATS_ONLY_2000_2100_ET"
        )
        spec = tv_tickets.resolve_non_noise_min_trail_spec(
            symbol="NVDA",
            entry_price=Decimal("140.00"),
            side="LONG",
            session="OVERNIGHT",
            natr_pct=Decimal("0.014"),
            ts_utc=ts_utc,
        )
        assert spec["execution_mechanism"] == expected_mech
        assert spec["overnight_subwindow"] == expected_sub


def test_gap_tv_08_tickets_default_alpaca_1000_rpm_and_explicit_200_opt_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default ALPACA profile is ALPACA_PAPER_1000 (1000/100); TIER0_ALPACA_RPM=200 opts down."""
    monkeypatch.delenv("TIER0_VENUE_PROFILE", raising=False)
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)

    assert tv_tickets.resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_1000", "ALPACA")
    handle = tv_tickets.resolve_venue_order_handle("ALPACA_PAPER_1000", session="RTH")
    assert handle["max_rpm"] == 1000
    assert handle["exit_reserve_rpm"] == 100

    monkeypatch.setenv("TIER0_ALPACA_RPM", "200")
    assert tv_tickets.resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_200", "ALPACA")
    handles_200 = tv_tickets.build_venue_order_handles(session="RTH")
    assert handles_200["active_alpaca_profile"] == "ALPACA_PAPER_200"
    assert handles_200["combined_paper_farm_max_rpm"] == 3600


# --------------------------------------------------------------------------------------
# GAP-TV-09: Unified Alert-After Performance Manifest + Parquet export builder
# --------------------------------------------------------------------------------------


def test_gap_tv_09_alert_after_performance_manifest_and_parquet_export(tmp_path: Path) -> None:
    """Unified builder computes MFE/MAE, reversal timing, 10:1 FP audit, WAL idempotency & PQ."""
    t0 = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)  # 10:00 ET RTH prospective_paper

    # Alert 1: Clean winner with exempt SEC flag + peak retrace reversal at +20m
    pkt_win = _make_packet(
        case_id="CASE_WIN",
        symbol="NVDA",
        bar_ts_utc=t0,
        sec_flag="STRAIGHT_DEBT_424B5",
    )
    # Alert 2: Climax exhaustion suppressed by R5 + hits stop breach at +5m
    pkt_climax = _make_packet(
        case_id="CASE_CLIMAX",
        symbol="SMCI",
        bar_ts_utc=t0,
        xs_pct_rank_1m=0.96,
        xs_rank_jump_3m=0.42,
        vwap_dist_atr=3.5,
    )
    # Alert 3: Unconfirmed bar blocked by $0-token DetPreGate
    pkt_unconf = _make_packet(
        case_id="CASE_UNCONF",
        symbol="AMD",
        bar_ts_utc=t0,
        barstate_isconfirmed=False,
    )

    bars = [
        # NVDA: rallies from 100 -> 104 (+400 bps MFE at +15m), then retraces to 101.5 at +20m
        aam.AlertAfterBar(
            symbol="NVDA",
            bar_ts_utc=t0 + timedelta(minutes=1),
            open=Decimal("100.2"),
            high=Decimal("100.8"),
            low=Decimal("100.1"),
            close=Decimal("100.5"),
        ),
        aam.AlertAfterBar(
            symbol="NVDA",
            bar_ts_utc=t0 + timedelta(minutes=2),
            open=Decimal("100.5"),
            high=Decimal("101.2"),
            low=Decimal("100.4"),
            close=Decimal("101.0"),
        ),
        aam.AlertAfterBar(
            symbol="NVDA",
            bar_ts_utc=t0 + timedelta(minutes=5),
            open=Decimal("101.0"),
            high=Decimal("102.5"),
            low=Decimal("100.9"),
            close=Decimal("102.0"),
        ),
        aam.AlertAfterBar(
            symbol="NVDA",
            bar_ts_utc=t0 + timedelta(minutes=15),
            open=Decimal("102.0"),
            high=Decimal("104.0"),
            low=Decimal("101.8"),
            close=Decimal("103.5"),
        ),
        aam.AlertAfterBar(
            symbol="NVDA",
            bar_ts_utc=t0 + timedelta(minutes=20),
            open=Decimal("103.5"),
            high=Decimal("103.6"),
            low=Decimal("101.4"),
            close=Decimal("101.5"),
        ),
        aam.AlertAfterBar(
            symbol="NVDA",
            bar_ts_utc=t0 + timedelta(minutes=60),
            open=Decimal("101.5"),
            high=Decimal("102.2"),
            low=Decimal("101.0"),
            close=Decimal("102.0"),
        ),
        # SMCI: drops from 50 -> 48.5 (-300 bps, breaches 49.25 stop at +5m)
        aam.AlertAfterBar(
            symbol="SMCI",
            bar_ts_utc=t0 + timedelta(minutes=1),
            open=Decimal("49.9"),
            high=Decimal("50.1"),
            low=Decimal("49.6"),
            close=Decimal("49.7"),
        ),
        aam.AlertAfterBar(
            symbol="SMCI",
            bar_ts_utc=t0 + timedelta(minutes=5),
            open=Decimal("49.7"),
            high=Decimal("49.7"),
            low=Decimal("48.5"),
            close=Decimal("48.8"),
        ),
        aam.AlertAfterBar(
            symbol="SMCI",
            bar_ts_utc=t0 + timedelta(minutes=15),
            open=Decimal("48.8"),
            high=Decimal("49.0"),
            low=Decimal("48.2"),
            close=Decimal("48.5"),
        ),
        aam.AlertAfterBar(
            symbol="SMCI",
            bar_ts_utc=t0 + timedelta(minutes=60),
            open=Decimal("48.5"),
            high=Decimal("48.8"),
            low=Decimal("48.0"),
            close=Decimal("48.2"),
        ),
    ]

    events = [
        aam.AlertAfterEventInput(
            packet=pkt_win,
            side="LONG",
            entry_price_ref=Decimal("100.00"),
            rule612_stop_ref=Decimal("98.50"),
            bar_close_to_scan_ms=120,
            scan_to_publish_ms=80,
            publish_to_intake_ms=45,
        ),
        aam.AlertAfterEventInput(
            packet=pkt_climax,
            side="LONG",
            entry_price_ref=Decimal("50.00"),
            rule612_stop_ref=Decimal("49.25"),
            quote_book_state="ONE_SIDED_ASK_ONLY",
        ),
        aam.AlertAfterEventInput(
            packet=pkt_unconf,
            side="LONG",
            entry_price_ref=Decimal("120.00"),
            rule612_stop_ref=Decimal("118.20"),
        ),
    ]

    wal_db = tmp_path / "r5_checkpoints.sqlite"
    manifest = aam.build_alert_after_performance_manifest(
        events,
        bars,
        mode="prospective_paper",
        generated_at_utc=t0 + timedelta(hours=2),
        checkpoint_db_path=wal_db,
        workflow_id="test_gap_tv_09",
    )
    assert manifest["schema_version"] == "tier0.alert-after-performance-manifest.v1"
    assert manifest["r5_program_sha256"] == FROZEN_R5_PROGRAM_SHA256
    assert manifest["order_eligible"] is False
    assert manifest["live_execution_enabled"] is False
    assert manifest["holdout_outcome_reads"] == 0

    summary = manifest["cohort_summary"]
    assert summary["alerts_total"] == 3
    assert summary["graded_count"] == 2  # CASE_UNCONF blocked by DetPreGate
    fp = summary["false_positive_audit"]
    assert fp["admit_high_pf_followthrough"] == 1
    assert fp["suppress_exhaustion_or_microstructure_trap"] == 1
    assert fp["block_governance_or_pit_violation"] == 1
    assert fp["true_followthrough_count"] == 1
    assert fp["non_followthrough_count"] == 1
    assert fp["false_positive_ratio"] == pytest.approx(1.0)
    assert fp["fp_ratio_breach_10_to_1"] is False
    assert fp["by_fp_root_cause"]["H128_CLIMAX_EXHAUSTION"] == 1
    assert fp["by_fp_root_cause"]["ONE_SIDED_QUOTE"] == 1
    assert fp["by_fp_root_cause"]["UNCONFIRMED_BAR"] == 1
    assert fp["exempt_sec_flags_passed"]["STRAIGHT_DEBT_424B5"] == 1

    rows_by_case = {r["case_id"]: r for r in manifest["rows"]}
    win = rows_by_case["CASE_WIN"]
    assert win["excursions_and_returns"]["mfe_bps"] == "400.00"
    assert win["excursions_and_returns"]["time_to_mfe_sec"] == 900
    assert win["reversal_timing"]["reversal_trigger_type"] == "PEAK_RETRACE_50PCT"
    assert win["reversal_timing"]["time_to_first_reversal_sec"] == 1200
    assert win["reversal_timing"]["paired_2m_late_control_edge_bps"] == "100.00"
    assert win["delay_and_venue_attribution"]["bar_close_to_scan_ms"] == 120
    assert win["delay_and_venue_attribution"]["venue_profile"] == "ALPACA_PAPER_1000"

    climax = rows_by_case["CASE_CLIMAX"]
    assert climax["excursions_and_returns"]["stop_first_adverse_ordering"] is True
    assert climax["reversal_timing"]["reversal_trigger_type"] == "STOP_BREACH"

    # Atomic JSON + Parquet write + DuckDB SQL UI readback compatibility
    out_dir = tmp_path / "tv_sota_pack"
    receipt = aam.write_alert_after_performance_artifacts(manifest, out_dir)
    assert receipt["row_count"] == 3
    assert receipt["order_eligible"] is False
    loaded = json.loads((out_dir / "alert_after_performance_manifest.json").read_text("utf-8"))
    assert loaded == manifest
    with duckdb.connect(":memory:") as con:
        pq_count = con.execute(
            "SELECT count(*) FROM read_parquet(?)",
            [str(out_dir / "alert_after_performance.parquet")],
        ).fetchone()
        assert pq_count == (3,)

    # 10:1 FP breach test (11 non-followthrough vs 1 true followthrough -> ratio=11.0 > 10.0)
    breach_events = [events[0]] + [
        aam.AlertAfterEventInput(
            packet=_make_packet(case_id=f"LOSS_{i}", symbol="SMCI", bar_ts_utc=t0),
            side="LONG",
            entry_price_ref=Decimal("50.00"),
            rule612_stop_ref=Decimal("49.25"),
        )
        for i in range(11)
    ]
    breach_doc = aam.build_alert_after_performance_manifest(
        breach_events, bars, mode="prospective_paper", generated_at_utc=t0 + timedelta(hours=2)
    )
    assert breach_doc["cohort_summary"]["false_positive_audit"]["false_positive_ratio"] == 11.0
    assert breach_doc["cohort_summary"]["false_positive_audit"]["fp_ratio_breach_10_to_1"] is True

    # Holdout Oct 2-15 bars MUST fail closed with SipHoldoutViolationError!
    holdout_bar = aam.AlertAfterBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 10, 8, 15, 0, tzinfo=UTC),
        close=Decimal("100.00"),
    )
    with pytest.raises(SipHoldoutViolationError, match="SEALED_HOLDOUT_VIOLATION"):
        aam.build_alert_after_performance_manifest([], [holdout_bar], mode="prospective_paper")

    # Empty cohort still produces valid typed Parquet file
    empty_doc = aam.build_alert_after_performance_manifest(
        [], [], mode="prospective_paper", generated_at_utc=t0
    )
    empty_rec = aam.write_alert_after_performance_artifacts(empty_doc, tmp_path / "empty_pack")
    assert empty_rec["row_count"] == 0


# --------------------------------------------------------------------------------------
# GAP-TV-11 & ADR-0050: Playbook count sync, ADR-0013 fix, ADR-0050 & risk.py lock
# --------------------------------------------------------------------------------------


def test_gap_tv_11_playbook_hooks_adr0013_fix_adr0050_and_immutable_risk() -> None:
    """Verify exact 48 executable (50 raw) alertcondition() parity, ADR-0013, ADR-0050 & risk."""
    code_counts = {
        p.name: len(re.findall(r"(?m)^\s*alertcondition\s*\(", p.read_text(encoding="utf-8")))
        for p in sorted((REPO_ROOT / "pine").glob("*.pine"))
    }
    raw_counts = {
        p.name: len(re.findall(r"alertcondition\s*\(", p.read_text(encoding="utf-8")))
        for p in sorted((REPO_ROOT / "pine").glob("*.pine"))
    }
    assert code_counts == {
        "tier0_darkpool_uv_buildup.pine": 18,
        "tier0_market_regime.pine": 4,
        "tier0_omni_sota_24x5.pine": 26,
        "tier0_sota_strategy_24x5.pine": 0,
    }
    assert sum(code_counts.values()) == 48
    assert sum(raw_counts.values()) == 50

    playbook = (REPO_ROOT / "docs" / "TV_AUTOMATION_PLAYBOOK.md").read_text(encoding="utf-8")
    assert "26 executable `alertcondition()`" in playbook
    assert "18 executable `alertcondition()`" in playbook
    assert "48` executable display-only `alertcondition()`" in playbook
    assert "50` total text occurrences" in playbook

    adr13 = (REPO_ROOT / "docs" / "adr" / "ADR-0013.md").read_text(encoding="utf-8")
    assert "only tests call it today" not in adr13
    assert "resolve_overnight_execution_mechanism" in adr13

    adr50 = (REPO_ROOT / "docs" / "adr" / "ADR-0050.md").read_text(encoding="utf-8")
    for required_tok in (
        "promptfoo/promptfoo",
        "mlflow/mlflow",
        "pydantic/pydantic-ai",
        "arXiv:2609.32160",
        "ollama/ollama",
        "tradermonty/claude-trading-skills",
        "Issue #778",
        "274",
        EXPECTED_RISK_SHA256,
    ):
        assert required_tok in adr50, f"ADR-0050 missing required token: {required_tok}"

    actual_risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert actual_risk_sha == EXPECTED_RISK_SHA256
