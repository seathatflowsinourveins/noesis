"""Focused unit tests for Grand TV Gaps Resolution (GAP-TV-03/04/07/08/09/11 + ADR-0050)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import duckdb
import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.models import Asset
from tests.test_master1150 import snapshot
from tests.test_stage400_ranking_contract_and_scanner_clock import _offline_scanner
from tests.test_tv_publisher_integration import INSTANT, _observer, _sample
from tests.test_tv_publisher_integration import frozen_release as frozen_release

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
            venue_profile="ALPACA_PAPER_1000",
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
    assert "profit_factor" not in json.dumps(summary)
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
    import polars as pl

    assert (
        pl.read_parquet_metadata(receipt["parquet_path"])["grade_note"]
        == "bar-close grade, not yet checked"
    )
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
    """Verify pure-upstream 3 display-only alertcondition() parity, zero legacy monoliths & risk."""
    code_counts = {
        p.relative_to(REPO_ROOT / "pine").as_posix(): len(
            re.findall(r"(?m)^\s*alertcondition\s*\(", p.read_text(encoding="utf-8"))
        )
        for p in sorted((REPO_ROOT / "pine").rglob("*.pine"))
    }
    raw_counts = {
        p.relative_to(REPO_ROOT / "pine").as_posix(): len(
            re.findall(r"alertcondition\s*\(", p.read_text(encoding="utf-8"))
        )
        for p in sorted((REPO_ROOT / "pine").rglob("*.pine"))
    }
    assert code_counts == {"pure_upstream/tier0_pure_upstream_sota_24x5.pine": 3}
    assert sum(code_counts.values()) == 3
    assert sum(raw_counts.values()) == 3

    playbook = (REPO_ROOT / "docs" / "TV_AUTOMATION_PLAYBOOK.md").read_text(encoding="utf-8")
    assert "3 display-only `alertcondition()` hooks" in playbook
    assert "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine" in playbook
    adr13 = (REPO_ROOT / "docs" / "adr" / "ADR-0013.md").read_text()
    assert "At 21:00 ET" in adr13
    adr50 = (REPO_ROOT / "docs" / "adr" / "ADR-0050.md").read_text()
    assert "2026-10-01" in adr50 and "exposed" in adr50
    assert "0.127.0" in adr50
    assert (
        'test "$(promptfoo --version)" = "0.127.0"'
        in (REPO_ROOT / ".github/workflows/t4-promptfoo.yml").read_text()
    )
    actual_risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert actual_risk_sha == EXPECTED_RISK_SHA256


def test_grader_blocked_duplicate_all_losses_and_window() -> None:
    t = datetime(2026, 12, 8, 15, tzinfo=UTC)
    pkt = _make_packet(case_id="CASE_A", bar_ts_utc=t)
    valid = aam.AlertAfterEventInput(packet=pkt, entry_price_ref=Decimal(100))
    # A partial packet still yields a blocked row and a counted age violation.
    partial = aam.AlertAfterEventInput(
        packet={"case_id": "MISSING", "symbol": "NVDA", "bar_ts_utc": t, "filed_at_utc": t},
        entry_price_ref=Decimal(100),
    )
    rejected = aam.build_alert_after_performance_manifest([partial], [], generated_at_utc=t)
    summary = rejected["cohort_summary"]
    assert summary["graded_count"] == 0
    assert summary["false_positive_audit"]["by_fp_root_cause"]["ALERT_AGE_OUT_OF_BOUNDS"] == 1

    bars = [
        aam.AlertAfterBar(symbol="NVDA", bar_ts_utc=t + timedelta(minutes=m), close=Decimal(99))
        for m in (1, 5, 15, 60)
    ]
    for field in ("bar_ts_utc", "filed_at_utc"):
        for stamp in ("malformed", "2026-12-08T15:00:00"):
            broken = pkt.model_dump(mode="json", by_alias=True) | {field: stamp, "symbol": "AMD"}
            with pytest.raises(ValueError, match="duplicate case_id"):
                aam.build_alert_after_performance_manifest(
                    [valid, valid.model_copy(update={"packet": broken})],
                    bars,
                    generated_at_utc=t + timedelta(hours=1),
                )
            broken["case_id"] = "CASE_B"
            doc = aam.build_alert_after_performance_manifest(
                [valid, valid.model_copy(update={"packet": broken})],
                bars,
                generated_at_utc=t + timedelta(hours=1),
            )
            assert doc["rows"][1]["alert_ts_utc"] is None
            assert doc["rows"][1]["excursions_and_returns"]["fwd_5m_bps"] is None
            assert doc["rows"][0]["reversal_timing"]["paired_2m_late_control_edge_bps"] is None
            fp = doc["cohort_summary"]["false_positive_audit"]
            assert (
                fp["true_followthrough_count"] == 0
                and fp["non_followthrough_count"] == 1
                and fp["fp_ratio_breach_10_to_1"]
            )
    empty = aam.build_alert_after_performance_manifest([], [], generated_at_utc=t)
    assert not empty["cohort_summary"]["false_positive_audit"]["fp_ratio_breach_10_to_1"]
    with pytest.raises(ValueError, match="future filing"):
        aam.build_alert_after_performance_manifest([valid], [], generated_at_utc=t)
    with pytest.raises(ValueError, match="future bar"):
        aam.build_alert_after_performance_manifest([valid], bars, generated_at_utc=t)
    with pytest.raises(ValueError, match="digest"):
        aam.build_alert_after_performance_manifest([], [], r5_sha256="0" * 64)
    with pytest.raises(ValueError):
        aam.AlertAfterBar(symbol="AMD", bar_ts_utc=t, close=Decimal("NaN"))
    for hour in (22, 2):
        at = t.replace(hour=hour)
        extended = valid.model_copy(
            update={"packet": _make_packet(case_id="CASE_E", bar_ts_utc=at)}
        )
        path = [
            aam.AlertAfterBar(
                symbol="NVDA", bar_ts_utc=at + timedelta(minutes=m), close=Decimal(px)
            )
            for m, px in ((2, 101), (60, 102), (61, 105))
        ]
        row = aam.build_alert_after_performance_manifest(
            [extended], path, generated_at_utc=at + timedelta(minutes=62)
        )["rows"][0]
        assert row["excursions_and_returns"]["mfe_bps"] == "200.00"
        assert row["reversal_timing"]["paired_2m_late_control_edge_bps"] == "100.00"


@pytest.mark.usefixtures("last_closes_in_time")
def test_overnight_nested_scanner_presets(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)
    assert tv_tickets.resolve_venue_profile("ALPACA")[0] == "ALPACA_PAPER_200"
    for venue in ("ALPACA", "IBKR"):
        for et in ("20:59", "21:00"):
            now = datetime.fromisoformat("2026-12-07T" + et + ":00-05:00").astimezone(UTC)
            scan = _offline_scanner(tmp_path, now).scan(
                now_utc=now, output_path=tmp_path / "live_whole_market_movers_manifest.json"
            )
            row = next(r for r in scan["entries"] if r["symbol"] == "CBRS")
            assert (
                row["session_order_presets"]["OVERNIGHT"]["execution_mechanism"]
                == "SYNTHETIC_BOATS_COLLARED_LIMIT"
            )
            doc = tv_tickets.build_half_auto_tickets(
                {"entries": [row | {"daily_change_pct": 7, "side": "BUY"}]},
                now_utc=now,
                venue=venue,
            )
            ticket = doc["tickets"][0]
            expected = tv_bridge.build_session_broker_metadata(
                "OVERNIGHT", venue=venue, ts_utc_ms=int(now.timestamp() * 1000)
            )
            assert expected["market_data_source_policy"]["scheduled_primary_feed"] == (
                "ibkr_overnight"
                if venue == "IBKR"
                else ("alpaca_boats" if et == "20:59" else "alpaca_sip")
            )
            pack = tv_tickets.build_tv_order_presets(doc)
            card = pack["symbol_order_cards"][0]
            for r in (
                ticket,
                card,
                ticket["session_order_presets"]["OVERNIGHT"],
                card["session_order_presets"]["OVERNIGHT"],
            ):
                assert r["execution_mechanism"] == expected["execution_mechanism"]
                assert "schedule" in r["execution_mechanism_label"]
            staged = tv_bridge.validate_tv_alert_payload(ticket["tv_alert_preset"], venue=venue)
            assert staged["execution_mechanism"] == expected["execution_mechanism"]
    # An explicit SELL overrides a positive move. The reversal is at the readiness boundary.
    ranking = scanner.build_grand_market_ranking(
        [{"symbol": "CBRS", "side": "SELL", "last_price": 40.0, "daily_change_pct": 7.0}],
        reversal_by_symbol={
            "CBRS": {"reversal_stage": "AT_DECISIVE_REVERSAL", "reconcile_confidence": 0.55}
        },
        calibration_study_path=tmp_path / "absent.json",
        generated_at_utc="2026-12-08T15:00:00+00:00",
    )
    [ranked] = ranking["top_candidates"] + ranking["disarmed_candidates"]
    assert ranked["side"] == "SELL"
    assert ranked["reversal_convergence"]["auto_reverse_ready"] is True

    for pine in (REPO_ROOT / "pine").glob("*24x5.pine"):
        clock = next(
            line for line in pine.read_text().splitlines() if line.startswith("display_clock =")
        )
        assert clock.endswith(r'calendar unverified)\n"')
        assert "string exec_mech_str = sess_exec_mech" in pine.read_text()


@pytest.mark.parametrize("populated", [False, True], ids=["empty", "populated"])
def test_synthetic_publication_to_refresh(tmp_path, monkeypatch, capsys, frozen_release, populated):
    release, digest = frozen_release
    output, state, pack = [tmp_path / name for name in ("private", "state", "pack")]
    for directory in (output, state):
        directory.mkdir(mode=0o700)
    now = INSTANT + timedelta(seconds=1)
    monkeypatch.setattr(tv_pub, "_wall_now", lambda: now)
    monkeypatch.setattr(tv_pub, "_capture_publication_clock", lambda gates: _observer())
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    monkeypatch.setattr(
        scanner,
        "capture_scan_clock_evidence",
        lambda **kw: rc.capture_scan_clock_evidence(
            generated_at_utc=kw["generated_at_utc"],
            scan_code_digest=kw["scan_code_digest"],
            **_sample(0),
        ),
    )
    path = tmp_path / "live_whole_market_movers_manifest.json"
    engine = _offline_scanner(tmp_path, INSTANT)
    engine = replace(engine, snapshot_clock=lambda: INSTANT)
    assert engine.data_client is not None
    original = engine.data_client.get_stock_snapshot

    def snapshots(req):
        snaps = original(req)
        if "CBRS" in snaps:
            sdk = snapshot(INSTANT, symbol="CBRS")
            if not populated:
                sdk.latest_quote = None
            snaps["CBRS"] = sdk
        return snaps

    monkeypatch.setattr(engine.data_client, "get_stock_snapshot", snapshots)
    scan = engine.scan(now_utc=INSTANT, output_path=path)
    assert scan["scan_code_digest"] == digest
    summary = scan["full_market_sweep_summary"]
    if not populated:
        assert summary["rejected_observation_sample"][0]["reason"] == "ABSENT_QUOTE"
        for key in (
            "entries",
            "first_hint_unusual_volume_movers",
            "early_stage_ignition_movers",
            "full_market_top_movers",
        ):
            assert all(r["symbol"] != "CBRS" for r in scan[key])
    if populated:
        for mutation in (
            {"order_eligible": True},
            {"quote_reject_reason": "STALE_QUOTE"},
            {"latest_quote_timestamp_utc": None},
            {"latest_trade_timestamp_utc": (INSTANT + timedelta(seconds=1)).isoformat()},
            {"halt_latched": True},
            {"rank": False},
        ):
            pool = scan["full_market_top_movers"]
            corrupted = scan | {"full_market_top_movers": [pool[0] | mutation, *pool[1:]]}
            with pytest.raises(ValueError):
                tv_pub._diagnostic_streams(corrupted, [], now)
    for legacy in (
        {},
        summary | {"observed_snapshots": 0},
        summary | {"pure_signed_pct_movers": {}},
        summary | {"membership_sha256": None},
    ):
        with pytest.raises(ValueError):
            tv_pub._diagnostic_streams(scan | {"full_market_sweep_summary": legacy}, [], now)
    rec = tv_pub.build_subminute_alert_receipt(
        symbol="CBRS",
        side="BUY",
        alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
        bar_timeframe="5s",
        bar_close_utc=INSTANT,
        emitted_at_utc=now,
        session_bucket="RTH_CORE",
        rvol_at_time=4.0,
        xs_pct_rank_sec=0.9,
    )
    raw = rec.model_dump(mode="json")
    with pytest.raises(ValueError, match="incomplete"):
        tv_pub._seconds_receipt({k: v for k, v in raw.items() if k != "schema_version"})
    assert len(tv_pub._diagnostic_streams(scan, [rec], now)["B_SECONDS_EARLY_MOVERS"]) == int(
        populated
    )
    for invalid in (
        {"order_eligible": 0},
        {"event_id": "0" * 64},
        {"bar_timeframe": "1m"},
        {"rvol_at_time": float("nan")},
        {"fault_delivery_quarantined": True},
    ):
        with pytest.raises(ValueError):
            tv_pub.SubMinuteAlertReceipt.model_validate(raw | invalid)
    with pytest.raises(ValueError, match="stale seconds"):
        tv_pub._diagnostic_streams(scan, [rec], now + timedelta(seconds=46))
    with pytest.raises(ValueError, match="inconsistent alert age"):
        tv_pub.SubMinuteAlertReceipt.model_validate(raw | {"alert_age_sec": 0.0})
    events = (
        [
            aam.AlertAfterEventInput(
                packet=_make_packet(case_id="CASE_TEST", bar_ts_utc=INSTANT - timedelta(minutes=5)),
                entry_price_ref=Decimal(100),
            ).model_dump(mode="json", by_alias=True)
        ]
        if populated
        else []
    )
    fixtures = tmp_path / "synthetic.json"
    fixtures.write_text(
        json.dumps({"events": events, "bars": [], "seconds": [raw] if populated else []})
    )
    auth = tmp_path / "authz-receipt.json"

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    auth.write_text(
        json.dumps(
            dict(
                schema_version="tier0.synthetic-authorization.v1",
                source_kind="ORIGINAL_SYNTHETIC",
                purpose="offline_ranking_and_after_alert",
                source_ref="fixture:original",
                issued_at_utc=INSTANT.isoformat(),
                expires_at_utc=(now + timedelta(minutes=2)).isoformat(),
                movers_sha256=sha(path),
                fixtures_sha256=sha(fixtures),
            )
        )
    )
    args = [
        "publish-diagnostics",
        "--authorization",
        str(auth),
        "--movers",
        str(path),
        "--fixtures",
        str(fixtures),
        "--out-dir",
        str(output),
        "--state-dir",
        str(state),
        "--release-dir",
        str(release),
        "--authorization-sha256",
        sha(auth),
    ]
    with pytest.raises(ValueError, match="authorization pin"):
        tv_pub.main([*args[:-1], "0" * 64])
    with monkeypatch.context() as m:
        m.setattr(tv_pub, "_wall_now", lambda: now + timedelta(minutes=3))
        with pytest.raises(ValueError, match="expired"):
            tv_pub.main(args)
    with monkeypatch.context() as m:
        m.setattr(tv_pub, "_wall_now", lambda: now + timedelta(seconds=5))
        with pytest.raises(ValueError, match="clock"):
            tv_pub.main(args)
    if populated:
        original_auth = auth.read_bytes()
        auth.write_text(json.dumps(json.loads(original_auth) | {"source_kind": "TRADINGVIEW"}))
        with pytest.raises(ValueError):
            tv_pub.main([*args[:-1], sha(auth)])
        auth.write_bytes(original_auth)
        real = fixtures.read_bytes()
        fixtures.write_bytes(real + b" ")
        with pytest.raises(ValueError, match="wrong authorized fixture"):
            tv_pub.main(args)
        fixtures.write_bytes(real)
        mount = tmp_path / "mountinfo"
        alias = tmp_path / "redirect"
        alias.symlink_to(output, target_is_directory=True)
        for fs in ("9p", "drvfs"):
            mount.write_text(f"1 1 0:1 / / rw - ext4 tmp rw\n2 1 0:2 / {output} rw - {fs} tmp rw\n")
            with monkeypatch.context() as m:
                m.setenv("TIER0_MOUNTINFO_PATH", str(mount))
                with pytest.raises(ValueError, match="redirected"):
                    tv_pub.main(args)
                with pytest.raises(ValueError, match="redirected"):
                    tv_pub._require_native(alias / "member")
    capsys.readouterr()
    assert tv_pub.main(args) == 0
    pin = capsys.readouterr().out.strip()
    assert pin == sha(output / tv_pub.DIAGNOSTICS_FILE)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tickets",
            "--manifest-dir",
            str(tmp_path),
            "--out-dir",
            str(pack),
            "--diagnostics-dir",
            str(output),
            "--diagnostics-sha256",
            pin,
        ],
    )
    tv_tickets.main()
    assert "HALF_AUTO_REFRESH_OK=1" in capsys.readouterr().out
    for filename in (
        "live_half_auto_tickets.json",
        "tv_order_presets.json",
        "finos_tv_cockpit.json",
    ):
        diagnostics = json.loads((pack / filename).read_bytes())["offline_diagnostics"]
        assert diagnostics["receipt_sha256"] == pin
        assert len(diagnostics["streams"]["B_SECONDS_EARLY_MOVERS"]) == int(populated)
    export = json.loads((pack / aam.ALERT_AFTER_MANIFEST_FILENAME).read_bytes())
    assert export["mode"] == "prewall_pit"
    assert len(export["rows"]) == int(populated)
    if populated:
        assert export["rows"][0]["r5_verdict"] != "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"
        attrs = export["rows"][0]["delay_and_venue_attribution"]
        assert attrs["venue_profile"] == "UNKNOWN" and attrs["bar_close_to_scan_ms"] is None
    with monkeypatch.context() as m:
        m.setattr(tv_pub, "_wall_now", lambda: now + timedelta(seconds=61))
        with pytest.raises(ValueError):
            tv_tickets.main()
    with pytest.raises(ValueError, match="unverified diagnostic artifacts"):
        tv_tickets.refresh_tickets_from_paths(movers_path=path, out_dir=pack)
    with pytest.raises(ValueError, match="both directory"):
        tv_tickets.refresh_tickets_from_paths(
            movers_path=path, out_dir=pack, diagnostics_dir=output
        )
    with pytest.raises(ValueError, match="generation"):
        tv_pub.verified_diagnostics(output, pin, path.read_bytes() + b" ", now)
    for name in (*tv_pub._diagnostic_members(), tv_pub.DIAGNOSTICS_FILE):
        member = output / name
        original_bytes = member.read_bytes()
        member.unlink()
        with pytest.raises(FileNotFoundError):
            tv_tickets.main()
        member.write_bytes(b"###LEGACY")
        with pytest.raises(ValueError):
            tv_tickets.main()
        member.write_bytes(original_bytes)
    assert "HALF_AUTO_REFRESH_OK" not in capsys.readouterr().out


def test_sdk_overnight_halt_and_bounded_rejection_sample(tmp_path, monkeypatch):
    now = datetime(2026, 12, 8, 2, tzinfo=UTC)
    cache = tmp_path / "universe.json"
    cache.write_text(
        json.dumps({"ny_date": "2026-12-07", "symbols": {f"OLD{i}": "NYSE" for i in range(1000)}})
    )
    symbols = ["CBRS", *(f"N{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(65))]
    assets = [
        Asset.model_validate(
            {
                "class": "us_equity",
                "exchange": "NASDAQ",
                "symbol": sym,
                "status": "active",
                "id": "00000000-0000-0000-0000-000000000001",
                "tradable": True,
                "marginable": False,
                "shortable": False,
                "fractionable": False,
                "attributes": ["overnight_tradable"]
                + ([] if sym == "CBRS" else ["overnight_halted"]),
            }
        )
        for sym in symbols
    ]
    data = SimpleNamespace(
        get_stock_snapshot=lambda req: {
            sym: snapshot(now, symbol=sym) for sym in req.symbol_or_symbols
        }
    )
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_load_recent_split_factors", lambda *_: {})
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_load_or_fetch_adv20", lambda *_: {})
    sc = scanner.ExtremeMoverScanner(
        trading_client=SimpleNamespace(get_all_assets=lambda req: assets),
        data_client=data,
        universe_cache_path=cache,
        environment="PAPER",
    )
    full, early, summary, meta = sc._sweep_full_market_movers(now, "OVERNIGHT", DataFeed.SIP)
    assert summary["quote_rejected_count"] == 65
    assert len(summary["rejected_observation_sample"]) == 50
    assert all(
        row["reason"] == "OVERNIGHT_HALTED" for row in summary["rejected_observation_sample"]
    )
    assert meta["NAB"]["quote_reject_reason"] == "OVERNIGHT_HALTED"
    assert meta["CBRS"]["quote_reject_reason"] is None
    assert {row["symbol"] for row in full + early} == {"CBRS"}
    assert all(not row["status_observed"] for row in meta.values())


def test_schema_bytes_use_current_pydantic_contract():
    schema = tv_pub.SubMinuteAlertReceipt.model_json_schema()
    assert schema == json.loads((Path(tv_pub.__file__).parent / tv_pub.SECONDS_SCHEMA).read_bytes())


def test_w47b_single_ssot_in_memory_grader_parity_and_dead_helper_retirement(tmp_path: Path):
    """Verify single-SSOT grade_packets_in_memory parity with WAL grader and dead helper removal."""
    from tier0_sota.live import after_alert_manifest as live_aam
    from tier0_sota.live.durable_alert_grader import (
        DurableAlertBatchGrader,
        PostAlertGradedVerdict,
        classify_r5_deterministic_offline,
        grade_packets_in_memory,
    )

    assert not hasattr(live_aam, "_parse_utc_iso")
    assert not hasattr(aam, "DetPreGate")

    t0 = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    pkt_ok = _make_packet(case_id="PARITY_OK", symbol="NVDA", bar_ts_utc=t0)
    pkt_unconf = _make_packet(
        case_id="PARITY_BLOCK", symbol="AMD", bar_ts_utc=t0, barstate_isconfirmed=False
    )
    payloads = [pkt_ok, pkt_unconf]

    mem_verdicts = grade_packets_in_memory(payloads=payloads, mode="prospective_paper")
    wal_grader = DurableAlertBatchGrader(
        tmp_path / "parity.sqlite",
        mode="prospective_paper",
        classifier=classify_r5_deterministic_offline,
    )
    wal_report = wal_grader.grade_batch(workflow_id="wf_parity", payloads=payloads)

    assert len(mem_verdicts) == len(wal_report.verdicts) == 2
    for v_mem, v_wal in zip(mem_verdicts, wal_report.verdicts, strict=True):
        assert v_mem.case_id == v_wal.case_id
        assert v_mem.verdict == v_wal.verdict
        assert v_mem.pregate_bypass == v_wal.pregate_bypass
        assert v_mem.order_eligible is False
        assert v_mem.r5_sha256 == v_wal.r5_sha256
        assert v_mem.reason_codes == v_wal.reason_codes
        assert v_mem.rationale == v_wal.rationale

    # Fail closed on custom classifier returning mismatched case_id or pregate_bypass=True
    def _bad_case_clf(_p):
        return PostAlertGradedVerdict(
            verdict="ADMIT_HIGH_PF_FOLLOWTHROUGH",
            order_eligible=False,
            rationale="wrong case id",
            pregate_bypass=False,
            case_id="WRONG_CASE",
        )

    with pytest.raises(ValueError, match="mismatched case_id"):
        grade_packets_in_memory(
            payloads=[pkt_ok], mode="prospective_paper", classifier=_bad_case_clf
        )

    def _bad_bypass_clf(p):
        return PostAlertGradedVerdict(
            verdict="ADMIT_HIGH_PF_FOLLOWTHROUGH",
            order_eligible=False,
            rationale="illegal pregate_bypass",
            pregate_bypass=True,
            case_id=p.case_id,
        )

    with pytest.raises(ValueError, match="pregate_bypass=False"):
        aam.build_alert_after_performance_manifest(
            [aam.AlertAfterEventInput(packet=pkt_ok, entry_price_ref=Decimal("100"))],
            [],
            mode="prospective_paper",
            generated_at_utc=t0 + timedelta(minutes=10),
            classifier=_bad_bypass_clf,
        )
