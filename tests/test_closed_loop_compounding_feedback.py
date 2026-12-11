"""Tests for closed-loop TCA parity sync, compounding feedback policy & telemetry fixes."""

from __future__ import annotations

import errno
import json
import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pytest

from tier0_sota.definitions import defs, sim_vs_paper_parity_reconciliation
from tier0_sota.live.compounding_feedback import (
    COMPOUNDING_FEEDBACK_MANIFEST_FILENAME,
    COMPOUNDING_FEEDBACK_SCHEMA,
    CompoundingFeedbackPolicyV1,
    atomic_write_json,
    build_compounding_feedback_policy,
    evaluate_symbol_feedback_gate,
    load_compounding_feedback_policy,
    read_json_retry,
    resolve_be_activation_r_multiple,
    resolve_session_be_plus_fee_bps,
    simulate_paper_counterfactual_policy,
)
from tier0_sota.live.performance import PaperPerformanceAggregator
from tier0_sota.live.tca_parity import (
    TcaParityReconciliationManifestV1,
    run_tca_parity_reconciliation,
)
from tier0_sota.live.workflow_manifest import (
    EXPECTED_RISK_SHA256,
    WorkflowManifestV1,
    build_1000rpm_lossless_workflow_manifest,
)


def test_transient_manifest_replace_and_read_preserve_the_last_complete_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "status.json"
    atomic_write_json(path, {"generation": 1})
    replace = os.replace
    attempts = 0

    def locked_once(src: Path, dst: Path) -> None:
        nonlocal attempts
        attempts += 1
        assert json.loads(dst.read_text()) == {"generation": 1}
        if attempts == 1:
            raise PermissionError(errno.EACCES, "sharing violation")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", locked_once)
    atomic_write_json(path, {"generation": 2})
    assert attempts == 2
    assert list(tmp_path.iterdir()) == [path]

    read = Path.read_text
    reads = 0

    def replacing_file(target: Path, *, encoding: str) -> str:
        nonlocal reads
        reads += 1
        if reads == 1:
            raise FileNotFoundError(target)
        if reads == 2:
            return ""
        return read(target, encoding=encoding)

    monkeypatch.setattr(Path, "read_text", replacing_file)
    assert read_json_retry(path, attempts=3, retry_secs=0) == {"generation": 2}
    path.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        read_json_retry(path, attempts=2, retry_secs=0)


def _seed_full_tca_duckdb(db_path: Path, rows: list[tuple[Any, ...]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        con.execute("DROP TABLE IF EXISTS paper_tca_fills")
        con.execute(
            "CREATE TABLE paper_tca_fills ("
            "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
            "symbol VARCHAR, side VARCHAR, session VARCHAR, route VARCHAR, "
            "protective_stop_mode VARCHAR, order_qty DOUBLE, filled_qty DOUBLE, "
            "arrival_price DOUBLE, fill_price DOUBLE, horizon_price DOUBLE, "
            "delay_bps DOUBLE, execution_bps DOUBLE, implementation_shortfall_bps DOUBLE, "
            "commission_usd DOUBLE, borrow_fee_usd DOUBLE, total_net_cost_bps DOUBLE, "
            "markout_60s_bps DOUBLE)"
        )
        con.executemany(
            "INSERT INTO paper_tca_fills VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    finally:
        con.close()


def _make_roundtrip_fills(
    *,
    account: str,
    lane_id: str,
    symbol: str,
    entry_px: float,
    exit_px: float,
    qty: float,
    count: int,
    session: str = "RTH",
    exec_bps: float = 2.0,
    delay_bps: float = -5.0,
    mk60_bps: float = 4.0,
    ts_prefix: str = "2026-11-28T15",
) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for i in range(count):
        m = i % 55
        rows.append(
            (
                f"{ts_prefix}:{m:02d}:00+00:00",
                account,
                lane_id,
                f"{account}-{symbol}-buy-{i}",
                symbol,
                "BUY",
                session,
                "ALPACA_SIP",
                "COLLARED_LIMIT_OTO",
                qty,
                qty,
                entry_px,
                entry_px,
                entry_px * 1.001,
                delay_bps,
                exec_bps,
                delay_bps + exec_bps,
                0.0,
                0.0,
                delay_bps + exec_bps,
                mk60_bps,
            )
        )
        rows.append(
            (
                f"{ts_prefix}:{m:02d}:30+00:00",
                account,
                lane_id,
                f"{account}-{symbol}-sell-{i}",
                symbol,
                "SELL",
                session,
                "ALPACA_SIP",
                "NATIVE_STOP_EXIT",
                qty,
                qty,
                exit_px,
                exit_px,
                exit_px,
                delay_bps,
                exec_bps,
                delay_bps + exec_bps,
                0.0,
                0.0,
                delay_bps + exec_bps,
                mk60_bps,
            )
        )
    return rows


def test_tca_parity_sign_aware_decomposition_and_calibration_sync(tmp_path: Path) -> None:
    """Negative favorable delay must not fail 2x envelope; calibration manifest stays synced."""
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)

    # Favorable negative delay (-42 bps) + small execution_bps (+2.5 bps) + positive markout.
    rows = [
        (
            "2026-11-27T15:00:00+00:00",
            "ALPACA_PA1",
            "L1_ORB_BURST",
            "ord-fav-1",
            "NVDA",
            "SELL",
            "RTH",
            "ALPACA_SIP",
            "NATIVE_STOP_EXIT",
            100.0,
            100.0,
            135.0,
            135.0,
            134.8,
            -42.0,
            2.5,
            -39.5,
            0.0,
            0.0,
            -39.5,
            12.0,
        ),
        (
            "2026-11-27T21:00:00+00:00",
            "ALPACA_PA1",
            "L1_ORB_BURST",
            "ord-fav-2",
            "NVDA",
            "BUY",
            "AFTER_HOURS",
            "ALPACA_EXTENDED",
            "COLLARED_LIMIT_OTO",
            50.0,
            50.0,
            135.2,
            135.24,
            135.5,
            -10.0,
            3.0,
            -7.0,
            0.0,
            0.0,
            -7.0,
            15.0,
        ),
    ]
    _seed_full_tca_duckdb(manifests_dir / "paper_lane_pa1.duckdb", rows)

    payload = run_tca_parity_reconciliation(
        manifests_dir=manifests_dir,
        sim_cost_bps_1x=Decimal("6.87"),
        sim_cost_bps_2x=Decimal("13.74"),
        write_manifest=True,
        sync_calibration_manifest=True,
    )
    validated = TcaParityReconciliationManifestV1.model_validate(payload)
    assert validated.parity_within_2x_envelope is True
    assert validated.calibration_manifest_synced is True
    assert validated.realized_mean_execution_bps == pytest.approx(2.75, abs=0.01)
    assert validated.realized_mean_delay_bps == pytest.approx(-26.0, abs=0.01)
    assert validated.realized_mean_markout_60s_bps == pytest.approx(13.5, abs=0.01)
    assert validated.adverse_execution_cost_bps is not None
    assert validated.adverse_execution_cost_bps <= 3.0
    assert validated.recommendations.recommended_cost_bps_1x == pytest.approx(6.87, abs=0.01)

    # Check BE+fee formula bounds [12.0, 35.0]
    be_rth = validated.recommendations.recommended_be_plus_fee_bps_by_session["RTH"]
    assert be_rth == pytest.approx(min(35.0, max(12.0, 2.0 * 6.87 + 2.0)), abs=0.02)
    be_ovn = validated.recommendations.recommended_be_plus_fee_bps_by_session["OVN"]
    assert be_ovn == pytest.approx(min(35.0, max(12.0, 2.0 * (6.87 * 1.75) + 2.0)), abs=0.02)

    cal_path = manifests_dir / "tca_calibration_manifest.json"
    assert cal_path.is_file()
    cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
    assert cal_doc["schema_version"] == "tier0.tca-calibration-manifest.v1"
    assert cal_doc["paper_only"] is True
    assert cal_doc["live_execution_enabled"] is False
    assert cal_doc["duckdb_tca_rows"] == 2
    assert cal_doc["liquid_ge10_within_2x_envelope"] is True
    assert cal_doc["parity_within_2x_envelope"] is True

    # Genuine adverse 60s markout (< -sim_base_2x) must breach envelope even if exec_bps is small.
    bad_mk60_rows = [
        (
            "2026-11-27T15:10:00+00:00",
            "ALPACA_PA1",
            "L1_ORB_BURST",
            "ord-bad-mk60",
            "CRWV",
            "BUY",
            "RTH",
            "ALPACA_SIP",
            "MARKET",
            100.0,
            100.0,
            40.0,
            40.01,
            39.9,
            0.0,
            2.5,
            2.5,
            0.0,
            0.0,
            2.5,
            -22.0,
        )
    ]
    _seed_full_tca_duckdb(manifests_dir / "paper_lane_pa1.duckdb", bad_mk60_rows)
    breach_payload = run_tca_parity_reconciliation(
        manifests_dir=manifests_dir,
        sim_cost_bps_1x=Decimal("6.87"),
        sim_cost_bps_2x=Decimal("13.74"),
        write_manifest=True,
        sync_calibration_manifest=False,
    )
    assert breach_payload["parity_within_2x_envelope"] is False
    assert breach_payload["calibration_manifest_synced"] is False


def test_compounding_feedback_policy_quarantine_stepdown_and_counterfactual(
    tmp_path: Path,
) -> None:
    """Verify per-lane SOXL isolation, live ANT / CRWV / ANDD quarantine, and counterfactuals."""
    manifests_dir = tmp_path / "manifests"
    live_manifests_dir = tmp_path / "live" / "manifests"
    manifests_dir.mkdir(parents=True)
    live_manifests_dir.mkdir(parents=True)

    # PA1: SOXL bleeding (-$10k), ANDD 3x 0% WR (-$1500), CRWV adverse mk60, TQQQ winning (+$1k)
    pa1_rows = (
        _make_roundtrip_fills(
            account="ALPACA_PA1",
            lane_id="L1_ORB_BURST",
            symbol="SOXL",
            entry_px=35.0,
            exit_px=25.0,
            qty=200.0,
            count=5,
            ts_prefix="2026-11-28T14",
        )
        + _make_roundtrip_fills(
            account="ALPACA_PA1",
            lane_id="L1_ORB_BURST",
            symbol="ANDD",
            entry_px=20.0,
            exit_px=15.0,
            qty=100.0,
            count=3,
            ts_prefix="2026-11-28T15",
        )
        + _make_roundtrip_fills(
            account="ALPACA_PA1",
            lane_id="L1_ORB_BURST",
            symbol="CRWV",
            entry_px=40.0,
            exit_px=39.2,
            qty=100.0,
            count=5,
            mk60_bps=-16.0,
            ts_prefix="2026-11-28T16",
        )
        + _make_roundtrip_fills(
            account="ALPACA_PA1",
            lane_id="L1_ORB_BURST",
            symbol="TQQQ",
            entry_px=80.0,
            exit_px=82.0,
            qty=100.0,
            count=5,
            ts_prefix="2026-11-28T17",
        )
    )
    # PA2: SOXL healthy winner (+$2500), MU bleeding (-$1500)
    pa2_rows = _make_roundtrip_fills(
        account="ALPACA_PA2",
        lane_id="L2_STRUCTURAL_TREND",
        symbol="SOXL",
        entry_px=25.0,
        exit_px=27.5,
        qty=200.0,
        count=5,
        ts_prefix="2026-11-28T14",
    ) + _make_roundtrip_fills(
        account="ALPACA_PA2",
        lane_id="L2_STRUCTURAL_TREND",
        symbol="MU",
        entry_px=100.0,
        exit_px=97.0,
        qty=100.0,
        count=5,
        ts_prefix="2026-11-28T15",
    )
    # PA3: SOXL healthy winner (+$1500), SLIP stepped down via execution_bps >= 10
    pa3_rows = _make_roundtrip_fills(
        account="ALPACA_PA3",
        lane_id="L3_AVWAP_TIGHT_LOCK",
        symbol="SOXL",
        entry_px=26.0,
        exit_px=27.5,
        qty=200.0,
        count=5,
        ts_prefix="2026-11-28T14",
    ) + _make_roundtrip_fills(
        account="ALPACA_PA3",
        lane_id="L3_AVWAP_TIGHT_LOCK",
        symbol="SLIP",
        entry_px=50.0,
        exit_px=50.2,
        qty=10.0,
        count=2,
        exec_bps=12.5,
        ts_prefix="2026-11-28T16",
    )
    _seed_full_tca_duckdb(manifests_dir / "paper_lane_pa1.duckdb", pa1_rows)
    _seed_full_tca_duckdb(manifests_dir / "paper_lane_pa2.duckdb", pa2_rows)
    _seed_full_tca_duckdb(manifests_dir / "paper_lane_pa3.duckdb", pa3_rows)

    # Live1: ANT bleeding (-$300, 0% WR across 6 RTs), TQQQ winning (+$15)
    live_rows = _make_roundtrip_fills(
        account="ALPACA_LIVE1",
        lane_id="LV1_LOSSLESS_TRAIL",
        symbol="ANT",
        entry_px=100.0,
        exit_px=50.0,
        qty=1.0,
        count=6,
        ts_prefix="2026-11-28T14",
    ) + _make_roundtrip_fills(
        account="ALPACA_LIVE1",
        lane_id="LV1_LOSSLESS_TRAIL",
        symbol="TQQQ",
        entry_px=80.0,
        exit_px=83.0,
        qty=1.0,
        count=5,
        ts_prefix="2026-11-28T15",
    )
    _seed_full_tca_duckdb(live_manifests_dir / "paper_lane_live1.duckdb", live_rows)

    # Neutral gate before manifest exists
    neutral = evaluate_symbol_feedback_gate(manifests_dir, "SOXL", lane_account="ALPACA_PA1")
    assert neutral == {
        "allowed": True,
        "status": "NEUTRAL",
        "notional_multiplier": Decimal("1"),
        "auto_leverage_allowed": True,
        "disarm_reason": None,
        "reasons": [],
        "policy_present": False,
    }
    assert load_compounding_feedback_policy(manifests_dir) is None

    # Emit TCA parity manifest first so BE+fee thresholds flow into feedback policy.
    # Pin explicit decision time relative to the 2026-11-28 fills so the fixture never rots.
    as_of_nov30 = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    run_tca_parity_reconciliation(manifests_dir=manifests_dir, write_manifest=True)
    policy = build_compounding_feedback_policy(
        manifests_dir, write_manifest=True, now_utc=as_of_nov30
    )
    validated = CompoundingFeedbackPolicyV1.model_validate(policy)

    assert validated.schema_version == COMPOUNDING_FEEDBACK_SCHEMA
    assert validated.observational_postwall_only is True
    assert validated.prewall_training_isolated is True
    assert validated.paper_only is True
    assert validated.live_execution_enabled is False
    assert validated.risk_kernel_sha256 == EXPECTED_RISK_SHA256
    assert (manifests_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).is_file()

    # Global quarantines: ANDD, CRWV, ANT (live bleeder), MU
    for sym in ("ANDD", "CRWV", "ANT", "MU"):
        g = evaluate_symbol_feedback_gate(manifests_dir, sym)
        assert g["allowed"] is False, sym
        assert g["status"] == "QUARANTINED"
        assert g["notional_multiplier"] == Decimal("0")
        assert g["auto_leverage_allowed"] is False
        assert g["disarm_reason"] is not None
        assert g["policy_present"] is True

    # Per-lane SOXL isolation: PA1 blocked, PA2 & PA3 allowed, global STEPPED_DOWN
    soxl_pa1 = evaluate_symbol_feedback_gate(manifests_dir, "SOXL", lane_account="ALPACA_PA1")
    assert soxl_pa1["allowed"] is False
    assert soxl_pa1["status"] == "QUARANTINED"
    assert soxl_pa1["notional_multiplier"] == Decimal("0")

    soxl_pa2 = evaluate_symbol_feedback_gate(manifests_dir, "SOXL", lane_account="ALPACA_PA2")
    assert soxl_pa2["allowed"] is True
    assert soxl_pa2["status"] == "PROMOTED_WINNER"
    assert soxl_pa2["notional_multiplier"] == Decimal("1")
    assert soxl_pa2["auto_leverage_allowed"] is True

    soxl_pa3 = evaluate_symbol_feedback_gate(manifests_dir, "SOXL", lane_account="ALPACA_PA3")
    assert soxl_pa3["allowed"] is True
    assert soxl_pa3["notional_multiplier"] == Decimal("1")

    soxl_global = evaluate_symbol_feedback_gate(manifests_dir, "SOXL")
    assert soxl_global["allowed"] is True
    assert soxl_global["status"] == "STEPPED_DOWN"
    assert soxl_global["notional_multiplier"] == Decimal("0.35")
    assert soxl_global["auto_leverage_allowed"] is False

    # High-slippage symbol stepped down
    slip_gate = evaluate_symbol_feedback_gate(manifests_dir, "SLIP")
    assert slip_gate["allowed"] is True
    assert slip_gate["status"] == "STEPPED_DOWN"
    assert slip_gate["notional_multiplier"] == Decimal("0.35")
    assert slip_gate["auto_leverage_allowed"] is False

    # Promoted winner TQQQ
    tqqq_gate = evaluate_symbol_feedback_gate(manifests_dir, "TQQQ")
    assert tqqq_gate["allowed"] is True
    assert tqqq_gate["status"] == "PROMOTED_WINNER"
    assert tqqq_gate["notional_multiplier"] == Decimal("1")
    assert tqqq_gate["auto_leverage_allowed"] is True

    # Session BE+fee clamping [10, 35] and BE activation R-multiple
    assert Decimal("10") <= resolve_session_be_plus_fee_bps(manifests_dir, "RTH") <= Decimal("35")
    be_ovn = resolve_session_be_plus_fee_bps(manifests_dir, "OVERNIGHT")
    assert Decimal("10") <= be_ovn <= Decimal("35")
    clamped = resolve_session_be_plus_fee_bps(
        None,
        "RTH",
        policy_override={"be_plus_fee_bps_by_session": {"RTH": 99.0}},
    )
    assert clamped == Decimal("35")
    assert resolve_be_activation_r_multiple(manifests_dir) == Decimal("0.65")

    # Counterfactual: PA1:SOXL (-$5000), ANDD (-$1500), CRWV (-$800), MU (-$1500) avoided,
    # while PA2:SOXL (+$2500), PA3:SOXL (+$1500), TQQQ (+$1000) stay captured!
    cf = simulate_paper_counterfactual_policy(manifests_dir, now_utc=as_of_nov30)
    assert cf["paper"]["baseline_pnl_usd"] < 0.0
    assert cf["paper"]["filtered_pnl_usd"] > 4900.0
    assert cf["paper"]["avoided_bleed_usd"] > 8000.0
    assert cf["live_1share"]["baseline_pnl_usd"] < 0.0
    assert cf["live_1share"]["filtered_pnl_usd"] > 0.0
    assert cf["live_1share"]["avoided_bleed_usd"] >= 300.0

    # mtime cache reloads when policy file is updated
    policy_path = manifests_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    loaded = load_compounding_feedback_policy(manifests_dir)
    assert loaded is not None
    updated = dict(loaded)
    updated["be_activation_r_multiple"] = 0.55
    policy_path.write_text(json.dumps(updated), encoding="utf-8")
    st = policy_path.stat()
    os.utime(policy_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert resolve_be_activation_r_multiple(manifests_dir) == Decimal("0.55")


def test_performance_workflow_and_definitions_telemetry_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify paper cash utilization, foundation tier resolution, and definitions integration."""
    now = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    now_iso = now.isoformat()
    m_dir = tmp_path / "manifests"
    l_dir = tmp_path / "live" / "manifests"
    m_dir.mkdir(parents=True)
    l_dir.mkdir(parents=True)

    # Write lane status WITHOUT explicit 'cash' field (mirrors real Alpaca status files)
    (m_dir / "alpaca_pa1_live_automation_status.json").write_text(
        json.dumps({"equity": 100000.0, "open_positions_count": 1}), encoding="utf-8"
    )
    (m_dir / "alpaca_pa2_live_automation_status.json").write_text(
        json.dumps({"equity": 100000.0, "open_positions_count": 0}), encoding="utf-8"
    )
    (m_dir / "alpaca_pa3_live_automation_status.json").write_text(
        json.dumps({"equity": 100000.0, "open_positions_count": 0}), encoding="utf-8"
    )
    (m_dir / "ibkr_du_4002_live_automation_status.json").write_text(
        json.dumps({"equity": 100000.0, "ready": False, "tcp_reachable": False}),
        encoding="utf-8",
    )

    # Seed feedback manifest so scoreboard["compounding"]["compounding_feedback"] is populated
    _seed_full_tca_duckdb(
        m_dir / "paper_lane_pa1.duckdb",
        _make_roundtrip_fills(
            account="ALPACA_PA1",
            lane_id="L1_ORB_BURST",
            symbol="TQQQ",
            entry_px=80.0,
            exit_px=82.0,
            qty=100.0,
            count=4,
        ),
    )
    run_tca_parity_reconciliation(manifests_dir=m_dir, write_manifest=True)
    build_compounding_feedback_policy(m_dir, write_manifest=True, now_utc=now)

    # Live & paper execution / coverage manifests (positions omit explicit symbol_quality_tier!)
    (l_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_iso,
                "environment": "LIVE",
                "session": "RTH",
                "all_shares_protected": True,
                "position_shares_total": 10,
                "natively_protected_shares": 10,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 0,
                "share_protection_table": [
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "NVDA",
                        "side": "LONG",
                        "position_qty": "10",
                        "whole_shares": 10,
                        "resting_stop_shares": 10,
                        "mode": "NATIVE_STOP_PROTECTED",
                    }
                ],
                "entry_hold": {"held": False},
                "last_feed_trade_utc": {"sip": now_iso, "boats": now_iso},
            }
        ),
        encoding="utf-8",
    )
    (l_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "status": "SUPERVISING",
                "active_session": "RTH",
                "live_execution_enabled": False,
                "streams": ["sip", "boats"],
                "active_positions": [
                    {
                        "symbol": "NVDA",
                        "account": "ALPACA_LIVE1",
                        "side": "LONG",
                        "qty": 10,
                        "entry_price": 135.0,
                        "lock_tier": 1,
                        "execution_mechanism": "NATIVE_STOP_PROTECTED",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (m_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_iso,
                "environment": "PAPER",
                "paper_only": True,
                "live_execution_enabled": False,
                "session": "RTH",
                "all_shares_protected": True,
                "position_shares_total": 1000,
                "natively_protected_shares": 1000,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 0,
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "ACME",
                        "side": "LONG",
                        "position_qty": "1000",
                        "whole_shares": 1000,
                        "resting_stop_shares": 1000,
                        "mode": "NATIVE_STOP_PROTECTED",
                    }
                ],
                "entry_hold": {"held": False},
                "last_feed_trade_utc": {"sip": now_iso, "boats": now_iso},
            }
        ),
        encoding="utf-8",
    )
    (m_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "status": "SUPERVISING",
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "streams": ["sip", "boats"],
                "active_positions": [
                    {
                        "symbol": "ACME",
                        "account": "ALPACA_PA1",
                        "side": "LONG",
                        "qty": 1000,
                        "entry_price": 40.0,
                        "lock_tier": 0,
                        "execution_mechanism": "NATIVE_STOP_PROTECTED",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (m_dir / "persymbol_mtf_volume_playback_quality_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
                # Item 834: the workflow manifest reads this file through the scanner's fit
                # gate, so it carries the stamps of a file cut at the fit end.
                "generated_at_utc": "2026-11-20T01:00:00Z",
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "strict_causal_pit": True,
                "zero_postwall_data": True,
                "max_observed_bar_close_utc": "2026-10-01T23:59:00Z",
                "per_symbol_profiles": {
                    "ACME": {"dollar_vol_20d_usd": 45_000_000.0, "spread_bps_est": 9.0}
                },
            }
        ),
        encoding="utf-8",
    )

    agg = PaperPerformanceAggregator(manifest_dir=m_dir)
    perf = agg.aggregate()
    pa1 = perf["per_lane"]["ALPACA_PA1"]
    assert pa1["cash"] == pytest.approx(60000.0)
    assert pa1["cash_utilization_pct"] == pytest.approx(40.0)
    sb = perf["unified_performance_scoreboard"]
    assert sb["paper"]["cash_utilization_pct"] == pytest.approx(10.0)
    assert sb["compounding"]["compounding_feedback"]["present"] is True
    assert sb["compounding"]["compounding_feedback"]["promoted_symbols_count"] == 1

    wf_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    wf_val = WorkflowManifestV1.model_validate(wf_doc)
    dqs = wf_val.decision_quality_scarcity
    assert dqs.paper_cash_utilization_pct == pytest.approx(10.0)
    assert dqs.active_positions_foundation_distribution["UNCLASSIFIED"] == 0
    assert dqs.active_positions_foundation_distribution["TIER_1_MEGA_FLAGSHIP_LIQUID"] == 1
    assert dqs.active_positions_foundation_distribution["TIER_2_MID_INSTITUTIONAL_LIQUID"] == 1

    # Definitions keeps exact 14 assets (13 baseline + ADR-0043 catalyst_schedule_asset)
    # and includes be_plus_fee_bps_by_session
    assert len(list(defs.resolve_asset_graph().get_all_asset_keys())) == 14
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    cal_rep = sim_vs_paper_parity_reconciliation()
    assert isinstance(cal_rep, dict)
    assert "be_plus_fee_bps_by_session" in cal_rep
    assert set(cal_rep["be_plus_fee_bps_by_session"].keys()) == {"PRE", "RTH", "AFTER", "OVN"}


def test_compounding_feedback_policy_corrupt_and_schema_mismatch_fail_closed(
    tmp_path: Path,
) -> None:
    """Absent policy stays NEUTRAL, whereas corrupt JSON or wrong schema_version fails closed."""
    absent_dir = tmp_path / "absent"
    absent_dir.mkdir(parents=True)
    assert load_compounding_feedback_policy(absent_dir) is None
    assert evaluate_symbol_feedback_gate(absent_dir, "TQQQ", lane_account="ALPACA_PA1") == {
        "allowed": True,
        "status": "NEUTRAL",
        "notional_multiplier": Decimal("1"),
        "auto_leverage_allowed": True,
        "disarm_reason": None,
        "reasons": [],
        "policy_present": False,
    }

    expected_fail_closed = {
        "allowed": False,
        "status": "POLICY_CORRUPT_FAIL_CLOSED",
        "notional_multiplier": Decimal("0"),
        "auto_leverage_allowed": False,
        "disarm_reason": "FEEDBACK_POLICY_CORRUPT_OR_SCHEMA_MISMATCH",
        "reasons": ["POLICY_FILE_PRESENT_BUT_UNREADABLE_OR_INVALID_SCHEMA"],
        "policy_present": True,
    }

    corrupt_dir = tmp_path / "corrupt_json"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        "{corrupt-json", encoding="utf-8"
    )
    assert load_compounding_feedback_policy(corrupt_dir) is None
    assert (
        evaluate_symbol_feedback_gate(corrupt_dir, "TQQQ", lane_account="ALPACA_PA1")
        == expected_fail_closed
    )

    bad_schema_dir = tmp_path / "bad_schema"
    bad_schema_dir.mkdir(parents=True)
    (bad_schema_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        json.dumps({"schema_version": "tier0.compounding-feedback-policy.v999"}),
        encoding="utf-8",
    )
    assert load_compounding_feedback_policy(bad_schema_dir) is None
    assert (
        evaluate_symbol_feedback_gate(bad_schema_dir, "TQQQ", lane_account="ALPACA_PA1")
        == expected_fail_closed
    )
    for side in ("LONG", "SHORT"):
        assert (
            evaluate_symbol_feedback_gate(corrupt_dir, "TQQQ", lane_account="ALPACA_PA1", side=side)
            == expected_fail_closed
        )
        assert (
            evaluate_symbol_feedback_gate(
                bad_schema_dir, "TQQQ", lane_account="ALPACA_PA1", side=side
            )
            == expected_fail_closed
        )


@pytest.mark.parametrize("raw_mult", [0, -1, "NaN", "inf", True, False, [], {}])
@pytest.mark.parametrize("side", [None, "LONG", "SHORT"])
def test_pr216_parity_unusable_or_zero_multiplier_never_bypassed_by_side_override(
    tmp_path: Path, raw_mult: Any, side: str | None
) -> None:
    """PR #216 parity: invalid or nonpositive global notional_multiplier denies ALL sides."""
    policy_path = tmp_path / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    policy_path.write_text(
        json.dumps(
            {
                "schema_version": COMPOUNDING_FEEDBACK_SCHEMA,
                "symbol_rules": {
                    "NVDA": {
                        "symbol": "NVDA",
                        "status": "NEUTRAL",
                        "notional_multiplier": raw_mult,
                        "auto_leverage_allowed": True,
                        "side_overrides": {"LONG": "PROMOTED_WINNER", "SHORT": "NEUTRAL"},
                        "reasons": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    gate = evaluate_symbol_feedback_gate(tmp_path, "NVDA", side=side)
    assert gate["policy_present"] is True
    assert gate["allowed"] is False
    assert gate["auto_leverage_allowed"] is False
    assert gate["notional_multiplier"] == Decimal("0")
    if type(raw_mult) is int:
        assert gate["disarm_reason"] == "FEEDBACK_NOTIONAL_ZERO:NVDA"
    else:
        assert gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
        assert gate["disarm_reason"] == "FEEDBACK_INVALID_NOTIONAL_MULTIPLIER:NVDA"
