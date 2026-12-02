"""Deterministic unit and adversarial tests for the T2 protection gap sampler & C1-C8 verifier."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest

from tier0_sota.live.protection_gap_sampler import (
    CROSS_SESSION_AH_TO_ON_REASON,
    DUCKDB_COPY_ONLY_SAFETY,
    OBSERVATION_RECEIPT_SCHEMA,
    SAMPLE_RECORD_SCHEMA,
    SUFFICIENCY_STATUS,
    SamplerConfig,
    build_stage_manifest_evidence,
    canonical_receipt_sha256,
    classify_origin_attribution,
    evaluate_jsonl_trace,
    evaluate_samples,
    load_origin_attribution_from_duckdb,
    main,
    run_observation_window,
    write_receipt_atomic,
)
from tier0_sota.live.stage_manifest import LiveE2EStageManifest

_BASE_TS = datetime(2026, 12, 3, 0, 59, 50, tzinfo=UTC)  # 19:59:50 ET (10s before 20:00 ET)


def _make_row(
    *,
    account: str = "ALPACA_LIVE1",
    symbol: str = "NVDA",
    side: str = "LONG",
    whole_shares: int = 1,
    resting_stop_shares: int = 1,
    natively_protected_shares: int = 0,
    synthetically_supervised_shares: int = 1,
    unprotected_shares_count: int = 0,
    fractional_unprotected_qty: str = "0",
    mode: str = "SYNTHETIC_TICK_SUPERVISED",
    unprotected_reason: str | None = None,
    exit_in_flight: bool = False,
    guard_client_order_id: str | None = "noesis-scanner-nvda-001",
    native_stop_order_ids: list[str] | None = None,
    protection_fault_code: str | None = None,
    protection_fault_count: int = 0,
) -> dict[str, Any]:
    return {
        "account": account,
        "symbol": symbol,
        "side": side,
        "position_qty": str(whole_shares)
        if fractional_unprotected_qty == "0"
        else f"{whole_shares}.{fractional_unprotected_qty.split('.')[-1]}",
        "whole_shares": whole_shares,
        "resting_stop_shares": resting_stop_shares,
        "natively_protected_shares": natively_protected_shares,
        "synthetically_supervised_shares": synthetically_supervised_shares,
        "unprotected_shares_count": unprotected_shares_count,
        "fractional_unprotected_qty": fractional_unprotected_qty,
        "mode": mode,
        "unprotected_reason": unprotected_reason,
        "exit_in_flight": exit_in_flight,
        "exit_in_flight_shares": whole_shares if exit_in_flight else 0,
        "orders_readable": True,
        "native_stop_order_ids": (
            list(native_stop_order_ids) if native_stop_order_ids is not None else ["stop-ord-1"]
        ),
        "guard_client_order_id": guard_client_order_id,
        "guard_price_age_secs": 1,
        "guard_heartbeat_age_secs": 1,
        "protection_fault_code": protection_fault_code,
        "protection_fault_count": protection_fault_count,
    }


def _make_coverage(
    *,
    generated_at: datetime,
    session: str = "OVERNIGHT",
    environment: str = "LIVE",
    paper_only: bool = False,
    rows: list[dict[str, Any]] | None = None,
    complete: bool = True,
    accounts_not_read: list[str] | None = None,
    orders_unreadable_accounts: list[str] | None = None,
    fractional_unprotected_qty: str = "0",
    entry_hold: dict[str, Any] | None = None,
    entry_hold_positions: list[str] | None = None,
    unprotected_override: int | None = None,
    native_override: int | None = None,
    synth_override: int | None = None,
) -> dict[str, Any]:
    row_list = list(rows) if rows is not None else []
    pos_total = sum(int(r["whole_shares"]) for r in row_list)
    native_total = (
        native_override
        if native_override is not None
        else sum(int(r["natively_protected_shares"]) for r in row_list)
    )
    synth_total = (
        synth_override
        if synth_override is not None
        else sum(int(r["synthetically_supervised_shares"]) for r in row_list)
    )
    unprot_total = (
        unprotected_override
        if unprotected_override is not None
        else sum(int(r["unprotected_shares_count"]) for r in row_list)
    )
    accts_not_read = list(accounts_not_read) if accounts_not_read is not None else []
    ord_unread = list(orders_unreadable_accounts) if orders_unreadable_accounts is not None else []
    hold_positions = list(entry_hold_positions) if entry_hold_positions is not None else []
    hold_obj = (
        dict(entry_hold)
        if entry_hold is not None
        else {
            "held": bool(unprot_total > 0 or hold_positions),
            "cause": "PROTECTION_GAP" if (unprot_total > 0 or hold_positions) else None,
            "since_utc": generated_at.isoformat() if (unprot_total > 0 or hold_positions) else None,
            "positions": hold_positions,
            "holds_total": 1 if (unprot_total > 0 or hold_positions) else 0,
            "last_cleared_utc": None,
        }
    )
    return {
        "schema_version": "tier0.lossless-coverage.v1",
        "generator": "tier0_sota.live.execution.build_lossless_coverage_record",
        "generated_at_utc": generated_at.isoformat(),
        "environment": environment,
        "paper_only": paper_only,
        "live_execution_enabled": False,
        "session": session,
        "inputs_hash": "a" * 64,
        "all_shares_protected": (
            complete
            and unprot_total == 0
            and fractional_unprotected_qty == "0"
            and not accts_not_read
            and not ord_unread
        ),
        "position_shares_total": pos_total,
        "natively_protected_shares": native_total,
        "synthetically_supervised_shares": synth_total,
        "unprotected_shares_count": unprot_total,
        "fractional_unprotected_qty": fractional_unprotected_qty,
        "fractional_protection_policy": {
            "mode": "EXPLICIT_FRACTIONAL_GUARD_RTH_DAY_CLOSE",
            "has_unprotected_fractional": fractional_unprotected_qty != "0",
            "fractional_positions_summary": [],
        },
        "share_protection_table": row_list,
        "entry_hold_positions": hold_positions,
        "orders_unreadable_accounts": ord_unread,
        "complete": complete,
        "accounts_not_read": accts_not_read,
        "entry_hold": hold_obj,
        "last_feed_trade_utc": {"sip": generated_at.isoformat(), "boats": generated_at.isoformat()},
    }


def _make_status(
    *,
    generated_at: datetime,
    session: str = "OVERNIGHT",
    paper_only: bool = False,
    entry_hold: dict[str, Any] | None = None,
    protection_faults: dict[str, Any] | None = None,
    data_stale_symbols: list[str] | None = None,
    last_actions: list[str] | None = None,
    reconcile_faults: int = 0,
    active_positions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    hold_obj = (
        dict(entry_hold)
        if entry_hold is not None
        else {"held": False, "cause": None, "since_utc": None, "positions": [], "holds_total": 0}
    )
    return {
        "generated_at_utc": generated_at.isoformat(),
        "status": "ENTRY_HELD" if hold_obj.get("held") else "SUPERVISING",
        "event_type": "HEARTBEAT",
        "active_session": session,
        "paper_only": paper_only,
        "live_execution_enabled": False,
        "entry_fault": bool(hold_obj.get("held")),
        "entry_hold": hold_obj,
        "protection_faults": dict(protection_faults or {}),
        "data_plane": {
            "data_stale_symbols": list(data_stale_symbols or []),
            "stream_faults": {},
            "streams_ended": [],
        },
        "stop_coverage": {
            "reconcile_secs": 2.0,
            "last_actions": list(last_actions or []),
            "reconcile_faults": reconcile_faults,
            "adoption_skipped": {},
        },
        "active_positions": list(active_positions or []),
    }


def _make_sample(
    idx: int,
    *,
    offset_secs: float,
    coverage: dict[str, Any] | None,
    status: dict[str, Any] | None = None,
    mtime_ns: int | None = None,
    coverage_read_ok: bool = True,
    coverage_error: str | None = None,
    status_read_ok: bool | None = None,
) -> dict[str, Any]:
    ts = _BASE_TS + timedelta(seconds=offset_secs)
    return {
        "record_type": "sample",
        "schema_version": SAMPLE_RECORD_SCHEMA,
        "sample_index": idx,
        "sampled_at_utc": ts.isoformat(),
        "sampled_at_mono_secs": 1000.0 + offset_secs,
        "coverage_path": "fixture/lossless_coverage_manifest.json",
        "coverage_read_ok": coverage_read_ok,
        "coverage_error": coverage_error,
        "coverage_mtime_ns": (
            mtime_ns if mtime_ns is not None else int(1_700_000_000_000_000_000 + offset_secs * 1e9)
        ),
        "coverage_size_bytes": 1024,
        "coverage_sha256": "b" * 64,
        "coverage": coverage,
        "status_path": "fixture/paper_farm_execution_status.json" if status is not None else None,
        "status_read_ok": (True if status is not None else None)
        if status_read_ok is None
        else status_read_ok,
        "status_error": None,
        "status_mtime_ns": int(1_700_000_000_000_000_000 + offset_secs * 1e9)
        if status is not None
        else None,
        "status": status,
        "origin_attribution": {},
    }


def _create_decisions_duckdb(
    db_path: Path,
    decisions: list[tuple[str, str, str, str | None, str | None, bool, str | None]],
    *,
    supervised_stops: list[tuple[str, str, str, str, str]] | None = None,
    wire_orders: list[tuple[str, str, str, str, str, str]] | None = None,
) -> Path:
    """Create a synthetic DuckDB ledger matching paper_farm.py table schemas."""
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "origin VARCHAR, entry_authority VARCHAR, adopted_external BOOLEAN, "
            "closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        for row in decisions:
            conn.execute(
                "INSERT INTO paper_entry_decisions "
                "(client_order_id, symbol, side, origin, entry_authority, "
                "adopted_external, closed_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                list(row),
            )
        if supervised_stops is not None:
            conn.execute(
                "CREATE TABLE paper_supervised_stops ("
                "ts_utc VARCHAR, account VARCHAR, symbol VARCHAR, session VARCHAR, status VARCHAR)"
            )
            for srow in supervised_stops:
                conn.execute(
                    "INSERT INTO paper_supervised_stops VALUES (?, ?, ?, ?, ?)", list(srow)
                )
        if wire_orders is not None:
            conn.execute(
                "CREATE TABLE paper_wire_orders ("
                "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
                "order_type VARCHAR, status VARCHAR)"
            )
            for wrow in wire_orders:
                conn.execute("INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?, ?, ?)", list(wrow))
    finally:
        conn.close()
    return db_path


def _build_happy_handover_samples(
    *,
    gap_duration_secs: float = 15.0,
    interval_sec: float = 2.5,
    cid: str | None = "noesis-scanner-nvda-001",
) -> list[dict[str, Any]]:
    """Build AFTER_HOURS -> OVERNIGHT handover samples with a W1 gap of gap_duration_secs."""
    samples: list[dict[str, Any]] = []
    # Two clean AFTER_HOURS samples at t=0.0, t=2.5
    # OVERNIGHT begins at t=5.0 with W1 gap lasting gap_duration_secs (clears at t = 5.0 + gap)
    clear_at = 5.0 + gap_duration_secs
    total_end = clear_at + 10.0
    step = 0
    t = 0.0
    while t <= total_end + 1e-9:
        ts = _BASE_TS + timedelta(seconds=t)
        if t < 5.0:
            sess = "AFTER_HOURS"
            row = _make_row(
                guard_client_order_id=cid,
                natively_protected_shares=0,
                synthetically_supervised_shares=1,
                unprotected_shares_count=0,
                mode="SYNTHETIC_TICK_SUPERVISED",
                unprotected_reason=None,
            )
            hold = {
                "held": False,
                "cause": None,
                "since_utc": None,
                "positions": [],
                "holds_total": 0,
            }
            stale_syms: list[str] = []
        elif t < clear_at - 1e-9:
            sess = "OVERNIGHT"
            reason = "PRICE_OUTSIDE_SESSION" if t < 10.0 else "DATA_STALE"
            row = _make_row(
                guard_client_order_id=cid,
                natively_protected_shares=0,
                synthetically_supervised_shares=0,
                unprotected_shares_count=1,
                mode=f"UNPROTECTED:{reason}",
                unprotected_reason=reason,
            )
            hold = {
                "held": True,
                "cause": "PROTECTION_GAP",
                "since_utc": (_BASE_TS + timedelta(seconds=5.0)).isoformat(),
                "positions": ["ALPACA_LIVE1:NVDA"],
                "holds_total": 1,
            }
            stale_syms = ["NVDA"] if reason == "DATA_STALE" else []
        else:
            sess = "OVERNIGHT"
            row = _make_row(
                guard_client_order_id=cid,
                natively_protected_shares=0,
                synthetically_supervised_shares=1,
                unprotected_shares_count=0,
                mode="SYNTHETIC_TICK_SUPERVISED",
                unprotected_reason=None,
            )
            hold = {
                "held": False,
                "cause": None,
                "since_utc": None,
                "positions": [],
                "holds_total": 1,
                "last_cleared_utc": (_BASE_TS + timedelta(seconds=clear_at)).isoformat(),
            }
            stale_syms = []

        cov = _make_coverage(
            generated_at=ts - timedelta(seconds=0.5),
            session=sess,
            rows=[row],
            entry_hold=hold,
            entry_hold_positions=hold["positions"],
        )
        st = _make_status(
            generated_at=ts - timedelta(seconds=0.3),
            session=sess,
            entry_hold=hold,
            data_stale_symbols=stale_syms,
        )
        samples.append(_make_sample(step, offset_secs=t, coverage=cov, status=st))
        step += 1
        t += interval_sec
    return samples


def test_happy_path_after_hours_to_overnight_handover_passes_deterministically(
    tmp_path: Path,
) -> None:
    db_path = _create_decisions_duckdb(
        tmp_path / "paper_lane_live1.duckdb",
        [
            (
                "noesis-scanner-nvda-001",
                "NVDA",
                "LONG",
                "TREND_ALIGNED_LONG",
                "AUTONOMOUS",
                False,
                None,
            )
        ],
    )
    db_sha_before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    samples = _build_happy_handover_samples(gap_duration_secs=15.0)
    receipt1, transitions1 = evaluate_samples(samples, decisions_db_paths=(db_path,))
    receipt2, _ = evaluate_samples(samples, decisions_db_paths=(db_path,))

    # Source DuckDB bytes are strictly untouched.
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == db_sha_before

    assert receipt1["schema_version"] == OBSERVATION_RECEIPT_SCHEMA
    assert receipt1["read_only"] is True
    assert receipt1["broker_calls"] == 0
    assert receipt1["sufficiency_status"] == SUFFICIENCY_STATUS
    assert "necessary" in receipt1["sufficiency_caveat"].lower()
    assert "not sufficient" in receipt1["sufficiency_caveat"].lower()
    assert receipt1["verdict"] == "PASS"
    assert receipt1["handover_2000_verdict"] == "PASS"
    assert receipt1["failed_checks"] == []
    assert receipt1["empty_book"] is False
    assert receipt1["overnight_supervision_state"] == "VERIFIED_SYNTHETIC_WHOLE_SHARES"
    # C3-a: brief 15s handover gap passes retrospective <=60s but breaches continuous 0 invariant
    assert receipt1["retrospective_scanner_gap_le_60s"] is True
    assert receipt1["continuous_zero_unprotected_held"] is False
    assert receipt1["continuous_invariant_breach_observed"] is True
    assert receipt1["peak_unprotected_shares"] == 1
    assert receipt1["positive_unprotected_samples_count"] == 6
    assert receipt1["unknown_interval_count"] == 0
    # C1-a & C2-b honest labeling
    assert (
        receipt1["checks"]["C1"]["details"]["pre_handover_1945_2000_status"]
        == "UNVERIFIED_NOT_INFERRED_FROM_OVERNIGHT_ROWS"
    )
    assert receipt1["checks"]["C2"]["details"]["exhaustive_order_book_certified"] is False
    assert receipt1["sessions_observed"] == ["AFTER_HOURS", "OVERNIGHT"]
    assert receipt1["overnight_handover_observed"] is True
    assert receipt1["max_gap_secs_overall"] == pytest.approx(15.0)
    assert receipt1["max_scanner_gap_secs"] == pytest.approx(15.0)
    assert receipt1["max_unknown_origin_gap_secs"] == 0.0
    assert receipt1["gap_episodes_count"] == 1
    ep = receipt1["gap_episodes"][0]
    assert ep["origin_class"] == "SCANNER"
    assert ep["origin"] == "TREND_ALIGNED_LONG"
    assert ep["entry_authority"] == "AUTONOMOUS"
    assert ep["reasons_observed"] == ["PRICE_OUTSIDE_SESSION", "DATA_STALE"]
    assert ep["still_open"] is False
    assert [t["transition"] for t in transitions1] == ["OPEN", "REASON_CHANGE", "CLOSE"]
    for cid in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "R13"):
        assert receipt1["checks"][cid]["status"] == "PASS", f"{cid}: {receipt1['checks'][cid]}"

    # Deterministic SHA-256 across repeated runs & compatible with LIVE_E2E_STAGE_MANIFEST Evidence
    assert receipt1["receipt_sha256"] == receipt2["receipt_sha256"]
    assert receipt1["receipt_sha256"] == canonical_receipt_sha256(receipt1)
    receipt_path = tmp_path / "observation_receipt.json"
    file_sha = write_receipt_atomic(receipt_path, receipt1)
    ev = build_stage_manifest_evidence(receipt_path)
    assert ev.kind == "artifact"
    assert ev.sha256 == file_sha
    # Checked-out LIVE_E2E_STAGE_MANIFEST.json keeps protection.passed == False
    manifest_doc = json.loads(Path("LIVE_E2E_STAGE_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest_doc["exit_checklist"][3]["passed"] is False
    assert receipt1["stage_manifest_protection_gate_passed"] is False
    assert receipt1["checks"]["C4"]["details"]["proves_exit_capability"] is False
    # Validate Evidence pointer schema compatibility in-memory without mutating disk manifest
    manifest_doc["exit_checklist"][3]["passed"] = True
    manifest_doc["exit_checklist"][3]["evidence"] = [ev.model_dump()]
    validated = LiveE2EStageManifest.model_validate(manifest_doc)
    assert validated.exit_checklist[3].evidence[0].sha256 == file_sha


def test_frozen_mtime_and_stuck_generated_at_fails_closed_even_with_zero_unprotected() -> None:
    frozen_gen = _BASE_TS
    frozen_mtime = 1_700_000_000_000_000_000
    samples = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(generated_at=frozen_gen, session="OVERNIGHT", rows=[]),
            mtime_ns=frozen_mtime,
        )
        for i in range(6)
    ]
    receipt, _ = evaluate_samples(samples, interval_sec=2.5, max_stale_secs=10.0)
    assert receipt["verdict"] == "FAIL"
    assert receipt["checks"]["C2"]["status"] == "FAIL"
    assert "COVERAGE_FILE_FROZEN" in receipt["checks"]["C2"]["reasons"]
    assert receipt["freshness"]["frozen_detected"] is True


def test_mid_window_frozen_coverage_exceeding_max_stale_fails_closed() -> None:
    # Advances at t=0 and t=2.5, then freezes from t=2.5 through t=15.0 (12.5s > 10.0s max_stale)
    samples: list[dict[str, Any]] = []
    for i in range(7):
        t = i * 2.5
        gen_t = t if i <= 1 else 2.5
        mtime = int(1_700_000_000_000_000_000 + gen_t * 1e9)
        samples.append(
            _make_sample(
                i,
                offset_secs=t,
                coverage=_make_coverage(
                    generated_at=_BASE_TS + timedelta(seconds=gen_t),
                    session="OVERNIGHT",
                    rows=[],
                ),
                mtime_ns=mtime,
            )
        )
    receipt, _ = evaluate_samples(samples, interval_sec=2.5, max_stale_secs=10.0)
    assert receipt["verdict"] == "FAIL"
    assert receipt["checks"]["C2"]["status"] == "FAIL"
    assert "COVERAGE_FILE_FROZEN" in receipt["checks"]["C2"]["reasons"]


def test_incomplete_audit_and_accounts_not_read_and_corrupt_sample_fail_closed() -> None:
    ts0 = _BASE_TS
    ts1 = _BASE_TS + timedelta(seconds=2.5)
    # Case 1: complete=False
    s_incomplete = [
        _make_sample(0, offset_secs=0.0, coverage=_make_coverage(generated_at=ts0, complete=True)),
        _make_sample(1, offset_secs=2.5, coverage=_make_coverage(generated_at=ts1, complete=False)),
    ]
    r1, _ = evaluate_samples(s_incomplete)
    assert r1["verdict"] == "FAIL"
    assert r1["checks"]["C2"]["status"] == "FAIL"
    assert "COVERAGE_INCOMPLETE" in r1["checks"]["C2"]["reasons"]

    # Case 2: non-empty accounts_not_read
    s_unread = [
        _make_sample(0, offset_secs=0.0, coverage=_make_coverage(generated_at=ts0)),
        _make_sample(
            1,
            offset_secs=2.5,
            coverage=_make_coverage(generated_at=ts1, accounts_not_read=["ALPACA_LIVE1"]),
        ),
    ]
    r2, _ = evaluate_samples(s_unread)
    assert r2["verdict"] == "FAIL"
    assert r2["checks"]["C2"]["status"] == "FAIL"
    assert "ACCOUNTS_NOT_READ" in r2["checks"]["C2"]["reasons"]

    # Case 3: unreadable/corrupt JSON sample fails closed AND does not close an active gap
    gap_row = _make_row(
        synthetically_supervised_shares=0,
        unprotected_shares_count=1,
        mode="UNPROTECTED:DATA_STALE",
        unprotected_reason="DATA_STALE",
    )
    clean_row = _make_row()
    s_corrupt = [
        _make_sample(0, offset_secs=0.0, coverage=_make_coverage(generated_at=ts0, rows=[gap_row])),
        _make_sample(
            1,
            offset_secs=30.0,
            coverage=None,
            coverage_read_ok=False,
            coverage_error="JSONDecodeError: truncated",
        ),
        _make_sample(
            2,
            offset_secs=65.0,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=64.5), rows=[clean_row]
            ),
        ),
    ]
    r3, _ = evaluate_samples(s_corrupt, max_stale_secs=100.0)
    assert r3["checks"]["C2"]["status"] == "FAIL"
    assert "COVERAGE_READ_ERROR" in r3["checks"]["C2"]["reasons"]
    assert r3["max_gap_secs_overall"] == pytest.approx(65.0)
    assert r3["checks"]["C3"]["status"] == "FAIL"


def test_c3_scanner_gap_bound_60s_pass_vs_over_60s_fail_and_unknown_origin_fail_closed() -> None:
    scanner_map = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    owner_map = {"NVDA": {"origin": "OWNER_MANUAL_ENTRY", "entry_authority": "OWNER_LINEAGE"}}

    # Exactly 60.0s scanner gap -> PASS
    r_exact, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=60.0),
        origin_map=scanner_map,
    )
    assert r_exact["checks"]["C3"]["status"] == "PASS"
    assert r_exact["max_scanner_gap_secs"] == pytest.approx(60.0)

    # 62.5s scanner gap -> FAIL C3
    r_over, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=62.5),
        origin_map=scanner_map,
    )
    assert r_over["verdict"] == "FAIL"
    assert r_over["checks"]["C3"]["status"] == "FAIL"
    assert "SCANNER_GAP_EXCEEDS_60S" in r_over["checks"]["C3"]["reasons"]
    assert r_over["max_scanner_gap_secs"] == pytest.approx(62.5)

    # 62.5s UNKNOWN_ORIGIN gap (no DB, no origin map, no status active_positions) -> FAIL CLOSED C3!
    r_unknown, _ = evaluate_samples(_build_happy_handover_samples(gap_duration_secs=62.5))
    assert r_unknown["verdict"] == "FAIL"
    assert r_unknown["checks"]["C3"]["status"] == "FAIL"
    assert "UNKNOWN_ORIGIN_GAP_EXCEEDS_60S" in r_unknown["checks"]["C3"]["reasons"]
    assert r_unknown["max_unknown_origin_gap_secs"] == pytest.approx(62.5)

    # 62.5s adopted- / OWNER_ADOPTED gap MUST be treated as UNKNOWN_ORIGIN (C3-lineage) -> FAIL C3!
    r_adopted_over, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=62.5, cid="adopted-alpaca_live1-nvda-999"),
        origin_map={
            "NVDA": {
                "origin": "ADOPTED_EXTERNAL_POSITION",
                "entry_authority": "OWNER_ADOPTED",
                "adopted_external": True,
            }
        },
    )
    assert r_adopted_over["verdict"] == "FAIL"
    assert r_adopted_over["checks"]["C3"]["status"] == "FAIL"
    assert "UNKNOWN_ORIGIN_GAP_EXCEEDS_60S" in r_adopted_over["checks"]["C3"]["reasons"]
    assert r_adopted_over["gap_episodes"][0]["origin_class"] == "UNKNOWN_ORIGIN"

    # 62.5s verified non-adopted OWNER_LINEAGE gap: flagged overall, C3 scanner is 0.0
    r_owner, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=62.5),
        origin_map=owner_map,
    )
    assert r_owner["max_gap_secs_overall"] == pytest.approx(62.5)
    assert len(r_owner["overall_gaps_exceeding_bound"]) == 1
    assert r_owner["max_scanner_gap_secs"] == 0.0
    assert r_owner["checks"]["C3"]["status"] == "PASS"
    # C1 still fails because overnight eligibility did not clear within 60s
    assert r_owner["checks"]["C1"]["status"] == "FAIL"


def test_c1_masking_trap_data_stale_or_price_outside_session_never_clearing_fails_closed() -> None:
    # Absence of OVERNIGHT_ELIGIBILITY_UNVERIFIED / ASSET_NOT_OVERNIGHT_TRADABLE MUST NOT pass C1
    # while DATA_STALE / PRICE_OUTSIDE_SESSION / NO_CONFIRMED_PRICE remains showing!
    reasons_seq = [
        "PRICE_OUTSIDE_SESSION",
        "DATA_STALE",
        "NO_CONFIRMED_PRICE",
        "DATA_STALE",
        "DATA_STALE",
    ]
    samples: list[dict[str, Any]] = []
    for idx, reason in enumerate(reasons_seq):
        t = idx * 2.5
        ts = _BASE_TS + timedelta(seconds=t)
        row = _make_row(
            natively_protected_shares=0,
            synthetically_supervised_shares=0,
            unprotected_shares_count=1,
            mode=f"UNPROTECTED:{reason}",
            unprotected_reason=reason,
        )
        samples.append(
            _make_sample(
                idx,
                offset_secs=t,
                coverage=_make_coverage(generated_at=ts, session="OVERNIGHT", rows=[row]),
            )
        )
    receipt, _ = evaluate_samples(samples)
    assert receipt["verdict"] == "FAIL"
    assert receipt["checks"]["C1"]["status"] == "FAIL"
    assert "ELIGIBILITY_MASKED_REASON_NEVER_CLEARED" in receipt["checks"]["C1"]["reasons"]
    sym_info = receipt["checks"]["C1"]["details"]["symbols"]["ALPACA_LIVE1:NVDA"]
    assert sym_info["cleared_in_overnight"] is False
    assert set(sym_info["masking_reasons_seen"]) == {
        "DATA_STALE",
        "NO_CONFIRMED_PRICE",
        "PRICE_OUTSIDE_SESSION",
    }


def test_c4_and_r13_violations_fail_closed() -> None:
    # 1. natively_protected_shares > 0 in OVERNIGHT
    s_native = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                rows=[
                    _make_row(
                        natively_protected_shares=1,
                        synthetically_supervised_shares=0,
                        mode="NATIVE_BROKER_STOP",
                    )
                ],
            ),
        )
        for i in range(3)
    ]
    r_native, _ = evaluate_samples(s_native)
    assert r_native["verdict"] == "FAIL"
    assert r_native["checks"]["C4"]["status"] == "FAIL"
    assert "OVERNIGHT_NATIVE_SHARES_NONZERO" in r_native["checks"]["C4"]["reasons"]
    assert "OVERNIGHT_ROW_MODE_NOT_SYNTHETIC" in r_native["checks"]["C4"]["reasons"]

    # 2. Wrong mode in OVERNIGHT even with native=0
    s_mode = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                rows=[
                    _make_row(
                        natively_protected_shares=0,
                        synthetically_supervised_shares=1,
                        mode="NATIVE_PARTIAL",
                    )
                ],
            ),
        )
        for i in range(3)
    ]
    r_mode, _ = evaluate_samples(s_mode)
    assert r_mode["verdict"] == "FAIL"
    assert r_mode["checks"]["C4"]["status"] == "FAIL"
    assert "OVERNIGHT_ROW_MODE_NOT_SYNTHETIC" in r_mode["checks"]["C4"]["reasons"]

    # 3. Nonzero fractional_unprotected_qty (R13)
    s_frac = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                fractional_unprotected_qty="0.25",
                rows=[_make_row(fractional_unprotected_qty="0.25")],
            ),
        )
        for i in range(3)
    ]
    r_frac, _ = evaluate_samples(s_frac)
    assert r_frac["verdict"] == "FAIL"
    assert r_frac["checks"]["R13"]["status"] == "FAIL"
    assert r_frac["checks"]["C4"]["status"] == "FAIL"
    assert "NONZERO_FRACTIONAL_UNPROTECTED_QTY" in r_frac["checks"]["R13"]["reasons"]


@pytest.mark.parametrize(
    "fault_code",
    [
        "EXIT_REFUSED_HTTP_403",
        "EXIT_BLOCKED_NO_QTY_AVAILABLE",
        "EXIT_LADDER_EXHAUSTED",
    ],
)
def test_c7_forbidden_exit_faults_fail_closed(fault_code: str) -> None:
    samples = _build_happy_handover_samples(gap_duration_secs=5.0)
    samples[-1]["status"]["protection_faults"] = {
        "NVDA": {
            "code": fault_code,
            "consecutive": 1,
            "alert": fault_code == "EXIT_LADDER_EXHAUSTED",
        }
    }
    receipt, _ = evaluate_samples(
        samples,
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
    )
    assert receipt["verdict"] == "FAIL"
    assert receipt["checks"]["C7"]["status"] == "FAIL"
    assert fault_code in receipt["checks"]["C7"]["reasons"]
    assert receipt["checks"]["C6"]["status"] == "FAIL"


def test_c5_c6_c8_status_faults_and_cross_session_repeg_telemetry(tmp_path: Path) -> None:
    scanner_map = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}

    # C5: unexpected stop replace at handover when position size unchanged & untriggered
    s_c5 = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_c5[3]["status"]["stop_coverage"]["last_actions"] = ["ALPACA_LIVE1:NVDA:STOP_REPRICED"]
    r_c5, _ = evaluate_samples(s_c5, origin_map=scanner_map)
    assert r_c5["verdict"] == "FAIL"
    assert r_c5["checks"]["C5"]["status"] == "FAIL"
    assert "UNEXPECTED_STOP_MUTATION_AT_HANDOVER" in r_c5["checks"]["C5"]["reasons"]

    # C5: reconcile_faults > 0
    s_c5f = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_c5f[3]["status"]["stop_coverage"]["reconcile_faults"] = 2
    r_c5f, _ = evaluate_samples(s_c5f, origin_map=scanner_map)
    assert r_c5f["checks"]["C5"]["status"] == "FAIL"
    assert "STOP_COVERAGE_RECONCILE_FAULT" in r_c5f["checks"]["C5"]["reasons"]

    # C6: persistent entry_hold after gap closed
    s_c6_hold = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_c6_hold[-1]["status"]["entry_hold"] = {
        "held": True,
        "cause": "PROTECTION_GAP",
        "since_utc": _BASE_TS.isoformat(),
        "positions": [],
        "holds_total": 1,
    }
    r_c6_hold, _ = evaluate_samples(s_c6_hold, origin_map=scanner_map)
    assert r_c6_hold["verdict"] == "FAIL"
    assert r_c6_hold["checks"]["C6"]["status"] == "FAIL"
    assert "PERSISTENT_ENTRY_HOLD_NOT_CLEARED" in r_c6_hold["checks"]["C6"]["reasons"]

    # C6: persistent data_stale_symbols at window end
    s_c6_stale = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_c6_stale[-1]["status"]["data_plane"]["data_stale_symbols"] = ["NVDA"]
    r_c6_stale, _ = evaluate_samples(s_c6_stale, origin_map=scanner_map)
    assert r_c6_stale["verdict"] == "FAIL"
    assert r_c6_stale["checks"]["C6"]["status"] == "FAIL"
    assert "DATA_STALE_SYMBOLS_NON_EMPTY" in r_c6_stale["checks"]["C6"]["reasons"]

    # C8 + C7 trigger-to-accepted: clean CROSS_SESSION_AFTER_HOURS_TO_OVERNIGHT re-peg + DuckDB G2
    trig_ts = (_BASE_TS + timedelta(seconds=10.0)).isoformat()
    exit_ts = (_BASE_TS + timedelta(seconds=11.8)).isoformat()
    db_path = _create_decisions_duckdb(
        tmp_path / "live_events.duckdb",
        [
            (
                "noesis-scanner-nvda-001",
                "NVDA",
                "LONG",
                "TREND_ALIGNED_LONG",
                "AUTONOMOUS",
                False,
                None,
            )
        ],
        supervised_stops=[(trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED")],
        wire_orders=[
            (
                exit_ts,
                "ALPACA_LIVE1",
                "ord-exit-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
            )
        ],
    )
    s_c8 = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_c8[1]["coverage"]["share_protection_table"][0]["exit_in_flight"] = True
    s_c8[3]["status"]["active_positions"] = [
        {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "client_order_id": "noesis-scanner-nvda-001",
            "entry_origin": "TREND_ALIGNED_LONG",
            "entry_authority": "AUTONOMOUS",
            "exit_triggered": True,
            "exit_repeg_count": 1,
            "last_exit_repeg_reason": CROSS_SESSION_AH_TO_ON_REASON,
        }
    ]
    r_c8, _ = evaluate_samples(s_c8, decisions_db_paths=(db_path,))
    assert r_c8["verdict"] == "PASS"
    assert r_c8["checks"]["C8"]["details"]["cross_session_repeg_observed"] is True
    assert r_c8["checks"]["C8"]["details"]["cross_session_repeg_events"][0]["repeg_reason"] == (
        CROSS_SESSION_AH_TO_ON_REASON
    )
    trig_events = r_c8["checks"]["C7"]["details"]["trigger_to_accepted_events"]
    assert any(ev["trigger_to_accepted_secs"] == pytest.approx(1.8) for ev in trig_events)


def test_run_observation_window_jsonl_replay_and_cli_no_sleeps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cov_path = tmp_path / "lossless_coverage_manifest.json"
    st_path = tmp_path / "paper_farm_execution_status.json"
    out_jsonl = tmp_path / "gap_history.jsonl"
    receipt_path = tmp_path / "receipt.json"
    db_path = _create_decisions_duckdb(
        tmp_path / "paper_lane_live1.duckdb",
        [
            (
                "noesis-scanner-nvda-001",
                "NVDA",
                "LONG",
                "TREND_ALIGNED_LONG",
                "AUTONOMOUS",
                False,
                None,
            )
        ],
    )

    sim_clock = [0.0]

    def _write_tick(t: float) -> None:
        ts = _BASE_TS + timedelta(seconds=t)
        if t < 2.5:
            sess = "AFTER_HOURS"
            row = _make_row()
            hold = {
                "held": False,
                "cause": None,
                "since_utc": None,
                "positions": [],
                "holds_total": 0,
            }
        elif t < 7.5:
            sess = "OVERNIGHT"
            row = _make_row(
                synthetically_supervised_shares=0,
                unprotected_shares_count=1,
                mode="UNPROTECTED:PRICE_OUTSIDE_SESSION",
                unprotected_reason="PRICE_OUTSIDE_SESSION",
            )
            hold = {
                "held": True,
                "cause": "PROTECTION_GAP",
                "since_utc": ts.isoformat(),
                "positions": ["ALPACA_LIVE1:NVDA"],
                "holds_total": 1,
            }
        else:
            sess = "OVERNIGHT"
            row = _make_row()
            hold = {
                "held": False,
                "cause": None,
                "since_utc": None,
                "positions": [],
                "holds_total": 1,
            }
        cov_doc = _make_coverage(
            generated_at=ts,
            session=sess,
            rows=[row],
            entry_hold=hold,
            entry_hold_positions=hold["positions"],
        )
        st_doc = _make_status(generated_at=ts, session=sess, entry_hold=hold)
        cov_path.write_text(json.dumps(cov_doc), encoding="utf-8")
        st_path.write_text(json.dumps(st_doc), encoding="utf-8")
        # Ensure mtime advances deterministically on fast filesystems
        mtime_ns = int(1_700_000_000_000_000_000 + t * 1_000_000_000)
        import os

        os.utime(cov_path, ns=(mtime_ns, mtime_ns))
        os.utime(st_path, ns=(mtime_ns, mtime_ns))

    _write_tick(0.0)

    def _fake_wait(secs: float) -> None:
        sim_clock[0] += secs
        _write_tick(sim_clock[0])

    config = SamplerConfig(
        coverage_path=cov_path,
        status_path=st_path,
        decisions_db_paths=(db_path,),
        enable_offline_duckdb_copy=True,
        out_jsonl=out_jsonl,
        receipt_path=receipt_path,
        interval_sec=2.5,
        max_samples=5,
    )
    receipt = run_observation_window(
        config,
        clock_utc=lambda: _BASE_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 500.0 + sim_clock[0],
        wait_fn=_fake_wait,
    )
    assert receipt["verdict"] == "PASS"
    assert receipt["sample_count"] == 5
    assert receipt["max_scanner_gap_secs"] == pytest.approx(5.0)
    assert receipt_path.is_file()
    assert out_jsonl.is_file()

    # Verify JSONL has both sample and gap_transition records
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert sum(1 for rec in lines if rec["record_type"] == "sample") == 5
    assert [rec["transition"] for rec in lines if rec["record_type"] == "gap_transition"] == [
        "OPEN",
        "CLOSE",
    ]

    # Offline JSONL replay produces identical deterministic receipt_sha256!
    replay_receipt, _ = evaluate_jsonl_trace(
        out_jsonl,
        interval_sec=2.5,
        decisions_db_paths=(db_path,),
    )
    assert replay_receipt["receipt_sha256"] == receipt["receipt_sha256"]

    # CLI offline replay returns exit code 0 and prints summary JSON
    replay_out = tmp_path / "replay_receipt.json"
    exit_code = main(
        [
            "--replay-jsonl",
            str(out_jsonl),
            "--decisions-db-path",
            str(db_path),
            "--receipt-path",
            str(replay_out),
            "--require-overnight-window",
        ]
    )
    assert exit_code == 0
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["verdict"] == "PASS"
    assert cli_summary["receipt_sha256"] == receipt["receipt_sha256"]


def test_sampler_config_rejects_interval_above_5s_and_origin_classifier() -> None:
    with pytest.raises(ValueError, match="interval_sec"):
        SamplerConfig(interval_sec=5.5).validate()
    with pytest.raises(ValueError, match="interval_sec"):
        SamplerConfig(interval_sec=0.0).validate()

    assert classify_origin_attribution(entry_authority="AUTONOMOUS")["origin_class"] == "SCANNER"
    assert (
        classify_origin_attribution(origin="TREND_ALIGNED_LONG_REENTRY")["origin_class"]
        == "SCANNER"
    )
    assert (
        classify_origin_attribution(entry_authority="OWNER_LINEAGE")["origin_class"]
        == "OWNER_LINEAGE"
    )
    assert (
        classify_origin_attribution(entry_authority="OPERATOR_CONFIRMED")["origin_class"]
        == "OPERATOR_CONFIRMED"
    )
    assert classify_origin_attribution()["origin_class"] == "UNKNOWN_ORIGIN"


def test_c3a_brief_positive_unprotected_breach_and_unsampled_unknown_intervals() -> None:
    scanner_map = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}

    # Part A: Brief 5.0s positive unprotected_shares_count=2 (<= 60s retrospective pass,
    # MUST still breach continuous_zero_unprotected_held and preserve every positive sample).
    brief_samples: list[dict[str, Any]] = []
    for idx, t in enumerate((0.0, 2.5, 5.0, 7.5, 10.0)):
        ts = _BASE_TS + timedelta(seconds=t)
        in_gap = t in (2.5, 5.0)
        row = _make_row(
            whole_shares=2,
            resting_stop_shares=2,
            natively_protected_shares=0,
            synthetically_supervised_shares=0 if in_gap else 2,
            unprotected_shares_count=2 if in_gap else 0,
            mode="UNPROTECTED:DATA_STALE" if in_gap else "SYNTHETIC_TICK_SUPERVISED",
            unprotected_reason="DATA_STALE" if in_gap else None,
        )
        hold = {
            "held": in_gap,
            "cause": "PROTECTION_GAP" if in_gap else None,
            "since_utc": (_BASE_TS + timedelta(seconds=2.5)).isoformat() if in_gap else None,
            "positions": ["ALPACA_LIVE1:NVDA"] if in_gap else [],
            "holds_total": 1 if t >= 2.5 else 0,
        }
        brief_samples.append(
            _make_sample(
                idx,
                offset_secs=t,
                coverage=_make_coverage(
                    generated_at=ts,
                    session="OVERNIGHT",
                    rows=[row],
                    entry_hold=hold,
                    entry_hold_positions=hold["positions"],
                ),
                status=_make_status(
                    generated_at=ts,
                    session="OVERNIGHT",
                    entry_hold=hold,
                    active_positions=[{"account": "ALPACA_LIVE1", "symbol": "NVDA", "qty": 2.0}],
                ),
            )
        )
    r_brief, _ = evaluate_samples(brief_samples, interval_sec=2.5, origin_map=scanner_map)
    assert r_brief["sufficiency_status"] == SUFFICIENCY_STATUS
    assert r_brief["retrospective_scanner_gap_le_60s"] is True
    assert r_brief["checks"]["C3"]["status"] == "PASS"
    assert r_brief["continuous_zero_unprotected_held"] is False
    assert r_brief["continuous_invariant_breach_observed"] is True
    assert r_brief["peak_unprotected_shares"] == 2
    assert r_brief["positive_unprotected_samples_count"] == 2
    assert [s["sample_index"] for s in r_brief["positive_unprotected_samples"]] == [1, 2]
    assert r_brief["gap_episodes"][0]["duration_secs"] == pytest.approx(5.0)
    assert r_brief["gap_episodes"][0]["distinct_complete_sample_upper_bound_secs"] == (
        pytest.approx(7.5)
    )
    assert r_brief["gap_episodes"][0]["interval_status"] == "bounded_by_complete_samples"
    assert r_brief["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is True

    # Part B: Unsampled 8.0s (> 5s) gap between polls even with all sampled counts == 0
    # MUST be marked unknown and prevent continuous_zero_unprotected_held from claiming True.
    unsampled_samples = [
        _make_sample(
            idx,
            offset_secs=t,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=t),
                session="OVERNIGHT",
                rows=[_make_row()],
            ),
        )
        for idx, t in enumerate((0.0, 2.5, 10.5, 13.0))
    ]
    r_unk, _ = evaluate_samples(
        unsampled_samples,
        interval_sec=2.5,
        max_stale_secs=15.0,
        origin_map=scanner_map,
    )
    assert r_unk["unknown_interval_count"] == 1
    assert r_unk["unknown_intervals"][0]["status"] == "unknown"
    assert r_unk["unknown_intervals"][0]["reason"] == "UNSAMPLED_POLL_GAP"
    assert r_unk["unknown_intervals"][0]["duration_secs"] == pytest.approx(8.0)
    assert r_unk["continuous_zero_unprotected_held"] is False
    assert r_unk["continuous_invariant_breach_observed"] is False


def test_fable_item218_caveats_empty_book_c4_guard_and_c1a_pre_handover() -> None:
    # 1. Empty OVERNIGHT book is explicitly distinguished as NOT_EXERCISED_EMPTY_BOOK
    empty_samples = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                rows=[],
            ),
        )
        for i in range(3)
    ]
    r_empty, _ = evaluate_samples(empty_samples)
    assert r_empty["verdict"] == "PASS"
    assert r_empty["empty_book"] is True
    assert r_empty["overnight_supervision_state"] == "NOT_EXERCISED_EMPTY_BOOK"
    assert r_empty["checks"]["C4"]["details"]["empty_book"] is True
    assert r_empty["continuous_zero_unprotected_held"] is True

    # 2. C4-guard: synthetically credited whole shares with unfilled guard parent (qty=0) FAILS C4
    unfilled_samples = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                rows=[_make_row(whole_shares=2, synthetically_supervised_shares=2)],
            ),
            status=_make_status(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                active_positions=[{"account": "ALPACA_LIVE1", "symbol": "NVDA", "qty": 0.0}],
            ),
        )
        for i in range(3)
    ]
    r_unfilled, _ = evaluate_samples(unfilled_samples)
    assert r_unfilled["verdict"] == "FAIL"
    assert r_unfilled["checks"]["C4"]["status"] == "FAIL"
    assert "C4_GUARD_QTY_MISMATCH_OR_UNFILLED_PARENT" in r_unfilled["checks"]["C4"]["reasons"]
    assert len(r_unfilled["checks"]["C4"]["details"]["guard_qty_mismatches"]) == 3

    # 3. C1-a: separate timestamped 19:45-20:00 pre-handover evidence vs unverified fractional-only
    pre_read = {
        "ALPACA_LIVE1:NVDA": {
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    r_pre, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=5.0),
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
        pre_handover_eligibility=pre_read,
    )
    assert (
        r_pre["checks"]["C1"]["details"]["pre_handover_1945_2000_status"]
        == "VERIFIED_SEPARATE_PRE_HANDOVER_READ"
    )

    # Fractional-only overnight row with null reason is flagged unverified & fails R13/C4
    frac_only = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                fractional_unprotected_qty="0.5",
                rows=[
                    _make_row(
                        whole_shares=0,
                        resting_stop_shares=0,
                        natively_protected_shares=0,
                        synthetically_supervised_shares=0,
                        unprotected_shares_count=0,
                        fractional_unprotected_qty="0.5",
                        mode="UNPROTECTED:FRACTIONAL_ONLY",
                        unprotected_reason=None,
                    )
                ],
            ),
        )
        for i in range(2)
    ]
    r_frac_only, _ = evaluate_samples(frac_only)
    assert r_frac_only["verdict"] == "FAIL"
    assert len(r_frac_only["checks"]["C1"]["details"]["fractional_only_rows_unverified"]) == 2
    assert r_frac_only["checks"]["R13"]["status"] == "FAIL"

    # 4. C3-lineage + C8-a + empty-sample sufficiency status
    r_empty_0, _ = evaluate_samples([])
    assert r_empty_0["sufficiency_status"] == SUFFICIENCY_STATUS
    assert "C2-b" in r_empty_0["refutation_caveats"]
    assert "C8-a" in r_empty_0["refutation_caveats"]
    assert "S1-zero" in r_empty_0["refutation_caveats"]

    # Adopted external gap episode surfaces C3-lineage caveat
    adopted_samples = _build_happy_handover_samples(
        gap_duration_secs=5.0, cid="adopted-alpaca_live1-nvda-123"
    )
    r_adopted, _ = evaluate_samples(
        adopted_samples,
        origin_map={
            "NVDA": {
                "origin": "OWNER_ADOPTED",
                "entry_authority": "OWNER_LINEAGE",
                "adopted_external": True,
            }
        },
    )
    assert (
        r_adopted["gap_episodes"][0]["c3_lineage_caveat"]
        == "ADOPTED_EXTERNAL_MAY_MASK_RESTARTED_SCANNER_PARENT"
    )
    assert r_adopted["gap_episodes"][0]["origin_class"] == "UNKNOWN_ORIGIN"


def test_duckdb_copy_only_never_opens_original_path_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_dir = tmp_path / "live_manifests"
    live_dir.mkdir(parents=True)
    db_path = _create_decisions_duckdb(
        live_dir / "paper_lane_live1.duckdb",
        [
            (
                "noesis-scanner-nvda-001",
                "NVDA",
                "LONG",
                "TREND_ALIGNED_LONG",
                "AUTONOMOUS",
                False,
                None,
            )
        ],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=10.0)).isoformat(),
                "ALPACA_LIVE1",
                "ord-exit-copy-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
            )
        ],
    )
    sha_before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    connected_paths: list[Path] = []
    real_connect = duckdb.connect

    def _spy_connect(database: Any = ":memory:", *args: Any, **kwargs: Any) -> Any:
        if isinstance(database, (str, Path)) and str(database) != ":memory:":
            connected_paths.append(Path(database).resolve())
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", _spy_connect)

    by_cid, _, sources = load_origin_attribution_from_duckdb((db_path,))
    assert by_cid["noesis-scanner-nvda-001"]["origin_class"] == "SCANNER"
    assert sources[0]["opened_via_temp_copy"] is True

    receipt, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=5.0),
        decisions_db_paths=(db_path,),
    )
    assert receipt["duckdb_copy_only_enforced"] is DUCKDB_COPY_ONLY_SAFETY is True
    assert receipt["origin_sources"]["duckdb_copy_only_enforced"] is True
    assert len(receipt["checks"]["C7"]["details"]["wire_exit_orders_observed"]) == 1
    assert receipt["checks"]["C7"]["details"]["wire_exit_orders_observed"][0][
        "opened_via_temp_copy"
    ]

    assert len(connected_paths) >= 2
    for opened in connected_paths:
        assert opened != db_path.resolve(), f"Opened live DuckDB in place: {opened}"
        assert opened.parent != db_path.parent.resolve(), (
            f"Opened DuckDB inside live manifest directory: {opened}"
        )
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == sha_before


def test_file_identity_verification_live_vs_paper_fails_closed() -> None:
    # Paper manifest evaluated against default expected_environment="LIVE" -> FAIL CLOSED
    paper_samples = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                environment="PAPER",
                paper_only=True,
                rows=[],
            ),
            status=_make_status(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                paper_only=True,
            ),
        )
        for i in range(3)
    ]
    r_mismatch, _ = evaluate_samples(paper_samples, expected_environment="LIVE")
    assert r_mismatch["verdict"] == "FAIL"
    assert r_mismatch["file_identity"]["ok"] is False
    assert "FILE_IDENTITY_MISMATCH" in r_mismatch["checks"]["C2"]["reasons"]
    assert "FILE_IDENTITY_ENVIRONMENT_MISMATCH" in r_mismatch["checks"]["C4"]["reasons"]

    # Same paper manifest evaluated explicitly with expected_environment="PAPER" -> PASS
    r_paper_ok, _ = evaluate_samples(paper_samples, expected_environment="PAPER")
    assert r_paper_ok["verdict"] == "PASS"
    assert r_paper_ok["file_identity"]["ok"] is True
    assert r_paper_ok["file_identity"]["expected_environment"] == "PAPER"

    # LIVE coverage with status paper_only=True -> FAIL CLOSED
    mixed_samples = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                environment="LIVE",
                paper_only=False,
                rows=[],
            ),
            status=_make_status(
                generated_at=_BASE_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                paper_only=True,
            ),
        )
        for i in range(3)
    ]
    r_mixed, _ = evaluate_samples(mixed_samples, expected_environment="LIVE")
    assert r_mixed["verdict"] == "FAIL"
    assert r_mixed["file_identity"]["ok"] is False
    assert any(
        v["code"] == "STATUS_FILE_IDENTITY_PAPER_ONLY_MISMATCH"
        for v in r_mixed["file_identity"]["violations"]
    )


def test_verified_section8_c2_over_5s_c7_rising_refusal_and_exhausted_flat_c8_followup() -> None:
    # 1. C2: healthy unchanged manifest spanning 7.5s (>5s, <=10s max_stale) with duplicate polls
    # MUST NOT false-fail C2, and must deduplicate distinct generated_at_utc counts cleanly.
    c2_samples = [
        _make_sample(
            0,
            offset_secs=0.0,
            coverage=_make_coverage(generated_at=_BASE_TS, session="OVERNIGHT", rows=[]),
            mtime_ns=1_700_000_000_000_000_000,
        ),
        _make_sample(
            1,
            offset_secs=2.5,
            coverage=_make_coverage(generated_at=_BASE_TS, session="OVERNIGHT", rows=[]),
            mtime_ns=1_700_000_000_000_000_000,
        ),
        _make_sample(
            2,
            offset_secs=5.0,
            coverage=_make_coverage(generated_at=_BASE_TS, session="OVERNIGHT", rows=[]),
            mtime_ns=1_700_000_000_000_000_000,
        ),
        _make_sample(
            3,
            offset_secs=7.5,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=7.0), session="OVERNIGHT", rows=[]
            ),
            mtime_ns=1_700_000_007_000_000_000,
        ),
    ]
    r_c2, _ = evaluate_samples(c2_samples, interval_sec=2.5, max_stale_secs=10.0)
    assert r_c2["checks"]["C2"]["status"] == "PASS"
    assert r_c2["checks"]["C2"]["details"]["distinct_generated_at_count"] == 2
    assert r_c2["checks"]["C2"]["details"]["duplicate_generated_at_polls_skipped"] == 2
    assert r_c2["unknown_interval_count"] == 0

    # 2. C3: NO_GUARD is separated into non_w1_gap_reasons_observed
    no_guard_samples = [
        _make_sample(
            0,
            offset_secs=0.0,
            coverage=_make_coverage(
                generated_at=_BASE_TS,
                session="OVERNIGHT",
                rows=[
                    _make_row(
                        synthetically_supervised_shares=0,
                        unprotected_shares_count=1,
                        mode="UNPROTECTED:NO_GUARD",
                        unprotected_reason="NO_GUARD",
                        guard_client_order_id=None,
                    )
                ],
            ),
        ),
        _make_sample(
            1,
            offset_secs=5.0,
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=5.0),
                session="OVERNIGHT",
                rows=[_make_row()],
            ),
        ),
    ]
    r_ng, _ = evaluate_samples(no_guard_samples)
    assert "NO_GUARD" in r_ng["checks"]["C3"]["details"]["non_w1_gap_reasons_observed"]

    # 3. C7: rising consecutive under EXIT_REFUSED_HTTP_422 FAILS C7 even without EXHAUSTED;
    # and EXIT_LADDER_EXHAUSTED on a flat book records position_flat_when_exhausted=True.
    s_ref = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_ref[2]["status"]["protection_faults"] = {
        "NVDA": {"code": "EXIT_REFUSED_HTTP_422", "consecutive": 1, "alert": False}
    }
    s_ref[3]["status"]["protection_faults"] = {
        "NVDA": {"code": "EXIT_REFUSED_HTTP_422", "consecutive": 3, "alert": True}
    }
    r_ref, _ = evaluate_samples(
        s_ref,
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
    )
    assert r_ref["checks"]["C7"]["status"] == "FAIL"
    assert "EXIT_REFUSED_CONSECUTIVE_RISING" in r_ref["checks"]["C7"]["reasons"]

    s_exh = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_exh[-1]["coverage"]["share_protection_table"] = []
    s_exh[-1]["coverage"]["position_shares_total"] = 0
    s_exh[-1]["coverage"]["synthetically_supervised_shares"] = 0
    s_exh[-1]["status"]["protection_faults"] = {
        "NVDA": {"code": "EXIT_LADDER_EXHAUSTED", "consecutive": 1, "alert": True}
    }
    r_exh, _ = evaluate_samples(
        s_exh,
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
    )
    assert r_exh["checks"]["C7"]["status"] == "FAIL"
    exh_checks = r_exh["checks"]["C7"]["details"]["exhausted_position_checks"]
    assert len(exh_checks) == 1
    assert exh_checks[0]["position_flat_when_exhausted"] is True

    # 4. C8: tracks exit_repeg_count rise AND follows position when AH order expires without reason
    s_c8 = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_c8[1]["coverage"]["share_protection_table"][0]["exit_in_flight"] = True
    s_c8[1]["status"]["active_positions"] = [
        {"account": "ALPACA_LIVE1", "symbol": "NVDA", "qty": 1.0, "exit_repeg_count": 0}
    ]
    s_c8[4]["status"]["active_positions"] = [
        {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "qty": 1.0,
            "exit_triggered": True,
            "exit_repeg_count": 1,
            "last_exit_repeg_reason": CROSS_SESSION_AH_TO_ON_REASON,
        }
    ]
    r_c8, _ = evaluate_samples(
        s_c8,
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
    )
    assert r_c8["verdict"] == "PASS"
    assert r_c8["checks"]["C8"]["details"]["cross_session_repeg_count_rose"] is True
    assert len(r_c8["checks"]["C8"]["details"]["position_followups"]) == 1
    assert r_c8["checks"]["C8"]["details"]["position_followups"][0]["position_key"] == (
        "ALPACA_LIVE1:NVDA"
    )


def test_t2_json_only_default_never_opens_duckdb_and_midwrite_copy_error_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane_dir = tmp_path / "live_manifests"
    lane_dir.mkdir(parents=True)
    cov_path = lane_dir / "lossless_coverage_manifest.json"
    st_path = lane_dir / "paper_farm_execution_status.json"
    db_path = _create_decisions_duckdb(
        lane_dir / "paper_lane_live1.duckdb",
        [
            (
                "noesis-scanner-nvda-001",
                "NVDA",
                "LONG",
                "TREND_ALIGNED_LONG",
                "AUTONOMOUS",
                False,
                None,
            )
        ],
    )
    # Create sibling empty .wal file so we verify .duckdb + .wal are copied together.
    wal_path = Path(f"{db_path}.wal")
    wal_path.write_bytes(b"")

    sim_clock = [0.0]
    sampling_active = [False]
    duckdb_calls_during_sampling: list[Path] = []
    duckdb_calls_all: list[Path] = []
    wal_present_in_temp_copy: list[bool] = []

    real_connect = duckdb.connect

    def _spy_connect(database: Any = ":memory:", *args: Any, **kwargs: Any) -> Any:
        if isinstance(database, (str, Path)) and str(database) != ":memory:":
            p = Path(database).resolve()
            duckdb_calls_all.append(p)
            if sampling_active[0]:
                duckdb_calls_during_sampling.append(p)
            wal_present_in_temp_copy.append(Path(f"{p}.wal").is_file())
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", _spy_connect)

    def _write_tick(t: float) -> None:
        ts = _BASE_TS + timedelta(seconds=t)
        cov_doc = _make_coverage(generated_at=ts, session="OVERNIGHT", rows=[])
        st_doc = _make_status(generated_at=ts, session="OVERNIGHT")
        cov_path.write_text(json.dumps(cov_doc), encoding="utf-8")
        st_path.write_text(json.dumps(st_doc), encoding="utf-8")
        import os

        mtime_ns = int(1_700_000_000_000_000_000 + t * 1_000_000_000)
        os.utime(cov_path, ns=(mtime_ns, mtime_ns))
        os.utime(st_path, ns=(mtime_ns, mtime_ns))

    _write_tick(0.0)

    def _fake_wait(secs: float) -> None:
        sampling_active[0] = True
        sim_clock[0] += secs
        _write_tick(sim_clock[0])

    # 1. Default JSON-only mode: NEVER opens DuckDB (even if decisions_db_paths populated)
    r_json_only = run_observation_window(
        SamplerConfig(
            coverage_path=cov_path,
            status_path=st_path,
            decisions_db_paths=(db_path,),
            interval_sec=2.5,
            max_samples=3,
        ),
        clock_utc=lambda: _BASE_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 100.0 + sim_clock[0],
        wait_fn=_fake_wait,
    )
    assert r_json_only["verdict"] == "PASS"
    assert r_json_only["sampling_mode"] == "json_only"
    assert r_json_only["live_duckdb_opened_during_sampling"] is False
    assert duckdb_calls_all == []

    # 2. CLI live mode rejects --decisions-db-path without --enable-offline-duckdb-copy
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--coverage-path",
                str(cov_path),
                "--decisions-db-path",
                str(db_path),
                "--max-samples",
                "2",
            ]
        )
    assert exc_info.value.code == 2

    # 3. Opt-in post-hoc copy-only mode: NEVER opens DuckDB during live sampling;
    # copies .duckdb + .wal together to an isolated temp directory post-hoc.
    sim_clock[0] = 0.0
    _write_tick(0.0)
    sampling_active[0] = True

    def _fake_wait_posthoc(secs: float) -> None:
        sim_clock[0] += secs
        _write_tick(sim_clock[0])
        if sim_clock[0] >= 5.0:
            sampling_active[0] = False

    r_posthoc = run_observation_window(
        SamplerConfig(
            coverage_path=cov_path,
            status_path=st_path,
            decisions_db_paths=(db_path,),
            enable_offline_duckdb_copy=True,
            interval_sec=2.5,
            max_samples=3,
        ),
        clock_utc=lambda: _BASE_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 200.0 + sim_clock[0],
        wait_fn=_fake_wait_posthoc,
    )
    assert r_posthoc["verdict"] == "PASS"
    assert r_posthoc["sampling_mode"] == "json_only_with_posthoc_duckdb_copy"
    assert r_posthoc["live_duckdb_opened_during_sampling"] is False
    assert duckdb_calls_during_sampling == []
    assert len(duckdb_calls_all) == 1
    assert duckdb_calls_all[0] != db_path.resolve()
    assert duckdb_calls_all[0].parent != db_path.parent.resolve()
    assert wal_present_in_temp_copy == [True]
    assert r_posthoc["origin_sources"]["duckdb"][0]["wal_copied"] is True

    # 4. Mid-write copy open error: never crashes, records explicit caveat, fails closed C7
    corrupt_db = lane_dir / "paper_lane_corrupt.duckdb"
    corrupt_db.write_bytes(b"NOT_A_VALID_DUCKDB_MID_WRITE_BYTES")
    Path(f"{corrupt_db}.wal").write_bytes(b"CORRUPT_WAL")
    r_corrupt, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=5.0),
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
        decisions_db_paths=(corrupt_db,),
    )
    assert r_corrupt["verdict"] == "FAIL"
    assert r_corrupt["checks"]["C7"]["status"] == "FAIL"
    assert "DUCKDB_SNAPSHOT_COPY_UNREADABLE" in r_corrupt["checks"]["C7"]["reasons"]
    assert len(r_corrupt["duckdb_snapshot_caveats"]) == 1
    assert "mid-write" in r_corrupt["duckdb_snapshot_caveats"][0].lower()
    assert r_corrupt["origin_sources"]["duckdb"][0]["ok"] is False
    assert r_corrupt["origin_sources"]["duckdb"][0]["wal_copied"] is True


def test_verified_live_release_20261201_schema_keys_and_no_heartbeat_stale(
    tmp_path: Path,
) -> None:
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    # 1. HEARTBEAT_STALE removed from active masking reasons
    assert "HEARTBEAT_STALE" not in sampler_mod._MASKING_REASONS

    # 2. Exact 20261201T034403Z live schema keys (no reconcile_health, no stage manifest)
    cov_path = tmp_path / "lossless_coverage_manifest.json"
    st_path = tmp_path / "paper_farm_execution_status.json"
    sim_clock = [0.0]

    def _write_live_20261201_tick(t: float) -> None:
        ts = _BASE_TS + timedelta(seconds=t)
        cov_doc = {
            "environment": "LIVE",
            "paper_only": False,
            "live_execution_enabled": False,
            "session": "RTH",
            "complete": True,
            "all_shares_protected": True,
            "unprotected_shares_count": 0,
            "natively_protected_shares": 0,
            "synthetically_supervised_shares": 0,
            "position_shares_total": 0,
            "fractional_unprotected_qty": "0",
            "accounts_not_read": [],
            "share_protection_table": [],
            "entry_hold": {"held": False, "cause": None, "positions": [], "holds_total": 0},
            "orders_unreadable_accounts": [],
            "ledger_broker_delta": {"drift_count": 0},
            "generated_at_utc": ts.isoformat(),
        }
        st_doc = {
            "paper_only": False,
            "live_execution_enabled": False,
            "active_positions": [],
            "active_positions_count": 0,
            "active_session": "RTH",
            "stop_coverage": {
                "adoption_skipped": {},
                "last_actions": [],
                "reconcile_faults": 0,
                "reconcile_secs": 2.0,
            },
            "entry_hold": {"held": False, "cause": None, "positions": [], "holds_total": 0},
            "entry_holds": {},
            "data_plane": {
                "data_stale_after_secs": 30,
                "data_stale_symbols": [],
                "rest_fallback_after_secs": 15,
                "rest_polls": 12,
                "stream_faults": {},
                "streams_ended": [],
                "trade_update_fill_events": 4,
                "trade_update_streams": {"ALPACA_LIVE1": "connected"},
            },
            "protection_faults": {},
            "supervision_faults": {"coverage_audit": 0},
            "venue_order_handles": {
                "venues": {"ALPACA_LIVE_PRO_LINE_1000": {"supports_extended_overnight_24x5": False}}
            },
        }
        cov_path.write_text(json.dumps(cov_doc), encoding="utf-8")
        st_path.write_text(json.dumps(st_doc), encoding="utf-8")
        import os

        mtime_ns = int(1_700_000_000_000_000_000 + t * 1_000_000_000)
        os.utime(cov_path, ns=(mtime_ns, mtime_ns))
        os.utime(st_path, ns=(mtime_ns, mtime_ns))

    _write_live_20261201_tick(0.0)

    def _fake_wait(secs: float) -> None:
        sim_clock[0] += secs
        _write_live_20261201_tick(sim_clock[0])

    receipt = run_observation_window(
        SamplerConfig(
            coverage_path=cov_path,
            status_path=st_path,
            expected_environment="LIVE",
            interval_sec=2.5,
            max_samples=3,
        ),
        clock_utc=lambda: _BASE_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 300.0 + sim_clock[0],
        wait_fn=_fake_wait,
    )
    assert receipt["verdict"] == "PASS"
    assert receipt["handover_2000_verdict"] == "INCOMPLETE_NO_OVERNIGHT"
    assert receipt["file_identity"]["ok"] is True
    assert receipt["sampling_mode"] == "json_only"
    obs = receipt["observed_schema_keys"]
    assert "ledger_broker_delta" in obs["coverage_keys"]
    assert "active_positions_count" in obs["status_keys"]
    assert "entry_holds" in obs["status_keys"]
    assert "reconcile_health" in obs["absent_optional_fields"]
    assert set(obs["status_data_plane_keys"]) == {
        "data_stale_after_secs",
        "data_stale_symbols",
        "rest_fallback_after_secs",
        "rest_polls",
        "stream_faults",
        "streams_ended",
        "trade_update_fill_events",
        "trade_update_streams",
    }
    assert set(obs["status_stop_coverage_keys"]) == {
        "adoption_skipped",
        "last_actions",
        "reconcile_faults",
        "reconcile_secs",
    }
    assert receipt["checks"]["C2"]["details"]["ledger_broker_delta_observed"] == {"drift_count": 0}
    assert receipt["checks"]["C6"]["details"]["active_positions_count_observed"] == 0
    assert receipt["checks"]["C6"]["details"]["entry_holds_observed"] == {}
    assert receipt["checks"]["C6"]["details"]["data_plane_telemetry"]["rest_polls"] == 12
    assert (
        receipt["checks"]["C6"]["details"]["data_plane_telemetry"]["trade_update_fill_events"] == 4
    )
    # Audit cadence caveat present in receipt + C2 + C3
    cadence = receipt["refutation_caveats"]["audit_cadence"]
    assert "2s timer" in cadence
    assert "fill event" in cadence
    assert receipt["checks"]["C2"]["details"]["audit_cadence_caveat"] == cadence
    assert receipt["checks"]["C3"]["details"]["audit_cadence_caveat"] == cadence
