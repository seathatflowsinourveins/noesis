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
    verify_protection_observation_receipt,
    write_receipt_atomic,
)
from tier0_sota.live.stage_manifest import LiveE2EStageManifest

_BASE_TS = datetime(2026, 12, 3, 0, 59, 50, tzinfo=UTC)  # 19:59:50 ET (10s before 20:00 ET)
_OVERNIGHT_TS = datetime(2026, 12, 3, 1, 0, 0, tzinfo=UTC)  # 20:00:00 ET (exact OVERNIGHT open)
_RTH_TS = datetime(2026, 12, 2, 19, 0, 0, tzinfo=UTC)  # 14:00:00 ET (RTH)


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
    base_ts: datetime = _BASE_TS,
) -> dict[str, Any]:
    ts = base_ts + timedelta(seconds=offset_secs)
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
    supervised_stops: list[tuple[Any, ...]] | None = None,
    wire_orders: list[tuple[Any, ...]] | None = None,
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
            has_stop_oid = any(len(srow) >= 6 for srow in supervised_stops)
            if has_stop_oid:
                conn.execute(
                    "CREATE TABLE paper_supervised_stops ("
                    "ts_utc VARCHAR, account VARCHAR, symbol VARCHAR, session VARCHAR, "
                    "status VARCHAR, broker_order_id VARCHAR)"
                )
                for srow in supervised_stops:
                    vals = list(srow) if len(srow) >= 6 else [*srow, None]
                    conn.execute(
                        "INSERT INTO paper_supervised_stops VALUES (?, ?, ?, ?, ?, ?)", vals
                    )
            else:
                conn.execute(
                    "CREATE TABLE paper_supervised_stops ("
                    "ts_utc VARCHAR, account VARCHAR, symbol VARCHAR, session VARCHAR, "
                    "status VARCHAR)"
                )
                for srow in supervised_stops:
                    conn.execute(
                        "INSERT INTO paper_supervised_stops VALUES (?, ?, ?, ?, ?)", list(srow)
                    )
        if wire_orders is not None:
            has_wire_cid = any(len(wrow) >= 7 for wrow in wire_orders)
            if has_wire_cid:
                conn.execute(
                    "CREATE TABLE paper_wire_orders ("
                    "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
                    "order_type VARCHAR, status VARCHAR, client_order_id VARCHAR)"
                )
                for wrow in wire_orders:
                    vals = list(wrow) if len(wrow) >= 7 else [*wrow, None]
                    conn.execute("INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?, ?, ?, ?)", vals)
            else:
                conn.execute(
                    "CREATE TABLE paper_wire_orders ("
                    "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
                    "order_type VARCHAR, status VARCHAR)"
                )
                for wrow in wire_orders:
                    conn.execute(
                        "INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?, ?, ?)", list(wrow)
                    )
    finally:
        conn.close()
    return db_path


def _build_happy_handover_samples(
    *,
    gap_duration_secs: float = 15.0,
    interval_sec: float = 2.5,
    cid: str | None = "noesis-scanner-nvda-001",
    exhaustive_order_book_certified: bool = False,
) -> list[dict[str, Any]]:
    """Build calendar-true AFTER_HOURS -> OVERNIGHT handover samples crossing 20:00:00 ET."""
    samples: list[dict[str, Any]] = []
    # AFTER_HOURS from t=0.0..7.5 (19:59:50..19:59:57.5 ET)
    # OVERNIGHT begins at t=10.0 (20:00:00 ET) with W1 gap lasting gap_duration_secs
    clear_at = 10.0 + gap_duration_secs
    total_end = clear_at + 10.0
    step = 0
    t = 0.0
    while t <= total_end + 1e-9:
        ts = _BASE_TS + timedelta(seconds=t)
        if t < 10.0:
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
            reason = "PRICE_OUTSIDE_SESSION" if t < 15.0 else "DATA_STALE"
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
                "since_utc": (_BASE_TS + timedelta(seconds=10.0)).isoformat(),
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
        if exhaustive_order_book_certified:
            cov["orders_truncated"] = False
            cov["exhaustive_order_book"] = True
            cov["exhaustive_order_book_certified"] = True
        st = _make_status(
            generated_at=ts - timedelta(seconds=0.3),
            session=sess,
            entry_hold=hold,
            data_stale_symbols=stale_syms,
            active_positions=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "NVDA",
                    "side": "LONG",
                    "client_order_id": cid,
                    "qty": 1.0,
                }
            ]
            if cid
            else [],
        )
        st["process_epoch"] = "epoch-live-1"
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
    assert receipt1["collection_status"] == "COLLECTED"
    assert receipt1["sufficiency_status"] == SUFFICIENCY_STATUS
    assert "necessary" in receipt1["sufficiency_caveat"].lower()
    assert "not sufficient" in receipt1["sufficiency_caveat"].lower()
    # Any observed positive unprotected sample breaches continuous invariant -> FAIL certification
    assert receipt1["certification_verdict"] == "FAIL"
    assert receipt1["verdict"] == "FAIL"
    assert receipt1["handover_2000_verdict"] == "FAIL"
    assert receipt1["failed_checks"] == ["C3"]
    assert "C1" in receipt1["unverified_checks"]
    assert "C2" in receipt1["unverified_checks"]
    assert "C5" in receipt1["unverified_checks"]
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
    assert ep["duration_bounds_secs"] == {
        "min_secs": pytest.approx(12.5),
        "observed_secs": pytest.approx(15.0),
        "max_secs": pytest.approx(17.5),
    }
    assert [t["transition"] for t in transitions1] == ["OPEN", "REASON_CHANGE", "CLOSE"]
    for cid in ("C4", "C6", "C7", "C8", "R13"):
        assert receipt1["checks"][cid]["status"] == "PASS", f"{cid}: {receipt1['checks'][cid]}"

    # Deterministic SHA-256 across repeated runs & compatible with LIVE_E2E_STAGE_MANIFEST Evidence
    assert receipt1["receipt_sha256"] == receipt2["receipt_sha256"]
    assert receipt1["receipt_sha256"] == canonical_receipt_sha256(receipt1)
    receipt_path = tmp_path / "observation_receipt.json"
    file_sha = write_receipt_atomic(receipt_path, receipt1)
    ev = build_stage_manifest_evidence(receipt_path)
    assert ev.kind == "artifact"
    assert ev.sha256 == file_sha
    # Fail-closed stage consumer rejects this breached/unverified receipt while confirming SHA-256
    check_res = verify_protection_observation_receipt(receipt_path, expected_file_sha256=file_sha)
    assert check_res["accepted"] is False
    assert check_res["receipt_sha256_valid"] is True
    assert check_res["file_sha256"] == file_sha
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

    # Exactly 60.0s scanner gap -> retrospective <=60s PASS, continuous invariant FAIL
    r_exact, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=60.0),
        origin_map=scanner_map,
    )
    assert r_exact["retrospective_scanner_gap_le_60s"] is True
    assert r_exact["max_scanner_gap_secs"] == pytest.approx(60.0)
    assert "SCANNER_GAP_EXCEEDS_60S" not in r_exact["checks"]["C3"]["reasons"]
    assert "CONTINUOUS_ZERO_UNPROTECTED_BREACHED" in r_exact["checks"]["C3"]["reasons"]

    # 62.5s scanner gap -> FAIL C3
    r_over, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=62.5),
        origin_map=scanner_map,
    )
    assert r_over["verdict"] == "FAIL"
    assert r_over["checks"]["C3"]["status"] == "FAIL"
    assert r_over["retrospective_scanner_gap_le_60s"] is False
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
    assert r_owner["retrospective_scanner_gap_le_60s"] is True
    assert "CONTINUOUS_ZERO_UNPROTECTED_BREACHED" in r_owner["checks"]["C3"]["reasons"]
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
    trig_ts = (_BASE_TS + timedelta(seconds=12.5)).isoformat()
    exit_ts = (_BASE_TS + timedelta(seconds=14.3)).isoformat()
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
        supervised_stops=[
            (trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "ord-exit-1")
        ],
        wire_orders=[
            (
                exit_ts,
                "ALPACA_LIVE1",
                "ord-exit-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
                "noesis-scanner-nvda-001",
            )
        ],
    )
    s_c8 = _build_happy_handover_samples(gap_duration_secs=5.0)
    s_c8[2]["coverage"]["share_protection_table"][0]["exit_in_flight"] = True
    s_c8[2]["status"]["active_positions"] = [
        {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "side": "LONG",
            "qty": 1.0,
            "client_order_id": "noesis-scanner-nvda-001",
            "entry_origin": "TREND_ALIGNED_LONG",
            "entry_authority": "AUTONOMOUS",
            "exit_triggered": False,
            "exit_repeg_count": 0,
        }
    ]
    s_c8[5]["status"]["active_positions"] = [
        {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "side": "LONG",
            "qty": 1.0,
            "client_order_id": "noesis-scanner-nvda-001",
            "broker_exit_order": "ord-exit-1",
            "entry_origin": "TREND_ALIGNED_LONG",
            "entry_authority": "AUTONOMOUS",
            "exit_triggered": True,
            "exit_repeg_count": 1,
            "last_exit_repeg_reason": CROSS_SESSION_AH_TO_ON_REASON,
        }
    ]
    r_c8, _ = evaluate_samples(s_c8, decisions_db_paths=(db_path,))
    assert r_c8["checks"]["C8"]["status"] == "PASS"
    assert r_c8["checks"]["C7"]["status"] == "PASS"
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
        # Start at 19:59:55 ET (_BASE_TS + 5s), cross 20:00:00 ET at t=5.0
        ts = _BASE_TS + timedelta(seconds=5.0 + t)
        if t < 5.0:
            sess = "AFTER_HOURS"
            row = _make_row()
            hold = {
                "held": False,
                "cause": None,
                "since_utc": None,
                "positions": [],
                "holds_total": 0,
            }
        elif t < 10.0:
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
        max_samples=6,
    )
    receipt = run_observation_window(
        config,
        clock_utc=lambda: _BASE_TS + timedelta(seconds=5.0 + sim_clock[0]),
        clock_mono=lambda: 500.0 + sim_clock[0],
        wait_fn=_fake_wait,
    )
    assert receipt["collection_status"] == "COLLECTED"
    assert receipt["certification_verdict"] == "FAIL"  # 5s unprotected breach
    assert receipt["retrospective_scanner_gap_le_60s"] is True
    assert receipt["overnight_handover_observed"] is True
    assert receipt["sample_count"] == 6
    assert receipt["max_scanner_gap_secs"] == pytest.approx(5.0)
    assert receipt_path.is_file()
    assert out_jsonl.is_file()

    # Verify JSONL has both sample and gap_transition records
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert sum(1 for rec in lines if rec["record_type"] == "sample") == 6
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

    # CLI offline replay returns exit code 1 (fail-closed on continuous breach + unverified C1/C2)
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
    assert exit_code == 1
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["collection_status"] == "COLLECTED"
    assert cli_summary["certification_verdict"] == "FAIL"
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
                    active_positions=[
                        {
                            "account": "ALPACA_LIVE1",
                            "symbol": "NVDA",
                            "side": "LONG",
                            "client_order_id": "noesis-scanner-nvda-001",
                            "qty": 2.0,
                        }
                    ],
                ),
            )
        )
    r_brief, _ = evaluate_samples(brief_samples, interval_sec=2.5, origin_map=scanner_map)
    assert r_brief["sufficiency_status"] == SUFFICIENCY_STATUS
    assert r_brief["retrospective_scanner_gap_le_60s"] is True
    assert r_brief["checks"]["C3"]["status"] == "FAIL"
    assert "CONTINUOUS_ZERO_UNPROTECTED_BREACHED" in r_brief["checks"]["C3"]["reasons"]
    assert r_brief["continuous_zero_unprotected_held"] is False
    assert r_brief["continuous_invariant_breach_observed"] is True
    assert r_brief["peak_unprotected_shares"] == 2
    assert r_brief["positive_unprotected_samples_count"] == 2
    assert [s["sample_index"] for s in r_brief["positive_unprotected_samples"]] == [1, 2]
    assert r_brief["gap_episodes"][0]["duration_secs"] == pytest.approx(5.0)
    assert r_brief["gap_episodes"][0]["duration_bounds_secs"] == {
        "min_secs": pytest.approx(2.5),
        "observed_secs": pytest.approx(5.0),
        "max_secs": pytest.approx(7.5),
    }
    assert r_brief["gap_episodes"][0]["distinct_complete_sample_upper_bound_secs"] == (
        pytest.approx(7.5)
    )
    assert r_brief["gap_episodes"][0]["interval_status"] == "bounded_by_complete_samples"
    assert r_brief["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is True

    # Part B: Unsampled 8.0s (> 5s) gap between polls even with all sampled counts == 0
    # MUST mark unknown, fail C2 (IRREGULAR_POLL_GAP), and block continuous_zero_unprotected_held.
    unsampled_samples = [
        _make_sample(
            idx,
            offset_secs=t,
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=t),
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
    assert "IRREGULAR_POLL_GAP" in r_unk["checks"]["C2"]["reasons"]
    assert r_unk["continuous_zero_unprotected_held"] is False
    assert r_unk["continuous_invariant_breach_observed"] is False


def test_fable_item218_caveats_empty_book_c4_guard_and_c1a_pre_handover() -> None:
    # 1. Empty OVERNIGHT book is explicitly distinguished as NOT_EXERCISED (NEVER PASS!)
    empty_samples = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                rows=[],
            ),
        )
        for i in range(3)
    ]
    r_empty, _ = evaluate_samples(empty_samples)
    assert r_empty["collection_status"] == "COLLECTED"
    assert r_empty["certification_verdict"] == "NOT_EXERCISED"
    assert r_empty["verdict"] == "NOT_EXERCISED"
    assert r_empty["checks"]["C1"]["status"] == "NOT_EXERCISED"
    assert r_empty["checks"]["C4"]["status"] == "NOT_EXERCISED"
    assert r_empty["empty_book"] is True
    assert r_empty["overnight_supervision_state"] == "NOT_EXERCISED_EMPTY_BOOK"
    assert r_empty["checks"]["C4"]["details"]["empty_book"] is True
    assert r_empty["observed_zero_unprotected_at_all_polls"] is True
    assert r_empty["continuous_zero_unprotected_held"] is False

    # 2. C4-guard: synthetically credited whole shares with unfilled guard parent (qty=0) FAILS C4
    unfilled_samples = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                rows=[_make_row(whole_shares=2, synthetically_supervised_shares=2)],
            ),
            status=_make_status(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                active_positions=[
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "NVDA",
                        "side": "LONG",
                        "client_order_id": "noesis-scanner-nvda-001",
                        "qty": 0.0,
                    }
                ],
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
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",  # 2026-12-02 19:50:00 ET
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
    assert r_pre["checks"]["C1"]["status"] == "PASS"

    # Fractional-only overnight row with null reason is flagged unverified & fails R13/C4
    frac_only = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 2.5),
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
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                environment="PAPER",
                paper_only=True,
                rows=[],
            ),
            status=_make_status(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 2.5),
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

    # Same paper manifest evaluated explicitly with expected_environment="PAPER" -> identity OK
    # (empty book -> NOT_EXERCISED, not FAIL!)
    r_paper_ok, _ = evaluate_samples(paper_samples, expected_environment="PAPER")
    assert r_paper_ok["collection_status"] == "COLLECTED"
    assert r_paper_ok["certification_verdict"] == "NOT_EXERCISED"
    assert r_paper_ok["failed_checks"] == []
    assert r_paper_ok["file_identity"]["ok"] is True
    assert r_paper_ok["file_identity"]["expected_environment"] == "PAPER"

    # LIVE coverage with status paper_only=True -> FAIL CLOSED
    mixed_samples = [
        _make_sample(
            i,
            offset_secs=i * 2.5,
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 2.5),
                session="OVERNIGHT",
                environment="LIVE",
                paper_only=False,
                rows=[],
            ),
            status=_make_status(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 2.5),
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
            base_ts=_OVERNIGHT_TS,
            coverage={
                **_make_coverage(generated_at=_OVERNIGHT_TS, session="OVERNIGHT", rows=[]),
                "exhaustive_order_book_certified": True,
            },
            mtime_ns=1_700_000_000_000_000_000,
        ),
        _make_sample(
            1,
            offset_secs=2.5,
            base_ts=_OVERNIGHT_TS,
            coverage={
                **_make_coverage(generated_at=_OVERNIGHT_TS, session="OVERNIGHT", rows=[]),
                "exhaustive_order_book_certified": True,
            },
            mtime_ns=1_700_000_000_000_000_000,
        ),
        _make_sample(
            2,
            offset_secs=5.0,
            base_ts=_OVERNIGHT_TS,
            coverage={
                **_make_coverage(generated_at=_OVERNIGHT_TS, session="OVERNIGHT", rows=[]),
                "exhaustive_order_book_certified": True,
            },
            mtime_ns=1_700_000_000_000_000_000,
        ),
        _make_sample(
            3,
            offset_secs=7.5,
            base_ts=_OVERNIGHT_TS,
            coverage={
                **_make_coverage(
                    generated_at=_OVERNIGHT_TS + timedelta(seconds=7.0),
                    session="OVERNIGHT",
                    rows=[],
                ),
                "exhaustive_order_book_certified": True,
            },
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
    s_c8[2]["coverage"]["share_protection_table"][0]["exit_in_flight"] = True
    s_c8[2]["status"]["active_positions"] = [
        {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "client_order_id": "noesis-scanner-nvda-001",
            "qty": 1.0,
            "exit_repeg_count": 0,
        }
    ]
    s_c8[5]["status"]["active_positions"] = [
        {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "client_order_id": "noesis-scanner-nvda-001",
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
    assert r_c8["checks"]["C8"]["status"] == "PASS"
    assert r_c8["checks"]["C8"]["details"]["cross_session_repeg_count_rose"] is True
    assert len(r_c8["checks"]["C8"]["details"]["position_followups"]) == 1
    assert r_c8["checks"]["C8"]["details"]["position_followups"][0]["position_key"] == (
        "ALPACA_LIVE1:NVDA"
    )
    assert (
        r_c8["checks"]["C8"]["details"]["position_followups"][0]["followup_outcome"]
        == "expired_day_exit"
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
        ts = _OVERNIGHT_TS + timedelta(seconds=t)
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
        clock_utc=lambda: _OVERNIGHT_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 100.0 + sim_clock[0],
        wait_fn=_fake_wait,
    )
    assert r_json_only["collection_status"] == "COLLECTED"
    assert r_json_only["certification_verdict"] == "NOT_EXERCISED"
    assert r_json_only["failed_checks"] == []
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
        clock_utc=lambda: _OVERNIGHT_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 200.0 + sim_clock[0],
        wait_fn=_fake_wait_posthoc,
    )
    assert r_posthoc["collection_status"] == "COLLECTED"
    assert r_posthoc["certification_verdict"] == "NOT_EXERCISED"
    assert r_posthoc["failed_checks"] == []
    assert r_posthoc["sampling_mode"] == "json_only_with_posthoc_duckdb_copy"
    assert r_posthoc["live_duckdb_opened_during_sampling"] is False
    assert duckdb_calls_during_sampling == []
    assert len(duckdb_calls_all) == 1
    assert duckdb_calls_all[0] != db_path.resolve()
    assert duckdb_calls_all[0].parent != db_path.parent.resolve()
    assert wal_present_in_temp_copy == [True]
    src_entry = r_posthoc["origin_sources"]["duckdb"][0]
    assert src_entry["wal_copied"] is True
    assert src_entry["db_sha256"] and src_entry["wal_sha256"] and src_entry["combined_fingerprint"]

    # 4. Mid-write copy open error: never crashes, records explicit caveat, marks UNVERIFIED
    corrupt_db = lane_dir / "paper_lane_corrupt.duckdb"
    corrupt_db.write_bytes(b"NOT_A_VALID_DUCKDB_MID_WRITE_BYTES")
    Path(f"{corrupt_db}.wal").write_bytes(b"CORRUPT_WAL")
    r_corrupt, _ = evaluate_samples(
        _build_happy_handover_samples(gap_duration_secs=5.0),
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
        decisions_db_paths=(corrupt_db,),
    )
    assert r_corrupt["certification_verdict"] != "PASS"
    assert r_corrupt["checks"]["C7"]["status"] == "UNVERIFIED"
    assert "DUCKDB_SNAPSHOT_COPY_UNVERIFIED" in r_corrupt["checks"]["C7"]["reasons"]
    assert len(r_corrupt["duckdb_snapshot_caveats"]) == 1
    assert "mid-write" in r_corrupt["duckdb_snapshot_caveats"][0].lower()
    assert r_corrupt["origin_sources"]["duckdb"][0]["ok"] is False
    assert r_corrupt["origin_sources"]["duckdb"][0]["status"] == "UNVERIFIED"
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
        ts = _RTH_TS + timedelta(seconds=t)
        cov_doc = {
            "schema_version": "tier0.lossless-coverage.v1",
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
            "generated_at_utc": ts.isoformat(),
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
        clock_utc=lambda: _RTH_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 300.0 + sim_clock[0],
        wait_fn=_fake_wait,
    )
    assert receipt["collection_status"] == "COLLECTED"
    assert receipt["certification_verdict"] == "NOT_EXERCISED"
    assert receipt["failed_checks"] == []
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


# =============================================================================
# NOESIS-ALPACA-AUDIT Wave 5 Adversarial Negative Regression Suite (Items 1-10)
# =============================================================================


def _build_zero_gap_handover_timeline(
    *,
    exhaustive_order_book: bool = False,
    rows_override: list[dict[str, Any]] | None = None,
    process_epoch: str | None = None,
) -> list[dict[str, Any]]:
    """Build a calendar-true 5s AFTER_HOURS -> OVERNIGHT timeline crossing 20:00:00 ET cleanly."""
    samples: list[dict[str, Any]] = []
    for i, t in enumerate((0, 5, 10, 15, 20)):
        ts = _BASE_TS + timedelta(seconds=t)
        sess = "AFTER_HOURS" if t < 10 else "OVERNIGHT"
        row_list = [_make_row()] if rows_override is None else list(rows_override)
        cov = _make_coverage(generated_at=ts, session=sess, rows=row_list)
        if exhaustive_order_book:
            cov["orders_truncated"] = False
            cov["exhaustive_order_book"] = True
            cov["exhaustive_order_book_certified"] = True
        st = _make_status(
            generated_at=ts,
            session=sess,
            active_positions=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "NVDA",
                    "side": "LONG",
                    "qty": 1.0,
                    "client_order_id": "noesis-scanner-nvda-001",
                }
            ]
            if row_list
            else [],
        )
        if process_epoch is not None:
            st["process_epoch"] = process_epoch
        samples.append(_make_sample(i, offset_secs=float(t), coverage=cov, status=st))
    return samples


def test_wave5_item1_cli_nonzero_unverified_and_stage_consumer_rejects_adversarial(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    clean_trace = _build_zero_gap_handover_timeline()
    trace_path = tmp_path / "clean_no_pre_handover.jsonl"
    trace_path.write_text(
        "".join(json.dumps(s) + "\n" for s in clean_trace),
        encoding="utf-8",
    )
    origin_path = tmp_path / "origin.json"
    origin_path.write_text(json.dumps(scanner), encoding="utf-8")
    receipt_path = tmp_path / "unverified_receipt.json"

    # 1. Default certification CLI mode MUST return non-zero (1) when C1/C2/C3/C5 are UNVERIFIED!
    code = main(
        [
            "--replay-jsonl",
            str(trace_path),
            "--interval-sec",
            "5.0",
            "--origin-map-json",
            str(origin_path),
            "--receipt-path",
            str(receipt_path),
            "--require-overnight-window",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert code == 1
    assert summary["collection_status"] == "COLLECTED"
    assert summary["certification_verdict"] == "UNVERIFIED"
    assert summary["handover_2000_verdict"] == "UNVERIFIED"
    assert summary["verdict"] == "UNVERIFIED"
    assert "C1" in summary["unverified_checks"]

    # 2. Explicit --allow-unverified-exit-zero returns 0 ONLY when collection clean & not FAIL
    code_collect = main(
        [
            "--replay-jsonl",
            str(trace_path),
            "--interval-sec",
            "5.0",
            "--origin-map-json",
            str(origin_path),
            "--receipt-path",
            str(receipt_path),
            "--require-overnight-window",
            "--allow-unverified-exit-zero",
        ]
    )
    _ = capsys.readouterr()
    assert code_collect == 0

    # 3. Stage consumer rejects EVERY adversarial receipt while confirming valid SHA-256 identity
    adversarial_cases: dict[str, dict[str, Any]] = {
        "unverified_c1": evaluate_samples(
            clean_trace, interval_sec=5.0, origin_map=scanner, require_overnight_window=True
        )[0],
        "empty_book": evaluate_samples(
            _build_zero_gap_handover_timeline(rows_override=[]),
            interval_sec=5.0,
            require_overnight_window=True,
        )[0],
        "continuous_5s_breach": evaluate_samples(
            _build_happy_handover_samples(gap_duration_secs=5.0),
            interval_sec=2.5,
            origin_map=scanner,
            require_overnight_window=True,
        )[0],
        "paper_for_live": evaluate_samples(
            [
                {
                    **s,
                    "coverage": {**s["coverage"], "environment": "PAPER", "paper_only": True},
                }
                for s in clean_trace
            ],
            interval_sec=5.0,
            expected_environment="LIVE",
        )[0],
    }
    for name, adv_receipt in adversarial_cases.items():
        p = tmp_path / f"adv_{name}.json"
        file_sha = write_receipt_atomic(p, adv_receipt)
        ev = build_stage_manifest_evidence(p)
        assert ev.sha256 == file_sha
        verdict = verify_protection_observation_receipt(p, expected_file_sha256=file_sha)
        assert verdict["accepted"] is False, f"{name} must be rejected: {verdict}"
        assert verdict["receipt_sha256_valid"] is True
        assert verdict["file_sha256"] == file_sha
        assert len(verdict["reasons"]) >= 1

    # 4. Tampered receipt SHA-256 is rejected with RECEIPT_SHA256_MISMATCH
    tampered = dict(adversarial_cases["unverified_c1"])
    tampered["certification_verdict"] = "PASS"
    tampered["handover_2000_verdict"] = "PASS"
    tampered_res = verify_protection_observation_receipt(tampered)
    assert tampered_res["accepted"] is False
    assert tampered_res["receipt_sha256_valid"] is False
    assert "RECEIPT_SHA256_MISMATCH" in tampered_res["reasons"]

    # 5. Fully evidenced receipt passes all gates (still rejected by stage consumer while
    # stage_manifest_protection_gate_passed=False, and accepted only if explicitly certified).
    full_pre = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",  # 2026-12-02 19:50:00 ET
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    full_receipt, _ = evaluate_samples(
        _build_zero_gap_handover_timeline(exhaustive_order_book=True, process_epoch="epoch-live-1"),
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=full_pre,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert full_receipt["certification_verdict"] == "PASS"
    assert full_receipt["handover_2000_verdict"] == "PASS"
    # Still rejected by stage consumer because stage_manifest_protection_gate_passed=False!
    consumer_hold = verify_protection_observation_receipt(
        full_receipt,
        as_of_utc="2026-12-03T01:05:00+00:00",
    )
    assert consumer_hold["accepted"] is False
    assert consumer_hold["reasons"] == ["STAGE_MANIFEST_PROTECTION_GATE_NOT_PASSED"]
    # If a future release gate sets stage_manifest_protection_gate_passed=True with valid hash:
    certified_copy = dict(full_receipt)
    certified_copy["stage_manifest_protection_gate_passed"] = True
    certified_copy["receipt_sha256"] = canonical_receipt_sha256(certified_copy)
    consumer_ok = verify_protection_observation_receipt(
        certified_copy,
        as_of_utc="2026-12-03T01:05:00+00:00",
    )
    assert consumer_ok["accepted"] is True
    assert consumer_ok["reasons"] == []


def test_wave5_item2_c1_pre_handover_binding_and_overnight_only_not_handover() -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    clean = _build_zero_gap_handover_timeline()

    # Missing pre-handover -> C1 UNVERIFIED (NEVER PASS)
    r_missing, _ = evaluate_samples(clean, interval_sec=5.0, origin_map=scanner)
    assert r_missing["checks"]["C1"]["status"] == "UNVERIFIED"
    assert "PRE_HANDOVER_ELIGIBILITY_UNVERIFIED" in r_missing["checks"]["C1"]["reasons"]

    # Wrong time (20:05 ET, outside 19:45-20:00 ET) -> C1 UNVERIFIED
    r_late, _ = evaluate_samples(
        clean,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility={
            "ALPACA_LIVE1:NVDA": {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "read_at_utc": "2026-12-03T01:05:00+00:00",  # 20:05 ET
                "tradable": True,
                "overnight_tradable": True,
                "overnight_halted": False,
            }
        },
    )
    assert r_late["checks"]["C1"]["status"] == "UNVERIFIED"

    # Wrong trading date (prior day 2026-12-01 19:50 ET) -> C1 UNVERIFIED
    r_wrong_day, _ = evaluate_samples(
        clean,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility={
            "ALPACA_LIVE1:NVDA": {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "read_at_utc": "2026-12-02T00:50:00+00:00",  # 2026-12-01 19:50 ET
                "tradable": True,
                "overnight_tradable": True,
                "overnight_halted": False,
            }
        },
    )
    assert r_wrong_day["checks"]["C1"]["status"] == "UNVERIFIED"

    # Overnight-only window MUST NOT set overnight_handover_observed=True and FAILS under require
    overnight_only = [
        _make_sample(
            i,
            offset_secs=float(t),
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=t),
                session="OVERNIGHT",
                rows=[_make_row()],
            ),
            status=_make_status(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=t), session="OVERNIGHT"
            ),
        )
        for i, t in enumerate((5, 10, 15))
    ]
    r_on_only, _ = evaluate_samples(
        overnight_only, interval_sec=5.0, origin_map=scanner, require_overnight_window=True
    )
    assert r_on_only["overnight_handover_observed"] is False
    assert r_on_only["checks"]["C1"]["status"] == "FAIL"
    assert "MISSING_AFTER_HOURS_TO_OVERNIGHT_TRANSITION" in r_on_only["checks"]["C1"]["reasons"]
    assert r_on_only["handover_2000_verdict"] == "FAIL"


def test_wave5_item3_c2_hour_shifted_session_115s_gap_truncation_and_paper_rejected() -> None:
    # 1. Hour-shifted session label (+3600s = 20:59:50 ET labeled AFTER_HOURS) -> FAIL C2
    shifted = [
        _make_sample(
            i,
            offset_secs=float(3600 + 5 * i),
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=3600 + 5 * i),
                session=sess,
                rows=[_make_row()],
            ),
            status=_make_status(
                generated_at=_BASE_TS + timedelta(seconds=3600 + 5 * i), session=sess
            ),
        )
        for i, sess in enumerate(("AFTER_HOURS", "OVERNIGHT", "OVERNIGHT"))
    ]
    r_shifted, _ = evaluate_samples(shifted, interval_sec=5.0, require_overnight_window=True)
    assert r_shifted["checks"]["C2"]["status"] == "FAIL"
    assert "SESSION_CALENDAR_MISMATCH" in r_shifted["checks"]["C2"]["reasons"]
    assert r_shifted["handover_2000_verdict"] == "FAIL"

    # 2. Irregular 115s poll gap (0, 15, 65, 180, 250) -> FAIL C2 + unknown intervals
    sparse = [
        _make_sample(
            i,
            offset_secs=float(t),
            coverage=_make_coverage(
                generated_at=_BASE_TS + timedelta(seconds=t),
                session="AFTER_HOURS" if t < 10 else "OVERNIGHT",
                rows=[_make_row()],
            ),
            status=_make_status(
                generated_at=_BASE_TS + timedelta(seconds=t),
                session="AFTER_HOURS" if t < 10 else "OVERNIGHT",
            ),
        )
        for i, t in enumerate((0, 15, 65, 180, 250))
    ]
    r_sparse, _ = evaluate_samples(sparse, interval_sec=5.0, require_overnight_window=True)
    assert r_sparse["checks"]["C2"]["status"] == "FAIL"
    assert "IRREGULAR_POLL_GAP" in r_sparse["checks"]["C2"]["reasons"]
    assert r_sparse["unknown_interval_count"] == 4
    assert r_sparse["freshness"]["max_inter_sample_gap_secs"] == pytest.approx(115.0)
    assert r_sparse["handover_2000_verdict"] == "FAIL"

    # 3. Producer orders_truncated / ORDERS_TRUNCATED -> FAIL C2
    trunc = _build_zero_gap_handover_timeline()
    trunc[2]["coverage"]["orders_truncated"] = True
    trunc[2]["coverage"]["completeness_flags"] = ["ORDERS_TRUNCATED"]
    r_trunc, _ = evaluate_samples(trunc, interval_sec=5.0)
    assert r_trunc["checks"]["C2"]["status"] == "FAIL"
    assert "ORDERS_TRUNCATED" in r_trunc["checks"]["C2"]["reasons"]
    assert r_trunc["checks"]["C2"]["details"]["orders_truncated_detected"] is True
    assert r_trunc["checks"]["C2"]["details"]["exhaustive_order_book_certified"] is False


def test_wave5_item4_c3_five_second_breach_and_overwritten_inter_poll_gap(tmp_path: Path) -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}

    # 1. Single positive 5s sample breaks continuous invariant while retrospective <=60s stays True
    rows = _build_zero_gap_handover_timeline()
    gap_row = _make_row(
        synthetically_supervised_shares=0,
        unprotected_shares_count=1,
        unprotected_reason="PRICE_OUTSIDE_SESSION",
        mode="UNPROTECTED:PRICE_OUTSIDE_SESSION",
    )
    rows[2]["coverage"] = _make_coverage(
        generated_at=_BASE_TS + timedelta(seconds=10), session="OVERNIGHT", rows=[gap_row]
    )
    r_breach, _ = evaluate_samples(
        rows, interval_sec=5.0, origin_map=scanner, require_overnight_window=True
    )
    assert r_breach["gap_episodes_count"] == 1
    assert r_breach["max_scanner_gap_secs"] == pytest.approx(5.0)
    assert r_breach["retrospective_scanner_gap_le_60s"] is True
    assert r_breach["continuous_invariant_breach_observed"] is True
    assert r_breach["continuous_zero_unprotected_held"] is False
    assert r_breach["handover_2000_verdict"] == "FAIL"

    # 2. Overwritten t=11..t=12 transient gap missed by 5s polling CANNOT certify continuity
    cov_file = tmp_path / "cov.json"
    st_file = tmp_path / "st.json"
    hist_file = tmp_path / "hist.jsonl"
    clock = [0.0]

    def _pub(t: float, positive: bool = False) -> None:
        ts = _BASE_TS + timedelta(seconds=t)
        sess = "AFTER_HOURS" if t < 10 else "OVERNIGHT"
        cov = _make_coverage(
            generated_at=ts, session=sess, rows=[gap_row] if positive else [_make_row()]
        )
        st = _make_status(
            generated_at=ts,
            session=sess,
            last_actions=["ALPACA_LIVE1:NVDA:STOP_REPRICED"] if positive else [],
        )
        cov_file.write_text(json.dumps(cov), encoding="utf-8")
        st_file.write_text(json.dumps(st), encoding="utf-8")
        import os

        ns = int(1_700_000_000_000_000_000 + t * 1e9)
        os.utime(cov_file, ns=(ns, ns))
        os.utime(st_file, ns=(ns, ns))

    def _wait(secs: float) -> None:
        if clock[0] == 10.0:
            _pub(11.0, True)
            _pub(12.0, False)
        clock[0] += secs
        _pub(clock[0], False)

    _pub(0.0, False)
    r_hidden = run_observation_window(
        SamplerConfig(
            coverage_path=cov_file,
            status_path=st_file,
            out_jsonl=hist_file,
            max_samples=5,
            interval_sec=5.0,
            require_overnight_window=True,
            origin_map=scanner,
        ),
        clock_utc=lambda: _BASE_TS + timedelta(seconds=clock[0]),
        clock_mono=lambda: 1000.0 + clock[0],
        wait_fn=_wait,
    )
    assert r_hidden["gap_episodes_count"] == 0
    assert r_hidden["checks"]["C3"]["status"] == "UNVERIFIED"
    assert r_hidden["checks"]["C5"]["status"] == "UNVERIFIED"
    assert r_hidden["continuous_zero_unprotected_held"] is False
    assert r_hidden["handover_2000_verdict"] != "PASS"


def test_wave5_item5_item6_decimal_1_25_mismatch_empty_book_and_c5_polling_unverified() -> None:
    # 1. position_qty="1.25" with whole_shares=1 and reported fractional="0" MUST FAIL R13 & C4!
    row_125 = _make_row()
    row_125["position_qty"] = "1.25"
    r_125, _ = evaluate_samples(
        _build_zero_gap_handover_timeline(rows_override=[row_125]),
        interval_sec=5.0,
        require_overnight_window=True,
    )
    assert r_125["checks"]["R13"]["status"] == "FAIL"
    assert r_125["checks"]["C4"]["status"] == "FAIL"
    assert "POSITION_QTY_FRACTIONAL_MISMATCH" in r_125["checks"]["R13"]["reasons"]
    assert "NONZERO_FRACTIONAL_UNPROTECTED_QTY" in r_125["checks"]["R13"]["reasons"]
    assert r_125["handover_2000_verdict"] == "FAIL"

    # 2. Signed short position_qty="-1.25" with reported fractional="0" ALSO fails R13 & C4!
    row_short_125 = _make_row(side="SHORT")
    row_short_125["position_qty"] = "-1.25"
    r_short, _ = evaluate_samples(
        _build_zero_gap_handover_timeline(rows_override=[row_short_125]),
        interval_sec=5.0,
    )
    assert r_short["checks"]["R13"]["status"] == "FAIL"
    assert "POSITION_QTY_FRACTIONAL_MISMATCH" in r_short["checks"]["R13"]["reasons"]

    # 3. Empty/flat book -> C1=NOT_EXERCISED, C4=NOT_EXERCISED, NEVER PASS
    r_flat, _ = evaluate_samples(
        _build_zero_gap_handover_timeline(rows_override=[]),
        interval_sec=5.0,
        require_overnight_window=True,
    )
    assert r_flat["checks"]["C1"]["status"] == "NOT_EXERCISED"
    assert r_flat["checks"]["C4"]["status"] == "NOT_EXERCISED"
    assert r_flat["handover_2000_verdict"] == "NOT_EXERCISED"

    # 4. C5 polling alone without durable event sequence -> UNVERIFIED / POLLING_NON_EXHAUSTIVE
    r_c5, _ = evaluate_samples(_build_zero_gap_handover_timeline(), interval_sec=5.0)
    assert r_c5["checks"]["C5"]["status"] == "UNVERIFIED"
    assert "POLLING_NON_EXHAUSTIVE" in r_c5["checks"]["C5"]["reasons"]


def test_wave5_item7_c6_stale_40min_status_epoch_change_and_9s_guard_price_age() -> None:
    # 1. 40-minute-stale status.generated_at_utc MUST FAIL C6
    stale_status = _build_zero_gap_handover_timeline()
    for s in stale_status:
        s["status"]["generated_at_utc"] = (_BASE_TS - timedelta(minutes=40)).isoformat()
    r_stale, _ = evaluate_samples(stale_status, interval_sec=5.0, require_overnight_window=True)
    assert r_stale["checks"]["C6"]["status"] == "FAIL"
    assert "STATUS_TIMESTAMP_STALE" in r_stale["checks"]["C6"]["reasons"]
    assert r_stale["handover_2000_verdict"] == "FAIL"

    # 2. Process epoch change mid-window MUST FAIL C6
    epoch_samples = _build_zero_gap_handover_timeline()
    epoch_samples[0]["status"]["process_epoch"] = "epoch-1"
    epoch_samples[1]["status"]["process_epoch"] = "epoch-1"
    epoch_samples[2]["status"]["process_epoch"] = "epoch-2"
    r_epoch, _ = evaluate_samples(epoch_samples, interval_sec=5.0)
    assert r_epoch["checks"]["C6"]["status"] == "FAIL"
    assert "STATUS_PROCESS_EPOCH_CHANGED" in r_epoch["checks"]["C6"]["reasons"]

    # 3. 9s guard_price_age_secs alongside empty 30s data_stale_symbols MUST FAIL C4 & C6
    age_samples = _build_zero_gap_handover_timeline()
    for s in age_samples:
        s["coverage"]["share_protection_table"][0]["guard_price_age_secs"] = 9
        s["status"]["data_plane"]["data_stale_symbols"] = []
    r_age, _ = evaluate_samples(age_samples, interval_sec=5.0, require_overnight_window=True)
    assert r_age["checks"]["C6"]["status"] == "FAIL"
    assert "GUARD_PRICE_AGE_EXCEEDED" in r_age["checks"]["C6"]["reasons"]
    assert r_age["checks"]["C4"]["status"] == "FAIL"
    assert "GUARD_PRICE_STALE_FOR_SYNTHETIC_COVER" in r_age["checks"]["C4"]["reasons"]
    assert r_age["handover_2000_verdict"] == "FAIL"
    assert (
        r_age["checks"]["C6"]["details"]["entry_path_outcomes"]["direct_operator_tier2_path"]
        == "UNVERIFIED_NOT_GATED_BY_SUPERVISOR_ENTRY_HOLD"
    )


def test_wave5_item8_c7_unmatched_trigger_and_rejected_other_lane_wire_order(
    tmp_path: Path,
) -> None:
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    # 1. Triggered guard with no wire order and no fault -> C7 UNVERIFIED (MISSING_EXIT_EVIDENCE)
    trig_rows = _build_zero_gap_handover_timeline()
    for s in trig_rows[2:]:
        s["status"]["active_positions"] = [
            {"account": "ALPACA_LIVE1", "symbol": "NVDA", "qty": 1.0, "exit_triggered": True}
        ]
    r_unmatched, _ = evaluate_samples(trig_rows, interval_sec=5.0, require_overnight_window=True)
    assert r_unmatched["checks"]["C7"]["status"] == "UNVERIFIED"
    assert "MISSING_EXIT_EVIDENCE" in r_unmatched["checks"]["C7"]["reasons"]
    assert len(r_unmatched["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1

    # 2. Lane-A trigger vs REJECTED lane-B wire order -> NEVER paired, NO numeric latency!
    ts = (_BASE_TS + timedelta(seconds=10)).isoformat()
    cross_lane_db = _create_decisions_duckdb(
        tmp_path / "cross_lane.duckdb",
        [],
        supervised_stops=[(ts, "lane-a", "NVDA", "OVERNIGHT", "TRIGGERED")],
        wire_orders=[
            (ts, "lane-b", "different-cycle", "NVDA", "STOP_LIMIT_SUPERVISED_EXIT", "rejected")
        ],
    )
    events = sampler_mod._extract_duckdb_trigger_latency_events(
        (cross_lane_db,),
        window_start_utc=_BASE_TS,
        window_end_utc=_BASE_TS + timedelta(seconds=20),
    )
    assert len(events) == 1
    assert events[0]["trigger_to_accepted_secs"] is None
    assert events[0]["exit_lifecycle_state"] == "unknown"
    assert events[0]["exit_order_id"] is None

    # 3. Same-account rejected wire order -> exit_lifecycle_state="rejected" & C7 FAIL
    same_lane_rej_db = _create_decisions_duckdb(
        tmp_path / "same_lane_rej.duckdb",
        [],
        supervised_stops=[(ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED")],
        wire_orders=[
            (ts, "ALPACA_LIVE1", "ord-rej-1", "NVDA", "STOP_LIMIT_SUPERVISED_EXIT", "rejected")
        ],
    )
    r_rej, _ = evaluate_samples(
        trig_rows,
        interval_sec=5.0,
        decisions_db_paths=(same_lane_rej_db,),
    )
    assert r_rej["checks"]["C7"]["status"] == "FAIL"
    assert "EXIT_WIRE_ORDER_REJECTED" in r_rej["checks"]["C7"]["reasons"]
    assert (
        r_rej["checks"]["C7"]["details"]["rejected_wire_exits"][0]["trigger_to_accepted_secs"]
        is None
    )


def test_wave5_item9_c8_constant_repeg_count_7_not_observed_repeg() -> None:
    # 1. Constant exit_repeg_count=7 across the entire timeline MUST NOT count as observed re-peg
    const_rows = _build_zero_gap_handover_timeline()
    for s in const_rows:
        s["coverage"]["share_protection_table"][0]["exit_in_flight"] = True
        s["status"]["active_positions"] = [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "qty": 1.0,
                "client_order_id": "gen-nvda-1",
                "exit_triggered": True,
                "exit_repeg_count": 7,
                "last_exit_repeg_reason": CROSS_SESSION_AH_TO_ON_REASON,
            }
        ]
    r_const, _ = evaluate_samples(const_rows, interval_sec=5.0)
    assert r_const["checks"]["C8"]["details"]["cross_session_repeg_observed"] is False
    assert r_const["checks"]["C8"]["details"]["cross_session_repeg_count_rose"] is False
    assert len(r_const["checks"]["C8"]["details"]["stale_unchanged_repeg_markers"]) == 1

    # 2. Same guard generation with strict increase 7 -> 8 AND terminal pred + accepted succ -> True
    inc_rows = _build_zero_gap_handover_timeline()
    for idx_s, s in enumerate(inc_rows):
        if idx_s < 3:
            s["status"]["active_positions"] = [
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "NVDA",
                    "qty": 1.0,
                    "client_order_id": "gen-nvda-1",
                    "exit_repeg_count": 7,
                }
            ]
        else:
            s["status"]["active_positions"] = [
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "NVDA",
                    "qty": 1.0,
                    "client_order_id": "gen-nvda-1",
                    "exit_repeg_count": 8,
                    "last_exit_repeg_reason": CROSS_SESSION_AH_TO_ON_REASON,
                    "exit_cancel_requested": True,
                    "exit_predecessor_terminal": True,
                    "exit_successor_accepted": True,
                }
            ]
    r_inc, _ = evaluate_samples(inc_rows, interval_sec=5.0)
    assert r_inc["checks"]["C8"]["details"]["cross_session_repeg_observed"] is True
    assert r_inc["checks"]["C8"]["details"]["cross_session_repeg_events"][0]["repeg_outcome"] == (
        "accepted_successor"
    )
    assert (
        r_inc["checks"]["C8"]["details"]["cross_session_repeg_events"][0][
            "proves_final_cancel_or_successor_acceptance"
        ]
        is True
    )

    # 3. Different guard generation (gen-nvda-1 -> gen-nvda-2) does NOT count as same-gen increase
    diff_gen_rows = _build_zero_gap_handover_timeline()
    for idx_s, s in enumerate(diff_gen_rows):
        s["status"]["active_positions"] = [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "qty": 1.0,
                "client_order_id": "gen-nvda-1" if idx_s < 3 else "gen-nvda-2",
                "exit_repeg_count": 7 if idx_s < 3 else 8,
                "last_exit_repeg_reason": (CROSS_SESSION_AH_TO_ON_REASON if idx_s >= 3 else None),
            }
        ]
    r_diff_gen, _ = evaluate_samples(diff_gen_rows, interval_sec=5.0)
    assert r_diff_gen["checks"]["C8"]["details"]["cross_session_repeg_observed"] is False


def test_wave5_item10_duckdb_combined_fingerprint_live_writer_wal_and_missing_copy_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    # 1. Open writer WAL is replayed strictly on disposable temp copy; source & WAL byte-identical
    source = _create_decisions_duckdb(tmp_path / "writer.duckdb", [], wire_orders=[])
    wal = Path(f"{source}.wal")
    real_connect = duckdb.connect
    stamp = _OVERNIGHT_TS.isoformat()
    with real_connect(str(source), config={"threads": 1}) as writer:
        writer.execute(
            "INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?, ?, ?)",
            [
                stamp,
                "ALPACA_LIVE1",
                "only-in-wal",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
            ],
        )
        before = (source.read_bytes(), wal.read_bytes())
        opens: list[Path] = []

        def _spy_copy(path: Any = ":memory:", *args: Any, **kwargs: Any) -> Any:
            if isinstance(path, (str, Path)) and str(path) != ":memory:":
                dest = Path(path).resolve()
                assert dest != source.resolve() and dest.name == "snapshot.duckdb"
                opens.append(dest)
            return real_connect(path, *args, **kwargs)

        monkeypatch.setattr(duckdb, "connect", _spy_copy)
        tables, combined_fp, err = sampler_mod._duckdb_snapshot_tables(source)
        assert err is None and tables is not None and combined_fp is not None
        assert [r["broker_order_id"] for r in tables["paper_wire_orders"]] == ["only-in-wal"]
        assert opens and all(not p.exists() for p in opens)
        assert (source.read_bytes(), wal.read_bytes()) == before

        _, _, db_sources = load_origin_attribution_from_duckdb((source,))
        assert db_sources[0]["db_sha256"] and db_sources[0]["wal_sha256"]
        assert db_sources[0]["combined_fingerprint"] == combined_fp
        assert db_sources[0]["wal_copied"] is True

    # 2. Missing DuckDB path marks UNVERIFIED cleanly without crashing
    missing_db = tmp_path / "does_not_exist.duckdb"
    r_missing, _ = evaluate_samples(
        _build_zero_gap_handover_timeline(),
        interval_sec=5.0,
        decisions_db_paths=(missing_db,),
    )
    assert r_missing["checks"]["C7"]["status"] == "UNVERIFIED"
    assert "DUCKDB_SNAPSHOT_COPY_UNVERIFIED" in r_missing["checks"]["C7"]["reasons"]
    assert r_missing["origin_sources"]["duckdb"][0]["status"] == "UNVERIFIED"


# =============================================================================
# NOESIS-ALPACA-AUDIT Wave 6 Residual C2 / C4-C7 Adversarial Regression Suite
# =============================================================================


def test_wave6_c2_missing_or_non_list_share_protection_table_fails_closed() -> None:
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    # 1. _compact_coverage_doc MUST NOT normalize missing or non-list share_protection_table to []
    base_cov = _make_coverage(generated_at=_OVERNIGHT_TS, session="OVERNIGHT", rows=[])
    cov_missing = dict(base_cov)
    cov_missing.pop("share_protection_table")
    compact_missing = sampler_mod._compact_coverage_doc(cov_missing)
    assert "share_protection_table" not in compact_missing

    for bad_value in (None, {"rows": []}, "bad-table", 42):
        cov_bad = dict(base_cov)
        cov_bad["share_protection_table"] = bad_value
        compact_bad = sampler_mod._compact_coverage_doc(cov_bad)
        assert "share_protection_table" in compact_bad
        assert compact_bad["share_protection_table"] == bad_value

    # 2. Missing share_protection_table fails closed C2 (NEVER NOT_EXERCISED / empty-book PASS!)
    missing_samples = _build_zero_gap_handover_timeline()
    missing_samples[2]["coverage"].pop("share_protection_table")
    r_missing, _ = evaluate_samples(missing_samples, interval_sec=5.0)
    assert r_missing["checks"]["C2"]["status"] == "FAIL"
    assert "MISSING_SHARE_PROTECTION_TABLE" in r_missing["checks"]["C2"]["reasons"]
    assert r_missing["certification_verdict"] == "FAIL"
    assert r_missing["handover_2000_verdict"] == "FAIL"

    # 3. Non-list share_protection_table (None / dict / str) fails closed C2 with explicit reason
    for bad_value in (None, {"account": "ALPACA_LIVE1"}, "[]"):
        bad_samples = _build_zero_gap_handover_timeline()
        bad_samples[2]["coverage"]["share_protection_table"] = bad_value
        r_bad, _ = evaluate_samples(bad_samples, interval_sec=5.0)
        assert r_bad["checks"]["C2"]["status"] == "FAIL"
        assert "INVALID_SHARE_PROTECTION_TABLE_TYPE" in r_bad["checks"]["C2"]["reasons"]
        assert r_bad["certification_verdict"] == "FAIL"
        assert r_bad["handover_2000_verdict"] == "FAIL"


def test_wave6_c4_strict_4tuple_join_rejects_mismatched_dup_missing_and_stale() -> None:
    def _single_c4_case(
        active_positions: list[dict[str, Any]],
        *,
        status_offset_secs: float = 0.0,
    ) -> dict[str, Any]:
        samples = [
            _make_sample(
                i,
                offset_secs=float(i * 5),
                base_ts=_OVERNIGHT_TS,
                coverage=_make_coverage(
                    generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 5),
                    session="OVERNIGHT",
                    rows=[
                        _make_row(
                            account="ALPACA_LIVE1",
                            symbol="NVDA",
                            side="LONG",
                            whole_shares=2,
                            resting_stop_shares=2,
                            synthetically_supervised_shares=2,
                            guard_client_order_id="ticket-live-1",
                        )
                    ],
                ),
                status=_make_status(
                    generated_at=_OVERNIGHT_TS + timedelta(seconds=i * 5 + status_offset_secs),
                    session="OVERNIGHT",
                    active_positions=active_positions,
                ),
            )
            for i in range(3)
        ]
        receipt, _ = evaluate_samples(samples, interval_sec=5.0)
        return receipt

    # 1. Exact 4-tuple (account, symbol, side, client_order_id) with matching qty -> PASS
    r_ok = _single_c4_case(
        [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "client_order_id": "ticket-live-1",
                "qty": 2.0,
            }
        ]
    )
    assert r_ok["checks"]["C4"]["status"] == "PASS"
    assert r_ok["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is True
    assert r_ok["checks"]["C4"]["details"]["guard_identity_unverified"] == []

    # 2. Wrong account + opposite side + different ticket MUST NOT reconcile -> UNVERIFIED
    r_wrong_acct = _single_c4_case(
        [
            {
                "account": "OTHER_ACCOUNT",
                "symbol": "NVDA",
                "side": "SHORT",
                "client_order_id": "different-ticket",
                "qty": 2.0,
            }
        ]
    )
    assert r_wrong_acct["checks"]["C4"]["status"] == "UNVERIFIED"
    assert "C4_GUARD_IDENTITY_OR_QTY_UNVERIFIED" in r_wrong_acct["checks"]["C4"]["reasons"]
    assert r_wrong_acct["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False

    # 3. Same account/symbol/side with different client_order_id (old ticket) -> UNVERIFIED
    r_old_cid = _single_c4_case(
        [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "client_order_id": "old-ticket",
                "qty": 2.0,
            }
        ]
    )
    assert r_old_cid["checks"]["C4"]["status"] == "UNVERIFIED"
    assert r_old_cid["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False

    # 4. Same account/symbol/ticket with opposite side -> UNVERIFIED
    r_opp_side = _single_c4_case(
        [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "SHORT",
                "client_order_id": "ticket-live-1",
                "qty": 2.0,
            }
        ]
    )
    assert r_opp_side["checks"]["C4"]["status"] == "UNVERIFIED"
    assert r_opp_side["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False

    # 5. Duplicate matching 4-tuple rows -> UNVERIFIED (ambiguous identity)
    r_dup = _single_c4_case(
        [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "client_order_id": "ticket-live-1",
                "qty": 2.0,
            },
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "client_order_id": "ticket-live-1",
                "qty": 2.0,
            },
        ]
    )
    assert r_dup["checks"]["C4"]["status"] == "UNVERIFIED"
    assert r_dup["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False
    assert any(
        ev["reason"] == "duplicate_guard_identity"
        for ev in r_dup["checks"]["C4"]["details"]["guard_identity_unverified"]
    )

    # 6. Exact 4-tuple with qty=None -> UNVERIFIED (missing qty cannot reconcile)
    r_none_qty = _single_c4_case(
        [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "client_order_id": "ticket-live-1",
                "qty": None,
            }
        ]
    )
    assert r_none_qty["checks"]["C4"]["status"] == "UNVERIFIED"
    assert r_none_qty["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False

    # 7. Exact 4-tuple with stale status timestamp (-120s) -> UNVERIFIED
    r_stale = _single_c4_case(
        [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "client_order_id": "ticket-live-1",
                "qty": 2.0,
            }
        ],
        status_offset_secs=-120.0,
    )
    assert r_stale["checks"]["C4"]["status"] == "UNVERIFIED"
    assert r_stale["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False

    # 8. Exact 4-tuple with qty=0.0 (unfilled parent) -> FAIL
    r_unfilled = _single_c4_case(
        [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "client_order_id": "ticket-live-1",
                "qty": 0.0,
            }
        ]
    )
    assert r_unfilled["checks"]["C4"]["status"] == "FAIL"
    assert "C4_GUARD_QTY_MISMATCH_OR_UNFILLED_PARENT" in r_unfilled["checks"]["C4"]["reasons"]
    assert r_unfilled["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False


def test_wave6_c5_emits_both_stop_replaces_and_stop_reprices_with_separate_baselines() -> None:
    samples = _build_zero_gap_handover_timeline()
    replaces_seq = [10, 10, 11, 12, 12]
    reprices_seq = [3, 3, 3, 4, 4]
    for idx, s in enumerate(samples):
        s["status"]["account_counters"] = {
            "ALPACA_LIVE1": {
                "stop_replaces": replaces_seq[idx],
                "stop_reprices": reprices_seq[idx],
                "stop_attaches": 1,
                "stop_resizes": 0,
            }
        }
    receipt, _ = evaluate_samples(samples, interval_sec=5.0)
    c5 = receipt["checks"]["C5"]["details"]
    assert c5["stop_counter_baselines"]["ALPACA_LIVE1"]["stop_replaces"] == 10
    assert c5["stop_counter_baselines"]["ALPACA_LIVE1"]["stop_reprices"] == 3
    assert c5["stop_counter_finals"]["ALPACA_LIVE1"]["stop_replaces"] == 12
    assert c5["stop_counter_finals"]["ALPACA_LIVE1"]["stop_reprices"] == 4
    assert c5["stop_counter_deltas"]["ALPACA_LIVE1"]["stop_replaces"] == 2
    assert c5["stop_counter_deltas"]["ALPACA_LIVE1"]["stop_reprices"] == 1
    assert c5["stop_counter_deltas"]["ALPACA_LIVE1"]["stop_attaches"] == 0


def test_wave6_c6_newer_coverage_hold_overrides_older_status_and_unknown_continuity() -> None:
    # 1. Status is 1s OLDER and says held=False; coverage is NEWER and asserts held=True.
    # Newer coverage observation MUST win -> C6 FAIL, final_entry_hold_held=True, conflict logged.
    cov_newer = _build_zero_gap_handover_timeline()
    last = cov_newer[-1]
    t_last = _BASE_TS + timedelta(seconds=20)
    last["status"]["generated_at_utc"] = (t_last - timedelta(seconds=1)).isoformat()
    last["status"]["entry_hold"] = {
        "held": False,
        "cause": None,
        "since_utc": None,
        "positions": [],
        "holds_total": 1,
    }
    last["coverage"]["generated_at_utc"] = t_last.isoformat()
    last["coverage"]["entry_hold"] = {
        "held": True,
        "cause": "PROTECTION_GAP",
        "since_utc": t_last.isoformat(),
        "positions": ["ALPACA_LIVE1:NVDA"],
        "holds_total": 1,
    }
    last["coverage"]["entry_hold_positions"] = ["ALPACA_LIVE1:NVDA"]

    r_cov_newer, _ = evaluate_samples(cov_newer, interval_sec=5.0)
    c6_cov = r_cov_newer["checks"]["C6"]
    assert c6_cov["status"] == "FAIL"
    assert "PERSISTENT_ENTRY_HOLD_NOT_CLEARED" in c6_cov["reasons"]
    assert c6_cov["details"]["final_entry_hold_held"] is True
    assert c6_cov["details"]["final_entry_hold_source"] == "coverage_newer"
    assert len(c6_cov["details"]["entry_hold_conflicts"]) == 1
    assert (
        c6_cov["details"]["entry_hold_conflicts"][0]["selected_authoritative_source"]
        == "coverage_newer"
    )
    assert c6_cov["details"]["entry_hold_conflicts"][0]["coverage_held"] is True
    assert c6_cov["details"]["entry_hold_conflicts"][0]["status_held"] is False
    # No process_epoch emitted -> explicitly record "unknown" (never silently claim continuity)
    assert c6_cov["details"]["process_continuity"] == "unknown"

    # 2. Status is 1s NEWER and says held=False while older coverage says held=True -> status wins
    st_newer = _build_zero_gap_handover_timeline()
    last2 = st_newer[-1]
    last2["coverage"]["generated_at_utc"] = (t_last - timedelta(seconds=1)).isoformat()
    last2["coverage"]["entry_hold"] = {
        "held": True,
        "cause": "PROTECTION_GAP",
        "since_utc": (t_last - timedelta(seconds=1)).isoformat(),
        "positions": ["ALPACA_LIVE1:NVDA"],
        "holds_total": 1,
    }
    last2["status"]["generated_at_utc"] = t_last.isoformat()
    last2["status"]["entry_hold"] = {
        "held": False,
        "cause": None,
        "since_utc": None,
        "positions": [],
        "holds_total": 1,
    }
    r_st_newer, _ = evaluate_samples(st_newer, interval_sec=5.0)
    c6_st = r_st_newer["checks"]["C6"]
    assert c6_st["details"]["final_entry_hold_held"] is False
    assert c6_st["details"]["final_entry_hold_source"] == "status_newer"
    assert len(c6_st["details"]["entry_hold_conflicts"]) == 1
    assert (
        c6_st["details"]["entry_hold_conflicts"][0]["selected_authoritative_source"]
        == "status_newer"
    )


def test_wave6_c7_earlier_lifecycle_wire_cannot_clear_trigger_and_polling_bound_not_zero_latency(
    tmp_path: Path,
) -> None:
    # 1. Earlier lifecycle working exit at t=0s in paper_wire_orders MUST NOT clear a trigger
    #    observed at t=10s after an untriggered sample at t=5s -> C7 stays UNVERIFIED.
    samples = [
        _make_sample(
            0,
            offset_secs=0.0,
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS,
                session="OVERNIGHT",
                rows=[_make_row(guard_client_order_id="ticket-new")],
            ),
            status=_make_status(
                generated_at=_OVERNIGHT_TS,
                session="OVERNIGHT",
                active_positions=[
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "NVDA",
                        "side": "LONG",
                        "qty": 1.0,
                        "client_order_id": "ticket-old",
                        "lifecycle_id": "lc-old",
                        "exit_triggered": False,
                    }
                ],
            ),
        ),
        _make_sample(
            1,
            offset_secs=5.0,
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=5),
                session="OVERNIGHT",
                rows=[_make_row(guard_client_order_id="ticket-new")],
            ),
            status=_make_status(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=5),
                session="OVERNIGHT",
                active_positions=[
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "NVDA",
                        "side": "LONG",
                        "qty": 1.0,
                        "client_order_id": "ticket-new",
                        "lifecycle_id": "lc-new",
                        "exit_triggered": False,
                    }
                ],
            ),
        ),
        _make_sample(
            2,
            offset_secs=10.0,
            base_ts=_OVERNIGHT_TS,
            coverage=_make_coverage(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=10),
                session="OVERNIGHT",
                rows=[_make_row(guard_client_order_id="ticket-new")],
            ),
            status=_make_status(
                generated_at=_OVERNIGHT_TS + timedelta(seconds=10),
                session="OVERNIGHT",
                active_positions=[
                    {
                        "account": "ALPACA_LIVE1",
                        "symbol": "NVDA",
                        "side": "LONG",
                        "qty": 1.0,
                        "client_order_id": "ticket-new",
                        "lifecycle_id": "lc-new",
                        "exit_triggered": True,
                    }
                ],
            ),
        ),
    ]
    old_cycle_db = _create_decisions_duckdb(
        tmp_path / "earlier_lifecycle.duckdb",
        [],
        wire_orders=[
            (
                _OVERNIGHT_TS.isoformat(),
                "ALPACA_LIVE1",
                "exit-other-cycle",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "new",
            )
        ],
    )
    r_early, _ = evaluate_samples(samples, interval_sec=5.0, decisions_db_paths=(old_cycle_db,))
    c7_early = r_early["checks"]["C7"]
    assert c7_early["status"] == "UNVERIFIED"
    assert "MISSING_EXIT_EVIDENCE" in c7_early["reasons"]
    assert len(c7_early["details"]["unmatched_triggered_exits"]) == 1
    assert len(c7_early["details"]["rejected_earlier_lifecycle_wires"]) == 1
    assert (
        c7_early["details"]["rejected_earlier_lifecycle_wires"][0]["reason"]
        == "WIRE_ORDER_PREDATES_TRIGGER"
    )

    # 2. Polling co-observation (exit_triggered=True + exit_in_flight=True at same poll) MUST NOT
    #    claim trigger_to_accepted_secs == 0 as venue latency; it MUST label polling bound instead.
    coobs_samples = _build_zero_gap_handover_timeline()
    coobs_samples[2]["coverage"]["share_protection_table"][0]["exit_in_flight"] = True
    coobs_samples[2]["status"]["active_positions"] = [
        {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "side": "LONG",
            "qty": 1.0,
            "client_order_id": "noesis-scanner-nvda-001",
            "exit_triggered": True,
        }
    ]
    r_coobs, _ = evaluate_samples(coobs_samples, interval_sec=5.0)
    c7_events = r_coobs["checks"]["C7"]["details"]["trigger_to_accepted_events"]
    assert len(c7_events) == 1
    ev = c7_events[0]
    assert ev["trigger_to_accepted_secs"] is None
    assert ev["observed_polling_bound_secs"] == pytest.approx(0.0)
    assert ev["latency_measurement_basis"] == "polling_observation"
    assert ev["accepted_at_utc"] is None
    assert ev["co_observed_exit_in_flight_at_utc"] is not None


# =============================================================================
# SENTINEL-REVIEW Opposite-Family Codex R1 Regression Suite (All 16 P1s)
# =============================================================================


def _build_certified_positive_receipt(
    *,
    base_ts: datetime = _BASE_TS,
    pre_read_utc: str = "2026-12-03T00:50:00+00:00",
) -> dict[str, Any]:
    """Build a fully evidenced positive-control receipt with valid canonical SHA-256."""
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    samples: list[dict[str, Any]] = []
    for i, t in enumerate((0, 5, 10, 15, 20)):
        ts = base_ts + timedelta(seconds=t)
        sess = "AFTER_HOURS" if t < 10 else "OVERNIGHT"
        cov = _make_coverage(generated_at=ts, session=sess, rows=[_make_row()])
        cov["orders_truncated"] = False
        cov["exhaustive_order_book"] = True
        cov["exhaustive_order_book_certified"] = True
        st = _make_status(
            generated_at=ts,
            session=sess,
            active_positions=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "NVDA",
                    "side": "LONG",
                    "qty": 1.0,
                    "client_order_id": "noesis-scanner-nvda-001",
                }
            ],
        )
        st["process_epoch"] = "epoch-live-1"
        samples.append(
            _make_sample(i, offset_secs=float(t), base_ts=base_ts, coverage=cov, status=st)
        )
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": pre_read_utc,
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["certification_verdict"] == "PASS"
    assert receipt["handover_2000_verdict"] == "PASS"
    certified = dict(receipt)
    certified["stage_manifest_protection_gate_passed"] = True
    certified["receipt_sha256"] = canonical_receipt_sha256(certified)
    return certified


def test_codex_r1_p1_01_stage_consumer_rejects_malformed_and_contradictory_receipts() -> None:
    import copy

    base = _build_certified_positive_receipt()
    as_of = "2026-12-03T01:05:00+00:00"
    assert verify_protection_observation_receipt(base, as_of_utc=as_of)["accepted"] is True

    def _mutate(fn: Any) -> dict[str, Any]:
        doc = copy.deepcopy(base)
        fn(doc)
        doc["receipt_sha256"] = canonical_receipt_sha256(doc)
        return doc

    adversarial = {
        "missing_unknown_interval_count": _mutate(lambda d: d.pop("unknown_interval_count")),
        "bool_peak_unprotected": _mutate(lambda d: d.__setitem__("peak_unprotected_shares", True)),
        "inf_peak_unprotected": _mutate(
            lambda d: d.__setitem__("peak_unprotected_shares", float("inf"))
        ),
        "nan_unknown_count": _mutate(
            lambda d: d.__setitem__("unknown_interval_count", float("nan"))
        ),
        "bool_broker_calls_false": _mutate(lambda d: d.__setitem__("broker_calls", False)),
        "verdict_fail": _mutate(lambda d: d.__setitem__("verdict", "FAIL")),
        "nonempty_failed_checks": _mutate(lambda d: d.__setitem__("failed_checks", ["C3"])),
        "positive_breach_count": _mutate(
            lambda d: d.__setitem__("positive_unprotected_samples_count", 1)
        ),
        "all_polls_zero_false": _mutate(
            lambda d: d.__setitem__("observed_zero_unprotected_at_all_polls", False)
        ),
        "live_db_opened_true": _mutate(
            lambda d: d.__setitem__("live_duckdb_opened_during_sampling", True)
        ),
        "contradictory_c2_truncated": _mutate(
            lambda d: d["checks"]["C2"]["details"].__setitem__("orders_truncated_detected", True)
        ),
    }
    for name, bad_doc in adversarial.items():
        res = verify_protection_observation_receipt(bad_doc, as_of_utc=as_of)
        assert res["accepted"] is False, f"{name} must be rejected: {res}"
        assert res["receipt_sha256_valid"] is True
        assert len(res["reasons"]) >= 1


def test_codex_r1_p1_02_stage_consumer_rejects_stale_and_mismatched_window_receipts() -> None:
    # 1. Genuinely dated 2022-12-06 receipt MUST be rejected in Dec 2026 (both default & explicit)
    old_base = datetime(2022, 12, 7, 0, 59, 50, tzinfo=UTC)  # 2022-12-06 19:59:50 ET
    old_receipt = _build_certified_positive_receipt(
        base_ts=old_base,
        pre_read_utc="2022-12-07T00:50:00+00:00",
    )
    res_default = verify_protection_observation_receipt(old_receipt)
    assert res_default["accepted"] is False
    assert "RECEIPT_STALE_OBSERVATION_WINDOW" in res_default["reasons"]

    res_explicit = verify_protection_observation_receipt(
        old_receipt,
        as_of_utc="2026-12-03T01:05:00+00:00",
        max_receipt_age_secs=86400.0,
    )
    assert res_explicit["accepted"] is False
    assert "RECEIPT_STALE_OBSERVATION_WINDOW" in res_explicit["reasons"]

    # 2. Fresh receipt rejected on mismatched expected trading date or window endpoints
    fresh = _build_certified_positive_receipt()
    res_wrong_date = verify_protection_observation_receipt(
        fresh,
        expected_trading_date="2026-12-01",
        as_of_utc="2026-12-03T01:05:00+00:00",
    )
    assert res_wrong_date["accepted"] is False
    assert "EXPECTED_TRADING_DATE_MISMATCH" in res_wrong_date["reasons"]

    res_wrong_end = verify_protection_observation_receipt(
        fresh,
        expected_window_start_utc="2026-12-03T00:59:55+00:00",
        expected_window_end_utc="2026-12-03T01:05:00+00:00",
        as_of_utc="2026-12-03T01:05:00+00:00",
    )
    assert res_wrong_end["accepted"] is False
    assert "EXPECTED_WINDOW_END_NOT_COVERED" in res_wrong_end["reasons"]

    # 3. Fresh receipt matching trading date, endpoints, and as_of_utc is accepted
    res_ok = verify_protection_observation_receipt(
        fresh,
        expected_trading_date="2026-12-02",
        expected_window_start_utc="2026-12-03T00:59:55+00:00",
        expected_window_end_utc="2026-12-03T01:00:05+00:00",
        as_of_utc="2026-12-03T01:05:00+00:00",
        max_receipt_age_secs=3600.0,
    )
    assert res_ok["accepted"] is True
    assert res_ok["reasons"] == []


def test_codex_r1_p1_03_cli_and_config_reject_input_output_path_collisions(
    tmp_path: Path,
) -> None:
    cov = tmp_path / "cov.json"
    st = tmp_path / "st.json"
    trace = tmp_path / "trace.jsonl"
    db = _create_decisions_duckdb(tmp_path / "lane.duckdb", [])
    wal = Path(f"{db}.wal")
    wal.write_bytes(b"WAL-SENTINEL-BYTES")
    cov_orig = json.dumps(_make_coverage(generated_at=_OVERNIGHT_TS, rows=[]))
    st_orig = json.dumps(_make_status(generated_at=_OVERNIGHT_TS))
    trace_orig = json.dumps(_build_zero_gap_handover_timeline()[0]) + "\n"
    cov.write_text(cov_orig, encoding="utf-8")
    st.write_text(st_orig, encoding="utf-8")
    trace.write_text(trace_orig, encoding="utf-8")
    db_orig = db.read_bytes()
    cov_symlink = tmp_path / "cov_alias.json"
    cov_symlink.symlink_to(cov)

    # 1. Replay CLI: --receipt-path colliding with DB, WAL, or replay trace fails BEFORE writing
    for bad_receipt in (db, wal, trace):
        with pytest.raises(SystemExit) as exc_info:
            main(
                [
                    "--replay-jsonl",
                    str(trace),
                    "--decisions-db-path",
                    str(db),
                    "--receipt-path",
                    str(bad_receipt),
                ]
            )
        assert exc_info.value.code != 0
    assert db.read_bytes() == db_orig
    assert wal.read_bytes() == b"WAL-SENTINEL-BYTES"
    assert trace.read_text(encoding="utf-8") == trace_orig

    # 2. Live CLI: --receipt-path or --out-jsonl colliding with coverage (or symlink alias) fails
    for argv in (
        ["--coverage-path", str(cov), "--receipt-path", str(cov), "--max-samples", "1"],
        ["--coverage-path", str(cov), "--out-jsonl", str(cov_symlink), "--max-samples", "1"],
        [
            "--coverage-path",
            str(cov),
            "--status-path",
            str(st),
            "--receipt-path",
            str(st),
            "--max-samples",
            "1",
        ],
    ):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
        assert exc_info.value.code != 0
    assert cov.read_text(encoding="utf-8") == cov_orig
    assert st.read_text(encoding="utf-8") == st_orig

    # 3. SamplerConfig.validate() also raises ValueError before any write
    with pytest.raises(ValueError, match="collides"):
        SamplerConfig(coverage_path=cov, out_jsonl=cov_symlink, max_samples=1).validate()


def test_codex_r1_p1_04_torn_one_byte_and_garbage_wal_fail_closed_unverified(
    tmp_path: Path,
) -> None:
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    source = _create_decisions_duckdb(tmp_path / "wal_src.duckdb", [])
    wal_src = Path(f"{source}.wal")
    with duckdb.connect(str(source), config={"threads": 1}) as writer:
        writer.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id, symbol, side, origin, entry_authority, adopted_external, closed_at) "
            "VALUES ('cid-wal-1', 'NVDA', 'LONG', 'TREND_ALIGNED_LONG', 'AUTONOMOUS', FALSE, NULL)"
        )
        db_bytes = source.read_bytes()
        valid_wal_bytes = wal_src.read_bytes()

    assert len(valid_wal_bytes) > 10
    # Valid WAL copy recovers the committed row cleanly
    ok_db = tmp_path / "ok.duckdb"
    ok_db.write_bytes(db_bytes)
    Path(f"{ok_db}.wal").write_bytes(valid_wal_bytes)
    ok_meta = sampler_mod._duckdb_snapshot_tables_with_meta(ok_db)
    assert ok_meta["error"] is None and ok_meta["tables"] is not None
    assert len(ok_meta["tables"]["paper_entry_decisions"]) == 1

    # Torn (missing last byte), 1-byte, and garbage WALs MUST fail closed as UNVERIFIED!
    for label, bad_wal in (
        ("torn_minus_1", valid_wal_bytes[:-1]),
        ("one_byte_0x64", b"\x64"),
        ("garbage", b"NOT_A_VALID_DUCKDB_WAL_FILE_PAYLOAD"),
    ):
        bad_db = tmp_path / f"{label}.duckdb"
        bad_db.write_bytes(db_bytes)
        Path(f"{bad_db}.wal").write_bytes(bad_wal)
        receipt, _ = evaluate_samples(
            _build_zero_gap_handover_timeline(exhaustive_order_book=True),
            interval_sec=5.0,
            decisions_db_paths=(bad_db,),
            durable_event_sequence_verified=True,
        )
        assert receipt["origin_sources"]["duckdb"][0]["ok"] is False, label
        assert receipt["origin_sources"]["duckdb"][0]["status"] == "UNVERIFIED", label
        assert receipt["checks"]["C7"]["status"] == "UNVERIFIED", label
        assert "DUCKDB_SNAPSHOT_COPY_UNVERIFIED" in receipt["checks"]["C7"]["reasons"], label
        assert receipt["certification_verdict"] != "PASS", label


def test_codex_r1_p1_05_c1_never_certifies_pre_boundary_195954_to_195959_handover() -> None:
    # 19:59:54 ET labeled AFTER_HOURS + 19:59:59 ET labeled OVERNIGHT (both strictly < 20:00 ET!)
    t0 = datetime(2026, 12, 3, 0, 59, 54, tzinfo=UTC)  # 19:59:54 ET
    t1 = datetime(2026, 12, 3, 0, 59, 59, tzinfo=UTC)  # 19:59:59 ET (still BEFORE 20:00 ET!)
    samples = []
    for i, (ts, sess) in enumerate(((t0, "AFTER_HOURS"), (t1, "OVERNIGHT"))):
        cov = _make_coverage(generated_at=ts, session=sess, rows=[_make_row()])
        cov["orders_truncated"] = False
        cov["exhaustive_order_book"] = True
        cov["exhaustive_order_book_certified"] = True
        st = _make_status(
            generated_at=ts,
            session=sess,
            active_positions=[
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "NVDA",
                    "side": "LONG",
                    "qty": 1.0,
                    "client_order_id": "noesis-scanner-nvda-001",
                }
            ],
        )
        samples.append(
            _make_sample(i, offset_secs=float(i * 5), base_ts=t0, coverage=cov, status=st)
        )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
        pre_handover_eligibility={
            "ALPACA_LIVE1:NVDA": {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "read_at_utc": "2026-12-03T00:50:00+00:00",
                "tradable": True,
                "overnight_tradable": True,
                "overnight_halted": False,
            }
        },
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["overnight_handover_observed"] is False
    assert receipt["checks"]["C1"]["status"] == "FAIL"
    assert "MISSING_AFTER_HOURS_TO_OVERNIGHT_TRANSITION" in receipt["checks"]["C1"]["reasons"]
    assert receipt["certification_verdict"] == "FAIL"
    assert receipt["handover_2000_verdict"] == "FAIL"


def test_codex_r1_p1_06_c2_rejects_missing_schema_and_scalar_truncation_flag() -> None:
    # 1. Missing schema_version fails closed C2
    missing_schema = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    missing_schema[2]["coverage"].pop("schema_version")
    r_noschema, _ = evaluate_samples(missing_schema, interval_sec=5.0)
    assert r_noschema["checks"]["C2"]["status"] == "FAIL"
    assert "COVERAGE_SCHEMA_INVALID" in r_noschema["checks"]["C2"]["reasons"]

    # 2. Scalar completeness_flags="ORDERS_TRUNCATED" fails closed C2 even with exhaustive flags
    scalar_trunc = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    scalar_trunc[2]["coverage"]["completeness_flags"] = "ORDERS_TRUNCATED"
    r_scalar, _ = evaluate_samples(scalar_trunc, interval_sec=5.0)
    assert r_scalar["checks"]["C2"]["status"] == "FAIL"
    assert "ORDERS_TRUNCATED" in r_scalar["checks"]["C2"]["reasons"]
    assert "COVERAGE_SCHEMA_INVALID" in r_scalar["checks"]["C2"]["reasons"]
    assert r_scalar["checks"]["C2"]["details"]["exhaustive_order_book_certified"] is False


def test_codex_r1_p1_07_row_vs_aggregate_and_null_quantity_fail_closed() -> None:
    # 1. Row unprotected_shares_count=1 while top-level aggregate stays 0 -> C3 FAIL + peak=1
    row_breach = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    row_breach[2]["coverage"]["share_protection_table"][0]["unprotected_shares_count"] = 1
    row_breach[2]["coverage"]["share_protection_table"][0]["synthetically_supervised_shares"] = 0
    row_breach[2]["coverage"]["unprotected_shares_count"] = 0
    r_row, _ = evaluate_samples(row_breach, interval_sec=5.0, durable_event_sequence_verified=True)
    assert r_row["peak_unprotected_shares"] == 1
    assert r_row["positive_unprotected_samples_count"] == 1
    assert r_row["continuous_invariant_breach_observed"] is True
    assert r_row["checks"]["C3"]["status"] == "FAIL"
    assert r_row["checks"]["C2"]["status"] == "FAIL"
    assert "ROW_AGGREGATE_SHARE_MISMATCH" in r_row["checks"]["C2"]["reasons"]

    # 2. Null row count fails closed C2/C4 and breaks continuous_zero_unprotected_held
    null_row = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    null_row[2]["coverage"]["share_protection_table"][0]["unprotected_shares_count"] = None
    r_null, _ = evaluate_samples(null_row, interval_sec=5.0, durable_event_sequence_verified=True)
    assert r_null["checks"]["C2"]["status"] == "FAIL"
    assert r_null["checks"]["C4"]["status"] == "FAIL"
    assert r_null["continuous_zero_unprotected_held"] is False

    # 3. Empty table claiming position_shares_total=1 fails closed C2 & C4
    empty_claim = _build_zero_gap_handover_timeline(exhaustive_order_book=True, rows_override=[])
    empty_claim[2]["coverage"]["position_shares_total"] = 1
    empty_claim[2]["coverage"]["synthetically_supervised_shares"] = 1
    r_empty_claim, _ = evaluate_samples(empty_claim, interval_sec=5.0)
    assert r_empty_claim["checks"]["C2"]["status"] == "FAIL"
    assert "ROW_AGGREGATE_SHARE_MISMATCH" in r_empty_claim["checks"]["C2"]["reasons"]
    assert r_empty_claim["checks"]["C4"]["status"] == "FAIL"

    # 4. Null broker position_qty on row fails closed R13 & C4
    null_qty = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    null_qty[2]["coverage"]["share_protection_table"][0]["position_qty"] = None
    r_null_qty, _ = evaluate_samples(null_qty, interval_sec=5.0)
    assert r_null_qty["checks"]["R13"]["status"] == "FAIL"
    assert r_null_qty["checks"]["C4"]["status"] == "FAIL"
    assert r_null_qty["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False


def test_codex_r1_p1_08_polling_5s_bound_clock_integrity_and_sample_index_gaps() -> None:
    # 1. 6.0s gap with interval_sec=5.0 MUST record unknown interval & fail C2 (strict <= 5s!)
    gap6 = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for s in gap6[3:]:
        s["sampled_at_mono_secs"] += 1.0
        dt = datetime.fromisoformat(s["sampled_at_utc"]) + timedelta(seconds=1)
        s["sampled_at_utc"] = dt.isoformat()
        s["coverage"]["generated_at_utc"] = dt.isoformat()
        s["status"]["generated_at_utc"] = dt.isoformat()
    r_gap6, _ = evaluate_samples(gap6, interval_sec=5.0, durable_event_sequence_verified=True)
    assert r_gap6["unknown_interval_count"] >= 1
    assert r_gap6["checks"]["C2"]["status"] == "FAIL"
    assert "IRREGULAR_POLL_GAP" in r_gap6["checks"]["C2"]["reasons"]
    assert r_gap6["checks"]["C3"]["status"] != "PASS"

    # 2. Regressing monotonic clock -> CLOCK_INTEGRITY_BROKEN & unknown interval
    reg = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    reg[2]["sampled_at_mono_secs"] = reg[1]["sampled_at_mono_secs"] - 2.0
    r_reg, _ = evaluate_samples(reg, interval_sec=5.0, durable_event_sequence_verified=True)
    assert r_reg["unknown_interval_count"] >= 1
    assert r_reg["checks"]["C2"]["status"] == "FAIL"
    assert "CLOCK_INTEGRITY_BROKEN" in r_reg["checks"]["C2"]["reasons"]
    assert r_reg["checks"]["C3"]["status"] != "PASS"

    # 3. NaN monotonic clock -> CLOCK_INTEGRITY_BROKEN & unknown interval
    nan_clk = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    nan_clk[2]["sampled_at_mono_secs"] = float("nan")
    r_nan, _ = evaluate_samples(nan_clk, interval_sec=5.0, durable_event_sequence_verified=True)
    assert r_nan["unknown_interval_count"] >= 1
    assert r_nan["checks"]["C2"]["status"] == "FAIL"
    assert "CLOCK_INTEGRITY_BROKEN" in r_nan["checks"]["C2"]["reasons"]

    # 4. Skipped sample_index (0, 1, 3, 4) -> SAMPLE_INDEX_GAP_OR_INVALID & unknown interval
    skip = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    skip[2]["sample_index"] = 3
    skip[3]["sample_index"] = 4
    skip[4]["sample_index"] = 5
    r_skip, _ = evaluate_samples(skip, interval_sec=5.0, durable_event_sequence_verified=True)
    assert r_skip["unknown_interval_count"] >= 1
    assert r_skip["checks"]["C2"]["status"] == "FAIL"
    assert "SAMPLE_INDEX_GAP_OR_INVALID" in r_skip["checks"]["C2"]["reasons"]
    assert r_skip["checks"]["C3"]["status"] != "PASS"


def test_codex_r1_p1_09_strict_bool_api_rejects_string_false_and_binds_evidence(
    tmp_path: Path,
) -> None:
    clean = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(s) + "\n" for s in clean), encoding="utf-8")

    # 1. Truthy string "false" MUST raise TypeError at every public API boundary
    bad_bool: Any = "false"
    with pytest.raises(TypeError, match="strict bool"):
        evaluate_samples(clean, interval_sec=5.0, durable_event_sequence_verified=bad_bool)
    with pytest.raises(TypeError, match="strict bool"):
        evaluate_jsonl_trace(trace, interval_sec=5.0, durable_event_sequence_verified=bad_bool)
    with pytest.raises(TypeError, match="strict bool"):
        SamplerConfig(durable_event_sequence_verified=bad_bool).validate()

    # 2. Positive durable_event_sequence_verified=True cannot pass C3/C5 when C2 is UNVERIFIED
    non_exh = _build_zero_gap_handover_timeline(exhaustive_order_book=False)
    r_non_exh, _ = evaluate_samples(non_exh, interval_sec=5.0, durable_event_sequence_verified=True)
    assert r_non_exh["checks"]["C2"]["status"] == "UNVERIFIED"
    assert r_non_exh["continuous_zero_unprotected_held"] is False
    assert r_non_exh["checks"]["C3"]["status"] == "UNVERIFIED"
    assert r_non_exh["checks"]["C5"]["status"] == "UNVERIFIED"


def test_codex_r1_p1_10_incomplete_audit_keeps_open_gap_open_in_stream_and_replay(
    tmp_path: Path,
) -> None:
    cov_file = tmp_path / "cov.json"
    st_file = tmp_path / "st.json"
    out_jsonl = tmp_path / "stream.jsonl"
    clock = [0.0]

    gap_row = _make_row(
        synthetically_supervised_shares=0,
        unprotected_shares_count=1,
        mode="UNPROTECTED:DATA_STALE",
        unprotected_reason="DATA_STALE",
    )

    def _write_tick(step: int) -> None:
        ts = _OVERNIGHT_TS + timedelta(seconds=step * 5.0)
        if step == 0:
            cov = _make_coverage(generated_at=ts, session="OVERNIGHT", rows=[_make_row()])
        elif step == 1:
            cov = _make_coverage(generated_at=ts, session="OVERNIGHT", rows=[gap_row])
        else:
            # Readable but incomplete audit: account unread and empty table!
            cov = _make_coverage(
                generated_at=ts,
                session="OVERNIGHT",
                rows=[],
                complete=False,
                accounts_not_read=["ALPACA_LIVE1"],
            )
        st = _make_status(generated_at=ts, session="OVERNIGHT")
        cov_file.write_text(json.dumps(cov), encoding="utf-8")
        st_file.write_text(json.dumps(st), encoding="utf-8")
        import os

        ns = int(1_700_000_000_000_000_000 + step * 5_000_000_000)
        os.utime(cov_file, ns=(ns, ns))
        os.utime(st_file, ns=(ns, ns))

    step_idx = [0]
    _write_tick(0)

    def _wait(secs: float) -> None:
        clock[0] += secs
        step_idx[0] += 1
        _write_tick(step_idx[0])

    receipt = run_observation_window(
        SamplerConfig(
            coverage_path=cov_file,
            status_path=st_file,
            out_jsonl=out_jsonl,
            interval_sec=5.0,
            max_samples=3,
        ),
        clock_utc=lambda: _OVERNIGHT_TS + timedelta(seconds=clock[0]),
        clock_mono=lambda: 1000.0 + clock[0],
        wait_fn=_wait,
    )
    # 1. Persisted JSONL stream MUST NOT emit CLOSE on the incomplete unread-account audit!
    stream_records = [
        json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    stream_transitions = [
        r["transition"] for r in stream_records if r.get("record_type") == "gap_transition"
    ]
    assert stream_transitions == ["OPEN"]

    # 2. Replay evaluator MUST also keep the gap still_open=True and interval_status="unknown"
    replay_receipt, replay_transitions = evaluate_jsonl_trace(out_jsonl, interval_sec=5.0)
    assert [t["transition"] for t in replay_transitions] == ["OPEN"]
    assert receipt["gap_episodes"][0]["still_open"] is True
    assert receipt["gap_episodes"][0]["interval_status"] == "unknown"
    assert replay_receipt["gap_episodes"][0]["still_open"] is True
    assert "UNCLOSED_GAP_AT_WINDOW_END" in replay_receipt["checks"]["C3"]["reasons"]


def test_codex_r1_p1_11_missing_status_ts_and_nan_guard_price_age_fail_closed() -> None:
    # 1. Remove status.generated_at_utc at ONE overnight poll -> C4 & C6 BOTH UNVERIFIED
    missing_st_ts = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    missing_st_ts[3]["status"].pop("generated_at_utc")
    r_no_ts, _ = evaluate_samples(
        missing_st_ts, interval_sec=5.0, durable_event_sequence_verified=True
    )
    assert r_no_ts["checks"]["C4"]["status"] == "UNVERIFIED"
    assert r_no_ts["checks"]["C4"]["details"]["guard_parent_fill_reconciled"] is False
    assert r_no_ts["checks"]["C6"]["status"] == "UNVERIFIED"
    assert "STATUS_TIMESTAMP_MISSING_UNVERIFIED" in r_no_ts["checks"]["C6"]["reasons"]

    # 2. NaN / Inf / missing guard_price_age_secs -> BOTH C4 & C6 UNVERIFIED
    for bad_age in (float("nan"), float("inf"), None):
        bad_age_samples = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
        bad_age_samples[3]["coverage"]["share_protection_table"][0]["guard_price_age_secs"] = (
            bad_age
        )
        r_age, _ = evaluate_samples(
            bad_age_samples, interval_sec=5.0, durable_event_sequence_verified=True
        )
        assert r_age["checks"]["C4"]["status"] == "UNVERIFIED", repr(bad_age)
        assert "GUARD_PRICE_AGE_UNVERIFIED" in r_age["checks"]["C4"]["reasons"], repr(bad_age)
        assert r_age["checks"]["C6"]["status"] == "UNVERIFIED", repr(bad_age)
        assert "GUARD_PRICE_AGE_UNVERIFIED" in r_age["checks"]["C6"]["reasons"], repr(bad_age)


def test_codex_r1_p1_12_unattributed_overnight_stop_reprices_counter_blocks_c5() -> None:
    samples = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for idx, s in enumerate(samples):
        s["status"]["account_counters"] = {
            "ALPACA_LIVE1": {
                "stop_reprices": 1 if idx >= 3 else 0,
                "stop_replaces": 0,
                "stop_attaches": 1,
            }
        }
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
        pre_handover_eligibility={
            "ALPACA_LIVE1:NVDA": {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "read_at_utc": "2026-12-03T00:50:00+00:00",
                "tradable": True,
                "overnight_tradable": True,
                "overnight_halted": False,
            }
        },
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    c5 = receipt["checks"]["C5"]
    assert c5["status"] == "UNVERIFIED"
    assert "UNEXPLAINED_STOP_COUNTER_INCREASE" in c5["reasons"]
    assert c5["details"]["stop_counter_deltas"]["ALPACA_LIVE1"]["stop_reprices"] == 1
    assert len(c5["details"]["unexplained_counter_increases"]) == 1
    assert receipt["certification_verdict"] != "PASS"


def test_codex_r1_p1_13_partial_epoch_coverage_and_pid_only_do_not_pass_c6_continuity() -> None:
    # 1. Partial epoch coverage: A, A, missing, A, A -> partial_epoch_coverage & C6 UNVERIFIED
    partial = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for idx, s in enumerate(partial):
        if idx != 2:
            s["status"]["process_epoch"] = "epoch-A"
    r_partial, _ = evaluate_samples(partial, interval_sec=5.0)
    assert r_partial["checks"]["C6"]["details"]["process_continuity"] == "partial_epoch_coverage"
    assert r_partial["checks"]["C6"]["details"]["process_epoch_missing_polls"] == 1
    assert r_partial["checks"]["C6"]["status"] == "UNVERIFIED"
    assert "PROCESS_EPOCH_PARTIAL_COVERAGE" in r_partial["checks"]["C6"]["reasons"]

    # 2. PID 123 alone on all polls -> pid_only_unverified & C6 UNVERIFIED
    pid_only = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for s in pid_only:
        s["status"]["pid"] = 123
    r_pid, _ = evaluate_samples(pid_only, interval_sec=5.0)
    assert r_pid["checks"]["C6"]["details"]["process_continuity"] == "pid_only_unverified"
    assert r_pid["checks"]["C6"]["status"] == "UNVERIFIED"
    assert "PROCESS_CONTINUITY_PID_ONLY_UNVERIFIED" in r_pid["checks"]["C6"]["reasons"]

    # 3. Complete constant process_epoch across ALL polls -> single_epoch_observed & C6 PASS
    full_epoch = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for s in full_epoch:
        s["status"]["process_epoch"] = "epoch-A"
    r_full, _ = evaluate_samples(full_epoch, interval_sec=5.0)
    assert r_full["checks"]["C6"]["details"]["process_continuity"] == "single_epoch_observed"
    assert r_full["checks"]["C6"]["status"] == "PASS"


def test_codex_r1_p1_14_c7_rejects_unbound_acausal_and_post_window_wires(tmp_path: Path) -> None:
    # 1. Status trigger MUST NOT clear on a wire lacking a shared lifecycle/exit ID
    samples = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for s in samples[2:]:
        s["status"]["active_positions"][0]["exit_triggered"] = True
    unbound_db = _create_decisions_duckdb(
        tmp_path / "unbound.duckdb",
        [],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=11)).isoformat(),
                "ALPACA_LIVE1",
                "wire-no-shared-id",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
            )
        ],
    )
    r_unbound, _ = evaluate_samples(samples, interval_sec=5.0, decisions_db_paths=(unbound_db,))
    assert r_unbound["checks"]["C7"]["status"] == "UNVERIFIED"
    assert len(r_unbound["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1

    # 2. Journal trigger: wire 1s BEFORE exact trigger MUST NOT match or yield 0 latency!
    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()
    pre_wire_ts = (_BASE_TS + timedelta(seconds=11)).isoformat()
    acausal_db = _create_decisions_duckdb(
        tmp_path / "acausal.duckdb",
        [],
        supervised_stops=[(trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "ord-ac-1")],
        wire_orders=[
            (
                pre_wire_ts,
                "ALPACA_LIVE1",
                "ord-ac-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
                "noesis-scanner-nvda-001",
            )
        ],
    )
    r_acausal, _ = evaluate_samples(
        _build_zero_gap_handover_timeline(exhaustive_order_book=True),
        interval_sec=5.0,
        decisions_db_paths=(acausal_db,),
    )
    assert r_acausal["checks"]["C7"]["status"] == "UNVERIFIED"
    assert (
        r_acausal["checks"]["C7"]["details"]["trigger_to_accepted_events"][0][
            "trigger_to_accepted_secs"
        ]
        is None
    )

    # 3. Journal trigger: wire 60s AFTER trigger when observation ended at +20s MUST NOT match!
    post_win_ts = (_BASE_TS + timedelta(seconds=72)).isoformat()
    post_win_db = _create_decisions_duckdb(
        tmp_path / "post_win.duckdb",
        [],
        supervised_stops=[(trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "ord-pw-1")],
        wire_orders=[
            (
                post_win_ts,
                "ALPACA_LIVE1",
                "ord-pw-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
                "noesis-scanner-nvda-001",
            )
        ],
    )
    r_post, _ = evaluate_samples(
        _build_zero_gap_handover_timeline(exhaustive_order_book=True),
        interval_sec=5.0,
        decisions_db_paths=(post_win_db,),
    )
    assert r_post["checks"]["C7"]["status"] == "UNVERIFIED"
    assert len(r_post["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1

    # 4. Journal trigger lacking any shared ID with wire MUST NOT match!
    journal_unbound_db = _create_decisions_duckdb(
        tmp_path / "journal_unbound.duckdb",
        [],
        supervised_stops=[(trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED")],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=13)).isoformat(),
                "ALPACA_LIVE1",
                "ord-other",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
            )
        ],
    )
    r_junb, _ = evaluate_samples(
        _build_zero_gap_handover_timeline(exhaustive_order_book=True),
        interval_sec=5.0,
        decisions_db_paths=(journal_unbound_db,),
    )
    assert r_junb["checks"]["C7"]["status"] == "UNVERIFIED"


def test_codex_r1_p1_15_c7_tracks_subsequent_guard_generation_on_same_account_symbol(
    tmp_path: Path,
) -> None:
    # Guard A triggers at t=10s (with accepted bound wire A), then Guard B triggers at t=20s
    # on the SAME (ALPACA_LIVE1, NVDA) without a second wire -> C7 MUST be UNVERIFIED!
    samples = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    # t=0,5: guard-A clear; t=10: guard-A triggered; t=15: guard-B clear; t=20: guard-B triggered
    specs = [
        ("guard-A", False, None),
        ("guard-A", False, None),
        ("guard-A", True, "wire-guard-A"),
        ("guard-B", False, None),
        ("guard-B", True, None),
    ]
    for idx, (cid, trig, exit_oid) in enumerate(specs):
        samples[idx]["coverage"]["share_protection_table"][0]["guard_client_order_id"] = cid
        pos: dict[str, Any] = {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "side": "LONG",
            "qty": 1.0,
            "client_order_id": cid,
            "exit_triggered": trig,
        }
        if exit_oid is not None:
            pos["broker_exit_order"] = exit_oid
        samples[idx]["status"]["active_positions"] = [pos]

    db_only_a = _create_decisions_duckdb(
        tmp_path / "only_guard_a.duckdb",
        [],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=11)).isoformat(),
                "ALPACA_LIVE1",
                "wire-guard-A",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
                "guard-A",
            )
        ],
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map={"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}},
        pre_handover_eligibility={
            "ALPACA_LIVE1:NVDA": {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "read_at_utc": "2026-12-03T00:50:00+00:00",
                "tradable": True,
                "overnight_tradable": True,
                "overnight_halted": False,
            }
        },
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(db_only_a,),
    )
    c7 = receipt["checks"]["C7"]
    assert c7["status"] == "UNVERIFIED"
    assert len(c7["details"]["unmatched_triggered_exits"]) == 1
    assert c7["details"]["unmatched_triggered_exits"][0]["generation_id"] == "guard-B"
    assert receipt["handover_2000_verdict"] != "PASS"


def test_codex_r1_p1_16_c8_rejects_missing_generation_and_missing_baseline() -> None:
    # 1. 7 -> 8 without ANY explicit generation ID MUST NOT register cross_session_repeg_observed
    no_gen = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for idx, s in enumerate(no_gen):
        s["status"]["active_positions"] = [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "qty": 1.0,
                "exit_repeg_count": 7 if idx < 3 else 8,
                "last_exit_repeg_reason": CROSS_SESSION_AH_TO_ON_REASON if idx >= 3 else None,
            }
        ]
    r_nogen, _ = evaluate_samples(no_gen, interval_sec=5.0)
    assert r_nogen["checks"]["C8"]["details"]["cross_session_repeg_observed"] is False
    assert r_nogen["checks"]["C8"]["details"]["cross_session_repeg_count_rose"] is False

    # 2. Known guard with missing baseline (None) followed by 8 MUST NOT fabricate 0 -> 8 rise!
    no_base = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for idx, s in enumerate(no_base):
        pos: dict[str, Any] = {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "side": "LONG",
            "qty": 1.0,
            "client_order_id": "gen-nvda-known",
        }
        if idx >= 3:
            pos["exit_repeg_count"] = 8
            pos["last_exit_repeg_reason"] = CROSS_SESSION_AH_TO_ON_REASON
        s["status"]["active_positions"] = [pos]
    r_nobase, _ = evaluate_samples(no_base, interval_sec=5.0)
    assert r_nobase["checks"]["C8"]["details"]["cross_session_repeg_observed"] is False
    assert r_nobase["checks"]["C8"]["details"]["cross_session_repeg_count_rose"] is False


# =============================================================================
# SENTINEL-REVIEW Opposite-Family Codex R2 Regression Suite (F01-F17)
# =============================================================================


def test_codex_r2_f01_stage_consumer_rejects_contradictory_lists_and_gate_details() -> None:
    import copy

    base = _build_certified_positive_receipt()
    as_of = "2026-12-03T01:05:00+00:00"
    assert verify_protection_observation_receipt(base, as_of_utc=as_of)["accepted"] is True

    def _mutate(fn: Any) -> dict[str, Any]:
        doc = copy.deepcopy(base)
        fn(doc)
        doc["receipt_sha256"] = canonical_receipt_sha256(doc)
        return doc

    cases: list[tuple[str, Any, str]] = [
        (
            "nonempty_gap_episodes_with_count_zero",
            lambda d: d.__setitem__(
                "gap_episodes",
                [{"symbol": "NVDA", "still_open": True, "duration_secs": 5.0}],
            ),
            "CONTINUOUS_ZERO_UNPROTECTED_NOT_HELD",
        ),
        (
            "nonempty_unknown_intervals_list",
            lambda d: d.__setitem__("unknown_intervals", [{"duration_secs": 5.0}]),
            "UNKNOWN_INTERVALS_PRESENT",
        ),
        (
            "nonempty_positive_unprotected_samples_list",
            lambda d: d.__setitem__("positive_unprotected_samples", [{"sample_index": 1}]),
            "CONTINUOUS_ZERO_UNPROTECTED_NOT_HELD",
        ),
        (
            "c5_unexplained_reprice_with_pass_status",
            lambda d: d["checks"]["C5"]["details"].__setitem__(
                "unexplained_counter_increases", [{"counter": "repriced", "delta": 1}]
            ),
            "GATE_C5_DETAILS_CONTRADICTORY",
        ),
        (
            "c5_empty_details_dict",
            lambda d: d["checks"]["C5"].__setitem__("details", {}),
            "GATE_C5_DETAILS_MISSING",
        ),
        (
            "c3_durable_false_with_pass_status",
            lambda d: d["checks"]["C3"]["details"].__setitem__(
                "durable_event_sequence_verified", False
            ),
            "GATE_C3_DETAILS_CONTRADICTORY",
        ),
        (
            "c3_durable_proof_effective_false",
            lambda d: d["checks"]["C3"]["details"].__setitem__(
                "durable_event_proof_effective", False
            ),
            "GATE_C3_DETAILS_CONTRADICTORY",
        ),
        (
            "file_identity_violations_nonempty",
            lambda d: d["file_identity"].__setitem__("violations", ["WRONG_ENV"]),
            "FILE_IDENTITY_VIOLATIONS_NON_EMPTY",
        ),
        (
            "c6_process_continuity_unknown",
            lambda d: d["checks"]["C6"]["details"].__setitem__("process_continuity", "unknown"),
            "GATE_C6_DETAILS_CONTRADICTORY",
        ),
    ]
    for label, fn, expected_code in cases:
        res = verify_protection_observation_receipt(_mutate(fn), as_of_utc=as_of)
        assert res["accepted"] is False, f"{label} must be rejected: {res}"
        assert expected_code in res["reasons"], f"{label}: expected {expected_code} in {res}"


def test_codex_r2_f02_stage_consumer_rejects_future_receipt_on_default_and_explicit_clock() -> None:
    future_base = _build_certified_positive_receipt(
        base_ts=datetime(2030, 12, 3, 0, 59, 50, tzinfo=UTC),
        pre_read_utc="2030-12-03T00:50:00+00:00",
    )
    # Default system clock MUST reject a Dec 2030 future receipt!
    res_default = verify_protection_observation_receipt(future_base)
    assert res_default["accepted"] is False
    assert "RECEIPT_FUTURE_OBSERVATION_WINDOW" in res_default["reasons"]

    # Explicit earlier as_of_utc MUST also reject it!
    res_explicit = verify_protection_observation_receipt(
        future_base, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert res_explicit["accepted"] is False
    assert "RECEIPT_FUTURE_OBSERVATION_WINDOW" in res_explicit["reasons"]


def test_codex_r2_f03_stage_consumer_rejects_stretched_window_end_utc() -> None:
    import copy

    old_base = _build_certified_positive_receipt(
        base_ts=datetime(2022, 12, 6, 0, 59, 50, tzinfo=UTC),
        pre_read_utc="2022-12-06T00:50:00+00:00",
    )
    stretched = copy.deepcopy(old_base)
    stretched["window_end_utc"] = "2026-12-03T01:00:10+00:00"
    stretched["receipt_sha256"] = canonical_receipt_sha256(stretched)

    res = verify_protection_observation_receipt(stretched, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "OBSERVATION_WINDOW_DURATION_INCONSISTENT" in res["reasons"]


def test_codex_r2_f04_replay_cli_protects_coverage_and_status_paths_from_overwrite(
    tmp_path: Path,
) -> None:
    cov = tmp_path / "cov.json"
    st = tmp_path / "st.json"
    trace = tmp_path / "trace.jsonl"
    cov_orig = json.dumps(_make_coverage(generated_at=_OVERNIGHT_TS, rows=[]))
    st_orig = json.dumps(_make_status(generated_at=_OVERNIGHT_TS))
    trace.write_text(
        "".join(json.dumps(s) + "\n" for s in _build_zero_gap_handover_timeline()),
        encoding="utf-8",
    )
    cov.write_text(cov_orig, encoding="utf-8")
    st.write_text(st_orig, encoding="utf-8")

    # Replay mode with --receipt-path pointing to --coverage-path MUST fail BEFORE writing!
    with pytest.raises(SystemExit) as exc1:
        main(
            [
                "--replay-jsonl",
                str(trace),
                "--coverage-path",
                str(cov),
                "--status-path",
                str(st),
                "--receipt-path",
                str(cov),
            ]
        )
    assert exc1.value.code != 0
    assert cov.read_text(encoding="utf-8") == cov_orig

    # Replay mode with --receipt-path pointing to --status-path MUST fail BEFORE writing!
    with pytest.raises(SystemExit) as exc2:
        main(
            [
                "--replay-jsonl",
                str(trace),
                "--coverage-path",
                str(cov),
                "--status-path",
                str(st),
                "--receipt-path",
                str(st),
            ]
        )
    assert exc2.value.code != 0
    assert st.read_text(encoding="utf-8") == st_orig


def test_codex_r2_f05_symlink_duckdb_finds_physical_wal_and_rejects_ambiguous_or_colliding_wal(
    tmp_path: Path,
) -> None:
    real_dir = tmp_path / "real_store"
    alias_dir = tmp_path / "alias_store"
    real_dir.mkdir()
    alias_dir.mkdir()
    real_db = real_dir / "paper_lane_live1.duckdb"

    # Open a live DuckDB writer and commit a TRIGGERED stop row so uncommitted WAL frames exist
    # on physical real_db.wal while an alias symlink points to real_db from alias_dir!
    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()
    conn = duckdb.connect(str(real_db))
    try:
        conn.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "origin VARCHAR, entry_authority VARCHAR, adopted_external BOOLEAN, "
            "closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        conn.execute(
            "CREATE TABLE paper_supervised_stops ("
            "ts_utc VARCHAR, account VARCHAR, symbol VARCHAR, session VARCHAR, "
            "status VARCHAR, broker_order_id VARCHAR)"
        )
        conn.execute(
            "CREATE TABLE paper_wire_orders ("
            "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
            "order_type VARCHAR, status VARCHAR, client_order_id VARCHAR)"
        )
        conn.execute("CHECKPOINT")
        # Insert a triggered stop WITHOUT checkpointing so it sits in physical real_db.wal!
        conn.execute(
            "INSERT INTO paper_supervised_stops VALUES (?, ?, ?, ?, ?, ?)",
            [trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "stop-wal-99"],
        )

        db_symlink = alias_dir / "lane_link.duckdb"
        db_symlink.symlink_to(real_db)
        real_wal = Path(f"{real_db}.wal")
        assert real_wal.exists()

        # 1. Reading through db_symlink MUST copy physical real_db.wal and see the TRIGGERED stop!
        samples = _build_zero_gap_handover_timeline(
            exhaustive_order_book=True, process_epoch="epoch-live-1"
        )
        receipt, _ = evaluate_samples(
            samples,
            interval_sec=5.0,
            decisions_db_paths=(db_symlink,),
        )
        assert receipt["checks"]["C7"]["status"] == "UNVERIFIED"
        assert len(receipt["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1

        # 2. Replay CLI MUST block --receipt-path targeting physical real_wal via db_symlink!
        trace = tmp_path / "trace.jsonl"
        trace.write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")
        wal_before = real_wal.read_bytes()
        with pytest.raises(SystemExit) as exc_wal:
            main(
                [
                    "--replay-jsonl",
                    str(trace),
                    "--decisions-db-path",
                    str(db_symlink),
                    "--receipt-path",
                    str(real_wal),
                ]
            )
        assert exc_wal.value.code != 0
        assert real_wal.read_bytes() == wal_before

        # 3. Ambiguous detached WAL beside the symlink MUST fail closed as UNVERIFIED!
        detached_wal = Path(f"{db_symlink}.wal")
        detached_wal.write_bytes(b"ROGUE-DETACHED-WAL")
        receipt_ambig, _ = evaluate_samples(
            samples,
            interval_sec=5.0,
            decisions_db_paths=(db_symlink,),
        )
        assert receipt_ambig["checks"]["C7"]["status"] == "UNVERIFIED"
        assert any(
            "AMBIGUOUS_DUCKDB_WAL_SIDECAR" in c for c in receipt_ambig["duckdb_snapshot_caveats"]
        )
    finally:
        conn.close()


def test_codex_r2_f06_c1_rejects_pre_2000_sampler_wall_clock_with_2000_producer_clock() -> None:
    # Two polls at 19:59:54 and 19:59:59 ET whose producer generated_at_utc jumps to 20:00:00 ET
    # MUST NOT certify an AFTER_HOURS -> OVERNIGHT handover!
    t0 = datetime(2026, 12, 3, 0, 59, 54, tzinfo=UTC)  # 19:59:54 ET
    t1 = datetime(2026, 12, 3, 0, 59, 59, tzinfo=UTC)  # 19:59:59 ET
    gen0 = datetime(2026, 12, 3, 0, 59, 54, tzinfo=UTC)
    gen1 = datetime(2026, 12, 3, 1, 0, 0, tzinfo=UTC)  # producer 1s ahead -> 20:00:00 ET
    samples = [
        _make_sample(
            0,
            offset_secs=0.0,
            base_ts=t0,
            coverage=_make_coverage(generated_at=gen0, session="AFTER_HOURS", rows=[_make_row()]),
            status=_make_status(generated_at=gen0, session="AFTER_HOURS"),
        ),
        _make_sample(
            1,
            offset_secs=5.0,
            base_ts=t0,
            coverage=_make_coverage(generated_at=gen1, session="OVERNIGHT", rows=[_make_row()]),
            status=_make_status(generated_at=gen1, session="OVERNIGHT"),
        ),
    ]
    assert samples[1]["sampled_at_utc"] == t1.isoformat()
    receipt, _ = evaluate_samples(samples, interval_sec=5.0, require_overnight_window=True)
    assert receipt["overnight_handover_observed"] is False
    assert (
        receipt["checks"]["C1"]["details"]["after_hours_to_overnight_transition_observed"] is False
    )
    assert receipt["checks"]["C1"]["status"] == "FAIL"
    assert "MISSING_AFTER_HOURS_TO_OVERNIGHT_TRANSITION" in receipt["checks"]["C1"]["reasons"]


def test_codex_r2_f07_row_share_conservation_and_per_row_orders_unreadable_fail_closed() -> None:
    # 1. AFTER_HOURS held share (whole=1) with native=0, synth=0, resting=0, unprotected=0 -> FAIL!
    s_unaccounted = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    bad_row = _make_row(
        whole_shares=1,
        resting_stop_shares=0,
        natively_protected_shares=0,
        synthetically_supervised_shares=0,
        unprotected_shares_count=0,
        mode="NATIVE_STOP",
    )
    s_unaccounted[0]["coverage"] = _make_coverage(
        generated_at=_BASE_TS,
        session="AFTER_HOURS",
        rows=[bad_row],
    )
    s_unaccounted[0]["coverage"]["orders_truncated"] = False
    s_unaccounted[0]["coverage"]["exhaustive_order_book"] = True
    s_unaccounted[0]["coverage"]["exhaustive_order_book_certified"] = True
    r_unacc, _ = evaluate_samples(s_unaccounted, interval_sec=5.0)
    assert r_unacc["checks"]["C2"]["status"] == "FAIL"
    assert "ROW_SHARE_ACCOUNTING_MISMATCH" in r_unacc["checks"]["C2"]["reasons"]
    assert r_unacc["checks"]["C3"]["status"] == "FAIL"
    assert r_unacc["peak_unprotected_shares"] >= 1
    assert r_unacc["checks"]["C4"]["status"] == "FAIL"
    assert r_unacc["certification_verdict"] == "FAIL"

    # 2. Row-level orders_readable=False with clean global flags MUST fail C2/C3/C4!
    s_unread = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    s_unread[2]["coverage"]["share_protection_table"][0]["orders_readable"] = False
    r_unread, _ = evaluate_samples(s_unread, interval_sec=5.0)
    assert r_unread["checks"]["C2"]["status"] == "FAIL"
    assert "ORDERS_UNREADABLE" in r_unread["checks"]["C2"]["reasons"]
    assert r_unread["checks"]["C4"]["status"] == "FAIL"
    assert r_unread["certification_verdict"] == "FAIL"


def test_codex_r2_f08_wall_mono_drift_missing_index_or_mono_and_unrounded_gap_fail_closed() -> None:
    # 1. Cumulative wall-vs-monotonic drift: 20s wall span vs 0.4s monotonic span across 5 polls
    s_drift = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(s_drift):
        s["sampled_at_mono_secs"] = 1000.0 + idx * 0.1
    r_drift, _ = evaluate_samples(s_drift, interval_sec=5.0)
    assert r_drift["checks"]["C2"]["status"] == "FAIL"
    assert "CLOCK_INTEGRITY_BROKEN" in r_drift["checks"]["C2"]["reasons"]
    assert r_drift["unknown_interval_count"] > 0

    # 1b. Subtle cumulative drift (0.9s/step < 2.0s per-step, 3.6s cumulative > 2.0s)
    s_cum = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(s_cum):
        s["sampled_at_mono_secs"] = 1000.0 + idx * 4.1
    r_cum, _ = evaluate_samples(s_cum, interval_sec=5.0)
    assert r_cum["checks"]["C2"]["status"] == "FAIL"
    assert "CLOCK_INTEGRITY_BROKEN" in r_cum["checks"]["C2"]["reasons"]
    assert r_cum["unknown_interval_count"] > 0

    # 2. Missing final sample_index
    s_no_idx = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    s_no_idx[-1].pop("sample_index", None)
    r_no_idx, _ = evaluate_samples(s_no_idx, interval_sec=5.0)
    assert r_no_idx["checks"]["C2"]["status"] == "FAIL"
    assert "SAMPLE_INDEX_GAP_OR_INVALID" in r_no_idx["checks"]["C2"]["reasons"]
    assert r_no_idx["unknown_interval_count"] >= 1

    # 3. Missing sampled_at_mono_secs across all polls
    s_no_mono = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for s in s_no_mono:
        s.pop("sampled_at_mono_secs", None)
    r_no_mono, _ = evaluate_samples(s_no_mono, interval_sec=5.0)
    assert r_no_mono["checks"]["C2"]["status"] == "FAIL"
    assert "CLOCK_INTEGRITY_BROKEN" in r_no_mono["checks"]["C2"]["reasons"]
    assert r_no_mono["unknown_interval_count"] >= 1

    # 4. Unrounded 5.00049s poll gap (exceeds 5.0s bound even though round(5.00049, 3) == 5.0)
    s_micro = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    dt_shift = timedelta(seconds=0.00049)
    for idx in range(2, len(s_micro)):
        ts_new = _BASE_TS + timedelta(seconds=idx * 5.0) + dt_shift
        s_micro[idx]["sampled_at_utc"] = ts_new.isoformat()
        s_micro[idx]["sampled_at_mono_secs"] = 1000.0 + idx * 5.0 + 0.00049
        s_micro[idx]["coverage"]["generated_at_utc"] = ts_new.isoformat()
        s_micro[idx]["status"]["generated_at_utc"] = ts_new.isoformat()
    r_micro, _ = evaluate_samples(s_micro, interval_sec=5.0)
    assert r_micro["checks"]["C2"]["status"] == "FAIL"
    assert "IRREGULAR_POLL_GAP" in r_micro["checks"]["C2"]["reasons"]
    assert r_micro["unknown_interval_count"] >= 1


def test_codex_r2_f09_jsonl_recorded_gap_transition_and_snapshot_only_durable_proof(
    tmp_path: Path,
) -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    clean = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )

    # 1. Clean JSONL trace PLUS a recorded gap_transition OPEN with unprotected_shares_count=1
    trace_path = tmp_path / "trace_with_recorded_open.jsonl"
    records: list[dict[str, Any]] = list(clean)
    records.insert(
        3,
        {
            "record_type": "gap_transition",
            "schema_version": "protection_gap_transition_v1",
            "transition": "OPEN",
            "sample_index": 2,
            "at_utc": clean[2]["sampled_at_utc"],
            "session": "OVERNIGHT",
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "reason": "DATA_STALE",
            "unprotected_shares_count": 1,
        },
    )
    trace_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    r_replay, _ = evaluate_jsonl_trace(
        trace_path,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert r_replay["certification_verdict"] == "FAIL"
    assert r_replay["checks"]["C3"]["status"] == "FAIL"
    assert "RECORDED_GAP_TRANSITION_DISCREPANCY" in r_replay["checks"]["C3"]["reasons"]
    assert r_replay["checks"]["C5"]["status"] == "FAIL"
    assert "RECORDED_GAP_TRANSITION_DISCREPANCY" in r_replay["checks"]["C5"]["reasons"]
    assert r_replay["peak_unprotected_shares"] >= 1

    # 2. Snapshot-only input (no status telemetry) MUST NOT set durable_event_proof_effective=True
    snap_only = [
        {**s, "status": None, "status_ok": None}
        for s in _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    ]
    r_snap, _ = evaluate_samples(
        snap_only,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert r_snap["checks"]["C3"]["details"]["durable_event_proof_effective"] is False
    assert r_snap["checks"]["C5"]["details"]["durable_event_proof_effective"] is False
    assert r_snap["checks"]["C3"]["status"] == "UNVERIFIED"
    assert r_snap["checks"]["C5"]["status"] == "UNVERIFIED"


def test_codex_r2_f10_stream_and_replay_keep_gap_open_on_null_row_unprotected_count(
    tmp_path: Path,
) -> None:
    cov_path = tmp_path / "cov.json"
    out_jsonl = tmp_path / "stream.jsonl"
    receipt_path = tmp_path / "receipt.json"
    sim_clock = [0.0]

    def _write_tick(step_idx: int) -> None:
        ts = _BASE_TS + timedelta(seconds=step_idx * 5.0)
        sess = "AFTER_HOURS" if step_idx == 0 else "OVERNIGHT"
        if step_idx == 0:
            row = _make_row(
                natively_protected_shares=0,
                synthetically_supervised_shares=0,
                unprotected_shares_count=1,
                mode="UNPROTECTED",
                unprotected_reason="DATA_STALE",
            )
            cov_doc = _make_coverage(generated_at=ts, session=sess, rows=[row])
        else:
            # Complete-marked coverage, same position, but row unprotected_shares_count=None!
            row = _make_row()
            cov_doc = _make_coverage(generated_at=ts, session=sess, rows=[row])
            cov_doc["share_protection_table"][0]["unprotected_shares_count"] = None
            cov_doc["complete"] = True
        cov_path.write_text(json.dumps(cov_doc), encoding="utf-8")
        mtime_ns = int(1_700_000_000_000_000_000 + step_idx * 5_000_000_000)
        import os

        os.utime(cov_path, ns=(mtime_ns, mtime_ns))

    step_counter = [0]
    _write_tick(0)

    def _fake_wait(secs: float) -> None:
        sim_clock[0] += secs
        step_counter[0] += 1
        _write_tick(step_counter[0])

    receipt = run_observation_window(
        SamplerConfig(
            coverage_path=cov_path,
            out_jsonl=out_jsonl,
            receipt_path=receipt_path,
            interval_sec=5.0,
            max_samples=3,
        ),
        clock_utc=lambda: _BASE_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 100.0 + sim_clock[0],
        wait_fn=_fake_wait,
    )
    # Stream JSONL MUST emit only OPEN (NEVER CLOSE!) and replay MUST agree!
    stream_lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    stream_transitions = [
        r["transition"] for r in stream_lines if r.get("record_type") == "gap_transition"
    ]
    assert stream_transitions == ["OPEN"]
    assert receipt["gap_episodes"][0]["still_open"] is True
    assert receipt["gap_episodes"][0]["interval_status"] == "unknown"

    replay_receipt, replay_transitions = evaluate_jsonl_trace(out_jsonl, interval_sec=5.0)
    assert [t["transition"] for t in replay_transitions] == ["OPEN"]
    assert replay_receipt["gap_episodes"][0]["still_open"] is True
    assert replay_receipt["receipt_sha256"] == receipt["receipt_sha256"]


def test_codex_r2_f11_rejects_nan_inf_and_nonpositive_numeric_thresholds(tmp_path: Path) -> None:
    samples = _build_zero_gap_handover_timeline()
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")

    for bad_val in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0):
        with pytest.raises(ValueError):
            SamplerConfig(max_guard_price_age_secs=bad_val).validate()
        with pytest.raises(ValueError):
            evaluate_samples(samples, max_guard_price_age_secs=bad_val)
        with pytest.raises(ValueError):
            evaluate_jsonl_trace(trace, max_guard_price_age_secs=bad_val)
        with pytest.raises(ValueError):
            evaluate_samples(samples, max_gap_secs=bad_val)

    # CLI must also reject --max-guard-price-age-secs nan with non-zero exit
    with pytest.raises(SystemExit) as exc_cli:
        main(["--replay-jsonl", str(trace), "--max-guard-price-age-secs", "nan"])
    assert exc_cli.value.code != 0


def test_codex_r2_f12_c6_rejects_unknown_boolean_and_host_boot_id_only_process_continuity() -> None:
    # 1. Absent process identity across all 5 polls -> UNVERIFIED (unknown)
    s_unknown = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    r_unk, _ = evaluate_samples(s_unknown, interval_sec=5.0)
    assert r_unk["checks"]["C6"]["status"] == "UNVERIFIED"
    assert r_unk["checks"]["C6"]["details"]["process_continuity"] == "unknown"
    assert "PROCESS_CONTINUITY_UNVERIFIED" in r_unk["checks"]["C6"]["reasons"]

    # 2. Boolean process_epoch=False -> UNVERIFIED (invalid_process_identity)
    s_bool = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for s in s_bool:
        s["status"]["process_epoch"] = False
    r_bool, _ = evaluate_samples(s_bool, interval_sec=5.0)
    assert r_bool["checks"]["C6"]["status"] == "UNVERIFIED"
    assert r_bool["checks"]["C6"]["details"]["process_continuity"] == "invalid_process_identity"
    assert "PROCESS_IDENTITY_INVALID" in r_bool["checks"]["C6"]["reasons"]

    # 3. Host boot_id alone (constant across process restarts) -> UNVERIFIED
    s_boot = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for s in s_boot:
        s["status"]["boot_id"] = "host-boot-1"
    r_boot, _ = evaluate_samples(s_boot, interval_sec=5.0)
    assert r_boot["checks"]["C6"]["status"] == "UNVERIFIED"
    assert r_boot["checks"]["C6"]["details"]["process_continuity"] == "host_boot_id_only_unverified"
    assert "PROCESS_CONTINUITY_BOOT_ID_ONLY_UNVERIFIED" in r_boot["checks"]["C6"]["reasons"]


def test_codex_r2_f13_c7_rejects_predated_or_out_of_window_accepted_at_utc(tmp_path: Path) -> None:
    db = tmp_path / "wire_predated_acc.duckdb"
    conn = duckdb.connect(str(db))
    try:
        conn.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "origin VARCHAR, entry_authority VARCHAR, adopted_external BOOLEAN, "
            "closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        conn.execute(
            "CREATE TABLE paper_wire_orders ("
            "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
            "order_type VARCHAR, status VARCHAR, client_order_id VARCHAR, accepted_at_utc VARCHAR)"
        )
        # Polled trigger at +10s; wire ts_utc at +11s, but accepted_at_utc predates window (-65s)!
        conn.execute(
            "INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (_BASE_TS + timedelta(seconds=11)).isoformat(),
                "ALPACA_LIVE1",
                "exit-old-acc-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R0",
                "ACCEPTED",
                "noesis-scanner-nvda-001",
                (_BASE_TS - timedelta(seconds=65)).isoformat(),
            ],
        )
    finally:
        conn.close()

    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    samples[2]["status"]["active_positions"][0]["exit_triggered"] = True
    receipt, _ = evaluate_samples(samples, interval_sec=5.0, decisions_db_paths=(db,))
    c7 = receipt["checks"]["C7"]
    assert c7["status"] == "UNVERIFIED"
    assert len(c7["details"]["unmatched_triggered_exits"]) == 1
    assert c7["details"]["unmatched_triggered_exits"][0]["reason"] == (
        "WIRE_ORDER_ACCEPTED_BEFORE_SUBMISSION"
    )


def test_codex_r2_f14_c7_explicit_exit_order_id_conflict_overrides_shared_client_order_id(
    tmp_path: Path,
) -> None:
    db = _create_decisions_duckdb(
        tmp_path / "exit_id_conflict.duckdb",
        [],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=11)).isoformat(),
                "ALPACA_LIVE1",
                "unrelated-order",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R0",
                "ACCEPTED",
                "noesis-scanner-nvda-001",  # shares parent client_order_id!
            )
        ],
    )
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    samples[2]["status"]["active_positions"][0]["exit_triggered"] = True
    samples[2]["status"]["active_positions"][0]["exit_order_id"] = "exit-42"
    receipt, _ = evaluate_samples(samples, interval_sec=5.0, decisions_db_paths=(db,))
    c7 = receipt["checks"]["C7"]
    assert c7["status"] == "UNVERIFIED"
    assert len(c7["details"]["unmatched_triggered_exits"]) == 1
    assert c7["details"]["unmatched_triggered_exits"][0]["reason"] == "WIRE_ORDER_EXIT_ID_MISMATCH"


def test_codex_r2_f15_duplicate_db_paths_cannot_satisfy_two_triggers_with_one_wire_order(
    tmp_path: Path,
) -> None:
    db = _create_decisions_duckdb(
        tmp_path / "dup_db.duckdb",
        [],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=20)).isoformat(),
                "ALPACA_LIVE1",
                "exit-single-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R0",
                "ACCEPTED",
                "noesis-scanner-nvda-001",
            )
        ],
    )
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    # Triggered at +10s (idx=2), cleared at +15s (idx=3), triggered again at +20s (idx=4)
    samples[2]["status"]["active_positions"][0]["exit_triggered"] = True
    samples[3]["status"]["active_positions"][0]["exit_triggered"] = False
    samples[4]["status"]["active_positions"][0]["exit_triggered"] = True

    # Passing the same DB path twice (and via a symlink) MUST NOT duplicate the single wire order!
    db_link = tmp_path / "dup_db_link.duckdb"
    db_link.symlink_to(db)
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        decisions_db_paths=(db, db, db_link),
    )
    c7 = receipt["checks"]["C7"]
    assert c7["status"] == "UNVERIFIED"
    assert len(c7["details"]["wire_exit_orders_observed"]) == 1
    assert len(c7["details"]["unmatched_triggered_exits"]) == 1


def test_codex_r2_f16_c8_rejects_pre_transition_repeg_and_boolean_generation_id() -> None:
    # 1. Matched guard rising 7 -> 8 at 19:59:55 AFTER_HOURS (BEFORE 20:00 ET transition)
    # MUST NOT be credited as cross_session_repeg_observed!
    s_pre = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(s_pre):
        pos: dict[str, Any] = {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "side": "LONG",
            "qty": 1.0,
            "client_order_id": "gen-nvda-1",
            "exit_repeg_count": 7 if idx == 0 else 8,
        }
        if idx == 1:  # 19:59:55 AFTER_HOURS — BEFORE transition!
            pos["last_exit_repeg_reason"] = CROSS_SESSION_AH_TO_ON_REASON
        s["status"]["active_positions"] = [pos]
    r_pre, _ = evaluate_samples(s_pre, interval_sec=5.0)
    assert r_pre["checks"]["C8"]["details"]["cross_session_repeg_observed"] is False
    assert r_pre["checks"]["C8"]["details"]["cross_session_repeg_events"] == []

    # 2. client_order_id=True (boolean) MUST NOT be accepted as an explicit guard generation!
    s_bool_gen = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(s_bool_gen):
        s["status"]["active_positions"] = [
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "side": "LONG",
                "qty": 1.0,
                "client_order_id": True,
                "exit_repeg_count": 7 if idx < 3 else 8,
                "last_exit_repeg_reason": CROSS_SESSION_AH_TO_ON_REASON if idx >= 3 else None,
            }
        ]
    r_bool_gen, _ = evaluate_samples(s_bool_gen, interval_sec=5.0)
    assert r_bool_gen["checks"]["C8"]["details"]["cross_session_repeg_observed"] is False
    assert r_bool_gen["checks"]["C8"]["details"]["cross_session_repeg_events"] == []


def test_codex_r2_f17_stage_consumer_handles_malformed_handover_ny_date_without_raising() -> None:
    import copy

    base = _build_certified_positive_receipt()
    bad = copy.deepcopy(base)
    bad["checks"]["C1"]["details"]["handover_ny_date"] = "bad-date"
    bad["receipt_sha256"] = canonical_receipt_sha256(bad)

    res = verify_protection_observation_receipt(bad, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "HANDOVER_NY_DATE_INVALID" in res["reasons"]


# =============================================================================
# SENTINEL-REVIEW Opposite-Family Codex R3 Regression Suite (R3-01..R3-09)
# =============================================================================


def test_codex_r3_01_stage_verifier_rejects_contradictory_c1_c2_c6_gate_evidence() -> None:
    import copy

    base = _build_certified_positive_receipt()
    as_of = "2026-12-03T01:05:00+00:00"
    assert verify_protection_observation_receipt(base, as_of_utc=as_of)["accepted"] is True

    def _mutate(fn: Any) -> dict[str, Any]:
        doc = copy.deepcopy(base)
        fn(doc)
        doc["receipt_sha256"] = canonical_receipt_sha256(doc)
        return doc

    cases: list[tuple[str, Any, str]] = [
        (
            "c1_held_symbol_verdict_fail",
            lambda d: d["checks"]["C1"]["details"]["symbols"]["ALPACA_LIVE1:NVDA"].__setitem__(
                "verdict", "FAIL"
            ),
            "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY",
        ),
        (
            "c2_max_gap_30s_vs_freshness_5s",
            lambda d: d["checks"]["C2"]["details"].__setitem__("max_inter_sample_gap_secs", 30.0),
            "GATE_C2_DETAILS_CONTRADICTORY",
        ),
        (
            "c6_empty_strong_epochs_list",
            lambda d: d["checks"]["C6"]["details"].__setitem__(
                "strong_process_epochs_observed", []
            ),
            "GATE_C6_DETAILS_CONTRADICTORY",
        ),
        (
            "c6_nonempty_final_data_stale_symbols",
            lambda d: d["checks"]["C6"]["details"].__setitem__(
                "final_data_stale_symbols", ["NVDA"]
            ),
            "GATE_C6_DETAILS_CONTRADICTORY",
        ),
    ]
    for label, fn, expected_code in cases:
        res = verify_protection_observation_receipt(_mutate(fn), as_of_utc=as_of)
        assert res["accepted"] is False, f"{label} must be rejected: {res}"
        assert expected_code in res["reasons"], f"{label}: expected {expected_code} in {res}"


def test_codex_r3_02_missing_sampler_wall_clock_cannot_certify_handover() -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for s in samples:
        s.pop("sampled_at_utc", None)

    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["overnight_handover_observed"] is False
    assert receipt["checks"]["C1"]["status"] == "FAIL"
    assert "MISSING_AFTER_HOURS_TO_OVERNIGHT_TRANSITION" in receipt["checks"]["C1"]["reasons"]
    assert receipt["checks"]["C2"]["status"] == "FAIL"
    assert "SAMPLER_WALL_CLOCK_MISSING_OR_INVALID" in receipt["checks"]["C2"]["reasons"]
    assert receipt["certification_verdict"] == "FAIL"
    assert receipt["window_start_utc"] is None
    assert receipt["window_end_utc"] is None

    certified = dict(receipt)
    certified["stage_manifest_protection_gate_passed"] = True
    certified["receipt_sha256"] = canonical_receipt_sha256(certified)
    res = verify_protection_observation_receipt(certified, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False


def test_codex_r3_03_hardlink_db_argument_order_reconciles_wal_and_flags_ambiguous_sidecars(
    tmp_path: Path,
) -> None:
    import os

    real_db = tmp_path / "lane.duckdb"
    hard_link = tmp_path / "lane_hardlink.duckdb"
    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()
    conn = duckdb.connect(str(real_db))
    try:
        conn.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "origin VARCHAR, entry_authority VARCHAR, adopted_external BOOLEAN, "
            "closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        conn.execute(
            "CREATE TABLE paper_supervised_stops ("
            "ts_utc VARCHAR, account VARCHAR, symbol VARCHAR, session VARCHAR, "
            "status VARCHAR, broker_order_id VARCHAR)"
        )
        conn.execute(
            "CREATE TABLE paper_wire_orders ("
            "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
            "order_type VARCHAR, status VARCHAR, client_order_id VARCHAR)"
        )
        conn.execute("CHECKPOINT")
        # Commit an unmatched TRIGGERED stop into real_db.wal while writer stays open.
        conn.execute(
            "INSERT INTO paper_supervised_stops VALUES (?, ?, ?, ?, ?, ?)",
            [trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "stop-hl-77"],
        )
        os.link(real_db, hard_link)
        assert Path(f"{real_db}.wal").is_file()
        assert not Path(f"{hard_link}.wal").exists()

        samples = _build_zero_gap_handover_timeline(
            exhaustive_order_book=True, process_epoch="epoch-live-1"
        )
        # Both (real_db, hard_link) AND reversed (hard_link, real_db) MUST copy real_db.wal!
        for pair in ((real_db, hard_link), (hard_link, real_db)):
            receipt, _ = evaluate_samples(samples, interval_sec=5.0, decisions_db_paths=pair)
            assert receipt["checks"]["C7"]["status"] == "UNVERIFIED", repr(pair)
            assert len(receipt["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1
            assert any(src["wal_copied"] is True for src in receipt["origin_sources"]["duckdb"])

        # Adding a distinct sibling WAL next to hard_link MUST fail closed as ambiguous!
        Path(f"{hard_link}.wal").write_bytes(b"ROGUE-SECOND-WAL")
        r_ambig, _ = evaluate_samples(
            samples, interval_sec=5.0, decisions_db_paths=(hard_link, real_db)
        )
        assert r_ambig["checks"]["C7"]["status"] == "UNVERIFIED"
        assert any("AMBIGUOUS_DUCKDB_WAL_SIDECAR" in c for c in r_ambig["duckdb_snapshot_caveats"])
    finally:
        conn.close()


def test_codex_r3_04_single_wire_cannot_clear_two_distinct_ledger_and_status_triggers(
    tmp_path: Path,
) -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    # Distinct triggers: previous guard triggered in ledger at +2s (broker_order_id="old-stop-1");
    # next guard reports exit_triggered=False at +5s and True at +10s (client_order_id="new-guard").
    # A single wire at +12s carries BOTH broker_order_id="old-stop-1" and client_order_id.
    db_distinct = _create_decisions_duckdb(
        tmp_path / "r3_04_distinct.duckdb",
        [],
        supervised_stops=[
            (
                (_BASE_TS + timedelta(seconds=2)).isoformat(),
                "ALPACA_LIVE1",
                "NVDA",
                "AFTER_HOURS",
                "TRIGGERED",
                "old-stop-1",
            )
        ],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=12)).isoformat(),
                "ALPACA_LIVE1",
                "old-stop-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R0",
                "ACCEPTED",
                "new-guard-2",
            )
        ],
    )
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(samples):
        s["status"]["active_positions"][0]["client_order_id"] = "new-guard-2"
        s["status"]["active_positions"][0]["exit_triggered"] = idx >= 2
    r_distinct, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(db_distinct,),
    )
    assert r_distinct["checks"]["C7"]["status"] == "UNVERIFIED"
    assert len(r_distinct["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1
    assert r_distinct["certification_verdict"] != "PASS"

    # Positive control: SAME physical trigger observed by BOTH ledger (+9s, in (5s, 10s]) and
    # status (+10s after False at +5s) sharing the same guard ID reconciles 1-to-1 with ONE wire!
    db_same = _create_decisions_duckdb(
        tmp_path / "r3_04_same_event.duckdb",
        [],
        supervised_stops=[
            (
                (_BASE_TS + timedelta(seconds=9)).isoformat(),
                "ALPACA_LIVE1",
                "NVDA",
                "AFTER_HOURS",
                "TRIGGERED",
                "noesis-scanner-nvda-001",
            )
        ],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=11)).isoformat(),
                "ALPACA_LIVE1",
                "exit-same-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R0",
                "ACCEPTED",
                "noesis-scanner-nvda-001",
            )
        ],
    )
    samples_same = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(samples_same):
        s["status"]["active_positions"][0]["exit_triggered"] = idx >= 2
    r_same, _ = evaluate_samples(
        samples_same,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(db_same,),
    )
    assert r_same["checks"]["C7"]["status"] == "PASS"
    assert r_same["checks"]["C7"]["details"]["unmatched_triggered_exits"] == []
    assert r_same["certification_verdict"] == "PASS"


def test_codex_r3_05_future_started_at_utc_cannot_certify_c6_continuity() -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    samples = _build_zero_gap_handover_timeline(exhaustive_order_book=True)
    for s in samples:
        s["status"].pop("process_epoch", None)
        s["status"]["started_at_utc"] = "2030-01-01T00:00:00+00:00"

    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["checks"]["C6"]["status"] == "UNVERIFIED"
    assert receipt["checks"]["C6"]["details"]["process_continuity"] == "invalid_process_identity"
    assert "PROCESS_IDENTITY_INVALID" in receipt["checks"]["C6"]["reasons"]
    assert receipt["certification_verdict"] != "PASS"


def test_codex_r3_06_c8_rejects_repeg_from_pre_boundary_status_producer() -> None:
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(samples):
        pos: dict[str, Any] = {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "side": "LONG",
            "qty": 1.0,
            "client_order_id": "gen-nvda-1",
            "exit_repeg_count": 7 if idx < 2 else 8,
        }
        if idx == 2:
            # Coverage is 20:00:00 ET OVERNIGHT, but status producer is still 19:59:59 AFTER_HOURS!
            s["status"]["generated_at_utc"] = datetime(
                2026, 12, 3, 0, 59, 59, tzinfo=UTC
            ).isoformat()
            s["status"]["active_session"] = "AFTER_HOURS"
            pos["last_exit_repeg_reason"] = CROSS_SESSION_AH_TO_ON_REASON
        s["status"]["active_positions"] = [pos]

    receipt, _ = evaluate_samples(samples, interval_sec=5.0)
    assert receipt["checks"]["C8"]["details"]["cross_session_repeg_observed"] is False
    assert receipt["checks"]["C8"]["details"]["cross_session_repeg_events"] == []


def test_codex_r3_07_stream_and_replay_share_strict_boolean_orders_readable_predicate(
    tmp_path: Path,
) -> None:
    import os

    cov_path = tmp_path / "cov.json"
    out_jsonl = tmp_path / "stream.jsonl"
    receipt_path = tmp_path / "receipt.json"
    sim_clock = [0.0]

    def _write_tick(step_idx: int) -> None:
        ts = _BASE_TS + timedelta(seconds=step_idx * 5.0)
        sess = "AFTER_HOURS" if step_idx == 0 else "OVERNIGHT"
        if step_idx == 0:
            row = _make_row(
                natively_protected_shares=0,
                synthetically_supervised_shares=0,
                unprotected_shares_count=1,
                mode="UNPROTECTED",
                unprotected_reason="DATA_STALE",
            )
            cov_doc = _make_coverage(generated_at=ts, session=sess, rows=[row])
        else:
            row = _make_row()
            cov_doc = _make_coverage(generated_at=ts, session=sess, rows=[row])
            cov_doc["share_protection_table"][0]["orders_readable"] = "unreadable"
            cov_doc["complete"] = True
        cov_path.write_text(json.dumps(cov_doc), encoding="utf-8")
        mtime_ns = int(1_700_000_000_000_000_000 + step_idx * 5_000_000_000)
        os.utime(cov_path, ns=(mtime_ns, mtime_ns))

    step_counter = [0]
    _write_tick(0)

    def _fake_wait(secs: float) -> None:
        sim_clock[0] += secs
        step_counter[0] += 1
        _write_tick(step_counter[0])

    receipt = run_observation_window(
        SamplerConfig(
            coverage_path=cov_path,
            out_jsonl=out_jsonl,
            receipt_path=receipt_path,
            interval_sec=5.0,
            max_samples=3,
        ),
        clock_utc=lambda: _BASE_TS + timedelta(seconds=sim_clock[0]),
        clock_mono=lambda: 100.0 + sim_clock[0],
        wait_fn=_fake_wait,
    )
    stream_lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    stream_transitions = [
        r["transition"] for r in stream_lines if r.get("record_type") == "gap_transition"
    ]
    assert stream_transitions == ["OPEN"]

    replay_receipt, replay_transitions = evaluate_jsonl_trace(out_jsonl, interval_sec=5.0)
    assert [t["transition"] for t in replay_transitions] == ["OPEN"]
    assert replay_receipt["receipt_sha256"] == receipt["receipt_sha256"]


def test_codex_r3_08_c6_rejects_single_epoch_when_intermediate_status_is_missing() -> None:
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    samples[2]["status"] = None
    samples[2]["status_read_ok"] = None

    receipt, _ = evaluate_samples(samples, interval_sec=5.0)
    c6 = receipt["checks"]["C6"]
    assert c6["status"] == "UNVERIFIED"
    assert c6["details"]["process_continuity"] == "partial_epoch_coverage"
    assert c6["details"]["process_epoch_missing_polls"] == 1
    assert "PROCESS_EPOCH_PARTIAL_COVERAGE" in c6["reasons"]
    assert "STATUS_SAMPLES_INCOMPLETE_UNVERIFIED" in c6["reasons"]


def test_codex_r3_09_future_date_rejected_even_when_max_receipt_age_secs_is_none() -> None:
    future_base = _build_certified_positive_receipt(
        base_ts=datetime(2030, 12, 3, 0, 59, 50, tzinfo=UTC),
        pre_read_utc="2030-12-03T00:50:00+00:00",
    )
    res_default = verify_protection_observation_receipt(future_base, max_receipt_age_secs=None)
    assert res_default["accepted"] is False
    assert "RECEIPT_FUTURE_OBSERVATION_WINDOW" in res_default["reasons"]

    res_explicit = verify_protection_observation_receipt(
        future_base,
        as_of_utc="2026-12-03T01:05:00+00:00",
        max_receipt_age_secs=None,
    )
    assert res_explicit["accepted"] is False
    assert "RECEIPT_FUTURE_OBSERVATION_WINDOW" in res_explicit["reasons"]


# =============================================================================
# SENTINEL-REVIEW Opposite-Family Codex R4 Regression Suite (P1-1..P1-4 & P2)
# =============================================================================


def test_codex_r4_p1_1_c7_reconciliation_enforces_matched_wire_explicit_exit_order_id(
    tmp_path: Path,
) -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    db = _create_decisions_duckdb(
        tmp_path / "r4_p1_1_exit_id.duckdb",
        [],
        supervised_stops=[
            (
                (_BASE_TS + timedelta(seconds=9)).isoformat(),
                "ALPACA_LIVE1",
                "NVDA",
                "AFTER_HOURS",
                "TRIGGERED",
                "noesis-scanner-nvda-001",
            )
        ],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=11)).isoformat(),
                "ALPACA_LIVE1",
                "real-exit",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R0",
                "ACCEPTED",
                "noesis-scanner-nvda-001",
            )
        ],
    )

    # 1. Status trigger specifies explicit exit_order_id="different-exit" while matched wire has
    # broker_order_id="real-exit" -> MUST NOT reconcile; C7 MUST be UNVERIFIED with 1 unmatched!
    s_bad = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(s_bad):
        s["status"]["active_positions"][0]["exit_triggered"] = idx >= 2
        if idx >= 2:
            s["status"]["active_positions"][0]["exit_order_id"] = "different-exit"
    r_bad, _ = evaluate_samples(
        s_bad,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(db,),
    )
    assert r_bad["checks"]["C7"]["status"] == "UNVERIFIED"
    assert len(r_bad["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1
    assert r_bad["certification_verdict"] != "PASS"

    # 2. Positive control: matching explicit exit_order_id="real-exit" reconciles cleanly -> PASS!
    s_ok = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(s_ok):
        s["status"]["active_positions"][0]["exit_triggered"] = idx >= 2
        if idx >= 2:
            s["status"]["active_positions"][0]["exit_order_id"] = "real-exit"
    r_ok, _ = evaluate_samples(
        s_ok,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(db,),
    )
    assert r_ok["checks"]["C7"]["status"] == "PASS"
    assert r_ok["checks"]["C7"]["details"]["unmatched_triggered_exits"] == []
    assert r_ok["certification_verdict"] == "PASS"


def test_codex_r4_p1_2_stage_verifier_validates_c6_strong_epoch_and_bounds_started_at_utc() -> None:
    import copy

    base = _build_certified_positive_receipt()
    as_of = "2026-12-03T01:05:00+00:00"
    assert verify_protection_observation_receipt(base, as_of_utc=as_of)["accepted"] is True

    def _mutate(fn: Any) -> dict[str, Any]:
        doc = copy.deepcopy(base)
        fn(doc)
        doc["receipt_sha256"] = canonical_receipt_sha256(doc)
        return doc

    # 1. R3-style receipt with future started_at_utc=2030 in a 2026 window -> MUST be rejected!
    future_start = _mutate(
        lambda d: (
            d["checks"]["C6"]["details"].__setitem__(
                "strong_process_epochs_observed",
                ["started_at_utc=2030-01-01T00:00:00+00:00"],
            ),
            d["checks"]["C6"]["details"].__setitem__(
                "observed_process_epochs",
                ["started_at_utc=2030-01-01T00:00:00+00:00"],
            ),
        )
    )
    res_future = verify_protection_observation_receipt(future_start, as_of_utc=as_of)
    assert res_future["accepted"] is False
    assert "GATE_C6_DETAILS_CONTRADICTORY" in res_future["reasons"]

    # 2. Invalid strong identity key (boot_id or pid) or mismatch vs observed_process_epochs
    for bad_strong, bad_obs in (
        ("boot_id=host-boot-1", "boot_id=host-boot-1"),
        ("pid=12345", "pid=12345"),
        ("process_epoch=epoch-live-1", "process_epoch=epoch-other"),
        ("process_epoch=False", "process_epoch=False"),
    ):
        mutated = _mutate(
            lambda d, bs=bad_strong, bo=bad_obs: (
                d["checks"]["C6"]["details"].__setitem__("strong_process_epochs_observed", [bs]),
                d["checks"]["C6"]["details"].__setitem__("observed_process_epochs", [bo]),
            )
        )
        res = verify_protection_observation_receipt(mutated, as_of_utc=as_of)
        assert res["accepted"] is False, (bad_strong, bad_obs)
        assert "GATE_C6_DETAILS_CONTRADICTORY" in res["reasons"]

    # 3. Valid 2026 started_at_utc before the 2026 observation window -> ACCEPTED!
    valid_start = _mutate(
        lambda d: (
            d["checks"]["C6"]["details"].__setitem__(
                "strong_process_epochs_observed",
                ["started_at_utc=2026-12-03T00:00:00+00:00"],
            ),
            d["checks"]["C6"]["details"].__setitem__(
                "observed_process_epochs",
                ["started_at_utc=2026-12-03T00:00:00+00:00"],
            ),
        )
    )
    assert verify_protection_observation_receipt(valid_start, as_of_utc=as_of)["accepted"] is True


def test_codex_r4_p1_3_stage_verifier_rejects_halted_or_invalid_pre_handover_records() -> None:
    import copy

    base = _build_certified_positive_receipt()
    as_of = "2026-12-03T01:05:00+00:00"
    assert verify_protection_observation_receipt(base, as_of_utc=as_of)["accepted"] is True

    def _mutate(fn: Any) -> dict[str, Any]:
        doc = copy.deepcopy(base)
        fn(doc)
        doc["receipt_sha256"] = canonical_receipt_sha256(doc)
        return doc

    cases: list[tuple[str, Any]] = [
        (
            "overnight_halted_true_and_verified_false",
            lambda d: d["checks"]["C1"]["details"]["pre_handover_1945_2000_records"][
                "ALPACA_LIVE1:NVDA"
            ].update({"overnight_halted": True, "verified": False}),
        ),
        (
            "overnight_halted_true_with_spoofed_verified_true",
            lambda d: d["checks"]["C1"]["details"]["pre_handover_1945_2000_records"][
                "ALPACA_LIVE1:NVDA"
            ].__setitem__("overnight_halted", True),
        ),
        (
            "read_outside_1945_2000_et_window",
            lambda d: d["checks"]["C1"]["details"]["pre_handover_1945_2000_records"][
                "ALPACA_LIVE1:NVDA"
            ].__setitem__("read_at_utc", "2026-12-03T01:01:00+00:00"),
        ),
        (
            "wrong_ny_date_in_pre_record",
            lambda d: d["checks"]["C1"]["details"]["pre_handover_1945_2000_records"][
                "ALPACA_LIVE1:NVDA"
            ].update(
                {
                    "read_at_utc": "2026-12-02T00:50:00+00:00",
                    "read_at_ny_date": "2026-12-01",
                }
            ),
        ),
        (
            "empty_pre_handover_records_dict",
            lambda d: d["checks"]["C1"]["details"].__setitem__(
                "pre_handover_1945_2000_records", {}
            ),
        ),
    ]
    for label, fn in cases:
        res = verify_protection_observation_receipt(_mutate(fn), as_of_utc=as_of)
        assert res["accepted"] is False, f"{label} must be rejected: {res}"
        assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res["reasons"], label


def test_codex_r4_p1_4_mid_copy_wal_creation_on_second_alias_detected_and_captured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    writer_db = tmp_path / "writer_lane.duckdb"
    hard_link = tmp_path / "alias_hardlink.duckdb"
    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()
    conn = duckdb.connect(str(writer_db))
    try:
        conn.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "origin VARCHAR, entry_authority VARCHAR, adopted_external BOOLEAN, "
            "closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        conn.execute(
            "CREATE TABLE paper_supervised_stops ("
            "ts_utc VARCHAR, account VARCHAR, symbol VARCHAR, session VARCHAR, "
            "status VARCHAR, broker_order_id VARCHAR)"
        )
        conn.execute(
            "CREATE TABLE paper_wire_orders ("
            "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
            "order_type VARCHAR, status VARCHAR, client_order_id VARCHAR)"
        )
        conn.execute("CHECKPOINT")
        os.link(writer_db, hard_link)
        # No WAL exists yet on either alias!
        assert not Path(f"{writer_db}.wal").exists()
        assert not Path(f"{hard_link}.wal").exists()

        # Deterministically commit an unmatched trigger via writer_db RIGHT BEFORE the first
        # DB read_bytes() (after initial pre-copy stats!).
        injected = [False]
        orig_read_bytes = Path.read_bytes

        def _mid_copy_commit(self: Path) -> bytes:
            if not injected[0] and self.resolve() == hard_link.resolve():
                injected[0] = True
                conn.execute(
                    "INSERT INTO paper_supervised_stops VALUES (?, ?, ?, ?, ?, ?)",
                    [trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "stop-midcopy-1"],
                )
                assert Path(f"{writer_db}.wal").is_file()
            return orig_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", _mid_copy_commit)

        samples = _build_zero_gap_handover_timeline(
            exhaustive_order_book=True, process_epoch="epoch-live-1"
        )
        # Pass hard_link FIRST, writer_db SECOND: mid-copy WAL creation on writer_db.wal MUST be
        # detected across alias candidates, retried, and captured -> C7 UNVERIFIED, 1 unmatched!
        receipt, _ = evaluate_samples(
            samples,
            interval_sec=5.0,
            decisions_db_paths=(hard_link, writer_db),
        )
        assert injected[0] is True
        assert receipt["checks"]["C7"]["status"] == "UNVERIFIED"
        assert len(receipt["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1
        assert any(src["wal_copied"] is True for src in receipt["origin_sources"]["duckdb"])
    finally:
        conn.close()


def test_codex_r4_p2_c8_rejects_preceding_0200_et_overnight_repeg_on_same_ny_date() -> None:
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(samples):
        pos: dict[str, Any] = {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "side": "LONG",
            "qty": 1.0,
            "client_order_id": "gen-nvda-1",
            "exit_repeg_count": 7 if idx < 2 else 8,
        }
        if idx == 2:
            # 2026-12-02 02:00:00 ET is OVERNIGHT on the SAME NY calendar date, but 18h BEFORE
            # the 20:00:00 ET handover boundary! C8 MUST NOT credit cross_session_repeg_observed!
            prior_on = datetime(2026, 12, 2, 7, 0, 0, tzinfo=UTC)  # 02:00:00 ET (EST = UTC-5)
            s["status"]["generated_at_utc"] = prior_on.isoformat()
            s["status"]["active_session"] = "OVERNIGHT"
            pos["last_exit_repeg_reason"] = CROSS_SESSION_AH_TO_ON_REASON
        s["status"]["active_positions"] = [pos]

    receipt, _ = evaluate_samples(samples, interval_sec=5.0)
    assert receipt["checks"]["C8"]["details"]["cross_session_repeg_observed"] is False
    assert receipt["checks"]["C8"]["details"]["cross_session_repeg_events"] == []


# =============================================================================
# SENTINEL-REVIEW Opposite-Family Codex R5 Regression Suite (P1-1..P1-3 & P2-1..P2-2)
# =============================================================================


def test_codex_r5_p1_1_detached_wal_appearing_beside_symlink_mid_copy_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    real_dir = tmp_path / "real_store"
    alias_dir = tmp_path / "alias_store"
    alt_dir = tmp_path / "alt_store"
    real_dir.mkdir()
    alias_dir.mkdir()
    alt_dir.mkdir()

    # 1. Checkpointed physical ledger holding 1 unmatched TRIGGERED stop (no WAL).
    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()
    real_db = real_dir / "lane.duckdb"
    conn_real = duckdb.connect(str(real_db))
    try:
        conn_real.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "origin VARCHAR, entry_authority VARCHAR, adopted_external BOOLEAN, "
            "closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        conn_real.execute(
            "CREATE TABLE paper_supervised_stops ("
            "ts_utc VARCHAR, account VARCHAR, symbol VARCHAR, session VARCHAR, "
            "status VARCHAR, broker_order_id VARCHAR)"
        )
        conn_real.execute(
            "CREATE TABLE paper_wire_orders ("
            "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
            "order_type VARCHAR, status VARCHAR, client_order_id VARCHAR)"
        )
        conn_real.execute(
            "INSERT INTO paper_supervised_stops VALUES (?, ?, ?, ?, ?, ?)",
            [trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "stop-phys-1"],
        )
        conn_real.execute("CHECKPOINT")
    finally:
        conn_real.close()
    assert not Path(f"{real_db}.wal").exists()

    # 2. Separate copy with a valid WAL deleting that stop row (never checkpointed!).
    alt_db = alt_dir / "lane.duckdb"
    shutil.copy2(real_db, alt_db)
    conn_alt = duckdb.connect(str(alt_db), config={"wal_autocheckpoint": "1GB"})
    try:
        conn_alt.execute("DELETE FROM paper_supervised_stops")
        alt_wal_bytes = Path(f"{alt_db}.wal").read_bytes()
        assert len(alt_wal_bytes) > 0
    finally:
        conn_alt.close()

    # 3. Symlink in alias_dir pointing to real_db; inject rogue detached WAL at alias_dir/link.wal
    # right on the first read_bytes() of real_db!
    db_link = alias_dir / "lane_link.duckdb"
    db_link.symlink_to(real_db)
    detached_wal = Path(f"{db_link}.wal")
    assert not detached_wal.exists()

    injected = [False]
    orig_read_bytes = Path.read_bytes

    def _inject_detached_wal(self: Path) -> bytes:
        if not injected[0] and self.resolve() == real_db.resolve():
            injected[0] = True
            detached_wal.write_bytes(alt_wal_bytes)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _inject_detached_wal)

    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(samples, interval_sec=5.0, decisions_db_paths=(db_link,))
    assert injected[0] is True
    assert receipt["checks"]["C7"]["status"] == "UNVERIFIED"
    assert any("AMBIGUOUS_DUCKDB_WAL_SIDECAR" in c for c in receipt["duckdb_snapshot_caveats"])
    assert receipt["certification_verdict"] != "PASS"


def test_codex_r5_p1_2_c1_binds_all_applicable_eligibility_records_and_rejects_contradictions() -> (
    None
):
    import copy

    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    as_of = "2026-12-03T01:05:00+00:00"

    # 1. Account-qualified 19:50 eligible + symbol-only key naming same account halted at 19:58
    pre_later_halt = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",  # 19:50 ET
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        },
        "NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:58:00+00:00",  # 19:58 ET — later halt!
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": True,
        },
    }
    r_halt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_later_halt,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert r_halt["checks"]["C1"]["status"] == "UNVERIFIED"
    assert r_halt["certification_verdict"] != "PASS"

    # 2. Same-timestamp (19:50 ET) opposite eligibility reads -> REJECTED!
    pre_tie = copy.deepcopy(pre_later_halt)
    pre_tie["NVDA"]["read_at_utc"] = "2026-12-03T00:50:00+00:00"
    r_tie, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_tie,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert r_tie["checks"]["C1"]["status"] == "UNVERIFIED"
    assert r_tie["certification_verdict"] != "PASS"

    # 3. Stage consumer ALSO rejects a digest-matched receipt carrying the later/tie halted record!
    base = _build_certified_positive_receipt()
    tampered = copy.deepcopy(base)
    tampered["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]["NVDA"] = {
        "account": "ALPACA_LIVE1",
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "read_at_ny_date": "2026-12-02",
        "in_1945_2000_et": True,
        "date_matches_handover": True,
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
        "verified": False,
    }
    tampered["receipt_sha256"] = canonical_receipt_sha256(tampered)
    res_stage = verify_protection_observation_receipt(tampered, as_of_utc=as_of)
    assert res_stage["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res_stage["reasons"]

    # 4. Positive control: two eligible records (19:50 & 19:58 ET) -> PASS in producer & stage!
    pre_both_ok = copy.deepcopy(pre_later_halt)
    pre_both_ok["NVDA"]["overnight_halted"] = False
    r_ok, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_both_ok,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert r_ok["checks"]["C1"]["status"] == "PASS"
    assert r_ok["certification_verdict"] == "PASS"
    cert_ok = dict(r_ok)
    cert_ok["stage_manifest_protection_gate_passed"] = True
    cert_ok["receipt_sha256"] = canonical_receipt_sha256(cert_ok)
    assert verify_protection_observation_receipt(cert_ok, as_of_utc=as_of)["accepted"] is True


def test_codex_r5_p1_3_atomic_replacement_of_second_alias_mid_copy_regroups_and_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    writer_db = tmp_path / "writer.duckdb"
    hard_link = tmp_path / "hardlink.duckdb"
    replacement_db = tmp_path / "replacement.duckdb"
    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()

    # 1. Clean checkpointed initial DB shared by hard_link and writer_db (zero WALs).
    _create_decisions_duckdb(writer_db, [], supervised_stops=[], wire_orders=[])
    os.link(writer_db, hard_link)

    # 2. Separate checkpointed DB holding 1 unmatched TRIGGERED stop (zero WALs).
    _create_decisions_duckdb(
        replacement_db,
        [],
        supervised_stops=[
            (trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "stop-replaced-9")
        ],
        wire_orders=[],
    )

    # 3. Atomically replace writer_db with replacement_db right on the first read_bytes()!
    swapped = [False]
    orig_read_bytes = Path.read_bytes

    def _swap_writer(self: Path) -> bytes:
        if not swapped[0] and self.resolve() == hard_link.resolve():
            swapped[0] = True
            os.replace(replacement_db, writer_db)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _swap_writer)

    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        decisions_db_paths=(hard_link, writer_db),
    )
    assert swapped[0] is True
    assert len(receipt["origin_sources"]["duckdb"]) == 2
    assert receipt["checks"]["C7"]["status"] == "UNVERIFIED"
    assert len(receipt["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1
    assert receipt["certification_verdict"] != "PASS"


def test_codex_r5_p2_1_process_epoch_with_vertical_bar_accepted_by_producer_and_stage() -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    as_of = "2026-12-03T01:05:00+00:00"

    # 1. Opaque process_epoch containing '|' MUST pass BOTH producer and stage consumer!
    samples_bar = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="nodeA|worker17"
    )
    receipt, _ = evaluate_samples(
        samples_bar,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["checks"]["C6"]["status"] == "PASS"
    assert receipt["certification_verdict"] == "PASS"
    certified = dict(receipt)
    certified["stage_manifest_protection_gate_passed"] = True
    certified["receipt_sha256"] = canonical_receipt_sha256(certified)
    res = verify_protection_observation_receipt(certified, as_of_utc=as_of)
    assert res["accepted"] is True, res

    # 2. Forged key-prefix injection inside process_epoch MUST be rejected by producer!
    samples_forged = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="nodeA|started_at_utc=2030-01-01T00:00:00Z"
    )
    r_forged, _ = evaluate_samples(samples_forged, interval_sec=5.0)
    assert r_forged["checks"]["C6"]["status"] == "UNVERIFIED"
    assert r_forged["checks"]["C6"]["details"]["process_continuity"] == "invalid_process_identity"


def test_codex_r5_p2_2_c7_tracks_subsequent_explicit_exit_order_ids_within_triggered_guard(
    tmp_path: Path,
) -> None:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    # 1. Initial real-exit wire matches +10s trigger, then +15s/+20s polls name different-exit
    # with NO replacement wire -> preserved and flagged UNVERIFIED!
    db_one_wire = _create_decisions_duckdb(
        tmp_path / "r5_p2_2_one_wire.duckdb",
        [],
        supervised_stops=[
            (
                (_BASE_TS + timedelta(seconds=9)).isoformat(),
                "ALPACA_LIVE1",
                "NVDA",
                "AFTER_HOURS",
                "TRIGGERED",
                "noesis-scanner-nvda-001",
            )
        ],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=11)).isoformat(),
                "ALPACA_LIVE1",
                "real-exit",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R0",
                "ACCEPTED",
                "noesis-scanner-nvda-001",
            )
        ],
    )
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    for idx, s in enumerate(samples):
        s["status"]["active_positions"][0]["exit_triggered"] = idx >= 2
        if idx == 2:
            s["status"]["active_positions"][0]["exit_order_id"] = "real-exit"
        elif idx >= 3:
            s["status"]["active_positions"][0]["exit_order_id"] = "different-exit"

    r_unexp, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(db_one_wire,),
    )
    c7_unexp = r_unexp["checks"]["C7"]
    assert c7_unexp["status"] == "UNVERIFIED"
    assert len(c7_unexp["details"]["subsequent_exit_order_ids_observed"]) == 1
    assert (
        c7_unexp["details"]["subsequent_exit_order_ids_observed"][0]["explained_by_wire"] is False
    )
    assert (
        c7_unexp["details"]["subsequent_exit_order_ids_observed"][0]["subsequent_exit_order_id"]
        == "different-exit"
    )
    assert len(c7_unexp["details"]["unmatched_triggered_exits"]) == 1
    assert r_unexp["certification_verdict"] != "PASS"

    # 2. Positive control: a separate accepted replacement wire for different-exit at +16s -> PASS!
    db_two_wires = _create_decisions_duckdb(
        tmp_path / "r5_p2_2_two_wires.duckdb",
        [],
        supervised_stops=[
            (
                (_BASE_TS + timedelta(seconds=9)).isoformat(),
                "ALPACA_LIVE1",
                "NVDA",
                "AFTER_HOURS",
                "TRIGGERED",
                "noesis-scanner-nvda-001",
            )
        ],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=11)).isoformat(),
                "ALPACA_LIVE1",
                "real-exit",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R0",
                "ACCEPTED",
                "noesis-scanner-nvda-001",
            ),
            (
                (_BASE_TS + timedelta(seconds=16)).isoformat(),
                "ALPACA_LIVE1",
                "different-exit",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT_R1",
                "ACCEPTED",
                "noesis-scanner-nvda-001",
            ),
        ],
    )
    r_ok, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(db_two_wires,),
    )
    c7_ok = r_ok["checks"]["C7"]
    assert c7_ok["status"] == "PASS"
    assert len(c7_ok["details"]["subsequent_exit_order_ids_observed"]) == 1
    assert c7_ok["details"]["subsequent_exit_order_ids_observed"][0]["explained_by_wire"] is True
    assert c7_ok["details"]["unmatched_triggered_exits"] == []
    assert r_ok["certification_verdict"] == "PASS"


# =============================================================================
# SENTINEL-REVIEW Opposite-Family Codex R6 P1 Regression Suite (P1-1 & P1-2)
# =============================================================================


def test_codex_r6_p1_1_physical_db_plus_symlink_alias_preserved_for_sidecar_and_inode_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import shutil

    real_dir = tmp_path / "real_store"
    alias_dir = tmp_path / "alias_store"
    alt_dir = tmp_path / "alt_store"
    real_dir.mkdir()
    alias_dir.mkdir()
    alt_dir.mkdir()

    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()
    real_db = real_dir / "lane.duckdb"
    _create_decisions_duckdb(
        real_db,
        [],
        supervised_stops=[
            (trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", "stop-r6-phys-1")
        ],
        wire_orders=[],
    )
    assert not Path(f"{real_db}.wal").exists()

    # Build a valid deletion WAL from a separate copy.
    alt_db = alt_dir / "lane.duckdb"
    shutil.copy2(real_db, alt_db)
    conn_alt = duckdb.connect(str(alt_db), config={"wal_autocheckpoint": "1GB"})
    try:
        conn_alt.execute("DELETE FROM paper_supervised_stops")
        alt_wal_bytes = Path(f"{alt_db}.wal").read_bytes()
    finally:
        conn_alt.close()

    # 1. Supply (real_db, db_link); inject detached WAL beside db_link on first read of real_db.
    db_link = alias_dir / "lane_link.duckdb"
    db_link.symlink_to(real_db)
    detached_wal = Path(f"{db_link}.wal")
    injected = [False]
    orig_read_bytes = Path.read_bytes

    def _inject_detached(self: Path) -> bytes:
        if not injected[0] and self.resolve() == real_db.resolve():
            injected[0] = True
            detached_wal.write_bytes(alt_wal_bytes)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _inject_detached)
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    r_wal, _ = evaluate_samples(samples, interval_sec=5.0, decisions_db_paths=(real_db, db_link))
    assert injected[0] is True
    assert r_wal["checks"]["C7"]["status"] == "UNVERIFIED"
    assert any("AMBIGUOUS_DUCKDB_WAL_SIDECAR" in c for c in r_wal["duckdb_snapshot_caveats"])
    assert r_wal["certification_verdict"] != "PASS"

    # 2. Supply (clean_db, clean_link); replace clean_link with real_db (1 unmatched stop) mid-copy.
    clean_db = tmp_path / "clean.duckdb"
    _create_decisions_duckdb(clean_db, [], supervised_stops=[], wire_orders=[])
    clean_link = alias_dir / "clean_link.duckdb"
    clean_link.symlink_to(clean_db)
    replacement_db = tmp_path / "replaced_target.duckdb"
    shutil.copy2(real_db, replacement_db)

    swapped = [False]

    def _replace_symlink(self: Path) -> bytes:
        if not swapped[0] and self.resolve() == clean_db.resolve():
            swapped[0] = True
            os.replace(replacement_db, clean_link)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _replace_symlink)
    r_swap, _ = evaluate_samples(
        samples, interval_sec=5.0, decisions_db_paths=(clean_db, clean_link)
    )
    assert swapped[0] is True
    assert len(r_swap["origin_sources"]["duckdb"]) == 2
    assert r_swap["checks"]["C7"]["status"] == "UNVERIFIED"
    assert len(r_swap["checks"]["C7"]["details"]["unmatched_triggered_exits"]) == 1
    assert r_swap["certification_verdict"] != "PASS"


def test_codex_r6_p1_2_c1_qualified_key_inference_and_key_body_disagreement_rejected() -> None:
    import copy

    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    as_of = "2026-12-03T01:05:00+00:00"

    # 1. Eligible symbol-keyed NVDA (19:50) + halted qualified key ALPACA_LIVE1:NVDA omitting symbol
    pre_omitted_sym = {
        "NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        },
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "read_at_utc": "2026-12-03T00:58:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": True,
        },
    }
    r_omit, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_omitted_sym,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    rec_qual = r_omit["checks"]["C1"]["details"]["pre_handover_1945_2000_records"][
        "ALPACA_LIVE1:NVDA"
    ]
    assert rec_qual["symbol"] == "NVDA"
    assert r_omit["checks"]["C1"]["status"] == "UNVERIFIED"
    assert r_omit["certification_verdict"] != "PASS"

    # 2. Key-vs-body disagreement (ALPACA_LIVE2:NVDA or ALPACA_LIVE1:AMD naming ALPACA_LIVE1:NVDA)
    for bad_key in ("ALPACA_LIVE2:NVDA", "ALPACA_LIVE1:AMD"):
        pre_bad = {
            bad_key: {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "read_at_utc": "2026-12-03T00:50:00+00:00",
                "tradable": True,
                "overnight_tradable": True,
                "overnight_halted": False,
            }
        }
        r_bad, _ = evaluate_samples(
            samples,
            interval_sec=5.0,
            origin_map=scanner,
            pre_handover_eligibility=pre_bad,
            require_overnight_window=True,
            durable_event_sequence_verified=True,
        )
        assert r_bad["checks"]["C1"]["status"] == "UNVERIFIED", bad_key
        assert r_bad["certification_verdict"] != "PASS", bad_key

        # Stage verifier MUST ALSO reject a digest-matched receipt carrying the mismatched key!
        base = _build_certified_positive_receipt()
        tampered = copy.deepcopy(base)
        orig_rec = tampered["checks"]["C1"]["details"]["pre_handover_1945_2000_records"].pop(
            "ALPACA_LIVE1:NVDA"
        )
        tampered["checks"]["C1"]["details"]["pre_handover_1945_2000_records"][bad_key] = orig_rec
        tampered["receipt_sha256"] = canonical_receipt_sha256(tampered)
        res_stage = verify_protection_observation_receipt(tampered, as_of_utc=as_of)
        assert res_stage["accepted"] is False, bad_key
        assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res_stage["reasons"], bad_key


# =============================================================================
# SENTINEL-REVIEW Opposite-Family Codex R7 P1 Regression & Control Suite
# =============================================================================


def _r7_positive_scanner_and_pre_elig() -> tuple[dict[str, Any], dict[str, Any]]:
    scanner = {"NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}}
    pre_elig = {
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",  # 19:50 ET
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    return scanner, pre_elig


def _r7_make_symlink_dotdot_hardlink_layout(
    tmp_path: Path,
    *,
    stop_id: str = "stop-r7-a1-1",
) -> tuple[Path, Path, Path, Path]:
    """Create a/mount -> b/child, hardlinked a/lane.duckdb & b/lane.duckdb, plus unmatched DB."""
    import os

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_b_child = dir_b / "child"
    dir_a.mkdir()
    dir_b_child.mkdir(parents=True)
    (dir_a / "mount").symlink_to(dir_b_child)

    a_lane = dir_a / "lane.duckdb"
    b_lane = dir_b / "lane.duckdb"
    _create_decisions_duckdb(a_lane, [], supervised_stops=[], wire_orders=[])
    os.link(a_lane, b_lane)
    alias_path = dir_a / "mount" / ".." / "lane.duckdb"

    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()
    unmatched_db = tmp_path / "unmatched_replacement.duckdb"
    _create_decisions_duckdb(
        unmatched_db,
        [],
        supervised_stops=[(trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED", stop_id)],
        wire_orders=[],
    )
    return a_lane, alias_path, b_lane, unmatched_db


def test_codex_r7_p1_1_a1_symlink_dotdot_rotation_regroups_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row A1 (Finding 1 regression).

    Unrepaired failure: _lexical_pathname collapses a/mount/../lane.duckdb onto
    a/lane.duckdb so the second name is dropped from watched_aliases; replacing
    b/lane.duckdb mid-read goes unseen and C7 + certification falsely PASS.
    """
    import os

    a_lane, alias_path, b_lane, unmatched_db = _r7_make_symlink_dotdot_hardlink_layout(
        tmp_path, stop_id="stop-r7-a1-1"
    )
    swapped = [False]
    orig_read_bytes = Path.read_bytes

    def _replace_on_first_read(self: Path) -> bytes:
        if not swapped[0] and self.resolve() == a_lane.resolve():
            swapped[0] = True
            os.replace(unmatched_db, b_lane)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _replace_on_first_read)
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(a_lane, alias_path),
    )
    assert swapped[0] is True
    assert receipt["checks"]["C7"]["status"] == "UNVERIFIED"
    assert receipt["certification_verdict"] != "PASS"
    sources = receipt["origin_sources"]["duckdb"]
    unmatched = receipt["checks"]["C7"]["details"]["unmatched_triggered_exits"]
    assert (len(sources) == 2 and len(unmatched) == 1) or any(
        s.get("status") == "UNVERIFIED" for s in sources
    )


def test_codex_r7_p1_1_a2_symlink_dotdot_reverse_order_rotation_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row A2 (Finding 1 regression): reverse argument order, replacing the second name's file.

    Unrepaired failure: _lexical_pathname drops a/lane.duckdb as a duplicate of
    a/mount/../lane.duckdb, so replacing a/lane.duckdb mid-read gives C7 PASS.
    """
    import os

    a_lane, alias_path, b_lane, unmatched_db = _r7_make_symlink_dotdot_hardlink_layout(
        tmp_path, stop_id="stop-r7-a2-1"
    )
    swapped = [False]
    orig_read_bytes = Path.read_bytes

    def _replace_second(self: Path) -> bytes:
        if not swapped[0] and self.resolve() == b_lane.resolve():
            swapped[0] = True
            os.replace(unmatched_db, a_lane)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _replace_second)
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(alias_path, a_lane),
    )
    assert swapped[0] is True
    assert receipt["checks"]["C7"]["status"] == "UNVERIFIED"
    assert receipt["certification_verdict"] != "PASS"
    sources = receipt["origin_sources"]["duckdb"]
    unmatched = receipt["checks"]["C7"]["details"]["unmatched_triggered_exits"]
    assert (len(sources) == 2 and len(unmatched) == 1) or any(
        s.get("status") == "UNVERIFIED" for s in sources
    )


def test_codex_r7_p1_1_a3_symlink_dotdot_detached_wal_sidecar_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row A3 (Finding 1 regression): detached WAL appears beside b/link.duckdb mid-read.

    Unrepaired failure: _lexical_pathname collapses a/mount/../link.duckdb(.wal) onto
    a/link.duckdb(.wal), so b/link.duckdb.wal goes unwatched and C7 falsely PASSES.
    """
    import shutil

    real_dir = tmp_path / "real"
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_b_child = dir_b / "child"
    alt_dir = tmp_path / "alt"
    real_dir.mkdir()
    dir_a.mkdir()
    dir_b_child.mkdir(parents=True)
    alt_dir.mkdir()
    (dir_a / "mount").symlink_to(dir_b_child)

    real_db = real_dir / "lane.duckdb"
    _create_decisions_duckdb(real_db, [], supervised_stops=[], wire_orders=[])
    assert not Path(f"{real_db}.wal").exists()

    alt_db = alt_dir / "lane.duckdb"
    shutil.copy2(real_db, alt_db)
    trig_ts = (_BASE_TS + timedelta(seconds=12)).isoformat()
    conn_alt = duckdb.connect(str(alt_db), config={"wal_autocheckpoint": "1GB"})
    try:
        conn_alt.execute(
            "INSERT INTO paper_supervised_stops VALUES (?, ?, ?, ?, ?)",
            [trig_ts, "ALPACA_LIVE1", "NVDA", "OVERNIGHT", "TRIGGERED"],
        )
        wal_bytes = Path(f"{alt_db}.wal").read_bytes()
    finally:
        conn_alt.close()

    a_link = dir_a / "link.duckdb"
    b_link = dir_b / "link.duckdb"
    a_link.symlink_to(real_db)
    b_link.symlink_to(real_db)
    alias_link = dir_a / "mount" / ".." / "link.duckdb"
    detached_wal = Path(f"{b_link}.wal")

    injected = [False]
    orig_read_bytes = Path.read_bytes

    def _inject_wal(self: Path) -> bytes:
        if not injected[0] and self.resolve() == real_db.resolve():
            injected[0] = True
            detached_wal.write_bytes(wal_bytes)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _inject_wal)
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(a_link, alias_link),
    )
    assert injected[0] is True
    assert receipt["checks"]["C7"]["status"] == "UNVERIFIED"
    assert receipt["certification_verdict"] != "PASS"


def test_codex_r7_p1_1_a4_symlink_dotdot_stable_control_passes_counted_once(
    tmp_path: Path,
) -> None:
    """Row A4 (Finding 1 control): A1 layout with no replacement passes and counts ledger once."""
    a_lane, alias_path, _b_lane, _unmatched_db = _r7_make_symlink_dotdot_hardlink_layout(
        tmp_path, stop_id="stop-r7-a4-unused"
    )
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(a_lane, alias_path),
    )
    assert receipt["checks"]["C7"]["status"] == "PASS"
    assert receipt["certification_verdict"] == "PASS"
    assert len(receipt["origin_sources"]["duckdb"]) == 1


def test_codex_r7_p1_1_a6_extract_trigger_latency_events_symlink_dotdot_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row A6 (Finding 1 regression): second loader path _resolve_duckdb_table_pairs (Path inputs).

    Unrepaired failure: _extract_duckdb_trigger_latency_events drops a/mount/../lane.duckdb
    and returns zero events instead of capturing the replacing ledger's unmatched trigger.
    """
    import os

    from tier0_sota.live import protection_gap_sampler as sampler_mod

    a_lane, alias_path, b_lane, unmatched_db = _r7_make_symlink_dotdot_hardlink_layout(
        tmp_path, stop_id="stop-r7-a6-1"
    )
    swapped = [False]
    orig_read_bytes = Path.read_bytes

    def _replace_on_first_read(self: Path) -> bytes:
        if not swapped[0] and self.resolve() == a_lane.resolve():
            swapped[0] = True
            os.replace(unmatched_db, b_lane)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _replace_on_first_read)
    events = sampler_mod._extract_duckdb_trigger_latency_events(
        (a_lane, alias_path),
        window_start_utc=_BASE_TS,
        window_end_utc=_BASE_TS + timedelta(seconds=20),
    )
    assert swapped[0] is True
    assert len(events) == 1
    assert events[0]["account"] == "ALPACA_LIVE1"
    assert events[0]["symbol"] == "NVDA"
    assert events[0]["exit_lifecycle_state"] == "unknown"


def _r7_make_verifier_receipt_with_extra_record(
    extra_key: str,
    extra_rec: dict[str, Any],
) -> dict[str, Any]:
    import copy

    base = _build_certified_positive_receipt()
    doc = copy.deepcopy(base)
    doc["checks"]["C1"]["details"]["pre_handover_1945_2000_records"][extra_key] = extra_rec
    doc["receipt_sha256"] = canonical_receipt_sha256(doc)
    return doc


def test_codex_r7_p1_2_b1_unqualified_key_symbol_disagreement_halt_rejected() -> None:
    """Row B1 (Finding 2 regression): key NVDA, body account ALPACA_LIVE1, symbol AMD, halted.

    Unrepaired failure: lines 1109-1116 skip the record on both producer and verifier,
    yielding C1 PASS / certification PASS and verifier accepted=True.
    """
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig["NVDA"] = {
        "account": "ALPACA_LIVE1",
        "symbol": "AMD",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert "ALPACA_LIVE1:NVDA" in pre_recs
    assert receipt["checks"]["C1"]["status"] == "UNVERIFIED"
    assert receipt["certification_verdict"] != "PASS"

    tampered = _r7_make_verifier_receipt_with_extra_record("NVDA", dict(pre_recs["NVDA"]))
    res = verify_protection_observation_receipt(tampered, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res["reasons"]


def test_codex_r7_p1_2_b2_cross_account_symbol_key_disagreement_halt_rejected() -> None:
    """Row B2 (Finding 2 regression): key ALPACA_LIVE2:NVDA, body ALPACA_LIVE1/AMD, halted.

    Unrepaired failure: neither body test nor key test binds the record, yielding C1 PASS
    and verifier accepted=True.
    """
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig["ALPACA_LIVE2:NVDA"] = {
        "account": "ALPACA_LIVE1",
        "symbol": "AMD",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert "ALPACA_LIVE1:NVDA" in pre_recs
    assert receipt["checks"]["C1"]["status"] == "UNVERIFIED"
    assert receipt["certification_verdict"] != "PASS"

    tampered = _r7_make_verifier_receipt_with_extra_record(
        "ALPACA_LIVE2:NVDA", dict(pre_recs["ALPACA_LIVE2:NVDA"])
    )
    res = verify_protection_observation_receipt(tampered, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res["reasons"]


def test_codex_r7_p1_2_b3_held_account_other_symbol_key_body_held_symbol_halt_rejected() -> None:
    """Row B3 (Finding 2 regression): key ALPACA_LIVE1:AMD, body ALPACA_LIVE2/NVDA, halted.

    Unrepaired failure: neither body test nor key test binds the record, yielding C1 PASS
    and verifier accepted=True.
    """
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig["ALPACA_LIVE1:AMD"] = {
        "account": "ALPACA_LIVE2",
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert "ALPACA_LIVE1:NVDA" in pre_recs
    assert receipt["checks"]["C1"]["status"] == "UNVERIFIED"
    assert receipt["certification_verdict"] != "PASS"

    tampered = _r7_make_verifier_receipt_with_extra_record(
        "ALPACA_LIVE1:AMD", dict(pre_recs["ALPACA_LIVE1:AMD"])
    )
    res = verify_protection_observation_receipt(tampered, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res["reasons"]


def test_codex_r7_p1_2_k1_single_eligible_control_passes() -> None:
    """Row K1 (Finding 2 control): ALPACA_LIVE1:NVDA eligible at 19:50 alone."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert (
        "ALPACA_LIVE1:NVDA" in receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    )
    assert receipt["checks"]["C1"]["status"] == "PASS"
    assert receipt["certification_verdict"] == "PASS"

    certified = dict(receipt)
    certified["stage_manifest_protection_gate_passed"] = True
    certified["receipt_sha256"] = canonical_receipt_sha256(certified)
    res = verify_protection_observation_receipt(certified, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is True
    assert res["reasons"] == []


def test_codex_r7_p1_2_k2_matching_symbol_later_halt_control_rejected() -> None:
    """Row K2 (Finding 2 fail-closed control): B1 with body symbol set to NVDA."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig["NVDA"] = {
        "account": "ALPACA_LIVE1",
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert "ALPACA_LIVE1:NVDA" in pre_recs
    assert receipt["checks"]["C1"]["status"] == "UNVERIFIED"
    assert receipt["certification_verdict"] != "PASS"

    tampered = _r7_make_verifier_receipt_with_extra_record("NVDA", dict(pre_recs["NVDA"]))
    res = verify_protection_observation_receipt(tampered, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res["reasons"]


def test_codex_r7_p1_2_k4_trimmed_case_and_inferred_qualified_key_controls_pass() -> None:
    """Row K4 (Finding 2 control): trimmed lower-case symbol key & omitted body fields."""
    scanner, _ = _r7_positive_scanner_and_pre_elig()
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    as_of = "2026-12-03T01:05:00+00:00"

    # (i) Key with surrounding spaces and lower-case symbol
    pre_spaced = {
        "  ALPACA_LIVE1:nvda  ": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    r1, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_spaced,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert (
        "  ALPACA_LIVE1:nvda  " in r1["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    )
    assert r1["checks"]["C1"]["status"] == "PASS"
    assert r1["certification_verdict"] == "PASS"
    c1 = dict(r1)
    c1["stage_manifest_protection_gate_passed"] = True
    c1["receipt_sha256"] = canonical_receipt_sha256(c1)
    assert verify_protection_observation_receipt(c1, as_of_utc=as_of)["accepted"] is True

    # (ii) Qualified key whose body omits account and symbol
    pre_omitted = {
        "ALPACA_LIVE1:NVDA": {
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        }
    }
    r2, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_omitted,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert "ALPACA_LIVE1:NVDA" in r2["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert r2["checks"]["C1"]["status"] == "PASS"
    assert r2["certification_verdict"] == "PASS"
    c2 = dict(r2)
    c2["stage_manifest_protection_gate_passed"] = True
    c2["receipt_sha256"] = canonical_receipt_sha256(c2)
    assert verify_protection_observation_receipt(c2, as_of_utc=as_of)["accepted"] is True


def test_codex_r7_p1_2_k5_other_symbol_halt_control_does_not_bind() -> None:
    """Row K5 (Finding 2 control against binding too much): halted AMD on same account."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig["AMD"] = {
        "account": "ALPACA_LIVE1",
        "symbol": "AMD",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert "ALPACA_LIVE1:NVDA" in pre_recs
    assert receipt["checks"]["C1"]["status"] == "PASS"
    assert receipt["certification_verdict"] == "PASS"

    certified = _r7_make_verifier_receipt_with_extra_record("AMD", dict(pre_recs["AMD"]))
    res = verify_protection_observation_receipt(certified, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is True
    assert res["reasons"] == []


def test_codex_r7_p1_2_k6_qualified_key_body_symbol_disagreement_control_rejected() -> None:
    """Row K6 (Finding 2 control): eligible under NVDA + halted ALPACA_LIVE1:NVDA w/ body AMD."""
    import copy

    scanner, _ = _r7_positive_scanner_and_pre_elig()
    pre_elig = {
        "NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "NVDA",
            "read_at_utc": "2026-12-03T00:50:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": False,
        },
        "ALPACA_LIVE1:NVDA": {
            "account": "ALPACA_LIVE1",
            "symbol": "AMD",
            "read_at_utc": "2026-12-03T00:58:00+00:00",
            "tradable": True,
            "overnight_tradable": True,
            "overnight_halted": True,
        },
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert "NVDA" in pre_recs
    assert pre_recs["NVDA"]["verified"] is True
    assert receipt["checks"]["C1"]["status"] == "UNVERIFIED"
    assert receipt["certification_verdict"] != "PASS"

    base = _build_certified_positive_receipt()
    tampered = copy.deepcopy(base)
    tampered["checks"]["C1"]["details"]["pre_handover_1945_2000_records"] = copy.deepcopy(pre_recs)
    tampered["receipt_sha256"] = canonical_receipt_sha256(tampered)
    res = verify_protection_observation_receipt(tampered, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res["reasons"]


def test_codex_r7_p1_2_k9_separate_account_qualified_key_halt_control_does_not_bind() -> None:
    """Row K9 (Admission stamp item 5 control): halted ALPACA_LIVE2:NVDA does not touch position."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig["ALPACA_LIVE2:NVDA"] = {
        "account": "ALPACA_LIVE2",
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert "ALPACA_LIVE1:NVDA" in pre_recs
    assert receipt["checks"]["C1"]["status"] == "PASS"
    assert receipt["certification_verdict"] == "PASS"

    certified = _r7_make_verifier_receipt_with_extra_record(
        "ALPACA_LIVE2:NVDA", dict(pre_recs["ALPACA_LIVE2:NVDA"])
    )
    res = verify_protection_observation_receipt(certified, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is True
    assert res["reasons"] == []


def test_codex_r7_p1_2_k10_separate_account_unqualified_key_halt_control_does_not_bind() -> None:
    """Row K10 (Admission stamp item 5 control): halted key NVDA w/ body ALPACA_LIVE2 ignored."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig["NVDA"] = {
        "account": "ALPACA_LIVE2",
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    assert "ALPACA_LIVE1:NVDA" in pre_recs
    assert receipt["checks"]["C1"]["status"] == "PASS"
    assert receipt["certification_verdict"] == "PASS"

    certified = _r7_make_verifier_receipt_with_extra_record("NVDA", dict(pre_recs["NVDA"]))
    res = verify_protection_observation_receipt(certified, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is True
    assert res["reasons"] == []


def _r7_write_synthetic_trace_and_cov(tmp_path: Path) -> tuple[Path, Path]:
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(
        "\n".join(json.dumps(s, sort_keys=True) for s in samples) + "\n",
        encoding="utf-8",
    )
    cov_file = tmp_path / "synthetic_coverage.json"
    cov_file.write_text(json.dumps(samples[0]["coverage"]), encoding="utf-8")
    return trace_file, cov_file


def test_codex_r7_p1_3_c1_duplicate_eligibility_member_rejected_by_loader_and_cli(
    tmp_path: Path,
) -> None:
    """Row C1 (Finding 3 regression): duplicate ALPACA_LIVE1:NVDA in eligibility JSON.

    Unrepaired failure: _load_origin_map_file uses plain json.loads keeping the last
    eligible member, returning no error and writing a receipt with C1 PASS.
    """
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    trace_file, cov_file = _r7_write_synthetic_trace_and_cov(tmp_path)
    elig_file = tmp_path / "dup_elig.json"
    elig_bytes = (
        b"{\n"
        b'  "ALPACA_LIVE1:NVDA": {\n'
        b'    "account": "ALPACA_LIVE1", "symbol": "NVDA",\n'
        b'    "read_at_utc": "2026-12-03T00:58:00+00:00",\n'
        b'    "tradable": true, "overnight_tradable": true, "overnight_halted": true\n'
        b"  },\n"
        b'  "ALPACA_LIVE1:NVDA": {\n'
        b'    "account": "ALPACA_LIVE1", "symbol": "NVDA",\n'
        b'    "read_at_utc": "2026-12-03T00:50:00+00:00",\n'
        b'    "tradable": true, "overnight_tradable": true, "overnight_halted": false\n'
        b"  }\n"
        b"}\n"
    )
    elig_file.write_bytes(elig_bytes)

    with pytest.raises(ValueError) as exc_loader:
        sampler_mod._load_origin_map_file(elig_file)
    assert str(elig_file) in str(exc_loader.value)
    assert "ALPACA_LIVE1:NVDA" in str(exc_loader.value)

    receipt_path = tmp_path / "receipt_should_not_exist.json"
    with pytest.raises(ValueError) as exc_cli:
        main(
            [
                "--replay-jsonl",
                str(trace_file),
                "--coverage-path",
                str(cov_file),
                "--interval-sec",
                "5",
                "--pre-handover-eligibility-json",
                str(elig_file),
                "--receipt-path",
                str(receipt_path),
                "--require-overnight-window",
            ]
        )
    assert str(elig_file) in str(exc_cli.value)
    assert "ALPACA_LIVE1:NVDA" in str(exc_cli.value)
    assert not receipt_path.exists()


def test_codex_r7_p1_3_c2_duplicate_receipt_pre_handover_member_rejected_by_verifier(
    tmp_path: Path,
) -> None:
    """Row C2 (Finding 3 regression): duplicate pre_handover_1945_2000_records key in receipt file.

    Unrepaired failure: verify_protection_observation_receipt decodes with plain json.loads
    so the last (eligible) member wins and the valid-digest receipt is accepted.
    """
    base = _build_certified_positive_receipt()
    raw_json = json.dumps(base, sort_keys=True)
    halted_member = (
        '"ALPACA_LIVE1:NVDA": '
        + json.dumps(
            {
                "account": "ALPACA_LIVE1",
                "symbol": "NVDA",
                "read_at_utc": "2026-12-03T00:58:00+00:00",
                "read_at_ny_date": "2026-12-02",
                "in_1945_2000_et": True,
                "date_matches_handover": True,
                "tradable": True,
                "overnight_tradable": True,
                "overnight_halted": True,
                "verified": False,
            },
            sort_keys=True,
        )
        + ", "
    )
    anchor = '"pre_handover_1945_2000_records": {"ALPACA_LIVE1:NVDA":'
    assert anchor in raw_json
    dup_json = raw_json.replace(
        anchor,
        f'"pre_handover_1945_2000_records": {{{halted_member}"ALPACA_LIVE1:NVDA":',
        1,
    )
    receipt_file = tmp_path / "dup_pre_receipt.json"
    receipt_file.write_bytes(dup_json.encode("utf-8"))

    res = verify_protection_observation_receipt(receipt_file, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "RECEIPT_UNREADABLE" in res["reasons"]


def test_codex_r7_p1_3_c3_duplicate_receipt_stage_flag_rejected_by_verifier(
    tmp_path: Path,
) -> None:
    """Row C3 (Finding 3 regression): duplicate stage_manifest_protection_gate_passed in receipt.

    Unrepaired failure: plain json.loads keeps the second (true) value and accepts the receipt.
    """
    base = _build_certified_positive_receipt()
    raw_json = json.dumps(base, sort_keys=True)
    anchor = '"stage_manifest_protection_gate_passed": true'
    assert anchor in raw_json
    dup_json = raw_json.replace(
        anchor,
        '"stage_manifest_protection_gate_passed": false, '
        '"stage_manifest_protection_gate_passed": true',
        1,
    )
    receipt_file = tmp_path / "dup_stage_flag_receipt.json"
    receipt_file.write_bytes(dup_json.encode("utf-8"))

    res = verify_protection_observation_receipt(receipt_file, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert "RECEIPT_UNREADABLE" in res["reasons"]


def test_codex_r7_p1_3_c4_duplicate_origin_map_member_rejected_by_loader_and_cli(
    tmp_path: Path,
) -> None:
    """Row C4 (Finding 3 regression): duplicate NVDA member in origin-map JSON.

    Unrepaired failure: plain json.loads keeps the second (scanner) entry without error.
    """
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    trace_file, cov_file = _r7_write_synthetic_trace_and_cov(tmp_path)
    origin_file = tmp_path / "dup_origin.json"
    origin_file.write_bytes(
        b"{\n"
        b'  "NVDA": {"origin": "UNKNOWN_EXTERNAL", "entry_authority": "MANUAL"},\n'
        b'  "NVDA": {"origin": "TREND_ALIGNED_LONG", "entry_authority": "AUTONOMOUS"}\n'
        b"}\n"
    )

    with pytest.raises(ValueError) as exc_loader:
        sampler_mod._load_origin_map_file(origin_file)
    assert str(origin_file) in str(exc_loader.value)
    assert "NVDA" in str(exc_loader.value)

    receipt_path = tmp_path / "origin_receipt_should_not_exist.json"
    with pytest.raises(ValueError) as exc_cli:
        main(
            [
                "--replay-jsonl",
                str(trace_file),
                "--coverage-path",
                str(cov_file),
                "--interval-sec",
                "5",
                "--origin-map-json",
                str(origin_file),
                "--receipt-path",
                str(receipt_path),
            ]
        )
    assert str(origin_file) in str(exc_cli.value)
    assert "NVDA" in str(exc_cli.value)
    assert not receipt_path.exists()


def test_codex_r7_p1_3_c5_duplicate_coverage_member_unreadable_in_snapshot_and_window(
    tmp_path: Path,
) -> None:
    """Row C5 (Finding 3 regression): coverage JSON repeats share_protection_table.

    Unrepaired failure: _read_json_snapshot returns ok=True keeping the second clean table,
    and run_observation_window records coverage_read_ok=True.
    """
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    unprotected_row = _make_row(
        synthetically_supervised_shares=0,
        unprotected_shares_count=1,
        unprotected_reason="NO_GUARD",
        mode="UNPROTECTED:NO_GUARD",
    )
    clean_row = _make_row()
    clean_cov = _make_coverage(generated_at=_BASE_TS, session="OVERNIGHT", rows=[clean_row])
    base_fields = {
        k: v
        for k, v in clean_cov.items()
        if k
        not in {
            "share_protection_table",
            "unprotected_shares_count",
            "synthetically_supervised_shares",
            "all_shares_protected",
        }
    }
    raw_parts = [f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(base_fields.items())]
    # First copy: unprotected row with matching totals; second copy: clean row with matching totals
    raw_parts.extend(
        [
            f'"share_protection_table": {json.dumps([unprotected_row])}',
            '"unprotected_shares_count": 1',
            '"synthetically_supervised_shares": 0',
            '"all_shares_protected": false',
            f'"share_protection_table": {json.dumps([clean_row])}',
            '"unprotected_shares_count": 0',
            '"synthetically_supervised_shares": 1',
            '"all_shares_protected": true',
        ]
    )
    cov_file = tmp_path / "dup_coverage.json"
    cov_file.write_bytes(("{" + ", ".join(raw_parts) + "}\n").encode("utf-8"))

    snap = sampler_mod._read_json_snapshot(cov_file, attempts=1, retry_delay_sec=0.0)
    assert snap["ok"] is False

    out_jsonl = tmp_path / "window.jsonl"
    receipt = run_observation_window(
        SamplerConfig(
            coverage_path=cov_file,
            out_jsonl=out_jsonl,
            interval_sec=5.0,
            max_samples=1,
        ),
        clock_utc=lambda: _BASE_TS,
        clock_mono=lambda: 100.0,
        wait_fn=lambda _s: None,
    )
    assert receipt["collection_status"] == "COLLECTION_FAILED"
    assert receipt["certification_verdict"] != "PASS"
    sample_lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert sample_lines[0]["coverage_read_ok"] is False
    assert sample_lines[0]["coverage_error"] is not None


def test_codex_r7_p1_3_c6_duplicate_replay_trace_line_member_rejected(tmp_path: Path) -> None:
    """Row C6 (Finding 3 regression): replay JSONL line 3 contains a repeated member.

    Unrepaired failure: evaluate_jsonl_trace calls plain json.loads and keeps the last member.
    """
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    assert len(samples) == 5
    anchor = '"record_type": "sample"'
    lines: list[str] = []
    for idx, sample in enumerate(samples):
        line = json.dumps(sample, sort_keys=True)
        if idx == 2:
            assert line.count(anchor) == 1
            line = line.replace(
                anchor, '"record_type": "gap_transition", "record_type": "sample"', 1
            )
        lines.append(line)
    trace_file = tmp_path / "dup_trace.jsonl"
    trace_file.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    with pytest.raises(ValueError) as exc_info:
        evaluate_jsonl_trace(trace_file, interval_sec=5.0)
    assert not isinstance(exc_info.value, json.JSONDecodeError)
    err_msg = str(exc_info.value)
    prefix = f"{trace_file}:"
    assert err_msg.startswith(prefix)
    rest = err_msg[len(prefix) :]
    assert rest.split(":", 1)[0] == "3"
    assert "duplicate JSON member 'record_type'" in rest


def test_codex_r7_p1_3_k7_unique_eligibility_files_control_behavior_preserved(
    tmp_path: Path,
) -> None:
    """Row K7 (Finding 3 control): single eligible -> C1 PASS; two distinct keys -> UNVERIFIED."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    scanner, _ = _r7_positive_scanner_and_pre_elig()

    single_file = tmp_path / "single_elig.json"
    single_file.write_bytes(
        b"{\n"
        b'  "ALPACA_LIVE1:NVDA": {\n'
        b'    "account": "ALPACA_LIVE1", "symbol": "NVDA",\n'
        b'    "read_at_utc": "2026-12-03T00:50:00+00:00",\n'
        b'    "tradable": true, "overnight_tradable": true, "overnight_halted": false\n'
        b"  }\n"
        b"}\n"
    )
    loaded_single = sampler_mod._load_origin_map_file(single_file)
    r_single, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=loaded_single,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert r_single["checks"]["C1"]["status"] == "PASS"

    two_keys_file = tmp_path / "two_keys_elig.json"
    two_keys_file.write_bytes(
        b"{\n"
        b'  "ALPACA_LIVE1:NVDA": {\n'
        b'    "account": "ALPACA_LIVE1", "symbol": "NVDA",\n'
        b'    "read_at_utc": "2026-12-03T00:50:00+00:00",\n'
        b'    "tradable": true, "overnight_tradable": true, "overnight_halted": false\n'
        b"  },\n"
        b'  "NVDA": {\n'
        b'    "account": "ALPACA_LIVE1", "symbol": "NVDA",\n'
        b'    "read_at_utc": "2026-12-03T00:58:00+00:00",\n'
        b'    "tradable": true, "overnight_tradable": true, "overnight_halted": true\n'
        b"  }\n"
        b"}\n"
    )
    loaded_two = sampler_mod._load_origin_map_file(two_keys_file)
    assert loaded_two is not None and len(loaded_two) == 2
    r_two, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=loaded_two,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert r_two["checks"]["C1"]["status"] == "UNVERIFIED"


def test_codex_r7_p1_3_k8_same_key_in_different_objects_and_case_space_variants_allowed(
    tmp_path: Path,
) -> None:
    """Row K8 (Finding 3 control): same key in distinct objects & case/space variants allowed."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    variants_file = tmp_path / "variants.json"
    variants_file.write_bytes(
        b"{\n"
        b'  "NVDA": {"account": "ALPACA_LIVE1", "origin": "TREND_ALIGNED_LONG"},\n'
        b'  "nvda": {"account": "ALPACA_LIVE1", "origin": "TREND_ALIGNED_LONG"},\n'
        b'  " NVDA ": {"account": "ALPACA_LIVE1", "origin": "TREND_ALIGNED_LONG"}\n'
        b"}\n"
    )
    loaded = sampler_mod._load_origin_map_file(variants_file)
    assert loaded is not None
    assert set(loaded.keys()) == {"NVDA", "nvda", " NVDA "}
    assert all(loaded[k]["account"] == "ALPACA_LIVE1" for k in ("NVDA", "nvda", " NVDA "))

    base = _build_certified_positive_receipt()
    receipt_file = tmp_path / "positive_receipt.json"
    write_receipt_atomic(receipt_file, base)
    res = verify_protection_observation_receipt(receipt_file, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is True
    assert res["reasons"] == []


def _r8_triggered_stop(symbol: str) -> tuple[str, str, str, str, str]:
    return (
        (_BASE_TS + timedelta(seconds=12)).isoformat(),
        "ALPACA_LIVE1",
        symbol,
        "OVERNIGHT",
        "TRIGGERED",
    )


def test_codex_r8_a7_extract_trigger_missing_dotdot_fails_closed(tmp_path: Path) -> None:
    """Row A7 (Correction 1 regression): missing/../ path fails closed on pass 3, never []."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    ledger1 = _create_decisions_duckdb(
        l1_dir / "ledger1.duckdb",
        [],
        supervised_stops=[],
        wire_orders=[],
    )
    a_dir = tmp_path / "a"
    a_dir.mkdir()
    _create_decisions_duckdb(
        a_dir / "lane.duckdb",
        [],
        supervised_stops=[_r8_triggered_stop("NVDA")],
        wire_orders=[],
    )
    bad_path = a_dir / "missing" / ".." / "lane.duckdb"
    assert not (a_dir / "missing").exists()

    with pytest.raises(RuntimeError) as ei:
        sampler_mod._extract_duckdb_trigger_latency_events(
            (ledger1, bad_path),
            window_start_utc=_BASE_TS,
            window_end_utc=_BASE_TS + timedelta(seconds=20),
        )
    assert type(ei.value) is sampler_mod._DuckdbSnapshotReadError
    err_msg = str(ei.value)
    assert str(bad_path) in err_msg
    assert "missing/../lane.duckdb" in err_msg
    assert "DUCKDB_ALIAS_INODE_DIVERGED" in err_msg


def test_codex_r8_a8_extract_trigger_symlink_detached_wal_fails_closed(tmp_path: Path) -> None:
    """Row A8 (Correction 1 regression): symlink with rogue detached WAL fails closed on pass 1."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    ledger1 = _create_decisions_duckdb(
        l1_dir / "ledger1.duckdb",
        [],
        supervised_stops=[_r8_triggered_stop("AMD")],
        wire_orders=[],
    )
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_db = _create_decisions_duckdb(
        real_dir / "lane.duckdb",
        [],
        supervised_stops=[_r8_triggered_stop("NVDA")],
        wire_orders=[],
    )
    x_dir = tmp_path / "x"
    x_dir.mkdir()
    link_db = x_dir / "link.duckdb"
    link_db.symlink_to(real_db)
    (x_dir / "link.duckdb.wal").write_bytes(b"ROGUE-DETACHED-WAL")

    with pytest.raises(RuntimeError) as ei:
        sampler_mod._extract_duckdb_trigger_latency_events(
            (ledger1, link_db),
            window_start_utc=_BASE_TS,
            window_end_utc=_BASE_TS + timedelta(seconds=20),
        )
    assert type(ei.value) is sampler_mod._DuckdbSnapshotReadError
    err_msg = str(ei.value)
    assert str(link_db) in err_msg
    assert "AMBIGUOUS_DUCKDB_WAL_SIDECAR" in err_msg


def test_codex_r8_a9_extractors_absent_duckdb_fails_closed(tmp_path: Path) -> None:
    """Row A9 (Correction 1 regression): absent DuckDB fails closed in both extractors."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    ledger1 = _create_decisions_duckdb(
        l1_dir / "ledger1.duckdb",
        [],
        supervised_stops=[_r8_triggered_stop("AMD")],
        wire_orders=[
            (
                (_BASE_TS + timedelta(seconds=13)).isoformat(),
                "ALPACA_LIVE1",
                "wire-r8-a9-1",
                "NVDA",
                "STOP_LIMIT_SUPERVISED_EXIT",
                "accepted",
            )
        ],
    )
    absent_db = tmp_path / "absent.duckdb"
    assert not absent_db.exists()

    with pytest.raises(RuntimeError) as ei_trig:
        sampler_mod._extract_duckdb_trigger_latency_events(
            (ledger1, absent_db),
            window_start_utc=_BASE_TS,
            window_end_utc=_BASE_TS + timedelta(seconds=20),
        )
    assert type(ei_trig.value) is sampler_mod._DuckdbSnapshotReadError
    assert str(absent_db) in str(ei_trig.value)
    assert "DuckDB file not found" in str(ei_trig.value)

    with pytest.raises(RuntimeError) as ei_wire:
        sampler_mod._extract_duckdb_wire_exit_orders(
            (ledger1, absent_db),
            window_start_utc=_BASE_TS,
            window_end_utc=_BASE_TS + timedelta(seconds=20),
        )
    assert type(ei_wire.value) is sampler_mod._DuckdbSnapshotReadError
    assert str(absent_db) in str(ei_wire.value)
    assert "DuckDB file not found" in str(ei_wire.value)


def test_codex_r8_k11_extract_trigger_two_clean_ledgers_control(tmp_path: Path) -> None:
    """Row K11 (Correction 1 control): two clean ledgers yield both events without error."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    ledger1 = _create_decisions_duckdb(
        l1_dir / "ledger1.duckdb",
        [],
        supervised_stops=[_r8_triggered_stop("NVDA")],
        wire_orders=[],
    )
    l2_dir = tmp_path / "l2"
    l2_dir.mkdir()
    ledger2 = _create_decisions_duckdb(
        l2_dir / "ledger2.duckdb",
        [],
        supervised_stops=[_r8_triggered_stop("AMD")],
        wire_orders=[],
    )
    events = sampler_mod._extract_duckdb_trigger_latency_events(
        (ledger1, ledger2),
        window_start_utc=_BASE_TS,
        window_end_utc=_BASE_TS + timedelta(seconds=20),
    )
    assert len(events) == 2
    assert {ev["symbol"] for ev in events} == {"NVDA", "AMD"}


def test_codex_r8_k12_extract_trigger_two_empty_ledgers_control(tmp_path: Path) -> None:
    """Row K12 (Correction 1 control): two clean empty ledgers return [] without error."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    ledger1 = _create_decisions_duckdb(
        l1_dir / "ledger1.duckdb",
        [],
        supervised_stops=[],
        wire_orders=[],
    )
    l2_dir = tmp_path / "l2"
    l2_dir.mkdir()
    ledger2 = _create_decisions_duckdb(
        l2_dir / "ledger2.duckdb",
        [],
        supervised_stops=[],
        wire_orders=[],
    )
    events = sampler_mod._extract_duckdb_trigger_latency_events(
        (ledger1, ledger2),
        window_start_utc=_BASE_TS,
        window_end_utc=_BASE_TS + timedelta(seconds=20),
    )
    assert events == []


def test_codex_r8_k13_extract_trigger_unrelated_table_db_control(tmp_path: Path) -> None:
    """Row K13 (Correction 1 control): clean DB with none of the three tables returns AMD event."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    ledger1 = _create_decisions_duckdb(
        l1_dir / "ledger1.duckdb",
        [],
        supervised_stops=[_r8_triggered_stop("AMD")],
        wire_orders=[],
    )
    l2_dir = tmp_path / "l2"
    l2_dir.mkdir()
    other_db = l2_dir / "unrelated.duckdb"
    conn = duckdb.connect(str(other_db))
    try:
        conn.execute("CREATE TABLE unrelated_notes (id INTEGER, label VARCHAR)")
        conn.execute("INSERT INTO unrelated_notes VALUES (1, 'ok')")
    finally:
        conn.close()

    events = sampler_mod._extract_duckdb_trigger_latency_events(
        (ledger1, other_db),
        window_start_utc=_BASE_TS,
        window_end_utc=_BASE_TS + timedelta(seconds=20),
    )
    assert len(events) == 1
    assert events[0]["symbol"] == "AMD"


def test_codex_r8_k14_evaluate_samples_missing_dotdot_control(tmp_path: Path) -> None:
    """Row K14 (Correction 1 control): ordinary evaluate_samples path unchanged on A7 ledgers."""
    l1_dir = tmp_path / "l1"
    l1_dir.mkdir()
    ledger1 = _create_decisions_duckdb(
        l1_dir / "ledger1.duckdb",
        [],
        supervised_stops=[],
        wire_orders=[],
    )
    a_dir = tmp_path / "a"
    a_dir.mkdir()
    _create_decisions_duckdb(
        a_dir / "lane.duckdb",
        [],
        supervised_stops=[_r8_triggered_stop("NVDA")],
        wire_orders=[],
    )
    bad_path = a_dir / "missing" / ".." / "lane.duckdb"
    assert not (a_dir / "missing").exists()

    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
        decisions_db_paths=(ledger1, bad_path),
    )
    assert len(receipt["origin_sources"]["duckdb"]) == 2
    second = receipt["origin_sources"]["duckdb"][1]
    assert second["status"] == "UNVERIFIED"
    assert second["ok"] is False
    assert str(second["error"]).startswith("DUCKDB_ALIAS_INODE_DIVERGED")
    assert receipt["checks"]["C7"]["status"] == "UNVERIFIED"
    assert receipt["checks"]["C7"]["reasons"] == ["DUCKDB_SNAPSHOT_COPY_UNVERIFIED"]
    assert receipt["certification_verdict"] == "UNVERIFIED"
    assert receipt["checks"]["C7"]["details"]["unmatched_triggered_exits"] == []


def test_codex_r8_c6b_duplicate_replay_trace_line5_member_rejected(tmp_path: Path) -> None:
    """Row C6B (Correction 2 control): repeated record_type member on line 5 pins line 5."""
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    assert len(samples) == 5
    anchor = '"record_type": "sample"'
    lines: list[str] = []
    for idx, sample in enumerate(samples):
        line = json.dumps(sample, sort_keys=True)
        if idx == 4:
            assert line.count(anchor) == 1
            line = line.replace(
                anchor, '"record_type": "gap_transition", "record_type": "sample"', 1
            )
        lines.append(line)
    trace_file = tmp_path / "dup_trace_line5.jsonl"
    trace_file.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    with pytest.raises(ValueError) as exc_info:
        evaluate_jsonl_trace(trace_file, interval_sec=5.0)
    assert not isinstance(exc_info.value, json.JSONDecodeError)
    err_msg = str(exc_info.value)
    prefix = f"{trace_file}:"
    assert err_msg.startswith(prefix)
    rest = err_msg[len(prefix) :]
    assert rest.split(":", 1)[0] == "5"
    assert "duplicate JSON member 'record_type'" in rest


def _r8_assert_arm2_duplicate_text(text: str, member: str) -> None:
    import re

    assert member in text
    found = re.findall(r"line \d+ column \d+ \(char \d+\)", text)
    assert found == []
    assert "position unavailable" in text


def test_codex_r8_d1_duplicate_coverage_snapshot_no_fake_position(tmp_path: Path) -> None:
    """Row D1 (Correction 3 regression): duplicate coverage member never reports char 0."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    cov_text = json.dumps(
        _make_coverage(generated_at=_BASE_TS, session="OVERNIGHT", rows=[_make_row()]),
        indent=2,
        sort_keys=True,
    )
    anchor = '"symbol": "NVDA"'
    assert cov_text.count(anchor) == 1
    dup_text = cov_text.replace(anchor, '"symbol": "AMD", "symbol": "NVDA"', 1)
    cov_path = tmp_path / "d1_dup_coverage.json"
    cov_path.write_text(dup_text, encoding="utf-8")

    snap = sampler_mod._read_json_snapshot(cov_path, attempts=1, retry_delay_sec=0.0)
    assert snap["ok"] is False
    assert isinstance(snap["error"], str)
    _r8_assert_arm2_duplicate_text(snap["error"], "symbol")


def test_codex_r8_d2_duplicate_coverage_window_and_receipt_no_fake_position(
    tmp_path: Path,
) -> None:
    """Row D2 (Correction 3 regression): window JSONL and C2 receipt error never report char 0."""
    cov_text = json.dumps(
        _make_coverage(generated_at=_BASE_TS, session="OVERNIGHT", rows=[_make_row()]),
        indent=2,
        sort_keys=True,
    )
    anchor = '"symbol": "NVDA"'
    assert cov_text.count(anchor) == 1
    dup_text = cov_text.replace(anchor, '"symbol": "AMD", "symbol": "NVDA"', 1)
    cov_path = tmp_path / "d2_dup_coverage.json"
    cov_path.write_text(dup_text, encoding="utf-8")
    out_jsonl = tmp_path / "d2_window.jsonl"
    receipt_path = tmp_path / "receipt.json"

    receipt = run_observation_window(
        SamplerConfig(
            coverage_path=cov_path,
            out_jsonl=out_jsonl,
            receipt_path=receipt_path,
            interval_sec=5.0,
            max_samples=1,
        ),
        clock_utc=lambda: _BASE_TS,
        clock_mono=lambda: 100.0,
        wait_fn=lambda _s: None,
    )
    sample0 = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert sample0["coverage_read_ok"] is False
    c2_failures = [
        f
        for f in receipt["checks"]["C2"]["details"]["failures"]
        if f.get("code") == "COVERAGE_READ_ERROR"
    ]
    assert len(c2_failures) >= 1
    disk_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    disk_c2 = [
        f
        for f in disk_receipt["checks"]["C2"]["details"]["failures"]
        if f.get("code") == "COVERAGE_READ_ERROR"
    ]
    assert len(disk_c2) >= 1
    for text in (sample0["coverage_error"], c2_failures[0]["detail"], disk_c2[0]["detail"]):
        assert isinstance(text, str)
        _r8_assert_arm2_duplicate_text(text, "symbol")


def test_codex_r8_d3_duplicate_status_window_and_receipt_no_fake_position(
    tmp_path: Path,
) -> None:
    """Row D3 (Correction 3 regression): duplicate status member never reports char 0."""
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    cov_path = tmp_path / "d3_clean_coverage.json"
    cov_path.write_text(json.dumps(samples[0]["coverage"]), encoding="utf-8")

    status_text = json.dumps(samples[0]["status"], indent=2, sort_keys=True)
    anchor = '"reconcile_faults": 0'
    assert status_text.count(anchor) == 1
    dup_status = status_text.replace(anchor, '"reconcile_faults": 1, "reconcile_faults": 0', 1)
    status_path = tmp_path / "d3_dup_status.json"
    status_path.write_text(dup_status, encoding="utf-8")

    out_jsonl = tmp_path / "d3_window.jsonl"
    receipt_path = tmp_path / "receipt.json"
    receipt = run_observation_window(
        SamplerConfig(
            coverage_path=cov_path,
            status_path=status_path,
            out_jsonl=out_jsonl,
            receipt_path=receipt_path,
            interval_sec=5.0,
            max_samples=1,
        ),
        clock_utc=lambda: _BASE_TS,
        clock_mono=lambda: 100.0,
        wait_fn=lambda _s: None,
    )
    sample0 = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert sample0["coverage_read_ok"] is True
    assert sample0["status_read_ok"] is False
    disk_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    t1 = sample0["status_error"]
    t2 = receipt["checks"]["C6"]["details"]["status_read_errors"][0]["error"]
    t3 = disk_receipt["checks"]["C6"]["details"]["status_read_errors"][0]["error"]
    for text in (t1, t2, t3):
        assert isinstance(text, str)
        _r8_assert_arm2_duplicate_text(text, "reconcile_faults")


def test_codex_r8_d4_duplicate_receipt_verifier_no_fake_position(tmp_path: Path) -> None:
    """Row D4 (Correction 3 regression): verifier duplicate receipt error never reports char 0."""
    receipt_text = json.dumps(_build_certified_positive_receipt(), sort_keys=True, indent=2)
    anchor = '"stage_manifest_protection_gate_passed": true'
    assert receipt_text.count(anchor) == 1
    dup_text = receipt_text.replace(
        anchor,
        '"stage_manifest_protection_gate_passed": false, '
        '"stage_manifest_protection_gate_passed": true',
        1,
    )
    receipt_path = tmp_path / "d4_dup_receipt.json"
    receipt_path.write_text(dup_text, encoding="utf-8")

    res = verify_protection_observation_receipt(receipt_path, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert res["reasons"] == ["RECEIPT_UNREADABLE"]
    assert isinstance(res["error"], str)
    _r8_assert_arm2_duplicate_text(res["error"], "stage_manifest_protection_gate_passed")


def test_codex_r8_d5_duplicate_replay_nested_status_cause_no_fake_position(
    tmp_path: Path,
) -> None:
    """Row D5 (Correction 3 regression): line 3 nested duplicate keeps line and honest cause."""
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    assert len(samples) == 5
    anchor = '"reconcile_faults": 0'
    lines: list[str] = []
    for idx, sample in enumerate(samples):
        line = json.dumps(sample, sort_keys=True)
        if idx == 2:
            assert line.count(anchor) == 1
            line = line.replace(anchor, '"reconcile_faults": 1, "reconcile_faults": 0', 1)
        lines.append(line)
    trace_file = tmp_path / "d5_dup_nested_trace.jsonl"
    trace_file.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    with pytest.raises(ValueError) as exc_info:
        evaluate_jsonl_trace(trace_file, interval_sec=5.0)
    assert not isinstance(exc_info.value, json.JSONDecodeError)
    err_msg = str(exc_info.value)
    prefix = f"{trace_file}:"
    assert err_msg.startswith(prefix)
    rest = err_msg[len(prefix) :]
    assert rest.split(":", 1)[0] == "3"
    assert "duplicate JSON member 'reconcile_faults'" in rest
    assert exc_info.value.__cause__ is not None
    _r8_assert_arm2_duplicate_text(str(exc_info.value.__cause__), "reconcile_faults")


def test_codex_r8_m1_malformed_trailing_comma_coverage_preserves_decoder_error(
    tmp_path: Path,
) -> None:
    """Row M1 (Correction 3 control): trailing comma in coverage keeps JSONDecodeError text."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    cov_text = json.dumps(
        _make_coverage(generated_at=_BASE_TS, session="OVERNIGHT", rows=[_make_row()]),
        indent=2,
        sort_keys=True,
    )
    before, after = cov_text.rsplit("\n}", 1)
    malformed = f"{before},\n}}{after}"
    with pytest.raises(json.JSONDecodeError) as expected_ei:
        json.loads(malformed)
    expected_err = f"JSONDecodeError: {expected_ei.value}"

    cov_path = tmp_path / "m1_trailing_comma.json"
    cov_path.write_text(malformed, encoding="utf-8")
    snap = sampler_mod._read_json_snapshot(cov_path, attempts=1, retry_delay_sec=0.0)
    assert snap["ok"] is False
    assert snap["error"] == expected_err


def test_codex_r8_m2_truncated_receipt_verifier_preserves_decoder_error(tmp_path: Path) -> None:
    """Row M2 (Correction 3 control): truncated receipt keeps exact JSONDecodeError text."""
    receipt_text = json.dumps(_build_certified_positive_receipt(), sort_keys=True, indent=2)
    truncated = receipt_text[: len(receipt_text) // 2]
    with pytest.raises(json.JSONDecodeError) as expected_ei:
        json.loads(truncated)
    expected_err = f"JSONDecodeError: {expected_ei.value}"

    receipt_path = tmp_path / "m2_truncated_receipt.json"
    receipt_path.write_text(truncated, encoding="utf-8")
    res = verify_protection_observation_receipt(receipt_path, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is False
    assert res["reasons"] == ["RECEIPT_UNREADABLE"]
    assert res["error"] == expected_err


def test_codex_r8_m3_empty_coverage_and_receipt_preserve_char_zero(tmp_path: Path) -> None:
    """Row M3 (Correction 3 control): empty coverage and receipt keep true char 0 decoder error."""
    from tier0_sota.live import protection_gap_sampler as sampler_mod

    empty_cov = tmp_path / "m3_empty_coverage.json"
    empty_cov.write_bytes(b"")
    snap = sampler_mod._read_json_snapshot(empty_cov, attempts=1, retry_delay_sec=0.0)
    assert snap["ok"] is False
    assert snap["error"] == "JSONDecodeError: Expecting value: line 1 column 1 (char 0)"

    empty_receipt = tmp_path / "m3_empty_receipt.json"
    empty_receipt.write_bytes(b"")
    res = verify_protection_observation_receipt(
        empty_receipt, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert res["accepted"] is False
    assert res["reasons"] == ["RECEIPT_UNREADABLE"]
    assert res["error"] == "JSONDecodeError: Expecting value: line 1 column 1 (char 0)"


@pytest.mark.parametrize("halt_key", ["NVDA", ":NVDA"])
def test_sentinel520_p1a_accountless_later_halt_fails_closed_producer_cli_and_verifier(
    tmp_path: Path,
    halt_key: str,
) -> None:
    """Sentinel 520 P1-A: account-less later in-window halt ('NVDA' / ':NVDA') must fail closed."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig[halt_key] = {
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",  # 19:58 ET (later than 19:50 ET eligible)
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["checks"]["C1"]["status"] != "PASS"
    assert receipt["certification_verdict"] != "PASS"
    assert (
        receipt["checks"]["C1"]["details"]["symbols"]["ALPACA_LIVE1:NVDA"][
            "pre_handover_1945_2000_verified"
        ]
        is False
    )

    # CLI / file path fails closed and writes non-PASS receipt rejected by verifier.
    trace_file, cov_file = _r7_write_synthetic_trace_and_cov(tmp_path)
    origin_file = tmp_path / "origin.json"
    origin_file.write_text(json.dumps(scanner), encoding="utf-8")
    elig_file = tmp_path / "elig.json"
    elig_file.write_text(json.dumps(pre_elig), encoding="utf-8")
    cli_receipt_path = tmp_path / "cli_receipt.json"
    rc = main(
        [
            "--replay-jsonl",
            str(trace_file),
            "--coverage-path",
            str(cov_file),
            "--interval-sec",
            "5",
            "--origin-map-json",
            str(origin_file),
            "--pre-handover-eligibility-json",
            str(elig_file),
            "--receipt-path",
            str(cli_receipt_path),
            "--require-overnight-window",
        ]
    )
    assert rc != 0
    cli_receipt = json.loads(cli_receipt_path.read_text(encoding="utf-8"))
    assert cli_receipt["checks"]["C1"]["status"] != "PASS"
    assert cli_receipt["certification_verdict"] != "PASS"
    cli_verify = verify_protection_observation_receipt(
        cli_receipt_path, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert cli_verify["accepted"] is False

    # Verifier rejects tampered certified receipt containing account-less later halt (dict & file).
    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    tampered = _r7_make_verifier_receipt_with_extra_record(halt_key, dict(pre_recs[halt_key]))
    res_dict = verify_protection_observation_receipt(
        tampered, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert res_dict["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res_dict["reasons"]

    tampered_path = tmp_path / "tampered_receipt.json"
    tampered_path.write_text(json.dumps(tampered, sort_keys=True), encoding="utf-8")
    res_file = verify_protection_observation_receipt(
        tampered_path, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert res_file["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res_file["reasons"]


@pytest.mark.parametrize("halt_key", ["NVDA", ":NVDA"])
def test_sentinel520_p1a_accountless_earlier_halt_superseded_by_later_qualified_eligible(
    tmp_path: Path,
    halt_key: str,
) -> None:
    """Sentinel 520 P1-A: earlier account-less halt followed by later qualified eligible passes."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig[halt_key] = {
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:46:00+00:00",  # 19:46 ET (earlier than 19:50 ET eligible)
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["checks"]["C1"]["status"] == "PASS"
    assert receipt["certification_verdict"] == "PASS"

    pre_recs = receipt["checks"]["C1"]["details"]["pre_handover_1945_2000_records"]
    certified = _r7_make_verifier_receipt_with_extra_record(halt_key, dict(pre_recs[halt_key]))
    res_dict = verify_protection_observation_receipt(
        certified, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert res_dict["accepted"] is True
    assert res_dict["reasons"] == []

    certified_path = tmp_path / "certified_earlier_halt.json"
    certified_path.write_text(json.dumps(certified, sort_keys=True), encoding="utf-8")
    res_file = verify_protection_observation_receipt(
        certified_path, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert res_file["accepted"] is True
    assert res_file["reasons"] == []


@pytest.mark.parametrize(
    ("halt_key", "body_acct"),
    [
        ("alpaca_live1:NVDA", "alpaca_live1"),
        ("NVDA", "alpaca_live1"),
        ("alpaca_live1:NVDA", None),
    ],
)
def test_sentinel520_p2a_mixed_case_account_later_halt_fails_closed_producer_and_verifier(
    tmp_path: Path,
    halt_key: str,
    body_acct: str | None,
) -> None:
    """Sentinel 520 P2-A: mixed-case account later halt must bind and fail closed everywhere."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    halt_rec: dict[str, Any] = {
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",  # 19:58 ET
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    if body_acct is not None:
        halt_rec["account"] = body_acct
    pre_elig[halt_key] = halt_rec

    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["checks"]["C1"]["status"] != "PASS"
    assert receipt["certification_verdict"] != "PASS"

    # Tampered certified receipt preserves raw lowercase account in receipt JSON to directly
    # exercise verifier-side account case normalization (dict & file).
    raw_verifier_rec = {
        "account": body_acct,
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "read_at_ny_date": "2026-12-02",
        "in_1945_2000_et": True,
        "date_matches_handover": True,
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
        "verified": False,
    }
    tampered = _r7_make_verifier_receipt_with_extra_record(halt_key, raw_verifier_rec)
    res_dict = verify_protection_observation_receipt(
        tampered, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert res_dict["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res_dict["reasons"]

    tampered_path = tmp_path / "tampered_mixed_case.json"
    tampered_path.write_text(json.dumps(tampered, sort_keys=True), encoding="utf-8")
    res_file = verify_protection_observation_receipt(
        tampered_path, as_of_utc="2026-12-03T01:05:00+00:00"
    )
    assert res_file["accepted"] is False
    assert "GATE_C1_HANDOVER_DETAILS_CONTRADICTORY" in res_file["reasons"]


def test_sentinel520_p2a_mixed_case_other_account_halt_control_does_not_bind() -> None:
    """Sentinel 520 K9/K10 + P2-A control: mixed-case other-account halt still does not bind."""
    scanner, pre_elig = _r7_positive_scanner_and_pre_elig()
    pre_elig["alpaca_live2:NVDA"] = {
        "account": "alpaca_live2",
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
    }
    samples = _build_zero_gap_handover_timeline(
        exhaustive_order_book=True, process_epoch="epoch-live-1"
    )
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=5.0,
        origin_map=scanner,
        pre_handover_eligibility=pre_elig,
        require_overnight_window=True,
        durable_event_sequence_verified=True,
    )
    assert receipt["checks"]["C1"]["status"] == "PASS"
    assert receipt["certification_verdict"] == "PASS"

    raw_other_rec = {
        "account": "alpaca_live2",
        "symbol": "NVDA",
        "read_at_utc": "2026-12-03T00:58:00+00:00",
        "read_at_ny_date": "2026-12-02",
        "in_1945_2000_et": True,
        "date_matches_handover": True,
        "tradable": True,
        "overnight_tradable": True,
        "overnight_halted": True,
        "verified": False,
    }
    certified = _r7_make_verifier_receipt_with_extra_record("alpaca_live2:NVDA", raw_other_rec)
    res = verify_protection_observation_receipt(certified, as_of_utc="2026-12-03T01:05:00+00:00")
    assert res["accepted"] is True
    assert res["reasons"] == []
