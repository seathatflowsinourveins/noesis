"""Wave 41D tests — Dec 16 Live Capture Fixes (Track-2 Early Ignition, Causal Quote & Ledger).

Covers:
1. Track-2 (< $10) early-ignition quota reservation (`reserve_track2_early_ignition_slots`)
   and non-executable shadow preset routing (`build_track2_early_ignition_shadow_presets`),
   verifying parabolic chase rejection (>= 25%), Track-1 aggressive-only enforcement, and
   zero leakage into `order_eligible=True` / `semi_auto_confirmed=True`.
2. Causal quote provenance normalization (`normalize_tca_causal_quote_provenance`) and
   read-only DuckDB `paper_tca_fills` coverage auditing reproducing Dec 16 100% arrival-price
   coverage + contract violation detection.
3. Non-breaking 10-field W39D NBBO/shadow sidecar (`StagedPresetShadowSidecarStore`),
   strict zero-lookahead (`nbbo_ts_ns < staged_ns`), sealed Oct 2-15 holdout rejection,
   Track-1 fail-closed block (`TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED`), locked-down DuckDB,
   atomic Parquet write, and backward-compatible LEFT JOIN onto 30-column staged presets.
4. Fail-closed WSL 24x5 SQLite alert-ledger durability & pre-#398 code-regression detection
   (`audit_wsl_24x5_alert_ledger_durability`) reproducing both the exact Dec 16 WSL freeze
   (`e9ae2fb1` missing `alert_ledger_summary` + legacy `case_id`) and healthy post-#398 state.
5. `python -O` invariance (zero reliance on `assert` in production code) and immutable
   `risk.py` SHA-256 verification.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import duckdb
import polars as pl
import pytest

from tier0_sota.tv.dec16_live_capture_adapter import (
    EXPECTED_RISK_KERNEL_SHA256,
    MISSING_CAUSAL_QUOTE_AFTER_GRACE,
    TRACK1_PASSIVE_BLOCKED_STATUS,
    TRACK2_SHADOW_ELIGIBLE_STATUS,
    W39D_REQUIRED_SHADOW_COLUMNS,
    StagedPresetShadowSidecarStore,
    StagedPresetShadowTelemetryRecord,
    Track2EarlyIgnitionPolicy,
    audit_paper_tca_quote_coverage_duckdb,
    audit_wsl_24x5_alert_ledger_durability,
    build_track2_early_ignition_shadow_presets,
    normalize_tca_causal_quote_provenance,
    reserve_track2_early_ignition_slots,
    verify_risk_kernel_sha256,
)


def _make_mover(
    sym: str,
    *,
    price: float,
    price_tier: str,
    daily_change_pct: float = 8.5,
    tod_rvol: float = 6.5,
    dollar_vol: float = 12_000_000.0,
    spread_bps: float = 35.0,
    early_stage_score: float = 30.0,
    side: str = "BUY",
) -> dict[str, Any]:
    return {
        "symbol": sym,
        "last_price": price,
        "price_tier": price_tier,
        "liquidity_tier": price_tier,
        "daily_change_pct": daily_change_pct,
        "tod_rvol": tod_rvol,
        "rvol": tod_rvol,
        "dollar_vol": dollar_vol,
        "spread_bps": spread_bps,
        "early_stage_score": early_stage_score,
        "side": side,
        "session": "RTH",
        "stage": "EARLY_STAGE_IGNITION",
    }


def _create_sqlite_alert_ledger(
    db_path: Path,
    *,
    alerts_ts_list: list[str],
    orphan_extra_alert: bool = False,
) -> None:
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("CREATE TABLE alerts (identity TEXT PRIMARY KEY, emitted_at_utc TEXT)")
        con.execute(
            "CREATE TABLE alert_grading_queue ("
            "case_id TEXT PRIMARY KEY, identity TEXT, alert_ts_utc TEXT, mode TEXT, feed TEXT)"
        )
        con.execute("CREATE TABLE alert_horizon_outcomes (case_id TEXT, horizon_min INTEGER)")
        for idx, ts in enumerate(alerts_ts_list):
            ident = f"id_{idx}"
            cid = f"wsl717_prospective_paper_alpaca_sip_SYM{idx}_20261216T150000Z_{idx:08x}"
            con.execute("INSERT INTO alerts VALUES (?, ?)", (ident, ts))
            con.execute(
                "INSERT INTO alert_grading_queue "
                "VALUES (?, ?, ?, 'prospective_paper', 'alpaca_sip')",
                (cid, ident, ts),
            )
            con.execute("INSERT INTO alert_horizon_outcomes VALUES (?, 5)", (cid,))
        if orphan_extra_alert:
            con.execute("INSERT INTO alerts VALUES ('orphan_id', '2026-12-16T15:00:00+00:00')")
        con.commit()
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 1. Track-2 (< $10) Early-Ignition Quota Reservation & Shadow Presets
# ---------------------------------------------------------------------------


def test_reserve_track2_early_ignition_slots_prevents_track1_crowdout() -> None:
    """When 15+ Track-1 leaders fill top_early_pool, up to 3 Track-2 (<$10) movers are reserved."""
    t1_cands = [
        _make_mover(
            f"BIG{i:02d}",
            price=120.0 + i,
            price_tier="LARGE_CAP_LIQUID",
            early_stage_score=80.0 - i,
        )
        for i in range(16)
    ]
    # Qualifying Track-2 early movers (< $10, 3%..25%, RVOL >= 2, spread <= 350 bps)
    t2_valid = [
        _make_mover(
            "ABSI",
            price=7.96,
            price_tier="SMALLCAP_EARLY_1_TO_10",
            daily_change_pct=11.4,
            tod_rvol=19.65,
            dollar_vol=8_500_000.0,
            spread_bps=100.4,
            early_stage_score=52.0,
        ),
        _make_mover(
            "SNDU",
            price=3.46,
            price_tier="SMALLCAP_EARLY_1_TO_10",
            daily_change_pct=7.12,
            tod_rvol=8.4,
            dollar_vol=4_200_000.0,
            spread_bps=28.9,
            early_stage_score=44.0,
        ),
        _make_mover(
            "KORU",
            price=7.30,
            price_tier="SMALLCAP_EARLY_1_TO_10",
            daily_change_pct=-12.15,
            tod_rvol=6.8,
            dollar_vol=5_100_000.0,
            spread_bps=13.7,
            early_stage_score=41.0,
            side="SELL",
        ),
        _make_mover(
            "RAM",
            price=5.12,
            price_tier="SMALLCAP_EARLY_1_TO_10",
            daily_change_pct=-6.57,
            tod_rvol=4.2,
            dollar_vol=3_100_000.0,
            spread_bps=195.7,
            early_stage_score=35.0,
            side="SELL",
        ),
    ]
    # Parabolic chase (>= 25%, must NEVER enter early_stage_ignition_movers)
    t2_parabolic = _make_mover(
        "AMIX",
        price=2.63,
        price_tier="SMALLCAP_EARLY_1_TO_10",
        daily_change_pct=157.84,
        tod_rvol=174.81,
        dollar_vol=25_000_000.0,
        spread_bps=38.0,
        early_stage_score=99.0,
    )
    all_cands = [*t1_cands, *t2_valid, t2_parabolic]
    initial_top15 = t1_cands[:15]

    merged = reserve_track2_early_ignition_slots(all_cands, initial_top15)
    assert len(merged) == 15
    syms = {r["symbol"] for r in merged}
    # Top 3 Track-2 early movers (ABSI, SNDU, KORU) reserved; parabolic AMIX strictly excluded!
    assert {"ABSI", "SNDU", "KORU"}.issubset(syms)
    assert "AMIX" not in syms
    # Top Track-1 leaders preserved at the head
    assert merged[0]["symbol"] == "BIG00"


def test_build_track2_early_ignition_shadow_presets_enforces_safety_and_track1_exclusion() -> None:
    """Track-2 (< $10) movers emit non-executable shadow presets; Track-1 (>= $10) skipped."""
    movers = [
        _make_mover(
            "ABSI",
            price=7.96,
            price_tier="SMALLCAP_EARLY_1_TO_10",
            daily_change_pct=11.4,
            tod_rvol=19.65,
            dollar_vol=8_500_000.0,
            spread_bps=100.4,
        ),
        _make_mover(
            "AMD",
            price=215.50,
            price_tier="LARGE_CAP_LIQUID",
            daily_change_pct=7.38,
            tod_rvol=5.1,
            dollar_vol=900_000_000.0,
            spread_bps=4.5,
        ),
        _make_mover(
            "AMIX",
            price=2.63,
            price_tier="SMALLCAP_EARLY_1_TO_10",
            daily_change_pct=157.84,
            tod_rvol=174.81,
            dollar_vol=25_000_000.0,
            spread_bps=38.0,
        ),
        _make_mover(
            "WIDE",
            price=4.10,
            price_tier="SMALLCAP_EARLY_1_TO_10",
            daily_change_pct=9.2,
            tod_rvol=6.0,
            dollar_vol=3_000_000.0,
            spread_bps=450.0,
        ),
    ]
    presets, stats = build_track2_early_ignition_shadow_presets(
        movers, staged_at_utc="2026-12-16T15:30:00Z"
    )
    assert len(presets) == 1
    p = presets[0]
    assert p.symbol == "ABSI"
    assert p.price_tier == "SMALLCAP_EARLY_1_TO_10"
    assert p.trigger_price == Decimal("7.96")
    assert p.shadow_policy_status == TRACK2_SHADOW_ELIGIBLE_STATUS
    assert p.paper_only is True
    assert p.live_execution_enabled is False
    assert p.order_eligible is False
    assert p.semi_auto_confirmed is False
    assert p.mac_broker_ports == 0
    assert stats["admitted_track2_shadow"] == 1
    assert stats["skipped_track1_ge10_aggressive_only"] == 1
    assert stats["rejected_policy_filter"] == 2


def test_build_track2_shadow_presets_rejects_sealed_holdout() -> None:
    """Sealed Oct 2-15 holdout timestamps are unconditionally refused fail-closed."""
    movers = [_make_mover("ABSI", price=7.96, price_tier="SMALLCAP_EARLY_1_TO_10")]
    with pytest.raises(ValueError, match="Sealed holdout violation"):
        build_track2_early_ignition_shadow_presets(movers, staged_at_utc="2026-10-08T14:30:00Z")


def test_track2_policy_rejects_invalid_bounds_under_python_O() -> None:
    """Invalid price/move bounds raise ValueError even under `python -O`."""
    with pytest.raises(ValueError, match="min_price_usd"):
        Track2EarlyIgnitionPolicy(min_price_usd=Decimal("10.00"))
    with pytest.raises(ValueError, match="min_abs_move_pct"):
        Track2EarlyIgnitionPolicy(
            min_abs_move_pct=Decimal("25.0"), max_abs_move_pct_exclusive=Decimal("25.0")
        )


# ---------------------------------------------------------------------------
# 2. Causal Quote Provenance Normalization & Read-Only DuckDB TCA Audit
# ---------------------------------------------------------------------------


def test_normalize_tca_causal_quote_provenance_exact_contract() -> None:
    """Matches paper_farm.py:L1079 mutual-exclusion contract fail-closed."""
    assert (
        normalize_tca_causal_quote_provenance(
            arrival_price=Decimal("344.75"), causal_quote_status=None
        )
        == "CAUSAL_ARRIVAL_QUOTE_PRESENT"
    )
    assert (
        normalize_tca_causal_quote_provenance(
            arrival_price=None, causal_quote_status=MISSING_CAUSAL_QUOTE_AFTER_GRACE
        )
        == "MISSING_CAUSAL_QUOTE_AFTER_GRACE"
    )
    # Contradictory both-set or both-null fail closed
    assert (
        normalize_tca_causal_quote_provenance(
            arrival_price=Decimal("344.75"),
            causal_quote_status=MISSING_CAUSAL_QUOTE_AFTER_GRACE,
        )
        == "CONTRACT_VIOLATION_FAIL_CLOSED"
    )
    assert (
        normalize_tca_causal_quote_provenance(arrival_price=None, causal_quote_status=None)
        == "CONTRACT_VIOLATION_FAIL_CLOSED"
    )


def test_audit_paper_tca_quote_coverage_duckdb_reproduces_dec16_contract(tmp_path: Path) -> None:
    """Read-only DuckDB audit classifies 100% arrival-price rows as CAUSAL_ARRIVAL_QUOTE_PRESENT."""
    db_path = tmp_path / "paper_lane_pa1.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE paper_tca_fills ("
            "ts_utc VARCHAR, arrival_price DECIMAL(18,6), causal_quote_status VARCHAR, "
            "horizon_price DECIMAL(18,6), markout_60s_bps DECIMAL(18,6))"
        )
        con.executemany(
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?)",
            [
                (
                    "2026-12-16T15:01:00Z",
                    Decimal("344.75"),
                    None,
                    Decimal("344.50"),
                    Decimal("-1.45"),
                ),
                ("2026-12-16T15:02:00Z", Decimal("18.375"), None, Decimal("18.42"), None),
                (
                    "2026-12-16T15:03:00Z",
                    None,
                    MISSING_CAUSAL_QUOTE_AFTER_GRACE,
                    Decimal("50.10"),
                    Decimal("2.10"),
                ),
                ("2026-12-15T15:00:00Z", None, None, None, None),
            ],
        )
    finally:
        con.close()

    summary = audit_paper_tca_quote_coverage_duckdb(db_path, date_prefix_utc="2026-12-16")
    assert summary.total_fills == 3
    assert summary.causal_arrival_quote_present == 2
    assert summary.missing_causal_quote_after_grace == 1
    assert summary.contract_violations == 0
    assert summary.horizon_price_present == 3
    assert summary.markout_60s_present == 2
    assert summary.arrival_coverage_pct == pytest.approx(66.67, abs=0.01)
    assert summary.paper_only is True
    assert summary.order_eligible is False


# ---------------------------------------------------------------------------
# 3. Non-Breaking 10-Field W39D Sidecar Store + 30-Col Backward-Compat Join
# ---------------------------------------------------------------------------


def test_staged_preset_shadow_sidecar_store_causality_lockdown_and_join(tmp_path: Path) -> None:
    """Sidecar enforces zero lookahead, Track-1 block, DuckDB lockdown, and 30-col join."""
    staged_dt = datetime(2026, 12, 16, 15, 30, 0, tzinfo=UTC)
    staged_ns = int(staged_dt.timestamp() * 1_000_000_000)

    # Reject lookahead NBBO (nbbo_ts_ns >= staged_ns)
    with pytest.raises(ValueError, match="Lookahead NBBO rejected"):
        StagedPresetShadowTelemetryRecord(
            alert_id="aid_lookahead",
            symbol="ABSI",
            staged_at_utc=staged_dt.isoformat(),
            nbbo_ts_ns=staged_ns,
            nbbo_bid=7.95,
            nbbo_ask=7.97,
            nbbo_spread_bps=round(((7.97 - 7.95) / 7.96) * 10_000.0, 4),
            track="TRACK2_SMALLCAP_EARLY_EXTREME",
            limit_price=7.96,
            strict_through_filled=True,
            at_or_through_filled=True,
            queue_priority_fill_delta=0.0,
            effective_rt_cost_bps=18.85,
            shadow_policy_status="TRACK2_SHADOW_EVALUATED",
        )

    # Reject Track-1 passive fill attempt fail-closed
    with pytest.raises(
        ValueError, match="Track 1 passive limit/fill/cost telemetry is strictly forbidden"
    ):
        StagedPresetShadowTelemetryRecord(
            alert_id="aid_rivn_bad",
            symbol="RIVN",
            staged_at_utc=staged_dt.isoformat(),
            nbbo_ts_ns=staged_ns - 5_000_000,
            nbbo_bid=18.37,
            nbbo_ask=18.38,
            nbbo_spread_bps=round(((18.38 - 18.37) / 18.375) * 10_000.0, 4),
            track="TRACK1_TECH_MID_LARGE",
            limit_price=18.375,
            strict_through_filled=True,
            at_or_through_filled=True,
            queue_priority_fill_delta=0.0,
            effective_rt_cost_bps=5.44,
            shadow_policy_status=TRACK1_PASSIVE_BLOCKED_STATUS,
        )

    # Valid Track-1 fail-closed blocked + Track-2 shadow evaluated records
    rec_t1 = StagedPresetShadowTelemetryRecord(
        alert_id="aid_rivn_t1",
        symbol="RIVN",
        staged_at_utc=staged_dt.isoformat(),
        nbbo_ts_ns=staged_ns - 2_000_000,
        nbbo_bid=18.37,
        nbbo_ask=18.38,
        nbbo_spread_bps=round(((18.38 - 18.37) / 18.375) * 10_000.0, 4),
        track="TRACK1_TECH_MID_LARGE",
        limit_price=None,
        strict_through_filled=False,
        at_or_through_filled=False,
        queue_priority_fill_delta=0.0,
        effective_rt_cost_bps=None,
        shadow_policy_status=TRACK1_PASSIVE_BLOCKED_STATUS,
    )
    rec_t2 = StagedPresetShadowTelemetryRecord(
        alert_id="aid_absi_t2",
        symbol="ABSI",
        staged_at_utc=staged_dt.isoformat(),
        nbbo_ts_ns=staged_ns - 3_000_000,
        nbbo_bid=7.95,
        nbbo_ask=7.97,
        nbbo_spread_bps=round(((7.97 - 7.95) / 7.96) * 10_000.0, 4),
        track="TRACK2_SMALLCAP_EARLY_EXTREME",
        limit_price=7.96,
        strict_through_filled=True,
        at_or_through_filled=True,
        queue_priority_fill_delta=0.0,
        effective_rt_cost_bps=18.85,
        shadow_policy_status="TRACK2_SHADOW_EVALUATED",
    )

    store = StagedPresetShadowSidecarStore(tmp_path / "tv_shadow_sidecar.duckdb")
    assert store.append_records([rec_t1, rec_t2]) == 2
    assert store.parquet_path.is_file()

    # Backward-compatible legacy 30-col-style staged presets parquet (incl. 1 unjoined row)
    base_pq = tmp_path / "tv_staged_presets.parquet"
    pl.DataFrame(
        {
            "alert_id": ["aid_rivn_t1", "aid_absi_t2", "aid_legacy_only"],
            "symbol": ["RIVN", "ABSI", "AMD"],
            "side": ["BUY", "BUY", "BUY"],
            "semi_auto_confirmed": [False, False, False],
        }
    ).write_parquet(base_pq)

    joined = store.join_with_staged_presets_parquet(base_pq)
    assert joined.height == 3
    for col in W39D_REQUIRED_SHADOW_COLUMNS:
        assert col in joined.columns
    rows_by_id = {r["alert_id"]: r for r in joined.to_dicts()}
    assert rows_by_id["aid_rivn_t1"]["shadow_policy_status"] == TRACK1_PASSIVE_BLOCKED_STATUS
    assert rows_by_id["aid_rivn_t1"]["strict_through_filled"] is False
    assert rows_by_id["aid_absi_t2"]["strict_through_filled"] is True
    assert rows_by_id["aid_absi_t2"]["effective_rt_cost_bps"] == pytest.approx(18.85)
    # Legacy row untouched by LEFT JOIN
    assert rows_by_id["aid_legacy_only"]["symbol"] == "AMD"
    assert rows_by_id["aid_legacy_only"]["track"] is None


# ---------------------------------------------------------------------------
# 4. Fail-Closed WSL 24x5 SQLite Alert-Ledger Durability & Regression Guard
# ---------------------------------------------------------------------------


def test_audit_wsl_24x5_alert_ledger_detects_exact_dec16_pre398_regression(tmp_path: Path) -> None:
    """Reproduces Dec 16 WSL freeze: pre-#398 manifest advancing while SQLite frozen at Dec 15."""
    db_path = tmp_path / "wsl_24x5_alert_ledger.sqlite3"
    _create_sqlite_alert_ledger(db_path, alerts_ts_list=["2026-12-15T21:47:00+00:00"])
    manifest_path = tmp_path / "wsl_24x5_daemon_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-17T02:41:37+00:00",
                "sample_alerts": [{"case_id": "wsl717_prospective_paper_AMD_0", "symbol": "AMD"}],
            }
        ),
        encoding="utf-8",
    )

    rep = audit_wsl_24x5_alert_ledger_durability(
        manifest_path=manifest_path, ledger_sqlite_path=db_path
    )
    assert rep.status == "LEDGER_FROZEN_CODE_REGRESSION_PRE_398"
    assert rep.manifest_has_alert_ledger_summary is False
    assert rep.manifest_uses_legacy_case_id is True
    assert rep.ledger_alerts_count == 1
    assert rep.ledger_lag_seconds is not None and rep.ledger_lag_seconds > 100_000.0
    assert "MANIFEST_MISSING_ALERT_LEDGER_SUMMARY" in rep.reasons
    assert "MANIFEST_LEGACY_PRE_398_CASE_ID_FORMAT" in rep.reasons
    assert rep.paper_only is True and rep.order_eligible is False


def test_audit_wsl_24x5_alert_ledger_passes_healthy_post398_and_flags_lag_or_holdout(
    tmp_path: Path,
) -> None:
    """Healthy post-#398 daemon passes; stale lag or holdout contamination fails closed."""
    now_dt = datetime(2026, 12, 16, 15, 30, 0, tzinfo=UTC)
    db_ok = tmp_path / "ok.sqlite3"
    _create_sqlite_alert_ledger(
        db_ok, alerts_ts_list=[(now_dt - timedelta(seconds=60)).isoformat()]
    )
    mf_ok = tmp_path / "mf_ok.json"
    mf_ok.write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "alert_ledger_summary": {"total_ledger_alerts": 1, "order_eligible": False},
                "sample_alerts": [
                    {
                        "case_id": (
                            "wsl717_prospective_paper_alpaca_sip_AMD_20261216T152900Z_deadbeef"
                        ),
                        "symbol": "AMD",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_ok = audit_wsl_24x5_alert_ledger_durability(
        manifest_path=mf_ok, ledger_sqlite_path=db_ok, max_allowed_lag_seconds=300.0
    )
    assert rep_ok.status == "LEDGER_DURABLE_OK"
    assert rep_ok.ledger_lag_seconds == pytest.approx(60.0)
    assert rep_ok.reasons == ()

    # Stale lag with post-#398 manifest
    mf_stale = tmp_path / "mf_stale.json"
    mf_stale.write_text(
        json.dumps(
            {
                "generated_at_utc": (now_dt + timedelta(hours=2)).isoformat(),
                "alert_ledger_summary": {"total_ledger_alerts": 1, "order_eligible": False},
                "sample_alerts": [
                    {
                        "case_id": (
                            "wsl717_prospective_paper_alpaca_sip_AMD_20261216T152900Z_deadbeef"
                        ),
                        "symbol": "AMD",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_stale = audit_wsl_24x5_alert_ledger_durability(
        manifest_path=mf_stale, ledger_sqlite_path=db_ok, max_allowed_lag_seconds=300.0
    )
    assert rep_stale.status == "LEDGER_STALE_LAG_EXCEEDED"

    # Sealed holdout contamination + orphan row mismatch
    db_bad = tmp_path / "bad.sqlite3"
    _create_sqlite_alert_ledger(
        db_bad,
        alerts_ts_list=["2026-10-08T15:00:00+00:00"],
        orphan_extra_alert=True,
    )
    rep_bad = audit_wsl_24x5_alert_ledger_durability(manifest_path=mf_ok, ledger_sqlite_path=db_bad)
    assert rep_bad.status == "LEDGER_INTEGRITY_ERROR"
    assert (
        rep_bad.holdout_contamination_count == 2
    )  # both alert_grading_queue & alerts.emitted_at_utc
    assert any("SEALED_HOLDOUT_CONTAMINATION" in r for r in rep_bad.reasons)
    assert any("ALERTS_QUEUE_COUNT_MISMATCH" in r for r in rep_bad.reasons)


def test_verify_risk_kernel_sha256_matches_immutable_kernel() -> None:
    """Immutable risk.py SHA-256 passes fail-closed check."""
    assert verify_risk_kernel_sha256() == EXPECTED_RISK_KERNEL_SHA256


def test_duckdb_session_lockdown_blocks_external_access_re_enable() -> None:
    """Locked-down DuckDB session prevents re-enabling external access."""
    from tier0_sota.tv.dec16_live_capture_adapter import _DUCKDB_SESSION_LOCKDOWN_STMTS

    con = duckdb.connect(":memory:")
    try:
        for stmt in _DUCKDB_SESSION_LOCKDOWN_STMTS:
            con.execute(stmt)
        with pytest.raises(duckdb.InvalidInputException):
            con.execute("SET enable_external_access = true")
    finally:
        con.close()


# Exact funded reader, 8805ec2a:src/tier0_sota/live/execution.py:157-212.
# The sorted src digest is d079b85d3ee8. CI needs neither Git history nor a release mount.
def _merge_scanner_candidate_rows(
    doc: Mapping[str, Any],
    *,
    default_session: str = "RTH",
) -> dict[str, dict[str, Any]]:
    """Merge ``entries`` with ``first_hint_unusual_volume_movers`` & ``early_stage_ignition_movers``."""  # noqa: E501
    rows: dict[str, dict[str, Any]] = {}
    for raw in doc.get("entries") or ():
        if not isinstance(raw, Mapping):
            continue
        sym = str(raw.get("symbol") or "").strip().upper()
        if sym and sym not in rows:
            rows[sym] = dict(raw) | {"symbol": sym}
    fallback_gen = doc.get("generated_at_utc")
    for pool_key, src_tag in (
        ("first_hint_unusual_volume_movers", "first_hint"),
        ("early_stage_ignition_movers", "early_stage_ignition"),
    ):
        for raw in doc.get(pool_key) or ():
            if not isinstance(raw, Mapping):
                continue
            sym = str(raw.get("symbol") or "").strip().upper()
            if not sym or sym in rows:
                continue
            item = dict(raw)
            item["symbol"] = sym
            raw_side = str(item.get("side") or "").strip().upper()
            if raw_side not in {"BUY", "SELL"}:
                raw_chg = item.get("daily_change_pct")
                if raw_chg is None:
                    raw_chg = item.get("session_move_pct")
                try:
                    chg_f = float(raw_chg) if raw_chg is not None else 0.0
                except (TypeError, ValueError):
                    chg_f = 0.0
                item["side"] = "SELL" if chg_f < 0.0 else "BUY"
            else:
                item["side"] = raw_side
            if not item.get("session"):
                item["session"] = default_session
            if not item.get("bar_close_utc") and fallback_gen is not None:
                item["bar_close_utc"] = fallback_gen
            item["extreme_mover_eligible"] = True
            item["_early_pool_source"] = src_tag
            raw_natr = item.get("natr_pct")
            natr_ok = False
            if raw_natr not in (None, "") and not isinstance(raw_natr, bool):
                try:
                    natr_f = float(raw_natr)
                    natr_ok = math.isfinite(natr_f) and natr_f > 0.0
                except (TypeError, ValueError):
                    natr_ok = False
            if not natr_ok:
                item["natr_pct"] = 0.015
            rows[sym] = item
    return rows


def test_scanner_wired_track2_reservation_preserves_smallcap_under_track1_pressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The adapter can reserve TIN, but must never change the shared scanner publication."""
    from types import SimpleNamespace

    from tier0_sota.live import scanner
    from tier0_sota.tv import dec16_live_capture_adapter as adapter

    now = datetime(2026, 9, 30, 15, 0, tzinfo=UTC)
    leaders = [f"LEA{chr(65 + i)}" for i in range(15)]
    snapshots = {}
    for symbol in [*leaders, "TIN"]:
        px = 5.0 if symbol == "TIN" else 55.0
        snapshots[symbol] = SimpleNamespace(
            latest_quote=SimpleNamespace(timestamp=now, bid_price=px - 0.01, ask_price=px + 0.01),
            latest_trade=SimpleNamespace(timestamp=now, price=px),
            daily_bar=SimpleNamespace(open=px * 0.98, close=px, volume=1_000_000, vwap=px),
            previous_daily_bar=SimpleNamespace(close=px * 0.95, volume=500_000),
        )
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner,
        "_load_nms_universe",
        lambda *_: dict.fromkeys(snapshots, "NASDAQ"),
    )
    path = tmp_path / "live_whole_market_movers_manifest.json"

    def published() -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
        source = scanner.ExtremeMoverScanner(
            data_client=SimpleNamespace(
                get_stock_snapshot=lambda _: snapshots,
                get_stock_bars=lambda _: SimpleNamespace(data={}),
            ),
            enable_sec_pit_catalysts=False,
            paper_feedback_reporting=True,
            pin_symbols=(),
            universe_cache_path=tmp_path / "cache.json",
        )
        source.scan(now_utc=now, output_path=path)
        shared = json.loads(path.read_text())
        assert shared["full_market_sweep_summary"]["early_stage_count"] == 16
        return shared["early_stage_ignition_movers"], list(
            _merge_scanner_candidate_rows(shared).items()
        )

    enabled = published()
    monkeypatch.setattr(adapter, "reserve_track2_early_ignition_slots", lambda _, pool: pool)
    baseline = published()
    assert [row["symbol"] for row in baseline[0]] == leaders
    assert "TIN" not in dict(baseline[1])
    assert enabled == baseline


# ---------------------------------------------------------------------------
# 5. Adversarial Regression Tests (Wave 41D Round-1 Findings P0-1..P1-3)
# ---------------------------------------------------------------------------


def test_p0_1_sealed_holdout_ny_timezone_overnight_boundary_blocked(tmp_path: Path) -> None:
    """2026-10-16T00:05:00Z (= 2026-10-15 20:05 EDT) must be rejected across all surfaces."""
    edt_holdout_iso = "2026-10-16T00:05:00+00:00"
    movers = [_make_mover("ABSI", price=7.96, price_tier="SMALLCAP_EARLY_1_TO_10")]
    with pytest.raises(ValueError, match="Sealed holdout violation"):
        build_track2_early_ignition_shadow_presets(movers, staged_at_utc=edt_holdout_iso)

    edt_holdout_dt = datetime(2026, 10, 16, 0, 5, 0, tzinfo=UTC)
    edt_holdout_ns = (
        int((edt_holdout_dt - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds()) * 10**9
    )
    with pytest.raises(ValueError, match="Sealed holdout violation"):
        StagedPresetShadowTelemetryRecord(
            alert_id="aid_edt_holdout",
            symbol="ABSI",
            staged_at_utc="2026-10-16T05:00:00+00:00",
            nbbo_ts_ns=edt_holdout_ns,
            nbbo_bid=7.95,
            nbbo_ask=7.97,
            nbbo_spread_bps=round(((7.97 - 7.95) / 7.96) * 10_000.0, 4),
            track="TRACK2_SMALLCAP_EARLY_EXTREME",
            limit_price=7.96,
            strict_through_filled=True,
            at_or_through_filled=True,
            queue_priority_fill_delta=0.0,
            effective_rt_cost_bps=18.85,
            shadow_policy_status="TRACK2_SHADOW_EVALUATED",
        )

    # Also catch holdout timestamp planted solely in alerts.emitted_at_utc
    db_path = tmp_path / "emitted_holdout.sqlite3"
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("CREATE TABLE alerts (identity TEXT PRIMARY KEY, emitted_at_utc TEXT)")
        con.execute(
            "CREATE TABLE alert_grading_queue "
            "(case_id TEXT PRIMARY KEY, identity TEXT, alert_ts_utc TEXT, mode TEXT, feed TEXT)"
        )
        con.execute("CREATE TABLE alert_horizon_outcomes (case_id TEXT, horizon_min INTEGER)")
        con.execute("INSERT INTO alerts VALUES ('id0', ?)", (edt_holdout_iso,))
        con.execute(
            "INSERT INTO alert_grading_queue VALUES "
            "('cid0', 'id0', '2026-12-16T15:29:00+00:00', 'prospective_paper', 'alpaca_sip')"
        )
        con.commit()
    finally:
        con.close()

    mf_path = tmp_path / "mf.json"
    mf_path.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:30:00+00:00",
                "alert_ledger_summary": {"total_ledger_alerts": 1},
                "sample_alerts": [
                    {"case_id": "wsl717_prospective_paper_alpaca_sip_AMD_20261216T152900Z_deadbeef"}
                ],
            }
        ),
        encoding="utf-8",
    )
    rep = audit_wsl_24x5_alert_ledger_durability(manifest_path=mf_path, ledger_sqlite_path=db_path)
    assert rep.status == "LEDGER_INTEGRITY_ERROR"
    assert rep.holdout_contamination_count == 1


def test_p0_2_exact_integer_nanosecond_no_float53_lookahead_drift() -> None:
    """Reject +1..+23 ns future quotes that IEEE-754 float53 timestamp()*1e9 would falsely pass."""
    staged_iso = "2026-12-16T15:30:00.000001+00:00"
    exact_ns = 1_797_435_000_000_001_000
    spread = round(((7.97 - 7.95) / 7.96) * 10_000.0, 4)

    for future_offset in (0, 1, 10, 23):
        with pytest.raises(ValueError, match="Lookahead NBBO rejected"):
            StagedPresetShadowTelemetryRecord(
                alert_id=f"aid_drift_{future_offset}",
                symbol="ABSI",
                staged_at_utc=staged_iso,
                nbbo_ts_ns=exact_ns + future_offset,
                nbbo_bid=7.95,
                nbbo_ask=7.97,
                nbbo_spread_bps=spread,
                track="TRACK2_SMALLCAP_EARLY_EXTREME",
                limit_price=7.96,
                strict_through_filled=True,
                at_or_through_filled=True,
                queue_priority_fill_delta=0.0,
                effective_rt_cost_bps=18.85,
                shadow_policy_status="TRACK2_SHADOW_EVALUATED",
            )

    # Strictly causal (-1 ns) passes cleanly
    ok_rec = StagedPresetShadowTelemetryRecord(
        alert_id="aid_causal_m1ns",
        symbol="ABSI",
        staged_at_utc=staged_iso,
        nbbo_ts_ns=exact_ns - 1,
        nbbo_bid=7.95,
        nbbo_ask=7.97,
        nbbo_spread_bps=spread,
        track="TRACK2_SMALLCAP_EARLY_EXTREME",
        limit_price=7.96,
        strict_through_filled=True,
        at_or_through_filled=True,
        queue_priority_fill_delta=0.0,
        effective_rt_cost_bps=18.85,
        shadow_policy_status="TRACK2_SHADOW_EVALUATED",
    )
    assert ok_rec.nbbo_ts_ns == exact_ns - 1


def test_p1_1_sqlite_parsed_utc_max_negative_lag_and_corrupt_timestamp(tmp_path: Path) -> None:
    """Handles mixed TZ offsets accurately, rejects future timestamps & corrupt strings."""
    mf = tmp_path / "mf.json"
    mf.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:26:00+00:00",
                "alert_ledger_summary": {"total_ledger_alerts": 2},
                "sample_alerts": [
                    {"case_id": "wsl717_prospective_paper_alpaca_sip_AMD_20261216T152500Z_deadbeef"}
                ],
            }
        ),
        encoding="utf-8",
    )

    # Mixed offset: 10:25-05:00 == 15:25Z beats 15:00Z despite lexicographical order!
    db_mixed = tmp_path / "mixed.sqlite3"
    _create_sqlite_alert_ledger(
        db_mixed,
        alerts_ts_list=["2026-12-16T15:00:00Z", "2026-12-16T10:25:00-05:00"],
    )
    rep_mixed = audit_wsl_24x5_alert_ledger_durability(
        manifest_path=mf, ledger_sqlite_path=db_mixed, max_allowed_lag_seconds=300.0
    )
    assert rep_mixed.status == "LEDGER_DURABLE_OK"
    assert rep_mixed.ledger_lag_seconds == pytest.approx(60.0)
    assert rep_mixed.ledger_max_alert_ts_utc == "2026-12-16T15:25:00+00:00"

    # Future timestamp -> negative lag < -60s -> LEDGER_INTEGRITY_ERROR
    db_future = tmp_path / "future.sqlite3"
    _create_sqlite_alert_ledger(db_future, alerts_ts_list=["2026-12-16T18:00:00+00:00"])
    rep_future = audit_wsl_24x5_alert_ledger_durability(
        manifest_path=mf, ledger_sqlite_path=db_future
    )
    assert rep_future.status == "LEDGER_INTEGRITY_ERROR"
    assert any("LEDGER_FUTURE_TIMESTAMP_NEGATIVE_LAG" in r for r in rep_future.reasons)

    # Corrupt timestamp string -> LEDGER_INTEGRITY_ERROR (no unhandled crash)
    db_corrupt = tmp_path / "corrupt.sqlite3"
    _create_sqlite_alert_ledger(db_corrupt, alerts_ts_list=["NOT-A-VALID-ISO-TS"])
    rep_corrupt = audit_wsl_24x5_alert_ledger_durability(
        manifest_path=mf, ledger_sqlite_path=db_corrupt
    )
    assert rep_corrupt.status == "LEDGER_INTEGRITY_ERROR"
    assert any("CORRUPT_LEDGER_TIMESTAMP" in r for r in rep_corrupt.reasons)


def test_p1_2_shadow_record_rejects_nan_inf_impossible_fill_and_track1_cost() -> None:
    """Reject NaN/Inf telemetry, strict_through>at_or_through, and Track-1 cost/delta leakage."""
    staged_iso = "2026-12-16T15:30:00+00:00"
    nbbo_ns = 1_797_434_999_000_000_000
    t2_spread = round(((7.97 - 7.95) / 7.96) * 10_000.0, 4)
    t1_spread = round(((18.38 - 18.37) / 18.375) * 10_000.0, 4)

    # Impossible fill monotonicity (strict=True, at_or_through=False)
    with pytest.raises(ValueError, match="Impossible fill state"):
        StagedPresetShadowTelemetryRecord(
            alert_id="aid_bad_mono",
            symbol="ABSI",
            staged_at_utc=staged_iso,
            nbbo_ts_ns=nbbo_ns,
            nbbo_bid=7.95,
            nbbo_ask=7.97,
            nbbo_spread_bps=t2_spread,
            track="TRACK2_SMALLCAP_EARLY_EXTREME",
            limit_price=7.96,
            strict_through_filled=True,
            at_or_through_filled=False,
            queue_priority_fill_delta=0.0,
            effective_rt_cost_bps=18.85,
            shadow_policy_status="TRACK2_SHADOW_EVALUATED",
        )

    # NaN queue_priority_fill_delta
    with pytest.raises(ValueError, match="must be finite"):
        StagedPresetShadowTelemetryRecord(
            alert_id="aid_nan_delta",
            symbol="ABSI",
            staged_at_utc=staged_iso,
            nbbo_ts_ns=nbbo_ns,
            nbbo_bid=7.95,
            nbbo_ask=7.97,
            nbbo_spread_bps=t2_spread,
            track="TRACK2_SMALLCAP_EARLY_EXTREME",
            limit_price=7.96,
            strict_through_filled=True,
            at_or_through_filled=True,
            queue_priority_fill_delta=float("nan"),
            effective_rt_cost_bps=18.85,
            shadow_policy_status="TRACK2_SHADOW_EVALUATED",
        )

    # Inf effective_rt_cost_bps
    with pytest.raises(ValueError, match="effective_rt_cost_bps must be finite"):
        StagedPresetShadowTelemetryRecord(
            alert_id="aid_inf_cost",
            symbol="ABSI",
            staged_at_utc=staged_iso,
            nbbo_ts_ns=nbbo_ns,
            nbbo_bid=7.95,
            nbbo_ask=7.97,
            nbbo_spread_bps=t2_spread,
            track="TRACK2_SMALLCAP_EARLY_EXTREME",
            limit_price=7.96,
            strict_through_filled=True,
            at_or_through_filled=True,
            queue_priority_fill_delta=0.0,
            effective_rt_cost_bps=float("inf"),
            shadow_policy_status="TRACK2_SHADOW_EVALUATED",
        )

    # Track 1 with nonzero cost or queue delta
    with pytest.raises(ValueError, match="strictly forbidden"):
        StagedPresetShadowTelemetryRecord(
            alert_id="aid_t1_leak_cost",
            symbol="RIVN",
            staged_at_utc=staged_iso,
            nbbo_ts_ns=nbbo_ns,
            nbbo_bid=18.37,
            nbbo_ask=18.38,
            nbbo_spread_bps=t1_spread,
            track="TRACK1_TECH_MID_LARGE",
            limit_price=None,
            strict_through_filled=False,
            at_or_through_filled=False,
            effective_rt_cost_bps=5.44,
            shadow_policy_status=TRACK1_PASSIVE_BLOCKED_STATUS,
        )
    with pytest.raises(ValueError, match="strictly forbidden"):
        StagedPresetShadowTelemetryRecord(
            alert_id="aid_t1_leak_delta",
            symbol="RIVN",
            staged_at_utc=staged_iso,
            nbbo_ts_ns=nbbo_ns,
            nbbo_bid=18.37,
            nbbo_ask=18.38,
            nbbo_spread_bps=t1_spread,
            track="TRACK1_TECH_MID_LARGE",
            limit_price=None,
            strict_through_filled=False,
            at_or_through_filled=False,
            queue_priority_fill_delta=0.5,
            shadow_policy_status=TRACK1_PASSIVE_BLOCKED_STATUS,
        )


def test_p1_3_rejects_bool_as_numeric_and_malformed_scanner_strings(tmp_path: Path) -> None:
    """Bool never masquerades as float/int, and malformed scanner strings never crash hot path."""
    assert (
        normalize_tca_causal_quote_provenance(
            arrival_price=cast(Any, True), causal_quote_status=None
        )
        == "CONTRACT_VIOLATION_FAIL_CLOSED"
    )
    assert (
        normalize_tca_causal_quote_provenance(
            arrival_price=cast(Any, "N/A"), causal_quote_status=None
        )
        == "CONTRACT_VIOLATION_FAIL_CLOSED"
    )

    bad_bool_mover = {
        "symbol": "BOOLX",
        "last_price": True,
        "price_tier": "SMALLCAP_EARLY_1_TO_10",
        "daily_change_pct": 8.0,
        "tod_rvol": 5.0,
        "dollar_vol": 5_000_000.0,
        "spread_bps": False,
        "early_stage_score": 50.0,
    }
    bad_str_mover = {
        "symbol": "STRX",
        "last_price": "N/A",
        "price_tier": "SMALLCAP_EARLY_1_TO_10",
        "daily_change_pct": "bad",
        "tod_rvol": "?",
        "dollar_vol": None,
        "spread_bps": "wide",
        "early_stage_score": "NaN",
    }
    t1 = [
        _make_mover(
            f"M{i:02d}", price=50.0 + i, price_tier="LARGE_CAP_LIQUID", early_stage_score=80.0 - i
        )
        for i in range(16)
    ]
    # Must NOT raise ValueError and must NOT admit BOOLX or STRX
    merged = reserve_track2_early_ignition_slots([*t1, bad_bool_mover, bad_str_mover], t1[:15])
    syms = {r["symbol"] for r in merged}
    assert "BOOLX" not in syms and "STRX" not in syms

    presets, stats = build_track2_early_ignition_shadow_presets(
        [bad_bool_mover, bad_str_mover], staged_at_utc="2026-12-16T15:30:00Z"
    )
    assert presets == []
    assert stats["rejected_policy_filter"] == 2

    with pytest.raises(ValueError, match="non-bool"):
        audit_wsl_24x5_alert_ledger_durability(
            manifest_path=tmp_path / "m.json",
            ledger_sqlite_path=tmp_path / "l.sqlite3",
            max_allowed_lag_seconds=cast(Any, True),
        )


# ---------------------------------------------------------------------------
# 6. Post-#432 tickets.py Opt-In Track-2 (< $10) Shadow Preset Wiring Tests
# ---------------------------------------------------------------------------


def _make_extended_hours_movers_doc(now_utc: datetime) -> dict[str, Any]:
    bar_close = (now_utc - timedelta(minutes=1)).replace(second=0, microsecond=0).isoformat()
    return {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_utc.isoformat(),
        "scan_code_digest": "a" * 64,
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": 1},
        "entries": [],
        "early_stage_ignition_movers": [
            {
                "symbol": "ABSI",
                "last_price": 7.96,
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "daily_change_pct": 11.4,
                "session_move_pct": 11.4,
                "tod_rvol": 19.65,
                "rvol": 19.65,
                "dollar_vol": 8_500_000.0,
                "spread_bps": 100.4,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.03,
                "shortable": True,
                "easy_to_borrow": True,
                "rank": 1,
            },
            {
                "symbol": "AMIX",
                "last_price": 2.63,
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "daily_change_pct": 157.84,
                "session_move_pct": 157.84,
                "tod_rvol": 174.81,
                "rvol": 174.81,
                "dollar_vol": 25_000_000.0,
                "spread_bps": 38.0,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.05,
                "rank": 2,
            },
            {
                "symbol": "PENNY",
                "last_price": 0.45,
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "daily_change_pct": 12.0,
                "session_move_pct": 12.0,
                "tod_rvol": 10.0,
                "rvol": 10.0,
                "dollar_vol": 5_000_000.0,
                "spread_bps": 40.0,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.04,
                "rank": 3,
            },
            {
                "symbol": "WIDE",
                "last_price": 4.10,
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "daily_change_pct": 9.2,
                "session_move_pct": 9.2,
                "tod_rvol": 6.0,
                "rvol": 6.0,
                "dollar_vol": 3_000_000.0,
                "spread_bps": 450.0,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.03,
                "rank": 4,
            },
        ],
    }


def test_tickets_track2_default_off_preserves_10_dollar_floor() -> None:
    """Default build_half_auto_tickets preserves $10.00 Track-1 floor (zero regressions)."""
    from tier0_sota.tv.tickets import (
        SESSION_EARLY_IGNITION_MIN_PRICE,
        SESSION_EARLY_IGNITION_TRACK2_MIN_PRICE,
        build_half_auto_tickets,
    )

    track1_floor = SESSION_EARLY_IGNITION_MIN_PRICE
    track2_floor = SESSION_EARLY_IGNITION_TRACK2_MIN_PRICE
    assert track1_floor == Decimal("10.00")
    assert track2_floor == Decimal("1.00")

    # Extended-hours PRE_MARKET: 2026-12-16 08:30 EST = 13:30 UTC
    now_pre = datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    movers = _make_extended_hours_movers_doc(now_pre)
    doc = build_half_auto_tickets(movers, now_utc=now_pre, venue="ALPACA")
    assert doc["tickets"] == []


def test_tickets_track2_opt_in_admits_non_parabolic_smallcap_shadow_fail_closed() -> None:
    """Opt-in allow_track2_smallcap_shadow admits ABSI ($7.96) fail-closed & blocks chases."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    now_pre = datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    movers = _make_extended_hours_movers_doc(now_pre)
    doc = build_half_auto_tickets(
        movers,
        now_utc=now_pre,
        venue="ALPACA",
        allow_track2_smallcap_shadow=True,
    )
    tickets = doc["tickets"]
    assert len(tickets) == 1
    t = tickets[0]
    assert t["symbol"] == "ABSI"
    assert t["action_gate"] == "SESSION_EARLY_IGNITION_TRACK2_SHADOW"
    assert t["preset_tier"] == "SESSION_EARLY_IGNITION_PRESET"
    assert t["extreme_mover_eligible"] is False
    assert t["paper_only"] is True
    assert t["order_eligible"] is False
    assert t["semi_auto_confirmed"] is False
    assert t["track2_smallcap_shadow"] is True
    assert t["tv_alert_preset"]["semi_auto_confirmed"] is False
    assert t["tv_alert_preset"]["qty"] == 1
    assert t["order_preset_id"].startswith("EARLY_IGNITION_T2:PRE_MARKET:")


def test_tickets_track2_opt_in_rejects_sealed_holdout_et_boundary() -> None:
    """Opt-in Track-2 shadow path rejects 2026-10-16T00:05:00Z (= 2026-10-15 20:05 EDT)."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    holdout_et = datetime(2026, 10, 16, 0, 5, 0, tzinfo=UTC)
    movers = _make_extended_hours_movers_doc(holdout_et)
    with pytest.raises(ValueError, match="Sealed holdout violation"):
        build_half_auto_tickets(
            movers,
            now_utc=holdout_et,
            venue="ALPACA",
            allow_track2_smallcap_shadow=True,
        )


def test_tickets_track2_opt_in_blocks_holdout_manifest_bar_and_naive_timestamps() -> None:
    """R2 regression (Probes A1, A2, naive now_utc/generated_at_utc, bar_open & quote ts)."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    # Probe A1a: now_utc 1m outside holdout (00:01 EDT), generated_at_utc & bar inside holdout
    now_a1 = datetime(2026, 10, 16, 4, 1, 0, tzinfo=UTC)
    movers_a1 = _make_extended_hours_movers_doc(now_a1)
    movers_a1["generated_at_utc"] = "2026-10-16T03:59:30+00:00"
    movers_a1["early_stage_ignition_movers"][0]["bar_close_utc"] = "2026-10-16T03:59:00+00:00"
    with pytest.raises(ValueError, match="Sealed holdout violation on generated_at_utc"):
        build_half_auto_tickets(
            movers_a1, now_utc=now_a1, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Probe A1b: generated_at_utc outside holdout, bar_close_utc inside holdout (23:59 EDT)
    movers_a1b = _make_extended_hours_movers_doc(now_a1)
    movers_a1b["generated_at_utc"] = "2026-10-16T04:00:30+00:00"
    movers_a1b["early_stage_ignition_movers"][0]["bar_close_utc"] = "2026-10-16T03:59:00+00:00"
    with pytest.raises(ValueError, match="Sealed holdout violation on bar_close_utc"):
        build_half_auto_tickets(
            movers_a1b, now_utc=now_a1, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Probe A1c: bar_close_utc at 04:00 UTC (00:00 EDT) straddles 03:59 UTC (23:59 EDT) bar_open
    movers_a1c = _make_extended_hours_movers_doc(now_a1)
    movers_a1c["generated_at_utc"] = "2026-10-16T04:00:30+00:00"
    movers_a1c["early_stage_ignition_movers"][0]["bar_close_utc"] = "2026-10-16T04:00:00+00:00"
    with pytest.raises(ValueError, match="Sealed holdout violation on bar_open_utc"):
        build_half_auto_tickets(
            movers_a1c, now_utc=now_a1, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Probe A1d: optional entry quote timestamp inside holdout
    now_safe = datetime(2026, 10, 16, 4, 2, 0, tzinfo=UTC)
    movers_a1d = _make_extended_hours_movers_doc(now_safe)
    movers_a1d["early_stage_ignition_movers"][0]["bar_close_utc"] = "2026-10-16T04:01:00+00:00"
    movers_a1d["early_stage_ignition_movers"][0]["latest_quote_timestamp_utc"] = (
        "2026-10-16T03:59:59+00:00"
    )
    with pytest.raises(ValueError, match="Sealed holdout violation on latest_quote_timestamp_utc"):
        build_half_auto_tickets(
            movers_a1d, now_utc=now_safe, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Probe A2: now_utc 30s before UTC holdout, generated_at_utc 15s inside UTC holdout
    now_a2 = datetime(2026, 10, 1, 23, 59, 30, tzinfo=UTC)
    movers_a2 = _make_extended_hours_movers_doc(now_a2)
    movers_a2["generated_at_utc"] = "2026-10-02T00:00:15+00:00"
    with pytest.raises(ValueError, match="Sealed holdout violation on generated_at_utc"):
        build_half_auto_tickets(
            movers_a2, now_utc=now_a2, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    # Naive now_utc and naive generated_at_utc must both fail closed
    naive_now = datetime(2026, 12, 16, 13, 30, 0)
    movers_ok = _make_extended_hours_movers_doc(datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC))
    with pytest.raises(ValueError, match="now_utc must be timezone-aware UTC"):
        build_half_auto_tickets(
            movers_ok, now_utc=naive_now, venue="ALPACA", allow_track2_smallcap_shadow=True
        )

    movers_naive_gen = _make_extended_hours_movers_doc(
        datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    )
    movers_naive_gen["generated_at_utc"] = "2026-12-16T13:30:00"
    with pytest.raises(ValueError, match="generated_at_utc must be timezone-aware UTC"):
        build_half_auto_tickets(
            movers_naive_gen,
            now_utc=datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC),
            venue="ALPACA",
            allow_track2_smallcap_shadow=True,
        )


def test_tickets_track2_opt_in_blocks_track1_bleed_in_from_early_stage_pool() -> None:
    """R2 regression (Probe B): >= $10 rows in early_stage_ignition_movers never bleed in."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    now_pre = datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    bar_close = (now_pre - timedelta(minutes=1)).replace(second=0, microsecond=0).isoformat()
    movers = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_pre.isoformat(),
        "scan_code_digest": "b" * 64,
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": 1},
        "entries": [],
        "early_stage_ignition_movers": [
            {
                "symbol": "BIGT1",
                "last_price": 25.00,
                "price_tier": "INSTITUTIONAL_GE10",
                "daily_change_pct": 8.5,
                "session_move_pct": 8.5,
                "tod_rvol": 6.0,
                "rvol": 6.0,
                "dollar_vol": 50_000_000.0,
                "spread_bps": 12.0,
                "early_ignition_detected": True,
                "bar_close_utc": bar_close,
                "natr_pct": 0.02,
                "shortable": True,
                "easy_to_borrow": True,
                "rank": 1,
            },
        ],
    }
    doc_off = build_half_auto_tickets(movers, now_utc=now_pre, venue="ALPACA")
    doc_on = build_half_auto_tickets(
        movers, now_utc=now_pre, venue="ALPACA", allow_track2_smallcap_shadow=True
    )
    assert doc_off["tickets"] == []
    assert doc_on["tickets"] == []


def test_tickets_track2_subcent_9_99996_boundary_never_rounds_into_track1() -> None:
    """R2 regression (Probe C): $9.99996 stays strictly < $10.00 across both flags."""
    from tier0_sota.tv.tickets import build_half_auto_tickets

    now_pre = datetime(2026, 12, 16, 13, 30, 0, tzinfo=UTC)
    bar_close = (now_pre - timedelta(minutes=1)).replace(second=0, microsecond=0).isoformat()
    chase999 = {
        "symbol": "CHASE999",
        "last_price": 9.99996,
        "price_tier": "SMALLCAP_EARLY_1_TO_10",
        "daily_change_pct": 157.84,
        "session_move_pct": 157.84,
        "tod_rvol": 174.81,
        "rvol": 174.81,
        "dollar_vol": 25_000_000.0,
        "spread_bps": 450.0,
        "early_ignition_detected": True,
        "bar_close_utc": bar_close,
        "natr_pct": 0.05,
        "rank": 1,
    }
    chase999_tight = {**chase999, "symbol": "CHASE999T", "spread_bps": 40.0}
    early999 = {
        "symbol": "EARLY999",
        "last_price": 9.99996,
        "price_tier": "SMALLCAP_EARLY_1_TO_10",
        "daily_change_pct": 11.0,
        "session_move_pct": 11.0,
        "tod_rvol": 8.0,
        "rvol": 8.0,
        "dollar_vol": 8_000_000.0,
        "spread_bps": 60.0,
        "early_ignition_detected": True,
        "bar_close_utc": bar_close,
        "natr_pct": 0.03,
        "rank": 2,
    }
    movers_chase = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_pre.isoformat(),
        "scan_code_digest": "c" * 64,
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": 1},
        "entries": [chase999, chase999_tight],
        "early_stage_ignition_movers": [chase999, chase999_tight],
    }
    assert build_half_auto_tickets(movers_chase, now_utc=now_pre, venue="ALPACA")["tickets"] == []
    assert (
        build_half_auto_tickets(
            movers_chase, now_utc=now_pre, venue="ALPACA", allow_track2_smallcap_shadow=True
        )["tickets"]
        == []
    )

    movers_early = {**movers_chase, "entries": [], "early_stage_ignition_movers": [early999]}
    assert build_half_auto_tickets(movers_early, now_utc=now_pre, venue="ALPACA")["tickets"] == []
    doc_t2 = build_half_auto_tickets(
        movers_early, now_utc=now_pre, venue="ALPACA", allow_track2_smallcap_shadow=True
    )
    assert len(doc_t2["tickets"]) == 1
    row = doc_t2["tickets"][0]
    assert row["symbol"] == "EARLY999"
    assert row["action_gate"] == "SESSION_EARLY_IGNITION_TRACK2_SHADOW"
    assert row["track2_smallcap_shadow"] is True
    assert row["paper_only"] is True
    assert row["order_eligible"] is False
    assert row["semi_auto_confirmed"] is False
    assert row["order_preset_id"].startswith("EARLY_IGNITION_T2:PRE_MARKET:")
