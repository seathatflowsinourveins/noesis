"""Wave 2 verification suite: OHLCV+spread SIP grader, DuckLake 1.1 L1 graduation,
unified after-alert live-rank manifest, shared ranking gate across OpenBB/radar/paper_farm,
FINOS aggrid-livegrid + ADR-0038 629B native type=form, opt-in :16906 LOCAL_BRIDGE_AUDIT,
nautilus_trader 2.0.0rc10 pin, and Chronos-3 v3.0.0 L12 watch.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import jsonschema
import nautilus_trader
import polars as pl
import pytest
from fastapi.testclient import TestClient
from tests.test_openbb_backend_629b import _stage_629b

from tier0_sota import risk
from tier0_sota.live.after_alert_manifest import (
    AFTER_ALERT_LIVE_RANK_SCHEMA,
    build_after_alert_performance_live_rank_manifest,
    load_watched_sqlite_alerts,
    write_after_alert_performance_live_rank_manifest,
)
from tier0_sota.live.ranking_contract import (
    RISK_KERNEL_SHA256,
    capture_scan_clock_evidence,
    verify_release_code_digest,
)
from tier0_sota.live.sip_outcome_grader import (
    SipAlertEvent,
    SipBar,
    SipHoldoutViolationError,
    compute_huang_stoll_decomposition,
    grade_sip_forward_outcomes,
)
from tier0_sota.provenance import DuckLakeSnapshotLedger
from tier0_sota.tv import audit_status

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_SCHEMA_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "readonly_mcp"
    / "tier0.tv-bridge-audit-status.v1.schema.json"
)


# ---------------------------------------------------------------------------
# 1. Wave 2.1: Full OHLCV + Spread SIP Outcome Grader
# ---------------------------------------------------------------------------


def test_sip_grader_ohlcv_pre_alert_mfe_mae_r612_rlock_huang_stoll_halflife() -> None:
    alert_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)  # 10:00 EST

    # Alert 1 (LONG): rises +300 bps (triggers Tier-1+ R-lock), then decays <= 50% (alpha half-life)
    a_win = SipAlertEvent(
        case_id="w2_long_rlock",
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        entry_price=Decimal("100.00"),
        side="LONG",
        entry_spread_bps=Decimal("10.0"),
        cost_bps_per_side=Decimal("2.0"),
    )
    # Alert 2 (LONG): drops -250 bps immediately -> Rule-612 hard stop at $98.00
    a_stop = SipAlertEvent(
        case_id="w2_long_r612_stop",
        symbol="AMD",
        alert_ts_utc=alert_ts,
        entry_price=Decimal("100.00"),
        side="LONG",
        entry_spread_bps=Decimal("12.0"),
    )

    bars = [
        # Pre-alert -5m..-1m leakage baseline for NVDA (strictly < alert_ts)
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts - timedelta(minutes=5),
            open=Decimal("98.00"),
            high=Decimal("99.00"),
            low=Decimal("97.80"),
            close=Decimal("98.50"),
            volume=Decimal("10000"),
            spread_bps=Decimal("8.0"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts - timedelta(minutes=1),
            open=Decimal("99.00"),
            high=Decimal("99.80"),
            low=Decimal("98.90"),
            close=Decimal("99.50"),
            volume=Decimal("12000"),
            spread_bps=Decimal("9.0"),
        ),
        # Forward causal bars (> alert_ts)
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts + timedelta(minutes=1),
            open=Decimal("100.10"),
            high=Decimal("101.20"),
            low=Decimal("99.80"),
            close=Decimal("101.00"),
            volume=Decimal("20000"),
            spread_bps=Decimal("8.0"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts + timedelta(minutes=5),
            open=Decimal("101.00"),
            high=Decimal("103.00"),  # Peak MFE = +300 bps at t+300s
            low=Decimal("100.80"),
            close=Decimal("102.80"),
            volume=Decimal("30000"),
            spread_bps=Decimal("10.0"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts + timedelta(minutes=15),
            open=Decimal("102.60"),
            high=Decimal("102.70"),
            low=Decimal("101.00"),
            close=Decimal("101.20"),  # +120 bps <= 150 bps (50% of 300 bps) -> half-life 600s!
            volume=Decimal("18000"),
            spread_bps=Decimal("10.0"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts + timedelta(minutes=60),
            open=Decimal("101.20"),
            high=Decimal("101.50"),
            low=Decimal("100.50"),
            close=Decimal("100.80"),
            volume=Decimal("15000"),
            spread_bps=Decimal("10.0"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),  # 16:00 EST EOD
            open=Decimal("100.80"),
            high=Decimal("101.00"),
            low=Decimal("100.40"),
            close=Decimal("100.90"),
            volume=Decimal("25000"),
            spread_bps=Decimal("8.0"),
        ),
        # AMD adverse drop touching Rule-612 stop ($98.00)
        SipBar(
            symbol="AMD",
            bar_ts_utc=alert_ts + timedelta(minutes=1),
            open=Decimal("99.50"),
            high=Decimal("99.60"),
            low=Decimal("97.50"),
            close=Decimal("97.60"),
            volume=Decimal("22000"),
            spread_bps=Decimal("14.0"),
        ),
        SipBar(
            symbol="AMD",
            bar_ts_utc=alert_ts + timedelta(minutes=5),
            open=Decimal("97.60"),
            high=Decimal("98.00"),
            low=Decimal("97.20"),
            close=Decimal("97.50"),
            volume=Decimal("14000"),
            spread_bps=Decimal("12.0"),
        ),
    ]

    outcomes, summary = grade_sip_forward_outcomes([a_win, a_stop], bars, mode="prospective_paper")
    o_win, o_stop = outcomes

    # Pre-alert leakage baseline strictly isolated from forward bars
    assert o_win.pre_alert_bar_count == 2
    assert o_win.pre_5m_bps is not None and o_win.pre_5m_bps > Decimal("0")
    assert o_win.pre_1m_bps is not None and o_win.pre_1m_bps > Decimal("0")
    assert o_win.pre_alert_runup_bps is not None and o_win.pre_alert_runup_bps > Decimal("0")

    # Exact Decimal MFE/MAE & timings
    assert o_win.mfe_bps == Decimal("300")
    assert o_win.time_to_mfe_sec == Decimal("300")
    assert o_win.mae_bps == Decimal("-20")
    assert o_win.time_to_mae_sec == Decimal("60")
    assert o_win.fwd_eod_bps == Decimal("90")
    assert o_win.alpha_half_life_sec == Decimal("600")

    # Counterfactual Rule-612 & 4-tier R-lock via immutable risk.py
    expected_stop = risk.compute_capped_stop_price(Decimal("100.00"), "LONG")
    assert o_win.rule612_initial_stop == expected_stop == Decimal("98.00")
    assert o_win.rule612_stopped_out is False
    assert o_win.rule612_survival is True
    assert (
        o_win.counterfactual_max_r_lock_tier is not None
        and o_win.counterfactual_max_r_lock_tier >= 1
    )
    assert o_win.counterfactual_exit_reason in ("R_LOCK_TRAIL_STOP", "EOD_CLOSE")

    assert o_stop.rule612_initial_stop == Decimal("98.00")
    assert o_stop.rule612_stopped_out is True
    assert o_stop.rule612_survival is False
    assert o_stop.counterfactual_exit_reason == "RULE_612_STOP"
    assert o_stop.counterfactual_exit_price == Decimal("98.00")
    assert o_stop.counterfactual_gross_return_bps == Decimal("-200")

    # Exact Huang-Stoll identity: effective_spread == realized_spread + price_impact
    assert o_win.effective_spread_bps == Decimal("10.0")
    assert o_win.realized_spread_bps is not None and o_win.price_impact_bps is not None
    assert o_win.realized_spread_bps + o_win.price_impact_bps == o_win.effective_spread_bps
    hs = compute_huang_stoll_decomposition(
        entry_price=Decimal("100"),
        post_mid_price=Decimal("101"),
        entry_spread_bps=Decimal("15"),
        side="LONG",
    )
    assert hs.realized_spread_bps + hs.price_impact_bps == hs.effective_spread_bps

    # Cohort summary
    assert summary.horizon_1m is not None and summary.horizon_1m.n_graded == 2
    assert summary.horizon_eod is not None and summary.horizon_eod.n_graded == 1
    assert summary.rule612_survival_rate == Decimal("0.5")
    assert summary.median_alpha_half_life_sec == Decimal("600")
    assert summary.order_eligible is False


def test_sip_grader_rejects_pre_december_in_prospective_paper_and_invalid_ohlc() -> None:
    nov_alert = SipAlertEvent(
        case_id="nov_illegal",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 11, 10, 15, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100.00"),
    )
    with pytest.raises(SipHoldoutViolationError, match="PRE_PROSPECTIVE_CUTOFF_VIOLATION"):
        grade_sip_forward_outcomes([nov_alert], [], mode="prospective_paper")

    with pytest.raises(ValueError, match="bar high="):
        SipBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 12, 8, 15, 1, 0, tzinfo=UTC),
            open=Decimal("100"),
            high=Decimal("99"),
            low=Decimal("98"),
            close=Decimal("100"),
        )


# ---------------------------------------------------------------------------
# 2. Wave 2.2: DuckLake 1.1 ACID Snapshots + watched.sqlite3 + Unified Manifest
# ---------------------------------------------------------------------------


def _make_watched_sqlite(db_path: Path, scan_id: str) -> None:
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE alerts ("
            "seq INTEGER PRIMARY KEY AUTOINCREMENT, "
            "identity TEXT UNIQUE NOT NULL, "
            "emitted TEXT NOT NULL, "
            "feed TEXT NOT NULL, "
            "pool TEXT NOT NULL, "
            "payload TEXT NOT NULL)"
        )
        identity = json.dumps([scan_id, "alpaca_sip", "grand_top", "NVDA", "IGNITION"])
        payload = json.dumps(
            {"symbol": "NVDA", "side": "LONG", "entry_price": "100.00", "stage": "IGNITION"}
        )
        con.execute(
            "INSERT INTO alerts (identity, emitted, feed, pool, payload) VALUES (?, ?, ?, ?, ?)",
            (identity, "2026-12-08T15:00:00+00:00", "alpaca_sip", "grand_top", payload),
        )
        con.commit()
    finally:
        con.close()


def _assert_no_grade_claims(payload: Any) -> None:
    wire = json.dumps(payload, default=str)
    for claim in (
        "compounding_verdict",
        "net_expectancy_bps",
        "profit_factor",
        "rule612_survival",
        "PROMOTE",
        "QUARANTINE",
    ):
        assert claim not in wire


def _check_daemon_history(root: Path, fallback: bool, subtests: pytest.Subtests) -> None:
    ledger = DuckLakeSnapshotLedger(root, force_fallback=fallback)
    table = "after_alert_live_rank_snapshots"
    qualified = table if fallback else f"tier0_dl.{table}"
    stamp = "2026-12-08T21:05:00+00:00"
    label = "QUARANTINE" if fallback else "PROMOTE"
    old_json = json.dumps(
        dict(
            symbol="NVDA",
            compounding_verdict=label,
            profit_factor="2.5",
            net_expectancy_bps="42.5",
            rule612_survival="0.85",
            mature_alert_count=5,
        )
    )
    with ledger._open_connection() as con:
        assert ledger.backend == ("duckdb_fallback" if fallback else "ducklake")
        # The advisory daemon's 61270442 DDL, including the fallback-only version prefix.
        version_column = "snapshot_version BIGINT, " if fallback else ""
        con.execute(
            f"CREATE TABLE IF NOT EXISTS {qualified} ({version_column}"
            "snapshot_batch_id VARCHAR, generated_at_utc VARCHAR, mode VARCHAR, "
            "symbol VARCHAR, watched_alert_identity VARCHAR, watched_seq BIGINT, "
            "scan_id VARCHAR, feed VARCHAR, pool VARCHAR, stage VARCHAR, case_id VARCHAR, "
            "side VARCHAR, grand_rank_score DOUBLE, open_alert_mtm_bps VARCHAR, "
            "net_expectancy_bps VARCHAR, compounding_verdict VARCHAR, row_json VARCHAR)"
        )
        if fallback:
            ledger._ensure_fallback_version_table(con)
            con.execute("INSERT INTO snapshot_ledger_versions VALUES (1, ?, 'old')", [stamp])
        prefix = "1, " if fallback else ""
        con.execute(
            f"INSERT INTO {qualified} VALUES ({prefix}'old', ?, 'prospective_paper', 'NVDA', "  # noqa: S608
            "NULL, NULL, NULL, NULL, NULL, NULL, NULL, 'LONG', NULL, NULL, '42.5', ?, ?)",
            [stamp, label, old_json],
        )
        version = 1
        if not fallback:
            snapshot = con.execute(
                "SELECT * FROM ducklake_last_committed_snapshot('tier0_dl')"
            ).fetchone()
            assert snapshot
            version = snapshot[0]

    with subtests.test(backend=ledger.backend, operation="read"):
        old = ledger.query_alert_live_rank_at_version(version)
        assert len(old) == 1 and json.loads(old[0]["row_json"])["mature_alert_count"] == 5
        _assert_no_grade_claims(old)
    with subtests.test(backend=ledger.backend, operation="append"):
        receipt = ledger.record_alert_live_rank_snapshot(
            snapshot_batch_id="new",
            generated_at_utc=stamp,
            mode="prospective_paper",
            rows=[{"symbol": "AMD", "mature_alert_count": 2}],
        )
        both = ledger.query_alert_live_rank_at_version(receipt["snapshot_version"])
        assert sorted(json.loads(row["row_json"])["mature_alert_count"] for row in both) == [2, 5]
        _assert_no_grade_claims(both)
        assert len(ledger.query_alert_live_rank_at_version(version)) == 1
        with ledger._open_connection() as con:
            stored = con.execute(
                f"SELECT net_expectancy_bps, compounding_verdict, row_json FROM {qualified} "  # noqa: S608
                "ORDER BY snapshot_batch_id"
            ).fetchall()
            assert stored[0][:2] == (None, None)
            assert stored[1] == ("42.5", label, old_json)


def test_ducklake11_acid_time_travel_and_unified_after_alert_manifest(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for fallback in (False, True):
        _check_daemon_history(tmp_path / f"old-{fallback}", fallback, subtests)
    code_digest, reason = verify_release_code_digest()
    assert reason is None and code_digest is not None
    now = datetime(2026, 12, 8, 21, 5, 0, tzinfo=UTC)
    clock = capture_scan_clock_evidence(
        generated_at_utc=now.isoformat(),
        scan_code_digest=code_digest,
        read_host_clock=False,
    )
    from tier0_sota.live.ranking_contract import build_scan_id

    scan_id = build_scan_id(now.isoformat(), code_digest)

    watched_db = tmp_path / "watched.sqlite3"
    _make_watched_sqlite(watched_db, scan_id)
    watched_alerts = load_watched_sqlite_alerts(watched_db)
    assert len(watched_alerts) == 1
    assert watched_alerts[0].symbol == "NVDA"
    assert watched_alerts[0].scan_id == scan_id

    ranking_doc: dict[str, Any] = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "calibration_pin_sha256": "a" * 64,
        "disarmed_symbols": ["DISARMED_SYM"],
        "rows": [
            {
                "symbol": "NVDA",
                "side": "LONG",
                "grand_rank": 1,
                "grand_rank_score": 94.5,
                "mtf_aligned_count": 5,
                "extreme_mover_eligible": True,
                "last_price": 102.0,
                "vpin": 0.42,
                "h128_detpregate": {
                    "advisory_band": "EARLY_MOMENTUM_LEADER",
                    "xs_pct_rank_1m": 0.96,
                    "xs_rank_jump_3m": 0.35,
                    "pregate_passed": True,
                    "pregate_verdict": "PASS",
                },
            },
            {
                "symbol": "DISARMED_SYM",
                "side": "LONG",
                "grand_rank": 2,
                "grand_rank_score": 88.0,
                "mtf_aligned_count": 5,
                "extreme_mover_eligible": True,
                "last_price": 50.0,
            },
        ],
    }

    alert_ts = datetime(2026, 12, 8, 14, 0, 0, tzinfo=UTC)
    mature_outcomes, _ = grade_sip_forward_outcomes(
        [
            SipAlertEvent(
                case_id=f"c_{i}",
                symbol="NVDA",
                alert_ts_utc=alert_ts,
                entry_price=Decimal("100.00"),
                side="LONG",
                entry_spread_bps=Decimal("6.0"),
            )
            for i in range(5)
        ],
        [
            SipBar(
                symbol="NVDA",
                bar_ts_utc=alert_ts + timedelta(minutes=5),
                open=Decimal("100.50"),
                high=Decimal("102.50"),
                low=Decimal("100.10"),
                close=Decimal("102.00"),
                volume=Decimal("15000"),
                spread_bps=Decimal("6.0"),
            ),
            SipBar(
                symbol="NVDA",
                bar_ts_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
                open=Decimal("101.80"),
                high=Decimal("102.20"),
                low=Decimal("101.50"),
                close=Decimal("102.00"),
                volume=Decimal("20000"),
                spread_bps=Decimal("6.0"),
            ),
        ],
        mode="prospective_paper",
    )

    m1 = build_after_alert_performance_live_rank_manifest(
        ranking_doc=ranking_doc,
        mature_outcomes=mature_outcomes,
        watched_alerts=watched_alerts,
        latest_prices={"NVDA": Decimal("102.00")},
        mode="prospective_paper",
        now_utc=now,
        expected_code_digest=code_digest,
    )
    assert m1.schema_version == AFTER_ALERT_LIVE_RANK_SCHEMA
    assert m1.watched_sqlite_rows_bridged == 1
    assert (
        m1.paper_only is True and m1.live_execution_enabled is False and m1.order_eligible is False
    )

    by_sym = {r.symbol: r for r in m1.rows}
    nvda = by_sym["NVDA"]
    assert nvda.watched_seq == 1
    assert nvda.mtf_alignment_ratio == "5/5" and nvda.mtf_five_of_five is True
    assert nvda.open_alert_mtm_bps == Decimal("200")
    assert nvda.mature_alert_count == 5
    _assert_no_grade_claims(m1.model_dump(mode="json"))
    assert m1.grade_note == "bar-close grade, not yet checked"
    assert nvda.vpin == pytest.approx(0.42)
    assert nvda.calibration_pin == "a" * 64

    dis = by_sym["DISARMED_SYM"]
    assert dis.shared_gate_disarmed is True
    assert dis.shared_gate_eligible is False

    # Commit v1 then v2 in real DuckLake 1.1 ledger and verify ACID AT (VERSION => n)
    dl_dir = tmp_path / "ducklake_ledger"
    stamped1, json_path, pq_path, rec1 = write_after_alert_performance_live_rank_manifest(
        m1, manifest_dir=tmp_path, ducklake_dir=dl_dir
    )
    assert json_path.is_file() and pq_path.is_file()
    assert pl.read_parquet(pq_path).height == 2
    assert pl.read_parquet_metadata(pq_path)["grade_note"] == "bar-close grade, not yet checked"
    _assert_no_grade_claims(pl.read_parquet(pq_path).to_dicts())
    _assert_no_grade_claims(json.loads(json_path.read_text()))
    assert stamped1.ducklake_snapshot_version == rec1["snapshot_version"]
    assert stamped1.ducklake_backend in ("ducklake", "duckdb_fallback")
    if stamped1.ducklake_backend == "ducklake":
        assert stamped1.ducklake_format_version == "1.1"

    m2 = build_after_alert_performance_live_rank_manifest(
        ranking_doc=ranking_doc,
        mature_outcomes=mature_outcomes,
        watched_alerts=watched_alerts,
        latest_prices={"NVDA": Decimal("104.00")},
        mode="prospective_paper",
        now_utc=now + timedelta(minutes=1),
        expected_code_digest=code_digest,
    )
    stamped2, _, _, rec2 = write_after_alert_performance_live_rank_manifest(
        m2, manifest_dir=tmp_path, ducklake_dir=dl_dir
    )
    assert rec2["snapshot_version"] > rec1["snapshot_version"]

    ledger = DuckLakeSnapshotLedger(dl_dir)
    with ledger._open_connection() as con:
        columns = con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'after_alert_live_rank_snapshots'"
        ).fetchall()
        assert ("row_json",) in columns
        _assert_no_grade_claims(columns)
    v1_rows = ledger.query_alert_live_rank_at_version(rec1["snapshot_version"])
    v2_rows = ledger.query_alert_live_rank_at_version(rec2["snapshot_version"])
    assert len(v1_rows) == 2
    assert len(v2_rows) == 4
    _assert_no_grade_claims(v2_rows)
    v1_nvda = next(r for r in v1_rows if r["symbol"] == "NVDA")
    assert Decimal(str(v1_nvda["open_alert_mtm_bps"])) == Decimal("200")
    replay = ledger.record_alert_live_rank_snapshot(
        snapshot_batch_id="legacy",
        generated_at_utc=now.isoformat(),
        mode="prospective_paper",
        rows=[
            {
                "symbol": "NVDA",
                "compounding_verdict": "QUARANTINE",
                "profit_factor": "2",
                "rule612_survival": "1",
                "net_expectancy_bps": "42",
            }
        ],
    )
    _assert_no_grade_claims(ledger.query_alert_live_rank_at_version(replay["snapshot_version"]))


# ---------------------------------------------------------------------------
# 3. Wave 2.3: FINOS Live Leaderboard + ADR-0038 629B Native type=form
# ---------------------------------------------------------------------------


def test_finos_live_after_alert_leaderboard_and_629b_native_type_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.openbb_backend import main

    tv_pack = tmp_path / "tv_sota_pack"
    tv_pack.mkdir(parents=True)
    aid = _stage_629b(tv_pack / "staged_tv_presets.json", monkeypatch)

    monkeypatch.setattr(main, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(main, "TV_PACK_DIR", tv_pack)
    main._FINOS_629B_PREVIEW_CACHE.clear()
    main._FINOS_629B_SUBMIT_RECEIPTS.clear()

    # Verify declarative widget specs: NEVER POST + runButton: true!
    w_rank = main.WIDGETS["tier0_finos_live_after_alert_rank"]
    assert "bar-close grade, not yet checked" in w_rank["description"]
    assert w_rank["type"] == "aggrid-livegrid"
    assert w_rank["data"]["streamEndpoint"] == "/ws/finos_live_after_alert_rank"

    w_629b = main.WIDGETS["tier0_629b_tv_paper_order_entry"]
    assert w_629b["type"] == "aggrid-table"
    assert w_629b.get("runButton") is not True
    assert w_629b.get("method", "GET") == "GET"
    form_params = [p for p in w_629b["params"] if p.get("type") == "form"]
    assert len(form_params) == 2
    assert {p["endpoint"] for p in form_params} == {
        "tier0/629b-paper-order/preview",
        "tier0/629b-paper-order/submit",
    }

    client = TestClient(main.app)

    # Step 0: GET staged presets (0 broker calls)
    r_get = client.get("/tier0/629b-paper-order/staged")
    assert r_get.status_code == 200
    assert r_get.json()[0]["alert_id"] == aid
    assert r_get.json()[0]["submit_status"] == "STAGED_AWAITING_PREVIEW"

    # Reject submit without preview_token
    r_no_tok = client.post(
        "/tier0/629b-paper-order/submit",
        json={
            "alert_id": aid,
            "qty": 1,
            "target_account": "ALPACA_PA1",
            "preview_token": "",
            "confirm_paper_only": True,
            "human_confirm_phrase": "CONFIRM PAPER ORDER",
            "dry_run": True,
        },
    )
    assert r_no_tok.status_code == 409

    # Reject live account
    r_live = client.post(
        "/tier0/629b-paper-order/preview",
        json={
            "alert_id": aid,
            "qty": 1,
            "target_account": "ALPACA_LIVE_PRO_LINE_1000",
            "dry_run": True,
        },
    )
    assert r_live.status_code == 403

    # Step 1: POST preview (0 broker calls, immutable risk.py stop)
    r_prev = client.post(
        "/tier0/629b-paper-order/preview",
        json={
            "alert_id": aid,
            "qty": 1,
            "target_account": "ALPACA_PA1",
            "dry_run": True,
        },
    )
    assert r_prev.status_code == 200
    prev_doc = r_prev.json()
    assert prev_doc["broker_calls"] == 0
    assert prev_doc["paper_only"] is True and prev_doc["live_execution_enabled"] is False
    token = prev_doc["preview_token"]
    assert len(token) == 32

    # Step 2: Explicit human type=form submit calling submit_confirmed_tv_preset_paper
    called: list[dict[str, Any]] = []

    def _fake_submit(manifest_dir: Path, **kwargs: Any) -> dict[str, Any]:
        called.append({"manifest_dir": manifest_dir, **kwargs})
        return {"ok": True, "paper_only": True, "dry_run": kwargs.get("dry_run")}

    import tier0_sota.live.execution as exec_mod

    monkeypatch.setattr(exec_mod, "submit_confirmed_tv_preset_paper", _fake_submit)
    r_sub = client.post(
        "/tier0/629b-paper-order/submit",
        json={
            "alert_id": aid,
            "qty": 1,
            "target_account": "ALPACA_PA1",
            "preview_token": token,
            "confirm_paper_only": True,
            "human_confirm_phrase": "CONFIRM PAPER ORDER",
            "dry_run": True,
        },
    )
    assert r_sub.status_code == 200
    assert len(called) == 1
    assert called[0]["alert_id"] == aid
    assert called[0]["target_account"] == "ALPACA_PA1"
    assert called[0]["dry_run"] is True


# ---------------------------------------------------------------------------
# 4. Wave 2.4: Opt-In LOCAL_BRIDGE_AUDIT on :16906 with Content-Free Receipts
# ---------------------------------------------------------------------------


def _make_canonical_pub_receipt(
    *,
    output: str = "live_tv_alert_manifest.json",
    published: str = "2026-12-08T15:01:00.000000+00:00",
    confirmed: str | None = None,
    alerts: int = 3,
    sup_dis: int = 1,
) -> dict[str, Any]:
    """Build a canonical tier0.tv-publication-receipt.v1 passing publisher._pinned_receipt."""
    from tier0_sota.live import ranking_contract as rc
    from tier0_sota.tv import publisher

    out_ver, schema_name = publisher.OUTPUT_SCHEMAS[output]
    schema_sha = publisher.SCHEMA_PINS[schema_name] if schema_name else None
    is_meta = output == publisher.META_FILE
    is_display = output in (publisher.WATCH_FILE, publisher.PAYLOAD_FILE)
    is_alert = output == publisher.ALERT_FILE
    doc_sha = "a" * 64
    boot_id = "00000000-0000-4000-8000-000000000001"
    timebase = f"linux-boottime:{boot_id}"
    pub_dt = datetime.fromisoformat(published).astimezone(UTC)
    scan_dt = pub_dt - timedelta(seconds=2)
    scan_gen = scan_dt.isoformat(timespec="microseconds")
    pub_iso = pub_dt.isoformat(timespec="microseconds")
    scan_digest = "d" * 64
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    sd = scan_dt - epoch
    pd = pub_dt - epoch
    scan_wall_ns = ((sd.days * 86_400 + sd.seconds) * 1_000_000 + sd.microseconds) * 1_000
    pub_wall_ns = ((pd.days * 86_400 + pd.seconds) * 1_000_000 + pd.microseconds) * 1_000
    p_clk = {
        "generated_at_utc": scan_gen,
        "scan_code_digest": scan_digest,
        "wall_utc": scan_gen,
        "wall_ns": scan_wall_ns,
        "boot_id": boot_id,
        "boottime_ns": 10_000_000_000,
        "monotonic_ns": 10_000_000_000,
        "clock_resolution_us": 1,
        "timebase_id": timebase,
        "relative_error_bound_us": None,
        "bound_provenance": None,
        "bound_measured_at_utc": None,
        "bound_valid_for_seconds": None,
        "bound_expires_at_utc": None,
        "host_clock_read": True,
    }
    o_clk = {
        "observer_id": "tv_publisher",
        "wall_utc": pub_iso,
        "wall_ns": pub_wall_ns,
        "boot_id": boot_id,
        "boottime_ns": 12_000_000_000,
        "monotonic_ns": 12_000_000_000,
        "clock_resolution_us": 1,
        "timebase_id": timebase,
        "relative_error_bound_us": None,
        "bound_provenance": None,
        "bound_measured_at_utc": None,
        "bound_valid_for_seconds": None,
        "bound_expires_at_utc": None,
        "host_clock_read": True,
    }
    fresh = rc.evaluate_clock_freshness(p_clk, o_clk)
    cal_side = {
        "status": "QUALIFIED",
        "evidence_id": "cal_001",
        "evidence_sha256": "e" * 64,
        "reason": None,
        "qualified_count": 2,
        "cohort_count": 2,
    }
    acq = {
        "entitled_source_present": True,
        "market_data_feed": "sip",
        "feed_sources_count": 1,
        "universe_scanned": 50,
    }
    data: dict[str, Any] = {
        "schema_version": "tier0.tv-publication-receipt.v1",
        "output": output,
        "output_schema_version": out_ver,
        "output_schema_sha256": schema_sha,
        "byte_length": 512,
        "document_sha256": doc_sha,
        "readback_sha256": doc_sha,
        "published_at_utc": pub_iso,
        "companion_published_at_utc": None if is_meta else pub_iso,
        "confirmed_at_utc": confirmed or pub_iso,
        "confirmed_by": "SAME_TICK",
        "publisher_code_digest": scan_digest,
        "source_scan": {
            "scan_generated_at_utc": scan_gen,
            "scan_code_digest": scan_digest,
            "source_file_sha256": "f" * 64,
            "ranking_source": "EMBEDDED",
            "ranking_file_sha256": None,
        },
        "ranking_status": "CURRENT",
        "unavailable_reason": None,
        "source_age_secs": 2.0,
        "max_source_age_secs": 180,
        "max_age_secs": 60,
        "source_freshness": fresh,
        "producer_clock": p_clk,
        "publisher_clock": o_clk,
        "publisher_clock_bracket": {
            "boottime_before_ns": 11_999_000_000,
            "boottime_after_ns": 12_001_000_000,
        },
        "acquisition_evidence": acq,
        "bar_close_to_publication": "UNAVAILABLE",
        "calibration": {"LONG": cal_side, "SHORT": cal_side},
        "counts": {
            "rows_total": alerts if is_alert else (1 if is_display else 4),
            "eligible_total": alerts if is_alert else (1 if is_display else 3),
            "eligible_disarmed": 0,
        },
        "meta_trend_counts": {
            "rows": 4,
            "eligible": 3,
            "disarmed": 1,
            "eligible_disarmed": 0,
            "unavailable": 0,
        },
        "alert_counts": (
            {
                "alerts": alerts,
                "suppressed_unavailable": 0,
                "suppressed_disarmed": sup_dis,
                "suppressed_uncalibrated": 0,
                "suppressed_payload_changed": 0,
            }
            if is_alert
            else None
        ),
        "alert_candidate_source": "BOUND" if is_alert else None,
        "watchlist": (
            {
                "section_line_counts": [1, 1, 1, 0, 1, 1],
                "overlap_symbols": 0,
                "unresolved_exchange": 0,
                "disarmed_excluded": 0,
            }
            if is_display
            else None
        ),
    }
    publisher._pinned_receipt(data)
    return data


def _make_deterministic_clock_pair(
    generated_at_utc: datetime,
    scan_code_digest: str,
    *,
    observer_offset_sec: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return OS-independent paired same-timebase producer & observer clock dicts (exact int ns)."""
    boot_id = "00000000-0000-4000-8000-000000000001"
    timebase = f"linux-boottime:{boot_id}"
    gen_dt = generated_at_utc.astimezone(UTC)
    obs_dt = gen_dt + timedelta(seconds=observer_offset_sec)
    gen_iso = gen_dt.isoformat()
    obs_iso = obs_dt.isoformat()
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    gd = gen_dt - epoch
    od = obs_dt - epoch
    gen_wall_ns = ((gd.days * 86_400 + gd.seconds) * 1_000_000 + gd.microseconds) * 1_000
    obs_wall_ns = ((od.days * 86_400 + od.seconds) * 1_000_000 + od.microseconds) * 1_000
    base_boot_ns = 10_000_000_000
    scan_clock: dict[str, Any] = {
        "generated_at_utc": gen_iso,
        "scan_code_digest": scan_code_digest,
        "wall_utc": gen_iso,
        "wall_ns": gen_wall_ns,
        "boot_id": boot_id,
        "boottime_ns": base_boot_ns,
        "monotonic_ns": base_boot_ns,
        "clock_resolution_us": 1,
        "timebase_id": timebase,
        "relative_error_bound_us": None,
        "bound_provenance": None,
        "bound_measured_at_utc": None,
        "bound_valid_for_seconds": None,
        "bound_expires_at_utc": None,
        "host_clock_read": True,
    }
    obs_clock: dict[str, Any] = {
        "observer_id": "test_deterministic_observer",
        "wall_utc": obs_iso,
        "wall_ns": obs_wall_ns,
        "boot_id": boot_id,
        "boottime_ns": base_boot_ns + observer_offset_sec * 1_000_000_000,
        "monotonic_ns": base_boot_ns + observer_offset_sec * 1_000_000_000,
        "clock_resolution_us": 1,
        "timebase_id": timebase,
        "relative_error_bound_us": None,
        "bound_provenance": None,
        "bound_measured_at_utc": None,
        "bound_valid_for_seconds": None,
        "bound_expires_at_utc": None,
        "host_clock_read": True,
    }
    return scan_clock, obs_clock


def test_opt_in_local_bridge_audit_reads_content_free_receipts_without_leaks(
    tmp_path: Path,
) -> None:
    prod_root = tmp_path / "prod_sota_data"
    pack_dir = prod_root / "manifests" / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    # 1. Create valid tv_half_auto_audit.duckdb with planted secret symbols/ids
    audit_db = pack_dir / "tv_half_auto_audit.duckdb"
    con = duckdb.connect(str(audit_db))
    try:
        con.execute(
            "CREATE TABLE tv_staged_presets ("
            "alert_id VARCHAR, status VARCHAR, source VARCHAR, "
            "staged_at_utc VARCHAR, semi_auto_confirmed BOOLEAN, qty INTEGER)"
        )
        con.execute(
            "INSERT INTO tv_staged_presets VALUES (?, ?, ?, ?, ?, ?)",
            ["SECRET_ALERT_999", "ACTIVE_STAGED", "tv_bridge", "2026-12-08T15:00:00Z", False, 1],
        )
    finally:
        con.close()

    # 2. Write canonical publisher.py content-free receipt validated by _pinned_receipt
    pub_receipt = _make_canonical_pub_receipt(
        output="live_tv_alert_manifest.json",
        published="2026-12-08T15:01:00.000000+00:00",
        alerts=3,
        sup_dis=1,
    )
    (pack_dir / "live_tv_alert_manifest.json.receipt.json").write_text(
        json.dumps(pub_receipt), encoding="utf-8"
    )

    release = audit_status.ReleaseIdentity("c" * 64, None)
    now = datetime(2026, 12, 8, 15, 5, 0, tzinfo=UTC)
    roots = lambda: (prod_root, prod_root, prod_root)  # noqa: E731

    # Default production_bridge_audit_source() stays strictly UNAVAILABLE_UNAUTHORIZED
    default_res = audit_status.project_tv_bridge_audit_status(
        audit_status.production_bridge_audit_source(),
        release,
        production_roots=roots,
        now_utc=now,
    )
    assert default_res["ok"] is False
    assert default_res["unavailable_reason"] == "UNAVAILABLE_UNAUTHORIZED"

    def project() -> dict[str, Any]:
        result = audit_status.project_tv_bridge_audit_status(
            audit_status.opt_in_local_bridge_audit_source(),
            release,
            production_roots=roots,
            now_utc=now,
        )
        jsonschema.validate(result, json.loads(BRIDGE_SCHEMA_PATH.read_text(encoding="utf-8")))
        return result

    opt_res = project()
    assert opt_res["ok"] is True
    assert opt_res["source_class"] == "LOCAL_BRIDGE_AUDIT"
    assert opt_res["rows_total"] == 1
    assert opt_res["receipt_status"] == "PARTIAL"
    assert opt_res["receipt_status_reason"] == "PUBLICATION_ONLY"
    rc = opt_res["receipt_counts"]
    assert rc["publication_receipts_present"] == 1
    assert rc["publication_alerts_total"] == 3
    assert rc["publication_suppressed_total"] == 1
    assert rc["intake_table_present"] is False
    assert rc["intake_receipts_total"] == rc["intake_actionable_emitted_total"] == 0
    assert rc["intake_received_at_utc_max"] is None
    assert rc["intake_receipts_by_disposition"] == dict.fromkeys(
        ("ENTRY", "DIAGNOSTIC", "unset", "other"), 0
    )

    # Neither the old standalone file nor a table left in the audit database is evidence.
    intake_db = pack_dir / "tv_decision11_intake.duckdb"
    assert not intake_db.exists()
    for db in (intake_db, audit_db):
        with duckdb.connect(str(db)) as conn:
            conn.execute(
                "CREATE TABLE tv_intake_receipts (event_disposition VARCHAR, "
                "actionable_preset_emitted BOOLEAN, received_at_utc VARCHAR)"
            )
        assert project() == opt_res
        with duckdb.connect(str(db)) as conn:
            conn.execute(
                "INSERT INTO tv_intake_receipts VALUES ('ENTRY', TRUE, '2026-07-15T14:00:00Z')"
            )
        assert project() == opt_res
        if db == intake_db:
            intake_db.write_bytes(b"damaged intake")
            assert project() == opt_res

    receipt = pack_dir / "live_tv_alert_manifest.json.receipt.json"
    other = pack_dir / "live_meta_trend_manifest.json.receipt.json"
    other.write_bytes(b"{")
    mixed = project()
    assert mixed["receipt_status"] == "PARTIAL"
    assert mixed["receipt_status_reason"] == "RECEIPT_INVALID"
    assert mixed["receipt_counts"]["publication_receipts_present"] == 1
    receipt.unlink()
    broken = project()
    assert broken["receipt_status"] == "UNAVAILABLE"
    assert broken["receipt_status_reason"] == "RECEIPT_INVALID"
    assert broken["receipt_counts"]["publication_receipts_invalid"] == 1
    other.unlink()
    missing = project()
    assert missing["receipt_status"] == "UNAVAILABLE"
    assert missing["receipt_status_reason"] == "NO_RECEIPT_SOURCE"
    assert "receipt_counts" not in missing

    # Zero leakage of planted secrets, symbols, alert IDs, or file paths!
    wire = json.dumps(opt_res)
    for forbidden in ("SECRET_ALERT_999", str(prod_root)):
        assert forbidden not in wire


# ---------------------------------------------------------------------------
# 5. Wave 2.5: nautilus_trader 2.0.0rc10 + Chronos-3 v3.0.0 Watch + risk.py SHA
# ---------------------------------------------------------------------------


def test_nautilus_2_0_0rc10_vpin_chronos3_watch_and_immutable_risk_sha() -> None:
    assert nautilus_trader.__version__ == "2.0.0rc11"
    from nautilus_trader.indicators import Vpin

    vpin = Vpin(bucket_volume=100.0, window=4)
    for _ in range(5):
        vpin.update_raw(70.0, 30.0)
    assert vpin.initialized is True
    assert 0.0 <= float(vpin.value) <= 1.0

    sota = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    l12 = sota["earned_trigger_frontier_l11_to_l15"]["L12"]
    chronos = next(
        c for c in l12["candidates"] if c["slug"] == "amazon-science/chronos-forecasting"
    )
    assert chronos["alias"] == "Chronos-3 (v3.0.0)"
    assert chronos["status"] == "earned_trigger_watch"
    assert "chronos" not in (REPO_ROOT / "uv.lock").read_text(encoding="utf-8").lower()

    risk_sha = hashlib.sha256((REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
    assert risk_sha == "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def test_shared_ranking_gate_enforced_across_openbb_radar_and_paper_farm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disarmed symbol in grand_market_ranking is enforced across openbb, radar, and paper_farm."""
    from tier0_sota.live import paper_farm
    from tier0_sota.openbb_backend import main as openbb_main
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1
    from tier0_sota.terminal.radar import build_linked_radar_rows

    code_digest, reason = verify_release_code_digest()
    assert reason is None and code_digest is not None
    now = datetime(2026, 12, 8, 15, 10, 0, tzinfo=UTC)
    clock = capture_scan_clock_evidence(
        generated_at_utc=now.isoformat(),
        scan_code_digest=code_digest,
    )
    ranking_doc: dict[str, Any] = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "disarmed_symbols": ["BANNED_SYM"],
        "top_candidates": [
            {
                "symbol": "BANNED_SYM",
                "side": "LONG",
                "grand_rank": 1,
                "grand_rank_score": 95.0,
                "last_price": 50.0,
                "extreme_mover_eligible": True,
            },
            {
                "symbol": "CLEAN_SYM",
                "side": "LONG",
                "grand_rank": 2,
                "grand_rank_score": 90.0,
                "last_price": 100.0,
                "extreme_mover_eligible": True,
            },
        ],
    }

    # 1. openbb_backend/main.py
    (tmp_path / "grand_market_ranking_manifest.json").write_text(
        json.dumps(ranking_doc), encoding="utf-8"
    )
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", tmp_path)
    ob_rows = {r["symbol"]: r for r in openbb_main._build_live_after_alert_rank_rows()}
    assert ob_rows["BANNED_SYM"]["shared_gate_disarmed"] is True
    assert ob_rows["BANNED_SYM"]["shared_gate_eligible"] is False
    _assert_no_grade_claims(ob_rows["BANNED_SYM"])

    # 2. terminal/radar.py
    manifest = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="wave2-gate-test",
        focused_symbol="CLEAN_SYM",
        symbol_focus_bus=SymbolFocusBus(
            focused_symbol="CLEAN_SYM",
            available_symbols=("CLEAN_SYM", "BANNED_SYM"),
        ),
    )
    radar_doc = build_linked_radar_rows(
        manifest=manifest,
        manifest_dir=tmp_path,
        ranking_manifest=ranking_doc,
    )
    assert "shared_ranking_gate" in radar_doc
    radar_by_sym = {r["symbol"]: r for r in radar_doc["rows"]}
    assert radar_by_sym["BANNED_SYM"]["shared_gate_disarmed"] is True
    assert radar_by_sym["BANNED_SYM"]["disarmed"] is True
    assert radar_by_sym["BANNED_SYM"]["shared_gate_eligible"] is False

    # 3. paper_farm.py
    movers_doc: dict[str, Any] = {
        "schema_version": "tier0.live-whole-market-movers.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [],
        "grand_market_ranking": ranking_doc,
    }
    pf_rows = paper_farm._paper_scanner_rows(movers_doc, calibration={})
    assert pf_rows["BANNED_SYM"]["shared_gate_disarmed"] is True
    assert pf_rows["BANNED_SYM"]["extreme_mover_eligible"] is False


# ---------------------------------------------------------------------------
# 6. Round-1 Opposite-Family Adversarial Regression Suite (P1-1..P1-7, P2-1..P2-4)
# ---------------------------------------------------------------------------


def test_codex_r1_sip_pre_alert_isolation_truncated_eod_session_cap_and_hs_precision() -> None:
    """Covers P1-1, P1-2, P1-3, and P2-1 Codex Round-1 SIP grader regressions."""
    alert_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)
    alert = SipAlertEvent(
        case_id="no_leak",
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        entry_price=Decimal("100.00"),
        side="LONG",
    )
    fwd_bars = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=alert_ts + timedelta(minutes=1),
            open=Decimal("100.00"),
            high=Decimal("100.20"),
            low=Decimal("99.90"),
            close=Decimal("100.10"),
        ),
        SipBar(
            symbol="NVDA",
            bar_ts_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
            open=Decimal("100.10"),
            high=Decimal("100.15"),
            low=Decimal("100.05"),
            close=Decimal("100.10"),
        ),
    ]
    pre_bar_with_spread = SipBar(
        symbol="NVDA",
        bar_ts_utc=alert_ts - timedelta(minutes=1),
        open=Decimal("99.50"),
        high=Decimal("100.00"),
        low=Decimal("99.40"),
        close=Decimal("99.90"),
        spread_bps=Decimal("20.0"),
    )
    o_base, _ = grade_sip_forward_outcomes([alert], fwd_bars, mode="prospective_paper")
    o_with_pre, _ = grade_sip_forward_outcomes(
        [alert], [pre_bar_with_spread, *fwd_bars], mode="prospective_paper"
    )
    # P1-1: Pre-alert bar spread MUST NOT alter forward returns, TCA, or Huang-Stoll!
    assert o_base[0].counterfactual_net_return_bps == o_with_pre[0].counterfactual_net_return_bps
    assert o_with_pre[0].tca_shortfall_bps is None
    assert o_with_pre[0].effective_spread_bps is None

    # P1-2: Truncated feed stopping at 10:01 ET MUST NOT grade as EOD_CLOSE!
    o_trunc, _ = grade_sip_forward_outcomes([alert], [fwd_bars[0]], mode="prospective_paper")
    assert o_trunc[0].eod_shortfall is True
    assert o_trunc[0].fwd_eod_bps is None
    assert o_trunc[0].counterfactual_exit_reason == "TRUNCATED_INCOMPLETE"
    assert o_trunc[0].counterfactual_net_return_bps is None
    assert o_trunc[0].rule612_survival is None

    # P1-3: PRE_MARKET session uses 1.50% initial cap ($98.50 on $100) -> $98.25 low stops out!
    pm_alert = SipAlertEvent(
        case_id="pm_cap",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 12, 8, 13, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100.00"),
        side="LONG",
        session="PRE_MARKET",
    )
    pm_bar = SipBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 12, 8, 13, 1, 0, tzinfo=UTC),
        open=Decimal("99.50"),
        high=Decimal("99.60"),
        low=Decimal("98.25"),
        close=Decimal("99.00"),
    )
    o_pm, _ = grade_sip_forward_outcomes([pm_alert], [pm_bar], mode="prospective_paper")
    assert o_pm[0].rule612_initial_stop == Decimal("98.50")
    assert o_pm[0].rule612_stopped_out is True
    assert o_pm[0].counterfactual_exit_reason == "RULE_612_STOP"

    # P2-1: Exact Huang-Stoll identity holds even for 28+ digit Decimal spreads!
    exact_spread = Decimal("6.123456789123456789123456789")
    hs = compute_huang_stoll_decomposition(
        entry_price=Decimal("100"),
        post_mid_price=Decimal("101.234567"),
        entry_spread_bps=exact_spread,
        side="LONG",
    )
    from decimal import localcontext

    with localcontext() as ctx:
        ctx.prec = 80
        assert hs.realized_spread_bps + hs.price_impact_bps == hs.effective_spread_bps


def test_codex_r1_manifest_temporal_maturity_sell_side_and_629b_single_use_and_audit_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers P1-6, P1-7, P2-3, and P2-4 Codex Round-1 manifest/629B/audit regressions."""
    from tier0_sota.openbb_backend import main as openbb_main

    # P1-6: September prewall manifest MUST ignore December outcomes & NO_BARS outcomes!
    dec_alert_ts = datetime(2026, 12, 8, 14, 0, 0, tzinfo=UTC)
    dec_outcomes, _ = grade_sip_forward_outcomes(
        [
            SipAlertEvent(
                case_id="dec_win",
                symbol="NVDA",
                alert_ts_utc=dec_alert_ts,
                entry_price=Decimal("100"),
                side="LONG",
            )
        ],
        [
            SipBar(
                symbol="NVDA",
                bar_ts_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
                close=Decimal("105"),
            )
        ],
        mode="prospective_paper",
    )
    prewall_nobars, _ = grade_sip_forward_outcomes(
        [
            SipAlertEvent(
                case_id=f"sep_nobar_{i}",
                symbol="NVDA",
                alert_ts_utc=datetime(2026, 9, 15, 14, 0, 0, tzinfo=UTC),
                entry_price=Decimal("100"),
                side="LONG",
            )
            for i in range(4)
        ],
        [],
        mode="prewall_pit",
    )
    m_pre = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        mature_outcomes=(*dec_outcomes, *prewall_nobars),
        mode="prewall_pit",
        now_utc=datetime(2026, 9, 15, 21, 0, 0, tzinfo=UTC),
    )
    assert m_pre.summary.mature_alert_total == 0
    _assert_no_grade_claims(m_pre.summary.model_dump())

    # P2-3: watched.sqlite3 SELL alert preserves SHORT MTM even when rank side is LONG!
    w_db = tmp_path / "watched.sqlite3"
    con = sqlite3.connect(str(w_db))
    try:
        con.execute(
            "CREATE TABLE alerts (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
            "identity TEXT UNIQUE NOT NULL, "
            "emitted TEXT NOT NULL, feed TEXT NOT NULL, pool TEXT NOT NULL, payload TEXT NOT NULL)"
        )
        con.execute(
            "INSERT INTO alerts (identity, emitted, feed, pool, payload) VALUES (?, ?, ?, ?, ?)",
            (
                json.dumps(
                    [
                        f"{'a' * 64}@2026-12-08T15:00:00+00:00",
                        "alpaca_sip",
                        "pool1",
                        "NVDA",
                        "SHORT_REV",
                    ]
                ),
                "2026-12-08T15:00:00+00:00",
                "alpaca_sip",
                "pool1",
                json.dumps({"symbol": "NVDA", "side": "SELL", "entry_price": "100.00"}),
            ),
        )
        con.commit()
    finally:
        con.close()
    w_alerts = load_watched_sqlite_alerts(w_db)
    assert w_alerts[0].side == "SHORT"
    m_mtm = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"rows": [{"symbol": "NVDA", "side": "LONG", "last_price": 98.0}]},
        watched_alerts=w_alerts,
        latest_prices={"NVDA": Decimal("98.00")},
        mode="prospective_paper",
        now_utc=datetime(2026, 12, 8, 15, 5, 0, tzinfo=UTC),
    )
    nvda_row = next(r for r in m_mtm.rows if r.symbol == "NVDA")
    assert nvda_row.open_alert_side == "SHORT"
    assert nvda_row.open_alert_mtm_bps == Decimal("200")

    # P1-7: 629B preview_token is single-use, mode-bound, and explicit dry_run is mandatory!
    tv_pack = tmp_path / "tv_sota_pack"
    tv_pack.mkdir(parents=True, exist_ok=True)
    aid = _stage_629b(tv_pack / "staged_tv_presets.json", monkeypatch)
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", tv_pack)
    openbb_main._FINOS_629B_PREVIEW_CACHE.clear()
    openbb_main._FINOS_629B_LATEST_PREVIEW_BY_ALERT.clear()
    openbb_main._FINOS_629B_SUBMIT_RECEIPTS.clear()
    import tier0_sota.live.execution as exec_mod

    monkeypatch.setattr(
        exec_mod,
        "submit_confirmed_tv_preset_paper",
        lambda *_a, **_kw: {"ok": True, "paper_only": True},
    )
    client = TestClient(openbb_main.app)
    prev = client.post(
        "/tier0/629b-paper-order/preview",
        json={
            "alert_id": aid,
            "qty": 1,
            "target_account": "ALPACA_PA1",
            "dry_run": True,
        },
    ).json()
    tok = prev["preview_token"]
    # Omitted dry_run rejected (400)
    assert (
        client.post(
            "/tier0/629b-paper-order/submit",
            json={
                "alert_id": aid,
                "qty": 1,
                "target_account": "ALPACA_PA1",
                "preview_token": tok,
                "confirm_paper_only": True,
                "human_confirm_phrase": "CONFIRM PAPER ORDER",
            },
        ).status_code
        == 400
    )
    # Mode mismatch dry_run=False against dry_run=True token rejected (409)
    assert (
        client.post(
            "/tier0/629b-paper-order/submit",
            json={
                "alert_id": aid,
                "qty": 1,
                "target_account": "ALPACA_PA1",
                "preview_token": tok,
                "confirm_paper_only": True,
                "human_confirm_phrase": "CONFIRM PAPER ORDER",
                "dry_run": False,
            },
        ).status_code
        == 409
    )
    # Valid single-use submit succeeds (200)
    assert (
        client.post(
            "/tier0/629b-paper-order/submit",
            json={
                "alert_id": aid,
                "qty": 1,
                "target_account": "ALPACA_PA1",
                "preview_token": tok,
                "confirm_paper_only": True,
                "human_confirm_phrase": "CONFIRM PAPER ORDER",
                "dry_run": True,
            },
        ).status_code
        == 200
    )
    # Replay of same token MUST fail (409)!
    assert (
        client.post(
            "/tier0/629b-paper-order/submit",
            json={
                "alert_id": aid,
                "qty": 1,
                "target_account": "ALPACA_PA1",
                "preview_token": tok,
                "confirm_paper_only": True,
                "human_confirm_phrase": "CONFIRM PAPER ORDER",
                "dry_run": True,
            },
        ).status_code
        == 409
    )

    # P2-4: PermissionError inside receipt probe MUST NOT escape project_tv_bridge_audit_status!
    prod_root = tmp_path / "perm_prod"
    pack_dir = prod_root / "manifests" / "tv_sota_pack"
    pack_dir.mkdir(parents=True)
    dbp = pack_dir / "tv_half_auto_audit.duckdb"
    dcon = duckdb.connect(str(dbp))
    try:
        dcon.execute(
            "CREATE TABLE tv_staged_presets (alert_id VARCHAR, status VARCHAR, source VARCHAR, "
            "staged_at_utc VARCHAR, semi_auto_confirmed BOOLEAN, qty INTEGER)"
        )
    finally:
        dcon.close()
    monkeypatch.setattr(
        audit_status,
        "_read_content_free_receipts",
        lambda **_kw: (_ for _ in ()).throw(PermissionError("secret/path/denied")),
    )
    res = audit_status.project_tv_bridge_audit_status(
        audit_status.opt_in_local_bridge_audit_source(),
        audit_status.ReleaseIdentity("d" * 64, None),
        production_roots=lambda: (prod_root, prod_root, prod_root),
        now_utc=datetime(2026, 12, 8, 15, 5, 0, tzinfo=UTC),
    )
    assert res["ok"] is True
    assert res["receipt_status"] == "UNAVAILABLE"
    assert res["receipt_status_reason"] == "RECEIPT_INVALID"
    assert "secret/path/denied" not in json.dumps(res)


def test_codex_r2_regression_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Covers Codex Round-2 P1-1..P1-5 and P2-1..P2-2 edge cases."""
    from tier0_sota.live import paper_farm
    from tier0_sota.live.sip_outcome_grader import (
        SipForwardOutcome,
        simulate_counterfactual_rule612_exit,
    )
    from tier0_sota.openbb_backend import main as openbb_main

    # R2 P2-1: Direct call to simulate_counterfactual_rule612_exit clamps 17:00 ET bar!
    alert_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)
    al = SipAlertEvent(
        case_id="direct_clamp",
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        entry_price=Decimal("100"),
        side="LONG",
    )
    after_hours_bar = SipBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 12, 8, 22, 0, 0, tzinfo=UTC),  # 17:00 EST (> 16:00 ET!)
        close=Decimal("105"),
    )
    res_ah = simulate_counterfactual_rule612_exit(alert=al, causal_bars=[after_hours_bar])
    assert res_ah.exit_reason == "NO_BARS"

    # R2 P1-4: Missing exit_ts, future MFE bar, and future watched alerts are excluded!
    missing_ts_outcomes = [
        SipForwardOutcome(
            case_id=f"no_ts_{i}",
            symbol="NVDA",
            alert_ts_utc=alert_ts,
            rth_close_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
            side="LONG",
            entry_price=Decimal("100"),
            right_censored=False,
            counterfactual_exit_reason="EOD_CLOSE",
            counterfactual_exit_ts_utc=None,
            counterfactual_net_return_bps=Decimal("200"),
            rule612_survival=True,
        )
        for i in range(5)
    ]
    future_mfe_outcome = SipForwardOutcome(
        case_id="future_mfe",
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        rth_close_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
        side="LONG",
        entry_price=Decimal("100"),
        right_censored=False,
        mfe_bps=Decimal("2500"),
        time_to_mfe_sec=Decimal("600"),  # +10m > manifest +2m!
        counterfactual_exit_reason="RULE_612_STOP",
        counterfactual_exit_ts_utc=alert_ts + timedelta(minutes=1),
        counterfactual_net_return_bps=Decimal("-200"),
        rule612_survival=False,
    )
    m_causal = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        mature_outcomes=(*missing_ts_outcomes, future_mfe_outcome),
        mode="prospective_paper",
        now_utc=alert_ts + timedelta(minutes=2),
    )
    assert m_causal.summary.mature_alert_total == 0
    _assert_no_grade_claims(m_causal.summary.model_dump())

    # R2 P1-2: Spoofed paper_disarm_bypass_reasons in raw movers JSON is stripped!
    movers_spoof: dict[str, Any] = {
        "schema_version": "tier0.live-whole-market-movers.v1",
        "generated_at_utc": alert_ts.isoformat(),
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [
            {
                "symbol": "SPOOF",
                "last_price": 50.0,
                "extreme_mover_eligible": True,
                "paper_disarm_bypass_reasons": ["FAKE_BYPASS"],
            }
        ],
        "grand_market_ranking": {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": alert_ts.isoformat(),
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "disarmed_symbols": ["SPOOF"],
            "top_candidates": [
                {
                    "symbol": "SPOOF",
                    "last_price": 50.0,
                    "extreme_mover_eligible": True,
                }
            ],
        },
    }
    pf_spoof = paper_farm._paper_scanner_rows(movers_spoof, calibration={})
    assert pf_spoof["SPOOF"]["extreme_mover_eligible"] is False
    assert "paper_disarm_bypass_reasons" not in pf_spoof["SPOOF"]

    # R2 P1-3 & P2-2: OpenBB clears stale eligibility on missing scan (fresh <=180s cache).
    cached_manifest = {
        "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
        "generated_at_utc": (datetime.now(UTC) - timedelta(seconds=10)).isoformat(),
        "mode": "prospective_paper",
        "rows": [
            {
                "symbol": "NVDA",
                "shared_gate_eligible": True,
                "shared_gate_entry_authorized_long": True,
                "shared_gate_entry_authorized_short": False,
            }
        ],
    }
    (tmp_path / "after_alert_performance_live_rank_manifest.json").write_text(
        json.dumps(cached_manifest), encoding="utf-8"
    )
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", tmp_path / "tv_sota_pack")
    rows_no_rank = openbb_main._build_live_after_alert_rank_rows()
    assert rows_no_rank[0]["shared_gate_eligible"] is False
    assert rows_no_rank[0]["shared_gate_entry_authorized_long"] is False

    client = TestClient(openbb_main.app)
    assert (
        client.post(
            "/tier0/629b-paper-order/preview",
            json={"alert_id": "any", "qty": 1, "target_account": "ALPACA_PA1"},
        ).status_code
        == 400
    )


def test_codex_r3_regression_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Covers Codex Round-3 P1-1, P1-2, P1-4, P1-5 and P2-1, P2-2."""
    from tier0_sota.live.execution import submit_confirmed_tv_preset_paper
    from tier0_sota.live.sip_outcome_grader import (
        SipForwardOutcome,
        simulate_counterfactual_rule612_exit,
    )
    from tier0_sota.openbb_backend import main as openbb_main

    alert_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)

    # R3 P2-1: Explicit late rth_close_utc capped at 16:00 ET & foreign symbol bar ignored!
    al = SipAlertEvent(
        case_id="r3_clamp",
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        entry_price=Decimal("100"),
        side="LONG",
    )
    foreign_bar = SipBar(
        symbol="AMD",
        bar_ts_utc=alert_ts + timedelta(minutes=1),
        open=Decimal("50"),
        high=Decimal("50"),
        low=Decimal("50"),
        close=Decimal("50"),
    )
    late_bar = SipBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 12, 8, 22, 0, 0, tzinfo=UTC),
        close=Decimal("105"),
    )
    res = simulate_counterfactual_rule612_exit(
        alert=al,
        causal_bars=[foreign_bar, late_bar],
        rth_close_utc=datetime(2026, 12, 8, 22, 0, 0, tzinfo=UTC),
    )
    assert res.exit_reason == "NO_BARS"

    # R3 P1-4: Malformed/missing/holdout open alerts & half-life without MFE ts excluded!
    bad_hl = SipForwardOutcome(
        case_id="bad_hl",
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        rth_close_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
        side="LONG",
        entry_price=Decimal("100"),
        right_censored=False,
        alpha_half_life_sec=Decimal("600"),
        time_to_mfe_sec=None,
        counterfactual_exit_reason="RULE_612_STOP",
        counterfactual_exit_ts_utc=alert_ts + timedelta(seconds=30),
        counterfactual_net_return_bps=Decimal("-200"),
        rule612_survival=False,
    )
    m_bad = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        mature_outcomes=[bad_hl],
        open_alerts_by_symbol={
            "NO_TS": {"entry_price": "100"},
            "BAD_TS": {"alert_ts_utc": "not-a-date", "entry_price": "100"},
            "HOLDOUT": {"alert_ts_utc": "2026-10-05T15:00:00Z", "entry_price": "100"},
            "CONFLICT": {
                "alert_ts_utc": "2026-12-08T15:00:00Z",
                "emitted_utc": "2026-12-08T16:00:00Z",
                "entry_price": "100",
            },
        },
        latest_prices={"NO_TS": "110", "BAD_TS": "110", "HOLDOUT": "110", "CONFLICT": "110"},
        mode="prospective_paper",
        now_utc=alert_ts + timedelta(minutes=1),
    )
    assert m_bad.summary.mature_alert_total == 0
    assert m_bad.summary.open_alert_count == 0

    # R3 P2-2: Fractional qty rejected (400) on preview & submit!
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", tmp_path / "tv_sota_pack")
    client = TestClient(openbb_main.app)
    for bad_qty in (1.5, "1.9", True, 0, -2):
        assert (
            client.post(
                "/tier0/629b-paper-order/preview",
                json={
                    "alert_id": "any",
                    "qty": bad_qty,
                    "target_account": "ALPACA_PA1",
                    "dry_run": True,
                },
            ).status_code
            == 400
        )

    # R3 P1-5: submit_confirmed_tv_preset_paper rejects mismatched expected_preset_sha256!
    pack = tmp_path / "tv_sota_pack"
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "toctou_001",
                        "symbol": "NVDA",
                        "side": "BUY",
                        "session": "RTH",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "trigger_price": 100.0,
                        "stop_price": 98.5,
                        "qty": 1,
                        "semi_auto_confirmed": False,
                        "paper_only": True,
                        "live_execution_enabled": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    import tier0_sota.live.execution as exec_mod

    monkeypatch.setattr(exec_mod, "verify_paper_environment", lambda: None)
    with pytest.raises(PermissionError, match="preset_sha256 mismatch"):
        submit_confirmed_tv_preset_paper(
            tmp_path,
            alert_id="toctou_001",
            qty=1,
            dry_run=True,
            target_account="ALPACA_PA1",
            expected_preset_sha256="0" * 64,
        )


def test_codex_r4_final_micro_p1_regressions(tmp_path: Path) -> None:
    """Covers Codex Round-4 P1-1 (radar), P1-2 (paper_farm), and P1-4 (+00:60 & negative dur)."""
    from tier0_sota.live import paper_farm
    from tier0_sota.live.sip_outcome_grader import SipForwardOutcome

    alert_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)

    # R4 P1-4: Malformed timezone offset +00:60 & negative time_to_mfe_sec=-540 rejected!
    neg_dur_outcomes = [
        SipForwardOutcome(
            case_id=f"neg_mfe_{i}",
            symbol="NVDA",
            alert_ts_utc=alert_ts,
            rth_close_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
            side="LONG",
            entry_price=Decimal("100"),
            right_censored=False,
            time_to_mfe_sec=Decimal("-540"),
            alpha_half_life_sec=Decimal("600"),
            counterfactual_exit_reason="RULE_612_STOP",
            counterfactual_exit_ts_utc=alert_ts + timedelta(seconds=30),
            counterfactual_net_return_bps=Decimal("-200"),
            rule612_survival=False,
        )
        for i in range(5)
    ]
    m = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        mature_outcomes=neg_dur_outcomes,
        open_alerts_by_symbol={
            "BAD_OFF": {"alert_ts_utc": "2026-12-08T15:30:00+00:60", "entry_price": "100"}
        },
        latest_prices={"BAD_OFF": "110"},
        mode="prospective_paper",
        now_utc=alert_ts + timedelta(minutes=1),
    )
    assert m.summary.mature_alert_total == 0
    assert m.summary.open_alert_count == 0
    _assert_no_grade_claims(m.summary.model_dump())

    # R4 P1-2: fast_snapshot_top_movers-only candidate blocked when governed scan fails clock!
    movers_unverified: dict[str, Any] = {
        "schema_version": "tier0.live-whole-market-movers.v1",
        "generated_at_utc": alert_ts.isoformat(),
        "scan_code_digest": "a" * 64,
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [],
        "fast_snapshot_top_movers": [{"symbol": "FAST1", "last_price": 50.0}],
        "grand_market_ranking": {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": alert_ts.isoformat(),
            "scan_code_digest": "a" * 64,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "top_candidates": [],
        },
    }
    pf_rows = paper_farm._paper_scanner_rows(movers_unverified, calibration={})
    assert pf_rows["FAST1"]["shared_ranking_gate_blocked"] is True
    assert pf_rows["FAST1"]["extreme_mover_eligible"] is False


def test_codex_r5_final_edge_regressions(tmp_path: Path) -> None:
    """Covers Codex Round-5 P1-1, P1-2, P1-3, P2-1, and P2-2."""
    from tier0_sota.live import paper_farm
    from tier0_sota.live.sip_outcome_grader import SipForwardOutcome
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1
    from tier0_sota.terminal.radar import build_linked_radar_rows

    code_digest, reason = verify_release_code_digest()
    assert reason is None and code_digest is not None
    now = datetime.now(UTC)
    clock = capture_scan_clock_evidence(
        generated_at_utc=now.isoformat(),
        scan_code_digest=code_digest,
    )

    # R5 P2-2: 60.0000009s > 60s boundary & 1E12 huge Decimal (no OverflowError!)
    t0 = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)
    for bad_dur in (Decimal("60.0000009"), Decimal("1E12")):
        bad_out = SipForwardOutcome(
            case_id="dur_edge",
            symbol="NVDA",
            alert_ts_utc=t0,
            rth_close_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
            side="LONG",
            entry_price=Decimal("100"),
            right_censored=False,
            time_to_mfe_sec=bad_dur,
            counterfactual_exit_reason="RULE_612_STOP",
            counterfactual_exit_ts_utc=t0 + timedelta(seconds=30),
            counterfactual_net_return_bps=Decimal("-200"),
            rule612_survival=False,
        )
        m = build_after_alert_performance_live_rank_manifest(
            ranking_doc={},
            mature_outcomes=[bad_out],
            mode="prospective_paper",
            now_utc=t0 + timedelta(seconds=60),
        )
        assert m.summary.mature_alert_total == 0

    # R5 P1-3: Outer governed scan missing embedded grand_market_ranking fails closed!
    outer_only_doc: dict[str, Any] = {
        "schema_version": "tier0.live-whole-market-movers.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "OUTER1", "last_price": 50.0, "extreme_mover_eligible": True}],
    }
    pf_outer = paper_farm._paper_scanner_rows(outer_only_doc, calibration={})
    assert pf_outer["OUTER1"]["shared_ranking_gate_blocked"] is True
    assert pf_outer["OUTER1"]["extreme_mover_eligible"] is False

    # R5 P1-1 & P2-1: Radar detects mismatched standalone scan on disk & paper_only=1 != True!
    embedded = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "rows": [
            {"symbol": "AMD", "grand_rank": 1, "extreme_mover_eligible": True, "eligible": True}
        ],
    }
    movers_disk = {
        "schema_version": "tier0.live-whole-market-movers.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "paper_only": True,
        "live_execution_enabled": False,
        "entries": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": True}],
        "grand_market_ranking": embedded,
    }
    divergent_standalone = {
        **embedded,
        "generated_at_utc": (now + timedelta(seconds=1)).isoformat(),
        "disarmed_symbols": ["AMD"],
    }
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(movers_disk), encoding="utf-8"
    )
    (tmp_path / "grand_market_ranking_manifest.json").write_text(
        json.dumps(divergent_standalone), encoding="utf-8"
    )
    tm = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r5-radar-test",
        focused_symbol="AMD",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="AMD", available_symbols=("AMD",)),
    )
    radar_res = build_linked_radar_rows(
        manifest=tm,
        manifest_dir=tmp_path,
        ranking_manifest=embedded,
    )
    amd_row = next(r for r in radar_res["rows"] if r["symbol"] == "AMD")
    assert amd_row["eligible"] is False
    assert amd_row["shared_gate_eligible"] is False


def test_codex_r6_final_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Covers Codex Round-6 P1-1..P1-3 and P2-1..P2-3 with OS-independent clock pair."""
    from tier0_sota.live import paper_farm
    from tier0_sota.live import ranking_contract as rc_mod
    from tier0_sota.live.ranking_contract import WHOLE_MARKET_MOVERS_SCHEMA
    from tier0_sota.live.sip_outcome_grader import SipForwardOutcome
    from tier0_sota.terminal import radar as radar_mod
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1
    from tier0_sota.terminal.radar import build_linked_radar_rows

    code_digest, reason = verify_release_code_digest()
    assert reason is None and code_digest is not None
    now = datetime.now(UTC) - timedelta(seconds=10)
    clock, det_obs = _make_deterministic_clock_pair(now, code_digest)
    monkeypatch.setattr(rc_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)
    monkeypatch.setattr(radar_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)

    # R6 P2-1: Combined MFE + half-life Decimal("60") + Decimal("1E-30") > 60s MUST be rejected!
    t0 = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)
    comb_out = SipForwardOutcome(
        case_id="comb_eps",
        symbol="NVDA",
        alert_ts_utc=t0,
        rth_close_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
        side="LONG",
        entry_price=Decimal("100"),
        right_censored=False,
        time_to_mfe_sec=Decimal("60"),
        alpha_half_life_sec=Decimal("1E-30"),
        counterfactual_exit_reason="RULE_612_STOP",
        counterfactual_exit_ts_utc=t0 + timedelta(seconds=30),
        counterfactual_net_return_bps=Decimal("-200"),
        rule612_survival=False,
    )
    m_comb = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        mature_outcomes=[comb_out],
        mode="prospective_paper",
        now_utc=t0 + timedelta(seconds=60),
    )
    assert m_comb.summary.mature_alert_total == 0

    # R6 P1-2 + R7 P2-7: Full canonical ranking fixture + positive eligibility control!
    base_rank = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "disarmed_symbols": [],
        "disarmed_candidates": [],
        "top_candidates": [{"symbol": "FAST1", "last_price": 50.0, "extreme_mover_eligible": True}],
    }
    good_doc: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "FAST1", "last_price": 50.0, "extreme_mover_eligible": True}],
        "fast_snapshot_top_movers": [
            {"symbol": "FAST1", "last_price": 50.0, "extreme_mover_eligible": True}
        ],
        "grand_market_ranking": base_rank,
    }
    pf_ok = paper_farm._paper_scanner_rows(good_doc, calibration={})
    assert pf_ok["FAST1"]["shared_ranking_gate_source_available"] is True
    assert pf_ok["FAST1"]["extreme_mover_eligible"] is True

    # Malformed entries ({}, False, "bad", 123) fail closed without TypeError or masking!
    for bad_entries in ({}, False, "bad", 123):
        bad_doc: dict[str, Any] = {
            **good_doc,
            "entries": bad_entries,
        }
        pf_bad = paper_farm._paper_scanner_rows(bad_doc, calibration={})
        assert pf_bad["FAST1"]["extreme_mover_eligible"] is False
        assert pf_bad["FAST1"]["shared_ranking_gate_blocked"] is True
        assert pf_bad["FAST1"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # R6 P1-3: Unstamped outer doc + stamped embedded ranking with invalid schema fails closed!
    bad_schema_doc: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 100.0, "extreme_mover_eligible": True}],
        "grand_market_ranking": {
            "schema_version": "invalid.schema.v0",
            "scan_code_digest": code_digest,
            "scan_clock_evidence": clock,
        },
    }
    pf_bad_sch = paper_farm._paper_scanner_rows(bad_schema_doc, calibration={})
    assert pf_bad_sch["NVDA"]["shared_ranking_gate_blocked"] is True
    assert pf_bad_sch["NVDA"]["extreme_mover_eligible"] is False
    assert pf_bad_sch["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # R6 P1-1 & R7 P2-7: Full canonical radar fixture + positive control before corruption!
    valid_embedded = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "disarmed_symbols": [],
        "disarmed_candidates": [],
        "top_candidates": [
            {"symbol": "AMD", "grand_rank": 1, "extreme_mover_eligible": True, "eligible": True}
        ],
    }
    valid_movers = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "paper_only": True,
        "live_execution_enabled": False,
        "entries": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": True}],
        "grand_market_ranking": valid_embedded,
    }
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(valid_movers), encoding="utf-8"
    )
    (tmp_path / "grand_market_ranking_manifest.json").write_text(
        json.dumps(valid_embedded), encoding="utf-8"
    )
    tm = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r6-radar-test",
        ranking_status="CURRENT",
        focused_symbol="AMD",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="AMD", available_symbols=("AMD",)),
    )
    r_ok = build_linked_radar_rows(
        manifest=tm, manifest_dir=tmp_path, ranking_manifest=valid_embedded
    )
    amd_ok = next(r for r in r_ok["rows"] if r["symbol"] == "AMD")
    assert amd_ok["eligible"] is True
    assert amd_ok["shared_gate_eligible"] is True
    assert r_ok["shared_ranking_gate"]["ranking_status"] == "CURRENT"

    for bad_content in ("{truncated", "null", "[]"):
        (tmp_path / "grand_market_ranking_manifest.json").write_text(bad_content, encoding="utf-8")
        r_bad = build_linked_radar_rows(
            manifest=tm, manifest_dir=tmp_path, ranking_manifest=valid_embedded
        )
        amd_b = next(r for r in r_bad["rows"] if r["symbol"] == "AMD")
        assert amd_b["eligible"] is False
        assert amd_b["shared_gate_eligible"] is False
        assert r_bad["shared_ranking_gate"]["source_reason"] == "UNAVAILABLE_INVALID"
        assert r_bad["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID"

    # Matching standalone on disk vs mistyped paper_only=1 caller snapshot -> UNAVAILABLE_INVALID!
    (tmp_path / "grand_market_ranking_manifest.json").write_text(
        json.dumps(valid_embedded), encoding="utf-8"
    )
    mistyped_caller = {**valid_embedded, "paper_only": 1}
    r_mis = build_linked_radar_rows(
        manifest=tm, manifest_dir=tmp_path, ranking_manifest=mistyped_caller
    )
    amd_m = next(r for r in r_mis["rows"] if r["symbol"] == "AMD")
    assert amd_m["eligible"] is False
    assert r_mis["shared_ranking_gate"]["source_reason"] == "UNAVAILABLE_INVALID"
    assert r_mis["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID"


def test_codex_r7_all_p1_and_p2_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    """Regression suite locking all Codex Round-7 P1 (1-5) and P2 (1-6) fixes."""
    from fastapi import HTTPException

    from tier0_sota.live import after_alert_manifest as aam_mod
    from tier0_sota.live import paper_farm
    from tier0_sota.live import ranking_contract as rc_mod
    from tier0_sota.live.ranking_contract import (
        RISK_KERNEL_SHA256,
        WHOLE_MARKET_MOVERS_SCHEMA,
        capture_observer_clock_evidence,
        verify_release_code_digest,
    )
    from tier0_sota.live.sip_outcome_grader import (
        SipAlertEvent,
        SipBar,
        SipForwardOutcome,
        simulate_counterfactual_rule612_exit,
    )
    from tier0_sota.openbb_backend import main as openbb_main
    from tier0_sota.provenance import DuckLakeSnapshotLedger
    from tier0_sota.terminal import radar as radar_mod
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1
    from tier0_sota.terminal.radar import build_linked_radar_rows
    from tier0_sota.tv import audit_status

    code_digest, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest is not None
    now = datetime.now(UTC) - timedelta(seconds=10)
    clock, det_obs = _make_deterministic_clock_pair(now, code_digest)
    monkeypatch.setattr(rc_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)
    monkeypatch.setattr(radar_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)
    monkeypatch.setattr(aam_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)
    valid_rank: dict[str, Any] = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "disarmed_symbols": [],
        "disarmed_candidates": [],
        "top_candidates": [
            {"symbol": "AMD", "grand_rank": 1, "extreme_mover_eligible": True, "eligible": True}
        ],
    }
    valid_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": True}],
        "grand_market_ranking": valid_rank,
    }

    # --- R7 P1-1 + P2-1: FINOS & Radar reject malformed standalone JSON (incl. bad UTF-8) ---
    mdir = tmp_path / "finos_r7"
    mdir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", mdir / "tv_sota_pack")
    (mdir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(valid_movers), encoding="utf-8"
    )
    (mdir / "grand_market_ranking_manifest.json").write_text(
        json.dumps(valid_rank), encoding="utf-8"
    )
    ok_rows = openbb_main._build_live_after_alert_rank_rows()
    assert next(r for r in ok_rows if r["symbol"] == "AMD")["shared_gate_eligible"] is True

    tm = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r7-radar-utf8",
        ranking_status="CURRENT",
        focused_symbol="AMD",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="AMD", available_symbols=("AMD",)),
    )
    for bad_bytes in (b"{truncated", b"null", b"[]", b"{}", b"\xff\xfe\x80"):
        (mdir / "grand_market_ranking_manifest.json").write_bytes(bad_bytes)
        bad_finos = openbb_main._build_live_after_alert_rank_rows()
        assert next(r for r in bad_finos if r["symbol"] == "AMD")["shared_gate_eligible"] is False
        r_radar = build_linked_radar_rows(
            manifest=tm, manifest_dir=mdir, ranking_manifest=valid_rank
        )
        assert next(r for r in r_radar["rows"] if r["symbol"] == "AMD")["eligible"] is False
        assert r_radar["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID"

    # --- R7 P1-2: Embedded mtf_50 / mtf_50_candidates enforced + affirmative membership ---
    mtf_conflict_rank = {
        **valid_rank,
        "mtf_50": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": False}],
    }
    pf_mtf_conflict = paper_farm._paper_scanner_rows(
        {**valid_movers, "grand_market_ranking": mtf_conflict_rank}, calibration={}
    )
    assert pf_mtf_conflict["AMD"]["extreme_mover_eligible"] is False
    assert pf_mtf_conflict["AMD"]["shared_ranking_gate_blocked"] is True

    mtf_only_rank = {
        **valid_rank,
        "mtf_50_candidates": [{"symbol": "ONLYMTF", "last_price": 40.0}],
    }
    pf_mtf_only = paper_farm._paper_scanner_rows(
        {**valid_movers, "grand_market_ranking": mtf_only_rank}, calibration={}
    )
    assert pf_mtf_only["ONLYMTF"]["shared_gate_eligible"] is False
    assert pf_mtf_only["ONLYMTF"]["extreme_mover_eligible"] is True
    clean = valid_movers["entries"][0]
    for pool in ("fast_snapshot_top_movers", "mtf_50", "mtf_50_candidates"):
        with subtests.test(pool=pool):
            probe = {
                **valid_movers,
                pool: [
                    {**clean, "symbol": "ONLY"},
                    {**clean, "symbol": "HELD", "extreme_mover_eligible": False},
                    {**clean, "symbol": "BAD", "disarm_reasons": ["STALE_QUOTE"]},
                ],
            }
            rows = paper_farm._paper_scanner_rows(probe, {})
            assert rows["ONLY"]["extreme_mover_eligible"]
            assert not rows["HELD"]["extreme_mover_eligible"]
            assert not rows["BAD"]["extreme_mover_eligible"]
    for extra in ({"entries": [None, clean]}, {"disarmed_symbols": [None, {"symbol": "BAD"}]}):
        with subtests.test(extra=extra):
            probe = {
                **valid_movers,
                **extra,
                "fast_snapshot_top_movers": [{**clean, "symbol": "BAD"}],
            }
            rows = paper_farm._paper_scanner_rows(probe, {})
            assert rows["AMD"]["extreme_mover_eligible"]
            if "disarmed_symbols" in extra:
                assert not rows["BAD"]["extreme_mover_eligible"]
    for malformed in (
        {"disarmed_symbols": {}},
        {"generated_at_utc": (now - timedelta(seconds=1)).isoformat()},
    ):
        rows = paper_farm._paper_scanner_rows({**valid_movers, **malformed}, {})
        assert rows["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"
    rank_only = {**valid_rank, "top_candidates": [{**clean, "symbol": "ONLY"}]}
    assert paper_farm._paper_scanner_rows({**valid_movers, "grand_market_ranking": rank_only}, {})[
        "ONLY"
    ]["extreme_mover_eligible"]

    for error, digest, offset in (
        ("UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH", "a" * 64, 2),
        ("UNAVAILABLE_CLOCK_UNVERIFIED", code_digest, 2),
        ("UNAVAILABLE_STALE", code_digest, 181),
    ):
        with subtests.test(error=error), monkeypatch.context() as context:
            scan, observer = _make_deterministic_clock_pair(now, digest, observer_offset_sec=offset)
            if error == "UNAVAILABLE_CLOCK_UNVERIFIED":
                scan["host_clock_read"] = False
                scan.update(wall_utc=None, wall_ns=None)
            context.setattr(
                rc_mod, "capture_observer_clock_evidence", lambda obs=observer, **kw: obs
            )
            stamps = {"scan_code_digest": digest, "scan_clock_evidence": scan}
            probe = {**valid_movers, **stamps, "grand_market_ranking": {**valid_rank, **stamps}}
            held = paper_farm._paper_scanner_rows(probe, {})
            assert held["AMD"]["shared_ranking_gate_source_reason"] == error
            assert not held["AMD"]["extreme_mover_eligible"]

    # --- R7 P1-3: Raw malformed governance stamps ("bad" / "") fail closed UNAVAILABLE_INVALID ---
    for raw_bad_emb in (
        {"schema_version": "bad.v0", "scan_clock_evidence": "bad"},
        {"schema_version": "bad.v0", "scan_code_digest": ""},
        {**valid_rank, "scan_clock_evidence": "bad"},
        {**valid_rank, "scan_code_digest": ""},
    ):
        pf_gov = paper_farm._paper_scanner_rows(
            {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": now.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
                "entries": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": True}],
                "grand_market_ranking": raw_bad_emb,
            },
            calibration={},
        )
        assert pf_gov["AMD"]["extreme_mover_eligible"] is False
        assert pf_gov["AMD"]["shared_ranking_gate_blocked"] is True
        assert pf_gov["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R7 P1-4: Pre-wall manifest rejects future December ranking & observer clock ---
    sep_asof = datetime(2026, 9, 18, 15, 0, 0, tzinfo=UTC)
    dec_obs = capture_observer_clock_evidence(wall_utc=now.isoformat())
    m_pre_future = build_after_alert_performance_live_rank_manifest(
        ranking_doc=valid_rank,
        movers_doc=valid_movers,
        observed_clock=dec_obs,
        mode="prewall_pit",
        now_utc=sep_asof,
    )
    assert m_pre_future.ranking_gate_source_available is False
    assert m_pre_future.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"
    assert m_pre_future.rows == ()

    # --- R7 P1-5: Exported simulate_counterfactual_rule612_exit bans holdout & early-close EOD ---
    holdout_alert = SipAlertEvent(
        case_id="ho_1",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 10, 5, 14, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100"),
        side="LONG",
    )
    holdout_bar = SipBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 10, 5, 14, 5, 0, tzinfo=UTC),
        close=Decimal("90"),
    )
    with pytest.raises(ValueError, match="holdout"):
        simulate_counterfactual_rule612_exit(alert=holdout_alert, causal_bars=[holdout_bar])

    dec_alert = SipAlertEvent(
        case_id="early_1",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100"),
        side="LONG",
    )
    morning_bar = SipBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 12, 8, 15, 1, 0, tzinfo=UTC),
        close=Decimal("101"),
    )
    cf_early = simulate_counterfactual_rule612_exit(
        alert=dec_alert,
        causal_bars=[morning_bar],
        rth_close_utc=datetime(2026, 12, 8, 15, 1, 0, tzinfo=UTC),
    )
    assert cf_early.exit_reason == "TRUNCATED_INCOMPLETE"
    assert cf_early.exit_price is None

    # --- R7 P2-2: Reject same-instant exits, post-16:00 ET exits & uncensored Sep 30 outcomes ---
    sep15_t = datetime(2026, 9, 15, 14, 0, 0, tzinfo=UTC)
    sep15_close = datetime(2026, 9, 15, 20, 0, 0, tzinfo=UTC)
    sep30_t = datetime(2026, 9, 30, 14, 0, 0, tzinfo=UTC)
    sep30_close = datetime(2026, 9, 30, 20, 0, 0, tzinfo=UTC)
    bad_mature_outcomes = [
        SipForwardOutcome(
            case_id="same_inst",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=sep15_t,
            entry_price=Decimal("100"),
            rth_close_utc=sep15_close,
            right_censored=False,
            counterfactual_exit_reason="RULE_612_STOP",
            counterfactual_exit_ts_utc=sep15_t,
            counterfactual_exit_price=Decimal("98"),
            counterfactual_net_return_bps=Decimal("-200"),
            rule612_survival=False,
        ),
        SipForwardOutcome(
            case_id="post_close",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=sep15_t,
            entry_price=Decimal("100"),
            rth_close_utc=sep15_close,
            right_censored=False,
            counterfactual_exit_reason="RULE_612_STOP",
            counterfactual_exit_ts_utc=datetime(2026, 9, 15, 20, 30, 0, tzinfo=UTC),
            counterfactual_exit_price=Decimal("98"),
            counterfactual_net_return_bps=Decimal("-200"),
            rule612_survival=False,
        ),
        SipForwardOutcome(
            case_id="sep30_uncensored",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=sep30_t,
            entry_price=Decimal("100"),
            rth_close_utc=sep30_close,
            right_censored=False,
            counterfactual_exit_reason="EOD_CLOSE",
            counterfactual_exit_ts_utc=sep30_close,
            counterfactual_exit_price=Decimal("105"),
            counterfactual_net_return_bps=Decimal("490"),
            rule612_survival=True,
        ),
    ]
    m_mat = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        mature_outcomes=bad_mature_outcomes,
        mode="prewall_pit",
        now_utc=datetime(2026, 10, 1, 21, 0, 0, tzinfo=UTC),
    )
    assert m_mat.summary.mature_alert_total == 0

    # --- R7 P2-3: FINOS rejects Sep prewall cached manifest mixed with Dec live ranking ---
    (mdir / "grand_market_ranking_manifest.json").write_text(
        json.dumps(valid_rank), encoding="utf-8"
    )
    stale_prewall_cache = {
        "schema_version": "tier0.after-alert-performance-live-rank.v1",
        "generated_at_utc": "2026-09-18T15:00:00+00:00",
        "mode": "prewall_pit",
        "rows": [
            {
                "symbol": "AMD",
                "grand_rank": 99,
                "compounding_verdict": "PROMOTE",
                "shared_gate_eligible": True,
            }
        ],
    }
    (mdir / "after_alert_performance_live_rank_manifest.json").write_text(
        json.dumps(stale_prewall_cache), encoding="utf-8"
    )
    live_rows = openbb_main._build_live_after_alert_rank_rows()
    amd_live = next(r for r in live_rows if r["symbol"] == "AMD")
    assert amd_live["grand_rank"] == 1
    _assert_no_grade_claims(amd_live)

    # --- R7 P2-4: 629B staged GET omits preview_token + evicts expired/consumed records ---
    preset_file = mdir / "tv_sota_pack" / "staged_tv_presets.json"
    preset_file.parent.mkdir(parents=True, exist_ok=True)
    aid = _stage_629b(preset_file, monkeypatch)
    with openbb_main._FINOS_629B_LOCK:
        openbb_main._FINOS_629B_PREVIEW_CACHE.clear()
        openbb_main._FINOS_629B_CONSUMED_EXPIRY.clear()
        openbb_main._FINOS_629B_LATEST_PREVIEW_BY_ALERT.clear()
        openbb_main._FINOS_629B_SUBMIT_RECEIPTS.clear()
    prev_resp = openbb_main.finos_629b_preview_paper_order(
        {"alert_id": aid, "qty": 1, "target_account": "ALPACA_PA1", "dry_run": True}
    )
    tok = prev_resp["preview_token"]
    staged_after_prev = openbb_main.finos_629b_staged_presets()
    row_s = next(r for r in staged_after_prev if r["alert_id"] == aid)
    assert "preview_token" not in row_s
    assert row_s["preview_active"] is True
    import tier0_sota.live.execution as exec_mod

    monkeypatch.setattr(
        exec_mod,
        "submit_confirmed_tv_preset_paper",
        lambda *_a, **_k: {"status": "DRY_RUN_VALIDATED", "paper_only": True, "dry_run": True},
    )
    sub_resp = openbb_main.finos_629b_submit_paper_order(
        {
            "alert_id": aid,
            "qty": 1,
            "target_account": "ALPACA_PA1",
            "dry_run": True,
            "confirm_paper_only": True,
            "human_confirm_phrase": "CONFIRM PAPER ORDER",
            "preview_token": tok,
        }
    )
    assert sub_resp["status"] == "DRY_RUN_VERIFIED"
    with openbb_main._FINOS_629B_LOCK:
        assert tok not in openbb_main._FINOS_629B_PREVIEW_CACHE
    with pytest.raises(HTTPException) as exc_replay:
        openbb_main.finos_629b_submit_paper_order(
            {
                "alert_id": aid,
                "qty": 1,
                "target_account": "ALPACA_PA1",
                "dry_run": True,
                "confirm_paper_only": True,
                "human_confirm_phrase": "CONFIRM PAPER ORDER",
                "preview_token": tok,
            }
        )
    assert exc_replay.value.status_code == 409

    # --- R7 P2-5: audit_status uses tier0_sota_ filename & rejects schema-only/future receipts ---
    aud_root = tmp_path / "aud_r7"
    aud_root.mkdir()
    aud_pack = aud_root / "manifests" / "tv_sota_pack"
    aud_pack.mkdir(parents=True)
    (aud_pack / "tier0_sota_tv_watchlists_live.txt.receipt.json").write_text(
        json.dumps({"schema_version": "tier0.tv-publication-receipt.v1"}), encoding="utf-8"
    )
    obs_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)
    st_bad, reason_bad, cnt_bad = audit_status._read_content_free_receipts(
        root=aud_root,
        store_dir=aud_pack,
        observed=obs_ts,
    )
    assert st_bad == "UNAVAILABLE"
    assert reason_bad == "RECEIPT_INVALID"
    assert cnt_bad is not None and cnt_bad["publication_receipts_invalid"] == 1
    assert cnt_bad["intake_receipts_total"] == 0

    (aud_pack / "tier0_sota_tv_watchlists_live.txt.receipt.json").write_text(
        json.dumps(
            _make_canonical_pub_receipt(
                output="tier0_sota_tv_watchlists_live.txt",
                published="2026-12-08T14:59:00.000000+00:00",
            )
        ),
        encoding="utf-8",
    )
    st_ok, reason_ok, cnt_ok = audit_status._read_content_free_receipts(
        root=aud_root,
        store_dir=aud_pack,
        observed=obs_ts,
    )
    assert st_ok == "PARTIAL"
    assert reason_ok == "PUBLICATION_ONLY"
    assert cnt_ok is not None and cnt_ok["publication_receipts_present"] == 1

    # --- R7 P2-6: Empty DuckLake commits monotonically advance snapshot_version ---
    dl_dir = tmp_path / "dl_monotonic"
    dl_dir.mkdir()
    ledger = DuckLakeSnapshotLedger(dl_dir)
    v1 = ledger.record_alert_live_rank_snapshot(
        snapshot_batch_id="b1",
        generated_at_utc=now.isoformat(),
        mode="prospective_paper",
        rows=[{"symbol": "NVDA", "side": "LONG", "grand_rank_score": 90.0}],
    )["snapshot_version"]
    v2 = ledger.record_alert_live_rank_snapshot(
        snapshot_batch_id="b2",
        generated_at_utc=now.isoformat(),
        mode="prospective_paper",
        rows=[{"symbol": "AMD", "side": "LONG", "grand_rank_score": 85.0}],
    )["snapshot_version"]
    v3 = ledger.record_alert_live_rank_snapshot(
        snapshot_batch_id="b3_empty",
        generated_at_utc=now.isoformat(),
        mode="prospective_paper",
        rows=[],
    )["snapshot_version"]
    v4 = ledger.record_alert_live_rank_snapshot(
        snapshot_batch_id="b4_empty",
        generated_at_utc=now.isoformat(),
        mode="prospective_paper",
        rows=[],
    )["snapshot_version"]
    assert v1 < v2 < v3 < v4, (
        f"Expected strictly increasing DuckLake versions, got {(v1, v2, v3, v4)}"
    )


def test_codex_r8_all_ten_findings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Locks all 10 Codex Round-8 P1 (1-4) and P2 (5-10) fixes with OS-independent clocks."""
    from tier0_sota.live import after_alert_manifest as aam_mod
    from tier0_sota.live import paper_farm
    from tier0_sota.live import ranking_contract as rc_mod
    from tier0_sota.live.ranking_contract import (
        RISK_KERNEL_SHA256,
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
        verify_release_code_digest,
    )
    from tier0_sota.live.sip_outcome_grader import (
        SipAlertEvent,
        SipBar,
        SipForwardOutcome,
        simulate_counterfactual_rule612_exit,
    )
    from tier0_sota.openbb_backend import main as openbb_main
    from tier0_sota.terminal import radar as radar_mod
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1
    from tier0_sota.terminal.radar import build_linked_radar_rows
    from tier0_sota.tv import audit_status

    code_digest, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest is not None
    now = datetime.now(UTC) - timedelta(seconds=10)
    clock, det_obs = _make_deterministic_clock_pair(now, code_digest, observer_offset_sec=1)
    monkeypatch.setattr(rc_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)
    monkeypatch.setattr(radar_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)
    monkeypatch.setattr(aam_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)

    # --- R8 #1: Governed MTF candidate without raw eligibility + bleed quarantine stays blocked ---
    mtf_bleed_rank = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "disarmed_symbols": [],
        "disarmed_candidates": [
            {
                "symbol": "MTFBLD",
                "compounding_feedback_status": "QUARANTINED",
                "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"],
            }
        ],
        "top_candidates": [],
        "mtf_50_candidates": [{"symbol": "MTFBLD", "last_price": 45.0}],
    }
    pf_mtf_bleed = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": now.isoformat(),
            "scan_code_digest": code_digest,
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [],
            "grand_market_ranking": mtf_bleed_rank,
        },
        calibration={},
    )
    assert pf_mtf_bleed["MTFBLD"]["shared_gate_eligible"] is False
    assert pf_mtf_bleed["MTFBLD"]["extreme_mover_eligible"] is True
    assert not pf_mtf_bleed["MTFBLD"].get("shared_ranking_gate_blocked")

    # --- R8 #2: Future row inside `leaders` collection + observer +30s beyond as_of rejected ---
    sep_asof = datetime(2026, 9, 18, 15, 0, 0, tzinfo=UTC)
    sep_clock, sep_obs_future = _make_deterministic_clock_pair(
        sep_asof, code_digest, observer_offset_sec=30
    )
    sep_clock_ok, sep_obs_ok = _make_deterministic_clock_pair(
        sep_asof - timedelta(seconds=5), code_digest, observer_offset_sec=2
    )
    sep_rank_with_dec_leader = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": (sep_asof - timedelta(seconds=5)).isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": sep_clock_ok,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "disarmed_symbols": [],
        "disarmed_candidates": [],
        "leaders": [
            {
                "symbol": "LEAK1",
                "generated_at_utc": "2026-12-08T15:00:00+00:00",
                "last_price": 999.0,
                "extreme_mover_eligible": True,
            }
        ],
    }
    m_leak = build_after_alert_performance_live_rank_manifest(
        ranking_doc=sep_rank_with_dec_leader,
        observed_clock=sep_obs_ok,
        mode="prewall_pit",
        now_utc=sep_asof,
    )
    assert m_leak.ranking_gate_source_available is False
    assert m_leak.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"
    assert m_leak.rows == ()

    sep_clean_rank = {
        **sep_rank_with_dec_leader,
        "generated_at_utc": sep_asof.isoformat(),
        "scan_clock_evidence": sep_clock,
        "leaders": [{"symbol": "CLEAN1", "last_price": 100.0}],
    }
    m_obs_fut = build_after_alert_performance_live_rank_manifest(
        ranking_doc=sep_clean_rank,
        observed_clock=sep_obs_future,
        mode="prewall_pit",
        now_utc=sep_asof,
    )
    assert m_obs_fut.ranking_gate_source_available is False
    assert m_obs_fut.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"

    # --- R8 #3: Temporal rejection + independent open alert does NOT raise UnboundLocalError ---
    dec_rank = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": "2026-12-08T15:00:00+00:00",
        "scan_code_digest": code_digest,
        "calibration_pin_sha256": "f" * 64,
    }
    m_indep = build_after_alert_performance_live_rank_manifest(
        ranking_doc=dec_rank,
        open_alerts_by_symbol={
            "NVDA": {
                "case_id": "sep_open_1",
                "alert_ts_utc": "2026-09-18T14:30:00+00:00",
                "entry_price": "100.00",
                "side": "LONG",
            }
        },
        latest_prices={"NVDA": Decimal("102.00")},
        mode="prewall_pit",
        now_utc=sep_asof,
    )
    assert m_indep.ranking_gate_source_available is False
    assert m_indep.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"
    assert m_indep.calibration_pin is None
    assert len(m_indep.rows) == 1 and m_indep.rows[0].symbol == "NVDA"
    assert m_indep.rows[0].scan_id is None

    # --- R8 #4: Shortened near-close cutoff (15:59:30 ET) returns TRUNCATED_INCOMPLETE ---
    dec_alert = SipAlertEvent(
        case_id="near_close_1",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100"),
        side="LONG",
    )
    bar_155930 = SipBar(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 12, 8, 20, 59, 30, tzinfo=UTC),
        close=Decimal("101"),
    )
    cf_near = simulate_counterfactual_rule612_exit(
        alert=dec_alert,
        causal_bars=[bar_155930],
        rth_close_utc=datetime(2026, 12, 8, 20, 59, 30, tzinfo=UTC),
    )
    assert cf_near.exit_reason == "TRUNCATED_INCOMPLETE"
    assert cf_near.exit_price is None

    # --- R8 #5: Malformed outer governance with NO embedded ranking -> UNAVAILABLE_INVALID ---
    for outer_bad in ({"scan_clock_evidence": "bad"}, {"scan_code_digest": ""}):
        pf_outer_bad = paper_farm._paper_scanner_rows(
            {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": now.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
                "entries": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": True}],
                **outer_bad,
            },
            calibration={},
        )
        assert pf_outer_bad["AMD"]["extreme_mover_eligible"] is False
        assert pf_outer_bad["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R8 #6: FINOS rejects contradictory ranking_generated_at_utc & future/stale cache ---
    mdir = tmp_path / "finos_r8"
    mdir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", mdir / "tv_sota_pack")
    live_rank = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "disarmed_symbols": [],
        "disarmed_candidates": [],
        "top_candidates": [
            {"symbol": "AMD", "grand_rank": 1, "extreme_mover_eligible": True, "eligible": True}
        ],
    }
    live_movers = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "paper_only": True,
        "live_execution_enabled": False,
        "entries": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": True}],
        "grand_market_ranking": live_rank,
    }
    (mdir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(live_movers), encoding="utf-8"
    )
    (mdir / "grand_market_ranking_manifest.json").write_text(
        json.dumps(live_rank), encoding="utf-8"
    )
    live_sid = build_scan_id(now.isoformat(), code_digest)
    bad_cache_1 = {
        "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
        "generated_at_utc": (now - timedelta(hours=1)).isoformat(),
        "mode": "prospective_paper",
        "scan_id": live_sid,
        "ranking_scan_code_digest": code_digest,
        "ranking_generated_at_utc": (now - timedelta(hours=2)).isoformat(),
        "rows": [{"symbol": "AMD", "grand_rank": 99, "compounding_verdict": "PROMOTE"}],
    }
    (mdir / aam_mod.AFTER_ALERT_MANIFEST_FILENAME).write_text(
        json.dumps(bad_cache_1), encoding="utf-8"
    )
    r_c1 = openbb_main._build_live_after_alert_rank_rows()
    assert next(r for r in r_c1 if r["symbol"] == "AMD")["grand_rank"] == 1
    bad_cache_2 = {
        **bad_cache_1,
        "generated_at_utc": (datetime.now(UTC) + timedelta(seconds=30)).isoformat(),
        "ranking_generated_at_utc": now.isoformat(),
    }
    (mdir / aam_mod.AFTER_ALERT_MANIFEST_FILENAME).write_text(
        json.dumps(bad_cache_2), encoding="utf-8"
    )
    r_c2 = openbb_main._build_live_after_alert_rank_rows()
    assert next(r for r in r_c2 if r["symbol"] == "AMD")["grand_rank"] == 1

    # --- R8 #7: Canonical receipt rejects bad readback/status/neg count/future confirm ---
    aud_root = tmp_path / "aud_r8"
    aud_pack = aud_root / "manifests" / "tv_sota_pack"
    aud_pack.mkdir(parents=True)
    obs_ts = datetime(2026, 12, 8, 15, 5, 0, tzinfo=UTC)
    good_rec = _make_canonical_pub_receipt(
        output="live_tv_alert_manifest.json",
        published="2026-12-08T15:01:00.000000+00:00",
    )
    bad_variants = [
        {k: v for k, v in good_rec.items() if k != "readback_sha256"},
        {**good_rec, "ranking_status": "BOGUS_STATUS"},
        {**good_rec, "alert_counts": {**good_rec["alert_counts"], "alerts": -1}},
        {**good_rec, "confirmed_at_utc": "2026-12-08T15:10:00.000000+00:00"},
    ]
    for bad_rec in bad_variants:
        (aud_pack / "live_tv_alert_manifest.json.receipt.json").write_text(
            json.dumps(bad_rec), encoding="utf-8"
        )
        st_b, rsn_b, _ = audit_status._read_content_free_receipts(
            root=aud_root, store_dir=aud_pack, observed=obs_ts
        )
        assert st_b == "UNAVAILABLE" and rsn_b == "RECEIPT_INVALID"

    # --- R8 #8: Naive exit timestamp rejected cleanly without TypeError ---
    naive_outcome = SipForwardOutcome(
        case_id="naive_exit_1",
        symbol="NVDA",
        side="LONG",
        alert_ts_utc=datetime(2026, 12, 8, 14, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100"),
        rth_close_utc=datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC),
        right_censored=False,
        counterfactual_exit_reason="RULE_612_STOP",
        counterfactual_exit_ts_utc=datetime(2026, 12, 8, 14, 5, 0),  # naive!
        counterfactual_exit_price=Decimal("98"),
        counterfactual_net_return_bps=Decimal("-200"),
        rule612_survival=False,
    )
    m_naive = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        mature_outcomes=[naive_outcome],
        mode="prospective_paper",
        now_utc=datetime(2026, 12, 8, 21, 5, 0, tzinfo=UTC),
    )
    assert m_naive.summary.mature_alert_total == 0

    # --- R8 #9: Radar automatic loading of valid embedded-only movers scan returns CURRENT ---
    emb_only_dir = tmp_path / "radar_emb_only"
    emb_only_dir.mkdir()
    (emb_only_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(live_movers), encoding="utf-8"
    )
    tm_emb = TerminalManifestV1(
        asof_utc=now.isoformat(),
        scan_id=f"{now.isoformat()}@{code_digest[:16]}",
        generation_hash="r8-emb-only",
        ranking_status="CURRENT",
        focused_symbol="AMD",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="AMD", available_symbols=("AMD",)),
    )
    r_auto = build_linked_radar_rows(manifest=tm_emb, manifest_dir=emb_only_dir)
    assert r_auto["shared_ranking_gate"]["ranking_status"] == "CURRENT"
    assert next(r for r in r_auto["rows"] if r["symbol"] == "AMD")["eligible"] is True


def test_codex_r9_all_ten_findings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Locks all 10 Codex Round-9 P1 (1-2) and P2 (3-10) findings with deterministic checks."""
    from concurrent.futures import ThreadPoolExecutor

    from pydantic import ValidationError

    from tier0_sota.live import after_alert_manifest as aam_mod
    from tier0_sota.live import paper_farm
    from tier0_sota.live import ranking_contract as rc_mod
    from tier0_sota.live.ranking_contract import (
        RISK_KERNEL_SHA256,
        SCAN_ROW_COLLECTION_KEYS,
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
        verify_release_code_digest,
    )
    from tier0_sota.live.sip_outcome_grader import SipForwardOutcome, SipHorizonStats
    from tier0_sota.openbb_backend import main as openbb_main
    from tier0_sota.provenance import DuckLakeSnapshotLedger

    code_digest, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest is not None
    now = datetime.now(UTC) - timedelta(seconds=10)
    clock, det_obs = _make_deterministic_clock_pair(now, code_digest, observer_offset_sec=1)
    monkeypatch.setattr(rc_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)
    monkeypatch.setattr(aam_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)

    # --- R9 #1: Future-dated rows rejected across EVERY canonical gate/extraction collection ---
    sep_asof = datetime(2026, 9, 18, 15, 0, 0, tzinfo=UTC)
    sep_clock, sep_obs = _make_deterministic_clock_pair(
        sep_asof - timedelta(seconds=5), code_digest, observer_offset_sec=2
    )
    from tier0_sota.live.after_alert_manifest import _RANKING_ROW_COLLECTION_KEYS

    assert {
        "grand_ranking",
        "ranked_candidates",
        "early_momentum_movers",
        "fast_snapshot_top_movers",
        "mtf_50",
        "mtf_50_candidates",
    }.issubset(set(_RANKING_ROW_COLLECTION_KEYS))
    assert len(_RANKING_ROW_COLLECTION_KEYS) == 18

    for coll_key in (*_RANKING_ROW_COLLECTION_KEYS, "__nested_tracks__"):
        fut_row = {
            "symbol": "FUT1",
            "generated_at_utc": "2026-12-08T15:00:00+00:00",
            "last_price": 999.0,
            "extreme_mover_eligible": True,
        }
        base_sep_rank: dict[str, Any] = {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": (sep_asof - timedelta(seconds=5)).isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": sep_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "disarmed_symbols": [],
            "disarmed_candidates": [],
        }
        base_sep_movers: dict[str, Any] = {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": (sep_asof - timedelta(seconds=5)).isoformat(),
            "scan_code_digest": code_digest,
            "paper_only": True,
            "live_execution_enabled": False,
            "entries": [],
        }
        if coll_key == "__nested_tracks__":
            base_sep_rank["tracks"] = {"momentum": [fut_row]}
        elif coll_key in (
            *SCAN_ROW_COLLECTION_KEYS,
            "early_momentum_movers",
            "fast_snapshot_top_movers",
            "mtf_50",
            "mtf_50_candidates",
        ):
            base_sep_movers[coll_key] = [fut_row]
        else:
            base_sep_rank[coll_key] = [fut_row]
        base_sep_movers["grand_market_ranking"] = base_sep_rank
        m_fut = build_after_alert_performance_live_rank_manifest(
            ranking_doc=base_sep_rank,
            movers_doc=base_sep_movers,
            observed_clock=sep_obs,
            mode="prewall_pit",
            now_utc=sep_asof,
        )
        assert m_fut.ranking_gate_source_available is False, f"Failed for {coll_key}"
        assert m_fut.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"
        assert m_fut.rows == ()

    # --- R9 #2 + #4: Cached leaderboard enforces row-level causality, 180s max age, strict UTC ---
    mdir = tmp_path / "finos_r9"
    mdir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", mdir / "tv_sota_pack")
    live_sid = build_scan_id(now.isoformat(), code_digest)
    future_row_rank = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "disarmed_symbols": [],
        "disarmed_candidates": [],
        "top_candidates": [
            {
                "symbol": "AMD",
                "grand_rank": 1,
                "generated_at_utc": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
                "extreme_mover_eligible": True,
            }
        ],
    }
    future_row_movers = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "scan_code_digest": code_digest,
        "paper_only": True,
        "live_execution_enabled": False,
        "entries": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": True}],
        "grand_market_ranking": future_row_rank,
    }
    matching_cache = {
        "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
        "generated_at_utc": (datetime.now(UTC) - timedelta(seconds=2)).isoformat(),
        "mode": "prospective_paper",
        "scan_id": live_sid,
        "ranking_scan_code_digest": code_digest,
        "ranking_generated_at_utc": now.isoformat(),
        "rows": [
            {
                "symbol": "AMD",
                "grand_rank": 1,
                "compounding_verdict": "PROMOTE",
                "shared_gate_eligible": True,
            }
        ],
    }
    (mdir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(future_row_movers), encoding="utf-8"
    )
    (mdir / "grand_market_ranking_manifest.json").write_text(
        json.dumps(future_row_rank), encoding="utf-8"
    )
    (mdir / aam_mod.AFTER_ALERT_MANIFEST_FILENAME).write_text(
        json.dumps(matching_cache), encoding="utf-8"
    )
    assert openbb_main._build_live_after_alert_rank_rows() == []

    (mdir / "live_whole_market_movers_manifest.json").unlink()
    (mdir / "grand_market_ranking_manifest.json").unlink()
    for bad_ts in (
        (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
        "2026-12-15T05:00:00+00:60",
        "9999-12-31T23:59:59-01:00",
    ):
        (mdir / aam_mod.AFTER_ALERT_MANIFEST_FILENAME).write_text(
            json.dumps({**matching_cache, "generated_at_utc": bad_ts}), encoding="utf-8"
        )
        assert openbb_main._build_live_after_alert_rank_rows() == []

    # --- R9 #3: Malformed outer governance ("not-hex", {}) without embedded -> UNAVAILABLE_INVALID
    for bad_outer in ({"scan_code_digest": "not-hex"}, {"scan_clock_evidence": {}}):
        pf_bad = paper_farm._paper_scanner_rows(
            {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": now.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
                "entries": [{"symbol": "AMD", "last_price": 100.0, "extreme_mover_eligible": True}],
                **bad_outer,
            },
            calibration={},
        )
        assert pf_bad["AMD"]["extreme_mover_eligible"] is False
        assert pf_bad["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R9 #5: Independently supplied shortened EOD outcome (rth_close_utc=15:59:30 ET) rejected
    short_eod = SipForwardOutcome(
        case_id="short_eod_1",
        symbol="NVDA",
        side="LONG",
        alert_ts_utc=datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC),
        entry_price=Decimal("100"),
        rth_close_utc=datetime(2026, 12, 8, 20, 59, 30, tzinfo=UTC),
        right_censored=False,
        counterfactual_exit_reason="EOD_CLOSE",
        counterfactual_exit_ts_utc=datetime(2026, 12, 8, 20, 59, 30, tzinfo=UTC),
        counterfactual_exit_price=Decimal("105"),
        counterfactual_net_return_bps=Decimal("490"),
        rule612_survival=True,
    )
    m_seod = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        mature_outcomes=[short_eod],
        mode="prospective_paper",
        now_utc=datetime(2026, 12, 8, 21, 5, 0, tzinfo=UTC),
    )
    assert m_seod.summary.mature_alert_total == 0

    # --- R9 #7: Open alert without established side leaves MTM None under BUY & SELL rankings ---
    for rank_side_val in ("BUY", "SELL"):
        m_noside = build_after_alert_performance_live_rank_manifest(
            ranking_doc={
                "top_candidates": [{"symbol": "NVDA", "side": rank_side_val, "last_price": 110.0}]
            },
            open_alerts_by_symbol={
                "NVDA": {
                    "case_id": "noside_1",
                    "alert_ts_utc": "2026-12-08T15:00:00+00:00",
                    "entry_price": "100.00",
                }
            },
            latest_prices={"NVDA": Decimal("110.00")},
            mode="prospective_paper",
            now_utc=datetime(2026, 12, 8, 15, 5, 0, tzinfo=UTC),
        )
        assert m_noside.rows[0].has_open_alert is True
        assert m_noside.rows[0].open_alert_mtm_bps is None

    # --- R9 #8: SipHorizonStats auto-derives +15m/+60m/+EOD & rejects inconsistent explicit label
    s15 = SipHorizonStats(
        horizon_minutes=15,
        n_graded=2,
        n_wins=1,
        n_losses=1,
        gross_profit_bps=Decimal("50"),
        gross_loss_bps=Decimal("20"),
        mean_bps=Decimal("15"),
        profit_factor=Decimal("2.5"),
    )
    s60 = SipHorizonStats(
        horizon_minutes=60,
        n_graded=2,
        n_wins=1,
        n_losses=1,
        gross_profit_bps=Decimal("50"),
        gross_loss_bps=Decimal("20"),
        mean_bps=Decimal("15"),
        profit_factor=Decimal("2.5"),
    )
    seod = SipHorizonStats(
        horizon_minutes=0,
        n_graded=2,
        n_wins=1,
        n_losses=1,
        gross_profit_bps=Decimal("50"),
        gross_loss_bps=Decimal("20"),
        mean_bps=Decimal("15"),
        profit_factor=Decimal("2.5"),
    )
    assert (s15.horizon_label, s60.horizon_label, seod.horizon_label) == ("+15m", "+60m", "+EOD")
    with pytest.raises(ValidationError, match="disagrees"):
        SipHorizonStats(
            horizon_minutes=15,
            horizon_label="+5m",
            n_graded=1,
            n_wins=1,
            n_losses=0,
            gross_profit_bps=Decimal("10"),
            gross_loss_bps=Decimal("0"),
            mean_bps=Decimal("10"),
            profit_factor=None,
        )

    # --- R9 #9: Concurrent DuckDB fallback writers allocate unique isolated snapshot versions ---
    fb_dir = tmp_path / "fb_concurrent"
    fb_dir.mkdir()

    def _writer(idx: int) -> int:
        led = DuckLakeSnapshotLedger(fb_dir, force_fallback=True)
        res = led.record_alert_live_rank_snapshot(
            snapshot_batch_id=f"batch_{idx}",
            generated_at_utc=now.isoformat(),
            mode="prospective_paper",
            rows=[{"symbol": f"SYM{idx}", "side": "LONG", "grand_rank_score": float(idx)}],
        )
        return int(res["snapshot_version"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        versions = list(pool.map(_writer, range(4)))
    assert sorted(versions) == [1, 2, 3, 4]
    led_check = DuckLakeSnapshotLedger(fb_dir, force_fallback=True)
    for ver in (1, 2, 3, 4):
        q_rows = led_check.query_alert_live_rank_at_version(ver)
        assert len(q_rows) == ver

    # --- R9 #10: Content-addressed immutable Parquet never overwrites previous generation ---
    pub_dir = tmp_path / "atomic_pub"
    pub_dir.mkdir()
    m_a = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"top_candidates": [{"symbol": "NVDA", "grand_rank": 1}]},
        mode="prospective_paper",
        now_utc=datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC),
    )
    m_b = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"top_candidates": [{"symbol": "AMD", "grand_rank": 1}]},
        mode="prospective_paper",
        now_utc=datetime(2026, 12, 8, 15, 1, 0, tzinfo=UTC),
    )
    s_a, j_a, pq_a, _ = write_after_alert_performance_live_rank_manifest(
        m_a, manifest_dir=pub_dir, force_duckdb_fallback=True
    )
    pq_a_bytes_before = pq_a.read_bytes()
    s_b, j_b, pq_b, _ = write_after_alert_performance_live_rank_manifest(
        m_b, manifest_dir=pub_dir, force_duckdb_fallback=True
    )
    assert j_a == j_b
    assert pq_a != pq_b
    assert pq_a.exists() and pq_a.read_bytes() == pq_a_bytes_before
    assert s_a.parquet_filename == pq_a.name and s_b.parquet_filename == pq_b.name
    assert hashlib.sha256(pq_b.read_bytes()).hexdigest() == s_b.parquet_sha256


def test_codex_r10_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 9 Codex Round-10 P1/P2 closures end-to-end."""
    import duckdb
    from pydantic import ValidationError

    from tier0_sota.live import paper_farm
    from tier0_sota.live.after_alert_manifest import WatchedSqliteAlertV1
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
    )
    from tier0_sota.live.sip_outcome_grader import SipHorizonStats
    from tier0_sota.openbb_backend import main as openbb_main
    from tier0_sota.provenance import (
        BacktestRunManifestV1,
        DuckLakeSnapshotLedger,
        EngineVersionsV1,
        SplitConfigV1,
    )

    now = datetime.now(UTC).replace(microsecond=0)
    code_digest = "e" * 64
    scan_ts = now - timedelta(seconds=5)
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )

    # --- R10 #1 + R11 #2/#7: Positive control passes FIRST; EVERY future MTF/bar field fails ---
    def _rank_doc_with(row_extra: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 90.0,
                    "side": "LONG",
                    "extreme_mover_eligible": True,
                    **row_extra,
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
        }

    ctrl_movers = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "entries": [{"symbol": "NVDA", "extreme_mover_eligible": True}],
    }
    m_ctrl = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_rank_doc_with({}),
        movers_doc=ctrl_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_ctrl.ranking_gate_source_available is True
    assert len(m_ctrl.rows) == 1 and m_ctrl.rows[0].shared_gate_eligible is True

    fut_iso = (now + timedelta(minutes=5)).isoformat()
    for ts_field, row_extra in (
        ("bar_close_utc", {"bar_close_utc": fut_iso}),
        ("mtf_bar_close_utc", {"mtf_bar_close_utc": fut_iso}),
        (
            "mtf_bar_inventory.bar_close_utc",
            {"mtf_bar_inventory": {"slots": {"1m": {"bar_close_utc": fut_iso}}}},
        ),
        (
            "mtf_bar_inventory.source_bar_close_utc",
            {"mtf_bar_inventory": {"slots": {"1m": {"source_bar_close_utc": fut_iso}}}},
        ),
        (
            "mtf_bar_slots.bar_close_utc",
            {"mtf_bar_slots": {"1m": {"bar_close_utc": fut_iso}}},
        ),
        (
            "mtf_bar_slots.1D.prior_close_utc",
            {"mtf_bar_slots": {"1D": {"prior_close_utc": fut_iso}}},
        ),
    ):
        m_fb = build_after_alert_performance_live_rank_manifest(
            ranking_doc=_rank_doc_with(row_extra),
            movers_doc=ctrl_movers,
            observed_clock=obs_clock,
            expected_code_digest=code_digest,
            mode="prospective_paper",
            now_utc=now,
        )
        assert m_fb.ranking_gate_source_available is False, f"Failed for {ts_field}"
        assert m_fb.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"
        assert m_fb.rows == ()

    mdir = tmp_path / "finos_r10"
    mdir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", mdir / "tv_sota_pack")
    (mdir / "after_alert_performance_live_rank_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
                "mode": "prospective_paper",
                "generated_at_utc": now.isoformat(),
                "scan_id": build_scan_id(now.isoformat(), code_digest),
                "ranking_scan_code_digest": code_digest,
                "ranking_generated_at_utc": now.isoformat(),
                "rows": [
                    {
                        "symbol": "NVDA",
                        "grand_rank": 1,
                        "open_alert_ts_utc": fut_iso,
                        "open_alert_mtm_bps": "150.0",
                        "ranking_gate_eligible": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert openbb_main._build_live_after_alert_rank_rows() == []

    # --- R10 #5: Missing live ranking still rejects future/contradictory cached ranking ts ---
    (mdir / "after_alert_performance_live_rank_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
                "mode": "prospective_paper",
                "generated_at_utc": now.isoformat(),
                "scan_id": build_scan_id(fut_iso, code_digest),
                "ranking_scan_code_digest": code_digest,
                "ranking_generated_at_utc": fut_iso,
                "rows": [{"symbol": "NVDA", "grand_rank": 1, "open_alert_mtm_bps": "120.0"}],
            }
        ),
        encoding="utf-8",
    )
    assert openbb_main._build_live_after_alert_rank_rows() == []

    # Contradictory ordering: ranking_generated_at_utc > manifest generated_at_utc (both <= now)
    (mdir / "after_alert_performance_live_rank_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
                "mode": "prospective_paper",
                "generated_at_utc": (now - timedelta(seconds=30)).isoformat(),
                "scan_id": build_scan_id((now - timedelta(seconds=10)).isoformat(), code_digest),
                "ranking_scan_code_digest": code_digest,
                "ranking_generated_at_utc": (now - timedelta(seconds=10)).isoformat(),
                "rows": [{"symbol": "NVDA", "grand_rank": 1, "open_alert_mtm_bps": "120.0"}],
            }
        ),
        encoding="utf-8",
    )
    assert openbb_main._build_live_after_alert_rank_rows() == []

    # --- R10 #2: Malformed outer extra pools ALWAYS fail closed across all 4 pools ---
    for pool_key in (
        "early_momentum_movers",
        "fast_snapshot_top_movers",
        "mtf_50",
        "mtf_50_candidates",
    ):
        for bad_val in ({}, False, "bad", 123):
            pf_doc: dict[str, Any] = {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": scan_ts.isoformat(),
                "active_session": "RTH",
                "scan_code_digest": code_digest,
                "scan_clock_evidence": scan_clock,
                "paper_only": True,
                "live_execution_enabled": False,
                "macro_regime": {"vix_available": True, "stress_vix_level": "18.0"},
                "entries": [
                    {
                        "symbol": "AMD",
                        "last_price": 150.0,
                        "pct_change": 6.5,
                        "extreme_mover_eligible": True,
                        "side": "LONG",
                    }
                ],
                pool_key: bad_val,
                "grand_market_ranking": {
                    "schema_version": "tier0.grand-market-ranking.v1",
                    "generated_at_utc": scan_ts.isoformat(),
                    "scan_code_digest": code_digest,
                    "scan_clock_evidence": scan_clock,
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "risk_kernel_sha256": RISK_KERNEL_SHA256,
                    "universe_scanned": 50,
                    "top_candidates": [
                        {
                            "symbol": "AMD",
                            "grand_rank": 1,
                            "grand_rank_score": 88.0,
                            "side": "LONG",
                            "extreme_mover_eligible": True,
                        }
                    ],
                    "disarmed_symbols": [],
                },
            }
            pf_rows = paper_farm._paper_scanner_rows(pf_doc, calibration={})
            assert pf_rows["AMD"]["extreme_mover_eligible"] is False, (pool_key, bad_val)
            assert pf_rows["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R10 #4: Malformed wall_utc or contradictory wall_ns without embedded -> INVALID ---
    bad_wall_clocks = [
        {**scan_clock, "wall_utc": "not-a-timestamp"},
        {**scan_clock, "wall_ns": int(scan_clock["wall_ns"]) + 5_000_000},
        {**scan_clock, "wall_ns": True},
        {**scan_clock, "scan_code_digest": "f" * 64},  # disagrees with outer scan_code_digest
    ]
    for bad_clk in bad_wall_clocks:
        pf_no_emb = paper_farm._paper_scanner_rows(
            {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": scan_ts.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "scan_code_digest": code_digest,
                "scan_clock_evidence": bad_clk,
                "macro_regime": {"vix_available": True, "stress_vix_level": "18.0"},
                "entries": [
                    {
                        "symbol": "AMD",
                        "last_price": 150.0,
                        "pct_change": 6.5,
                        "extreme_mover_eligible": True,
                        "side": "LONG",
                    }
                ],
            },
            calibration={},
        )
        assert pf_no_emb["AMD"]["extreme_mover_eligible"] is False
        assert pf_no_emb["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R10 #6: Side-less new open alert does NOT inherit unrelated older watched alert side ---
    older_watched = WatchedSqliteAlertV1(
        seq=7,
        symbol="NVDA",
        feed="sip",
        pool="movers",
        side="SHORT",
        emitted_utc="2026-12-08T14:30:00+00:00",
        scan_id=build_scan_id("2026-12-08T14:30:00+00:00", "a" * 64),
        identity="watched_old_7",
    )
    m_iso = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"top_candidates": [{"symbol": "NVDA", "side": "LONG", "last_price": 110.0}]},
        watched_alerts=[older_watched],
        open_alerts_by_symbol={
            "NVDA": {
                "case_id": "new_alert_99",
                "scan_id": build_scan_id("2026-12-08T15:00:00+00:00", "b" * 64),
                "alert_ts_utc": "2026-12-08T15:00:00+00:00",
                "entry_price": "100.00",
            }
        },
        latest_prices={"NVDA": Decimal("110.00")},
        mode="prospective_paper",
        now_utc=datetime(2026, 12, 8, 15, 5, 0, tzinfo=UTC),
    )
    assert m_iso.rows[0].has_open_alert is True
    assert m_iso.rows[0].open_alert_mtm_bps is None
    assert m_iso.rows[0].watched_alert_identity is None
    assert m_iso.rows[0].feed is None
    assert m_iso.rows[0].pool is None
    assert m_iso.rows[0].stage is None

    # Contradictory alert_ts_utc (matches) vs emitted_utc (differs) also blocks watched side reuse
    m_contra = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"top_candidates": [{"symbol": "NVDA", "side": "LONG", "last_price": 110.0}]},
        watched_alerts=[older_watched],
        open_alerts_by_symbol={
            "NVDA": {
                "case_id": "contra_1",
                "scan_id": older_watched.scan_id,
                "alert_ts_utc": older_watched.emitted_utc,
                "emitted_utc": "2026-12-08T15:00:00+00:00",
                "entry_price": "100.00",
            }
        },
        latest_prices={"NVDA": Decimal("110.00")},
        mode="prospective_paper",
        now_utc=datetime(2026, 12, 8, 15, 5, 0, tzinfo=UTC),
    )
    assert m_contra.rows[0].open_alert_mtm_bps is None
    assert m_contra.rows[0].feed is None

    # --- R11 #1: Malformed outer pools fail closed EVEN WITHOUT embedded ranking or stamps ---
    for pool_key in (
        "early_momentum_movers",
        "fast_snapshot_top_movers",
        "mtf_50",
        "mtf_50_candidates",
    ):
        for bad_val in ({}, False, "bad", 123):
            pf_ungov = paper_farm._paper_scanner_rows(
                {
                    "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                    "generated_at_utc": scan_ts.isoformat(),
                    "active_session": "RTH",
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "macro_regime": {"vix_available": True, "stress_vix_level": "18.0"},
                    "entries": [
                        {
                            "symbol": "AMD",
                            "last_price": 150.0,
                            "pct_change": 6.5,
                            "extreme_mover_eligible": True,
                            "side": "LONG",
                        }
                    ],
                    pool_key: bad_val,
                },
                calibration={},
            )
            assert pf_ungov["AMD"]["extreme_mover_eligible"] is False, (pool_key, bad_val)
            assert pf_ungov["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R11 #3/#4: Opaque scan_id, +01:00 offset & whitespace rejected in cache & governance ---
    for bad_cache_patch in (
        {"scan_id": "opaque"},
        {"generated_at_utc": scan_ts.strftime("%Y-%m-%dT%H:%M:%S+01:00")},
        {"generated_at_utc": f" {scan_ts.isoformat()} "},
    ):
        (mdir / "after_alert_performance_live_rank_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
                    "mode": "prospective_paper",
                    "generated_at_utc": scan_ts.isoformat(),
                    "scan_id": build_scan_id(scan_ts.isoformat(), code_digest),
                    "ranking_scan_code_digest": code_digest,
                    "ranking_generated_at_utc": scan_ts.isoformat(),
                    "rows": [{"symbol": "NVDA", "grand_rank": 1, "open_alert_mtm_bps": "95.0"}],
                    **bad_cache_patch,
                }
            ),
            encoding="utf-8",
        )
        assert openbb_main._build_live_after_alert_rank_rows() == [], bad_cache_patch

    for bad_utc_val in (
        scan_ts.strftime("%Y-%m-%dT%H:%M:%S+01:00"),
        f" {scan_ts.isoformat()} ",
    ):
        pf_off = paper_farm._paper_scanner_rows(
            {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": scan_ts.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "scan_code_digest": code_digest,
                "scan_clock_evidence": {**scan_clock, "wall_utc": bad_utc_val},
                "macro_regime": {"vix_available": True, "stress_vix_level": "18.0"},
                "entries": [
                    {
                        "symbol": "AMD",
                        "last_price": 150.0,
                        "pct_change": 6.5,
                        "extreme_mover_eligible": True,
                        "side": "LONG",
                    }
                ],
            },
            calibration={},
        )
        assert pf_off["AMD"]["extreme_mover_eligible"] is False
        assert pf_off["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R10 #7 + R11 #6: Boolean & integral-float horizons rejected before literal coercion ---
    for bad_hm in (True, False, 15.0, 1.0, "15"):
        with pytest.raises(ValidationError, match="exact integer"):
            SipHorizonStats.model_validate(
                {
                    "horizon_minutes": bad_hm,
                    "horizon_label": "+60m",
                    "n_graded": 1,
                    "n_wins": 1,
                    "n_losses": 0,
                    "gross_profit_bps": Decimal("10"),
                    "gross_loss_bps": Decimal("0"),
                    "mean_bps": Decimal("10"),
                    "profit_factor": None,
                }
            )

    # --- R10 #8: Legacy fallback table unique migration + atomic rollback on failed insert ---
    leg_dir = tmp_path / "legacy_fb"
    leg_dir.mkdir()
    leg_db = leg_dir / "provenance_fallback.duckdb"
    con_leg = duckdb.connect(str(leg_db))
    con_leg.execute(
        "CREATE TABLE snapshot_ledger_versions ("
        "snapshot_id BIGINT, snapshot_time_utc VARCHAR, compounding_run_id VARCHAR)"
    )
    con_leg.execute("INSERT INTO snapshot_ledger_versions VALUES (1, '2026-12-08T15:00:00Z', 'r0')")
    con_leg.close()

    led_leg = DuckLakeSnapshotLedger(leg_dir, force_fallback=True)
    bm = BacktestRunManifestV1(
        compounding_run_id="run_leg_1",
        study_id="study_leg",
        generated_at_utc="2026-12-08T15:05:00Z",
        git_commit="abc1234",
        git_dirty=False,
        uv_lock_sha256="u" * 64,
        risk_kernel_sha256=RISK_KERNEL_SHA256,
        engine_versions=EngineVersionsV1(
            nautilus_trader="2.0.0rc10",
            hftbacktest="2.4.4",
            duckdb="1.5.1",
            polars="1.39.3",
            skfolio="0.16.1",
        ),
        dataset_digest="d" * 64,
        fill_model="nbbo_midpoint",
        latency_model="fixed_5ms",
        cost_table_sha256="c" * 64,
        split_config=SplitConfigV1(),
        seed=42,
        n_trials_cumulative=1,
        claim_ceiling="PREWALL_RESEARCH_ONLY",
    )
    rec = led_leg.record_snapshot(bm)
    assert rec["snapshot_version"] == 2
    con_chk = duckdb.connect(str(leg_db))
    with pytest.raises(duckdb.ConstraintException):
        con_chk.execute(
            "INSERT INTO snapshot_ledger_versions VALUES (2, '2026-12-08T15:06:00Z', 'dup')"
        )
    # Force rollback atomicity: break target table schema so 2nd insert fails & version rolls back
    con_chk.execute("DROP TABLE backtest_run_ledger")
    con_chk.execute("CREATE TABLE backtest_run_ledger (only_one_col INT)")
    con_chk.close()
    with pytest.raises(duckdb.Error):
        led_leg.record_snapshot(bm)
    con_after = duckdb.connect(str(leg_db))
    max_v = con_after.execute("SELECT max(snapshot_id) FROM snapshot_ledger_versions").fetchone()
    con_after.close()
    assert max_v is not None and int(max_v[0]) == 2  # rolled back cleanly, zero orphan version!

    # --- R10 #9: Existing corrupted Parquet fails closed (never publishes JSON pointer) ---
    corrupt_dir = tmp_path / "corrupt_pq"
    corrupt_dir.mkdir()
    m_c = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"top_candidates": [{"symbol": "NVDA", "grand_rank": 1}]},
        mode="prospective_paper",
        now_utc=datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC),
    )
    _, json_c, pq_c, _ = write_after_alert_performance_live_rank_manifest(
        m_c, manifest_dir=corrupt_dir, force_duckdb_fallback=True
    )
    json_c.unlink()
    pq_c.write_bytes(b"CORRUPTED_PARQUET_BYTES")
    with pytest.raises(RuntimeError, match="integrity mismatch"):
        write_after_alert_performance_live_rank_manifest(
            m_c, manifest_dir=corrupt_dir, force_duckdb_fallback=True
        )
    assert not json_c.exists()


def test_codex_r12_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 8 systemic Codex Round-12 P1/P2 closures with positive controls."""
    from datetime import timezone
    from types import SimpleNamespace

    from pydantic import ValidationError

    from tier0_sota.live import paper_farm
    from tier0_sota.live.after_alert_manifest import (
        WatchedSqliteAlertV1,
        _parse_strict_utc_iso,
    )
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
    )
    from tier0_sota.live.sip_outcome_grader import SipHorizonStats
    from tier0_sota.openbb_backend import main as openbb_main

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    code_digest, error = verify_release_code_digest()
    assert code_digest is not None and error is None
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    fut_iso = (now + timedelta(minutes=5)).isoformat()

    def _base_rank(row_extra: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "extreme_mover_eligible": True,
                    **row_extra,
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
        }

    base_movers = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "entries": [{"symbol": "NVDA", "extreme_mover_eligible": True}],
    }

    # --- R12 #1: Positive control passes; nested producer_finality & prior_session_evidence fail
    m_ctrl = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank({}),
        movers_doc=base_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_ctrl.ranking_gate_source_available is True
    assert m_ctrl.rows[0].shared_gate_eligible is True

    for label, row_extra in (
        (
            "mtf_bar_slots.1m.producer_finality",
            {"mtf_bar_slots": {"1m": {"producer_finality": {"bar_close_utc": fut_iso}}}},
        ),
        (
            "mtf_bar_slots.1D.prior_session_evidence",
            {"mtf_bar_slots": {"1D": {"prior_session_evidence": {"prior_close_utc": fut_iso}}}},
        ),
        (
            "mtf_bar_inventory.slots.1m.producer_finality",
            {
                "mtf_bar_inventory": {
                    "slots": {"1m": {"producer_finality": {"bar_close_utc": fut_iso}}}
                }
            },
        ),
        (
            "mtf_bar_inventory.slots.1D.prior_session_evidence",
            {
                "mtf_bar_inventory": {
                    "slots": {"1D": {"prior_session_evidence": {"prior_close_utc": fut_iso}}}
                }
            },
        ),
    ):
        m_mut = build_after_alert_performance_live_rank_manifest(
            ranking_doc=_base_rank(row_extra),
            movers_doc=base_movers,
            observed_clock=obs_clock,
            expected_code_digest=code_digest,
            mode="prospective_paper",
            now_utc=now,
        )
        assert m_mut.ranking_gate_source_available is False, label
        assert m_mut.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"
        assert m_mut.rows == ()

    # --- R12 #2: Paper routing enforces recursive temporal validation on scanner & embedded docs
    monkeypatch.setattr(
        "tier0_sota.live.ranking_contract.capture_observer_clock_evidence",
        lambda **_k: obs_clock,
    )
    pf_fut_doc = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
        "grand_market_ranking": _base_rank({"mtf_bar_slots": {"1m": {"bar_close_utc": fut_iso}}}),
    }
    pf_fut = paper_farm._paper_scanner_rows(pf_fut_doc, calibration={})
    assert pf_fut["NVDA"]["extreme_mover_eligible"] is False
    assert pf_fut["NVDA"]["shared_gate_eligible"] is False
    assert pf_fut["NVDA"]["shared_ranking_gate_source_available"]
    assert pf_fut["NVDA"]["paper_invalid_time_fields"] == ["bar_close_utc"]

    # --- R12 #3: Malformed canonical pools (entries, early_stage_ignition, first_hint) fail closed
    for canon_pool in (
        "entries",
        "early_stage_ignition_movers",
        "first_hint_unusual_volume_movers",
    ):
        for bad_val in ({}, False, "bad", 123):
            doc_bad: dict[str, Any] = {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": scan_ts.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
                "entries": [{"symbol": "AMD", "last_price": 150.0, "extreme_mover_eligible": True}],
                "early_momentum_movers": [
                    {"symbol": "AMD", "last_price": 150.0, "extreme_mover_eligible": True}
                ],
            }
            doc_bad[canon_pool] = bad_val
            pf_bad = paper_farm._paper_scanner_rows(doc_bad, calibration={})
            assert pf_bad["AMD"]["extreme_mover_eligible"] is False, (canon_pool, bad_val)
            assert pf_bad["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R12 #4: Nonzero-offset datetime rejected; digest-only +01:00 -> INVALID; future captured
    plus1_dt = datetime(2026, 12, 8, 15, 0, 0, tzinfo=timezone(timedelta(hours=1)))
    assert _parse_strict_utc_iso(plus1_dt) is None

    pf_dig_off = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": scan_ts.strftime("%Y-%m-%dT%H:%M:%S+01:00"),
            "active_session": "RTH",
            "scan_code_digest": code_digest,
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [{"symbol": "AMD", "last_price": 150.0, "extreme_mover_eligible": True}],
        },
        calibration={},
    )
    assert pf_dig_off["AMD"]["extreme_mover_eligible"] is False
    assert pf_dig_off["AMD"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    m_fut_cap = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank({}),
        movers_doc=base_movers,
        observed_clock={**obs_clock, "captured_at_utc": fut_iso},
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_fut_cap.ranking_gate_source_available is False
    assert m_fut_cap.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"

    # --- R12 #5: Conflicting feed/pool/stage blocks watched side inheritance & metadata reuse ---
    w_ref = WatchedSqliteAlertV1(
        seq=9,
        symbol="NVDA",
        feed="sip",
        pool="movers",
        stage="confirmed",
        side="SHORT",
        emitted_utc="2026-12-08T15:00:00+00:00",
        scan_id=build_scan_id("2026-12-08T15:00:00+00:00", "a" * 64),
        identity="watched_9",
    )
    for bad_comp in ({"feed": "iex"}, {"pool": "other_pool"}, {"stage": "early"}):
        m_cf = build_after_alert_performance_live_rank_manifest(
            ranking_doc={"top_candidates": [{"symbol": "NVDA", "side": "LONG", "last_price": 110}]},
            watched_alerts=[w_ref],
            open_alerts_by_symbol={
                "NVDA": {
                    "case_id": "cf_1",
                    "scan_id": w_ref.scan_id,
                    "alert_ts_utc": w_ref.emitted_utc,
                    "entry_price": "100.00",
                    **bad_comp,
                }
            },
            latest_prices={"NVDA": Decimal("110.00")},
            mode="prospective_paper",
            now_utc=datetime(2026, 12, 8, 15, 5, 0, tzinfo=UTC),
        )
        assert m_cf.rows[0].open_alert_mtm_bps is None, bad_comp
        assert m_cf.rows[0].watched_alert_identity is None

    # --- R12 #6: Cached row-level opaque scan_id rejected; distinct valid earlier alert scan OK ---
    mdir = tmp_path / "finos_r12"
    mdir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", mdir / "tv_sota_pack")
    earlier_sid = build_scan_id((scan_ts - timedelta(minutes=2)).isoformat(), "b" * 64)
    valid_cache = {
        "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
        "mode": "prospective_paper",
        "generated_at_utc": scan_ts.isoformat(),
        "scan_id": build_scan_id(scan_ts.isoformat(), code_digest),
        "ranking_scan_code_digest": code_digest,
        "ranking_generated_at_utc": scan_ts.isoformat(),
        "rows": [
            {
                "symbol": "NVDA",
                "grand_rank": 1,
                "scan_id": earlier_sid,
                "open_alert_mtm_bps": "95.0",
            }
        ],
    }
    (mdir / "after_alert_performance_live_rank_manifest.json").write_text(
        json.dumps(valid_cache), encoding="utf-8"
    )
    ok_rows = openbb_main._build_live_after_alert_rank_rows()
    assert len(ok_rows) == 1 and ok_rows[0]["scan_id"] == earlier_sid

    opaque_cache = {
        **valid_cache,
        "rows": [{"symbol": "NVDA", "grand_rank": 1, "scan_id": "opaque"}],
    }
    (mdir / "after_alert_performance_live_rank_manifest.json").write_text(
        json.dumps(opaque_cache), encoding="utf-8"
    )
    assert openbb_main._build_live_after_alert_rank_rows() == []

    # --- R12 #7: Builder rejects padded/+01:00 open alert ts & serializes UTC datetime via iso ---
    m_ts = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        open_alerts_by_symbol={
            "PAD": {
                "alert_ts_utc": f" {scan_ts.isoformat()} ",
                "entry_price": "100",
                "side": "LONG",
            },
            "OFF": {
                "alert_ts_utc": scan_ts.strftime("%Y-%m-%dT%H:%M:%S+01:00"),
                "entry_price": "100",
                "side": "LONG",
            },
            "OKDT": {"alert_ts_utc": scan_ts, "entry_price": "100", "side": "LONG"},
        },
        latest_prices={"OKDT": Decimal("105")},
        mode="prospective_paper",
        now_utc=now,
    )
    assert [r.symbol for r in m_ts.rows] == ["OKDT"]
    assert m_ts.rows[0].open_alert_ts_utc == scan_ts.isoformat()
    assert _parse_strict_utc_iso(m_ts.rows[0].open_alert_ts_utc) == scan_ts

    # --- R12 #8: Attribute-based from_attributes=True rejects bool/float horizon_minutes ---
    for bad_hm in (True, 1.0, 15.0):
        obj = SimpleNamespace(
            horizon_minutes=bad_hm,
            horizon_label="+60m",
            n_graded=1,
            n_wins=1,
            n_losses=0,
            gross_profit_bps=Decimal("10"),
            gross_loss_bps=Decimal("0"),
            mean_bps=Decimal("10"),
            profit_factor=None,
        )
        with pytest.raises(ValidationError, match="exact integer"):
            SipHorizonStats.model_validate(obj, from_attributes=True)


def test_codex_r13_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 8 Codex Round-13 P1/P2 closures end-to-end with positive controls."""
    import sqlite3

    from tier0_sota.live import paper_farm
    from tier0_sota.live.after_alert_manifest import (
        WatchedSqliteAlertV1,
        parse_canonical_scan_id,
    )
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
    )
    from tier0_sota.live.sip_outcome_grader import SipHorizonStats
    from tier0_sota.openbb_backend import main as openbb_main
    from tier0_sota.terminal import radar as radar_mod
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    code_digest, error = verify_release_code_digest()
    assert code_digest is not None and error is None
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    fut_iso = (now + timedelta(minutes=5)).isoformat()
    valid_sid = build_scan_id(scan_ts.isoformat(), code_digest)

    def _base_rank(row_extra: dict[str, Any] | None = None, **doc_extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                    **(row_extra or {}),
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **doc_extra,
        }

    # --- R13 #1: ObserverCycle.evidence() replacement_visible_utc dict accepted; future fails ---
    good_obs_ev = {
        "activation_utc": (scan_ts - timedelta(seconds=2)).isoformat(),
        "replacement_visible_utc": {
            "movers": (scan_ts - timedelta(seconds=1)).isoformat(),
            "ranking": scan_ts.isoformat(),
        },
    }
    good_movers = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "observer_cycle": good_obs_ev,
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    m_vis_ok = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(),
        movers_doc=good_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_vis_ok.ranking_gate_source_available is True
    assert m_vis_ok.rows[0].shared_gate_eligible is True

    bad_movers_vis = {
        **good_movers,
        "observer_cycle": {
            **good_obs_ev,
            "replacement_visible_utc": {"movers": fut_iso},
        },
    }
    m_vis_bad = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(),
        movers_doc=bad_movers_vis,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_vis_bad.ranking_gate_source_available is False
    assert m_vis_bad.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"

    # --- R13 #2: Malformed SCAN_ROW_COLLECTION_KEYS cannot erase explicit structural disarm ---
    for extra_bad_key, bad_val in (
        ("rows", {}),
        ("full_market_top_movers", False),
        ("unusual_volume_anomalies", 123),
    ):
        ungov_disarmed: dict[str, Any] = {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": scan_ts.isoformat(),
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
            extra_bad_key: bad_val,
            "grand_market_ranking": {
                "schema_version": "tier0.grand-market-ranking.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "risk_kernel_sha256": RISK_KERNEL_SHA256,
                "top_candidates": [
                    {"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}
                ],
                "disarmed_symbols": ["NVDA"],
                "disarmed_candidates": [{"symbol": "NVDA", "disarm_reasons": ["DILUTION_RISK"]}],
            },
        }
        pf_res = paper_farm._paper_scanner_rows(ungov_disarmed, calibration={})
        assert pf_res["NVDA"]["extreme_mover_eligible"] is False, (extra_bad_key, bad_val)
        assert pf_res["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R13 #3: Embedded malformed collections/elements/disarmed_symbols -> UNAVAILABLE_INVALID
    monkeypatch.setattr(
        "tier0_sota.live.ranking_contract.capture_observer_clock_evidence",
        lambda **_k: obs_clock,
    )
    for emb_patch in (
        {"disarmed_candidates": 123},
        {"disarmed_symbols": "NVDA"},
        {"tracks": {"early_ignition": [123]}},
        {"disarmed_candidates": [123]},
        {"top_candidates": [False]},
    ):
        pf_emb = paper_farm._paper_scanner_rows(
            {
                **good_movers,
                "grand_market_ranking": {**_base_rank(), **emb_patch},
            },
            calibration={},
        )
        unreadable = emb_patch in ({"disarmed_candidates": 123}, {"disarmed_symbols": "NVDA"})
        assert pf_emb["NVDA"]["extreme_mover_eligible"] is not unreadable, emb_patch
        assert pf_emb["NVDA"]["shared_gate_eligible"] is not unreadable, emb_patch
        if unreadable:
            assert pf_emb["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R13 #4: Radar enforces recursive temporal bounds on future producer_finality ---
    monkeypatch.setattr(radar_mod, "capture_observer_clock_evidence", lambda **_k: obs_clock)
    rad_dir = tmp_path / "radar_r13"
    rad_dir.mkdir()
    manifest = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r13-temporal-test",
        focused_symbol="NVDA",
        ranking_status="CURRENT",
        symbol_focus_bus=SymbolFocusBus(
            focused_symbol="NVDA",
            available_symbols=("NVDA",),
        ),
    )
    rad_doc = radar_mod.build_linked_radar_rows(
        manifest=manifest,
        manifest_dir=rad_dir,
        ranking_manifest=_base_rank(
            {"mtf_bar_slots": {"1m": {"producer_finality": {"bar_close_utc": fut_iso}}}}
        ),
    )
    assert rad_doc["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_TEMPORAL_VIOLATION"
    assert rad_doc["rows"][0]["eligible"] is False
    assert rad_doc["rows"][0]["shared_gate_eligible"] is False

    # --- R13 #5: Digest-stamped no-embedded future bar_close_utc -> TEMPORAL; bad gen -> INVALID
    pf_no_emb_fut = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": scan_ts.isoformat(),
            "active_session": "RTH",
            "scan_code_digest": code_digest,
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [
                {
                    "symbol": "NVDA",
                    "last_price": 150.0,
                    "extreme_mover_eligible": True,
                    "mtf_bar_slots": {"1m": {"bar_close_utc": fut_iso}},
                }
            ],
        },
        calibration={},
    )
    assert pf_no_emb_fut["NVDA"]["extreme_mover_eligible"] is False
    assert pf_no_emb_fut["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_MISSING"
    assert pf_no_emb_fut["NVDA"]["paper_invalid_time_fields"] == ["bar_close_utc"]

    pf_bad_gen = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": "not-a-timestamp",
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
        },
        calibration={},
    )
    assert pf_bad_gen["NVDA"]["extreme_mover_eligible"] is False
    assert pf_bad_gen["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R13 #6: Mismatched open_alert symbol & contradictory SQLite identity rejected ---
    w_nvda = WatchedSqliteAlertV1(
        seq=12,
        symbol="NVDA",
        feed="sip",
        pool="movers",
        stage="confirmed",
        side="SHORT",
        entry_price=Decimal("100.00"),
        emitted_utc=scan_ts.isoformat(),
        scan_id=valid_sid,
        identity=json.dumps([valid_sid, "sip", "movers", "NVDA", "confirmed"]),
    )
    m_sym_mismatch = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"top_candidates": [{"symbol": "NVDA", "side": "LONG", "last_price": 110.0}]},
        watched_alerts=[w_nvda],
        open_alerts_by_symbol={
            "NVDA": {
                "symbol": "AMD",
                "case_id": "bad_sym_1",
                "scan_id": valid_sid,
                "alert_ts_utc": scan_ts.isoformat(),
                "entry_price": "100.00",
            }
        },
        latest_prices={"NVDA": Decimal("110.00")},
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_sym_mismatch.rows[0].has_open_alert is False
    assert m_sym_mismatch.rows[0].open_alert_mtm_bps is None

    bad_db = tmp_path / "contradictory_watched.sqlite3"
    con_b = sqlite3.connect(str(bad_db))
    con_b.execute(
        "CREATE TABLE alerts (seq INTEGER PRIMARY KEY, identity TEXT, emitted TEXT, "
        "feed TEXT, pool TEXT, payload TEXT)"
    )
    con_b.execute(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
        (
            1,
            json.dumps([valid_sid, "sip", "movers", "NVDA", "confirmed"]),
            scan_ts.isoformat(),
            "iex",  # contradicts identity feed "sip"!
            "movers",
            json.dumps({"symbol": "NVDA", "side": "SHORT", "entry_price": "100.00"}),
        ),
    )
    con_b.commit()
    con_b.close()
    assert load_watched_sqlite_alerts(bad_db) == ()

    # --- R13 #7: Canonical scan_id enforced in builder & watched-alert fallback ---
    assert parse_canonical_scan_id("opaque", mode="prospective_paper", as_of_utc=now) is None
    assert parse_canonical_scan_id(valid_sid, mode="prospective_paper", as_of_utc=now) is not None

    opaque_db = tmp_path / "opaque_watched.sqlite3"
    con_o = sqlite3.connect(str(opaque_db))
    con_o.execute(
        "CREATE TABLE alerts (seq INTEGER PRIMARY KEY, identity TEXT, emitted TEXT, "
        "feed TEXT, pool TEXT, payload TEXT)"
    )
    con_o.execute(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
        (
            1,
            json.dumps(["opaque-scan-id", "sip", "movers", "NVDA", "confirmed"]),
            scan_ts.isoformat(),
            "sip",
            "movers",
            json.dumps({"symbol": "NVDA", "side": "LONG", "entry_price": "100.00"}),
        ),
    )
    con_o.commit()
    con_o.close()
    mdir = tmp_path / "finos_r13"
    mdir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", mdir / "tv_sota_pack")
    monkeypatch.setattr(openbb_main, "_resolve_watched_sqlite_path", lambda: opaque_db)
    assert openbb_main._build_live_after_alert_rank_rows() == []

    # --- R13 #8: Stateful @property returning 60, 60, True is snapshotted once (no TOCTOU) ---
    class _StatefulHorizon:
        def __init__(self) -> None:
            self._reads = 0
            self.horizon_label = "+60m"
            self.n_graded = 1
            self.n_wins = 1
            self.n_losses = 0
            self.gross_profit_bps = Decimal("10")
            self.gross_loss_bps = Decimal("0")
            self.mean_bps = Decimal("10")
            self.profit_factor = None

        @property
        def horizon_minutes(self) -> Any:
            self._reads += 1
            return 60 if self._reads <= 2 else True

    sh = _StatefulHorizon()
    parsed_sh = SipHorizonStats.model_validate(sh, from_attributes=True)
    assert sh._reads == 1
    assert parsed_sh.horizon_minutes == 60
    assert parsed_sh.horizon_label == "+60m"


def test_codex_r14_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 9 Codex Round-14 P1/P2 closures end-to-end with positive controls."""
    import sqlite3

    from pydantic import ValidationError

    from tier0_sota.live import paper_farm
    from tier0_sota.live.after_alert_manifest import WatchedSqliteAlertV1
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
    )
    from tier0_sota.live.sip_outcome_grader import SipHorizonStats
    from tier0_sota.terminal import radar as radar_mod
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    code_digest, error = verify_release_code_digest()
    assert code_digest is not None and error is None
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    fut_iso = (now + timedelta(minutes=5)).isoformat()
    valid_sid = build_scan_id(scan_ts.isoformat(), code_digest)
    fut_sid = build_scan_id(fut_iso, code_digest)

    def _rank_doc(**extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **extra,
        }

    base_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }

    # --- R14 #1: replacement_visible_utc=None fails closed on manifest & paper ---
    monkeypatch.setattr(
        "tier0_sota.live.ranking_contract.capture_observer_clock_evidence",
        lambda **_k: obs_clock,
    )
    null_vis_movers = {**base_movers, "observer_cycle": {"replacement_visible_utc": None}}
    m_nv = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_rank_doc(),
        movers_doc=null_vis_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_nv.ranking_gate_source_available is False
    assert m_nv.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"
    pf_nv = paper_farm._paper_scanner_rows(
        {**null_vis_movers, "grand_market_ranking": _rank_doc()}, calibration={}
    )
    assert pf_nv["NVDA"]["extreme_mover_eligible"] is False
    assert pf_nv["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_TEMPORAL_VIOLATION"

    # --- R14 #2: Tuple collections (rows=(), disarmed_symbols=("NVDA",)) preserve disarm ---
    for tup_outer, tup_emb in (
        ({"rows": ()}, {"disarmed_symbols": ["NVDA"]}),
        ({}, {"disarmed_symbols": ("NVDA",)}),
    ):
        pf_tup = paper_farm._paper_scanner_rows(
            {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": scan_ts.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
                "entries": [
                    {"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}
                ],
                **tup_outer,
                "grand_market_ranking": {
                    "schema_version": "tier0.grand-market-ranking.v1",
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "risk_kernel_sha256": RISK_KERNEL_SHA256,
                    "top_candidates": [
                        {"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}
                    ],
                    "disarmed_candidates": [
                        {"symbol": "NVDA", "disarm_reasons": ["DILUTION_RISK"]}
                    ],
                    **tup_emb,
                },
            },
            calibration={},
        )
        assert pf_tup["NVDA"]["extreme_mover_eligible"] is False, (tup_outer, tup_emb)

    # --- R14 #3: Unstamped embedded ranking with broken schema_version fails closed ---
    pf_broken_emb = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": scan_ts.isoformat(),
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
            "grand_market_ranking": {
                "schema_version": "broken",
                "disarmed_symbols": ["NVDA"],
                "disarmed_candidates": [{"symbol": "NVDA", "disarm_reasons": ["DILUTION_RISK"]}],
            },
        },
        calibration={},
    )
    assert pf_broken_emb["NVDA"]["extreme_mover_eligible"] is False
    assert pf_broken_emb["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # One malformed list member leaves the other paper candidates intact.
    for emb_pool in (
        "entries",
        "early_stage_ignition_movers",
        "first_hint_unusual_volume_movers",
        "early_momentum_movers",
        "fast_snapshot_top_movers",
    ):
        pf_ep = paper_farm._paper_scanner_rows(
            {**base_movers, "grand_market_ranking": _rank_doc(**{emb_pool: [123]})},
            calibration={},
        )
        assert pf_ep["NVDA"]["extreme_mover_eligible"] is True, emb_pool
        assert pf_ep["NVDA"]["shared_gate_eligible"] is True, emb_pool

    # --- R14 #5: Radar validates caller-supplied ranking_rows alongside embedded disk ranking ---
    rad_dir = tmp_path / "radar_r14"
    rad_dir.mkdir()
    (rad_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({**base_movers, "grand_market_ranking": _rank_doc()}), encoding="utf-8"
    )
    monkeypatch.setattr(radar_mod, "capture_observer_clock_evidence", lambda **_k: obs_clock)
    tm_r14 = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r14-caller-rows",
        focused_symbol="NVDA",
        ranking_status="CURRENT",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="NVDA", available_symbols=("NVDA",)),
    )
    rad_r14 = radar_mod.build_linked_radar_rows(
        manifest=tm_r14,
        manifest_dir=rad_dir,
        ranking_rows=[
            {
                "symbol": "NVDA",
                "eligible": True,
                "mtf_bar_slots": {"1m": {"producer_finality": {"bar_close_utc": fut_iso}}},
            }
        ],
    )
    assert rad_r14["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_TEMPORAL_VIOLATION"
    assert rad_r14["rows"][0]["eligible"] is False
    assert rad_r14["rows"][0]["shared_gate_eligible"] is False

    # --- R14 #6: Invalid generated_at_utc + catalyst factor returns UNAVAILABLE_INVALID (no raise)
    pf_cat_bad = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": "not-a-timestamp",
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [
                {
                    "symbol": "NVDA",
                    "last_price": 150.0,
                    "extreme_mover_eligible": True,
                    "catalyst_factor": {
                        "symbol": "NVDA",
                        "known_at_ns": 1_700_000_000_000_000_000,
                        "prewall_enforced": True,
                    },
                }
            ],
        },
        calibration={},
    )
    assert pf_cat_bad["NVDA"]["extreme_mover_eligible"] is False
    assert pf_cat_bad["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R14 #7: 4-component SQLite identity, null id scan + future payload scan, scan_id=None ---
    w_fut_id = WatchedSqliteAlertV1(
        seq=20,
        symbol="NVDA",
        feed="sip",
        pool="movers",
        stage="confirmed",
        side="SHORT",
        entry_price=Decimal("100.00"),
        emitted_utc=scan_ts.isoformat(),
        scan_id=None,
        identity=json.dumps([fut_sid, "sip", "movers", "NVDA", "confirmed"]),
    )
    m_fid = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"top_candidates": [{"symbol": "NVDA", "side": "LONG", "last_price": 110.0}]},
        watched_alerts=[w_fut_id],
        latest_prices={"NVDA": Decimal("110.00")},
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_fid.rows[0].open_alert_mtm_bps is None

    bad4_db = tmp_path / "bad4_watched.sqlite3"
    con4 = sqlite3.connect(str(bad4_db))
    con4.execute(
        "CREATE TABLE alerts (seq INTEGER PRIMARY KEY, identity TEXT, emitted TEXT, "
        "feed TEXT, pool TEXT, payload TEXT)"
    )
    con4.execute(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
        (
            1,
            json.dumps([valid_sid, "sip", "movers", "AMD"]),  # only 4 components!
            scan_ts.isoformat(),
            "sip",
            "movers",
            json.dumps({"symbol": "NVDA", "side": "SHORT", "entry_price": "100.00"}),
        ),
    )
    con4.execute(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
        (
            2,
            json.dumps([None, "sip", "movers", "NVDA", "confirmed"]),
            scan_ts.isoformat(),
            "sip",
            "movers",
            json.dumps(
                {"symbol": "NVDA", "side": "SHORT", "entry_price": "100.00", "scan_id": "opaque"}
            ),
        ),
    )
    con4.commit()
    con4.close()
    assert load_watched_sqlite_alerts(bad4_db) == ()

    # --- R14 #8: Lowercase watched symbol normalized -> single row & rejected open suppresses MTM
    w_lower = WatchedSqliteAlertV1(
        seq=21,
        symbol="nvda",
        feed="sip",
        pool="movers",
        stage="confirmed",
        side="SHORT",
        entry_price=Decimal("100.00"),
        emitted_utc=scan_ts.isoformat(),
        scan_id=valid_sid,
        identity=json.dumps([valid_sid, "sip", "movers", "NVDA", "confirmed"]),
    )
    assert w_lower.symbol == "NVDA"
    m_low = build_after_alert_performance_live_rank_manifest(
        ranking_doc={"top_candidates": [{"symbol": "NVDA", "side": "LONG", "last_price": 110.0}]},
        watched_alerts=[w_lower],
        open_alerts_by_symbol={
            "NVDA": {
                "symbol": "AMD",
                "scan_id": valid_sid,
                "alert_ts_utc": scan_ts.isoformat(),
                "entry_price": "100.00",
            }
        },
        latest_prices={"NVDA": Decimal("110.00")},
        mode="prospective_paper",
        now_utc=now,
    )
    assert len(m_low.rows) == 1
    assert m_low.rows[0].has_open_alert is False
    assert m_low.rows[0].open_alert_mtm_bps is None

    # --- R14 #9: Existing SipHorizonStats mutated via model_copy re-validates & rejects True ---
    valid_sh = SipHorizonStats(
        horizon_minutes=60,
        horizon_label="+60m",
        n_graded=1,
        n_wins=1,
        n_losses=0,
        gross_profit_bps=Decimal("10"),
        gross_loss_bps=Decimal("0"),
        mean_bps=Decimal("10"),
        profit_factor=None,
    )
    mutated_sh = valid_sh.model_copy(update={"horizon_minutes": True})
    with pytest.raises(ValidationError, match="exact integer"):
        SipHorizonStats.model_validate(mutated_sh)


def test_codex_r15_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 5 Codex Round-15 P1/P2 closures end-to-end."""
    import sqlite3

    from tier0_sota import conviction
    from tier0_sota.live import paper_farm
    from tier0_sota.live.after_alert_manifest import WatchedSqliteAlertV1
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
    )

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    code_digest, error = verify_release_code_digest()
    assert code_digest is not None and error is None
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    fut_iso = (now + timedelta(minutes=5)).isoformat()
    valid_sid = build_scan_id(scan_ts.isoformat(), code_digest)
    fut_sid = build_scan_id(fut_iso, code_digest)

    monkeypatch.setattr(
        "tier0_sota.live.ranking_contract.capture_observer_clock_evidence",
        lambda **_k: obs_clock,
    )

    base_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }

    def _base_rank(**extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **extra,
        }

    # --- R15 #1: Structural DILUTION_RISK disarm in embedded entries/rows/candidates/leaders ---
    for emb_key in (
        "entries",
        "rows",
        "candidates",
        "leaders",
        "early_stage_ignition_movers",
        "first_hint_unusual_volume_movers",
        "early_momentum_movers",
        "fast_snapshot_top_movers",
    ):
        pf_dis = paper_farm._paper_scanner_rows(
            {
                **base_movers,
                "grand_market_ranking": _base_rank(
                    **{
                        emb_key: [
                            {
                                "symbol": "NVDA",
                                "disarmed": True,
                                "disarm_reasons": ["DILUTION_RISK"],
                            }
                        ]
                    }
                ),
            },
            calibration={},
        )
        assert pf_dis["NVDA"]["extreme_mover_eligible"] is False, emb_key
        assert pf_dis["NVDA"]["shared_gate_eligible"] is False, emb_key
        assert pf_dis["NVDA"]["shared_gate_disarmed"] is True, emb_key

    # --- R15 #2: Unstamped scan WITHOUT embedded ranking still enforces DILUTION_RISK disarm ---
    pf_unstamped_dis = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": scan_ts.isoformat(),
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [
                {
                    "symbol": "NVDA",
                    "last_price": 150.0,
                    "disarmed": True,
                    "disarm_reasons": ["DILUTION_RISK"],
                    "extreme_mover_eligible": True,
                }
            ],
        },
        calibration={},
    )
    assert pf_unstamped_dis["NVDA"]["extreme_mover_eligible"] is False
    assert pf_unstamped_dis["NVDA"]["shared_gate_disarmed"] is True
    assert pf_unstamped_dis["NVDA"]["shared_ranking_gate_blocked"] is True

    # Malformed list members and unparseable catalyst rows cannot take down the scan.
    diagnostics: dict[str, Any] = {}
    pf_sc = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "grand_market_ranking": _base_rank(
                leaders=[123],
                top_candidates=[
                    {
                        "symbol": "AMD",
                        "last_price": 120.0,
                        "catalyst_factor": {"broken_catalyst": True},
                    }
                ],
            ),
        },
        calibration={},
        diagnostics=diagnostics,
    )
    assert "AMD" not in pf_sc
    assert diagnostics["malformed_scan_entries"] == 2
    assert pf_sc["NVDA"]["extreme_mover_eligible"] is True

    # --- R15 #4: Invalid generated_at_utc + conviction_universe_rank -> UNAVAILABLE_INVALID ---
    prewall_ns = conviction.PREWALL_CUTOFF_UTC_NS - 86_400 * 1_000_000_000
    conv_rank = {
        "schema_version": conviction.SCHEMA_VERSION,
        "generated_at_ns": prewall_ns,
        "prewall_cutoff_date": "2026-10-15",
        "enforce_prewall": True,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": conviction.RISK_KERNEL_SHA256,
        "unprotected_shares_count": 0,
        "ranked_count": 0,
        "entries": [],
    }
    pf_conv_bad = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": "not-a-timestamp",
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
            "conviction_universe_rank": conv_rank,
        },
        calibration={},
    )
    assert pf_conv_bad["NVDA"]["extreme_mover_eligible"] is False
    assert pf_conv_bad["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"

    # --- R15 #5: Truncated array identity, null scan_id array, & padded scan_id all rejected ---
    bad5_db = tmp_path / "bad5_watched.sqlite3"
    con5 = sqlite3.connect(str(bad5_db))
    con5.execute(
        "CREATE TABLE alerts (seq INTEGER PRIMARY KEY, identity TEXT, emitted TEXT, "
        "feed TEXT, pool TEXT, payload TEXT)"
    )
    con5.executemany(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
        [
            # 1. Truncated JSON array containing future scan ID
            (
                1,
                f'["{fut_sid}", "sip", "movers", "NVDA"',
                scan_ts.isoformat(),
                "sip",
                "movers",
                json.dumps({"symbol": "NVDA", "side": "SHORT", "entry_price": "100.00"}),
            ),
            # 2. 5-component array with null scan_id and no payload scan_id
            (
                2,
                json.dumps([None, "sip", "movers", "AMD", "confirmed"]),
                scan_ts.isoformat(),
                "sip",
                "movers",
                json.dumps({"symbol": "AMD", "side": "SHORT", "entry_price": "100.00"}),
            ),
            # 3. Whitespace-padded scan_id inside 5-component array
            (
                3,
                json.dumps([f" {valid_sid} ", "sip", "movers", "MSFT", "confirmed"]),
                scan_ts.isoformat(),
                "sip",
                "movers",
                json.dumps({"symbol": "MSFT", "side": "SHORT", "entry_price": "100.00"}),
            ),
        ],
    )
    con5.commit()
    con5.close()
    assert load_watched_sqlite_alerts(bad5_db) == ()

    # Direct in-memory construction of all 3 malformed watched alerts also rejected by builder
    bad_mem_watched = [
        WatchedSqliteAlertV1(
            seq=1,
            symbol="NVDA",
            feed="sip",
            pool="movers",
            stage="confirmed",
            side="SHORT",
            entry_price=Decimal("100.00"),
            emitted_utc=scan_ts.isoformat(),
            scan_id=None,
            identity=f'["{fut_sid}", "sip", "movers", "NVDA"',
        ),
        WatchedSqliteAlertV1(
            seq=2,
            symbol="AMD",
            feed="sip",
            pool="movers",
            stage="confirmed",
            side="SHORT",
            entry_price=Decimal("100.00"),
            emitted_utc=scan_ts.isoformat(),
            scan_id=None,
            identity=json.dumps([None, "sip", "movers", "AMD", "confirmed"]),
        ),
        WatchedSqliteAlertV1(
            seq=3,
            symbol="MSFT",
            feed="sip",
            pool="movers",
            stage="confirmed",
            side="SHORT",
            entry_price=Decimal("100.00"),
            emitted_utc=scan_ts.isoformat(),
            scan_id=f" {valid_sid} ",
            identity=json.dumps([f" {valid_sid} ", "sip", "movers", "MSFT", "confirmed"]),
        ),
    ]
    m_bad5 = build_after_alert_performance_live_rank_manifest(
        ranking_doc={},
        watched_alerts=bad_mem_watched,
        latest_prices={"NVDA": Decimal("110"), "AMD": Decimal("110"), "MSFT": Decimal("110")},
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_bad5.rows == ()


def test_codex_r16_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 5 Codex Round-16 P1/P2 closures end-to-end."""
    import sqlite3

    from tier0_sota.live import paper_farm
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
    )
    from tier0_sota.openbb_backend import main as openbb_main
    from tier0_sota.terminal import radar as radar_mod
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    code_digest = "e" * 64
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    valid_sid = build_scan_id(scan_ts.isoformat(), code_digest)
    monkeypatch.setattr(
        "tier0_sota.live.ranking_contract.capture_observer_clock_evidence",
        lambda **_k: obs_clock,
    )
    monkeypatch.setattr(radar_mod, "capture_observer_clock_evidence", lambda **_k: obs_clock)

    # --- R16 #1: Unstamped outer disarm handles id-only, string disarm_reasons, & explicit flag
    for variant in (
        {"id": "NVDA", "disarm_reasons": ["DILUTION_RISK"]},
        {"symbol": "NVDA", "disarm_reasons": "DILUTION_RISK"},
        {
            "symbol": "NVDA",
            "disarmed": True,
            "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"],
        },
    ):
        pf_u = paper_farm._paper_scanner_rows(
            {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": scan_ts.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
                "entries": [
                    {"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}
                ],
                "rows": [variant],
            },
            calibration={},
        )
        assert pf_u["NVDA"]["extreme_mover_eligible"] is False, variant
        assert pf_u["NVDA"]["shared_gate_disarmed"] is True, variant

    # --- R16 #2: Feedback exemption in disarmed_candidates NEVER masks leaders disarmed=True ---
    base_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    rank_with_leader_disarm = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": scan_ts.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "top_candidates": [
            {
                "symbol": "NVDA",
                "grand_rank": 1,
                "grand_rank_score": 91.0,
                "side": "LONG",
                "eligible": True,
                "extreme_mover_eligible": True,
            }
        ],
        "leaders": [{"symbol": "NVDA", "disarmed": True}],
        "disarmed_symbols": [],
        "disarmed_candidates": [
            {"symbol": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]}
        ],
    }
    pf_fb_mask = paper_farm._paper_scanner_rows(
        {**base_movers, "grand_market_ranking": rank_with_leader_disarm}, calibration={}
    )
    assert pf_fb_mask["NVDA"]["shared_gate_disarmed"] is True
    assert pf_fb_mask["NVDA"]["extreme_mover_eligible"] is False

    # --- R16 #3: Embedded leaders DILUTION_RISK blocks ALL 4 consumers identically ---
    rank_leader_dil = {
        **rank_with_leader_disarm,
        "leaders": [{"symbol": "NVDA", "disarm_reasons": ["DILUTION_RISK"]}],
        "disarmed_candidates": [],
    }
    m_all = build_after_alert_performance_live_rank_manifest(
        ranking_doc=rank_leader_dil,
        movers_doc=base_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_all.rows[0].shared_gate_disarmed is True
    assert m_all.rows[0].shared_gate_eligible is False

    rad_dir = tmp_path / "rad_r16"
    rad_dir.mkdir()
    tm = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r16-unified-gate",
        focused_symbol="NVDA",
        ranking_status="CURRENT",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="NVDA", available_symbols=("NVDA",)),
    )
    rad_out = radar_mod.build_linked_radar_rows(
        manifest=tm, manifest_dir=rad_dir, ranking_manifest=rank_leader_dil
    )
    assert rad_out["rows"][0]["shared_gate_disarmed"] is True
    assert rad_out["rows"][0]["shared_gate_eligible"] is False

    ob_dir = tmp_path / "ob_r16"
    ob_dir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", ob_dir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", ob_dir / "tv_sota_pack")
    (ob_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({**base_movers, "grand_market_ranking": rank_leader_dil}), encoding="utf-8"
    )
    ob_rows = openbb_main._build_live_after_alert_rank_rows()
    assert ob_rows[0]["shared_gate_disarmed"] is True
    assert ob_rows[0]["shared_gate_eligible"] is False

    # --- R16 #4: Cached row with truncated watched_alert_identity & scan_id=None rejected ---
    ob_cache_dir = tmp_path / "ob_r16_cache"
    ob_cache_dir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", ob_cache_dir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", ob_cache_dir / "tv_sota_pack")
    monkeypatch.setattr(
        openbb_main, "_resolve_watched_sqlite_path", lambda: ob_cache_dir / "none.sqlite3"
    )
    (ob_cache_dir / "after_alert_performance_live_rank_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": AFTER_ALERT_LIVE_RANK_SCHEMA,
                "mode": "prospective_paper",
                "generated_at_utc": scan_ts.isoformat(),
                "scan_id": valid_sid,
                "ranking_scan_code_digest": code_digest,
                "ranking_generated_at_utc": scan_ts.isoformat(),
                "rows": [
                    {
                        "symbol": "NVDA",
                        "grand_rank": 1,
                        "scan_id": None,
                        "watched_alert_identity": f'["{valid_sid}", "sip", "movers"',
                        "open_alert_mtm_bps": "250.0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert openbb_main._build_live_after_alert_rank_rows() == []

    # --- R16 #5: 10,000 '[' nested identity skipped safely without aborting earlier valid alert
    deep_db = tmp_path / "deep_brackets.sqlite3"
    con_d = sqlite3.connect(str(deep_db))
    con_d.execute(
        "CREATE TABLE alerts (seq INTEGER PRIMARY KEY, identity TEXT, emitted TEXT, "
        "feed TEXT, pool TEXT, payload TEXT)"
    )
    con_d.executemany(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                1,
                json.dumps([valid_sid, "sip", "movers", "NVDA", "confirmed"]),
                scan_ts.isoformat(),
                "sip",
                "movers",
                json.dumps({"symbol": "NVDA", "side": "LONG", "entry_price": "100.00"}),
            ),
            (
                2,
                "[" * 10_000,
                scan_ts.isoformat(),
                "sip",
                "movers",
                json.dumps({"symbol": "AMD", "side": "SHORT", "entry_price": "100.00"}),
            ),
        ],
    )
    con_d.commit()
    con_d.close()
    loaded = load_watched_sqlite_alerts(deep_db)
    assert len(loaded) == 1 and loaded[0].symbol == "NVDA"


def test_codex_r17_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 8 unified Codex Round-17 P1/P2 closures with verified positive controls."""
    import sqlite3

    from tier0_sota.live import paper_farm
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
        verify_release_code_digest,
    )
    from tier0_sota.openbb_backend import main as openbb_main
    from tier0_sota.terminal import radar as radar_mod
    from tier0_sota.terminal.manifest import SymbolFocusBus, TerminalManifestV1

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    code_digest, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest is not None
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    valid_sid = build_scan_id(scan_ts.isoformat(), code_digest)
    monkeypatch.setattr(
        "tier0_sota.live.ranking_contract.capture_observer_clock_evidence",
        lambda **_k: obs_clock,
    )
    monkeypatch.setattr(radar_mod, "capture_observer_clock_evidence", lambda **_k: obs_clock)

    def _base_rank(**extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **extra,
        }

    base_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }

    # Verified affirmative baseline controls across Paper Farm (gov & unstamped) & manifest FIRST!
    pf_ctrl = paper_farm._paper_scanner_rows(
        {**base_movers, "grand_market_ranking": _base_rank()}, calibration={}
    )
    assert pf_ctrl["NVDA"]["shared_ranking_gate_source_available"] is True
    assert pf_ctrl["NVDA"]["shared_gate_eligible"] is True
    assert pf_ctrl["NVDA"]["extreme_mover_eligible"] is True

    base_unstamped_movers_r17: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    pf_un_ctrl = paper_farm._paper_scanner_rows(base_unstamped_movers_r17, calibration={})
    assert pf_un_ctrl["NVDA"]["extreme_mover_eligible"] is True

    m_ctrl = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(),
        movers_doc=base_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_ctrl.ranking_gate_source_available is True
    assert m_ctrl.rows[0].shared_gate_eligible is True

    # Ordinary feedback-only Paper Farm positive control BEFORE R17 #1 feedback-bypass mutations!
    pf_ord_fb_ctrl_r17 = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[
                    {"symbol": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]}
                ]
            ),
        },
        calibration={},
    )
    assert pf_ord_fb_ctrl_r17["NVDA"]["extreme_mover_eligible"] is True

    # --- R17 #1: Outer leaders/candidates/grand_ranking/ranked_candidates enforce structural disarm
    for outer_extra in ("leaders", "candidates", "grand_ranking", "ranked_candidates"):
        pf_un = paper_farm._paper_scanner_rows(
            {
                "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
                "generated_at_utc": scan_ts.isoformat(),
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
                "entries": [
                    {"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}
                ],
                outer_extra: [{"symbol": "NVDA", "disarm_reasons": ["DILUTION_RISK"]}],
            },
            calibration={},
        )
        assert pf_un["NVDA"]["extreme_mover_eligible"] is False, outer_extra

        pf_gov = paper_farm._paper_scanner_rows(
            {
                **base_movers,
                outer_extra: [{"symbol": "NVDA", "disarmed": True}],
                "grand_market_ranking": _base_rank(
                    disarmed_candidates=[
                        {"symbol": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]}
                    ]
                ),
            },
            calibration={},
        )
        assert pf_gov["NVDA"]["extreme_mover_eligible"] is False, outer_extra

    # --- R17 #2: Paper Farm does NOT manufacture canonical eligibility from embedded leaders ---
    pf_no_mfg = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "entries": [],
            "grand_market_ranking": _base_rank(
                top_candidates=[{"symbol": "NVDA", "last_price": 150.0}],
                leaders=[{"symbol": "NVDA", "extreme_mover_eligible": True}],
            ),
        },
        calibration={},
    )
    assert pf_no_mfg["NVDA"]["shared_gate_eligible"] is False
    assert pf_no_mfg["NVDA"]["extreme_mover_eligible"] is True

    # --- R17 #3: Cross-scan stamped leaders row forces ineligibility across ALL consumers ---
    rank_cross = _base_rank(
        leaders=[
            {
                "symbol": "NVDA",
                "generated_at_utc": (scan_ts - timedelta(seconds=1)).isoformat(),
                "scan_code_digest": "f" * 64,
            }
        ]
    )
    m_cross = build_after_alert_performance_live_rank_manifest(
        ranking_doc=rank_cross,
        movers_doc=base_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_cross.rows[0].shared_gate_eligible is False

    # --- R17 #4: Malformed native rows=[False] & tracks=[False] -> UNAVAILABLE_INVALID everywhere
    m_bad_tr = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(tracks={"early_ignition": [False]}),
        movers_doc=base_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_bad_tr.ranking_gate_source_available is False
    assert m_bad_tr.ranking_gate_source_reason == "UNAVAILABLE_INVALID"

    m_bad_mv = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(),
        movers_doc={**base_movers, "rows": [False]},
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_bad_mv.ranking_gate_source_available is False
    assert m_bad_mv.ranking_gate_source_reason == "UNAVAILABLE_INVALID"

    # --- R17 #5: Radar enforces caller-supplied ranking_rows extreme_mover_eligible=False ---
    rad_dir = tmp_path / "rad_r17"
    rad_dir.mkdir()
    (rad_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({**base_movers, "grand_market_ranking": _base_rank()}), encoding="utf-8"
    )
    tm_r17 = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r17-caller-forced",
        focused_symbol="NVDA",
        ranking_status="CURRENT",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="NVDA", available_symbols=("NVDA",)),
    )
    rad_ctrl = radar_mod.build_linked_radar_rows(
        manifest=tm_r17,
        manifest_dir=rad_dir,
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
    )
    assert rad_ctrl["shared_ranking_gate"]["ranking_status"] == "CURRENT"
    assert rad_ctrl["rows"][0]["eligible"] is True
    assert rad_ctrl["rows"][0]["shared_gate_eligible"] is True

    rad_forced = radar_mod.build_linked_radar_rows(
        manifest=tm_r17,
        manifest_dir=rad_dir,
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": False}],
    )
    assert rad_forced["rows"][0]["eligible"] is False
    assert rad_forced["rows"][0]["shared_gate_eligible"] is False

    # --- R17 #6: Conflicting embedded ranking inside movers_doc blocks clean ranking_doc ---
    m_conf = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(),
        movers_doc={
            **base_movers,
            "grand_market_ranking": _base_rank(disarmed_symbols=["NVDA"]),
        },
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_conf.ranking_gate_source_available is False
    assert m_conf.rows[0].shared_gate_eligible is False

    # --- R17 #7: Tuple-valued top_candidates preserves grand_rank=1 & matches radar list ---
    tup_rank = _base_rank(
        top_candidates=(
            {
                "symbol": "NVDA",
                "grand_rank": 1,
                "grand_rank_score": 91.0,
                "side": "LONG",
                "eligible": True,
                "extreme_mover_eligible": True,
            },
        )
    )
    m_tup = build_after_alert_performance_live_rank_manifest(
        ranking_doc=tup_rank,
        movers_doc=base_movers,
        observed_clock=obs_clock,
        expected_code_digest=code_digest,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_tup.ranking_gate_source_available is True
    assert m_tup.rows[0].grand_rank == 1
    assert radar_mod._strict_json_equal(tup_rank, _base_rank()) is True

    # --- R17 #8: Deeply nested payload (10,000 '[') & 1-char identity skip cleanly per row ---
    iso_db = tmp_path / "iso_watched.sqlite3"
    con_i = sqlite3.connect(str(iso_db))
    con_i.execute(
        "CREATE TABLE alerts (seq INTEGER PRIMARY KEY, identity TEXT, emitted TEXT, "
        "feed TEXT, pool TEXT, payload TEXT)"
    )
    con_i.executemany(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                1,
                json.dumps([valid_sid, "sip", "movers", "NVDA", "confirmed"]),
                scan_ts.isoformat(),
                "sip",
                "movers",
                json.dumps({"symbol": "NVDA", "side": "LONG", "entry_price": "100.00"}),
            ),
            (
                2,
                json.dumps([valid_sid, "sip", "movers", "AMD", "confirmed"]),
                scan_ts.isoformat(),
                "sip",
                "movers",
                "[" * 10_000,
            ),
            (
                3,
                "x",  # 1-char identity fails min_length=2
                scan_ts.isoformat(),
                "sip",
                "movers",
                json.dumps({"symbol": "MSFT", "side": "LONG", "entry_price": "100.00"}),
            ),
        ],
    )
    con_i.commit()
    con_i.close()
    iso_loaded = load_watched_sqlite_alerts(iso_db)
    assert len(iso_loaded) == 1 and iso_loaded[0].symbol == "NVDA"
    _ = openbb_main  # keep module reference explicit


def test_codex_r18_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 8 Codex Round-18 P1/P2 closures with verified affirmative positive controls."""
    import sqlite3

    from tier0_sota.live import paper_farm
    from tier0_sota.live.after_alert_manifest import evaluate_shared_ranking_gate_unified
    from tier0_sota.live.ranking_contract import (
        MALFORMED_SYMBOL_IDENTITY,
        WHOLE_MARKET_MOVERS_SCHEMA,
        build_scan_id,
        verify_release_code_digest,
    )

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    code_digest, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest is not None
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    valid_sid = build_scan_id(scan_ts.isoformat(), code_digest)
    monkeypatch.setattr(
        "tier0_sota.live.ranking_contract.capture_observer_clock_evidence",
        lambda **_k: obs_clock,
    )

    def _base_rank(**extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **extra,
        }

    base_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }

    # Positive controls FIRST across unified gate, governed Paper Farm, and unstamped Paper Farm!
    g_ctrl = evaluate_shared_ranking_gate_unified(
        ranking_doc=_base_rank(), movers_doc=base_movers, observed_clock=obs_clock
    )
    assert g_ctrl["ranking_status"] == "CURRENT"
    assert g_ctrl["rows"][0]["eligible"] is True
    assert g_ctrl["counts"] == {"total": 1, "eligible": 1, "disarmed": 0}

    pf_gov_ctrl_r18 = paper_farm._paper_scanner_rows(
        {**base_movers, "grand_market_ranking": _base_rank()}, calibration={}
    )
    assert pf_gov_ctrl_r18["NVDA"]["shared_ranking_gate_source_available"] is True
    assert pf_gov_ctrl_r18["NVDA"]["shared_gate_eligible"] is True
    assert pf_gov_ctrl_r18["NVDA"]["extreme_mover_eligible"] is True

    base_unstamped_r18: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    pf_un_ctrl_r18 = paper_farm._paper_scanner_rows(base_unstamped_r18, calibration={})
    assert pf_un_ctrl_r18["NVDA"]["extreme_mover_eligible"] is True

    # --- R18 #1: Outer mover tracks & disarmed_symbols block ALL consumers ---
    for outer_mut in (
        {"disarmed_symbols": ["NVDA"]},
        {"disarmed_symbols": "NVDA"},
        {"tracks": {"early_ignition": [False]}},
        {"tracks": {"x": [{"symbol": "NVDA", "disarmed": True}]}},
        {"tracks": {"x": [{"symbol": "NVDA", "scan_code_digest": "f" * 64}]}},
    ):
        g_m = evaluate_shared_ranking_gate_unified(
            ranking_doc=_base_rank(),
            movers_doc={**base_movers, **outer_mut},
            observed_clock=obs_clock,
        )
        assert g_m["rows"][0]["eligible"] is False, outer_mut
        pf_m = paper_farm._paper_scanner_rows(
            {**base_movers, **outer_mut, "grand_market_ranking": _base_rank()}, calibration={}
        )
        assert pf_m["NVDA"]["extreme_mover_eligible"] is (
            outer_mut == {"tracks": {"early_ignition": [False]}}
        ), outer_mut

    # Ordinary feedback-only Paper Farm positive control BEFORE R18 #2 feedback-bypass mutations!
    pf_ord_fb_ctrl_r18 = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[
                    {"symbol": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]}
                ]
            ),
        },
        calibration={},
    )
    assert pf_ord_fb_ctrl_r18["NVDA"]["extreme_mover_eligible"] is True

    # --- R18 #2: Malformed symbol identity {"symbol":"NVDA","id":"AMD"} never masked by feedback
    for extra_k in ("leaders", "candidates", "grand_ranking", "ranked_candidates"):
        rk = _base_rank(
            **{extra_k: [{"symbol": "NVDA", "id": "AMD"}]},
            disarmed_candidates=[
                {"symbol": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]}
            ],
        )
        g_id = evaluate_shared_ranking_gate_unified(
            ranking_doc=rk, movers_doc=base_movers, observed_clock=obs_clock
        )
        nv_row = next(r for r in g_id["rows"] if r["symbol"] == "NVDA")
        assert MALFORMED_SYMBOL_IDENTITY in nv_row["disarm_reasons"], extra_k
        pf_id = paper_farm._paper_scanner_rows(
            {**base_movers, "grand_market_ranking": rk}, calibration={}
        )
        assert pf_id["NVDA"]["extreme_mover_eligible"] is False, extra_k

    # --- R18 #3: Outer disarmed_candidates=[{"symbol":"NVDA"}] establishes implicit quarantine ---
    g_odc = evaluate_shared_ranking_gate_unified(
        ranking_doc=_base_rank(),
        movers_doc={**base_movers, "disarmed_candidates": [{"symbol": "NVDA"}]},
        observed_clock=obs_clock,
    )
    assert g_odc["rows"][0]["disarmed"] is True and g_odc["rows"][0]["eligible"] is False
    pf_odc = paper_farm._paper_scanner_rows(
        {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": scan_ts.isoformat(),
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
            "disarmed_candidates": [{"symbol": "NVDA"}],
        },
        calibration={},
    )
    assert pf_odc["NVDA"]["extreme_mover_eligible"] is False
    assert pf_odc["NVDA"]["shared_gate_disarmed"] is True

    # --- R18 #4: Malformed standalone_ranking_doc (False, [], 42, "bad") -> UNAVAILABLE_INVALID
    bad_sa_cases: tuple[Any, ...] = (False, [], 42, "bad")
    for bad_sa in bad_sa_cases:
        g_sa = evaluate_shared_ranking_gate_unified(
            ranking_doc=_base_rank(),
            movers_doc=base_movers,
            standalone_ranking_doc=bad_sa,
            observed_clock=obs_clock,
        )
        assert g_sa["ranking_status"] == "UNAVAILABLE_INVALID", bad_sa
        assert g_sa["rows"][0]["eligible"] is False, bad_sa

    # --- R18 #5 & #6: Truthy disarmed=1 & Python datetime stamp block leaders; counts recomputed
    g_d1 = evaluate_shared_ranking_gate_unified(
        ranking_doc=_base_rank(leaders=[{"symbol": "NVDA", "disarmed": 1}]),
        movers_doc=base_movers,
        observed_clock=obs_clock,
    )
    assert g_d1["rows"][0]["disarmed"] is True and g_d1["rows"][0]["eligible"] is False
    assert g_d1["counts"] == {"total": 1, "eligible": 0, "disarmed": 1}

    g_dt = evaluate_shared_ranking_gate_unified(
        ranking_doc=_base_rank(leaders=[{"symbol": "NVDA", "generated_at_utc": scan_ts}]),
        movers_doc=base_movers,
        observed_clock=obs_clock,
    )
    assert g_dt["rows"][0]["forced_ineligible"] is True and g_dt["rows"][0]["eligible"] is False
    assert g_dt["counts"] == {"total": 1, "eligible": 0, "disarmed": 0}

    # --- R18 #7: Invalid UTF-8 CAST(X'FF' AS TEXT) in row 2 never aborts valid row 1 ---
    utf_db = tmp_path / "bad_utf8_watched.sqlite3"
    con_u = sqlite3.connect(str(utf_db))
    con_u.execute(
        "CREATE TABLE alerts (seq INTEGER PRIMARY KEY, identity TEXT, emitted TEXT, "
        "feed TEXT, pool TEXT, payload TEXT)"
    )
    con_u.execute(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?)",
        (
            1,
            json.dumps([valid_sid, "sip", "movers", "NVDA", "confirmed"]),
            scan_ts.isoformat(),
            "sip",
            "movers",
            json.dumps({"symbol": "NVDA", "side": "LONG", "entry_price": "100.00"}),
        ),
    )
    con_u.execute(
        "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, CAST(X'FF' AS TEXT))",
        (
            2,
            json.dumps([valid_sid, "sip", "movers", "AMD", "confirmed"]),
            scan_ts.isoformat(),
            "sip",
            "movers",
        ),
    )
    con_u.commit()
    con_u.close()
    u_loaded = load_watched_sqlite_alerts(utf_db)
    assert len(u_loaded) == 1 and u_loaded[0].symbol == "NVDA"


def test_codex_r19_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 7 Codex Round-19 findings (2 P1 + 5 P2) with full affirmative positive controls."""
    from tier0_sota.live import paper_farm, ranking_contract
    from tier0_sota.live.after_alert_manifest import evaluate_shared_ranking_gate_unified
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        verify_release_code_digest,
    )
    from tier0_sota.terminal import radar, router
    from tier0_sota.terminal.manifest import (
        SymbolFocusBus,
        TerminalManifestV1,
        build_terminal_generation_manifest,
    )

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    earlier_ts = scan_ts - timedelta(seconds=60)
    code_digest_opt, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest_opt is not None
    code_digest = code_digest_opt
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    monkeypatch.setattr(ranking_contract, "capture_observer_clock_evidence", lambda **kw: obs_clock)
    monkeypatch.setattr(radar, "capture_observer_clock_evidence", lambda **kw: obs_clock)

    def _base_rank(**extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                    "disarmer_state": "ARMED_DETERMINISTIC",
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **extra,
        }

    base_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    base_unstamped: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }

    # --- Positive controls FIRST across unstamped PF, governed PF, strong mover PF, manifest ---
    pf_un_ctrl = paper_farm._paper_scanner_rows(base_unstamped, calibration={})
    assert pf_un_ctrl["NVDA"]["extreme_mover_eligible"] is True

    pf_gov_ctrl = paper_farm._paper_scanner_rows(
        {**base_movers, "grand_market_ranking": _base_rank()}, calibration={}
    )
    assert pf_gov_ctrl["NVDA"]["shared_ranking_gate_source_available"] is True
    assert pf_gov_ctrl["NVDA"]["shared_gate_eligible"] is True
    assert pf_gov_ctrl["NVDA"]["extreme_mover_eligible"] is True

    strong_entry = {
        "symbol": "NVDA",
        "last_price": 150.0,
        "extreme_mover_eligible": True,
        "dollar_volume": 25_000_000,
        "tod_rvol": 4.5,
        "spread_bps": 5.0,
        "daily_change_pct": 6.0,
    }
    pf_ord_fb_ctrl_r19 = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[
                    {"symbol": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]}
                ]
            ),
        },
        calibration={},
    )
    assert pf_ord_fb_ctrl_r19["NVDA"]["extreme_mover_eligible"] is True

    pf_strong_fb_ctrl = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "entries": [strong_entry],
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[
                    {"symbol": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]}
                ]
            ),
        },
        calibration={},
    )
    assert pf_strong_fb_ctrl["NVDA"]["extreme_mover_eligible"] is True

    pf_strong_sparse_ctrl = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "entries": [strong_entry],
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[{"symbol": "NVDA", "disarm_reasons": ["SCORE_BELOW_65"]}]
            ),
        },
        calibration={},
    )
    assert pf_strong_sparse_ctrl["NVDA"]["extreme_mover_eligible"] is True

    # --- R19 #1 (P1): Unstamped Paper Farm enforces stamped_other_scan across outer pools & tracks
    for cross_mut in (
        {"tracks": {"x": [{"symbol": "NVDA", "scan_code_digest": "f" * 64}]}},
        {"tracks": {"x": [{"symbol": "NVDA", "generated_at_utc": earlier_ts.isoformat()}]}},
        {"tracks": {"x": [{"symbol": "NVDA", "generated_at_utc": scan_ts}]}},
        {"leaders": [{"symbol": "NVDA", "generated_at_utc": earlier_ts.isoformat()}]},
    ):
        pf_cross = paper_farm._paper_scanner_rows({**base_unstamped, **cross_mut}, calibration={})
        assert pf_cross["NVDA"]["extreme_mover_eligible"] is False, cross_mut
        assert pf_cross["NVDA"]["shared_ranking_gate_blocked"] is True, cross_mut

    # Same-scan matching timestamp in outer track remains eligible (positive control!)
    pf_same_ts = paper_farm._paper_scanner_rows(
        {
            **base_unstamped,
            "tracks": {"x": [{"symbol": "NVDA", "generated_at_utc": scan_ts.isoformat()}]},
        },
        calibration={},
    )
    assert pf_same_ts["NVDA"]["extreme_mover_eligible"] is True

    # --- R19 #2 (P1): Embedded implicit quarantine (id/symbol-only) NEVER masked by feedback
    # or strong-live-mover exemptions!
    pf_id_implicit = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "entries": [strong_entry],
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[
                    {"id": "NVDA"},
                    {"symbol": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]},
                ]
            ),
        },
        calibration={},
    )
    assert pf_id_implicit["NVDA"]["shared_gate_disarmed"] is True
    assert pf_id_implicit["NVDA"]["extreme_mover_eligible"] is False

    pf_strong_implicit = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "entries": [strong_entry],
            "grand_market_ranking": _base_rank(disarmed_candidates=[{"symbol": "NVDA"}]),
        },
        calibration={},
    )
    assert pf_strong_implicit["NVDA"]["shared_gate_disarmed"] is True
    assert pf_strong_implicit["NVDA"]["extreme_mover_eligible"] is False

    # --- R19 #3 (P2): Radar rejects malformed outer tracks/disarmed_symbols even with ranking_rows
    tm_rows = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r19-rows",
        focused_symbol="NVDA",
        ranking_status="CURRENT",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="NVDA", available_symbols=("NVDA",)),
    )
    rows_dir_clean = tmp_path / "radar_rows_clean"
    rows_dir_clean.mkdir()
    (rows_dir_clean / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(base_movers), encoding="utf-8"
    )
    rad_rows_ctrl = radar.build_linked_radar_rows(
        manifest=tm_rows,
        manifest_dir=rows_dir_clean,
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
    )
    assert rad_rows_ctrl["rows"][0]["eligible"] is True

    for bad_outer in ({"tracks": {"x": [False]}}, {"disarmed_symbols": "NVDA"}):
        bad_dir = tmp_path / f"radar_bad_{next(iter(bad_outer))}"
        bad_dir.mkdir()
        (bad_dir / "live_whole_market_movers_manifest.json").write_text(
            json.dumps({**base_movers, **bad_outer}), encoding="utf-8"
        )
        rad_bad = radar.build_linked_radar_rows(
            manifest=tm_rows,
            manifest_dir=bad_dir,
            ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
        )
        assert rad_bad["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID", bad_outer
        assert rad_bad["rows"][0]["eligible"] is False, bad_outer
        assert rad_bad["rows"][0]["disarmer_state"] == "UNAVAILABLE_INVALID", bad_outer

    # --- R19 #4 (P2): Production router movers wrapper accepted & outer restrictions preserved ---
    router_dir = tmp_path / "router_embedded_only"
    router_dir.mkdir()
    gov_movers = {**base_movers, "grand_market_ranking": _base_rank()}
    (router_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(gov_movers), encoding="utf-8"
    )
    loaded_by_router = router._load_default_ranking_doc(router_dir)
    assert isinstance(loaded_by_router, dict)
    tm_router = build_terminal_generation_manifest(
        manifest_dir=router_dir,
        focused_symbol="NVDA",
        asof_utc=now.isoformat(),
        ranking_manifest=loaded_by_router,
    )
    assert tm_router.ranking_status == "CURRENT"
    for caller_arg in (loaded_by_router, None, loaded_by_router["grand_market_ranking"]):
        res_r = radar.build_linked_radar_rows(
            manifest=tm_router,
            manifest_dir=router_dir,
            ranking_manifest=caller_arg,
        )
        assert res_r["shared_ranking_gate"]["ranking_status"] == "CURRENT"
        assert res_r["shared_ranking_gate"]["source_available"] is True
        assert res_r["rows"][0]["eligible"] is True
        assert res_r["rows"][0]["disarmer_state"] == "ARMED_DETERMINISTIC"

    empty_dir = tmp_path / "router_mem_only"
    empty_dir.mkdir()
    # Clean memory-only Radar wrapper positive control BEFORE restricted wrapper mutation!
    res_mem_ctrl = radar.build_linked_radar_rows(
        manifest=tm_router,
        manifest_dir=empty_dir,
        ranking_manifest=gov_movers,
    )
    assert res_mem_ctrl["shared_ranking_gate"]["ranking_status"] == "CURRENT"
    assert res_mem_ctrl["rows"][0]["eligible"] is True

    restricted_wrapper = {**gov_movers, "disarmed_symbols": ["NVDA"]}
    res_mem = radar.build_linked_radar_rows(
        manifest=tm_router,
        manifest_dir=empty_dir,
        ranking_manifest=restricted_wrapper,
    )
    assert res_mem["rows"][0]["eligible"] is False

    tampered_wrapper = {**gov_movers, "entries": []}
    res_div = radar.build_linked_radar_rows(
        manifest=tm_router,
        manifest_dir=router_dir,
        ranking_manifest=tampered_wrapper,
    )
    assert res_div["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID"
    assert res_div["rows"][0]["eligible"] is False

    # --- R19 #5 (P2): Malformed ranking_doc (False, [], 42, "bad") never crashes manifest builder
    m_ctrl = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(),
        movers_doc=base_movers,
        observed_clock=obs_clock,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_ctrl.ranking_gate_source_available is True
    assert m_ctrl.rows[0].shared_gate_eligible is True

    bad_docs: tuple[Any, ...] = (False, [], 42, "bad")
    for bad_doc in bad_docs:
        for clk in (None, obs_clock):
            m_bad = build_after_alert_performance_live_rank_manifest(
                ranking_doc=bad_doc,
                movers_doc=base_movers,
                observed_clock=clk,
                mode="prospective_paper",
                now_utc=now,
            )
            assert m_bad.ranking_gate_source_available is False, (bad_doc, bool(clk))
            assert m_bad.ranking_gate_source_reason == "UNAVAILABLE_INVALID", (bad_doc, bool(clk))

    # --- R19 #6 (P2): Space-separated and 7-fractional-digit UTC instants match native entries ---
    space_ts = scan_ts.strftime("%Y-%m-%d %H:%M:%S+00:00")
    frac7_ts = scan_ts.strftime("%Y-%m-%dT%H:%M:%S.0000000+00:00")
    for fmt_ts in (space_ts, frac7_ts):
        g_native = evaluate_shared_ranking_gate_unified(
            ranking_doc=_base_rank(),
            movers_doc={
                **base_movers,
                "entries": [
                    {
                        "symbol": "NVDA",
                        "last_price": 150.0,
                        "extreme_mover_eligible": True,
                        "generated_at_utc": fmt_ts,
                    }
                ],
            },
            observed_clock=obs_clock,
        )
        g_leader = evaluate_shared_ranking_gate_unified(
            ranking_doc=_base_rank(leaders=[{"symbol": "NVDA", "generated_at_utc": fmt_ts}]),
            movers_doc=base_movers,
            observed_clock=obs_clock,
        )
        g_track = evaluate_shared_ranking_gate_unified(
            ranking_doc=_base_rank(),
            movers_doc={
                **base_movers,
                "tracks": {"x": [{"symbol": "NVDA", "generated_at_utc": fmt_ts}]},
            },
            observed_clock=obs_clock,
        )
        assert g_native["rows"][0]["eligible"] is True, fmt_ts
        assert g_leader["rows"][0]["eligible"] is True, fmt_ts
        assert g_track["rows"][0]["eligible"] is True, fmt_ts


def test_codex_r20_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 6 Codex Round-20 findings (2 P1 + 4 P2) with affirmative positive controls."""
    from tier0_sota.live import paper_farm, ranking_contract
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        verify_release_code_digest,
    )
    from tier0_sota.terminal import radar
    from tier0_sota.terminal.manifest import (
        SymbolFocusBus,
        TerminalManifestV1,
        build_terminal_generation_manifest,
    )

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    earlier_ts = scan_ts - timedelta(seconds=60)
    code_digest_opt, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest_opt is not None
    code_digest = code_digest_opt
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    monkeypatch.setattr(ranking_contract, "capture_observer_clock_evidence", lambda **kw: obs_clock)
    monkeypatch.setattr(radar, "capture_observer_clock_evidence", lambda **kw: obs_clock)

    def _base_rank(**extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                    "disarmer_state": "ARMED_DETERMINISTIC",
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **extra,
        }

    def _unstamped_rank(**extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **extra,
        }

    base_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    base_unstamped: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    strong_entry: dict[str, Any] = {
        "symbol": "NVDA",
        "last_price": 150.0,
        "extreme_mover_eligible": True,
        "dollar_volume": 25_000_000,
        "tod_rvol": 4.5,
        "spread_bps": 5.0,
        "daily_change_pct": 6.0,
    }

    # --- R20 #1 (P1): Unstamped Paper Farm rejects cross-scan occurrences WITH embedded ranking ---
    pf_un_emb_ctrl = paper_farm._paper_scanner_rows(
        {
            **base_unstamped,
            "tracks": {"x": [{"symbol": "NVDA", "generated_at_utc": scan_ts.isoformat()}]},
            "grand_market_ranking": _unstamped_rank(),
        },
        calibration={},
    )
    assert pf_un_emb_ctrl["NVDA"]["extreme_mover_eligible"] is True

    # Embedded ranking + outer occurrence both timestamped T-60s while outer scan is T -> BLOCKED!
    for mut in (
        {
            "entries": [
                {
                    "symbol": "NVDA",
                    "last_price": 150.0,
                    "extreme_mover_eligible": True,
                    "generated_at_utc": earlier_ts.isoformat(),
                }
            ]
        },
        {"leaders": [{"symbol": "NVDA", "generated_at_utc": earlier_ts.isoformat()}]},
        {"tracks": {"x": [{"symbol": "NVDA", "generated_at_utc": earlier_ts.isoformat()}]}},
    ):
        pf_conflict = paper_farm._paper_scanner_rows(
            {
                **base_unstamped,
                **mut,
                "grand_market_ranking": _unstamped_rank(generated_at_utc=earlier_ts.isoformat()),
            },
            calibration={},
        )
        assert pf_conflict["NVDA"]["extreme_mover_eligible"] is False, mut
        # Even when embedded ranking matches T, an outer occurrence at T-60s is STILL blocked!
        pf_outer_stale = paper_farm._paper_scanner_rows(
            {**base_unstamped, **mut, "grand_market_ranking": _unstamped_rank()},
            calibration={},
        )
        assert pf_outer_stale["NVDA"]["extreme_mover_eligible"] is False, mut

    # R21 #6: Independent proof of outer_emb_scan_conflict with completely UNSTAMPED outer entries!
    pf_un_unstamped_ctrl = paper_farm._paper_scanner_rows(
        {**base_unstamped, "grand_market_ranking": _unstamped_rank()},
        calibration={},
    )
    assert pf_un_unstamped_ctrl["NVDA"]["extreme_mover_eligible"] is True

    pf_only_emb_conflict = paper_farm._paper_scanner_rows(
        {
            **base_unstamped,
            "grand_market_ranking": _unstamped_rank(generated_at_utc=earlier_ts.isoformat()),
        },
        calibration={},
    )
    assert (
        pf_only_emb_conflict["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_INVALID"
    )
    assert pf_only_emb_conflict["NVDA"]["extreme_mover_eligible"] is False

    # --- R20 #2 (P1): Explicit disarmed=True in embedded disarmed_candidates NEVER bypassed ---
    pf_ord_fb_ctrl = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[
                    {"id": "NVDA", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]}
                ]
            ),
        },
        calibration={},
    )
    assert pf_ord_fb_ctrl["NVDA"]["extreme_mover_eligible"] is True

    pf_strong_sparse_ctrl = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "entries": [strong_entry],
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[{"id": "NVDA", "disarm_reasons": ["SCORE_BELOW_65"]}]
            ),
        },
        calibration={},
    )
    assert pf_strong_sparse_ctrl["NVDA"]["extreme_mover_eligible"] is True

    pf_exp_fb = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[
                    {
                        "id": "NVDA",
                        "disarmed": True,
                        "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"],
                    }
                ]
            ),
        },
        calibration={},
    )
    assert pf_exp_fb["NVDA"]["shared_gate_disarmed"] is True
    assert pf_exp_fb["NVDA"]["extreme_mover_eligible"] is False

    pf_exp_strong = paper_farm._paper_scanner_rows(
        {
            **base_movers,
            "entries": [strong_entry],
            "grand_market_ranking": _base_rank(
                disarmed_candidates=[
                    {"id": "NVDA", "disarmed": True, "disarm_reasons": ["SCORE_BELOW_65"]}
                ]
            ),
        },
        calibration={},
    )
    assert pf_exp_strong["NVDA"]["shared_gate_disarmed"] is True
    assert pf_exp_strong["NVDA"]["extreme_mover_eligible"] is False

    # --- R20 #3 (P2): Radar enforces caller-wrapper restrictions even WITH ranking_rows ---
    gov_movers = {**base_movers, "grand_market_ranking": _base_rank()}
    mem_dir = tmp_path / "r20_mem_only"
    mem_dir.mkdir()
    tm_mem = build_terminal_generation_manifest(
        manifest_dir=mem_dir,
        focused_symbol="NVDA",
        asof_utc=now.isoformat(),
        ranking_manifest=gov_movers,
    )
    # Clean positive control: memory-only wrapper WITH ranking_rows stays CURRENT & eligible!
    rad_rows_ctrl = radar.build_linked_radar_rows(
        manifest=tm_mem,
        manifest_dir=mem_dir,
        ranking_manifest=gov_movers,
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
    )
    assert rad_rows_ctrl["shared_ranking_gate"]["ranking_status"] == "CURRENT"
    assert rad_rows_ctrl["rows"][0]["eligible"] is True

    rad_rows_dis = radar.build_linked_radar_rows(
        manifest=tm_mem,
        manifest_dir=mem_dir,
        ranking_manifest={**gov_movers, "disarmed_symbols": ["NVDA"]},
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
    )
    assert rad_rows_dis["rows"][0]["eligible"] is False

    rad_rows_bad_tr = radar.build_linked_radar_rows(
        manifest=tm_mem,
        manifest_dir=mem_dir,
        ranking_manifest={**gov_movers, "tracks": {"x": [False]}},
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
    )
    assert rad_rows_bad_tr["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID"
    assert rad_rows_bad_tr["rows"][0]["eligible"] is False

    # Also test plain movers wrapper (no grand_market_ranking) + ranking_rows!
    tm_plain = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r20-plain",
        focused_symbol="NVDA",
        ranking_status="CURRENT",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="NVDA", available_symbols=("NVDA",)),
    )
    rad_plain_ctrl = radar.build_linked_radar_rows(
        manifest=tm_plain,
        manifest_dir=mem_dir,
        ranking_manifest=base_movers,
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
    )
    assert rad_plain_ctrl["rows"][0]["eligible"] is True
    for plain_mut in ({"disarmed_symbols": ["NVDA"]}, {"tracks": {"x": [False]}}):
        rad_plain_bad = radar.build_linked_radar_rows(
            manifest=tm_plain,
            manifest_dir=mem_dir,
            ranking_manifest={**base_movers, **plain_mut},
            ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
        )
        assert rad_plain_bad["rows"][0]["eligible"] is False, plain_mut

    # --- R20 #4 (P2): Radar rejects divergent, JSON-false, or malformed on-disk movers ---
    # Positive control: clean matching disk wrapper stays CURRENT & eligible!
    match_dir = tmp_path / "r20_disk_match"
    match_dir.mkdir()
    (match_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(gov_movers), encoding="utf-8"
    )
    rad_disk_ctrl = radar.build_linked_radar_rows(
        manifest=tm_mem,
        manifest_dir=match_dir,
        ranking_manifest=gov_movers,
    )
    assert rad_disk_ctrl["shared_ranking_gate"]["ranking_status"] == "CURRENT"
    assert rad_disk_ctrl["rows"][0]["eligible"] is True

    other_scan_movers = {
        **gov_movers,
        "generated_at_utc": earlier_ts.isoformat(),
        "disarmed_symbols": ["NVDA"],
    }
    for case_name, raw_content in (
        ("other_scan", json.dumps(other_scan_movers)),
        ("json_false", "false"),
        ("malformed_json", "{not valid json"),
    ):
        d_bad = tmp_path / f"r20_disk_{case_name}"
        d_bad.mkdir()
        (d_bad / "live_whole_market_movers_manifest.json").write_text(raw_content, encoding="utf-8")
        res_bad_disk = radar.build_linked_radar_rows(
            manifest=tm_mem,
            manifest_dir=d_bad,
            ranking_manifest=gov_movers,
        )
        assert res_bad_disk["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID", (
            case_name
        )
        assert res_bad_disk["rows"][0]["eligible"] is False, case_name

    # --- R20 #5 (P2): Downstream consumers accept native space/7-digit occurrence UTC instants ---
    space_ts = scan_ts.strftime("%Y-%m-%d %H:%M:%S+00:00")
    frac7_ts = scan_ts.strftime("%Y-%m-%dT%H:%M:%S.0000000+00:00")
    future_space_ts = (now + timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S+00:00")
    for fmt_ts in (space_ts, frac7_ts):
        mov_fmt = {
            **base_movers,
            "entries": [
                {
                    "symbol": "NVDA",
                    "last_price": 150.0,
                    "extreme_mover_eligible": True,
                    "generated_at_utc": fmt_ts,
                }
            ],
            "tracks": {"x": [{"symbol": "NVDA", "generated_at_utc": fmt_ts}]},
        }
        rk_fmt = _base_rank(leaders=[{"symbol": "NVDA", "generated_at_utc": fmt_ts}])
        m_fmt = build_after_alert_performance_live_rank_manifest(
            ranking_doc=rk_fmt,
            movers_doc=mov_fmt,
            observed_clock=obs_clock,
            mode="prospective_paper",
            now_utc=now,
        )
        assert m_fmt.ranking_gate_source_available is True, fmt_ts
        assert m_fmt.rows[0].shared_gate_eligible is True, fmt_ts

        pf_fmt = paper_farm._paper_scanner_rows(
            {**mov_fmt, "grand_market_ranking": rk_fmt}, calibration={}
        )
        assert pf_fmt["NVDA"]["shared_ranking_gate_source_available"] is True, fmt_ts
        assert pf_fmt["NVDA"]["extreme_mover_eligible"] is True, fmt_ts

        pf_un_fmt = paper_farm._paper_scanner_rows(
            {
                **base_unstamped,
                "tracks": {"x": [{"symbol": "NVDA", "generated_at_utc": fmt_ts}]},
            },
            calibration={},
        )
        assert pf_un_fmt["NVDA"]["extreme_mover_eligible"] is True, fmt_ts

    # Negative control: future space-separated timestamp MUST still fail temporal bounds!
    m_future = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(leaders=[{"symbol": "NVDA", "generated_at_utc": future_space_ts}]),
        movers_doc=base_movers,
        observed_clock=obs_clock,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_future.ranking_gate_source_available is False
    assert m_future.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"


def test_codex_r21_final_closures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Close ALL 6 Codex Round-21 P2 findings with affirmative positive controls first."""
    from tier0_sota.live import ranking_contract
    from tier0_sota.live.after_alert_manifest import _validate_doc_temporal_bounds
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        verify_release_code_digest,
    )
    from tier0_sota.terminal import radar
    from tier0_sota.terminal.manifest import (
        SymbolFocusBus,
        TerminalManifestV1,
        build_terminal_generation_manifest,
    )

    now = datetime.now(UTC).replace(microsecond=0)
    scan_ts = now - timedelta(seconds=5)
    earlier_ts = scan_ts - timedelta(seconds=60)
    code_digest_opt, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest_opt is not None
    code_digest = code_digest_opt
    scan_clock, obs_clock = _make_deterministic_clock_pair(
        scan_ts, code_digest, observer_offset_sec=2
    )
    monkeypatch.setattr(ranking_contract, "capture_observer_clock_evidence", lambda **kw: obs_clock)
    monkeypatch.setattr(radar, "capture_observer_clock_evidence", lambda **kw: obs_clock)

    def _base_rank(**extra: Any) -> dict[str, Any]:
        return {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_ts.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clock,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                    "disarmer_state": "ARMED_DETERMINISTIC",
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
            **extra,
        }

    base_movers: dict[str, Any] = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clock,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    gov_movers = {**base_movers, "grand_market_ranking": _base_rank()}

    # --- R21 #1 (P2): Mismatched disk wrapper fails closed EVEN with ranking_rows & no caller doc
    clean_dir = tmp_path / "r21_clean_disk"
    clean_dir.mkdir()
    (clean_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(gov_movers), encoding="utf-8"
    )
    tm_gov = build_terminal_generation_manifest(
        manifest_dir=clean_dir,
        focused_symbol="NVDA",
        asof_utc=now.isoformat(),
        ranking_manifest=gov_movers,
    )
    # Positive control FIRST
    rad_ctrl = radar.build_linked_radar_rows(
        manifest=tm_gov,
        manifest_dir=clean_dir,
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
    )
    assert rad_ctrl["shared_ranking_gate"]["ranking_status"] == "CURRENT"
    assert rad_ctrl["rows"][0]["eligible"] is True

    mismatched_dir = tmp_path / "r21_mismatched_disk"
    mismatched_dir.mkdir()
    (mismatched_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                **base_movers,
                "generated_at_utc": earlier_ts.isoformat(),
                "disarmed_symbols": ["NVDA"],
            }
        ),
        encoding="utf-8",
    )
    rad_mm_disk = radar.build_linked_radar_rows(
        manifest=tm_gov,
        manifest_dir=mismatched_dir,
        ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
    )
    assert rad_mm_disk["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID"
    assert rad_mm_disk["rows"][0]["eligible"] is False

    # --- R21 #2 (P2): Mismatched caller wrapper fails closed even WITHOUT ranking_rows!
    rad_caller_ctrl = radar.build_linked_radar_rows(
        manifest=tm_gov,
        manifest_dir=clean_dir,
        ranking_manifest=gov_movers,
    )
    assert rad_caller_ctrl["shared_ranking_gate"]["ranking_status"] == "CURRENT"
    assert rad_caller_ctrl["rows"][0]["eligible"] is True

    rad_mm_caller = radar.build_linked_radar_rows(
        manifest=tm_gov,
        manifest_dir=clean_dir,
        ranking_manifest={**gov_movers, "generated_at_utc": earlier_ts.isoformat()},
    )
    assert rad_mm_caller["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID"
    assert rad_mm_caller["rows"][0]["shared_gate_eligible"] is False
    assert rad_mm_caller["rows"][0]["eligible"] is False

    # --- R21 #3 (P2): Malformed embedded mapping ({} or bogus schema_version) in caller OR disk ---
    empty_dir = tmp_path / "r21_empty"
    empty_dir.mkdir()
    tm_plain = TerminalManifestV1(
        asof_utc=now.isoformat(),
        generation_hash="r21-plain",
        focused_symbol="NVDA",
        ranking_status="CURRENT",
        symbol_focus_bus=SymbolFocusBus(focused_symbol="NVDA", available_symbols=("NVDA",)),
    )
    for bad_emb in ({}, {"schema_version": "bogus"}):
        # Caller wrapper case
        rad_bad_c = radar.build_linked_radar_rows(
            manifest=tm_plain,
            manifest_dir=empty_dir,
            ranking_manifest={**base_movers, "grand_market_ranking": bad_emb},
            ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
        )
        assert rad_bad_c["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID", bad_emb
        assert rad_bad_c["rows"][0]["eligible"] is False, bad_emb

        # Disk wrapper case
        d_bad_emb = tmp_path / f"r21_disk_emb_{len(bad_emb)}"
        d_bad_emb.mkdir()
        (d_bad_emb / "live_whole_market_movers_manifest.json").write_text(
            json.dumps({**base_movers, "grand_market_ranking": bad_emb}), encoding="utf-8"
        )
        rad_bad_d = radar.build_linked_radar_rows(
            manifest=tm_plain,
            manifest_dir=d_bad_emb,
            ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
        )
        assert rad_bad_d["shared_ranking_gate"]["ranking_status"] == "UNAVAILABLE_INVALID", bad_emb
        assert rad_bad_d["rows"][0]["eligible"] is False, bad_emb

    # --- R21 #4 (P2): Plain movers wrapper preserves scan identity for matching & stale timestamps
    space_ts = scan_ts.strftime("%Y-%m-%d %H:%M:%S+00:00")
    frac7_ts = scan_ts.strftime("%Y-%m-%dT%H:%M:%S.0000000+00:00")
    for fmt_ts in (scan_ts.isoformat(), space_ts, frac7_ts):
        plain_with_ts = {
            **base_movers,
            "entries": [
                {
                    "symbol": "NVDA",
                    "last_price": 150.0,
                    "extreme_mover_eligible": True,
                    "generated_at_utc": fmt_ts,
                }
            ],
            "tracks": {
                "x": [
                    {
                        "symbol": "NVDA",
                        "generated_at_utc": fmt_ts,
                        "scan_code_digest": code_digest,
                    }
                ]
            },
        }
        rad_plain_ok = radar.build_linked_radar_rows(
            manifest=tm_plain,
            manifest_dir=empty_dir,
            ranking_manifest=plain_with_ts,
            ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
        )
        assert rad_plain_ok["rows"][0]["eligible"] is True, fmt_ts

    for bad_plain_track in (
        {"symbol": "NVDA", "generated_at_utc": earlier_ts.isoformat()},
        {"symbol": "NVDA", "scan_code_digest": "f" * 64},
    ):
        rad_plain_stale = radar.build_linked_radar_rows(
            manifest=tm_plain,
            manifest_dir=empty_dir,
            ranking_manifest={**base_movers, "tracks": {"x": [bad_plain_track]}},
            ranking_rows=[{"symbol": "NVDA", "eligible": True, "extreme_mover_eligible": True}],
        )
        assert rad_plain_stale["rows"][0]["eligible"] is False, bad_plain_track

    # --- R21 #5 (P2): Nested metadata stays strict RFC3339 & sub-microsecond bounds preserved ---
    # 5a: Nested scan_clock_evidence.generated_at_utc inside an occurrence rejects space-separated!
    m_nested_bad = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(
            leaders=[
                {
                    "symbol": "NVDA",
                    "scan_clock_evidence": {"generated_at_utc": space_ts},
                }
            ]
        ),
        movers_doc=base_movers,
        observed_clock=obs_clock,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_nested_bad.ranking_gate_source_available is False
    assert m_nested_bad.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"

    # 5b: Exact .0000000Z <= as_of passes; .0000001Z > exact .000000Z as_of FAILS!
    exact_as_of_zero = now.strftime("%Y-%m-%dT%H:%M:%S.0000000Z")
    exact_as_of_plus = now.strftime("%Y-%m-%dT%H:%M:%S.0000001Z")
    assert _validate_doc_temporal_bounds(
        {"leaders": [{"symbol": "NVDA", "generated_at_utc": exact_as_of_zero}]},
        mode="prospective_paper",
        as_of_utc=now,
    )
    assert not _validate_doc_temporal_bounds(
        {"leaders": [{"symbol": "NVDA", "generated_at_utc": exact_as_of_plus}]},
        mode="prospective_paper",
        as_of_utc=now,
    )

    # 5c: Prewall maximum 2026-10-01T23:59:59.9999991Z exceeds 2026-10-01 -> REJECTED!
    prewall_as_of = datetime(2026, 10, 2, 0, 0, 1, tzinfo=UTC)
    assert _validate_doc_temporal_bounds(
        {"leaders": [{"symbol": "NVDA", "generated_at_utc": "2026-10-01T23:59:59.9999990Z"}]},
        mode="prewall_pit",
        as_of_utc=prewall_as_of,
    )
    assert not _validate_doc_temporal_bounds(
        {"leaders": [{"symbol": "NVDA", "generated_at_utc": "2026-10-01T23:59:59.9999991Z"}]},
        mode="prewall_pit",
        as_of_utc=prewall_as_of,
    )

    # --- R22 #1 (P2): Compact offset (+0000) & comma decimal sub-microsecond bounds ---
    assert _validate_doc_temporal_bounds(
        {
            "leaders": [
                {
                    "symbol": "NVDA",
                    "generated_at_utc": now.strftime("%Y-%m-%dT%H:%M:%S.0000000+0000"),
                }
            ]
        },
        mode="prospective_paper",
        as_of_utc=now,
    )
    for bad_sub_us in (
        now.strftime("%Y-%m-%dT%H:%M:%S.0000001+0000"),
        now.strftime("%Y-%m-%dT%H:%M:%S,0000001+00:00"),
        now.strftime("%Y-%m-%d %H:%M:%S.0000001+00"),
    ):
        assert not _validate_doc_temporal_bounds(
            {"leaders": [{"symbol": "NVDA", "generated_at_utc": bad_sub_us}]},
            mode="prospective_paper",
            as_of_utc=now,
        ), bad_sub_us
    assert not _validate_doc_temporal_bounds(
        {"leaders": [{"symbol": "NVDA", "generated_at_utc": "2026-10-01T23:59:59.9999991+0000"}]},
        mode="prewall_pit",
        as_of_utc=prewall_as_of,
    )

    # --- R22 #2 (P2): Nested governance subtrees NEVER regain occurrence-list privileges ---
    for nested_gov_bad in (
        {
            "leaders": [
                {
                    "symbol": "NVDA",
                    "scan_clock_evidence": {"rows": [{"generated_at_utc": space_ts}]},
                }
            ]
        },
        {
            "leaders": [
                {
                    "symbol": "NVDA",
                    "scan_clock_evidence": {"tracks": {"x": [{"generated_at_utc": space_ts}]}},
                }
            ]
        },
    ):
        m_gov_nested = build_after_alert_performance_live_rank_manifest(
            ranking_doc=_base_rank(**nested_gov_bad),
            movers_doc=base_movers,
            observed_clock=obs_clock,
            mode="prospective_paper",
            now_utc=now,
        )
        assert m_gov_nested.ranking_gate_source_available is False, nested_gov_bad
        assert m_gov_nested.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION", (
            nested_gov_bad
        )

    # --- R23 #1/#2/#3 (P2): Separatorless/fractional offsets, recursive grand_market_ranking,
    # and observer_clock occurrence privileges are ALL rejected fail-closed! ---
    for bad_prewall_iso in (
        "2026-10-01T2359599999991Z",
        "2026-10-01T23:59:59.999999-00:00:00.0000001",
    ):
        assert not _validate_doc_temporal_bounds(
            {"leaders": [{"symbol": "NVDA", "generated_at_utc": bad_prewall_iso}]},
            mode="prewall_pit",
            as_of_utc=prewall_as_of,
        ), bad_prewall_iso

    m_rec_gmr = build_after_alert_performance_live_rank_manifest(
        ranking_doc=_base_rank(
            grand_market_ranking={
                "grand_market_ranking": {"rows": [{"generated_at_utc": space_ts}]}
            }
        ),
        movers_doc=base_movers,
        observed_clock=obs_clock,
        mode="prospective_paper",
        now_utc=now,
    )
    assert m_rec_gmr.ranking_gate_source_available is False
    assert m_rec_gmr.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"

    for bad_obs_extra in (
        {"rows": [{"generated_at_utc": space_ts}]},
        {"tracks": {"x": [{"generated_at_utc": space_ts}]}},
    ):
        m_obs_bad = build_after_alert_performance_live_rank_manifest(
            ranking_doc=_base_rank(),
            movers_doc=base_movers,
            observed_clock={**obs_clock, **bad_obs_extra},
            mode="prospective_paper",
            now_utc=now,
        )
        assert m_obs_bad.ranking_gate_source_available is False, bad_obs_extra
        assert m_obs_bad.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION", (
            bad_obs_extra
        )


def test_codex_r24_auto_captured_observer_clock_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Close Codex R24 P2: auto-captured observer clocks validate identically to explicit clocks."""
    from tier0_sota.live import after_alert_manifest as am_mod
    from tier0_sota.live import ranking_contract as rc
    from tier0_sota.live.after_alert_manifest import AFTER_ALERT_MANIFEST_FILENAME
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        verify_release_code_digest,
    )
    from tier0_sota.openbb_backend import main as openbb_main

    code_digest_opt, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest_opt is not None
    code_digest = code_digest_opt

    def _make_docs(
        scan_t: datetime, scan_clk: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        rk = {
            "schema_version": "tier0.grand-market-ranking.v1",
            "generated_at_utc": scan_t.isoformat(),
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clk,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
            "universe_scanned": 50,
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "grand_rank": 1,
                    "grand_rank_score": 91.0,
                    "side": "LONG",
                    "eligible": True,
                    "extreme_mover_eligible": True,
                }
            ],
            "disarmed_symbols": [],
            "disarmed_candidates": [],
        }
        mv = {
            "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
            "generated_at_utc": scan_t.isoformat(),
            "active_session": "RTH",
            "scan_code_digest": code_digest,
            "scan_clock_evidence": scan_clk,
            "paper_only": True,
            "live_execution_enabled": False,
            "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
            "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
        }
        return rk, mv

    # 1a. Positive control: prewall_pit automatic capture inside prewall (2026-10-01T23:59:59Z)
    ok_now = datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC)
    ok_scan = ok_now - timedelta(seconds=2)
    ok_scan_clk, ok_obs_clk = _make_deterministic_clock_pair(
        ok_scan, code_digest, observer_offset_sec=2
    )
    ok_rk, ok_mv = _make_docs(ok_scan, ok_scan_clk)
    monkeypatch.setattr(am_mod, "capture_observer_clock_evidence", lambda **kw: ok_obs_clk)
    m_ok = build_after_alert_performance_live_rank_manifest(
        ranking_doc=ok_rk,
        movers_doc=ok_mv,
        observed_clock=None,
        mode="prewall_pit",
        now_utc=ok_now,
    )
    assert m_ok.ranking_gate_source_available is True
    assert m_ok.rows[0].shared_gate_eligible is True

    # 1b. Prewall boundary violation via auto-capture (scan=10-01T23:59:59Z, obs=10-02T00:00:01Z)
    bad_now = datetime(2026, 10, 2, 0, 0, 1, tzinfo=UTC)
    bad_scan = bad_now - timedelta(seconds=2)
    bad_scan_clk, bad_obs_clk = _make_deterministic_clock_pair(
        bad_scan, code_digest, observer_offset_sec=2
    )
    bad_rk, bad_mv = _make_docs(bad_scan, bad_scan_clk)
    monkeypatch.setattr(am_mod, "capture_observer_clock_evidence", lambda **kw: bad_obs_clk)
    m_bad_auto = build_after_alert_performance_live_rank_manifest(
        ranking_doc=bad_rk,
        movers_doc=bad_mv,
        observed_clock=None,
        mode="prewall_pit",
        now_utc=bad_now,
    )
    assert m_bad_auto.ranking_gate_source_available is False
    assert m_bad_auto.ranking_gate_source_reason == "UNAVAILABLE_TEMPORAL_VIOLATION"
    assert m_bad_auto.rows == ()

    # 2. OpenBB leaderboard refuses BOTH live eligibility AND cached reuse when auto-captured
    #    observer clock contains malformed nested rows/tracks timestamps!
    now_live = datetime.now(UTC).replace(microsecond=0)
    scan_live = now_live - timedelta(seconds=5)
    live_scan_clk, live_obs_clk = _make_deterministic_clock_pair(
        scan_live, code_digest, observer_offset_sec=2
    )
    live_rk, live_mv = _make_docs(scan_live, live_scan_clk)
    mdir = tmp_path / "openbb_r24"
    mdir.mkdir()
    (mdir / "grand_market_ranking_manifest.json").write_text(json.dumps(live_rk), encoding="utf-8")
    (mdir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(live_mv), encoding="utf-8"
    )
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(am_mod, "capture_observer_clock_evidence", lambda **kw: live_obs_clk)
    cached_m = build_after_alert_performance_live_rank_manifest(
        ranking_doc=live_rk,
        movers_doc=live_mv,
        observed_clock=live_obs_clk,
        mode="prospective_paper",
        now_utc=now_live,
    )
    assert cached_m.ranking_gate_source_available is True
    cached_stamped = cached_m.model_copy(update={"ducklake_snapshot_version": 924924})
    (mdir / AFTER_ALERT_MANIFEST_FILENAME).write_text(
        cached_stamped.model_dump_json(indent=2), encoding="utf-8"
    )
    monkeypatch.setattr(
        openbb_main,
        "_resolve_watched_sqlite_path",
        lambda: tmp_path / "nonexistent_watched.sqlite3",
    )

    # Positive control FIRST: clean observer clock -> cached snapshot reused & eligible!
    monkeypatch.setattr(rc, "capture_observer_clock_evidence", lambda **kw: live_obs_clk)
    clean_rows = openbb_main._build_live_after_alert_rank_rows(
        source="r24_ctrl", channel="tier0:test"
    )
    assert len(clean_rows) == 1
    assert clean_rows[0]["ducklake_snapshot_version"] == 924924
    assert clean_rows[0]["shared_gate_eligible"] is True

    space_ts = scan_live.strftime("%Y-%m-%d %H:%M:%S+00:00")
    for bad_obs_payload in (
        {**live_obs_clk, "rows": [{"generated_at_utc": space_ts}]},
        {**live_obs_clk, "tracks": {"x": [{"generated_at_utc": space_ts}]}},
    ):
        monkeypatch.setattr(
            rc, "capture_observer_clock_evidence", lambda _p=bad_obs_payload, **kw: _p
        )
        bad_rows = openbb_main._build_live_after_alert_rank_rows(
            source="r24_bad", channel="tier0:test"
        )
        assert bad_rows == [], bad_obs_payload


def test_pr411_codex_review_closing_leg_ratchet_stop_and_mature_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Close both PR #411 chatgpt-codex-connector P2 findings with affirmative controls."""
    from scripts.run_wsl_24x5_daemon import AppendOnlyAlertLedger

    from tier0_sota.live.after_alert_manifest import (
        AFTER_ALERT_MANIFEST_FILENAME,
        load_mature_outcomes_from_alert_ledger,
        write_after_alert_performance_live_rank_manifest,
    )
    from tier0_sota.live.ranking_contract import (
        WHOLE_MARKET_MOVERS_SCHEMA,
        verify_release_code_digest,
    )
    from tier0_sota.live.sip_outcome_grader import (
        SipAlertEvent,
        SipBar,
        grade_sip_forward_outcomes,
    )
    from tier0_sota.openbb_backend import main as openbb_main

    # --- Finding #1: Closing leg crossing newly ratcheted stop triggers R_LOCK_TRAIL_STOP ---
    alert_ts = datetime(2026, 9, 15, 19, 55, 0, tzinfo=UTC)  # 15:55 ET (5m before 16:00 ET close)
    rth_close_bar_ts = datetime(2026, 9, 15, 20, 0, 0, tzinfo=UTC)  # 16:00 ET
    long_alert = SipAlertEvent(
        case_id="pr411-closing-leg-long",
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        side="LONG",
        entry_price=Decimal("100.00"),
        natr_pct=Decimal("0.015"),
    )
    # Bar O=100, H=110, L=99, C=101: survives initial stop ~98, ratchets stop >107,
    # then closing leg H=110 -> C=101 MUST exit at R_LOCK_TRAIL_STOP (>107), NOT EOD_CLOSE at 101!
    reversal_bars = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=rth_close_bar_ts,
            open=Decimal("100.00"),
            high=Decimal("110.00"),
            low=Decimal("99.00"),
            close=Decimal("101.00"),
            volume=50000,
            spread_bps=Decimal("4.0"),
        )
    ]
    outs_rev, _ = grade_sip_forward_outcomes([long_alert], reversal_bars, mode="prewall_pit")
    o_rev = outs_rev[0]
    assert o_rev.counterfactual_exit_reason == "R_LOCK_TRAIL_STOP"
    assert o_rev.counterfactual_exit_price is not None
    assert o_rev.counterfactual_exit_price > Decimal("107.00")
    assert o_rev.rule612_stopped_out is False
    assert o_rev.rule612_survival is True

    # Positive control: bar closing ABOVE the ratcheted stop stays EOD_CLOSE at close price!
    hold_bars = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=rth_close_bar_ts,
            open=Decimal("100.00"),
            high=Decimal("110.00"),
            low=Decimal("99.00"),
            close=Decimal("109.50"),
            volume=50000,
            spread_bps=Decimal("4.0"),
        )
    ]
    outs_hold, _ = grade_sip_forward_outcomes([long_alert], hold_bars, mode="prewall_pit")
    o_hold = outs_hold[0]
    assert o_hold.counterfactual_exit_reason == "EOD_CLOSE"
    assert o_hold.counterfactual_exit_price == Decimal("109.50")

    # Symmetric SHORT mirror: entry=100, O=100, H=101, L=90, C=99 -> R_LOCK_TRAIL_STOP (<93)!
    short_alert = SipAlertEvent(
        case_id="pr411-closing-leg-short",
        symbol="AMD",
        alert_ts_utc=alert_ts,
        side="SHORT",
        entry_price=Decimal("100.00"),
        natr_pct=Decimal("0.015"),
    )
    short_rev_bars = [
        SipBar(
            symbol="AMD",
            bar_ts_utc=rth_close_bar_ts,
            open=Decimal("100.00"),
            high=Decimal("101.00"),
            low=Decimal("90.00"),
            close=Decimal("99.00"),
            volume=50000,
            spread_bps=Decimal("4.0"),
        )
    ]
    outs_s, _ = grade_sip_forward_outcomes([short_alert], short_rev_bars, mode="prewall_pit")
    o_s = outs_s[0]
    assert o_s.counterfactual_exit_reason == "R_LOCK_TRAIL_STOP"
    assert o_s.counterfactual_exit_price is not None
    assert o_s.counterfactual_exit_price < Decimal("93.00")

    # --- Finding #2: Daemon SQLite ledger mature outcomes flow into live OpenBB leaderboard ---
    mdir = tmp_path / "openbb_mature_wiring"
    mdir.mkdir()
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", mdir)
    monkeypatch.setattr(
        openbb_main, "_resolve_watched_sqlite_path", lambda: mdir / "nonexistent_watched.sqlite3"
    )
    ledger_path = mdir / "wsl_24x5_alert_ledger.sqlite3"
    monkeypatch.setattr(openbb_main, "_resolve_alert_ledger_sqlite_path", lambda: ledger_path)

    code_digest_opt, digest_err = verify_release_code_digest()
    assert digest_err is None and code_digest_opt is not None
    code_digest = code_digest_opt

    now_live = datetime.now(UTC).replace(microsecond=0)
    # Create a strictly mature prospective_paper alert (emitted & RTH closed on a prior Dec session)
    prior_alert_ts = datetime(2026, 12, 8, 19, 55, 0, tzinfo=UTC)
    prior_close_ts = datetime(2026, 12, 8, 20, 0, 0, tzinfo=UTC)
    prosp_alert = SipAlertEvent(
        case_id="pr411-prosp-mature-nvda",
        symbol="NVDA",
        alert_ts_utc=prior_alert_ts,
        side="LONG",
        entry_price=Decimal("100.00"),
        natr_pct=Decimal("0.015"),
    )
    prosp_bars = [
        SipBar(
            symbol="NVDA",
            bar_ts_utc=prior_close_ts,
            open=Decimal("100.00"),
            high=Decimal("105.00"),
            low=Decimal("99.50"),
            close=Decimal("104.00"),
            volume=80000,
            spread_bps=Decimal("4.0"),
        )
    ]
    prosp_outs, _ = grade_sip_forward_outcomes([prosp_alert], prosp_bars, mode="prospective_paper")
    assert len(prosp_outs) == 1

    ledger = AppendOnlyAlertLedger(ledger_path)
    ledger.append_alerts(
        records=[
            (
                prosp_alert,
                {
                    "case_id": prosp_alert.case_id,
                    "symbol": "NVDA",
                    "side": "LONG",
                    "entry_price": "100.00",
                    "effective_verdict": "ADMIT_HIGH_PF_FOLLOWTHROUGH",
                },
            )
        ],
        mode="prospective_paper",
        feed="sip",
        scan_code_digest=code_digest,
        emitted_at_utc=prior_alert_ts,
    )
    newly_graded, _ = ledger.record_graded_outcomes_detailed(
        prosp_outs, graded_at_utc=prior_close_ts, feed="sip"
    )
    assert newly_graded == 1

    # Verify load_mature_outcomes_from_alert_ledger recovers the full Wave 2 SipForwardOutcome
    loaded_outs = load_mature_outcomes_from_alert_ledger(
        ledger_path, mode="prospective_paper", as_of_utc=now_live
    )
    assert len(loaded_outs) == 1
    assert loaded_outs[0].case_id == prosp_alert.case_id
    assert loaded_outs[0].mfe_bps == Decimal("500.0000")
    assert loaded_outs[0].counterfactual_exit_reason in ("R_LOCK_TRAIL_STOP", "EOD_CLOSE")

    # Verify OpenBB live leaderboard rebuild (no cached JSON yet) picks up mature_outcomes!
    scan_ts = now_live - timedelta(seconds=5)
    scan_clk, obs_clk = _make_deterministic_clock_pair(scan_ts, code_digest, observer_offset_sec=2)
    rk = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": scan_ts.isoformat(),
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clk,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "universe_scanned": 50,
        "top_candidates": [
            {
                "symbol": "NVDA",
                "grand_rank": 1,
                "grand_rank_score": 92.0,
                "side": "LONG",
                "eligible": True,
                "extreme_mover_eligible": True,
            }
        ],
        "disarmed_symbols": [],
        "disarmed_candidates": [],
    }
    mv = {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": scan_ts.isoformat(),
        "active_session": "RTH",
        "scan_code_digest": code_digest,
        "scan_clock_evidence": scan_clk,
        "paper_only": True,
        "live_execution_enabled": False,
        "macro_regime": {"vix_available": True, "stress_vix_level": "15.0"},
        "entries": [{"symbol": "NVDA", "last_price": 150.0, "extreme_mover_eligible": True}],
    }
    (mdir / "grand_market_ranking_manifest.json").write_text(json.dumps(rk), encoding="utf-8")
    (mdir / "live_whole_market_movers_manifest.json").write_text(json.dumps(mv), encoding="utf-8")
    from tier0_sota.live import ranking_contract as rc

    monkeypatch.setattr(rc, "capture_observer_clock_evidence", lambda **kw: obs_clk)
    rows_live = openbb_main._build_live_after_alert_rank_rows(
        source="pr411_live_test", channel="tier0:test"
    )
    assert len(rows_live) == 1
    assert rows_live[0]["symbol"] == "NVDA"
    assert rows_live[0]["mature_alert_count"] == 1
    assert rows_live[0]["mfe_bps"] is not None
    _assert_no_grade_claims(rows_live)
    columns = openbb_main._FINOS_AFTER_ALERT_RANK_COLS
    _assert_no_grade_claims(columns)
    assert "bar-close grade, not yet checked" in str(columns)

    # Verify daemon writer path produces DuckLake snapshot + cached manifest reused by OpenBB!
    aa_built = build_after_alert_performance_live_rank_manifest(
        ranking_doc=rk,
        movers_doc=mv,
        mature_outcomes=loaded_outs,
        observed_clock=obs_clk,
        mode="prospective_paper",
        now_utc=now_live,
    )
    written_m, json_p, _pq_p, _meta = write_after_alert_performance_live_rank_manifest(
        aa_built, manifest_dir=mdir
    )
    assert json_p.name == AFTER_ALERT_MANIFEST_FILENAME
    assert written_m.ducklake_snapshot_version is not None
    legacy = json.loads(json_p.read_text())
    legacy.pop("grade_note", None)
    legacy["rows"][0].update(
        compounding_verdict="PROMOTE",
        net_expectancy_bps="99",
        profit_factor="5",
        rule612_survival="1",
    )
    json_p.write_text(json.dumps(legacy))
    rows_cached = openbb_main._build_live_after_alert_rank_rows(
        source="pr411_cached_test", channel="tier0:test"
    )
    assert len(rows_cached) == 1
    _assert_no_grade_claims(rows_cached)
    assert rows_cached[0]["mature_alert_count"] == 1
    assert rows_cached[0]["ducklake_snapshot_version"] == written_m.ducklake_snapshot_version
