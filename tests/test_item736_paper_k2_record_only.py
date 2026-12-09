"""Regression tests for Item 736 Finding #1: PAPER daily drawdown stop record-only.

Verifies Owner 2026-12-08 20:08 EST authorization (``msg_d4dd7fe3dae6``) and
``NOESIS-EARLY-MOVERS`` frozen spec ``a99fcc0f`` Points #5 & #6:

1. PAPER lane with K2 (-1.50%) breached still latches ``paper_daily_fuse``
   (``breaker_latched=True``), admits new PAPER entries rather than blocking, and
   persists ``taken_under_paper_breaker_override=True`` on ``paper_entry_decisions``
   and ``paper_tca_fills`` (while account restrictions still hard-block).
2. PAPER rapid re-entry and extreme-volume reconcile reverse proceed while K2 is
   tripped; LIVE (``paper_only=False``) remains strictly hard-blocked on both.
3. PAPER lane with NO K2 breach persists ``taken_under_paper_breaker_override=False``.
4. Idempotent DuckDB migration (``ALTER TABLE ... ADD COLUMN IF NOT EXISTS``) cleanly
   upgrades legacy ``paper_entry_decisions`` and ``paper_tca_fills`` tables.
5. ``performance.py`` exports ``breaker_latched=True`` honestly alongside
   ``paper_breaker_record_only=True`` and
   ``paper_entries_under_breaker_record_only_total``, and
   ``merit.summarize_paper_breaker_cohorts`` separates ``all_paper_trades`` vs
   ``strict_k2_filtered_paper_trades`` without altering ``breaker_trips``.
6. LIVE lane (``paper_only=False``) with K2 breached remains 100% hard-blocked on
   entry, rapid re-entry, and extreme-volume reverse while ``risk.py`` is untouched.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from uuid import uuid4

import duckdb
import pytest
from tests.alpaca_sim import DEFAULT_START_UTC, FaultInjectingAlpacaSim

from tier0_sota import conviction as conv
from tier0_sota import risk
from tier0_sota.engine import LIVE_TIERED_VENUE_ID
from tier0_sota.live import execution, merit, performance, runner, scanner
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_LIVE_ACCOUNT = "ALPACA_LIVE1"
_RISK_PY_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _paper_lane(
    directory: Path, client: FaultInjectingAlpacaSim | None = None, **overrides: Any
) -> pf.AlpacaPaperLane:
    directory.mkdir(parents=True, exist_ok=True)
    broker = FaultInjectingAlpacaSim() if client is None else client
    return pf.AlpacaPaperLane(
        "ALPACA_PA1", directory, broker, pf.CrossLaneSymbolLock(), **overrides
    )


def _live_lane(
    directory: Path, client: FaultInjectingAlpacaSim | None = None, **overrides: Any
) -> pf.AlpacaPaperLane:
    directory.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"paper_only": False, "venue_profile": LIVE_TIERED_VENUE_ID}
    kwargs.update(overrides)
    broker = FaultInjectingAlpacaSim(paper=False) if client is None else client
    return pf.AlpacaPaperLane(_LIVE_ACCOUNT, directory, broker, pf.CrossLaneSymbolLock(), **kwargs)


def _climax_reverse_request(symbol: str = "NVDA") -> conv.ExtremeVolumeReconcileInput:
    return conv.ExtremeVolumeReconcileInput.model_validate(
        {
            "symbol": symbol,
            "position_side": "LONG",
            "session": "RTH",
            "current_price": "144",
            "vwap_price": "139",
            "reconcile_level_px": "144.50",
            "natr_pct": "0.015",
            "favorable_r_multiple": "2.80",
            "vwap_extension_natr": "2.40",
            "climax_bar_vol_ratio": "5.50",
            "tod_rvol": "4.20",
            "climax_vol_zscore": "3.80",
            "rejection_wick_ratio": "0.45",
            "failed_continuation": True,
            "at_session_extreme": True,
            "n_reconcile_events": 25,
            "reconcile_reversal_hit_rate": "0.68",
            "etb_available": True,
        }
    )


def _filled_guard(
    lane: pf.AlpacaPaperLane,
    *,
    client_id: str,
    symbol: str = "NVDA",
) -> execution.Guard:
    guard = execution.Guard(
        lane=lane,
        client_id=client_id,
        symbol=symbol,
        side="LONG",
        initial=Decimal("137.20"),
        stop=Decimal("137.20"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=SimpleNamespace(
            id=uuid4(),
            client_order_id=client_id,
            filled_qty="10",
            filled_avg_price="140.00",
            status=SimpleNamespace(value="filled"),
        ),
        child=None,
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as conn:
        pf._ensure_entry_decisions_table(conn)
        conn.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, session, origin) "
            "VALUES (?, ?, 'LONG', 'RTH', 'AUTO_ENTRY')",
            [client_id, symbol],
        )
    return guard


def _trip_k2(lane: pf.AlpacaPaperLane) -> None:
    lane.breaker.update(realized_pnl=Decimal("-1600"))
    assert lane.breaker.tripped is True
    assert lane.breaker.allow_entry() is False


# ---------------------------------------------------------------------------
# 1. PAPER K2 breached -> fuse latches, entry proceeds, override=True persisted
# ---------------------------------------------------------------------------


def test_paper_k2_breach_latches_fuse_admits_entry_and_tags_override(tmp_path: Path) -> None:
    now = DEFAULT_START_UTC  # Wednesday 10:00 ET RTH (future of DuckDB current_timestamp)
    clients = {
        acct: FaultInjectingAlpacaSim(start=now, equity="100000")
        for acct in pf.ALPACA_LANE_PROFILES
    }
    # Breach -1.50% K2 threshold on ALPACA_PA1 (-1.60% daily drawdown).
    pa1_sim = clients["ALPACA_PA1"]
    pa1_sim._cash = Decimal("98400")
    pa1_sim._last_equity = Decimal("100000")
    pa1_sim.set_asset("NVDA", shortable=True, marginable=True)
    pa1_sim.set_price("NVDA", "140.00")

    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    runner.refresh_accounts(farm, now, "RTH", publish=False)
    lane = farm.lanes["ALPACA_PA1"]

    # Fuse must still latch honestly and breaker.allow_entry() remains False.
    assert lane.breaker.tripped is True
    assert lane.breaker.allow_entry() is False
    assert lane.paper_breaker_record_only is True
    assert lane.is_under_paper_breaker_override is True
    assert lane.daily_breaker_allows_entry() is True
    assert pf._paper_lane_available(lane, now.timestamp()) is True
    assert pf.select_situation_lane(farm.lanes, origin="AUTO_ENTRY") is not None

    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        fuse_rows = conn.execute(
            "SELECT day, tripped FROM paper_daily_fuse ORDER BY day"
        ).fetchall()
    assert len(fuse_rows) == 1
    assert fuse_rows[0][0] == now.astimezone(runner.NY).date()
    assert fuse_rows[0][1] is True

    # Entry admission proceeds under record-only mode and records override=True.
    cid = "item736-paper-k2-override-1"
    entry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140.00"),
        natr_pct=Decimal("0.015"),
        client_order_id=cid,
        session="RTH",
        origin="AUTO_ENTRY",
        now_s=now.timestamp(),
    )
    assert entry is not None
    assert entry["taken_under_paper_breaker_override"] is True
    assert lane.counters["paper_entries_under_breaker_record_only_total"] == 1

    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        decision_rows = conn.execute(
            "SELECT client_order_id, taken_under_paper_breaker_override "
            "FROM paper_entry_decisions WHERE client_order_id = ?",
            [cid],
        ).fetchall()
    assert decision_rows == [(cid, True)]

    # Reconcile broker fill -> paper_tca_fills also persists override=True.
    runner.reconcile_fills(lane)
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        fill_rows = conn.execute(
            "SELECT symbol, taken_under_paper_breaker_override FROM paper_tca_fills"
        ).fetchall()
    assert len(fill_rows) >= 1
    assert all(row[1] is True for row in fill_rows)

    # Preset routing still keeps the PAPER lane eligible under K2 record-only.
    bundle = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": now.isoformat(),
            "entries": [
                {
                    "symbol": "AMD",
                    "side": "BUY",
                    "session": "RTH",
                    "price": 120.0,
                    "natr_pct": 0.02,
                }
            ],
        },
        lanes={"ALPACA_PA1": lane},
        playback_manifest_dir=tmp_path,
    )
    assert bundle["top_potential_symbols"][0]["lane_account"] == "ALPACA_PA1"


def test_paper_account_restriction_gate_still_blocks_entries(tmp_path: Path) -> None:
    """Record-only applies ONLY to K2 drawdown, NEVER to broker account restrictions."""
    now = datetime(2026, 12, 8, 16, 0, tzinfo=UTC)
    clients = {
        acct: FaultInjectingAlpacaSim(start=now, equity="100000")
        for acct in pf.ALPACA_LANE_PROFILES
    }
    clients["ALPACA_PA1"]._account_flags["trading_blocked"] = True
    clients["ALPACA_PA1"].set_price("NVDA", "140.00")

    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    runner.refresh_accounts(farm, now, "RTH", publish=False)
    lane = farm.lanes["ALPACA_PA1"]

    assert lane._account_entries_gated is True
    assert lane.is_under_paper_breaker_override is False
    assert lane.daily_breaker_allows_entry() is False
    assert (
        lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("140.00"),
            session="RTH",
            now_s=now.timestamp(),
        )
        is None
    )


def test_ibkr_paper_adapter_record_only_under_k2_breach(tmp_path: Path) -> None:
    adapter = pf.IbkrPaperAdapter(tmp_path)
    adapter.breaker.update(realized_pnl=Decimal("-2000"))
    assert adapter.breaker.allow_entry() is False
    assert adapter.paper_breaker_record_only is True
    assert adapter.is_under_paper_breaker_override is True
    assert adapter.daily_breaker_allows_entry() is True

    plan = adapter.plan_guarded_order(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140.00"),
        session="RTH",
    )
    assert plan is not None

    rec = adapter.record_broker_fill(
        broker_order_id="ibkr-ovr-1",
        symbol="NVDA",
        side="BUY",
        session="RTH",
        order_qty=Decimal("5"),
        filled_qty=Decimal("5"),
        decision_price=Decimal("140.00"),
        arrival_price=Decimal("140.00"),
        fill_price=Decimal("140.05"),
        execution_id="ibkr-exec-ovr-1",
    )
    assert rec.taken_under_paper_breaker_override is True
    with pf.open_bounded_duckdb(adapter.duckdb_path, read_only=True) as conn:
        rows = conn.execute(
            "SELECT execution_id, taken_under_paper_breaker_override FROM paper_tca_fills"
        ).fetchall()
    assert rows == [("ibkr-exec-ovr-1", True)]


# ---------------------------------------------------------------------------
# 2. Rapid re-entry & extreme-volume reverse: PAPER proceeds, LIVE hard-blocked
# ---------------------------------------------------------------------------


def test_paper_rapid_reentry_and_extreme_volume_reverse_proceed_under_k2(tmp_path: Path) -> None:
    now = datetime(2026, 12, 8, 16, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(start=now, auto_fill=False)
    sim.set_asset("NVDA", shortable=True, marginable=True)
    sim.set_price("NVDA", "144.00")
    sim.open_position("NVDA", 10, "140.00")
    lane = _paper_lane(tmp_path / "paper", client=sim)
    _trip_k2(lane)

    guard = _filled_guard(lane, client_id="paper-k2-guard")
    assert guard.is_rapid_reentry_ready(now_utc=now) is True
    ready, reason = execution.is_rapid_reentry_ready_for_lane(
        lane,
        None,
        side="LONG",
        now_utc=now,
    )
    assert (ready, reason) == (True, "NO_SAME_SIDE_COOLDOWN")

    armed, decision, candidate = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        _climax_reverse_request(),
        drawdown_breaker=lane.breaker,
        rate_budget=lane.rate_budget,
        now_utc=now,
    )
    assert armed is True
    assert decision.should_reverse is True
    assert candidate is not None
    assert candidate["reconcile_reverse_decision"]["taken_under_paper_breaker_override"] is True


def test_live_rapid_reentry_and_extreme_volume_reverse_hard_blocked_under_k2(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 8, 16, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(paper=False, start=now, auto_fill=False, equity="250000")
    sim.set_asset("NVDA", shortable=True, marginable=True)
    sim.set_price("NVDA", "144.00")
    sim.open_position("NVDA", 10, "140.00")
    lane = _live_lane(tmp_path / "live", client=sim)
    lane.equity_verified_at = now.timestamp()

    # Passing control: when LIVE K2 is NOT tripped, rapid re-entry & reverse are allowed.
    guard_ok = _filled_guard(lane, client_id="live-clean-guard")
    assert lane.paper_breaker_record_only is False
    assert lane.daily_breaker_allows_entry() is True
    assert guard_ok.is_rapid_reentry_ready(now_utc=now) is True
    ok_ready, ok_reason = execution.is_rapid_reentry_ready_for_lane(
        lane,
        None,
        side="LONG",
        now_utc=now,
    )
    assert (ok_ready, ok_reason) == (True, "NO_SAME_SIDE_COOLDOWN")
    clean_armed, clean_decision, clean_candidate = (
        guard_ok.maybe_trigger_extreme_volume_reconcile_reverse(
            _climax_reverse_request(),
            drawdown_breaker=lane.breaker,
            rate_budget=lane.rate_budget,
            now_utc=now,
        )
    )
    assert clean_armed is True
    assert clean_decision.should_reverse is True
    assert clean_candidate is not None
    assert (
        clean_candidate["reconcile_reverse_decision"]["taken_under_paper_breaker_override"] is False
    )

    # Fault case: trip K2 on LIVE -> BOTH rapid re-entry AND reverse MUST hard-block.
    _trip_k2(lane)
    assert lane.is_under_paper_breaker_override is False
    assert lane.daily_breaker_allows_entry() is False

    guard_blocked = _filled_guard(lane, client_id="live-k2-blocked-guard")
    assert guard_blocked.is_rapid_reentry_ready(now_utc=now) is False
    blocked_ready, blocked_reason = execution.is_rapid_reentry_ready_for_lane(
        lane,
        None,
        side="LONG",
        now_utc=now,
    )
    assert (blocked_ready, blocked_reason) == (False, "BREAKER_TRIPPED")

    armed, decision, candidate = guard_blocked.maybe_trigger_extreme_volume_reconcile_reverse(
        _climax_reverse_request(),
        drawdown_breaker=lane.breaker,
        rate_budget=lane.rate_budget,
        now_utc=now,
    )
    assert armed is False
    assert decision.should_reverse is False
    assert candidate is None
    assert decision.blocked_reason == "DAILY_DRAWDOWN_FUSE_TRIPPED"
    assert "DAILY_DRAWDOWN_FUSE_TRIPPED" in decision.reasons


# ---------------------------------------------------------------------------
# 3. PAPER lane with NO K2 breach -> taken_under_paper_breaker_override=False
# ---------------------------------------------------------------------------


def test_paper_clean_session_persists_override_false(tmp_path: Path) -> None:
    now = DEFAULT_START_UTC
    clients = {
        acct: FaultInjectingAlpacaSim(start=now, equity="100000")
        for acct in pf.ALPACA_LANE_PROFILES
    }
    clients["ALPACA_PA1"].set_asset("AAPL", shortable=True, marginable=True)
    clients["ALPACA_PA1"].set_price("AAPL", "200.00")

    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    runner.refresh_accounts(farm, now, "RTH", publish=False)
    lane = farm.lanes["ALPACA_PA1"]

    assert lane.breaker.allow_entry() is True
    assert lane.is_under_paper_breaker_override is False
    assert lane.daily_breaker_allows_entry() is True

    cid = "item736-paper-clean-1"
    entry = lane.submit_guarded_entry(
        symbol="AAPL",
        side="LONG",
        ref_price=Decimal("200.00"),
        natr_pct=Decimal("0.015"),
        client_order_id=cid,
        session="RTH",
        origin="AUTO_ENTRY",
        now_s=now.timestamp(),
    )
    assert entry is not None
    assert entry["taken_under_paper_breaker_override"] is False
    assert lane.counters["paper_entries_under_breaker_record_only_total"] == 0

    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        decision_rows = conn.execute(
            "SELECT client_order_id, taken_under_paper_breaker_override "
            "FROM paper_entry_decisions WHERE client_order_id = ?",
            [cid],
        ).fetchall()
    assert decision_rows == [(cid, False)]

    runner.reconcile_fills(lane)
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        fill_rows = conn.execute(
            "SELECT symbol, taken_under_paper_breaker_override FROM paper_tca_fills"
        ).fetchall()
    assert len(fill_rows) >= 1
    assert all(row[1] is False for row in fill_rows)


# ---------------------------------------------------------------------------
# 4. Idempotent DuckDB migration on legacy tables (.fetchall() only)
# ---------------------------------------------------------------------------


def test_idempotent_duckdb_migration_upgrades_legacy_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_lane.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "initial_stop DECIMAL(18,6), natr_pct DECIMAL(18,8), closed_at TIMESTAMPTZ, "
            "active_stop DECIMAL(18,6), exit_triggered BOOLEAN DEFAULT false, "
            "decided_at TIMESTAMPTZ DEFAULT current_timestamp, "
            "adopted_external BOOLEAN DEFAULT false)"
        )
        conn.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, session, origin) "
            "VALUES ('legacy-entry-1', 'NVDA', 'LONG', 'RTH', 'AUTO_ENTRY')"
        )
        conn.execute(
            "CREATE TABLE paper_tca_fills ("
            "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
            "symbol VARCHAR, side VARCHAR, session VARCHAR, route VARCHAR, "
            "protective_stop_mode VARCHAR, order_qty DECIMAL(18, 6), filled_qty DECIMAL(18, 6), "
            "decision_price DECIMAL(18, 6), arrival_price DECIMAL(18, 6), "
            "fill_price DECIMAL(18, 6), horizon_price DECIMAL(18, 6), "
            "delay_bps DECIMAL(18, 6), execution_bps DECIMAL(18, 6), "
            "implementation_shortfall_bps DECIMAL(18, 6), commission_usd DECIMAL(18, 6), "
            "commission_bps DECIMAL(18, 6), borrow_fee_usd DECIMAL(18, 6), "
            "borrow_bps DECIMAL(18, 6), opportunity_bps DECIMAL(18, 6), "
            "total_net_cost_bps DECIMAL(18, 6), total_is_usd DECIMAL(18, 6), "
            "borrow_tier VARCHAR, borrow_days INTEGER, markout_60s_bps DECIMAL(18, 6))"
        )
        conn.execute(
            "INSERT INTO paper_tca_fills (ts_utc, account, lane_id, broker_order_id, symbol, side) "
            "VALUES ('2026-12-07T15:00:00Z', 'ALPACA_PA1', 'PA1', 'legacy-ord-1', 'NVDA', 'BUY')"
        )

        # Verify column is absent before migration.
        pre_ed_cols = {
            str(r[1]).lower()
            for r in conn.execute("PRAGMA table_info('paper_entry_decisions')").fetchall()
        }
        pre_fill_cols = {
            str(r[1]).lower()
            for r in conn.execute("PRAGMA table_info('paper_tca_fills')").fetchall()
        }
        assert "taken_under_paper_breaker_override" not in pre_ed_cols
        assert "taken_under_paper_breaker_override" not in pre_fill_cols

        # Run migrations TWICE to verify strict idempotency.
        pf._ensure_entry_decisions_table(conn)
        pf._ensure_entry_decisions_table(conn)
        pf.ensure_tca_table(conn)
        pf.ensure_tca_table(conn)

        post_ed_cols = {
            str(r[1]).lower()
            for r in conn.execute("PRAGMA table_info('paper_entry_decisions')").fetchall()
        }
        post_fill_cols = {
            str(r[1]).lower()
            for r in conn.execute("PRAGMA table_info('paper_tca_fills')").fetchall()
        }
        assert "taken_under_paper_breaker_override" in post_ed_cols
        assert "taken_under_paper_breaker_override" in post_fill_cols

        # Legacy rows remain readable and default to False when coalesced.
        ed_rows = conn.execute(
            "SELECT client_order_id, COALESCE(taken_under_paper_breaker_override, FALSE) "
            "FROM paper_entry_decisions"
        ).fetchall()
        fill_rows = conn.execute(
            "SELECT broker_order_id, COALESCE(taken_under_paper_breaker_override, FALSE) "
            "FROM paper_tca_fills"
        ).fetchall()
        assert ed_rows == [("legacy-entry-1", False)]
        assert fill_rows == [("legacy-ord-1", False)]

    # Subsequent TCA persistence writes True cleanly into the migrated table.
    rec = pf.compute_tca_record(
        account="ALPACA_PA1",
        lane_id="PA1",
        broker_order_id="post-mig-ord-1",
        symbol="NVDA",
        side="BUY",
        session="RTH",
        route="ALPACA_PAPER",
        protective_stop_mode="NATIVE_OTO_STOP",
        order_qty=Decimal("10"),
        filled_qty=Decimal("10"),
        decision_price=Decimal("140.00"),
        arrival_price=Decimal("140.00"),
        fill_price=Decimal("140.05"),
        execution_id="post-mig-exec-1",
        taken_under_paper_breaker_override=True,
    )
    assert pf.persist_tca_record_duckdb(db_path, rec) is True
    with duckdb.connect(str(db_path), read_only=True) as conn:
        migrated_rows = conn.execute(
            "SELECT broker_order_id, COALESCE(taken_under_paper_breaker_override, FALSE) "
            "FROM paper_tca_fills ORDER BY broker_order_id"
        ).fetchall()
    assert migrated_rows == [("legacy-ord-1", False), ("post-mig-ord-1", True)]


# ---------------------------------------------------------------------------
# 5. performance.py & merit.py honest observability and cohort separation
# ---------------------------------------------------------------------------


def test_performance_exports_honest_breaker_and_record_only_metrics(tmp_path: Path) -> None:
    now_et = DEFAULT_START_UTC.astimezone(runner.NY)
    now_utc = now_et.astimezone(UTC)
    clients = {
        acct: FaultInjectingAlpacaSim(start=now_utc, equity="100000")
        for acct in pf.ALPACA_LANE_PROFILES
    }
    clients["ALPACA_PA1"]._cash = Decimal("98300")
    clients["ALPACA_PA1"]._last_equity = Decimal("100000")
    clients["ALPACA_PA1"].set_asset("NVDA", shortable=True, marginable=True)
    clients["ALPACA_PA1"].set_price("NVDA", "140.00")

    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    runner.refresh_accounts(farm, now_utc, "RTH", publish=False)
    lane = farm.lanes["ALPACA_PA1"]

    entry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140.00"),
        client_order_id="perf-ovr-1",
        session="RTH",
        now_s=now_utc.timestamp(),
    )
    assert entry is not None
    runner.reconcile_fills(lane)
    lane.write_status(equity=98300.0)
    status_doc = json.loads(lane.status_path.read_text("utf-8"))
    assert status_doc["breaker_tripped"] is True
    assert status_doc["paper_breaker_record_only"] is True
    assert status_doc["paper_entries_under_breaker_record_only_total"] == 1

    with mock.patch.object(performance, "datetime", wraps=datetime) as clock:
        clock.now.side_effect = now_et.astimezone
        agg = performance.PaperPerformanceAggregator(tmp_path)
        manifest = agg.aggregate()

    pa1_metrics = manifest["per_lane"]["ALPACA_PA1"]
    assert pa1_metrics["breaker_latched"] is True
    assert pa1_metrics["paper_breaker_record_only"] is True
    assert pa1_metrics["paper_entries_under_breaker_record_only_total"] == 1
    assert pa1_metrics["tca_fills_under_breaker_override_count"] >= 1

    summary = manifest["summary"]
    assert summary["any_breaker_latched"] is True
    assert summary["paper_breaker_record_only"] is True
    assert summary["paper_entries_under_breaker_record_only_total"] == 1
    assert summary["tca_fills_under_breaker_override_count"] >= 1

    _, prom_text = performance.export_prometheus_metrics(manifest)
    assert 'tier0_drawdown_breaker_latched{account="ALPACA_PA1"' in prom_text
    assert 'paper_breaker_record_only{account="ALPACA_PA1"' in prom_text
    assert 'paper_entries_under_breaker_record_only_total{account="ALPACA_PA1"' in prom_text


def test_merit_cohort_separation_and_breaker_trips_preserved() -> None:
    entries = [
        {"client_order_id": "e1", "taken_under_paper_breaker_override": False},
        {"client_order_id": "e2", "taken_under_paper_breaker_override": True},
        {"client_order_id": "e3", "taken_under_paper_breaker_override": True},
        {"client_order_id": "e4"},
    ]
    round_trips = [
        {"client_order_id": "e1", "taken_under_paper_breaker_override": False},
        {"client_order_id": "e2", "taken_under_paper_breaker_override": True},
    ]
    fills = [
        {"execution_id": "f1", "taken_under_paper_breaker_override": False},
        {"execution_id": "f2", "taken_under_paper_breaker_override": True},
        {"execution_id": "f3", "taken_under_paper_breaker_override": False},
    ]
    cohorts = merit.summarize_paper_breaker_cohorts(entries, round_trips=round_trips, fills=fills)
    assert cohorts["all_paper_trades"] == {
        "entries_count": 4,
        "round_trips_count": 2,
        "override_entries_count": 2,
        "override_round_trips_count": 1,
        "tca_fills_count": 3,
        "override_tca_fills_count": 1,
    }
    assert cohorts["strict_k2_filtered_paper_trades"] == {
        "entries_count": 2,
        "round_trips_count": 1,
        "excluded_override_entries_count": 2,
        "excluded_override_round_trips_count": 1,
        "tca_fills_count": 2,
        "excluded_override_tca_fills_count": 1,
    }

    # Verify breaker_trips criterion still counts real paper_daily_fuse trips unaltered.
    view = merit._LedgerView(
        entries=tuple(entries),
        fills=tuple(fills),
        fuse={
            "paper_lane_pa1.duckdb": (
                {"day": date(2026, 12, 8), "tripped": True, "trip_cause": "DEFECT_LOSS"},
            )
        },
        entry_columns=frozenset({"client_order_id", "taken_under_paper_breaker_override"}),
        fill_columns=frozenset({"execution_id", "taken_under_paper_breaker_override"}),
        fuse_columns=frozenset({"day", "tripped", "trip_cause"}),
        reasons=(),
        detail=None,
        merged=True,
    )
    breaker_crit = merit._breaker_criterion(
        view,
        {"paper_lane_pa1.duckdb": {date(2026, 12, 8)}},
        merit.LivePromotionThresholds(),
    )
    assert breaker_crit["status"] == "fail"
    assert breaker_crit["observed"]["defect_trips"] == 1


# ---------------------------------------------------------------------------
# 6. LIVE lane K2 enforcement & immutable risk.py verification
# ---------------------------------------------------------------------------


def test_live_lane_entry_remains_hard_blocked_when_k2_tripped(tmp_path: Path) -> None:
    now = datetime(2026, 12, 8, 16, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(paper=False, start=now, equity="250000")
    sim.set_asset("NVDA", shortable=True, marginable=True)
    sim.set_asset("AMD", shortable=True, marginable=True)
    sim.set_price("NVDA", "140.00")
    sim.set_price("AMD", "120.00")

    lane = _live_lane(tmp_path / "live", client=sim)
    lane.equity_verified_at = now.timestamp()
    assert lane.paper_breaker_record_only is False

    # Passing control: LIVE OWNER_LINEAGE entry succeeds when K2 is clear.
    clean_entry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140.00"),
        client_order_id="live-clean-entry-1",
        session="RTH",
        origin="OWNER_LINEAGE_REENTRY",
        entry_authority="OWNER_LINEAGE",
        now_s=now.timestamp(),
    )
    assert clean_entry is not None
    assert clean_entry["taken_under_paper_breaker_override"] is False

    # Fault case: trip K2 (-1.50%+) -> LIVE entry MUST be hard-blocked with 0 new broker calls.
    _trip_k2(lane)
    sim.reset_call_log()
    blocked_entry = lane.submit_guarded_entry(
        symbol="AMD",
        side="LONG",
        ref_price=Decimal("120.00"),
        client_order_id="live-k2-blocked-entry-1",
        session="RTH",
        origin="OWNER_LINEAGE_REENTRY",
        entry_authority="OWNER_LINEAGE",
        now_s=now.timestamp(),
    )
    assert blocked_entry is None
    assert sim.mutating_call_count == 0


def test_immutable_risk_py_untouched_and_breaker_semantics_preserved() -> None:
    risk_path = Path(risk.__file__).resolve()
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == _RISK_PY_SHA256

    breaker = risk.DailyDrawdownBreaker(start_equity=Decimal("100000"))
    assert breaker.allow_entry() is True
    breaker.update(realized_pnl=Decimal("-1500"))
    assert breaker.tripped is True
    assert breaker.allow_entry() is False
