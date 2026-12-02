"""Tests for live performance manifests, early-entry scouts/spikes, auto-leverage & RPM governor."""

from __future__ import annotations

import ast
import json
import pathlib
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from importlib.metadata import version
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import patch

import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, OrderStatus, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, StopLossRequest
from pydantic import ValidationError
from requests import Request, Response, Session
from requests.exceptions import JSONDecodeError as RequestsJSONDecodeError
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.test_live_tiers import (
    _cover,
    _live_farm,
    _live_sim,
    _paper_sims,
    _run_p3_supervisor,
    _stop_cover_qty,
)

from tier0_sota import conviction as conv
from tier0_sota.live import execution, performance, scanner
from tier0_sota.live import paper_farm as pf
from tier0_sota.live.workflow_manifest import (
    WorkflowManifestV1,
    build_1000rpm_lossless_workflow_manifest,
)

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


class _QuoteDataClient:
    """Deterministic quote + historical quote client for offline live-lane unit tests."""

    def __init__(self, quotes: dict[str, tuple[float, float]], now_utc: datetime) -> None:
        self.quotes = quotes
        self.now_utc = now_utc
        self.hist_calls = 0

    def get_stock_latest_quote(self, req: Any) -> dict[str, SimpleNamespace]:
        sym = str(req.symbol_or_symbols).upper()
        bid, ask = self.quotes[sym]
        return {sym: SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=self.now_utc)}

    def get_stock_quotes(self, req: Any) -> SimpleNamespace:
        self.hist_calls += 1
        sym = str(req.symbol_or_symbols).upper()
        bid, ask = self.quotes.get(sym, (100.0, 100.02))
        q_row = SimpleNamespace(timestamp=self.now_utc, bid_price=bid, ask_price=ask)
        return SimpleNamespace(data={sym: [q_row]})


def _seed_tca_clean(manifest_dir: pathlib.Path) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "duckdb_tca_rows": 25,
                "parity_within_2x_envelope": True,
                "liquid_ge10_within_2x_envelope": True,
                "liquid_ge10_tca_rows": 25,
                "min_liquid_entry_price_usd": 10.0,
            }
        ),
        encoding="utf-8",
    )


def _seed_movers_with_sync(
    manifest_dir: pathlib.Path, *, sync_state: str, macro_regime: int = 1
) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(UTC).isoformat()
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_iso,
                "entries": [],
                "macro_regime": {"regime": macro_regime, "regime_label": "BULL"},
                "market_indicator_mtf_sync": {
                    "mtf_sync_state": sync_state,
                    "long_bias_score": 82.0 if sync_state == "STRONG_LONG" else 18.0,
                    "short_bias_score": 18.0 if sync_state == "STRONG_LONG" else 82.0,
                },
            }
        ),
        encoding="utf-8",
    )


def test_live_owner_lineage_countertrend_sqqq_reverse_disarmed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LIVE OWNER_LINEAGE SQQQ buy against green tape without climax must disarm cleanly."""
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")

    shared_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    live_dir.mkdir(parents=True, exist_ok=True)
    _seed_tca_clean(shared_dir)
    _seed_movers_with_sync(shared_dir, sync_state="STRONG_LONG", macro_regime=1)

    sim = FaultInjectingAlpacaSim(paper=False)
    sim.set_account(equity="238000", last_equity="238000", multiplier="4")
    sim.set_price("SQQQ", "44.00")
    sim.set_price("TQQQ", "88.00")
    farm = pf.AlpacaLiveVenueCoordinator(
        live_dir,
        trading_client=sim,
        data_client=_QuoteDataClient({"SQQQ": (43.99, 44.01)}, sim.now),
        autonomous_opt_in=False,
    )
    lane = farm.lanes["ALPACA_LIVE1"]
    lane.equity_verified_at = sim.now.timestamp()

    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions ("
            "client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
            "initial_stop, natr_pct, closed_at, entry_authority"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, current_timestamp - INTERVAL '120 seconds', ?)",
            [
                "owner-tqqq-1",
                "TQQQ",
                "LONG",
                88.0,
                88.0,
                "RTH",
                "ADOPTED_EXTERNAL_POSITION",
                86.0,
                0.02,
                "OWNER_ADOPTED",
            ],
        )

    pending_rev = execution.PendingReverseCandidate(
        source_symbol="TQQQ",
        source_side="LONG",
        source_client_id="owner-tqqq-1",
        reverse_symbol="SQQQ",
        reverse_side="LONG",
        reverse_origin="INVERSE_HEDGE_SQQQ",
        fallback_inverse_symbol="SQQQ",
        session="RTH",
        natr_pct=Decimal("0.02"),
        spread_bps=Decimal("4"),
        trigger_px=Decimal("44.00"),
        armed_at_utc=sim.now.isoformat(),
        enqueued_at_utc=sim.now.isoformat(),
        preferred_account="ALPACA_LIVE1",
        paper_only=False,
        live_execution_enabled=False,
        flatten_first=True,
        entry_authority="OWNER_LINEAGE",
        reconcile_reverse_decision={"flatten_first": True, "climax_confirmed": False},
    )
    pending_reverses = {"SQQQ": pending_rev}

    def attempt() -> tuple[bool, str]:
        return execution.admit_pending_reverse_on_tick(
            farm=farm,
            manifest_dir=shared_dir,
            data=_QuoteDataClient({"SQQQ": (43.99, 44.01)}, sim.now),
            trade=SimpleNamespace(symbol="SQQQ", price=44.00, timestamp=sim.now),
            feed=DataFeed.SIP,
            session="RTH",
            guards={},
            pending_reverses=pending_reverses,
            reentry_cooldowns={},
            now_utc=sim.now,
        )

    ok, reason = attempt()
    first_count = len(sim.calls())
    assert first_count == len(lane.rate_budget._timestamps)
    assert ok is False
    assert reason == "MTF_GREEN_TAPE_COUNTERTREND_DISARMED"
    # Re-arm the same setup with a real position blocking the post-refresh flat gate.
    pending_reverses["SQQQ"] = pending_rev
    sim.open_position("TQQQ", 1, "88")
    mono = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: mono)
    assert attempt() == (False, "NOT_CONFIRMED_FLAT")
    assert len(sim.calls()) == first_count + 3 == len(lane.rate_budget._timestamps)
    # No local lock early-out: test the cooldown for post-refresh blockers specifically.
    farm.symbol_lock.release("TQQQ", lane.account)
    for _ in range(20):
        assert attempt() == (False, "INVENTORY_REFRESH_COOLDOWN")
    assert len(sim.calls()) == first_count + 3
    mono += 2.0
    assert attempt() == (False, "NOT_CONFIRMED_FLAT")
    assert len(sim.calls()) == first_count + 6 == len(lane.rate_budget._timestamps)
    assert lane.counters["disarmed_false_alarms"] == 1
    assert not sim.calls("submit_order")


def test_reto_early_runner_scout_admission_vs_generic_wide_spread_disarm() -> None:
    """RETO-class explosive runner enters EARLY_RUNNER_SCOUT qty=1; generic noise disarms."""
    now_iso = datetime.now(UTC).isoformat()
    reto_row = {
        "symbol": "RETO",
        "exchange": "NASDAQ",
        "side": "BUY",
        "session": "RTH",
        "last_price": 5.50,
        "daily_change_pct": 14.0,
        "dollar_vol": 8_000_000.0,
        "tod_rvol": 18.0,
        "hidden_volume_ratio": 7.0,
        "vol_buildup_ratio": 3.5,
        "spread_bps": 65.0,
        "early_ignition_detected": True,
        "stage": "EARLY_STAGE_IGNITION",
        "mtf_summary": {
            "mtf_alignment_score": 78.0,
            "intervals_aligned_long": 4,
            "intervals_aligned_short": 1,
        },
    }
    mtf_sync = {"mtf_sync_state": "STRONG_LONG"}

    first_hint, _, _ = scanner.compute_first_hint_unusual_volume_movers(
        [reto_row], market_indicator_mtf_sync=mtf_sync, top_n=10
    )
    assert len(first_hint) == 1
    assert first_hint[0]["symbol"] == "RETO"
    assert first_hint[0]["stage"] == "EARLY_RUNNER_SCOUT"
    assert first_hint[0]["confidence_tier"] == "MICRO_WATCH"
    assert first_hint[0]["early_stage_opportunity"] is True

    dec_pf = pf.evaluate_mtf_decisive_entry(reto_row, mtf_sync=mtf_sync, side="LONG")
    assert dec_pf["admitted"] is True
    assert dec_pf["confidence_tier"] == "MICRO_WATCH"
    assert dec_pf["decisive_setup_mode"] == "EARLY_RUNNER_SCOUT_LONG"

    sizing = pf.resolve_dynamic_confidence_sizing(
        dec_pf,
        environment="LIVE",
        lane_profile=pf.ALPACA_LANE_PROFILES["ALPACA_PA1"],
        equity=Decimal("238000"),
        env={"TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": "true"},
    )
    assert sizing["admitted"] is True
    assert sizing["force_qty_one"] is True

    merged = execution._merge_scanner_candidate_rows(
        {
            "generated_at_utc": now_iso,
            "entries": [],
            "first_hint_unusual_volume_movers": first_hint,
            "early_stage_ignition_movers": [],
        },
        default_session="RTH",
    )
    assert "RETO" in merged
    assert merged["RETO"]["extreme_mover_eligible"] is True
    assert float(merged["RETO"]["natr_pct"]) > 0.0

    # Generic wide-spread non-ignition ticker must STILL disarm as DISARMED_FALSE_ALARM.
    noise_row = {
        "symbol": "NOIZ",
        "last_price": 14.0,
        "daily_change_pct": 1.5,
        "dollar_vol": 20_000_000.0,
        "tod_rvol": 4.0,
        "spread_bps": 45.0,
        "mtf_summary": {"mtf_alignment_score": 60.0, "intervals_aligned_long": 3},
    }
    noise_dec_pf = pf.evaluate_mtf_decisive_entry(noise_row, mtf_sync=mtf_sync, side="LONG")
    assert noise_dec_pf["admitted"] is False
    assert noise_dec_pf["confidence_tier"] == "DISARMED_FALSE_ALARM"
    noise_dec_sc = scanner.evaluate_decisive_moment_and_quality(
        noise_row, mtf_sync=mtf_sync, side="LONG"
    )
    assert noise_dec_sc["confidence_tier"] == "DISARMED_FALSE_ALARM"


def test_opening_large_cap_spike_tod_adv20_and_unmapped_notional_cap() -> None:
    """09:31 ET large-cap opening spikes hit TIER_1; UNMAPPED TIER_2 stays capped <= 6%."""
    opening_msft = {
        "symbol": "MSFT",
        "session": "RTH",
        "last_price": 420.0,
        "dollar_vol": 6_000_000.0,
        "adv_20": 5_000_000.0,
        "tod_rvol_expected_frac": 0.02,
        "tod_rvol": 3.5,
        "daily_change_pct": 1.4,
        "spread_bps": 4.0,
        "is_flagship_liquid": True,
        "mtf_summary": {
            "mtf_alignment_score": 76.0,
            "intervals_aligned_long": 4,
            "intervals_aligned_short": 1,
        },
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
    }
    mtf_sync = {"mtf_sync_state": "STRONG_LONG"}

    assert pf.is_large_cap_opening_spike(opening_msft, mtf_sync=mtf_sync, side="LONG") is True
    qual_pf = pf.classify_symbol_liquidity_quality(opening_msft)
    assert qual_pf["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    qual_sc, _, _ = scanner.classify_symbol_liquidity_quality(opening_msft)
    assert qual_sc == "TIER_1_MEGA_FLAGSHIP_LIQUID"

    dec_msft = pf.evaluate_mtf_decisive_entry(opening_msft, mtf_sync=mtf_sync, side="LONG")
    assert dec_msft["admitted"] is True
    assert dec_msft["confidence_tier"] in {"CONFIDENT_TIER_A", "DECISIVE_TIER_S"}
    sizing_msft = pf.resolve_dynamic_confidence_sizing(
        dec_msft,
        environment="LIVE",
        lane_profile=pf.ALPACA_LANE_PROFILES["ALPACA_PA1"],
        equity=Decimal("238000"),
        env={"TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": "true"},
    )
    assert sizing_msft["max_notional_pct"] >= Decimal("0.12")

    # Non-flagship UNMAPPED TIER_2 symbol (ANDD-class) must be capped <= 6% notional & 0.30% risk.
    unmapped_dec = {
        "admitted": True,
        "decisive_confidence_score": 88.0,
        "confidence_tier": "DECISIVE_TIER_S",
        "symbol_quality_tier": "TIER_2_MID_INSTITUTIONAL_LIQUID",
        "historical_edge_tier": "UNMAPPED",
        "is_flagship_liquid": False,
    }
    sizing_unmapped = pf.resolve_dynamic_confidence_sizing(
        unmapped_dec,
        environment="LIVE",
        lane_profile=pf.ALPACA_LANE_PROFILES["ALPACA_PA1"],
        equity=Decimal("238000"),
        env={"TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": "true"},
    )
    assert sizing_unmapped["admitted"] is True
    assert sizing_unmapped["max_notional_pct"] == Decimal("0.06")
    assert sizing_unmapped["risk_per_trade_pct"] <= Decimal("0.0030")


def test_high_confidence_only_live_pyramid_long_short_gates(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LIVE house-money auto-leverage allows DECISIVE_TIER_S TIER_1 & blocks weaker tiers."""
    sim = FaultInjectingAlpacaSim(paper=False)
    sim.set_account(equity="238000", last_equity="238000", multiplier="4")
    sim.set_price("NVDA", "150.00")
    sim.set_asset("NVDA", marginable=True, shortable=True, margin_requirement_long="25")
    sim.set_price("TQQQ", "80.00")
    sim.set_asset("TQQQ", marginable=True, margin_requirement_long="100", exchange="AMEX")

    live_dir = tmp_path / "live" / "manifests"
    farm = pf.AlpacaLiveVenueCoordinator(
        live_dir,
        trading_client=sim,
        data_client=_QuoteDataClient({"NVDA": (149.99, 150.01)}, sim.now),
        autonomous_opt_in=False,
    )
    lane = farm.lanes["ALPACA_LIVE1"]
    lane.equity_verified_at = sim.now.timestamp()
    lane.margin_snapshot = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("238000"),
        last_equity_usd=Decimal("238000"),
        buying_power_usd=Decimal("952000"),
        effective_buying_power_usd=Decimal("952000"),
        regt_buying_power_usd=Decimal("476000"),
        non_marginable_buying_power_usd=Decimal("238000"),
        multiplier=Decimal("4"),
        intraday_margin_active=True,
    )

    def _make_guard(
        sym: str,
        side: Literal["LONG", "SHORT"],
        *,
        conf_tier: str,
        qual_tier: str,
        sync_state: str,
        macro: int,
    ) -> execution.Guard:
        parent = SimpleNamespace(
            id=f"p-{sym}-{side}",
            client_order_id=f"c-{sym}-{side}",
            symbol=sym,
            status=SimpleNamespace(value="filled"),
            filled_qty="100",
            filled_avg_price="140.00",
            legs=[],
            submitted_at=sim.now - timedelta(minutes=10),
        )
        child = SimpleNamespace(
            id=f"s-{sym}-{side}",
            client_order_id=f"cs-{sym}-{side}",
            symbol=sym,
            side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
            status=SimpleNamespace(value="new"),
            stop_price="142.00" if side == "LONG" else "138.00",
            qty="100",
        )
        return execution.Guard(
            lane,
            f"c-{sym}-{side}",
            sym,
            side,
            Decimal("138.00") if side == "LONG" else Decimal("142.00"),
            Decimal("142.00") if side == "LONG" else Decimal("138.00"),
            Decimal("0.015"),
            "RTH",
            False,
            parent,
            child=child,
            lock_tier=1,
            spread_bps=Decimal("2"),
            macro_regime=macro,
            conviction_score=Decimal("90"),
            realized_vol_annual=Decimal("0.20"),
            confidence_tier=conf_tier,
            symbol_quality_tier=qual_tier,
            decisive_confidence_score=Decimal("90"),
            entry_authority="OPERATOR_CONFIRMED",
            mtf_sync_state=sync_state,
        )

    long_guard = _make_guard(
        "NVDA",
        "LONG",
        conf_tier="DECISIVE_TIER_S",
        qual_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        sync_state="STRONG_LONG",
        macro=0,
    )
    reason_l, _ = execution._pyramid_in_memory_preflight_reason(
        lane,
        long_guard,
        session="RTH",
        minute_et=630,
        now_s=sim.now.timestamp(),
        unprotected_shares_count=0,
        entry_hold_held=False,
    )
    assert reason_l is None

    short_guard = _make_guard(
        "NVDA",
        "SHORT",
        conf_tier="DECISIVE_TIER_S",
        qual_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        sync_state="STRONG_SHORT",
        macro=-1,
    )
    reason_s, _ = execution._pyramid_in_memory_preflight_reason(
        lane,
        short_guard,
        session="RTH",
        minute_et=630,
        now_s=sim.now.timestamp(),
        unprotected_shares_count=0,
        entry_hold_held=False,
    )
    assert reason_s is None

    tier_a_guard = _make_guard(
        "NVDA",
        "LONG",
        conf_tier="CONFIDENT_TIER_A",
        qual_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        sync_state="STRONG_LONG",
        macro=1,
    )
    assert (
        execution._pyramid_in_memory_preflight_reason(
            lane,
            tier_a_guard,
            session="RTH",
            minute_et=630,
            now_s=sim.now.timestamp(),
            unprotected_shares_count=0,
            entry_hold_held=False,
        )[0]
        == "LOW_CONFIDENCE_PYRAMID_FORBIDDEN"
    )

    tier2_guard = _make_guard(
        "NVDA",
        "LONG",
        conf_tier="DECISIVE_TIER_S",
        qual_tier="TIER_2_MID_INSTITUTIONAL_LIQUID",
        sync_state="STRONG_LONG",
        macro=1,
    )
    assert (
        execution._pyramid_in_memory_preflight_reason(
            lane,
            tier2_guard,
            session="RTH",
            minute_et=630,
            now_s=sim.now.timestamp(),
            unprotected_shares_count=0,
            entry_hold_held=False,
        )[0]
        == "NON_TIER1_PYRAMID_FORBIDDEN"
    )

    etf_guard = _make_guard(
        "TQQQ",
        "LONG",
        conf_tier="DECISIVE_TIER_S",
        qual_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        sync_state="STRONG_LONG",
        macro=1,
    )
    assert (
        execution._pyramid_in_memory_preflight_reason(
            lane,
            etf_guard,
            session="RTH",
            minute_et=630,
            now_s=sim.now.timestamp(),
            unprotected_shares_count=0,
            entry_hold_held=False,
        )[0]
        == "LEVERAGED_ETF_PYRAMID_FORBIDDEN"
    )

    # Disabled live auto-leverage env flag refuses OPERATOR_CONFIRMED tranche cleanly.
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)
    res_blocked = execution.execute_house_money_pyramid_tranche(
        lane,
        long_guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("150.00"),
        spread_bps=Decimal("2"),
        asset_cache={},
        evidence_dir=tmp_path,
        manifest_dir=live_dir,
        unprotected_shares_count=0,
        entry_hold_held=False,
        entry_authority="OPERATOR_CONFIRMED",
    )
    assert res_blocked["ok"] is False
    assert res_blocked["reason"] == "HOLD_LIVE_AUTO_LEVERAGE_DISABLED"


def test_live_tca_fill_sync_no_status_file_close_cause_and_scoreboard(
    tmp_path: pathlib.Path,
) -> None:
    """sync_broker_fills_and_status(publish_status=False) writes TCA without status_path."""
    sim = FaultInjectingAlpacaSim(paper=False)
    sim.set_account(equity="238000", last_equity="238000", multiplier="4")
    sim.set_price("NVDA", "150.00")
    sim.set_asset("NVDA", marginable=True, shortable=True, margin_requirement_long="25")

    data_root = tmp_path / "sota-data"
    m_dir = data_root / "manifests"
    live_dir = data_root / "live" / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)
    live_dir.mkdir(parents=True, exist_ok=True)

    from alpaca.trading.requests import LimitOrderRequest

    for sym_i, px_i in (("NVDA", 150.0), ("AAPL", 200.0), ("MSFT", 420.0), ("META", 500.0)):
        sim.set_price(sym_i, str(px_i))
        sim.set_asset(sym_i, marginable=True, shortable=True, margin_requirement_long="25")
        sim.submit_order(
            LimitOrderRequest(
                symbol=sym_i,
                qty=1,
                side=OrderSide.BUY,
                limit_price=px_i,
                time_in_force=TimeInForce.DAY,
                client_order_id=f"live-fill-{sym_i}",
            )
        )
        sim.advance(65)

    farm = pf.AlpacaLiveVenueCoordinator(
        live_dir,
        trading_client=sim,
        data_client=None,
        autonomous_opt_in=False,
    )
    lane = farm.lanes["ALPACA_LIVE1"]
    q_client = _QuoteDataClient({"NVDA": (149.99, 150.01)}, sim.now)
    sync_out = lane.sync_broker_fills_and_status(
        data_client=q_client, limit=50, publish_status=False, max_quote_lookups=2
    )
    assert sync_out["newly_recorded_tca_fills"] == 4
    assert sync_out["total_tca_fills_duckdb"] == 4
    assert sync_out["status_published"] is False
    assert q_client.hist_calls == 2
    assert not lane.status_path.exists()

    # Verify non-null close_cause persistence on flat decision cleanup.
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions ("
            "client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
            "initial_stop, natr_pct"
            ") VALUES ('cid-flat-1', 'AAPL', 'LONG', 200.0, 200.0, 'RTH', "
            "'OWNER_LINEAGE', 198.0, 0.01)"
        )
    execution._close_flat_entry_decision(lane, sym="AAPL", cid="cid-flat-1", prev_map={})
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        cause = db.execute(
            "SELECT close_cause FROM paper_entry_decisions WHERE client_order_id='cid-flat-1'"
        ).fetchone()
    assert cause is not None and cause[0] == "NATIVE_STOP_OR_EXTERNAL_CLOSE"

    now_dt = datetime.now(UTC)
    now_iso = now_dt.isoformat()
    (m_dir / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "active_session": "RTH",
                "account": {
                    "equity": "238000",
                    "cash": "190000",
                    "buying_power": "900000",
                },
                "open_positions": [
                    {"symbol": "NVDA", "qty": "10", "market_value": "1500", "unrealized_pl": "25"}
                ],
                "rate_budget": {"broker_ratelimit_limit": 200, "broker_ratelimit_remaining": 185},
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "session": "RTH",
                "live_execution_enabled": False,
                "all_shares_protected": True,
                "position_shares_total": 10,
                "natively_protected_shares": 10,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "share_protection_table": [],
            }
        ),
        encoding="utf-8",
    )
    (live_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "status": "SUPERVISING",
                "active_session": "RTH",
                "live_execution_enabled": False,
                "dynamic_confidence_sizing_enabled": True,
                "auto_leverage_high_confidence_enabled": True,
                "pyramid_tranches_executed_total": 1,
                "rate_budget_live_rpm": {
                    "per_account": {
                        "ALPACA_LIVE1": {
                            "used_rpm_60s": 12,
                            "max_rpm": 160,
                            "exit_reserve_rpm": 67,
                            "observed_broker_ratelimit_limit": 200,
                            "observed_broker_ratelimit_remaining": 185,
                            "rate_limit_tier_mismatch": True,
                            "rpm_governor_mode": "CONSERVATIVE_200",
                        }
                    }
                },
                "active_positions": [],
                "streams": ["sip", "boats"],
            }
        ),
        encoding="utf-8",
    )
    (m_dir / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "all_shares_protected": True,
                "position_shares_total": 0,
                "natively_protected_shares": 0,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "share_protection_table": [],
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
                "active_positions": [],
                "streams": ["sip", "boats"],
            }
        ),
        encoding="utf-8",
    )
    (m_dir / "unified_sota_backtest_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.unified-sota-backtest-manifest.v1",
                "generated_at_utc": now_iso,
                "prewall_cutoff_iso": "2026-10-15",
                "risk_kernel_sha256_match": True,
            }
        ),
        encoding="utf-8",
    )
    (m_dir / "early_mover_tuning_manifest.json").write_text(
        json.dumps(
            {"trials_total": 512, "best_trial_number": 389, "prewall_cutoff_iso": "2026-10-15"}
        ),
        encoding="utf-8",
    )

    out_path, live_perf = performance.write_live_lane_performance_manifest(m_dir, now_utc=now_dt)
    assert out_path.is_file()
    assert live_perf["schema_version"] == performance.LIVE_LANE_PERFORMANCE_MANIFEST_SCHEMA
    assert live_perf["unprotected_shares_count"] == 0
    assert live_perf["live_summary"]["tca_fills_count"] == 4
    sb = live_perf["unified_performance_scoreboard"]
    assert sb["live"]["rpm_governor_mode"] == "CONSERVATIVE_200"
    assert sb["sim"]["early_mover_trials_total"] == 512

    wf = build_1000rpm_lossless_workflow_manifest(
        data_root=data_root, manifest_dir=m_dir, live_manifest_dir=live_dir, now_utc=now_dt
    )
    validated = WorkflowManifestV1.model_validate(wf)
    assert validated.venues.live_rpm_governor_mode == "CONSERVATIVE_200"
    assert validated.venues.live_rate_limit_tier_mismatch is True
    assert validated.unified_performance_scoreboard["sim"]["early_mover_best_trial"] == 389


def test_live_governor_reports_headers_without_learning_a_faster_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Order-family observations are reported, not authority to promote this key."""
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    sim = FaultInjectingAlpacaSim(paper=False)
    farm = pf.AlpacaLiveVenueCoordinator(
        tmp_path / "live", trading_client=sim, data_client=None, autonomous_opt_in=False
    )
    lane = farm.lanes["ALPACA_LIVE1"]

    # No headers and either level of local headroom: same LIVE cadence.
    assert execution._lane_trailing_modify_cadence_secs(
        lane, qty=1, fast_sell_armed=True, remaining_rpm=700
    ) == pytest.approx(1.5)
    assert execution._lane_trailing_modify_cadence_secs(
        lane, qty=1, fast_sell_armed=True, remaining_rpm=399
    ) == pytest.approx(1.5)

    _respond(sim, "/v2/orders", limit=200, remaining=190)

    gov_200 = pf.resolve_effective_rpm_governor(lane)
    assert gov_200["observed_broker_ratelimit_limit"] == 200
    assert gov_200["observed_broker_ratelimit_remaining"] == 190
    assert gov_200["rpm_governor_mode"] == "CONSERVATIVE_200"
    assert gov_200["effective_max_rpm"] == 160
    assert gov_200["rate_limit_tier_mismatch"] is False
    assert gov_200["ratchet_cadence_secs"] == pytest.approx(1.5)
    assert execution._lane_trailing_modify_cadence_secs(
        lane, qty=1, fast_sell_armed=True, remaining_rpm=700
    ) == pytest.approx(1.5)

    _respond(sim, "/v2/orders", limit=1000, remaining=850)
    gov_1000 = pf.resolve_effective_rpm_governor(lane)
    assert gov_1000["rpm_governor_mode"] == "CONSERVATIVE_200"
    assert gov_1000["effective_max_rpm"] == 160
    assert gov_1000["rate_limit_tier_mismatch"] is True
    assert gov_1000["ratchet_cadence_secs"] == pytest.approx(1.5)
    assert gov_1000["last_order_limit_mismatch"]["limit"] == 1000


def _respond(
    client: TradingClient,
    path: str,
    *,
    method: str = "GET",
    status: int = 200,
    limit: int | None = None,
    remaining: int | None = None,
    request_id: str = "req-1",
) -> None:
    response = Response()
    response.request = Request(method, "https://offline.invalid" + path).prepare()
    response.status_code = status
    response.headers.update({"x-request-id": request_id, "x-ratelimit-reset": "123456"})
    if limit is not None:
        response.headers["x-ratelimit-limit"] = str(limit)
    if remaining is not None:
        response.headers["x-ratelimit-remaining"] = str(remaining)
    (hook,) = client._session.hooks["response"]
    hook(response)


def _repeg(lane: pf.AlpacaPaperLane) -> execution.PendingEntryRepeg:
    return execution.PendingEntryRepeg(
        lane, "NVDA", "LONG", "cid", "oid", "RTH", Decimal("99"), Decimal("99"), Decimal("100")
    )


@pytest.mark.parametrize(
    ("limit", "remaining", "expected"),
    [(None, None, 1.5), (200, None, 1.5), (None, 39, 2.0), (200, 40, 1.5), (1000, 999, 1.5)],
)
def test_live_stop_and_repeg_boundaries(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
    remaining: int | None,
    expected: float,
) -> None:
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true")
    sim = _live_sim()
    _, lane = _live_farm(tmp_path, sim)
    _respond(sim, "/v2/orders", limit=limit, remaining=remaining)
    for headroom in (399, 400):
        for qty in (1, 10):
            for armed in (False, True):
                assert (
                    execution._lane_trailing_modify_cadence_secs(
                        lane, qty=qty, fast_sell_armed=armed, remaining_rpm=headroom
                    )
                    == expected
                )
    gov = pf.resolve_effective_rpm_governor(lane)
    assert gov["ratchet_cadence_secs"] == expected
    assert gov["entry_repeg_interval_secs"] == _repeg(lane).cadence_secs == 3.0


@pytest.mark.parametrize("high", [False, True], ids=["absent", "1000-999"])
def test_live_ratchet_and_coverage_wire_floor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, high: bool
) -> None:
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 1, "100.00")
    farm, lane = _live_farm(tmp_path, sim)
    if high:
        _respond(sim, "/v2/orders", limit=1000, remaining=999)
    assert _repeg(lane).cadence_secs == 3.0
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert guard.child is not None  # first stop was placed immediately
    sim.set_price("NVDA", "104.00")
    with patch.object(execution.time, "monotonic", return_value=100.0):
        guard.last_stop_replace_mono = 98.51
        guard.on_price(Decimal("104.00"), "RTH")
        assert not sim.calls("replace_order_by_id")
        guard.last_stop_replace_mono = 98.5
        guard.on_price(Decimal("104.00"), "RTH")
        assert len(sim.calls("replace_order_by_id")) == 1
        sim.complete_replace()
        guard.fetch()
        guard.stop += Decimal("0.01")
        guard.last_stop_replace_mono = 98.51
        assert _cover(farm, guards, "RTH") == []
        assert len(sim.calls("replace_order_by_id")) == 1
        guard.last_stop_replace_mono = 98.5
        assert _cover(farm, guards, "RTH") == ["ALPACA_LIVE1:NVDA:STOP_REPRICED"]
        assert len(sim.calls("replace_order_by_id")) == 2
        sim.complete_replace()
        sim.open_position("NVDA", 1, "104.00")
        _respond(sim, "/v2/orders", remaining=39)
        guard.last_stop_replace_mono = 98.01
        assert _cover(farm, guards, "RTH") == ["ALPACA_LIVE1:NVDA:REPLACE_THROTTLED"]
        assert len(sim.calls("replace_order_by_id")) == 2
        guard.last_stop_replace_mono = 98.0
        assert _cover(farm, guards, "RTH") == ["ALPACA_LIVE1:NVDA:STOP_RESIZED"]
        assert len(sim.calls("replace_order_by_id")) == 3
        assert sim.calls("replace_order_by_id")[-1].payload["qty"] == 2


def test_low_order_remaining_does_not_delay_initial_stop_or_emergency_exit(
    tmp_path: pathlib.Path,
) -> None:
    sim = _live_sim(session="OVERNIGHT")
    sim.set_asset("AMD", attributes=["overnight_tradable"])
    sim.open_position("AMD", 1, "100.00")
    farm, _ = _live_farm(tmp_path, sim)
    _respond(sim, "/v2/orders", limit=200, remaining=0)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="OVERNIGHT")
    guard.last_stop_replace_mono = time.monotonic()
    assert _cover(farm, guards, "OVERNIGHT") == ["ALPACA_LIVE1:AMD:STOP_ATTACHED"]
    sim.set_price("AMD", "97.00")
    guard.last_stop_replace_mono = time.monotonic()
    guard.on_price(Decimal("97.00"), "OVERNIGHT")
    # First emergency tick releases shares reserved by the native stop. On the next
    # exit-ladder tick, the LIVE modify floor still hasn't elapsed.
    assert sim.calls("cancel_order_by_id")
    guard.last_exit_check -= 1.0
    guard.on_price(Decimal("97.00"), "OVERNIGHT")
    assert sim.inspect_position("AMD") is None
    assert sim.calls("submit_order")[-1].payload["extended_hours"] is True


@pytest.mark.parametrize("remaining", [None, 999, 30, 14, 40])
def test_status_and_fill_sync_on_supervisor_tick(
    tmp_path: pathlib.Path, remaining: int | None, caplog: pytest.LogCaptureFixture
) -> None:
    sim = _live_sim(session="RTH")
    shared = tmp_path / "manifests"
    shared.mkdir()
    telemetry = {"broker_ratelimit_limit": 1000, "broker_ratelimit_remaining": 1}
    (shared / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps({"generated_at_utc": datetime.now(UTC).isoformat(), "rate_budget": telemetry})
    )

    def inject(ctx: SimpleNamespace) -> None:
        if remaining is not None:
            limit = 1000 if remaining == 999 else 200
            _respond(sim, "/v2/orders?limit=500", limit=limit, remaining=remaining)
        if remaining == 14:
            _respond(sim, "/v2/clock", limit=1000, remaining=999)
        if remaining == 30:
            lane = ctx.farm.lanes["ALPACA_LIVE1"]
            assert lane.rate_budget.try_consume(time.monotonic(), is_exit=False)
            _respond(
                sim,
                "/v2/orders?client_order_id=private",
                method="POST",
                status=429,
                remaining=30,
                request_id="req-refused",
            )

    with patch.object(pf.AlpacaPaperLane, "sync_broker_fills_and_status", autospec=True) as sync:
        run = _run_p3_supervisor(
            tmp_path,
            sim,
            session="RTH",
            ticks=2,
            script={1: inject},
            constants={"LIVE_TCA_SYNC_INTERVAL_SECS": 0.0},
        )
    low = remaining in (14, 30)
    assert sync.called is not low
    status = run.status["rate_budget_live_rpm"]["per_account"]["ALPACA_LIVE1"]
    assert status["dynamic_ratchet_cadence_secs"] == (2.0 if low else 1.5)
    assert status["entry_repeg_interval_secs"] == 3.0
    assert status["rpm_governor_mode"] == "CONSERVATIVE_200"
    assert (status["entry_modify_budget_rpm"], status["max_rpm"]) == (93, 160)
    assert status["remaining_entry_rpm"] == 93 - status["used_rpm_60s"]
    rb = run.ctx.farm.lanes["ALPACA_LIVE1"].rate_budget
    assert status["exit_reserve_rpm"] == rb.exit_reserve_rpm == 67
    assert status["producer_shares"] == {
        "lane": 160,
        "telemetry": 5,
        "tv_probes": 5,
        "total_allocated": 170,
        "headroom_margin": 30,
    }
    assert "remaining_entry_rpm" not in pf.resolve_effective_rpm_governor(
        run.ctx.farm.lanes["ALPACA_LIVE1"]
    )
    observation = status["broker_ratelimit_observation"]
    assert status["observed_broker_ratelimit_remaining"] == remaining
    if remaining is None:
        assert observation is None
        fallback = status["tier1_ratelimit_report_only"]
        assert (fallback["source"], fallback["limit"], fallback["remaining"]) == (
            "live_account_tier1_telemetry_manifest.json",
            1000,
            1,
        )
    else:
        assert status["tier1_ratelimit_report_only"] is None
        assert (observation["path"], observation["route_family"], observation["reset"]) == (
            "/v2/orders",
            "order_family",
            123456,
        )
    alarm = status["last_order_limit_mismatch"]
    assert status["rate_limit_tier_mismatch"] is (remaining == 999)
    if remaining == 999:
        assert (alarm["limit"], alarm["path"]) == (1000, "/v2/orders")
        assert any(record.__dict__.get("limit_of_record") == 200 for record in caplog.records)
    else:
        assert alarm is None
        assert "order_limit_mismatch" not in caplog.text
    if remaining == 14:
        assert status["observed_broker_ratelimit_limit"] == 200
        last = status["last_trading_response"]
        assert (last["path"], last["route_family"], last["limit"], last["remaining"]) == (
            "/v2/clock",
            "non_order",
            1000,
            999,
        )
    if remaining == 30:
        assert observation["limit"] is None  # do not reuse the preceding response's limit
        (error,) = status["recent_trading_errors"]
        assert (error["method"], error["path"], error["status"], error["request_id"]) == (
            "POST",
            "/v2/orders",
            429,
            "req-refused",
        )
        assert error["lane_counted_use_60s"] >= 1
        assert datetime.fromisoformat(error["observed_at_utc"]).tzinfo == UTC
        assert any(error.items() <= record.__dict__.items() for record in caplog.records)


def test_order_lookup_action_counts_only_against_order_family(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    sim = _live_sim()
    _, lane = _live_farm(tmp_path, sim)
    path = "/v2/orders:by_client_order_id"
    _respond(sim, f"{path}?client_order_id=cid-1", limit=1000, remaining=39)
    gov = pf.resolve_effective_rpm_governor(lane)
    obs = gov["broker_ratelimit_observation"]
    assert (obs["method"], obs["path"], obs["route_family"]) == ("GET", path, "order_family")
    assert (obs["limit"], obs["remaining"]) == (1000, 39)
    assert lane.order_remaining_low and gov["rate_limit_tier_mismatch"]
    assert gov["last_order_limit_mismatch"] == obs
    assert "order_limit_mismatch" in caplog.text

    caplog.clear()
    _respond(sim, "/v2/clock:anything", limit=1000, remaining=999)
    gov = pf.resolve_effective_rpm_governor(lane)
    assert gov["last_trading_response"]["route_family"] == "non_order"
    assert gov["broker_ratelimit_observation"] == obs and lane.order_remaining_low
    assert "order_limit_mismatch" not in caplog.text


def test_atomic_partial_headers_and_bounded_errors(tmp_path: pathlib.Path) -> None:
    sim = _live_sim()
    _, lane = _live_farm(tmp_path, sim)
    _respond(sim, "/v2/positions/NVDA", remaining=0)
    _respond(sim, "/v2/account/configurations", limit=200)
    assert execution._lane_trailing_modify_cadence_secs(lane) == 2.0
    for index in range(40):
        _respond(sim, "/v2/assets", status=403 if index % 2 else 503, request_id=str(index))
    gov = pf.resolve_effective_rpm_governor(lane)
    assert gov["observed_broker_ratelimit_remaining"] is None
    assert gov["broker_ratelimit_observation"]["path"] == "/v2/account/configurations"
    assert [e["request_id"] for e in gov["recent_trading_errors"]] == [str(i) for i in range(8, 40)]
    _respond(sim, "/v2/positions", remaining=40)
    assert execution._lane_trailing_modify_cadence_secs(lane) == 1.5


def test_paper_retains_header_and_headroom_pacing(tmp_path: pathlib.Path) -> None:
    sim = FaultInjectingAlpacaSim()
    lane = pf.AlpacaPaperLane("ALPACA_PA1", tmp_path, sim, pf.CrossLaneSymbolLock())
    _respond(sim, "/v2/orders", limit=200, remaining=30)
    assert execution._lane_trailing_modify_cadence_secs(lane) == 2.0
    _respond(sim, "/v2/clock", limit=1000, remaining=999)
    assert (
        execution._lane_trailing_modify_cadence_secs(lane, fast_sell_armed=True, remaining_rpm=999)
        == 0.35
    )
    assert (
        execution._lane_trailing_modify_cadence_secs(lane, fast_sell_armed=True, remaining_rpm=399)
        == 1.0
    )
    assert pf.resolve_effective_rpm_governor(lane)["entry_repeg_interval_secs"] == 1.5


def test_sdk_private_hook_divergence_until_u1(tmp_path: pathlib.Path) -> None:
    assert version("alpaca-py") == "0.45.0"
    client = TradingClient("offline", "offline", paper=True)
    assert isinstance(client._session, Session)
    lane = pf.AlpacaPaperLane("ALPACA_PA1", tmp_path, client, pf.CrossLaneSymbolLock())
    lane._attach_ratelimit_header_hook()  # idempotent on the actual SDK attribute
    _respond(client, "/v2/account", limit=200, remaining=35)
    assert pf.resolve_effective_rpm_governor(lane)["observed_broker_ratelimit_remaining"] == 35


def test_observation_control_consumer_inventory() -> None:
    """New readers of header state must be audited, including string-keyed status consumers."""
    audit = (
        "observed_broker_ratelimit_",
        "rpm_governor_mode",
        "_order_response",
        "_last_response",
        "order_remaining_low",
        "broker_ratelimit_observation",
        "last_trading_response",
    )
    sites: set[tuple[str, str]] = set()
    for file in (pathlib.Path(__file__).resolve().parents[1] / "src").rglob("*.py"):
        source = file.read_text(encoding="utf-8")
        if not any(name in source for name in audit):
            continue
        tree = ast.parse(source)
        parents = {c: node for node in ast.walk(tree) for c in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            name = (
                node.value
                if isinstance(node, ast.Constant)
                else node.attr
                if isinstance(node, ast.Attribute)
                else node.id
                if isinstance(node, ast.Name)
                else None
            )
            if isinstance(name, str) and name.startswith(audit):
                owner = node
                while owner in parents and not isinstance(owner, (ast.FunctionDef, ast.ClassDef)):
                    owner = parents[owner]
                assert isinstance(owner, (ast.FunctionDef, ast.ClassDef))
                sites.add((file.name, owner.name))
                if owner.name in {"run_execution", "_lane_trailing_modify_cadence_secs"}:
                    assert name == "order_remaining_low"
    assert sites == {
        ("execution.py", "run_execution"),
        ("execution.py", "_lane_trailing_modify_cadence_secs"),
        ("execution.py", "report"),
        ("paper_farm.py", "resolve_effective_rpm_governor"),
        ("paper_farm.py", "AlpacaPaperLane"),
        ("paper_farm.py", "_tier0_capture_ratelimit_hook"),
        ("performance.py", "build_unified_performance_scoreboard"),
        ("performance.py", "build_live_lane_performance_manifest"),
        ("workflow_manifest.py", "_build_decision_quality_scarcity_summary"),
        ("workflow_manifest.py", "build_1000rpm_lossless_workflow_manifest"),
    }


_PAIR = ["get_all_positions", "get_orders"]


def _refuse_orders_once(broker: FaultInjectingAlpacaSim, monkeypatch: pytest.MonkeyPatch) -> None:
    get_orders = broker.get_orders

    def refuse(*_args: Any) -> Any:
        monkeypatch.setattr(broker, "get_orders", get_orders)
        raise PermissionError("orders read refused before transport")

    monkeypatch.setattr(broker, "get_orders", refuse)


def _empty_generation() -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "macro_regime": {"regime": 1},
        "entries": [],
    }


@pytest.mark.parametrize(
    "case", ["flat", "adoption-stop", "premarket-reuse", "premarket-independent"]
)
def test_fresh_generation_reads_after_adoption_only_if_it_sent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    session = "PRE_MARKET" if case.startswith("premarket") else "RTH"
    sims = _paper_sims(session=session)
    broker = sims["ALPACA_PA1"]
    if case == "premarket-independent":
        original = execution.refresh_accounts

        def independent(*args: Any, **kwargs: Any) -> Any:
            kwargs.pop("raw_snapshots", None)
            return original(*args, **kwargs)

        monkeypatch.setattr(execution, "refresh_accounts", independent)

    def start_generation(_ctx: SimpleNamespace) -> None:
        broker.reset_call_log()
        if case != "flat":
            broker.open_position("NVDA", 1, "100")

    with patch.object(execution, "time", wraps=time) as clock:
        clock.monotonic.return_value = 100.0
        run = _run_p3_supervisor(
            tmp_path,
            sims,
            session=session,
            ticks=1,
            script={1: start_generation},
            cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
            scan_doc=_empty_generation(),
        )
    calls = [c.name for c in broker.calls()]
    assert calls[:3] == ["get_account", *_PAIR]
    if case == "adoption-stop":
        assert calls[calls.index("submit_order") + 1 :] == _PAIR
    elif case == "flat":
        assert calls == ["get_account", *_PAIR]
    else:
        assert calls.count("get_all_positions") == (2 if case == "premarket-independent" else 1)
    if case != "flat":
        assert len(broker.calls("submit_order")) == 1
        assert _stop_cover_qty(broker, "NVDA") == 1
    expected = ["ALPACA_PA1:NVDA:STOP_ATTACHED"] if session == "PRE_MARKET" else []
    assert run.status["stop_coverage"]["last_actions"] == expected


@pytest.mark.parametrize("fault", ["get_all_positions", "get_orders", "local-refusal"])
def test_failed_generation_leaves_timer_coverage_to_read_and_protect(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    sims = _paper_sims()
    broker = sims["ALPACA_PA1"]
    with patch.object(execution, "time", wraps=time) as clock:
        clock.monotonic.return_value = 100.0

        def start_generation(_ctx: SimpleNamespace) -> None:
            broker.reset_call_log()
            broker.open_position("NVDA", 1, "100")
            clock.monotonic.return_value = 102.0
            if fault == "local-refusal":
                _refuse_orders_once(broker, monkeypatch)
            else:
                broker.fail_next(fault, 503)

        run = _run_p3_supervisor(
            tmp_path,
            sims,
            session="RTH",
            ticks=1,
            script={1: start_generation},
            cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
            scan_doc=_empty_generation(),
        )
    refresh_reads = ["get_account", "get_all_positions"]
    if fault == "get_orders":
        refresh_reads.append("get_orders")
    calls = [c.name for c in broker.calls()]
    assert calls[: len(refresh_reads) + 2] == [*refresh_reads, *_PAIR]
    assert run.coverage["complete"] is True
    assert len(broker.calls("submit_order")) == 1
    assert _stop_cover_qty(broker, "NVDA") == 1


@pytest.mark.parametrize(
    "case",
    [
        "reuse",
        "independent",
        "covered",
        "full-page",
        "resize",
        "replace-422",
        "orders-503",
        "local-refusal",
    ],
)
def test_regt_pair_precedes_coverage_and_requires_complete_reads_without_send(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    sims = _paper_sims()
    broker = sims["ALPACA_PA1"]
    resize = case in {"resize", "replace-422"}
    missing_stop = not resize and case not in {"covered", "full-page"}
    broker.set_account(equity="100000", last_equity="100000", multiplier="4")
    broker.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    broker.open_position("NVDA", 3000 if resize else 1, "133.33")
    monkeypatch.setattr(execution, "_minute_of_day_et", lambda _now: 15 * 60 + 50)
    if case == "independent":
        original = execution.reconcile_eod_regt_trims

        def independent(*args: Any, **kwargs: Any) -> list[str]:
            kwargs.pop("coverage_pairs", None)
            return original(*args, **kwargs)

        monkeypatch.setattr(execution, "reconcile_eod_regt_trims", independent)
    before_coverage: list[list[str]] = []
    coverage_reads: list[str] = []
    read_snapshots = execution._read_broker_snapshots

    def observe_coverage(*args: Any, **kwargs: Any) -> Any:
        before_coverage.append([c.name for c in broker.calls()])
        result = read_snapshots(*args, **kwargs)
        coverage_reads.extend(c.name for c in broker.calls()[len(before_coverage[-1]) :])
        return result

    monkeypatch.setattr(execution, "_read_broker_snapshots", observe_coverage)
    with patch.object(execution, "time", wraps=time) as clock:
        clock.monotonic.return_value = 100.0

        def before_due(ctx: SimpleNamespace) -> None:
            clock.monotonic.return_value = 101.99
            if missing_stop:
                # The venue removed the existing stop. Both read sources must replace it.
                broker.cancel_order_by_id(ctx.guards["NVDA"].child.id)
            broker.reset_call_log()

        def due(ctx: SimpleNamespace) -> None:
            assert not before_coverage and not broker.calls()
            clock.monotonic.return_value = 102.0
            ctx.guards["NVDA"].last_stop_replace_mono = 0.0
            if case == "orders-503":
                broker.fail_next("get_orders", 503)
            elif case == "replace-422":
                broker.fail_next("replace_order_by_id", 422)
            elif case == "local-refusal":
                _refuse_orders_once(broker, monkeypatch)
            elif case == "full-page":
                get_orders = broker.get_orders

                def full_page(*args: Any) -> Any:
                    monkeypatch.setattr(broker, "get_orders", get_orders)
                    return get_orders(*args) * execution.runner.OPEN_ORDER_READ_LIMIT

                monkeypatch.setattr(broker, "get_orders", full_page)

        run = _run_p3_supervisor(
            tmp_path,
            sims,
            session="RTH",
            ticks=2,
            script={1: before_due, 2: due},
            cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        )
    (regt_reads,) = before_coverage
    assert regt_reads[:2] == (_PAIR[:1] if case == "local-refusal" else _PAIR)
    assert ("replace_order_by_id" in regt_reads) == resize
    assert coverage_reads == ([] if case in {"reuse", "covered"} else _PAIR)
    assert run.coverage["complete"] is True
    if missing_stop:
        assert run.status["stop_coverage"]["last_actions"] == ["ALPACA_PA1:NVDA:STOP_ATTACHED"]
        assert _stop_cover_qty(broker, "NVDA") == 1
        assert len(broker.calls("submit_order")) == 1
    elif not resize:
        assert run.coverage["all_shares_protected"] is True
        assert run.status["stop_coverage"]["last_actions"] == []
        assert not broker.calls("submit_order")
    assert run.status["stop_coverage"]["reconcile_secs"] == 2.0


def test_saturated_minute_at_transport(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = _live_sim(session="RTH")
    farm, lane = _live_farm(tmp_path, sim)
    sim.open_position("NVDA", 1, "100")
    sim.open_position("AMD", 1, "100")
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")
    ratchet = guards["NVDA"]
    assert _cover(farm, {"NVDA": ratchet}, "RTH")
    assert _stop_cover_qty(sim, "NVDA") == 1 and guards["AMD"].child is None
    sim.set_price("SPY", "100")
    parent = sim.submit_order(
        LimitOrderRequest(
            symbol="SPY",
            qty=1,
            side=OrderSide.BUY,
            limit_price=100,
            time_in_force=TimeInForce.GTC,
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=98),
            client_order_id="noesis-ceiling",
        )
    )
    flatten = execution.Guard(
        lane,
        "noesis-ceiling",
        "SPY",
        "LONG",
        Decimal(98),
        Decimal(98),
        Decimal("0.015"),
        "RTH",
        False,
        parent,
    )
    flatten.fetch()
    assert flatten.child is not None
    assert sim.inspect_position("SPY") is not None
    sim.set_price("NVDA", "104")
    # Let ALL setup calls expire. Advance the wall and monotonic clocks together.
    mono_start = time.monotonic() + 61
    start = time.time() + 61
    elapsed = 0.0
    monkeypatch.setattr(time, "time", lambda: start + elapsed)
    monkeypatch.setattr(time, "monotonic", lambda: mono_start + elapsed)
    ratchet.last_stop_replace_mono = 0
    sim.reset_call_log()
    ratchet.on_price(Decimal(104), "RTH")
    assert [c.name for c in sim.calls()] == ["replace_order_by_id"]
    sim.complete_replace()
    ratchet.fetch()
    while lane.live_capacity(is_exit=False):
        lane.broker_read(sim.get_clock)
    ordinary = lane.rate_budget.max_rpm - lane.rate_budget.exit_reserve_rpm
    assert len(sim.calls()) == len(lane.rate_budget._timestamps) == ordinary
    checked = 0
    for tick in range(30):
        elapsed = 2.0 * tick
        snap, faults = execution._read_broker_snapshots(farm, time.time())
        assert faults == [] and list(snap) == [lane.account]
        assert [c.name for c in sim.calls()[-2:]] == _PAIR
        for _ in range(2 if tick < 10 else 1):
            ratchet.last_stop_replace_mono = 0
            ratchet.on_price(Decimal(105 + checked), "RTH")
            checked += 1
    assert lane.counters["stop_replace_deferred_total"] == checked == 40
    assert len(sim.calls("replace_order_by_id")) == 1
    assert _stop_cover_qty(sim, "NVDA") == 1
    before = len(sim.calls())
    assert before == ordinary + 60
    flatten.reverse_flatten = True
    elapsed = 58.1
    flatten.on_price(Decimal(100), "RTH")
    assert [c.name for c in sim.calls()[before:]] == ["get_order_by_id", "cancel_order_by_id"]
    elapsed = 59.2
    flatten.on_price(Decimal(100), "RTH")
    assert [c.name for c in sim.calls()[before + 2 :]] == [
        "get_order_by_id",
        "get_order_by_client_id",
        "get_open_position",
        "submit_order",
    ]
    assert sim.inspect_position("SPY") is None
    elapsed = 59.99
    # The scheduled pair already attested the other symbol's uncovered position.
    assert execution._ensure_guard_stop_coverage(
        lane,
        guards["AMD"],
        position_qty=Decimal(1),
        qty_available=Decimal(1),
        current_price=Decimal(100),
        open_orders=snap[lane.account][1],
        session="RTH",
        now_utc=datetime.fromtimestamp(time.time(), UTC),
    ) == ["ALPACA_LIVE1:AMD:STOP_ATTACHED"]
    assert _stop_cover_qty(sim, "AMD") == 1 and sim.calls()[-1].name == "submit_order"
    assert len(sim.calls()) == len(lane.rate_budget._timestamps) == 160
    assert not lane.live_capacity(is_exit=True)
    elapsed = 60.0
    assert lane.live_capacity(is_exit=True)


def test_live_transport_accounting(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim = _live_sim(session="RTH")
    farm, lane = _live_farm(tmp_path, sim)
    raw: dict[str, tuple[list[Any], list[Any]]] = {}
    execution.refresh_accounts(farm, sim.now, "RTH", publish=False, raw_snapshots=raw)
    assert [c.name for c in sim.calls()] == ["get_account", *_PAIR]
    assert (
        execution.ensure_native_protective_stops(
            farm, {}, session="RTH", now_utc=sim.now, snapshots=raw
        )
        == []
    )
    lane.sync_broker_fills_and_status(publish_status=False)
    assert [c.name for c in sim.calls()[3:]] == ["get_account", *_PAIR]
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
    assert lane.trading_reads().get_clock().is_open
    assert execution._entry_borrow_etb(lane, "NVDA", lane.trading_reads().get_asset("NVDA"))
    assert len(sim.calls("get_asset")) == 1
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    sim.open_position("NVDA", 1, "100")
    guards: dict[str, execution.Guard] = {}
    (g,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    rp = _repeg(lane)
    rp.broker_order_id = g.child.id
    assert (
        execution.reconcile_pending_entry_repeg(rp, data=None, feed=DataFeed.SIP) == "LOW_HEADROOM"
    )
    pairs: dict[str, tuple[list[Any], list[Any]]] = {}
    execution.reconcile_eod_regt_trims(
        farm,
        guards,
        session="RTH",
        now_utc=sim.now.replace(hour=20, minute=55),
        coverage_pairs=pairs,
    )
    assert lane.account in pairs
    count = len(sim.calls())
    assert execution._read_broker_snapshots(farm, time.time(), pairs) == (pairs, [])
    assert len(lane.rate_budget._timestamps) == count == len(sim.calls())
    req = conv.ExtremeVolumeReconcileInput(
        symbol="NVDA",
        position_side="LONG",
        current_price=Decimal(145),
        vwap_price=Decimal(139),
        reconcile_level_px=Decimal("145.50"),
        favorable_r_multiple=Decimal(3),
        vwap_extension_natr=Decimal("2.5"),
        climax_bar_vol_ratio=Decimal("5.5"),
        tod_rvol=Decimal("4.2"),
        climax_vol_zscore=Decimal("3.8"),
        rejection_wick_ratio=Decimal("0.48"),
        failed_continuation=True,
        at_session_extreme=True,
        n_reconcile_events=25,
        reconcile_reversal_hit_rate=Decimal("0.68"),
        etb_available=True,
        equity_usd=Decimal(1),
    )
    for _ in range(2):
        assert (
            g.maybe_trigger_extreme_volume_reconcile_reverse(req, rate_budget=lane.rate_budget)[
                1
            ].blocked_reason
            == "SIZED_SHARES_ZERO"
        )
    assert len(sim.calls()) == count == len(lane.rate_budget._timestamps)
    sim.fail_next("get_all_positions", 503)
    assert execution._read_broker_snapshots(farm, time.time()) == (
        {},
        [f"{lane.account}:*:READ_FAULT"],
    )
    assert len(sim.calls()) == count + 1 == len(lane.rate_budget._timestamps)


def test_supervisor_fill_burst_and_fresh_generation_wire_parity(tmp_path: pathlib.Path) -> None:
    sim = _live_sim(session="RTH")
    # The supervisor fixture uses real refresh_accounts, with the streams driven offline.
    # Fill flags coalesce; only scheduled pairs, the attach and its verification spend reserve.
    epoch = time.time()
    elapsed = 0.0
    with patch.object(execution, "time", wraps=time) as clock:
        clock.monotonic.side_effect = lambda: 100.0 + elapsed
        clock.time.side_effect = lambda: epoch + elapsed

        def step(ctx: SimpleNamespace) -> None:
            nonlocal elapsed
            tick = ctx.drive.loop_ticks
            lane = ctx.farm.lanes["ALPACA_LIVE1"]
            if tick == 1:
                assert len(lane.rate_budget._timestamps) == len(sim.calls())
            if tick == 2:
                # The flat fresh generation reused refresh's two reads. No invisible traffic.
                assert [c.name for c in sim.calls()[-3:]] == ["get_account", *_PAIR]
                assert len(lane.rate_budget._timestamps) == len(sim.calls())
                elapsed = 1.0
                while lane.live_capacity(is_exit=False):
                    lane.broker_read(sim.get_clock)
                sim.reset_call_log()
                (tmp_path / "manifests" / "live_whole_market_movers_manifest.json").unlink(
                    missing_ok=True
                )
            if tick == 2:
                sim.open_position("AMD", "0.25", 100)
                _journal_row(lane, "flat-ambiguous", "INTC")
            if tick == 60:
                assert len(sim.calls()) + 93 == len(lane.rate_budget._timestamps)
                assert lane.live_capacity(is_exit=True, slots=6)
            if tick == 47:
                sim.open_position("NVDA", 1, 100)
            if tick == 48:
                assert _stop_cover_qty(sim, "NVDA") == 1
                assert lane.symbol_lock.snapshot().get("INTC") == lane.account
            if tick >= 2:
                elapsed = float(tick - 1)
                for _ in range(3):
                    ctx.drive.trade_updates.emit("partial_fill", "NVDA" if tick == 47 else "AMD")

        with patch.object(pf, "time", clock):
            run = _run_p3_supervisor(
                tmp_path,
                sim,
                session="RTH",
                ticks=61,
                script=dict.fromkeys(range(1, 62), step),
                trade_updates=True,
                scan_doc=_empty_generation(),
                cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
                constants={"CLOCK_SKEW_CHECK_SECS": 1000.0, "LIVE_TCA_SYNC_INTERVAL_SECS": 1000.0},
            )
    assert run.status["stop_coverage"]["reconcile_faults"] == 0
    names = [c.name for c in sim.calls()]
    assert names.count("submit_order") == 1
    assert _stop_cover_qty(sim, "NVDA") == 1
    assert run.farm.lanes["ALPACA_LIVE1"].counters["restore_lookup_deferred_total"] >= 1
    assert names.count("get_all_positions") == names.count("get_orders") == 31
    assert len(names) == names.count("get_all_positions") * 2 + 1
    assert len(names) < 67
    with pf.open_bounded_duckdb(run.farm.lanes["ALPACA_LIVE1"].duckdb_path) as db:
        assert db.execute(
            "SELECT closed_at FROM paper_entry_decisions WHERE client_order_id='flat-ambiguous'"
        ).fetchone() == (None,)


def _journal_row(lane: pf.AlpacaPaperLane, cid: str, symbol: str) -> None:
    lane.duckdb_path.parent.mkdir(exist_ok=True, parents=True)
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id,symbol,side,session,origin,"
            "entry_authority,decision_price,arrival_price,initial_stop,natr_pct,annual_rate) "
            "VALUES (?,?,'LONG','RTH','OWNER_LINEAGE','OWNER_LINEAGE',100,100,98,0.01,0)",
            [cid, symbol],
        )


@pytest.mark.parametrize("spare", [0, 1])
def test_bulk_flatten_never_strips_last_stop(tmp_path: pathlib.Path, spare: int) -> None:
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 1, 100)
    farm, lane = _live_farm(tmp_path, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert _stop_cover_qty(sim, "NVDA") == 1
    while len(lane.rate_budget._timestamps) < 160 - spare:
        lane.broker_read(sim.get_clock, is_exit=True)
    before = len(sim.calls())
    if spare:
        _, closed = lane.broker_flatten()
        assert [item.status for item in closed] == [200]
        assert sim.inspect_position("NVDA") is None
    else:
        with pytest.raises(pf.LaneRateDeferred):
            lane.broker_flatten()
        assert sim.inspect_position("NVDA") is not None and _stop_cover_qty(sim, "NVDA") == 1
    assert [c.name for c in sim.calls()[before:]] == ["close_all_positions"] * spare


@pytest.mark.parametrize("bad", ["positions", "orders", "full"])
def test_unattested_book_never_releases_stop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 1, 100)
    farm, lane = _live_farm(tmp_path, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert _stop_cover_qty(sim, "NVDA") == 1
    call = sim.get_all_positions if bad == "positions" else sim.get_orders

    def malformed(*args: Any) -> Any:
        value = call(*args)
        return value * execution.runner.OPEN_ORDER_READ_LIMIT if bad == "full" else None

    monkeypatch.setattr(sim, call.__name__, malformed)
    assert execution._read_broker_snapshots(farm, time.time()) == (
        {},
        [f"{lane.account}:*:READ_FAULT"],
    )
    assert execution.ensure_native_protective_stops(farm, {}, session="RTH", now_utc=sim.now) == [
        f"{lane.account}:*:READ_FAULT"
    ]
    assert _stop_cover_qty(sim, "NVDA") == 1 and not sim.calls("cancel_order_by_id")


def test_live_pair_dispatch_clock_and_reservation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = _live_sim(session="RTH")
    farm, lane = _live_farm(tmp_path, sim)
    tick = 100.0
    wall = time.time()
    monkeypatch.setattr(time, "monotonic", lambda: tick)
    monkeypatch.setattr(time, "time", lambda: wall)
    for _ in range(158):
        lane.broker_read(sim.get_clock, is_exit=True)
    original = sim.get_all_positions

    def delay() -> Any:
        nonlocal tick, wall
        pos = original()
        # Another protected caller cannot take the second reserved slot.
        with pytest.raises(pf.LaneRateDeferred):
            lane.broker_read(sim.get_clock, is_exit=True)
        tick += 1
        wall -= 0.55
        return pos

    monkeypatch.setattr(sim, "get_all_positions", delay)
    assert execution._read_broker_snapshots(farm, wall)[1] == []
    assert list(lane.rate_budget._timestamps)[-2:] == [100, 101]
    assert len(sim.calls()) == 160
    tick = 160.0
    for _ in range(158):
        lane.broker_read(sim.get_clock, is_exit=True)
    count = len(sim.calls())
    assert execution._read_broker_snapshots(farm, wall)[1] == [f"{lane.account}:*:READ_DEFERRED"]
    assert len(sim.calls()) == count and len(lane.rate_budget._timestamps) == 159
    lane.broker_read(sim.get_clock, is_exit=True)
    with pytest.raises(pf.LaneRateDeferred):
        lane.broker_read(sim.get_clock, is_exit=True)
    assert len(lane.rate_budget._timestamps) == 160


def test_paper_failed_book_and_one_slot_timer_preserved(tmp_path: pathlib.Path) -> None:
    sims = _paper_sims(session="RTH")
    sim = sims["ALPACA_PA1"]
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes["ALPACA_PA1"]
    sim.open_position("NVDA", 1, 100)
    sim.fail_next("get_orders", 503)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert _stop_cover_qty(sim, "NVDA") == 1
    rb = lane.rate_budget
    now = time.time()
    while len(rb._timestamps) < rb.max_rpm - rb.exit_reserve_rpm - 1:
        assert rb.try_consume(now, is_exit=False)
    sim.reset_call_log()
    assert execution._read_broker_snapshots(farm, now)[1] == [f"{lane.account}:*:READ_DEFERRED"]
    assert not sim.calls() and len(rb._timestamps) == rb.max_rpm - rb.exit_reserve_rpm


@pytest.mark.parametrize("refusal", ["equity", "rate", "timeout"])
def test_settle_only_definitive_no_send(tmp_path: pathlib.Path, refusal: str) -> None:
    sim = _live_sim(session="RTH")
    farm, lane = _live_farm(tmp_path, sim)
    _journal_row(lane, "owner-test", "NVDA")
    farm.symbol_lock.try_claim("NVDA", lane.account)
    if refusal != "equity":
        lane.equity_verified_at = time.time()
    if refusal == "timeout":
        sim.fail_next("submit_order", "timeout")
    elif refusal == "rate":
        while lane.live_capacity(is_exit=False):
            lane.broker_read(sim.get_clock)
    req = LimitOrderRequest(
        symbol="NVDA",
        qty=1,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.GTC,
        limit_price=100,
        client_order_id="owner-test",
    )
    with pytest.raises((PermissionError, pf.LaneRateDeferred, TimeoutError)):
        lane.broker_submit(req, intent="OWNER_LINEAGE_ENTRY", journaled_entry=True)
    assert len(sim.calls("submit_order")) == int(refusal == "timeout")
    assert ("NVDA" in lane.symbol_lock.snapshot()) == (refusal == "timeout")
    assert not execution._symbol_has_owner_lineage(lane, "NVDA")
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        assert db.execute("SELECT closed_at IS NULL FROM paper_entry_decisions").fetchone() == (
            refusal == "timeout",
        )
        assert db.execute(
            "SELECT count(*) FROM paper_entry_decisions WHERE closed_at IS NOT NULL "
            "AND NOT regexp_matches(coalesce(close_cause,''),?)",
            [pf._NO_TRADE_CAUSE_PATTERN],
        ).fetchone() == (0,)
        db.execute("UPDATE paper_entry_decisions SET closed_at=now(), close_cause='STOP_FILLED'")
    assert execution._symbol_has_owner_lineage(lane, "NVDA")


def test_seven_standalone_probes_share_five_admissions(tmp_path: pathlib.Path) -> None:
    from tier0_sota.live import runner

    sim = _live_sim(session="RTH")
    live = tmp_path / "live"
    _, lane = _live_farm(live, sim)
    for symbol in ("AMD", "NVDA"):
        sim.open_position(symbol, 1, 100)
    for _ in range(160):
        lane.broker_read(sim.get_clock, is_exit=True)
    clients = SimpleNamespace(trading=sim, data=None, market_streams=None, trade_updates=None)
    with (
        patch.object(runner, "verify_live_environment", return_value=False),
        patch.object(pf, "resolve_alpaca_live_env_creds", return_value=("offline", "offline")),
        patch.object(pf, "build_alpaca_live_clients", return_value=clients),
        patch.object(pf, "monotonic_ns", return_value=0) as tick,
        patch.object(pf.time, "time", return_value=time.time()) as wall,
    ):

        def probe() -> dict[str, Any]:
            return runner.run_live_self_check(live, shared_dir=tmp_path / "shared")

        for _ in range(7):
            assert probe()["start_blockers"] == ["DEFERRED_LIVE_TV_PROBE_BUDGET"]
        assert [c.name for c in sim.calls()[160:]] == [
            "get_account",
            *_PAIR,
            "get_clock",
            "get_asset",
        ]
        assert len(sim.calls()) == 165 and len(lane.rate_budget._timestamps) == 160
        tick.return_value = 59_999_999_999
        assert probe()["status"] == "DEFERRED" and len(sim.calls()) == 165
        tick.return_value += 1
        wall.return_value += 60
        report = probe()
        assert report["start_blockers"] == [] and report["positions_count"] == 2
        assert {r["symbol"] for r in report["coverage"]["share_protection_table"]} == {
            "AMD",
            "NVDA",
        }
        assert [c.name for c in sim.calls()[165:]] == [
            "get_account",
            *_PAIR,
            "get_clock",
            "get_asset",
        ]
        assert [c.path.rsplit("/", 1)[-1] for c in sim.calls("get_asset")] == ["AMD", "NVDA"]
        # At AMD's TTL boundary its tradability must be re-read. NVDA is still fresh.
        tick.return_value = 900_000_000_000
        wall.return_value += 840
        sim.set_asset("AMD", tradable=False)
        refreshed = probe()
        assert next(p for p in refreshed["positions"] if p["symbol"] == "AMD")["eligible"] is False
        assert [c.path.rsplit("/", 1)[-1] for c in sim.calls("get_asset")] == ["AMD", "NVDA", "AMD"]


def test_truncated_live_probe_ledger_holds_one_window(tmp_path: pathlib.Path) -> None:
    from tier0_sota.live import runner

    sim = _live_sim(session="RTH")
    sim.open_position("AMD", 1, 100)
    live = tmp_path / "live"
    live.mkdir()
    ledger = live / "live_tv_probe_budget.sqlite3"
    ledger.touch()
    farm, _ = _live_farm(live, sim)
    with (
        patch.object(runner, "verify_live_environment", return_value=False),
        patch.object(runner, "build_live_venue_coordinator", return_value=farm),
        patch.object(pf, "monotonic_ns", return_value=0) as tick,
    ):
        for now in (0, 59_999_999_999):
            tick.return_value = now
            report = runner.run_live_self_check(live, shared_dir=tmp_path / "shared")
            assert report["start_blockers"] == ["DEFERRED_LIVE_TV_PROBE_BUDGET"]
            assert not sim.calls() and ledger.stat().st_size > 0
        tick.return_value += 1
        report = runner.run_live_self_check(live, shared_dir=tmp_path / "shared")
        assert report["positions_count"] == 1 and report["start_blockers"] == []
        assert [c.name for c in sim.calls()] == ["get_account", *_PAIR, "get_clock", "get_asset"]


def test_published_replay_accounting(tmp_path: pathlib.Path) -> None:
    from tier0_sota.live import runner

    sim = _live_sim(session="RTH")
    _, lane = _live_farm(tmp_path / "live", sim)
    sim.open_position("NVDA", 1, 100)
    sim.open_position("AMD", 1, 100)
    # Unmatched owner fills cause the ancestry resolver to check the journal's candidate parent.
    _journal_row(lane, "unknown-parent", "NVDA")
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute("UPDATE paper_entry_decisions SET decided_at=?", [sim.now - timedelta(days=1)])
    runner.reconcile_fills(lane)
    names = [c.name for c in sim.calls()]
    assert names.count("get_account_activities") == 1 and names.count("get_order_by_id") == 2
    assert "get_order_by_client_id" in names
    assert len(sim.calls()) == len(lane.rate_budget._timestamps)


@pytest.mark.parametrize(
    ("used", "percent", "expected"),
    [
        (32, "N/A", (32, 20.0)),
        (None, "NaN", (None, None)),
        (None, "Inf", (None, None)),
        (None, "50.0", (None, 50.0)),
        (None, None, (None, None)),
        (-1, "-2", (None, None)),
    ],
)
def test_historical_coverage_does_not_set_live_budget(
    used: int | None, percent: str | None, expected: tuple[int | None, float | None]
) -> None:
    from scripts.refresh_live_tier1_telemetry import _extract_live_rate_budget_utilization

    from tier0_sota.live.workflow_manifest import _extract_account_utilization

    now = datetime.now(UTC)
    cov = {
        "generated_at_utc": (now - timedelta(days=1)).isoformat(),
        "rate_budget": {
            "ALPACA_LIVE1": {
                "used_rpm_60s": 900,
                "max_rpm": 1000,
                "exit_reserve_rpm": 100,
                "entry_modify_rpm_budget": 900,
            }
        },
    }
    current = {
        "generated_at_utc": now.isoformat(),
        "rate_budget_live_rpm": {
            "per_account": {
                "ALPACA_LIVE1": {
                    "used_rpm_60s": used,
                    "utilization_pct": percent,
                    "max_rpm": 160,
                    "exit_reserve_rpm": 67,
                    "entry_modify_budget_rpm": 93,
                }
            }
        },
    }
    tel = _extract_live_rate_budget_utilization(
        cov_doc=cov, exec_doc=current, broker_ratelimit_headers=None
    )
    assert (
        tel["max_rpm"],
        tel["exit_reserve_rpm"],
        tel["entry_modify_rpm_budget"],
        tel["effective_live_reserve_fraction"],
    ) == (160, 67, 93, 0.41875)
    util = _extract_account_utilization(
        account="ALPACA_LIVE1",
        environment="LIVE",
        lane_id=None,
        venue_profile=execution.engine.LIVE_TIERED_VENUE_ID,
        ready=True,
        default_max_rpm=160,
        cov_doc=cov,
        exec_doc=current,
    )
    assert (util.max_rpm, util.exit_reserve_rpm, util.entry_modify_rpm_budget) == (160, 67, 93)
    assert (tel["used_rpm_60s"], tel["utilization_pct"]) == expected
    assert (util.used_rpm_60s, util.utilization_pct) == expected
    json.dumps(tel, allow_nan=False)


@pytest.mark.parametrize("reject", [True, False])
def test_k4_bulk_reports_embedded_liquidation_failure(tmp_path: pathlib.Path, reject: bool) -> None:
    sim = _live_sim(session="RTH")
    farm, lane = _live_farm(tmp_path, sim)
    for symbol in ("AMD", "NVDA"):
        sim.open_position(symbol, 1, 100)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert all(_stop_cover_qty(sim, symbol) == 1 for symbol in ("AMD", "NVDA"))
    while len(lane.rate_budget._timestamps) < 159:
        lane.broker_read(sim.get_clock, is_exit=True)
    if reject:
        sim.reject_next_order()
        with pytest.raises(RuntimeError, match="AMD:status=rejected http=200"):
            lane.broker_flatten()
        assert sim.inspect_position("AMD") is not None and _stop_cover_qty(sim, "AMD") == 0
    else:
        assert len(lane.broker_flatten()[1]) == 2 and sim.inspect_position("AMD") is None
    assert sim.inspect_position("NVDA") is None and len(sim.calls("close_all_positions")) == 1
    assert len(lane.rate_budget._timestamps) == 160


def test_k4_bulk_names_every_failure(tmp_path: pathlib.Path) -> None:
    sim = _live_sim(session="RTH")
    _, lane = _live_farm(tmp_path, sim)
    ok = [
        {"symbol": s, "status": 200, "body": {"status": s}}
        for s in ("NEW", "ACCEPTED", "PENDING_NEW", "PARTIALLY_FILLED", "FILLED")
    ]
    bad: list[dict[str, Any]] = [
        {"symbol": s, "status": 200, "body": {"status": s}}
        for s in ("Canceled", "EXPIRED", "suspended", "future_status")
    ]
    bad.append({"symbol": "XYZ", "status": 403, "body": {"message": "not permitted"}})
    bad.extend(
        {"symbol": s.name, "status": 200, "body": SimpleNamespace(status=s)}
        for s in (OrderStatus.DONE_FOR_DAY, OrderStatus.CALCULATED, OrderStatus.STOPPED)
    )
    bad.extend(
        {"symbol": sym, "status": 200, "body": body}
        for sym, body in (("MISSING", {}), ("NULL", {"status": None}), ("EMPTY", {"status": " "}))
    )
    with patch.object(sim, "close_all_positions", side_effect=[ok, ok + bad]):
        assert lane.broker_flatten()[1] == ok
        with pytest.raises(RuntimeError) as caught:
            lane.broker_flatten()
    assert "reconcile protection" in str(caught.value)
    for row in bad:
        symbol = row["symbol"]
        status = "unknown" if symbol in {"MISSING", "NULL", "EMPTY", "XYZ"} else symbol.lower()
        assert f"{symbol}:status={status} http={row['status']}" in str(caught.value)


@pytest.mark.parametrize("malformed", ["future_status", "missing", None, ""])
def test_k4_sdk_decoder_failure_requires_reconciliation(
    tmp_path: pathlib.Path, malformed: str | None
) -> None:
    sim = _live_sim(session="RTH")
    _, lane = _live_farm(tmp_path, sim)
    sim.open_position("AMD", 1, 100)
    handler = sim._handle_close_all_positions

    def wire_json(params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = handler(params)
        if malformed == "missing":
            del rows[0]["body"]["status"]
        else:
            rows[0]["body"]["status"] = malformed
        _respond(sim, "/v2/positions", method="DELETE", status=200)
        return rows

    # Only the simulated REST response changes. The SDK's list TypeAdapter still runs.
    with (
        patch.object(sim, "_handle_close_all_positions", wire_json),
        pytest.raises(RuntimeError) as caught,
    ):
        lane.broker_flatten()
    assert isinstance(caught.value.__cause__, ValidationError)
    expected = "future_status" if malformed == "future_status" else "validation_error"
    assert f"AMD:status={expected} http=200 (transport)" in str(caught.value)
    assert "reconcile protection" in str(caught.value)
    assert len(sim.calls("close_all_positions")) == 1


def _flatten_sdk_response(tmp_path: pathlib.Path, body: bytes) -> RuntimeError:
    client = TradingClient("AK-offline", "offline", paper=False)
    lane = pf.AlpacaLiveVenueCoordinator(tmp_path, trading_client=client).lanes["ALPACA_LIVE1"]
    adapter = client._session.get_adapter("https://offline.invalid")

    def send(request: Any, **kwargs: Any) -> Response:
        assert request.method == "DELETE" and request.url.endswith(
            "/v2/positions?cancel_orders=True"
        )
        response = Response()
        response.request, response.status_code, response._content = request, 207, body
        return response

    # Exercise Session.send's real response hooks, RESTClient.response.json() and the SDK decoder.
    with (
        patch.object(adapter, "send", side_effect=send) as wire,
        pytest.raises(RuntimeError) as caught,
    ):
        lane.broker_flatten()
    wire.assert_called_once()
    return caught.value


def test_k4_sdk_mixed_207_reports_every_refusal(tmp_path: pathlib.Path) -> None:
    sim = _live_sim(session="RTH")
    sim.open_position("AMD", 1, 100)
    rows = sim._handle_close_all_positions({"cancel_orders": True})
    rows[0]["body"]["status"] = "bogus_unknown"
    rows.append(
        {"symbol": "NVDA", "status": 403, "body": {"code": 40310000, "message": "close refused"}}
    )
    exc = _flatten_sdk_response(tmp_path, json.dumps(rows).encode())
    assert isinstance(exc.__cause__, ValidationError)
    assert "AMD:status=bogus_unknown http=200" in str(exc)
    assert "NVDA:status=unknown http=403 message=close refused" in str(exc)
    assert "http=207 (transport)" in str(exc) and "reconcile protection" in str(exc)


@pytest.mark.parametrize("body", [b'[{"symbol": "AMD"', b"{}"])
def test_k4_sdk_unreadable_207_requires_all_holdings_reconciliation(
    tmp_path: pathlib.Path, body: bytes
) -> None:
    exc = _flatten_sdk_response(tmp_path, body)
    assert isinstance(exc.__cause__, ValidationError if body == b"{}" else RequestsJSONDecodeError)
    for expected in (
        "http=207 (transport)",
        "could not be decoded to identify affected symbols",
        "stops may have been canceled",
        "all holdings",
        "restore protection",
    ):
        assert expected in str(exc)


def test_asset_sdk_decode_failure_blocks_self_check(tmp_path: pathlib.Path) -> None:
    from tier0_sota.live import runner

    sim = _live_sim(session="RTH")
    sim.open_position("AMD", 1, 100)
    farm, _ = _live_farm(tmp_path, sim)
    handler = sim._handle_get_asset

    def wire_json(params: dict[str, Any], symbol: str) -> dict[str, Any]:
        body = handler(params, symbol)
        del body["tradable"]
        return body

    with (
        patch.object(runner, "verify_live_environment", return_value=False),
        patch.object(runner, "build_live_venue_coordinator", return_value=farm),
        patch.object(sim, "_handle_get_asset", wire_json),
    ):
        report = runner.run_live_self_check(tmp_path, shared_dir=tmp_path / "shared")
    assert report["start_blockers"] == ["LIVE_TV_PROBE_ASSET_UNVERIFIED"]
    assert report["status"] == "DEFERRED" and "stops_to_attach" not in report
    assert [call.name for call in sim.calls()] == ["get_account", *_PAIR, "get_clock", "get_asset"]


def test_corrupt_probe_tradability_needs_fresh_admission(tmp_path: pathlib.Path) -> None:
    sim = _live_sim(session="RTH")
    _, lane = _live_farm(tmp_path, sim)
    probe = pf._LiveTradingReads(lane, False, tmp_path)
    sim.set_asset("AMD", tradable=False)
    with patch.object(pf, "monotonic_ns", return_value=0) as tick:
        assert probe.get_asset("AMD").tradable is False
        for _ in range(4):
            probe.get_clock()
        with closing(sqlite3.connect(tmp_path / "live_tv_probe_budget.sqlite3")) as db, db:
            db.execute("PRAGMA ignore_check_constraints=ON")
            db.execute("UPDATE probe_asset_cache SET tradable=2 WHERE symbol='AMD'")
        with pytest.raises(pf.ProbeRateDeferred, match="BUDGET"):
            probe.get_asset("AMD")
        assert len(sim.calls("get_asset")) == 1
        with closing(sqlite3.connect(tmp_path / "live_tv_probe_budget.sqlite3")) as db:
            assert db.execute("SELECT tradable FROM probe_asset_cache").fetchall() == []
        tick.return_value = 60_000_000_000
        assert probe.get_asset("AMD").tradable is False and len(sim.calls("get_asset")) == 2


@pytest.mark.parametrize("reboot", [False, True])
def test_probe_asset_cache_checks_both_clocks(tmp_path: pathlib.Path, reboot: bool) -> None:
    sim = _live_sim(session="RTH")
    _, lane = _live_farm(tmp_path, sim)
    probe = pf._LiveTradingReads(lane, False, tmp_path)
    with (
        patch.object(pf, "monotonic_ns", return_value=100_000_000_000 if reboot else 0) as tick,
        patch.object(pf.time, "time", return_value=0.0) as utc,
    ):
        assert probe.get_asset("AMD").tradable is True
        sim.set_asset("AMD", tradable=False)
        if reboot:
            tick.return_value = 1_000_000_000
            utc.return_value = 1
        else:
            tick.return_value, utc.return_value = 840_000_000_000, 840
            assert probe.get_asset("AMD").tradable is True and len(sim.calls("get_asset")) == 1
            tick.return_value, utc.return_value = 900_000_000_000, 600
        assert probe.get_asset("AMD").tradable is False and len(sim.calls("get_asset")) == 2


def test_probe_migrates_legacy_cache_without_resetting_admissions(tmp_path: pathlib.Path) -> None:
    sim = _live_sim(session="RTH")
    _, lane = _live_farm(tmp_path, sim)
    sim.set_asset("AMD", tradable=False)
    probe = pf._LiveTradingReads(lane, False, tmp_path)
    with patch.object(pf, "monotonic_ns", return_value=0) as tick:
        for _ in range(5):
            probe.get_clock()
        with closing(sqlite3.connect(tmp_path / "live_tv_probe_budget.sqlite3")) as db, db:
            db.execute(
                "CREATE TABLE probe_asset_cache(symbol TEXT PRIMARY KEY, "
                "tradable INTEGER, cached_at_utc REAL)"
            )
            db.execute("INSERT INTO probe_asset_cache VALUES ('AMD', 1, ?)", [time.time()])
        with pytest.raises(pf.ProbeRateDeferred, match="BUDGET"):
            probe.get_asset("AMD")
        assert not sim.calls("get_asset")
        tick.return_value = 60_000_000_000
        assert probe.get_asset("AMD").tradable is False and len(sim.calls("get_asset")) == 1
