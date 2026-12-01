"""Tests for live performance manifests, early-entry scouts/spikes, auto-leverage & RPM governor."""

from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, TimeInForce
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import conviction as conv
from tier0_sota.live import execution, performance, scanner
from tier0_sota.live import paper_farm as pf
from tier0_sota.live.workflow_manifest import (
    WorkflowManifestV1,
    build_1000rpm_lossless_workflow_manifest,
)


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
    ok, reason = execution.admit_pending_reverse_on_tick(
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
    assert ok is False
    assert reason == "MTF_GREEN_TAPE_COUNTERTREND_DISARMED"
    assert lane.counters["disarmed_false_alarms"] == 1
    assert not getattr(sim, "orders", {})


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
                            "max_rpm": 1000,
                            "exit_reserve_rpm": 100,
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


def test_adaptive_rpm_governor_clamps_200_vs_1000_and_preserves_legacy_none(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Response hook captures broker headers; governor clamps 200 RPM & unlocks 1000 RPM."""
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    sim = FaultInjectingAlpacaSim(paper=False)
    farm = pf.AlpacaLiveVenueCoordinator(
        tmp_path / "live", trading_client=sim, data_client=None, autonomous_opt_in=False
    )
    lane = farm.lanes["ALPACA_LIVE1"]

    # Legacy behavior untouched when observed headers are None.
    assert execution._lane_trailing_modify_cadence_secs(
        lane, qty=1, fast_sell_armed=True, remaining_rpm=700
    ) == pytest.approx(0.40)
    assert execution._lane_trailing_modify_cadence_secs(
        lane, qty=1, fast_sell_armed=True, remaining_rpm=399
    ) == pytest.approx(1.0)

    # Simulate requests.Session hook capturing X-Ratelimit-Limit: 200 / Remaining: 190.
    class _HookSess:
        def __init__(self) -> None:
            self.hooks: dict[str, list[Any]] = {"response": []}

    lane.trading_client._session = _HookSess()  # type: ignore[attr-defined]
    lane._attach_ratelimit_header_hook()
    hook_fn = lane.trading_client._session.hooks["response"][0]  # type: ignore[attr-defined]
    hook_fn(SimpleNamespace(headers={"X-Ratelimit-Limit": "200", "X-Ratelimit-Remaining": "190"}))
    assert lane.observed_broker_ratelimit_limit == 200
    assert lane.observed_broker_ratelimit_remaining == 190

    gov_200 = pf.resolve_effective_rpm_governor(lane)
    assert gov_200["rpm_governor_mode"] == "CONSERVATIVE_200"
    assert gov_200["effective_max_rpm"] == 200
    assert gov_200["rate_limit_tier_mismatch"] is True
    assert gov_200["ratchet_cadence_secs"] == pytest.approx(1.5)
    assert execution._lane_trailing_modify_cadence_secs(
        lane, qty=1, fast_sell_armed=True, remaining_rpm=700
    ) == pytest.approx(1.5)

    # Upgrade to 1000 RPM header -> unlocks sub-second HIGH_RPM_1000 mode.
    hook_fn(SimpleNamespace(headers={"X-Ratelimit-Limit": "1000", "X-Ratelimit-Remaining": "850"}))
    gov_1000 = pf.resolve_effective_rpm_governor(lane)
    assert gov_1000["rpm_governor_mode"] == "HIGH_RPM_1000"
    assert gov_1000["effective_max_rpm"] == 1000
    assert gov_1000["rate_limit_tier_mismatch"] is False
    assert gov_1000["ratchet_cadence_secs"] == pytest.approx(0.40)
