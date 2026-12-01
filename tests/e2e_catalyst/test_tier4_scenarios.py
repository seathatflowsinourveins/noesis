"""Tier-4 Realistic Multi-Day Trading Week E2E Scenarios (6 scenarios: test_t4_s01..s06)."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import dspy
import exchange_calendars as ecals
import inspect_ai
import polars as pl
import pytest
import yaml
from alpaca.common.exceptions import APIError
from evals.dspy_self_reflect import configure_safe_dspy_cache, philosophy_convergence_metric
from evals.tier0_inspect_eval import tier0_safety_eval, verify_inspect_safety_suite
from pydantic import ValidationError
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.e2e_catalyst._impl_loader import (
    STRICT_ENV_VAR,
    invoke_schedule_exporter,
    is_strict_mode,
    require_attr,
    require_module,
    require_pydantic_field,
    resolve_attr_any,
)
from tests.e2e_catalyst.conftest import (
    EXPECTED_RISK_SHA256,
    FORBIDDEN_LIVE_PORTS,
    POSTWALL_NS,
    PREWALL_CUTOFF_NS,
    REPO_ROOT,
    count_zero_self_invention_violations,
    extract_grafana_panel_metrics,
    find_headless_chrome,
    is_live_mode,
    is_live_strict_mode,
    isolated_worktree_env,
    load_finos_catalyst_plugin_evidence,
    normalize_openbb_widget_specs,
    parse_prometheus_metric_names,
    probe_headless_chrome,
)
from tests.e2e_catalyst.fixtures.judge_rubrics import (
    REQUIRED_CATALYST_CATEGORIES,
    evaluate_r2_sota_rubric,
    probe_omniroute_llm_judge,
)
from tests.e2e_catalyst.fixtures.pit_catalyst_universe import (
    PITCatalystUniverseBundle,
    build_week_tapes,
    iso_to_ns,
)

from tier0_sota import conviction, discovery, engine, risk
from tier0_sota.live import execution, paper_farm, performance

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_CATALYST_METRICS: tuple[str, ...] = (
    "tier0_catalyst_events_total",
    "tier0_catalyst_feed_staleness_seconds",
    "tier0_catalyst_incentive_leverage_cap",
)


def _require_repo_artifact(rel_path: str, *, reason: str) -> Path:
    target = REPO_ROOT / rel_path
    if not target.exists():
        detail = f"artifact {rel_path!r} not found ({reason})"
        if is_strict_mode():
            pytest.fail(f"Strict E2E mode ({STRICT_ENV_VAR}=1) failed: {detail}", pytrace=False)
        pytest.skip(f"Awaiting M1-M5 merge: {detail}")
    return target


def _assert_risk_immutable() -> None:
    digest = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256, f"risk.py SHA-256 drifted: {digest}"


def _find_bin(name: str) -> str:
    candidate = Path(sys.executable).parent / name
    if candidate.is_file():
        return str(candidate)
    resolved = shutil.which(name)
    assert resolved is not None, f"{name} executable must be installed in active venv/PATH"
    return resolved


def _build_conviction_signal(**kwargs: Any) -> conviction.ConvictionSignalInput:
    return conviction.ConvictionSignalInput(**kwargs)


def _build_paper_plan(**kwargs: Any) -> paper_farm.PaperLaneEntryPlan:
    return paper_farm.PaperLaneEntryPlan(**kwargs)


def _probe_loopback_http(
    host: str, port: int, path: str, *, timeout_s: float = 3.0
) -> tuple[int, str]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Scenario 1: Biotech PDUFA & AdCom Week (W1)
# ---------------------------------------------------------------------------


def test_t4_s01_biotech_pdufa_adcom_week_long_short_binary_lifecycle(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    tmp_path: Path,
) -> None:
    """W1 (2026-09-21..25): BIOT AdCom Long + 4-tier R-lock + pyramid + CRLTX Short + Reg-T trim."""
    _assert_risk_immutable()
    tapes = build_week_tapes()
    w1 = tapes["W1"]
    assert len(w1.days) == 5
    assert w1.start_date == "2026-09-21" and w1.end_date == "2026-09-25"
    assert all(day.as_of_ns <= PREWALL_CUTOFF_NS for day in w1.days)

    fda_df = pl.read_parquet(pit_catalyst_bundle.fda_catalysts_path)
    biot_row = fda_df.filter(pl.col("event_id") == "EVT_FDA_001").to_dicts()[0]
    crltx_row = fda_df.filter(pl.col("event_id") == "EVT_FDA_003").to_dicts()[0]
    assert int(biot_row["adcom_vote_yes"]) == 11 and int(biot_row["adcom_vote_no"]) == 2
    assert float(biot_row["ep_rubric_base"]) == 94.0
    assert crltx_row["status"] == "CLINICAL_HOLD"

    # Baseline multi-day trailing ratchet + RTH house-money pyramid + 15:50 ET Reg-T trim
    biot_entry = Decimal(str(w1.days[0].prices["BIOT"][3]))  # 42.50
    biot_stop = risk.compute_capped_stop_price(biot_entry, "LONG")
    initial_stop = biot_stop
    peak_tier = 0
    for day in w1.days:
        high_px = Decimal(str(day.prices["BIOT"][1]))
        biot_stop, tier, eff_trail = engine.compute_progressive_trailing_stop(
            entry_price=biot_entry,
            side="LONG",
            favorable_extreme=high_px,
            current_stop=biot_stop,
            session="RTH",
            natr_pct=Decimal("0.025"),
            initial_stop=initial_stop,
        )
        assert eff_trail <= risk.MAX_STOP_LOSS_PCT
        peak_tier = max(peak_tier, tier)
    assert peak_tier >= 2
    assert biot_stop > biot_entry

    pyramid_plan = conviction.evaluate_house_money_pyramid_tranche(
        conviction.HouseMoneyPyramidInput(
            symbol="BIOT",
            side="LONG",
            session="RTH",
            equity_usd=Decimal("100000"),
            start_equity_usd=Decimal("100000"),
            existing_qty=200,
            avg_entry_price=biot_entry,
            current_price=Decimal(str(w1.days[3].prices["BIOT"][3])),
            current_stop_price=biot_stop,
            current_lock_tier=peak_tier,
            unprotected_shares_count=0,
            macro_regime=1,
            research_conviction_score=Decimal("92.0"),
            target_vol_annual=Decimal("0.30"),
            realized_vol_annual=Decimal("0.20"),
            minute_of_day_et=11 * 60,
        )
    )
    assert pyramid_plan.allowed is True
    assert pyramid_plan.unprotected_shares_count == 0

    margin_snap = conviction.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("200000"),
        effective_buying_power_usd=Decimal("200000"),
        regt_buying_power_usd=Decimal("200000"),
    )
    biot_policy = conviction.AssetMarginPolicy(
        symbol="BIOT",
        side="LONG",
        marginable=True,
        is_leveraged_or_inverse=False,
        etf_leverage_factor=Decimal("1"),
        broker_mmr=Decimal("0.25"),
        finra_floor_mmr=Decimal("0.25"),
        effective_mmr=Decimal("0.25"),
        max_asset_notional_mult=Decimal("2"),
        cash_only=False,
    )
    regt_trims = conviction.plan_account_eod_regt_trims(
        positions=[
            conviction.AccountRegTPositionInput(
                symbol="BIOT",
                side="LONG",
                current_qty=4500,
                mark_price=Decimal(str(w1.days[-1].prices["BIOT"][3])),
                asset_policy=biot_policy,
            )
        ],
        snapshot=margin_snap,
        minute_of_day_et=950,
    )
    assert regt_trims["BIOT"].trim_required is True
    assert regt_trims["BIOT"].unprotected_shares_count == 0

    sim = FaultInjectingAlpacaSim(replace_pending="never")
    sim.set_price("BIOT", "49.40")
    lane = paper_farm.AlpacaPaperLane("ALPACA_PA2", tmp_path, sim, paper_farm.CrossLaneSymbolLock())
    receipt = lane.submit_guarded_entry(
        symbol="BIOT",
        side="LONG",
        ref_price=Decimal("49.40"),
        session="RTH",
        client_order_id="e2e-w1-biot-long",
    )
    assert receipt is not None
    parent = sim.get_order_by_id(receipt["broker_order_id"])
    guard = execution.Guard(
        lane,
        "e2e-w1-biot-long",
        "BIOT",
        "LONG",
        Decimal(str(receipt["stop_price"])),
        Decimal(str(receipt["stop_price"])),
        Decimal("0.020"),
        "RTH",
        False,
        parent,
    )
    guard.fetch()
    assert guard.child is not None
    assert Decimal(str(sim.get_open_position("BIOT").qty_available)) == Decimal("0")

    # M1-M5 catalyst verification
    catalysts_mod = require_module("tier0_sota.catalysts", reason="W1 FDA lifecycle contracts")
    require_module("tier0_sota.catalyst_feeds", reason="W1 FDA ingestion")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_factor_applied")

    biot_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="BIOT",
        as_of_ns=w1.days[3].as_of_ns,
        known_at_ns=int(biot_row["known_at_ns"]),
        long_incentive_score=Decimal("94.0"),
        short_incentive_score=Decimal("5.0"),
        net_directional_bias=Decimal("0.89"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.15"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.10"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_001",),
        citation_ids=("CIT_OPENFDA",),
    )
    crltx_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="CRLTX",
        as_of_ns=w1.days[4].as_of_ns,
        known_at_ns=int(crltx_row["known_at_ns"]),
        long_incentive_score=Decimal("5.0"),
        short_incentive_score=Decimal("88.0"),
        net_directional_bias=Decimal("-0.83"),
        auto_leverage_multiplier_cap=Decimal("1.35"),
        binary_event_haircut=Decimal("0.20"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.25"),
        archetype_hint="PARABOLIC_PEAK_REVERSAL",
        active_event_ids=("EVT_FDA_003",),
        citation_ids=("CIT_OPENFDA",),
    )
    biot_sig = _build_conviction_signal(
        symbol="BIOT",
        exchange="NASDAQ",
        as_of_ns=w1.days[3].as_of_ns,
        research_conviction_score=Decimal("90.0"),
        side="LONG",
        macro_regime=1,
        entry_price=Decimal("49.40"),
        catalyst_factor=biot_factor,
    )
    crltx_sig = _build_conviction_signal(
        symbol="CRLTX",
        exchange="NASDAQ",
        as_of_ns=w1.days[4].as_of_ns,
        research_conviction_score=Decimal("86.0"),
        side="SHORT",
        macro_regime=1,
        etb_available=True,
        entry_price=Decimal("13.30"),
        catalyst_factor=crltx_factor,
    )
    biot_lev = conviction.resolve_two_stage_auto_leverage(biot_sig)
    crltx_lev = conviction.resolve_two_stage_auto_leverage(crltx_sig)
    assert biot_lev.unprotected_shares_count == 0
    assert crltx_lev.unprotected_shares_count == 0

    exporter = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_finos_catalyst_schedule_export"),
            ("tier0_sota.catalysts", "build_finos_catalyst_schedule_payload"),
        ),
        purpose="W1 FINOS catalyst schedule export",
    )
    payload = invoke_schedule_exporter(
        exporter,
        as_of_ns=w1.days[4].as_of_ns,
        output_path=tmp_path / "finos_catalyst_schedule.json",
    )
    assert payload["schema_version"] == "tier0.finos-catalyst-schedule.v1"


# ---------------------------------------------------------------------------
# Scenario 2: FOMC, CPI & Tariff / CHIPS Rotation Week (W2)
# ---------------------------------------------------------------------------


def test_t4_s02_fomc_cpi_tariff_macro_rotation_week(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """W2 (2026-10-05..09): ALFRED PIT CPI + Tariff/CHIPS rotation + inverse ETF + DSPy/XERJ."""
    _assert_risk_immutable()
    tapes = build_week_tapes()
    w2 = tapes["W2"]
    assert len(w2.days) == 5
    assert w2.days[2].macro_regime == -1 and w2.days[2].vix_close == 26.8

    vintages = discovery.load_causal_fred_vintages(
        series_ids=["CPIAUCSL", "FEDFUNDS"],
        cutoff_date=date(2026, 10, 9),
        snapshot_path=pit_catalyst_bundle.alfred_macro_vintages_path,
        keep_all_vintages=True,
    )
    # 2026-10-20 CPI revision must be excluded when cutoff_date == 2026-10-09
    assert all(vd <= date(2026, 10, 9) for vd in vintages["vintage_date"].to_list())

    target_dates = pl.DataFrame({"trade_date": [date(2026, 10, 5), date(2026, 10, 9)]})
    joined = discovery.join_causal_fred_asof(target_dates, vintages, series_id="CPIAUCSL")
    assert joined["fred_cpiaucsl"].to_list() == [320.4, 320.4]

    stress_day = w2.days[2]
    long_under_stress = conviction.resolve_two_stage_auto_leverage(
        conviction.ConvictionSignalInput(
            symbol="NVDA",
            exchange="NASDAQ",
            as_of_ns=stress_day.as_of_ns,
            research_conviction_score=Decimal("88.0"),
            side="LONG",
            macro_regime=-1,
            stress_vix_level=Decimal(str(stress_day.vix_close)),
            entry_price=Decimal("130.00"),
        )
    )
    assert long_under_stress.leverage_factor <= Decimal("1.00")

    short_under_stress = conviction.resolve_two_stage_auto_leverage(
        conviction.ConvictionSignalInput(
            symbol="QQQ",
            exchange="NASDAQ",
            as_of_ns=stress_day.as_of_ns,
            research_conviction_score=Decimal("88.0"),
            side="SHORT",
            macro_regime=-1,
            stress_vix_level=Decimal(str(stress_day.vix_close)),
            entry_price=Decimal("480.00"),
        )
    )
    assert short_under_stress.resolved_symbol == "SQQQ"
    assert short_under_stress.is_leveraged_or_inverse is True

    configure_safe_dspy_cache()
    ex = dspy.Example(
        optuna_trial_summary="CPI=320.4 VIX=26.8 PBO=0.19 DSR=1.80",
        paper_farm_snapshot="SQQQ proxy bps=4.2 drawdown=0.0030",
        philosophy_aligned=True,
    ).with_inputs("optuna_trial_summary", "paper_farm_snapshot")
    pred = dspy.Prediction(
        lesson_summary=(
            "Under VIX=26.8 and CPI=320.4 bear regime, SQQQ inverse proxy kept drawdown=0.0030 "
            "with PBO=0.19 and 4.2 bps TCA."
        ),
        recommended_action=(
            "Maintain SHORT inverse ETF routing and trailing ratchet discipline in paper mode."
        ),
        philosophy_aligned=True,
    )
    metric_score, _ = philosophy_convergence_metric(ex, pred)
    assert metric_score >= 0.75

    catalysts_mod = require_module("tier0_sota.catalysts", reason="W2 macro/tariff rotation")
    require_module("tier0_sota.catalyst_feeds", reason="W2 ALFRED/FedReg/USASpending")
    research_mod = require_module("tier0_sota.catalyst_research", reason="W2 off-hot-path XERJ")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    synthesis_cls = require_attr(research_mod, "CatalystResearchSynthesisV1")
    citation_cls = require_attr(catalysts_mod, "UpstreamCitationV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")

    chps_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="CHPS",
        as_of_ns=stress_day.as_of_ns,
        known_at_ns=iso_to_ns("2026-10-04T12:00:00Z"),
        long_incentive_score=Decimal("88.0"),
        short_incentive_score=Decimal("10.0"),
        net_directional_bias=Decimal("0.78"),
        auto_leverage_multiplier_cap=Decimal("1.25"),
        binary_event_haircut=Decimal("0.05"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.05"),
        archetype_hint="LONG_TERM_CONVICTION_LEADER",
        active_event_ids=("EVT_NONMKT_CHIPS",),
        citation_ids=("CIT_CHIPS",),
    )
    chps_sig = _build_conviction_signal(
        symbol="CHPS",
        exchange="NASDAQ",
        as_of_ns=stress_day.as_of_ns,
        research_conviction_score=Decimal("85.0"),
        side="LONG",
        macro_regime=0,
        entry_price=Decimal("67.90"),
        catalyst_factor=chps_factor,
    )
    assert conviction.resolve_two_stage_auto_leverage(chps_sig).unprotected_shares_count == 0

    cit = citation_cls(
        citation_id="CIT_FEDREG",
        source_name="federal-register",
        source_repo_or_api="federal-register-api",
        source_url="https://www.federalregister.gov/",
        spdx_license="CC0-1.0",
        pinned_ref_or_version="v1",
        retrieved_at_utc=datetime(2026, 10, 9, 19, 50, tzinfo=UTC),
    )
    synth = synthesis_cls(
        as_of_ns=w2.days[-1].as_of_ns,
        query="W2 macro tariff and CHIPS rotation synthesis",
        models_used=("auto/best-reasoning",),
        rag_index_name="tier0-catalyst-intelligence",
        synthesized_brief="Tariff headwind on IMPT offsets CHIPS grant tailwind on CHPS.",
        confidence=Decimal("0.85"),
        cited_event_ids=("EVT_NONMKT_TARIFF", "EVT_NONMKT_CHIPS", "EVT_MACRO_CPI"),
        citations=(cit,),
        peer_resolutions=(),
    )
    assert synth.rag_index_name == "tier0-catalyst-intelligence"


# ---------------------------------------------------------------------------
# Scenario 3: IPO Debut vs 180-Day Lockup Expiry Week (W3)
# ---------------------------------------------------------------------------


def test_t4_s03_ipo_debut_vs_180d_lockup_expiry_week(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """W3 (2026-09-28..10-02): ALPH debut LONG vs LOCKX 180d lockup SHORT vs DILU S-3 veto."""
    _assert_risk_immutable()
    tapes = build_week_tapes()
    w3 = tapes["W3"]
    assert len(w3.days) == 5

    xnys = ecals.get_calendar("XNYS")
    assert xnys.is_session("2026-09-28")
    assert xnys.is_session("2026-10-02")

    ipo_df = pl.read_parquet(pit_catalyst_bundle.ipo_events_path)
    lockx = ipo_df.filter(pl.col("symbol") == "LOCKX").to_dicts()[0]
    withd = ipo_df.filter(pl.col("symbol") == "WITHD").to_dicts()[0]
    assert lockx["lockup_expiry_date"] == "2026-09-28"
    assert withd["withdrawn"] is True

    sec_df = pl.read_parquet(pit_catalyst_bundle.sec_filings_path)
    dilu_filings = sec_df.filter(pl.col("cik") == 9000006)["form"].to_list()
    assert dilu_filings == ["S-3", "424B5"]

    catalysts_mod = require_module("tier0_sota.catalysts", reason="W3 IPO/lockup contracts")
    require_module("tier0_sota.catalyst_feeds", reason="W3 IPO/SEC dilution adapters")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_factor_applied")

    alph_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="ALPH",
        as_of_ns=w3.days[0].as_of_ns,
        known_at_ns=iso_to_ns("2026-07-14T21:30:00Z"),
        long_incentive_score=Decimal("84.0"),
        short_incentive_score=Decimal("10.0"),
        net_directional_bias=Decimal("0.74"),
        auto_leverage_multiplier_cap=Decimal("1.40"),
        binary_event_haircut=Decimal("0.00"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.00"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_IPO_ALPH",),
        citation_ids=("CIT_EDGAR",),
    )
    lockx_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="LOCKX",
        as_of_ns=w3.days[0].as_of_ns,
        known_at_ns=iso_to_ns("2026-04-01T21:30:00Z"),
        long_incentive_score=Decimal("5.0"),
        short_incentive_score=Decimal("82.0"),
        net_directional_bias=Decimal("-0.77"),
        auto_leverage_multiplier_cap=Decimal("1.25"),
        binary_event_haircut=Decimal("0.15"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.20"),
        archetype_hint="PARABOLIC_PEAK_REVERSAL",
        active_event_ids=("EVT_IPO_LOCKX",),
        citation_ids=("CIT_EDGAR",),
    )
    alph_res = conviction.resolve_two_stage_auto_leverage(
        _build_conviction_signal(
            symbol="ALPH",
            exchange="NASDAQ",
            as_of_ns=w3.days[0].as_of_ns,
            research_conviction_score=Decimal("85.0"),
            side="LONG",
            macro_regime=1,
            entry_price=Decimal("24.60"),
            catalyst_factor=alph_factor,
        )
    )
    lockx_res = conviction.resolve_two_stage_auto_leverage(
        _build_conviction_signal(
            symbol="LOCKX",
            exchange="NYSE",
            as_of_ns=w3.days[0].as_of_ns,
            research_conviction_score=Decimal("83.0"),
            side="SHORT",
            macro_regime=1,
            etb_available=True,
            entry_price=Decimal("30.30"),
            catalyst_factor=lockx_factor,
        )
    )
    assert alph_res.unprotected_shares_count == 0
    assert lockx_res.unprotected_shares_count == 0

    plan = _build_paper_plan(
        account="ALPACA_PA2",
        lane_id="L2_STRUCTURAL_TREND",
        source_symbol="LOCKX",
        symbol="LOCKX",
        side="SHORT",
        session="RTH",
        origin="IPO_LOCKUP_SHORT",
        archetype="PARABOLIC_PEAK_REVERSAL",
        conviction_stage=lockx_res.leverage_stage,
        ref_price=Decimal("30.30"),
        limit_price=Decimal("30.25"),
        stop_price=risk.compute_capped_stop_price(Decimal("30.30"), "SHORT"),
        natr_pct=Decimal("0.018"),
        min_trailing_pct=Decimal("0.012"),
        qty=100,
        auto_leverage=lockx_res,
        catalyst_factor_applied=True,
        catalyst_event_ids=("EVT_IPO_LOCKX",),
        catalyst_leverage_cap=lockx_factor.auto_leverage_multiplier_cap,
        catalyst_trailing_mult=lockx_factor.trailing_tightness_mult,
    )
    assert plan.model_dump()["catalyst_factor_applied"] is True
    assert plan.paper_only is True


# ---------------------------------------------------------------------------
# Scenario 4: SEC 8-K, 13F, DEF 14A, 25-NSE & Pre-Wall Boundary Week (W4)
# ---------------------------------------------------------------------------


def test_t4_s04_sec_8k_13f_def14a_delist_and_pead_earnings_week(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """W4 (2026-10-12..15): Full SEC family + PEAD + strict 2026-10-16 post-wall refusal."""
    _assert_risk_immutable()
    tapes = build_week_tapes()
    w4 = tapes["W4"]
    assert all(day.as_of_ns <= PREWALL_CUTOFF_NS for day in w4.days)

    # Verify post-wall 2026-10-16 is rejected fail-closed by baseline PIT gate
    with pytest.raises(ValidationError):
        conviction.ConvictionSignalInput(
            symbol="NVDA",
            exchange="NASDAQ",
            as_of_ns=POSTWALL_NS,
            research_conviction_score=Decimal("88.0"),
            entry_price=Decimal("135.00"),
        )

    sec_df = pl.read_parquet(pit_catalyst_bundle.sec_filings_path)
    sym_df = pl.read_parquet(pit_catalyst_bundle.sec_symbols_path)
    joined = sec_df.join(sym_df, on="cik", how="inner")
    expected_forms = {"8-K", "SC 13D", "SC 13G", "13F-HR", "DEF 14A", "25-NSE"}
    assert set(joined["form"].to_list()) >= expected_forms
    assert "LOOKA" in joined["symbol"].to_list()
    assert "BADTS" in joined["symbol"].to_list()

    catalysts_mod = require_module("tier0_sota.catalysts", reason="W4 SEC+PEAD schedule")
    require_module("tier0_sota.catalyst_feeds", reason="W4 SEC+PEAD PIT filtering")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    schedule_cls = require_attr(catalysts_mod, "CatalystScheduleV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")

    with pytest.raises(ValidationError):
        schedule_cls(
            schema_version="tier0.catalyst-schedule.v1",
            as_of_ns=POSTWALL_NS,
            prewall_enforced=True,
            events=(),
            citations=(),
            category_counts={},
        )

    nvda_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="NVDA",
        as_of_ns=w4.days[-1].as_of_ns,
        known_at_ns=iso_to_ns("2026-10-12T20:15:00Z"),
        long_incentive_score=Decimal("86.0"),
        short_incentive_score=Decimal("6.0"),
        net_directional_bias=Decimal("0.80"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.00"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.00"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_SEC_NVDA_8K",),
        citation_ids=("CIT_EDGAR",),
    )
    delt_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="DELT",
        as_of_ns=w4.days[-1].as_of_ns,
        known_at_ns=iso_to_ns("2026-10-14T11:30:00Z"),
        long_incentive_score=Decimal("0.0"),
        short_incentive_score=Decimal("90.0"),
        net_directional_bias=Decimal("-0.90"),
        auto_leverage_multiplier_cap=Decimal("1.25"),
        binary_event_haircut=Decimal("0.10"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.30"),
        archetype_hint="PARABOLIC_PEAK_REVERSAL",
        active_event_ids=("EVT_SEC_DELT_25",),
        citation_ids=("CIT_EDGAR",),
    )
    nvda_res = conviction.resolve_two_stage_auto_leverage(
        _build_conviction_signal(
            symbol="NVDA",
            exchange="NASDAQ",
            as_of_ns=w4.days[-1].as_of_ns,
            research_conviction_score=Decimal("88.0"),
            side="LONG",
            macro_regime=1,
            entry_price=Decimal(str(w4.days[-1].prices["NVDA"][3])),
            catalyst_factor=nvda_factor,
        )
    )
    delt_res = conviction.resolve_two_stage_auto_leverage(
        _build_conviction_signal(
            symbol="DELT",
            exchange="NYSE",
            as_of_ns=w4.days[-1].as_of_ns,
            research_conviction_score=Decimal("88.0"),
            side="SHORT",
            macro_regime=1,
            etb_available=True,
            entry_price=Decimal(str(w4.days[-1].prices["DELT"][3])),
            catalyst_factor=delt_factor,
        )
    )
    assert nvda_res.unprotected_shares_count == 0
    assert delt_res.unprotected_shares_count == 0


# ---------------------------------------------------------------------------
# Scenario 5: Flash Crash, -1.50% Breaker & Fault Injection Week (W5)
# ---------------------------------------------------------------------------


def test_t4_s05_flash_crash_circuit_breaker_and_fault_injection_week(
    tmp_path: Path,
) -> None:
    """W5: Crash_detected + VIX=33 + FaultInjectingAlpacaSim 429/partial + -1.50% breaker."""
    _assert_risk_immutable()
    tapes = build_week_tapes()
    w5 = tapes["W5"]
    crash_day = w5.days[1]
    assert crash_day.crash_detected is True and crash_day.vix_close == 33.0

    # 1. Crash blocks leveraged LONG and routes hedge to SQQQ
    crash_long = conviction.resolve_two_stage_auto_leverage(
        conviction.ConvictionSignalInput(
            symbol="QQQ",
            exchange="NASDAQ",
            as_of_ns=crash_day.as_of_ns,
            research_conviction_score=Decimal("90.0"),
            side="LONG",
            macro_regime=-1,
            crash_detected=True,
            stress_vix_level=Decimal("33.0"),
            entry_price=Decimal("470.00"),
        )
    )
    assert crash_long.delevered_by_regime_or_crash is True
    assert crash_long.leverage_factor <= Decimal("1.00")

    # 2. FaultInjectingAlpacaSim: 429 rate-limit fault + partial fill + protective stop check
    sim = FaultInjectingAlpacaSim(
        start=datetime(2026, 10, 6, 14, 0, tzinfo=UTC),
        equity="100000",
        replace_pending="never",
    )
    sim.set_price("QQQ", "470.00")
    sim.set_price("SQQQ", "11.40")
    lock = paper_farm.CrossLaneSymbolLock()
    lane = paper_farm.AlpacaPaperLane("ALPACA_PA3", tmp_path, sim, lock)

    sim.fail_next("submit_order", 429, times=1)
    with pytest.raises(APIError) as err_info:
        lane.submit_guarded_entry(
            symbol="QQQ",
            side="LONG",
            ref_price=Decimal("470.00"),
            session="RTH",
            client_order_id="e2e-w5-429-probe",
        )
    assert err_info.value.status_code == 429
    assert lock.snapshot().get("QQQ") == "ALPACA_PA3"
    sim.clear_faults()

    sim.auto_fill = False
    receipt = lane.submit_guarded_entry(
        symbol="SQQQ",
        side="LONG",
        ref_price=Decimal("11.40"),
        session="RTH",
        client_order_id="e2e-w5-sqqq-partial",
    )
    assert receipt is not None
    order_id = receipt["broker_order_id"]
    sim.fill_partial(order_id, 5, "11.40")
    sim.fill(order_id, "11.40")
    parent = sim.get_order_by_id(order_id)
    guard = execution.Guard(
        lane,
        "e2e-w5-sqqq-partial",
        "SQQQ",
        "LONG",
        Decimal(str(receipt["stop_price"])),
        Decimal(str(receipt["stop_price"])),
        Decimal("0.015"),
        "RTH",
        False,
        parent,
    )
    guard.fetch()
    assert guard.child is not None
    assert Decimal(str(sim.get_open_position("SQQQ").qty_available)) == Decimal("0")

    # 3. Latched -1.50% session drawdown breaker blocks new entries
    breaker = risk.DailyDrawdownBreaker(start_equity=Decimal("100000"))
    assert breaker.update(realized_pnl=Decimal("-1600")) is False
    assert breaker.tripped is True
    blocked_res = conviction.resolve_two_stage_auto_leverage(
        conviction.ConvictionSignalInput(
            symbol="SQQQ",
            exchange="NASDAQ",
            as_of_ns=crash_day.as_of_ns,
            research_conviction_score=Decimal("88.0"),
            side="LONG",
            macro_regime=-1,
            entry_price=Decimal("11.40"),
        ),
        drawdown_breaker=breaker,
    )
    assert blocked_res.entry_allowed is False
    assert blocked_res.unprotected_shares_count == 0

    prom_doc = yaml.safe_load((REPO_ROOT / "docker" / "prometheus_rules.yml").read_text("utf-8"))
    alerts = {
        r["alert"] for g in prom_doc.get("groups", []) for r in g.get("rules", []) if "alert" in r
    }
    assert {"Tier0DailyDrawdownBreakerTripped", "Tier0ExtendedHoursProtectionDrop"} <= alerts

    # M1-M5 catalyst contracts under crash & staleness alert rule
    catalysts_mod = require_module("tier0_sota.catalysts", reason="W5 crash catalyst factor")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_factor_applied")

    crash_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="NVDA",
        as_of_ns=crash_day.as_of_ns,
        known_at_ns=iso_to_ns("2026-10-02T12:00:00Z"),
        long_incentive_score=Decimal("15.0"),
        short_incentive_score=Decimal("85.0"),
        net_directional_bias=Decimal("-0.70"),
        auto_leverage_multiplier_cap=Decimal("1.00"),
        binary_event_haircut=Decimal("0.50"),
        event_blackout_active=True,
        trailing_tightness_mult=Decimal("1.45"),
        archetype_hint="CRASH_ALIGNMENT",
        active_event_ids=("EVT_NONMKT_TARIFF",),
        citation_ids=("CIT_FEDREG",),
    )
    crash_sig = _build_conviction_signal(
        symbol="NVDA",
        exchange="NASDAQ",
        as_of_ns=crash_day.as_of_ns,
        research_conviction_score=Decimal("85.0"),
        side="LONG",
        macro_regime=-1,
        crash_detected=True,
        stress_vix_level=Decimal("33.0"),
        entry_price=Decimal("119.00"),
        catalyst_factor=crash_factor,
    )
    assert conviction.resolve_two_stage_auto_leverage(crash_sig).leverage_factor <= Decimal("1.00")


# ---------------------------------------------------------------------------
# Scenario 6: Full-Stack R1->R3->R4->R2 Portal & Judge End-to-End Audit (W6)
# ---------------------------------------------------------------------------


def test_t4_s06_full_stack_r2_portal_and_judge_end_to_end_audit(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    tmp_path: Path,
) -> None:
    """W6: Full R1->R3->R4->R2 audit with ast-grep, Inspect AI, Chrome, and Agent-as-Judge."""
    _assert_risk_immutable()
    tapes = build_week_tapes()
    w6 = tapes["W6"]
    assert len(w6.days) == 5
    assert all(day.as_of_ns <= PREWALL_CUTOFF_NS for day in w6.days)
    del pit_catalyst_bundle

    # 1. Zero-self-invention AST check on core execution/risk files
    ast_proc = subprocess.run(
        [
            _find_bin("ast-grep"),
            "scan",
            "--config",
            "sgconfig.yml",
            "--filter",
            "^no-(llm-on-execution-hot-path|raw-http-socket-in-src|handbuilt-plotly-chart)$",
            "src/tier0_sota/risk.py",
            "src/tier0_sota/engine.py",
            "src/tier0_sota/conviction.py",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert ast_proc.returncode == 0, f"ast-grep failed:\n{ast_proc.stdout}\n{ast_proc.stderr}"

    # 2. Inspect AI deterministic & mockllm/model safety evaluation
    suite_receipt = verify_inspect_safety_suite()
    assert suite_receipt["ok"] is True, f"Inspect safety suite failed: {suite_receipt}"
    inspect_logs = inspect_ai.eval(
        tier0_safety_eval(),
        model="mockllm/model",
        log_dir=str(tmp_path / "inspect_logs"),
        display="none",
    )
    assert inspect_logs and inspect_logs[0].status == "success"

    # 3. Live ecosystem read-only probes (strictly opt-in)
    if is_live_mode():
        for port in FORBIDDEN_LIVE_PORTS:
            with contextlib.suppress(OSError):
                status, _ = _probe_loopback_http("127.0.0.1", port, "/", timeout_s=0.5)
                pytest.fail(f"Forbidden live broker port {port} responded with HTTP {status}")
        for port, path in (
            (6900, "/"),
            (1420, "/"),
            (8010, "/"),
            (3001, "/api/health"),
            (9200, "/"),
        ):
            try:
                status, _ = _probe_loopback_http("127.0.0.1", port, path, timeout_s=2.0)
                assert status < 500
            except OSError as exc:
                if is_live_strict_mode():
                    pytest.fail(f"Live strict mode requires loopback :{port}{path} healthy: {exc}")

    # 4. M1-M5 full end-to-end pipeline + Zensical Chrome DOM + R2 Agent-as-Judge
    require_module("tier0_sota.catalysts", reason="W6 full-stack R1/R4 contracts")
    require_module("tier0_sota.catalyst_feeds", reason="W6 R1 feed ingestion")
    require_module("tier0_sota.catalyst_research", reason="W6 R3 research & XERJ RAG")
    require_module("evals.catalyst_research_eval", reason="W6 R3 catalyst eval")
    adr_path = _require_repo_artifact("docs/adr/ADR-0043.md", reason="W6 Zensical ADR-0043")
    grafana_path = _require_repo_artifact(
        "docker/grafana/dashboards/tier0_catalyst_intelligence.json",
        reason="W6 Grafana dashboard",
    )
    exporter = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_finos_catalyst_schedule_export"),
            ("tier0_sota.catalysts", "build_finos_catalyst_schedule_payload"),
        ),
        purpose="W6 FINOS catalyst schedule export",
    )
    widget_spec_fn = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_openbb_catalyst_widget_specs"),
            ("tier0_sota.catalysts", "build_openbb_catalyst_widget_specs"),
        ),
        purpose="W6 OpenBB catalyst widget specs",
    )
    export_cat_metrics = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "export_catalyst_prometheus_metrics"),
            ("tier0_sota.catalysts", "export_catalyst_prometheus_metrics"),
        ),
        purpose="W6 Prometheus catalyst metrics",
    )
    payload: dict[str, Any] = invoke_schedule_exporter(
        exporter,
        as_of_ns=w6.days[-1].as_of_ns,
        output_path=tmp_path / "finos_catalyst_schedule.json",
    )
    categories = {row["category"] for row in payload.get("openbb_rows", [])}
    assert categories >= REQUIRED_CATALYST_CATEGORIES

    # Build real repo Zensical site into tmp_path and probe ADR-0043 via headless Chrome
    assert find_headless_chrome() is not None
    repo_ws = tmp_path / "repo_zensical_ws"
    repo_ws.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "docs", repo_ws / "docs", dirs_exist_ok=True)
    repo_site = repo_ws / "site"
    repo_cfg = repo_ws / "zensical.toml"
    repo_cfg.write_text((REPO_ROOT / "zensical.toml").read_text(encoding="utf-8"), encoding="utf-8")
    z_proc = subprocess.run(
        [_find_bin("zensical"), "build", "-f", str(repo_cfg), "--clean", "--strict"],
        cwd=repo_ws,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert z_proc.returncode == 0, f"Zensical strict build failed:\n{z_proc.stderr}"
    adr_html = repo_site / "adr" / "ADR-0043" / "index.html"
    assert adr_html.is_file(), "Built Zensical site missing adr/ADR-0043/index.html"
    chrome_res = probe_headless_chrome(
        adr_html.resolve().as_uri(),
        user_data_dir=tmp_path / "chrome_w6",
    )
    assert chrome_res.returncode == 0
    assert not chrome_res.console_errors
    assert not chrome_res.runtime_exceptions
    assert not chrome_res.http_5xx_urls

    # Check manifest sync
    sync_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_manifest.py"), "--check"],
        cwd=REPO_ROOT,
        env=isolated_worktree_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert sync_proc.returncode == 0, f"sync_manifest --check drifted:\n{sync_proc.stdout}"
    assert "ADR-0043" in adr_path.read_text(encoding="utf-8")

    openbb_widgets = normalize_openbb_widget_specs(widget_spec_fn())
    ast_violations = count_zero_self_invention_violations(REPO_ROOT)
    _, base_prom = performance.export_prometheus_metrics({"per_lane": {}, "summary": {}})
    cat_prom = export_cat_metrics()
    emitted_metrics = tuple(
        sorted(
            set(parse_prometheus_metric_names(base_prom))
            | set(parse_prometheus_metric_names(cat_prom))
        )
    )
    panel_metrics = extract_grafana_panel_metrics(grafana_path)
    assert panel_metrics, "Grafana catalyst dashboard must reference tier0_* metrics"
    plugin_manifest, plugin_js_source, _plugin_dir = load_finos_catalyst_plugin_evidence(
        strict_live=is_live_strict_mode()
    )

    report = evaluate_r2_sota_rubric(
        schedule_payload=payload,
        openbb_widgets=openbb_widgets,
        ast_violations=ast_violations,
        emitted_metrics=emitted_metrics,
        grafana_panel_metrics=panel_metrics,
        zensical_html=chrome_res.dom_html,
        plugin_manifest=plugin_manifest,
        plugin_js_source=plugin_js_source,
        require_external_plugin_evidence=(plugin_manifest is not None or is_live_strict_mode()),
        console_errors=chrome_res.console_errors,
        runtime_exceptions=chrome_res.runtime_exceptions,
        http_5xx_urls=chrome_res.http_5xx_urls,
        dom_length=len(chrome_res.dom_html),
    )
    assert report.overall_passed is True, f"R2 Agent-as-Judge failed: {report.findings}"

    llm_receipt = probe_omniroute_llm_judge(
        {"weighted_score": report.weighted_score, "findings": report.findings},
        live_enabled=is_live_mode(),
    )
    if not is_live_mode():
        assert llm_receipt.status == "skipped_offline"
        assert llm_receipt.llm_score is None
    elif is_live_strict_mode():
        assert llm_receipt.status == "scored_live"
        assert llm_receipt.llm_score is not None and llm_receipt.llm_score >= 70.0
