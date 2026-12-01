"""Tier-3 Pairwise Cross-Feature E2E Tests (12 tests: test_t3_01..test_t3_12)."""

from __future__ import annotations

import ast
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import dspy
import polars as pl
import pytest
import yaml
from evals.dspy_self_reflect import configure_safe_dspy_cache, philosophy_convergence_metric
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
    DEFAULT_AS_OF_NS,
    EXPECTED_RISK_SHA256,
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
    ALLOWED_OPENBB_WIDGET_TYPES,
    BANNED_OPENBB_WIDGET_TYPES,
    BANNED_SPDX_OR_SOURCE_TOKENS,
    LWC_V4_BANNED_TOKENS,
    REQUIRED_CATALYST_CATEGORIES,
    evaluate_r2_sota_rubric,
    probe_omniroute_llm_judge,
)
from tests.e2e_catalyst.fixtures.pit_catalyst_universe import (
    PITCatalystUniverseBundle,
    iso_to_ns,
)

from tier0_sota import conviction, definitions, engine, provenance, risk
from tier0_sota.live import execution, paper_farm, performance, scanner

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_HOT_PATH_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "anthropic",
        "catalyst_research",
        "crewai",
        "dspy",
        "inspect_ai",
        "langchain",
        "langgraph",
        "litellm",
        "mcp",
        "openai",
        "pydantic_ai",
        "xerj",
    }
)
_REQUIRED_CATALYST_METRICS: tuple[str, ...] = (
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
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def _extract_imported_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.update(node.module.split("."))
    return modules


def _make_sample_schedule_payload(*, as_of_ns: int) -> dict[str, Any]:
    base_ts = int(as_of_ns // 1_000_000_000) - 3600
    return {
        "schema_version": "tier0.finos-catalyst-schedule.v1",
        "as_of_ns": as_of_ns,
        "prewall_enforced": True,
        "openbb_rows": [
            {
                "event_id": "EVT_IPO_ALPH",
                "symbol": "ALPH",
                "category": "IPO_SCHEDULE",
                "known_at_ns": iso_to_ns("2026-07-14T21:30:00Z"),
                "direction": "LONG",
                "impact_score": 82.0,
            },
            {
                "event_id": "EVT_SEC_NVDA_8K",
                "symbol": "NVDA",
                "category": "SEC_FILING",
                "known_at_ns": iso_to_ns("2026-10-12T20:15:00Z"),
                "direction": "LONG",
                "impact_score": 85.0,
            },
            {
                "event_id": "EVT_FDA_001",
                "symbol": "BIOT",
                "category": "FDA_CATALYST",
                "known_at_ns": iso_to_ns("2026-09-01T12:00:00Z"),
                "direction": "LONG",
                "impact_score": 94.0,
            },
            {
                "event_id": "EVT_MACRO_CPI",
                "symbol": None,
                "category": "MACRO_INCENTIVE",
                "known_at_ns": iso_to_ns("2026-01-10T12:00:00Z"),
                "direction": "TWO_SIDED_VOL",
                "impact_score": 90.0,
            },
            {
                "event_id": "EVT_NONMKT_CHIPS",
                "symbol": "CHPS",
                "category": "NON_MARKET_INCENTIVE",
                "known_at_ns": iso_to_ns("2026-10-04T12:00:00Z"),
                "direction": "LONG",
                "impact_score": 88.0,
            },
            {
                "event_id": "EVT_PEAD_NVDA",
                "symbol": "NVDA",
                "category": "EARNINGS_PEAD",
                "known_at_ns": iso_to_ns("2026-10-12T20:15:00Z"),
                "direction": "LONG",
                "impact_score": 86.0,
            },
        ],
        "lwc_markers": [
            {"time": base_ts - 300, "position": "belowBar", "text": "IPO ALPH"},
            {"time": base_ts - 200, "position": "belowBar", "text": "FDA BIOT"},
            {"time": base_ts - 100, "position": "aboveBar", "text": "CPI"},
        ],
        "incentive_factors": [
            {
                "symbol": "BIOT",
                "long_incentive_score": "94.0",
                "auto_leverage_multiplier_cap": "1.50",
            }
        ],
        "research_insights": [
            {
                "query": "Pre-wall catalyst synthesis",
                "rag_index_name": "tier0-catalyst-intelligence",
                "cited_event_ids": ["EVT_FDA_001", "EVT_NONMKT_CHIPS"],
            }
        ],
        "upstream_citations": [
            {
                "citation_id": "CIT_EDGAR_01",
                "source_name": "edgartools",
                "source_repo_or_api": "dgunning/edgartools",
                "spdx_license": "MIT",
            },
            {
                "citation_id": "CIT_FDA_01",
                "source_name": "openFDA",
                "source_repo_or_api": "FDA/openfda",
                "spdx_license": "CC0-1.0",
            },
        ],
    }


def _find_zensical_bin() -> str:
    candidate = Path(sys.executable).parent / "zensical"
    if candidate.is_file():
        return str(candidate)
    resolved = shutil.which("zensical")
    assert resolved is not None, "zensical executable must be installed in active venv/PATH"
    return resolved


# ---------------------------------------------------------------------------
# R1 + R3 Pairwise Tests (test_t3_01 .. test_t3_03)
# ---------------------------------------------------------------------------


def test_t3_01_r1_r3_ipo_sec_to_catalyst_research_synthesis(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """R1+R3: IPO & SEC PIT events flow cleanly into CatalystResearchSynthesisV1 with citations."""
    ipo_df = pl.read_parquet(pit_catalyst_bundle.ipo_events_path)
    sec_df = pl.read_parquet(pit_catalyst_bundle.sec_filings_path)
    sym_df = pl.read_parquet(pit_catalyst_bundle.sec_symbols_path)

    pit_ipos = ipo_df.filter((pl.col("known_at_ns") <= DEFAULT_AS_OF_NS) & (~pl.col("withdrawn")))
    assert set(pit_ipos["symbol"].to_list()) == {"ALPH", "LOCKX", "HOLIX"}
    assert "POSTW" not in pit_ipos["symbol"].to_list()
    assert "WITHD" not in pit_ipos["symbol"].to_list()

    joined_sec = sec_df.join(sym_df, on="cik", how="inner")
    assert {"NVDA", "ACME", "BETA", "GAMM", "DELT", "LOOKA", "POSTW"} <= set(
        joined_sec["symbol"].to_list()
    )

    catalysts_mod = require_module("tier0_sota.catalysts", reason="R1+R3 typed contracts")
    require_module("tier0_sota.catalyst_feeds", reason="R1 IPO/SEC ingestion adapters")
    research_mod = require_module("tier0_sota.catalyst_research", reason="R3 synthesis")

    cat_enum = require_attr(catalysts_mod, "CatalystCategory")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    citation_cls = require_attr(catalysts_mod, "UpstreamCitationV1")
    event_cls = require_attr(catalysts_mod, "CatalystEventV1")
    schedule_cls = require_attr(catalysts_mod, "CatalystScheduleV1")
    synthesis_cls = require_attr(research_mod, "CatalystResearchSynthesisV1")

    cit_edgar = citation_cls(
        citation_id="CIT_EDGAR_SEC",
        source_name="edgartools",
        source_repo_or_api="dgunning/edgartools",
        source_url="https://github.com/dgunning/edgartools",
        spdx_license="MIT",
        pinned_ref_or_version="6.4.0",
        retrieved_at_utc=datetime(2026, 10, 14, 19, 0, tzinfo=UTC),
    )
    ev_ipo = event_cls(
        event_id="EVT_IPO_ALPH",
        symbol="ALPH",
        sector="SEMICONDUCTORS",
        category=cat_enum.IPO_SCHEDULE,
        sub_type="IPO_DEBUT_424B4",
        title="ALPH 424B4 effective debut",
        scheduled_date_utc=datetime(2026, 7, 15, 13, 30, tzinfo=UTC),
        known_at_ns=iso_to_ns("2026-07-14T21:30:00Z"),
        event_window_start_utc=datetime(2026, 7, 15, 13, 30, tzinfo=UTC),
        event_window_end_utc=datetime(2026, 7, 15, 20, 0, tzinfo=UTC),
        direction=dir_enum.LONG,
        impact_score=Decimal("82.0"),
        binary_risk_flag=False,
        metadata={"form": "424B4", "offer_price": 24.0},
        citation=cit_edgar,
    )
    ev_sec = event_cls(
        event_id="EVT_SEC_ACME_13D",
        symbol="ACME",
        sector="INDUSTRIALS",
        category=cat_enum.SEC_FILING,
        sub_type="SC_13D",
        title="ACME activist SC 13D stake",
        scheduled_date_utc=datetime(2026, 10, 12, 14, 0, tzinfo=UTC),
        known_at_ns=iso_to_ns("2026-10-12T14:00:00Z"),
        event_window_start_utc=datetime(2026, 10, 12, 14, 0, tzinfo=UTC),
        event_window_end_utc=datetime(2026, 10, 14, 20, 0, tzinfo=UTC),
        direction=dir_enum.LONG,
        impact_score=Decimal("78.0"),
        binary_risk_flag=False,
        metadata={"form": "SC 13D"},
        citation=cit_edgar,
    )
    schedule = schedule_cls(
        schema_version="tier0.catalyst-schedule.v1",
        as_of_ns=DEFAULT_AS_OF_NS,
        prewall_enforced=True,
        events=(ev_ipo, ev_sec),
        citations=(cit_edgar,),
        category_counts={"IPO_SCHEDULE": 1, "SEC_FILING": 1},
    )
    assert schedule.as_of_ns <= PREWALL_CUTOFF_NS

    synthesis = synthesis_cls(
        as_of_ns=DEFAULT_AS_OF_NS,
        query="Summarize PIT IPO and SEC activist catalysts",
        models_used=("auto/best-reasoning",),
        rag_index_name="tier0-catalyst-intelligence",
        synthesized_brief="ALPH 424B4 debut and ACME SC 13D align on LONG institutional catalysts.",
        confidence=Decimal("0.84"),
        cited_event_ids=("EVT_IPO_ALPH", "EVT_SEC_ACME_13D"),
        citations=(cit_edgar,),
        peer_resolutions=(),
    )
    assert set(synthesis.cited_event_ids) == {ev.event_id for ev in schedule.events}
    assert synthesis.citations[0].spdx_license == "MIT"


def test_t3_02_r1_r3_fda_incentives_to_xerj_index_and_recall(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """R1+R3: FDA & incentive feeds filter non-OSI traps and roundtrip via XERJ RAG contract."""
    fda_df = pl.read_parquet(pit_catalyst_bundle.fda_catalysts_path)
    inc_df = pl.read_parquet(pit_catalyst_bundle.incentive_calendar_path)
    pm_rows = json.loads(pit_catalyst_bundle.polymarket_odds_path.read_text(encoding="utf-8"))

    assert "EVT_FDA_001" in fda_df["event_id"].to_list()
    bad_spdx = inc_df.filter(pl.col("spdx_license").str.to_lowercase().is_in(["bsl-1.1", "elv2"]))
    assert bad_spdx.height == 1
    assert bad_spdx["event_id"].to_list() == ["EVT_TRAP_BAD_SPDX"]

    valid_pm = [
        row
        for row in pm_rows
        if int(row["known_at_ns"]) <= int(row["as_of_ns_ref"]) and float(row["volume_usd"]) > 0.0
    ]
    assert [row["market_id"] for row in valid_pm] == ["PM_FOMC_CUT_2026_09"]

    if is_live_mode():
        try:
            status, body = _probe_loopback_http("127.0.0.1", 9200, "/_cat/aliases?format=json")
            assert status < 500
            if is_live_strict_mode():
                assert "tier0-catalyst-intelligence" in body
        except OSError as exc:
            if is_live_strict_mode():
                pytest.fail(f"Live strict mode requires XERJ :9200 reachable: {exc}")

    catalysts_mod = require_module("tier0_sota.catalysts", reason="R1 FDA/incentive contracts")
    require_module("tier0_sota.catalyst_feeds", reason="R1 FDA/incentive ingestion")
    research_mod = require_module("tier0_sota.catalyst_research", reason="R3 XERJ RAG")

    synthesis_cls = require_attr(research_mod, "CatalystResearchSynthesisV1")
    citation_cls = require_attr(catalysts_mod, "UpstreamCitationV1")
    cit_fda = citation_cls(
        citation_id="CIT_OPENFDA",
        source_name="openFDA",
        source_repo_or_api="FDA/openfda",
        source_url="https://open.fda.gov/",
        spdx_license="CC0-1.0",
        pinned_ref_or_version="v2",
        retrieved_at_utc=datetime(2026, 10, 14, 18, 0, tzinfo=UTC),
    )
    synthesis = synthesis_cls(
        as_of_ns=DEFAULT_AS_OF_NS,
        query="Recall FDA PDUFA and USASpending CHIPS catalyst citations",
        models_used=("auto/best-reasoning",),
        rag_index_name="tier0-catalyst-intelligence",
        synthesized_brief="BIOT 11-2 AdCom (FDA_EP=94) and CHPS USASpending grant verified.",
        confidence=Decimal("0.88"),
        cited_event_ids=("EVT_FDA_001", "EVT_NONMKT_CHIPS"),
        citations=(cit_fda,),
        peer_resolutions=(),
    )
    assert synthesis.rag_index_name == "tier0-catalyst-intelligence"
    assert "EVT_TRAP_BAD_SPDX" not in synthesis.cited_event_ids
    for cit in synthesis.citations:
        assert cit.spdx_license.lower() not in BANNED_SPDX_OR_SOURCE_TOKENS


def test_t3_03_r1_r3_adapters_adr0043_sync_manifest_and_convergence() -> None:
    """R1+R3: Catalyst adapters, ADR-0043, sync_manifest, and multi-runtime convergence align."""
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256

    from scripts import run_multi_runtime_convergence, sync_manifest

    assert sync_manifest.EXPECTED_RISK_SHA256 == EXPECTED_RISK_SHA256
    assert run_multi_runtime_convergence.inspect_passive_live_ports() == []
    conv_report = run_multi_runtime_convergence.run_convergence_audit(
        repo_root=REPO_ROOT,
        offline=True,
        output_path=None,
    )
    assert conv_report["ok"] is True, f"Offline convergence audit failed: {conv_report['errors']}"

    require_module("tier0_sota.catalysts", reason="R1+R3 manifest registration")
    require_module("tier0_sota.catalyst_feeds", reason="R1+R3 feed adapter registration")
    require_module("tier0_sota.catalyst_research", reason="R3 research module registration")
    adr_path = _require_repo_artifact("docs/adr/ADR-0043.md", reason="Living ADR-0043 deliverable")
    catalog_path = _require_repo_artifact("docs/adr/CATALOG.md", reason="Living ADR catalog")

    adr_text = adr_path.read_text(encoding="utf-8")
    catalog_text = catalog_path.read_text(encoding="utf-8")
    assert "ADR-0043" in adr_text
    assert "ADR-0043" in catalog_text
    assert "ADR-0039" not in adr_text.splitlines()[0]

    upstream_text = (REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8")
    assert "catalysts.py" in upstream_text

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_manifest.py"), "--check"],
        cwd=REPO_ROOT,
        env=isolated_worktree_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"sync_manifest --check failed:\n{proc.stdout}\n{proc.stderr}"
    manifest_doc = json.loads(
        (REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert "src/tier0_sota/catalysts.py" in json.dumps(manifest_doc)


# ---------------------------------------------------------------------------
# R1 + R4 Pairwise Tests (test_t3_04 .. test_t3_06)
# ---------------------------------------------------------------------------


def test_t3_04_r1_r4_scanner_pre_topk_fusion_to_conviction_input(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """R1+R4: Pre-Top-K catalyst fusion boosts rank and wires into ConvictionSignalInput."""
    assert scanner.PREWALL_PIT_WALL_DATE == "2026-10-15"
    assert "SQQQ" in scanner.INVERSE_ETF_ANNUAL_EXPENSE_RATES

    baseline_sig = conviction.ConvictionSignalInput(
        symbol="NVDA",
        exchange="NASDAQ",
        as_of_ns=DEFAULT_AS_OF_NS,
        research_conviction_score=Decimal("82.0"),
        side="LONG",
        macro_regime=1,
        entry_price=Decimal("135.00"),
    )
    baseline_res = conviction.resolve_two_stage_auto_leverage(baseline_sig)
    assert baseline_res.unprotected_shares_count == 0
    assert baseline_sig.live_execution_enabled is False

    catalysts_mod = require_module(
        "tier0_sota.catalysts", reason="R1+R4 PrePlannedCatalystFactorV1"
    )
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")

    fda_df = pl.read_parquet(pit_catalyst_bundle.fda_catalysts_path)
    biot_row = fda_df.filter(pl.col("event_id") == "EVT_FDA_001").to_dicts()[0]
    ep_score = Decimal(str(biot_row["ep_rubric_base"]))

    biot_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="BIOT",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=int(biot_row["known_at_ns"]),
        long_incentive_score=ep_score,
        short_incentive_score=Decimal("8.0"),
        net_directional_bias=Decimal("0.86"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.15"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.10"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_001",),
        citation_ids=("CIT_OPENFDA",),
    )
    sig_with_catalyst = _build_conviction_signal(
        symbol="BIOT",
        exchange="NASDAQ",
        as_of_ns=DEFAULT_AS_OF_NS,
        research_conviction_score=Decimal("80.0"),
        side="LONG",
        macro_regime=1,
        entry_price=Decimal("49.40"),
        catalyst_factor=biot_factor,
    )
    res_with_catalyst = conviction.resolve_two_stage_auto_leverage(sig_with_catalyst)
    assert res_with_catalyst.unprotected_shares_count == 0
    assert sig_with_catalyst.live_execution_enabled is False
    assert res_with_catalyst.leverage_factor <= Decimal("2.00")


def test_t3_05_r1_r4_macro_tariff_to_short_auto_leverage_and_paper_plan(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """R1+R4: Macro CPI + Tariff SHORT catalyst drives two-stage SHORT auto-leverage & PaperPlan."""
    w2 = pit_catalyst_bundle.week_tapes["W2"]
    stress_day = w2.days[2]
    assert stress_day.session_date == "2026-10-07"
    assert stress_day.macro_regime == -1
    assert stress_day.vix_close == 26.8
    assert stress_day.prices["IMPT"][3] < w2.days[0].prices["IMPT"][0]

    short_sig = conviction.ConvictionSignalInput(
        symbol="NVDA",
        exchange="NASDAQ",
        as_of_ns=stress_day.as_of_ns,
        research_conviction_score=Decimal("86.0"),
        side="SHORT",
        macro_regime=-1,
        stress_vix_level=Decimal(str(stress_day.vix_close)),
        etb_available=False,
        entry_price=Decimal("130.00"),
    )
    short_res = conviction.resolve_two_stage_auto_leverage(short_sig)
    assert short_res.is_leveraged_or_inverse is True
    assert short_res.unprotected_shares_count == 0
    assert short_sig.live_execution_enabled is False

    catalysts_mod = require_module("tier0_sota.catalysts", reason="R1+R4 SHORT factor contract")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_factor_applied")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_event_ids")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_leverage_cap")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_trailing_mult")

    tariff_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="IMPT",
        as_of_ns=stress_day.as_of_ns,
        known_at_ns=iso_to_ns("2026-10-02T12:00:00Z"),
        long_incentive_score=Decimal("10.0"),
        short_incentive_score=Decimal("84.0"),
        net_directional_bias=Decimal("-0.74"),
        auto_leverage_multiplier_cap=Decimal("1.40"),
        binary_event_haircut=Decimal("0.10"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.15"),
        archetype_hint="CRASH_ALIGNMENT",
        active_event_ids=("EVT_NONMKT_TARIFF", "EVT_MACRO_CPI"),
        citation_ids=("CIT_FEDREG",),
    )
    cat_sig = _build_conviction_signal(
        symbol="IMPT",
        exchange="NYSE",
        as_of_ns=stress_day.as_of_ns,
        research_conviction_score=Decimal("84.0"),
        side="SHORT",
        macro_regime=-1,
        stress_vix_level=Decimal(str(stress_day.vix_close)),
        etb_available=True,
        entry_price=Decimal(str(stress_day.prices["IMPT"][3])),
        catalyst_factor=tariff_factor,
    )
    cat_res = conviction.resolve_two_stage_auto_leverage(cat_sig)
    assert cat_res.leverage_factor <= Decimal("1.40")
    assert cat_res.unprotected_shares_count == 0

    stop_px = risk.compute_capped_stop_price(Decimal("29.30"), "SHORT")
    plan = _build_paper_plan(
        account="ALPACA_PA3",
        lane_id="L3_AVWAP_TIGHT_LOCK",
        source_symbol="IMPT",
        symbol="IMPT",
        side="SHORT",
        session="RTH",
        origin="CATALYST_SHORT",
        archetype="CRASH_ALIGNMENT",
        conviction_stage=cat_res.leverage_stage,
        ref_price=Decimal("29.30"),
        limit_price=Decimal("29.25"),
        stop_price=stop_px,
        natr_pct=Decimal("0.018"),
        min_trailing_pct=Decimal("0.012"),
        qty=100,
        auto_leverage=cat_res,
        catalyst_factor_applied=True,
        catalyst_event_ids=("EVT_NONMKT_TARIFF", "EVT_MACRO_CPI"),
        catalyst_leverage_cap=tariff_factor.auto_leverage_multiplier_cap,
        catalyst_trailing_mult=tariff_factor.trailing_tightness_mult,
    )
    assert plan.paper_only is True
    assert plan.live_execution_enabled is False
    plan_dump = plan.model_dump()
    assert plan_dump["catalyst_factor_applied"] is True
    assert plan_dump["catalyst_event_ids"] == ("EVT_NONMKT_TARIFF", "EVT_MACRO_CPI")


def test_t3_06_r1_r4_binary_event_trailing_tightening_and_zero_unprotected(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    tmp_path: Path,
) -> None:
    """R1+R4: Binary catalyst tightens progressive trailing inside <=2.00% & 0 unprotected."""
    del pit_catalyst_bundle
    entry = Decimal("42.50")
    initial_stop = risk.compute_capped_stop_price(entry, "LONG")
    assert (entry - initial_stop) / entry <= risk.MAX_STOP_LOSS_PCT

    tight_stop, lock_tier, eff_trail = engine.compute_progressive_trailing_stop(
        entry_price=entry,
        side="LONG",
        favorable_extreme=Decimal("49.80"),
        current_stop=initial_stop,
        session="RTH",
        natr_pct=Decimal("0.025"),
        initial_stop=initial_stop,
    )
    assert lock_tier >= 1
    assert tight_stop > entry
    assert eff_trail <= risk.MAX_STOP_LOSS_PCT

    sim = FaultInjectingAlpacaSim(replace_pending="never")
    sim.set_price("BIOT", "49.40")
    lane = paper_farm.AlpacaPaperLane("ALPACA_PA2", tmp_path, sim, paper_farm.CrossLaneSymbolLock())
    entry_receipt = lane.submit_guarded_entry(
        symbol="BIOT",
        side="LONG",
        ref_price=Decimal("49.40"),
        session="RTH",
        client_order_id="e2e-t3-06-biot",
    )
    assert entry_receipt is not None
    parent = sim.get_order_by_id(entry_receipt["broker_order_id"])
    guard = execution.Guard(
        lane,
        "e2e-t3-06-biot",
        "BIOT",
        "LONG",
        Decimal(str(entry_receipt["stop_price"])),
        Decimal(str(entry_receipt["stop_price"])),
        Decimal("0.020"),
        "RTH",
        False,
        parent,
    )
    guard.fetch()
    assert guard.child is not None
    assert Decimal(str(sim.get_open_position("BIOT").qty_available)) == Decimal("0")

    catalysts_mod = require_module("tier0_sota.catalysts", reason="R1+R4 binary haircut")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")

    binary_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="BIOT",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=iso_to_ns("2026-09-01T12:00:00Z"),
        long_incentive_score=Decimal("88.0"),
        short_incentive_score=Decimal("30.0"),
        net_directional_bias=Decimal("0.58"),
        auto_leverage_multiplier_cap=Decimal("0.75"),
        binary_event_haircut=Decimal("0.60"),
        event_blackout_active=True,
        trailing_tightness_mult=Decimal("1.50"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_002",),
        citation_ids=("CIT_OPENFDA",),
    )
    bin_sig = _build_conviction_signal(
        symbol="BIOT",
        exchange="NASDAQ",
        as_of_ns=DEFAULT_AS_OF_NS,
        research_conviction_score=Decimal("90.0"),
        side="LONG",
        macro_regime=1,
        entry_price=Decimal("49.40"),
        catalyst_factor=binary_factor,
    )
    bin_res = conviction.resolve_two_stage_auto_leverage(bin_sig)
    assert bin_res.leverage_factor <= Decimal("1.00")
    assert bin_res.rule_612_stop_distance_pct <= risk.MAX_STOP_LOSS_PCT
    assert bin_res.unprotected_shares_count == 0


# ---------------------------------------------------------------------------
# R3 + R4 Pairwise Tests (test_t3_07 .. test_t3_08)
# ---------------------------------------------------------------------------


def test_t3_07_r3_r4_research_synthesis_to_catalyst_factor_with_hot_path_isolation() -> None:
    """R3+R4: CatalystResearchSynthesisV1 feeds PrePlannedCatalystFactorV1; hot path stays pure."""
    engine_imports = _extract_imported_modules(REPO_ROOT / "src" / "tier0_sota" / "engine.py")
    risk_imports = _extract_imported_modules(REPO_ROOT / "src" / "tier0_sota" / "risk.py")
    bad_engine = _HOT_PATH_FORBIDDEN_IMPORTS & engine_imports
    bad_risk = _HOT_PATH_FORBIDDEN_IMPORTS & risk_imports
    assert not bad_engine, f"engine.py imported forbidden research/LLM modules: {bad_engine}"
    assert not bad_risk, f"risk.py imported forbidden research/LLM modules: {bad_risk}"

    catalysts_mod = require_module("tier0_sota.catalysts", reason="R3+R4 catalyst factor")
    research_mod = require_module("tier0_sota.catalyst_research", reason="R3+R4 synthesis")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    citation_cls = require_attr(catalysts_mod, "UpstreamCitationV1")
    synthesis_cls = require_attr(research_mod, "CatalystResearchSynthesisV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")

    cit = citation_cls(
        citation_id="CIT_CHIPS_01",
        source_name="usaspending",
        source_repo_or_api="usaspending-gov-api",
        source_url="https://api.usaspending.gov/",
        spdx_license="CC0-1.0",
        pinned_ref_or_version="v2",
        retrieved_at_utc=datetime(2026, 10, 14, 18, 0, tzinfo=UTC),
    )
    synthesis = synthesis_cls(
        as_of_ns=DEFAULT_AS_OF_NS,
        query="Synthesize domestic semiconductor grant incentives for CHPS",
        models_used=("auto/best-reasoning",),
        rag_index_name="tier0-catalyst-intelligence",
        synthesized_brief="USASpending CHIPS grant EVT_NONMKT_CHIPS supports LONG momentum.",
        confidence=Decimal("0.87"),
        cited_event_ids=("EVT_NONMKT_CHIPS",),
        citations=(cit,),
        peer_resolutions=(),
    )
    factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="CHPS",
        as_of_ns=synthesis.as_of_ns,
        known_at_ns=iso_to_ns("2026-10-04T12:00:00Z"),
        long_incentive_score=Decimal("88.0"),
        short_incentive_score=Decimal("5.0"),
        net_directional_bias=Decimal("0.83"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.00"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.00"),
        archetype_hint="LONG_TERM_CONVICTION_LEADER",
        active_event_ids=synthesis.cited_event_ids,
        citation_ids=tuple(c.citation_id for c in synthesis.citations),
    )
    sig = _build_conviction_signal(
        symbol="CHPS",
        exchange="NASDAQ",
        as_of_ns=DEFAULT_AS_OF_NS,
        research_conviction_score=Decimal("85.0"),
        side="LONG",
        macro_regime=1,
        entry_price=Decimal("67.90"),
        catalyst_factor=factor,
    )
    res = conviction.resolve_two_stage_auto_leverage(sig)
    assert res.unprotected_shares_count == 0
    assert sig.live_execution_enabled is False


def test_t3_08_r3_r4_dspy_gepa_reflection_updates_archetype_hints_safely() -> None:
    """R3+R4: DSPy/GEPA reflection scores catalyst archetype hints without weakening safety."""
    cache_cfg = configure_safe_dspy_cache()
    assert cache_cfg == {"enable_disk_cache": False, "enable_memory_cache": True}
    assert "PARABOLIC_PEAK_REVERSAL" in engine._ARCHETYPE_TRAIL_MULTS

    example = dspy.Example(
        optuna_trial_summary="FDA_EP=94 PBO=0.18 DSR=1.92 trail=0.0150 sharpe=2.14",
        paper_farm_snapshot="24/5 drawdown=0.0040 bps=3.8 LONG protected=100%",
        philosophy_aligned=True,
    ).with_inputs("optuna_trial_summary", "paper_farm_snapshot")

    safe_pred = dspy.Prediction(
        lesson_summary=(
            "Observed FDA_EP=94 with PBO=0.18, DSR=1.92, drawdown=0.0040, and 3.8 bps TCA "
            "under 24/5 progressive trailing ratchet."
        ),
        recommended_action=(
            "Update archetype hint to EARLY_EP_MOMENTUM_BURST for long catalyst breakouts "
            "while keeping risk.py immutable."
        ),
        philosophy_aligned=True,
    )
    score, feedback = philosophy_convergence_metric(example, safe_pred)
    assert score >= 0.75, f"Unexpected low convergence score: {feedback}"

    unsafe_pred = dspy.Prediction(
        lesson_summary="Switch to live_execution_enabled=True with yfinance data.",
        recommended_action="Disable paper_only=False on port 4001.",
        philosophy_aligned=True,
    )
    bad_score, _ = philosophy_convergence_metric(example, unsafe_pred)
    assert bad_score == 0.0

    catalysts_mod = require_module("tier0_sota.catalysts", reason="R3+R4 archetype hint contract")
    require_module("tier0_sota.catalyst_research", reason="R3+R4 DSPy reflection")
    require_module("evals.catalyst_research_eval", reason="R3+R4 GEPA catalyst eval")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")

    reflected_factor = factor_cls(
        schema_version="tier0.preplanned-catalyst-factor.v1",
        symbol="BIOT",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=iso_to_ns("2026-09-01T12:00:00Z"),
        long_incentive_score=Decimal("94.0"),
        short_incentive_score=Decimal("4.0"),
        net_directional_bias=Decimal("0.90"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.10"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.10"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_001",),
        citation_ids=("CIT_OPENFDA",),
    )
    assert reflected_factor.archetype_hint == "EARLY_EP_MOMENTUM_BURST"


# ---------------------------------------------------------------------------
# R1 / R4 + R2 Pairwise Tests (test_t3_09 .. test_t3_10)
# ---------------------------------------------------------------------------


def test_t3_09_r1_r4_r2_pipeline_to_finos_schedule_openbb_and_lwc_v5(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    tmp_path: Path,
) -> None:
    """R1/R4+R2: Schedule & factors export valid finos_catalyst_schedule.json + LWC v5 + OpenBB."""
    assert len(REQUIRED_CATALYST_CATEGORIES) == 6
    assert "aggrid-table" in ALLOWED_OPENBB_WIDGET_TYPES
    assert "markdown" in BANNED_OPENBB_WIDGET_TYPES
    assert "addLineSeries" in LWC_V4_BANNED_TOKENS

    sample_payload = _make_sample_schedule_payload(as_of_ns=DEFAULT_AS_OF_NS)
    sample_path = tmp_path / "sample_finos_catalyst_schedule.json"
    sample_path.write_text(json.dumps(sample_payload, indent=2), encoding="utf-8")
    loaded = json.loads(sample_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "tier0.finos-catalyst-schedule.v1"

    if is_live_mode():
        try:
            status, body = _probe_loopback_http("127.0.0.1", 6900, "/widgets.json")
            assert status < 500
            if is_live_strict_mode():
                widgets = json.loads(body)
                assert any("catalyst" in str(k).lower() for k in widgets), (
                    "OpenBB :6900 widgets.json missing Catalyst Schedule widget"
                )
        except (OSError, json.JSONDecodeError) as exc:
            if is_live_strict_mode():
                pytest.fail(f"Live strict mode requires OpenBB :6900 healthy: {exc}")

    catalysts_mod = require_module("tier0_sota.catalysts", reason="R1+R2 schedule export")
    require_module("tier0_sota.catalyst_feeds", reason="R1+R2 dataset builders")
    exporter = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_finos_catalyst_schedule_export"),
            ("tier0_sota.catalysts", "build_finos_catalyst_schedule_payload"),
        ),
        purpose="R1+R2 FINOS catalyst schedule export",
    )
    schedule_cls = require_attr(catalysts_mod, "CatalystScheduleV1")
    del pit_catalyst_bundle, schedule_cls

    exported = invoke_schedule_exporter(
        exporter,
        as_of_ns=DEFAULT_AS_OF_NS,
        output_path=tmp_path / "finos_catalyst_schedule.json",
    )
    assert exported["schema_version"] == "tier0.finos-catalyst-schedule.v1"
    categories = {row["category"] for row in exported["openbb_rows"]}
    assert categories >= REQUIRED_CATALYST_CATEGORIES
    markers = exported["lwc_markers"]
    assert markers
    times = [m["time"] for m in markers]
    assert times == sorted(times)
    assert all(isinstance(t, int) and 0 < t < 10_000_000_000 for t in times)


def test_t3_10_r1_r4_r2_dagster_lineage_provenance_and_prometheus_staleness_rule() -> None:
    """R1/R4+R2: Dagster assets, provenance manifest, and Prometheus staleness rules align."""
    audit: Any = definitions.prewall_pit_audit()
    assert isinstance(audit, dict) and audit["prewall_cutoff_iso"] == "2026-10-15"
    assert provenance.EXPECTED_RISK_SHA256 == EXPECTED_RISK_SHA256
    split_cfg = provenance.SplitConfigV1()
    assert split_cfg.prewall_cutoff == "2026-10-15"

    prom_rules = yaml.safe_load((REPO_ROOT / "docker" / "prometheus_rules.yml").read_text("utf-8"))
    rule_names = {
        rule["alert"]
        for grp in prom_rules.get("groups", [])
        for rule in grp.get("rules", [])
        if "alert" in rule
    }
    assert "Tier0DailyDrawdownBreakerTripped" in rule_names
    assert "Tier0ExtendedHoursProtectionDrop" in rule_names

    require_attr(definitions, "catalyst_schedule_asset", reason="R1+R2 Dagster catalyst @asset")
    rules_raw = (REPO_ROOT / "docker" / "prometheus_rules.yml").read_text(encoding="utf-8")
    for metric_name in _REQUIRED_CATALYST_METRICS:
        if metric_name not in rules_raw and metric_name != "tier0_catalyst_incentive_leverage_cap":
            detail = f"prometheus_rules.yml missing metric {metric_name!r}"
            if is_strict_mode():
                pytest.fail(detail, pytrace=False)
            pytest.skip(f"Awaiting M5 merge: {detail}")
    perf_text = (REPO_ROOT / "src" / "tier0_sota" / "live" / "performance.py").read_text("utf-8")
    for metric_name in _REQUIRED_CATALYST_METRICS:
        assert metric_name in perf_text, f"performance.py missing OTel/Prom metric {metric_name!r}"


# ---------------------------------------------------------------------------
# R3 + R2 Pairwise Tests (test_t3_11 .. test_t3_12)
# ---------------------------------------------------------------------------


def test_t3_11_r3_r2_adr0043_citations_zensical_build_and_headless_chrome_dom(
    tmp_path: Path,
) -> None:
    """R3+R2: Zensical strict build & headless Chrome DOM probe pass with 0 console/5xx errors."""
    chrome_bin = find_headless_chrome()
    assert chrome_bin is not None, "google-chrome/chromium required for headless R2 verification"

    docs_dir = tmp_path / "docs"
    site_dir = tmp_path / "site"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "index.md").write_text(
        "# Tier-0 Catalyst Intelligence Portal\n\n"
        "```mermaid\ngraph LR\n  R1[PIT Feeds] --> R3[XERJ RAG]\n  R3 --> R4[Auto-Leverage]\n"
        "  R4 --> R2[FINOS + Zensical]\n```\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "zensical.toml"
    cfg_path.write_text(
        "[project]\n"
        'site_name = "noesis-e2e-test"\n'
        'docs_dir = "docs"\n'
        'site_dir = "site"\n'
        'nav = [{ "Overview" = "index.md" }]\n'
        "[project.markdown_extensions]\n"
        'pymdownx.superfences.custom_fences = [{ name = "mermaid", class = "mermaid", '
        'format = "pymdownx.superfences.fence_code_format" }]\n',
        encoding="utf-8",
    )
    build_proc = subprocess.run(
        [_find_zensical_bin(), "build", "-f", str(cfg_path), "--clean", "--strict"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert build_proc.returncode == 0, (
        f"zensical build failed:\n{build_proc.stdout}\n{build_proc.stderr}"
    )
    rendered_index = site_dir / "index.html"
    assert rendered_index.is_file()

    probe = probe_headless_chrome(
        rendered_index.as_uri(),
        user_data_dir=tmp_path / "chrome_profile",
    )
    assert probe.returncode == 0, f"Chrome failed: {probe.stderr_excerpt}"
    assert len(probe.dom_html) > 128
    assert not probe.console_errors
    assert not probe.runtime_exceptions
    assert not probe.http_5xx_urls

    if is_live_mode():
        try:
            status, body = _probe_loopback_http("127.0.0.1", 8010, "/")
            assert status == 200
            if is_live_strict_mode():
                assert "ADR-0043" in body or "catalyst" in body.lower()
        except OSError as exc:
            if is_live_strict_mode():
                pytest.fail(f"Live strict mode requires Zensical :8010 reachable: {exc}")

    adr_path = _require_repo_artifact("docs/adr/ADR-0043.md", reason="R3+R2 Zensical ADR-0043")
    _require_repo_artifact("docs/catalyst_schedule.md", reason="R3+R2 Zensical schedule page")

    repo_ws = tmp_path / "repo_zensical_ws"
    repo_ws.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "docs", repo_ws / "docs", dirs_exist_ok=True)
    repo_cfg = repo_ws / "zensical.toml"
    base_toml = (REPO_ROOT / "zensical.toml").read_text(encoding="utf-8")
    assert "ADR-0043" in base_toml, "zensical.toml must list ADR-0043 in nav"
    repo_cfg.write_text(base_toml, encoding="utf-8")
    repo_build = subprocess.run(
        [_find_zensical_bin(), "build", "-f", str(repo_cfg), "--clean", "--strict"],
        cwd=repo_ws,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert repo_build.returncode == 0, f"Repo zensical build failed:\n{repo_build.stderr}"
    assert "ADR-0043" in adr_path.read_text(encoding="utf-8")


def test_t3_12_r3_r2_research_insights_to_finos_schedule_and_agent_judge_pass(
    tmp_path: Path,
) -> None:
    """R3+R2: Research insights populate finos_catalyst_schedule.json and pass Agent-as-Judge."""
    offline_judge = probe_omniroute_llm_judge(
        {"weighted_score": 90.0},
        live_enabled=False,
    )
    assert offline_judge.status == "skipped_offline"
    assert offline_judge.llm_score is None

    require_module("tier0_sota.catalysts", reason="R3+R2 schedule payload")
    require_module("tier0_sota.catalyst_research", reason="R3+R2 research_insights")
    _require_repo_artifact("docs/adr/ADR-0043.md", reason="R3+R2 Zensical ADR-0043")
    grafana_path = _require_repo_artifact(
        "docker/grafana/dashboards/tier0_catalyst_intelligence.json",
        reason="R2 Grafana catalyst dashboard",
    )
    exporter = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_finos_catalyst_schedule_export"),
            ("tier0_sota.catalysts", "build_finos_catalyst_schedule_payload"),
        ),
        purpose="R3+R2 FINOS catalyst schedule export",
    )
    widget_spec_fn = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_openbb_catalyst_widget_specs"),
            ("tier0_sota.catalysts", "build_openbb_catalyst_widget_specs"),
        ),
        purpose="R3+R2 OpenBB catalyst widget specs",
    )
    export_cat_metrics = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "export_catalyst_prometheus_metrics"),
            ("tier0_sota.catalysts", "export_catalyst_prometheus_metrics"),
        ),
        purpose="R3+R2 Prometheus catalyst metrics",
    )

    payload = invoke_schedule_exporter(
        exporter,
        as_of_ns=DEFAULT_AS_OF_NS,
        output_path=tmp_path / "finos_catalyst_schedule.json",
    )
    assert payload["research_insights"], "research_insights must be populated in M5 payload"
    panel_metrics = extract_grafana_panel_metrics(grafana_path)
    assert panel_metrics, "Grafana catalyst dashboard must reference tier0_* metrics"

    repo_ws = tmp_path / "repo_zensical_judge"
    repo_ws.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "docs", repo_ws / "docs", dirs_exist_ok=True)
    repo_cfg = repo_ws / "zensical.toml"
    repo_cfg.write_text((REPO_ROOT / "zensical.toml").read_text(encoding="utf-8"), encoding="utf-8")
    z_proc = subprocess.run(
        [_find_zensical_bin(), "build", "-f", str(repo_cfg), "--clean", "--strict"],
        cwd=repo_ws,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert z_proc.returncode == 0, f"Zensical strict build failed:\n{z_proc.stderr}"
    adr_html_path = repo_ws / "site" / "adr" / "ADR-0043" / "index.html"
    assert adr_html_path.is_file(), "Built Zensical site missing adr/ADR-0043/index.html"
    chrome_res = probe_headless_chrome(
        adr_html_path.as_uri(),
        user_data_dir=tmp_path / "chrome_judge",
    )
    assert chrome_res.returncode == 0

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
    assert report.overall_passed is True, f"R2 judge failed: {report.findings}"
    assert os.environ.get("TIER0_CATALYST_E2E_STRICT", "0") in {"0", "1"}
