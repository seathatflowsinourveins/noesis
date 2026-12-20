"""Tier 2: 36 Boundary, PIT, Failure & Safety E2E Tests for ADR-0043 Catalyst Intelligence."""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import exchange_calendars as xcals
import polars as pl
import pytest
from evals.dspy_self_reflect import configure_safe_dspy_cache, run_live_dspy_reflection
from pydantic import ValidationError
from scripts.sync_manifest import (
    _load_adrs_with_sha,
    parse_and_validate_adrs,
    validate_adr_catalog_and_zensical_sync,
)
from tests.conftest import LiveBrokerAccessGuard
from tests.e2e_catalyst._impl_loader import (
    is_strict_mode,
    require_attr,
    require_module,
    require_pydantic_field,
)
from tests.e2e_catalyst.conftest import (
    DEFAULT_AS_OF_NS,
    EXPECTED_RISK_SHA256,
    POSTWALL_NS,
    PREWALL_CUTOFF_DATE_ISO,
    PREWALL_CUTOFF_NS,
    REPO_ROOT,
    load_finos_catalyst_plugin_evidence,
)
from tests.e2e_catalyst.fixtures.judge_rubrics import (
    REQUIRED_CATALYST_CATEGORIES,
    evaluate_r2_sota_rubric,
    probe_omniroute_llm_judge,
)
from tests.e2e_catalyst.fixtures.pit_catalyst_universe import (
    PITCatalystUniverseBundle,
    iso_to_ns,
)

from tier0_sota import conviction, discovery, engine, risk

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


def _resolve_ast_grep_bin() -> str:
    found = shutil.which("ast-grep")
    if found is not None:
        return found
    venv_bin = Path(sys.executable).parent / "ast-grep"
    if venv_bin.is_file():
        return str(venv_bin)
    pytest.fail("ast-grep CLI not found on PATH or active Python bin dir")


def _require_repo_file(rel_path: str, *, reason: str) -> Path:
    path = REPO_ROOT / rel_path
    if not path.is_file():
        if is_strict_mode():
            pytest.fail(
                f"Strict E2E mode failed: missing {rel_path} ({reason})",
                pytrace=False,
            )
        pytest.skip(f"Awaiting M1-M5 merge: missing {rel_path} ({reason})")
    return path


def _sample_citation(citation_id: str = "cit_valid") -> dict[str, Any]:
    return {
        "citation_id": citation_id,
        "source_name": "edgartools",
        "source_repo_or_api": "edgartools",
        "source_url": "https://example.invalid/edgartools",
        "spdx_license": "MIT",
        "pinned_ref_or_version": "6.4.0",
        "retrieved_at_utc": "2026-10-14T20:00:00Z",
    }


def _valid_r2_baseline_inputs() -> dict[str, Any]:
    return {
        "schedule_payload": {
            "schema_version": "tier0.finos-catalyst-schedule.v1",
            "as_of_ns": DEFAULT_AS_OF_NS,
            "prewall_enforced": True,
            "openbb_rows": [
                {"category": cat, "known_at_ns": DEFAULT_AS_OF_NS - 10}
                for cat in sorted(REQUIRED_CATALYST_CATEGORIES)
            ],
            "lwc_markers": [{"time": 1_792_008_000, "text": "BIOT PDUFA"}],
            "upstream_citations": [_sample_citation()],
        },
        "openbb_widgets": [{"widgetId": "catalyst_grid", "type": "aggrid-table"}],
        "ast_violations": 0,
        "emitted_metrics": ("tier0_catalyst_events_total",),
        "grafana_panel_metrics": ("tier0_catalyst_events_total",),
        "zensical_html": (
            "<html><body><h1>ADR-0043 Catalyst Intelligence</h1>"
            "<svg class='mermaid'></svg></body></html>"
        ),
        "plugin_manifest": {"manifestVersion": 1, "checksum": "c" * 64},
        "plugin_js_source": (
            "const c = createChart(el); const s = c.addSeries(CandlestickSeries);"
            "createSeriesMarkers(s, [{time: 1792008000}]);"
        ),
        "dom_length": 512,
    }


# ---------------------------------------------------------------------------
# F1: IPO Schedule & Lockup Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f1_01_postwall_424b4_after_2026_10_15_rejected(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F1-01: Post-wall 424B4 (> 2026-10-15) is excluded/rejected under prewall_enforced."""
    with pytest.raises(discovery.PreWallViolationError):
        discovery.assert_pre_wall_ns(POSTWALL_NS)

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystScheduleV1")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 IPO prewall filter")
    build_schedule = require_attr(catalysts_mod, "build_catalyst_schedule")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=PREWALL_CUTOFF_NS,
    )
    assert all(e.symbol != "POSTW" for e in events)
    with pytest.raises((ValueError, ValidationError)):
        build_schedule(events=events, as_of_ns=POSTWALL_NS, prewall_enforced=True)


def test_t2_f1_02_weekend_holiday_180d_lockup_roll_via_exchange_calendars(
    tmp_path: Path,
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F1-02: Weekend/holiday 180d lockup rolls forward to next XNYS session (HOLIX)."""
    xnys = xcals.get_calendar("XNYS")
    # 2026-03-31 debut + 180 calendar days = 2026-09-27 (Sunday) -> rolls to 2026-09-28 (Monday)
    assert not xnys.is_session("2026-09-27")
    assert xnys.is_session("2026-09-28")

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 IPO lockup holiday roll")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    holix_lockups = [
        e for e in events if e.symbol == "HOLIX" and "LOCKUP" in str(e.sub_type).upper()
    ]
    assert holix_lockups
    lockup_date = holix_lockups[0].scheduled_date_utc.date()
    assert lockup_date == date(2026, 9, 28)
    assert xnys.is_session(lockup_date.isoformat())

    # April 7 + 180 days rolls to October 5. Only the debut can be published.
    ipo = tmp_path / "ipo.parquet"
    for lockup in (None, "2026-10-05", "2026-10-28"):
        pl.DataFrame(
            {
                "symbol": ["AUTO"],
                "known_at_ns": [iso_to_ns("2026-04-06T21:00:00Z")],
                "debut_date": ["2026-04-07"],
                "lockup_days": [180],
                "lockup_expiry_date": [lockup],
            }
        ).write_parquet(ipo)
        for prewall in (True, False):
            rows = load_ipo(
                ipo_events_path=ipo, as_of_ns=DEFAULT_AS_OF_NS, prewall_enforced=prewall
            )
            expected = [date(2026, 4, 7)]
            if lockup == "2026-10-28":
                expected.append(date(2026, 10, 28))
            assert [e.scheduled_date_utc.date() for e in rows if e.symbol == "AUTO"] == expected


def test_t2_f1_03_rw_withdrawal_cancels_ipo_debut(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F1-03: Form RW withdrawal (WITHD) cancels/excludes active IPO debut."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystDirection")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 RW withdrawal")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    withd = [e for e in events if e.symbol == "WITHD"]
    assert all(
        "DEBUT" not in str(e.sub_type).upper() and e.direction != dir_enum.LONG for e in withd
    )


def test_t2_f1_04_offline_missing_parquet_fails_closed_zero_sockets(
    tmp_path: Path,
    no_live_broker_access: LiveBrokerAccessGuard,
) -> None:
    """T2-F1-04: Offline missing Parquet fails closed with FileNotFoundError & 0 sockets."""
    missing_ipo = tmp_path / "nonexistent_ipo.parquet"
    missing_sec = tmp_path / "nonexistent_sec.parquet"

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 offline fail-closed")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    with pytest.raises(FileNotFoundError):
        load_ipo(
            ipo_events_path=missing_ipo,
            sec_filings_path=missing_sec,
            as_of_ns=DEFAULT_AS_OF_NS,
        )
    assert no_live_broker_access.blocked_connects == []


def test_t2_f1_05_duplicate_s1a_filings_deduplicated(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F1-05: Duplicate same-day S-1/A filings for ALPH deduplicate deterministically."""
    sec_df = pl.read_parquet(pit_catalyst_bundle.sec_filings_path)
    assert sec_df.filter((pl.col("cik") == 9000007) & (pl.col("form") == "S-1/A")).height == 2

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 S-1/A deduplication")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    event_ids = [e.event_id for e in events]
    assert len(event_ids) == len(set(event_ids))


# ---------------------------------------------------------------------------
# F2: Expanded SEC Filings Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f2_01_known_at_ns_equal_as_of_plus_one_excluded(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    pit_lake_dir: Path,
) -> None:
    """T2-F2-01: SEC filing accepted 1s after as_of (LOOKA) & known_at_ns=as_of+1 are excluded."""
    rep = discovery.load_causal_sec_catalysts(
        ["LOOKA"],
        as_of_utc="2026-10-14T20:00:00Z",
        parquet_dir=pit_lake_dir,
        allow_network=False,
    )
    assert rep["by_symbol"]["LOOKA"]["accepted_filings_count"] == 0
    assert rep["by_symbol"]["LOOKA"]["excluded_future_filings"] >= 1

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 PIT schedule validation")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 SEC PIT exclusion")
    load_sec = require_attr(feeds_mod, "load_sec_catalyst_schedule")
    build_schedule = require_attr(catalysts_mod, "build_catalyst_schedule")
    event_cls = require_attr(catalysts_mod, "CatalystEventV1")
    cat_enum = require_attr(catalysts_mod, "CatalystCategory")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    citation_cls = require_attr(catalysts_mod, "UpstreamCitationV1")

    # Keep discovery's separate October control above. Isolate the clock from the seal.
    filings = pit_lake_dir / "clock_only.parquet"
    pl.DataFrame(
        {
            "cik": [9000012],
            "filed": ["2026-09-30"],
            "form": ["8-K"],
            "items": ["2.02"],
            "accepted": ["2026-09-30T20:00:00.000000001Z"],
        }
    ).write_parquet(filings)
    clock = iso_to_ns("2026-09-30T20:00:00Z")
    for delta in (0, 1):
        events = load_sec(
            sec_filings_path=filings,
            sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
            as_of_ns=clock + delta,
        )
        assert [e.symbol for e in events] == (["LOOKA"] if delta else [])

    future_event = event_cls(
        event_id="EVT_LOOKAHEAD_TRAP",
        symbol="LOOKA",
        sector="TECH",
        category=cat_enum.SEC_FILING,
        sub_type="8-K",
        title="Lookahead 1ns trap",
        scheduled_date_utc="2026-10-14T20:00:00Z",
        known_at_ns=DEFAULT_AS_OF_NS + 1,
        event_window_start_utc="2026-10-14T19:00:00Z",
        event_window_end_utc="2026-10-14T21:00:00Z",
        direction=dir_enum.LONG,
        impact_score=Decimal("70"),
        binary_risk_flag=False,
        metadata={},
        citation=citation_cls(**_sample_citation()),
    )
    with pytest.raises((ValueError, ValidationError)):
        build_schedule(events=[future_event], as_of_ns=DEFAULT_AS_OF_NS, prewall_enforced=True)


def test_t2_f2_02_sqlglot_rejects_now_current_date_drop_table() -> None:
    """T2-F2-02: sqlglot AST validator rejects NOW(), CURRENT_DATE, and DROP TABLE."""
    now_res = discovery.validate_pit_duckdb_sql(
        "SELECT * FROM sec_filings WHERE accepted <= NOW()",
        read_only=True,
        require_pit_safe=True,
    )
    assert now_res["ok"] is False
    assert now_res["pit_safe"] is False

    cur_date_res = discovery.validate_pit_duckdb_sql(
        "SELECT * FROM sec_filings WHERE filed <= CURRENT_DATE",
        read_only=True,
        require_pit_safe=True,
    )
    assert cur_date_res["ok"] is False
    assert cur_date_res["pit_safe"] is False

    drop_res = discovery.validate_pit_duckdb_sql(
        "DROP TABLE sec_filings",
        read_only=True,
        require_pit_safe=True,
    )
    assert drop_res["ok"] is False
    assert any("Drop" in v for v in drop_res["violations"])


def test_t2_f2_03_malformed_empty_accepted_timestamp_quarantined(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    pit_lake_dir: Path,
) -> None:
    """T2-F2-03: Empty/malformed accepted timestamp (BADTS) is quarantined, never ingested."""
    rep = discovery.load_causal_sec_catalysts(
        ["BADTS"],
        as_of_utc="2026-10-14T20:00:00Z",
        parquet_dir=pit_lake_dir,
        allow_network=False,
    )
    assert rep["by_symbol"]["BADTS"]["accepted_filings_count"] == 0
    assert rep["by_symbol"]["BADTS"]["excluded_unparseable_filings"] >= 1

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 SEC malformed quarantine")
    load_sec = require_attr(feeds_mod, "load_sec_catalyst_schedule")
    events = load_sec(
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    assert all(e.symbol != "BADTS" for e in events)


def test_t2_f2_04_extra_forbid_and_invalid_ticker_raise_validation_error() -> None:
    """T2-F2-04: extra='forbid' & invalid symbol ('NVDA!') raise ValidationError."""
    with pytest.raises(ValidationError):
        conviction.ConvictionSignalInput(
            symbol="NVDA!",
            as_of_ns=DEFAULT_AS_OF_NS,
            research_conviction_score=Decimal("80"),
            entry_price=Decimal("100"),
        )
    with pytest.raises(ValidationError):
        conviction.ConvictionSignalInput.model_validate(
            {
                "symbol": "NVDA",
                "as_of_ns": DEFAULT_AS_OF_NS,
                "research_conviction_score": Decimal("80"),
                "entry_price": Decimal("100"),
                "unexpected_extra_field": "forbidden",
            }
        )

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 Pydantic extra='forbid'")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    with pytest.raises(ValidationError):
        factor_cls(
            symbol="NVDA!",
            as_of_ns=DEFAULT_AS_OF_NS,
            known_at_ns=DEFAULT_AS_OF_NS,
            long_incentive_score=Decimal("50"),
            short_incentive_score=Decimal("10"),
            net_directional_bias=Decimal("0.4"),
            auto_leverage_multiplier_cap=Decimal("1.0"),
            binary_event_haircut=Decimal("0.0"),
            event_blackout_active=False,
            trailing_tightness_mult=Decimal("1.0"),
            archetype_hint=None,
            active_event_ids=(),
            citation_ids=(),
        )
    with pytest.raises(ValidationError):
        factor_cls(
            symbol="NVDA",
            as_of_ns=DEFAULT_AS_OF_NS,
            known_at_ns=DEFAULT_AS_OF_NS,
            long_incentive_score=Decimal("50"),
            short_incentive_score=Decimal("10"),
            net_directional_bias=Decimal("0.4"),
            auto_leverage_multiplier_cap=Decimal("1.0"),
            binary_event_haircut=Decimal("0.0"),
            event_blackout_active=False,
            trailing_tightness_mult=Decimal("1.0"),
            archetype_hint=None,
            active_event_ids=(),
            citation_ids=(),
            unknown_field=123,
        )


def test_t2_f2_05_non_material_8k_901_only_filtered(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    pit_lake_dir: Path,
) -> None:
    """T2-F2-05: Exhibit-only 8-K (items='9.01', NM901) is filtered as non-material."""
    rep = discovery.load_causal_sec_catalysts(
        ["NM901"],
        as_of_utc="2026-10-14T20:00:00Z",
        parquet_dir=pit_lake_dir,
        allow_network=False,
    )
    assert rep["by_symbol"]["NM901"]["material_8k_count"] == 0

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 8-K 9.01-only filter")
    load_sec = require_attr(feeds_mod, "load_sec_catalyst_schedule")
    events = load_sec(
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    assert all(e.symbol != "NM901" for e in events)


# ---------------------------------------------------------------------------
# F3: FDA Catalysts Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f3_01_rescheduled_pdufa_pit_t0_vs_t1(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F3-01: Rescheduled PDUFA (RESCH) returns September 29 at t0 and January 8 at t1."""
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 FDA PIT revision")
    load_fda = require_attr(feeds_mod, "load_fda_catalyst_schedule")

    t0_events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=iso_to_ns("2026-09-20T12:00:00Z"),
    )
    resch_t0 = [e for e in t0_events if e.symbol == "RESCH"]
    assert len(resch_t0) == 1
    assert resch_t0[0].scheduled_date_utc.date() == date(2026, 9, 29)

    t1_events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=iso_to_ns("2026-10-10T12:00:00Z"),
    )
    resch_t1 = [e for e in t1_events if e.symbol == "RESCH"]
    assert len(resch_t1) == 1
    assert resch_t1[0].scheduled_date_utc.date() == date(2027, 1, 8)


def test_t2_f3_02_missing_citation_or_non_osi_spdx_rejected(tmp_path: Path) -> None:
    """T2-F3-02: Missing UpstreamCitationV1 or non-OSI SPDX license is rejected fail-closed."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 citation & SPDX gate")
    event_cls = require_attr(catalysts_mod, "CatalystEventV1")
    cat_enum = require_attr(catalysts_mod, "CatalystCategory")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    citation_cls = require_attr(catalysts_mod, "UpstreamCitationV1")

    with pytest.raises(ValidationError):
        event_cls(
            event_id="EVT_NO_CIT",
            symbol="BIOT",
            sector="BIOTECH",
            category=cat_enum.FDA_CATALYST,
            sub_type="PDUFA",
            title="Missing citation",
            scheduled_date_utc="2026-10-08T20:00:00Z",
            known_at_ns=DEFAULT_AS_OF_NS - 10,
            event_window_start_utc="2026-10-08T12:00:00Z",
            event_window_end_utc="2026-10-09T12:00:00Z",
            direction=dir_enum.TWO_SIDED_VOL,
            impact_score=Decimal("70"),
            binary_risk_flag=True,
            metadata={},
        )

    bad_cit = _sample_citation("cit_bad")
    bad_cit["spdx_license"] = "BSL-1.1"
    with pytest.raises((ValueError, ValidationError)):
        citation_cls(**bad_cit)
    assert tmp_path.is_dir()


def test_t2_f3_03_split_6_6_adcom_two_sided_vol_with_haircut(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F3-03: 6-6 split AdCom (SPLTX) maps to TWO_SIDED_VOL & binary haircut <= 1.0x."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 split AdCom factor")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 split AdCom")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    load_fda = require_attr(feeds_mod, "load_fda_catalyst_schedule")
    build_factor = require_attr(catalysts_mod, "synthesize_preplanned_catalyst_factor")

    events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    spltx = [e for e in events if e.symbol == "SPLTX"]
    assert spltx
    assert spltx[0].direction == dir_enum.TWO_SIDED_VOL
    assert spltx[0].binary_risk_flag is True

    factor = build_factor(symbol="SPLTX", events=spltx, as_of_ns=DEFAULT_AS_OF_NS)
    assert factor.binary_event_haircut > Decimal("0")
    assert factor.auto_leverage_multiplier_cap <= Decimal("1.00")


def test_t2_f3_04_terminated_trial_routes_short_adverse(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F3-04: TERMINATED Phase 3 trial (TERMX) resolves SHORT with negative directional bias."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 TERMX SHORT")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 TERMX FDA")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    load_fda = require_attr(feeds_mod, "load_fda_catalyst_schedule")
    build_factor = require_attr(catalysts_mod, "synthesize_preplanned_catalyst_factor")

    events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    termx = [e for e in events if e.symbol == "TERMX"]
    assert termx
    assert termx[0].direction == dir_enum.SHORT
    factor = build_factor(symbol="TERMX", events=termx, as_of_ns=DEFAULT_AS_OF_NS)
    assert factor.net_directional_bias < Decimal("0")


def test_t2_f3_05_ast_grep_zero_raw_http_or_sockets_in_src_and_scripts() -> None:
    """T2-F3-05: ast-grep enforces 0 raw HTTP/socket/polling violations across src/ & scripts/."""
    ag_bin = _resolve_ast_grep_bin()
    proc = subprocess.run(
        [
            ag_bin,
            "scan",
            "--config",
            str(REPO_ROOT / "sgconfig.yml"),
            "--filter",
            "^no-(raw-http-socket-in-src|raw-http-broker-polling|polling-sleep-loop-in-src)$",
            "--json=compact",
            str(REPO_ROOT / "src"),
            str(REPO_ROOT / "scripts"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"ast-grep raw HTTP/socket hits:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# F4: Macro & Non-Market Incentive Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f4_01_alfred_revision_after_cutoff_date_excluded(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F4-01: ALFRED vintage revisions after cutoff_date are strictly excluded."""
    pre_rev = discovery.load_causal_fred_vintages(
        series_ids=["CPIAUCSL"],
        cutoff_date="2026-10-01",
        snapshot_path=pit_catalyst_bundle.alfred_macro_vintages_path,
        allow_network=False,
    )
    assert pre_rev.height == 1
    assert pre_rev["value"].item() == pytest.approx(320.4)

    wall_rev = discovery.load_causal_fred_vintages(
        series_ids=["CPIAUCSL"],
        cutoff_date=PREWALL_CUTOFF_DATE_ISO,
        snapshot_path=pit_catalyst_bundle.alfred_macro_vintages_path,
        allow_network=False,
        keep_all_vintages=True,
    )
    assert wall_rev.filter(pl.col("vintage_date") > date(2026, 10, 15)).height == 0
    assert 322.1 not in wall_rev["value"].to_list()

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 ALFRED PIT revision")
    load_macro = require_attr(feeds_mod, "load_macro_incentive_schedule")
    events = load_macro(
        incentive_calendar_path=pit_catalyst_bundle.incentive_calendar_path,
        alfred_vintages_path=pit_catalyst_bundle.alfred_macro_vintages_path,
        as_of_ns=iso_to_ns("2026-10-01T12:00:00Z"),
    )
    assert all(e.known_at_ns <= iso_to_ns("2026-10-01T12:00:00Z") for e in events)


def test_t2_f4_02_stale_feed_increments_staleness_metric() -> None:
    """T2-F4-02: Stale catalyst feed increments tier0_catalyst_feed_staleness_seconds > 0."""
    perf_mod = require_module("tier0_sota.live.performance", reason="M5 staleness metric")
    export_cat_metrics = require_attr(perf_mod, "export_catalyst_prometheus_metrics")

    stale_age_s = 7200.0
    prom_text = export_cat_metrics(
        feed_staleness_seconds={"fda_openfda": stale_age_s},
    )
    assert "tier0_catalyst_feed_staleness_seconds" in prom_text
    assert "7200" in prom_text


def test_t2_f4_04_sector_only_tariff_scopes_strictly_to_matching_sector(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F4-04: Sector-only rule (SEMICONDUCTORS) applies to CHPS/NVDA and never leaks to IMPT."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 sector factor scoping")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 non-market sector scoping")
    load_nonmkt = require_attr(feeds_mod, "load_non_market_incentive_schedule")
    build_factor = require_attr(catalysts_mod, "synthesize_preplanned_catalyst_factor")

    events = load_nonmkt(
        incentive_calendar_path=pit_catalyst_bundle.incentive_calendar_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    factor_impt = build_factor(
        symbol="IMPT",
        sector="RETAIL_IMPORTS",
        events=events,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    assert "EVT_NONMKT_SECTOR_ONLY" not in factor_impt.active_event_ids
    factor_chps = build_factor(
        symbol="CHPS",
        sector="SEMICONDUCTORS",
        events=events,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    assert "EVT_NONMKT_SECTOR_ONLY" in factor_chps.active_event_ids


def test_t2_f4_05_spdx_firewall_rejects_bsl11_elv2_and_yfinance(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """T2-F4-05: SPDX OSI firewall excludes BSL-1.1 trap & rejects ELv2 / yfinance."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 SPDX firewall")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 SPDX firewall")
    citation_cls = require_attr(catalysts_mod, "UpstreamCitationV1")
    load_nonmkt = require_attr(feeds_mod, "load_non_market_incentive_schedule")

    events = load_nonmkt(
        incentive_calendar_path=pit_catalyst_bundle.incentive_calendar_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    assert all(e.event_id != "EVT_TRAP_BAD_SPDX" for e in events)
    for banned_spdx, banned_repo in (
        ("BSL-1.1", "lakeFS"),
        ("ELv2", "phoenix"),
        ("MIT", "yfinance"),
    ):
        cit = _sample_citation("cit_trap")
        cit["spdx_license"] = banned_spdx
        cit["source_repo_or_api"] = banned_repo
        with pytest.raises((ValueError, ValidationError)):
            citation_cls(**cit)


# ---------------------------------------------------------------------------
# F5: Grand HTML SOTA & Native Dashboard Boundaries (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f5_01_ast_grep_catches_synthetic_violations_while_repo_clean(tmp_path: Path) -> None:
    """T2-F5-01: ast-grep catches synthetic HTML/Plotly/widget violations while repo has 0."""
    ag_bin = _resolve_ast_grep_bin()

    # 1. Verify real repo src/ and scripts/ have 0 zero_self_invention violations
    repo_proc = subprocess.run(
        [
            ag_bin,
            "scan",
            "--config",
            str(REPO_ROOT / "sgconfig.yml"),
            "--filter",
            "^no-(custom-dashboard-server|handbuilt-plotly-chart|custom-dashboard-(client|widget|markdown))$",
            str(REPO_ROOT / "src"),
            str(REPO_ROOT / "scripts"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert repo_proc.returncode == 0, (
        f"ast-grep repo violations:\n{repo_proc.stdout}\n{repo_proc.stderr}"
    )

    # 2. Verify ast-grep catches synthetic violations in tmp_path
    bad_dir = tmp_path / "synthetic_bad" / "src"
    bad_dir.mkdir(parents=True, exist_ok=True)
    bad_py = bad_dir / "bad_dashboard.py"
    bad_py.write_text(
        "from http.server import HTTPServer\nimport plotly.graph_objects as go\n",
        encoding="utf-8",
    )
    bad_json = bad_dir / "bad_widget.json"
    bad_json.write_text(
        json.dumps({"widgetId": "bad", "type": "markdown", "content": "# Custom"}),
        encoding="utf-8",
    )
    rule_hit = subprocess.run(
        [
            ag_bin,
            "scan",
            "--rule",
            str(REPO_ROOT / "rules" / "zero_self_invention.yml"),
            "--json=compact",
            str(bad_py),
            str(bad_json),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert rule_hit.returncode != 0 or "bad_dashboard.py" in rule_hit.stdout
    assert "bad_widget.json" in rule_hit.stdout or "bad_dashboard.py" in rule_hit.stdout


def test_t2_f5_02_openbb_validator_rejects_markdown_and_mermaid_widgets() -> None:
    """T2-F5-02: OpenBB widget rubric rejects type='markdown' and type='mermaid'."""
    kwargs = _valid_r2_baseline_inputs()
    kwargs["openbb_widgets"] = [
        {"widgetId": "bad_md", "type": "markdown"},
        {"widgetId": "bad_mm", "type": "mermaid"},
    ]
    report = evaluate_r2_sota_rubric(**kwargs)
    assert report.criterion_scores["native_portal_widgets"] < 7
    assert report.overall_passed is False
    assert report.publication_status == "fail"


def test_t2_f5_03_tampered_finos_plugin_checksum_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-F5-03: Tampered or missing FINOS plugin manifest/checksum fails verification."""
    kwargs = _valid_r2_baseline_inputs()
    kwargs["plugin_manifest"] = {"manifestVersion": 1, "checksum": "tampered-short"}
    report = evaluate_r2_sota_rubric(**kwargs)
    assert report.criterion_scores["lwc_v5_and_plugin_contract"] < 7
    assert report.overall_passed is False

    kwargs_missing = _valid_r2_baseline_inputs()
    kwargs_missing.pop("plugin_manifest")
    kwargs_missing.pop("plugin_js_source")
    report_missing = evaluate_r2_sota_rubric(**kwargs_missing)
    assert report_missing.criterion_scores["lwc_v5_and_plugin_contract"] < 7
    assert report_missing.overall_passed is False
    assert report_missing.publication_status == "fail"

    plugin_dir = tmp_path / "forged_finos_plugin" / "1.0.0"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "entry.js").write_text("export default {};\n", encoding="utf-8")
    monkeypatch.setenv("TIER0_FINOS_PLUGIN_DIR", str(plugin_dir))

    for bad_checksum in ("a" * 64, "", "sha256-" + "0" * 43):
        (plugin_dir / "plugin.json").write_text(
            json.dumps(
                {
                    "manifestVersion": 1,
                    "entry": {"module": "entry.js"},
                    "checksum": bad_checksum,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(AssertionError):
            load_finos_catalyst_plugin_evidence(strict_live=True)


def test_t2_f5_04_lwc_v4_and_millisecond_timestamps_rejected() -> None:
    """T2-F5-04: lightweight-charts v4 addCandlestickSeries & ms timestamps are rejected."""
    kwargs = _valid_r2_baseline_inputs()
    kwargs["plugin_js_source"] = "chart.addCandlestickSeries(); series.setMarkers([]);"
    report_v4 = evaluate_r2_sota_rubric(**kwargs)
    assert report_v4.criterion_scores["lwc_v5_and_plugin_contract"] < 7
    assert report_v4.overall_passed is False

    kwargs_ms = _valid_r2_baseline_inputs()
    kwargs_ms["schedule_payload"]["lwc_markers"] = [
        {"time": 1_792_008_000_000, "text": "ms timestamp"}
    ]
    report_ms = evaluate_r2_sota_rubric(**kwargs_ms)
    assert report_ms.criterion_scores["lwc_v5_and_plugin_contract"] < 7
    assert report_ms.overall_passed is False


def test_t2_f5_05_phantom_grafana_panel_metrics_rejected() -> None:
    """T2-F5-05: Phantom Grafana panel metric not in emitted Prometheus metrics fails rubric."""
    kwargs = _valid_r2_baseline_inputs()
    kwargs["grafana_panel_metrics"] = (
        "tier0_catalyst_events_total",
        "tier0_phantom_unemitted_metric",
    )
    report = evaluate_r2_sota_rubric(**kwargs)
    assert report.criterion_scores["observability_prometheus_grafana"] < 7
    assert report.overall_passed is False

    dash_path = _require_repo_file(
        "docker/grafana/dashboards/tier0_catalyst_intelligence.json",
        reason="M5 Grafana phantom metric audit",
    )
    dash_raw = dash_path.read_text(encoding="utf-8")
    assert "tier0_phantom_unemitted_metric" not in dash_raw


def test_t2_f5_06_incomplete_schedule_or_console_error_fails_agent_as_judge() -> None:
    """T2-F5-06: Missing catalyst categories & Chrome console error fail Agent-as-Judge (< 70)."""
    # Single-domain failures fail via min_criterion_score < 7
    kwargs_min = _valid_r2_baseline_inputs()
    kwargs_min["schedule_payload"]["openbb_rows"] = [
        {"category": "IPO_SCHEDULE", "known_at_ns": DEFAULT_AS_OF_NS - 10}
    ]
    kwargs_min["console_errors"] = ("Uncaught TypeError: Cannot read properties of undefined",)
    kwargs_min["runtime_exceptions"] = ("ReferenceError: LightweightCharts is not defined",)
    min_report = evaluate_r2_sota_rubric(**kwargs_min)
    assert min_report.min_criterion_score < 7
    assert min_report.overall_passed is False
    assert min_report.publication_status == "fail"

    # Multi-defect incomplete schedule + unmounted DOM also drives weighted_score < 70.0
    kwargs_full = _valid_r2_baseline_inputs()
    kwargs_full["schedule_payload"]["openbb_rows"] = [
        {"category": "IPO_SCHEDULE", "known_at_ns": DEFAULT_AS_OF_NS - 10}
    ]
    kwargs_full["schedule_payload"]["upstream_citations"] = []
    kwargs_full["schedule_payload"]["lwc_markers"] = []
    kwargs_full["console_errors"] = ("Uncaught TypeError: Cannot read properties of undefined",)
    kwargs_full["dom_length"] = 0
    report = evaluate_r2_sota_rubric(**kwargs_full)
    assert report.weighted_score < 70.0
    assert report.min_criterion_score < 7
    assert report.overall_passed is False
    assert report.publication_status == "fail"

    kwargs_no_adr = _valid_r2_baseline_inputs()
    kwargs_no_adr["zensical_html"] = "<html><body>catalyst <svg></svg></body></html>"
    report_no_adr = evaluate_r2_sota_rubric(**kwargs_no_adr)
    assert report_no_adr.criterion_scores["zensical_adr0043_mermaid"] < 7
    assert report_no_adr.overall_passed is False
    assert report_no_adr.publication_status == "fail"


# ---------------------------------------------------------------------------
# F6: Multi-Model Research & XERJ RAG Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f6_01_no_llm_on_execution_hot_path_ast_walk_engine_and_risk() -> None:
    """T2-F6-01: AST walk + ast-grep confirm engine.py & risk.py import zero LLM/research libs."""
    forbidden_modules = {
        "catalyst_research",
        "dspy",
        "inspect_ai",
        "xerj",
        "anthropic",
        "openai",
        "litellm",
        "langchain",
        "langgraph",
        "crewai",
        "autogen",
        "mcp",
    }
    for rel in ("src/tier0_sota/engine.py", "src/tier0_sota/risk.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in forbidden_modules, f"{rel} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in forbidden_modules, f"{rel} imports forbidden {node.module}"
                assert "catalyst_research" not in node.module

    ag_bin = _resolve_ast_grep_bin()
    proc = subprocess.run(
        [
            ag_bin,
            "scan",
            "--config",
            str(REPO_ROOT / "sgconfig.yml"),
            "--filter",
            "^no-llm-on-execution-hot-path$",
            str(REPO_ROOT / "src" / "tier0_sota" / "engine.py"),
            str(REPO_ROOT / "src" / "tier0_sota" / "risk.py"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_t2_f6_02_dspy_disk_cache_remains_disabled() -> None:
    """T2-F6-02: DSPy disk cache stays disabled (CVE-2025-69872) across baseline & M3."""
    import dspy

    cfg = configure_safe_dspy_cache()
    assert cfg["enable_disk_cache"] is False
    cache_obj = getattr(dspy, "cache", None)
    if cache_obj is not None and hasattr(cache_obj, "enable_disk_cache"):
        assert cache_obj.enable_disk_cache is False

    research_mod = require_module("tier0_sota.catalyst_research", reason="M3 DSPy disk cache")
    init_cache = require_attr(research_mod, "configure_catalyst_research_dspy_cache")
    res = init_cache()
    assert res["enable_disk_cache"] is False


def test_t2_f6_03_unreachable_omniroute_returns_none_never_fabricates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2-F6-03: Unreachable loopback OmniRoute returns None scores and never fabricates."""
    with pytest.raises(PermissionError):
        run_live_dspy_reflection(
            {"optuna": {}, "paper_farm": {}, "inspect": {}},
            api_base="http://127.0.0.1:59999/v1",
            offline=False,
        )

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise ConnectionRefusedError

    monkeypatch.setattr("http.client.HTTPConnection.request", unavailable)
    judge_res = probe_omniroute_llm_judge(
        {"weighted_score": 85.0},
        live_enabled=True,
        host="127.0.0.1",
        port=59999,
        timeout_s=1.0,
    )
    assert judge_res.status == "omniroute_unreachable"
    assert judge_res.llm_score is None


def test_t2_f6_04_xerj_384d_vs_768d_refuses_inplace_overwrite_without_reindex() -> None:
    """T2-F6-04: XERJ refuses in-place 384d -> 768d overwrite unless _reindex + _aliases used."""
    research_mod = require_module("tier0_sota.catalyst_research", reason="M3 XERJ dim guard")
    validate_dim = require_attr(research_mod, "validate_xerj_index_dimension")

    with pytest.raises(ValueError, match="384"):
        validate_dim(existing_dim=384, target_dim=768, allow_inplace_overwrite=False)


def test_t2_f6_05_adr0039_adr0043_collision_and_banned_package_detected(tmp_path: Path) -> None:
    """T2-F6-05: Duplicate ADR row collision & banned package in ADR upstreams raise ValueError."""
    # Verify real repo ADR graph passes cleanly
    real_graph = parse_and_validate_adrs(REPO_ROOT)
    assert real_graph["catalog_and_zensical_in_sync"] is True

    # Build isolated temp ADR workspace in tmp_path to test collision & banned package traps
    tmp_repo = tmp_path / "adr_trap_repo"
    (tmp_repo / "docs" / "adr").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "upstream-map.toml", tmp_repo / "upstream-map.toml")
    shutil.copy2(REPO_ROOT / "zensical.toml", tmp_repo / "zensical.toml")
    for p in (REPO_ROOT / "docs" / "adr").glob("*.md"):
        shutil.copy2(p, tmp_repo / "docs" / "adr" / p.name)

    # 1. Duplicate ADR row collision in CATALOG.md
    cat_path = tmp_repo / "docs" / "adr" / "CATALOG.md"
    cat_txt = cat_path.read_text(encoding="utf-8")
    cat_path.write_text(
        cat_txt + "\n| [ADR-0038](ADR-0038.md) | Duplicate Collision | accepted | 2026-11-30 |\n",
        encoding="utf-8",
    )
    adrs, _ = _load_adrs_with_sha(tmp_repo)
    with pytest.raises(ValueError, match="Duplicate ADR row"):
        validate_adr_catalog_and_zensical_sync(tmp_repo, adrs)

    # 2. Banned package (yfinance) declared in ADR upstreams
    sample_adr = tmp_repo / "docs" / "adr" / "ADR-0038.md"
    adr_txt = sample_adr.read_text(encoding="utf-8")
    sample_adr.write_text(
        adr_txt.replace("upstreams:", "upstreams:\n  - yfinance", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-OSI or banned upstream"):
        _load_adrs_with_sha(tmp_repo)


# ---------------------------------------------------------------------------
# F7: Auto-Entry, Auto-Leverage & Lossless Trailing Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f7_01_risk_sha256_exact_and_unsafe_live_flags_raise_value_error() -> None:
    """T2-F7-01: risk.py SHA-256 exact & live_execution_enabled/paper_only/unprotected raise."""
    digest = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256

    for unsafe_kwargs in (
        {"live_execution_enabled": True},
        {"paper_only": False},
        {"unprotected_shares_count": 1},
    ):
        with pytest.raises((ValueError, ValidationError)):
            conviction.ConvictionSignalInput.model_validate(
                {
                    "symbol": "NVDA",
                    "as_of_ns": DEFAULT_AS_OF_NS,
                    "research_conviction_score": Decimal("85"),
                    "entry_price": Decimal("130"),
                    **unsafe_kwargs,
                }
            )

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1/M4 safety bounds")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    with pytest.raises(ValidationError):
        factor_cls(
            symbol="NVDA",
            as_of_ns=DEFAULT_AS_OF_NS,
            known_at_ns=DEFAULT_AS_OF_NS,
            long_incentive_score=Decimal("80"),
            short_incentive_score=Decimal("10"),
            net_directional_bias=Decimal("0.7"),
            auto_leverage_multiplier_cap=Decimal("3.50"),  # exceeds 2.00 cap
            binary_event_haircut=Decimal("0"),
            event_blackout_active=False,
            trailing_tightness_mult=Decimal("1.0"),
            archetype_hint=None,
            active_event_ids=(),
            citation_ids=(),
        )


def test_t2_f7_02_crash_detected_or_vix_ge_30_blocks_leveraged_long() -> None:
    """T2-F7-02: crash_detected=True or VIX >= 30 caps LONG <= 1.0x even with catalyst."""
    base_crash = conviction.resolve_two_stage_auto_leverage(
        conviction.ConvictionSignalInput(
            symbol="QQQ",
            as_of_ns=DEFAULT_AS_OF_NS,
            research_conviction_score=Decimal("95"),
            side="LONG",
            macro_regime=1,
            crash_detected=True,
            entry_price=Decimal("480"),
        )
    )
    assert base_crash.leverage_factor <= Decimal("1.00")
    assert base_crash.is_leveraged_or_inverse is False
    assert base_crash.delevered_by_regime_or_crash is True

    base_vix = conviction.resolve_two_stage_auto_leverage(
        conviction.ConvictionSignalInput(
            symbol="QQQ",
            as_of_ns=DEFAULT_AS_OF_NS,
            research_conviction_score=Decimal("95"),
            side="LONG",
            macro_regime=1,
            stress_vix_level=Decimal("32"),
            entry_price=Decimal("480"),
        )
    )
    assert base_vix.leverage_factor <= Decimal("1.00")
    assert base_vix.is_leveraged_or_inverse is False

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M4 crash/VIX override")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")
    bull_factor = factor_cls(
        symbol="QQQ",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=DEFAULT_AS_OF_NS - 10,
        long_incentive_score=Decimal("99"),
        short_incentive_score=Decimal("0"),
        net_directional_bias=Decimal("1.0"),
        auto_leverage_multiplier_cap=Decimal("2.00"),
        binary_event_haircut=Decimal("0"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.0"),
        archetype_hint="LONG_TERM_CONVICTION_LEADER",
        active_event_ids=("EVT_MACRO_FOMC",),
        citation_ids=("cit_macro",),
    )
    with_cat = conviction.resolve_two_stage_auto_leverage(
        conviction.ConvictionSignalInput.model_validate(
            {
                "symbol": "QQQ",
                "as_of_ns": DEFAULT_AS_OF_NS,
                "research_conviction_score": Decimal("95"),
                "side": "LONG",
                "macro_regime": 1,
                "crash_detected": True,
                "stress_vix_level": Decimal("32"),
                "entry_price": Decimal("480"),
                "catalyst_factor": bull_factor,
            }
        )
    )
    assert with_cat.leverage_factor <= Decimal("1.00")
    assert with_cat.is_leveraged_or_inverse is False


def test_t2_f7_03_trailing_tightness_150_and_high_natr_still_clamped_le_2pct() -> None:
    """T2-F7-03: trailing_tightness_mult=1.50 + high NATR still clamps stop <= 2.00%."""
    stop, _tier, eff_trail = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("103.00"),
        current_stop=Decimal("98.00"),
        session="RTH",
        natr_pct=Decimal("0.08"),
    )
    assert eff_trail <= risk.MAX_STOP_LOSS_PCT
    assert stop >= Decimal("98.00")

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M4 trailing clamp")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")

    factor = factor_cls(
        symbol="BIOT",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=DEFAULT_AS_OF_NS - 10,
        long_incentive_score=Decimal("82"),
        short_incentive_score=Decimal("15"),
        net_directional_bias=Decimal("0.60"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.20"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.50"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_001",),
        citation_ids=("cit_fda",),
    )
    res = conviction.resolve_two_stage_auto_leverage(
        conviction.ConvictionSignalInput.model_validate(
            {
                "symbol": "BIOT",
                "as_of_ns": DEFAULT_AS_OF_NS,
                "research_conviction_score": Decimal("85"),
                "side": "LONG",
                "macro_regime": 1,
                "natr_pct": Decimal("0.08"),
                "entry_price": Decimal("100.00"),
                "catalyst_factor": factor,
            }
        )
    )
    assert res.beta_scaled_trailing_pct <= risk.MAX_STOP_LOSS_PCT
    assert res.rule_612_stop_distance_pct <= risk.MAX_STOP_LOSS_PCT


def test_t2_f7_04_house_money_rejects_tqqq_sqqq_lock_tier_0_and_minute_951() -> None:
    """T2-F7-04: House-money pyramid rejects TQQQ, SQQQ, lock_tier=0 & minute_of_day_et=951."""
    common_kw: dict[str, Any] = {
        "side": "LONG",
        "session": "RTH",
        "equity_usd": Decimal("100000"),
        "start_equity_usd": Decimal("100000"),
        "existing_qty": 100,
        "avg_entry_price": Decimal("50.00"),
        "current_price": Decimal("52.00"),
        "current_stop_price": Decimal("50.50"),
        "macro_regime": 1,
        "research_conviction_score": Decimal("88"),
    }
    for etf in ("TQQQ", "SQQQ"):
        plan = conviction.evaluate_house_money_pyramid_tranche(
            conviction.HouseMoneyPyramidInput(
                symbol=etf,
                current_lock_tier=2,
                minute_of_day_et=11 * 60,
                **common_kw,
            )
        )
        assert plan.allowed is False
        assert plan.blocked_reason == "LEVERAGED_ETF_PYRAMID_FORBIDDEN"

    plan_tier0 = conviction.evaluate_house_money_pyramid_tranche(
        conviction.HouseMoneyPyramidInput(
            symbol="NVDA",
            current_lock_tier=0,
            minute_of_day_et=11 * 60,
            **common_kw,
        )
    )
    assert plan_tier0.allowed is False
    assert plan_tier0.blocked_reason == "PROFIT_LOCK_TIER_NOT_EARNED"

    plan_eod = conviction.evaluate_house_money_pyramid_tranche(
        conviction.HouseMoneyPyramidInput(
            symbol="NVDA",
            current_lock_tier=2,
            minute_of_day_et=951,
            **common_kw,
        )
    )
    assert plan_eod.allowed is False
    assert plan_eod.blocked_reason == "EOD_REGT_TRIM_WINDOW_NO_NEW_PYRAMID"


def test_t2_f7_05_catalyst_factor_none_backward_compatible() -> None:
    """T2-F7-05: ConvictionSignalInput(catalyst_factor=None) is 100% backward-compatible."""
    base_sig = conviction.ConvictionSignalInput(
        symbol="NVDA",
        as_of_ns=DEFAULT_AS_OF_NS,
        sec_accepted_ns=DEFAULT_AS_OF_NS - 60_000_000_000,
        research_conviction_score=Decimal("84"),
        side="LONG",
        macro_regime=1,
        entry_price=Decimal("135.00"),
    )
    base_res = conviction.resolve_two_stage_auto_leverage(base_sig)

    require_pydantic_field(
        conviction.ConvictionSignalInput,
        "catalyst_factor",
        reason="M4 backward-compatible catalyst_factor=None",
    )
    none_sig = conviction.ConvictionSignalInput.model_validate(
        {
            "symbol": "NVDA",
            "as_of_ns": DEFAULT_AS_OF_NS,
            "sec_accepted_ns": DEFAULT_AS_OF_NS - 60_000_000_000,
            "research_conviction_score": Decimal("84"),
            "side": "LONG",
            "macro_regime": 1,
            "entry_price": Decimal("135.00"),
            "catalyst_factor": None,
        }
    )
    none_res = conviction.resolve_two_stage_auto_leverage(none_sig)
    assert none_res == base_res
