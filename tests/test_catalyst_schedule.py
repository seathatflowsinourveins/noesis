"""Comprehensive deterministic & property tests for ADR-0043 Milestone M2."""

from __future__ import annotations

import ast
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from tier0_sota import catalyst_feeds as feeds
from tier0_sota import catalysts as cat
from tier0_sota import definitions, discovery, provenance

REPO_ROOT = Path(__file__).resolve().parent.parent
AS_OF_OCT14_NS = int(datetime(2026, 10, 14, 20, 0, 0, tzinfo=UTC).timestamp() * 1_000_000_000)


def _iso_ns(ts: str) -> int:
    return int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1_000_000_000)


def _build_m2_fixture_dir(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)

    sec_symbols = pl.DataFrame(
        [
            (
                9100001,
                "NVDA",
                "NASDAQ",
                "NVIDIA CORP",
                "3674",
                "Large accelerated filer",
                "operating",
            ),
            (9100002, "ACME", "NYSE", "ACME CORP", "3559", "Accelerated filer", "operating"),
            (
                9100003,
                "DELT",
                "NYSE",
                "DELTA DELIST",
                "5331",
                "Non-accelerated filer<br>Emerging growth company",
                "operating",
            ),
            (
                9100004,
                "DILU",
                "NASDAQ",
                "DILUTIVE BIO",
                "2834",
                "Smaller reporting company",
                "operating",
            ),
            (
                9100005,
                "ALPH",
                "NASDAQ",
                "ALPHA IPO",
                "3674",
                "Emerging growth company",
                "operating",
            ),
            (
                9100006,
                "WITHD",
                "NASDAQ",
                "WITHDRAWN CO",
                "2836",
                "Emerging growth company",
                "operating",
            ),
            (9100007, "NM901", "NYSE", "EXHIBIT ONLY", "4813", "Accelerated filer", "operating"),
            (9100008, "LOOKA", "NASDAQ", "LOOKAHEAD CO", "7371", "Accelerated filer", "operating"),
            (9100009, "BADTS", "NYSE", "BAD TS CO", "3841", "Accelerated filer", "operating"),
            (
                9100010,
                "POSTW",
                "NASDAQ",
                "POSTWALL CO",
                "3577",
                "Emerging growth company",
                "operating",
            ),
            (9100011, "BIOT", "NASDAQ", "BIOT ONC", "2834", "Accelerated filer", "operating"),
            (
                9100012,
                "CHPS",
                "NASDAQ",
                "CHIPS DOMESTIC",
                "3674",
                "Large accelerated filer",
                "operating",
            ),
            (
                9100013,
                "IMPT",
                "NYSE",
                "IMPORT RETAIL",
                "5331",
                "Large accelerated filer",
                "operating",
            ),
        ],
        schema={
            "cik": pl.Int64,
            "symbol": pl.String,
            "exchange": pl.String,
            "name": pl.String,
            "sic": pl.String,
            "category": pl.String,
            "entity_type": pl.String,
        },
        orient="row",
    )
    sec_symbols_path = root / "sec_symbols.parquet"
    sec_symbols.write_parquet(sec_symbols_path)

    sec_filings = pl.DataFrame(
        [
            (9100001, "2026-09-28", "2026-09-28T20:15:00Z", "8-K", "2.02,7.01,9.01"),
            (9100002, "2026-10-12", "2026-10-12T14:00:00Z", "SC 13D", ""),
            (9100002, "2026-10-08", "2026-10-08T16:30:00Z", "SC 13G", ""),
            (9100002, "2026-10-13", "2026-10-13T16:05:00Z", "13F-HR", ""),
            (9100002, "2026-10-13", "2026-10-13T12:00:00Z", "DEF 14A", ""),
            (9100003, "2026-10-14", "2026-10-14T11:30:00Z", "25-NSE", ""),
            (9100004, "2026-10-01", "2026-10-01T15:00:00Z", "S-3", ""),
            (9100004, "2026-10-06", "2026-10-06T13:00:00Z", "424B5", ""),
            (9100005, "2026-06-01", "2026-06-01T12:00:00Z", "S-1", ""),
            (9100005, "2026-07-01", "2026-07-01T12:00:00Z", "S-1/A", ""),
            (9100005, "2026-07-01", "2026-07-01T15:30:00Z", "S-1/A", ""),
            (9100005, "2026-07-14", "2026-07-14T21:30:00Z", "424B4", ""),
            (9100005, "2026-07-14", "2026-07-14T22:00:00Z", "EFFECT", ""),
            (9100006, "2026-08-01", "2026-08-01T12:00:00Z", "S-1", ""),
            (9100006, "2026-09-01", "2026-09-01T16:00:00Z", "RW", ""),
            (9100007, "2026-10-12", "2026-10-12T18:00:00Z", "8-K", "9.01"),
            (9100008, "2026-10-14", "2026-10-14T20:00:01Z", "8-K", "2.02"),
            (9100009, "2026-10-10", "", "8-K", "8.01"),
            (9100010, "2026-10-16", "2026-10-16T00:00:01Z", "424B4", ""),
            (9100011, "2026-09-21", "2026-09-21T12:30:00Z", "8-K", "7.01,8.01"),
        ],
        schema={
            "cik": pl.Int64,
            "filed": pl.String,
            "accepted": pl.String,
            "form": pl.String,
            "items": pl.String,
        },
        orient="row",
    )
    sec_filings_path = root / "sec_filings.parquet"
    sec_filings.write_parquet(sec_filings_path)

    ipo_df = pl.DataFrame(
        [
            (
                9100005,
                "ALPH",
                "ALPHA IPO",
                "NASDAQ",
                "424B4",
                "2026-07-14",
                "2026-07-14T21:30:00Z",
                _iso_ns("2026-07-14T21:30:00Z"),
                "2026-07-15",
                180,
                "2027-01-11",
                24.0,
                False,
            ),
            (
                9100014,
                "LOCKX",
                "LOCKUP CO",
                "NYSE",
                "424B4",
                "2026-04-01",
                "2026-04-01T21:30:00Z",
                _iso_ns("2026-04-01T21:30:00Z"),
                "2026-04-02",
                180,
                "2026-09-28",
                19.5,
                False,
            ),
            (
                9100015,
                "HOLIX",
                "HOLIDAY ROLL CO",
                "NYSE",
                "424B4",
                "2026-04-06",
                "2026-04-06T21:30:00Z",
                _iso_ns("2026-04-06T21:30:00Z"),
                "2026-04-07",
                180,
                "2026-10-04",
                21.0,
                False,
            ),
            (
                9100006,
                "WITHD",
                "WITHDRAWN CO",
                "NASDAQ",
                "RW",
                "2026-09-01",
                "2026-09-01T16:00:00Z",
                _iso_ns("2026-09-01T16:00:00Z"),
                "",
                180,
                "",
                0.0,
                True,
            ),
            (
                9100010,
                "POSTW",
                "POSTWALL CO",
                "NASDAQ",
                "424B4",
                "2026-10-16",
                "2026-10-16T00:00:01Z",
                _iso_ns("2026-10-16T00:00:01Z"),
                "2026-10-19",
                180,
                "2027-04-16",
                20.0,
                False,
            ),
        ],
        schema={
            "cik": pl.Int64,
            "symbol": pl.String,
            "company_name": pl.String,
            "exchange": pl.String,
            "form": pl.String,
            "filing_date": pl.String,
            "accepted_at_utc": pl.String,
            "known_at_ns": pl.Int64,
            "debut_date": pl.String,
            "lockup_days": pl.Int64,
            "lockup_expiry_date": pl.String,
            "offer_price": pl.Float64,
            "withdrawn": pl.Boolean,
        },
        orient="row",
    )
    ipo_events_path = root / "ipo_events.parquet"
    ipo_df.write_parquet(ipo_events_path)

    fda_df = pl.DataFrame(
        [
            (
                "EVT_FDA_001",
                "BIOT",
                9100011,
                "2834",
                "ADCOM",
                "NCT09990001",
                "PHASE3",
                "COMPLETED",
                "2026-09-24T17:00:00Z",
                _iso_ns("2026-09-01T12:00:00Z"),
                11,
                2,
                94.0,
                "Oncology AdCom favorable 11-2 vote",
                "openfda-cder-adcom",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_003",
                "CRLTX",
                9100016,
                "2834",
                "PDUFA_CRL",
                "NCT09990002",
                "PHASE3",
                "CLINICAL_HOLD",
                "2026-09-25T12:00:00Z",
                _iso_ns("2026-09-10T12:00:00Z"),
                2,
                10,
                32.0,
                "Complete Response Letter and clinical hold",
                "openfda-cder-notices",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_004",
                "SPLTX",
                9100017,
                "2834",
                "ADCOM",
                "NCT09990003",
                "PHASE3",
                "ACTIVE_REVIEW",
                "2026-10-02T17:00:00Z",
                _iso_ns("2026-09-12T12:00:00Z"),
                6,
                6,
                55.0,
                "Split 6-6 AdCom panel vote",
                "openfda-cder-adcom",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_005",
                "TERMX",
                9100018,
                "2834",
                "TRIAL_READOUT",
                "NCT09990004",
                "PHASE3",
                "TERMINATED",
                "2026-09-30T12:00:00Z",
                _iso_ns("2026-09-18T12:00:00Z"),
                0,
                0,
                18.0,
                "Phase 3 pivotal trial terminated due to futility",
                "clinicaltrials-gov-v2",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_006",
                "RESCH",
                9100019,
                "2834",
                "PDUFA",
                "NCT09990005",
                "PHASE3",
                "ACTIVE_REVIEW",
                "2026-10-08T20:00:00Z",
                _iso_ns("2026-09-01T12:00:00Z"),
                0,
                0,
                76.0,
                "Initial PDUFA target action date",
                "openfda-pdufa-calendar",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_006",
                "RESCH",
                9100019,
                "2834",
                "PDUFA",
                "NCT09990005",
                "PHASE3",
                "EXTENDED",
                "2027-01-08T20:00:00Z",
                _iso_ns("2026-10-05T12:00:00Z"),
                0,
                0,
                65.0,
                "Rescheduled PDUFA target action date",
                "openfda-pdufa-calendar",
                "CC0-1.0",
            ),
        ],
        schema={
            "event_id": pl.String,
            "symbol": pl.String,
            "cik": pl.Int64,
            "sic": pl.String,
            "event_type": pl.String,
            "trial_id": pl.String,
            "phase": pl.String,
            "status": pl.String,
            "target_date_utc": pl.String,
            "known_at_ns": pl.Int64,
            "adcom_vote_yes": pl.Int64,
            "adcom_vote_no": pl.Int64,
            "ep_rubric_base": pl.Float64,
            "headline": pl.String,
            "citation_source": pl.String,
            "spdx_license": pl.String,
        },
        orient="row",
    )
    fda_catalysts_path = root / "fda_catalysts.parquet"
    fda_df.write_parquet(fda_catalysts_path)

    alfred_df = pl.DataFrame(
        [
            ("CPIAUCSL", date(2026, 8, 1), date(2026, 9, 15), 320.4),
            ("CPIAUCSL", date(2026, 9, 1), date(2026, 10, 13), 321.5),
            ("CPIAUCSL", date(2026, 9, 1), date(2026, 10, 20), 322.1),
            ("T10Y2Y", date(2026, 8, 1), date(2026, 8, 5), 0.15),
            ("T10Y2Y", date(2026, 9, 1), date(2026, 9, 5), 0.35),
            ("BAMLH0A0HYM2", date(2026, 9, 1), date(2026, 9, 5), 3.40),
            ("BAMLH0A0HYM2", date(2026, 10, 1), date(2026, 10, 5), 3.75),
        ],
        schema={
            "series_id": pl.String,
            "observation_date": pl.Date,
            "vintage_date": pl.Date,
            "value": pl.Float64,
        },
        orient="row",
    )
    alfred_path = root / "alfred_macro_vintages.parquet"
    alfred_df.write_parquet(alfred_path)

    inc_df = pl.DataFrame(
        [
            (
                "EVT_MACRO_FOMC",
                None,
                "MACRO",
                "MACRO_INCENTIVE",
                "FOMC_RATE_DECISION",
                "FOMC Rate Decision",
                "2026-09-16T18:00:00Z",
                _iso_ns("2026-01-05T12:00:00Z"),
                "TWO_SIDED_VOL",
                92.0,
                True,
                "federal-reserve-fomc-calendar",
                "CC0-1.0",
            ),
            (
                "EVT_MACRO_OPEX",
                None,
                "MACRO",
                "MACRO_INCENTIVE",
                "QUARTERLY_OPEX",
                "XNYS Quarterly OPEX",
                "2026-09-18T20:00:00Z",
                _iso_ns("2026-01-05T12:00:00Z"),
                "TWO_SIDED_VOL",
                75.0,
                False,
                "exchange-calendars-xnys",
                "Apache-2.0",
            ),
            (
                "EVT_MACRO_CPI",
                None,
                "MACRO",
                "MACRO_INCENTIVE",
                "BLS_CPI_RELEASE",
                "BLS CPI Release",
                "2026-10-13T12:30:00Z",
                _iso_ns("2026-01-10T12:00:00Z"),
                "TWO_SIDED_VOL",
                90.0,
                True,
                "alfred-bls-cpi",
                "CC0-1.0",
            ),
            (
                "EVT_NONMKT_TARIFF",
                "IMPT",
                "RETAIL_IMPORTS",
                "NON_MARKET_INCENTIVE",
                "FEDERAL_REGISTER_TARIFF",
                "Section 301 Final Tariff Rule",
                "2026-10-05T12:00:00Z",
                _iso_ns("2026-10-02T12:00:00Z"),
                "SHORT",
                84.0,
                False,
                "federal-register-api",
                "CC0-1.0",
            ),
            (
                "EVT_NONMKT_CHIPS",
                "CHPS",
                "SEMICONDUCTORS",
                "NON_MARKET_INCENTIVE",
                "USASPENDING_GRANT",
                "USASpending CHIPS Grant",
                "2026-10-07T13:00:00Z",
                _iso_ns("2026-10-04T12:00:00Z"),
                "LONG",
                88.0,
                False,
                "usaspending-gov-api",
                "CC0-1.0",
            ),
            (
                "EVT_NONMKT_SECTOR_ONLY",
                None,
                "SEMICONDUCTORS",
                "NON_MARKET_INCENTIVE",
                "EXPORT_RULE",
                "Sector Semiconductor Subsidy",
                "2026-10-08T12:00:00Z",
                _iso_ns("2026-10-04T15:00:00Z"),
                "LONG",
                70.0,
                False,
                "federal-register-api",
                "CC0-1.0",
            ),
            (
                "EVT_TRAP_BAD_SPDX",
                "NVDA",
                "SEMICONDUCTORS",
                "NON_MARKET_INCENTIVE",
                "VENDOR_FEED",
                "Non-OSI Trap",
                "2026-10-10T12:00:00Z",
                _iso_ns("2026-10-01T12:00:00Z"),
                "LONG",
                65.0,
                False,
                "non-osi-vendor",
                "BSL-1.1",
            ),
        ],
        schema={
            "event_id": pl.String,
            "symbol": pl.String,
            "sector": pl.String,
            "category": pl.String,
            "sub_type": pl.String,
            "title": pl.String,
            "scheduled_date_utc": pl.String,
            "known_at_ns": pl.Int64,
            "direction": pl.String,
            "impact_score": pl.Float64,
            "binary_risk_flag": pl.Boolean,
            "citation_source": pl.String,
            "spdx_license": pl.String,
        },
        orient="row",
    )
    inc_path = root / "incentive_calendar.parquet"
    inc_df.write_parquet(inc_path)

    pm_path = root / "polymarket_odds.json"
    pm_path.write_text(
        json.dumps(
            [
                {
                    "market_id": "PM_FOMC_CUT",
                    "event_id": "EVT_MACRO_FOMC",
                    "probability": 0.78,
                    "volume_usd": 1_250_000.0,
                    "known_at_ns": _iso_ns("2026-09-15T18:00:00Z"),
                    "source_repo": "BrainDAO/mcp-polymarket",
                    "spdx_license": "MIT",
                },
                {
                    "market_id": "PM_LOOKAHEAD",
                    "event_id": "EVT_MACRO_CPI",
                    "probability": 0.91,
                    "volume_usd": 500_000.0,
                    "known_at_ns": _iso_ns("2026-10-14T20:00:05Z"),
                    "source_repo": "BrainDAO/mcp-polymarket",
                    "spdx_license": "MIT",
                },
                {
                    "market_id": "PM_ZERO_VOL",
                    "event_id": "EVT_FDA_001",
                    "probability": 0.99,
                    "volume_usd": 0.0,
                    "known_at_ns": _iso_ns("2026-10-01T12:00:00Z"),
                    "source_repo": "BrainDAO/mcp-polymarket",
                    "spdx_license": "MIT",
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "sec_symbols": sec_symbols_path,
        "sec_filings": sec_filings_path,
        "ipo_events": ipo_events_path,
        "fda_catalysts": fda_catalysts_path,
        "alfred": alfred_path,
        "incentive_calendar": inc_path,
        "polymarket_odds": pm_path,
    }


def test_catalyst_feeds_zero_raw_http_socket_or_banned_imports() -> None:
    src_text = (REPO_ROOT / "src" / "tier0_sota" / "catalyst_feeds.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    forbidden = {
        "requests",
        "httpx",
        "aiohttp",
        "urllib",
        "http",
        "socket",
        "websockets",
        "yfinance",
        "pandas",
        "dspy",
        "inspect_ai",
        "mcp",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & forbidden), (
        f"Forbidden imports in catalyst_feeds.py: {imported & forbidden}"
    )
    assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert not assert_nodes, (
        f"catalyst_feeds.py must stay python -O safe with zero assert statements: {assert_nodes}"
    )


def test_ipo_sec_fda_macro_nonmarket_polymarket_pit_feeds(tmp_path: Path) -> None:
    paths = _build_m2_fixture_dir(tmp_path / "lake")

    # 1. IPO schedule: debut, 180d lockup, holiday roll, RW withdrawal, S-1/A dedup
    ipo_events = feeds.load_ipo_schedule(
        ipo_events_path=paths["ipo_events"],
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    assert all(e.symbol not in {"WITHD", "POSTW"} for e in ipo_events)
    holix_lockup = [e for e in ipo_events if e.symbol == "HOLIX" and "LOCKUP" in e.sub_type]
    assert len(holix_lockup) == 1
    assert holix_lockup[0].scheduled_date_utc.date() == date(2026, 10, 5)
    assert holix_lockup[0].direction == cat.CatalystDirection.SHORT
    assert len([e.event_id for e in ipo_events]) == len({e.event_id for e in ipo_events})

    with pytest.raises(FileNotFoundError):
        feeds.load_ipo_schedule(
            ipo_events_path=tmp_path / "missing_ipo.parquet",
            sec_filings_path=tmp_path / "missing_sec.parquet",
            as_of_ns=AS_OF_OCT14_NS,
            allow_network=False,
        )

    # 2. Expanded SEC schedule + periodic windows
    sec_events = feeds.load_sec_catalyst_schedule(
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    sec_syms = {e.symbol for e in sec_events}
    assert {"NVDA", "ACME", "DELT", "DILU", "BIOT"} <= sec_syms
    assert not ({"NM901", "LOOKA", "BADTS", "POSTW"} & sec_syms)
    assert any(e.symbol == "ACME" and e.direction == cat.CatalystDirection.LONG for e in sec_events)
    assert any(
        e.symbol == "DELT" and e.direction == cat.CatalystDirection.SHORT for e in sec_events
    )

    windows = feeds.project_periodic_sec_windows(
        sec_symbols_path=paths["sec_symbols"],
        sec_filings_path=paths["sec_filings"],
        as_of_ns=AS_OF_OCT14_NS,
    )
    nvda_win = [w for w in windows if w.symbol == "NVDA"]
    delt_win = [w for w in windows if w.symbol == "DELT"]
    assert len(nvda_win) == 2 and len(delt_win) == 2
    assert nvda_win[0].metadata["filer_tier"] == "LARGE_ACCELERATED"
    assert delt_win[0].metadata["filer_tier"] == "NON_ACCELERATED"

    # 3. FDA schedule: FDA_EP >= 80, CRL < 50 SHORT, 6-6 split, TERMINATED, RESCH PIT
    fda_t0 = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=paths["fda_catalysts"],
        as_of_ns=_iso_ns("2026-09-20T12:00:00Z"),
        allow_network=False,
    )
    resch_t0 = [e for e in fda_t0 if e.symbol == "RESCH"]
    assert len(resch_t0) == 1 and resch_t0[0].scheduled_date_utc.date() == date(2026, 10, 8)

    fda_t1 = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=paths["fda_catalysts"],
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    by_sym_fda = {e.symbol: e for e in fda_t1}
    assert by_sym_fda["BIOT"].impact_score >= Decimal("80")
    assert by_sym_fda["BIOT"].metadata["ep_type"] == "FDA_EP"
    assert by_sym_fda["CRLTX"].direction == cat.CatalystDirection.SHORT
    assert by_sym_fda["CRLTX"].impact_score < Decimal("50")
    assert by_sym_fda["SPLTX"].direction == cat.CatalystDirection.TWO_SIDED_VOL
    assert by_sym_fda["TERMX"].direction == cat.CatalystDirection.SHORT
    assert by_sym_fda["RESCH"].scheduled_date_utc.date() == date(2027, 1, 8)

    # 4. Macro + June 2026 Juneteenth OPEX holiday roll + Non-market + SPDX + Polymarket
    macro_events = feeds.load_macro_incentive_schedule(
        incentive_calendar_path=paths["incentive_calendar"],
        alfred_vintages_path=paths["alfred"],
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    macro_ids = {e.event_id for e in macro_events}
    assert {"EVT_MACRO_FOMC", "EVT_MACRO_OPEX", "EVT_MACRO_CPI"} <= macro_ids
    assert "EVT_MACRO_QUAD_OPEX_2026-06-18" in macro_ids
    xnys = xcals.get_calendar("XNYS")
    assert not xnys.is_session("2026-06-19")
    assert xnys.is_session("2026-06-18")

    nonmkt_events = feeds.load_non_market_incentive_schedule(
        incentive_calendar_path=paths["incentive_calendar"],
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    assert all(e.event_id != "EVT_TRAP_BAD_SPDX" for e in nonmkt_events)
    assert {e.event_id for e in nonmkt_events} == {
        "EVT_NONMKT_TARIFF",
        "EVT_NONMKT_CHIPS",
        "EVT_NONMKT_SECTOR_ONLY",
    }

    pm_odds = feeds.load_polymarket_pit_odds(
        polymarket_odds_path=paths["polymarket_odds"],
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    assert [r["market_id"] for r in pm_odds] == ["PM_FOMC_CUT"]


def test_unified_schedule_builder_and_duckdb_persistence(tmp_path: Path) -> None:
    paths = _build_m2_fixture_dir(tmp_path / "lake")
    ohlcv = pl.DataFrame(
        [
            ("NVDA", date(2026, 9, 25), 120.0, 121.0, 119.0, 120.0, 5_000_000.0),
            ("NVDA", date(2026, 9, 28), 126.0, 130.0, 125.0, 129.0, 8_000_000.0),
            ("NVDA", date(2026, 10, 5), 129.0, 129.5, 127.0, 127.5, 4_000_000.0),
            ("NVDA", date(2026, 10, 12), 128.0, 132.0, 127.5, 131.5, 7_000_000.0),
        ],
        schema={
            "symbol": pl.String,
            "date": pl.Date,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        },
        orient="row",
    )
    pead_events, pead_meta = feeds.load_pead_catalyst_schedule(
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        ohlcv_df=ohlcv,
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert pead_meta["price_bar_gap_exclusions"] == []
    assert any(e.symbol == "NVDA" and e.sub_type == "PEAD_BREAKOUT" for e in pead_events)

    # Bad bar triggers fail-closed PriceBarGap exclusion
    bad_ohlcv = pl.DataFrame(
        [
            ("NVDA", date(2026, 10, 2), 120.0, 121.0, 119.0, -1.0, 5_000_000.0),
            ("NVDA", date(2026, 10, 5), 126.0, 130.0, 125.0, 129.0, 8_000_000.0),
        ],
        schema=ohlcv.schema,
        orient="row",
    )
    bad_pead, bad_meta = feeds.load_pead_catalyst_schedule(
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        ohlcv_df=bad_ohlcv,
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert bad_pead == []
    assert len(bad_meta["price_bar_gap_exclusions"]) >= 1

    schedule = feeds.load_unified_catalyst_schedule(
        as_of_ns=AS_OF_OCT14_NS,
        ipo_events_path=paths["ipo_events"],
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        fda_catalysts_path=paths["fda_catalysts"],
        incentive_calendar_path=paths["incentive_calendar"],
        alfred_vintages_path=paths["alfred"],
        prewall_enforced=True,
    )
    assert set(schedule.category_counts) == {c.value for c in cat.CatalystCategory}

    db_path = tmp_path / "catalyst_store.duckdb"
    receipt = cat.persist_catalyst_schedule_duckdb(schedule, db_path)
    assert receipt["sqlglot_ok"] is True
    assert receipt["events_count"] == len(schedule.events)

    queried = feeds.query_catalyst_schedule_duckdb(
        db_path,
        "SELECT event_id, symbol, category FROM catalyst_events ORDER BY scheduled_date_utc ASC",
    )
    assert queried.height == len(schedule.events)

    with pytest.raises(ValueError, match="sqlglot"):
        feeds.query_catalyst_schedule_duckdb(
            db_path,
            "SELECT * FROM catalyst_events WHERE scheduled_date_utc <= NOW()",
        )
    with pytest.raises(ValueError, match="sqlglot"):
        feeds.query_catalyst_schedule_duckdb(db_path, "DROP TABLE catalyst_events")


def test_factor_synthesis_sector_scoping_and_spdx_firewall(tmp_path: Path) -> None:
    paths = _build_m2_fixture_dir(tmp_path / "lake")
    nonmkt = feeds.load_non_market_incentive_schedule(
        incentive_calendar_path=paths["incentive_calendar"],
        as_of_ns=AS_OF_OCT14_NS,
    )
    fda = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=paths["fda_catalysts"],
        as_of_ns=AS_OF_OCT14_NS,
    )
    f_impt = cat.synthesize_preplanned_catalyst_factor(
        symbol="IMPT",
        sector="RETAIL_IMPORTS",
        events=nonmkt,
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert "EVT_NONMKT_SECTOR_ONLY" not in f_impt.active_event_ids
    assert f_impt.net_directional_bias < Decimal("0")

    f_chps = cat.synthesize_preplanned_catalyst_factor(
        symbol="CHPS",
        sector="SEMICONDUCTORS",
        events=nonmkt,
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert "EVT_NONMKT_SECTOR_ONLY" in f_chps.active_event_ids
    assert f_chps.net_directional_bias > Decimal("0")

    f_spltx = cat.synthesize_preplanned_catalyst_factor(
        symbol="SPLTX",
        events=fda,
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert f_spltx.binary_event_haircut > Decimal("0")
    assert f_spltx.auto_leverage_multiplier_cap <= Decimal("1.00")

    with pytest.raises(ValidationError):
        cat.UpstreamCitationV1(
            citation_id="cit_yf",
            source_name="yf",
            source_repo_or_api="yfinance",
            source_url="https://example.invalid/yf",
            spdx_license="MIT",
            pinned_ref_or_version="0.2.0",
            retrieved_at_utc=datetime(2026, 10, 14, 12, 0, tzinfo=UTC),
        )


def test_discovery_extensions_and_macro_regime_adapter(tmp_path: Path) -> None:
    paths = _build_m2_fixture_dir(tmp_path / "lake")
    expanded = discovery.load_causal_sec_events_pit(
        ["ACME", "DELT", "LOOKA"],
        as_of_utc="2026-10-14T20:00:00Z",
        parquet_dir=tmp_path / "lake",
    )
    assert expanded["by_symbol"]["ACME"]["accepted_filings_count"] >= 4
    assert expanded["by_symbol"]["DELT"]["accepted_filings_count"] == 1
    assert expanded["by_symbol"]["LOOKA"]["accepted_filings_count"] == 0

    macro_cal = discovery.load_causal_macro_calendar_vintages(
        cutoff_date="2026-10-15",
        snapshot_path=paths["alfred"],
    )
    assert "2026-06-18" in macro_cal["xnys_quad_opex_dates"]
    assert "2026-06-19" not in macro_cal["xnys_quad_opex_dates"]

    ratios = pl.DataFrame(
        {
            "rsp_spy": [1.00 + i * 0.01 for i in range(14)],
            "hyg_lqd": [0.75 + i * 0.005 for i in range(14)],
            "iwm_spy": [0.40 + i * 0.006 for i in range(14)],
            "spy_tlt": [4.00 + i * 0.03 for i in range(14)],
            "xly_xlp": [2.20 + i * 0.02 for i in range(14)],
        }
    )
    regime = feeds.compute_macro_regime_transition_from_parquet(
        ratios_df=ratios,
        alfred_vintages_path=paths["alfred"],
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert regime["current_regime"] in {
        "broadening",
        "concentration",
        "contraction",
        "inflationary",
        "transitional",
    }
    assert 0.0 <= regime["composite_score"] <= 100.0


def test_dagster_catalyst_schedule_asset_and_provenance_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")

    # 1. Offline empty materialization
    empty_rep = definitions.catalyst_schedule_asset()
    assert isinstance(empty_rep, dict)
    assert empty_rep["status"] == "offline_empty"
    assert empty_rep["paper_only"] is True
    assert empty_rep["live_execution_enabled"] is False
    assert empty_rep["risk_kernel_sha256_match"] is True

    # 2. Populated prewall-lake materialization
    pub_dir = tmp_path / "prewall-lake" / "public-tables"
    _build_m2_fixture_dir(pub_dir)
    full_rep = definitions.catalyst_schedule_asset()
    assert isinstance(full_rep, dict)
    assert full_rep["status"] == "loaded"
    assert int(str(full_rep["events_count"])) > 0

    finos_doc = json.loads(
        (tmp_path / "manifests" / "finos_catalyst_schedule.json").read_text("utf-8")
    )
    assert finos_doc["schema_version"] == "tier0.finos-catalyst-schedule.v1"
    assert set(finos_doc["category_counts"]) == {c.value for c in cat.CatalystCategory}
    marker_times = [m["time"] for m in finos_doc["lwc_markers"]]
    assert marker_times == sorted(marker_times)
    assert len(marker_times) == len(set(marker_times))
    assert all(isinstance(t, int) and 0 < t <= 10_000_000_000 for t in marker_times)

    # 3. Provenance with DuckLakeSnapshotLedger fallback
    sched = feeds.load_unified_catalyst_schedule(
        as_of_ns=AS_OF_OCT14_NS,
        ipo_events_path=pub_dir / "ipo_events.parquet",
        sec_filings_path=pub_dir / "sec_filings.parquet",
        sec_symbols_path=pub_dir / "sec_symbols.parquet",
        fda_catalysts_path=pub_dir / "fda_catalysts.parquet",
        incentive_calendar_path=pub_dir / "incentive_calendar.parquet",
        alfred_vintages_path=pub_dir / "alfred_macro_vintages.parquet",
    )
    prov_rep = provenance.record_catalyst_schedule_provenance(
        sched,
        manifests_dir=tmp_path / "manifests2",
        ledger_dir=tmp_path / "ledger",
    )
    assert prov_rep["schema_version"] == provenance.CATALYST_PROVENANCE_SCHEMA
    assert prov_rep["ducklake_snapshot"]["snapshot_version"] >= 1


@given(
    impact=st.decimals(
        min_value="0", max_value="100", places=2, allow_nan=False, allow_infinity=False
    ),
    direction=st.sampled_from(list(cat.CatalystDirection)),
    binary=st.booleans(),
)
@settings(max_examples=40)
def test_hypothesis_synthesize_factor_bounds(
    impact: Decimal,
    direction: cat.CatalystDirection,
    binary: bool,
) -> None:
    cit = cat.UpstreamCitationV1(
        citation_id="cit-hyp",
        source_name="edgartools",
        source_repo_or_api="dgunning/edgartools",
        source_url="https://example.invalid/edgar",
        spdx_license="MIT",
        pinned_ref_or_version="6.4.0",
        retrieved_at_utc=datetime(2026, 10, 14, 12, 0, tzinfo=UTC),
    )
    ev = cat.CatalystEventV1(
        event_id="EVT_HYP_1",
        symbol="NVDA",
        sector="SEMICONDUCTORS",
        category=cat.CatalystCategory.SEC_FILING,
        sub_type="8-K",
        title="Hypothesis Event",
        scheduled_date_utc=datetime(2026, 10, 14, 14, 0, tzinfo=UTC),
        known_at_ns=AS_OF_OCT14_NS - 1_000_000,
        event_window_start_utc=datetime(2026, 10, 14, 13, 0, tzinfo=UTC),
        event_window_end_utc=datetime(2026, 10, 14, 18, 0, tzinfo=UTC),
        direction=direction,
        impact_score=impact,
        binary_risk_flag=binary,
        citation=cit,
    )
    fac = cat.synthesize_preplanned_catalyst_factor(
        symbol="NVDA",
        events=[ev],
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert Decimal("0.25") <= fac.auto_leverage_multiplier_cap <= Decimal("2.00")
    assert Decimal("0.50") <= fac.trailing_tightness_mult <= Decimal("1.50")
    assert Decimal("-1") <= fac.net_directional_bias <= Decimal("1")


def test_cross_asof_and_heterogeneous_spdx_citation_merge(tmp_path: Path) -> None:
    paths = _build_m2_fixture_dir(tmp_path / "lake")
    t0_ns = _iso_ns("2026-10-14T20:00:00Z")
    t1_ns = _iso_ns("2026-10-15T20:00:00Z")

    # Cross-as_of SEC + IPO + PEAD + Alpaca merge must not collide on citation_id
    sec_t0 = feeds.load_sec_catalyst_schedule(
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=t0_ns,
        allow_network=False,
    )
    ipo_t1 = feeds.load_ipo_schedule(
        ipo_events_path=paths["ipo_events"],
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=t1_ns,
        allow_network=False,
    )

    # Multi-SPDX FDA rows sharing citation_source at identical as_of_ns must not collide
    multi_spdx_fda_path = tmp_path / "fda_multi_spdx.parquet"
    pl.DataFrame(
        [
            (
                "EVT_F1",
                "BIOT",
                9100011,
                "2834",
                "PDUFA",
                "NCT09990011",
                "PHASE3",
                "ACTIVE_REVIEW",
                "2026-10-10T17:00:00Z",
                _iso_ns("2026-09-01T12:00:00Z"),
                0,
                0,
                82.0,
                "PDUFA CC0 snapshot",
                "openfda-cder-adcom",
                "CC0-1.0",
            ),
            (
                "EVT_F2",
                "SPLTX",
                9100017,
                "2834",
                "PDUFA",
                "NCT09990012",
                "PHASE3",
                "ACTIVE_REVIEW",
                "2026-10-11T17:00:00Z",
                _iso_ns("2026-09-02T12:00:00Z"),
                0,
                0,
                84.0,
                "PDUFA MIT snapshot",
                "openfda-cder-adcom",
                "MIT",
            ),
        ],
        schema={
            "event_id": pl.String,
            "symbol": pl.String,
            "cik": pl.Int64,
            "sic": pl.String,
            "event_type": pl.String,
            "trial_id": pl.String,
            "phase": pl.String,
            "status": pl.String,
            "target_date_utc": pl.String,
            "known_at_ns": pl.Int64,
            "adcom_vote_yes": pl.Int64,
            "adcom_vote_no": pl.Int64,
            "ep_rubric_base": pl.Float64,
            "headline": pl.String,
            "citation_source": pl.String,
            "spdx_license": pl.String,
        },
        orient="row",
    ).write_parquet(multi_spdx_fda_path)

    fda_t0 = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=multi_spdx_fda_path,
        as_of_ns=t0_ns,
        allow_network=False,
    )
    fda_t1 = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=multi_spdx_fda_path,
        as_of_ns=t1_ns,
        allow_network=False,
    )
    # Rename t1 event_ids so both t0 and t1 FDA events merge into one schedule
    fda_t1_distinct = [ev.model_copy(update={"event_id": f"{ev.event_id}_T1"}) for ev in fda_t1]

    alpaca_path = tmp_path / "alpaca_inc.json"
    alpaca_path.write_text(
        json.dumps(
            [
                {
                    "event_id": "EVT_ALP_0",
                    "symbol": "NVDA",
                    "scheduled_date_utc": "2026-10-14T14:00:00Z",
                    "known_at_ns": _iso_ns("2026-10-14T14:00:00Z"),
                    "impact_score": 0.0,
                    "direction": "NEUTRAL",
                }
            ]
        ),
        encoding="utf-8",
    )
    alp_t0 = feeds.load_alpaca_corporate_incentives(
        offline_records_path=alpaca_path,
        as_of_ns=t0_ns,
        allow_network=False,
    )
    alp_t1 = [
        ev.model_copy(update={"event_id": f"{ev.event_id}_T1"})
        for ev in feeds.load_alpaca_corporate_incentives(
            offline_records_path=alpaca_path,
            as_of_ns=t1_ns,
            allow_network=False,
        )
    ]

    merged = cat.build_catalyst_schedule(
        events=[*sec_t0, *ipo_t1, *fda_t0, *fda_t1_distinct, *alp_t0, *alp_t1],
        as_of_ns=t1_ns,
        prewall_enforced=True,
    )
    assert len(merged.citations) >= 7
    assert alp_t0[0].impact_score == Decimal("0.00")


def test_falsy_zero_preservation_across_feeds(tmp_path: Path) -> None:
    # 1. Polymarket probability=0.0 must be preserved (not turned into -1.0 and dropped)
    pm_path = tmp_path / "pm_zero.json"
    pm_path.write_text(
        json.dumps(
            [
                {
                    "market_id": "PM_PROB_ZERO",
                    "event_id": "E_ZERO",
                    "probability": 0.0,
                    "volume_usd": 100_000.0,
                    "known_at_ns": AS_OF_OCT14_NS - 10,
                    "source_repo": "BrainDAO/mcp-polymarket",
                    "spdx_license": "MIT",
                },
                {
                    "market_id": "PM_PROB_MISSING",
                    "event_id": "E_MISS",
                    "probability": None,
                    "volume_usd": 100_000.0,
                    "known_at_ns": AS_OF_OCT14_NS - 10,
                    "source_repo": "BrainDAO/mcp-polymarket",
                    "spdx_license": "MIT",
                },
                {
                    "market_id": "PM_VOL_ZERO",
                    "event_id": "E_VOL0",
                    "probability": 0.5,
                    "volume_usd": 0.0,
                    "known_at_ns": AS_OF_OCT14_NS - 10,
                    "source_repo": "BrainDAO/mcp-polymarket",
                    "spdx_license": "MIT",
                },
            ]
        ),
        encoding="utf-8",
    )
    pm_rows = feeds.load_polymarket_pit_odds(
        polymarket_odds_path=pm_path,
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    assert [r["market_id"] for r in pm_rows] == ["PM_PROB_ZERO"]
    assert pm_rows[0]["probability"] == 0.0

    # 2. FDA ep_rubric_base=0.0 must stay 0.0 (not fallback to 75.0)
    fda_zero_path = tmp_path / "fda_zero.parquet"
    pl.DataFrame(
        [
            (
                "EVT_FDA_ZERO",
                "ZEROB",
                9100099,
                "2834",
                "PDUFA",
                "NCT09990099",
                "PHASE3",
                "ACTIVE_REVIEW",
                "2026-10-14T17:00:00Z",
                AS_OF_OCT14_NS - 100,
                0,
                0,
                0.0,
                "Neutral FDA milestone notice",
                "openfda-pdufa-calendar",
                "CC0-1.0",
            )
        ],
        schema={
            "event_id": pl.String,
            "symbol": pl.String,
            "cik": pl.Int64,
            "sic": pl.String,
            "event_type": pl.String,
            "trial_id": pl.String,
            "phase": pl.String,
            "status": pl.String,
            "target_date_utc": pl.String,
            "known_at_ns": pl.Int64,
            "adcom_vote_yes": pl.Int64,
            "adcom_vote_no": pl.Int64,
            "ep_rubric_base": pl.Float64,
            "headline": pl.String,
            "citation_source": pl.String,
            "spdx_license": pl.String,
        },
        orient="row",
    ).write_parquet(fda_zero_path)
    fda_evs = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=fda_zero_path,
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    assert len(fda_evs) == 1
    assert fda_evs[0].impact_score == Decimal("0.00")

    # 3. Macro & Non-Market impact_score=0.0 must stay 0.00
    inc_zero_path = tmp_path / "inc_zero.parquet"
    pl.DataFrame(
        [
            (
                "EVT_MACRO_ZERO",
                None,
                "MACRO",
                "MACRO_INCENTIVE",
                "MINOR_RELEASE",
                "Zero Impact Macro",
                "2026-10-14T14:00:00Z",
                AS_OF_OCT14_NS - 100,
                "NEUTRAL",
                0.0,
                False,
                "alfred-bls-cpi",
                "CC0-1.0",
            ),
            (
                "EVT_NONMKT_ZERO",
                "NVDA",
                "SEMICONDUCTORS",
                "NON_MARKET_INCENTIVE",
                "NOTICE",
                "Zero Impact Policy",
                "2026-10-14T14:00:00Z",
                AS_OF_OCT14_NS - 100,
                "NEUTRAL",
                0.0,
                False,
                "federal-register-api",
                "CC0-1.0",
            ),
        ],
        schema={
            "event_id": pl.String,
            "symbol": pl.String,
            "sector": pl.String,
            "category": pl.String,
            "sub_type": pl.String,
            "title": pl.String,
            "scheduled_date_utc": pl.String,
            "known_at_ns": pl.Int64,
            "direction": pl.String,
            "impact_score": pl.Float64,
            "binary_risk_flag": pl.Boolean,
            "citation_source": pl.String,
            "spdx_license": pl.String,
        },
        orient="row",
    ).write_parquet(inc_zero_path)
    macro_zero = [
        e
        for e in feeds.load_macro_incentive_schedule(
            incentive_calendar_path=inc_zero_path,
            alfred_vintages_path=None,
            as_of_ns=AS_OF_OCT14_NS,
            allow_network=False,
        )
        if e.event_id == "EVT_MACRO_ZERO"
    ]
    nonmkt_zero = feeds.load_non_market_incentive_schedule(
        incentive_calendar_path=inc_zero_path,
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    assert macro_zero[0].impact_score == Decimal("0.00")
    assert nonmkt_zero[0].impact_score == Decimal("0.00")


def test_adverse_underscore_token_matching_and_q4_periodic_window(tmp_path: Path) -> None:
    # 1. Direct EP rubric underscore matching (PDUFA_CRL without standalone CRL in headline)
    ep = feeds.score_stockbee_ep_catalyst(
        catalyst_type="fda_approval",
        headline="FDA NDA action letter issued",
        ep_rubric_base=75.0,
        status="PDUFA_CRL ",
    )
    assert ep["adverse_hit"] is True
    assert ep["composite_score"] < 50.0

    # 2. Full FDA loader with PDUFA_CRL and no standalone CRL in headline
    fda_crl_path = tmp_path / "fda_crl_underscore.parquet"
    pl.DataFrame(
        [
            (
                "EVT_FDA_CRL_SUBTLE",
                "CRLSUB",
                9100088,
                "2834",
                "PDUFA_CRL",
                "NCT09990088",
                "PHASE3",
                "",
                "2026-10-14T17:00:00Z",
                AS_OF_OCT14_NS - 100,
                0,
                0,
                75.0,
                "FDA NDA action letter issued",
                "openfda-cder-notices",
                "CC0-1.0",
            )
        ],
        schema={
            "event_id": pl.String,
            "symbol": pl.String,
            "cik": pl.Int64,
            "sic": pl.String,
            "event_type": pl.String,
            "trial_id": pl.String,
            "phase": pl.String,
            "status": pl.String,
            "target_date_utc": pl.String,
            "known_at_ns": pl.Int64,
            "adcom_vote_yes": pl.Int64,
            "adcom_vote_no": pl.Int64,
            "ep_rubric_base": pl.Float64,
            "headline": pl.String,
            "citation_source": pl.String,
            "spdx_license": pl.String,
        },
        orient="row",
    ).write_parquet(fda_crl_path)
    crl_evs = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=fda_crl_path,
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    assert len(crl_evs) == 1
    assert crl_evs[0].direction == cat.CatalystDirection.SHORT
    assert crl_evs[0].impact_score < Decimal("50")
    assert crl_evs[0].metadata["adverse_deduction_applied"] is True

    # 3. Q4 10-Q projection edge case: as_of_d between Q3 10-Q deadline and Dec 31
    paths = _build_m2_fixture_dir(tmp_path / "lake")
    nov15_ns = _iso_ns("2026-11-15T20:00:00Z")
    nov_wins = feeds.project_periodic_sec_windows(
        sec_symbols_path=paths["sec_symbols"],
        sec_filings_path=paths["sec_filings"],
        as_of_ns=nov15_ns,
        prewall_enforced=False,
        symbols=["NVDA"],
    )
    assert len(nov_wins) == 2
    q_wins = [w for w in nov_wins if w.metadata.get("form") == "10-Q"]
    k_wins = [w for w in nov_wins if w.metadata.get("form") == "10-K"]
    assert len(q_wins) == 1 and len(k_wins) == 1
    # Next 10-Q after Q3 2026 deadline is Q1 2027 (May 2027), never a bogus Feb 2027 Q4 10-Q
    assert q_wins[0].scheduled_date_utc.date() >= date(2027, 5, 1)

    # 4. W51D edgartools==6.4.0 deterministic zero-lookahead toxic-dilution & 8-K guard
    # 4a. Offline Parquet: FIT Oct 1 sees S-3 only (Oct 6 424B5 sealed holdout never opened);
    #     prewall_enforced=False replay at Oct 14 sees both S-3 + 424B5; NVDA OK; LOOKA blocked
    dilu_fit_guard = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="DILU",
        trigger_ts_utc="2026-10-01T16:00:00Z",
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        lookback_days=30,
        prewall_enforced=True,
    )
    assert dilu_fit_guard["risk_tier"] == "SHELF_DILUTION_BLOCK"
    assert dilu_fit_guard["block_chase"] is True
    assert "TOXIC_FORM_424B5" not in dilu_fit_guard["reason_codes"]

    dilu_guard = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="DILU",
        trigger_ts_utc=AS_OF_OCT14_NS,
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        lookback_days=30,
        prewall_enforced=False,
    )
    assert dilu_guard["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert dilu_guard["action"] == "VETO_CHASE_TOXIC_DILUTION"
    assert dilu_guard["block_chase"] is True
    assert dilu_guard["dilution_risk_score"] == Decimal("95.00")
    assert dilu_guard["auto_leverage_cap"] == Decimal("0.25")
    assert "TOXIC_FORM_424B5" in dilu_guard["reason_codes"]

    nvda_guard = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="NVDA",
        trigger_ts_utc="2026-10-01T14:00:00Z",
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        lookback_days=30,
        catalyst_window_days=7,
        prewall_enforced=True,
    )
    assert nvda_guard["risk_tier"] == "CATALYST_CONFIRMED"
    assert nvda_guard["action"] == "ALLOW_IGNITION_CATALYST"
    assert nvda_guard["block_chase"] is False
    assert nvda_guard["catalyst_confirmed"] is True
    assert nvda_guard["auto_leverage_cap"] == Decimal("1.00")
    assert "CATALYST_8K_ITEM_2_02" in nvda_guard["reason_codes"]

    looka_guard = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="LOOKA",
        trigger_ts_utc="2026-10-01T14:00:00Z",
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        prewall_enforced=True,
    )
    assert looka_guard["risk_tier"] == "NO_RECENT_SEC_FILING"
    assert looka_guard["evaluated_filings_count"] == 0

    with pytest.raises(FileNotFoundError):
        feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="DILU",
            trigger_ts_utc="2026-10-01T14:00:00Z",
            sec_filings_path=tmp_path / "missing_sec.parquet",
            sec_symbols_path=paths["sec_symbols"],
            allow_network=False,
        )

    # 4b. Duck-typed edgartools==6.4.0 Filing objects (America/New_York accepted_at, 14-digit SEC
    # header, exact nanosecond boundary vs +1ns lookahead, mixed pump-into-424B5 trap)
    et_tz = ZoneInfo("America/New_York")
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)
    mixed_res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SMCP",
        trigger_ts_utc=trigger_dt,
        filings=[
            SimpleNamespace(
                symbol="SMCP",
                form="8-K",
                items=["Item 2.02", "Item 8.01"],
                accepted_at=datetime(2026, 10, 1, 9, 30, 0, tzinfo=et_tz),  # 13:30Z <= 14:00Z
                accession_number="0001000001-26-000001",
            ),
            SimpleNamespace(
                symbol="SMCP",
                form="424B5",
                accepted_at=trigger_dt,  # exact equality <= trigger_ts_utc included
                accession_number="0001000001-26-000002",
            ),
            {
                "symbol": "SMCP",
                "form": "8-K",
                "items": "8.01",
                "known_at_ns": trigger_ns + 1,  # +1ns lookahead MUST be excluded
            },
            {
                "symbol": "OTHER",
                "form": "424B5",
                "filing_ts_utc": "2026-09-30T12:00:00Z",
            },
            {
                "symbol": "SMCP",
                "form": "S-3",
                "filing_ts_utc": "2026-09-30T12:00:00",  # naive ISO -> unverified
            },
            {
                "symbol": "SMCP",
                "form": "8-K",
                "items": "2.02",
                "filing_date": "2026-10-01",  # same-day date-only -> unverified (no intraday leak)
            },
            {
                "symbol": "SMCP",
                "form": "8-K",
                "items": "2.02",
                "filing_ts_utc": "2026-08-01T12:00:00Z",  # stale > 30d
            },
        ],
        lookback_days=30,
        catalyst_window_days=7,
        prewall_enforced=True,
    )
    assert mixed_res["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert mixed_res["block_chase"] is True
    assert mixed_res["catalyst_confirmed"] is True
    assert mixed_res["mixed_catalyst_and_dilution"] is True
    assert mixed_res["auto_leverage_cap"] == Decimal("0.25")
    assert mixed_res["evaluated_filings_count"] == 2
    assert mixed_res["excluded_lookahead_count"] == 1
    assert mixed_res["excluded_unverified_timestamp_count"] == 2
    assert mixed_res["excluded_stale_count"] == 1
    assert mixed_res["ignored_other_symbol_count"] == 1
    assert "MIXED_CATALYST_OVERRIDDEN_BY_DILUTION" in mixed_res["reason_codes"]

    # 4c. Shelf forms (S-3ASR, F-3, EFFECT), RW matching file_number vs re-filed shelf
    shelf_eff = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SHLF",
        trigger_ts_utc=trigger_dt,
        filings=[
            {"form": "F-3", "filing_ts_utc": "2026-09-20T12:00:00Z", "file_number": "333-11111"},
            {"form": "EFFECT", "filing_ts_utc": "20260928093000", "file_number": "333-11111"},
        ],
        prewall_enforced=True,
    )
    assert shelf_eff["risk_tier"] == "SHELF_DILUTION_BLOCK"
    assert shelf_eff["action"] == "VETO_CHASE_SHELF_OVERHANG"
    assert shelf_eff["block_chase"] is True
    assert shelf_eff["dilution_risk_score"] == Decimal("85.00")

    rw_cleared = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SHLF",
        trigger_ts_utc=trigger_dt,
        filings=[
            {"form": "S-3", "filing_ts_utc": "2026-09-20T12:00:00Z", "file_number": "333-11111"},
            {"form": "RW", "filing_ts_utc": "2026-09-25T12:00:00Z", "file_number": "333-11111"},
        ],
        prewall_enforced=True,
    )
    assert rw_cleared["shelf_withdrawn_after_filing"] is True
    assert rw_cleared["block_chase"] is False
    assert rw_cleared["risk_tier"] == "NEUTRAL_NO_DILUTION"
    assert rw_cleared["reason_codes"] == ["SHELF_WITHDRAWN_BY_RW"]

    refiled_after_rw = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SHLF",
        trigger_ts_utc=trigger_dt,
        filings=[
            {"form": "S-3", "filing_ts_utc": "2026-09-20T12:00:00Z", "file_number": "333-11111"},
            {"form": "RW", "filing_ts_utc": "2026-09-25T12:00:00Z", "file_number": "333-11111"},
            {"form": "S-3ASR", "filing_ts_utc": "2026-09-28T12:00:00Z", "file_number": "333-22222"},
        ],
        prewall_enforced=True,
    )
    assert refiled_after_rw["shelf_withdrawn_after_filing"] is False
    assert refiled_after_rw["block_chase"] is True
    assert refiled_after_rw["reason_codes"] == ["SHELF_FORM_S-3ASR"]

    # 4d. 8-K Item 3.02, dilutive vs commercial Item 1.01, adverse Item 8.01 / 3.01 / 424B4
    pipe_8k = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="PIPE",
        trigger_ts_utc=trigger_dt,
        filings=[{"form": "8-K", "items": "1.01,3.02", "filing_ts_utc": "2026-09-29T12:00:00Z"}],
        prewall_enforced=True,
    )
    assert pipe_8k["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert pipe_8k["block_chase"] is True
    assert pipe_8k["catalyst_confirmed"] is False

    dilutive_101 = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="ATMC",
        trigger_ts_utc=trigger_dt,
        filings=[
            {
                "form": "8-K",
                "items": "1.01",
                "headline": "Company enters $75M at-the-market equity distribution sales agreement",
                "filing_ts_utc": "2026-09-29T12:00:00Z",
            }
        ],
        prewall_enforced=True,
    )
    assert dilutive_101["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert dilutive_101["block_chase"] is True

    clean_101 = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="DEAL",
        trigger_ts_utc=trigger_dt,
        filings=[
            {
                "form": "8-K",
                "items": "1.01",
                "headline": "Multi-year hyperscaler AI interconnect supply contract",
                "filing_date": "2026-09-30",  # prior day date-only -> conservative EOD passes
            }
        ],
        prewall_enforced=True,
    )
    assert clean_101["risk_tier"] == "CATALYST_CONFIRMED"
    assert clean_101["block_chase"] is False
    assert clean_101["catalyst_signal_score"] == Decimal("82.00")

    adverse_801 = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="CRLX",
        trigger_ts_utc=trigger_dt,
        filings=[
            {
                "form": "8-K",
                "items": "8.01",
                "headline": "FDA issues Complete Response Letter and clinical hold",
                "filing_ts_utc": "2026-09-30T12:00:00Z",
            }
        ],
        prewall_enforced=True,
    )
    assert adverse_801["risk_tier"] == "ADVERSE_EVENT_BLOCK"
    assert adverse_801["block_chase"] is True
    assert adverse_801["catalyst_confirmed"] is False

    offering_424b4 = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SECN",
        trigger_ts_utc=trigger_dt,
        filings=[
            {"form": "424B4", "filing_ts_utc": "2026-09-28T12:00:00Z", "file_number": "333-55555"},
            {"form": "RW", "filing_ts_utc": "2026-09-30T12:00:00Z", "file_number": "333-55555"},
        ],
        prewall_enforced=True,
    )
    assert offering_424b4["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert offering_424b4["block_chase"] is True

    # 4e. Live RTH (prewall_enforced=False) works post-wall while prewall_enforced=True blocks it
    jbl_live = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="JBL",
        trigger_ts_utc="2026-12-17T16:45:00Z",
        filings=[
            {
                "symbol": "JBL",
                "form": "8-K",
                "items": "2.02,8.01,9.01",
                "filing_ts_utc": "2026-12-16T12:30:00Z",
            }
        ],
        prewall_enforced=False,
    )
    assert jbl_live["risk_tier"] == "CATALYST_CONFIRMED"
    assert jbl_live["catalyst_signal_score"] == Decimal("92.00")
    assert jbl_live["block_chase"] is False

    # 4f. Fail-closed validation (prewall violation, naive trigger, bool args, missing identity)
    with pytest.raises(ValueError, match="pre-wall|wall|2026-10-15"):
        feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="JBL",
            trigger_ts_utc="2026-12-17T16:45:00Z",
            filings=[],
            prewall_enforced=True,
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="NVDA",
            trigger_ts_utc=datetime(2026, 10, 14, 14, 0, 0),
            filings=[],
        )
    with pytest.raises(ValueError, match="lookback_days"):
        feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="NVDA",
            trigger_ts_utc=trigger_dt,
            filings=[],
            lookback_days=True,
        )
    with pytest.raises(TypeError, match="filings must be a Sequence"):
        feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="NVDA",
            trigger_ts_utc=trigger_dt,
            filings="not-a-sequence",
        )
    with pytest.MonkeyPatch().context() as mp:
        mp.delenv("EDGAR_IDENTITY", raising=False)
        with pytest.raises(ValueError, match="EDGAR_IDENTITY"):
            feeds.classify_edgar_dilution_and_catalyst_risk(
                symbol="NVDA",
                trigger_ts_utc=trigger_dt,
                filings=None,
                allow_network=True,
                edgar_identity="",
            )

    # 4g. Parquet loader now retains F-3 & 8-K Item 3.02 as SHORT (fixes prior blind spot)
    extra_filings = tmp_path / "extra_sec_f3_302.parquet"
    pl.DataFrame(
        [
            (9100004, "2026-10-11", "2026-10-11T15:00:00Z", "F-3", ""),
            (9100004, "2026-10-12", "2026-10-12T15:00:00Z", "8-K", "1.01,3.02"),
        ],
        schema={
            "cik": pl.Int64,
            "filed": pl.String,
            "accepted": pl.String,
            "form": pl.String,
            "items": pl.String,
        },
        orient="row",
    ).write_parquet(extra_filings)
    extra_evs = feeds.load_sec_catalyst_schedule(
        sec_filings_path=extra_filings,
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=AS_OF_OCT14_NS,
        allow_network=False,
    )
    assert len(extra_evs) == 2
    assert all(ev.direction == cat.CatalystDirection.SHORT for ev in extra_evs)

    # 4h. R2 P0-1: exact integer _dt_to_ns prevents float64 rounding (+10ns future MUST fail PIT!)
    dt_micro = datetime(2026, 10, 1, 14, 0, 0, 1, tzinfo=UTC)
    exact_ns = feeds._dt_to_ns(dt_micro)
    sub_ns_future = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="NANO",
        trigger_ts_utc=dt_micro,
        filings=[{"symbol": "NANO", "form": "8-K", "items": "2.02", "known_at_ns": exact_ns + 10}],
        prewall_enforced=True,
    )
    assert sub_ns_future["evaluated_filings_count"] == 0
    assert sub_ns_future["excluded_lookahead_count"] == 1
    assert sub_ns_future["catalyst_confirmed"] is False
    sub_ns_exact = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="NANO",
        trigger_ts_utc=dt_micro,
        filings=[{"symbol": "NANO", "form": "8-K", "items": "2.02", "known_at_ns": exact_ns}],
        prewall_enforced=True,
    )
    assert sub_ns_exact["evaluated_filings_count"] == 1
    assert sub_ns_exact["catalyst_confirmed"] is True

    # 4i. R2 P0-2: offline Parquet preserves BOTH same-day 8-K 3.02 + later 8-K 8.01 (no collapse!)
    same_day_filings = tmp_path / "same_day_8k_302_and_801.parquet"
    pl.DataFrame(
        [
            (9100004, "2026-10-01", "2026-10-01T12:00:00Z", "8-K", "3.02"),
            (9100004, "2026-10-01", "2026-10-01T13:00:00Z", "8-K", "8.01"),
        ],
        schema={
            "cik": pl.Int64,
            "filed": pl.String,
            "accepted": pl.String,
            "form": pl.String,
            "items": pl.String,
        },
        orient="row",
    ).write_parquet(same_day_filings)
    same_day_res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="DILU",
        trigger_ts_utc="2026-10-01T14:00:00Z",
        sec_filings_path=same_day_filings,
        sec_symbols_path=paths["sec_symbols"],
        prewall_enforced=True,
    )
    assert same_day_res["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert same_day_res["block_chase"] is True
    assert same_day_res["auto_leverage_cap"] == Decimal("0.25")
    assert same_day_res["evaluated_filings_count"] == 2
    assert same_day_res["mixed_catalyst_and_dilution"] is True

    badts_res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="BADTS",
        trigger_ts_utc=AS_OF_OCT14_NS,
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        prewall_enforced=False,
    )
    assert badts_res["evaluated_filings_count"] == 0
    assert badts_res["excluded_unverified_timestamp_count"] == 1

    # 4j. R2 P1-1: dilutive & adverse text checked across ALL 8-K items (2.02, 7.01, etc.)
    dil_202 = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="PUMP",
        trigger_ts_utc=trigger_dt,
        filings=[
            {
                "form": "8-K",
                "items": "2.02",
                "headline": (
                    "Reports Q3 Results and Announces $50M Registered Direct "
                    "At-The-Market Offering and Warrant Inducement"
                ),
                "filing_ts_utc": "2026-09-30T12:00:00Z",
            }
        ],
        prewall_enforced=True,
    )
    assert dil_202["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert dil_202["block_chase"] is True
    assert dil_202["auto_leverage_cap"] == Decimal("0.25")
    assert dil_202["catalyst_confirmed"] is False

    dil_701 = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="PUMP",
        trigger_ts_utc=trigger_dt,
        filings=[
            {
                "form": "8-K",
                "items": "7.01",
                "headline": "At-The-Market Equity Distribution Offering and PIPE Financing",
                "filing_ts_utc": "2026-09-30T12:00:00Z",
            }
        ],
        prewall_enforced=True,
    )
    assert dil_701["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert dil_701["block_chase"] is True
    assert dil_701["auto_leverage_cap"] == Decimal("0.25")

    adv_701 = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="BIOT",
        trigger_ts_utc=trigger_dt,
        filings=[
            {
                "form": "8-K",
                "items": "7.01",
                "headline": "FDA issues Complete Response Letter and clinical hold",
                "filing_ts_utc": "2026-09-30T12:00:00Z",
            }
        ],
        prewall_enforced=True,
    )
    assert adv_701["risk_tier"] == "ADVERSE_EVENT_BLOCK"
    assert adv_701["block_chase"] is True
    assert adv_701["auto_leverage_cap"] == Decimal("0.25")

    # 4k. R2 P1-2 + P2: edgartools EightK (_filing unwrap) preserves exact acceptance & accession,
    # and stale filings skip accepted_at network fetches when allow_network=True
    from edgar.entity.filings import EntityFiling

    backing_ef = EntityFiling(
        cik=898293,
        company="JABIL INC",
        form="8-K",
        filing_date="2026-12-16",
        report_date="2026-12-16",
        reported_acceptance_datetime="2026-12-16T12:33:12.000Z",
        accession_no="0001628280-26-079456",
        file_number="001-14063",
        items="2.02,9.01",
        size=12345,
        primary_document="jbl-20261216.htm",
        primary_doc_description="8-K",
        is_xbrl=True,
        is_inline_xbrl=True,
    )
    eightk_wrapper = SimpleNamespace(
        form="8-K",
        filing_date="2026-12-16",
        items=["Item 2.02", "Item 9.01"],
        _filing=backing_ef,
    )
    eightk_res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="JBL",
        trigger_ts_utc="2026-12-16T22:00:00Z",
        filings=[eightk_wrapper],
        prewall_enforced=False,
        allow_network=False,
    )
    assert eightk_res["risk_tier"] == "CATALYST_CONFIRMED"
    assert eightk_res["block_chase"] is False
    assert eightk_res["catalyst_confirmed"] is True
    assert eightk_res["catalyst_signals"][0]["timestamp_precision"] == "exact_utc"
    assert eightk_res["catalyst_signals"][0]["accession"] == "0001628280-26-079456"

    # P2: stale live EntityFiling with allow_network=True skips accepted_at HTTP fetch
    class _StaleNoFetchFiling(EntityFiling):
        __module__ = "edgar.entity.filings"

        @cached_property
        def accepted_at(self) -> datetime:
            raise AssertionError("accepted_at must not be fetched for stale filings")

    stale_ef = _StaleNoFetchFiling(
        cik=2488,
        company="AMD",
        form="S-3ASR",
        filing_date="2024-01-10",
        report_date="",
        reported_acceptance_datetime="",
        accession_no="0001193125-24-000001",
        file_number="333-000001",
        items="",
        size=100,
        primary_document="s3.htm",
        primary_doc_description="S-3ASR",
        is_xbrl=False,
        is_inline_xbrl=False,
    )
    stale_res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="AMD",
        trigger_ts_utc="2026-12-16T22:00:00Z",
        filings=[stale_ef],
        lookback_days=30,
        prewall_enforced=False,
        allow_network=True,
    )
    assert stale_res["evaluated_filings_count"] == 0
    assert stale_res["excluded_stale_count"] == 1

    # 4l. W55C Track 1 WKSI pure non-convertible investment-grade debt-shelf discriminator
    wksi_424b5 = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="GOOGL",
        trigger_ts_utc="2026-12-17T21:18:30Z",
        filings=[
            {
                "symbol": "GOOGL",
                "form": "424B5",
                "filing_ts_utc": "2026-11-19T14:34:38Z",
                "accession_number": "0001193125-26-467927",
                "file_number": "333-296395",
                "description": (
                    "Alphabet Inc. Preliminary Prospectus Supplement for Floating Rate Notes "
                    "due 2029 and Senior Notes due 2036 (senior unsecured obligations in the "
                    "United States)"
                ),
            }
        ],
        lookback_days=30,
        prewall_enforced=False,
    )
    assert wksi_424b5["risk_tier"] == "NON_DILUTIVE_DEBT_SHELF"
    assert wksi_424b5["action"] == "ALLOW_NEUTRAL"
    assert wksi_424b5["block_chase"] is False
    assert wksi_424b5["auto_leverage_cap"] == Decimal("0.75")
    assert Decimal("0.00") <= wksi_424b5["dilution_risk_score"] <= Decimal("15.00")
    assert wksi_424b5["dilution_signals"] == []
    assert len(wksi_424b5["non_dilutive_debt_signals"]) == 1
    assert "NON_DILUTIVE_DEBT_SHELF" in wksi_424b5["reason_codes"]

    wksi_s3asr = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="MSFT",
        trigger_ts_utc="2026-12-17T21:18:30Z",
        filings=[
            {
                "symbol": "MSFT",
                "form": "S-3ASR",
                "filing_ts_utc": "2026-12-01T15:00:00Z",
                "title": (
                    "Automatic Shelf Registration Statement for Fixed-to-Floating "
                    "Medium-Term Notes and Debentures"
                ),
            }
        ],
        lookback_days=30,
        prewall_enforced=False,
    )
    assert wksi_s3asr["risk_tier"] == "NON_DILUTIVE_DEBT_SHELF"
    assert wksi_s3asr["block_chase"] is False
    assert wksi_s3asr["auto_leverage_cap"] == Decimal("0.75")
    assert wksi_s3asr["dilution_risk_score"] <= Decimal("15.00")

    # Hybrid/convertible/preferred/warrant/ATM/equity MUST fail closed to TOXIC_DILUTION_BLOCK
    for hybrid_desc in (
        "Senior Convertible Notes due 2031",
        "Fixed-to-Floating Rate Non-Cumulative Preferred Stock",
        "Senior Notes and Common Stock Purchase Warrants",
        "Subordinated Notes with Pre-Funded Units",
        "Medium-Term Notes Exchangeable for ADS Ordinary Shares",
        "Senior Notes At-The-Market Equity Distribution Program",
        "Subordinated Debentures Registered Direct PIPE Offering",
        "Senior Notes and ADRs",
        "Senior Notes subject to mandatory conversion into Class A shares",
        "Senior Notes and Depositary Shares",
        "Equity-Linked Senior Notes due 2030",
        "Senior Notes with Common Shares Settlement",
        "General Prospectus Supplement for Shelf Registration",
        "",
    ):
        hybrid_res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="TRAP",
            trigger_ts_utc="2026-12-17T21:18:30Z",
            filings=[
                {
                    "symbol": "TRAP",
                    "form": "424B5",
                    "filing_ts_utc": "2026-12-10T15:00:00Z",
                    "description": hybrid_desc,
                }
            ],
            prewall_enforced=False,
        )
        assert hybrid_res["risk_tier"] == "TOXIC_DILUTION_BLOCK", hybrid_desc
        assert hybrid_res["block_chase"] is True, hybrid_desc
        assert hybrid_res["auto_leverage_cap"] == Decimal("0.25"), hybrid_desc

    # Concurrent 8-K 3.02 / 424B4 / S-1 / F-1 / unwithdrawn shelf MUST fail closed even with debt
    clean_debt_424b5 = {
        "symbol": "ANT",
        "form": "424B5",
        "filing_ts_utc": "2026-12-10T15:00:00Z",
        "file_number": "333-88888",
        "description": "Senior Notes due 2032",
    }
    for concurrent_equity in (
        {"symbol": "ANT", "form": "8-K", "items": "3.02", "filing_ts_utc": "2026-12-12T15:00:00Z"},
        {"symbol": "ANT", "form": "424B4", "filing_ts_utc": "2026-12-12T15:00:00Z"},
        {"symbol": "ANT", "form": "S-1", "filing_ts_utc": "2026-12-12T15:00:00Z"},
        {"symbol": "ANT", "form": "F-1", "filing_ts_utc": "2026-12-12T15:00:00Z"},
        {
            "symbol": "ANT",
            "form": "S-3",
            "filing_ts_utc": "2026-12-05T15:00:00Z",
            "file_number": "333-77777",
        },
    ):
        co_res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="ANT",
            trigger_ts_utc="2026-12-17T21:18:30Z",
            filings=[clean_debt_424b5, concurrent_equity],
            prewall_enforced=False,
        )
        assert co_res["risk_tier"] == "TOXIC_DILUTION_BLOCK", concurrent_equity
        assert co_res["block_chase"] is True, concurrent_equity
        assert co_res["auto_leverage_cap"] == Decimal("0.25"), concurrent_equity

    # Live-mode text() hook only runs when allow_network=True on PIT-passing 424B5/S-3ASR
    class _CoverPageFiling:
        def __init__(self, *, text_body: str, description: str = "", symbol: str = "GOOGL") -> None:
            self.form = "424B5"
            self.symbol = symbol
            self.accepted_at = "2026-11-19T14:34:38Z"
            self.accession_no = "0001193125-26-467927"
            self.file_number = "333-296395"
            self.description = description
            self._body = text_body
            self.text_calls = 0

        def text(self) -> str:
            self.text_calls += 1
            return self._body

    offline_probe = _CoverPageFiling(text_body="Alphabet Inc. Floating Rate Notes due 2029")
    res_offline = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="GOOGL",
        trigger_ts_utc="2026-12-17T21:18:30Z",
        filings=[offline_probe],
        prewall_enforced=False,
        allow_network=False,
    )
    assert offline_probe.text_calls == 0
    assert res_offline["risk_tier"] == "TOXIC_DILUTION_BLOCK"

    online_probe = _CoverPageFiling(text_body="Alphabet Inc. Floating Rate Notes due 2029")
    res_online = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="GOOGL",
        trigger_ts_utc="2026-12-17T21:18:30Z",
        filings=[online_probe],
        prewall_enforced=False,
        allow_network=True,
    )
    assert online_probe.text_calls == 1
    assert res_online["risk_tier"] == "NON_DILUTIVE_DEBT_SHELF"
    assert res_online["block_chase"] is False

    # Benign metadata description MUST still read live cover text() and veto hidden convertible/ADR
    sneaky_probe = _CoverPageFiling(
        symbol="TRAP",
        description="Senior Notes Prospectus Supplement",
        text_body="Senior Notes subject to mandatory conversion into Class A shares and ADRs",
    )
    res_sneaky = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="TRAP",
        trigger_ts_utc="2026-12-17T21:18:30Z",
        filings=[sneaky_probe],
        prewall_enforced=False,
        allow_network=True,
    )
    assert sneaky_probe.text_calls == 1
    assert res_sneaky["risk_tier"] == "TOXIC_DILUTION_BLOCK"
    assert res_sneaky["block_chase"] is True

    # Wave 74 regression: SEC 14-digit spring-forward DST gap fails closed to null,
    # and >9 fractional digits in Parquet pushdown match strict +1ns ceil parity.
    dst_and_subns = pl.DataFrame(
        {
            "accepted": [
                "20260308023000",
                "2026-05-01T12:00:00.1234567895Z",
                "2026-05-01T12:00:00.1234567890Z",
            ]
        }
    ).select(
        feeds._polars_sec_accepted_utc_expr(pl.String(), allow_naive_utc=False).alias("parsed")
    )
    parsed_vals = dst_and_subns["parsed"].to_list()
    assert parsed_vals[0] is None
    assert parsed_vals[1] is not None
    assert parsed_vals[2] is not None
    _, ceil_ns = feeds._parse_tz_aware_utc_and_ns_strict("2026-05-01T12:00:00.1234567895Z") or (
        None,
        None,
    )
    _, exact_ns = feeds._parse_tz_aware_utc_and_ns_strict("2026-05-01T12:00:00.1234567890Z") or (
        None,
        None,
    )
    assert dst_and_subns["parsed"].cast(pl.Int64).to_list() == [None, ceil_ns, exact_ns]
