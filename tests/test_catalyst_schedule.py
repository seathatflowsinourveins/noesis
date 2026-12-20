"""Comprehensive deterministic & property tests for ADR-0043 Milestone M2."""

from __future__ import annotations

import ast
import copy
import json
import pickle
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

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
            (9100001, "2026-09-14", "2026-09-14T20:15:00Z", "8-K", "2.02,7.01,9.01"),
            (9100002, "2026-09-29", "2026-09-29T14:00:00Z", "SC 13D", ""),
            (9100002, "2026-09-29", "2026-09-29T16:30:00Z", "SC 13G", ""),
            (9100002, "2026-09-30", "2026-09-30T16:05:00Z", "13F-HR", ""),
            (9100002, "2026-09-30", "2026-09-30T12:00:00Z", "DEF 14A", ""),
            (9100003, "2026-10-01", "2026-10-01T11:30:00Z", "25-NSE", ""),
            (9100004, "2026-10-01", "2026-10-01T15:00:00Z", "S-3", ""),
            (9100004, "2026-10-06", "2026-10-06T13:00:00Z", "424B5", ""),
            (9100005, "2026-06-01", "2026-06-01T12:00:00Z", "S-1", ""),
            (9100005, "2026-07-01", "2026-07-01T12:00:00Z", "S-1/A", ""),
            (9100005, "2026-07-01", "2026-07-01T15:30:00Z", "S-1/A", ""),
            (9100005, "2026-07-14", "2026-07-14T21:30:00Z", "424B4", ""),
            (9100005, "2026-07-14", "2026-07-14T22:00:00Z", "EFFECT", ""),
            (9100006, "2026-08-01", "2026-08-01T12:00:00Z", "S-1", ""),
            (9100006, "2026-09-01", "2026-09-01T16:00:00Z", "RW", ""),
            (9100007, "2026-09-29", "2026-09-29T18:00:00Z", "8-K", "9.01"),
            (9100008, "2026-10-14", "2026-10-14T20:00:01Z", "8-K", "2.02"),
            (9100009, "2026-09-30", "", "8-K", "8.01"),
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
                "2026-03-30",
                "2026-03-30T21:30:00Z",
                _iso_ns("2026-03-30T21:30:00Z"),
                "2026-03-31",
                180,
                "2026-09-27",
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
                "2026-09-25T17:00:00Z",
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
                "2026-09-29T20:00:00Z",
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
                _iso_ns("2026-09-28T12:00:00Z"),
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
            ("BAMLH0A0HYM2", date(2026, 10, 1), date(2026, 9, 29), 3.75),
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
                "2026-09-30T12:30:00Z",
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
                "2026-09-28T12:00:00Z",
                _iso_ns("2026-09-25T12:00:00Z"),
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
                "2026-09-29T13:00:00Z",
                _iso_ns("2026-09-27T12:00:00Z"),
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
                "2026-09-29T12:00:00Z",
                _iso_ns("2026-09-27T15:00:00Z"),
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
                "2026-09-30T12:00:00Z",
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
        "edgar",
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
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name != "load_unified_catalyst_schedule":
            assert not {"allow_network", "edgar_identity"} & {
                arg.arg for arg in (*node.args.args, *node.args.kwonlyargs)
            }
    for name in (
        "classify_edgar_dilution_and_catalyst_risk",
        "load_alpaca_corporate_incentives",
        "query_catalyst_schedule_duckdb",
        "compute_macro_regime_transition_from_parquet",
    ):
        assert not hasattr(feeds, name)
    for invalid in (True, None, 0, "false"):
        with pytest.raises(ValueError, match="offline"):
            feeds.load_unified_catalyst_schedule(
                as_of_ns=AS_OF_OCT14_NS, allow_network=cast(Any, invalid)
            )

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


@pytest.mark.parametrize("bad", [{"n": -1}, {"n": True}, {"": 0}, {" ": 1}, {"n": 1.5}])
def test_feed_count_contract(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        feeds.FeedSchedule(events=(), as_of_ns=AS_OF_OCT14_NS, metadata=bad)


@pytest.mark.parametrize(
    ("cols", "errors"),
    [
        ({"accepted": ["2026-10-16T03:59:59.9999999991Z", "2026-10-01T23:59:59.9999999991Z"]}, 0),
        ({"accepted": [date(2026, 10, d) for d in (1, 2, 15, 16)]}, 2),
        ({"accepted": [None] * 3, "filed": ["2026-10-05T12:00:00Z", "2026-10-05", "bad"]}, 1),
        ({"accepted": ["bad"], "form": [" 8-K "]}, 1),
        ({"accepted": ["2026-10-01T23:00:00Z"], "known_at_ns": ["1.2"]}, 1),
    ],
)
def test_feed_seal_before_count(tmp_path: Path, cols: dict[str, Any], errors: int) -> None:
    path = tmp_path / "sec_filings.parquet"
    pl.DataFrame({"cik": 1, "form": "S-3", **cols}).write_parquet(path)
    rows = feeds._scan_filings(
        pl.scan_parquet(path), _iso_ns("2026-10-20T12:00:00Z"), False
    ).collect()
    assert rows["_error"].to_list() == ["time"] * errors


def test_feed_filing_clocks_and_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(feeds, "DEFAULT_MARKET_DATA_ROOT", tmp_path)
    root = tmp_path / "public-tables"
    root.mkdir()
    pl.DataFrame(
        {"cik": [1], "symbol": ["ABC"], "sic": ["2834"], "exchange": ["NYSE"]}
    ).write_parquet(root / "sec_symbols.parquet")
    clock = _iso_ns("2026-10-20T12:00:00Z")
    stamp = "2026-10-01T23:00:00Z"
    known = _iso_ns(stamp)

    def run(**cols: Any) -> feeds.FeedSchedule:
        pl.DataFrame({"cik": 1, "form": "S-3", "filed": "2026-10-01", **cols}).write_parquet(
            root / "sec_filings.parquet"
        )
        return feeds.load_unified_catalyst_schedule(as_of_ns=clock, prewall_enforced=False)

    mixed = run(accepted=[stamp, stamp], cik=["invalid", "1"], form=["S-1", "S-3"])
    assert mixed.metadata["sec_filings_unreadable_count"] == 1
    assert mixed.metadata["unreadable_time_count"] == 0
    assert [e.symbol for e in mixed.events] == ["ABC"]
    missing = run(accepted=[None], known_at_ns=[known])
    assert not missing.events and missing.metadata["unreadable_time_count"] == 1
    valid = run(
        accepted=[stamp] * 3,
        known_at_ns=[str(known)] * 3,
        form=["10-K", " 8-K ", "8-K/A"],
        items=["Item 1A", "2.02, 7.01,", "2.02,,7.01"],
    )
    assert not any(valid.metadata.values())
    filings = [e for e in valid.events if e.category == cat.CatalystCategory.SEC_FILING]
    assert {e.metadata["form"] for e in filings} == {"10-K", "8-K", "8-K/A"}
    assert all(e.event_window_end_utc == datetime(2026, 10, 2, 7, tzinfo=UTC) for e in filings)


def test_feed_plan_and_bar_instants(
    tmp_path: Path, subtests: pytest.Subtests, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from tier0_sota.openbb_backend.display_store import DISPLAY_ROOT

    home = Path.home()
    assert home.is_dir() and home.parent.name.startswith("noesis-collection-")
    assert DISPLAY_ROOT.is_relative_to(home)
    for key in ("CONFIG", "CACHE", "DATA", "STATE"):
        assert Path(os.environ[f"XDG_{key}_HOME"]).is_relative_to(home)
    assert Path(os.environ["XDG_RUNTIME_DIR"]).is_relative_to(home)
    assert (
        not {
            "TIER0_CALIBRATION_PIN_PATH",
            "TIER0_MOUNTINFO_PATH",
            "RUNTIME_DIRECTORY",
            "CACHE_DIRECTORY",
        }
        & os.environ.keys()
    )
    # Both optional SEC tables must resolve inside this test's empty public-tables.
    monkeypatch.setattr(feeds, "DEFAULT_MARKET_DATA_ROOT", tmp_path)
    known = _iso_ns("2026-09-01T12:00:00Z")
    path = tmp_path / "fda.parquet"
    for target in (
        "2026-10-16",
        date(2026, 10, 16),
        "2026-10-16T03:59:59.9999999991Z",
        "2026-10-16T04:00:00Z",
    ):
        pl.DataFrame(
            {
                "symbol": ["ABC"],
                "event_id": ["EVT_FDA"],
                "spdx_license": ["CC0-1.0"],
                "citation_source": ["openfda-cder-notices"],
                "known_at_ns": [known],
                "target_date_utc": [target],
            }
        ).write_parquet(path)
        for prewall in (False, True):
            events = feeds.load_fda_catalyst_schedule(
                fda_catalysts_path=path, as_of_ns=known, prewall_enforced=prewall
            )
            if target == "2026-10-16T04:00:00Z":
                assert len(events) == 1 and events[0].event_window_start_utc == datetime(
                    2026, 10, 15, 16, tzinfo=UTC
                )
            else:
                assert not events

    ipo = tmp_path / "ipo_events.parquet"
    for column in ("debut_date", "lockup_expiry_date"):
        for plan, allowed in (
            ("2026-10-15T23:00:00-04:00", False),
            ("2026-10-16T01:00:00Z", False),
            ("2026-10-16T03:59:59.9999999991Z", False),
            (datetime(2026, 10, 15, 23, tzinfo=feeds._SEC_EASTERN_TZ), False),
            ("2026-10-16", True),
            (date(2026, 10, 16), True),
            ("2026-10-16T04:00:00Z", True),
        ):
            with subtests.test(column, plan=plan):
                pl.DataFrame(
                    {
                        "symbol": ["AAA"],
                        "debut_date": ["2026-04-07"],
                        "known_at_ns": [known],
                        column: [plan],
                    }
                ).write_parquet(ipo)
                for prewall in (True, False):
                    events = feeds.load_ipo_schedule(
                        ipo_events_path=ipo, as_of_ns=known, prewall_enforced=prewall
                    )
                    days = [e.scheduled_date_utc.date() for e in events]
                    if column == "debut_date":
                        assert days == ([date(2026, 10, 16), date(2027, 4, 14)] if allowed else [])
                    else:
                        assert days == [date(2026, 4, 7)] + (
                            [date(2026, 10, 16)] if allowed else []
                        )


def test_feed_daily_bar_wall() -> None:
    clock = _iso_ns("2026-10-16T04:00:00Z")
    bars = pl.DataFrame({"date": [date(2026, 10, 16)]}).lazy()
    assert feeds._schedule_rows(bars, clock - 1, False).collect().is_empty()
    assert feeds._schedule_rows(bars, clock, False).collect().height == 1
    for name in ("date", "vintage_date", "observation_date", "filing_date", "known_at_ns"):
        frame = pl.DataFrame(
            {name: ["2026-10-05T12:00:00Z", "2026-10-16T03:59:59Z", "2026-09-30T12:00:00Z"]}
        )
        assert feeds._schedule_rows(frame.lazy(), clock, False).collect().height == 1


def test_feed_optional_acceptance_and_vintage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(feeds, "DEFAULT_MARKET_DATA_ROOT", tmp_path)
    root = tmp_path / "public-tables"
    root.mkdir()
    publication = _iso_ns("2026-09-15T12:30:00Z")
    later = _iso_ns("2026-09-18T15:00:00Z")
    pl.DataFrame(
        {
            "symbol": ["ABC", "DEF"],
            "debut_date": ["2026-09-15"] * 2,
            "known_at_ns": [str(publication)] * 2,
            "accepted_at_utc": ["", None],
        }
    ).write_parquet(root / "ipo_events.parquet")
    pl.DataFrame(
        {
            "series_id": ["AAA", "BBB"],
            "observation_date": ["2026-09-10"] * 2,
            "vintage_date": ["2026-09-15"] * 2,
            "known_at_ns": [publication - 1, later],
            "value": [1.0, 2.0],
        }
    ).write_parquet(root / "alfred_macro_vintages.parquet")
    for clock, expected in (
        (publication - 1, []),
        (publication, [publication]),
        (later, [publication, later]),
    ):
        events = feeds.load_unified_catalyst_schedule(as_of_ns=clock).events
        assert sorted(e.known_at_ns for e in events if e.sub_type.startswith("ALFRED_")) == expected
        assert sum(e.category == cat.CatalystCategory.IPO_SCHEDULE for e in events) == (
            0 if clock < publication else 4
        )

    pl.DataFrame(
        {"symbol": ["DERIVED"], "debut_date": ["2026-10-05"], "known_at_ns": [publication]}
    ).write_parquet(root / "ipo_events.parquet")
    assert not feeds.load_ipo_schedule(ipo_events_path=root / "ipo_events.parquet", as_of_ns=later)
    # Neither invalid clocks nor price defaults may resurrect a sealed plan.
    pl.DataFrame(
        {
            "symbol": ["DERIVED", "SEALED", "BROKEN", "BOTH"],
            "debut_date": ["2026-10-05"] * 4,
            "known_at_ns": [str(publication), str(publication), "bad", str(publication)],
            "offer_price": ["1", "bad_price", "2", "3"],
            "lockup_expiry_date": [None, "2026-10-10", None, "2027-01-08"],
        }
    ).write_parquet(root / "ipo_events.parquet")
    schedule = feeds.load_unified_catalyst_schedule(as_of_ns=later)
    assert [
        (e.symbol, e.scheduled_date_utc.date())
        for e in schedule.events
        if e.category == cat.CatalystCategory.IPO_SCHEDULE
    ] == [("BOTH", date(2027, 1, 8))]
    assert not any(schedule.metadata.values())

    # Keep the valid series even if a vintage cannot produce a positive publication clock.
    pl.DataFrame(
        {
            "series_id": ["OLD", "MALFORMED", "OK"],
            "observation_date": [date(1950, 1, 1)] * 3,
            "vintage_date": [date(1950, 1, 1), date(2026, 9, 15), date(2026, 9, 15)],
            "value": ["2.0", "bad", "3.0"],
        }
    ).write_parquet(root / "alfred_macro_vintages.parquet")
    vintages = feeds.load_unified_catalyst_schedule(as_of_ns=later)
    assert vintages.metadata["alfred_macro_vintages_unreadable_count"] == 2
    assert [
        e.metadata["series_id"] for e in vintages.events if e.sub_type.startswith("ALFRED_")
    ] == ["OK"]

    # Numeric defaults and withdrawal flags have the same meaning as on the offline reader.
    pl.DataFrame(
        {
            "symbol": ["ANN", "WITHD", "OUT"],
            "known_at_ns": [publication] * 3,
            "debut_date": ["2026-09-01", None, "2600-01-01"],
            "withdrawn": ["", "yes", ""],
            "lockup_days": [" 14 ", None, None],
            "offer_price": ["unknown", None, None],
        }
    ).write_parquet(root / "ipo_events.parquet")
    mixed = feeds.load_unified_catalyst_schedule(as_of_ns=later)
    assert mixed.metadata["ipo_events_unreadable_count"] == 1
    assert [
        (e.symbol, e.scheduled_date_utc.date())
        for e in mixed.events
        if e.category == cat.CatalystCategory.IPO_SCHEDULE
    ] == [("ANN", date(2026, 9, 1)), ("ANN", date(2026, 9, 15))]


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("fda_catalysts", "known_at_ns"),
        ("ipo_events", "known_at_ns"),
        ("incentive_calendar", "known_at_ns"),
        ("alfred", "observation_date"),
        ("alfred", "vintage_date"),
        ("sec_symbols", "cik"),
        ("ipo_events", "accepted_at_utc"),
        ("bars", "date"),
        ("fda_catalysts", "target_date_utc"),
    ],
)
def test_feed_bad_input_is_loud(
    tmp_path: Path,
    table: str,
    column: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    subtests: pytest.Subtests,
) -> None:
    monkeypatch.setattr(feeds, "DEFAULT_MARKET_DATA_ROOT", tmp_path)
    paths = _build_m2_fixture_dir(tmp_path / "public-tables")
    bars = tmp_path / "bars.parquet"
    pl.DataFrame(
        {
            "symbol": ["NVDA"],
            "date": [date(2026, 9, 29)],
            **{k: [1.0] for k in ("open", "high", "low", "close", "volume")},
        }
    ).write_parquet(bars)
    path = bars if table == "bars" else paths[table]
    source = {"bars": "ohlcv", "alfred": "alfred_macro_vintages"}.get(table, table)
    first = pl.read_parquet(path).head(1)
    # The third row is sealed by a separate column and cannot reach diagnostics.
    known = _iso_ns("2026-09-01T12:00:00Z")
    sealed = _iso_ns("2026-10-05T12:00:00Z")
    other = "accepted_at_utc" if column == "known_at_ns" else "known_at_ns"
    clocks = (
        ["2026-09-01T12:00:00Z"] * 2 + ["2026-10-05T12:00:00Z"]
        if column == "known_at_ns"
        else [known, known, sealed]
    )
    frame = pl.concat([first] * 3).with_columns(pl.Series(other, clocks))

    def load() -> feeds.FeedSchedule:
        caplog.clear()
        result = feeds.load_unified_catalyst_schedule(as_of_ns=AS_OF_OCT14_NS, ohlcv_path=bars)
        assert result.events
        logs = [r.getMessage() for r in caplog.records if r.name == feeds.__name__]
        assert len(logs) == 1 and "DO_NOT_PRINT" not in logs[0]
        assert path.name in logs[0]
        return result

    with subtests.test("malformed clock"):
        clock = "known_at_ns" if column == "cik" else column
        if column == "cik":
            frame = frame.with_columns(
                pl.Series(
                    "accepted_at_utc", ["2026-09-01T12:00:00Z"] * 2 + ["2026-10-05T00:00:00Z"]
                )
            )
        frame.with_columns(pl.lit("DO_NOT_PRINT").alias(clock)).write_parquet(path)
        assert load().metadata[f"{source}_unreadable_count"] == 2
        assert f"{clock} unreadable=2" in caplog.text
    with subtests.test("empty valid schema"):
        first.clear().write_parquet(path)
        empty = feeds.load_unified_catalyst_schedule(as_of_ns=AS_OF_OCT14_NS, ohlcv_path=bars)
        assert empty.metadata[f"{source}_unavailable"] == 0
        assert empty.metadata[f"{source}_unreadable_count"] == 0
    with subtests.test("incompatible schema"):
        frame.with_columns(pl.lit(True).alias(column)).write_parquet(path)
        assert load().metadata[f"{source}_unavailable"] == 1
        assert column in caplog.text
    if column != "accepted_at_utc":
        for bad in (
            frame.drop(column),
            frame.clear().drop(column),
            pl.DataFrame(schema={"foo": pl.String}),
        ):
            with subtests.test("missing columns", height=bad.height):
                bad.write_parquet(path)
                assert load().metadata[f"{source}_unavailable"] == 1
    for kind in ("directory", "dangling link"):
        with subtests.test(kind):
            path.unlink()
            if kind == "directory":
                path.mkdir()
            else:
                path.symlink_to(tmp_path / "missing-target")
            assert load().metadata[f"{source}_unavailable"] == 1
        if path.is_dir():
            path.rmdir()
            first.write_parquet(path)
    path.unlink()
    with subtests.test("unreadable file"):
        path.write_bytes(b"DO_NOT_PRINT")
        assert load().metadata[f"{source}_unavailable"] == 1


def test_feed_caller_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    """The paper aggregation and telemetry pipeline must finish even with a damaged lake."""
    from functools import partial

    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    from tier0_sota.live import compounding_feedback, performance

    # No concurrent file writers in this synthetic lake. Avoid sleeping on absent manifests.
    monkeypatch.setattr(
        compounding_feedback,
        "read_json_retry",
        partial(compounding_feedback.read_json_retry, retry_secs=0.0),
    )
    seen: list[feeds.FeedSchedule] = []
    loader = feeds.load_unified_catalyst_schedule

    def capture(**kwargs: Any) -> feeds.FeedSchedule:
        # Paper supplies the six public tables. Include the optional bar input
        # in the same real loader call for the type matrix below.
        bars = kwargs["ipo_events_path"].with_name("ohlcv.parquet")
        if bars.is_file():
            kwargs["ohlcv_path"] = bars
        schedule = loader(**kwargs)
        seen.append(schedule)
        return schedule

    monkeypatch.setattr(feeds, "load_unified_catalyst_schedule", capture)
    monkeypatch.setattr(performance, "collect_workstation_resource_telemetry", lambda **_: {})
    known = _iso_ns("2026-09-25T12:00:00Z")
    good = pl.DataFrame({"symbol": ["GOOD"], "debut_date": ["2026-09-01"], "known_at_ns": [known]})
    fda = pl.DataFrame(
        {
            "event_id": ["F1", "F2"],
            "symbol": ["AAA", "BBB"],
            "target_date_utc": ["2026-09-20", "2026-09-21"],
            "known_at_ns": [known] * 2,
            "spdx_license": ["", "CC0-1.0"],
            "citation_source": ["openfda"] * 2,
        }
    )
    no_source = fda.with_columns(
        spdx_license=pl.lit("CC0-1.0"), citation_source=pl.Series(["", "openfda"])
    )
    incentive = no_source.rename({"target_date_utc": "scheduled_date_utc"}).with_columns(
        category=pl.lit("NON_MARKET_INCENTIVE")
    )

    def publish(mdir: Path) -> set[str]:
        reader = InMemoryMetricReader()
        provider = MeterProvider(metric_readers=[reader])
        seen.clear()
        try:
            perf = performance.aggregate_paper_farm_performance(
                mdir, prom_output_path=mdir / "metrics.prom", meter_provider=provider
            )
            data = reader.get_metrics_data()
            assert data and perf and (mdir / "metrics.prom").is_file()
            metrics = {
                m.name for r in data.resource_metrics for s in r.scope_metrics for m in s.metrics
            }
            assert "tier0.host.tmp.used_pct" in metrics
            assert ("tier0.catalyst.events_total" in metrics) == bool(seen[-1].events)
            assert "tier0.catalyst.feed_staleness_seconds" not in metrics
            return metrics
        finally:
            provider.shutdown()

    expected: set[str] = set()
    for label, source, frame, bad, unavailable in [
        ("healthy", "ipo_events", good, 0, 0),
        ("broken", "ipo_events", good.with_columns(known_at_ns=pl.lit("bad")), 1, 0),
        (
            "withdrawn",
            "ipo_events",
            pl.DataFrame(
                {
                    "symbol": ["WITHD", "GOOD"],
                    "debut_date": [None, "2026-09-01"],
                    "withdrawn": [True, False],
                    "known_at_ns": [known] * 2,
                }
            ),
            0,
            0,
        ),
        ("licence", "fda_catalysts", fda, 0, 0),
        ("source", "fda_catalysts", no_source, 0, 0),
        ("incentive", "incentive_calendar", incentive, 0, 0),
        ("schema", "alfred_macro_vintages", pl.DataFrame(schema={"foo": pl.String}), 0, 1),
        ("corrupt", "ipo_events", None, 0, 1),
    ]:
        with subtests.test(label):
            root = tmp_path / label
            pub = root / "prewall-lake" / "public-tables"
            pub.mkdir(parents=True)
            mdir = root / "manifests"
            mdir.mkdir()
            monkeypatch.setenv("TIER0_DATA_ROOT", str(root))
            path = pub / f"{source}.parquet"
            if frame is None:
                path.write_bytes(b"not parquet")
            else:
                frame.write_parquet(path)
            metrics = publish(mdir)
            if label == "healthy":
                expected = metrics
            assert metrics <= expected
            if not seen[-1].events:
                assert "tier0.catalyst.incentive_leverage_cap" not in metrics
            if label in ("source", "incentive", "licence"):
                assert [e.event_id for e in seen[-1].events if e.symbol] == ["F2"]
            assert seen[-1].metadata[f"{source}_unreadable_count"] == bad
            assert seen[-1].metadata[f"{source}_unavailable"] == unavailable

    # Exercise both incompatible physical types at every input used by a reader.
    root = tmp_path / "matrix"
    pub = root / "public-tables"
    pub.mkdir(parents=True)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(root))
    frames = {
        "sec_filings": pl.DataFrame(
            {"cik": [1], "form": ["10-K"], "accepted": [known], "filed": ["2026-09-25"]}
        ),
        "sec_symbols": pl.DataFrame({"cik": [1], "symbol": ["ABC"]}),
        "ipo_events": good,
        "fda_catalysts": fda.tail(1),
        "incentive_calendar": incentive.tail(1).with_columns(event_id=pl.lit("POLICY")),
        "alfred_macro_vintages": pl.DataFrame(
            {
                "series_id": ["GDP"],
                "vintage_date": ["2026-09-15"],
                "observation_date": ["2026-08-01"],
                "value": [1.0],
            }
        ),
        "ohlcv": pl.DataFrame(
            {
                "symbol": ["ABC"],
                "date": ["2026-09-25"],
                **{k: [1.0] for k in ("open", "high", "low", "close", "volume")},
            }
        ),
    }
    extras = {
        "sec_filings": "items accession_number accession_no file_number file_no",
        "sec_symbols": "sic exchange",
        "ipo_events": (
            "form cik exchange withdrawn filing_date lockup_expiry_date lockup_days offer_price"
        ),
        "fda_catalysts": (
            "cik sic event_type status headline adcom_vote_yes adcom_vote_no "
            "ep_rubric_base trial_id phase"
        ),
        "incentive_calendar": "direction sector sub_type title impact_score binary_risk_flag",
    }
    for name, frame in frames.items():
        frame.write_parquet(pub / f"{name}.parquet")
    metrics_dir = root / "manifests"
    metrics_dir.mkdir()
    baseline = publish(metrics_dir)
    assert baseline == expected and not any(seen[-1].metadata.values())
    for name, frame in frames.items():
        path = pub / f"{name}.parquet"
        columns = (
            set(frame.columns)
            | set(extras.get(name, "").split())
            | {"known_at_ns", "accepted_at_utc"}
        )
        for field in sorted(columns):
            for value in (["bad"], b"\xff\xfe"):
                with subtests.test(name, field=field, kind=type(value).__name__):
                    frame.with_columns(pl.lit(value).alias(field)).write_parquet(path)
                    assert publish(metrics_dir) == baseline
                    result = seen[-1]
                    assert result.metadata[f"{name}_unavailable"] == 1
                    assert sum(result.metadata.values()) == 1
                    assert any(
                        e.event_id == ("POLICY" if name == "fda_catalysts" else "F2")
                        for e in result.events
                    )
        frame.write_parquet(path)


def test_schedule_seal_before_collect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise both edges of the UTC/ET union at the actual lazy collection boundary."""
    start = provenance.PREWALL_HOLDOUT_START_UTC_NS
    end = _iso_ns("2026-10-16T04:00:00Z")
    clocks = [start - 1, start, end - 1, end, end + 1]
    times = [feeds._ns_to_utc_iso_exact(ns) for ns in clocks]
    root = tmp_path / "public-tables"
    root.mkdir()
    monkeypatch.setattr(feeds, "DEFAULT_MARKET_DATA_ROOT", tmp_path)
    pl.DataFrame(
        {"cik": [1], "symbol": ["ABC"], "sic": ["0000"], "exchange": ["NYSE"]}
    ).write_parquet(root / "sec_symbols.parquet")
    # Independent accepted and known timestamps, including an IPO filing.
    pl.DataFrame(
        {
            "cik": list(range(1, 6)) + [1] * 5,
            "accession_number": [str(i) for i in range(10)],
            "form": ["S-1"] * 5 + ["8-K"] * 5,
            "accepted": times + [times[0]] * 5,
            "items": [""] * 5 + ["2.02"] * 5,
            "known_at_ns": [clocks[0]] * 5 + clocks,
            "filed": ["2026-10-01"] * 10,
        }
    ).write_parquet(root / "sec_filings.parquet")
    pl.DataFrame(
        {
            "cik": [1] * 5,
            "symbol": ["ABC"] * 5,
            "debut_date": ["2026-09-01"] * 5,
            "lockup_expiry_date": ["2026-10-05"] * 5,
            "accepted_at_utc": times,
            "known_at_ns": [clocks[0]] * 5,
            "lockup_days": [7] * 5,
        }
    ).write_parquet(root / "ipo_events.parquet")
    common = {
        "symbol": ["ABC"] * 5,
        "event_id": [f"EVT_{i}" for i in range(5)],
        "known_at_ns": [clocks[0]] * 5,
        "spdx_license": ["CC0-1.0"] * 5,
    }
    pl.DataFrame(
        {**common, "target_date_utc": times, "citation_source": ["openfda-cder-notices"] * 5}
    ).write_parquet(root / "fda_catalysts.parquet")
    pl.DataFrame(
        {
            **common,
            "event_id": [f"INC_{i}" for i in range(5)],
            "scheduled_date_utc": times,
            "citation_source": ["federal-register-api"] * 5,
            "category": ["NON_MARKET_INCENTIVE"] * 5,
        }
    ).write_parquet(root / "incentive_calendar.parquet")
    dates = [date(2026, 10, d) for d in (1, 2, 15, 17)]
    pl.DataFrame(
        {
            "series_id": ["DGS10"] * 4,
            "observation_date": dates,
            "vintage_date": dates,
            "value": [1.0] * 4,
        }
    ).write_parquet(root / "alfred_macro_vintages.parquet")
    bars = root / "bars.parquet"
    pl.DataFrame(
        {
            "symbol": ["OTHER"] * 4,
            "date": dates,
            **{k: [1.0] * 4 for k in ("open", "high", "low", "close", "volume")},
        }
    ).write_parquet(bars)

    collected: list[pl.DataFrame] = []
    collect = pl.LazyFrame.collect

    def spy(lf: pl.LazyFrame, *args: Any, **kwargs: Any) -> pl.DataFrame:
        result = collect(lf, *args, **kwargs)
        collected.append(result)
        return result

    collect_all = pl.collect_all

    def spy_all(*args: Any, **kwargs: Any) -> list[pl.DataFrame]:
        frames = collect_all(*args, **kwargs)
        collected.extend(frames)
        return frames

    monkeypatch.setattr(pl, "collect_all", spy_all)
    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    for cutoff, prewall in ((cat.EFFECTIVE_PREWALL_NS, True), (end, False)):
        collected.clear()
        schedule = feeds.load_unified_catalyst_schedule(
            as_of_ns=cutoff,
            prewall_enforced=prewall,
            ohlcv_path=bars,
        )
        allowed = {start - 1} if prewall else {start - 1, end}
        assert {
            e.known_at_ns for e in schedule.events if e.category == cat.CatalystCategory.SEC_FILING
        } == allowed
        assert {
            e.known_at_ns for e in schedule.events if e.sub_type.startswith("IPO_FILING")
        } == allowed
        assert not any(schedule.metadata.values())
        assert {
            "target_date_utc",
            "scheduled_date_utc",
            "accepted_at_utc",
            "date",
            "vintage_date",
            "_accepted_ns",
        } <= {col for frame in collected for col in frame.columns}
        assert not any("LOCKUP" in e.sub_type for e in schedule.events)
        for frame in collected:
            if "lockup_expiry_date" in frame.columns:
                assert not any(str(d) == "2026-10-05" for d in frame["lockup_expiry_date"])
            for name in ("_accepted_ns", "known_at_ns"):
                if name in frame.columns:
                    assert set(frame[name]) <= allowed
            for name in ("target_date_utc", "scheduled_date_utc", "accepted_at_utc"):
                if name in frame.columns:
                    assert not set(frame[name]) & set(times[1:3])
                    if prewall and name == "accepted_at_utc":
                        assert set(frame[name]) <= {times[0]}
            for name in ("date", "observation_date", "vintage_date"):
                if name in frame.columns:
                    assert set(frame[name]) == {dates[0]}


def test_ipo_sec_fda_macro_nonmarket_polymarket_pit_feeds(
    tmp_path: Path, subtests: pytest.Subtests, caplog: pytest.LogCaptureFixture
) -> None:
    paths = _build_m2_fixture_dir(tmp_path / "lake")

    assert not hasattr(feeds, "load_polymarket_pit_odds")
    # B02 and B03. Exercise both SEC readers with independent one-nanosecond edges.
    clock = _iso_ns("2026-09-24T14:00:00Z")
    filings = tmp_path / "edge.parquet"
    pl.DataFrame(
        {
            "cik": [9100001] * 4,
            "filed": ["2026-09-24"] * 4,
            "form": ["S-1", "424B4", "S-3", "8-K"],
            "items": ["", "", "", "2.02"],
            "accepted": ["2026-09-24T14:00:00.000000001Z", *(["2026-09-24T14:00:00Z"] * 3)],
            "known_at_ns": [clock, clock + 1, clock + 1, clock + 1],
        }
    ).write_parquet(filings)
    for cutoff in (clock, clock + 1):
        edge = feeds.load_unified_catalyst_schedule(
            as_of_ns=cutoff,
            sec_filings_path=filings,
            sec_symbols_path=paths["sec_symbols"],
            ipo_events_path=tmp_path / "none",
            fda_catalysts_path=tmp_path / "none",
            incentive_calendar_path=tmp_path / "none",
            alfred_vintages_path=tmp_path / "none",
        )
        if cutoff == clock:
            assert not edge.events
        else:
            assert all(e.known_at_ns == cutoff for e in edge.events)
            by_form = {e.metadata["form"]: e for e in edge.events if "form" in e.metadata}
            assert by_form["S-1"].metadata["accepted"] == "2026-09-24T14:00:00.000000001+00:00"
            assert by_form["8-K"].metadata["accepted"] == "2026-09-24T14:00:00+00:00"

    # 1. IPO schedule: debut, 180d lockup, holiday roll, RW withdrawal, S-1/A dedup
    ipo_events = feeds.load_ipo_schedule(
        ipo_events_path=paths["ipo_events"],
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert all(e.symbol not in {"WITHD", "POSTW"} for e in ipo_events)
    holix_lockup = [e for e in ipo_events if e.symbol == "HOLIX" and "LOCKUP" in e.sub_type]
    assert len(holix_lockup) == 1
    assert holix_lockup[0].scheduled_date_utc.date() == date(2026, 9, 28)
    assert holix_lockup[0].direction == cat.CatalystDirection.SHORT
    assert len([e.event_id for e in ipo_events]) == len({e.event_id for e in ipo_events})

    with pytest.raises(FileNotFoundError):
        feeds.load_ipo_schedule(
            ipo_events_path=tmp_path / "missing_ipo.parquet",
            sec_filings_path=tmp_path / "missing_sec.parquet",
            as_of_ns=AS_OF_OCT14_NS,
        )

    # 2. Expanded SEC schedule
    sec_events = feeds.load_sec_catalyst_schedule(
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=AS_OF_OCT14_NS,
    )
    sec_syms = {e.symbol for e in sec_events}
    assert {"NVDA", "ACME", "DELT", "DILU", "BIOT"} <= sec_syms
    assert not ({"NM901", "LOOKA", "BADTS", "POSTW"} & sec_syms)
    assert any(e.symbol == "ACME" and e.direction == cat.CatalystDirection.LONG for e in sec_events)
    assert any(
        e.symbol == "DELT" and e.direction == cat.CatalystDirection.SHORT for e in sec_events
    )

    # 3. FDA schedule: FDA_EP >= 80, CRL < 50 SHORT, 6-6 split, TERMINATED, RESCH PIT
    fda_t0 = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=paths["fda_catalysts"],
        as_of_ns=_iso_ns("2026-09-20T12:00:00Z"),
    )
    resch_t0 = [e for e in fda_t0 if e.symbol == "RESCH"]
    assert len(resch_t0) == 1 and resch_t0[0].scheduled_date_utc.date() == date(2026, 9, 29)

    fda_t1 = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=paths["fda_catalysts"],
        as_of_ns=AS_OF_OCT14_NS,
    )
    by_sym_fda = {e.symbol: e for e in fda_t1}
    assert by_sym_fda["BIOT"].impact_score >= Decimal("80")
    assert by_sym_fda["BIOT"].metadata["ep_type"] == "FDA_EP"
    assert by_sym_fda["CRLTX"].direction == cat.CatalystDirection.SHORT
    assert by_sym_fda["CRLTX"].impact_score < Decimal("50")
    assert by_sym_fda["SPLTX"].direction == cat.CatalystDirection.TWO_SIDED_VOL
    assert by_sym_fda["TERMX"].direction == cat.CatalystDirection.SHORT
    assert by_sym_fda["RESCH"].scheduled_date_utc.date() == date(2027, 1, 8)

    # 4. Macro + June 2026 Juneteenth OPEX holiday roll + Non-market + SPDX
    macro_events = feeds.load_macro_incentive_schedule(
        incentive_calendar_path=paths["incentive_calendar"],
        alfred_vintages_path=paths["alfred"],
        as_of_ns=AS_OF_OCT14_NS,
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
    )
    assert all(e.event_id != "EVT_TRAP_BAD_SPDX" for e in nonmkt_events)
    assert {e.event_id for e in nonmkt_events} == {
        "EVT_NONMKT_TARIFF",
        "EVT_NONMKT_CHIPS",
        "EVT_NONMKT_SECTOR_ONLY",
    }

    for table, field in (
        ("sec_symbols", "cik"),
        ("sec_symbols", "symbol"),
        ("incentive_calendar", "spdx_license"),
        ("fda_catalysts", "citation_source"),
    ):
        with subtests.test(table, field=field):
            path = paths[table]
            df = pl.read_parquet(path)
            pl.concat(
                [df, df.head(1).with_columns(pl.lit(None, dtype=df.schema[field]).alias(field))]
            ).write_parquet(path)
            if table == "sec_symbols":
                rows = feeds.load_sec_catalyst_schedule(
                    sec_filings_path=paths["sec_filings"],
                    sec_symbols_path=path,
                    as_of_ns=AS_OF_OCT14_NS,
                )
                assert rows == sec_events
                assert all(e.symbol != "NONE" for e in rows)
            elif table == "incentive_calendar":
                assert (
                    feeds.load_non_market_incentive_schedule(
                        incentive_calendar_path=path, as_of_ns=AS_OF_OCT14_NS
                    )
                    == nonmkt_events
                )
            else:
                assert (
                    feeds.load_fda_catalyst_schedule(
                        fda_catalysts_path=path, as_of_ns=AS_OF_OCT14_NS
                    )
                    == fda_t1
                )
    with subtests.test("standalone loader"):
        caplog.clear()
        table_path = paths["fda_catalysts"]
        rows = pl.read_parquet(table_path)
        pl.concat(
            [rows, rows.head(1).with_columns(known_at_ns=pl.lit(None, dtype=pl.Int64))]
        ).write_parquet(table_path)
        assert (
            feeds.load_fda_catalyst_schedule(fda_catalysts_path=table_path, as_of_ns=AS_OF_OCT14_NS)
            == fda_t1
        )
        assert len([r for r in caplog.records if r.name == feeds.__name__]) == 1
        assert "known_at_ns" in caplog.text


def test_unified_schedule_builder_and_duckdb_persistence(tmp_path: Path) -> None:
    paths = _build_m2_fixture_dir(tmp_path / "lake")
    ohlcv = pl.DataFrame(
        [
            ("NVDA", date(2026, 9, 11), 120.0, 121.0, 119.0, 120.0, 5_000_000.0),
            ("NVDA", date(2026, 9, 14), 126.0, 130.0, 125.0, 129.0, 8_000_000.0),
            ("NVDA", date(2026, 9, 21), 129.0, 129.5, 127.0, 127.5, 4_000_000.0),
            ("NVDA", date(2026, 9, 28), 128.0, 132.0, 127.5, 131.5, 7_000_000.0),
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
    epoch_bars, _ = feeds.load_pead_catalyst_schedule(
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        ohlcv_df=ohlcv.with_columns(pl.col("date").cast(pl.Int32)),
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert not epoch_bars
    assert any(e.symbol == "NVDA" and e.sub_type == "PEAD_BREAKOUT" for e in pead_events)

    # A bad bar is symbol-local. An unrelated NaN never affects NVDA.
    for symbol, price in (("NVDA", None), ("OTHER", float("nan"))):
        extra = ohlcv.head(1).with_columns(
            symbol=pl.lit(symbol), close=pl.lit(price, dtype=pl.Float64)
        )
        rows, summary = feeds.load_pead_catalyst_schedule(
            sec_filings_path=paths["sec_filings"],
            sec_symbols_path=paths["sec_symbols"],
            ohlcv_df=pl.concat([ohlcv, extra]),
            as_of_ns=AS_OF_OCT14_NS,
        )
        if symbol == "NVDA":
            assert not rows and summary["price_bar_gap_exclusions"][0]["symbol"] == "NVDA"
        else:
            assert rows == pead_events and not summary["price_bar_gap_exclusions"]

    # Bad bar triggers fail-closed PriceBarGap exclusion
    bad_ohlcv = pl.DataFrame(
        [
            ("NVDA", date(2026, 9, 28), 120.0, 121.0, 119.0, -1.0, 5_000_000.0),
            ("NVDA", date(2026, 9, 29), 126.0, 130.0, 125.0, 129.0, 8_000_000.0),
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

    import duckdb

    with duckdb.connect(str(db_path), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM catalyst_events").fetchone() == (
            len(schedule.events),
        )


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


def test_discovery_extensions_and_unreadable_filing_counts(tmp_path: Path) -> None:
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

    filings = tmp_path / "broken.parquet"
    edge = _iso_ns("2026-09-25T00:00:00Z")
    pl.DataFrame(
        {
            "cik": [9100001] * 2,
            "form": ["10-K"] * 2,
            "filed": ["2026-09-24", "2026-09-25"],
            "accepted": [edge - 1, edge],
        }
    ).write_parquet(filings)
    for cutoff in (provenance.PREWALL_FIT_MAX_UTC_NS, _iso_ns("2026-10-01T12:00:00Z")):
        events = feeds.load_sec_catalyst_schedule(
            sec_filings_path=filings,
            sec_symbols_path=paths["sec_symbols"],
            as_of_ns=cutoff,
            lookback_days=7,
        )
        assert [event.known_at_ns for event in events] == [edge]
    pl.DataFrame(
        {
            "cik": [9100001] * 4,
            "filed": ["2026-09-24"] * 4,
            "form": ["S-1", "S-3", "8-K", "8-K"],
            "items": ["", "", "2.02,bad", None],
            "accepted": ["malformed", None, "2026-09-24T14:00:00Z", "2026-09-24T15:00:00Z"],
        }
    ).write_parquet(filings)
    schedule = feeds.load_unified_catalyst_schedule(
        as_of_ns=AS_OF_OCT14_NS,
        sec_filings_path=filings,
        sec_symbols_path=paths["sec_symbols"],
        ipo_events_path=tmp_path / "none",
        fda_catalysts_path=tmp_path / "none",
        incentive_calendar_path=tmp_path / "none",
        alfred_vintages_path=tmp_path / "none",
    )
    assert not schedule.events
    assert schedule.metadata["unreadable_time_count"] == 2
    assert schedule.metadata["unreadable_items_count"] == 2
    assert schedule.metadata["sec_filings_unreadable_count"] == 4
    plain = cat.build_catalyst_schedule(events=(), as_of_ns=AS_OF_OCT14_NS)
    assert schedule.model_dump() == plain.model_dump()
    assert schedule.model_dump_json() == plain.model_dump_json()
    assert cat.CatalystScheduleV1.model_validate_json(schedule.model_dump_json()) == plain
    for restored in (
        copy.copy(schedule),
        copy.deepcopy(schedule),
        pickle.loads(pickle.dumps(schedule)),  # noqa: S301 - generated in this test
    ):
        assert restored.metadata == schedule.metadata
    # A good filing must survive beside unreadable evidence without masking the counts.
    records = pl.read_parquet(filings)
    good = records.tail(1).with_columns(pl.lit("2.02").alias("items"))
    pl.concat([records, good]).write_parquet(filings)
    mixed = feeds.load_unified_catalyst_schedule(
        as_of_ns=AS_OF_OCT14_NS,
        sec_filings_path=filings,
        sec_symbols_path=paths["sec_symbols"],
        ipo_events_path=tmp_path / "none",
        fda_catalysts_path=tmp_path / "none",
        incentive_calendar_path=tmp_path / "none",
        alfred_vintages_path=tmp_path / "none",
    )
    assert mixed.metadata == schedule.metadata
    assert mixed.model_copy(deep=True).metadata == mixed.metadata
    assert copy.deepcopy(mixed).model_dump() == mixed.model_dump()
    assert {event.category for event in mixed.events} == {
        cat.CatalystCategory.SEC_FILING,
        cat.CatalystCategory.EARNINGS_PEAD,
    }


def test_dagster_catalyst_schedule_asset_and_provenance_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duckdb

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")

    # 1. Offline empty materialization
    empty_rep = definitions.catalyst_schedule_asset()
    assert isinstance(empty_rep, dict)
    assert empty_rep["status"] == "offline_empty"
    assert empty_rep["paper_only"] is True
    assert empty_rep["live_execution_enabled"] is False
    assert empty_rep["risk_kernel_sha256_match"] is True
    db = tmp_path / "manifests" / "catalyst_schedule.duckdb"
    with duckdb.connect(str(db), read_only=True) as con:
        assert not con.execute("SELECT * FROM catalyst_events").fetchall()
        assert not con.execute("SELECT * FROM catalyst_citations").fetchall()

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
    assert full_rep["summary"] == finos_doc["summary"]
    assert finos_doc["metadata"]["sec_filings_unreadable_count"] == 1
    with duckdb.connect(str(db), read_only=True) as con:
        stored = {row[0] for row in con.execute("SELECT event_id FROM catalyst_events").fetchall()}
    assert stored == {row["event_id"] for row in finos_doc["openbb_rows"]}
    assert not any(event.startswith("EVT_BASE_") for event in stored)
    assert set(finos_doc["category_counts"]) == {c.value for c in cat.CatalystCategory}
    marker_times = [m["time"] for m in finos_doc["lwc_markers"]]
    assert marker_times == sorted(marker_times)
    assert len(marker_times) == len(finos_doc["openbb_rows"])
    assert all(isinstance(t, int) and 0 < t <= 10_000_000_000 for t in marker_times)

    # The actual published file must exclude sealed and unreadable evidence (B07).
    from tier0_sota.openbb_backend import main as dashboard

    monkeypatch.setattr(dashboard, "MANIFEST_DIR", tmp_path / "manifests")
    served = dashboard.get_catalyst_schedule()
    assert {row["event_id"] for row in served} == {
        row["event_id"] for row in finos_doc["openbb_rows"]
    }
    assert all(
        _iso_ns(row["scheduled_date_utc"]) <= provenance.PREWALL_FIT_MAX_UTC_NS
        or _iso_ns(row["scheduled_date_utc"]) >= _iso_ns("2026-10-16T04:00:00Z")
        for row in served
    )
    assert served and len(served) == full_rep["events_count"]
    assert all(row["known_at_ns"] <= provenance.PREWALL_FIT_MAX_UTC_NS for row in served)
    assert not {"BADTS", "LOOKA"} & {row["symbol"] for row in served}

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
    plain = cat.CatalystScheduleV1.model_validate(sched.model_dump())
    assert plain.model_dump_json() == sched.model_dump_json()
    assert prov_rep["schedule_sha256"] == provenance.compute_canonical_sha256(
        plain.model_dump(mode="json")
    )
    provenance.export_finos_catalyst_schedule(
        sched.model_dump(), output_path=tmp_path / "dump.json"
    )
    from tier0_sota.live import scanner

    # Stop immediately after the actual scanner's V1 validation and PIT check.
    def stop_before_market_read(_ns: int) -> None:
        raise StopIteration

    monkeypatch.setattr(scanner.eng, "classify_us_equity_session_et", stop_before_market_read)
    with pytest.raises(StopIteration):
        scanner.ExtremeMoverScanner().scan(
            now_utc=datetime(2026, 10, 14, 20, tzinfo=UTC), catalyst_schedule=sched.model_dump()
        )
    dumped = provenance.record_catalyst_schedule_provenance(
        sched.model_dump(), manifests_dir=tmp_path / "manifests3", ledger_dir=tmp_path / "ledger3"
    )
    assert dumped["schedule_sha256"] == prov_rep["schedule_sha256"]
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

    # Cross-as_of SEC + IPO merge must not collide on citation_id
    sec_t0 = feeds.load_sec_catalyst_schedule(
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=t0_ns,
    )
    ipo_t1 = feeds.load_ipo_schedule(
        ipo_events_path=paths["ipo_events"],
        sec_filings_path=paths["sec_filings"],
        sec_symbols_path=paths["sec_symbols"],
        as_of_ns=t1_ns,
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
                "2026-09-28T17:00:00Z",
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
                "2026-09-29T17:00:00Z",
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
    )
    fda_t1 = feeds.load_fda_catalyst_schedule(
        fda_catalysts_path=multi_spdx_fda_path,
        as_of_ns=t1_ns,
    )
    # Rename t1 event_ids so both t0 and t1 FDA events merge into one schedule
    fda_t1_distinct = [ev.model_copy(update={"event_id": f"{ev.event_id}_T1"}) for ev in fda_t1]

    merged = cat.build_catalyst_schedule(
        events=[*sec_t0, *ipo_t1, *fda_t0, *fda_t1_distinct],
        as_of_ns=t1_ns,
        prewall_enforced=True,
    )
    assert len(merged.citations) >= 6


def test_falsy_zero_preservation_across_feeds(tmp_path: Path) -> None:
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
                "2026-09-30T17:00:00Z",
                provenance.PREWALL_FIT_MAX_UTC_NS - 100,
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
                "2026-09-30T14:00:00Z",
                provenance.PREWALL_FIT_MAX_UTC_NS - 100,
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
                "2026-09-30T14:00:00Z",
                provenance.PREWALL_FIT_MAX_UTC_NS - 100,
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
        )
        if e.event_id == "EVT_MACRO_ZERO"
    ]
    nonmkt_zero = feeds.load_non_market_incentive_schedule(
        incentive_calendar_path=inc_zero_path,
        as_of_ns=AS_OF_OCT14_NS,
    )
    assert macro_zero[0].impact_score == Decimal("0.00")
    assert nonmkt_zero[0].impact_score == Decimal("0.00")


def test_adverse_underscore_token_matching_and_q4_periodic_window(tmp_path: Path) -> None:
    assert not hasattr(feeds, "project_periodic_sec_windows")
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
                "2026-09-30T17:00:00Z",
                provenance.PREWALL_FIT_MAX_UTC_NS - 100,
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
    )
    assert len(crl_evs) == 1
    assert crl_evs[0].direction == cat.CatalystDirection.SHORT
    assert crl_evs[0].impact_score < Decimal("50")
    assert crl_evs[0].metadata["adverse_deduction_applied"] is True

    paths = _build_m2_fixture_dir(tmp_path / "lake")
    # 4g. Parquet loader now retains F-3 & 8-K Item 3.02 as SHORT (fixes prior blind spot)
    extra_filings = tmp_path / "extra_sec_f3_302.parquet"
    pl.DataFrame(
        [
            (9100004, "2026-09-29", "2026-09-29T15:00:00Z", "F-3", ""),
            (9100004, "2026-09-30", "2026-09-30T15:00:00Z", "8-K", "1.01,3.02"),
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
    )
    assert len(extra_evs) == 2
    assert all(ev.direction == cat.CatalystDirection.SHORT for ev in extra_evs)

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
    exact_ns = _iso_ns("2026-05-01T12:00:00Z") + 123456789
    assert dst_and_subns["parsed"].cast(pl.Int64).to_list() == [None, exact_ns + 1, exact_ns]
