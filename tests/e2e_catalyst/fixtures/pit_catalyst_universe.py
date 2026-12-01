"""Deterministic offline PIT Parquet & JSON builders matching public-tables schemas."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl


def iso_to_ns(iso_timestamp: str) -> int:
    """Convert an ISO-8601 UTC timestamp string into integer nanoseconds since epoch."""
    normalized = iso_timestamp.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.astimezone(UTC).timestamp() * 1_000_000_000)


@dataclass(frozen=True)
class WeekTapeDay:
    """One deterministic trading day bar inside a 5-day Tier-4 scenario tape."""

    session_date: str
    as_of_utc: str
    as_of_ns: int
    vix_close: float
    macro_regime: int
    crash_detected: bool
    prices: dict[str, tuple[float, float, float, float]]  # symbol -> (open, high, low, close)
    active_event_ids: tuple[str, ...]


@dataclass(frozen=True)
class WeekTapeSpec:
    """Deterministic 5-day trading week specification for Tier-4 E2E scenarios."""

    week_id: str
    title: str
    start_date: str
    end_date: str
    days: tuple[WeekTapeDay, ...]


@dataclass(frozen=True)
class PITCatalystUniverseBundle:
    """Materialized temporary PIT Parquet/JSON dataset bundle for E2E tests."""

    root_dir: Path
    sec_filings_path: Path
    sec_symbols_path: Path
    alfred_macro_vintages_path: Path
    ipo_events_path: Path
    fda_catalysts_path: Path
    incentive_calendar_path: Path
    polymarket_odds_path: Path
    week_tapes: dict[str, WeekTapeSpec]


def build_week_tapes() -> dict[str, WeekTapeSpec]:
    """Build 6 deterministic 5-day pre-wall trading week tapes (W1..W6)."""
    return {
        "W1": WeekTapeSpec(
            week_id="W1",
            title="Biotech PDUFA & AdCom Long/Short Binary Lifecycle",
            start_date="2026-09-21",
            end_date="2026-09-25",
            days=(
                WeekTapeDay(
                    session_date="2026-09-21",
                    as_of_utc="2026-09-21T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-09-21T15:30:00Z"),
                    vix_close=16.4,
                    macro_regime=1,
                    crash_detected=False,
                    prices={"BIOT": (42.0, 42.8, 41.7, 42.5), "CRLTX": (18.5, 18.7, 18.1, 18.2)},
                    active_event_ids=("EVT_FDA_001",),
                ),
                WeekTapeDay(
                    session_date="2026-09-22",
                    as_of_utc="2026-09-22T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-09-22T15:30:00Z"),
                    vix_close=17.1,
                    macro_regime=1,
                    crash_detected=False,
                    prices={"BIOT": (42.5, 43.2, 42.1, 42.9), "CRLTX": (18.2, 18.3, 17.8, 17.9)},
                    active_event_ids=("EVT_FDA_001",),
                ),
                WeekTapeDay(
                    session_date="2026-09-23",
                    as_of_utc="2026-09-23T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-09-23T15:30:00Z"),
                    vix_close=18.2,
                    macro_regime=1,
                    crash_detected=False,
                    prices={"BIOT": (42.9, 43.4, 42.6, 43.1), "CRLTX": (17.9, 18.0, 17.4, 17.5)},
                    active_event_ids=("EVT_FDA_001",),
                ),
                WeekTapeDay(
                    session_date="2026-09-24",
                    as_of_utc="2026-09-24T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-09-24T15:30:00Z"),
                    vix_close=16.8,
                    macro_regime=1,
                    crash_detected=False,
                    prices={"BIOT": (46.5, 49.8, 46.2, 49.4), "CRLTX": (17.5, 17.6, 16.9, 17.0)},
                    active_event_ids=("EVT_FDA_001", "EVT_FDA_002"),
                ),
                WeekTapeDay(
                    session_date="2026-09-25",
                    as_of_utc="2026-09-25T19:50:00Z",
                    as_of_ns=iso_to_ns("2026-09-25T19:50:00Z"),
                    vix_close=17.4,
                    macro_regime=1,
                    crash_detected=False,
                    prices={"BIOT": (49.5, 51.2, 49.1, 50.8), "CRLTX": (14.2, 14.4, 13.1, 13.3)},
                    active_event_ids=("EVT_FDA_002", "EVT_FDA_003"),
                ),
            ),
        ),
        "W2": WeekTapeSpec(
            week_id="W2",
            title="FOMC, CPI & Federal Register Tariff / CHIPS Rotation",
            start_date="2026-10-05",
            end_date="2026-10-09",
            days=(
                WeekTapeDay(
                    session_date="2026-10-05",
                    as_of_utc="2026-10-05T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-10-05T15:30:00Z"),
                    vix_close=19.0,
                    macro_regime=0,
                    crash_detected=False,
                    prices={"CHPS": (62.0, 64.5, 61.8, 64.1), "IMPT": (34.0, 34.1, 31.8, 32.0)},
                    active_event_ids=("EVT_NONMKT_TARIFF",),
                ),
                WeekTapeDay(
                    session_date="2026-10-06",
                    as_of_utc="2026-10-06T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-10-06T15:30:00Z"),
                    vix_close=22.4,
                    macro_regime=0,
                    crash_detected=False,
                    prices={"CHPS": (64.2, 65.4, 63.9, 65.0), "IMPT": (31.9, 32.1, 30.7, 30.9)},
                    active_event_ids=("EVT_NONMKT_TARIFF",),
                ),
                WeekTapeDay(
                    session_date="2026-10-07",
                    as_of_utc="2026-10-07T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-10-07T15:30:00Z"),
                    vix_close=26.8,
                    macro_regime=-1,
                    crash_detected=False,
                    prices={"CHPS": (66.0, 68.2, 65.5, 67.9), "IMPT": (30.5, 30.8, 29.1, 29.3)},
                    active_event_ids=("EVT_NONMKT_CHIPS",),
                ),
                WeekTapeDay(
                    session_date="2026-10-08",
                    as_of_utc="2026-10-08T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-10-08T15:30:00Z"),
                    vix_close=24.5,
                    macro_regime=-1,
                    crash_detected=False,
                    prices={"CHPS": (68.0, 69.8, 67.6, 69.2), "IMPT": (29.2, 29.5, 28.4, 28.6)},
                    active_event_ids=("EVT_NONMKT_CHIPS",),
                ),
                WeekTapeDay(
                    session_date="2026-10-09",
                    as_of_utc="2026-10-09T19:50:00Z",
                    as_of_ns=iso_to_ns("2026-10-09T19:50:00Z"),
                    vix_close=23.0,
                    macro_regime=0,
                    crash_detected=False,
                    prices={"CHPS": (69.3, 70.6, 68.9, 70.1), "IMPT": (28.5, 28.8, 27.9, 28.1)},
                    active_event_ids=("EVT_MACRO_CPI",),
                ),
            ),
        ),
        "W3": WeekTapeSpec(
            week_id="W3",
            title="IPO Debut vs 180-Day Lockup Expiry & Dilution Veto",
            start_date="2026-09-28",
            end_date="2026-10-02",
            days=tuple(
                WeekTapeDay(
                    session_date=day_iso,
                    as_of_utc=f"{day_iso}T15:30:00Z",
                    as_of_ns=iso_to_ns(f"{day_iso}T15:30:00Z"),
                    vix_close=15.5 + idx * 0.3,
                    macro_regime=1,
                    crash_detected=False,
                    prices={
                        "ALPH": (
                            24.0 + idx * 0.6,
                            24.8 + idx * 0.7,
                            23.9 + idx * 0.5,
                            24.6 + idx * 0.6,
                        ),
                        "LOCKX": (
                            31.0 - idx * 0.8,
                            31.2 - idx * 0.7,
                            30.1 - idx * 0.9,
                            30.3 - idx * 0.8,
                        ),
                        "DILU": (
                            12.0 - idx * 0.2,
                            12.1 - idx * 0.2,
                            11.7 - idx * 0.2,
                            11.8 - idx * 0.2,
                        ),
                    },
                    active_event_ids=("EVT_IPO_LOCKX", "EVT_IPO_ALPH"),
                )
                for idx, day_iso in enumerate(
                    ("2026-09-28", "2026-09-29", "2026-09-30", "2026-10-01", "2026-10-02")
                )
            ),
        ),
        "W4": WeekTapeSpec(
            week_id="W4",
            title="SEC 8-K, 13D, 13F-HR, DEF 14A, 25-NSE & Pre-Wall Boundary",
            start_date="2026-10-12",
            end_date="2026-10-15",
            days=tuple(
                WeekTapeDay(
                    session_date=day_iso,
                    as_of_utc=f"{day_iso}T18:00:00Z",
                    as_of_ns=iso_to_ns(f"{day_iso}T18:00:00Z"),
                    vix_close=17.8 + idx * 0.4,
                    macro_regime=1,
                    crash_detected=False,
                    prices={
                        "NVDA": (
                            132.0 + idx * 1.5,
                            134.0 + idx * 1.6,
                            131.2 + idx * 1.4,
                            133.5 + idx * 1.5,
                        ),
                        "ACME": (
                            54.0 + idx * 0.9,
                            55.0 + idx * 1.0,
                            53.7 + idx * 0.8,
                            54.8 + idx * 0.9,
                        ),
                        "DELT": (
                            9.5 - idx * 0.6,
                            9.6 - idx * 0.6,
                            8.8 - idx * 0.7,
                            8.9 - idx * 0.7,
                        ),
                    },
                    active_event_ids=("EVT_SEC_NVDA_8K", "EVT_SEC_ACME_13D", "EVT_SEC_DELT_25"),
                )
                for idx, day_iso in enumerate(
                    ("2026-10-12", "2026-10-13", "2026-10-14", "2026-10-15", "2026-10-15")
                )
            ),
        ),
        "W5": WeekTapeSpec(
            week_id="W5",
            title="Flash Crash Circuit Breaker & Broker Fault Injection",
            start_date="2026-10-05",
            end_date="2026-10-09",
            days=(
                WeekTapeDay(
                    session_date="2026-10-05",
                    as_of_utc="2026-10-05T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-10-05T15:30:00Z"),
                    vix_close=18.0,
                    macro_regime=1,
                    crash_detected=False,
                    prices={"NVDA": (130.0, 131.5, 129.5, 131.0), "SQQQ": (10.0, 10.1, 9.8, 9.9)},
                    active_event_ids=("EVT_MACRO_FOMC",),
                ),
                WeekTapeDay(
                    session_date="2026-10-06",
                    as_of_utc="2026-10-06T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-10-06T15:30:00Z"),
                    vix_close=33.0,
                    macro_regime=-1,
                    crash_detected=True,
                    prices={"NVDA": (124.0, 124.5, 118.0, 119.0), "SQQQ": (10.8, 11.6, 10.7, 11.4)},
                    active_event_ids=("EVT_NONMKT_TARIFF",),
                ),
                WeekTapeDay(
                    session_date="2026-10-07",
                    as_of_utc="2026-10-07T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-10-07T15:30:00Z"),
                    vix_close=34.2,
                    macro_regime=-1,
                    crash_detected=True,
                    prices={"NVDA": (118.5, 120.0, 117.2, 118.0), "SQQQ": (11.5, 12.1, 11.4, 12.0)},
                    active_event_ids=("EVT_NONMKT_TARIFF",),
                ),
                WeekTapeDay(
                    session_date="2026-10-08",
                    as_of_utc="2026-10-08T15:30:00Z",
                    as_of_ns=iso_to_ns("2026-10-08T15:30:00Z"),
                    vix_close=29.0,
                    macro_regime=-1,
                    crash_detected=False,
                    prices={"NVDA": (118.5, 121.0, 118.0, 120.5), "SQQQ": (11.8, 12.0, 11.3, 11.4)},
                    active_event_ids=("EVT_MACRO_CPI",),
                ),
                WeekTapeDay(
                    session_date="2026-10-09",
                    as_of_utc="2026-10-09T19:50:00Z",
                    as_of_ns=iso_to_ns("2026-10-09T19:50:00Z"),
                    vix_close=25.0,
                    macro_regime=0,
                    crash_detected=False,
                    prices={"NVDA": (120.8, 122.4, 120.2, 121.9), "SQQQ": (11.3, 11.5, 11.0, 11.1)},
                    active_event_ids=("EVT_MACRO_CPI",),
                ),
            ),
        ),
        "W6": WeekTapeSpec(
            week_id="W6",
            title="Full-Stack R1->R3->R4->R2 Grand HTML SOTA & Judge Audit",
            start_date="2026-10-12",
            end_date="2026-10-15",
            days=tuple(
                WeekTapeDay(
                    session_date=day_iso,
                    as_of_utc=f"{day_iso}T19:00:00Z",
                    as_of_ns=iso_to_ns(f"{day_iso}T19:00:00Z"),
                    vix_close=18.2,
                    macro_regime=1,
                    crash_detected=False,
                    prices={
                        "BIOT": (
                            48.0 + idx * 0.5,
                            49.0 + idx * 0.6,
                            47.5 + idx * 0.4,
                            48.6 + idx * 0.5,
                        ),
                        "CHPS": (
                            67.0 + idx * 0.7,
                            68.0 + idx * 0.7,
                            66.5 + idx * 0.6,
                            67.7 + idx * 0.7,
                        ),
                        "NVDA": (
                            134.0 + idx * 1.1,
                            135.5 + idx * 1.1,
                            133.2 + idx * 1.0,
                            135.0 + idx * 1.1,
                        ),
                    },
                    active_event_ids=(
                        "EVT_IPO_ALPH",
                        "EVT_SEC_NVDA_8K",
                        "EVT_FDA_002",
                        "EVT_MACRO_CPI",
                        "EVT_NONMKT_CHIPS",
                    ),
                )
                for idx, day_iso in enumerate(
                    ("2026-10-12", "2026-10-13", "2026-10-14", "2026-10-15", "2026-10-15")
                )
            ),
        ),
    }


def build_pit_catalyst_lake(root_dir: Path) -> PITCatalystUniverseBundle:
    """Create deterministic PIT Parquet & JSON datasets inside ``root_dir``."""
    root_dir.mkdir(parents=True, exist_ok=True)

    sec_symbols_df = pl.DataFrame(
        [
            (9000001, "NVDA", "NASDAQ", "NVIDIA CORP", "3674", "Large accelerated", "operating"),
            (9000002, "ACME", "NYSE", "ACME INDUSTRIALS", "3559", "Accelerated", "operating"),
            (9000003, "BETA", "NASDAQ", "BETA ANALYTICS", "7372", "Large accelerated", "operating"),
            (9000004, "GAMM", "NYSE", "GAMMA HOLDINGS", "3714", "Accelerated", "operating"),
            (9000005, "DELT", "NYSE", "DELTA LEGACY", "5331", "Non-accelerated", "operating"),
            (
                9000006,
                "DILU",
                "NASDAQ",
                "DILUTIVE THERAP",
                "2834",
                "Smaller reporting",
                "operating",
            ),
            (
                9000007,
                "ALPH",
                "NASDAQ",
                "ALPHA QUANTUM IPO",
                "3674",
                "Emerging growth",
                "operating",
            ),
            (9000008, "LOCKX", "NYSE", "LOCKUP EXPIRY", "7370", "Emerging growth", "operating"),
            (
                9000009,
                "WITHD",
                "NASDAQ",
                "WITHDRAWN BIOTECH",
                "2836",
                "Emerging growth",
                "operating",
            ),
            (9000010, "BIOT", "NASDAQ", "BIOT ONCOLOGY", "2834", "Accelerated", "operating"),
            (9000011, "NM901", "NYSE", "EXHIBIT ONLY", "4813", "Accelerated", "operating"),
            (9000012, "LOOKA", "NASDAQ", "LOOKAHEAD TRAP", "7371", "Accelerated", "operating"),
            (9000013, "POSTW", "NASDAQ", "POSTWALL TRAP", "3577", "Emerging growth", "operating"),
            (9000014, "BADTS", "NYSE", "BAD TIMESTAMP", "3841", "Accelerated", "operating"),
            (9000015, "CRLTX", "NASDAQ", "CRL THERAPEUTICS", "2834", "Accelerated", "operating"),
            (9000016, "CHPS", "NASDAQ", "DOMESTIC CHIPS", "3674", "Large accelerated", "operating"),
            (9000017, "IMPT", "NYSE", "IMPORT RETAIL", "5331", "Large accelerated", "operating"),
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
    sec_symbols_path = root_dir / "sec_symbols.parquet"
    sec_symbols_df.write_parquet(sec_symbols_path)

    sec_filings_df = pl.DataFrame(
        [
            (9000001, "2026-10-12", "2026-10-12T20:15:00.000Z", "8-K", "2.02,7.01,8.01,9.01"),
            (9000002, "2026-10-12", "2026-10-12T14:00:00.000Z", "SC 13D", ""),
            (9000003, "2026-10-08", "2026-10-08T16:30:00.000Z", "SC 13G", ""),
            (9000003, "2026-10-13", "2026-10-13T16:05:00.000Z", "13F-HR", ""),
            (9000004, "2026-10-13", "2026-10-13T12:00:00.000Z", "DEF 14A", ""),
            (9000005, "2026-10-14", "2026-10-14T11:30:00.000Z", "25-NSE", ""),
            (9000006, "2026-10-01", "2026-10-01T15:00:00.000Z", "S-3", ""),
            (9000006, "2026-10-06", "2026-10-06T13:00:00.000Z", "424B5", ""),
            (9000007, "2026-06-01", "2026-06-01T12:00:00.000Z", "S-1", ""),
            (9000007, "2026-07-01", "2026-07-01T12:00:00.000Z", "S-1/A", ""),
            (9000007, "2026-07-01", "2026-07-01T15:30:00.000Z", "S-1/A", ""),
            (9000007, "2026-07-14", "2026-07-14T21:30:00.000Z", "424B4", ""),
            (9000007, "2026-07-14", "2026-07-14T22:00:00.000Z", "EFFECT", ""),
            (9000008, "2026-04-01", "2026-04-01T21:30:00.000Z", "424B4", ""),
            (9000009, "2026-08-01", "2026-08-01T12:00:00.000Z", "S-1", ""),
            (9000009, "2026-09-01", "2026-09-01T16:00:00.000Z", "RW", ""),
            (9000010, "2026-09-21", "2026-09-21T12:30:00.000Z", "8-K", "7.01,8.01"),
            (9000011, "2026-10-12", "2026-10-12T18:00:00.000Z", "8-K", "9.01"),
            (9000012, "2026-10-14", "2026-10-14T20:00:01.000Z", "8-K", "2.02,9.01"),
            (9000013, "2026-10-16", "2026-10-16T00:00:01.000Z", "424B4", ""),
            (9000014, "2026-10-10", "", "8-K", "8.01"),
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
    sec_filings_path = root_dir / "sec_filings.parquet"
    sec_filings_df.write_parquet(sec_filings_path)

    alfred_df = pl.DataFrame(
        [
            ("CPIAUCSL", date(2026, 8, 1), date(2026, 9, 15), 320.4),
            ("CPIAUCSL", date(2026, 8, 1), date(2026, 10, 13), 320.9),
            ("CPIAUCSL", date(2026, 9, 1), date(2026, 10, 13), 321.5),
            ("CPIAUCSL", date(2026, 9, 1), date(2026, 10, 20), 322.1),
            ("FEDFUNDS", date(2026, 9, 1), date(2026, 9, 16), 4.25),
            ("FEDFUNDS", date(2026, 9, 1), date(2026, 10, 14), 4.25),
            ("UNRATE", date(2026, 9, 1), date(2026, 10, 2), 4.1),
            ("BAMLH0A0HYM2", date(2026, 10, 12), date(2026, 10, 14), 3.65),
        ],
        schema={
            "series_id": pl.String,
            "observation_date": pl.Date,
            "vintage_date": pl.Date,
            "value": pl.Float64,
        },
        orient="row",
    )
    alfred_macro_vintages_path = root_dir / "alfred_macro_vintages.parquet"
    alfred_df.write_parquet(alfred_macro_vintages_path)

    ipo_df = pl.DataFrame(
        [
            (
                9000007,
                "ALPH",
                "ALPHA QUANTUM IPO CORP",
                "NASDAQ",
                "424B4",
                "2026-07-14",
                "2026-07-14T21:30:00Z",
                iso_to_ns("2026-07-14T21:30:00Z"),
                "2026-07-15",
                180,
                "2027-01-11",
                24.0,
                False,
            ),
            (
                9000008,
                "LOCKX",
                "LOCKUP EXPIRY TECH",
                "NYSE",
                "424B4",
                "2026-04-01",
                "2026-04-01T21:30:00Z",
                iso_to_ns("2026-04-01T21:30:00Z"),
                "2026-04-02",
                180,
                "2026-09-28",
                19.5,
                False,
            ),
            (
                9000018,
                "HOLIX",
                "HOLIDAY ROLL IPO INC",
                "NYSE",
                "424B4",
                "2026-04-06",
                "2026-04-06T21:30:00Z",
                iso_to_ns("2026-04-06T21:30:00Z"),
                "2026-04-07",
                180,
                "2026-10-05",
                21.0,
                False,
            ),
            (
                9000009,
                "WITHD",
                "WITHDRAWN BIOTECH INC",
                "NASDAQ",
                "RW",
                "2026-09-01",
                "2026-09-01T16:00:00Z",
                iso_to_ns("2026-09-01T16:00:00Z"),
                "",
                180,
                "",
                0.0,
                True,
            ),
            (
                9000013,
                "POSTW",
                "POSTWALL TRAP CORP",
                "NASDAQ",
                "424B4",
                "2026-10-16",
                "2026-10-16T00:00:01Z",
                iso_to_ns("2026-10-16T00:00:01Z"),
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
    ipo_events_path = root_dir / "ipo_events.parquet"
    ipo_df.write_parquet(ipo_events_path)

    fda_df = pl.DataFrame(
        [
            (
                "EVT_FDA_001",
                "BIOT",
                9000010,
                "2834",
                "ADCOM",
                "NCT09990001",
                "PHASE3",
                "COMPLETED",
                "2026-09-24T17:00:00Z",
                iso_to_ns("2026-09-01T12:00:00Z"),
                11,
                2,
                94.0,
                "Oncology AdCom favorable 11-2 vote for BIOT NDA",
                "openfda-cder-adcom",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_002",
                "BIOT",
                9000010,
                "2834",
                "PDUFA",
                "NCT09990001",
                "PHASE3",
                "ACTIVE_REVIEW",
                "2026-10-08T20:00:00Z",
                iso_to_ns("2026-09-01T12:00:00Z"),
                11,
                2,
                94.0,
                "PDUFA target action date following 11-2 AdCom backing",
                "openfda-pdufa-calendar",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_003",
                "CRLTX",
                9000015,
                "2834",
                "PDUFA_CRL",
                "NCT09990002",
                "PHASE3",
                "CLINICAL_HOLD",
                "2026-09-25T12:00:00Z",
                iso_to_ns("2026-09-10T12:00:00Z"),
                2,
                10,
                32.0,
                "Complete Response Letter and clinical hold investigation",
                "openfda-cder-notices",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_004",
                "SPLTX",
                9000019,
                "2834",
                "ADCOM",
                "NCT09990003",
                "PHASE3",
                "ACTIVE_REVIEW",
                "2026-10-02T17:00:00Z",
                iso_to_ns("2026-09-12T12:00:00Z"),
                6,
                6,
                55.0,
                "Split 6-6 AdCom panel vote on efficacy endpoint",
                "openfda-cder-adcom",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_005",
                "TERMX",
                9000020,
                "2834",
                "TRIAL_READOUT",
                "NCT09990004",
                "PHASE3",
                "TERMINATED",
                "2026-09-30T12:00:00Z",
                iso_to_ns("2026-09-18T12:00:00Z"),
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
                9000021,
                "2834",
                "PDUFA",
                "NCT09990005",
                "PHASE3",
                "ACTIVE_REVIEW",
                "2026-10-08T20:00:00Z",
                iso_to_ns("2026-09-01T12:00:00Z"),
                0,
                0,
                76.0,
                "Initial PDUFA target action date prior to extension",
                "openfda-pdufa-calendar",
                "CC0-1.0",
            ),
            (
                "EVT_FDA_006",
                "RESCH",
                9000021,
                "2834",
                "PDUFA",
                "NCT09990005",
                "PHASE3",
                "EXTENDED",
                "2027-01-08T20:00:00Z",
                iso_to_ns("2026-10-05T12:00:00Z"),
                0,
                0,
                65.0,
                "Rescheduled PDUFA target action date after 3-month extension",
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
    fda_catalysts_path = root_dir / "fda_catalysts.parquet"
    fda_df.write_parquet(fda_catalysts_path)

    incentive_df = pl.DataFrame(
        [
            (
                "EVT_MACRO_FOMC",
                None,
                "MACRO",
                "MACRO_INCENTIVE",
                "FOMC_RATE_DECISION",
                "Federal Reserve FOMC Rate Decision",
                "2026-09-16T18:00:00Z",
                iso_to_ns("2026-01-05T12:00:00Z"),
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
                "XNYS Quarterly Triple Witching OPEX",
                "2026-09-18T20:00:00Z",
                iso_to_ns("2026-01-05T12:00:00Z"),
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
                "BLS Consumer Price Index Release",
                "2026-10-13T12:30:00Z",
                iso_to_ns("2026-01-10T12:00:00Z"),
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
                "Federal Register Section 301 Final Tariff Rule",
                "2026-10-05T12:00:00Z",
                iso_to_ns("2026-10-02T12:00:00Z"),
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
                "USASpending CHIPS Act Domestic Foundry Award",
                "2026-10-07T13:00:00Z",
                iso_to_ns("2026-10-04T12:00:00Z"),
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
                "Sector-Scoped Semiconductor Equipment Subsidy",
                "2026-10-08T12:00:00Z",
                iso_to_ns("2026-10-04T15:00:00Z"),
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
                "Non-OSI Licensed Commercial Feed Trap",
                "2026-10-10T12:00:00Z",
                iso_to_ns("2026-10-01T12:00:00Z"),
                "LONG",
                65.0,
                False,
                "non-osi-vendor-trap",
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
    incentive_calendar_path = root_dir / "incentive_calendar.parquet"
    incentive_df.write_parquet(incentive_calendar_path)

    polymarket_payload: list[dict[str, Any]] = [
        {
            "market_id": "PM_FOMC_CUT_2026_09",
            "event_id": "EVT_MACRO_FOMC",
            "question": "Will the FOMC cut rates at the September 2026 meeting?",
            "probability": 0.78,
            "volume_usd": 1250000.0,
            "known_at_ns": iso_to_ns("2026-09-15T18:00:00Z"),
            "as_of_ns_ref": iso_to_ns("2026-09-16T12:00:00Z"),
            "source_repo": "BrainDAO/mcp-polymarket",
            "spdx_license": "MIT",
        },
        {
            "market_id": "PM_TRAP_FUTURE_LOOKAHEAD",
            "event_id": "EVT_MACRO_CPI",
            "question": "Future lookahead trap snapshot after as_of",
            "probability": 0.91,
            "volume_usd": 500000.0,
            "known_at_ns": iso_to_ns("2026-10-14T20:00:05Z"),
            "as_of_ns_ref": iso_to_ns("2026-10-14T20:00:00Z"),
            "source_repo": "BrainDAO/mcp-polymarket",
            "spdx_license": "MIT",
        },
        {
            "market_id": "PM_TRAP_ZERO_LIQUIDITY",
            "event_id": "EVT_FDA_002",
            "question": "Zero liquidity prediction market trap",
            "probability": 0.99,
            "volume_usd": 0.0,
            "known_at_ns": iso_to_ns("2026-10-01T12:00:00Z"),
            "as_of_ns_ref": iso_to_ns("2026-10-07T12:00:00Z"),
            "source_repo": "BrainDAO/mcp-polymarket",
            "spdx_license": "MIT",
        },
    ]
    polymarket_odds_path = root_dir / "polymarket_odds.json"
    polymarket_odds_path.write_text(json.dumps(polymarket_payload, indent=2), encoding="utf-8")

    return PITCatalystUniverseBundle(
        root_dir=root_dir,
        sec_filings_path=sec_filings_path,
        sec_symbols_path=sec_symbols_path,
        alfred_macro_vintages_path=alfred_macro_vintages_path,
        ipo_events_path=ipo_events_path,
        fda_catalysts_path=fda_catalysts_path,
        incentive_calendar_path=incentive_calendar_path,
        polymarket_odds_path=polymarket_odds_path,
        week_tapes=build_week_tapes(),
    )
