"""Offline point-in-time catalyst and incentive feeds (ADR-0043 L1)."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Self
from zoneinfo import ZoneInfo

import polars as pl
from pydantic import Field, field_validator

from tier0_sota.catalysts import (
    _SYMBOL_RE,
    CatalystCategory,
    CatalystDirection,
    CatalystEventV1,
    CatalystScheduleV1,
    UpstreamCitationV1,
    assert_catalyst_pit_safe,
    build_catalyst_schedule,
    is_allowed_spdx_and_source,
)
from tier0_sota.discovery import (
    DEFAULT_MARKET_DATA_ROOT,
    DISCOVERY_WALL_ISO,
    PreWallViolationError,
    get_xnys_calendar,
)
from tier0_sota.provenance import (
    EDGAR_POPULATION_V2_SCHEMA,
    PREWALL_FIT_MAX_DATE,
    PREWALL_FIT_MAX_UTC_NS,
    PREWALL_MAX_DATE,
    EdgarFilingPopulationV2,
)

# ---------------------------------------------------------------------------
# Stockbee EP Rubrics & SEC / FDA Taxonomies
# ---------------------------------------------------------------------------

EP_CATALYST_BASE_SCORES: dict[str, int] = {
    "guidance_raise": 95,
    "fda_approval": 94,
    "earnings": 88,
    "m_and_a": 84,
    "regulatory_approval": 82,
    "major_contract": 76,
    "major_partnership": 72,
    "product_launch": 66,
    "short_squeeze": 58,
    "analyst_upgrade": 54,
    "story_theme": 50,
    "unknown": 35,
}
EP_TYPE_BY_CATALYST: dict[str, str] = {
    "earnings": "EARNINGS_EP",
    "guidance_raise": "GUIDANCE_EP",
    "m_and_a": "M_AND_A_EP",
    "fda_approval": "FDA_EP",
    "regulatory_approval": "REGULATORY_EP",
    "major_contract": "CONTRACT_EP",
    "major_partnership": "PARTNERSHIP_EP",
    "analyst_upgrade": "ANALYST_EP",
    "product_launch": "PRODUCT_EP",
    "short_squeeze": "SQUEEZE_EP",
    "story_theme": "STORY_EP",
    "unknown": "UNCLASSIFIED_EP",
}
_GAME_CHANGE_RE = re.compile(
    r"\b(first|record|accelerat|inflect|turnaround|transform|breakthrough|favorable)\b",
    re.IGNORECASE,
)
_ADVERSE_CATALYST_RE = re.compile(
    r"\b(secondary offering|dilution|investigation|downgrade|lawsuit|resignation|"
    r"crl|complete response letter|clinical hold|terminated|termination|futility|"
    r"rejection|rejected|halt|suspended|delist)\b",
    re.IGNORECASE,
)

_IPO_SEC_FORMS: frozenset[str] = frozenset(
    {"S-1", "S-1/A", "F-1", "F-1/A", "424B4", "CERT", "EFFECT", "RW"}
)
_EXPANDED_SEC_FORMS: frozenset[str] = frozenset(
    {
        "8-K",
        "8-K/A",
        "10-Q",
        "10-Q/A",
        "10-K",
        "10-K/A",
        "4",
        "4/A",
        "SC 13D",
        "SC 13D/A",
        "SC 13G",
        "SC 13G/A",
        "13F-HR",
        "13F-HR/A",
        "DEF 14A",
        "DEFA14A",
        "25",
        "25-NSE",
        "S-3",
        "S-3/A",
        "S-3ASR",
        "S-3MEF",
        "F-3",
        "F-3/A",
        "F-3ASR",
        "424B5",
        "S-1",
        "S-1/A",
        "F-1",
        "F-1/A",
        "424B4",
        "CERT",
        "EFFECT",
        "RW",
    }
)
_MATERIAL_8K_ITEMS: frozenset[str] = frozenset(
    {
        "1.01",
        "1.02",
        "1.03",
        "2.01",
        "2.02",
        "2.03",
        "2.04",
        "2.05",
        "2.06",
        "3.01",
        "3.02",
        "4.01",
        "4.02",
        "5.01",
        "5.02",
        "7.01",
        "8.01",
    }
)

_SEC_EASTERN_TZ = ZoneInfo("America/New_York")
_SEC_8K_ITEM_CODE_RE = re.compile(r"\b([1-9]\.\d{2})\b")
# Polars (Rust regex `\d` is Unicode): explicit ASCII `[0-9]`, bounded fields, and a
# 1970..2259 year window so chrono `Datetime("ns")` int64 can never wrap (e.g. 2611 -> 2026).
_PL_Y = r"(?:19[7-9][0-9]|20[0-9]{2}|21[0-9]{2}|22[0-5][0-9])"
_PL_MO = r"(?:0[1-9]|1[0-2])"
_PL_D = r"(?:0[1-9]|[12][0-9]|3[01])"
_PL_H = r"(?:[01][0-9]|2[0-3])"
_PL_MS = r"[0-5][0-9]"
_PL_TZ = r"(?:[Zz]|[+-](?:[01][0-9]|2[0-3])(?::?[0-5][0-9])?)"
_PL_EXT_TZ_RE = (
    rf"^{_PL_Y}-{_PL_MO}-{_PL_D}[Tt ]{_PL_H}:{_PL_MS}(?::{_PL_MS}(?:[.,][0-9]+)?)?{_PL_TZ}$"
)
_PL_BASIC_TZ_RE = (
    rf"^{_PL_Y}{_PL_MO}{_PL_D}[Tt ]{_PL_H}{_PL_MS}(?:{_PL_MS}(?:[.,][0-9]+)?)?{_PL_TZ}$"
)
_PL_EXT_NAIVE_RE = rf"^{_PL_Y}-{_PL_MO}-{_PL_D}[Tt ]{_PL_H}:{_PL_MS}:{_PL_MS}(?:[.,][0-9]+)?$"
_PL_SEC14_RE = rf"^{_PL_Y}{_PL_MO}{_PL_D}{_PL_H}{_PL_MS}{_PL_MS}$"
# Hard UTC window for every Polars-parsed `accepted` value (typed, integer, or string):
# strictly after the Unix epoch and
# no later than 2259-12-31T23:59:59.999999Z (inside int64 `Datetime("ns")` range).
_PL_EPOCH_UTC_DT = datetime(1970, 1, 1, tzinfo=UTC)
_PL_MAX_UTC_DT = datetime(2259, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
_PL_MAX_UTC_NS = ((_PL_MAX_UTC_DT - _PL_EPOCH_UTC_DT) // timedelta(microseconds=1)) * 1_000 + 999
_DILUTIVE_8K_ITEMS: frozenset[str] = frozenset({"3.02"})
_ADVERSE_8K_ITEMS: frozenset[str] = frozenset({"1.03", "3.01", "4.02"})
# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


def _ns_to_utc_iso_exact(ts_ns: int) -> str:
    """Format exact integer UTC epoch nanoseconds into ISO-8601 preserving sub-us ns."""
    sec, sub_ns = divmod(ts_ns, 1_000_000_000)
    dt = _EPOCH_UTC + timedelta(seconds=sec)
    base = (
        f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}"
    )
    if sub_ns == 0:
        return f"{base}+00:00"
    if sub_ns % 1_000 == 0:
        return f"{base}.{sub_ns // 1_000:06d}+00:00"
    return f"{base}.{sub_ns:09d}+00:00"


def _ns_to_utc_dt(ts_ns: int) -> datetime:
    sec, rem_ns = divmod(int(ts_ns), 1_000_000_000)
    return datetime.fromtimestamp(sec, tz=UTC).replace(microsecond=rem_ns // 1_000)


def _dt_to_ns(dt: datetime) -> int:
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    delta = utc_dt - _EPOCH_UTC
    return ((delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1_000


def _roll_xnys_session(day: date, *, direction: Literal["next", "previous"]) -> date:
    """Roll a calendar date to an active XNYS session without importing pandas."""
    xnys = get_xnys_calendar()
    return xnys.date_to_session(day.isoformat(), direction=direction).date()


def _decimal_score(value: float) -> Decimal:
    clamped = max(0.0, min(100.0, float(value)))
    return Decimal(str(round(clamped, 2))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _extract_float(raw: Any, default: float) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, str) and not raw.strip():
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("_") or "NA"


def _build_citation(
    *,
    citation_id: str,
    source_name: str,
    source_repo_or_api: str,
    source_url: str,
    spdx_license: str,
    pinned_ref_or_version: str,
    retrieved_at_utc: datetime,
) -> UpstreamCitationV1:
    utc_retrieved = (
        retrieved_at_utc.astimezone(UTC)
        if retrieved_at_utc.tzinfo is not None
        else retrieved_at_utc.replace(tzinfo=UTC)
    )
    qualifier_payload = "\x1f".join(
        (
            citation_id,
            source_name,
            source_repo_or_api,
            source_url,
            spdx_license,
            pinned_ref_or_version,
            utc_retrieved.isoformat(),
        )
    )
    digest = hashlib.sha256(qualifier_payload.encode("utf-8")).hexdigest()[:10]
    return UpstreamCitationV1(
        citation_id=f"{citation_id}-{digest}",
        source_name=source_name,
        source_repo_or_api=source_repo_or_api,
        source_url=source_url,
        spdx_license=spdx_license,
        pinned_ref_or_version=pinned_ref_or_version,
        retrieved_at_utc=utc_retrieved,
    )


def _citation_for_sec(as_of_dt: datetime) -> UpstreamCitationV1:
    return _build_citation(
        citation_id="cit-sec-edgartools-v1",
        source_name="SEC EDGAR Filings",
        source_repo_or_api="dgunning/edgartools",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
        spdx_license="MIT",
        pinned_ref_or_version="6.4.0",
        retrieved_at_utc=as_of_dt,
    )


def _citation_for_fda(source_label: str, spdx: str, as_of_dt: datetime) -> UpstreamCitationV1:
    lower = source_label.lower()
    if "clinicaltrials" in lower:
        url = "https://clinicaltrials.gov/api/v2/studies"
        repo = "clinicaltrials-gov-v2"
    else:
        url = "https://open.fda.gov/"
        repo = source_label
    return _build_citation(
        citation_id=f"cit-fda-{_slug(source_label).lower()}",
        source_name=source_label,
        source_repo_or_api=repo,
        source_url=url,
        spdx_license=spdx,
        pinned_ref_or_version="v2",
        retrieved_at_utc=as_of_dt,
    )


def _citation_for_incentive(
    source_label: str,
    spdx: str,
    as_of_dt: datetime,
) -> UpstreamCitationV1:
    lower = source_label.lower()
    if "federal-register" in lower:
        url = "https://www.federalregister.gov/api/v1/"
    elif "usaspending" in lower:
        url = "https://api.usaspending.gov/"
    elif "alfred" in lower or "fred" in lower:
        url = "https://alfred.stlouisfed.org/"
    elif "exchange-calendars" in lower or "xnys" in lower:
        url = "https://github.com/gerrymanoim/exchange_calendars"
    elif "fomc" in lower or "federal-reserve" in lower:
        url = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
    elif "polymarket" in lower:
        url = "https://github.com/BrainDAO/mcp-polymarket"
    elif "alpaca" in lower:
        url = "https://github.com/alpacahq/alpaca-py"
    else:
        url = "https://www.bls.gov/schedule/news_release/cpi.htm"
    return _build_citation(
        citation_id=f"cit-inc-{_slug(source_label).lower()}",
        source_name=source_label,
        source_repo_or_api=source_label,
        source_url=url,
        spdx_license=spdx,
        pinned_ref_or_version="v1",
        retrieved_at_utc=as_of_dt,
    )


def _load_symbol_lookup(df: pl.DataFrame) -> dict[int, dict[str, str]]:
    return {
        row["cik"]: {
            "symbol": row["symbol"].strip().upper(),
            "sic": (row.get("sic") or "0000").strip() or "0000",
        }
        for row in df.iter_rows(named=True)
    }


# ---------------------------------------------------------------------------
# Feature 5 Helper: Stockbee Episodic Pivot (EP) Rubric Scorer
# ---------------------------------------------------------------------------


def score_stockbee_ep_catalyst(
    *,
    catalyst_type: str = "fda_approval",
    headline: str = "",
    ep_rubric_base: float | None = None,
    grade: str | None = None,
    price_stats: Mapping[str, float] | None = None,
    adcom_vote_yes: int | None = None,
    adcom_vote_no: int | None = None,
    status: str = "",
) -> dict[str, Any]:
    """Score a Stockbee Day-1 Episodic Pivot (0..100) with negative/fade deductions."""
    norm_type = catalyst_type.strip().lower().replace("-", "_").replace(" ", "_")
    base = (
        float(ep_rubric_base)
        if ep_rubric_base is not None
        else float(EP_CATALYST_BASE_SCORES.get(norm_type, 35))
    )
    ep_type = EP_TYPE_BY_CATALYST.get(norm_type, "UNCLASSIFIED_EP")

    text = re.sub(r"_+", " ", f"{headline} {status}").strip()
    if grade and grade.upper() in {"A", "B", "C", "D"}:
        base += {"A": 8.0, "B": 4.0, "C": 0.0, "D": -4.0}[grade.upper()]
    if _GAME_CHANGE_RE.search(text):
        base += 6.0
    adverse_hit = bool(_ADVERSE_CATALYST_RE.search(text))
    if adverse_hit:
        base -= 12.0

    # AdCom vote polarity adjustment
    vote_split = False
    if (
        adcom_vote_yes is not None
        and adcom_vote_no is not None
        and (adcom_vote_yes + adcom_vote_no) > 0
    ):
        if adcom_vote_yes == adcom_vote_no:
            vote_split = True
            base = min(base, 58.0)
        elif adcom_vote_yes < adcom_vote_no:
            adverse_hit = True
            base = min(base - 10.0, 42.0)

    if adverse_hit:
        base = min(base, 45.0)

    base = max(0.0, min(100.0, base))

    if price_stats is None:
        # Catalyst-only pre-event assessment preserves full rubric quality for FDA_EP / Day-1 watch
        composite = round(base, 2)
        state = "CATALYST_WATCH" if composite >= 55.0 and not adverse_hit else "REJECT"
    else:
        catalyst_quality = base * 0.35
        raw_move = price_stats.get("day_gain_pct")
        if raw_move is None:
            raw_move = price_stats.get("gap_pct")
        move = _extract_float(raw_move, 0.0)
        gap_pct = _extract_float(price_stats.get("gap_pct"), 0.0)
        close_loc = _extract_float(price_stats.get("close_location_pct"), 50.0)
        range_pct = _extract_float(price_stats.get("range_pct"), 0.0)
        pa = 0.0
        if move >= 12.0:
            pa += 12.0
        elif move >= 8.0:
            pa += 10.0
        elif move >= 4.0:
            pa += 8.0
        elif move >= 2.0:
            pa += 4.0
        if gap_pct >= 4.0:
            pa += 4.0
        elif gap_pct >= 2.0:
            pa += 2.0
        if close_loc >= 80.0:
            pa += 4.0
        elif close_loc >= 60.0:
            pa += 2.0
        elif close_loc < 40.0:
            pa -= 4.0
        if range_pct >= 6.0:
            pa += 2.0
        price_action = max(0.0, min(20.0, pa))

        vol_ratio = _extract_float(price_stats.get("volume_ratio"), 0.0)
        vol = _extract_float(price_stats.get("volume"), 0.0)
        if vol_ratio >= 10.0:
            vs = 20.0
        elif vol_ratio >= 5.0:
            vs = 17.0
        elif vol_ratio >= 3.0:
            vs = 14.0
        elif vol_ratio >= 1.5:
            vs = 8.0
        elif vol >= 9_000_000:
            vs = 14.0
        elif vol >= 1_000_000:
            vs = 8.0
        elif vol >= 300_000:
            vs = 4.0
        else:
            vs = 3.0
        if vol >= 9_000_000 and vs < 20.0:
            vs = min(20.0, vs + 3.0)

        prior_20d = price_stats.get("prior_20d_return_pct")
        if prior_20d is None:
            neg = 5.0
        elif prior_20d <= 5.0:
            neg = 8.0
        elif prior_20d <= 15.0:
            neg = 6.0
        elif prior_20d <= 30.0:
            neg = 3.0
        else:
            neg = 1.0
        mkt_cap = price_stats.get("market_cap")
        if mkt_cap is not None:
            if mkt_cap < 10_000_000_000:
                neg += 2.0
            elif mkt_cap > 100_000_000_000:
                neg -= 1.0
        neglect = max(0.0, min(10.0, neg))

        dvol = _extract_float(price_stats.get("dollar_volume"), 0.0)
        price = _extract_float(price_stats.get("close"), 10.0)
        if dvol >= 50_000_000:
            liq = 10.0
        elif dvol >= 10_000_000:
            liq = 8.0
        elif dvol >= 2_000_000:
            liq = 4.0
        elif vol >= 1_000_000:
            liq = 7.0
        else:
            liq = 3.0
        if price < 5.0:
            liq = min(3.0, liq)

        risk_pct = price_stats.get("risk_pct_to_low")
        if risk_pct is None:
            rd = 2.0
        elif risk_pct <= 4.0:
            rd = 5.0
        elif risk_pct <= 7.0:
            rd = 3.5
        elif risk_pct <= 10.0:
            rd = 1.5
        else:
            rd = 0.0

        composite = round(catalyst_quality + price_action + vs + neglect + liq + rd, 2)
        if close_loc < 30.0 and composite >= 55.0:
            composite = max(0.0, round(composite - 8.0, 2))
        if adverse_hit:
            composite = min(composite, 45.0)
        vol_confirmed = vol_ratio >= 1.5 or vol >= 1_000_000
        weak_close = close_loc < 40.0
        risk_wide = risk_pct is not None and risk_pct > 10.0
        if composite >= 85.0 and move >= 4.0 and vol_confirmed and not weak_close and not risk_wide:
            state = "ACTIONABLE_DAY1"
        elif (
            composite >= 75.0 and move >= 4.0 and vol_confirmed and not weak_close and not risk_wide
        ):
            state = "DAY1_WATCH"
        elif composite >= 70.0 and (risk_wide or weak_close):
            state = "DELAYED_EP_WATCH"
        elif norm_type != "unknown" and composite >= 55.0:
            state = "CATALYST_WATCH"
        else:
            state = "REJECT"

    rating = (
        "A"
        if composite >= 90.0
        else (
            "A-"
            if composite >= 80.0
            else ("B" if composite >= 70.0 else ("C" if composite >= 55.0 else "D"))
        )
    )
    pead_handoff = norm_type in {"earnings", "guidance_raise"} and state in {
        "ACTIONABLE_DAY1",
        "DAY1_WATCH",
        "DELAYED_EP_WATCH",
    }
    return {
        "composite_score": composite,
        "rating": rating,
        "state": state,
        "ep_type": ep_type,
        "adverse_hit": adverse_hit,
        "vote_split": vote_split,
        "pead_handoff": pead_handoff,
    }


# ---------------------------------------------------------------------------
# Feature 3: IPO Schedule & 180-Day Lockup Calendar
# ---------------------------------------------------------------------------


def load_ipo_schedule(
    *,
    ipo_events_path: Path | None = None,
    sec_filings_path: Path | None = None,
    sec_symbols_path: Path | None = None,
    as_of_ns: int,
    prewall_enforced: bool = True,
    default_lockup_days: int = 180,
) -> list[CatalystEventV1]:
    """Load PIT-safe IPO debuts, SEC S-1/424B4/EFFECT milestones & rolled 180d lockup expiries."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_ipo_schedule",
    )
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    resolved_ipo = ipo_events_path or (pub_dir / "ipo_events.parquet")
    resolved_sec = sec_filings_path or (pub_dir / "sec_filings.parquet")
    resolved_sym = sec_symbols_path or (pub_dir / "sec_symbols.parquet")

    if ipo_events_path is not None and not ipo_events_path.is_file():
        raise FileNotFoundError(f"Offline IPO events Parquet missing at {ipo_events_path}")
    if sec_filings_path is not None and not sec_filings_path.is_file():
        raise FileNotFoundError(f"Offline SEC filings Parquet missing at {sec_filings_path}")
    if not resolved_ipo.is_file() and not resolved_sec.is_file():
        raise FileNotFoundError(
            f"Offline IPO/SEC Parquet files missing ({resolved_ipo}, {resolved_sec})"
        )

    tables, _ = _read_tables(
        as_of_ns,
        prewall_enforced,
        default_lockup_days=default_lockup_days,
        ipo_events=resolved_ipo,
        sec_filings=resolved_sec,
        sec_symbols=resolved_sym,
    )
    return _ipo_events(tables, as_of_ns)


def _ipo_events(tables: dict[str, pl.DataFrame], as_of_ns: int) -> list[CatalystEventV1]:
    citation = _citation_for_sec(_ns_to_utc_dt(as_of_ns))
    sym_lookup = _load_symbol_lookup(tables.get("sec_symbols", pl.DataFrame()))
    withdrawn_ciks: set[int] = set()
    withdrawn_symbols: set[str] = set()

    # Pass 1: Read ipo_events.parquet if present to identify withdrawn offerings & IPO metadata
    ipo_rows: list[dict[str, Any]] = []
    if (ipo_df := tables.get("ipo_events")) is not None:
        for row in ipo_df.iter_rows(named=True):
            sym = (row.get("symbol") or "").strip().upper()
            cik_val = row.get("cik") or 0
            form_val = (row.get("form") or "").strip().upper()
            is_withdrawn = row.get("withdrawn", False) or form_val == "RW"
            if is_withdrawn:
                if cik_val > 0:
                    withdrawn_ciks.add(cik_val)
                if sym:
                    withdrawn_symbols.add(sym)
                continue
            ipo_rows.append(dict(row))

    # Pass 2: Read sec_filings.parquet for S-1/S-1A/F-1/F-1A/424B4/CERT/EFFECT/RW
    sec_ipo_records: dict[tuple[int, str, str], dict[str, Any]] = {}
    if (filings := tables.get("sec_filings")) is not None:
        sec_df = filings.filter(pl.col("form").is_in(sorted(_IPO_SEC_FORMS)))
        for row in sec_df.iter_rows(named=True):
            accepted_ns = row["_accepted_ns"]
            acc_dt = _ns_to_utc_dt(accepted_ns)
            known_ns = row["known_at_ns"]
            cik_val = row.get("cik") or 0
            form_val = (row.get("form") or "").strip().upper()
            filed_str = (row["_ipo_filed"] or acc_dt.date().isoformat()).strip()
            if form_val == "RW":
                if cik_val > 0:
                    withdrawn_ciks.add(cik_val)
                sym_info = sym_lookup.get(cik_val)
                if sym_info:
                    withdrawn_symbols.add(sym_info["symbol"])
                continue
            dedup_key = (cik_val, form_val, filed_str)
            prev = sec_ipo_records.get(dedup_key)
            if prev is None or known_ns >= prev["known_at_ns"]:
                sec_ipo_records[dedup_key] = row
    events_by_id: dict[str, CatalystEventV1] = {}

    for row in ipo_rows:
        sym = (row.get("symbol") or "").strip().upper()
        cik_val = row.get("cik") or 0
        if not _SYMBOL_RE.fullmatch(sym) or sym in withdrawn_symbols or cik_val in withdrawn_ciks:
            continue
        known_ns = row["known_at_ns"]
        offer_px = row["offer_price"] if row.get("offer_price") is not None else 0.0
        lockup_days = row["lockup_days"]
        form_val = (row.get("form") or "424B4").strip().upper()
        sector = sym_lookup.get(cik_val, {}).get("sic", "IPO")
        for kind, session in (("DEBUT", row["debut_date"]), ("LOCKUP", row["lockup_expiry_date"])):
            if session is None:
                continue
            expiry = kind == "LOCKUP"
            scheduled = datetime(session.year, session.month, session.day, 13, 30, tzinfo=UTC)
            event_id = f"EVT_IPO_{kind}_{sym}_{session.isoformat()}"
            details = (
                {
                    "lockup_days": lockup_days,
                    "lockup_expiry_date": session.isoformat(),
                    "form": form_val,
                }
                if expiry
                else {
                    "form": form_val,
                    "offer_price": offer_px,
                    "exchange": row.get("exchange") or "XNYS",
                }
            )
            events_by_id[event_id] = CatalystEventV1(
                event_id=event_id,
                symbol=sym,
                sector=sector or "IPO",
                category=CatalystCategory.IPO_SCHEDULE,
                sub_type="IPO_180D_LOCKUP_EXPIRY" if expiry else f"IPO_DEBUT_{_slug(form_val)}",
                title=f"{sym} {lockup_days}-Day IPO Lockup Expiry"
                if expiry
                else f"{sym} IPO Debut ({form_val}, ${offer_px:.2f})",
                scheduled_date_utc=scheduled,
                known_at_ns=known_ns,
                event_window_start_utc=scheduled,
                event_window_end_utc=scheduled.replace(hour=20, minute=0),
                direction=CatalystDirection.SHORT if expiry else CatalystDirection.LONG,
                impact_score=Decimal("76.00" if expiry else "82.00"),
                binary_risk_flag=expiry,
                metadata={"cik": cik_val, **details},
                citation=citation,
            )

    for (cik_val, form_val, filed_str), rec in sorted(sec_ipo_records.items()):
        if cik_val in withdrawn_ciks:
            continue
        sym_info = sym_lookup.get(cik_val)
        sym = sym_info["symbol"] if sym_info else f"CIK{cik_val}"
        if sym in withdrawn_symbols:
            continue
        accepted_ns = rec["_accepted_ns"]
        public_ns = rec.get("_public_ns")
        public_dt = _ns_to_utc_dt(accepted_ns if public_ns is None else public_ns)
        known_ns = rec["known_at_ns"]
        ev_id = f"EVT_IPO_SEC_{sym}_{_slug(form_val)}_{filed_str}"
        events_by_id[ev_id] = CatalystEventV1(
            event_id=ev_id,
            symbol=sym if sym_info else None,
            sector=sym_info["sic"] if sym_info and sym_info["sic"] else "IPO",
            category=CatalystCategory.IPO_SCHEDULE,
            sub_type=f"IPO_FILING_{_slug(form_val)}",
            title=f"{sym} SEC IPO Filing {form_val} ({filed_str})",
            scheduled_date_utc=public_dt,
            known_at_ns=known_ns,
            event_window_start_utc=public_dt,
            event_window_end_utc=public_dt + timedelta(hours=8),
            direction=CatalystDirection.LONG
            if form_val in {"424B4", "EFFECT"}
            else CatalystDirection.NEUTRAL,
            impact_score=Decimal("74.00") if form_val in {"424B4", "EFFECT"} else Decimal("60.00"),
            binary_risk_flag=False,
            metadata={
                "cik": cik_val,
                "form": form_val,
                "filed": filed_str,
                "accepted": _ns_to_utc_iso_exact(accepted_ns),
            },
            citation=citation,
        )

    return _ordered_events(events_by_id.values())


# ---------------------------------------------------------------------------
# Feature 4: Expanded SEC Filings
# ---------------------------------------------------------------------------


def _polars_bound_utc_window(expr: pl.Expr, time_unit: Literal["ns", "us", "ms"]) -> pl.Expr:
    """Null-out any UTC Datetime outside `(1970-01-01T00:00:00Z, 2259-12-31T23:59:59.999999Z]`."""
    lo = pl.lit(_PL_EPOCH_UTC_DT, dtype=pl.Datetime(time_unit, "UTC"))
    hi = pl.lit(_PL_MAX_UTC_DT, dtype=pl.Datetime(time_unit, "UTC"))
    return pl.when((expr > lo) & (expr <= hi)).then(expr).otherwise(None)


def _polars_sec_accepted_utc_expr(
    acc_dtype: pl.DataType, *, allow_naive_utc: bool, column: str = "accepted"
) -> pl.Expr:
    """Parse Parquet `accepted` column to exact nanosecond UTC Datetime without format guessing."""
    if isinstance(acc_dtype, pl.Datetime):
        if acc_dtype.time_zone is not None:
            typed = pl.col(column).dt.convert_time_zone("UTC")
        elif allow_naive_utc:
            typed = pl.col(column).dt.replace_time_zone("UTC")
        else:
            return pl.lit(None, dtype=pl.Datetime("ns", "UTC"))
        # Bound in the source time unit BEFORE casting so `us` year-2611 can never overflow `ns`.
        unit: Literal["ns", "us", "ms"] = (
            acc_dtype.time_unit if acc_dtype.time_unit in ("ns", "us", "ms") else "us"
        )
        return _polars_bound_utc_window(typed, unit).dt.cast_time_unit("ns")
    if acc_dtype.is_integer():
        raw_ns = pl.col(column).cast(pl.Int64, strict=False)
        in_window = (raw_ns > 0) & (raw_ns <= _PL_MAX_UTC_NS)
        return pl.from_epoch(
            pl.when(in_window).then(raw_ns).otherwise(None), time_unit="ns"
        ).dt.replace_time_zone("UTC")
    if acc_dtype != pl.String:
        return pl.lit(None, dtype=pl.Datetime("ns", "UTC"))
    raw_s = pl.col(column).cast(pl.String).fill_null("").str.strip_chars()
    is_ext_tz = raw_s.str.contains(_PL_EXT_TZ_RE)
    is_basic_tz = raw_s.str.contains(_PL_BASIC_TZ_RE)
    is_sec14 = raw_s.str.contains(_PL_SEC14_RE)
    ceil_1ns = raw_s.str.contains(r"[.,][0-9]{9}[0-9]*[1-9]")
    norm_base = (
        raw_s.str.to_uppercase()
        .str.replace(" ", "T", literal=True)
        .str.replace(",", ".", literal=True)
        .str.replace(r"(\.[0-9]{9})[0-9]+", "${1}")
    )
    tz_norm = (
        norm_base.str.replace(r"Z$", "+00:00")
        .str.replace(r"([+-][0-9]{2})$", "${1}:00")
        .str.replace(r"([+-][0-9]{2})([0-9]{2})$", "${1}:${2}")
        # Minute-precision ISO-8601 (`HH:MM` / `HHMM`) -> explicit `:00` / `00` seconds.
        .str.replace(
            r"^([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2})([+-][0-9]{2}:[0-9]{2})$",
            "${1}:00${2}",
        )
        .str.replace(r"^([0-9]{8}T[0-9]{4})([+-][0-9]{2}:[0-9]{2})$", "${1}00${2}")
    )
    exprs: list[pl.Expr] = [
        pl.when(is_ext_tz).then(
            tz_norm.str.to_datetime(
                "%Y-%m-%dT%H:%M:%S%.f%:z", time_unit="ns", time_zone="UTC", strict=False
            )
        ),
        pl.when(is_basic_tz).then(
            tz_norm.str.to_datetime(
                "%Y%m%dT%H%M%S%.f%:z", time_unit="ns", time_zone="UTC", strict=False
            )
        ),
        pl.when(is_sec14).then(
            raw_s.str.to_datetime("%Y%m%d%H%M%S", time_unit="ns", strict=False)
            # SEC headers are Eastern wall clocks. Reject DST gaps and folds.
            .dt.replace_time_zone("America/New_York", ambiguous="null", non_existent="null")
            .dt.convert_time_zone("UTC")
        ),
    ]
    if allow_naive_utc:
        is_ext_naive = raw_s.str.contains(_PL_EXT_NAIVE_RE)
        exprs.append(
            pl.when(is_ext_naive).then(
                norm_base.str.to_datetime(
                    "%Y-%m-%dT%H:%M:%S%.f", time_unit="ns", time_zone="UTC", strict=False
                )
            )
        )
    parsed = pl.coalesce(exprs)
    ceiled = (
        # Retain a sealed floor even when ceiling to the next ns would escape it.
        pl.when(ceil_1ns & (parsed.dt.epoch("ns") != _dt_to_ns(_seal_end()) - 1))
        .then(parsed + pl.duration(nanoseconds=1))
        .otherwise(parsed)
    )
    return _polars_bound_utc_window(ceiled, "ns")


def _seal_end() -> datetime:
    return datetime.combine(
        PREWALL_MAX_DATE + timedelta(days=1), datetime.min.time(), _SEC_EASTERN_TZ
    )


def _allowed_day(day: pl.Expr, prewall_enforced: bool) -> pl.Expr:
    before = day <= PREWALL_FIT_MAX_DATE
    return before if prewall_enforced else before | (day > PREWALL_MAX_DATE)


def _allowed_ns(ns: pl.Expr, prewall_enforced: bool) -> pl.Expr:
    before = ns <= PREWALL_FIT_MAX_UTC_NS
    return before if prewall_enforced else before | (ns >= _dt_to_ns(_seal_end()))


def _ordered_events(events: Iterable[CatalystEventV1]) -> list[CatalystEventV1]:
    """Check scheduled and knowledge instants after computation. Keep window endpoints intact."""
    end = _dt_to_ns(_seal_end())
    return sorted(
        (
            e
            for e in events
            if all(
                n <= PREWALL_FIT_MAX_UTC_NS or n >= end
                for n in (e.known_at_ns, _dt_to_ns(e.scheduled_date_utc))
            )
        ),
        key=lambda e: (e.scheduled_date_utc, e.known_at_ns, e.event_id),
    )


def _known_ns(dtype: pl.DataType) -> pl.Expr:
    raw = pl.col("known_at_ns")
    if dtype == pl.String:
        raw = raw.str.strip_chars()
    elif not dtype.is_integer():
        return pl.lit(None, dtype=pl.Int64)
    ns = raw.cast(pl.Int64, strict=False)
    return pl.when(ns.is_between(1, _PL_MAX_UTC_NS)).then(ns)


_REQUIRED = {
    "sec_filings": "cik form accepted",
    "sec_symbols": "cik symbol",
    "ipo_events": "symbol known_at_ns",
    "fda_catalysts": "known_at_ns event_id symbol target_date_utc spdx_license citation_source",
    "incentive_calendar": (
        "known_at_ns event_id category scheduled_date_utc spdx_license citation_source"
    ),
    "alfred_macro_vintages": "series_id vintage_date observation_date value",
    "ohlcv": "symbol date open high low close volume",
}
# `disseminated_at_utc` is the instant EDGAR made a filing public. SEC withholds most submissions
# begun after 17:30 ET until the next business day, so acceptance alone can be hours too early:
# https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing
# A schedule from a feed without this column still uses acceptance, but such a feed cannot produce
# the filing population that causal promotion evidence needs (`build_edgar_filing_population`).
# In a feed that has it, every clock must name its time zone, repeated acceptance columns must agree
# and no filing date or filing time may follow the release: otherwise the schedule and the
# population could date the same filing differently.
_ACCEPTANCE_COPIES = ("accepted_at_utc", "acceptanceDateTime")
_CLOCKS = ("known_at_ns", "accepted", *_ACCEPTANCE_COPIES, "disseminated_at_utc")
_PLANS = ("target_date_utc", "scheduled_date_utc")
_IPO_DATES = ("debut_date", "lockup_expiry_date")
_DAYS = ("filed", "filing_date", "date", "observation_date", "vintage_date", *_IPO_DATES)


_OPTIONAL = {
    "sec_filings": "items accession_number accession_no file_number file_no",
    "sec_symbols": "sic exchange",
    "ipo_events": "cik form exchange withdrawn lockup_days offer_price",
    "fda_catalysts": (
        "cik sic event_type status headline adcom_vote_yes adcom_vote_no "
        "ep_rubric_base trial_id phase"
    ),
    "incentive_calendar": "symbol direction sector sub_type title impact_score binary_risk_flag",
}
_INTS = {"cik", "lockup_days", "adcom_vote_yes", "adcom_vote_no"}
_NUMBERS = {
    "value",
    "offer_price",
    "ep_rubric_base",
    "impact_score",
    "open",
    "high",
    "low",
    "close",
    "volume",
}
_FLAGS = {"withdrawn", "binary_risk_flag"}


def _lossless_cik(raw: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """A CIK is a positive number of at most ten digits. Nothing is rounded or cast into one."""
    if dtype == pl.String:
        raw = pl.when(raw.str.contains(r"^[0-9]{1,10}$")).then(raw)
    cik = raw.cast(pl.Int64, strict=False)
    valid = cik.is_between(1, 9_999_999_999)
    if dtype.is_float():
        valid &= raw == cik
    return pl.when(valid).then(cik)


def _typed_inputs(lf: pl.LazyFrame, source: str, schema: pl.Schema) -> pl.LazyFrame:
    """Convert only the fields used by this source. Time fields need the original precision."""
    fields = set(_REQUIRED[source].split()) | set(_OPTIONAL.get(source, "").split())
    columns: dict[str, pl.Expr] = {}
    for name, dtype in schema.items():
        raw = pl.col(name)
        if name in (*_CLOCKS, *_DAYS, *_PLANS):
            columns[name] = raw
        elif name not in fields:
            continue
        elif name in _FLAGS:
            columns[name] = (raw != "" if dtype == pl.String else raw.cast(pl.Boolean)).fill_null(
                False
            )
        elif name in _NUMBERS or name in _INTS:
            # Preserve main's optional defaults and per-symbol price gap handling.
            if dtype == pl.Boolean:
                raw = pl.lit(None)
            elif dtype == pl.String:
                raw = raw.str.strip_chars()
            if name in _INTS:
                columns[name] = (
                    _lossless_cik(raw, dtype) if name == "cik" else raw.cast(pl.Int64, strict=False)
                )
                if name == "cik":
                    columns["_cik_error"] = pl.when(
                        raw.is_not_null() & columns[name].is_null()
                    ).then(pl.lit(name))
            else:
                num = raw.cast(pl.Float64, strict=False)
                columns[name] = num if source == "ohlcv" else pl.when(num.is_finite()).then(num)
        else:
            columns[name] = raw.cast(pl.String)
    return lf.select(**columns)


def _schema_problem(source: str, schema: pl.Schema) -> str | None:
    """Check structure even for empty files. Null columns are handled per row."""
    for name in _REQUIRED[source].split():
        if name not in schema:
            return name
    if (
        source == "ipo_events"
        and not {"debut_date", "filing_date", "withdrawn", "form"} & schema.keys()
    ):
        return "debut_date"
    fields = set(_REQUIRED[source].split()) | set(_OPTIONAL.get(source, "").split())
    for name, dtype in schema.items():
        if name not in fields and name not in (*_CLOCKS, *_DAYS, *_PLANS):
            continue
        if dtype.is_nested() or dtype == pl.Binary:
            return name
        if dtype in (pl.Null, pl.String):
            continue
        if name in ("known_at_ns", "cik"):
            if not dtype.is_integer() and not (name == "cik" and dtype.is_float()):
                return name
        elif name in (*_CLOCKS, *_DAYS, *_PLANS):
            if dtype.is_integer() and name in (
                "accepted",
                *_ACCEPTANCE_COPIES,
                "disseminated_at_utc",
                "date",
                "filed",
                "observation_date",
                "vintage_date",
            ):
                continue
            if dtype != pl.Date and not isinstance(dtype, pl.Datetime):
                return name
        elif name in ("symbol", "form", "category", "citation_source", "spdx_license") or (
            name in _INTS | _NUMBERS | _FLAGS and not (dtype.is_numeric() or dtype == pl.Boolean)
        ):
            return name
    return None


def _instant(name: str, dtype: pl.DataType, *, zoned: bool = False) -> pl.Expr:
    """Parse one instant. `zoned` refuses values whose time zone would have to be assumed."""
    ns = _polars_sec_accepted_utc_expr(dtype, allow_naive_utc=not zoned, column=name).dt.epoch("ns")
    # SEC documents its 14-digit acceptance stamp as Eastern time, but no such form for release.
    if zoned and name == "disseminated_at_utc" and dtype == pl.String:
        ns = pl.when(~pl.col(name).str.strip_chars().str.contains(_PL_SEC14_RE)).then(ns)
    return ns


def _day(name: str, dtype: pl.DataType, ns: pl.Expr) -> pl.Expr:
    """UTC evidence day, including timestamp text, date-only text and numeric epoch days."""
    if dtype == pl.Date or (dtype.is_integer() and name not in _CLOCKS):
        day = pl.col(name).cast(pl.Date, strict=False)
        return pl.when(day.is_between(date.min, date.max)).then(day)
    day = pl.from_epoch(ns, time_unit="ns").dt.date()
    if dtype == pl.String:
        return pl.coalesce(
            day, pl.col(name).str.strip_chars().str.to_date("%Y-%m-%d", strict=False)
        )
    return day


def _filed_after(name: str, dtype: pl.DataType, public_ns: pl.Expr) -> pl.Expr:
    """Whether a filing date or time contradicts the release; null when it cannot be read.

    The schedule hides a row until its filing time, so a time after the release would show the
    filing later than the knowledge clock says. A time of day without a zone cannot be compared
    with the release at all. Midnight without a zone is how a plain date is often stored.
    """
    if dtype.is_integer():  # Integer filing dates are epoch days.
        observed = zoned = pl.lit(None, dtype=pl.Int64)
    else:
        observed, zoned = (_instant(name, dtype, zoned=named) for named in (False, True))
    public_day = pl.from_epoch(public_ns, time_unit="ns").dt.date()
    return (
        (_day(name, dtype, observed) > public_day)
        | (observed > public_ns).fill_null(False)
        | (zoned.is_null() & (observed % 86_400_000_000_000 != 0)).fill_null(False)
    )


def _schedule_rows(lf: pl.LazyFrame, as_of_ns: int, prewall_enforced: bool) -> pl.LazyFrame:
    """Filter evidence before classifying unreadable rows. Plans can outlive the fit period."""
    schema = lf.collect_schema()
    clocks: list[pl.Expr] = []
    accepted_ns: pl.Expr | None = None
    public_ns: pl.Expr | None = None
    zoned = "disseminated_at_utc" in schema
    errors: list[pl.Expr] = []
    normalized: dict[str, pl.Expr] = {}
    for name in (*_CLOCKS, *_DAYS, *_PLANS):
        if name not in schema:
            continue
        dtype = schema[name]
        raw = pl.col(name)
        present = raw.is_not_null()
        if dtype == pl.String:
            present &= raw.str.strip_chars() != ""
        if name == "known_at_ns":
            ns = _known_ns(dtype)
        elif dtype.is_integer() and name not in _CLOCKS:
            ns = pl.lit(None, dtype=pl.Int64)
        else:
            ns = _instant(name, dtype, zoned=zoned and name in _CLOCKS)
        if dtype == pl.String:
            alias = f"_parsed_{name}"
            lf = lf.with_columns(ns.alias(alias))
            ns = pl.col(alias)
        # ISO text cannot substitute for the required integer clock, nor a naive time for a
        # zoned one, but both can still identify a sealed row that must never enter the error count.
        observed = (
            pl.coalesce(ns, _instant(name, dtype))
            if (name == "known_at_ns" and dtype == pl.String) or (zoned and name in _CLOCKS)
            else ns
        )
        day = _day(name, dtype, observed)
        if name in _PLANS:
            midnight = day.cast(pl.Datetime("us", "UTC"))
            ns = pl.coalesce(ns, _polars_bound_utc_window(midnight, "us").dt.epoch("ns"))
            lf = lf.filter(ns.is_null() | _allowed_ns(ns, False))
            normalized[name] = pl.from_epoch(ns, time_unit="ns").dt.replace_time_zone("UTC")
            bad = ns.is_null()
        elif name in _IPO_DATES:
            normalized[name] = day
            # Preserve the distinction between an absent plan and a sealed instant.
            # Neither a fallback filing date nor a derived expiry can replace the latter.
            normalized[f"_{name}_allowed"] = ns.is_null() | _allowed_ns(ns, False)
            bad = present & day.is_null()
        else:
            cutoff = _ns_to_utc_dt(as_of_ns).date()
            if name == "date" and as_of_ns < _dt_to_ns(_seal_end()):
                cutoff = min(cutoff, PREWALL_MAX_DATE)
            lf = lf.filter(
                day.is_null() | (_allowed_day(day, prewall_enforced) & (day <= cutoff)),
                observed.is_null()
                | (_allowed_ns(observed, prewall_enforced) & (observed <= as_of_ns)),
            )
            if name in _CLOCKS:
                clocks.append(ns)
                bad = ns.is_null()
                if name == "accepted":
                    normalized["_accepted_ns"] = accepted_ns = ns
                if name in _ACCEPTANCE_COPIES:
                    bad &= present
                    if zoned and accepted_ns is not None:
                        bad |= ns != accepted_ns
                if name == "disseminated_at_utc":
                    # A feed that observes dissemination must have it for every row. A filing
                    # cannot become public before EDGAR accepted it.
                    normalized["_public_ns"] = public_ns = ns
                    if accepted_ns is not None:
                        bad |= ns < accepted_ns
            else:
                bad = day.is_null()
                if name in ("filed", "filing_date"):
                    bad &= present
                if public_ns is not None:
                    bad |= _filed_after(name, dtype, public_ns)
                # Preserve filing labels and main's treatment of integer bars.
                if name != "filed" and not (name == "date" and dtype.is_integer()):
                    normalized[name] = day
        errors.append(pl.when(bad).then(pl.lit(name)))
    if "_cik_error" in schema:
        errors.append(pl.col("_cik_error"))
    if clocks:
        normalized["known_at_ns"] = pl.max_horizontal(clocks)
    return lf.with_columns(
        **normalized, _bad_column=pl.coalesce(errors) if errors else pl.lit(None, pl.String)
    ).drop(
        [f"_parsed_{name}" for name in (*_CLOCKS, *_DAYS, *_PLANS) if schema.get(name) == pl.String]
    )


def _ipo_plans(lf: pl.LazyFrame, default_lockup_days: int) -> pl.LazyFrame:
    """Mask each plan separately, before a debut can be used to derive an expiry."""
    schema = lf.collect_schema()
    calendar = get_xnys_calendar()
    sessions = pl.lit(pl.Series(calendar.sessions.to_numpy()).cast(pl.Date))

    def optional(name: str, dtype: pl.DataType | type[pl.DataType] = pl.Date) -> pl.Expr:
        return pl.col(name) if name in schema else pl.lit(None, dtype)

    def roll(day: pl.Expr) -> pl.Expr:
        valid = day.is_between(calendar.first_session.date(), calendar.last_session.date())
        index = pl.when(valid).then(sessions.search_sorted(day))
        return sessions.gather(index)

    raw = pl.coalesce(optional("debut_date"), optional("filing_date"))
    explicit = optional("lockup_expiry_date")
    days = optional("lockup_days", pl.Int64).fill_null(default_lockup_days)
    session = roll(raw)
    debut = pl.when(
        optional("_debut_date_allowed", pl.Boolean).fill_null(True) & _allowed_day(session, False)
    ).then(session)
    expiry = roll(pl.coalesce(explicit, debut + pl.duration(days=days)))
    lockup = pl.when(
        optional("_lockup_expiry_date_allowed", pl.Boolean).fill_null(True)
        & _allowed_day(expiry, False)
    ).then(expiry)
    withdrawn = optional("withdrawn", pl.Boolean).fill_null(False) | (
        optional("form", pl.String).str.strip_chars().str.to_uppercase() == "RW"
    ).fill_null(False)
    return lf.filter(
        debut.is_not_null() | lockup.is_not_null() | (session.is_null() & explicit.is_null())
    ).with_columns(
        lockup_days=days,
        debut_date=debut,
        lockup_expiry_date=lockup,
        _bad_column=pl.coalesce(
            "_bad_column",
            pl.when(~withdrawn & session.is_null()).then(pl.lit("debut_date")),
            pl.when(debut.is_not_null() & expiry.is_null()).then(pl.lit("lockup_expiry_date")),
        ),
    )


def _scan_filings(
    lf: pl.LazyFrame, as_of_ns: int, prewall_enforced: bool, *, all_forms: bool = False
) -> pl.LazyFrame:
    schema = lf.collect_schema()
    lf = lf.with_columns(
        form=pl.col("form").str.strip_chars().str.to_uppercase(),
        items=pl.col("items") if schema.get("items") == pl.String else pl.lit(None, pl.String),
        filed=pl.col("filed") if "filed" in schema else pl.lit(""),
    )
    if not all_forms:
        lf = lf.filter(pl.col("form").is_in(sorted(_EXPANDED_SEC_FORMS)))
    lf = _schedule_rows(lf, as_of_ns, prewall_enforced)
    valid_items = pl.col("items").str.contains(
        r"^[\s,]*[1-9]\.[0-9]{2}(?:\s*,[\s,]*[1-9]\.[0-9]{2})*[\s,]*$"
    )
    broken = pl.col("form").is_in(["8-K", "8-K/A"]) & ~valid_items.fill_null(False)
    # SEC labels use Polars text. IPO IDs historically use Python datetime precision.
    filed = pl.col("filed").cast(pl.String).fill_null("")
    dtype = schema.get("filed")
    ipo_filed = filed
    if isinstance(dtype, pl.Datetime):
        fmt = "%Y-%m-%d %H:%M:%S%.6f" + ("%:z" if dtype.time_zone else "")
        ipo_filed = pl.col("filed").dt.strftime(fmt).str.replace(".000000", "", literal=True)
    return lf.with_columns(
        filed=filed,
        _ipo_filed=ipo_filed,
        items=pl.col("items").fill_null(""),
        **{
            canonical: pl.col(alias)
            for canonical, alias in (
                ("accession_number", "accession_no"),
                ("file_number", "file_no"),
            )
            if canonical not in schema and alias in schema
        },
        _bad_column=pl.coalesce("_bad_column", pl.when(broken).then(pl.lit("items"))),
        _error=pl.when(pl.col("_bad_column") == "cik")
        .then(pl.lit("cik"))
        .when(pl.col("_bad_column").is_not_null())
        .then(pl.lit("time"))
        .when(broken)
        .then(pl.lit("items")),
    )


def _read_tables(
    as_of_ns: int,
    prewall_enforced: bool,
    *,
    default_lockup_days: int = 180,
    **sources: Path | pl.DataFrame | None,
) -> tuple[dict[str, pl.DataFrame], dict[str, int]]:
    """Read each source once per load, before IPO/SEC/PEAD and incentive fan-out."""
    tables: dict[str, pl.DataFrame] = {}
    counts = {"unreadable_time_count": 0, "unreadable_items_count": 0}
    warnings: list[str] = []
    for source, path in sources.items():
        if path is None:
            continue
        label = path.name if isinstance(path, Path) else source
        unavailable, unreadable = f"{source}_unavailable", f"{source}_unreadable_count"
        try:
            if isinstance(path, Path) and not path.is_file():
                try:
                    path.lstat()
                except FileNotFoundError:
                    continue
                raise OSError("Not a regular file")
            counts[unavailable] = counts[unreadable] = 0
            lf = path.lazy() if isinstance(path, pl.DataFrame) else pl.scan_parquet(path)
            schema = lf.collect_schema()
            problem = _schema_problem(source, schema)
            if problem:
                counts[unavailable] = 1
                warnings.append(f"{label} {problem} unavailable=1")
                continue
            scan = _scan_filings if source == "sec_filings" else _schedule_rows
            lf = scan(_typed_inputs(lf, source, schema), as_of_ns, prewall_enforced)
            if source == "ipo_events":
                lf = _ipo_plans(lf, default_lockup_days)
            elif source == "alfred_macro_vintages":
                lf = lf.filter(
                    pl.col("vintage_date").is_null()
                    | (
                        pl.col("vintage_date").cast(pl.Datetime("us"))
                        + pl.duration(hours=12, minutes=30)
                        <= _ns_to_utc_dt(as_of_ns).replace(tzinfo=None)
                    ),
                ).with_columns(
                    series_id=pl.col("series_id").fill_null("NONE").str.to_uppercase(),
                    _bad_column=pl.coalesce(
                        "_bad_column",
                        pl.when(
                            (pl.col("vintage_date") < _EPOCH_UTC.date())
                            & pl.lit("known_at_ns" not in schema)
                        ).then(pl.lit("vintage_date")),
                        pl.when(pl.col("value").is_null()).then(pl.lit("value")),
                    ),
                )
            elif source == "sec_symbols":
                lf = lf.with_columns(
                    symbol=pl.col("symbol").str.strip_chars().str.to_uppercase(),
                    **{k: pl.lit(None, pl.String) for k in ("sic", "exchange") if k not in schema},
                ).filter(
                    pl.col("_bad_column").is_not_null()
                    | (
                        pl.col("cik").is_not_null()
                        & pl.col("symbol").str.contains(_SYMBOL_RE.pattern)
                    )
                )
            bad = pl.col("_bad_column").is_not_null()
            # Evaluate the diagnostics and clean projection together so they share a scan.
            errors, tables[source] = pl.collect_all(
                [
                    lf.filter(bad).group_by("_bad_column").len(),
                    lf.filter(~bad).drop("_bad_column"),
                ]
            )
        except (OSError, pl.exceptions.PolarsError):
            counts[unreadable] = 0
            counts[unavailable] = 1
            warnings.append(f"{label} parquet unavailable=1")
            continue
        for column, n in errors.iter_rows():
            counts[unreadable] += n
            if source == "sec_filings" and column != "cik":
                counts[
                    "unreadable_items_count" if column == "items" else "unreadable_time_count"
                ] += n
            warnings.append(f"{label} {column} unreadable={n}")
    if warnings:
        logging.getLogger(__name__).warning("Catalyst schedule: %s", "; ".join(warnings))
    return tables, counts


def build_edgar_filing_population(
    sec_filings: Path | pl.DataFrame,
    *,
    issuers: Mapping[str, int | None],
    universe_sha256: str,
    window_start_ns: int,
    window_end_ns: int,
) -> dict[str, Any]:
    """List every raw EDGAR filing of the universe's issuers that became public in a FIT window.

    The result is what an independent custodian seals; causal reconciliation compares decisions
    with it. Rows are read exactly as the catalyst schedule reads them, but no form filter applies
    and one filing that the schedule would drop, date differently or see in two versions refuses
    the whole population, because its completeness could no longer be shown. A filing date is not a
    clock: both `accepted` and the observed `disseminated_at_utc` are required.

    Rows released after the window are removed first, by their clocks alone, so nothing else in a
    sealed row can change this result. A row without a usable release time is removed only if it
    was accepted after the window; otherwise it might belong inside, and it refuses the population.
    Rows released before the window are removed too when every clock they have agrees with that, but
    a filing inside the window may not have such an earlier copy, whichever registrant lists it.
    """
    if not all(type(bound) is int and bound > 0 for bound in (window_start_ns, window_end_ns)):
        raise ValueError(
            "EDGAR population bounds must be positive integers, got "
            f"{window_start_ns!r}, {window_end_ns!r}"
        )
    if window_end_ns > PREWALL_FIT_MAX_UTC_NS:
        raise PreWallViolationError(
            f"EDGAR population window_end_ns ({window_end_ns}) reads past the FIT window "
            f"({PREWALL_FIT_MAX_UTC_NS})"
        )
    lf = (
        sec_filings.lazy()
        if isinstance(sec_filings, pl.DataFrame)
        else pl.scan_parquet(sec_filings)
    )
    schema = lf.collect_schema()
    accession = "accession_number" if "accession_number" in schema else "accession_no"
    needed = ("cik", "form", "items", accession, "accepted", "disseminated_at_utc")
    if missing := [name for name in needed if name not in schema]:
        raise ValueError(f"EDGAR population needs column(s) {missing}")
    if problem := _schema_problem("sec_filings", schema):
        raise ValueError(f"EDGAR population cannot read column {problem!r} ({schema[problem]})")

    released, accepted = pl.col("_released"), pl.col("_accepted")
    settled = [released < window_start_ns, accepted <= released]
    for name, dtype in schema.items():
        if name == "known_at_ns":
            settled.append(_known_ns(dtype) < window_start_ns)
        elif name in _ACCEPTANCE_COPIES:
            blank = pl.col(name).is_null()
            if dtype == pl.String:
                blank |= pl.col(name).str.strip_chars() == ""
            settled.append(blank | (_instant(name, dtype, zoned=True) == accepted))
        elif name in _DAYS and name not in _IPO_DATES:
            settled.append(~_filed_after(name, dtype, released).fill_null(False))
    lf = lf.with_columns(
        _released=_instant("disseminated_at_utc", schema["disseminated_at_utc"], zoned=True),
        _accepted=_instant("accepted", schema["accepted"], zoned=True),
    ).with_columns(
        _after_window=(pl.coalesce(released, accepted) > window_end_ns).fill_null(False),
        _before_window=pl.all_horizontal(settled).fill_null(False),
    )
    after_window, before_window = pl.col("_after_window"), pl.col("_before_window")
    ciks = sorted({cik for cik in issuers.values() if cik is not None})
    in_universe = pl.col("cik").is_in(ciks)
    number = pl.col(accession).cast(pl.String).str.strip_chars()
    earlier = lf.filter(before_window).select(accession_number=number)
    typed = _typed_inputs(lf.filter(~after_window & ~before_window), "sec_filings", schema)
    ours = typed.filter(in_universe)
    # A submission can also list registrants outside the universe. Their copies are evidence about
    # the same submission, so they are read and compared, although they are not sealed.
    others = typed.filter(~in_universe).join(ours.select(accession), on=number, how="semi")
    copies = pl.concat([ours, others])
    scanned = _scan_filings(copies, window_end_ns, True, all_forms=True).with_columns(
        accession_number=pl.col("accession_number").str.strip_chars(),
        items=pl.col("items").str.extract_all(r"[^\s,]+").list.unique().list.sort().list.join(","),
    )
    unknown_cik, n_copies, rows, released_earlier = pl.collect_all(
        [typed.select(pl.col("cik").is_null().sum()), copies.select(pl.len()), scanned, earlier]
    )
    usable = rows.filter(
        pl.col("_bad_column").is_null()
        & (pl.col("accession_number").fill_null("") != "")
        & (pl.col("form").fill_null("") != "")
        # Any other clock after the release is an instant the schedule would have waited for.
        & (pl.col("known_at_ns") == pl.col("_public_ns"))
    )
    # The reader leaves out rows whose clocks disagree about the window, so count from its input.
    if n_bad := unknown_cik.item() + n_copies.item() - usable.height:
        raise ValueError(
            f"{n_bad} EDGAR filing(s) lack an identity, valid items or a usable "
            "acceptance/dissemination clock, so the population cannot be sealed as complete"
        )
    # One accession is one submission. Compare whole copies before any column is dropped.
    submission = ("accession_number", "form", "items", "filed", "_accepted_ns", "_public_ns")
    numbers = usable.select(submission).unique()["accession_number"]
    disputed = numbers.is_duplicated() | numbers.is_in(
        released_earlier["accession_number"].implode()
    )
    if conflicts := sorted(numbers.filter(disputed).unique()):
        raise ValueError(f"EDGAR filing(s) have conflicting copies: {conflicts[:5]}")
    filings = (
        usable.filter(in_universe & pl.col("_public_ns").is_between(window_start_ns, window_end_ns))
        .select(
            "accession_number",
            "cik",
            "items",
            form_type="form",
            accepted_at_ns="_accepted_ns",
            disseminated_at_ns="_public_ns",
        )
        .unique()
        .sort("disseminated_at_ns", "accession_number", "cik")
    )
    return EdgarFilingPopulationV2.model_validate(
        {
            "schema_version": EDGAR_POPULATION_V2_SCHEMA,
            "window": "FIT",
            "universe_sha256": universe_sha256,
            "window_start_ns": window_start_ns,
            "window_end_ns": window_end_ns,
            "issuers": dict(issuers),
            "filings": filings.to_dicts(),
        }
    ).model_dump(mode="json")


def load_sec_catalyst_schedule(
    *,
    sec_filings_path: Path | None = None,
    sec_symbols_path: Path | None = None,
    as_of_ns: int,
    prewall_enforced: bool = True,
    symbols: Sequence[str] | None = None,
    lookback_days: int | None = None,
) -> list[CatalystEventV1]:
    """Ingest expanded SEC forms (8-K, 13D/G, 13F-HR, DEF 14A, 25-NSE, S-3/424B5) PIT-safely."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_sec_catalyst_schedule",
    )
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    resolved_filings = sec_filings_path or (pub_dir / "sec_filings.parquet")
    resolved_symbols = sec_symbols_path or (pub_dir / "sec_symbols.parquet")

    if not resolved_filings.is_file() or not resolved_symbols.is_file():
        raise FileNotFoundError(
            f"Offline SEC Parquet files missing ({resolved_filings}, {resolved_symbols})"
        )

    tables, _ = _read_tables(
        as_of_ns, prewall_enforced, sec_filings=resolved_filings, sec_symbols=resolved_symbols
    )
    return _sec_events(tables, as_of_ns, symbols=symbols, lookback_days=lookback_days)


def _sec_events(
    tables: dict[str, pl.DataFrame],
    as_of_ns: int,
    *,
    symbols: Sequence[str] | None = None,
    lookback_days: int | None = None,
) -> list[CatalystEventV1]:
    if "sec_filings" not in tables or "sec_symbols" not in tables:
        return []
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    min_known_ns = (
        (as_of_ns // 86_400_000_000_000 - max(1, int(lookback_days)) + 1) * 86_400_000_000_000
        if lookback_days is not None
        else None
    )
    want_syms = {s.strip().upper() for s in symbols if s.strip()} if symbols else None
    sym_lf = (
        tables["sec_symbols"]
        .lazy()
        .select(
            "cik",
            "symbol",
            pl.col("sic").fill_null("0000"),
            pl.col("exchange").fill_null("UNKNOWN"),
        )
    )
    if want_syms is not None:
        sym_lf = sym_lf.filter(pl.col("symbol").is_in(sorted(want_syms)))
    fil_lf = tables["sec_filings"].lazy()
    observed = "_public_ns" in tables["sec_filings"].columns
    # A filing date bounds acceptance, not release: a filing can become public days after it.
    min_filed_iso = (
        (as_of_dt - timedelta(days=max(1, int(lookback_days)) + 2)).date().isoformat()
        if lookback_days is not None and not observed
        else None
    )
    if min_filed_iso is not None:
        fil_lf = fil_lf.filter((pl.col("filed") == "") | (pl.col("filed") >= min_filed_iso))
    if min_known_ns is not None:
        fil_lf = fil_lf.filter(pl.col("_public_ns" if observed else "_accepted_ns") >= min_known_ns)
    order = ["symbol", "form", "filed", "_accepted_ns", "items"]
    if "file_number" in tables["sec_filings"].columns:
        order.append("file_number")  # Copies of one submission always leave the same one behind.
    joined = fil_lf.join(sym_lf, on="cik", how="inner").sort(order).collect()
    citation = _citation_for_sec(as_of_dt)

    events_by_id: dict[str, CatalystEventV1] = {}
    for row in joined.iter_rows(named=True):
        accepted_ns = row["_accepted_ns"]
        known_ns = row["known_at_ns"]
        acc_dt = _ns_to_utc_dt(accepted_ns)
        public_ns = row.get("_public_ns")
        public_dt = acc_dt if public_ns is None else _ns_to_utc_dt(public_ns)
        sym = row["symbol"].strip().upper()
        form = row["form"].strip().upper()
        filed = (row["filed"] or acc_dt.date().isoformat()).strip()
        items_raw = (row.get("items") or "").strip()
        items = (
            [tok.strip() for tok in items_raw.split(",") if tok.strip()]
            if form.startswith("8-K")
            else []
        )

        # Filter non-material exhibit-only 8-K (items="9.01" only)
        if form.startswith("8-K") and not any(it in _MATERIAL_8K_ITEMS for it in items):
            continue

        if form.startswith("SC 13D"):
            direction = CatalystDirection.LONG
            score = Decimal("78.00")
            binary = False
        elif form in {"25", "25-NSE"}:
            direction = CatalystDirection.SHORT
            score = Decimal("88.00")
            binary = True
        elif form in {"S-3", "S-3/A", "S-3ASR", "S-3MEF", "F-3", "F-3/A", "F-3ASR", "424B5"}:
            direction = CatalystDirection.SHORT
            score = Decimal("80.00")
            binary = False
        elif form.startswith("DEF 14A") or form == "DEFA14A":
            direction = CatalystDirection.TWO_SIDED_VOL
            score = Decimal("58.00")
            binary = True
        elif form.startswith("SC 13G") or form.startswith("13F-HR"):
            direction = CatalystDirection.LONG
            score = Decimal("62.00")
            binary = False
        elif form.startswith("8-K"):
            if any(it in _DILUTIVE_8K_ITEMS or it in _ADVERSE_8K_ITEMS for it in items):
                direction = CatalystDirection.SHORT
                score = Decimal("82.00")
            elif "2.02" in items or "1.01" in items:
                direction = CatalystDirection.LONG
                score = Decimal("78.00")
            else:
                direction = CatalystDirection.TWO_SIDED_VOL
                score = Decimal("68.00")
            binary = False
        elif form in {"4", "4/A"}:
            direction = CatalystDirection.LONG
            score = Decimal("56.00")
            binary = False
        elif form == "RW":
            direction = CatalystDirection.SHORT
            score = Decimal("65.00")
            binary = False
        elif form in {"424B4", "EFFECT"}:
            direction = CatalystDirection.LONG
            score = Decimal("72.00")
            binary = False
        else:
            direction = CatalystDirection.NEUTRAL
            score = Decimal("55.00")
            binary = False

        acc_no = (row.get("accession_number") or "").strip()
        file_no = (row.get("file_number") or "").strip().upper()
        items_norm = sorted(set(_SEC_8K_ITEM_CODE_RE.findall(items_raw))) if items else []
        suffix_parts: list[str] = []
        if acc_no:
            suffix_parts.append(_slug(acc_no))
        suffix_parts.append(str(accepted_ns))
        if items_norm:
            suffix_parts.append(_slug("_".join(items_norm)))
        # One submission can carry several file numbers. They tell filings apart only when there is
        # no accession number to do it.
        if file_no and not acc_no:
            suffix_parts.append(_slug(file_no))
        uniq_suffix = "_".join(suffix_parts)
        ev_id = f"EVT_SEC_{sym}_{_slug(form)}_{filed}_{uniq_suffix}"
        candidate = CatalystEventV1(
            event_id=ev_id,
            symbol=sym,
            sector=(row.get("sic") or "SEC").strip() or "SEC",
            category=CatalystCategory.SEC_FILING,
            sub_type=f"SEC_{_slug(form)}",
            title=f"{sym} SEC Form {form} ({filed})",
            scheduled_date_utc=public_dt,
            known_at_ns=known_ns,
            event_window_start_utc=public_dt,
            event_window_end_utc=public_dt + timedelta(hours=8),
            direction=direction,
            impact_score=score,
            binary_risk_flag=binary,
            metadata={
                "cik": row["cik"],
                "form": form,
                "filed": filed,
                "accepted": _ns_to_utc_iso_exact(accepted_ns),
                "items": items_raw,
                "accession_number": acc_no,
                "file_number": file_no,
                "sic": row.get("sic") or "",
                "exchange": row.get("exchange") or "",
                **({} if public_ns is None else {"disseminated": _ns_to_utc_iso_exact(public_ns)}),
            },
            citation=citation,
        )
        prev = events_by_id.get(ev_id)
        if prev is None or (
            (
                candidate.direction == CatalystDirection.SHORT
                and prev.direction != CatalystDirection.SHORT
            )
            or (
                candidate.known_at_ns >= prev.known_at_ns
                and not (
                    prev.direction == CatalystDirection.SHORT
                    and candidate.direction != CatalystDirection.SHORT
                )
            )
        ):
            events_by_id[ev_id] = candidate

    return _ordered_events(events_by_id.values())


# ---------------------------------------------------------------------------
# Feature 5: FDA Catalyst Ingestion & Stockbee FDA_EP Rubric
# ---------------------------------------------------------------------------


def load_fda_catalyst_schedule(
    *,
    fda_catalysts_path: Path | None = None,
    as_of_ns: int,
    prewall_enforced: bool = True,
) -> list[CatalystEventV1]:
    """Load PIT-verified FDA catalysts (PDUFA, AdCom, ClinicalTrials, openFDA) with EP rubric."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_fda_catalyst_schedule",
    )
    resolved_path = fda_catalysts_path or (
        DEFAULT_MARKET_DATA_ROOT / "public-tables" / "fda_catalysts.parquet"
    )
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Offline FDA catalysts Parquet missing at {resolved_path}")

    tables, _ = _read_tables(as_of_ns, prewall_enforced, fda_catalysts=resolved_path)
    return _fda_events(tables.get("fda_catalysts", pl.DataFrame()), as_of_ns)


def _fda_events(df: pl.DataFrame, as_of_ns: int) -> list[CatalystEventV1]:
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    # PIT revision resolution: keep single latest row per event_id with known_at_ns <= as_of_ns
    latest_rows: dict[str, dict[str, Any]] = {}
    for row in df.iter_rows(named=True):
        known_ns = row["known_at_ns"]
        spdx = row.get("spdx_license") or ""
        cit_src = row.get("citation_source") or ""
        if not cit_src.strip() or not is_allowed_spdx_and_source(spdx, cit_src):
            continue
        eid = (row.get("event_id") or "").strip()
        if not eid:
            continue
        prev = latest_rows.get(eid)
        if prev is None or known_ns >= prev["known_at_ns"]:
            latest_rows[eid] = dict(row)

    events: list[CatalystEventV1] = []
    for eid, row in latest_rows.items():
        target_dt = row["target_date_utc"]
        known_ns = row["known_at_ns"]
        sym = (row.get("symbol") or "").strip().upper()
        if not _SYMBOL_RE.fullmatch(sym):
            continue
        ev_type = (row.get("event_type") or "PDUFA").strip().upper()
        status = (row.get("status") or "").strip().upper()
        headline = (row.get("headline") or f"{sym} {ev_type}").strip()
        if not ev_type or not headline:
            continue
        yes_v = row.get("adcom_vote_yes") or 0
        no_v = row.get("adcom_vote_no") or 0
        ep_base = row["ep_rubric_base"] if row.get("ep_rubric_base") is not None else 75.0
        spdx = row["spdx_license"].strip()
        cit_src = row["citation_source"].strip()

        ep = score_stockbee_ep_catalyst(
            catalyst_type="fda_approval",
            headline=headline,
            ep_rubric_base=ep_base,
            adcom_vote_yes=yes_v if (yes_v + no_v) > 0 else None,
            adcom_vote_no=no_v if (yes_v + no_v) > 0 else None,
            status=f"{ev_type} {status}",
        )

        if ep["adverse_hit"] or "CRL" in ev_type or status in {"CLINICAL_HOLD", "TERMINATED"}:
            direction = CatalystDirection.SHORT
        elif (
            ep["vote_split"] or status in {"EXTENDED"} or (yes_v + no_v == 0 and ev_type == "PDUFA")
        ):
            direction = CatalystDirection.TWO_SIDED_VOL
        elif yes_v > no_v or ep["composite_score"] >= 80.0:
            direction = CatalystDirection.LONG
        else:
            direction = CatalystDirection.TWO_SIDED_VOL

        events.append(
            CatalystEventV1(
                event_id=eid,
                symbol=sym,
                sector=(row.get("sic") or "2834").strip() or "2834",
                category=CatalystCategory.FDA_CATALYST,
                sub_type=ev_type,
                title=headline,
                scheduled_date_utc=target_dt,
                known_at_ns=known_ns,
                event_window_start_utc=target_dt - timedelta(hours=12),
                event_window_end_utc=target_dt + timedelta(hours=12),
                direction=direction,
                impact_score=_decimal_score(ep["composite_score"]),
                binary_risk_flag=True,
                metadata={
                    "cik": row.get("cik") or 0,
                    "sic": row.get("sic") or "2834",
                    "trial_id": row.get("trial_id") or "",
                    "phase": row.get("phase") or "",
                    "status": status,
                    "adcom_vote_yes": yes_v,
                    "adcom_vote_no": no_v,
                    "ep_type": str(ep["ep_type"]),
                    "ep_rating": str(ep["rating"]),
                    "adverse_deduction_applied": bool(ep["adverse_hit"]),
                },
                citation=_citation_for_fda(cit_src, spdx, as_of_dt),
            )
        )

    return _ordered_events(events)


# ---------------------------------------------------------------------------
# Feature 6: Macro, Non-Market and PEAD Feeds
# ---------------------------------------------------------------------------


def _incentive_events(
    df: pl.DataFrame, as_of_ns: int, category: CatalystCategory
) -> list[CatalystEventV1]:
    macro = category == CatalystCategory.MACRO_INCENTIVE
    events: list[CatalystEventV1] = []
    for row in df.iter_rows(named=True):
        cat_str = (row.get("category") or "").strip().upper()
        if cat_str != category.value:
            continue
        known_ns = row["known_at_ns"]
        spdx = row.get("spdx_license") or ""
        cit_src = row.get("citation_source") or ""
        if not cit_src.strip() or not is_allowed_spdx_and_source(spdx, cit_src):
            continue
        sched_dt = row["scheduled_date_utc"]
        eid = (row.get("event_id") or "").strip()
        sym_raw = row.get("symbol")
        sym = sym_raw.strip().upper() if sym_raw is not None and sym_raw.strip() else None
        direction = (
            (row.get("direction") or ("TWO_SIDED_VOL" if macro else "NEUTRAL")).strip().upper()
        )
        if not eid or (sym and not _SYMBOL_RE.fullmatch(sym)) or direction not in CatalystDirection:
            continue
        if any(row.get(k) and not row[k].strip() for k in ("title", "sector", "sub_type")):
            continue
        events.append(
            CatalystEventV1(
                event_id=eid,
                symbol=sym,
                sector=(row.get("sector") or ("MACRO" if macro else "POLICY")).strip().upper(),
                category=category,
                sub_type=(row.get("sub_type") or ("MACRO_EVENT" if macro else "POLICY_INCENTIVE"))
                .strip()
                .upper(),
                title=(row.get("title") or eid).strip(),
                scheduled_date_utc=sched_dt,
                known_at_ns=known_ns,
                event_window_start_utc=sched_dt - timedelta(hours=4 if macro else 6),
                event_window_end_utc=sched_dt + timedelta(hours=4 if macro else 12),
                direction=CatalystDirection(direction),
                impact_score=_decimal_score(
                    row["impact_score"]
                    if row.get("impact_score") is not None
                    else (75.0 if macro else 70.0)
                ),
                binary_risk_flag=row.get("binary_risk_flag", False),
                metadata={"source": cit_src},
                citation=_citation_for_incentive(cit_src, spdx, _ns_to_utc_dt(as_of_ns)),
            )
        )

    return events


def load_macro_incentive_schedule(
    *,
    incentive_calendar_path: Path | None = None,
    alfred_vintages_path: Path | None = None,
    as_of_ns: int,
    prewall_enforced: bool = True,
) -> list[CatalystEventV1]:
    """Load PIT macro calendar (FOMC/BLS/BEA/OPEX) + ALFRED vintages into MACRO_INCENTIVE."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_macro_incentive_schedule",
    )
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    resolved_inc = incentive_calendar_path or (pub_dir / "incentive_calendar.parquet")
    resolved_alfred = alfred_vintages_path or (pub_dir / "alfred_macro_vintages.parquet")

    if incentive_calendar_path is not None and not incentive_calendar_path.is_file():
        raise FileNotFoundError(f"Offline incentive calendar missing at {incentive_calendar_path}")
    if alfred_vintages_path is not None and not alfred_vintages_path.is_file():
        raise FileNotFoundError(f"Offline ALFRED vintages missing at {alfred_vintages_path}")

    tables, _ = _read_tables(
        as_of_ns,
        prewall_enforced,
        incentive_calendar=resolved_inc,
        alfred_macro_vintages=resolved_alfred,
    )
    return _macro_events(tables, as_of_ns, prewall_enforced)


def _macro_events(
    tables: dict[str, pl.DataFrame], as_of_ns: int, prewall_enforced: bool
) -> list[CatalystEventV1]:
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    as_of_d = as_of_dt.date()
    events_by_id: dict[str, CatalystEventV1] = {}
    if (inc := tables.get("incentive_calendar")) is not None:
        events_by_id.update(
            (e.event_id, e)
            for e in _incentive_events(inc, as_of_ns, CatalystCategory.MACRO_INCENTIVE)
        )
    if (vintages := tables.get("alfred_macro_vintages")) is not None:
        wall = min(as_of_d, date.fromisoformat(DISCOVERY_WALL_ISO))
        vint_df = (
            vintages.lazy()
            .filter(
                pl.col("vintage_date") <= wall,
                pl.col("observation_date") <= wall,
            )
            .sort(["series_id", "observation_date", "vintage_date"])
            .group_by(["series_id", "observation_date"], maintain_order=True)
            .last()
            .collect()
        )
        if vint_df.height > 0:
            latest_by_series = (
                vint_df.sort(["series_id", "vintage_date"]).group_by("series_id").last()
            )
            for row in latest_by_series.iter_rows(named=True):
                sid = row["series_id"].strip().upper()
                vin_d: date = row["vintage_date"]
                vin_dt = datetime(vin_d.year, vin_d.month, vin_d.day, 12, 30, tzinfo=UTC)
                vin_ns = max(row.get("known_at_ns") or 0, _dt_to_ns(vin_dt))
                eid = f"EVT_MACRO_ALFRED_{sid}_{vin_d.isoformat()}"
                events_by_id[eid] = CatalystEventV1(
                    event_id=eid,
                    symbol=None,
                    sector="MACRO",
                    category=CatalystCategory.MACRO_INCENTIVE,
                    sub_type=f"ALFRED_{sid}_VINTAGE",
                    title=f"ALFRED PIT Vintage Release {sid} ({vin_d.isoformat()})",
                    scheduled_date_utc=vin_dt,
                    known_at_ns=vin_ns,
                    event_window_start_utc=vin_dt,
                    event_window_end_utc=vin_dt + timedelta(hours=6),
                    direction=CatalystDirection.TWO_SIDED_VOL,
                    impact_score=Decimal("78.00"),
                    binary_risk_flag=False,
                    metadata={
                        "series_id": sid,
                        "observation_date": row["observation_date"].isoformat(),
                        "vintage_date": vin_d.isoformat(),
                        "value": row["value"],
                    },
                    citation=_citation_for_incentive("alfred-fredapi", "MIT", as_of_dt),
                )

    # Deterministic XNYS monthly OPEX & quad-witching schedule via exchange_calendars
    year = as_of_d.year
    known_cal_ns = min(as_of_ns, _dt_to_ns(datetime(year, 1, 2, 12, 0, tzinfo=UTC)))
    if known_cal_ns <= 0:
        known_cal_ns = as_of_ns
    for month in (3, 6, 9, 12):
        first_day = date(year, month, 1)
        # 3rd Friday of month (weekday 4 == Friday)
        days_to_fri = (4 - first_day.weekday()) % 7
        third_friday = first_day + timedelta(days=days_to_fri + 14)
        opex_session = _roll_xnys_session(third_friday, direction="previous")
        if prewall_enforced and opex_session > date.fromisoformat(DISCOVERY_WALL_ISO):
            continue
        opex_dt = datetime(
            opex_session.year, opex_session.month, opex_session.day, 20, 0, tzinfo=UTC
        )
        opex_id = f"EVT_MACRO_QUAD_OPEX_{opex_session.isoformat()}"
        if opex_id not in events_by_id:
            events_by_id[opex_id] = CatalystEventV1(
                event_id=opex_id,
                symbol=None,
                sector="MACRO",
                category=CatalystCategory.MACRO_INCENTIVE,
                sub_type="QUARTERLY_QUAD_WITCHING_OPEX",
                title=f"XNYS Quad-Witching OPEX ({opex_session.isoformat()})",
                scheduled_date_utc=opex_dt,
                known_at_ns=known_cal_ns,
                event_window_start_utc=opex_dt - timedelta(hours=6),
                event_window_end_utc=opex_dt,
                direction=CatalystDirection.TWO_SIDED_VOL,
                impact_score=Decimal("75.00"),
                binary_risk_flag=False,
                metadata={
                    "third_friday": third_friday.isoformat(),
                    "session": opex_session.isoformat(),
                },
                citation=_citation_for_incentive("exchange-calendars-xnys", "Apache-2.0", as_of_dt),
            )

    return _ordered_events(events_by_id.values())


def load_non_market_incentive_schedule(
    *,
    incentive_calendar_path: Path | None = None,
    as_of_ns: int,
    prewall_enforced: bool = True,
) -> list[CatalystEventV1]:
    """Load Federal Register, USASpending & sector-scoped NON_MARKET_INCENTIVE events."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_non_market_incentive_schedule",
    )
    resolved_inc = incentive_calendar_path or (
        DEFAULT_MARKET_DATA_ROOT / "public-tables" / "incentive_calendar.parquet"
    )
    if not resolved_inc.is_file():
        raise FileNotFoundError(f"Offline incentive calendar Parquet missing at {resolved_inc}")

    tables, _ = _read_tables(as_of_ns, prewall_enforced, incentive_calendar=resolved_inc)
    return _ordered_events(
        _incentive_events(
            tables.get("incentive_calendar", pl.DataFrame()),
            as_of_ns,
            CatalystCategory.NON_MARKET_INCENTIVE,
        )
    )


def _has_price_bar_gap(bars: Sequence[Mapping[str, Any]]) -> str | None:
    for idx, bar in enumerate(bars):
        for col in ("open", "high", "low", "close"):
            val = bar.get(col)
            if isinstance(val, bool) or val is None:
                return f"bar[{idx}].{col} missing or boolean"
            if not math.isfinite(val) or val <= 0.0:
                return f"bar[{idx}].{col} non-positive or non-finite ({val!r})"
        vol = bar.get("volume", 0.0)
        if isinstance(vol, bool) or vol is None:
            return f"bar[{idx}].volume missing or boolean"
        if not math.isfinite(vol) or vol < 0.0:
            return f"bar[{idx}].volume negative or non-finite ({vol!r})"
    return None


def load_pead_catalyst_schedule(
    *,
    sec_filings_path: Path | None = None,
    sec_symbols_path: Path | None = None,
    ohlcv_path: Path | None = None,
    ohlcv_df: pl.DataFrame | None = None,
    as_of_ns: int,
    watch_weeks: int = 5,
    min_gap_pct: float = 3.0,
    min_price: float = 10.0,
    min_adv20_usd: float = 25_000_000.0,
    prewall_enforced: bool = True,
) -> tuple[list[CatalystEventV1], dict[str, Any]]:
    """Evaluate pead-screener weekly candle FSM over offline SEC 8-K/10-Q/10-K & OHLCV bars."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_pead_catalyst_schedule",
    )
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    filings = sec_filings_path or pub_dir / "sec_filings.parquet"
    symbols = sec_symbols_path or pub_dir / "sec_symbols.parquet"
    if not filings.is_file() or not symbols.is_file():
        raise FileNotFoundError(f"Offline SEC Parquet files missing ({filings}, {symbols})")
    tables, _ = _read_tables(
        as_of_ns,
        prewall_enforced,
        sec_filings=filings,
        sec_symbols=symbols,
        ohlcv=ohlcv_df if ohlcv_df is not None else ohlcv_path,
    )
    return _pead_events(tables, as_of_ns, watch_weeks, min_gap_pct, min_price, min_adv20_usd)


def _pead_events(
    tables: dict[str, pl.DataFrame],
    as_of_ns: int,
    watch_weeks: int = 5,
    min_gap_pct: float = 3.0,
    min_price: float = 10.0,
    min_adv20_usd: float = 25_000_000.0,
) -> tuple[list[CatalystEventV1], dict[str, Any]]:
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    as_of_d = as_of_dt.date()
    sec_events = _sec_events(tables, as_of_ns, lookback_days=max(7, (watch_weeks + 1) * 7))
    earnings_events = [
        ev
        for ev in sec_events
        if (
            str(ev.metadata.get("form", "")).upper().startswith("8-K")
            and "2.02" in str(ev.metadata.get("items", ""))
        )
        or str(ev.metadata.get("form", "")).upper() in {"10-Q", "10-K"}
    ]

    bars_frame = tables.get("ohlcv")
    exclusions: list[dict[str, str]] = []
    pead_events: list[CatalystEventV1] = []
    citation = _citation_for_sec(as_of_dt)

    for ev in earnings_events:
        if ev.symbol is None:
            continue
        sym = ev.symbol
        earn_date = ev.scheduled_date_utc.date()
        weeks_elapsed = max(0, (as_of_d - earn_date).days // 7)
        if weeks_elapsed > watch_weeks:
            stage = "EXPIRED"
            continue

        stage = "MONITORING"
        gap_pct = 0.0
        red_high: float | None = None
        red_low: float | None = None
        adv20_usd = 0.0
        score_val = 68.0

        if bars_frame is not None and bars_frame.height > 0:
            sym_bars = (
                bars_frame.filter(pl.col("symbol").str.to_uppercase() == sym)
                .sort("date")
                .to_dicts()
            )
            gap_err = _has_price_bar_gap(sym_bars)
            if gap_err is not None:
                exclusions.append(
                    {
                        "symbol": sym,
                        "date": as_of_d.isoformat(),
                        "reason": f"PriceBarGap: {gap_err}",
                    }
                )
                continue
            if len(sym_bars) < 2 or not isinstance(sym_bars[0]["date"], date):
                continue

            recent_20 = sym_bars[-20:]
            adv20_usd = sum(b["close"] * b["volume"] for b in recent_20) / len(recent_20)
            last_close = sym_bars[-1]["close"]
            if last_close <= min_price or adv20_usd < min_adv20_usd:
                continue

            post_bars = [b for b in sym_bars if b["date"] >= earn_date]
            pre_bars = [b for b in sym_bars if b["date"] < earn_date]
            if not post_bars or not pre_bars:
                continue

            prev_c = pre_bars[-1]["close"]
            earn_open = post_bars[0]["open"]
            gap_pct = ((earn_open - prev_c) / prev_c) * 100.0
            if not math.isfinite(gap_pct) or not math.isfinite(adv20_usd) or gap_pct < min_gap_pct:
                continue

            # Aggregate post-earnings daily bars into ISO-week candles
            weekly_buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for b in post_bars:
                iso = b["date"].isocalendar()
                weekly_buckets.setdefault((iso.year, iso.week), []).append(b)
            weekly_candles = [
                {
                    "open": grp[0]["open"],
                    "high": max(x["high"] for x in grp),
                    "low": min(x["low"] for x in grp),
                    "close": grp[-1]["close"],
                    "volume": sum(x["volume"] for x in grp),
                }
                for _, grp in sorted(weekly_buckets.items())
            ]
            for idx, wc in enumerate(weekly_candles):
                if wc["close"] < wc["open"] and idx < len(weekly_candles) - 1:
                    red_high = wc["high"]
                    red_low = wc["low"]
                elif wc["close"] < wc["open"]:
                    red_high = wc["high"]
                    red_low = wc["low"]
                    stage = "SIGNAL_READY"
                elif red_high is not None and wc["close"] >= wc["open"] and wc["close"] > red_high:
                    stage = "BREAKOUT"
            if red_high is not None and stage == "MONITORING":
                stage = "SIGNAL_READY"
            score_val = 88.0 if stage == "BREAKOUT" else (78.0 if stage == "SIGNAL_READY" else 70.0)
            if gap_pct >= 5.0:
                score_val = min(98.0, score_val + 4.0)

        pead_id = f"EVT_PEAD_{sym}_{earn_date.isoformat()}"
        pead_events.append(
            CatalystEventV1(
                event_id=pead_id,
                symbol=sym,
                sector=ev.sector,
                category=CatalystCategory.EARNINGS_PEAD,
                sub_type=f"PEAD_{stage}",
                title=f"{sym} PEAD Drift ({stage})",
                scheduled_date_utc=ev.scheduled_date_utc,
                known_at_ns=ev.known_at_ns,
                event_window_start_utc=ev.scheduled_date_utc,
                event_window_end_utc=ev.scheduled_date_utc + timedelta(weeks=watch_weeks),
                direction=CatalystDirection.LONG,
                impact_score=_decimal_score(score_val),
                binary_risk_flag=False,
                metadata={
                    "pead_stage": stage,
                    "gap_pct": round(gap_pct, 2),
                    "adv20_usd": round(adv20_usd, 2),
                    "red_candle_high": red_high if red_high is not None else 0.0,
                    "red_candle_low": red_low if red_low is not None else 0.0,
                    "watch_weeks": watch_weeks,
                },
                citation=citation,
            )
        )

    return (
        _ordered_events(pead_events),
        {
            "schema_version": "tier0.pead-screener-summary.v1",
            "events_count": len(pead_events),
            "price_bar_gap_exclusions": exclusions,
        },
    )


class FeedSchedule(CatalystScheduleV1):
    """metadata reports unreadable_time_count and unreadable_items_count once per filing.

    Each present source has <source>_unreadable_count (rows) and <source>_unavailable
    (one for an unusable file). These counts stay out of the V1 wire format.

    A FeedSchedule compares unequal to a plain CatalystScheduleV1 with the same events.
    """

    counts: tuple[tuple[str, int], ...] = Field(alias="metadata", exclude=True)

    @field_validator("counts", mode="before")
    @classmethod
    def _validate_counts(cls, counts: Any) -> tuple[tuple[str, int], ...]:
        return tuple(cls._validate_category_counts_before(counts).items())

    @property
    def metadata(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self.counts))

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        return self.model_copy(deep=True)

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        return super().model_copy(update={"metadata": self.metadata, **(update or {})}, deep=deep)


def load_unified_catalyst_schedule(
    *,
    as_of_ns: int,
    ipo_events_path: Path | None = None,
    sec_filings_path: Path | None = None,
    sec_symbols_path: Path | None = None,
    fda_catalysts_path: Path | None = None,
    incentive_calendar_path: Path | None = None,
    alfred_vintages_path: Path | None = None,
    ohlcv_path: Path | None = None,
    sec_lookback_days: int | None = None,
    allow_network: bool = False,
    prewall_enforced: bool = True,
) -> FeedSchedule:
    """Assemble all six feeds locally. Existing callers explicitly pass False."""
    if allow_network is not False:
        raise ValueError("Catalyst schedules are offline only. Pass allow_network=False.")
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_unified_catalyst_schedule",
    )
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    tables, counts = _read_tables(
        as_of_ns,
        prewall_enforced,
        ipo_events=ipo_events_path or pub_dir / "ipo_events.parquet",
        sec_filings=sec_filings_path or pub_dir / "sec_filings.parquet",
        sec_symbols=sec_symbols_path or pub_dir / "sec_symbols.parquet",
        fda_catalysts=fda_catalysts_path or pub_dir / "fda_catalysts.parquet",
        incentive_calendar=incentive_calendar_path or pub_dir / "incentive_calendar.parquet",
        alfred_macro_vintages=alfred_vintages_path or pub_dir / "alfred_macro_vintages.parquet",
        ohlcv=ohlcv_path,
    )
    all_events = _ipo_events(tables, as_of_ns)
    all_events.extend(_sec_events(tables, as_of_ns, lookback_days=sec_lookback_days))
    pead, _ = _pead_events(tables, as_of_ns)
    all_events.extend(pead)
    if (fda := tables.get("fda_catalysts")) is not None:
        all_events.extend(_fda_events(fda, as_of_ns))
    if "incentive_calendar" in tables or "alfred_macro_vintages" in tables:
        all_events.extend(_macro_events(tables, as_of_ns, prewall_enforced))
    if (inc := tables.get("incentive_calendar")) is not None:
        all_events.extend(_incentive_events(inc, as_of_ns, CatalystCategory.NON_MARKET_INCENTIVE))
    schedule = build_catalyst_schedule(
        events=all_events,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
    )
    return FeedSchedule(
        events=schedule.events,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        metadata=counts,
    )


__all__ = [
    "EP_CATALYST_BASE_SCORES",
    "EP_TYPE_BY_CATALYST",
    "FeedSchedule",
    "build_edgar_filing_population",
    "load_fda_catalyst_schedule",
    "load_ipo_schedule",
    "load_macro_incentive_schedule",
    "load_non_market_incentive_schedule",
    "load_pead_catalyst_schedule",
    "load_sec_catalyst_schedule",
    "load_unified_catalyst_schedule",
    "score_stockbee_ep_catalyst",
]
