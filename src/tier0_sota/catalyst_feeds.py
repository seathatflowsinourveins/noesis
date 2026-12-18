"""Offline-first point-in-time (PIT) catalyst & incentive feed adapters (ADR-0043 L1).

All adapters enforce:
- Causal PIT ordering (`known_at_ns <= as_of_ns`) and pre-wall cutoff (`<= 2026-10-15`)
- OSI SPDX license & banned-source firewall (`is_allowed_spdx_and_source`)
- Strict offline-first Parquet/JSON/DuckDB readers with lazy official SDKs
  (`edgar`, `fredapi`, `alpaca`, `exchange_calendars`, `duckdb`) and zero raw HTTP/sockets.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import polars as pl

from tier0_sota.catalysts import (
    EFFECTIVE_PREWALL_NS,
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
    get_xnys_calendar,
    load_causal_fred_vintages,
    validate_pit_duckdb_sql,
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
_SEALED_HOLDOUT_START_DATE = date(2026, 10, 2)
_SEALED_HOLDOUT_END_DATE = date(2026, 10, 15)
_SEC_8K_ITEM_CODE_RE = re.compile(r"\b([1-9]\.\d{2})\b")
# ASCII-only strict ISO-8601 calendar grammar (optional `:SS`, fraction only with seconds).
_SEC_14DIGIT_TS_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})$", re.ASCII)
_ISO_STRICT_EXT_TZ_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2})(?::(\d{2})(?:[.,](\d+))?)?"
    r"([Zz]|[+-](?:[01]\d|2[0-3])(?::?[0-5]\d)?)$",
    re.ASCII,
)
_ISO_STRICT_BASIC_TZ_RE = re.compile(
    r"^(\d{4})(\d{2})(\d{2})[Tt ](\d{2})(\d{2})(?:(\d{2})(?:[.,](\d+))?)?"
    r"([Zz]|[+-](?:[01]\d|2[0-3])(?::?[0-5]\d)?)$",
    re.ASCII,
)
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
# strictly after the Unix epoch (parity with the Python `raw <= 0 -> None` rule) and
# no later than 2259-12-31T23:59:59.999999Z (inside int64 `Datetime("ns")` range).
_PL_EPOCH_UTC_DT = datetime(1970, 1, 1, tzinfo=UTC)
_PL_MAX_UTC_DT = datetime(2259, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
_PL_MAX_UTC_NS = ((_PL_MAX_UTC_DT - _PL_EPOCH_UTC_DT) // timedelta(microseconds=1)) * 1_000 + 999
_DILUTIVE_OFFERING_TEXT_RE = re.compile(
    r"\b(at[- ]the[- ]market|atm\s+offering|atm\s+program|sales\s+agreement|"
    r"equity\s+distribution|underwriting\s+agreement|securities\s+purchase\s+agreement|"
    r"placement\s+agency|registered\s+direct|warrant\s+inducement|convertible\s+note|"
    r"convertible\s+debenture|private\s+placement|pipe\s+financing|secondary\s+offering|"
    r"shelf\s+takedown|equity\s+line|eloc|common\s+stock\s+purchase\s+agreement|"
    r"unregistered\s+sales|dilution|dilutive)\b",
    re.IGNORECASE,
)
_NON_CONVERTIBLE_DEBT_NOTE_RE = re.compile(
    r"\b(?:senior\s+notes?|medium[- ]term\s+notes?|floating\s+rate\s+notes?|"
    r"fixed[- ]to[- ]floating|debentures?|subordinated\s+notes?)\b",
    re.IGNORECASE,
)
_DEBT_SHELF_EQUITY_HYBRID_EXCLUSION_RE = re.compile(
    r"\b(?:common\s+(?:stock|shares?)|ordinary\s+shares?|class\s+[a-z]\s+shares?|"
    r"adss?|adrs?|american\s+depositary\s+(?:shares?|receipts?)|"
    r"depositary\s+(?:shares?|receipts?)|warrants?|convertible|conversion|"
    r"exchangeable|preferred|at[- ]the[- ]market|atm\s+offering|atm\s+program|"
    r"equity\s+distribution|equity[- ]linked|equity\s+line|eloc|units?|pre[- ]funded|"
    r"registered\s+direct|pipes?|pipe\s+financing|unregistered\s+sales|"
    r"secondary\s+offering|dilution|dilutive)\b",
    re.IGNORECASE,
)
_DEBT_SHELF_CANDIDATE_FORMS: frozenset[str] = frozenset({"424B5", "S-3ASR"})
_TOXIC_OFFERING_FORMS: frozenset[str] = frozenset({"424B5", "424B4"})
_SHELF_DILUTION_FORMS: frozenset[str] = frozenset(
    {
        "S-3",
        "S-3/A",
        "S-3ASR",
        "S-3MEF",
        "F-3",
        "F-3/A",
        "F-3ASR",
        "EFFECT",
        "S-1",
        "S-1/A",
        "F-1",
        "F-1/A",
    }
)
_DELISTING_SEC_FORMS: frozenset[str] = frozenset({"25", "25-NSE"})
_DILUTIVE_8K_ITEMS: frozenset[str] = frozenset({"3.02"})
_ADVERSE_8K_ITEMS: frozenset[str] = frozenset({"1.03", "3.01", "4.02"})
_IGNITION_CATALYST_8K_ITEMS: frozenset[str] = frozenset({"2.02", "8.01", "1.01"})
_EDGAR_GUARD_FORMS: frozenset[str] = (
    _TOXIC_OFFERING_FORMS
    | _SHELF_DILUTION_FORMS
    | _DELISTING_SEC_FORMS
    | frozenset({"8-K", "8-K/A", "RW"})
)

logger = logging.getLogger(__name__)

_MACRO_COMPONENT_WEIGHTS: dict[str, float] = {
    "concentration": 0.25,
    "yield_curve": 0.20,
    "credit_conditions": 0.15,
    "size_factor": 0.15,
    "equity_bond": 0.15,
    "sector_rotation": 0.10,
}

# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_ATTR_MISSING = object()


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


def _parse_utc_dt_strict(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.astimezone(UTC) if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
    text = str(raw).strip()
    if not text:
        return None
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _parse_date_strict(raw: Any) -> date | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return (raw.astimezone(UTC) if raw.tzinfo is not None else raw).date()
    if isinstance(raw, date):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    match = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
    if not match:
        return None
    try:
        return date.fromisoformat(match.group(1))
    except ValueError:
        return None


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
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _extract_int(raw: Any, default: int) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, str) and not raw.strip():
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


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
        repo = source_label or "FDA/openfda"
    return _build_citation(
        citation_id=f"cit-fda-{_slug(source_label).lower()}",
        source_name=source_label or "openFDA",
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


def _load_symbol_lookup(sec_symbols_path: Path | None) -> dict[int, dict[str, str]]:
    if sec_symbols_path is None or not sec_symbols_path.is_file():
        return {}
    df = pl.read_parquet(sec_symbols_path)
    out: dict[int, dict[str, str]] = {}
    for row in df.iter_rows(named=True):
        cik_raw = row.get("cik")
        sym_raw = row.get("symbol")
        if cik_raw is None or sym_raw is None:
            continue
        sym = str(sym_raw).strip().upper()
        if not sym:
            continue
        out[int(cik_raw)] = {
            "symbol": sym,
            "exchange": str(row.get("exchange") or "UNKNOWN").strip(),
            "name": str(row.get("name") or sym).strip(),
            "sic": str(row.get("sic") or "0000").strip(),
            "category": str(row.get("category") or "").strip(),
            "entity_type": str(row.get("entity_type") or "").strip(),
        }
    return out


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
    allow_network: bool = False,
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
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    resolved_ipo = (
        ipo_events_path if ipo_events_path is not None else (pub_dir / "ipo_events.parquet")
    )
    resolved_sec = (
        sec_filings_path if sec_filings_path is not None else (pub_dir / "sec_filings.parquet")
    )
    resolved_sym = (
        sec_symbols_path if sec_symbols_path is not None else (pub_dir / "sec_symbols.parquet")
    )

    if ipo_events_path is not None and not ipo_events_path.is_file() and not allow_network:
        raise FileNotFoundError(f"Offline IPO events Parquet missing at {ipo_events_path}")
    if sec_filings_path is not None and not sec_filings_path.is_file() and not allow_network:
        raise FileNotFoundError(f"Offline SEC filings Parquet missing at {sec_filings_path}")
    if not resolved_ipo.is_file() and not resolved_sec.is_file() and not allow_network:
        raise FileNotFoundError(
            f"Offline IPO/SEC Parquet files missing ({resolved_ipo}, {resolved_sec})"
        )

    citation = _citation_for_sec(as_of_dt)
    sym_lookup = _load_symbol_lookup(resolved_sym)
    withdrawn_ciks: set[int] = set()
    withdrawn_symbols: set[str] = set()

    # Pass 1: Read ipo_events.parquet if present to identify withdrawn offerings & IPO metadata
    ipo_rows: list[dict[str, Any]] = []
    if resolved_ipo.is_file():
        ipo_df = pl.read_parquet(resolved_ipo)
        for row in ipo_df.iter_rows(named=True):
            known_ns = int(row.get("known_at_ns") or 0)
            if known_ns <= 0 or known_ns > as_of_ns:
                continue
            if prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS:
                continue
            sym = str(row.get("symbol") or "").strip().upper()
            cik_val = int(row.get("cik") or 0)
            form_val = str(row.get("form") or "").strip().upper()
            is_withdrawn = bool(row.get("withdrawn")) or form_val == "RW"
            if is_withdrawn:
                if cik_val > 0:
                    withdrawn_ciks.add(cik_val)
                if sym:
                    withdrawn_symbols.add(sym)
                continue
            ipo_rows.append(dict(row))

    # Pass 2: Read sec_filings.parquet for S-1/S-1A/F-1/F-1A/424B4/CERT/EFFECT/RW
    sec_ipo_records: dict[tuple[int, str, str], dict[str, Any]] = {}
    if resolved_sec.is_file():
        sec_df = (
            pl.scan_parquet(str(resolved_sec))
            .filter(pl.col("form").cast(pl.String).str.to_uppercase().is_in(sorted(_IPO_SEC_FORMS)))
            .collect()
        )
        for row in sec_df.iter_rows(named=True):
            acc_dt = _parse_utc_dt_strict(row.get("accepted"))
            if acc_dt is None:
                continue
            known_ns = _dt_to_ns(acc_dt)
            if known_ns > as_of_ns or (prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS):
                continue
            cik_val = int(row.get("cik") or 0)
            form_val = str(row.get("form") or "").strip().upper()
            filed_str = str(row.get("filed") or acc_dt.date().isoformat()).strip()
            if form_val == "RW":
                if cik_val > 0:
                    withdrawn_ciks.add(cik_val)
                sym_info = sym_lookup.get(cik_val)
                if sym_info:
                    withdrawn_symbols.add(sym_info["symbol"])
                continue
            dedup_key = (cik_val, form_val, filed_str)
            prev = sec_ipo_records.get(dedup_key)
            if prev is None or known_ns >= int(prev["known_at_ns"]):
                sec_ipo_records[dedup_key] = {
                    "cik": cik_val,
                    "form": form_val,
                    "filed": filed_str,
                    "accepted_dt": acc_dt,
                    "known_at_ns": known_ns,
                }
    elif allow_network and not ipo_rows:
        import edgar

        identity = "NoesisTier0Research research@noesis.local"
        if hasattr(edgar, "set_identity"):
            edgar.set_identity(identity)
        filings = edgar.get_filings(form=["S-1", "424B4", "EFFECT", "RW"]).head(20)
        for filing in filings:
            acc_dt = _parse_utc_dt_strict(getattr(filing, "acceptance_datetime", None))
            if acc_dt is None:
                continue
            known_ns = _dt_to_ns(acc_dt)
            if known_ns > as_of_ns or (prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS):
                continue
            cik_val = int(getattr(filing, "cik", 0) or 0)
            form_val = str(getattr(filing, "form", "")).strip().upper()
            filed_str = str(getattr(filing, "filing_date", acc_dt.date().isoformat()))
            if form_val == "RW" and cik_val > 0:
                withdrawn_ciks.add(cik_val)
                continue
            sec_ipo_records[(cik_val, form_val, filed_str)] = {
                "cik": cik_val,
                "form": form_val,
                "filed": filed_str,
                "accepted_dt": acc_dt,
                "known_at_ns": known_ns,
            }

    events_by_id: dict[str, CatalystEventV1] = {}

    for row in ipo_rows:
        sym = str(row.get("symbol") or "").strip().upper()
        cik_val = int(row.get("cik") or 0)
        if not sym or sym in withdrawn_symbols or cik_val in withdrawn_ciks:
            continue
        known_ns = int(row["known_at_ns"])
        debut_d = _parse_date_strict(row.get("debut_date")) or _parse_date_strict(
            row.get("filing_date")
        )
        if debut_d is None:
            continue
        debut_session = _roll_xnys_session(debut_d, direction="next")
        debut_dt = datetime(
            debut_session.year, debut_session.month, debut_session.day, 13, 30, tzinfo=UTC
        )
        offer_px = _extract_float(row.get("offer_price"), 0.0)
        lockup_days = _extract_int(row.get("lockup_days"), default_lockup_days)
        form_val = str(row.get("form") or "424B4").strip().upper()
        sector = sym_lookup.get(cik_val, {}).get("sic", "IPO")

        debut_id = f"EVT_IPO_DEBUT_{sym}_{debut_session.isoformat()}"
        events_by_id[debut_id] = CatalystEventV1(
            event_id=debut_id,
            symbol=sym,
            sector=sector or "IPO",
            category=CatalystCategory.IPO_SCHEDULE,
            sub_type=f"IPO_DEBUT_{_slug(form_val)}",
            title=f"{sym} IPO Debut ({form_val}, ${offer_px:.2f})",
            scheduled_date_utc=debut_dt,
            known_at_ns=known_ns,
            event_window_start_utc=debut_dt,
            event_window_end_utc=debut_dt.replace(hour=20, minute=0),
            direction=CatalystDirection.LONG,
            impact_score=Decimal("82.00"),
            binary_risk_flag=False,
            metadata={
                "cik": cik_val,
                "form": form_val,
                "offer_price": offer_px,
                "exchange": str(row.get("exchange") or "XNYS"),
            },
            citation=citation,
        )

        raw_lockup = _parse_date_strict(row.get("lockup_expiry_date"))
        if raw_lockup is None:
            raw_lockup = debut_session + timedelta(days=lockup_days)
        lockup_session = _roll_xnys_session(raw_lockup, direction="next")
        lockup_dt = datetime(
            lockup_session.year, lockup_session.month, lockup_session.day, 13, 30, tzinfo=UTC
        )
        lockup_id = f"EVT_IPO_LOCKUP_{sym}_{lockup_session.isoformat()}"
        events_by_id[lockup_id] = CatalystEventV1(
            event_id=lockup_id,
            symbol=sym,
            sector=sector or "IPO",
            category=CatalystCategory.IPO_SCHEDULE,
            sub_type="IPO_180D_LOCKUP_EXPIRY",
            title=f"{sym} {lockup_days}-Day IPO Lockup Expiry",
            scheduled_date_utc=lockup_dt,
            known_at_ns=known_ns,
            event_window_start_utc=lockup_dt,
            event_window_end_utc=lockup_dt.replace(hour=20, minute=0),
            direction=CatalystDirection.SHORT,
            impact_score=Decimal("76.00"),
            binary_risk_flag=True,
            metadata={
                "cik": cik_val,
                "lockup_days": lockup_days,
                "lockup_expiry_date": lockup_session.isoformat(),
                "form": form_val,
            },
            citation=citation,
        )

    for (cik_val, form_val, filed_str), rec in sorted(sec_ipo_records.items()):
        if cik_val in withdrawn_ciks:
            continue
        sym_info = sym_lookup.get(cik_val)
        sym = sym_info["symbol"] if sym_info else f"CIK{cik_val}"
        if sym in withdrawn_symbols:
            continue
        acc_dt: datetime = rec["accepted_dt"]
        known_ns = int(rec["known_at_ns"])
        ev_id = f"EVT_IPO_SEC_{sym}_{_slug(form_val)}_{filed_str}"
        events_by_id[ev_id] = CatalystEventV1(
            event_id=ev_id,
            symbol=sym if sym_info else None,
            sector=sym_info["sic"] if sym_info and sym_info["sic"] else "IPO",
            category=CatalystCategory.IPO_SCHEDULE,
            sub_type=f"IPO_FILING_{_slug(form_val)}",
            title=f"{sym} SEC IPO Filing {form_val} ({filed_str})",
            scheduled_date_utc=acc_dt,
            known_at_ns=known_ns,
            event_window_start_utc=acc_dt,
            event_window_end_utc=acc_dt + timedelta(hours=8),
            direction=CatalystDirection.LONG
            if form_val in {"424B4", "EFFECT"}
            else CatalystDirection.NEUTRAL,
            impact_score=Decimal("74.00") if form_val in {"424B4", "EFFECT"} else Decimal("60.00"),
            binary_risk_flag=False,
            metadata={
                "cik": cik_val,
                "form": form_val,
                "filed": filed_str,
                "accepted": _ns_to_utc_iso_exact(known_ns),
            },
            citation=citation,
        )

    return sorted(
        events_by_id.values(),
        key=lambda ev: (ev.scheduled_date_utc, ev.known_at_ns, ev.event_id),
    )


# ---------------------------------------------------------------------------
# Feature 4: Expanded SEC Filings & Periodic Filing Windows
# ---------------------------------------------------------------------------


def _polars_bound_utc_window(expr: pl.Expr, time_unit: Literal["ns", "us", "ms"]) -> pl.Expr:
    """Null-out any UTC Datetime outside `(1970-01-01T00:00:00Z, 2259-12-31T23:59:59.999999Z]`."""
    lo = pl.lit(_PL_EPOCH_UTC_DT, dtype=pl.Datetime(time_unit, "UTC"))
    hi = pl.lit(_PL_MAX_UTC_DT, dtype=pl.Datetime(time_unit, "UTC"))
    return pl.when((expr > lo) & (expr <= hi)).then(expr).otherwise(None)


def _polars_sec_accepted_utc_expr(acc_dtype: pl.DataType, *, allow_naive_utc: bool) -> pl.Expr:
    """Parse Parquet `accepted` column to exact nanosecond UTC Datetime without format guessing."""
    if isinstance(acc_dtype, pl.Datetime):
        if acc_dtype.time_zone is not None:
            typed = pl.col("accepted").dt.convert_time_zone("UTC")
        elif allow_naive_utc:
            typed = pl.col("accepted").dt.replace_time_zone("UTC")
        else:
            return pl.lit(None, dtype=pl.Datetime("ns", "UTC"))
        # Bound in the source time unit BEFORE casting so `us` year-2611 can never overflow `ns`.
        unit: Literal["ns", "us", "ms"] = (
            acc_dtype.time_unit if acc_dtype.time_unit in ("ns", "us", "ms") else "us"
        )
        return _polars_bound_utc_window(typed, unit).dt.cast_time_unit("ns")
    if acc_dtype.is_integer():
        raw_ns = pl.col("accepted").cast(pl.Int64)
        in_window = (raw_ns > 0) & (raw_ns <= _PL_MAX_UTC_NS)
        return pl.from_epoch(
            pl.when(in_window).then(raw_ns).otherwise(None), time_unit="ns"
        ).dt.replace_time_zone("UTC")
    raw_s = pl.col("accepted").cast(pl.String).fill_null("").str.strip_chars()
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
        pl.when(is_ext_tz).then(
            tz_norm.str.to_datetime(
                "%Y-%m-%dT%H:%M:%S%:z", time_unit="ns", time_zone="UTC", strict=False
            )
        ),
        pl.when(is_basic_tz).then(
            tz_norm.str.to_datetime(
                "%Y%m%dT%H%M%S%.f%:z", time_unit="ns", time_zone="UTC", strict=False
            )
        ),
        pl.when(is_basic_tz).then(
            tz_norm.str.to_datetime(
                "%Y%m%dT%H%M%S%:z", time_unit="ns", time_zone="UTC", strict=False
            )
        ),
        pl.when(is_sec14).then(
            raw_s.str.to_datetime("%Y%m%d%H%M%S", time_unit="ns", strict=False)
            # SEC ET wall clock: nonexistent (spring-forward) AND ambiguous (fall-back) times
            # fail closed to null, matching `_parse_tz_aware_utc_and_ns_strict`.
            .dt.replace_time_zone("America/New_York", ambiguous="null", non_existent="null")
            .dt.convert_time_zone("UTC")
        ),
    ]
    if allow_naive_utc:
        is_ext_naive = raw_s.str.contains(_PL_EXT_NAIVE_RE)
        exprs.extend(
            [
                pl.when(is_ext_naive).then(
                    norm_base.str.to_datetime(
                        "%Y-%m-%dT%H:%M:%S%.f", time_unit="ns", strict=False
                    ).dt.replace_time_zone("UTC")
                ),
                pl.when(is_ext_naive).then(
                    norm_base.str.to_datetime(
                        "%Y-%m-%dT%H:%M:%S", time_unit="ns", strict=False
                    ).dt.replace_time_zone("UTC")
                ),
            ]
        )
    parsed = pl.coalesce(exprs)
    ceiled = (
        pl.when(ceil_1ns & parsed.is_not_null())
        .then(parsed + pl.duration(nanoseconds=1))
        .otherwise(parsed)
    )
    return _polars_bound_utc_window(ceiled, "ns")


def _pushdown_sec_pit_and_prewall_filters(
    lf: pl.LazyFrame,
    *,
    acc_dtype: pl.DataType,
    cutoff_dt: datetime,
    cutoff_ns: int,
    prewall_enforced: bool,
    exclude_sealed_holdout: bool = False,
    min_filed_iso: str | None = None,
    min_known_ns: int | None = None,
    drop_unparseable_accepted: bool = False,
) -> pl.LazyFrame:
    """Push down BOTH `filed` and `accepted` PIT & sealed-holdout filters before `.collect()`."""
    effective_cutoff_ns = min(cutoff_ns, EFFECTIVE_PREWALL_NS) if prewall_enforced else cutoff_ns
    effective_cutoff_dt = _ns_to_utc_dt(effective_cutoff_ns)
    max_filed_date = (
        min(effective_cutoff_dt.date(), date(2026, 10, 1))
        if exclude_sealed_holdout
        else effective_cutoff_dt.date()
    )
    max_filed_iso = max_filed_date.isoformat()

    filed_s = pl.col("filed").cast(pl.String).fill_null("").str.strip_chars()
    filed_cond: pl.Expr = (filed_s == "") | (filed_s <= max_filed_iso)
    if min_filed_iso is not None:
        filed_cond = filed_cond & ((filed_s == "") | (filed_s >= min_filed_iso))
    if exclude_sealed_holdout:
        filed_cond = filed_cond & ~((filed_s >= "2026-10-02") & (filed_s <= "2026-10-15"))

    acc_utc = _polars_sec_accepted_utc_expr(acc_dtype, allow_naive_utc=True)
    acc_ns_expr = acc_utc.dt.epoch("ns")
    acc_pit_ok: pl.Expr = acc_ns_expr <= effective_cutoff_ns
    if min_known_ns is not None:
        acc_pit_ok = acc_pit_ok & (acc_ns_expr >= min_known_ns)
    if exclude_sealed_holdout:
        acc_utc_d = acc_utc.dt.date()
        acc_et_d = acc_utc.dt.convert_time_zone("America/New_York").dt.date()
        acc_in_holdout = (
            (acc_utc_d >= _SEALED_HOLDOUT_START_DATE) & (acc_utc_d <= _SEALED_HOLDOUT_END_DATE)
        ) | ((acc_et_d >= _SEALED_HOLDOUT_START_DATE) & (acc_et_d <= _SEALED_HOLDOUT_END_DATE))
        acc_pit_ok = acc_pit_ok & ~acc_in_holdout

    if drop_unparseable_accepted:
        acc_cond = acc_utc.is_not_null() & acc_pit_ok
    else:
        raw_acc_empty = pl.col("accepted").is_null() | (pl.col("accepted").cast(pl.String) == "")
        acc_cond = (acc_utc.is_not_null() & acc_pit_ok) | (acc_utc.is_null() & raw_acc_empty)

    return lf.with_columns(acc_ns_expr.alias("_accepted_ns")).filter(filed_cond & acc_cond)


def load_sec_catalyst_schedule(
    *,
    sec_filings_path: Path | None = None,
    sec_symbols_path: Path | None = None,
    as_of_ns: int,
    allow_network: bool = False,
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
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    min_known_ns = (
        _dt_to_ns(as_of_dt - timedelta(days=max(1, int(lookback_days))))
        if lookback_days is not None
        else None
    )
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    resolved_filings = (
        sec_filings_path if sec_filings_path is not None else (pub_dir / "sec_filings.parquet")
    )
    resolved_symbols = (
        sec_symbols_path if sec_symbols_path is not None else (pub_dir / "sec_symbols.parquet")
    )

    if not resolved_filings.is_file() or not resolved_symbols.is_file():
        if not allow_network:
            raise FileNotFoundError(
                f"Offline SEC Parquet files missing ({resolved_filings}, {resolved_symbols})"
            )
        return []

    want_syms = {s.strip().upper() for s in symbols if s.strip()} if symbols else None
    sym_lf = pl.scan_parquet(str(resolved_symbols)).select(
        pl.col("cik").cast(pl.Int64),
        pl.col("symbol").cast(pl.String).str.to_uppercase().alias("symbol"),
        pl.col("sic").cast(pl.String).fill_null("0000").alias("sic"),
        pl.col("exchange").cast(pl.String).fill_null("UNKNOWN").alias("exchange"),
    )
    if want_syms is not None:
        sym_lf = sym_lf.filter(pl.col("symbol").is_in(sorted(want_syms)))

    fil_scan = pl.scan_parquet(str(resolved_filings))
    fil_schema = fil_scan.collect_schema()
    fil_cols = set(fil_schema.names())
    acc_dtype = fil_schema["accepted"]
    sec_select: list[pl.Expr] = [
        pl.col("cik").cast(pl.Int64),
        pl.col("filed").cast(pl.String).fill_null(""),
        pl.col("accepted"),
        pl.col("form").cast(pl.String).str.to_uppercase().alias("form"),
        pl.col("items").cast(pl.String).fill_null(""),
    ]
    if "accession_number" in fil_cols:
        sec_select.append(pl.col("accession_number").cast(pl.String).fill_null(""))
    elif "accession_no" in fil_cols:
        sec_select.append(
            pl.col("accession_no").cast(pl.String).fill_null("").alias("accession_number")
        )
    if "file_number" in fil_cols:
        sec_select.append(pl.col("file_number").cast(pl.String).fill_null(""))
    elif "file_no" in fil_cols:
        sec_select.append(pl.col("file_no").cast(pl.String).fill_null("").alias("file_number"))
    min_filed_iso = (
        (as_of_dt - timedelta(days=max(1, int(lookback_days)) + 2)).date().isoformat()
        if lookback_days is not None
        else None
    )
    exclude_holdout_sched = prewall_enforced and as_of_dt.date() < _SEALED_HOLDOUT_START_DATE
    fil_lf = _pushdown_sec_pit_and_prewall_filters(
        fil_scan.select(sec_select).filter(pl.col("form").is_in(sorted(_EXPANDED_SEC_FORMS))),
        acc_dtype=acc_dtype,
        cutoff_dt=as_of_dt,
        cutoff_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        exclude_sealed_holdout=exclude_holdout_sched,
        min_filed_iso=min_filed_iso,
        min_known_ns=min_known_ns,
        drop_unparseable_accepted=True,
    )
    joined = (
        fil_lf.join(sym_lf, on="cik", how="inner")
        .sort(["symbol", "form", "filed", "_accepted_ns", "items"])
        .collect()
    )
    citation = _citation_for_sec(as_of_dt)

    events_by_id: dict[str, CatalystEventV1] = {}
    for row in joined.iter_rows(named=True):
        raw_acc_ns = row.get("_accepted_ns")
        if isinstance(raw_acc_ns, int) and not isinstance(raw_acc_ns, bool) and raw_acc_ns > 0:
            known_ns = raw_acc_ns
            acc_dt = _ns_to_utc_dt(known_ns)
        else:
            parsed_acc = _parse_tz_aware_utc_and_ns_strict(row.get("accepted"))
            if parsed_acc is not None:
                acc_dt, known_ns = parsed_acc
            else:
                acc_dt = _parse_utc_dt_strict(row.get("accepted"))
                if acc_dt is None:
                    continue
                known_ns = _dt_to_ns(acc_dt)
        if known_ns > as_of_ns or (
            prewall_enforced
            and (
                known_ns > EFFECTIVE_PREWALL_NS
                or (exclude_holdout_sched and _is_in_sealed_holdout_utc_or_et(acc_dt))
            )
        ):
            continue
        if min_known_ns is not None and known_ns < min_known_ns:
            continue

        sym = str(row["symbol"]).strip().upper()
        form = str(row["form"]).strip().upper()
        filed = str(row["filed"] or acc_dt.date().isoformat()).strip()
        items_raw = str(row.get("items") or "").strip()
        items = [tok.strip() for tok in items_raw.split(",") if tok.strip()]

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

        acc_no = str(row.get("accession_number") or "").strip()
        file_no = str(row.get("file_number") or "").strip().upper()
        items_norm = _normalize_8k_items(items_raw)
        suffix_parts: list[str] = []
        if acc_no:
            suffix_parts.append(_slug(acc_no))
        suffix_parts.append(str(known_ns))
        if items_norm:
            suffix_parts.append(_slug("_".join(items_norm)))
        if file_no:
            suffix_parts.append(_slug(file_no))
        uniq_suffix = "_".join(suffix_parts)
        ev_id = f"EVT_SEC_{sym}_{_slug(form)}_{filed}_{uniq_suffix}"
        candidate = CatalystEventV1(
            event_id=ev_id,
            symbol=sym,
            sector=str(row.get("sic") or "SEC").strip() or "SEC",
            category=CatalystCategory.SEC_FILING,
            sub_type=f"SEC_{_slug(form)}",
            title=f"{sym} SEC Form {form} ({filed})",
            scheduled_date_utc=acc_dt,
            known_at_ns=known_ns,
            event_window_start_utc=acc_dt,
            event_window_end_utc=acc_dt + timedelta(hours=8),
            direction=direction,
            impact_score=score,
            binary_risk_flag=binary,
            metadata={
                "cik": int(row["cik"]),
                "form": form,
                "filed": filed,
                "accepted": _ns_to_utc_iso_exact(known_ns),
                "items": items_raw,
                "accession_number": acc_no,
                "file_number": file_no,
                "sic": str(row.get("sic") or ""),
                "exchange": str(row.get("exchange") or ""),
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

    return sorted(
        events_by_id.values(),
        key=lambda ev: (ev.scheduled_date_utc, ev.known_at_ns, ev.event_id),
    )


def _is_in_sealed_holdout_utc_or_et(dt: datetime) -> bool:
    """Return True if dt intersects sealed holdout 2026-10-02..2026-10-15 in UTC or ET."""
    utc_dt = dt.astimezone(UTC)
    utc_d = utc_dt.date()
    try:
        et_d = utc_dt.astimezone(_SEC_EASTERN_TZ).date()
    except (OverflowError, ValueError):
        et_d = utc_d
    return (_SEALED_HOLDOUT_START_DATE <= utc_d <= _SEALED_HOLDOUT_END_DATE) or (
        _SEALED_HOLDOUT_START_DATE <= et_d <= _SEALED_HOLDOUT_END_DATE
    )


def _parse_tz_offset_strict(tz_s: str) -> timezone | None:
    """Parse validated ISO-8601 TZ suffix (`Z`, `±HH`, `±HHMM`, `±HH:MM`) to tzinfo."""
    if tz_s in ("Z", "z"):
        return UTC
    sign = 1 if tz_s[0] == "+" else -1
    digits = tz_s[1:].replace(":", "")
    if len(digits) == 2:
        hours, mins = int(digits), 0
    elif len(digits) == 4:
        hours, mins = int(digits[:2]), int(digits[2:])
    else:
        return None
    if hours > 23 or mins > 59:
        return None
    return timezone(timedelta(hours=sign * hours, minutes=sign * mins))


def _parse_tz_aware_utc_and_ns_strict(
    raw: Any, *, subns_rounding: Literal["floor", "ceil"] = "ceil"
) -> tuple[datetime, int] | None:
    """Parse a strict calendar TZ-aware timestamp, exact int ns, or 14-digit SEC ET header.

    Preserves exact integer nanoseconds without delegating to permissive `datetime.fromisoformat`
    (rejecting week-dates, malformed offsets like `+00:90`/`+00::00`, and naive strings).
    Non-zero digits beyond 9 fractional places round conservatively: `ceil` for filing
    timestamps (never earlier than reality) and `floor` for triggers / as-of clocks (never later).
    Out-of-range boundaries (year 0 / 10000 overflow) fail closed to ``None``.
    """
    try:
        out = _parse_tz_aware_utc_and_ns_strict_unchecked(raw, subns_rounding=subns_rounding)
    except (ValueError, OverflowError, OSError):
        return None
    # Strictly after the Unix epoch (same rule as the integer-ns path and the Polars window).
    if out is not None and out[1] <= 0:
        return None
    return out


def _parse_tz_aware_utc_and_ns_strict_unchecked(
    raw: Any, *, subns_rounding: Literal["floor", "ceil"]
) -> tuple[datetime, int] | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, datetime):
        if raw.tzinfo is None or raw.utcoffset() is None:
            return None
        utc_dt = raw.astimezone(UTC)
        return utc_dt, _dt_to_ns(utc_dt)
    if isinstance(raw, int):
        if raw <= 0 or raw > _PL_MAX_UTC_NS:
            return None
        return _ns_to_utc_dt(raw), raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    sec_match = _SEC_14DIGIT_TS_RE.fullmatch(text)
    if sec_match is not None:
        try:
            wall = datetime(
                int(sec_match.group(1)),
                int(sec_match.group(2)),
                int(sec_match.group(3)),
                int(sec_match.group(4)),
                int(sec_match.group(5)),
                int(sec_match.group(6)),
            )
        except ValueError:
            return None
        et_fold0 = wall.replace(tzinfo=_SEC_EASTERN_TZ, fold=0)
        et_fold1 = wall.replace(tzinfo=_SEC_EASTERN_TZ, fold=1)
        # Nonexistent (spring-forward gap) or ambiguous (fall-back overlap) ET wall times
        # have fold-dependent offsets: fail closed (Polars uses non_existent/ambiguous="null").
        if et_fold0.utcoffset() != et_fold1.utcoffset():
            return None
        utc_dt = et_fold0.astimezone(UTC)
        if utc_dt.astimezone(_SEC_EASTERN_TZ).replace(tzinfo=None) != wall:
            return None
        return utc_dt, _dt_to_ns(utc_dt)

    iso_match = _ISO_STRICT_EXT_TZ_RE.fullmatch(text) or _ISO_STRICT_BASIC_TZ_RE.fullmatch(text)
    if iso_match is None:
        return None
    yr, mo, dy, hr, mn, sc, frac_s, tz_s = iso_match.groups()
    tzinfo = _parse_tz_offset_strict(tz_s)
    if tzinfo is None:
        return None
    sec = int(sc) if sc is not None else 0
    try:
        base_dt = datetime(int(yr), int(mo), int(dy), int(hr), int(mn), sec, tzinfo=tzinfo)
    except ValueError:
        return None
    base_ns = _dt_to_ns(base_dt.astimezone(UTC))
    subsec_ns = 0
    if frac_s is not None:
        subsec_ns = int(frac_s[:9].ljust(9, "0"))
        if subns_rounding == "ceil" and len(frac_s) > 9 and any(ch != "0" for ch in frac_s[9:]):
            subsec_ns += 1
    exact_ns = base_ns + subsec_ns
    return _ns_to_utc_dt(exact_ns), exact_ns


def _parse_tz_aware_utc_strict(raw: Any) -> datetime | None:
    """Parse an explicitly timezone-aware calendar timestamp or 14-digit SEC ET header to UTC."""
    parsed = _parse_tz_aware_utc_and_ns_strict(raw)
    return parsed[0] if parsed is not None else None


def _normalize_8k_items(raw_items: Any) -> tuple[str, ...]:
    """Extract canonical sorted SEC 8-K item codes (e.g. '2.02', '3.02', '8.01')."""
    if raw_items is None or isinstance(raw_items, bool):
        return ()
    tokens: list[str] = []
    if isinstance(raw_items, str):
        tokens.extend(_SEC_8K_ITEM_CODE_RE.findall(raw_items))
    elif isinstance(raw_items, Sequence | set | frozenset):
        for entry in raw_items:
            if entry is None or isinstance(entry, bool):
                continue
            tokens.extend(_SEC_8K_ITEM_CODE_RE.findall(str(entry)))
    return tuple(sorted(set(tokens)))


def _parse_known_at_ns_strict(raw_ns: Any) -> tuple[datetime, int] | None:
    """Validate an integer UTC nanosecond timestamp fail-closed without platform overflow."""
    if isinstance(raw_ns, bool) or not isinstance(raw_ns, int):
        return None
    if raw_ns <= 0 or raw_ns > _PL_MAX_UTC_NS:
        return None
    try:
        return _ns_to_utc_dt(raw_ns), raw_ns
    except (ValueError, OverflowError, OSError):
        return None


def _is_live_edgartools_filing(obj: Any) -> bool:
    """Return True if obj is a live edgartools Filing/EntityFiling class instance."""
    mod = type(obj).__module__
    return isinstance(mod, str) and mod.startswith("edgar.")


def _safe_getattr_present(target: Any, attr_name: str) -> tuple[bool, Any, bool]:
    """Read ``target.<attr_name>`` without leaking property/descriptor exceptions.

    Returns ``(is_present, value, read_failed)``. Checks ``inspect.getattr_static`` first so
    a declared ``@property``/descriptor whose getter raises ``AttributeError`` is treated as
    a fail-closed read failure ``(True, None, True)``, NEVER as absent.
    """
    is_declared = inspect.getattr_static(target, attr_name, _ATTR_MISSING) is not _ATTR_MISSING
    try:
        return True, getattr(target, attr_name), False
    except AttributeError as exc:
        if is_declared:
            logger.debug("Declared SEC filing attr %s raised AttributeError: %s", attr_name, exc)
            return True, None, True
        return False, None, False
    except Exception as exc:  # fail closed on edgartools ParsingError / getter ValueError
        logger.debug("Unreadable SEC filing timestamp attr %s: %s", attr_name, exc)
        return True, None, True


def _read_object_explicit_timestamp(
    target: Any,
    *,
    allow_network: bool,
    min_date_for_network: date | None = None,
) -> tuple[bool, bool, int | None, int | None]:
    """Read explicit filing acceptance timestamp AND optional PIT `known_at_ns` separately.

    Returns ``(saw_any_explicit_ts, failed_unverified, acceptance_ns, known_at_ns)`` so callers
    merge wrapper & backing ``acceptance_ns`` strictly independently from ``known_at_ns`` without
    ever promoting ``known_at_ns`` into ``acceptance_ns`` when both are merged or checked.
    """
    is_live_edgar = _is_live_edgartools_filing(target)
    try:
        obj_dict = vars(target)
    except TypeError:
        obj_dict = {}
    can_read_accepted_at = (not is_live_edgar) or ("accepted_at" in obj_dict)
    if allow_network and is_live_edgar and not can_read_accepted_at:
        # P2: skip SEC index-headers HTTP fetch for clearly stale filings outside lookback window.
        _, f_date, _ = _safe_getattr_present(target, "filing_date")
        _, f_filed, _ = _safe_getattr_present(target, "filed")
        raw_d = _parse_date_strict(f_date or f_filed)
        can_read_accepted_at = (
            min_date_for_network is None or raw_d is None or raw_d >= min_date_for_network
        )

    saw_any = False
    accept_ns: int | None = None
    saw_reported_accept = False
    for attr_name in (
        "filing_ts_utc",
        "accepted",
        "accepted_at",
        "reported_acceptance_datetime",
        "acceptance_datetime",
    ):
        if attr_name == "accepted_at" and not can_read_accepted_at:
            continue
        if attr_name == "acceptance_datetime" and is_live_edgar and saw_reported_accept:
            continue
        present, val, read_failed = _safe_getattr_present(target, attr_name)
        if not present:
            continue
        if attr_name == "reported_acceptance_datetime":
            saw_reported_accept = True
        if read_failed:
            # Fail closed immediately on any getter/header error (never fall through to date-only!).
            return True, True, None, None
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        saw_any = True
        parsed = _parse_tz_aware_utc_and_ns_strict(val)
        if parsed is None:
            return True, True, None, None
        if accept_ns is None or parsed[1] > accept_ns:
            accept_ns = parsed[1]

    known_ns_val: int | None = None
    k_present, raw_ns, k_failed = _safe_getattr_present(target, "known_at_ns")
    if k_present:
        if k_failed:
            return True, True, None, None
        if raw_ns is not None:
            saw_any = True
            parsed_ns = _parse_known_at_ns_strict(raw_ns)
            if parsed_ns is None:
                return True, True, None, None
            known_ns_val = parsed_ns[1]

    return saw_any, False, accept_ns, known_ns_val


def _extract_filing_fields(
    raw: Any,
    *,
    allow_network: bool,
    min_date_for_network: date | None = None,
    trigger_ns: int | None = None,
    prewall_enforced: bool = False,
) -> dict[str, Any] | None:
    """Normalize a CatalystEventV1, Mapping, or edgartools Filing/EightK into a PIT record."""
    if raw is None:
        return None

    if isinstance(raw, CatalystEventV1):
        meta = raw.metadata if isinstance(raw.metadata, Mapping) else {}
        form = str(meta.get("form") or "").strip().upper()
        if not form:
            return None
        known_ns = raw.known_at_ns
        if isinstance(known_ns, bool) or not isinstance(known_ns, int) or known_ns <= 0:
            return None
        ce_sym = str(raw.symbol or "").strip().upper()
        ce_items = _normalize_8k_items(meta.get("items"))
        ce_acc = str(meta.get("accession_number") or raw.event_id).strip()
        ce_fn = (
            str(
                meta.get("file_number")
                or meta.get("file_no")
                or meta.get("registration_number")
                or ""
            )
            .strip()
            .upper()
        )
        ce_text = str(raw.title or "").strip()
        ce_accept_ns: int | None = None
        for akey in (
            "filing_ts_utc",
            "accepted_at",
            "accepted",
            "reported_acceptance_datetime",
            "acceptance_datetime",
        ):
            if akey not in meta:
                continue
            aval = meta[akey]
            if aval is None or (isinstance(aval, str) and not aval.strip()):
                continue
            parsed_a = _parse_tz_aware_utc_and_ns_strict(aval)
            if parsed_a is None:
                return {
                    "symbol": ce_sym,
                    "form": form,
                    "items": ce_items,
                    "filing_ns": None,
                    "filing_dt": None,
                    "acceptance_ns": None,
                    "effective_known_ns": None,
                    "effective_known_dt": None,
                    "timestamp_precision": "unverified",
                    "accession": ce_acc,
                    "file_number": ce_fn,
                    "text": ce_text,
                }
            if ce_accept_ns is None or parsed_a[1] > ce_accept_ns:
                ce_accept_ns = parsed_a[1]
        ce_filing_ns = ce_accept_ns if ce_accept_ns is not None else known_ns
        ce_eff_ns = max(ce_filing_ns, known_ns)
        return {
            "symbol": ce_sym,
            "form": form,
            "items": ce_items,
            "filing_ns": ce_filing_ns,
            "filing_dt": _ns_to_utc_dt(ce_filing_ns),
            "acceptance_ns": ce_accept_ns,
            "effective_known_ns": ce_eff_ns,
            "effective_known_dt": _ns_to_utc_dt(ce_eff_ns),
            "timestamp_precision": "exact_utc",
            "accession": ce_acc,
            "file_number": ce_fn,
            "text": ce_text,
        }

    if isinstance(raw, Mapping):
        form = str(raw.get("form") or "").strip().upper()
        if not form:
            return None
        sym = str(raw.get("symbol") or raw.get("ticker") or "").strip().upper()
        items = _normalize_8k_items(raw.get("items"))
        accession = str(
            raw.get("accession_number") or raw.get("accession_no") or raw.get("event_id") or ""
        ).strip()
        file_number = (
            str(
                raw.get("file_number") or raw.get("file_no") or raw.get("registration_number") or ""
            )
            .strip()
            .upper()
        )
        text = " ".join(
            str(raw.get(k) or "").strip()
            for k in ("headline", "title", "summary", "description", "text")
            if raw.get(k)
        ).strip()

        accept_ns: int | None = None
        known_ns_opt: int | None = None
        precision = "unverified"
        unverified_rec = {
            "symbol": sym,
            "form": form,
            "items": items,
            "filing_ns": None,
            "filing_dt": None,
            "acceptance_ns": None,
            "effective_known_ns": None,
            "effective_known_dt": None,
            "timestamp_precision": "unverified",
            "accession": accession,
            "file_number": file_number,
            "text": text,
        }
        # Inspect EVERY present acceptance timestamp key (filing chronology) separately from
        # `known_at_ns` (PIT eligibility): NEVER promote `known_at_ns` into `acceptance_ns`!
        saw_any_explicit_key = False
        for key in (
            "filing_ts_utc",
            "accepted_at",
            "accepted",
            "reported_acceptance_datetime",
            "acceptance_datetime",
        ):
            if key not in raw:
                continue
            raw_v = raw[key]
            if raw_v is None or (isinstance(raw_v, str) and raw_v.strip() == ""):
                if key == "accepted" and raw.get("_require_accepted_ts"):
                    return unverified_rec
                continue
            saw_any_explicit_key = True
            parsed = _parse_tz_aware_utc_and_ns_strict(raw_v)
            if parsed is None:
                return unverified_rec
            if accept_ns is None or parsed[1] > accept_ns:
                accept_ns = parsed[1]
                precision = "exact_utc"
        if "known_at_ns" in raw and raw["known_at_ns"] is not None:
            saw_any_explicit_key = True
            parsed_ns = _parse_known_at_ns_strict(raw["known_at_ns"])
            if parsed_ns is None:
                return unverified_rec
            known_ns_opt = parsed_ns[1]
            if precision == "unverified":
                precision = "exact_utc"

        # Separate filing chronology (`acceptance_ns`) from PIT eligibility (`effective_known_ns`):
        # - For RW withdrawal chronology, `acceptance_ns` MUST be present (an RW carrying only
        #   `known_at_ns` without an acceptance timestamp cannot establish withdrawal chronology
        #   to clear an active S-3 shelf!).
        # - For date-only filings with zero explicit timestamps, use conservative EOD UTC.
        ts_ns: int | None = accept_ns
        ts_dt: datetime | None = _ns_to_utc_dt(accept_ns) if accept_ns is not None else None
        if accept_ns is None and not saw_any_explicit_key and not raw.get("_require_accepted_ts"):
            raw_date = raw.get("filing_date") or raw.get("filed")
            parsed_d = _parse_date_strict(raw_date)
            if parsed_d is not None:
                # Conservative end-of-day UTC eliminates same-day intraday lookahead.
                ts_dt = datetime(
                    parsed_d.year, parsed_d.month, parsed_d.day, 23, 59, 59, tzinfo=UTC
                )
                ts_ns = _dt_to_ns(ts_dt)
                precision = "date_only_conservative_eod"
        elif accept_ns is None and known_ns_opt is not None and not raw.get("_require_accepted_ts"):
            # `known_at_ns`-only direct record: eligible for PIT catalyst/lookahead evaluation,
            # while `acceptance_ns` stays None so RW-vs-S-3 chronology never uses `known_at_ns`.
            ts_ns = known_ns_opt
            ts_dt = _ns_to_utc_dt(known_ns_opt)

        eff_ns = (
            max(ts_ns, known_ns_opt)
            if (ts_ns is not None and known_ns_opt is not None)
            else (ts_ns if ts_ns is not None else known_ns_opt)
        )
        eff_dt = _ns_to_utc_dt(eff_ns) if eff_ns is not None else None
        return {
            "symbol": sym,
            "form": form,
            "items": items,
            "filing_ns": ts_ns,
            "filing_dt": ts_dt,
            "acceptance_ns": accept_ns,
            "effective_known_ns": eff_ns,
            "effective_known_dt": eff_dt,
            "timestamp_precision": precision,
            "accession": accession,
            "file_number": file_number,
            "text": text,
        }

    # Duck-typed / native edgartools==6.4.0 Filing, EntityFiling, or EightK (CurrentReport) object
    _, backing, backing_failed = _safe_getattr_present(raw, "_filing")
    if backing_failed:
        _, raw_sym_val, raw_sym_failed = _safe_getattr_present(raw, "symbol")
        err_sym = (
            ""
            if raw_sym_failed or not isinstance(raw_sym_val, str)
            else raw_sym_val.strip().upper()
        )
        return {
            "symbol": err_sym,
            "form": "",
            "items": (),
            "filing_ns": None,
            "filing_dt": None,
            "acceptance_ns": None,
            "effective_known_ns": None,
            "effective_known_dt": None,
            "timestamp_precision": "unverified",
            "accession": "",
            "file_number": "",
            "text": "",
        }

    def _read_first_safe_str(objs: tuple[Any, ...], attrs: tuple[str, ...]) -> tuple[str, bool]:
        for obj in objs:
            if obj is None:
                continue
            for attr in attrs:
                present, val, failed = _safe_getattr_present(obj, attr)
                if failed:
                    return "", True
                if present and val:
                    return str(val).strip(), False
        return "", False

    objs = (raw, backing)
    form_raw, form_failed = _read_first_safe_str(objs, ("form",))
    sym_raw, sym_failed = _read_first_safe_str(objs, ("symbol", "ticker"))
    acc_raw, acc_failed = _read_first_safe_str(
        objs, ("accession_number", "accession_no", "event_id")
    )
    fn_raw, fn_failed = _read_first_safe_str(
        objs, ("file_number", "file_no", "registration_number")
    )
    if form_failed or sym_failed or acc_failed or fn_failed:
        return {
            "symbol": "" if sym_failed else sym_raw.upper(),
            "form": "" if form_failed else form_raw.upper(),
            "items": (),
            "filing_ns": None,
            "filing_dt": None,
            "acceptance_ns": None,
            "effective_known_ns": None,
            "effective_known_dt": None,
            "timestamp_precision": "unverified",
            "accession": "" if acc_failed else acc_raw,
            "file_number": "" if fn_failed else fn_raw.upper(),
            "text": "",
        }
    form = form_raw.upper()
    if not form:
        return None
    sym = sym_raw.upper()
    accession = acc_raw
    file_number = fn_raw.upper()

    # Enforce PIT timestamp extraction FIRST before touching lazy properties like EightK.items!
    # Inspect BOTH wrapper AND backing `_filing` explicitly returning separate
    # `(acceptance_ns, known_at_ns)` — merge acceptance_ns ONLY across acceptance timestamps
    # and merge known_at_ns ONLY across known_at_ns (no heuristic, no cross-promotion).
    raw_saw, raw_failed, raw_accept_ns, raw_known_ns = _read_object_explicit_timestamp(
        raw,
        allow_network=allow_network,
        min_date_for_network=min_date_for_network,
    )
    saw_explicit_ts = raw_saw
    failed_unverified = raw_failed
    accept_ns = raw_accept_ns
    obj_known_ns = raw_known_ns
    if backing is not None and not failed_unverified:
        b_saw, b_failed, b_accept_ns, b_known_ns = _read_object_explicit_timestamp(
            backing,
            allow_network=allow_network,
            min_date_for_network=min_date_for_network,
        )
        if b_saw:
            saw_explicit_ts = True
        if b_failed:
            failed_unverified = True
        else:
            if b_accept_ns is not None:
                accept_ns = max(accept_ns, b_accept_ns) if accept_ns is not None else b_accept_ns
            if b_known_ns is not None:
                obj_known_ns = (
                    max(obj_known_ns, b_known_ns) if obj_known_ns is not None else b_known_ns
                )

    ts_ns: int | None = None
    ts_dt: datetime | None = None
    precision = "unverified"
    if not failed_unverified:
        if accept_ns is not None:
            ts_ns = accept_ns
            ts_dt = _ns_to_utc_dt(accept_ns)
            precision = "exact_utc"
        elif obj_known_ns is not None:
            # known_at_ns-only object: PIT eligible, but `acceptance_ns` stays None so RW
            # chronology cannot clear an active S-3 without an explicit acceptance timestamp.
            ts_ns = obj_known_ns
            ts_dt = _ns_to_utc_dt(obj_known_ns)
            precision = "exact_utc"
        elif not saw_explicit_ts:
            _, d1, f1 = _safe_getattr_present(raw, "filing_date")
            _, d2, f2 = _safe_getattr_present(raw, "filed")
            _, d3, f3 = (
                _safe_getattr_present(backing, "filing_date")
                if backing is not None
                else (False, None, False)
            )
            _, d4, f4 = (
                _safe_getattr_present(backing, "filed")
                if backing is not None
                else (False, None, False)
            )
            if f1 or f2 or f3 or f4:
                failed_unverified = True
            else:
                raw_date = d1 or d2 or d3 or d4
                parsed_d = _parse_date_strict(raw_date)
                if parsed_d is not None:
                    ts_dt = datetime(
                        parsed_d.year, parsed_d.month, parsed_d.day, 23, 59, 59, tzinfo=UTC
                    )
                    ts_ns = _dt_to_ns(ts_dt)
                    precision = "date_only_conservative_eod"

    eff_known_ns = (
        max(ts_ns, obj_known_ns)
        if (ts_ns is not None and obj_known_ns is not None)
        else (ts_ns if ts_ns is not None else obj_known_ns)
    )
    eff_known_dt = _ns_to_utc_dt(eff_known_ns) if eff_known_ns is not None else None

    if (
        failed_unverified
        or ts_ns is None
        or eff_known_ns is None
        or precision == "unverified"
        or (trigger_ns is not None and eff_known_ns > trigger_ns)
        or (
            prewall_enforced
            and (
                eff_known_ns > EFFECTIVE_PREWALL_NS
                or (ts_dt is not None and _is_in_sealed_holdout_utc_or_et(ts_dt))
                or (eff_known_dt is not None and _is_in_sealed_holdout_utc_or_et(eff_known_dt))
            )
        )
    ):
        # Preserve already-materialized __dict__ items/text only (zero descriptor/network I/O)
        # so unverified 8-K dilution/adverse filings still trigger fail-closed protection.
        safe_dict = vars(raw) if hasattr(raw, "__dict__") else {}
        backing_safe_dict = (
            vars(backing) if backing is not None and hasattr(backing, "__dict__") else {}
        )
        early_items = (
            _normalize_8k_items(safe_dict.get("items"))
            if "items" in safe_dict
            else (
                _normalize_8k_items(backing_safe_dict.get("items"))
                if "items" in backing_safe_dict
                else ()
            )
        )
        early_text = " ".join(
            val.strip()
            for src_d in (safe_dict, backing_safe_dict)
            for val in (
                src_d.get("headline"),
                src_d.get("title"),
                src_d.get("summary"),
                src_d.get("description"),
                src_d.get("text"),
            )
            if isinstance(val, str) and val.strip()
        )
        return {
            "symbol": sym,
            "form": form,
            "items": early_items,
            "filing_ns": ts_ns,
            "filing_dt": ts_dt,
            "acceptance_ns": accept_ns,
            "effective_known_ns": eff_known_ns,
            "effective_known_dt": eff_known_dt,
            "timestamp_precision": precision,
            "accession": accession,
            "file_number": file_number,
            "text": early_text,
        }

    is_live_edgar_obj = _is_live_edgartools_filing(raw) or (
        backing is not None and _is_live_edgartools_filing(backing)
    )
    raw_dict = vars(raw) if hasattr(raw, "__dict__") else {}
    items: tuple[str, ...] = ()
    if is_live_edgar_obj and not allow_network:
        # Never invoke EightK.items -> document -> filing.html() under allow_network=False.
        if "items" in raw_dict:
            items = _normalize_8k_items(raw_dict.get("items"))
        if not items and backing is not None:
            backing_dict = vars(backing) if hasattr(backing, "__dict__") else {}
            if "items" in backing_dict:
                items = _normalize_8k_items(backing_dict.get("items"))
            elif not isinstance(getattr(type(backing), "items", None), property):
                items = _normalize_8k_items(getattr(backing, "items", None))
    else:
        if backing is not None and is_live_edgar_obj:
            backing_dict = vars(backing) if hasattr(backing, "__dict__") else {}
            if "items" in backing_dict:
                items = _normalize_8k_items(backing_dict.get("items"))
        if not items:
            try:
                raw_items = getattr(raw, "items", None)
            except Exception as exc:
                logger.debug("Unreadable SEC filing items attr: %s", exc)
                raw_items = None
            items = _normalize_8k_items(raw_items)
        if not items and backing is not None:
            items = _normalize_8k_items(getattr(backing, "items", None))
    if (
        form.startswith("8-K")
        and "2.02" not in items
        and not is_live_edgar_obj
        and bool(getattr(raw, "has_earnings", False))
    ):
        items = tuple(sorted(set(items) | {"2.02"}))
    text_parts = [
        val.strip()
        for val in (
            raw_dict.get("headline")
            if is_live_edgar_obj and not allow_network
            else getattr(raw, "headline", None),
            raw_dict.get("title")
            if is_live_edgar_obj and not allow_network
            else getattr(raw, "title", None),
            raw_dict.get("summary")
            if is_live_edgar_obj and not allow_network
            else getattr(raw, "summary", None),
            raw_dict.get("description")
            if is_live_edgar_obj and not allow_network
            else getattr(raw, "description", None),
            raw_dict.get("text")
            if is_live_edgar_obj and not allow_network
            else getattr(raw, "text", None),
        )
        if isinstance(val, str) and val.strip()
    ]
    text = " ".join(text_parts)

    return {
        "symbol": sym,
        "form": form,
        "items": items,
        "filing_ns": ts_ns,
        "filing_dt": ts_dt,
        "acceptance_ns": accept_ns,
        "effective_known_ns": eff_known_ns,
        "effective_known_dt": eff_known_dt,
        "timestamp_precision": precision,
        "accession": accession,
        "file_number": file_number,
        "text": text,
    }


def _read_debt_shelf_cover_text(raw: Any, *, max_chars: int = 8192) -> str:
    """Read bounded prospectus cover text from a PIT-verified 424B5/S-3ASR live filing."""
    if raw is None or isinstance(raw, Mapping | CatalystEventV1):
        return ""
    _, backing, backing_failed = _safe_getattr_present(raw, "_filing")
    candidates = (raw,) if (backing_failed or backing is None) else (raw, backing)
    for candidate in candidates:
        _, text_attr, text_failed = _safe_getattr_present(candidate, "text")
        if not text_failed and isinstance(text_attr, str) and text_attr.strip():
            return text_attr.strip()[:max_chars]
        if callable(text_attr):
            try:
                loaded = text_attr()
            except Exception as exc:  # fail closed to ambiguous empty text
                logger.debug("Unreadable SEC debt-shelf text(): %s", exc)
                loaded = None
            if isinstance(loaded, str) and loaded.strip():
                return loaded.strip()[:max_chars]
    return ""


def _is_verified_non_convertible_debt_shelf(*, form: str, text: str) -> bool:
    """Return True strictly for non-convertible debt 424B5/S-3ASR with zero equity/hybrid terms."""
    if form not in _DEBT_SHELF_CANDIDATE_FORMS:
        return False
    cleaned = str(text or "").strip()
    if not cleaned:
        return False
    if _NON_CONVERTIBLE_DEBT_NOTE_RE.search(cleaned) is None:
        return False
    return _DEBT_SHELF_EQUITY_HYBRID_EXCLUSION_RE.search(cleaned) is None


def _load_offline_sec_guard_rows(
    *,
    symbol: str,
    trigger_dt: datetime,
    trigger_ns: int | None = None,
    lookback_days: int,
    sec_filings_path: Path | None,
    sec_symbols_path: Path | None,
    prewall_enforced: bool = True,
) -> list[dict[str, Any]]:
    """Read every distinct offline Parquet SEC filing row for symbol with PIT/prewall pushdown."""
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    resolved_filings = (
        sec_filings_path if sec_filings_path is not None else (pub_dir / "sec_filings.parquet")
    )
    resolved_symbols = (
        sec_symbols_path if sec_symbols_path is not None else (pub_dir / "sec_symbols.parquet")
    )
    if not resolved_filings.is_file() or not resolved_symbols.is_file():
        raise FileNotFoundError(
            f"Offline SEC Parquet files missing ({resolved_filings}, {resolved_symbols})"
        )

    sym_lf = (
        pl.scan_parquet(str(resolved_symbols))
        .select(
            pl.col("cik").cast(pl.Int64),
            pl.col("symbol").cast(pl.String).str.to_uppercase().alias("symbol"),
        )
        .filter(pl.col("symbol") == symbol)
    )
    fil_scan = pl.scan_parquet(str(resolved_filings))
    fil_schema = fil_scan.collect_schema()
    fil_cols = set(fil_schema.names())
    acc_dtype = fil_schema["accepted"]
    select_exprs: list[pl.Expr] = [
        pl.col("cik").cast(pl.Int64),
        pl.col("filed").cast(pl.String).fill_null(""),
        pl.col("accepted"),
        pl.col("form").cast(pl.String).str.to_uppercase().alias("form"),
        pl.col("items").cast(pl.String).fill_null(""),
    ]
    if "accession_number" in fil_cols:
        select_exprs.append(pl.col("accession_number").cast(pl.String).fill_null(""))
    elif "accession_no" in fil_cols:
        select_exprs.append(
            pl.col("accession_no").cast(pl.String).fill_null("").alias("accession_number")
        )
    if "file_number" in fil_cols:
        select_exprs.append(pl.col("file_number").cast(pl.String).fill_null(""))
    elif "file_no" in fil_cols:
        select_exprs.append(pl.col("file_no").cast(pl.String).fill_null("").alias("file_number"))
    has_known_at_ns = "known_at_ns" in fil_cols
    if has_known_at_ns:
        select_exprs.append(pl.col("known_at_ns"))
    min_filed_iso = (trigger_dt - timedelta(days=lookback_days + 2)).date().isoformat()
    resolved_trigger_ns = trigger_ns if trigger_ns is not None else _dt_to_ns(trigger_dt)
    fil_lf = _pushdown_sec_pit_and_prewall_filters(
        fil_scan.select(select_exprs).filter(pl.col("form").is_in(sorted(_EDGAR_GUARD_FORMS))),
        acc_dtype=acc_dtype,
        cutoff_dt=trigger_dt,
        cutoff_ns=resolved_trigger_ns,
        prewall_enforced=prewall_enforced,
        exclude_sealed_holdout=prewall_enforced,
        min_filed_iso=min_filed_iso,
        drop_unparseable_accepted=False,
    )
    if has_known_at_ns:
        known_dtype = fil_schema["known_at_ns"]
        effective_cutoff_ns = (
            min(resolved_trigger_ns, EFFECTIVE_PREWALL_NS)
            if prewall_enforced
            else resolved_trigger_ns
        )
        if known_dtype.is_integer():
            k_i64 = pl.col("known_at_ns").cast(pl.Int64, strict=False)
            k_utc = pl.from_epoch(
                pl.when(k_i64.is_not_null() & (k_i64 > 0) & (k_i64 <= _PL_MAX_UTC_NS))
                .then(k_i64)
                .otherwise(None),
                time_unit="ns",
            ).dt.replace_time_zone("UTC")
            k_ok = k_utc.is_not_null() & (k_i64 <= effective_cutoff_ns)
            if prewall_enforced:
                k_utc_d = k_utc.dt.date()
                k_et_d = k_utc.dt.convert_time_zone("America/New_York").dt.date()
                k_in_holdout = (
                    (k_utc_d >= _SEALED_HOLDOUT_START_DATE) & (k_utc_d <= _SEALED_HOLDOUT_END_DATE)
                ) | ((k_et_d >= _SEALED_HOLDOUT_START_DATE) & (k_et_d <= _SEALED_HOLDOUT_END_DATE))
                k_ok = k_ok & ~k_in_holdout
            # Preserve null `known_at_ns`; reject out-of-range/overflowing/future non-null values
            # fail-closed before `.collect()` without crashing on UInt64/Int128 casts.
            fil_lf = fil_lf.filter(pl.col("known_at_ns").is_null() | k_ok)
        else:
            # Non-integer `known_at_ns` column: only null values pass; non-null fails closed.
            fil_lf = fil_lf.filter(pl.col("known_at_ns").is_null())
    joined = fil_lf.join(sym_lf, on="cik", how="inner").collect()
    use_exact_ns_col = (
        isinstance(acc_dtype, pl.Datetime) and acc_dtype.time_zone is not None
    ) or acc_dtype.is_integer()
    rows: list[dict[str, Any]] = []
    for row in joined.iter_rows(named=True):
        # Offline Parquet always carries an explicit `accepted` column; omit `filed` so missing
        # `accepted` rows fail closed into excluded_unverified_timestamp_count without fallback.
        raw_acc = row.get("accepted")
        raw_acc_ns = row.get("_accepted_ns")
        if (
            use_exact_ns_col
            and isinstance(raw_acc_ns, int)
            and not isinstance(raw_acc_ns, bool)
            and raw_acc_ns > 0
        ):
            acc_val: Any = raw_acc_ns
        else:
            acc_val = (
                raw_acc
                if isinstance(raw_acc, (int, datetime)) and not isinstance(raw_acc, bool)
                else str(raw_acc or "")
            )
        if prewall_enforced:
            acc_parsed = _parse_tz_aware_utc_and_ns_strict(acc_val)
            if acc_parsed is not None and (
                acc_parsed[1] > EFFECTIVE_PREWALL_NS
                or _is_in_sealed_holdout_utc_or_et(acc_parsed[0])
            ):
                continue
        row_out: dict[str, Any] = {
            "symbol": row["symbol"],
            "form": row["form"],
            "items": row["items"],
            "accepted": acc_val,
            "_require_accepted_ts": True,
            "accession_number": row.get("accession_number", ""),
            "file_number": row.get("file_number", ""),
        }
        if has_known_at_ns and row.get("known_at_ns") is not None:
            raw_k = row["known_at_ns"]
            if prewall_enforced:
                k_parsed = _parse_known_at_ns_strict(raw_k)
                if k_parsed is not None and (
                    k_parsed[1] > EFFECTIVE_PREWALL_NS
                    or _is_in_sealed_holdout_utc_or_et(k_parsed[0])
                ):
                    continue
            row_out["known_at_ns"] = raw_k
        rows.append(row_out)
    return rows


def classify_edgar_dilution_and_catalyst_risk(
    *,
    symbol: str,
    trigger_ts_utc: datetime | str | int,
    filings: Sequence[Any] | None = None,
    sec_filings_path: Path | None = None,
    sec_symbols_path: Path | None = None,
    lookback_days: int = 30,
    catalyst_window_days: int = 7,
    prewall_enforced: bool = True,
    allow_network: bool = False,
    edgar_identity: str | None = None,
) -> dict[str, Any]:
    """Deterministic, zero-lookahead, fail-closed edgartools==6.4.0 SEC dilution & 8-K guard.

    Enforces strict point-in-time causality (`filing_ts_utc <= trigger_ts_utc`) across
    `edgartools` filing forms (`S-3`, `S-3ASR`, `424B5`, `424B4`, `F-3`, `EFFECT`, `RW`,
    `25-NSE`, and `8-K` Items `1.01`/`2.02`/`3.02`/`8.01` plus distress items `1.03`/
    `3.01`/`4.02`) to veto chasing toxic ATM/shelf dilution spikes while surfacing
    verified Item `2.02`/`8.01`/non-dilutive `1.01` early-ignition catalysts.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a non-empty ticker string")
    norm_symbol = symbol.strip().upper()

    if isinstance(lookback_days, bool) or not isinstance(lookback_days, int):
        raise ValueError("lookback_days must be an integer in [1, 365]")
    if lookback_days < 1 or lookback_days > 365:
        raise ValueError("lookback_days must be an integer in [1, 365]")

    if isinstance(catalyst_window_days, bool) or not isinstance(catalyst_window_days, int):
        raise ValueError("catalyst_window_days must be an integer in [1, lookback_days]")
    if catalyst_window_days < 1 or catalyst_window_days > lookback_days:
        raise ValueError("catalyst_window_days must be an integer in [1, lookback_days]")

    if not isinstance(prewall_enforced, bool):
        raise TypeError("prewall_enforced must be a bool")
    if not isinstance(allow_network, bool):
        raise TypeError("allow_network must be a bool")

    if isinstance(trigger_ts_utc, int) and not isinstance(trigger_ts_utc, bool):
        parsed_int_trigger = _parse_known_at_ns_strict(trigger_ts_utc)
        if parsed_int_trigger is None:
            raise ValueError("trigger_ts_utc nanosecond timestamp must be in valid UTC range > 0")
        trigger_dt, trigger_ns = parsed_int_trigger
    else:
        parsed_trigger = _parse_tz_aware_utc_and_ns_strict(trigger_ts_utc, subns_rounding="floor")
        if parsed_trigger is None:
            raise ValueError(
                "trigger_ts_utc must be a timezone-aware datetime, explicit-offset ISO-8601 "
                "string, or positive integer UTC nanoseconds"
            )
        trigger_dt, trigger_ns = parsed_trigger

    assert_catalyst_pit_safe(
        known_at_ns=trigger_ns,
        as_of_ns=trigger_ns,
        prewall_enforced=prewall_enforced,
        context="classify_edgar_dilution_and_catalyst_risk",
    )
    if prewall_enforced and _is_in_sealed_holdout_utc_or_et(trigger_dt):
        raise ValueError(
            f"classify_edgar_dilution_and_catalyst_risk: trigger_ts_utc {trigger_dt.isoformat()} "
            "intersects sealed holdout 2026-10-02..2026-10-15 (fail-closed)"
        )

    min_network_date = (trigger_dt - timedelta(days=lookback_days + 2)).date()

    if filings is not None:
        if isinstance(filings, str | bytes | Mapping):
            raise TypeError(
                "filings must be a Sequence of filing objects/mappings, not str/Mapping"
            )
        raw_filings: Sequence[Any] = filings
    elif allow_network:
        resolved_identity = (edgar_identity or os.environ.get("EDGAR_IDENTITY") or "").strip()
        if not resolved_identity:
            raise ValueError(
                "EDGAR_IDENTITY (or edgar_identity argument) is required when allow_network=True"
            )
        import edgar

        if hasattr(edgar, "set_identity"):
            edgar.set_identity(resolved_identity)
        company = edgar.Company(norm_symbol)
        date_window = f"{min_network_date.isoformat()}:{trigger_dt.date().isoformat()}"
        fetched = company.get_filings(
            form=sorted(_EDGAR_GUARD_FORMS),
            filing_date=date_window,
        )
        raw_filings = list(fetched.head(50)) if fetched is not None else []
    else:
        raw_filings = _load_offline_sec_guard_rows(
            symbol=norm_symbol,
            trigger_dt=trigger_dt,
            trigger_ns=trigger_ns,
            lookback_days=lookback_days,
            sec_filings_path=sec_filings_path,
            sec_symbols_path=sec_symbols_path,
            prewall_enforced=prewall_enforced,
        )

    window_start_ns = _dt_to_ns(trigger_dt - timedelta(days=lookback_days))
    catalyst_window_start_ns = _dt_to_ns(trigger_dt - timedelta(days=catalyst_window_days))

    excluded_lookahead_count = 0
    excluded_unverified_timestamp_count = 0
    excluded_postwall_count = 0
    excluded_stale_count = 0
    ignored_other_symbol_count = 0

    pit_filings: list[dict[str, Any]] = []
    seen_records: dict[tuple[str, int, str, str, tuple[str, ...]], dict[str, Any]] = {}
    unverified_dilution_risk_records: list[dict[str, Any]] = []

    def _is_unverified_dilution_or_adverse_risk(record: Mapping[str, Any]) -> bool:
        r_form = str(record.get("form") or "").strip().upper()
        if not r_form:
            return True
        if (
            r_form in _TOXIC_OFFERING_FORMS
            or r_form in _SHELF_DILUTION_FORMS
            or r_form in _DEBT_SHELF_CANDIDATE_FORMS
            or r_form in _DELISTING_SEC_FORMS
        ):
            return True
        if r_form.startswith("8-K"):
            r_items = set(record.get("items") or ())
            r_text = str(record.get("text") or "")
            if (
                (r_items & _DILUTIVE_8K_ITEMS)
                or (r_items & _ADVERSE_8K_ITEMS)
                or bool(r_text and _DILUTIVE_OFFERING_TEXT_RE.search(r_text))
                or bool(r_text and _ADVERSE_CATALYST_RE.search(r_text))
            ):
                return True
        return False

    for raw in raw_filings:
        rec = _extract_filing_fields(
            raw,
            allow_network=allow_network,
            min_date_for_network=min_network_date,
            trigger_ns=trigger_ns,
            prewall_enforced=prewall_enforced,
        )
        if rec is None:
            continue
        rec_sym = rec["symbol"]
        if rec_sym and rec_sym != norm_symbol:
            ignored_other_symbol_count += 1
            continue

        filing_ns = rec["filing_ns"]
        eff_known_ns = rec.get("effective_known_ns", filing_ns)
        eff_known_dt = rec.get("effective_known_dt", rec["filing_dt"])
        # RW filings require a verified acceptance timestamp (never `known_at_ns`-only) to
        # establish withdrawal chronology vs an active S-3 shelf.
        rw_missing_accept = rec["form"] == "RW" and rec.get("acceptance_ns") is None
        if (
            filing_ns is None
            or eff_known_ns is None
            or rec["timestamp_precision"] == "unverified"
            or rw_missing_accept
        ):
            excluded_unverified_timestamp_count += 1
            if _is_unverified_dilution_or_adverse_risk(rec):
                unverified_dilution_risk_records.append(rec)
            continue
        if eff_known_ns > trigger_ns:
            if rec["timestamp_precision"] == "date_only_conservative_eod":
                excluded_unverified_timestamp_count += 1
            else:
                excluded_lookahead_count += 1
            continue
        if prewall_enforced and (
            eff_known_ns > EFFECTIVE_PREWALL_NS
            or (rec["filing_dt"] is not None and _is_in_sealed_holdout_utc_or_et(rec["filing_dt"]))
            or (eff_known_dt is not None and _is_in_sealed_holdout_utc_or_et(eff_known_dt))
        ):
            excluded_postwall_count += 1
            continue
        if filing_ns < window_start_ns:
            excluded_stale_count += 1
            continue

        file_no_norm = str(rec.get("file_number") or "").strip().upper()
        dedup_key = (rec["form"], filing_ns, rec["accession"], file_no_norm, rec["items"])
        if (
            allow_network
            and rec["form"] in _DEBT_SHELF_CANDIDATE_FORMS
            and _DEBT_SHELF_EQUITY_HYBRID_EXCLUSION_RE.search(rec["text"]) is None
        ):
            cover = _read_debt_shelf_cover_text(raw)
            if cover:
                rec["text"] = f"{rec['text']} {cover}".strip()
        rec["_texts"] = [str(rec.get("text") or "")]
        existing = seen_records.get(dedup_key)
        if existing is not None:
            # Keep each duplicate filing's text separate (never concatenate across record
            # boundaries so cross-record phrases cannot fabricate debt exemptions while
            # order-invariant `any()`/`all()` preserves every dilution/adverse veto!).
            existing.setdefault("_texts", [str(existing.get("text") or "")]).append(
                str(rec.get("text") or "")
            )
            continue
        seen_records[dedup_key] = rec
        pit_filings.append(rec)

    pit_filings.sort(
        key=lambda r: (
            int(r["filing_ns"]),
            r["form"],
            r["accession"],
            str(r.get("file_number") or "").strip().upper(),
        )
    )

    latest_rw_ns_by_file_number: dict[str, int] = {}
    for rec in pit_filings:
        if rec["form"] == "RW":
            rw_fn = str(rec.get("file_number") or "").strip().upper()
            rw_accept_ns = rec.get("acceptance_ns")
            if rw_fn and isinstance(rw_accept_ns, int):
                latest_rw_ns_by_file_number[rw_fn] = max(
                    latest_rw_ns_by_file_number.get(rw_fn, 0),
                    rw_accept_ns,
                )

    toxic_signals: list[dict[str, Any]] = []
    shelf_signals_raw: list[dict[str, Any]] = []
    candidate_debt_shelf_signals: list[dict[str, Any]] = []
    adverse_signals: list[dict[str, Any]] = []
    catalyst_signals: list[dict[str, Any]] = []
    reason_codes: set[str] = set()

    for rec in pit_filings:
        form = rec["form"]
        items: tuple[str, ...] = rec["items"]
        filing_ns = int(rec["filing_ns"])
        filing_iso = rec["filing_dt"].isoformat()
        texts: list[str] = list(rec.get("_texts") or [str(rec.get("text") or "")])
        has_dilutive_text = any(bool(t and _DILUTIVE_OFFERING_TEXT_RE.search(t)) for t in texts)
        has_adverse_text = any(bool(t and _ADVERSE_CATALYST_RE.search(t)) for t in texts)

        base_sig = {
            "form": form,
            "items": list(items),
            "filing_ts_utc": filing_iso,
            "filing_ns": filing_ns,
            "accession": rec["accession"],
            "file_number": str(rec.get("file_number") or "").strip().upper(),
            "timestamp_precision": rec["timestamp_precision"],
        }

        if (
            form in _DEBT_SHELF_CANDIDATE_FORMS
            and bool(texts)
            and all(_is_verified_non_convertible_debt_shelf(form=form, text=t) for t in texts)
        ):
            candidate_debt_shelf_signals.append(
                {**base_sig, "classification": f"NON_DILUTIVE_DEBT_SHELF_{_slug(form)}"}
            )
        elif form in _TOXIC_OFFERING_FORMS:
            toxic_signals.append({**base_sig, "classification": f"ACTIVE_OFFERING_{_slug(form)}"})
            reason_codes.add(f"TOXIC_FORM_{_slug(form)}")
        elif form in _SHELF_DILUTION_FORMS:
            shelf_signals_raw.append(
                {**base_sig, "classification": f"SHELF_OVERHANG_{_slug(form)}"}
            )
        elif form in _DELISTING_SEC_FORMS:
            adverse_signals.append({**base_sig, "classification": f"DELISTING_{_slug(form)}"})
            reason_codes.add(f"ADVERSE_FORM_{_slug(form)}")
        elif form.startswith("8-K"):
            matched_dilutive_items = sorted(set(items) & _DILUTIVE_8K_ITEMS)
            matched_adverse_items = sorted(set(items) & _ADVERSE_8K_ITEMS)
            matched_catalyst_items = sorted(set(items) & _IGNITION_CATALYST_8K_ITEMS)

            if matched_dilutive_items:
                toxic_signals.append(
                    {**base_sig, "classification": "8K_ITEM_3_02_UNREGISTERED_EQUITY"}
                )
                reason_codes.add("TOXIC_8K_ITEM_3_02")
            elif has_dilutive_text:
                toxic_signals.append({**base_sig, "classification": "8K_DILUTIVE_FINANCING_TEXT"})
                reason_codes.add("TOXIC_8K_DILUTIVE_FINANCING")

            if matched_adverse_items:
                adverse_signals.append(
                    {
                        **base_sig,
                        "classification": f"8K_ADVERSE_ITEMS_{'_'.join(matched_adverse_items)}",
                    }
                )
                for code in matched_adverse_items:
                    reason_codes.add(f"ADVERSE_8K_ITEM_{code.replace('.', '_')}")
            elif has_adverse_text and not has_dilutive_text:
                adverse_signals.append({**base_sig, "classification": "8K_ADVERSE_HEADLINE_TEXT"})
                reason_codes.add("ADVERSE_8K_HEADLINE")

            if (
                matched_catalyst_items
                and filing_ns >= catalyst_window_start_ns
                and not matched_dilutive_items
                and not matched_adverse_items
                and not has_dilutive_text
                and not has_adverse_text
            ):
                catalyst_signals.append(
                    {
                        **base_sig,
                        "classification": f"8K_IGNITION_{'_'.join(matched_catalyst_items)}",
                    }
                )
                for code in matched_catalyst_items:
                    reason_codes.add(f"CATALYST_8K_ITEM_{code.replace('.', '_')}")

    # Determine whether an RW withdrawal strictly supersedes a prior shelf with matching file_number
    shelf_withdrawn_after_filing = False
    active_shelf_signals: list[dict[str, Any]] = []
    if shelf_signals_raw:
        if latest_rw_ns_by_file_number:
            for sig in shelf_signals_raw:
                sig_fn = str(sig.get("file_number") or "").strip().upper()
                rw_ns = latest_rw_ns_by_file_number.get(sig_fn) if sig_fn else None
                if rw_ns is not None and int(sig["filing_ns"]) < rw_ns:
                    continue
                active_shelf_signals.append(sig)
            if not active_shelf_signals:
                shelf_withdrawn_after_filing = True
                reason_codes.add("SHELF_WITHDRAWN_BY_RW")
        else:
            active_shelf_signals = list(shelf_signals_raw)
        for sig in active_shelf_signals:
            reason_codes.add(f"SHELF_FORM_{_slug(str(sig['form']))}")

    # Reclassify 424B5/S-3ASR to NON_DILUTIVE_DEBT_SHELF strictly when ZERO concurrent
    # 8-K 3.02, 424B4, S-1/F-1, or RW-unwithdrawn equity shelf signals are present.
    non_dilutive_debt_signals: list[dict[str, Any]] = []
    if candidate_debt_shelf_signals:
        if toxic_signals or active_shelf_signals:
            for sig in candidate_debt_shelf_signals:
                c_form = str(sig["form"])
                if c_form == "424B5":
                    toxic_signals.append({**sig, "classification": "ACTIVE_OFFERING_424B5"})
                    reason_codes.add("TOXIC_FORM_424B5")
                else:
                    active_shelf_signals.append({**sig, "classification": "SHELF_OVERHANG_S-3ASR"})
                    reason_codes.add("SHELF_FORM_S-3ASR")
        else:
            non_dilutive_debt_signals = list(candidate_debt_shelf_signals)
            reason_codes.add("NON_DILUTIVE_DEBT_SHELF")
            for sig in non_dilutive_debt_signals:
                reason_codes.add(f"DEBT_ONLY_FORM_{_slug(str(sig['form']))}")

    dilution_signals = [*toxic_signals, *active_shelf_signals]
    catalyst_confirmed = bool(catalyst_signals)

    # Compute deterministic catalyst score (0.00..100.00)
    catalyst_score = Decimal("0.00")
    if catalyst_signals:
        seen_cat_items = {it for sig in catalyst_signals for it in sig["items"]}
        base_cat = 0.0
        if "2.02" in seen_cat_items:
            base_cat = 88.0
        elif "1.01" in seen_cat_items:
            base_cat = 82.0
        elif "8.01" in seen_cat_items:
            base_cat = 78.0
        if "2.02" in seen_cat_items and ("8.01" in seen_cat_items or "1.01" in seen_cat_items):
            base_cat = min(96.0, base_cat + 4.0)
        catalyst_score = _decimal_score(base_cat)

    # Precedence: toxic > equity shelf > adverse > catalyst > non-dilutive debt > neutral
    mixed_catalyst_and_dilution = bool(catalyst_signals and dilution_signals)
    if toxic_signals:
        risk_tier = "TOXIC_DILUTION_BLOCK"
        action = "VETO_CHASE_TOXIC_DILUTION"
        block_chase = True
        has_424b5 = any(sig["form"] == "424B5" for sig in toxic_signals)
        dilution_risk_score = (
            Decimal("95.00") if (has_424b5 or len(toxic_signals) > 1) else Decimal("90.00")
        )
        auto_leverage_cap = Decimal("0.25")
        if mixed_catalyst_and_dilution:
            reason_codes.add("MIXED_CATALYST_OVERRIDDEN_BY_DILUTION")
    elif active_shelf_signals:
        risk_tier = "SHELF_DILUTION_BLOCK"
        action = "VETO_CHASE_SHELF_OVERHANG"
        block_chase = True
        shelf_forms = {sig["form"] for sig in active_shelf_signals}
        dilution_risk_score = (
            Decimal("85.00")
            if ("EFFECT" in shelf_forms and len(shelf_forms) > 1)
            else Decimal("80.00")
        )
        auto_leverage_cap = Decimal("0.25")
        if mixed_catalyst_and_dilution:
            reason_codes.add("MIXED_CATALYST_OVERRIDDEN_BY_SHELF")
    elif adverse_signals:
        risk_tier = "ADVERSE_EVENT_BLOCK"
        action = "VETO_CHASE_ADVERSE_EVENT"
        block_chase = True
        dilution_risk_score = Decimal("0.00")
        auto_leverage_cap = Decimal("0.25")
    elif unverified_dilution_risk_records:
        # Fail closed when a shelf/toxic/adverse/unknown-form filing failed timestamp
        # verification: never discard dilution risk behind an 8-K as CATALYST_CONFIRMED!
        risk_tier = "UNVERIFIED_DILUTION_RISK_BLOCK"
        action = "VETO_CHASE_UNVERIFIED_DILUTION"
        block_chase = True
        catalyst_confirmed = False
        dilution_risk_score = Decimal("80.00")
        auto_leverage_cap = Decimal("0.25")
        reason_codes.add("UNVERIFIED_DILUTION_FILING_FAIL_CLOSED")
        if catalyst_signals:
            reason_codes.add("MIXED_CATALYST_OVERRIDDEN_BY_UNVERIFIED_DILUTION")
    elif catalyst_signals:
        risk_tier = "CATALYST_CONFIRMED"
        action = "ALLOW_IGNITION_CATALYST"
        block_chase = False
        dilution_risk_score = Decimal("0.00")
        auto_leverage_cap = Decimal("1.00")
    elif non_dilutive_debt_signals:
        risk_tier = "NON_DILUTIVE_DEBT_SHELF"
        action = "ALLOW_NEUTRAL"
        block_chase = False
        dilution_risk_score = Decimal("10.00")
        auto_leverage_cap = Decimal("0.75")
    elif pit_filings:
        risk_tier = "NEUTRAL_NO_DILUTION"
        action = "ALLOW_NEUTRAL"
        block_chase = False
        dilution_risk_score = Decimal("0.00")
        auto_leverage_cap = Decimal("0.75")
    else:
        risk_tier = "NO_RECENT_SEC_FILING"
        action = "ALLOW_NEUTRAL"
        block_chase = False
        dilution_risk_score = Decimal("0.00")
        auto_leverage_cap = Decimal("0.75")

    citation = _citation_for_sec(trigger_dt)
    return {
        "schema_version": "tier0.edgar-dilution-catalyst-guard.v1",
        "symbol": norm_symbol,
        "trigger_ts_utc": trigger_dt.isoformat(),
        "trigger_ns": trigger_ns,
        "lookback_days": lookback_days,
        "catalyst_window_days": catalyst_window_days,
        "prewall_enforced": prewall_enforced,
        "edgartools_version": "6.4.0",
        "risk_tier": risk_tier,
        "action": action,
        "block_chase": block_chase,
        "catalyst_confirmed": catalyst_confirmed,
        "mixed_catalyst_and_dilution": mixed_catalyst_and_dilution,
        "dilution_risk_score": dilution_risk_score,
        "catalyst_signal_score": catalyst_score,
        "auto_leverage_cap": auto_leverage_cap,
        "pit_wall_enforced": True,
        "evaluated_filings_count": len(pit_filings),
        "excluded_lookahead_count": excluded_lookahead_count,
        "excluded_unverified_timestamp_count": excluded_unverified_timestamp_count,
        "excluded_postwall_count": excluded_postwall_count,
        "excluded_stale_count": excluded_stale_count,
        "ignored_other_symbol_count": ignored_other_symbol_count,
        "shelf_withdrawn_after_filing": shelf_withdrawn_after_filing,
        "dilution_signals": dilution_signals,
        "non_dilutive_debt_signals": non_dilutive_debt_signals,
        "adverse_signals": adverse_signals,
        "catalyst_signals": catalyst_signals,
        "reason_codes": sorted(reason_codes),
        "citation": citation.model_dump(mode="json"),
    }


def project_periodic_sec_windows(
    *,
    sec_symbols_path: Path | None = None,
    sec_filings_path: Path | None = None,
    as_of_ns: int,
    prewall_enforced: bool = True,
    symbols: Sequence[str] | None = None,
) -> list[CatalystEventV1]:
    """Project deterministic forward 10-Q / 10-K SEC filing windows from filer category."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="project_periodic_sec_windows",
    )
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    as_of_d = as_of_dt.date()
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    resolved_symbols = (
        sec_symbols_path if sec_symbols_path is not None else (pub_dir / "sec_symbols.parquet")
    )
    if not resolved_symbols.is_file():
        raise FileNotFoundError(f"Offline sec_symbols.parquet missing at {resolved_symbols}")

    want_syms = {s.strip().upper() for s in symbols if s.strip()} if symbols else None
    sym_df = pl.read_parquet(resolved_symbols)
    if want_syms is not None:
        sym_df = sym_df.filter(
            pl.col("symbol").cast(pl.String).str.to_uppercase().is_in(sorted(want_syms))
        )

    # Optional filings scan to refine anchor if prior 10-Q/10-K exists
    latest_periodic_by_cik: dict[int, date] = {}
    resolved_filings = (
        sec_filings_path if sec_filings_path is not None else (pub_dir / "sec_filings.parquet")
    )
    if resolved_filings.is_file():
        fil_df = (
            pl.scan_parquet(str(resolved_filings))
            .filter(pl.col("form").cast(pl.String).str.to_uppercase().is_in(["10-Q", "10-K"]))
            .collect()
        )
        for row in fil_df.iter_rows(named=True):
            acc_dt = _parse_utc_dt_strict(row.get("accepted"))
            if acc_dt is None or _dt_to_ns(acc_dt) > as_of_ns:
                continue
            cik_val = int(row["cik"])
            filed_d = _parse_date_strict(row.get("filed")) or acc_dt.date()
            prev_d = latest_periodic_by_cik.get(cik_val)
            if prev_d is None or filed_d > prev_d:
                latest_periodic_by_cik[cik_val] = filed_d

    # Quarter-end anchor preceding or equal to as_of_d
    quarter_ends = (
        date(as_of_d.year - 1, 12, 31),
        date(as_of_d.year, 3, 31),
        date(as_of_d.year, 6, 30),
        date(as_of_d.year, 9, 30),
        date(as_of_d.year, 12, 31),
    )
    prior_q_ends = [qd for qd in quarter_ends if qd <= as_of_d]
    anchor_q_end = prior_q_ends[-1] if prior_q_ends else date(as_of_d.year, 9, 30)
    citation = _citation_for_sec(as_of_dt)

    windows: list[CatalystEventV1] = []
    for row in sym_df.iter_rows(named=True):
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        cik_val = int(row.get("cik") or 0)
        cat_raw = str(row.get("category") or "")
        cat_tokens = [tok.strip().upper() for tok in re.split(r"<br>|,|;", cat_raw) if tok.strip()]
        cat_joined = " ".join(cat_tokens)
        if "LARGE ACCELERATED" in cat_joined:
            ten_q_days, ten_k_days, filer_tier = 40, 60, "LARGE_ACCELERATED"
        elif "ACCELERATED" in cat_joined and "NON-ACCELERATED" not in cat_joined:
            ten_q_days, ten_k_days, filer_tier = 40, 75, "ACCELERATED"
        else:
            ten_q_days, ten_k_days, filer_tier = 45, 90, "NON_ACCELERATED"

        q_end_for_10q = (
            date(anchor_q_end.year + 1, 3, 31) if anchor_q_end.month == 12 else anchor_q_end
        )
        due_10q_raw = q_end_for_10q + timedelta(days=ten_q_days)
        if due_10q_raw <= as_of_d:
            next_q_month = ((q_end_for_10q.month + 2) % 12) + 1
            next_q_year = q_end_for_10q.year + (1 if next_q_month < q_end_for_10q.month else 0)
            if next_q_month == 12:
                next_q_end = date(next_q_year + 1, 3, 31)
            else:
                day_end = 31 if next_q_month == 3 else 30
                next_q_end = date(next_q_year, next_q_month, day_end)
            due_10q_raw = next_q_end + timedelta(days=ten_q_days)

        due_10q_session = _roll_xnys_session(due_10q_raw, direction="next")
        due_10q_dt = datetime(
            due_10q_session.year, due_10q_session.month, due_10q_session.day, 21, 0, tzinfo=UTC
        )
        windows.append(
            CatalystEventV1(
                event_id=f"EVT_SEC_WIN_10Q_{sym}_{due_10q_session.isoformat()}",
                symbol=sym,
                sector=str(row.get("sic") or "SEC").strip() or "SEC",
                category=CatalystCategory.SEC_FILING,
                sub_type="PROJECTED_10Q_WINDOW",
                title=f"{sym} Projected 10-Q Filing Deadline ({filer_tier})",
                scheduled_date_utc=due_10q_dt,
                known_at_ns=as_of_ns,
                event_window_start_utc=due_10q_dt - timedelta(days=3),
                event_window_end_utc=due_10q_dt,
                direction=CatalystDirection.TWO_SIDED_VOL,
                impact_score=Decimal("52.00"),
                binary_risk_flag=False,
                metadata={
                    "cik": cik_val,
                    "form": "10-Q",
                    "filer_tier": filer_tier,
                    "statutory_days": ten_q_days,
                    "last_periodic_filed": str(latest_periodic_by_cik.get(cik_val, "")),
                },
                citation=citation,
            )
        )

        fy_end = date(as_of_d.year, 12, 31)
        due_10k_raw = fy_end + timedelta(days=ten_k_days)
        due_10k_session = _roll_xnys_session(due_10k_raw, direction="next")
        due_10k_dt = datetime(
            due_10k_session.year, due_10k_session.month, due_10k_session.day, 21, 0, tzinfo=UTC
        )
        windows.append(
            CatalystEventV1(
                event_id=f"EVT_SEC_WIN_10K_{sym}_{due_10k_session.isoformat()}",
                symbol=sym,
                sector=str(row.get("sic") or "SEC").strip() or "SEC",
                category=CatalystCategory.SEC_FILING,
                sub_type="PROJECTED_10K_WINDOW",
                title=f"{sym} Projected 10-K Filing Deadline ({filer_tier})",
                scheduled_date_utc=due_10k_dt,
                known_at_ns=as_of_ns,
                event_window_start_utc=due_10k_dt - timedelta(days=5),
                event_window_end_utc=due_10k_dt,
                direction=CatalystDirection.TWO_SIDED_VOL,
                impact_score=Decimal("54.00"),
                binary_risk_flag=False,
                metadata={
                    "cik": cik_val,
                    "form": "10-K",
                    "filer_tier": filer_tier,
                    "statutory_days": ten_k_days,
                },
                citation=citation,
            )
        )

    return sorted(
        windows,
        key=lambda ev: (ev.scheduled_date_utc, ev.known_at_ns, ev.event_id),
    )


# ---------------------------------------------------------------------------
# Feature 5: FDA Catalyst Ingestion & Stockbee FDA_EP Rubric
# ---------------------------------------------------------------------------


def load_fda_catalyst_schedule(
    *,
    fda_catalysts_path: Path | None = None,
    as_of_ns: int,
    allow_network: bool = False,
    prewall_enforced: bool = True,
) -> list[CatalystEventV1]:
    """Load PIT-verified FDA catalysts (PDUFA, AdCom, ClinicalTrials, openFDA) with EP rubric."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_fda_catalyst_schedule",
    )
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    resolved_path = (
        fda_catalysts_path
        if fda_catalysts_path is not None
        else (DEFAULT_MARKET_DATA_ROOT / "public-tables" / "fda_catalysts.parquet")
    )
    if not resolved_path.is_file():
        if not allow_network:
            raise FileNotFoundError(f"Offline FDA catalysts Parquet missing at {resolved_path}")
        return []

    df = pl.read_parquet(resolved_path)

    # PIT revision resolution: keep single latest row per event_id with known_at_ns <= as_of_ns
    latest_rows: dict[str, dict[str, Any]] = {}
    for row in df.iter_rows(named=True):
        known_ns = int(row.get("known_at_ns") or 0)
        if known_ns <= 0 or known_ns > as_of_ns:
            continue
        if prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS:
            continue
        spdx = str(row.get("spdx_license") or "")
        cit_src = str(row.get("citation_source") or "")
        if not is_allowed_spdx_and_source(spdx, cit_src):
            continue
        eid = str(row.get("event_id") or "").strip()
        if not eid:
            continue
        prev = latest_rows.get(eid)
        if prev is None or known_ns >= int(prev["known_at_ns"]):
            latest_rows[eid] = dict(row)

    events: list[CatalystEventV1] = []
    for eid, row in latest_rows.items():
        target_dt = _parse_utc_dt_strict(row.get("target_date_utc"))
        if target_dt is None:
            continue
        known_ns = int(row["known_at_ns"])
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        ev_type = str(row.get("event_type") or "PDUFA").strip().upper()
        status = str(row.get("status") or "").strip().upper()
        headline = str(row.get("headline") or f"{sym} {ev_type}").strip()
        yes_v = _extract_int(row.get("adcom_vote_yes"), 0)
        no_v = _extract_int(row.get("adcom_vote_no"), 0)
        ep_base = _extract_float(row.get("ep_rubric_base"), 75.0)
        spdx = str(row.get("spdx_license") or "CC0-1.0").strip()
        cit_src = str(row.get("citation_source") or "openFDA").strip()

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
                sector=str(row.get("sic") or "2834").strip() or "2834",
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
                    "cik": int(row.get("cik") or 0),
                    "sic": str(row.get("sic") or "2834"),
                    "trial_id": str(row.get("trial_id") or ""),
                    "phase": str(row.get("phase") or ""),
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

    return sorted(
        events,
        key=lambda ev: (ev.scheduled_date_utc, ev.known_at_ns, ev.event_id),
    )


# ---------------------------------------------------------------------------
# Feature 6: Macro, Macro-Regime, Non-Market, Polymarket, PEAD & Alpaca Feeds
# ---------------------------------------------------------------------------


def _score_transition_layer(
    *,
    roc_3m: float,
    roc_12m: float,
    sma_6m: float,
    sma_12m: float,
    bars_ago: int,
    crossover_type: str,
) -> int:
    """3-layer (0..100) transition signal scorer adapted from macro-regime-detector."""
    # Layer 1: Crossover (0..40)
    l1 = 0
    if crossover_type in {"golden_cross", "death_cross"}:
        if bars_ago <= 2:
            l1 = 40
        elif bars_ago <= 5:
            l1 = 30
        else:
            l1 = 20
    elif sma_12m != 0.0:
        gap_pct = abs((sma_6m - sma_12m) / sma_12m) * 100.0
        if gap_pct < 1.0:
            l1 = int(max(0.0, 1.0 - gap_pct) * 25.0)

    # Layer 2: Momentum shift (0..30)
    l2 = 0
    if (roc_3m > 0 and roc_12m < 0) or (roc_3m < 0 and roc_12m > 0):
        l2 = int(min(abs(roc_3m), 5.0) / 5.0 * 30.0)
    elif abs(roc_3m) > 3.0:
        l2 = 10

    # Layer 3: Cross-confirmation (0..30)
    l3 = 0
    if crossover_type in {"golden_cross", "death_cross"}:
        l3 += 10
        if (crossover_type == "golden_cross" and roc_3m > 0) or (
            crossover_type == "death_cross" and roc_3m < 0
        ):
            l3 += 10
    if sma_12m != 0.0 and abs(sma_6m - sma_12m) / abs(sma_12m) * 100.0 > 0.5:
        l3 += 10

    return max(0, min(100, l1 + l2 + l3))


def compute_macro_regime_transition_from_parquet(
    *,
    ratios_df: pl.DataFrame | None = None,
    alfred_vintages_path: Path | None = None,
    as_of_ns: int,
    prewall_enforced: bool = True,
) -> dict[str, Any]:
    """Evaluate 6-component macro-regime-detector transition model over ALFRED & Parquet."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="compute_macro_regime_transition_from_parquet",
    )
    as_of_d = _ns_to_utc_dt(as_of_ns).date()
    component_results: dict[str, dict[str, Any]] = {}

    # 1. ALFRED yield curve (T10Y2Y / DGS10-DGS2) and credit conditions (BAMLH0A0HYM2)
    resolved_alfred = (
        alfred_vintages_path
        if alfred_vintages_path is not None
        else (DEFAULT_MARKET_DATA_ROOT / "public-tables" / "alfred_macro_vintages.parquet")
    )
    if resolved_alfred.is_file():
        vint_df = load_causal_fred_vintages(
            cutoff_date=min(as_of_d, date.fromisoformat(DISCOVERY_WALL_ISO)),
            snapshot_path=resolved_alfred,
            allow_network=False,
            keep_all_vintages=False,
        )
        t10 = vint_df.filter(pl.col("series_id") == "T10Y2Y").sort("observation_date")
        if t10.height >= 2:
            vals = t10["value"].to_list()
            roc_3m = vals[-1] - vals[max(0, len(vals) - 4)]
            yc_dir = "steepening" if roc_3m > 0 else ("flattening" if roc_3m < 0 else "stable")
            component_results["yield_curve"] = {
                "data_available": True,
                "direction": yc_dir,
                "score": min(100, int(abs(roc_3m) * 40)),
            }
        hy = vint_df.filter(pl.col("series_id") == "BAMLH0A0HYM2").sort("observation_date")
        if hy.height >= 2:
            vals = hy["value"].to_list()
            chg = vals[-1] - vals[0]
            c_dir = "tightening" if chg > 0.2 else ("easing" if chg < -0.2 else "stable")
            component_results["credit_conditions"] = {
                "data_available": True,
                "direction": c_dir,
                "score": min(100, int(abs(chg) * 50)),
            }

    # 2. Cross-asset monthly ratios from ratios_df (RSP/SPY, HYG/LQD, IWM/SPY, SPY/TLT, XLY/XLP)
    ratio_specs = (
        ("concentration", "rsp_spy", "broadening", "concentrating"),
        ("credit_conditions", "hyg_lqd", "easing", "tightening"),
        ("size_factor", "iwm_spy", "small_cap_leading", "large_cap_leading"),
        ("equity_bond", "spy_tlt", "risk_on", "risk_off"),
        ("sector_rotation", "xly_xlp", "risk_on", "risk_off"),
    )
    if ratios_df is not None and ratios_df.height >= 12:
        for comp_key, col_name, pos_lbl, neg_lbl in ratio_specs:
            if col_name not in ratios_df.columns:
                continue
            series = [
                float(v)
                for v in ratios_df[col_name].drop_nulls().to_list()
                if math.isfinite(float(v))
            ]
            if len(series) < 12:
                continue
            sma_6 = sum(series[-6:]) / 6.0
            sma_12 = sum(series[-12:]) / 12.0
            prev_sma_6 = sum(series[-7:-1]) / 6.0
            prev_sma_12 = sum(series[-13:-1]) / 12.0 if len(series) >= 13 else sma_12
            roc_3 = ((series[-1] / series[-4]) - 1.0) * 100.0 if series[-4] != 0 else 0.0
            roc_12 = ((series[-1] / series[-12]) - 1.0) * 100.0 if series[-12] != 0 else 0.0
            if sma_6 > sma_12 and prev_sma_6 <= prev_sma_12:
                cross = "golden_cross"
            elif sma_6 < sma_12 and prev_sma_6 >= prev_sma_12:
                cross = "death_cross"
            else:
                cross = "none"
            score = _score_transition_layer(
                roc_3m=roc_3,
                roc_12m=roc_12,
                sma_6m=sma_6,
                sma_12m=sma_12,
                bars_ago=1,
                crossover_type=cross,
            )
            direction = pos_lbl if roc_3 > 0 else (neg_lbl if roc_3 < 0 else "neutral")
            component_results[comp_key] = {
                "data_available": True,
                "direction": direction,
                "score": score,
            }

    available_count = sum(1 for c in component_results.values() if c.get("data_available"))
    if available_count == 0:
        raise ValueError("Macro regime transition detector failed closed: 0 usable components")

    composite = round(
        sum(
            component_results.get(k, {}).get("score", 0) * w
            for k, w in _MACRO_COMPONENT_WEIGHTS.items()
        ),
        1,
    )
    conc_d = component_results.get("concentration", {}).get("direction", "unknown")
    size_d = component_results.get("size_factor", {}).get("direction", "unknown")
    cred_d = component_results.get("credit_conditions", {}).get("direction", "unknown")
    sect_d = component_results.get("sector_rotation", {}).get("direction", "unknown")
    eb_d = component_results.get("equity_bond", {}).get("direction", "unknown")

    regime_scores = {
        "concentration": (2 if conc_d == "concentrating" else 0)
        + (2 if size_d == "large_cap_leading" else 0)
        + (1 if cred_d in {"stable", "easing"} else 0),
        "broadening": (2 if conc_d == "broadening" else 0)
        + (2 if size_d == "small_cap_leading" else 0)
        + (1 if cred_d in {"stable", "easing"} else 0)
        + (1 if sect_d == "risk_on" else 0),
        "contraction": (2 if cred_d == "tightening" else 0)
        + (2 if sect_d == "risk_off" else 0)
        + (1 if eb_d == "risk_off" else 0),
        "inflationary": 1 if eb_d == "risk_off" else 0,
    }
    sorted_r = sorted(regime_scores.items(), key=lambda kv: kv[1], reverse=True)
    best_regime, best_score = sorted_r[0]
    signaling = sum(1 for c in component_results.values() if c.get("score", 0) >= 40)
    if (
        len(sorted_r) >= 2
        and best_score > 0
        and (best_score - sorted_r[1][1]) <= 1
        and composite < 50
    ) or (signaling >= 3 and best_score < 3):
        best_regime = "transitional"

    confidence = (
        "very_low"
        if available_count <= 3
        else ("low" if available_count <= 4 else ("moderate" if best_score >= 3 else "low"))
    )
    return {
        "as_of_ns": as_of_ns,
        "composite_score": composite,
        "current_regime": best_regime,
        "confidence": confidence,
        "available_count": available_count,
        "signaling_components": signaling,
        "components": component_results,
    }


def load_macro_incentive_schedule(
    *,
    incentive_calendar_path: Path | None = None,
    alfred_vintages_path: Path | None = None,
    as_of_ns: int,
    allow_network: bool = False,
    prewall_enforced: bool = True,
) -> list[CatalystEventV1]:
    """Load PIT macro calendar (FOMC/BLS/BEA/OPEX) + ALFRED vintages into MACRO_INCENTIVE."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_macro_incentive_schedule",
    )
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    as_of_d = as_of_dt.date()
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    resolved_inc = (
        incentive_calendar_path
        if incentive_calendar_path is not None
        else (pub_dir / "incentive_calendar.parquet")
    )
    resolved_alfred = (
        alfred_vintages_path
        if alfred_vintages_path is not None
        else (pub_dir / "alfred_macro_vintages.parquet")
    )

    if (
        incentive_calendar_path is not None
        and not incentive_calendar_path.is_file()
        and not allow_network
    ):
        raise FileNotFoundError(f"Offline incentive calendar missing at {incentive_calendar_path}")
    if (
        alfred_vintages_path is not None
        and not alfred_vintages_path.is_file()
        and not allow_network
    ):
        raise FileNotFoundError(f"Offline ALFRED vintages missing at {alfred_vintages_path}")

    events_by_id: dict[str, CatalystEventV1] = {}

    if resolved_inc.is_file():
        df = pl.read_parquet(resolved_inc)
        for row in df.iter_rows(named=True):
            cat_str = str(row.get("category") or "").strip().upper()
            if cat_str != CatalystCategory.MACRO_INCENTIVE.value:
                continue
            known_ns = int(row.get("known_at_ns") or 0)
            if known_ns <= 0 or known_ns > as_of_ns:
                continue
            if prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS:
                continue
            spdx = str(row.get("spdx_license") or "")
            cit_src = str(row.get("citation_source") or "")
            if not is_allowed_spdx_and_source(spdx, cit_src):
                continue
            sched_dt = _parse_utc_dt_strict(row.get("scheduled_date_utc"))
            if sched_dt is None:
                continue
            eid = str(row.get("event_id") or "").strip()
            dir_str = str(row.get("direction") or "TWO_SIDED_VOL").strip().upper()
            direction = CatalystDirection(dir_str)
            sym_raw = row.get("symbol")
            sym = (
                str(sym_raw).strip().upper()
                if sym_raw is not None and str(sym_raw).strip()
                else None
            )
            events_by_id[eid] = CatalystEventV1(
                event_id=eid,
                symbol=sym,
                sector=str(row.get("sector") or "MACRO").strip().upper(),
                category=CatalystCategory.MACRO_INCENTIVE,
                sub_type=str(row.get("sub_type") or "MACRO_EVENT").strip().upper(),
                title=str(row.get("title") or eid).strip(),
                scheduled_date_utc=sched_dt,
                known_at_ns=known_ns,
                event_window_start_utc=sched_dt - timedelta(hours=4),
                event_window_end_utc=sched_dt + timedelta(hours=4),
                direction=direction,
                impact_score=_decimal_score(_extract_float(row.get("impact_score"), 75.0)),
                binary_risk_flag=bool(row.get("binary_risk_flag")),
                metadata={"source": cit_src},
                citation=_citation_for_incentive(cit_src, spdx, as_of_dt),
            )

    if resolved_alfred.is_file():
        vint_df = load_causal_fred_vintages(
            cutoff_date=min(as_of_d, date.fromisoformat(DISCOVERY_WALL_ISO)),
            snapshot_path=resolved_alfred,
            allow_network=allow_network,
            keep_all_vintages=False,
        )
        if vint_df.height > 0:
            latest_by_series = (
                vint_df.sort(["series_id", "vintage_date"]).group_by("series_id").last()
            )
            for row in latest_by_series.iter_rows(named=True):
                sid = str(row["series_id"]).strip().upper()
                vin_d: date = row["vintage_date"]
                vin_dt = datetime(vin_d.year, vin_d.month, vin_d.day, 12, 30, tzinfo=UTC)
                vin_ns = min(as_of_ns, _dt_to_ns(vin_dt))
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
                        "observation_date": str(row["observation_date"]),
                        "vintage_date": vin_d.isoformat(),
                        "value": float(row["value"]),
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

    return sorted(
        events_by_id.values(),
        key=lambda ev: (ev.scheduled_date_utc, ev.known_at_ns, ev.event_id),
    )


def load_non_market_incentive_schedule(
    *,
    incentive_calendar_path: Path | None = None,
    as_of_ns: int,
    allow_network: bool = False,
    prewall_enforced: bool = True,
) -> list[CatalystEventV1]:
    """Load Federal Register, USASpending & sector-scoped NON_MARKET_INCENTIVE events."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_non_market_incentive_schedule",
    )
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    resolved_inc = (
        incentive_calendar_path
        if incentive_calendar_path is not None
        else (DEFAULT_MARKET_DATA_ROOT / "public-tables" / "incentive_calendar.parquet")
    )
    if not resolved_inc.is_file():
        if not allow_network:
            raise FileNotFoundError(f"Offline incentive calendar Parquet missing at {resolved_inc}")
        return []

    df = pl.read_parquet(resolved_inc)
    events: list[CatalystEventV1] = []
    for row in df.iter_rows(named=True):
        cat_str = str(row.get("category") or "").strip().upper()
        if cat_str != CatalystCategory.NON_MARKET_INCENTIVE.value:
            continue
        known_ns = int(row.get("known_at_ns") or 0)
        if known_ns <= 0 or known_ns > as_of_ns:
            continue
        if prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS:
            continue
        spdx = str(row.get("spdx_license") or "")
        cit_src = str(row.get("citation_source") or "")
        if not is_allowed_spdx_and_source(spdx, cit_src):
            continue
        sched_dt = _parse_utc_dt_strict(row.get("scheduled_date_utc"))
        if sched_dt is None:
            continue
        eid = str(row.get("event_id") or "").strip()
        sym_raw = row.get("symbol")
        sym = str(sym_raw).strip().upper() if sym_raw is not None and str(sym_raw).strip() else None
        direction = CatalystDirection(str(row.get("direction") or "NEUTRAL").strip().upper())
        events.append(
            CatalystEventV1(
                event_id=eid,
                symbol=sym,
                sector=str(row.get("sector") or "POLICY").strip().upper(),
                category=CatalystCategory.NON_MARKET_INCENTIVE,
                sub_type=str(row.get("sub_type") or "POLICY_INCENTIVE").strip().upper(),
                title=str(row.get("title") or eid).strip(),
                scheduled_date_utc=sched_dt,
                known_at_ns=known_ns,
                event_window_start_utc=sched_dt - timedelta(hours=6),
                event_window_end_utc=sched_dt + timedelta(hours=12),
                direction=direction,
                impact_score=_decimal_score(_extract_float(row.get("impact_score"), 70.0)),
                binary_risk_flag=bool(row.get("binary_risk_flag")),
                metadata={"source": cit_src},
                citation=_citation_for_incentive(cit_src, spdx, as_of_dt),
            )
        )

    return sorted(
        events,
        key=lambda ev: (ev.scheduled_date_utc, ev.known_at_ns, ev.event_id),
    )


def load_polymarket_pit_odds(
    *,
    polymarket_odds_path: Path | None = None,
    as_of_ns: int,
    allow_network: bool = False,
    prewall_enforced: bool = True,
    min_volume_usd: float = 1.0,
) -> list[dict[str, Any]]:
    """Load PIT-verified Polymarket odds snapshots filtering lookahead & illiquidity."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_polymarket_pit_odds",
    )
    resolved_pm = (
        polymarket_odds_path
        if polymarket_odds_path is not None
        else (DEFAULT_MARKET_DATA_ROOT / "public-tables" / "polymarket_odds.json")
    )
    if not resolved_pm.is_file():
        if not allow_network:
            raise FileNotFoundError(f"Offline Polymarket odds JSON missing at {resolved_pm}")
        return []

    raw = json.loads(resolved_pm.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("polymarket_odds.json must contain a JSON array of snapshots")

    valid: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        known_ns = _extract_int(item.get("known_at_ns"), 0)
        if known_ns <= 0 or known_ns > as_of_ns:
            continue
        if prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS:
            continue
        vol_usd = _extract_float(item.get("volume_usd"), -1.0)
        if not math.isfinite(vol_usd) or vol_usd < max(1e-9, float(min_volume_usd)):
            continue
        prob = _extract_float(item.get("probability"), -1.0)
        if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
            continue
        spdx = str(item.get("spdx_license") or "")
        src_repo = str(item.get("source_repo") or "")
        if not is_allowed_spdx_and_source(spdx, src_repo):
            continue
        valid.append(dict(item))

    valid.sort(key=lambda r: (int(r["known_at_ns"]), str(r.get("market_id", ""))))
    return valid


def _has_price_bar_gap(bars: Sequence[Mapping[str, Any]]) -> str | None:
    for idx, bar in enumerate(bars):
        for col in ("open", "high", "low", "close"):
            val = bar.get(col)
            if isinstance(val, bool) or val is None:
                return f"bar[{idx}].{col} missing or boolean"
            try:
                num = float(val)
            except (TypeError, ValueError):
                return f"bar[{idx}].{col} non-numeric"
            if not math.isfinite(num) or num <= 0.0:
                return f"bar[{idx}].{col} non-positive or non-finite ({val!r})"
        vol = bar.get("volume", 0.0)
        if isinstance(vol, bool) or vol is None:
            return f"bar[{idx}].volume missing or boolean"
        try:
            v_num = float(vol)
        except (TypeError, ValueError):
            return f"bar[{idx}].volume non-numeric"
        if not math.isfinite(v_num) or v_num < 0.0:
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
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    as_of_d = as_of_dt.date()
    sec_events = load_sec_catalyst_schedule(
        sec_filings_path=sec_filings_path,
        sec_symbols_path=sec_symbols_path,
        as_of_ns=as_of_ns,
        allow_network=False,
        prewall_enforced=prewall_enforced,
        lookback_days=max(7, (watch_weeks + 1) * 7),
    )
    earnings_events = [
        ev
        for ev in sec_events
        if (
            str(ev.metadata.get("form", "")).upper().startswith("8-K")
            and "2.02" in str(ev.metadata.get("items", ""))
        )
        or str(ev.metadata.get("form", "")).upper() in {"10-Q", "10-K"}
    ]

    bars_frame: pl.DataFrame | None = ohlcv_df
    if bars_frame is None and ohlcv_path is not None and ohlcv_path.is_file():
        bars_frame = pl.read_parquet(ohlcv_path)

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
                bars_frame.filter(
                    (pl.col("symbol").cast(pl.String).str.to_uppercase() == sym)
                    & (pl.col("date").cast(pl.Date) <= as_of_d)
                )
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
            if len(sym_bars) < 2:
                continue

            recent_20 = sym_bars[-20:]
            adv20_usd = sum(float(b["close"]) * float(b["volume"]) for b in recent_20) / len(
                recent_20
            )
            last_close = float(sym_bars[-1]["close"])
            if last_close <= min_price or adv20_usd < min_adv20_usd:
                continue

            post_bars = [
                b
                for b in sym_bars
                if (bd := _parse_date_strict(b["date"])) is not None and bd >= earn_date
            ]
            pre_bars = [
                b
                for b in sym_bars
                if (bd := _parse_date_strict(b["date"])) is not None and bd < earn_date
            ]
            if not post_bars or not pre_bars:
                continue

            prev_c = float(pre_bars[-1]["close"])
            earn_open = float(post_bars[0]["open"])
            gap_pct = ((earn_open - prev_c) / prev_c) * 100.0
            if gap_pct < min_gap_pct:
                continue

            # Aggregate post-earnings daily bars into ISO-week candles
            weekly_buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for b in post_bars:
                bd = _parse_date_strict(b["date"])
                if bd is not None:
                    iso = bd.isocalendar()
                    weekly_buckets.setdefault((iso.year, iso.week), []).append(b)
            weekly_candles = [
                {
                    "open": float(grp[0]["open"]),
                    "high": max(float(x["high"]) for x in grp),
                    "low": min(float(x["low"]) for x in grp),
                    "close": float(grp[-1]["close"]),
                    "volume": sum(float(x["volume"]) for x in grp),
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
        sorted(pead_events, key=lambda e: (e.scheduled_date_utc, e.known_at_ns, e.event_id)),
        {
            "schema_version": "tier0.pead-screener-summary.v1",
            "events_count": len(pead_events),
            "price_bar_gap_exclusions": exclusions,
        },
    )


def load_alpaca_corporate_incentives(
    *,
    symbols: Sequence[str] = (),
    offline_records_path: Path | None = None,
    as_of_ns: int,
    allow_network: bool = False,
    prewall_enforced: bool = True,
) -> list[CatalystEventV1]:
    """Load Alpaca news / corporate-action incentives offline-first or via lazy alpaca-py."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_alpaca_corporate_incentives",
    )
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    citation = _citation_for_incentive("alpacahq/alpaca-py", "Apache-2.0", as_of_dt)

    if offline_records_path is not None:
        if not offline_records_path.is_file():
            if not allow_network:
                raise FileNotFoundError(
                    f"Offline Alpaca incentive file missing at {offline_records_path}"
                )
        else:
            raw = json.loads(offline_records_path.read_text(encoding="utf-8"))
            events: list[CatalystEventV1] = []
            for row in raw if isinstance(raw, list) else []:
                ts_dt = _parse_utc_dt_strict(row.get("created_at") or row.get("scheduled_date_utc"))
                if ts_dt is None:
                    continue
                known_ns = _extract_int(row.get("known_at_ns"), _dt_to_ns(ts_dt))
                if (
                    known_ns <= 0
                    or known_ns > as_of_ns
                    or (prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS)
                ):
                    continue
                sym = str(row.get("symbol") or "").strip().upper() or None
                events.append(
                    CatalystEventV1(
                        event_id=str(
                            row.get("event_id") or f"EVT_ALPACA_{sym or 'MKT'}_{known_ns}"
                        ),
                        symbol=sym,
                        sector=str(row.get("sector") or "MARKET").strip().upper(),
                        category=CatalystCategory.NON_MARKET_INCENTIVE,
                        sub_type=str(row.get("sub_type") or "ALPACA_CORP_ACTION").upper(),
                        title=str(
                            row.get("headline") or row.get("title") or "Alpaca Catalyst"
                        ).strip(),
                        scheduled_date_utc=ts_dt,
                        known_at_ns=known_ns,
                        event_window_start_utc=ts_dt,
                        event_window_end_utc=ts_dt + timedelta(hours=8),
                        direction=CatalystDirection(str(row.get("direction") or "NEUTRAL").upper()),
                        impact_score=_decimal_score(_extract_float(row.get("impact_score"), 65.0)),
                        binary_risk_flag=bool(row.get("binary_risk_flag", False)),
                        metadata={"source": "alpaca_offline"},
                        citation=citation,
                    )
                )
            return sorted(events, key=lambda e: (e.scheduled_date_utc, e.known_at_ns, e.event_id))

    if not allow_network:
        return []

    from alpaca.data.historical import NewsClient
    from alpaca.data.requests import NewsRequest

    client = NewsClient()
    req = NewsRequest(symbols=",".join(symbols) if symbols else None, limit=25)
    news_set = client.get_news(req)
    out: list[CatalystEventV1] = []
    for item in getattr(news_set, "news", []) or []:
        created = _parse_utc_dt_strict(getattr(item, "created_at", None))
        if created is None:
            continue
        known_ns = _dt_to_ns(created)
        if known_ns > as_of_ns or (prewall_enforced and known_ns > EFFECTIVE_PREWALL_NS):
            continue
        syms = list(getattr(item, "symbols", []) or [])
        sym = str(syms[0]).upper() if syms else None
        out.append(
            CatalystEventV1(
                event_id=f"EVT_ALPACA_NEWS_{getattr(item, 'id', known_ns)}",
                symbol=sym,
                sector="MARKET",
                category=CatalystCategory.NON_MARKET_INCENTIVE,
                sub_type="ALPACA_NEWS_CATALYST",
                title=str(getattr(item, "headline", "Alpaca News Event")),
                scheduled_date_utc=created,
                known_at_ns=known_ns,
                event_window_start_utc=created,
                event_window_end_utc=created + timedelta(hours=8),
                direction=CatalystDirection.NEUTRAL,
                impact_score=Decimal("60.00"),
                binary_risk_flag=False,
                metadata={"alpaca_news_id": str(getattr(item, "id", ""))},
                citation=citation,
            )
        )
    return sorted(out, key=lambda e: (e.scheduled_date_utc, e.known_at_ns, e.event_id))


def query_catalyst_schedule_duckdb(
    db_path: Path | str,
    sql: str,
    *,
    params: Sequence[Any] = (),
) -> pl.DataFrame:
    """Execute a sqlglot-validated read-only PIT query against catalyst DuckDB store."""
    import duckdb

    audit = validate_pit_duckdb_sql(sql, read_only=True, require_pit_safe=True)
    if not audit.get("ok") or not audit.get("pit_safe"):
        raise ValueError(f"Catalyst DuckDB SQL rejected by sqlglot: {audit.get('violations')}")

    resolved = Path(db_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Catalyst DuckDB store missing at {resolved}")

    con = duckdb.connect(str(resolved), read_only=True)
    try:
        tbl = (
            con.execute(sql, list(params)).to_arrow_table()
            if params
            else con.sql(sql).to_arrow_table()
        )
        df = pl.from_arrow(tbl)
        return df if isinstance(df, pl.DataFrame) else pl.DataFrame()
    finally:
        con.close()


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
) -> CatalystScheduleV1:
    """Load all 6 CatalystCategory feeds offline-first and assemble CatalystScheduleV1."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="load_unified_catalyst_schedule",
    )
    pub_dir = DEFAULT_MARKET_DATA_ROOT / "public-tables"
    all_events: list[CatalystEventV1] = []

    eff_ipo = ipo_events_path if ipo_events_path is not None else (pub_dir / "ipo_events.parquet")
    eff_sec = (
        sec_filings_path if sec_filings_path is not None else (pub_dir / "sec_filings.parquet")
    )
    eff_sym = (
        sec_symbols_path if sec_symbols_path is not None else (pub_dir / "sec_symbols.parquet")
    )
    eff_fda = (
        fda_catalysts_path
        if fda_catalysts_path is not None
        else (pub_dir / "fda_catalysts.parquet")
    )
    eff_inc = (
        incentive_calendar_path
        if incentive_calendar_path is not None
        else (pub_dir / "incentive_calendar.parquet")
    )
    eff_alf = (
        alfred_vintages_path
        if alfred_vintages_path is not None
        else (pub_dir / "alfred_macro_vintages.parquet")
    )

    if eff_ipo.is_file() or eff_sec.is_file():
        all_events.extend(
            load_ipo_schedule(
                ipo_events_path=eff_ipo if eff_ipo.is_file() else None,
                sec_filings_path=eff_sec if eff_sec.is_file() else None,
                sec_symbols_path=eff_sym if eff_sym.is_file() else None,
                as_of_ns=as_of_ns,
                allow_network=allow_network,
                prewall_enforced=prewall_enforced,
            )
        )
    if eff_sec.is_file() and eff_sym.is_file():
        all_events.extend(
            load_sec_catalyst_schedule(
                sec_filings_path=eff_sec,
                sec_symbols_path=eff_sym,
                as_of_ns=as_of_ns,
                allow_network=allow_network,
                prewall_enforced=prewall_enforced,
                lookback_days=sec_lookback_days,
            )
        )
        pead_evs, _ = load_pead_catalyst_schedule(
            sec_filings_path=eff_sec,
            sec_symbols_path=eff_sym,
            ohlcv_path=ohlcv_path,
            as_of_ns=as_of_ns,
            prewall_enforced=prewall_enforced,
        )
        all_events.extend(pead_evs)
    if eff_fda.is_file():
        all_events.extend(
            load_fda_catalyst_schedule(
                fda_catalysts_path=eff_fda,
                as_of_ns=as_of_ns,
                allow_network=allow_network,
                prewall_enforced=prewall_enforced,
            )
        )
    if eff_inc.is_file() or eff_alf.is_file():
        all_events.extend(
            load_macro_incentive_schedule(
                incentive_calendar_path=eff_inc if eff_inc.is_file() else None,
                alfred_vintages_path=eff_alf if eff_alf.is_file() else None,
                as_of_ns=as_of_ns,
                allow_network=allow_network,
                prewall_enforced=prewall_enforced,
            )
        )
    if eff_inc.is_file():
        all_events.extend(
            load_non_market_incentive_schedule(
                incentive_calendar_path=eff_inc,
                as_of_ns=as_of_ns,
                allow_network=allow_network,
                prewall_enforced=prewall_enforced,
            )
        )

    return build_catalyst_schedule(
        events=all_events,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
    )


__all__ = [
    "EP_CATALYST_BASE_SCORES",
    "EP_TYPE_BY_CATALYST",
    "classify_edgar_dilution_and_catalyst_risk",
    "compute_macro_regime_transition_from_parquet",
    "load_alpaca_corporate_incentives",
    "load_fda_catalyst_schedule",
    "load_ipo_schedule",
    "load_macro_incentive_schedule",
    "load_non_market_incentive_schedule",
    "load_pead_catalyst_schedule",
    "load_polymarket_pit_odds",
    "load_sec_catalyst_schedule",
    "load_unified_catalyst_schedule",
    "project_periodic_sec_windows",
    "query_catalyst_schedule_duckdb",
    "score_stockbee_ep_catalyst",
]
