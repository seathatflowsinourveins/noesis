"""Offline point-in-time catalyst and incentive feeds (ADR-0043 L1)."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from zoneinfo import ZoneInfo

import polars as pl
from pydantic import field_validator

from tier0_sota.catalysts import (
    CatalystCategory,
    CatalystDirection,
    CatalystEventV1,
    CatalystScheduleV1,
    CategoryCountsMapping,
    UpstreamCitationV1,
    assert_catalyst_pit_safe,
    build_catalyst_schedule,
    is_allowed_spdx_and_source,
)
from tier0_sota.discovery import (
    DEFAULT_MARKET_DATA_ROOT,
    DISCOVERY_WALL_ISO,
    get_xnys_calendar,
)
from tier0_sota.provenance import PREWALL_FIT_MAX_DATE, PREWALL_FIT_MAX_UTC_NS, PREWALL_MAX_DATE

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


def _load_symbol_lookup(
    sec_symbols_path: Path | None, as_of_ns: int, prewall_enforced: bool
) -> dict[int, dict[str, str]]:
    if sec_symbols_path is None or not sec_symbols_path.is_file():
        return {}
    df = _schedule_rows(pl.scan_parquet(sec_symbols_path), as_of_ns, prewall_enforced).collect()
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

    if ipo_events_path is not None and not ipo_events_path.is_file():
        raise FileNotFoundError(f"Offline IPO events Parquet missing at {ipo_events_path}")
    if sec_filings_path is not None and not sec_filings_path.is_file():
        raise FileNotFoundError(f"Offline SEC filings Parquet missing at {sec_filings_path}")
    if not resolved_ipo.is_file() and not resolved_sec.is_file():
        raise FileNotFoundError(
            f"Offline IPO/SEC Parquet files missing ({resolved_ipo}, {resolved_sec})"
        )

    citation = _citation_for_sec(as_of_dt)
    sym_lookup = _load_symbol_lookup(resolved_sym, as_of_ns, prewall_enforced)
    withdrawn_ciks: set[int] = set()
    withdrawn_symbols: set[str] = set()

    # Pass 1: Read ipo_events.parquet if present to identify withdrawn offerings & IPO metadata
    ipo_rows: list[dict[str, Any]] = []
    if resolved_ipo.is_file():
        ipo_df = _schedule_rows(pl.scan_parquet(resolved_ipo), as_of_ns, prewall_enforced).collect()
        for row in ipo_df.iter_rows(named=True):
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
            _scan_filings(resolved_sec, as_of_ns, prewall_enforced)
            .filter(pl.col("_error").is_null())
            .filter(pl.col("form").is_in(sorted(_IPO_SEC_FORMS)))
            .select("cik", "form", "filed", "_accepted_ns", "known_at_ns")
            .collect()
        )
        for row in sec_df.iter_rows(named=True):
            accepted_ns = int(row["_accepted_ns"])
            acc_dt = _ns_to_utc_dt(accepted_ns)
            known_ns = int(row["known_at_ns"])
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
                    "accepted_ns": accepted_ns,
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
        accepted_ns = int(rec["accepted_ns"])
        acc_dt = _ns_to_utc_dt(accepted_ns)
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
                "accepted": _ns_to_utc_iso_exact(accepted_ns),
            },
            citation=citation,
        )

    return sorted(
        events_by_id.values(),
        key=lambda ev: (ev.scheduled_date_utc, ev.known_at_ns, ev.event_id),
    )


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
            # SEC headers are Eastern wall clocks. Reject DST gaps and folds.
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


def _allowed_day(day: pl.Expr, prewall_enforced: bool) -> pl.Expr:
    before = day <= PREWALL_FIT_MAX_DATE
    return before if prewall_enforced else before | (day > PREWALL_MAX_DATE)


def _allowed_ns(ns: pl.Expr, prewall_enforced: bool) -> pl.Expr:
    # The last sealed New York day ends four hours after the last UTC day.
    end = datetime.combine(
        PREWALL_MAX_DATE + timedelta(days=1), datetime.min.time(), _SEC_EASTERN_TZ
    )
    before = ns <= PREWALL_FIT_MAX_UTC_NS
    return (ns > 0) & (before if prewall_enforced else before | (ns >= _dt_to_ns(end)))


def _known_ns(dtype: pl.DataType) -> pl.Expr:
    if not dtype.is_integer():
        return pl.lit(None, dtype=pl.Int64)
    ns = pl.col("known_at_ns").cast(pl.Int64, strict=False)
    return pl.when(ns.is_between(1, _PL_MAX_UTC_NS)).then(ns)


def _day(column: str, dtype: pl.DataType) -> pl.Expr:
    if dtype == pl.String:
        return pl.col(column).str.strip_chars().str.to_date("%Y-%m-%d", strict=False)
    return pl.col(column).cast(pl.Date, strict=False)


def _schedule_rows(lf: pl.LazyFrame, as_of_ns: int, prewall_enforced: bool) -> pl.LazyFrame:
    """Bound local calendars, symbol tables, vintages and bars before materialization."""
    schema = lf.collect_schema()
    clocks: list[pl.Expr] = []
    if "known_at_ns" in schema:
        clocks.append(_known_ns(schema["known_at_ns"]))
    for name in ("accepted_at_utc", "accepted"):
        if name in schema:
            clocks.append(
                _polars_sec_accepted_utc_expr(
                    schema[name], allow_naive_utc=True, column=name
                ).dt.epoch("ns")
            )
    for ns in clocks:
        lf = lf.filter(_allowed_ns(ns, prewall_enforced) & (ns <= as_of_ns))
    if clocks:
        lf = lf.with_columns(pl.max_horizontal(clocks).alias("known_at_ns"))

    for name in (
        "date",
        "observation_date",
        "vintage_date",
        "filing_date",
        "debut_date",
        "lockup_expiry_date",
    ):
        if name in schema:
            day = _day(name, schema[name])
            allowed = _allowed_day(day, prewall_enforced)
            if isinstance(schema[name], pl.Datetime):
                stamp = _polars_sec_accepted_utc_expr(
                    schema[name], allow_naive_utc=True, column=name
                )
                allowed &= _allowed_ns(stamp.dt.epoch("ns"), prewall_enforced)
            if name in {"date", "observation_date", "vintage_date", "filing_date"}:
                allowed &= day <= _ns_to_utc_dt(as_of_ns).date()
            if name in {"filing_date", "debut_date", "lockup_expiry_date"}:
                allowed |= pl.col(name).is_null() | (pl.col(name).cast(pl.String) == "")
            lf = lf.filter(allowed)
    for name in ("target_date_utc", "scheduled_date_utc"):
        if name in schema:
            ns = _polars_sec_accepted_utc_expr(
                schema[name], allow_naive_utc=True, column=name
            ).dt.epoch("ns")
            if schema[name] in (pl.Date, pl.String):
                # Calendar-only targets have no time zone or intraday precision.
                day = _day(name, schema[name])
                lf = lf.filter(
                    _allowed_ns(ns, prewall_enforced) | _allowed_day(day, prewall_enforced)
                )
            else:
                lf = lf.filter(_allowed_ns(ns, prewall_enforced))
    return lf


def _scan_filings(path: Path, as_of_ns: int, prewall_enforced: bool) -> pl.LazyFrame:
    """Keep only in-scope evidence. Callers aggregate errors or select readable rows."""
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()
    accepted = (
        _polars_sec_accepted_utc_expr(schema["accepted"], allow_naive_utc=True).dt.epoch("ns")
        if "accepted" in schema
        else pl.lit(None, dtype=pl.Int64)
    )
    known = _known_ns(schema["known_at_ns"]) if "known_at_ns" in schema else accepted
    items = pl.col("items") if schema.get("items") == pl.String else pl.lit(None, dtype=pl.String)
    has_items = pl.col("items").is_not_null() if "items" in schema else pl.lit(False)
    lf = lf.with_columns(
        accepted.alias("_accepted_ns"),
        known.alias("_available_ns"),
        pl.col("form").cast(pl.String).str.to_uppercase(),
        items.alias("items"),
        has_items.alias("_has_items"),
    ).filter(pl.col("form").is_in(sorted(_EXPANDED_SEC_FORMS)))
    for name in ("_accepted_ns", "_available_ns"):
        ns = pl.col(name)
        lf = lf.filter(ns.is_null() | (_allowed_ns(ns, prewall_enforced) & (ns <= as_of_ns)))

    broken_time = pl.col("_accepted_ns").is_null() | pl.col("_available_ns").is_null()
    if "filed" in schema:
        if isinstance(schema["filed"], pl.Datetime):
            filed_ts = _polars_sec_accepted_utc_expr(
                schema["filed"], allow_naive_utc=True, column="filed"
            )
            lf = lf.filter(
                pl.col("filed").is_null() | _allowed_ns(filed_ts.dt.epoch("ns"), prewall_enforced)
            )
        filed = _day("filed", schema["filed"])
        lf = lf.filter(
            filed.is_null()
            | (_allowed_day(filed, prewall_enforced) & (filed <= _ns_to_utc_dt(as_of_ns).date()))
        )
        broken_time |= filed.is_null() & (
            pl.col("filed").cast(pl.String).fill_null("").str.strip_chars() != ""
        )
    else:
        lf = lf.with_columns(pl.lit("").alias("filed"))
    valid_items = pl.col("items").str.contains(
        r"^\s*[1-9]\.[0-9]{2}(?:\s*,\s*[1-9]\.[0-9]{2})*\s*$"
    )
    requires_items = pl.col("form").str.starts_with("8-K")
    requires_items |= pl.col("_has_items") & (pl.col("items").str.strip_chars() != "").fill_null(
        True
    )
    broken_items = requires_items & ~valid_items.fill_null(False)
    return lf.with_columns(
        pl.max_horizontal("_accepted_ns", "_available_ns").alias("known_at_ns"),
        pl.when(broken_time)
        .then(pl.lit("time"))
        .when(broken_items)
        .then(pl.lit("items"))
        .alias("_error"),
    )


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
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    min_known_ns = (
        as_of_ns - max(1, int(lookback_days)) * 86_400_000_000_000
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
        raise FileNotFoundError(
            f"Offline SEC Parquet files missing ({resolved_filings}, {resolved_symbols})"
        )

    want_syms = {s.strip().upper() for s in symbols if s.strip()} if symbols else None
    sym_lf = _schedule_rows(pl.scan_parquet(resolved_symbols), as_of_ns, prewall_enforced).select(
        pl.col("cik").cast(pl.Int64),
        pl.col("symbol").cast(pl.String).str.to_uppercase().alias("symbol"),
        pl.col("sic").cast(pl.String).fill_null("0000").alias("sic"),
        pl.col("exchange").cast(pl.String).fill_null("UNKNOWN").alias("exchange"),
    )
    if want_syms is not None:
        sym_lf = sym_lf.filter(pl.col("symbol").is_in(sorted(want_syms)))

    fil_scan = _scan_filings(resolved_filings, as_of_ns, prewall_enforced).filter(
        pl.col("_error").is_null()
    )
    fil_cols = set(fil_scan.collect_schema().names())
    sec_select: list[pl.Expr] = [
        pl.col("cik").cast(pl.Int64),
        pl.col("filed").cast(pl.String).fill_null(""),
        pl.col("_accepted_ns"),
        pl.col("known_at_ns"),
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
    fil_lf = fil_scan.select(sec_select)
    if min_filed_iso is not None:
        fil_lf = fil_lf.filter((pl.col("filed") == "") | (pl.col("filed") >= min_filed_iso))
    if min_known_ns is not None:
        fil_lf = fil_lf.filter(pl.col("_accepted_ns") >= min_known_ns)
    joined = (
        fil_lf.join(sym_lf, on="cik", how="inner")
        .sort(["symbol", "form", "filed", "_accepted_ns", "items"])
        .collect()
    )
    citation = _citation_for_sec(as_of_dt)

    events_by_id: dict[str, CatalystEventV1] = {}
    for row in joined.iter_rows(named=True):
        accepted_ns = int(row["_accepted_ns"])
        known_ns = int(row["known_at_ns"])
        acc_dt = _ns_to_utc_dt(accepted_ns)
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
        items_norm = sorted(set(_SEC_8K_ITEM_CODE_RE.findall(items_raw)))
        suffix_parts: list[str] = []
        if acc_no:
            suffix_parts.append(_slug(acc_no))
        suffix_parts.append(str(accepted_ns))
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
                "accepted": _ns_to_utc_iso_exact(accepted_ns),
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
    as_of_dt = _ns_to_utc_dt(as_of_ns)
    resolved_path = (
        fda_catalysts_path
        if fda_catalysts_path is not None
        else (DEFAULT_MARKET_DATA_ROOT / "public-tables" / "fda_catalysts.parquet")
    )
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Offline FDA catalysts Parquet missing at {resolved_path}")

    df = _schedule_rows(pl.scan_parquet(resolved_path), as_of_ns, prewall_enforced).collect()

    # PIT revision resolution: keep single latest row per event_id with known_at_ns <= as_of_ns
    latest_rows: dict[str, dict[str, Any]] = {}
    for row in df.iter_rows(named=True):
        known_ns = int(row["known_at_ns"])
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
# Feature 6: Macro, Non-Market and PEAD Feeds
# ---------------------------------------------------------------------------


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

    if incentive_calendar_path is not None and not incentive_calendar_path.is_file():
        raise FileNotFoundError(f"Offline incentive calendar missing at {incentive_calendar_path}")
    if alfred_vintages_path is not None and not alfred_vintages_path.is_file():
        raise FileNotFoundError(f"Offline ALFRED vintages missing at {alfred_vintages_path}")

    events_by_id: dict[str, CatalystEventV1] = {}

    if resolved_inc.is_file():
        df = _schedule_rows(pl.scan_parquet(resolved_inc), as_of_ns, prewall_enforced).collect()
        for row in df.iter_rows(named=True):
            cat_str = str(row.get("category") or "").strip().upper()
            if cat_str != CatalystCategory.MACRO_INCENTIVE.value:
                continue
            known_ns = int(row["known_at_ns"])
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
        # Preserve discovery's snapshot ceiling and latest revision per observation.
        wall = min(as_of_d, date.fromisoformat(DISCOVERY_WALL_ISO))
        vintages = pl.scan_parquet(resolved_alfred)
        schema = vintages.collect_schema()
        vint_df = (
            _schedule_rows(vintages, as_of_ns, prewall_enforced)
            .with_columns(
                pl.col("series_id").cast(pl.String).str.to_uppercase(),
                _day("vintage_date", schema["vintage_date"]).alias("vintage_date"),
                _day("observation_date", schema["observation_date"]).alias("observation_date"),
                pl.col("value").cast(pl.Float64),
            )
            .filter(pl.col("vintage_date") <= wall, pl.col("observation_date") <= wall)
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
        raise FileNotFoundError(f"Offline incentive calendar Parquet missing at {resolved_inc}")

    df = _schedule_rows(pl.scan_parquet(resolved_inc), as_of_ns, prewall_enforced).collect()
    events: list[CatalystEventV1] = []
    for row in df.iter_rows(named=True):
        cat_str = str(row.get("category") or "").strip().upper()
        if cat_str != CatalystCategory.NON_MARKET_INCENTIVE.value:
            continue
        known_ns = int(row["known_at_ns"])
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

    bars = ohlcv_df.lazy() if ohlcv_df is not None else None
    if bars is None and ohlcv_path is not None and ohlcv_path.is_file():
        bars = pl.scan_parquet(ohlcv_path)
    bars_frame = (
        _schedule_rows(bars, as_of_ns, prewall_enforced).collect() if bars is not None else None
    )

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


class FeedSchedule(CatalystScheduleV1):
    """Report each unreadable source filing once, including when no event is eligible.

    metadata["unreadable_time_count"] covers filing, acceptance and knowledge clocks.
    metadata["unreadable_items_count"] covers bad items on otherwise readable filings.
    """

    metadata: CategoryCountsMapping

    @field_validator("metadata")
    @classmethod
    def _freeze_counts(cls, counts: Mapping[str, int]) -> Mapping[str, int]:
        return MappingProxyType(dict(counts))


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
                prewall_enforced=prewall_enforced,
            )
        )
    if eff_sec.is_file() and eff_sym.is_file():
        all_events.extend(
            load_sec_catalyst_schedule(
                sec_filings_path=eff_sec,
                sec_symbols_path=eff_sym,
                as_of_ns=as_of_ns,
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
                prewall_enforced=prewall_enforced,
            )
        )
    if eff_inc.is_file() or eff_alf.is_file():
        all_events.extend(
            load_macro_incentive_schedule(
                incentive_calendar_path=eff_inc if eff_inc.is_file() else None,
                alfred_vintages_path=eff_alf if eff_alf.is_file() else None,
                as_of_ns=as_of_ns,
                prewall_enforced=prewall_enforced,
            )
        )
    if eff_inc.is_file():
        all_events.extend(
            load_non_market_incentive_schedule(
                incentive_calendar_path=eff_inc,
                as_of_ns=as_of_ns,
                prewall_enforced=prewall_enforced,
            )
        )

    # Count each source filing once, independent of IPO, SEC and PEAD fan-out.
    counts = {"unreadable_time_count": 0, "unreadable_items_count": 0}
    if eff_sec.is_file():
        counts = (
            _scan_filings(eff_sec, as_of_ns, prewall_enforced)
            .select(
                unreadable_time_count=(pl.col("_error") == "time").sum(),
                unreadable_items_count=(pl.col("_error") == "items").sum(),
            )
            .collect()
            .row(0, named=True)
        )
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
    "load_fda_catalyst_schedule",
    "load_ipo_schedule",
    "load_macro_incentive_schedule",
    "load_non_market_incentive_schedule",
    "load_pead_catalyst_schedule",
    "load_sec_catalyst_schedule",
    "load_unified_catalyst_schedule",
    "score_stockbee_ep_catalyst",
]
