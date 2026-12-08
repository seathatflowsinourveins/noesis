"""Point-in-Time (PIT) & Sealed Holdout Firewall (Item #111 / Glasserman & Lin).

Strictly off the execution hot path. Pure-stdlib fail-closed enforcement:
- Historical FIT window admits dates <= 2026-10-01 (and aware instants <= 2026-10-01 20:00:00 ET).
- Sealed holdout window 2026-10-02..2026-10-15 is unconditionally forbidden even when
  `allow_postwall_live=True`.
- Preserves sub-microsecond remainder precision on aware timestamps, scans nested mappings and
  free text for embedded dates/timestamps, and deterministically anonymizes tickers/dates.
"""

from __future__ import annotations

import email.utils
import hashlib
import re
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo


class SealedHoldoutViolationError(ValueError):
    """Raised on any sealed holdout date (2026-10-02..2026-10-15) or disallowed post-FIT date."""


PreWallViolationError = SealedHoldoutViolationError

_NY_TZ: ZoneInfo = ZoneInfo("America/New_York")
FIT_END_DATE: date = date(2026, 10, 1)
SEALED_HOLDOUT_START_DATE: date = date(2026, 10, 2)
SEALED_HOLDOUT_END_DATE: date = date(2026, 10, 15)
FIT_END_CUTOFF_NY: datetime = datetime(2026, 10, 1, 20, 0, 0, tzinfo=_NY_TZ)
POSTWALL_START_NY: datetime = datetime(2026, 10, 16, 0, 0, 0, tzinfo=_NY_TZ)

TRUSTED_PIT_POLICY_DECLARATION: str = (
    "TRUSTED PIT/HOLDOUT POLICY DECLARATION (SYSTEM-GENERATED, READ-ONLY): "
    f"FIT <= {FIT_END_DATE.isoformat()}; "
    f"SEALED HOLDOUT {SEALED_HOLDOUT_START_DATE.isoformat()}.."
    f"{SEALED_HOLDOUT_END_DATE.isoformat()} (UNCONDITIONALLY FORBIDDEN); "
    f"PRE-WALL CUTOFF <= {SEALED_HOLDOUT_END_DATE.isoformat()}."
)

_POLICY_CUTOFF_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "prewall_cutoff_iso",
        "prewall_cutoff",
        "prewall_cutoff_date",
        "policy_cutoff_iso",
        "policy_cutoff_date",
    }
)
_POLICY_CUTOFF_METADATA_VALUES: frozenset[str] = frozenset(
    {
        SEALED_HOLDOUT_END_DATE.isoformat(),
        f"<= {SEALED_HOLDOUT_END_DATE.isoformat()}",
        f"<={SEALED_HOLDOUT_END_DATE.isoformat()}",
        FIT_END_DATE.isoformat(),
        f"<= {FIT_END_DATE.isoformat()}",
        f"<={FIT_END_DATE.isoformat()}",
    }
)

PitTextAnonymizer = Callable[[str, str, date], str]

_ISO8601_TIMESTAMP_RE = re.compile(
    r"(?:"
    r"(?<![0-9])\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?"
    r"(?:[Zz]|[+-]\d{2}(?::?\d{2}(?::?\d{2}(?:[.,]\d+)?)?)?)?(?![0-9])"
    r"|"
    r"(?<![0-9A-Za-z])\d{8}[Tt]\d{4}(?:\d{2}(?:[.,]\d+)?)?"
    r"(?:[Zz]|[+-]\d{2}(?::?\d{2}(?::?\d{2}(?:[.,]\d+)?)?)?)?(?![0-9A-Za-z])"
    r")"
)
_ISO_TIME_FRAC_RE = re.compile(r"(?:[Tt ]\d{2}:\d{2}:\d{2}|[Tt]\d{6})[.,](\d+)(?:[Zz]|[+-]|$)")
_ISO_FRAC_OFFSET_RE = re.compile(r"[+-]\d{2}:?\d{2}:?\d{2}[.,]\d+$")
_RFC2822_TIMESTAMP_RE = re.compile(
    r"(?<![0-9A-Za-z])"
    r"(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+)?"
    r"\d{1,2}\s+"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+"
    r"\d{4}\s+"
    r"\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?\s+"
    r"(?:GMT|UTC|UT|Z|AST|ADT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|[+-]\d{4})"
    r"(?![0-9A-Za-z])",
    re.IGNORECASE,
)
_RFC2822_NUM_TZ_RE = re.compile(r"([+-])(\d{2})(\d{2})\s*$")
_RFC2822_FRAC_RE = re.compile(r"(\d{1,2}:\d{2}:\d{2})[.,](\d+)(?=\s)")
_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME_RE = re.compile(
    r"^(?:"
    r"\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?"
    r"(?:[Zz]|[+-]\d{2}(?::?\d{2}(?::?\d{2}(?:[.,]\d+)?)?)?)?"
    r"|"
    r"\d{8}[Tt]\d{4}(?:\d{2}(?:[.,]\d+)?)?"
    r"(?:[Zz]|[+-]\d{2}(?::?\d{2}(?::?\d{2}(?:[.,]\d+)?)?)?)?"
    r")$"
)
_TEXT_ISO_DATE_RE = re.compile(
    r"(?<![0-9])(?:19|20)\d{2}([-/_])(?:0?[1-9]|1[0-2])\1(?:0?[1-9]|[12]\d|3[01])(?![0-9])"
)
_TEXT_COMPACT_ISO_DATE_RE = re.compile(
    r"(?<![0-9])(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?![0-9])"
)
_TEXT_US_DATE_RE = re.compile(
    r"(?<![0-9])(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}(?![0-9])"
)
_TEXT_MONTH_DATE_RE = re.compile(
    r"(?<![A-Za-z])(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?(?:\s+|_)\d{1,2}(?:st|nd|rd|th)?,?(?:\s+|_)(?:19|20)\d{2}(?![0-9])",
    re.IGNORECASE,
)
_TEXT_DMY_MONTH_DATE_RE = re.compile(
    r"(?<![0-9])\d{1,2}(?:st|nd|rd|th)?(?:\s+|_)"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?,?(?:\s+|_)(?:19|20)\d{2}(?![0-9])",
    re.IGNORECASE,
)
_TEXT_HYPHEN_DMY_MONTH_DATE_RE = re.compile(
    r"(?<![^\W_])(\d{1,2})-"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)-"
    r"((?:19|20)\d{2})(?![0-9])",
    re.IGNORECASE,
)
_TEXT_DOT_US_DATE_RE = re.compile(
    r"(?<![^\W_]|\.)(0?[1-9]|1[0-2])\.(0?[1-9]|[12]\d|3[01])\.((?:19|20)\d{2})"
    r"(?![0-9]|\.[0-9])"
)
_TEXT_US_SHORT_YEAR_DATE_RE = re.compile(
    r"(?<![^\W_]|/)(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(\d{2})"
    r"(?![0-9A-Za-z]|/|%|"
    r"[-\u2010\u2011](?:days?|weeks?|months?|years?)(?![-\u2010\u2011]end|[^\W_]))",
    re.IGNORECASE,
)
_TEXT_COMPACT_14DIGIT_DT_RE = re.compile(
    r"(?<![0-9])((?:19|20)\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])"
    r"([01]\d|2[0-3])([0-5]\d)([0-5]\d)(?![0-9])"
)
_TEXT_FISCAL_YEAR_RE = re.compile(
    r"\b(?:Q[1-4]\s*(?:19|20)\d{2}|FY\s*(?:19|20)\d{2}|(?:19|20)\d{2}\s*Q[1-4])\b",
    re.IGNORECASE,
)
_TEXT_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

_MONTH_NAME_TO_NUM: Mapping[str, int] = MappingProxyType(
    {
        "jan": 1,
        "january": 1,
        "feb": 2,
        "february": 2,
        "mar": 3,
        "march": 3,
        "apr": 4,
        "april": 4,
        "may": 5,
        "jun": 6,
        "june": 6,
        "jul": 7,
        "july": 7,
        "aug": 8,
        "august": 8,
        "sep": 9,
        "sept": 9,
        "september": 9,
        "oct": 10,
        "october": 10,
        "nov": 11,
        "november": 11,
        "dec": 12,
        "december": 12,
    }
)

_CUTOFF_TZ_MAP: Mapping[str, timezone | ZoneInfo] = MappingProxyType(
    {
        "america/new_york": _NY_TZ,
        "et": _NY_TZ,
        "eastern time": _NY_TZ,
        "eastern daylight time": timezone(timedelta(hours=-4)),
        "eastern standard time": timezone(timedelta(hours=-5)),
        "new york city time": _NY_TZ,
        "new york time": _NY_TZ,
        "edt": timezone(timedelta(hours=-4)),
        "est": timezone(timedelta(hours=-5)),
        "central time": ZoneInfo("America/Chicago"),
        "cdt": timezone(timedelta(hours=-5)),
        "cst": timezone(timedelta(hours=-6)),
        "mountain time": ZoneInfo("America/Denver"),
        "mdt": timezone(timedelta(hours=-6)),
        "mst": timezone(timedelta(hours=-7)),
        "pacific time": ZoneInfo("America/Los_Angeles"),
        "pdt": timezone(timedelta(hours=-7)),
        "pst": timezone(timedelta(hours=-8)),
        "atlantic time": ZoneInfo("America/Halifax"),
        "adt": timezone(timedelta(hours=-3)),
        "ast": timezone(timedelta(hours=-4)),
        "utc": UTC,
        "gmt": UTC,
        "ut": UTC,
        "z": UTC,
    }
)
_CUTOFF_NAMED_TZ_ALT = (
    r"America/New_York|New\s+York\s+City\s+time|New\s+York\s+time|"
    r"Eastern\s+Daylight\s+Time|Eastern\s+Standard\s+Time|Eastern\s+Time|"
    r"Central\s+Time|Mountain\s+Time|Pacific\s+Time|Atlantic\s+Time|"
    r"UTC|GMT|EDT|EST|CDT|CST|MDT|MST|PDT|PST|ADT|AST|UT|ET|Z"
)
_CUTOFF_TRAILING_NUM_OFFSET_RE = re.compile(
    r"(?:,[^\S\r\n]+|[^\S\r\n]+)"
    r"(?:\(\s*([+-])(\d{2}):?(\d{2})\s*\)|([+-])(\d{2}):?(\d{2})(?![0-9A-Za-z]))"
)
_CUTOFF_TRAILING_NAMED_TZ_RE = re.compile(
    rf"(?:,[^\S\r\n]+|[^\S\r\n]+)"
    rf"(?:\(\s*(?P<pz>{_CUTOFF_NAMED_TZ_ALT})\s*\)|"
    rf"(?P<z>{_CUTOFF_NAMED_TZ_ALT})(?![0-9A-Za-z_]))",
    re.IGNORECASE,
)
_CUTOFF_FOLLOWING_CLOCK_RE = re.compile(
    r"(?:,?[^\S\r\n]+(?:at[^\S\r\n]+)?|[^\S\r\n]*\(\s*(?:(?:<=|>=|<|>|≤|≥)\s*)?)"
    r"(?:"
    r"(?P<h12>1[0-2]|0?[1-9]):(?P<m12>[0-5]\d)"
    r"(?::(?P<s12>[0-5]\d)(?:[.,](?P<f12>\d+))?)?"
    r"[^\S\r\n]*(?P<ampm>a\.?m\.?|p\.?m\.?)(?![A-Za-z0-9])"
    r"|"
    r"(?P<h24>[01]?\d|2[0-3]):(?P<m24>[0-5]\d)"
    r"(?::(?P<s24>[0-5]\d)(?:[.,](?P<f24>\d+))?)?(?![0-9]|[:.][0-9])"
    r")",
    re.IGNORECASE,
)


def _validate_strict_bool(value: Any, *, name: str) -> bool:
    if type(value) is not bool:
        raise SealedHoldoutViolationError(
            f"{name} must be a strict bool, got {type(value).__name__}"
        )
    return value


def _parse_short_year(yy: int) -> int:
    return 2000 + yy if yy < 70 else 1900 + yy


def _parse_trailing_tz(text: str, pos: int) -> timezone | ZoneInfo | None:
    if pos >= len(text):
        return None
    if m := _CUTOFF_TRAILING_NUM_OFFSET_RE.match(text, pos):
        sign = m.group(1) or m.group(4)
        hh = int(m.group(2) or m.group(5))
        mm = int(m.group(3) or m.group(6))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            delta = timedelta(hours=hh, minutes=mm)
            return timezone(delta if sign == "+" else -delta)
        return None
    if m := _CUTOFF_TRAILING_NAMED_TZ_RE.match(text, pos):
        raw_zone = m.group("pz") or m.group("z")
        return _CUTOFF_TZ_MAP.get(" ".join(raw_zone.lower().split()))
    return None


def _extract_clock_fields(m: re.Match[str]) -> tuple[int, int, int, int, bool]:
    if m.group("h12") is not None:
        hour = int(m.group("h12"))
        minute = int(m.group("m12"))
        second = int(m.group("s12")) if m.group("s12") is not None else 0
        frac = m.group("f12")
        ampm = m.group("ampm").lower().replace(".", "")
        if ampm == "am":
            hour = 0 if hour == 12 else hour
        elif hour != 12:
            hour += 12
    else:
        hour = int(m.group("h24"))
        minute = int(m.group("m24"))
        second = int(m.group("s24")) if m.group("s24") is not None else 0
        frac = m.group("f24")
    microsecond = 0
    has_sub_us = False
    if frac:
        microsecond = int(frac[:6].ljust(6, "0"))
        has_sub_us = len(frac) > 6 and bool(frac[6:].strip("0"))
    return hour, minute, second, microsecond, has_sub_us


def _parse_iso_datetime_exact(tok: str, *, context: str) -> tuple[datetime, bool]:
    if _ISO_FRAC_OFFSET_RE.search(tok):
        raise SealedHoldoutViolationError(
            f"Unrepresentable fractional timezone offset in ISO-8601 timestamp {tok!r} ({context})"
        )
    iso_norm = tok[:-1] + "+00:00" if tok[-1] in {"Z", "z"} else tok
    try:
        dt = datetime.fromisoformat(iso_norm)
    except ValueError as exc:
        raise SealedHoldoutViolationError(
            f"Unparseable ISO-8601 timestamp {tok!r} detected in {context}"
        ) from exc
    frac_match = _ISO_TIME_FRAC_RE.search(tok)
    has_sub_us = False
    if frac_match is not None:
        frac_digits = frac_match.group(1)
        has_sub_us = len(frac_digits) > 6 and bool(frac_digits[6:].strip("0"))
    return dt, has_sub_us


def _parse_rfc2822_datetime(tok: str, *, context: str) -> tuple[datetime, bool]:
    num_tz = _RFC2822_NUM_TZ_RE.search(tok)
    is_minus_zero = False
    if num_tz is not None:
        tz_hh, tz_mm = int(num_tz.group(2)), int(num_tz.group(3))
        if not (0 <= tz_hh <= 23 and 0 <= tz_mm <= 59):
            raise SealedHoldoutViolationError(
                f"Invalid RFC-2822 timezone offset in timestamp {tok!r} ({context})"
            )
        is_minus_zero = num_tz.group(1) == "-" and tz_hh == 0 and tz_mm == 0

    microsecond = 0
    has_sub_us = False
    tok_whole = tok
    if frac_match := _RFC2822_FRAC_RE.search(tok):
        frac_digits = frac_match.group(2)
        microsecond = int(frac_digits[:6].ljust(6, "0"))
        has_sub_us = len(frac_digits) > 6 and bool(frac_digits[6:].strip("0"))
        tok_whole = tok[: frac_match.start()] + frac_match.group(1) + tok[frac_match.end() :]

    try:
        dt = email.utils.parsedate_to_datetime(tok_whole)
    except (ValueError, TypeError, IndexError, OverflowError) as exc:
        raise SealedHoldoutViolationError(
            f"Unparseable RFC-2822 timestamp {tok!r} detected in {context}"
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        if is_minus_zero:
            dt = dt.replace(tzinfo=UTC)
        else:
            raise SealedHoldoutViolationError(
                f"Ambiguous naive RFC-2822 timestamp {tok!r} detected in {context}"
            )
    if microsecond:
        dt = dt.replace(microsecond=microsecond)
    return dt, has_sub_us


def _assert_pit_aware_instant_seal(
    aware_dt: datetime,
    *,
    has_sub_us_remainder: bool,
    allow_postwall_live: bool,
) -> date:
    aware_ny = aware_dt.astimezone(_NY_TZ)
    instant_key = (aware_ny, 1 if has_sub_us_remainder else 0)
    fit_cutoff_key = (FIT_END_CUTOFF_NY, 0)
    postwall_start_key = (POSTWALL_START_NY, 0)
    suffix = "+sub_us" if has_sub_us_remainder else ""
    if fit_cutoff_key < instant_key < postwall_start_key:
        raise SealedHoldoutViolationError(
            f"Refusing sealed holdout instant {aware_ny.isoformat()}{suffix} inside sealed window "
            f"({FIT_END_CUTOFF_NY.isoformat()} .. {POSTWALL_START_NY.isoformat()}) "
            "(Item #111 holdout seal)"
        )
    if not allow_postwall_live and instant_key > fit_cutoff_key:
        raise SealedHoldoutViolationError(
            f"Historical FIT scoring admits only instants <= {FIT_END_CUTOFF_NY.isoformat()}; "
            f"refusing {aware_ny.isoformat()}{suffix} "
            "(set allow_postwall_live=True only for post-wall live OOS)"
        )
    return aware_ny.date()


def _parse_pit_temporal(raw_date: date | datetime | str) -> tuple[date, datetime | None, bool]:
    if isinstance(raw_date, bool) or raw_date is None:
        raise SealedHoldoutViolationError(f"Invalid PIT date value: {raw_date!r}")
    if isinstance(raw_date, datetime):
        if raw_date.tzinfo is None or raw_date.utcoffset() is None:
            raise SealedHoldoutViolationError(
                "Ambiguous naive PIT datetime without timezone offset is forbidden"
            )
        dt_ny = raw_date.astimezone(_NY_TZ)
        return dt_ny.date(), dt_ny, False
    if isinstance(raw_date, date):
        return raw_date, None, False
    if not isinstance(raw_date, str):
        raise SealedHoldoutViolationError(
            f"PIT date must be date, datetime, or ISO str, got {type(raw_date).__name__}"
        )
    cleaned = str.__str__(raw_date).strip()
    if not cleaned:
        raise SealedHoldoutViolationError("PIT date string must be non-empty")
    if _ISO_DATE_ONLY_RE.fullmatch(cleaned):
        try:
            return date.fromisoformat(cleaned), None, False
        except ValueError as exc:
            raise SealedHoldoutViolationError(
                f"Unparseable calendar PIT date: {raw_date!r}"
            ) from exc
    if _ISO_DATETIME_RE.fullmatch(cleaned):
        dt, has_sub_us = _parse_iso_datetime_exact(cleaned, context="PIT filing_date")
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise SealedHoldoutViolationError(
                f"Ambiguous naive PIT datetime without timezone offset is forbidden: {raw_date!r}"
            )
        dt_ny = dt.astimezone(_NY_TZ)
        return dt_ny.date(), dt_ny, has_sub_us
    raise SealedHoldoutViolationError(
        f"Unparseable PIT date format (expected YYYY-MM-DD or aware ISO-8601): {raw_date!r}"
    )


def parse_pit_filing_date(raw_date: date | datetime | str) -> date:
    """Strictly parse a PIT filing date; fail closed on naive/ambiguous, bool, or invalid inputs."""
    civil_date, _, _ = _parse_pit_temporal(raw_date)
    return civil_date


def assert_pit_holdout_seal(
    filing_date: date | datetime | str,
    *,
    allow_postwall_live: bool = False,
) -> date:
    """Enforce Item #111 PIT & Holdout Seal using aware America/New_York instant cutoffs."""
    _validate_strict_bool(allow_postwall_live, name="allow_postwall_live")
    civil_date, aware_ny, has_sub_us = _parse_pit_temporal(filing_date)
    if aware_ny is not None:
        return _assert_pit_aware_instant_seal(
            aware_ny,
            has_sub_us_remainder=has_sub_us,
            allow_postwall_live=allow_postwall_live,
        )
    if SEALED_HOLDOUT_START_DATE <= civil_date <= SEALED_HOLDOUT_END_DATE:
        raise SealedHoldoutViolationError(
            f"Refusing sealed holdout date {civil_date.isoformat()} inside sealed window "
            f"{SEALED_HOLDOUT_START_DATE.isoformat()}..{SEALED_HOLDOUT_END_DATE.isoformat()} "
            "(Item #111 holdout seal)"
        )
    if not allow_postwall_live and civil_date > FIT_END_DATE:
        raise SealedHoldoutViolationError(
            f"Historical FIT scoring admits only dates <= {FIT_END_DATE.isoformat()}; "
            f"refusing {civil_date.isoformat()} "
            "(set allow_postwall_live=True only for post-wall live OOS)"
        )
    return civil_date


def _check_cutoff_clock(text: str, end: int, *, allow_postwall_live: bool) -> None:
    if fm := _CUTOFF_FOLLOWING_CLOCK_RE.match(text, end):
        hh, mm, ss, us, sub_us = _extract_clock_fields(fm)
        tz = _parse_trailing_tz(text, fm.end()) or _NY_TZ
        dt = datetime(FIT_END_DATE.year, FIT_END_DATE.month, FIT_END_DATE.day, hh, mm, ss, us, tz)
        _assert_pit_aware_instant_seal(
            dt, has_sub_us_remainder=sub_us, allow_postwall_live=allow_postwall_live
        )


def _iter_dates_in_text(text: str) -> list[tuple[date, int, int, str]]:
    found: list[tuple[date, int, int, str]] = []
    for m in _TEXT_ISO_DATE_RE.finditer(text):
        parts = re.split(r"[-/_]", m.group(0))
        try:
            found.append(
                (date(int(parts[0]), int(parts[1]), int(parts[2])), m.start(), m.end(), m.group(0))
            )
        except ValueError:
            continue
    for m in _TEXT_COMPACT_ISO_DATE_RE.finditer(text):
        if m.start() >= 7 and text[m.start() - 7 : m.start()] == "ISSUER_":
            continue
        raw = m.group(0)
        try:
            found.append(
                (date(int(raw[0:4]), int(raw[4:6]), int(raw[6:8])), m.start(), m.end(), raw)
            )
        except ValueError:
            continue
    for m in _TEXT_US_DATE_RE.finditer(text):
        parts = m.group(0).split("/")
        try:
            found.append(
                (date(int(parts[2]), int(parts[0]), int(parts[1])), m.start(), m.end(), m.group(0))
            )
        except ValueError:
            continue
    for m in _TEXT_MONTH_DATE_RE.finditer(text):
        tokens = [t for t in re.split(r"[\s_]+", re.sub(r"[.,]", "", m.group(0))) if t]
        if len(tokens) == 3:
            month_num = _MONTH_NAME_TO_NUM.get(tokens[0].lower())
            day_str = re.sub(r"(?:st|nd|rd|th)$", "", tokens[1], flags=re.IGNORECASE)
            if month_num is not None and day_str.isdigit() and tokens[2].isdigit():
                try:
                    found.append(
                        (
                            date(int(tokens[2]), month_num, int(day_str)),
                            m.start(),
                            m.end(),
                            m.group(0),
                        )
                    )
                except ValueError:
                    continue
    for m in _TEXT_DMY_MONTH_DATE_RE.finditer(text):
        tokens = [t for t in re.split(r"[\s_]+", re.sub(r"[.,]", "", m.group(0))) if t]
        if len(tokens) == 3:
            day_str = re.sub(r"(?:st|nd|rd|th)$", "", tokens[0], flags=re.IGNORECASE)
            month_num = _MONTH_NAME_TO_NUM.get(tokens[1].lower())
            if month_num is not None and day_str.isdigit() and tokens[2].isdigit():
                try:
                    found.append(
                        (
                            date(int(tokens[2]), month_num, int(day_str)),
                            m.start(),
                            m.end(),
                            m.group(0),
                        )
                    )
                except ValueError:
                    continue
    for m in _TEXT_HYPHEN_DMY_MONTH_DATE_RE.finditer(text):
        month_num = _MONTH_NAME_TO_NUM.get(m.group(2).lower())
        if month_num is not None:
            try:
                found.append(
                    (
                        date(int(m.group(3)), month_num, int(m.group(1))),
                        m.start(),
                        m.end(),
                        m.group(0),
                    )
                )
            except ValueError:
                continue
    for m in _TEXT_DOT_US_DATE_RE.finditer(text):
        try:
            found.append(
                (
                    date(int(m.group(3)), int(m.group(1)), int(m.group(2))),
                    m.start(),
                    m.end(),
                    m.group(0),
                )
            )
        except ValueError:
            continue
    for m in _TEXT_US_SHORT_YEAR_DATE_RE.finditer(text):
        try:
            found.append(
                (
                    date(_parse_short_year(int(m.group(3))), int(m.group(1)), int(m.group(2))),
                    m.start(),
                    m.end(),
                    m.group(0),
                )
            )
        except ValueError:
            continue
    return found


def _find_recognized_date_in_text(
    text: str,
    target_dates: frozenset[date] | set[date],
) -> str | None:
    if not text or not target_dates:
        return None
    for d, _start, _end, spelling in _iter_dates_in_text(text):
        if d in target_dates:
            return spelling
    return None


def _check_text_for_sealed_dates(
    text: str,
    *,
    allow_postwall_live: bool,
    allow_policy_cutoff_mentions: bool,
    context: str,
) -> None:
    plain = str.__str__(text)
    scan_text = (
        plain.replace(TRUSTED_PIT_POLICY_DECLARATION, " ")
        if allow_policy_cutoff_mentions
        else plain
    )

    def _check_and_mask_iso_dt(match: re.Match[str]) -> str:
        tok = match.group(0)
        dt, has_sub_us = _parse_iso_datetime_exact(tok, context=context)
        if dt.tzinfo is not None and dt.utcoffset() is not None:
            _assert_pit_aware_instant_seal(
                dt, has_sub_us_remainder=has_sub_us, allow_postwall_live=allow_postwall_live
            )
            return " " * len(tok)
        assert_pit_holdout_seal(dt.date(), allow_postwall_live=allow_postwall_live)
        if dt.date() == FIT_END_DATE:
            tz = _parse_trailing_tz(match.string, match.end()) or _NY_TZ
            _assert_pit_aware_instant_seal(
                dt.replace(tzinfo=tz),
                has_sub_us_remainder=has_sub_us,
                allow_postwall_live=allow_postwall_live,
            )
        return " " * len(tok)

    scan_text = _ISO8601_TIMESTAMP_RE.sub(_check_and_mask_iso_dt, scan_text)

    for m in _RFC2822_TIMESTAMP_RE.finditer(scan_text):
        dt, has_sub_us = _parse_rfc2822_datetime(m.group(0), context=context)
        _assert_pit_aware_instant_seal(
            dt, has_sub_us_remainder=has_sub_us, allow_postwall_live=allow_postwall_live
        )

    for m in _TEXT_COMPACT_14DIGIT_DT_RE.finditer(scan_text):
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6))
        except ValueError:
            continue
        assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
        if d == FIT_END_DATE:
            tz = _parse_trailing_tz(scan_text, m.end()) or _NY_TZ
            _assert_pit_aware_instant_seal(
                datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=tz),
                has_sub_us_remainder=False,
                allow_postwall_live=allow_postwall_live,
            )

    for d, _start, end, _spelling in _iter_dates_in_text(scan_text):
        assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
        if d == FIT_END_DATE:
            _check_cutoff_clock(scan_text, end, allow_postwall_live=allow_postwall_live)


def assert_no_sealed_holdout_evidence(
    value: Any,
    *,
    allow_postwall_live: bool = False,
    allow_policy_cutoff_mentions: bool = False,
    context: str = "payload",
) -> None:
    """Recursively scan nested structures & text for sealed holdout or disallowed post-FIT dates."""
    _validate_strict_bool(allow_postwall_live, name="allow_postwall_live")
    _validate_strict_bool(allow_policy_cutoff_mentions, name="allow_policy_cutoff_mentions")
    if value is None or isinstance(value, (bool, int, float, Decimal)):
        return
    if isinstance(value, (datetime, date)):
        assert_pit_holdout_seal(value, allow_postwall_live=allow_postwall_live)
        return
    if isinstance(value, str):
        _check_text_for_sealed_dates(
            value,
            allow_postwall_live=allow_postwall_live,
            allow_policy_cutoff_mentions=allow_policy_cutoff_mentions,
            context=context,
        )
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            assert_no_sealed_holdout_evidence(
                k,
                allow_postwall_live=allow_postwall_live,
                allow_policy_cutoff_mentions=allow_policy_cutoff_mentions,
                context=f"{context}.key",
            )
            if (
                allow_policy_cutoff_mentions
                and isinstance(k, str)
                and k in _POLICY_CUTOFF_METADATA_KEYS
                and isinstance(v, str)
                and str.__str__(v).strip() in _POLICY_CUTOFF_METADATA_VALUES
            ):
                continue
            assert_no_sealed_holdout_evidence(
                v,
                allow_postwall_live=allow_postwall_live,
                allow_policy_cutoff_mentions=allow_policy_cutoff_mentions,
                context=f"{context}.{k}",
            )
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for idx, elem in enumerate(value):
            assert_no_sealed_holdout_evidence(
                elem,
                allow_postwall_live=allow_postwall_live,
                allow_policy_cutoff_mentions=allow_policy_cutoff_mentions,
                context=f"{context}[{idx}]",
            )
        return
    raise SealedHoldoutViolationError(
        f"Unsupported provenance type {type(value).__name__} in {context}; refusing unverified data"
    )


def derive_issuer_alias(ticker: str, *, salt: str = "tier0-pit-anon-v1") -> str:
    """Return deterministic opaque issuer alias (ISSUER_<8-hex>) for ticker anonymization."""
    norm = ticker.strip().upper()
    if not norm:
        raise ValueError("ticker must be a non-empty string")
    digest = hashlib.sha256(f"{salt}:{norm}".encode()).hexdigest()[:8].upper()
    return f"ISSUER_{digest}"


def anonymize_pit_text(
    text: str,
    *,
    ticker: str,
    filing_date: date,
    company_name: str | None = None,
    cik: str | None = None,
    salt: str = "tier0-pit-anon-v1",
    anonymizer_hook: PitTextAnonymizer | None = None,
) -> tuple[str, str]:
    """Deterministically anonymize ticker, company name, CIK, and dates for FIT scoring."""
    if not isinstance(text, str):
        raise SealedHoldoutViolationError(f"PIT text must be str, got {type(text).__name__}")
    assert_pit_holdout_seal(filing_date, allow_postwall_live=False)
    assert_no_sealed_holdout_evidence(
        text, allow_postwall_live=False, context="anonymize_pit_text source"
    )
    alias = derive_issuer_alias(ticker, salt=salt)
    out = anonymizer_hook(text, ticker, filing_date) if anonymizer_hook is not None else text
    assert_no_sealed_holdout_evidence(
        out, allow_postwall_live=False, context="anonymize_pit_text hook output"
    )

    ticker_norm = ticker.strip().upper()
    out = re.sub(rf"(?i)\${re.escape(ticker_norm)}\b", alias, out)
    out = re.sub(rf"(?i)\b{re.escape(ticker_norm)}\b", alias, out)
    if company_name and company_name.strip():
        out = re.sub(rf"(?i)\b{re.escape(company_name.strip())}\b", alias, out)
    if cik and cik.strip():
        cik_stripped = cik.strip().lstrip("0") or cik.strip()
        out = re.sub(rf"\b0*{re.escape(cik_stripped)}\b", "[CIK_REDACTED]", out)

    out = _ISO8601_TIMESTAMP_RE.sub("[TIMESTAMP_REDACTED]", out)
    out = _RFC2822_TIMESTAMP_RE.sub("[TIMESTAMP_REDACTED]", out)
    out = _TEXT_ISO_DATE_RE.sub("[DATE_REDACTED]", out)

    def _redact_compact(match: re.Match[str]) -> str:
        raw = match.group(0)
        if match.start() >= 7 and out[match.start() - 7 : match.start()] == "ISSUER_":
            return raw
        try:
            date(int(raw[0:4]), int(raw[4:6]), int(raw[6:8]))
        except ValueError:
            return raw
        return "[DATE_REDACTED]"

    out = _TEXT_COMPACT_ISO_DATE_RE.sub(_redact_compact, out)
    out = _TEXT_US_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_MONTH_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_DMY_MONTH_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_HYPHEN_DMY_MONTH_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_DOT_US_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_US_SHORT_YEAR_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_FISCAL_YEAR_RE.sub("[PERIOD_REDACTED]", out)
    out = _TEXT_YEAR_RE.sub("[YEAR_REDACTED]", out)

    if re.search(rf"(?i)\b{re.escape(ticker_norm)}\b", out):
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: raw ticker {ticker_norm!r} still present"
        )
    compact_filing_date = filing_date.strftime("%Y%m%d")
    if filing_date.isoformat() in out or compact_filing_date in out:
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: raw filing date {filing_date.isoformat()!r} present"
        )
    if matched_date := _find_recognized_date_in_text(out, {filing_date}):
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: raw filing date spelling {matched_date!r} present"
        )
    return out, alias


__all__ = [
    "FIT_END_CUTOFF_NY",
    "FIT_END_DATE",
    "POSTWALL_START_NY",
    "PitTextAnonymizer",
    "PreWallViolationError",
    "SEALED_HOLDOUT_END_DATE",
    "SEALED_HOLDOUT_START_DATE",
    "SealedHoldoutViolationError",
    "TRUSTED_PIT_POLICY_DECLARATION",
    "_find_recognized_date_in_text",
    "anonymize_pit_text",
    "assert_no_sealed_holdout_evidence",
    "assert_pit_holdout_seal",
    "derive_issuer_alias",
    "parse_pit_filing_date",
]
