"""Typed point-in-time (PIT) & pre-wall-enforced catalyst schedule and incentive contracts."""

from __future__ import annotations

import copy
import ipaddress
import json
import math
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

from tier0_sota.discovery import DISCOVERY_WALL_UTC_NS, MAX_PREWALL_DATE, PreWallViolationError

CATALYST_SCHEDULE_SCHEMA_VERSION: Final[Literal["tier0.catalyst-schedule.v1"]] = (
    "tier0.catalyst-schedule.v1"
)
PREPLANNED_CATALYST_FACTOR_SCHEMA_VERSION: Final[Literal["tier0.preplanned-catalyst-factor.v1"]] = (
    "tier0.preplanned-catalyst-factor.v1"
)
PEER_RESOLUTION_RECORD_SCHEMA_VERSION: Final[Literal["tier0.peer-resolution-record.v1"]] = (
    "tier0.peer-resolution-record.v1"
)
FINOS_CATALYST_SCHEDULE_SCHEMA_VERSION: Final[Literal["tier0.finos-catalyst-schedule.v1"]] = (
    "tier0.finos-catalyst-schedule.v1"
)

MAX_PREWALL_NS: Final[int] = (
    int(
        datetime(
            MAX_PREWALL_DATE.year,
            MAX_PREWALL_DATE.month,
            MAX_PREWALL_DATE.day,
            23,
            59,
            59,
            tzinfo=UTC,
        ).timestamp()
    )
    * 1_000_000_000
    + 999_999_999
)
EFFECTIVE_PREWALL_NS: Final[int] = min(MAX_PREWALL_NS, DISCOVERY_WALL_UTC_NS)

_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")
_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HOSTNAME_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_SPDX_SPLIT_RE = re.compile(r"[\s(),/+;|&\"']+")
_BANNED_LICENSES: Final[frozenset[str]] = frozenset(
    {
        "BSL-1.1",
        "BUSL-1.1",
        "CUSTOM",
        "ELASTIC-2.0",
        "ELV2",
        "MODIFIED-MIT-NON-OSI",
        "NOASSERTION",
        "NON-COMMERCIAL-WEIGHTS",
        "PLATFORM-TOU-DEPRECATED",
        "PROPRIETARY",
        "PROPRIETARY-COMMERCIAL",
        "PROPRIETARY-SAAS",
        "SEMGREP-RULES-V1.0-NON-OSI",
    }
)
_BANNED_SOURCE_REPOS: Final[frozenset[str]] = frozenset(
    {
        "yfinance",
        "pandas_datareader",
        "pandas-datareader",
        "lakefs",
        "treeverse/lakefs",
        "restate",
        "restatedev/restate",
        "phoenix",
        "arize-ai/phoenix",
        "tirex",
        "nx-ai/tirex",
        "semgrep",
        "semgrep/semgrep",
        "lobs5",
        "peernagy/lobs5",
        "tabpfn",
        "priorlabs/tabpfn",
        "charting_library",
        "tradingview/charting_library",
        "tradingview-ta",
        "python-tradingview-ta",
        "tradingview-screener",
        "tvdatafeed",
        "tradingview-scraper",
        "tradingview-mcp",
        "lightweight-charts-python",
        "proprietary-tv-webhook-relays",
        "backtrader",
        "vectorbt",
        "quantstats",
        "mlfinlab",
        "talib",
        "ta-lib",
        "pyportfolioopt",
        "riskfolio-lib",
        "alphalens-reloaded",
        "zipline-reloaded",
    }
)


def _has_banned_spdx_license(cleaned_spdx: str) -> bool:
    upper = cleaned_spdx.upper()
    tokens = [tok for tok in _SPDX_SPLIT_RE.split(upper) if tok]
    candidates = {upper}
    for tok in tokens:
        base = tok.rstrip("+")
        stripped_ref = base.removeprefix("LICENSEREF-")
        for candidate in (tok, base, stripped_ref):
            candidates.add(candidate)
            candidates.add(candidate.removesuffix("-ONLY"))
            candidates.add(candidate.removesuffix("-OR-LATER"))
    return bool(candidates & _BANNED_LICENSES)


def _has_banned_source_repo(cleaned_repo: str) -> bool:
    norm = cleaned_repo.strip().lower()
    if not norm:
        return True
    last_seg = norm.rsplit("/", 1)[-1]
    return norm in _BANNED_SOURCE_REPOS or last_seg in _BANNED_SOURCE_REPOS


def is_allowed_spdx_and_source(spdx_license: str, source_repo_or_api: str = "") -> bool:
    """Return True iff SPDX license is OSI-compliant and source repo is not firewalled."""
    if not isinstance(spdx_license, str) or not spdx_license.strip():
        return False
    if _has_banned_spdx_license(spdx_license.strip()):
        return False
    if isinstance(source_repo_or_api, str) and source_repo_or_api.strip():
        return not _has_banned_source_repo(source_repo_or_api)
    return True


MetadataMapping = Annotated[
    Mapping[str, str | float | int | bool],
    PlainSerializer(dict, return_type=dict[str, str | float | int | bool]),
]
CategoryCountsMapping = Annotated[
    Mapping[str, int],
    PlainSerializer(dict, return_type=dict[str, int]),
]


def _empty_metadata() -> MappingProxyType[str, str | float | int | bool]:
    return MappingProxyType({})


def _empty_category_counts() -> MappingProxyType[str, int]:
    return MappingProxyType({})


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    return cleaned


def _validate_port(port_str: str, cleaned: str) -> None:
    if not (port_str.isascii() and port_str.isdigit() and not port_str.startswith("0")):
        raise ValueError(f"source_url has invalid port: {cleaned!r}")
    port = int(port_str)
    if not (1 <= port <= 65535):
        raise ValueError(f"source_url port out of range: {cleaned!r}")


def _validate_http_url(cleaned: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        raise ValueError(
            f"source_url must not contain whitespace or control characters, got {cleaned!r}"
        )
    scheme_sep = cleaned.find("://")
    if scheme_sep == -1:
        raise ValueError(f"source_url must be a valid http(s) URL, got {cleaned!r}")
    scheme = cleaned[:scheme_sep].lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"source_url must use http or https scheme, got {cleaned!r}")
    rest = cleaned[scheme_sep + 3 :]
    auth_end = len(rest)
    for sep in ("/", "?", "#"):
        idx = rest.find(sep)
        if idx != -1 and idx < auth_end:
            auth_end = idx
    authority = rest[:auth_end]
    if not authority or "@" in authority:
        raise ValueError(f"source_url has invalid or credential-bearing authority: {cleaned!r}")
    if authority.startswith("["):
        close_idx = authority.find("]")
        if close_idx <= 1:
            raise ValueError(f"source_url has invalid IPv6 authority: {cleaned!r}")
        host = authority[1:close_idx]
        if "%" in host:
            raise ValueError(f"source_url IPv6 host must not contain zone ID: {cleaned!r}")
        try:
            ipaddress.IPv6Address(host)
        except ValueError as exc:
            raise ValueError(f"source_url has invalid IPv6 host: {cleaned!r}") from exc
        port_suffix = authority[close_idx + 1 :]
        if port_suffix:
            if not port_suffix.startswith(":"):
                raise ValueError(f"source_url has invalid port: {cleaned!r}")
            _validate_port(port_suffix[1:], cleaned)
    else:
        colon_count = authority.count(":")
        if colon_count > 1:
            raise ValueError(f"source_url has invalid authority: {cleaned!r}")
        if colon_count == 1:
            host, port_str = authority.split(":", 1)
            _validate_port(port_str, cleaned)
        else:
            host = authority
        if not host or host.startswith(".") or host.endswith(".") or ".." in host:
            raise ValueError(f"source_url has invalid host: {cleaned!r}")
        labels = host.split(".")
        if host.lower() != "localhost":
            is_ipv4 = len(labels) == 4 and all(
                lbl.isascii()
                and lbl.isdigit()
                and 0 <= int(lbl) <= 255
                and (lbl == "0" or not lbl.startswith("0"))
                for lbl in labels
            )
            if not is_ipv4:
                if len(labels) < 2 or not all(_HOSTNAME_LABEL_RE.match(lbl) for lbl in labels):
                    raise ValueError(f"source_url has degenerate or invalid host: {cleaned!r}")
                tld = labels[-1]
                is_ascii_alpha_tld = tld.isascii() and tld.isalpha() and len(tld) >= 2
                is_punycode_tld = tld.lower().startswith("xn--") and len(tld) > 4 and tld.isascii()
                if not (is_ascii_alpha_tld or is_punycode_tld):
                    raise ValueError(f"source_url has invalid top-level domain: {cleaned!r}")
    return cleaned


def _require_utc_datetime(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware UTC datetime")
    return value.astimezone(UTC)


def _reject_bool_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an exact int, got {type(value).__name__}")
    return value


def _reject_non_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a bool, got {type(value).__name__}")
    return value


def _reject_bool_decimal(value: Any, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name}: boolean is not a valid Decimal")
    return value


def _require_finite_decimal(value: Decimal, field_name: str) -> Decimal:
    if not value.is_finite():
        raise ValueError(f"{field_name} must be a finite Decimal")
    return value


def assert_catalyst_pit_safe(
    *,
    known_at_ns: int,
    as_of_ns: int,
    prewall_enforced: bool = True,
    context: str = "catalyst",
) -> None:
    """Enforce causal PIT ordering (known_at_ns <= as_of_ns) and pre-wall cutoff."""
    if isinstance(known_at_ns, bool) or not isinstance(known_at_ns, int):
        raise TypeError(
            f"known_at_ns must be an exact int ({context}), got {type(known_at_ns).__name__}"
        )
    if isinstance(as_of_ns, bool) or not isinstance(as_of_ns, int):
        raise TypeError(f"as_of_ns must be an exact int ({context}), got {type(as_of_ns).__name__}")
    if not isinstance(prewall_enforced, bool):
        raise TypeError(
            f"prewall_enforced must be a bool ({context}), got {type(prewall_enforced).__name__}"
        )
    if known_at_ns <= 0:
        raise ValueError(f"known_at_ns must be > 0 ({context})")
    if as_of_ns <= 0:
        raise ValueError(f"as_of_ns must be > 0 ({context})")
    if known_at_ns > as_of_ns:
        raise ValueError(
            f"PIT lookahead violation ({context}): known_at_ns={known_at_ns} > as_of_ns={as_of_ns}"
        )
    if prewall_enforced:
        if as_of_ns > EFFECTIVE_PREWALL_NS:
            raise PreWallViolationError(
                f"Post-wall as_of_ns refused ({context}): {as_of_ns} > {EFFECTIVE_PREWALL_NS}"
            )
        if known_at_ns > EFFECTIVE_PREWALL_NS:
            raise PreWallViolationError(
                f"Post-wall known_at_ns refused ({context}): {known_at_ns} > {EFFECTIVE_PREWALL_NS}"
            )


class CatalystCategory(StrEnum):
    """Canonical Tier-0 catalyst & incentive domain categories."""

    IPO_SCHEDULE = "IPO_SCHEDULE"
    SEC_FILING = "SEC_FILING"
    FDA_CATALYST = "FDA_CATALYST"
    MACRO_INCENTIVE = "MACRO_INCENTIVE"
    NON_MARKET_INCENTIVE = "NON_MARKET_INCENTIVE"
    EARNINGS_PEAD = "EARNINGS_PEAD"


class CatalystDirection(StrEnum):
    """Directional bias taxonomy for scheduled catalysts & incentives."""

    LONG = "LONG"
    SHORT = "SHORT"
    NEUTRAL = "NEUTRAL"
    TWO_SIDED_VOL = "TWO_SIDED_VOL"


class UpstreamCitationV1(BaseModel):
    """Immutable upstream provenance & SPDX OSI license citation record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citation_id: str
    source_name: str
    source_repo_or_api: str
    source_url: str
    spdx_license: str
    pinned_ref_or_version: str
    retrieved_at_utc: datetime

    @field_validator(
        "citation_id",
        "source_name",
        "source_repo_or_api",
        "pinned_ref_or_version",
        mode="before",
    )
    @classmethod
    def _validate_non_empty(cls, value: Any, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("source_repo_or_api", mode="after")
    @classmethod
    def _validate_source_repo_or_api(cls, value: str) -> str:
        if _has_banned_source_repo(value):
            raise ValueError(f"Disallowed source_repo_or_api under Tier-0 firewall: {value!r}")
        return value

    @field_validator("source_url", mode="before")
    @classmethod
    def _validate_source_url(cls, value: Any) -> str:
        cleaned = _require_non_empty_str(value, "source_url")
        return _validate_http_url(cleaned)

    @field_validator("spdx_license", mode="before")
    @classmethod
    def _validate_spdx_license(cls, value: Any) -> str:
        cleaned = _require_non_empty_str(value, "spdx_license")
        if _has_banned_spdx_license(cleaned):
            raise ValueError(f"Disallowed SPDX license under Tier-0 firewall: {cleaned!r}")
        return cleaned

    @field_validator("retrieved_at_utc", mode="after")
    @classmethod
    def _validate_retrieved_at_utc(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value, "retrieved_at_utc")

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is not None and not isinstance(update, Mapping):
            raise TypeError(f"update must be a Mapping, got {type(update).__name__}")
        if update is None and not deep:
            return super().model_copy(update=None, deep=False)
        payload = copy.deepcopy(self.model_dump()) if deep else self.model_dump()
        if update is not None:
            payload.update(update)
        return type(self).model_validate(payload)


class CatalystEventV1(BaseModel):
    """Immutable point-in-time catalyst or incentive event record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str
    symbol: str | None = None
    sector: str
    category: CatalystCategory
    sub_type: str
    title: str
    scheduled_date_utc: datetime
    known_at_ns: int = Field(gt=0)
    event_window_start_utc: datetime
    event_window_end_utc: datetime
    direction: CatalystDirection
    impact_score: Decimal = Field(ge=Decimal("0"), le=Decimal("100"))
    binary_risk_flag: bool
    metadata: MetadataMapping = Field(default_factory=_empty_metadata)
    citation: UpstreamCitationV1

    @field_validator("event_id", "sector", "sub_type", "title", mode="before")
    @classmethod
    def _validate_non_empty(cls, value: Any, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_symbol(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = _require_non_empty_str(value, "symbol").upper()
        if not _SYMBOL_RE.match(cleaned):
            raise ValueError(f"Invalid symbol {cleaned!r}")
        return cleaned

    @field_validator("known_at_ns", mode="before")
    @classmethod
    def _validate_known_at_ns(cls, value: Any) -> int:
        return _reject_bool_int(value, "known_at_ns")

    @field_validator(
        "scheduled_date_utc",
        "event_window_start_utc",
        "event_window_end_utc",
        mode="after",
    )
    @classmethod
    def _validate_datetimes_utc(cls, value: datetime, info: Any) -> datetime:
        return _require_utc_datetime(value, str(info.field_name))

    @field_validator("impact_score", mode="before")
    @classmethod
    def _validate_impact_score_before(cls, value: Any) -> Any:
        return _reject_bool_decimal(value, "impact_score")

    @field_validator("impact_score", mode="after")
    @classmethod
    def _validate_impact_score_after(cls, value: Decimal) -> Decimal:
        return _require_finite_decimal(value, "impact_score")

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_metadata_before(cls, value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("metadata must be a mapping")
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("metadata keys must be non-empty strings")
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError(f"metadata[{key!r}] must be a finite float, got {item!r}")
            cleaned[key] = item
        return cleaned

    @field_validator("metadata", mode="after")
    @classmethod
    def _validate_metadata(
        cls, value: Mapping[str, str | float | int | bool]
    ) -> MappingProxyType[str, str | float | int | bool]:
        for key, item in value.items():
            if not key.strip():
                raise ValueError("metadata keys must be non-empty strings")
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError(f"metadata[{key!r}] must be a finite float, got {item!r}")
        return MappingProxyType(dict(value))

    @model_validator(mode="after")
    def _validate_window_ordering(self) -> Self:
        if self.event_window_end_utc < self.event_window_start_utc:
            raise ValueError("event_window_end_utc must be >= event_window_start_utc")
        return self

    def __getstate__(self) -> dict[Any, Any]:
        state = super().__getstate__()
        raw_dict = dict(state["__dict__"])
        if isinstance(raw_dict.get("metadata"), Mapping):
            raw_dict["metadata"] = dict(raw_dict["metadata"])
        state["__dict__"] = raw_dict
        return state

    def __setstate__(self, state: dict[Any, Any]) -> None:
        raw_dict = dict(state.get("__dict__", {}))
        if isinstance(raw_dict.get("metadata"), Mapping):
            raw_dict["metadata"] = MappingProxyType(dict(raw_dict["metadata"]))
        super().__setstate__({**state, "__dict__": raw_dict})

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        copied = type(self).model_validate(copy.deepcopy(self.model_dump(), memo))
        if memo is not None:
            memo[id(self)] = copied
        return copied

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is not None and not isinstance(update, Mapping):
            raise TypeError(f"update must be a Mapping, got {type(update).__name__}")
        if update is None and not deep:
            return super().model_copy(update=None, deep=False)
        payload = copy.deepcopy(self.model_dump()) if deep else self.model_dump()
        if update is not None:
            payload.update(update)
        return type(self).model_validate(payload)


def _extract_event_category_value(raw_event: Any) -> str | None:
    if isinstance(raw_event, CatalystEventV1):
        return raw_event.category.value
    if isinstance(raw_event, Mapping):
        cat = raw_event.get("category")
        if isinstance(cat, CatalystCategory):
            return cat.value
        if isinstance(cat, str):
            return cat
    return None


def _extract_event_citation(raw_event: Any) -> tuple[str, Any] | None:
    if isinstance(raw_event, CatalystEventV1):
        return raw_event.citation.citation_id, raw_event.citation
    if isinstance(raw_event, Mapping):
        cit = raw_event.get("citation")
        if isinstance(cit, UpstreamCitationV1):
            return cit.citation_id, cit
        if isinstance(cit, Mapping):
            cid = cit.get("citation_id")
            if isinstance(cid, str) and cid.strip():
                return cid.strip(), cit
    return None


class CatalystScheduleV1(BaseModel):
    """Immutable PIT-verified schedule bundle with citation and category-count invariants."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.catalyst-schedule.v1"] = CATALYST_SCHEDULE_SCHEMA_VERSION
    as_of_ns: int = Field(gt=0)
    prewall_enforced: bool = True
    events: tuple[CatalystEventV1, ...] = ()
    citations: tuple[UpstreamCitationV1, ...] = ()
    category_counts: CategoryCountsMapping = Field(default_factory=_empty_category_counts)

    @field_validator("as_of_ns", mode="before")
    @classmethod
    def _validate_as_of_ns(cls, value: Any) -> int:
        return _reject_bool_int(value, "as_of_ns")

    @field_validator("prewall_enforced", mode="before")
    @classmethod
    def _validate_prewall_enforced(cls, value: Any) -> bool:
        return _reject_non_bool(value, "prewall_enforced")

    @field_validator("category_counts", mode="before")
    @classmethod
    def _validate_category_counts_before(cls, value: Any) -> dict[str, int]:
        if not isinstance(value, Mapping):
            raise ValueError("category_counts must be a mapping of str to int")
        validated: dict[str, int] = {}
        for key, count in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("category_counts keys must be non-empty strings")
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError(
                    f"category_counts[{key!r}] must be an exact int, got {type(count).__name__}"
                )
            if count < 0:
                raise ValueError(f"category_counts[{key!r}] must be a non-negative int")
            validated[key] = count
        return validated

    @field_validator("category_counts", mode="after")
    @classmethod
    def _freeze_category_counts(cls, value: Mapping[str, int]) -> MappingProxyType[str, int]:
        return MappingProxyType(dict(value))

    @model_validator(mode="before")
    @classmethod
    def _auto_populate_derived_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        payload = dict(data)
        raw_events = payload.get("events")
        if raw_events is None:
            return payload
        if isinstance(raw_events, (list, tuple)):
            if "category_counts" not in payload:
                cats = [
                    cat
                    for ev in raw_events
                    if (cat := _extract_event_category_value(ev)) is not None
                ]
                if len(cats) == len(raw_events):
                    payload["category_counts"] = dict(Counter(cats))
            if "citations" not in payload:
                seen_cits: dict[str, Any] = {}
                for ev in raw_events:
                    extracted = _extract_event_citation(ev)
                    if extracted is not None:
                        cid, cit_obj = extracted
                        seen_cits.setdefault(cid, cit_obj)
                payload["citations"] = tuple(seen_cits.values())
        return payload

    @model_validator(mode="after")
    def _validate_schedule_invariants(self) -> Self:
        if self.prewall_enforced and self.as_of_ns > EFFECTIVE_PREWALL_NS:
            raise PreWallViolationError(
                f"Post-wall as_of_ns refused (schedule): {self.as_of_ns} > {EFFECTIVE_PREWALL_NS}"
            )

        seen_events: set[str] = set()
        for ev in self.events:
            if ev.event_id in seen_events:
                raise ValueError(f"Duplicate event_id in CatalystScheduleV1: {ev.event_id!r}")
            seen_events.add(ev.event_id)
            assert_catalyst_pit_safe(
                known_at_ns=ev.known_at_ns,
                as_of_ns=self.as_of_ns,
                prewall_enforced=self.prewall_enforced,
                context=ev.event_id,
            )

        citations_by_id: dict[str, UpstreamCitationV1] = {}
        for cit in self.citations:
            if cit.citation_id in citations_by_id:
                raise ValueError(
                    f"Duplicate citation_id in CatalystScheduleV1: {cit.citation_id!r}"
                )
            citations_by_id[cit.citation_id] = cit

        for ev in self.events:
            cid = ev.citation.citation_id
            if cid not in citations_by_id:
                raise ValueError(f"Event {ev.event_id!r} references missing citation_id {cid!r}")
            if citations_by_id[cid] != ev.citation:
                raise ValueError(
                    f"Event {ev.event_id!r} citation {cid!r} conflicts with schedule citations"
                )

        allowed_cats = {cat.value for cat in CatalystCategory}
        for key in self.category_counts:
            if key not in allowed_cats:
                raise ValueError(f"Invalid category_counts key {key!r}")

        expected_counts = dict(Counter(ev.category.value for ev in self.events))
        nonzero_counts = {k: v for k, v in self.category_counts.items() if v > 0}
        if nonzero_counts != expected_counts:
            raise ValueError(
                f"category_counts mismatch: expected {expected_counts}, got {nonzero_counts}"
            )

        return self

    def __getstate__(self) -> dict[Any, Any]:
        state = super().__getstate__()
        raw_dict = dict(state["__dict__"])
        if isinstance(raw_dict.get("category_counts"), Mapping):
            raw_dict["category_counts"] = dict(raw_dict["category_counts"])
        state["__dict__"] = raw_dict
        return state

    def __setstate__(self, state: dict[Any, Any]) -> None:
        raw_dict = dict(state.get("__dict__", {}))
        if isinstance(raw_dict.get("category_counts"), Mapping):
            raw_dict["category_counts"] = MappingProxyType(dict(raw_dict["category_counts"]))
        super().__setstate__({**state, "__dict__": raw_dict})

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        copied = type(self).model_validate(copy.deepcopy(self.model_dump(), memo))
        if memo is not None:
            memo[id(self)] = copied
        return copied

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is not None and not isinstance(update, Mapping):
            raise TypeError(f"update must be a Mapping, got {type(update).__name__}")
        if update is None and not deep:
            return super().model_copy(update=None, deep=False)
        payload = copy.deepcopy(self.model_dump()) if deep else self.model_dump()
        if update is not None:
            if "events" in update:
                if "category_counts" not in update:
                    payload.pop("category_counts", None)
                if "citations" not in update:
                    payload.pop("citations", None)
            payload.update(update)
        return type(self).model_validate(payload)


class PrePlannedCatalystFactorV1(BaseModel):
    """Pre-planned PIT catalyst incentive factor for auto-entry, auto-leverage & trailing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.preplanned-catalyst-factor.v1"] = (
        PREPLANNED_CATALYST_FACTOR_SCHEMA_VERSION
    )
    symbol: str
    as_of_ns: int = Field(gt=0)
    known_at_ns: int = Field(gt=0)
    prewall_enforced: bool = True
    long_incentive_score: Decimal = Field(ge=Decimal("0"), le=Decimal("100"))
    short_incentive_score: Decimal = Field(ge=Decimal("0"), le=Decimal("100"))
    net_directional_bias: Decimal = Field(ge=Decimal("-1"), le=Decimal("1"))
    auto_leverage_multiplier_cap: Decimal = Field(ge=Decimal("0.25"), le=Decimal("2.00"))
    binary_event_haircut: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    event_blackout_active: bool
    trailing_tightness_mult: Decimal = Field(ge=Decimal("0.50"), le=Decimal("1.50"))
    archetype_hint: str | None = None
    active_event_ids: tuple[str, ...] = ()
    citation_ids: tuple[str, ...] = ()

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_symbol(cls, value: Any) -> str:
        cleaned = _require_non_empty_str(value, "symbol").upper()
        if not _SYMBOL_RE.match(cleaned):
            raise ValueError(f"Invalid symbol {cleaned!r}")
        return cleaned

    @field_validator("as_of_ns", "known_at_ns", mode="before")
    @classmethod
    def _validate_ns_int(cls, value: Any, info: Any) -> int:
        return _reject_bool_int(value, str(info.field_name))

    @field_validator("prewall_enforced", mode="before")
    @classmethod
    def _validate_prewall_enforced(cls, value: Any) -> bool:
        return _reject_non_bool(value, "prewall_enforced")

    @field_validator(
        "long_incentive_score",
        "short_incentive_score",
        "net_directional_bias",
        "auto_leverage_multiplier_cap",
        "binary_event_haircut",
        "trailing_tightness_mult",
        mode="before",
    )
    @classmethod
    def _validate_decimal_not_bool(cls, value: Any, info: Any) -> Any:
        return _reject_bool_decimal(value, str(info.field_name))

    @field_validator(
        "long_incentive_score",
        "short_incentive_score",
        "net_directional_bias",
        "auto_leverage_multiplier_cap",
        "binary_event_haircut",
        "trailing_tightness_mult",
        mode="after",
    )
    @classmethod
    def _validate_decimal_finite(cls, value: Decimal, info: Any) -> Decimal:
        return _require_finite_decimal(value, str(info.field_name))

    @field_validator("archetype_hint", mode="before")
    @classmethod
    def _validate_archetype_hint(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, "archetype_hint")

    @field_validator("active_event_ids", "citation_ids", mode="before")
    @classmethod
    def _validate_id_tuples(cls, value: Any, info: Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a sequence of non-empty strings")
        return tuple(_require_non_empty_str(item, f"{info.field_name}[]") for item in value)

    @model_validator(mode="after")
    def _validate_factor_invariants(self) -> Self:
        assert_catalyst_pit_safe(
            known_at_ns=self.known_at_ns,
            as_of_ns=self.as_of_ns,
            prewall_enforced=self.prewall_enforced,
            context=self.symbol,
        )
        if self.active_event_ids and not self.citation_ids:
            raise ValueError(
                "active_event_ids requires non-empty citation_ids for upstream provenance"
            )
        return self

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is not None and not isinstance(update, Mapping):
            raise TypeError(f"update must be a Mapping, got {type(update).__name__}")
        if update is None and not deep:
            return super().model_copy(update=None, deep=False)
        payload = copy.deepcopy(self.model_dump()) if deep else self.model_dump()
        if update is not None:
            payload.update(update)
        return type(self).model_validate(payload)


class PeerResolutionRecordV1(BaseModel):
    """Cross-ecosystem & peer ADR/worktree resolution record with upstream citations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.peer-resolution-record.v1"] = (
        PEER_RESOLUTION_RECORD_SCHEMA_VERSION
    )
    peer_name: str
    ecosystem_repo: str
    adr_or_ref: str
    resolution_status: Literal["ALIGNED", "CONFLICT_RESOLVED", "SUPERSEDED", "PINNED", "PENDING_PR"]
    citation_ids: tuple[str, ...] = Field(min_length=1)
    resolved_at_utc: datetime
    checksum_or_commit: str
    notes: str = ""

    @field_validator(
        "peer_name",
        "ecosystem_repo",
        "adr_or_ref",
        "checksum_or_commit",
        mode="before",
    )
    @classmethod
    def _validate_non_empty(cls, value: Any, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("citation_ids", mode="before")
    @classmethod
    def _validate_citation_ids(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ValueError("citation_ids must be a sequence of non-empty strings")
        return tuple(_require_non_empty_str(item, "citation_ids[]") for item in value)

    @field_validator("resolved_at_utc", mode="after")
    @classmethod
    def _validate_resolved_at_utc(cls, value: datetime) -> datetime:
        return _require_utc_datetime(value, "resolved_at_utc")

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is not None and not isinstance(update, Mapping):
            raise TypeError(f"update must be a Mapping, got {type(update).__name__}")
        if update is None and not deep:
            return super().model_copy(update=None, deep=False)
        payload = copy.deepcopy(self.model_dump()) if deep else self.model_dump()
        if update is not None:
            payload.update(update)
        return type(self).model_validate(payload)


def _validate_sql_ident(name: str) -> str:
    cleaned = _require_non_empty_str(name, "table_name")
    if not _SQL_IDENT_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return cleaned


def _quantize(val: Decimal, places: str = "0.01") -> Decimal:
    return val.quantize(Decimal(places), rounding=ROUND_HALF_UP)


def build_catalyst_schedule(
    *,
    events: Sequence[CatalystEventV1 | Mapping[str, Any]],
    as_of_ns: int,
    prewall_enforced: bool = True,
) -> CatalystScheduleV1:
    """Validate PIT/pre-wall invariants, deduplicate event_ids, and sort deterministically."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="build_catalyst_schedule",
    )
    deduped: dict[str, CatalystEventV1] = {}
    for raw_ev in events:
        ev = (
            raw_ev
            if isinstance(raw_ev, CatalystEventV1)
            else CatalystEventV1.model_validate(raw_ev)
        )
        assert_catalyst_pit_safe(
            known_at_ns=ev.known_at_ns,
            as_of_ns=as_of_ns,
            prewall_enforced=prewall_enforced,
            context=ev.event_id,
        )
        prev = deduped.get(ev.event_id)
        if prev is None or ev.known_at_ns >= prev.known_at_ns:
            deduped[ev.event_id] = ev

    ordered = tuple(
        sorted(
            deduped.values(),
            key=lambda item: (item.scheduled_date_utc, item.known_at_ns, item.event_id),
        )
    )
    return CatalystScheduleV1(
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        events=ordered,
    )


def synthesize_preplanned_catalyst_factor(
    *,
    symbol: str,
    events: Sequence[CatalystEventV1 | Mapping[str, Any]],
    as_of_ns: int,
    sector: str | None = None,
    prewall_enforced: bool = True,
    lookback_ns: int | None = None,
) -> PrePlannedCatalystFactorV1:
    """Synthesize bounded Decimal PrePlannedCatalystFactorV1 with strict sector & PIT scoping."""
    sym = _require_non_empty_str(symbol, "symbol").upper()
    if not _SYMBOL_RE.match(sym):
        raise ValueError(f"Invalid symbol {sym!r}")
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context=f"factor:{sym}",
    )
    norm_sector = sector.strip().upper() if isinstance(sector, str) and sector.strip() else None
    min_known_ns = (as_of_ns - lookback_ns) if lookback_ns is not None and lookback_ns > 0 else None

    relevant: list[CatalystEventV1] = []
    for raw_ev in events:
        ev = (
            raw_ev
            if isinstance(raw_ev, CatalystEventV1)
            else CatalystEventV1.model_validate(raw_ev)
        )
        assert_catalyst_pit_safe(
            known_at_ns=ev.known_at_ns,
            as_of_ns=as_of_ns,
            prewall_enforced=prewall_enforced,
            context=ev.event_id,
        )
        if min_known_ns is not None and ev.known_at_ns < min_known_ns:
            continue
        ev_sector = ev.sector.strip().upper()
        if (
            ev.symbol == sym
            or ev.symbol is None
            and (ev_sector == "MACRO" or (norm_sector is not None and ev_sector == norm_sector))
        ):
            relevant.append(ev)

    if not relevant:
        return PrePlannedCatalystFactorV1(
            symbol=sym,
            as_of_ns=as_of_ns,
            known_at_ns=as_of_ns,
            prewall_enforced=prewall_enforced,
            long_incentive_score=Decimal("0.00"),
            short_incentive_score=Decimal("0.00"),
            net_directional_bias=Decimal("0.0000"),
            auto_leverage_multiplier_cap=Decimal("1.00"),
            binary_event_haircut=Decimal("0.0000"),
            event_blackout_active=False,
            trailing_tightness_mult=Decimal("1.00"),
            archetype_hint=None,
            active_event_ids=(),
            citation_ids=(),
        )

    long_scores = [ev.impact_score for ev in relevant if ev.direction == CatalystDirection.LONG]
    short_scores = [ev.impact_score for ev in relevant if ev.direction == CatalystDirection.SHORT]
    two_sided_events = [ev for ev in relevant if ev.direction == CatalystDirection.TWO_SIDED_VOL]

    long_val = max(long_scores, default=Decimal("0"))
    short_val = max(short_scores, default=Decimal("0"))
    if two_sided_events:
        ts_peak = max(ev.impact_score for ev in two_sided_events)
        ts_contrib = ts_peak * Decimal("0.25")
        long_val = min(Decimal("100"), long_val + ts_contrib)
        short_val = min(Decimal("100"), short_val + ts_contrib)

    long_q = _quantize(long_val, "0.01")
    short_q = _quantize(short_val, "0.01")
    net_bias = _quantize((long_q - short_q) / Decimal("100"), "0.0001")
    if net_bias > Decimal("1"):
        net_bias = Decimal("1.0000")
    elif net_bias < Decimal("-1"):
        net_bias = Decimal("-1.0000")

    as_of_dt = datetime.fromtimestamp(as_of_ns / 1_000_000_000, tz=UTC)
    has_binary = any(ev.binary_risk_flag for ev in relevant)
    has_two_sided = bool(two_sided_events)
    event_blackout_active = any(
        ev.binary_risk_flag
        and (
            ev.event_window_start_utc <= as_of_dt <= ev.event_window_end_utc
            or timedelta(0) <= (ev.scheduled_date_utc - as_of_dt) <= timedelta(hours=24)
        )
        for ev in relevant
    )

    if has_two_sided and has_binary:
        binary_haircut = Decimal("0.4000")
    elif has_binary:
        binary_haircut = Decimal("0.2000")
    elif has_two_sided:
        binary_haircut = Decimal("0.1500")
    else:
        binary_haircut = Decimal("0.0000")

    if has_two_sided or event_blackout_active:
        lev_cap = Decimal("0.75")
    elif has_binary:
        lev_cap = Decimal("1.25") if abs(net_bias) >= Decimal("0.50") else Decimal("1.00")
    elif long_q >= Decimal("80") or short_q >= Decimal("80"):
        lev_cap = Decimal("1.50")
    else:
        lev_cap = Decimal("1.10")

    if has_binary or has_two_sided:
        trail_mult = Decimal("1.25")
    elif short_q > long_q and short_q >= Decimal("70"):
        trail_mult = Decimal("1.15")
    elif long_q >= Decimal("80"):
        trail_mult = Decimal("1.05")
    else:
        trail_mult = Decimal("1.00")

    archetype_hint: str | None = None
    if short_q > long_q and short_q >= Decimal("75"):
        archetype_hint = "PARABOLIC_PEAK_REVERSAL"
    elif long_q >= Decimal("80") and any(
        ev.category in {CatalystCategory.FDA_CATALYST, CatalystCategory.EARNINGS_PEAD}
        or str(ev.metadata.get("ep_type", "")).endswith("_EP")
        for ev in relevant
    ):
        archetype_hint = "EARLY_EP_MOMENTUM_BURST"
    elif long_q >= Decimal("75"):
        archetype_hint = "LONG_TERM_CONVICTION_LEADER"

    ordered_relevant = sorted(
        relevant,
        key=lambda item: (item.scheduled_date_utc, item.known_at_ns, item.event_id),
    )
    return PrePlannedCatalystFactorV1(
        symbol=sym,
        as_of_ns=as_of_ns,
        known_at_ns=max(ev.known_at_ns for ev in ordered_relevant),
        prewall_enforced=prewall_enforced,
        long_incentive_score=long_q,
        short_incentive_score=short_q,
        net_directional_bias=net_bias,
        auto_leverage_multiplier_cap=lev_cap,
        binary_event_haircut=binary_haircut,
        event_blackout_active=event_blackout_active,
        trailing_tightness_mult=trail_mult,
        archetype_hint=archetype_hint,
        active_event_ids=tuple(dict.fromkeys(ev.event_id for ev in ordered_relevant)),
        citation_ids=tuple(dict.fromkeys(ev.citation.citation_id for ev in ordered_relevant)),
    )


def persist_catalyst_schedule_duckdb(
    schedule: CatalystScheduleV1,
    db_path: Path | str,
    *,
    table_name: str = "catalyst_events",
) -> dict[str, Any]:
    """Persist a validated CatalystScheduleV1 and citations to DuckDB with sqlglot guard."""
    import duckdb

    from tier0_sota.discovery import validate_pit_duckdb_sql

    ident = _validate_sql_ident(table_name)
    out_db = Path(db_path)
    out_db.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(out_db))
    try:
        con.execute(
            f"CREATE OR REPLACE TABLE {ident} ("
            "event_id VARCHAR PRIMARY KEY, "
            "symbol VARCHAR, "
            "sector VARCHAR, "
            "category VARCHAR, "
            "sub_type VARCHAR, "
            "title VARCHAR, "
            "scheduled_date_utc VARCHAR, "
            "known_at_ns BIGINT, "
            "event_window_start_utc VARCHAR, "
            "event_window_end_utc VARCHAR, "
            "direction VARCHAR, "
            "impact_score DOUBLE, "
            "binary_risk_flag BOOLEAN, "
            "citation_id VARCHAR, "
            "metadata_json VARCHAR)"
        )
        con.execute(
            "CREATE OR REPLACE TABLE catalyst_citations ("
            "citation_id VARCHAR PRIMARY KEY, "
            "source_name VARCHAR, "
            "source_repo_or_api VARCHAR, "
            "source_url VARCHAR, "
            "spdx_license VARCHAR, "
            "pinned_ref_or_version VARCHAR, "
            "retrieved_at_utc VARCHAR)"
        )
        if schedule.citations:
            con.executemany(
                "INSERT INTO catalyst_citations VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        cit.citation_id,
                        cit.source_name,
                        cit.source_repo_or_api,
                        cit.source_url,
                        cit.spdx_license,
                        cit.pinned_ref_or_version,
                        cit.retrieved_at_utc.isoformat(),
                    )
                    for cit in schedule.citations
                ],
            )
        if schedule.events:
            con.executemany(
                f"INSERT INTO {ident} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",  # noqa: S608
                [
                    (
                        ev.event_id,
                        ev.symbol,
                        ev.sector,
                        ev.category.value,
                        ev.sub_type,
                        ev.title,
                        ev.scheduled_date_utc.isoformat(),
                        int(ev.known_at_ns),
                        ev.event_window_start_utc.isoformat(),
                        ev.event_window_end_utc.isoformat(),
                        ev.direction.value,
                        float(ev.impact_score),
                        bool(ev.binary_risk_flag),
                        ev.citation.citation_id,
                        json.dumps(dict(ev.metadata), sort_keys=True, default=str),
                    )
                    for ev in schedule.events
                ],
            )

        count_sql = f"SELECT COUNT(*) FROM {ident} WHERE known_at_ns <= {int(schedule.as_of_ns)}"  # noqa: S608
        sql_audit = validate_pit_duckdb_sql(count_sql, read_only=True, require_pit_safe=True)
        if not sql_audit.get("ok") or not sql_audit.get("pit_safe"):
            raise ValueError(f"DuckDB verification SQL rejected by sqlglot: {sql_audit}")
        row = con.execute(count_sql).fetchone()
        verified_count = int(row[0]) if row and row[0] is not None else 0
    finally:
        con.close()

    return {
        "db_path": str(out_db),
        "table_name": ident,
        "events_count": verified_count,
        "citations_count": len(schedule.citations),
        "as_of_ns": schedule.as_of_ns,
        "prewall_enforced": schedule.prewall_enforced,
        "sqlglot_ok": True,
    }


SEC_LOOKBACK_DAYS: Final = 7


def _catalyst_summary(as_of_ns: int, counts: Mapping[str, int], size: int) -> dict[str, Any]:
    from tier0_sota.provenance import PREWALL_FIT_MAX_DATE

    end = min(datetime.fromtimestamp(as_of_ns // 1_000_000_000, UTC).date(), PREWALL_FIT_MAX_DATE)
    sources = (
        "ipo_events",
        "sec_filings",
        "sec_symbols",
        "fda_catalysts",
        "incentive_calendar",
        "alfred_macro_vintages",
    )
    missing = [name for name in sources if f"{name}_unavailable" not in counts]
    unavailable = [name for name in sources if counts.get(f"{name}_unavailable")]
    problems = []
    if missing:
        problems.append("Missing sources: " + ", ".join(missing))
    if unavailable:
        problems.append("Unreadable sources: " + ", ".join(unavailable))
    if any(n for key, n in counts.items() if key.endswith("_unreadable_count")):
        problems.append("Unreadable rows excluded")
    status = "partial" if problems else "available"
    if not size:
        status = "unavailable" if problems else "empty"
        problems.insert(0, "No catalyst data" if problems else "No events in the selected period")
    return {
        "status": status,
        "reason": ". ".join(problems),
        "events_count": size,
        "metadata": dict(counts),
        "sec_window_start": (end - timedelta(days=SEC_LOOKBACK_DAYS - 1)).isoformat(),
        "sec_window_end": end.isoformat(),
    }


def read_finos_catalyst_schedule(raw: Any) -> dict[str, Any]:
    """Validate the whole snapshot before exposing any table, citation or marker."""
    from tier0_sota.catalyst_feeds import _seal_end
    from tier0_sota.provenance import PREWALL_FIT_MAX_DATE, PREWALL_FIT_MAX_UTC_NS

    keys = (
        "openbb_rows",
        "lwc_markers",
        "incentive_factors",
        "research_insights",
        "upstream_citations",
    )

    def unavailable(reason: str) -> dict[str, Any]:
        return {
            **{key: [] for key in keys},
            "schema_version": FINOS_CATALYST_SCHEDULE_SCHEMA_VERSION,
            "as_of_ns": None,
            "category_counts": {},
            "metadata": {},
            "prewall_enforced": None,
            "summary": {"status": "unavailable", "reason": reason},
        }

    if raw is None:
        return unavailable("No catalyst export file")
    if not isinstance(raw, dict) or not raw:
        return unavailable("Refused unreadable catalyst export")
    counts = raw.get("metadata")
    if (
        not isinstance(counts, dict)
        or not {"unreadable_time_count", "unreadable_items_count"} <= counts.keys()
        or any(type(n) is not int or n < 0 for n in counts.values())
    ):
        return unavailable("Refused export with missing or invalid source counts")

    as_of = raw.get("as_of_ns")
    if (
        raw.get("schema_version") != FINOS_CATALYST_SCHEDULE_SCHEMA_VERSION
        or type(as_of) is not int
        or not 0 < as_of <= PREWALL_FIT_MAX_UTC_NS
        or raw.get("prewall_enforced") is not True
        or not isinstance(raw.get("category_counts"), dict)
        or any(type(n) is not int or n < 0 for n in raw["category_counts"].values())
    ):
        return unavailable("Refused invalid catalyst export")

    last_second = PREWALL_FIT_MAX_UTC_NS // 1_000_000_000
    seal_end = int(_seal_end().timestamp())
    event_ids: set[str] = set()
    fit_end, wall = PREWALL_FIT_MAX_DATE.isoformat(), MAX_PREWALL_DATE.isoformat()

    def sealed_text(value: Any) -> bool:
        if isinstance(value, str):
            return any(
                fit_end < f"{year}-{month}-{day}" <= wall
                # Require a consistent separator. Underscores may delimit an ID segment.
                for year, _, month, day in re.findall(
                    r"(?<![^\W_])(\d{4})([-_/])(\d{2})\2(\d{2})(?=$|[\W_]|T\d{2})", value
                )
            )
        if isinstance(value, list):
            return any(sealed_text(v) for v in value)
        if isinstance(value, dict):
            return any(sealed_text(v) for v in value.values())
        return False

    try:
        for table in keys:
            if not isinstance(raw.get(table), list):
                return unavailable("Refused invalid catalyst table")
            for row in raw[table]:
                if not isinstance(row, dict):
                    return unavailable("Refused invalid catalyst row")
                for field, value in row.items():
                    if table == "upstream_citations" and field == "retrieved_at_utc":
                        continue  # Download time is not an event date.
                    if field in ("as_of_ns", "known_at_ns") and not (
                        type(value) is int and 0 < value <= as_of
                    ):
                        return unavailable("Refused sealed or invalid catalyst knowledge time")
                    if sealed_text(value):
                        return unavailable("Refused sealed catalyst date in text")
                if table == "openbb_rows":
                    scheduled = datetime.fromisoformat(row["scheduled_date_utc"])
                    if (
                        scheduled.tzinfo is None
                        or "known_at_ns" not in row
                        or last_second < int(scheduled.timestamp()) < seal_end
                    ):
                        return unavailable("Refused sealed or invalid catalyst event date")
                    CatalystCategory(row["category"])
                    CatalystDirection(row["direction"])
                    event_ids.add(_require_non_empty_str(row["event_id"], "event_id"))
                elif table == "lwc_markers":
                    if row.get("event_id") not in event_ids:
                        return unavailable("Refused unknown catalyst marker reference")
                    stamp = row["time"]
                    if (
                        type(stamp) is not int
                        or not 0 < stamp <= 10_000_000_000
                        or last_second < stamp < seal_end
                    ):
                        return unavailable("Refused sealed or invalid catalyst marker date")
                elif table in ("incentive_factors", "research_insights"):
                    if not event_ids:
                        return unavailable("Refused catalyst data without events")
                    for field in (
                        "active_event_ids",
                        "cited_event_ids",
                        "citation_ids",
                        "models_used",
                    ):
                        ids = row.get(field, [])
                        if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
                            return unavailable("Refused malformed catalyst references")
                        if field.endswith("event_ids") and not event_ids.issuperset(ids):
                            return unavailable("Refused unknown catalyst event reference")
                    if table == "incentive_factors":
                        cap = row["auto_leverage_multiplier_cap"]
                        if (
                            not _SYMBOL_RE.fullmatch(row["symbol"])
                            or isinstance(cap, bool)
                            or not 0.25 <= float(cap) <= 2.0
                            or (
                                row.get("archetype_hint") is not None
                                and not isinstance(row["archetype_hint"], str)
                            )
                        ):
                            return unavailable("Refused invalid catalyst factor")
    except (ValueError, KeyError, TypeError, OverflowError, OSError, RecursionError):
        return unavailable("Refused malformed catalyst export")

    return {
        **{k: raw[k] for k in keys},
        "schema_version": raw["schema_version"],
        "as_of_ns": as_of,
        "prewall_enforced": True,
        "category_counts": raw["category_counts"],
        "metadata": counts,
        "summary": _catalyst_summary(as_of, counts, len(raw["openbb_rows"])),
    }


def build_finos_catalyst_schedule_payload(
    schedule: CatalystScheduleV1 | None = None,
    *,
    as_of_ns: int | None = None,
    factors: Sequence[PrePlannedCatalystFactorV1 | Mapping[str, Any]] = (),
    research_insights: Sequence[Mapping[str, Any]] = (),
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build declarative `tier0.finos-catalyst-schedule.v1` JSON payload for OpenBB/FINOS."""
    from tier0_sota.provenance import PREWALL_FIT_MAX_UTC_NS

    resolved_as_of_ns = (
        schedule.as_of_ns
        if schedule is not None
        else (as_of_ns if as_of_ns is not None else PREWALL_FIT_MAX_UTC_NS)
    )
    prewall = schedule.prewall_enforced if schedule is not None else True
    assert_catalyst_pit_safe(
        known_at_ns=resolved_as_of_ns,
        as_of_ns=resolved_as_of_ns,
        prewall_enforced=prewall,
        context="build_finos_catalyst_schedule_payload",
    )

    resolved_schedule = schedule or build_catalyst_schedule(events=(), as_of_ns=resolved_as_of_ns)
    counts = dict(
        getattr(
            resolved_schedule, "metadata", {"unreadable_time_count": 0, "unreadable_items_count": 0}
        )
    )

    openbb_rows: list[dict[str, Any]] = []
    lwc_markers: list[dict[str, Any]] = []
    upstream_citations: list[dict[str, Any]] = []

    sorted_events = sorted(
        resolved_schedule.events,
        key=lambda item: (item.scheduled_date_utc, item.known_at_ns, item.event_id),
    )
    for ev in sorted_events:
        openbb_rows.append(
            {
                "event_id": ev.event_id,
                "symbol": ev.symbol,
                "sector": ev.sector,
                "category": ev.category.value,
                "sub_type": ev.sub_type,
                "title": ev.title,
                "scheduled_date_utc": ev.scheduled_date_utc.isoformat(),
                "known_at_ns": int(ev.known_at_ns),
                "direction": ev.direction.value,
                "impact_score": float(ev.impact_score),
                "binary_risk_flag": bool(ev.binary_risk_flag),
                "citation_id": ev.citation.citation_id,
            }
        )
        # lightweight-charts v5 stacks same-bar markers. Preserve their true second.
        marker_sec = int(ev.scheduled_date_utc.timestamp())
        lwc_markers.append(
            {
                "time": marker_sec,
                "position": "aboveBar" if ev.direction == CatalystDirection.SHORT else "belowBar",
                "color": "#ef5350"
                if ev.direction == CatalystDirection.SHORT
                else ("#26a69a" if ev.direction == CatalystDirection.LONG else "#ffa726"),
                "shape": "arrowDown"
                if ev.direction == CatalystDirection.SHORT
                else ("arrowUp" if ev.direction == CatalystDirection.LONG else "circle"),
                "text": f"{ev.symbol or ev.sector}: {ev.sub_type}",
                "event_id": ev.event_id,
                "category": ev.category.value,
            }
        )
    upstream_citations = [cit.model_dump(mode="json") for cit in resolved_schedule.citations]

    effective_factors = factors if sorted_events else ()
    if not effective_factors:
        sectors: dict[str, str] = {}
        for ev in sorted(sorted_events, key=lambda e: (-e.impact_score, e.event_id)):
            if ev.symbol is not None:
                sectors.setdefault(ev.symbol, ev.sector)
                if len(sectors) == 16:
                    break
        effective_factors = tuple(
            synthesize_preplanned_catalyst_factor(
                symbol=sym,
                sector=sec,
                events=resolved_schedule.events,
                as_of_ns=resolved_as_of_ns,
                prewall_enforced=prewall,
            )
            for sym, sec in sectors.items()
        )

    incentive_factors: list[dict[str, Any]] = []
    for fac in effective_factors:
        if isinstance(fac, PrePlannedCatalystFactorV1):
            incentive_factors.append(fac.model_dump(mode="json"))
        else:
            incentive_factors.append(dict(fac))

    effective_insights = research_insights if sorted_events else ()

    payload: dict[str, Any] = {
        "schema_version": FINOS_CATALYST_SCHEDULE_SCHEMA_VERSION,
        "as_of_ns": int(resolved_as_of_ns),
        "prewall_enforced": bool(prewall),
        "category_counts": dict(resolved_schedule.category_counts),
        "metadata": counts,
        "summary": _catalyst_summary(resolved_as_of_ns, counts, len(openbb_rows)),
        "openbb_rows": openbb_rows,
        "lwc_markers": lwc_markers,
        "incentive_factors": incentive_factors,
        "research_insights": [dict(ins) for ins in effective_insights],
        "upstream_citations": upstream_citations,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", "utf-8")
        os.replace(tmp, out)
    return payload


__all__ = [
    "CATALYST_SCHEDULE_SCHEMA_VERSION",
    "EFFECTIVE_PREWALL_NS",
    "FINOS_CATALYST_SCHEDULE_SCHEMA_VERSION",
    "MAX_PREWALL_DATE",
    "MAX_PREWALL_NS",
    "PEER_RESOLUTION_RECORD_SCHEMA_VERSION",
    "PREPLANNED_CATALYST_FACTOR_SCHEMA_VERSION",
    "CatalystCategory",
    "CatalystDirection",
    "CatalystEventV1",
    "CatalystScheduleV1",
    "PeerResolutionRecordV1",
    "PrePlannedCatalystFactorV1",
    "PreWallViolationError",
    "UpstreamCitationV1",
    "assert_catalyst_pit_safe",
    "build_catalyst_schedule",
    "read_finos_catalyst_schedule",
    "build_finos_catalyst_schedule_payload",
    "is_allowed_spdx_and_source",
    "persist_catalyst_schedule_duckdb",
    "synthesize_preplanned_catalyst_factor",
]
