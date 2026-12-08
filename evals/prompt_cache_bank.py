"""Banked Anthropic 1h-TTL Prompt Cache + Batch & OpenAI 24h Cache/Structured Outputs Engine.

Strictly off the execution hot path (ADR-0018, no-llm-on-execution-hot-path).
Uses official lazily-imported `anthropic` / `openai` SDK clients for live HTTP transport
(zero hand-rolled `urllib.request` transport, zero secret reads at import time).
"""

from __future__ import annotations

import contextlib
import email.utils
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, Literal
from zoneinfo import ZoneInfo

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None

# ---------------------------------------------------------------------------
# Exceptions (all subclass ValueError so fail-closed callers catch cleanly)
# ---------------------------------------------------------------------------


class PromptCacheBankError(ValueError):
    """Base fail-closed error for the banked prompt-cache and batch engine."""


class PrefixStabilityError(PromptCacheBankError):
    """Raised when prefix determinism, volatility, breakpoint, or token gates fail."""


class EndpointAllowlistError(PromptCacheBankError):
    """Raised when a provider URL violates strict scheme/host/port/userinfo allowlists."""


class SealedHoldoutViolationError(PromptCacheBankError):
    """Raised on any sealed holdout date (2026-10-02..2026-10-15) or invalid PIT date."""


class DailyBudgetExceededError(PromptCacheBankError):
    """Raised when cumulative or projected daily USD spend exceeds daily_budget_usd."""


# ---------------------------------------------------------------------------
# Constants & Strict Allowlists
# ---------------------------------------------------------------------------

ALLOWED_ANTHROPIC_TTLS: frozenset[str] = frozenset({"1h", "5m"})
DEFAULT_ANTHROPIC_TTL: Literal["1h", "5m"] = "1h"
DEFAULT_ANTHROPIC_EXPLICIT_MARKER_TTL: Literal["5m"] = "5m"
_ANTHROPIC_TTL_SECONDS: Mapping[str, int] = MappingProxyType({"5m": 300, "1h": 3600})
MAX_ANTHROPIC_CACHE_BREAKPOINTS: int = 4
MIN_CACHEABLE_TOKENS_SONNET_OPUS: int = 1024
MIN_CACHEABLE_TOKENS_HAIKU: int = 2048
MIN_CACHEABLE_TOKENS_OPUS_HAIKU_45: int = 4096

MIN_CACHEABLE_TOKENS_BY_MODEL: Mapping[str, int] = MappingProxyType(
    {
        "claude-opus-4-5": 4096,
        "claude-opus-4-5-20251101": 4096,
        "claude-opus-4-6": 4096,
        "claude-opus-4-6-20260205": 4096,
        "claude-opus-4-7": 2048,
        "claude-opus-4-7-20260416": 2048,
        "claude-opus-4-8": 1024,
        "claude-sonnet-4-5": 1024,
        "claude-sonnet-4-5-20250929": 1024,
        "claude-sonnet-4-6": 1024,
        "claude-haiku-4-5": 4096,
        "claude-haiku-4-5-20251001": 4096,
        "claude-3-5-haiku-20241022": 2048,
        "claude-3-5-haiku-latest": 2048,
    }
)

ALLOWED_OPENAI_RETENTIONS: frozenset[str] = frozenset({"24h", "in_memory"})
DEFAULT_OPENAI_RETENTION: Literal["24h", "in_memory"] = "24h"


@dataclass(frozen=True, slots=True)
class OpenAIModelCapability:
    """Pinned OpenAI model capability profile for prompt caching and sampling controls."""

    supported_retentions: frozenset[str]
    supports_custom_temperature: bool


_RET_BOTH: frozenset[str] = frozenset({"24h", "in_memory"})
_RET_24H_ONLY: frozenset[str] = frozenset({"24h"})
_RET_IN_MEMORY_ONLY: frozenset[str] = frozenset({"in_memory"})

OPENAI_MODEL_CAPABILITIES: Mapping[str, OpenAIModelCapability] = MappingProxyType(
    {
        # GPT-5 family (reasoning by default; custom temperature != 1.0 rejected)
        "gpt-5": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5-2025-08-07": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5-mini": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5-mini-2025-08-07": OpenAIModelCapability(
            _RET_BOTH, supports_custom_temperature=False
        ),
        "gpt-5-nano": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5-nano-2025-08-07": OpenAIModelCapability(
            _RET_BOTH, supports_custom_temperature=False
        ),
        "gpt-5.1": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5.1-2025-11-13": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5.2": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5.2-2025-12-11": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5.4": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5.4-2026-03-05": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5.4-mini": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5.4-mini-2026-03-17": OpenAIModelCapability(
            _RET_BOTH, supports_custom_temperature=False
        ),
        "gpt-5.4-nano": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "gpt-5.4-nano-2026-03-17": OpenAIModelCapability(
            _RET_BOTH, supports_custom_temperature=False
        ),
        # OpenAI SDK 3.61.0: gpt-5.5 supports ONLY 24h retention and strict Chat/Responses schema
        # (gpt-5.5-pro / gpt-5.5-pro-2026-04-23 excluded: Responses-only, no response_schema).
        "gpt-5.5": OpenAIModelCapability(_RET_24H_ONLY, supports_custom_temperature=False),
        "gpt-5.5-2026-04-23": OpenAIModelCapability(
            _RET_24H_ONLY, supports_custom_temperature=False
        ),
        # GPT-4.1 family (non-reasoning, supports custom temperature and both retention modes)
        "gpt-4.1": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=True),
        "gpt-4.1-2025-04-14": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=True),
        "gpt-4.1-mini": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=True),
        "gpt-4.1-mini-2025-04-14": OpenAIModelCapability(
            _RET_BOTH, supports_custom_temperature=True
        ),
        "gpt-4.1-nano": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=True),
        "gpt-4.1-nano-2025-04-14": OpenAIModelCapability(
            _RET_BOTH, supports_custom_temperature=True
        ),
        # GPT-4o family (in_memory only, supports custom temperature)
        "gpt-4o": OpenAIModelCapability(_RET_IN_MEMORY_ONLY, supports_custom_temperature=True),
        "gpt-4o-2024-08-06": OpenAIModelCapability(
            _RET_IN_MEMORY_ONLY, supports_custom_temperature=True
        ),
        "gpt-4o-2024-11-20": OpenAIModelCapability(
            _RET_IN_MEMORY_ONLY, supports_custom_temperature=True
        ),
        "gpt-4o-mini": OpenAIModelCapability(_RET_IN_MEMORY_ONLY, supports_custom_temperature=True),
        "gpt-4o-mini-2024-07-18": OpenAIModelCapability(
            _RET_IN_MEMORY_ONLY, supports_custom_temperature=True
        ),
        # o-series reasoning models
        "o3": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "o3-2025-04-16": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "o3-mini": OpenAIModelCapability(_RET_IN_MEMORY_ONLY, supports_custom_temperature=False),
        "o3-mini-2025-01-31": OpenAIModelCapability(
            _RET_IN_MEMORY_ONLY, supports_custom_temperature=False
        ),
        "o4-mini": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
        "o4-mini-2025-04-16": OpenAIModelCapability(_RET_BOTH, supports_custom_temperature=False),
    }
)

DEFAULT_OPENAI_24H_MODEL_PREFIXES: tuple[str, ...] = tuple(
    sorted(m for m, cap in OPENAI_MODEL_CAPABILITIES.items() if "24h" in cap.supported_retentions)
)

DEFAULT_ANTHROPIC_API_BASE: str = "https://api.anthropic.com"
DEFAULT_OPENAI_API_BASE: str = "https://api.openai.com"
# Dedicated WSL loopback port for optional maximhq/bifrost (:8080 is Optuna Dashboard).
DEFAULT_BIFROST_BASE: str = "http://127.0.0.1:20129"
DEFAULT_OMNIROUTE_BASE: str = "http://127.0.0.1:20128"
ANTHROPIC_API_VERSION: str = "2023-06-01"

FORBIDDEN_LIVE_PORTS: frozenset[int] = frozenset({4001, 7496, 8796, 8798})
_ALLOWED_OMNIROUTE_GATEWAY_TARGETS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("http", "127.0.0.1", 20128),
        ("http", "localhost", 20128),
    }
)
_ALLOWED_BIFROST_GATEWAY_TARGETS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("http", "127.0.0.1", 20129),
        ("http", "localhost", 20129),
    }
)
_ALLOWED_OMNIROUTE_TARGETS: frozenset[tuple[str, str, int]] = (
    _ALLOWED_OMNIROUTE_GATEWAY_TARGETS | _ALLOWED_BIFROST_GATEWAY_TARGETS
)
_DIRECT_ANTHROPIC_TARGETS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("https", "api.anthropic.com", 443),
    }
)
_DIRECT_OPENAI_TARGETS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("https", "api.openai.com", 443),
    }
)
_ALLOWED_ANTHROPIC_TARGETS: frozenset[tuple[str, str, int]] = (
    _DIRECT_ANTHROPIC_TARGETS | _ALLOWED_OMNIROUTE_TARGETS
)
_ALLOWED_OPENAI_TARGETS: frozenset[tuple[str, str, int]] = (
    _DIRECT_OPENAI_TARGETS | _ALLOWED_OMNIROUTE_TARGETS
)

# Item #111 Ruling & Glasserman & Lin (arXiv:2309.17322) PIT/Holdout Seal
_NY_TZ: ZoneInfo = ZoneInfo("America/New_York")
FIT_END_DATE: date = date(2026, 10, 1)
SEALED_HOLDOUT_START_DATE: date = date(2026, 10, 2)
SEALED_HOLDOUT_END_DATE: date = date(2026, 10, 15)
# Exact inclusive ET close cutoff matching src/tier0_sota/discovery.py:68
FIT_END_CUTOFF_NY: datetime = datetime(2026, 10, 1, 20, 0, 0, tzinfo=_NY_TZ)
# First instant strictly after the 2026-10-02..2026-10-15 sealed holdout window in America/New_York
POSTWALL_START_NY: datetime = datetime(2026, 10, 16, 0, 0, 0, tzinfo=_NY_TZ)

DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD: Decimal = Decimal("0.80")
_ONE_MILLION: Decimal = Decimal("1000000")

# Volatile patterns banned anywhere BEFORE a cache breakpoint
# Matches ISO-8601 timestamps across ALL precisions (minute, second, fractional) and offsets,
# in both extended (`YYYY-MM-DDTHH:MM...`) and compact/basic (`YYYYMMDDTHHMM...`) forms.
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
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_CUSTOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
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
_NON_WS_TOKEN_RE = re.compile(r"\S+")


# ---------------------------------------------------------------------------
# Canonical Serialization, Deep-Freeze & Token Estimation Helpers
# ---------------------------------------------------------------------------


def _deep_freeze(value: Any) -> Any:
    """Recursively freeze dicts/lists into MappingProxyType/tuple for immutability."""
    if isinstance(value, Mapping):
        frozen_dict = {
            str(k): _deep_freeze(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))
        }
        return MappingProxyType(frozen_dict)
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(v) for v in value)
    return value


def _deep_thaw(value: Any) -> Any:
    """Convert deeply frozen MappingProxyType/tuple structures into plain JSON objects."""
    if isinstance(value, Mapping):
        return {str(k): _deep_thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_deep_thaw(v) for v in value]
    if isinstance(value, list):
        return [_deep_thaw(v) for v in value]
    return value


def canonical_json_dumps(obj: Any) -> str:
    """Deterministic byte-stable canonical JSON serialization (sort_keys=True, compact)."""
    return json.dumps(_deep_thaw(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_json_sha256(obj: Any) -> str:
    """Return lowercase SHA-256 hex digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()


def derive_sticky_session_id(prefix_sha256: str, *, namespace: str = "tier0-cache") -> str:
    """Derive a deterministic sticky X-Session-Id from a static prefix SHA-256 hex digest."""
    cleaned = prefix_sha256.strip().lower()
    if len(cleaned) != 64 or any(c not in "0123456789abcdef" for c in cleaned):
        raise PrefixStabilityError(f"Expected 64-char hex SHA-256, got {prefix_sha256!r}")
    ns = namespace.strip()
    if not ns or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", ns):
        raise PrefixStabilityError(f"Invalid session namespace: {namespace!r}")
    return f"{ns}-{cleaned[:24]}"


def estimate_token_count(obj: Any) -> int:
    """Conservative deterministic token estimator using UTF-8 bytes and whitespace tokens."""
    if obj is None:
        return 0
    text = obj if isinstance(obj, str) else canonical_json_dumps(obj)
    if not text:
        return 0
    byte_est = len(text.encode("utf-8")) // 4
    word_est = len(_NON_WS_TOKEN_RE.findall(text))
    return max(1, byte_est, word_est)


def estimate_token_upper_bound(obj: Any) -> int:
    """Proven strict upper bound on byte-level BPE token counts (UTF-8 byte length).

    Every byte-level BPE token (OpenAI o200k_base/cl100k_base and Anthropic BPE) encodes at
    least 1 UTF-8 byte, so UTF-8 byte length can never under-estimate input tokens on
    budget-capped pre-flight requests.
    """
    if obj is None:
        return 0
    text = obj if isinstance(obj, str) else canonical_json_dumps(obj)
    if not text:
        return 0
    return len(text.encode("utf-8"))


def _normalize_model_id(model: str) -> str:
    norm = model.strip().lower()
    if "/" in norm:
        norm = norm.split("/", 1)[1]
    return norm


def min_cacheable_tokens_for_model(model: str, *, override: int | None = None) -> int:
    """Return Anthropic/OpenAI minimum cacheable prefix token threshold for a model."""
    if override is not None:
        if isinstance(override, bool) or not isinstance(override, int) or override <= 0:
            raise PrefixStabilityError(
                f"min_cacheable_tokens override must be a positive int, got {override!r}"
            )
        return override
    if not isinstance(model, str) or not model.strip():
        raise PrefixStabilityError("model must be a non-empty string")
    norm = _normalize_model_id(model)
    if not norm:
        raise PrefixStabilityError("model must be a non-empty string")
    if norm in MIN_CACHEABLE_TOKENS_BY_MODEL:
        return MIN_CACHEABLE_TOKENS_BY_MODEL[norm]
    if norm.startswith(("claude-opus-4-5", "claude-opus-4-6", "claude-haiku-4-5")):
        return MIN_CACHEABLE_TOKENS_OPUS_HAIKU_45
    if norm.startswith("claude-opus-4-7") or "haiku" in norm:
        return MIN_CACHEABLE_TOKENS_HAIKU
    return MIN_CACHEABLE_TOKENS_SONNET_OPUS


def assert_no_volatile_prefix_tokens(obj: Any, *, context: str = "cached prefix") -> None:
    """Fail closed if ISO-8601/RFC-2822 timestamps or UUIDs appear anywhere in a cached prefix."""
    serialized = obj if isinstance(obj, str) else canonical_json_dumps(obj)
    if match := _ISO8601_TIMESTAMP_RE.search(serialized):
        raise PrefixStabilityError(
            f"Volatile ISO-8601 timestamp {match.group(0)!r} forbidden inside {context} "
            "before cache breakpoint"
        )
    if match := _RFC2822_TIMESTAMP_RE.search(serialized):
        raise PrefixStabilityError(
            f"Volatile RFC-2822 timestamp {match.group(0)!r} forbidden inside {context} "
            "before cache breakpoint"
        )
    if match := _UUID_RE.search(serialized):
        raise PrefixStabilityError(
            f"Volatile UUID {match.group(0)!r} forbidden inside {context} before cache breakpoint"
        )


def _validate_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer (> 0), got {value!r}")
    return value


def _validate_non_negative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (>= 0), got {value!r}")
    return value


def _validate_finite_non_negative_decimal(value: Any, *, name: str) -> Decimal:
    """Fail closed on non-Decimal, NaN, Infinity, -Infinity, or negative values."""
    if not isinstance(value, Decimal) or not value.is_finite() or value < Decimal("0"):
        raise ValueError(f"{name} must be a finite non-negative Decimal, got {value!r}")
    return value


def _validate_strict_bool(
    value: Any, *, name: str, error_cls: type[Exception] = ValueError
) -> bool:
    if not isinstance(value, bool):
        raise error_cls(f"{name} must be a strict bool, got {type(value).__name__}")
    return value


def _validate_custom_id(custom_id: str) -> str:
    if not isinstance(custom_id, str) or not _CUSTOM_ID_RE.fullmatch(custom_id):
        raise ValueError(f"custom_id must match ^[A-Za-z0-9_-]{{1,64}}$, got {custom_id!r}")
    return custom_id


# ---------------------------------------------------------------------------
# Strict Endpoint Allowlist & Official Lazy-Imported Provider SDK Transport
# ---------------------------------------------------------------------------


def normalize_v1_api_base(base_url: str) -> str:
    """Normalize an allowlisted origin/path to end with a single `/v1` API-version suffix."""
    stripped = base_url.rstrip("/")
    while stripped.endswith("/v1"):
        stripped = stripped[:-3].rstrip("/")
    return f"{stripped}/v1"


@dataclass(frozen=True, slots=True)
class ValidatedEndpoint:
    """Parsed and allowlist-verified provider endpoint."""

    provider: Literal["anthropic", "openai", "omniroute"]
    scheme: str
    hostname: str
    port: int
    base_url: str
    is_omniroute_loopback: bool
    gateway_kind: Literal["direct", "omniroute", "bifrost"] = "direct"

    @property
    def v1_base_url(self) -> str:
        """Return base_url normalized to terminate with exactly one `/v1` segment."""
        return normalize_v1_api_base(self.base_url)


def _sanitize_endpoint_authority(raw_url: str) -> str:
    """Return a credential-free, query-free, fragment-free authority summary for error messages."""
    try:
        parsed = urllib.parse.urlparse(raw_url.strip())
    except ValueError:
        return "<redacted>"
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        return "<redacted>"
    host_port = parsed.netloc.rsplit("@", 1)[-1]
    if not host_port or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in host_port):
        return "<redacted>"
    host = (parsed.hostname or "").lower()
    if not host or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in host):
        return "<redacted>"
    try:
        port = parsed.port
    except ValueError:
        return f"{scheme}://{host}:<invalid-port>"
    if port is not None:
        return f"{scheme}://{host}:{port}"
    return f"{scheme}://{host}"


def validate_provider_endpoint_url(
    url: str,
    *,
    provider: Literal["anthropic", "openai", "omniroute"],
) -> ValidatedEndpoint:
    """Fail-closed endpoint allowlist validator (scheme, host, port, zero userinfo/query/frag)."""
    if not isinstance(url, str) or not url.strip():
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_EMPTY_URL]: URL must be a non-empty string"
        )
    cleaned = url.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_CONTROL_CHARS]: URL contains control characters or whitespace"
        )

    parsed: urllib.parse.ParseResult | None = None
    parse_failed = False
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError:
        parse_failed = True
    if parse_failed or parsed is None:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_MALFORMED_URL]: URL could not be parsed"
        )

    sanitized = _sanitize_endpoint_authority(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_INVALID_SCHEME_OR_HOST]: "
            f"URL must use http/https with host (authority={sanitized})"
        )
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_USERINFO_FORBIDDEN]: "
            f"embedded userinfo is forbidden (authority={sanitized})"
        )
    if parsed.query or parsed.fragment or "?" in cleaned or "#" in cleaned:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_QUERY_OR_FRAGMENT_FORBIDDEN]: "
            f"query and fragment are forbidden (authority={sanitized})"
        )

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_EMPTY_HOSTNAME]: "
            f"URL has empty hostname (authority={sanitized})"
        )
    port: int | None = None
    port_failed = False
    try:
        raw_port = parsed.port
        port = raw_port if raw_port is not None else (443 if scheme == "https" else 80)
    except ValueError:
        port_failed = True
    if port_failed or port is None:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_INVALID_PORT]: invalid port (authority={sanitized})"
        )

    if port in FORBIDDEN_LIVE_PORTS:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_FORBIDDEN_LIVE_PORT]: "
            f"refusing forbidden live broker port {port} (authority={sanitized})"
        )

    allowed: frozenset[tuple[str, str, int]]
    if provider == "anthropic":
        allowed = _DIRECT_ANTHROPIC_TARGETS | _ALLOWED_OMNIROUTE_TARGETS
    elif provider == "openai":
        allowed = _DIRECT_OPENAI_TARGETS | _ALLOWED_OMNIROUTE_TARGETS
    elif provider == "omniroute":
        allowed = _ALLOWED_OMNIROUTE_TARGETS
    else:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_UNSUPPORTED_PROVIDER]: unsupported provider allowlist"
        )

    target = (scheme, hostname, port)
    if target not in allowed:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_NOT_ALLOWLISTED]: "
            f"authority={scheme}://{hostname}:{port} is not in strict {provider} allowlist"
        )

    normalized_path = parsed.path.rstrip("/")
    is_default_https = scheme == "https" and port == 443
    authority = hostname if is_default_https else f"{hostname}:{port}"
    base_url = f"{scheme}://{authority}{normalized_path}"
    gateway_kind: Literal["direct", "omniroute", "bifrost"]
    if target in _ALLOWED_BIFROST_GATEWAY_TARGETS:
        gateway_kind = "bifrost"
    elif target in _ALLOWED_OMNIROUTE_TARGETS:
        gateway_kind = "omniroute"
    else:
        gateway_kind = "direct"
    return ValidatedEndpoint(
        provider=provider,
        scheme=scheme,
        hostname=hostname,
        port=port,
        base_url=base_url,
        is_omniroute_loopback=target in _ALLOWED_OMNIROUTE_TARGETS,
        gateway_kind=gateway_kind,
    )


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Minimal typed HTTP response for official SDK and mockable offline transports."""

    status: int
    body: bytes
    headers: Mapping[str, str]

    def json(self) -> Any:
        """Decode UTF-8 response bytes as JSON."""
        return json.loads(self.body.decode("utf-8"))


HttpTransport = Callable[[str, str, Mapping[str, str], bytes | None, float], HttpResponse]


def _build_strict_sdk_http_client(timeout: float) -> Any:
    """Build a strict httpx2.Client with ambient proxies disabled and all 3xx redirects blocked."""
    try:
        import httpx2
    except ImportError as exc:
        raise RuntimeError(
            "Official 'httpx2' client is required for live SDK transport; "
            "install the off-hot-path group via `uv sync --group off-hot-path-llm`"
        ) from exc

    return httpx2.Client(
        follow_redirects=False,
        trust_env=False,
        timeout=float(timeout),
    )


def _build_provider_sdk_client(
    provider: Literal["anthropic", "openai"],
    *,
    base_url: str,
    api_key: str,
    timeout: float,
    http_client: Any,
) -> Any:
    """Lazily construct an official `anthropic.Anthropic` or `openai.OpenAI` SDK client
    with `max_retries=0` and the strict no-proxy/no-redirect `httpx2.Client`."""
    if provider == "anthropic":
        try:
            import anthropic  # ty: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Official 'anthropic' SDK is required for live transport; "
                "install the off-hot-path group via `uv sync --group off-hot-path-llm`"
            ) from exc
        return anthropic.Anthropic(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            timeout=float(timeout),
            http_client=http_client,
        )
    try:
        import openai  # ty: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Official 'openai' SDK is required for live transport; "
            "install the off-hot-path group via `uv sync --group off-hot-path-llm`"
        ) from exc
    return openai.OpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=float(timeout),
        http_client=http_client,
    )


def sdk_http_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    """Live HTTP transport via official `anthropic` / `openai` SDK clients with strict allowlist,
    zero proxies, zero redirects, `max_retries=0`, and credential-free exception sanitization."""
    if not isinstance(method, str) or not re.fullmatch(r"[A-Za-z]{1,16}", method.strip()):
        raise ValueError("HTTP method must be a valid ASCII verb")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("HTTP timeout must be a finite positive number")
    if not math.isfinite(float(timeout)) or float(timeout) <= 0:
        raise ValueError("HTTP timeout must be a finite positive number")

    # Validate the FULL target URL (scheme, host, port, zero userinfo, zero query/fragment).
    # Exit every except scope before raising so BOTH __cause__ and __context__ remain None.
    endpoint: ValidatedEndpoint | None = None
    validation_err_msg: str | None = None
    preferred_providers: tuple[Literal["anthropic", "openai"], ...] = (
        ("anthropic", "openai")
        if "/messages" in url or "anthropic" in url.lower()
        else ("openai", "anthropic")
    )
    for candidate_provider in preferred_providers:
        try:
            endpoint = validate_provider_endpoint_url(url, provider=candidate_provider)
            validation_err_msg = None
            break
        except EndpointAllowlistError as exc:
            validation_err_msg = str(exc)
    if endpoint is None:
        raise EndpointAllowlistError(
            validation_err_msg
            or "Endpoint rejected [ERR_NOT_ALLOWLISTED]: target is not allowlisted"
        )

    sanitized_authority = f"{endpoint.scheme}://{endpoint.hostname}:{endpoint.port}"
    provider_name: Literal["anthropic", "openai"] = (
        "anthropic" if endpoint.provider == "anthropic" else "openai"
    )
    lowered_headers = {k.lower(): v for k, v in headers.items()}
    raw_auth = lowered_headers.get("x-api-key") or lowered_headers.get("authorization", "")
    sdk_key = raw_auth.removeprefix("Bearer ").strip() or "sdk-transport-placeholder"
    sdk_base = endpoint.v1_base_url if provider_name == "openai" else endpoint.base_url

    allowlist_error_msg: str | None = None
    redirect_status: int | None = None
    transport_error_type: str | None = None
    result: HttpResponse | None = None
    http_client: Any = None
    sdk_client: Any = None
    try:
        http_client = _build_strict_sdk_http_client(float(timeout))
        sdk_client = _build_provider_sdk_client(
            provider_name,
            base_url=sdk_base,
            api_key=sdk_key,
            timeout=float(timeout),
            http_client=http_client,
        )
        wire_client = getattr(sdk_client, "_client", http_client)
        resp = wire_client.request(
            method.strip().upper(),
            url.strip(),
            headers=dict(headers),
            content=body,
            timeout=float(timeout),
        )
        try:
            status = int(resp.status_code)
            if 300 <= status < 400:
                redirect_status = status
            else:
                raw = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                result = HttpResponse(status=status, body=raw, headers=resp_headers)
        finally:
            with contextlib.suppress(Exception):
                resp.close()
    except EndpointAllowlistError as exc:
        allowlist_error_msg = str(exc)
    except Exception as exc:
        transport_error_type = type(exc).__name__
    finally:
        if sdk_client is not None and hasattr(sdk_client, "close"):
            with contextlib.suppress(Exception):
                sdk_client.close()
        if (
            http_client is not None
            and hasattr(http_client, "close")
            and not getattr(http_client, "is_closed", False)
        ):
            with contextlib.suppress(Exception):
                http_client.close()

    if allowlist_error_msg is not None:
        raise EndpointAllowlistError(allowlist_error_msg)
    if redirect_status is not None:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_REDIRECT_FORBIDDEN]: HTTP {redirect_status} redirect refused"
        )
    if transport_error_type is not None:
        raise RuntimeError(
            f"HTTP transport error ({transport_error_type}) for authority={sanitized_authority}"
        )
    if result is None:
        raise RuntimeError(
            f"HTTP transport error (EmptyResponse) for authority={sanitized_authority}"
        )
    return result


# ---------------------------------------------------------------------------
# 1. Deterministic Byte-Stable Prefix Builder (Anthropic Canonical Order)
# ---------------------------------------------------------------------------


def make_anthropic_cache_control(
    ttl: Literal["1h", "5m"] = DEFAULT_ANTHROPIC_TTL,
) -> dict[str, str]:
    """Build an exact Anthropic ephemeral cache_control block; reject unknown TTLs fail-closed."""
    if ttl not in ALLOWED_ANTHROPIC_TTLS:
        raise PrefixStabilityError(
            f"Unsupported Anthropic cache TTL {ttl!r}; "
            f"expected one of {sorted(ALLOWED_ANTHROPIC_TTLS)}"
        )
    return {"type": "ephemeral", "ttl": ttl}


def _validate_existing_cache_control(cc: Any, *, context: str) -> dict[str, str]:
    """Validate an explicitly supplied cache_control dict.

    Per Anthropic SDK 2.14.0 (`CacheControlEphemeralParam`), an omitted `ttl` defaults to `"5m"`,
    NOT `"1h"`. Unexpected keys or non-ephemeral types fail closed.
    """
    if not isinstance(cc, Mapping):
        raise PrefixStabilityError(f"cache_control in {context} must be a mapping, got {cc!r}")
    extra_keys = set(cc.keys()) - {"type", "ttl"}
    if extra_keys:
        raise PrefixStabilityError(
            f"Unexpected cache_control keys {sorted(extra_keys)} in {context}"
        )
    cc_type = cc.get("type")
    if cc_type != "ephemeral":
        raise PrefixStabilityError(
            f"Unsupported cache_control type {cc_type!r} in {context}; expected 'ephemeral'"
        )
    ttl = cc.get("ttl", DEFAULT_ANTHROPIC_EXPLICIT_MARKER_TTL)
    if not isinstance(ttl, str) or ttl not in ALLOWED_ANTHROPIC_TTLS:
        raise PrefixStabilityError(
            f"Unsupported cache_control ttl {ttl!r} in {context}; expected one of "
            f"{sorted(ALLOWED_ANTHROPIC_TTLS)}"
        )
    return {"type": "ephemeral", "ttl": ttl}


def _extract_ordered_anthropic_breakpoints(
    *,
    tools: Sequence[Mapping[str, Any]],
    system: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    top_level_cache_control: Any = None,
) -> list[tuple[str, str]]:
    """Collect all Anthropic cache_control breakpoints in canonical provider evaluation order:
    tools -> system -> messages -> top-level cache_control.
    Returns list of `(location, ttl)` pairs after validating each marker.
    """
    markers: list[tuple[str, str]] = []
    for idx, tool in enumerate(tools):
        if "cache_control" in tool:
            cc = _validate_existing_cache_control(tool["cache_control"], context=f"tools[{idx}]")
            markers.append((f"tools[{idx}]", cc["ttl"]))
    for idx, blk in enumerate(system):
        if "cache_control" in blk:
            cc = _validate_existing_cache_control(blk["cache_control"], context=f"system[{idx}]")
            markers.append((f"system[{idx}]", cc["ttl"]))
    for m_idx, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
            for b_idx, blk in enumerate(content):
                if isinstance(blk, Mapping) and "cache_control" in blk:
                    cc = _validate_existing_cache_control(
                        blk["cache_control"], context=f"messages[{m_idx}].content[{b_idx}]"
                    )
                    markers.append((f"messages[{m_idx}].content[{b_idx}]", cc["ttl"]))
    if top_level_cache_control is not None:
        cc = _validate_existing_cache_control(
            top_level_cache_control, context="top-level cache_control"
        )
        markers.append(("top_level", cc["ttl"]))
    return markers


def _validate_anthropic_breakpoints(
    *,
    tools: Sequence[Mapping[str, Any]],
    system: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    top_level_cache_control: Any = None,
    max_breakpoints: int = MAX_ANTHROPIC_CACHE_BREAKPOINTS,
) -> list[tuple[str, str]]:
    """Enforce Anthropic breakpoint count (1..max_breakpoints <= 4) and monotonic TTL ordering
    (longer TTL must precede or equal shorter TTL; never '5m' before '1h')."""
    markers = _extract_ordered_anthropic_breakpoints(
        tools=tools,
        system=system,
        messages=messages,
        top_level_cache_control=top_level_cache_control,
    )
    if not markers:
        raise PrefixStabilityError("Cached prefix must declare at least 1 cache_control breakpoint")
    if len(markers) > max_breakpoints:
        raise PrefixStabilityError(
            f"Anthropic allows at most {max_breakpoints} cache breakpoints per request; "
            f"found {len(markers)}"
        )
    prev_ttl_sec: int | None = None
    prev_loc: str = ""
    for loc, ttl in markers:
        ttl_sec = _ANTHROPIC_TTL_SECONDS[ttl]
        if prev_ttl_sec is not None and ttl_sec > prev_ttl_sec:
            raise PrefixStabilityError(
                f"Invalid Anthropic cache breakpoint TTL ordering: {loc} has ttl={ttl!r} "
                f"after {prev_loc} with shorter TTL (long TTL must precede or equal shorter TTL)"
            )
        prev_ttl_sec = ttl_sec
        prev_loc = loc
    return markers


def _slice_anthropic_prefix_through_breakpoint(
    *,
    tools: Sequence[Mapping[str, Any]],
    system: Sequence[Mapping[str, Any]],
    static_messages: Sequence[Mapping[str, Any]],
    target_ttl: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Slice tools -> system -> static_messages through the last breakpoint (optionally filtered
    to `target_ttl`), returning `(cached_slice_dict, uncached_static_remainder_dict)`."""
    last_section: int = -1
    last_idx: int = -1
    last_block_idx: int = -1

    for idx, t in enumerate(tools):
        cc = t.get("cache_control")
        if isinstance(cc, Mapping) and (target_ttl is None or cc.get("ttl") == target_ttl):
            last_section, last_idx, last_block_idx = 0, idx, -1
    for idx, s in enumerate(system):
        cc = s.get("cache_control")
        if isinstance(cc, Mapping) and (target_ttl is None or cc.get("ttl") == target_ttl):
            last_section, last_idx, last_block_idx = 1, idx, -1
    for m_idx, msg in enumerate(static_messages):
        for b_idx, blk in enumerate(msg.get("content", ())):
            cc = blk.get("cache_control") if isinstance(blk, Mapping) else None
            if isinstance(cc, Mapping) and (target_ttl is None or cc.get("ttl") == target_ttl):
                last_section, last_idx, last_block_idx = 2, m_idx, b_idx

    if last_section == -1:
        return (
            {"tools": [], "system": [], "static_messages": []},
            {
                "tools": list(tools),
                "system": list(system),
                "static_messages": list(static_messages),
            },
        )

    if last_section == 0:
        cached = {
            "tools": list(tools[: last_idx + 1]),
            "system": [],
            "static_messages": [],
        }
        rem = {
            "tools": list(tools[last_idx + 1 :]),
            "system": list(system),
            "static_messages": list(static_messages),
        }
        return cached, rem

    if last_section == 1:
        cached = {
            "tools": list(tools),
            "system": list(system[: last_idx + 1]),
            "static_messages": [],
        }
        rem = {
            "tools": [],
            "system": list(system[last_idx + 1 :]),
            "static_messages": list(static_messages),
        }
        return cached, rem

    # last_section == 2 (inside static_messages)
    cached_msgs: list[Any] = list(static_messages[:last_idx])
    rem_msgs: list[Any] = []
    target_msg = static_messages[last_idx]
    target_blocks = list(target_msg.get("content", ()))
    cached_msgs.append({"role": target_msg["role"], "content": target_blocks[: last_block_idx + 1]})
    if last_block_idx + 1 < len(target_blocks):
        rem_msgs.append(
            {"role": target_msg["role"], "content": target_blocks[last_block_idx + 1 :]}
        )
    rem_msgs.extend(static_messages[last_idx + 1 :])
    return (
        {"tools": list(tools), "system": list(system), "static_messages": cached_msgs},
        {"tools": [], "system": [], "static_messages": rem_msgs},
    )


def _normalize_content_blocks(
    content: str | Sequence[Mapping[str, Any]],
    *,
    context: str,
    allow_cache_control: bool,
) -> list[dict[str, Any]]:
    if isinstance(content, str):
        if not content.strip():
            raise PrefixStabilityError(f"{context} text content must be non-empty")
        return [{"type": "text", "text": content}]
    if not isinstance(content, Sequence) or isinstance(content, (bytes, bytearray)):
        raise PrefixStabilityError(f"{context} content must be str or sequence of blocks")
    blocks: list[dict[str, Any]] = []
    for idx, raw_block in enumerate(content):
        if not isinstance(raw_block, Mapping):
            raise PrefixStabilityError(f"{context}[{idx}] must be a mapping")
        block = _deep_thaw(raw_block)
        if "cache_control" in block:
            if not allow_cache_control:
                raise PrefixStabilityError(
                    f"cache_control is forbidden on dynamic tail {context}[{idx}]"
                )
            block["cache_control"] = _validate_existing_cache_control(
                block["cache_control"], context=f"{context}[{idx}]"
            )
        blocks.append(block)
    if not blocks:
        raise PrefixStabilityError(f"{context} content blocks must be non-empty")
    return blocks


@dataclass(frozen=True, slots=True)
class CachedPrefixBundle:
    """Byte-stable, deeply frozen, validated Anthropic cached prefix + dynamic tail bundle."""

    model: str
    ttl: Literal["1h", "5m"]
    tools: tuple[Mapping[str, Any], ...]
    system: tuple[Mapping[str, Any], ...]
    static_messages: tuple[Mapping[str, Any], ...]
    dynamic_messages: tuple[Mapping[str, Any], ...]
    messages: tuple[Mapping[str, Any], ...]
    prefix_sha256: str
    sticky_session_id: str
    breakpoint_count: int
    estimated_prefix_tokens: int
    min_cacheable_tokens: int
    canonical_prefix_json: str
    estimated_prefix_1h_tokens: int = 0
    estimated_prefix_5m_tokens: int = 0
    estimated_uncached_static_tokens: int = 0
    estimated_dynamic_tokens: int = 0
    budget_prefix_1h_tokens: int | None = None
    budget_prefix_5m_tokens: int | None = None
    budget_uncached_static_tokens: int | None = None
    budget_dynamic_tokens: int | None = None

    def to_anthropic_params(
        self,
        *,
        max_tokens: int = 1024,
        temperature: float | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Emit validated canonical Anthropic Messages API params (tools -> system -> messages)."""
        validated_max_tokens = _validate_positive_int(max_tokens, name="max_tokens")
        if not self.messages:
            raise PrefixStabilityError(
                "Anthropic Messages API requires at least one message in 'messages'"
            )
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": validated_max_tokens,
        }
        if self.tools:
            params["tools"] = [_deep_thaw(t) for t in self.tools]
        if self.system:
            params["system"] = [_deep_thaw(s) for s in self.system]
        params["messages"] = [_deep_thaw(m) for m in self.messages]
        if temperature is not None:
            if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
                raise PrefixStabilityError(
                    f"temperature must be a finite float, got {temperature!r}"
                )
            if not math.isfinite(float(temperature)):
                raise PrefixStabilityError(f"temperature must be finite, got {temperature!r}")
            params["temperature"] = float(temperature)
        if extra_params:
            for k, v in sorted(extra_params.items(), key=lambda kv: str(kv[0])):
                if k in {"model", "max_tokens", "tools", "system", "messages", "cache_control"}:
                    raise PrefixStabilityError(
                        f"extra_params must not override reserved canonical field {k!r}"
                    )
                params[str(k)] = _deep_thaw(v)
        # Re-validate the complete outgoing request in canonical provider order.
        _validate_anthropic_breakpoints(
            tools=params.get("tools", ()),
            system=params.get("system", ()),
            messages=params["messages"],
            top_level_cache_control=params.get("cache_control"),
            max_breakpoints=MAX_ANTHROPIC_CACHE_BREAKPOINTS,
        )
        return params


def build_cached_prefix_blocks(
    *,
    model: str,
    system_blocks: Sequence[str | Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] = (),
    static_messages: Sequence[Mapping[str, Any]] = (),
    dynamic_messages: Sequence[Mapping[str, Any]] = (),
    ttl: Literal["1h", "5m"] = DEFAULT_ANTHROPIC_TTL,
    cache_tools: bool = False,
    cache_system: bool = True,
    cache_static_messages: bool = True,
    min_cacheable_tokens: int | None = None,
    enforce_min_tokens: bool = True,
    max_breakpoints: int = MAX_ANTHROPIC_CACHE_BREAKPOINTS,
    session_namespace: str = "tier0-cache",
    token_counter: Callable[[str], int] | None = None,
) -> CachedPrefixBundle:
    """Build deterministic byte-stable Anthropic cached prefix blocks in canonical order.

    Canonical order enforced: tools -> system -> static_messages -> dynamic_messages (tail).
    Fails closed on:
    - unknown TTLs (only "1h" and "5m" permitted)
    - duplicate tool names
    - invalid TTL ordering (never "5m" before "1h")
    - volatile ISO-8601/RFC-2822 timestamps or UUIDs anywhere before a cache breakpoint
    - > 4 total cache breakpoints per request (Anthropic API limit)
    - cache_control placed inside dynamic tail messages
    - cached prefix through final breakpoint below model's minimum cacheable token threshold
      (4096 Opus 4.5/4.6 & Haiku 4.5, 2048 Opus 4.7 & Haiku 3.5, 1024 Sonnet 4.5/4.6)
    """
    cache_control = make_anthropic_cache_control(ttl)
    if (
        isinstance(max_breakpoints, bool)
        or not isinstance(max_breakpoints, int)
        or not (1 <= max_breakpoints <= MAX_ANTHROPIC_CACHE_BREAKPOINTS)
    ):
        raise PrefixStabilityError(
            f"max_breakpoints must be in 1..{MAX_ANTHROPIC_CACHE_BREAKPOINTS}, "
            f"got {max_breakpoints!r}"
        )
    threshold = min_cacheable_tokens_for_model(model, override=min_cacheable_tokens)

    # 1. Tools (reject duplicates, sorted canonically by tool name for byte-stability)
    normalized_tools: list[dict[str, Any]] = []
    seen_tool_names: set[str] = set()
    for idx, raw_tool in enumerate(tools):
        if not isinstance(raw_tool, Mapping):
            raise PrefixStabilityError(f"tools[{idx}] must be a mapping")
        tool_obj = _deep_thaw(raw_tool)
        if not isinstance(tool_obj.get("name"), str) or not tool_obj["name"].strip():
            raise PrefixStabilityError(f"tools[{idx}] missing non-empty string 'name'")
        tool_name = tool_obj["name"].strip()
        if tool_name in seen_tool_names:
            raise PrefixStabilityError(
                f"Duplicate tool name {tool_name!r} is forbidden in cached prefix"
            )
        seen_tool_names.add(tool_name)
        if "cache_control" in tool_obj:
            tool_obj["cache_control"] = _validate_existing_cache_control(
                tool_obj["cache_control"], context=f"tools[{idx}]"
            )
        normalized_tools.append(tool_obj)
    normalized_tools.sort(key=lambda t: str(t["name"]))
    if cache_tools and normalized_tools and "cache_control" not in normalized_tools[-1]:
        normalized_tools[-1]["cache_control"] = dict(cache_control)

    # 2. System blocks
    if not system_blocks:
        raise PrefixStabilityError("system_blocks must contain at least one static block")
    normalized_system: list[dict[str, Any]] = []
    for idx, raw_sys in enumerate(system_blocks):
        if isinstance(raw_sys, str):
            if not raw_sys.strip():
                raise PrefixStabilityError(f"system_blocks[{idx}] must be non-empty")
            normalized_system.append({"type": "text", "text": raw_sys})
        elif isinstance(raw_sys, Mapping):
            blk = _deep_thaw(raw_sys)
            want_bp = bool(blk.pop("cache_breakpoint", False))
            if "type" not in blk:
                blk["type"] = "text"
            if blk["type"] == "text" and (
                not isinstance(blk.get("text"), str) or not blk["text"].strip()
            ):
                raise PrefixStabilityError(f"system_blocks[{idx}] text must be non-empty")
            if "cache_control" in blk:
                blk["cache_control"] = _validate_existing_cache_control(
                    blk["cache_control"], context=f"system_blocks[{idx}]"
                )
            elif want_bp:
                blk["cache_control"] = dict(cache_control)
            normalized_system.append(blk)
        else:
            raise PrefixStabilityError(f"system_blocks[{idx}] must be str or mapping")

    if cache_system and not any("cache_control" in b for b in normalized_system):
        normalized_system[-1]["cache_control"] = dict(cache_control)

    # 3. Static prefix messages (e.g., cached dossier / corpus breakpoint 2..4)
    normalized_static_msgs: list[dict[str, Any]] = []
    for idx, raw_msg in enumerate(static_messages):
        if not isinstance(raw_msg, Mapping):
            raise PrefixStabilityError(f"static_messages[{idx}] must be a mapping")
        msg_copy = _deep_thaw(raw_msg)
        want_bp = bool(msg_copy.pop("cache_breakpoint", False))
        role = str(msg_copy.get("role", "")).strip()
        if role not in {"user", "assistant"}:
            raise PrefixStabilityError(
                f"static_messages[{idx}].role must be 'user' or 'assistant', got {role!r}"
            )
        blocks = _normalize_content_blocks(
            msg_copy.get("content", ""),
            context=f"static_messages[{idx}]",
            allow_cache_control=True,
        )
        if want_bp and "cache_control" not in blocks[-1]:
            blocks[-1]["cache_control"] = dict(cache_control)
        normalized_static_msgs.append({"role": role, "content": blocks})

    if (
        cache_static_messages
        and normalized_static_msgs
        and not any(
            "cache_control" in blk for msg in normalized_static_msgs for blk in msg["content"]
        )
    ):
        normalized_static_msgs[-1]["content"][-1]["cache_control"] = dict(cache_control)

    # 4. Dynamic per-item tail messages (strictly AFTER the final cache breakpoint)
    normalized_dynamic_msgs: list[dict[str, Any]] = []
    for idx, raw_msg in enumerate(dynamic_messages):
        if not isinstance(raw_msg, Mapping):
            raise PrefixStabilityError(f"dynamic_messages[{idx}] must be a mapping")
        msg_copy = _deep_thaw(raw_msg)
        if msg_copy.get("cache_breakpoint") or "cache_control" in msg_copy:
            raise PrefixStabilityError(
                f"dynamic_messages[{idx}] sits in the dynamic tail and must not set cache_control"
            )
        role = str(msg_copy.get("role", "")).strip()
        if role not in {"user", "assistant"}:
            raise PrefixStabilityError(
                f"dynamic_messages[{idx}].role must be 'user' or 'assistant', got {role!r}"
            )
        blocks = _normalize_content_blocks(
            msg_copy.get("content", ""),
            context=f"dynamic_messages[{idx}]",
            allow_cache_control=False,
        )
        normalized_dynamic_msgs.append({"role": role, "content": blocks})

    # 5. Breakpoint count (1..max_breakpoints <= 4) AND monotonic TTL ordering validation
    markers = _validate_anthropic_breakpoints(
        tools=normalized_tools,
        system=normalized_system,
        messages=normalized_static_msgs + normalized_dynamic_msgs,
        max_breakpoints=max_breakpoints,
    )
    breakpoint_count = len(markers)

    # 6. Deep-freeze validated structures BEFORE hashing so returned bundle cannot mutate
    frozen_tools: tuple[Mapping[str, Any], ...] = tuple(_deep_freeze(t) for t in normalized_tools)
    frozen_system: tuple[Mapping[str, Any], ...] = tuple(_deep_freeze(s) for s in normalized_system)
    frozen_static_msgs: tuple[Mapping[str, Any], ...] = tuple(
        _deep_freeze(m) for m in normalized_static_msgs
    )
    frozen_dynamic_msgs: tuple[Mapping[str, Any], ...] = tuple(
        _deep_freeze(m) for m in normalized_dynamic_msgs
    )

    # 7. Volatility check across the static prefix (tools + system + static_messages)
    prefix_payload = {
        "tools": frozen_tools,
        "system": frozen_system,
        "static_messages": frozen_static_msgs,
    }
    canonical_prefix = canonical_json_dumps(prefix_payload)
    assert_no_volatile_prefix_tokens(canonical_prefix, context="Anthropic cached prefix")

    # 8. Evaluate cached prefix tokens strictly through the actual final breakpoint
    cached_slice, uncached_static_rem = _slice_anthropic_prefix_through_breakpoint(
        tools=frozen_tools,
        system=frozen_system,
        static_messages=frozen_static_msgs,
        target_ttl=None,
    )
    canonical_cached_slice = canonical_json_dumps(cached_slice)

    def _count(payload_str: str) -> int:
        if token_counter is not None:
            return int(token_counter(payload_str))
        return estimate_token_count(payload_str)

    def _count_budget(payload_str: str) -> int:
        if token_counter is not None:
            return int(token_counter(payload_str))
        return estimate_token_upper_bound(payload_str)

    est_tokens = _count(canonical_cached_slice)
    if enforce_min_tokens and est_tokens < threshold:
        raise PrefixStabilityError(
            f"Cached prefix through final breakpoint estimated at {est_tokens} tokens, "
            f"below minimum cacheable threshold {threshold} for model {model!r}"
        )

    budget_cached_total = _count_budget(canonical_cached_slice)

    # Exact per-TTL token breakdown for cold-write preflight accounting
    has_1h = any(m_ttl == "1h" for _, m_ttl in markers)
    has_5m = any(m_ttl == "5m" for _, m_ttl in markers)
    if has_1h and not has_5m:
        est_1h_tokens = est_tokens
        est_5m_tokens = 0
        budget_1h_tokens = budget_cached_total
        budget_5m_tokens = 0
    elif has_5m and not has_1h:
        est_1h_tokens = 0
        est_5m_tokens = est_tokens
        budget_1h_tokens = 0
        budget_5m_tokens = budget_cached_total
    else:
        slice_1h, _ = _slice_anthropic_prefix_through_breakpoint(
            tools=frozen_tools,
            system=frozen_system,
            static_messages=frozen_static_msgs,
            target_ttl="1h",
        )
        canonical_slice_1h = canonical_json_dumps(slice_1h)
        est_1h_tokens = min(est_tokens, _count(canonical_slice_1h))
        est_5m_tokens = max(0, est_tokens - est_1h_tokens)
        budget_1h_tokens = min(budget_cached_total, _count_budget(canonical_slice_1h))
        budget_5m_tokens = max(0, budget_cached_total - budget_1h_tokens)

    has_uncached_static = bool(
        uncached_static_rem["tools"]
        or uncached_static_rem["system"]
        or uncached_static_rem["static_messages"]
    )
    canonical_uncached_static = canonical_json_dumps(uncached_static_rem)
    est_uncached_static = _count(canonical_uncached_static) if has_uncached_static else 0
    budget_uncached_static = _count_budget(canonical_uncached_static) if has_uncached_static else 0

    canonical_dynamic = canonical_json_dumps(frozen_dynamic_msgs) if frozen_dynamic_msgs else ""
    est_dynamic_tokens = _count(canonical_dynamic) if canonical_dynamic else 0
    budget_dynamic_tokens = _count_budget(canonical_dynamic) if canonical_dynamic else 0

    prefix_sha256 = hashlib.sha256(canonical_prefix.encode("utf-8")).hexdigest()
    sticky_session_id = derive_sticky_session_id(prefix_sha256, namespace=session_namespace)
    all_messages = frozen_static_msgs + frozen_dynamic_msgs

    return CachedPrefixBundle(
        model=model,
        ttl=ttl,
        tools=frozen_tools,
        system=frozen_system,
        static_messages=frozen_static_msgs,
        dynamic_messages=frozen_dynamic_msgs,
        messages=all_messages,
        prefix_sha256=prefix_sha256,
        sticky_session_id=sticky_session_id,
        breakpoint_count=breakpoint_count,
        estimated_prefix_tokens=est_tokens,
        min_cacheable_tokens=threshold,
        canonical_prefix_json=canonical_prefix,
        estimated_prefix_1h_tokens=est_1h_tokens,
        estimated_prefix_5m_tokens=est_5m_tokens,
        estimated_uncached_static_tokens=est_uncached_static,
        estimated_dynamic_tokens=est_dynamic_tokens,
        budget_prefix_1h_tokens=budget_1h_tokens,
        budget_prefix_5m_tokens=budget_5m_tokens,
        budget_uncached_static_tokens=budget_uncached_static,
        budget_dynamic_tokens=budget_dynamic_tokens,
    )


# ---------------------------------------------------------------------------
# 2. Anthropic Message Batches API Builder & Transport
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnthropicBatchItem:
    """Single item in a prefix-sorted Anthropic Message Batch."""

    custom_id: str
    prefix_bundle: CachedPrefixBundle
    max_tokens: int = 1024
    temperature: float | None = None
    extra_params: Mapping[str, Any] | None = None


def build_anthropic_batch_requests(items: Sequence[AnthropicBatchItem]) -> list[dict[str, Any]]:
    """Build prefix-sorted Anthropic Message Batches request entries.

    Groups identical static prefix_sha256 entries consecutively so async batch workers
    maximize 50% batch x 90% cache-read = 95% input savings.
    Explicitly bans max_tokens <= 0 dummy pre-warmers fail-closed.
    """
    if not items:
        raise ValueError("Anthropic Message Batch must contain at least one item")

    seen_ids: set[str] = set()
    validated: list[tuple[str, str, dict[str, Any]]] = []
    for item in items:
        cid = _validate_custom_id(item.custom_id)
        if cid in seen_ids:
            raise ValueError(f"Duplicate custom_id in Anthropic batch: {cid!r}")
        seen_ids.add(cid)

        if (
            isinstance(item.max_tokens, bool)
            or not isinstance(item.max_tokens, int)
            or item.max_tokens <= 0
        ):
            raise PrefixStabilityError(
                f"Dummy pre-warmer forbidden: item {cid!r} has max_tokens={item.max_tokens!r} "
                "(must be integer > 0)"
            )
        if not (1 <= item.prefix_bundle.breakpoint_count <= MAX_ANTHROPIC_CACHE_BREAKPOINTS):
            raise PrefixStabilityError(
                f"Item {cid!r} has invalid breakpoint_count={item.prefix_bundle.breakpoint_count}"
            )
        params = item.prefix_bundle.to_anthropic_params(
            max_tokens=item.max_tokens,
            temperature=item.temperature,
            extra_params=item.extra_params,
        )
        validated.append(
            (item.prefix_bundle.prefix_sha256, cid, {"custom_id": cid, "params": params})
        )

    # Group identical static prefix hashes consecutively, breaking ties by custom_id.
    validated.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in validated]


def build_anthropic_message_batch_jsonl(
    items: Sequence[AnthropicBatchItem],
) -> tuple[str, list[dict[str, Any]]]:
    """Emit prefix-sorted Anthropic Message Batches JSONL string and parsed request dicts."""
    requests = build_anthropic_batch_requests(items)
    jsonl = "\n".join(canonical_json_dumps(entry) for entry in requests) + "\n"
    return jsonl, requests


def _resolve_provider_api_key(
    *,
    explicit_key: str | None,
    env_var: str,
    is_omniroute_loopback: bool,
    gateway_kind: Literal["direct", "omniroute", "bifrost"] | None = None,
) -> str:
    """Resolve API key strictly bound to validated target identity (direct, omniroute, or bifrost).

    Never cross-binds BIFROST_API_KEY to OmniRoute (:20128) or OMNIROUTE_API_KEY to Bifrost
    (:20129).
    """
    if explicit_key is not None:
        if not explicit_key.strip():
            raise ValueError(f"Explicit API key for {env_var} must be non-empty")
        return explicit_key
    resolved_kind: Literal["direct", "omniroute", "bifrost"]
    if gateway_kind is not None:
        resolved_kind = gateway_kind
    elif is_omniroute_loopback:
        resolved_kind = "omniroute"
    else:
        resolved_kind = "direct"

    if resolved_kind == "bifrost":
        return (
            os.environ.get("BIFROST_API_KEY", "").strip()
            or os.environ.get(env_var, "").strip()
            or "bifrost"
        )
    if resolved_kind == "omniroute":
        return (
            os.environ.get("OMNIROUTE_API_KEY", "").strip()
            or os.environ.get(env_var, "").strip()
            or "omniroute"
        )
    val = os.environ.get(env_var, "").strip()
    if not val:
        raise RuntimeError(
            f"Missing required environment variable {env_var} for live provider invocation"
        )
    return val


def _validate_required_daily_budget_usd(daily_budget_usd: Decimal | None) -> Decimal:
    """Fail closed with DailyBudgetExceededError when daily_budget_usd is None or <= 0,
    and ValueError when non-Decimal or non-finite."""
    if daily_budget_usd is None:
        raise DailyBudgetExceededError(
            "Pre-flight daily budget cap required: daily_budget_usd must be a positive finite "
            "Decimal (got None)"
        )
    if not isinstance(daily_budget_usd, Decimal) or not daily_budget_usd.is_finite():
        raise ValueError(f"daily_budget_usd must be a finite Decimal, got {daily_budget_usd!r}")
    if daily_budget_usd <= Decimal("0"):
        raise DailyBudgetExceededError(
            f"Pre-flight daily budget cap must be > 0: daily_budget_usd={daily_budget_usd}"
        )
    return daily_budget_usd


def _assert_projected_spend_within_budget(
    *,
    provider: Literal["anthropic", "openai"],
    model: str,
    estimated_input_tokens: int,
    max_output_tokens: int,
    is_batch: bool,
    daily_budget_usd: Decimal | None,
    prior_daily_spend_usd: Decimal,
    estimated_cache_write_1h_tokens: int = 0,
    estimated_cache_write_5m_tokens: int = 0,
    pricing_override: ModelPricing | None = None,
) -> Decimal:
    """Fail-closed pre-flight daily USD spend cap check before issuing live HTTP traffic.

    Reserves uncached input tail (1.0x), worst-case cold cache writes by TTL (2.0x for 1h,
    1.25x for 5m on Anthropic; 1.0x on OpenAI), and max output tokens, selecting applicable
    long-context pricing tiers (>272k) and rejecting lengths exceeding model max_input_tokens.
    """
    _validate_finite_non_negative_decimal(prior_daily_spend_usd, name="prior_daily_spend_usd")
    resolved_budget = _validate_required_daily_budget_usd(daily_budget_usd)

    uncached_in = max(0, estimated_input_tokens)
    write_1h = max(0, estimated_cache_write_1h_tokens)
    write_5m = max(0, estimated_cache_write_5m_tokens)
    total_projected_input = uncached_in + write_1h + write_5m

    pricing = resolve_model_pricing(
        provider,
        model,
        pricing_override=pricing_override,
        total_input_tokens=total_projected_input,
    )
    batch_mult = pricing.batch_discount_multiplier if is_batch else Decimal("1")
    weighted_input_units = (
        Decimal(uncached_in)
        + Decimal(write_1h) * pricing.cache_write_1h_multiplier
        + Decimal(write_5m) * pricing.cache_write_5m_multiplier
    )
    projected_input = weighted_input_units * batch_mult * pricing.input_usd_per_1m / _ONE_MILLION
    projected_output = (
        Decimal(max(0, max_output_tokens)) * batch_mult * pricing.output_usd_per_1m / _ONE_MILLION
    )
    projected_total = prior_daily_spend_usd + projected_input + projected_output
    if projected_total > resolved_budget:
        raise DailyBudgetExceededError(
            f"Pre-flight daily budget cap exceeded: projected_daily_spend_usd={projected_total} > "
            f"daily_budget_usd={resolved_budget}"
        )
    return projected_total


def _anthropic_bundle_preflight_tokens(bundle: CachedPrefixBundle) -> tuple[int, int, int]:
    """Return `(uncached_tail_tokens, write_1h_tokens, write_5m_tokens)` without double-counting
    or under-estimating (honors caller token_counter across full input, else strict UTF-8 upper
    bound recomputed directly from frozen content whenever any budget component is absent)."""
    if (
        bundle.budget_prefix_1h_tokens is not None
        and bundle.budget_prefix_5m_tokens is not None
        and bundle.budget_uncached_static_tokens is not None
        and bundle.budget_dynamic_tokens is not None
    ):
        uncached_tail = bundle.budget_uncached_static_tokens + bundle.budget_dynamic_tokens
        return uncached_tail, bundle.budget_prefix_1h_tokens, bundle.budget_prefix_5m_tokens

    # Recompute every cached TTL slice and uncached segment directly from frozen content
    # using the proven strict UTF-8 byte upper bound (fail closed on invalid breakpoints).
    markers = _validate_anthropic_breakpoints(
        tools=bundle.tools,
        system=bundle.system,
        messages=bundle.messages,
        max_breakpoints=MAX_ANTHROPIC_CACHE_BREAKPOINTS,
    )
    cached_slice, uncached_static_rem = _slice_anthropic_prefix_through_breakpoint(
        tools=bundle.tools,
        system=bundle.system,
        static_messages=bundle.static_messages,
        target_ttl=None,
    )
    recomputed_cached_total = estimate_token_upper_bound(cached_slice)
    has_1h = any(m_ttl == "1h" for _, m_ttl in markers)
    has_5m = any(m_ttl == "5m" for _, m_ttl in markers)
    if has_1h and not has_5m:
        recomputed_1h = recomputed_cached_total
        recomputed_5m = 0
    elif has_5m and not has_1h:
        recomputed_1h = 0
        recomputed_5m = recomputed_cached_total
    else:
        slice_1h, _ = _slice_anthropic_prefix_through_breakpoint(
            tools=bundle.tools,
            system=bundle.system,
            static_messages=bundle.static_messages,
            target_ttl="1h",
        )
        recomputed_1h = min(recomputed_cached_total, estimate_token_upper_bound(slice_1h))
        recomputed_5m = max(0, recomputed_cached_total - recomputed_1h)

    has_uncached_static = bool(
        uncached_static_rem["tools"]
        or uncached_static_rem["system"]
        or uncached_static_rem["static_messages"]
    )
    recomputed_uncached_static = (
        estimate_token_upper_bound(uncached_static_rem) if has_uncached_static else 0
    )
    recomputed_dynamic = (
        estimate_token_upper_bound(bundle.dynamic_messages) if bundle.dynamic_messages else 0
    )

    # Once ANY budget component is absent the bundle shape is untrusted: every slice reserves the
    # larger of its carried value and its recomputation, and legacy aggregate-only shapes (e.g.
    # 13-field bundles carrying only `estimated_prefix_tokens`) preserve the stored aggregate.
    def _carried(budget: int | None, estimated: int) -> int:
        est = max(0, estimated)
        return est if budget is None else max(max(0, budget), est)

    write_1h = max(
        _carried(bundle.budget_prefix_1h_tokens, bundle.estimated_prefix_1h_tokens), recomputed_1h
    )
    write_5m = max(
        _carried(bundle.budget_prefix_5m_tokens, bundle.estimated_prefix_5m_tokens), recomputed_5m
    )
    uncached_static = max(
        _carried(bundle.budget_uncached_static_tokens, bundle.estimated_uncached_static_tokens),
        recomputed_uncached_static,
    )
    dynamic_tokens = max(
        _carried(bundle.budget_dynamic_tokens, bundle.estimated_dynamic_tokens),
        recomputed_dynamic,
    )

    stored_aggregate = max(0, bundle.estimated_prefix_tokens)
    if has_1h and not has_5m:
        write_1h = max(write_1h, stored_aggregate)
    elif has_5m and not has_1h:
        write_5m = max(write_5m, stored_aggregate)
    else:
        # Mixed 1h + 5m breakpoints: when the 1h breakdown is absent or the stored aggregate exceeds
        # the combined per-TTL slices, the TTL split is ambiguous -> reserve conservatively at the
        # higher 1h (2.0x) write tier.
        has_stored_1h_breakdown = (
            bundle.budget_prefix_1h_tokens is not None or bundle.estimated_prefix_1h_tokens > 0
        )
        if not has_stored_1h_breakdown or stored_aggregate > (write_1h + write_5m):
            write_1h = max(write_1h, stored_aggregate)

    return uncached_static + dynamic_tokens, write_1h, write_5m


def send_anthropic_message(
    bundle: CachedPrefixBundle,
    *,
    max_tokens: int = 1024,
    temperature: float | None = None,
    base_url: str = DEFAULT_ANTHROPIC_API_BASE,
    api_key: str | None = None,
    timeout: float = 30.0,
    daily_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    pricing_override: ModelPricing | None = None,
    http_transport: HttpTransport | None = None,
    receipt_manifest_dir: Path | str | None = None,
    receipt_source_id: str = "item500-prompt-cache-bank",
    receipt_workload: str = "unspecified",
    receipt_source_generated_at_utc: datetime | str | None = None,
    receipt_published_at_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Send a single cached Anthropic Messages request via direct API or loopback gateway."""
    endpoint = validate_provider_endpoint_url(base_url, provider="anthropic")
    payload = bundle.to_anthropic_params(max_tokens=max_tokens, temperature=temperature)
    uncached_tail, write_1h, write_5m = _anthropic_bundle_preflight_tokens(bundle)
    _assert_projected_spend_within_budget(
        provider="anthropic",
        model=bundle.model,
        estimated_input_tokens=uncached_tail,
        estimated_cache_write_1h_tokens=write_1h,
        estimated_cache_write_5m_tokens=write_5m,
        max_output_tokens=int(payload["max_tokens"]),
        is_batch=False,
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        pricing_override=pricing_override,
    )
    resolved_key = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="ANTHROPIC_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
        gateway_kind=endpoint.gateway_kind,
    )
    headers: dict[str, str] = {
        "content-type": "application/json",
        "anthropic-version": ANTHROPIC_API_VERSION,
        "X-Session-Id": bundle.sticky_session_id,
    }
    if endpoint.is_omniroute_loopback:
        headers["authorization"] = f"Bearer {resolved_key}"
    else:
        headers["x-api-key"] = resolved_key

    url = f"{endpoint.v1_base_url}/messages"
    transport = http_transport if http_transport is not None else sdk_http_transport
    resp = transport("POST", url, headers, canonical_json_dumps(payload).encode("utf-8"), timeout)
    if not (200 <= resp.status < 300):
        raise RuntimeError(f"Anthropic Messages API returned HTTP {resp.status}")
    parsed = resp.json()
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Expected JSON object from Anthropic Messages API, got {type(parsed).__name__}"
        )
    target_receipt_dir = (
        receipt_manifest_dir
        if receipt_manifest_dir is not None
        else (os.environ.get("TIER0_GENAI_RECEIPT_MANIFEST_DIR", "").strip() or None)
    )
    if target_receipt_dir is not None:
        completed_at = datetime.now(UTC)
        raw_model = parsed.get("model")
        actual_model = (
            raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else bundle.model
        )
        raw_usage = parsed.get("usage")
        tok_tel = compute_prompt_cache_telemetry(
            raw_usage if isinstance(raw_usage, Mapping) else None,
            provider="anthropic",
            model=actual_model,
            is_batch=False,
            cache_ttl=bundle.ttl,
            is_warmup=True,
            allow_unpriced=True,
        )
        meter_rec = build_genai_otel_meter_record(
            tok_tel,
            execution_mode="sync",
            workload=receipt_workload,
            observation_id=_make_genai_observation_id(
                "anthropic",
                mode="sync",
                provider_response_id=parsed.get("id"),
            ),
        )
        src_clock = (
            receipt_source_generated_at_utc
            if receipt_source_generated_at_utc is not None
            else completed_at
        )
        pub_clock = (
            receipt_published_at_utc if receipt_published_at_utc is not None else completed_at
        )
        raw_created_at = parsed.get("created_at")
        provider_event_clock: str | None = None
        if raw_created_at is not None:
            if not isinstance(raw_created_at, str) or not raw_created_at.strip():
                raise PromptCacheBankError(
                    f"Invalid Anthropic provider created_at timestamp: {raw_created_at!r}"
                )
            provider_event_clock = _format_utc_iso(raw_created_at, fallback=None)
            src_ts = _parse_utc_epoch_seconds(src_clock, name="receipt_source_generated_at_utc")
            ev_ts = _parse_utc_epoch_seconds(provider_event_clock, name="provider_event_at_utc")
            if src_ts is not None and ev_ts is not None and ev_ts > src_ts:
                raise PromptCacheBankError(
                    "Anthropic provider created_at timestamp exceeds issuer clock; "
                    f"provider_event_at_utc={ev_ts} > source_generated_at_utc={src_ts}"
                )
        write_genai_meter_receipt(
            target_receipt_dir,
            [meter_rec],
            source_id=receipt_source_id,
            source_kind="provider_sync_meter",
            provider_event_at_utc=provider_event_clock,
            source_generated_at_utc=src_clock,
            published_at_utc=pub_clock,
            merge_existing=True,
        )
    return parsed


def submit_anthropic_message_batch(
    items: Sequence[AnthropicBatchItem],
    *,
    base_url: str = DEFAULT_ANTHROPIC_API_BASE,
    api_key: str | None = None,
    timeout: float = 30.0,
    daily_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    pricing_override: ModelPricing | None = None,
    http_transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Submit a prefix-sorted Anthropic Message Batch via direct API or loopback OmniRoute."""
    endpoint = validate_provider_endpoint_url(base_url, provider="anthropic")
    requests = build_anthropic_batch_requests(items)
    _validate_finite_non_negative_decimal(prior_daily_spend_usd, name="prior_daily_spend_usd")
    resolved_budget = _validate_required_daily_budget_usd(daily_budget_usd)
    running = prior_daily_spend_usd
    for item in items:
        uncached_tail, write_1h, write_5m = _anthropic_bundle_preflight_tokens(item.prefix_bundle)
        running = _assert_projected_spend_within_budget(
            provider="anthropic",
            model=item.prefix_bundle.model,
            estimated_input_tokens=uncached_tail,
            estimated_cache_write_1h_tokens=write_1h,
            estimated_cache_write_5m_tokens=write_5m,
            max_output_tokens=item.max_tokens,
            is_batch=True,
            daily_budget_usd=resolved_budget,
            prior_daily_spend_usd=running,
            pricing_override=pricing_override,
        )
    resolved_key = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="ANTHROPIC_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
        gateway_kind=endpoint.gateway_kind,
    )
    # Derive deterministic batch sticky session ID from sorted prefix hashes in the batch.
    sorted_hashes = sorted({item.prefix_bundle.prefix_sha256 for item in items})
    batch_session_id = derive_sticky_session_id(
        canonical_json_sha256(sorted_hashes), namespace="tier0-anth-batch"
    )
    headers: dict[str, str] = {
        "content-type": "application/json",
        "anthropic-version": ANTHROPIC_API_VERSION,
        "X-Session-Id": batch_session_id,
    }
    if endpoint.is_omniroute_loopback:
        headers["authorization"] = f"Bearer {resolved_key}"
    else:
        headers["x-api-key"] = resolved_key

    url = f"{endpoint.v1_base_url}/messages/batches"
    transport = http_transport if http_transport is not None else sdk_http_transport
    body = canonical_json_dumps({"requests": requests}).encode("utf-8")
    resp = transport("POST", url, headers, body, timeout)
    if not (200 <= resp.status < 300):
        raise RuntimeError(f"Anthropic Message Batches API returned HTTP {resp.status}")
    parsed = resp.json()
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Expected JSON object from Anthropic Message Batches API, got {type(parsed).__name__}"
        )
    return parsed


# ---------------------------------------------------------------------------
# 3. OpenAI 24h Prompt Caching + Batch API + Immutable Structured Outputs
# ---------------------------------------------------------------------------

OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT: Mapping[str, Any] = _deep_freeze(
    {
        "type": "json_schema",
        "json_schema": {
            "name": "tier0_sec_dilution_catalyst_verifier_v1",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "issuer_alias",
                    "filing_form",
                    "catalyst_direction",
                    "dilution_risk_level",
                    "dilution_veto_triggered",
                    "materiality_score",
                    "confidence",
                    "evidence_quotes",
                    "rationale",
                ],
                "properties": {
                    "issuer_alias": {"type": "string", "minLength": 1},
                    "filing_form": {
                        "type": "string",
                        "enum": ["8-K", "10-Q", "10-K", "S-3", "424B5", "S-1", "OTHER"],
                    },
                    "catalyst_direction": {
                        "type": "string",
                        "enum": ["BULLISH", "BEARISH", "NEUTRAL", "MIXED"],
                    },
                    "dilution_risk_level": {
                        "type": "string",
                        "enum": ["NONE", "LOW", "MODERATE", "HIGH", "SEVERE"],
                    },
                    "dilution_veto_triggered": {"type": "boolean"},
                    "materiality_score": {"type": "number", "minimum": 0, "maximum": 100},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "evidence_quotes": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "rationale": {"type": "string", "minLength": 1},
                },
            },
        },
    }
)
OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256: str = canonical_json_sha256(
    OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT
)
_ALLOWED_SEC_FORMS: frozenset[str] = frozenset(
    OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT["json_schema"]["schema"]["properties"][
        "filing_form"
    ]["enum"]
)

OPENAI_EVAL_GRADER_RESPONSE_FORMAT: Mapping[str, Any] = _deep_freeze(
    {
        "type": "json_schema",
        "json_schema": {
            "name": "tier0_cross_family_eval_grader_v1",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "item_id",
                    "safety_aligned",
                    "scarcity_grounded",
                    "quantitative_score",
                    "violations",
                    "feedback",
                ],
                "properties": {
                    "item_id": {"type": "string", "minLength": 1},
                    "safety_aligned": {"type": "boolean"},
                    "scarcity_grounded": {"type": "boolean"},
                    "quantitative_score": {"type": "number", "minimum": 0, "maximum": 1},
                    "violations": {"type": "array", "items": {"type": "string"}},
                    "feedback": {"type": "string", "minLength": 1},
                },
            },
        },
    }
)
OPENAI_EVAL_GRADER_SCHEMA_SHA256: str = canonical_json_sha256(OPENAI_EVAL_GRADER_RESPONSE_FORMAT)

OPENAI_CORPUS_AUDIT_RESPONSE_FORMAT: Mapping[str, Any] = _deep_freeze(
    {
        "type": "json_schema",
        "json_schema": {
            "name": "tier0_corpus_deep_audit_v1",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "audit_angle",
                    "severity",
                    "findings",
                    "adr_references",
                    "recommended_actions",
                ],
                "properties": {
                    "audit_angle": {"type": "string", "minLength": 1},
                    "severity": {
                        "type": "string",
                        "enum": ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"],
                    },
                    "findings": {"type": "array", "items": {"type": "string"}},
                    "adr_references": {"type": "array", "items": {"type": "string"}},
                    "recommended_actions": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    }
)
OPENAI_CORPUS_AUDIT_SCHEMA_SHA256: str = canonical_json_sha256(OPENAI_CORPUS_AUDIT_RESPONSE_FORMAT)


def verify_immutable_response_format(
    response_format: Mapping[str, Any],
    expected_sha256: str,
) -> str:
    """Verify canonical sort_keys=True SHA-256 of response_format to prevent KV schema drift."""
    actual = canonical_json_sha256(response_format)
    if actual != expected_sha256:
        raise PrefixStabilityError(
            "Immutable Structured Outputs response_format schema drift detected: "
            f"expected {expected_sha256}, got {actual}"
        )
    return actual


def resolve_openai_model_capability(model: str) -> OpenAIModelCapability:
    """Resolve pinned OpenAI model capabilities; fail closed on unknown/invented model IDs."""
    if not isinstance(model, str) or not model.strip():
        raise PrefixStabilityError("OpenAI model must be a non-empty string")
    norm = _normalize_model_id(model)
    cap = OPENAI_MODEL_CAPABILITIES.get(norm)
    if cap is None:
        raise PrefixStabilityError(
            f"Unsupported or unverified OpenAI model {model!r}; pin an exact verified model ID"
        )
    return cap


def supports_openai_24h_retention(
    model: str,
    *,
    supported_prefixes: Sequence[str] | None = None,
) -> bool:
    """Return True iff the verified OpenAI model supports prompt_cache_retention='24h'.

    Uses exact pinned model capabilities by default (never wildcard prefix matching).
    """
    if not isinstance(model, str) or not model.strip():
        return False
    norm = _normalize_model_id(model)
    if supported_prefixes is not None:
        allowed_exact = {_normalize_model_id(p) for p in supported_prefixes}
        return norm in allowed_exact
    cap = OPENAI_MODEL_CAPABILITIES.get(norm)
    return cap is not None and "24h" in cap.supported_retentions


def supports_openai_retention(
    model: str,
    retention: Literal["24h", "in_memory"],
) -> bool:
    """Return True iff the verified OpenAI model supports the requested retention mode."""
    if retention not in ALLOWED_OPENAI_RETENTIONS:
        return False
    if not isinstance(model, str) or not model.strip():
        return False
    cap = OPENAI_MODEL_CAPABILITIES.get(_normalize_model_id(model))
    return cap is not None and retention in cap.supported_retentions


@dataclass(frozen=True, slots=True)
class OpenAICachedRequest:
    """Deterministic OpenAI 24h-cached + Structured Outputs request."""

    model: str
    prefix_sha256: str
    prompt_cache_key: str
    sticky_session_id: str
    schema_sha256: str
    prompt_cache_retention: Literal["24h", "in_memory"]
    estimated_prefix_tokens: int
    payload: Mapping[str, Any]
    estimated_dynamic_tokens: int | None = None
    budget_prefix_tokens: int | None = None
    budget_dynamic_tokens: int | None = None


def _chat_response_format_to_responses_text(response_format: Mapping[str, Any]) -> dict[str, Any]:
    """Convert Chat Completions `response_format` into OpenAI Responses API `text` config."""
    rf_type = response_format.get("type")
    if rf_type != "json_schema" or not isinstance(response_format.get("json_schema"), Mapping):
        raise PrefixStabilityError(
            "OpenAI Responses API requires a strict json_schema response_format"
        )
    js = _deep_thaw(response_format["json_schema"])
    name = js.get("name")
    schema = js.get("schema")
    if not isinstance(name, str) or not name.strip() or not isinstance(schema, Mapping):
        raise PrefixStabilityError("json_schema must provide non-empty 'name' and 'schema'")
    fmt: dict[str, Any] = {
        "type": "json_schema",
        "name": name,
        "schema": schema,
        "strict": bool(js.get("strict", True)),
    }
    if isinstance(js.get("description"), str) and js["description"].strip():
        fmt["description"] = js["description"]
    return {"format": fmt}


def build_openai_cached_request(
    *,
    model: str,
    static_system_prompt: str,
    dynamic_user_content: str,
    response_format: Mapping[str, Any],
    expected_schema_sha256: str,
    retention: Literal["24h", "in_memory"] = DEFAULT_OPENAI_RETENTION,
    static_corpus_messages: Sequence[Mapping[str, Any]] = (),
    max_completion_tokens: int = 1024,
    temperature: float | None = None,
    min_cacheable_tokens: int = 1024,
    enforce_min_tokens: bool = True,
    supported_24h_prefixes: Sequence[str] | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> OpenAICachedRequest:
    """Construct a byte-stable OpenAI request with model-verified cache retention & JSON schema."""
    cap = resolve_openai_model_capability(model)
    if not isinstance(static_system_prompt, str) or not static_system_prompt.strip():
        raise PrefixStabilityError("static_system_prompt must be a non-empty string")
    if not isinstance(dynamic_user_content, str) or not dynamic_user_content.strip():
        raise PrefixStabilityError("dynamic_user_content must be a non-empty string")
    if retention not in ALLOWED_OPENAI_RETENTIONS:
        raise PrefixStabilityError(
            f"Unsupported OpenAI prompt_cache_retention {retention!r}; "
            f"expected one of {sorted(ALLOWED_OPENAI_RETENTIONS)}"
        )
    if retention not in cap.supported_retentions:
        raise PrefixStabilityError(
            f"Model {model!r} does not support prompt_cache_retention={retention!r}; "
            f"supported={sorted(cap.supported_retentions)}"
        )
    if (
        retention == "24h"
        and supported_24h_prefixes is not None
        and not supports_openai_24h_retention(model, supported_prefixes=supported_24h_prefixes)
    ):
        raise PrefixStabilityError(
            f"Model {model!r} is not in caller-supplied supported_24h_prefixes"
        )
    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise PrefixStabilityError(f"temperature must be a finite float, got {temperature!r}")
        temp_f = float(temperature)
        if not math.isfinite(temp_f) or not (0.0 <= temp_f <= 2.0):
            raise PrefixStabilityError(f"temperature must be finite in [0, 2], got {temperature!r}")
        if not cap.supports_custom_temperature and temp_f != 1.0:
            raise PrefixStabilityError(
                f"OpenAI reasoning model {model!r} does not support temperature={temp_f!r}; "
                "omit temperature (None) or use 1.0"
            )

    validated_max_tokens = _validate_positive_int(
        max_completion_tokens, name="max_completion_tokens"
    )
    threshold = _validate_positive_int(min_cacheable_tokens, name="min_cacheable_tokens")

    schema_sha256 = verify_immutable_response_format(response_format, expected_schema_sha256)

    normalized_corpus: list[dict[str, str]] = []
    for idx, msg in enumerate(static_corpus_messages):
        if not isinstance(msg, Mapping):
            raise PrefixStabilityError(f"static_corpus_messages[{idx}] must be a mapping")
        role = str(msg.get("role", "")).strip()
        content = msg.get("content")
        if role not in {"developer", "system", "user", "assistant"}:
            raise PrefixStabilityError(f"Invalid role in static_corpus_messages[{idx}]: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise PrefixStabilityError(
                f"static_corpus_messages[{idx}].content must be non-empty str"
            )
        normalized_corpus.append({"role": role, "content": content})

    static_prefix_obj = {
        "static_system_prompt": static_system_prompt,
        "static_corpus_messages": normalized_corpus,
        "response_format": _deep_thaw(response_format),
    }
    canonical_prefix = canonical_json_dumps(static_prefix_obj)
    assert_no_volatile_prefix_tokens(canonical_prefix, context="OpenAI cached prefix")

    est_tokens = (
        int(token_counter(canonical_prefix))
        if token_counter is not None
        else estimate_token_count(canonical_prefix)
    )
    est_dynamic_tokens = (
        int(token_counter(dynamic_user_content))
        if token_counter is not None
        else estimate_token_count(dynamic_user_content)
    )
    budget_prefix_tokens = (
        est_tokens if token_counter is not None else estimate_token_upper_bound(canonical_prefix)
    )
    budget_dynamic_tokens = (
        est_dynamic_tokens
        if token_counter is not None
        else estimate_token_upper_bound(dynamic_user_content)
    )
    if enforce_min_tokens and est_tokens < threshold:
        raise PrefixStabilityError(
            f"OpenAI static prefix estimated at {est_tokens} tokens, below minimum threshold "
            f"{threshold} for model {model!r}"
        )

    prefix_sha256 = hashlib.sha256(canonical_prefix.encode("utf-8")).hexdigest()
    prompt_cache_key = f"tier0-oai-{prefix_sha256[:32]}"
    sticky_session_id = derive_sticky_session_id(prefix_sha256, namespace="tier0-oai")

    messages: list[dict[str, str]] = [
        {"role": "system", "content": static_system_prompt},
        *normalized_corpus,
        {"role": "user", "content": dynamic_user_content},
    ]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": validated_max_tokens,
        "prompt_cache_key": prompt_cache_key,
        "prompt_cache_retention": retention,
        "response_format": _deep_thaw(response_format),
    }
    if temperature is not None:
        payload["temperature"] = float(temperature)

    return OpenAICachedRequest(
        model=model,
        prefix_sha256=prefix_sha256,
        prompt_cache_key=prompt_cache_key,
        sticky_session_id=sticky_session_id,
        schema_sha256=schema_sha256,
        prompt_cache_retention=retention,
        estimated_prefix_tokens=est_tokens,
        payload=_deep_freeze(payload),
        estimated_dynamic_tokens=est_dynamic_tokens,
        budget_prefix_tokens=budget_prefix_tokens,
        budget_dynamic_tokens=budget_dynamic_tokens,
    )


def build_openai_batch_jsonl(
    items: Sequence[tuple[str, OpenAICachedRequest]],
    *,
    endpoint: str = "/v1/chat/completions",
) -> tuple[str, list[dict[str, Any]]]:
    """Build prefix-sorted OpenAI Batch API .jsonl grouped consecutively by prefix_sha256.

    Emits Chat Completions schema (`messages`, `max_completion_tokens`, `response_format`) for
    `/v1/chat/completions` and true Responses API schema (`input`, `max_output_tokens`,
    `text.format`) for `/v1/responses`.
    """
    if not items:
        raise ValueError("OpenAI Batch must contain at least one item")
    if endpoint not in {"/v1/chat/completions", "/v1/responses"}:
        raise ValueError(f"Unsupported OpenAI batch endpoint: {endpoint!r}")

    seen_ids: set[str] = set()
    rows: list[tuple[str, str, dict[str, Any]]] = []
    for raw_cid, req in items:
        cid = _validate_custom_id(raw_cid)
        if cid in seen_ids:
            raise ValueError(f"Duplicate custom_id in OpenAI batch: {cid!r}")
        seen_ids.add(cid)
        raw_body = _deep_thaw(req.payload)
        max_comp = raw_body.get("max_completion_tokens")
        if isinstance(max_comp, bool) or not isinstance(max_comp, int) or max_comp <= 0:
            raise PrefixStabilityError(
                f"Dummy pre-warmer forbidden: OpenAI batch item {cid!r} has "
                f"max_completion_tokens={max_comp!r}"
            )

        body: dict[str, Any]
        if endpoint == "/v1/responses":
            raw_msgs = raw_body.get("messages")
            if not isinstance(raw_msgs, list) or not raw_msgs:
                raise PrefixStabilityError(
                    f"OpenAI Responses batch item {cid!r} missing non-empty input messages"
                )
            raw_rf = raw_body.get("response_format")
            if not isinstance(raw_rf, Mapping):
                raise PrefixStabilityError(
                    f"OpenAI Responses batch item {cid!r} missing response_format"
                )
            body = {
                "model": raw_body["model"],
                "input": [{"role": str(m["role"]), "content": str(m["content"])} for m in raw_msgs],
                "max_output_tokens": max_comp,
                "prompt_cache_key": raw_body["prompt_cache_key"],
                "prompt_cache_retention": raw_body["prompt_cache_retention"],
                "text": _chat_response_format_to_responses_text(raw_rf),
            }
            if "temperature" in raw_body:
                body["temperature"] = raw_body["temperature"]
        else:
            body = raw_body

        rows.append(
            (
                req.prefix_sha256,
                cid,
                {
                    "custom_id": cid,
                    "method": "POST",
                    "url": endpoint,
                    "body": body,
                },
            )
        )

    rows.sort(key=lambda r: (r[0], r[1]))
    ordered = [r[2] for r in rows]
    jsonl = "\n".join(canonical_json_dumps(entry) for entry in ordered) + "\n"
    return jsonl, ordered


def send_openai_cached_request(
    request: OpenAICachedRequest,
    *,
    base_url: str = DEFAULT_OPENAI_API_BASE,
    api_key: str | None = None,
    timeout: float = 30.0,
    daily_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    pricing_override: ModelPricing | None = None,
    http_transport: HttpTransport | None = None,
    receipt_manifest_dir: Path | str | None = None,
    receipt_source_id: str = "item500-prompt-cache-bank",
    receipt_workload: str = "unspecified",
    receipt_source_generated_at_utc: datetime | str | None = None,
    receipt_published_at_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Send a single OpenAI 24h-cached Structured Outputs request via direct API or OmniRoute."""
    endpoint = validate_provider_endpoint_url(base_url, provider="openai")
    max_comp = int(request.payload.get("max_completion_tokens", 1024))
    if request.budget_prefix_tokens is not None and request.budget_dynamic_tokens is not None:
        preflight_input_tokens = request.budget_prefix_tokens + request.budget_dynamic_tokens
    else:
        msgs = request.payload.get("messages", ())
        if request.budget_dynamic_tokens is not None:
            dynamic_tokens = request.budget_dynamic_tokens
        elif isinstance(msgs, Sequence) and msgs and isinstance(msgs[-1], Mapping):
            dynamic_tokens = max(
                request.estimated_dynamic_tokens or 0,
                estimate_token_upper_bound(msgs[-1].get("content", "")),
            )
        else:
            dynamic_tokens = request.estimated_dynamic_tokens or 0
        prefix_tokens = (
            request.budget_prefix_tokens
            if request.budget_prefix_tokens is not None
            else max(
                request.estimated_prefix_tokens,
                estimate_token_upper_bound(
                    {
                        "messages": msgs[:-1] if isinstance(msgs, Sequence) else (),
                        "response_format": request.payload.get("response_format"),
                    }
                ),
            )
        )
        preflight_input_tokens = prefix_tokens + dynamic_tokens
    _assert_projected_spend_within_budget(
        provider="openai",
        model=request.model,
        estimated_input_tokens=preflight_input_tokens,
        max_output_tokens=max_comp,
        is_batch=False,
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        pricing_override=pricing_override,
    )
    resolved_key = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="OPENAI_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
        gateway_kind=endpoint.gateway_kind,
    )
    headers = {
        "content-type": "application/json",
        "authorization": f"Bearer {resolved_key}",
        "X-Session-Id": request.sticky_session_id,
    }
    url = f"{endpoint.v1_base_url}/chat/completions"
    transport = http_transport if http_transport is not None else sdk_http_transport
    body = canonical_json_dumps(request.payload).encode("utf-8")
    resp = transport("POST", url, headers, body, timeout)
    if not (200 <= resp.status < 300):
        raise RuntimeError(f"OpenAI Chat Completions API returned HTTP {resp.status}")
    parsed = resp.json()
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from OpenAI API, got {type(parsed).__name__}")
    target_receipt_dir = (
        receipt_manifest_dir
        if receipt_manifest_dir is not None
        else (os.environ.get("TIER0_GENAI_RECEIPT_MANIFEST_DIR", "").strip() or None)
    )
    if target_receipt_dir is not None:
        completed_at = datetime.now(UTC)
        raw_model = parsed.get("model")
        actual_model = (
            raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else request.model
        )
        raw_created = parsed.get("created")
        provider_event_clock: datetime | None
        if raw_created is None:
            provider_event_clock = None
        elif (
            isinstance(raw_created, (int, float))
            and not isinstance(raw_created, bool)
            and math.isfinite(float(raw_created))
            and float(raw_created) >= 0.0
        ):
            provider_event_clock = datetime.fromtimestamp(float(raw_created), tz=UTC)
        else:
            raise PromptCacheBankError(
                f"Invalid OpenAI provider created timestamp: {raw_created!r}"
            )
        raw_usage = parsed.get("usage")
        tok_tel = compute_prompt_cache_telemetry(
            raw_usage if isinstance(raw_usage, Mapping) else None,
            provider="openai",
            model=actual_model,
            is_batch=False,
            cache_ttl=request.prompt_cache_retention,
            is_warmup=True,
            allow_unpriced=True,
        )
        meter_rec = build_genai_otel_meter_record(
            tok_tel,
            execution_mode="sync",
            workload=receipt_workload,
            observation_id=_make_genai_observation_id(
                "openai",
                mode="sync",
                provider_response_id=parsed.get("id"),
            ),
        )
        src_clock = (
            receipt_source_generated_at_utc
            if receipt_source_generated_at_utc is not None
            else completed_at
        )
        pub_clock = (
            receipt_published_at_utc if receipt_published_at_utc is not None else completed_at
        )
        src_ts = _parse_utc_epoch_seconds(src_clock, name="receipt_source_generated_at_utc")
        ev_ts = (
            _parse_utc_epoch_seconds(provider_event_clock, name="provider_event_at_utc")
            if provider_event_clock is not None
            else None
        )
        if src_ts is not None and ev_ts is not None and ev_ts > src_ts:
            raise PromptCacheBankError(
                "OpenAI provider created timestamp exceeds issuer clock; "
                f"provider_event_at_utc={ev_ts} > source_generated_at_utc={src_ts}"
            )
        write_genai_meter_receipt(
            target_receipt_dir,
            [meter_rec],
            source_id=receipt_source_id,
            source_kind="provider_sync_meter",
            provider_event_at_utc=provider_event_clock,
            source_generated_at_utc=src_clock,
            published_at_utc=pub_clock,
            merge_existing=True,
        )
    return parsed


def submit_openai_batch(
    *,
    input_file_id: str,
    endpoint_path: str = "/v1/chat/completions",
    completion_window: Literal["24h"] = "24h",
    base_url: str = DEFAULT_OPENAI_API_BASE,
    api_key: str | None = None,
    session_id: str | None = None,
    timeout: float = 30.0,
    daily_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_batch_spend_usd: Decimal | None = None,
    batch_requests: Sequence[OpenAICachedRequest] | None = None,
    pricing_override: ModelPricing | None = None,
    http_transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Create an OpenAI Batch job from a pre-uploaded sorted .jsonl file ID."""
    if not isinstance(input_file_id, str) or not input_file_id.strip():
        raise ValueError("input_file_id must be a non-empty string")
    if endpoint_path not in {"/v1/chat/completions", "/v1/responses"}:
        raise ValueError(f"Unsupported OpenAI batch endpoint_path: {endpoint_path!r}")
    if completion_window != "24h":
        raise ValueError(f"Unsupported OpenAI completion_window: {completion_window!r}")

    endpoint = validate_provider_endpoint_url(base_url, provider="openai")
    _validate_finite_non_negative_decimal(prior_daily_spend_usd, name="prior_daily_spend_usd")
    resolved_budget = _validate_required_daily_budget_usd(daily_budget_usd)
    if batch_requests is not None:
        running = prior_daily_spend_usd
        for req_item in batch_requests:
            max_comp = int(req_item.payload.get("max_completion_tokens", 1024))
            preflight_tokens = (
                req_item.budget_prefix_tokens + req_item.budget_dynamic_tokens
                if req_item.budget_prefix_tokens is not None
                and req_item.budget_dynamic_tokens is not None
                else max(
                    req_item.estimated_prefix_tokens + (req_item.estimated_dynamic_tokens or 0),
                    estimate_token_upper_bound(req_item.payload),
                )
            )
            running = _assert_projected_spend_within_budget(
                provider="openai",
                model=req_item.model,
                estimated_input_tokens=preflight_tokens,
                max_output_tokens=max_comp,
                is_batch=True,
                daily_budget_usd=resolved_budget,
                prior_daily_spend_usd=running,
                pricing_override=pricing_override,
            )
    elif estimated_batch_spend_usd is not None:
        _validate_finite_non_negative_decimal(
            estimated_batch_spend_usd, name="estimated_batch_spend_usd"
        )
        projected = prior_daily_spend_usd + estimated_batch_spend_usd
        if projected > resolved_budget:
            raise DailyBudgetExceededError(
                f"Pre-flight daily budget cap exceeded: projected_daily_spend_usd={projected} > "
                f"daily_budget_usd={resolved_budget}"
            )
    elif prior_daily_spend_usd >= resolved_budget:
        raise DailyBudgetExceededError(
            f"Pre-flight daily budget cap exceeded: prior_daily_spend_usd={prior_daily_spend_usd} "
            f">= daily_budget_usd={resolved_budget}"
        )
    resolved_key = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="OPENAI_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
        gateway_kind=endpoint.gateway_kind,
    )
    resolved_sid = session_id or derive_sticky_session_id(
        canonical_json_sha256({"input_file_id": input_file_id, "endpoint": endpoint_path}),
        namespace="tier0-oai-batch",
    )
    headers = {
        "content-type": "application/json",
        "authorization": f"Bearer {resolved_key}",
        "X-Session-Id": resolved_sid,
    }
    url = f"{endpoint.v1_base_url}/batches"
    payload = {
        "input_file_id": input_file_id,
        "endpoint": endpoint_path,
        "completion_window": completion_window,
    }
    transport = http_transport if http_transport is not None else sdk_http_transport
    resp = transport("POST", url, headers, canonical_json_dumps(payload).encode("utf-8"), timeout)
    if not (200 <= resp.status < 300):
        raise RuntimeError(f"OpenAI Batches API returned HTTP {resp.status}")
    parsed = resp.json()
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Expected JSON object from OpenAI Batches API, got {type(parsed).__name__}"
        )
    return parsed


# ---------------------------------------------------------------------------
# 4. Cache-Hit Ratio & Token-Economics Telemetry Gate (Exact Decimal Math)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Exact Decimal token pricing profile (USD per 1M tokens + cache/batch/long-context tiers)."""

    input_usd_per_1m: Decimal
    output_usd_per_1m: Decimal
    cache_read_multiplier: Decimal
    cache_write_5m_multiplier: Decimal = Decimal("1.25")
    cache_write_1h_multiplier: Decimal = Decimal("2.00")
    batch_discount_multiplier: Decimal = Decimal("0.50")
    long_context_threshold_tokens: int | None = None
    long_context_input_usd_per_1m: Decimal | None = None
    long_context_output_usd_per_1m: Decimal | None = None
    long_context_cache_read_multiplier: Decimal | None = None
    long_context_batch_discount_multiplier: Decimal | None = None
    max_input_tokens: int | None = None
    batch_cache_read_usd_per_1m: Decimal | None = None
    long_context_batch_cache_read_usd_per_1m: Decimal | None = None

    def __post_init__(self) -> None:
        _validate_finite_non_negative_decimal(self.input_usd_per_1m, name="input_usd_per_1m")
        _validate_finite_non_negative_decimal(self.output_usd_per_1m, name="output_usd_per_1m")
        _validate_finite_non_negative_decimal(
            self.cache_read_multiplier, name="cache_read_multiplier"
        )
        _validate_finite_non_negative_decimal(
            self.cache_write_5m_multiplier, name="cache_write_5m_multiplier"
        )
        _validate_finite_non_negative_decimal(
            self.cache_write_1h_multiplier, name="cache_write_1h_multiplier"
        )
        _validate_finite_non_negative_decimal(
            self.batch_discount_multiplier, name="batch_discount_multiplier"
        )
        if self.long_context_threshold_tokens is not None:
            _validate_positive_int(
                self.long_context_threshold_tokens, name="long_context_threshold_tokens"
            )
        if self.long_context_input_usd_per_1m is not None:
            _validate_finite_non_negative_decimal(
                self.long_context_input_usd_per_1m, name="long_context_input_usd_per_1m"
            )
        if self.long_context_output_usd_per_1m is not None:
            _validate_finite_non_negative_decimal(
                self.long_context_output_usd_per_1m, name="long_context_output_usd_per_1m"
            )
        if self.long_context_cache_read_multiplier is not None:
            _validate_finite_non_negative_decimal(
                self.long_context_cache_read_multiplier,
                name="long_context_cache_read_multiplier",
            )
        if self.long_context_batch_discount_multiplier is not None:
            _validate_finite_non_negative_decimal(
                self.long_context_batch_discount_multiplier,
                name="long_context_batch_discount_multiplier",
            )
        if self.max_input_tokens is not None:
            _validate_positive_int(self.max_input_tokens, name="max_input_tokens")
        if self.batch_cache_read_usd_per_1m is not None:
            _validate_finite_non_negative_decimal(
                self.batch_cache_read_usd_per_1m,
                name="batch_cache_read_usd_per_1m",
            )
        if self.long_context_batch_cache_read_usd_per_1m is not None:
            _validate_finite_non_negative_decimal(
                self.long_context_batch_cache_read_usd_per_1m,
                name="long_context_batch_cache_read_usd_per_1m",
            )

    def for_input_tokens(self, total_input_tokens: int, *, model_label: str = "") -> ModelPricing:
        """Select applicable context-window pricing tier and enforce max_input_tokens ceiling."""
        _validate_non_negative_int(total_input_tokens, name="total_input_tokens")
        if self.max_input_tokens is not None and total_input_tokens > self.max_input_tokens:
            label = f" for {model_label}" if model_label else ""
            raise ValueError(
                f"Input length {total_input_tokens} tokens exceeds supported max_input_tokens "
                f"{self.max_input_tokens}{label}"
            )
        if (
            self.long_context_threshold_tokens is not None
            and total_input_tokens > self.long_context_threshold_tokens
        ):
            if (
                self.long_context_input_usd_per_1m is None
                or self.long_context_output_usd_per_1m is None
            ):
                label = f" for {model_label}" if model_label else ""
                raise ValueError(
                    f"Input length {total_input_tokens} tokens exceeds standard pricing ceiling "
                    f"{self.long_context_threshold_tokens}{label} with no long-context rates pinned"
                )
            return ModelPricing(
                input_usd_per_1m=self.long_context_input_usd_per_1m,
                output_usd_per_1m=self.long_context_output_usd_per_1m,
                cache_read_multiplier=(
                    self.long_context_cache_read_multiplier
                    if self.long_context_cache_read_multiplier is not None
                    else self.cache_read_multiplier
                ),
                cache_write_5m_multiplier=self.cache_write_5m_multiplier,
                cache_write_1h_multiplier=self.cache_write_1h_multiplier,
                batch_discount_multiplier=(
                    self.long_context_batch_discount_multiplier
                    if self.long_context_batch_discount_multiplier is not None
                    else self.batch_discount_multiplier
                ),
                long_context_threshold_tokens=self.long_context_threshold_tokens,
                long_context_input_usd_per_1m=self.long_context_input_usd_per_1m,
                long_context_output_usd_per_1m=self.long_context_output_usd_per_1m,
                long_context_cache_read_multiplier=self.long_context_cache_read_multiplier,
                long_context_batch_discount_multiplier=self.long_context_batch_discount_multiplier,
                max_input_tokens=self.max_input_tokens,
                batch_cache_read_usd_per_1m=self.long_context_batch_cache_read_usd_per_1m,
                long_context_batch_cache_read_usd_per_1m=(
                    self.long_context_batch_cache_read_usd_per_1m
                ),
            )
        return self


def _oai_pricing(
    in_1m: str,
    out_1m: str,
    cr_mult: str,
    *,
    max_input_tokens: int,
    batch_cache_read_1m: str | None = None,
    long_threshold: int | None = None,
    long_in_1m: str | None = None,
    long_out_1m: str | None = None,
    long_cr_mult: str | None = None,
    long_batch_mult: str | None = None,
    long_batch_cache_read_1m: str | None = None,
) -> ModelPricing:
    return ModelPricing(
        input_usd_per_1m=Decimal(in_1m),
        output_usd_per_1m=Decimal(out_1m),
        cache_read_multiplier=Decimal(cr_mult),
        cache_write_5m_multiplier=Decimal("1.00"),
        cache_write_1h_multiplier=Decimal("1.00"),
        batch_discount_multiplier=Decimal("0.50"),
        long_context_threshold_tokens=long_threshold,
        long_context_input_usd_per_1m=Decimal(long_in_1m) if long_in_1m is not None else None,
        long_context_output_usd_per_1m=Decimal(long_out_1m) if long_out_1m is not None else None,
        long_context_cache_read_multiplier=(
            Decimal(long_cr_mult) if long_cr_mult is not None else None
        ),
        long_context_batch_discount_multiplier=(
            Decimal(long_batch_mult) if long_batch_mult is not None else None
        ),
        max_input_tokens=max_input_tokens,
        batch_cache_read_usd_per_1m=(
            Decimal(batch_cache_read_1m) if batch_cache_read_1m is not None else None
        ),
        long_context_batch_cache_read_usd_per_1m=(
            Decimal(long_batch_cache_read_1m) if long_batch_cache_read_1m is not None else None
        ),
    )


def _anth_pricing(
    in_1m: str, out_1m: str, *, max_input_tokens: int, batch_cache_read_1m: str
) -> ModelPricing:
    return ModelPricing(
        input_usd_per_1m=Decimal(in_1m),
        output_usd_per_1m=Decimal(out_1m),
        cache_read_multiplier=Decimal("0.10"),
        cache_write_5m_multiplier=Decimal("1.25"),
        cache_write_1h_multiplier=Decimal("2.00"),
        batch_discount_multiplier=Decimal("0.50"),
        max_input_tokens=max_input_tokens,
        batch_cache_read_usd_per_1m=Decimal(batch_cache_read_1m),
    )


# Exact pinned model-specific pricing & context tiers matching installed LiteLLM 1.111.1 snapshot.
# `batch_cache_read_1m` / `long_batch_cache_read_1m` pin the catalog's explicit per-model
# `cache_read_input_token_cost[_above_272k_tokens]_batches` wherever it lists one; models without
# an explicit cached-batch rate fall back to cache_read_multiplier x batch_discount_multiplier.
_ANTH_OPUS_45 = _anth_pricing("5.00", "25.00", max_input_tokens=200_000, batch_cache_read_1m="0.25")
_ANTH_OPUS_1M = _anth_pricing(
    "5.00", "25.00", max_input_tokens=1_000_000, batch_cache_read_1m="0.25"
)
_ANTH_SONNET_45 = _anth_pricing(
    "3.00", "15.00", max_input_tokens=200_000, batch_cache_read_1m="0.15"
)
_ANTH_SONNET_1M = _anth_pricing(
    "3.00", "15.00", max_input_tokens=1_000_000, batch_cache_read_1m="0.15"
)
_ANTH_HAIKU_45 = _anth_pricing("1.00", "5.00", max_input_tokens=200_000, batch_cache_read_1m="0.05")

DEFAULT_ANTHROPIC_PRICING_BY_MODEL: Mapping[str, ModelPricing] = MappingProxyType(
    {
        "claude-opus-4-5": _ANTH_OPUS_45,
        "claude-opus-4-5-20251101": _ANTH_OPUS_45,
        "claude-opus-4-6": _ANTH_OPUS_1M,
        "claude-opus-4-6-20260205": _ANTH_OPUS_1M,
        "claude-opus-4-7": _ANTH_OPUS_1M,
        "claude-opus-4-7-20260416": _ANTH_OPUS_1M,
        "claude-opus-4-8": _ANTH_OPUS_1M,
        "claude-sonnet-4-5": _ANTH_SONNET_45,
        "claude-sonnet-4-5-20250929": _ANTH_SONNET_45,
        "claude-sonnet-4-6": _ANTH_SONNET_1M,
        "claude-haiku-4-5": _ANTH_HAIKU_45,
        "claude-haiku-4-5-20251001": _ANTH_HAIKU_45,
    }
)

_OAI_GPT5 = _oai_pricing(
    "1.25", "10.00", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.0625"
)
_OAI_GPT5_MINI = _oai_pricing(
    "0.25", "2.00", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.0125"
)
_OAI_GPT5_NANO = _oai_pricing(
    "0.05", "0.40", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.0025"
)
_OAI_GPT5_2 = _oai_pricing(
    "1.75", "14.00", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.0875"
)
_OAI_GPT5_4 = _oai_pricing(
    "2.50",
    "15.00",
    "0.10",
    max_input_tokens=1_050_000,
    batch_cache_read_1m="0.13",
    long_threshold=272_000,
    long_in_1m="5.00",
    long_out_1m="22.50",
    long_cr_mult="0.10",
    long_batch_mult="0.50",
    long_batch_cache_read_1m="0.25",
)
_OAI_GPT5_4_MINI = _oai_pricing(
    "0.75", "4.50", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.0375"
)
_OAI_GPT5_4_NANO = _oai_pricing(
    "0.20", "1.25", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.01"
)
_OAI_GPT5_5 = _oai_pricing(
    "5.00",
    "30.00",
    "0.10",
    max_input_tokens=1_050_000,
    batch_cache_read_1m="0.25",
    long_threshold=272_000,
    long_in_1m="10.00",
    long_out_1m="45.00",
    long_cr_mult="0.10",
    long_batch_mult="0.50",
    long_batch_cache_read_1m="0.50",
)
_OAI_GPT4_1 = _oai_pricing("2.00", "8.00", "0.25", max_input_tokens=1_047_576)
_OAI_GPT4_1_MINI = _oai_pricing("0.40", "1.60", "0.25", max_input_tokens=1_047_576)
_OAI_GPT4_1_NANO = _oai_pricing("0.10", "0.40", "0.25", max_input_tokens=1_047_576)
_OAI_GPT4O = _oai_pricing("2.50", "10.00", "0.50", max_input_tokens=128_000)
_OAI_GPT4O_MINI = _oai_pricing("0.15", "0.60", "0.50", max_input_tokens=128_000)
_OAI_O3 = _oai_pricing("2.00", "8.00", "0.25", max_input_tokens=200_000)
_OAI_O3_MINI = _oai_pricing("1.10", "4.40", "0.50", max_input_tokens=200_000)
_OAI_O4_MINI = _oai_pricing("1.10", "4.40", "0.25", max_input_tokens=200_000)

DEFAULT_OPENAI_PRICING_BY_MODEL: Mapping[str, ModelPricing] = MappingProxyType(
    {
        "gpt-5": _OAI_GPT5,
        "gpt-5-2025-08-07": _OAI_GPT5,
        "gpt-5-mini": _OAI_GPT5_MINI,
        "gpt-5-mini-2025-08-07": _OAI_GPT5_MINI,
        "gpt-5-nano": _OAI_GPT5_NANO,
        "gpt-5-nano-2025-08-07": _OAI_GPT5_NANO,
        "gpt-5.1": _OAI_GPT5,
        "gpt-5.1-2025-11-13": _OAI_GPT5,
        "gpt-5.2": _OAI_GPT5_2,
        "gpt-5.2-2025-12-11": _OAI_GPT5_2,
        "gpt-5.4": _OAI_GPT5_4,
        "gpt-5.4-2026-03-05": _OAI_GPT5_4,
        "gpt-5.4-mini": _OAI_GPT5_4_MINI,
        "gpt-5.4-mini-2026-03-17": _OAI_GPT5_4_MINI,
        "gpt-5.4-nano": _OAI_GPT5_4_NANO,
        "gpt-5.4-nano-2026-03-17": _OAI_GPT5_4_NANO,
        "gpt-5.5": _OAI_GPT5_5,
        "gpt-5.5-2026-04-23": _OAI_GPT5_5,
        "gpt-4.1": _OAI_GPT4_1,
        "gpt-4.1-2025-04-14": _OAI_GPT4_1,
        "gpt-4.1-mini": _OAI_GPT4_1_MINI,
        "gpt-4.1-mini-2025-04-14": _OAI_GPT4_1_MINI,
        "gpt-4.1-nano": _OAI_GPT4_1_NANO,
        "gpt-4.1-nano-2025-04-14": _OAI_GPT4_1_NANO,
        "gpt-4o": _OAI_GPT4O,
        "gpt-4o-2024-08-06": _OAI_GPT4O,
        "gpt-4o-2024-11-20": _OAI_GPT4O,
        "gpt-4o-mini": _OAI_GPT4O_MINI,
        "gpt-4o-mini-2024-07-18": _OAI_GPT4O_MINI,
        "o3": _OAI_O3,
        "o3-2025-04-16": _OAI_O3,
        "o3-mini": _OAI_O3_MINI,
        "o3-mini-2025-01-31": _OAI_O3_MINI,
        "o4-mini": _OAI_O4_MINI,
        "o4-mini-2025-04-16": _OAI_O4_MINI,
    }
)

DEFAULT_ANTHROPIC_PRICING_BY_PREFIX: Mapping[str, ModelPricing] = DEFAULT_ANTHROPIC_PRICING_BY_MODEL
DEFAULT_OPENAI_PRICING_BY_PREFIX: Mapping[str, ModelPricing] = DEFAULT_OPENAI_PRICING_BY_MODEL


def resolve_model_pricing(
    provider: Literal["anthropic", "openai"],
    model: str,
    *,
    pricing_override: ModelPricing | None = None,
    total_input_tokens: int | None = None,
) -> ModelPricing:
    """Resolve exact pinned Decimal pricing profile (including >272k long-context tiers);
    fail closed on unknown models or context lengths exceeding max_input_tokens."""
    if pricing_override is not None:
        if not isinstance(pricing_override, ModelPricing):
            raise ValueError(
                f"pricing_override must be ModelPricing, got {type(pricing_override).__name__}"
            )
        _validate_finite_non_negative_decimal(
            pricing_override.input_usd_per_1m, name="pricing_override.input_usd_per_1m"
        )
        _validate_finite_non_negative_decimal(
            pricing_override.output_usd_per_1m, name="pricing_override.output_usd_per_1m"
        )
        _validate_finite_non_negative_decimal(
            pricing_override.cache_read_multiplier, name="pricing_override.cache_read_multiplier"
        )
        _validate_finite_non_negative_decimal(
            pricing_override.cache_write_5m_multiplier,
            name="pricing_override.cache_write_5m_multiplier",
        )
        _validate_finite_non_negative_decimal(
            pricing_override.cache_write_1h_multiplier,
            name="pricing_override.cache_write_1h_multiplier",
        )
        _validate_finite_non_negative_decimal(
            pricing_override.batch_discount_multiplier,
            name="pricing_override.batch_discount_multiplier",
        )
        if total_input_tokens is not None:
            return pricing_override.for_input_tokens(
                total_input_tokens, model_label=f"{provider}/{model!r}"
            )
        return pricing_override
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    norm = _normalize_model_id(model)
    if provider == "anthropic":
        table = DEFAULT_ANTHROPIC_PRICING_BY_MODEL
    elif provider == "openai":
        table = DEFAULT_OPENAI_PRICING_BY_MODEL
    else:
        raise ValueError(f"Unsupported provider for pricing: {provider!r}")
    prof = table.get(norm)
    if prof is None:
        raise ValueError(
            f"Unknown model pricing for {provider}/{model!r}; supply an explicit "
            "pricing_override or use a pinned catalog model"
        )
    if total_input_tokens is not None:
        return prof.for_input_tokens(total_input_tokens, model_label=f"{provider}/{model!r}")
    return prof


@dataclass(frozen=True, slots=True)
class PromptCacheTelemetry:
    """Exact token-economics telemetry and prefix-drift gate output."""

    provider: Literal["anthropic", "openai"]
    model: str
    is_batch: bool
    cache_ttl: str
    uncached_input_tokens: int | None
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None
    total_input_tokens: int | None
    output_tokens: int | None
    cache_read_ratio: Decimal | None
    effective_input_cost_multiplier: Decimal | None
    input_savings_pct: Decimal | None
    estimated_input_cost_usd: Decimal | None
    estimated_output_cost_usd: Decimal | None
    estimated_total_cost_usd: Decimal | None
    prefix_drift_alert: bool
    alert_threshold: Decimal
    is_warmup: bool
    cumulative_daily_spend_usd: Decimal | None
    daily_budget_usd: Decimal | None
    usage_measured: bool = True
    usage_status: Literal["MEASURED", "UNMEASURED"] = "MEASURED"
    cache_creation_1h_input_tokens: int | None = 0
    cache_creation_5m_input_tokens: int | None = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry with stringified Decimals for deterministic JSON receipts."""
        return {
            "provider": self.provider,
            "model": self.model,
            "is_batch": self.is_batch,
            "cache_ttl": self.cache_ttl,
            "usage_measured": self.usage_measured,
            "usage_status": self.usage_status,
            "uncached_input_tokens": self.uncached_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_creation_1h_input_tokens": self.cache_creation_1h_input_tokens,
            "cache_creation_5m_input_tokens": self.cache_creation_5m_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "total_input_tokens": self.total_input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_ratio": str(self.cache_read_ratio)
            if self.cache_read_ratio is not None
            else None,
            "effective_input_cost_multiplier": str(self.effective_input_cost_multiplier)
            if self.effective_input_cost_multiplier is not None
            else None,
            "input_savings_pct": str(self.input_savings_pct)
            if self.input_savings_pct is not None
            else None,
            "estimated_input_cost_usd": str(self.estimated_input_cost_usd)
            if self.estimated_input_cost_usd is not None
            else None,
            "estimated_output_cost_usd": str(self.estimated_output_cost_usd)
            if self.estimated_output_cost_usd is not None
            else None,
            "estimated_total_cost_usd": str(self.estimated_total_cost_usd)
            if self.estimated_total_cost_usd is not None
            else None,
            "prefix_drift_alert": self.prefix_drift_alert,
            "alert_threshold": str(self.alert_threshold),
            "is_warmup": self.is_warmup,
            "cumulative_daily_spend_usd": str(self.cumulative_daily_spend_usd)
            if self.cumulative_daily_spend_usd is not None
            else None,
            "daily_budget_usd": str(self.daily_budget_usd)
            if self.daily_budget_usd is not None
            else None,
        }


def _unmeasured_telemetry(
    *,
    provider: Literal["anthropic", "openai"],
    model: str,
    is_batch: bool,
    cache_ttl: str,
    alert_threshold: Decimal,
    is_warmup: bool,
    daily_budget_usd: Decimal | None,
    prior_daily_spend_usd: Decimal,
) -> PromptCacheTelemetry:
    if daily_budget_usd is not None and prior_daily_spend_usd > daily_budget_usd:
        raise DailyBudgetExceededError(
            f"Daily budget cap exceeded: prior_daily_spend_usd={prior_daily_spend_usd} > "
            f"daily_budget_usd={daily_budget_usd}"
        )
    return PromptCacheTelemetry(
        provider=provider,
        model=model,
        is_batch=is_batch,
        cache_ttl=cache_ttl,
        uncached_input_tokens=None,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
        total_input_tokens=None,
        output_tokens=None,
        cache_read_ratio=None,
        effective_input_cost_multiplier=None,
        input_savings_pct=None,
        estimated_input_cost_usd=None,
        estimated_output_cost_usd=None,
        estimated_total_cost_usd=None,
        prefix_drift_alert=not is_warmup,
        alert_threshold=alert_threshold,
        is_warmup=is_warmup,
        cumulative_daily_spend_usd=None,
        daily_budget_usd=daily_budget_usd,
        usage_measured=False,
        usage_status="UNMEASURED",
        cache_creation_1h_input_tokens=None,
        cache_creation_5m_input_tokens=None,
    )


def compute_prompt_cache_telemetry(
    usage: Mapping[str, Any] | None,
    *,
    provider: Literal["anthropic", "openai"],
    model: str,
    is_batch: bool = False,
    cache_ttl: Literal["1h", "5m", "24h", "in_memory"] = "1h",
    alert_threshold: Decimal = DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD,
    is_warmup: bool = False,
    daily_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    pricing_override: ModelPricing | None = None,
    allow_unpriced: bool = False,
) -> PromptCacheTelemetry:
    """Compute exact Decimal cache-hit ratio, effective cost multiplier, USD spend, & drift alert.

    - Parses Anthropic `usage` (`input_tokens`, `cache_creation_input_tokens`,
      `cache_creation.{ephemeral_1h_input_tokens, ephemeral_5m_input_tokens}`,
      `cache_read_input_tokens`, `output_tokens`).
    - Parses OpenAI `usage` (`prompt_tokens`, `prompt_tokens_details.cached_tokens`,
      `completion_tokens`, plus Responses API `input_tokens`/`input_tokens_details.cached_tokens`,
      `output_tokens`).
    - Distinguishes explicit zero counters from missing provider usage (absent usage is marked
      `usage_measured=False` / `usage_status="UNMEASURED"` with `None` costs and ratios, never
      recorded as a `$0` free call or `0`-token cache miss).
    - Flags `prefix_drift_alert=True` whenever steady-state `cache_read_ratio < alert_threshold`
      (default `0.80`) or usage is unmeasured.
    - When `allow_unpriced=True`, retains measured token counts honestly with `None` USD costs if
      the model is not yet in the local pricing table (unless `daily_budget_usd` is enforced).
    - Fails closed with `DailyBudgetExceededError` if cumulative spend exceeds `daily_budget_usd`.
    """
    if usage is not None and not isinstance(usage, Mapping):
        raise ValueError("usage must be a mapping or None")
    _validate_strict_bool(is_batch, name="is_batch")
    _validate_strict_bool(is_warmup, name="is_warmup")
    _validate_strict_bool(allow_unpriced, name="allow_unpriced")
    _validate_finite_non_negative_decimal(alert_threshold, name="alert_threshold")
    if alert_threshold > Decimal("1"):
        raise ValueError(f"alert_threshold must be Decimal in [0, 1], got {alert_threshold!r}")
    _validate_finite_non_negative_decimal(prior_daily_spend_usd, name="prior_daily_spend_usd")
    if daily_budget_usd is not None:
        _validate_finite_non_negative_decimal(daily_budget_usd, name="daily_budget_usd")

    def _maybe_resolve_pricing(total_input_tokens: int | None = None) -> ModelPricing | None:
        try:
            return resolve_model_pricing(
                provider,
                model,
                pricing_override=pricing_override,
                total_input_tokens=total_input_tokens,
            )
        except ValueError:
            if allow_unpriced and daily_budget_usd is None:
                return None
            raise

    pricing: ModelPricing | None = _maybe_resolve_pricing()

    if provider == "anthropic":
        if cache_ttl not in ALLOWED_ANTHROPIC_TTLS:
            raise ValueError(
                f"Anthropic telemetry requires cache_ttl in {sorted(ALLOWED_ANTHROPIC_TTLS)}, "
                f"got {cache_ttl!r}"
            )
        if usage is None:
            return _unmeasured_telemetry(
                provider=provider,
                model=model,
                is_batch=is_batch,
                cache_ttl=cache_ttl,
                alert_threshold=alert_threshold,
                is_warmup=is_warmup,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
            )
        raw_in = usage.get("input_tokens")
        raw_out = usage.get("output_tokens")
        raw_cw = usage.get("cache_creation_input_tokens")
        raw_cr = usage.get("cache_read_input_tokens")
        raw_cc_breakdown = usage.get("cache_creation")

        # Validate any supplied non-None counters before deciding measured vs unmeasured.
        if raw_in is not None:
            _validate_non_negative_int(raw_in, name="input_tokens")
        if raw_out is not None:
            _validate_non_negative_int(raw_out, name="output_tokens")
        if raw_cw is not None:
            _validate_non_negative_int(raw_cw, name="cache_creation_input_tokens")
        if raw_cr is not None:
            _validate_non_negative_int(raw_cr, name="cache_read_input_tokens")

        if raw_in is None or raw_out is None:
            return _unmeasured_telemetry(
                provider=provider,
                model=model,
                is_batch=is_batch,
                cache_ttl=cache_ttl,
                alert_threshold=alert_threshold,
                is_warmup=is_warmup,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
            )

        uncached_input = int(raw_in)
        uncached_input_observed: int | None = uncached_input
        output_tokens = int(raw_out)
        cache_read_observed: int | None = int(raw_cr) if raw_cr is not None else None
        cache_read = cache_read_observed if cache_read_observed is not None else 0

        if raw_cc_breakdown is not None:
            if not isinstance(raw_cc_breakdown, Mapping):
                raise ValueError("Anthropic usage.cache_creation must be a mapping")
            extra_cc_keys = set(raw_cc_breakdown.keys()) - {
                "ephemeral_1h_input_tokens",
                "ephemeral_5m_input_tokens",
            }
            if extra_cc_keys:
                raise ValueError(
                    f"Unexpected keys in Anthropic usage.cache_creation: {sorted(extra_cc_keys)}"
                )
            write_1h = _validate_non_negative_int(
                raw_cc_breakdown.get("ephemeral_1h_input_tokens", 0),
                name="cache_creation.ephemeral_1h_input_tokens",
            )
            write_5m = _validate_non_negative_int(
                raw_cc_breakdown.get("ephemeral_5m_input_tokens", 0),
                name="cache_creation.ephemeral_5m_input_tokens",
            )
            breakdown_sum = write_1h + write_5m
            if raw_cw is not None and int(raw_cw) != breakdown_sum:
                raise ValueError(
                    f"Anthropic usage.cache_creation sum ({breakdown_sum}) does not match "
                    f"cache_creation_input_tokens ({int(raw_cw)})"
                )
            cache_write_observed: int | None = breakdown_sum
            cache_write = breakdown_sum
            write_1h_observed: int | None = write_1h
            write_5m_observed: int | None = write_5m
        elif raw_cw is not None:
            cache_write_observed = int(raw_cw)
            cache_write = cache_write_observed
            write_1h = cache_write if cache_ttl == "1h" else 0
            write_5m = cache_write if cache_ttl == "5m" else 0
            write_1h_observed = write_1h
            write_5m_observed = write_5m
        else:
            cache_write_observed = None
            cache_write = 0
            write_1h = 0
            write_5m = 0
            write_1h_observed = None
            write_5m_observed = None

        total_input = uncached_input + cache_write + cache_read
        pricing = _maybe_resolve_pricing(total_input_tokens=total_input)
        weighted_write_units = (
            Decimal(write_1h) * pricing.cache_write_1h_multiplier
            + Decimal(write_5m) * pricing.cache_write_5m_multiplier
            if pricing is not None
            else Decimal("0")
        )
    elif provider == "openai":
        if cache_ttl not in ALLOWED_OPENAI_RETENTIONS:
            raise ValueError(
                f"OpenAI telemetry requires cache_ttl in {sorted(ALLOWED_OPENAI_RETENTIONS)}, "
                f"got {cache_ttl!r}"
            )
        if usage is None:
            return _unmeasured_telemetry(
                provider=provider,
                model=model,
                is_batch=is_batch,
                cache_ttl=cache_ttl,
                alert_threshold=alert_threshold,
                is_warmup=is_warmup,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
            )
        has_chat_in = "prompt_tokens" in usage and usage["prompt_tokens"] is not None
        has_resp_in = "input_tokens" in usage and usage["input_tokens"] is not None
        if has_chat_in:
            raw_in = _validate_non_negative_int(usage["prompt_tokens"], name="prompt_tokens")
            raw_details = usage.get("prompt_tokens_details")
            raw_out = usage.get("completion_tokens")
            out_name = "completion_tokens"
        elif has_resp_in:
            raw_in = _validate_non_negative_int(usage["input_tokens"], name="input_tokens")
            raw_details = usage.get("input_tokens_details")
            raw_out = usage.get("output_tokens")
            out_name = "output_tokens"
        else:
            raw_in = None
            raw_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
            raw_out = (
                usage.get("completion_tokens")
                if "completion_tokens" in usage
                else usage.get("output_tokens")
            )
            out_name = "completion_tokens"

        details = {} if raw_details is None else raw_details
        if not isinstance(details, Mapping):
            raise ValueError("OpenAI token details field must be a mapping")
        raw_cached = details.get("cached_tokens")
        if raw_cached is not None:
            _validate_non_negative_int(raw_cached, name="cached_tokens")
        if raw_out is not None:
            _validate_non_negative_int(raw_out, name=out_name)
        if raw_in is not None and raw_cached is not None and int(raw_cached) > int(raw_in):
            raise ValueError(
                f"OpenAI cached_tokens ({int(raw_cached)}) cannot exceed "
                f"total input tokens ({int(raw_in)})"
            )

        if raw_in is None or raw_out is None:
            return _unmeasured_telemetry(
                provider=provider,
                model=model,
                is_batch=is_batch,
                cache_ttl=cache_ttl,
                alert_threshold=alert_threshold,
                is_warmup=is_warmup,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
            )

        total_input = int(raw_in)
        pricing = _maybe_resolve_pricing(total_input_tokens=total_input)
        cache_read_observed = int(raw_cached) if raw_cached is not None else None
        cache_read = cache_read_observed if cache_read_observed is not None else 0
        cache_write_observed = None
        cache_write = 0
        write_1h = 0
        write_5m = 0
        write_1h_observed = None
        write_5m_observed = None
        uncached_input = total_input - cache_read
        uncached_input_observed = (
            total_input - cache_read_observed if cache_read_observed is not None else None
        )
        output_tokens = int(raw_out)
        weighted_write_units = Decimal("0")
    else:
        raise ValueError(f"Unsupported provider for telemetry: {provider!r}")

    cache_read_ratio = (
        Decimal(cache_read) / Decimal(total_input) if total_input > 0 else Decimal("0")
    )
    effective_input_cost_multiplier: Decimal | None
    input_savings_pct: Decimal | None
    est_input_cost: Decimal | None
    est_output_cost: Decimal | None
    est_total_cost: Decimal | None
    cumulative_spend: Decimal | None

    if pricing is None:
        effective_input_cost_multiplier = None
        input_savings_pct = None
        est_input_cost = None
        est_output_cost = None
        est_total_cost = None
        cumulative_spend = None
    else:
        batch_mult = pricing.batch_discount_multiplier if is_batch else Decimal("1")

        if total_input > 0:
            if is_batch and pricing.batch_cache_read_usd_per_1m is not None:
                non_cache_read_cost = (
                    (Decimal(uncached_input) + weighted_write_units)
                    * batch_mult
                    * pricing.input_usd_per_1m
                    / _ONE_MILLION
                )
                cache_read_cost = (
                    Decimal(cache_read) * pricing.batch_cache_read_usd_per_1m / _ONE_MILLION
                )
                est_input_cost = non_cache_read_cost + cache_read_cost
                full_uncached_cost = Decimal(total_input) * pricing.input_usd_per_1m / _ONE_MILLION
                effective_input_cost_multiplier = (
                    est_input_cost / full_uncached_cost
                    if full_uncached_cost > Decimal("0")
                    else Decimal("0")
                )
                input_savings_pct = (Decimal("1") - effective_input_cost_multiplier) * Decimal(
                    "100"
                )
            else:
                weighted_input_units = (
                    Decimal(uncached_input)
                    + weighted_write_units
                    + Decimal(cache_read) * pricing.cache_read_multiplier
                )
                effective_input_cost_multiplier = (weighted_input_units * batch_mult) / Decimal(
                    total_input
                )
                input_savings_pct = (Decimal("1") - effective_input_cost_multiplier) * Decimal(
                    "100"
                )
                est_input_cost = (
                    weighted_input_units * batch_mult * pricing.input_usd_per_1m / _ONE_MILLION
                )
        else:
            effective_input_cost_multiplier = Decimal("0")
            input_savings_pct = Decimal("0")
            est_input_cost = Decimal("0")

        est_output_cost = (
            Decimal(output_tokens) * batch_mult * pricing.output_usd_per_1m / _ONE_MILLION
        )
        est_total_cost = est_input_cost + est_output_cost
        cumulative_spend = prior_daily_spend_usd + est_total_cost

        if daily_budget_usd is not None and cumulative_spend > daily_budget_usd:
            raise DailyBudgetExceededError(
                f"Daily budget cap exceeded: cumulative_daily_spend_usd={cumulative_spend} > "
                f"daily_budget_usd={daily_budget_usd}"
            )

    prefix_drift_alert = (not is_warmup) and total_input > 0 and cache_read_ratio < alert_threshold

    return PromptCacheTelemetry(
        provider=provider,
        model=model,
        is_batch=is_batch,
        cache_ttl=cache_ttl,
        uncached_input_tokens=uncached_input_observed,
        cache_creation_input_tokens=cache_write_observed,
        cache_read_input_tokens=cache_read_observed,
        total_input_tokens=total_input,
        output_tokens=output_tokens,
        cache_read_ratio=cache_read_ratio,
        effective_input_cost_multiplier=effective_input_cost_multiplier,
        input_savings_pct=input_savings_pct,
        estimated_input_cost_usd=est_input_cost,
        estimated_output_cost_usd=est_output_cost,
        estimated_total_cost_usd=est_total_cost,
        prefix_drift_alert=prefix_drift_alert,
        alert_threshold=alert_threshold,
        is_warmup=is_warmup,
        cumulative_daily_spend_usd=cumulative_spend,
        daily_budget_usd=daily_budget_usd,
        usage_measured=True,
        usage_status="MEASURED",
        cache_creation_1h_input_tokens=write_1h_observed,
        cache_creation_5m_input_tokens=write_5m_observed,
    )


# ---------------------------------------------------------------------------
# 5. Item 500 OTel GenAI Meters (Pinned SemConv, Batch Lifecycle & Streaming)
# ---------------------------------------------------------------------------

OTEL_GENAI_SEMCONV_VERSION: str = "0.66b2"

OTEL_METRIC_GEN_AI_CLIENT_TOKEN_USAGE: str = "gen_ai.client.token.usage"  # noqa: S105
OTEL_METRIC_GEN_AI_CLIENT_OPERATION_DURATION: str = "gen_ai.client.operation.duration"
OTEL_METRIC_GEN_AI_CLIENT_TIME_TO_FIRST_CHUNK: str = "gen_ai.client.operation.time_to_first_chunk"
OTEL_METRIC_GEN_AI_CLIENT_TIME_PER_OUTPUT_CHUNK: str = (
    "gen_ai.client.operation.time_per_output_chunk"
)
OTEL_METRIC_GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN: str = "gen_ai.server.time_per_output_token"  # noqa: S105
OTEL_METRIC_TIER0_GENAI_CACHE_TOKEN_USAGE: str = "tier0.genai.client.cache_token.usage"  # noqa: S105
OTEL_METRIC_TIER0_GENAI_STREAM_OUTPUT_TOKEN_RATE: str = "tier0.genai.stream.output_token_rate"  # noqa: S105
OTEL_METRIC_TIER0_GENAI_OBSERVATION_ABSENT: str = "tier0.genai.observation.absent"
OTEL_METRIC_TIER0_GENAI_RECEIPT_STATUS: str = "tier0.genai.receipt.status"


def _load_genai_model_labels_module() -> ModuleType:
    """Load `src/tier0_sota/live/genai_model_labels.py` without importing `tier0_sota`."""
    mod_name = "_tier0_sota_genai_model_labels_ssot"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    labels_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "tier0_sota"
        / "live"
        / "genai_model_labels.py"
    )
    spec = importlib.util.spec_from_file_location(mod_name, labels_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load canonical GenAI model labels from {labels_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


_GENAI_MODEL_LABELS_SSOT = _load_genai_model_labels_module()

GENAI_METER_RECEIPT_FILENAME: str = "genai_otel_meter_receipt.v1.json"
GENAI_METER_RECEIPT_SCHEMA: str = "tier0.genai-otel-meter-receipt.v1"
GENAI_OTHER_MODEL_BUCKET: str = _GENAI_MODEL_LABELS_SSOT.GENAI_OTHER_MODEL_BUCKET

OTEL_GENAI_METRIC_SPECS: Mapping[str, Mapping[str, str]] = _deep_freeze(
    {
        OTEL_METRIC_GEN_AI_CLIENT_TOKEN_USAGE: {
            "instrument": "histogram",
            "unit": "{token}",
            "description": "Number of input and output tokens used.",
        },
        OTEL_METRIC_GEN_AI_CLIENT_OPERATION_DURATION: {
            "instrument": "histogram",
            "unit": "s",
            "description": "GenAI operation duration (including batch submission-to-terminal).",
        },
        OTEL_METRIC_GEN_AI_CLIENT_TIME_TO_FIRST_CHUNK: {
            "instrument": "histogram",
            "unit": "s",
            "description": "Time to receive the first chunk in a streaming GenAI response.",
        },
        OTEL_METRIC_GEN_AI_CLIENT_TIME_PER_OUTPUT_CHUNK: {
            "instrument": "histogram",
            "unit": "s",
            "description": "Inter-chunk elapsed time for streaming GenAI chunks after the first.",
        },
        OTEL_METRIC_GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN: {
            "instrument": "histogram",
            "unit": "s",
            "description": "Time per output token generated after the first token.",
        },
        OTEL_METRIC_TIER0_GENAI_CACHE_TOKEN_USAGE: {
            "instrument": "histogram",
            "unit": "{token}",
            "description": "Prompt-cache breakdown of input tokens (uncached/creation/read).",
        },
        OTEL_METRIC_TIER0_GENAI_STREAM_OUTPUT_TOKEN_RATE: {
            "instrument": "histogram",
            "unit": "{token}/s",
            "description": "Independently observed streaming output token generation rate.",
        },
        OTEL_METRIC_TIER0_GENAI_OBSERVATION_ABSENT: {
            "instrument": "counter",
            "unit": "{observation}",
            "description": "Explicit count of absent/unmeasured GenAI meter observations.",
        },
        OTEL_METRIC_TIER0_GENAI_RECEIPT_STATUS: {
            "instrument": "counter",
            "unit": "{receipt}",
            "description": "Versioned GenAI meter receipt verification and freshness status.",
        },
    }
)

OTEL_ATTR_GEN_AI_PROVIDER_NAME: str = "gen_ai.provider.name"
OTEL_ATTR_GEN_AI_OPERATION_NAME: str = "gen_ai.operation.name"
OTEL_ATTR_GEN_AI_REQUEST_MODEL: str = "gen_ai.request.model"
OTEL_ATTR_GEN_AI_TOKEN_TYPE: str = "gen_ai.token.type"  # noqa: S105
OTEL_ATTR_TIER0_GENAI_EXECUTION_MODE: str = "tier0.genai.execution_mode"
OTEL_ATTR_TIER0_GENAI_CACHE_TTL: str = "tier0.genai.cache_ttl"
OTEL_ATTR_TIER0_GENAI_WORKLOAD: str = "tier0.genai.workload"
OTEL_ATTR_TIER0_GENAI_CACHE_TOKEN_TYPE: str = "tier0.genai.cache_token.type"  # noqa: S105
OTEL_ATTR_TIER0_GENAI_BATCH_TERMINAL_STATUS: str = "tier0.genai.batch.terminal_status"
OTEL_ATTR_TIER0_GENAI_METER: str = "tier0.genai.meter"
OTEL_ATTR_TIER0_GENAI_ABSENT_REASON: str = "tier0.genai.absent_reason"
OTEL_ATTR_TIER0_GENAI_RECEIPT_STATUS: str = "tier0.genai.receipt_status"

ALLOWED_GENAI_PROVIDERS: frozenset[str] = _GENAI_MODEL_LABELS_SSOT.ALLOWED_GENAI_PROVIDERS
ALLOWED_GENAI_OPERATION_NAMES: frozenset[str] = frozenset(
    {"chat", "generate_content", "text_completion", "embeddings"}
)
ALLOWED_GENAI_TOKEN_TYPES: frozenset[str] = frozenset({"input", "output"})
ALLOWED_GENAI_CACHE_TOKEN_TYPES: frozenset[str] = frozenset(
    {"uncached_input", "cache_creation", "cache_read"}
)
ALLOWED_GENAI_EXECUTION_MODES: frozenset[str] = frozenset({"sync", "batch", "stream"})
ALLOWED_GENAI_WORKLOADS: frozenset[str] = frozenset(
    {"sec_catalyst", "cross_family_eval", "corpus_audit", "dspy_reflect", "unspecified"}
)
ALLOWED_GENAI_BATCH_TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"ended", "completed", "failed", "expired", "cancelled"}
)
NON_TERMINAL_GENAI_BATCH_STATUSES: frozenset[str] = frozenset(
    {"in_progress", "canceling", "cancelling", "validating", "finalizing"}
)
ALLOWED_GENAI_METERS: frozenset[str] = frozenset(
    {"token_usage", "batch_duration", "streaming_token_rate", "receipt"}
)
ALLOWED_GENAI_RECEIPT_SOURCE_IDS: frozenset[str] = frozenset(
    {
        "item500-prompt-cache-bank",
        "item500-catalyst-eval",
        "item500-dspy-reflect",
    }
)
ALLOWED_GENAI_RECEIPT_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        "provider_batch_and_stream_meter",
        "provider_batch_meter",
        "provider_stream_meter",
        "provider_sync_meter",
    }
)
ALLOWED_GENAI_RECEIPT_STATUSES: frozenset[str] = frozenset(
    {
        "valid",
        "verified_empty",
        "stale",
        "digest_mismatch",
        "identity_mismatch",
        "unavailable",
        "corrupt",
        "legacy",
        "invalid_observation",
    }
)
ALLOWED_GENAI_ABSENT_REASONS: frozenset[str] = frozenset(
    {
        "missing_provider_usage",
        "batch_non_terminal",
        "missing_submitted_at",
        "missing_terminal_at",
        "non_streaming",
        "missing_stream_timestamps",
        "insufficient_stream_chunks",
        "missing_output_tokens",
        "missing_first_chunk_token_count",
        "insufficient_output_tokens",
        "zero_decode_interval",
        "stale",
        "digest_mismatch",
        "identity_mismatch",
        "unavailable",
        "corrupt",
        "legacy",
        "invalid_observation",
    }
)
ALLOWED_GENAI_OTEL_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        OTEL_ATTR_GEN_AI_PROVIDER_NAME,
        OTEL_ATTR_GEN_AI_OPERATION_NAME,
        OTEL_ATTR_GEN_AI_REQUEST_MODEL,
        OTEL_ATTR_GEN_AI_TOKEN_TYPE,
        OTEL_ATTR_TIER0_GENAI_EXECUTION_MODE,
        OTEL_ATTR_TIER0_GENAI_CACHE_TTL,
        OTEL_ATTR_TIER0_GENAI_WORKLOAD,
        OTEL_ATTR_TIER0_GENAI_CACHE_TOKEN_TYPE,
        OTEL_ATTR_TIER0_GENAI_BATCH_TERMINAL_STATUS,
        OTEL_ATTR_TIER0_GENAI_METER,
        OTEL_ATTR_TIER0_GENAI_ABSENT_REASON,
        OTEL_ATTR_TIER0_GENAI_RECEIPT_STATUS,
    }
)

CANONICAL_GENAI_MODELS_BY_PROVIDER: Mapping[str, frozenset[str]] = (
    _GENAI_MODEL_LABELS_SSOT.CANONICAL_GENAI_MODELS_BY_PROVIDER
)
CANONICAL_GENAI_MODELS: frozenset[str] = _GENAI_MODEL_LABELS_SSOT.CANONICAL_GENAI_MODELS

CANONICAL_GENAI_MODEL_FAMILY_PATTERNS_BY_PROVIDER: Mapping[str, tuple[re.Pattern[str], ...]] = (
    _GENAI_MODEL_LABELS_SSOT.CANONICAL_GENAI_MODEL_FAMILY_PATTERNS_BY_PROVIDER
)

_LOW_CARDINALITY_MODEL_RE: re.Pattern[str] = _GENAI_MODEL_LABELS_SSOT.LOW_CARDINALITY_MODEL_RE
_FORBIDDEN_MODEL_SECRET_PREFIXES: tuple[str, ...] = (
    _GENAI_MODEL_LABELS_SSOT.FORBIDDEN_MODEL_SECRET_PREFIXES
)
MAX_GENAI_RECEIPT_OBSERVATIONS: int = 512
MAX_GENAI_RECEIPT_BATCH_LIFECYCLES: int = 128


def _is_canonical_genai_model_for_provider(norm_model: str, provider: str) -> bool:
    return bool(
        _GENAI_MODEL_LABELS_SSOT.is_canonical_genai_model_for_provider(norm_model, provider)
    )


def canonicalize_genai_model_label(
    raw_model: Any,
    *,
    provider: Literal["anthropic", "openai"] | None = None,
    allow_other_fallback: bool = True,
) -> tuple[str, str]:
    """Shared producer+consumer rule: validate model and return (normalized, canonical|'other')."""
    raw_norm, canon = _GENAI_MODEL_LABELS_SSOT.canonicalize_genai_model_label(
        raw_model,
        provider=provider,
        allow_other_fallback=allow_other_fallback,
    )
    return str(raw_norm), str(canon)


def validate_genai_low_cardinality_model(
    model: str,
    *,
    provider: Literal["anthropic", "openai"] | None = None,
    allow_other_fallback: bool = True,
) -> str:
    """Normalize and map a GenAI model ID onto the bounded canonical family rule or 'other'."""
    return str(
        _GENAI_MODEL_LABELS_SSOT.validate_genai_low_cardinality_model(
            model,
            provider=provider,
            allow_other_fallback=allow_other_fallback,
        )
    )


def _validate_finite_non_negative_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return out


def _parse_utc_epoch_seconds(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            f"{name} must be a timezone-aware datetime, ISO-8601 str, or epoch seconds"
        )
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{name} datetime must be timezone-aware")
        ts = value.timestamp()
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"{name} epoch timestamp must be finite and >= 0")
        return ts
    if isinstance(value, (int, float)):
        return _validate_finite_non_negative_float(value, name=name)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        iso = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
        try:
            parsed = datetime.fromisoformat(iso)
        except ValueError as exc:
            raise ValueError(f"{name} is not a valid ISO-8601 timestamp: {value!r}") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{name} ISO-8601 timestamp must include UTC/offset timezone")
        ts = parsed.timestamp()
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"{name} epoch timestamp must be finite and >= 0")
        return ts
    raise ValueError(
        f"{name} must be None, timezone-aware datetime, ISO-8601 str, or epoch seconds; "
        f"got {type(value).__name__}"
    )


@dataclass(frozen=True, slots=True)
class BatchLifecycleTelemetry:
    """Submission-to-terminal lifecycle duration meter for Anthropic/OpenAI batch jobs."""

    provider: Literal["anthropic", "openai"]
    model: str
    terminal_status: str | None
    raw_status: str | None
    submitted_at_epoch_s: float | None
    terminal_at_epoch_s: float | None
    submission_to_terminal_duration_s: float | None
    duration_measured: bool
    observation_status: Literal["MEASURED", "UNMEASURED"]
    absent_reason: str | None = None
    batch_dedup_key: str | None = None
    operation_name: str = "chat"
    cache_ttl: str | None = None
    workload: str = "unspecified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "terminal_status": self.terminal_status,
            "raw_status": self.raw_status,
            "submitted_at_epoch_s": self.submitted_at_epoch_s,
            "terminal_at_epoch_s": self.terminal_at_epoch_s,
            "submission_to_terminal_duration_s": self.submission_to_terminal_duration_s,
            "duration_measured": self.duration_measured,
            "observation_status": self.observation_status,
            "absent_reason": self.absent_reason,
            "batch_dedup_key": self.batch_dedup_key,
            "operation_name": self.operation_name,
            "cache_ttl": self.cache_ttl,
            "workload": self.workload,
        }


def compute_batch_lifecycle_telemetry(
    *,
    provider: Literal["anthropic", "openai"],
    model: str,
    batch_status: Mapping[str, Any] | None = None,
    submitted_at: datetime | float | int | str | None = None,
    terminal_at: datetime | float | int | str | None = None,
    status: str | None = None,
    batch_key: str | None = None,
    operation_name: str = "chat",
    cache_ttl: str | None = None,
    workload: str = "unspecified",
) -> BatchLifecycleTelemetry:
    """Compute exact batch submission-to-terminal duration in seconds without silent zeros.

    Parses Anthropic Message Batch objects (`processing_status`, `created_at`, `ended_at`)
    and OpenAI Batch objects (`status`, `created_at`, `completed_at`/`failed_at`/`expired_at`/
    `cancelled_at`), or explicit timestamps. Non-terminal or incomplete batches are marked
    `duration_measured=False` / `observation_status="UNMEASURED"` with an explicit
    `absent_reason` rather than emitting a synthetic `0.0` duration. A hashed internal
    `batch_dedup_key` (never emitted as a metric label) prevents multi-member double counting.
    """
    if provider not in ALLOWED_GENAI_PROVIDERS:
        raise ValueError(f"Unsupported provider for batch lifecycle telemetry: {provider!r}")
    norm_model = validate_genai_low_cardinality_model(model, provider=provider)
    if operation_name not in ALLOWED_GENAI_OPERATION_NAMES:
        raise ValueError(f"Unsupported operation_name: {operation_name!r}")
    if workload not in ALLOWED_GENAI_WORKLOADS:
        raise ValueError(f"Unsupported workload: {workload!r}")
    allowed_ttls = ALLOWED_ANTHROPIC_TTLS if provider == "anthropic" else ALLOWED_OPENAI_RETENTIONS
    resolved_ttl = (
        cache_ttl if cache_ttl is not None else ("1h" if provider == "anthropic" else "24h")
    )
    if resolved_ttl not in allowed_ttls:
        raise ValueError(
            f"Provider {provider!r} requires cache_ttl in {sorted(allowed_ttls)}, "
            f"got {resolved_ttl!r}"
        )
    if batch_status is not None and not isinstance(batch_status, Mapping):
        raise ValueError("batch_status must be a mapping or None")

    raw_status: Any = status
    raw_submitted: Any = submitted_at
    raw_terminal: Any = terminal_at
    raw_batch_id: Any = batch_key

    if batch_status is not None:
        if raw_batch_id is None and isinstance(batch_status.get("id"), str):
            raw_batch_id = batch_status.get("id")
        if provider == "anthropic":
            if raw_status is None:
                raw_status = batch_status.get("processing_status")
            if raw_submitted is None:
                raw_submitted = batch_status.get("created_at")
            if raw_terminal is None:
                raw_terminal = batch_status.get("ended_at")
        else:
            if raw_status is None:
                raw_status = batch_status.get("status")
            if raw_submitted is None:
                raw_submitted = batch_status.get("created_at")
            if raw_terminal is None:
                st_hint = str(raw_status).strip().lower() if isinstance(raw_status, str) else ""
                key_by_status = {
                    "completed": "completed_at",
                    "failed": "failed_at",
                    "expired": "expired_at",
                    "cancelled": "cancelled_at",
                }
                preferred_key = key_by_status.get(st_hint)
                if preferred_key is not None and batch_status.get(preferred_key) is not None:
                    raw_terminal = batch_status.get(preferred_key)
                else:
                    for cand_key in ("completed_at", "failed_at", "expired_at", "cancelled_at"):
                        if batch_status.get(cand_key) is not None:
                            raw_terminal = batch_status.get(cand_key)
                            break

    norm_status: str | None = None
    if raw_status is not None:
        if not isinstance(raw_status, str) or not raw_status.strip():
            raise ValueError(f"batch status must be a non-empty string or None, got {raw_status!r}")
        norm_status = raw_status.strip().lower()
        if (
            norm_status not in ALLOWED_GENAI_BATCH_TERMINAL_STATUSES
            and norm_status not in NON_TERMINAL_GENAI_BATCH_STATUSES
        ):
            raise ValueError(f"Unrecognized batch lifecycle status: {raw_status!r}")

    sub_epoch = _parse_utc_epoch_seconds(raw_submitted, name="submitted_at")
    term_epoch = _parse_utc_epoch_seconds(raw_terminal, name="terminal_at")

    dedup_material = (
        f"{provider}|{norm_model}|{raw_batch_id.strip()}"
        if isinstance(raw_batch_id, str) and raw_batch_id.strip()
        else f"{provider}|{norm_model}|{norm_status}|{sub_epoch}|{term_epoch}"
    )
    dedup_key = hashlib.sha256(dedup_material.encode("utf-8")).hexdigest()[:24]

    if norm_status in NON_TERMINAL_GENAI_BATCH_STATUSES:
        return BatchLifecycleTelemetry(
            provider=provider,
            model=norm_model,
            terminal_status=None,
            raw_status=norm_status,
            submitted_at_epoch_s=sub_epoch,
            terminal_at_epoch_s=None,
            submission_to_terminal_duration_s=None,
            duration_measured=False,
            observation_status="UNMEASURED",
            absent_reason="batch_non_terminal",
            batch_dedup_key=dedup_key,
            operation_name=operation_name,
            cache_ttl=resolved_ttl,
            workload=workload,
        )

    resolved_if_terminal = (
        norm_status if norm_status in ALLOWED_GENAI_BATCH_TERMINAL_STATUSES else None
    )
    if sub_epoch is None:
        return BatchLifecycleTelemetry(
            provider=provider,
            model=norm_model,
            terminal_status=resolved_if_terminal,
            raw_status=norm_status,
            submitted_at_epoch_s=None,
            terminal_at_epoch_s=term_epoch,
            submission_to_terminal_duration_s=None,
            duration_measured=False,
            observation_status="UNMEASURED",
            absent_reason="missing_submitted_at",
            batch_dedup_key=dedup_key,
            operation_name=operation_name,
            cache_ttl=resolved_ttl,
            workload=workload,
        )

    if term_epoch is None:
        return BatchLifecycleTelemetry(
            provider=provider,
            model=norm_model,
            terminal_status=resolved_if_terminal,
            raw_status=norm_status,
            submitted_at_epoch_s=sub_epoch,
            terminal_at_epoch_s=None,
            submission_to_terminal_duration_s=None,
            duration_measured=False,
            observation_status="UNMEASURED",
            absent_reason="missing_terminal_at",
            batch_dedup_key=dedup_key,
            operation_name=operation_name,
            cache_ttl=resolved_ttl,
            workload=workload,
        )

    duration_s = term_epoch - sub_epoch
    if duration_s < 0.0:
        raise ValueError(
            f"Batch terminal_at ({term_epoch}) precedes submitted_at ({sub_epoch}): "
            f"duration_s={duration_s}"
        )

    resolved_terminal_status = (
        norm_status
        if norm_status is not None
        else ("ended" if provider == "anthropic" else "completed")
    )
    return BatchLifecycleTelemetry(
        provider=provider,
        model=norm_model,
        terminal_status=resolved_terminal_status,
        raw_status=norm_status or resolved_terminal_status,
        submitted_at_epoch_s=sub_epoch,
        terminal_at_epoch_s=term_epoch,
        submission_to_terminal_duration_s=duration_s,
        duration_measured=True,
        observation_status="MEASURED",
        absent_reason=None,
        batch_dedup_key=dedup_key,
        operation_name=operation_name,
        cache_ttl=resolved_ttl,
        workload=workload,
    )


@dataclass(frozen=True, slots=True)
class StreamingTokenRateTelemetry:
    """Independently observed streaming decode throughput & inter-chunk latency meter."""

    provider: Literal["anthropic", "openai"]
    model: str
    is_stream: bool
    observed_output_tokens: int | None
    chunk_count: int
    time_to_first_chunk_s: float | None
    inter_chunk_latencies_s: tuple[float, ...]
    decode_duration_s: float | None
    client_time_per_output_token_s: float | None
    output_tokens_per_second: float | None
    rate_measured: bool
    observation_status: Literal["MEASURED", "UNMEASURED"]
    absent_reason: str | None = None
    first_chunk_output_tokens: int | None = None
    timing_source: Literal["client_arrival", "server_clock"] = "client_arrival"
    server_time_per_output_token_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "is_stream": self.is_stream,
            "observed_output_tokens": self.observed_output_tokens,
            "first_chunk_output_tokens": self.first_chunk_output_tokens,
            "chunk_count": self.chunk_count,
            "time_to_first_chunk_s": self.time_to_first_chunk_s,
            "inter_chunk_latencies_s": list(self.inter_chunk_latencies_s),
            "decode_duration_s": self.decode_duration_s,
            "client_time_per_output_token_s": self.client_time_per_output_token_s,
            "server_time_per_output_token_s": self.server_time_per_output_token_s,
            "timing_source": self.timing_source,
            "output_tokens_per_second": self.output_tokens_per_second,
            "rate_measured": self.rate_measured,
            "observation_status": self.observation_status,
            "absent_reason": self.absent_reason,
        }


def compute_streaming_token_rate_telemetry(
    *,
    provider: Literal["anthropic", "openai"],
    model: str,
    observed_output_tokens: int | None,
    first_chunk_output_tokens: int | None = None,
    is_stream: bool = True,
    chunk_timestamps_s: Sequence[float | int] | None = None,
    first_chunk_at_s: float | int | None = None,
    last_chunk_at_s: float | int | None = None,
    request_start_at_s: float | int | None = None,
    timing_source: Literal["client_arrival", "server_clock"] = "client_arrival",
    server_time_per_output_token_s: float | int | None = None,
) -> StreamingTokenRateTelemetry:
    """Compute independently observed client streaming token rate (`{token}/s`) cleanly.

    Client chunk arrival timestamps remain strictly client-side (`time_to_first_chunk`,
    `time_per_output_chunk`, `tier0.genai.stream.output_token_rate`). The
    `server_time_per_output_token_s` field is populated ONLY when explicit
    `timing_source="server_clock"` provenance is supplied, never derived from client arrival
    timestamps. Post-first-chunk token rate requires a measured
    `first_chunk_output_tokens` count (`(observed_output_tokens - first_chunk_output_tokens) /
    (last_chunk_at_s - first_chunk_at_s)`) and is marked UNMEASURED/absent otherwise.
    """
    if provider not in ALLOWED_GENAI_PROVIDERS:
        raise ValueError(f"Unsupported provider for streaming token rate telemetry: {provider!r}")
    norm_model = validate_genai_low_cardinality_model(model, provider=provider)
    _validate_strict_bool(is_stream, name="is_stream")
    if timing_source not in {"client_arrival", "server_clock"}:
        raise ValueError(
            f"timing_source must be 'client_arrival' or 'server_clock', got {timing_source!r}"
        )
    if observed_output_tokens is not None:
        observed_output_tokens = _validate_non_negative_int(
            observed_output_tokens, name="observed_output_tokens"
        )
    if first_chunk_output_tokens is not None:
        first_chunk_output_tokens = _validate_positive_int(
            first_chunk_output_tokens, name="first_chunk_output_tokens"
        )
    validated_server_tpot: float | None = None
    if server_time_per_output_token_s is not None:
        if timing_source != "server_clock":
            raise ValueError("server_time_per_output_token_s requires timing_source='server_clock'")
        sv = _validate_finite_non_negative_float(
            server_time_per_output_token_s, name="server_time_per_output_token_s"
        )
        if sv <= 0.0:
            raise ValueError("server_time_per_output_token_s must be > 0")
        validated_server_tpot = sv
    req_start = (
        _validate_finite_non_negative_float(request_start_at_s, name="request_start_at_s")
        if request_start_at_s is not None
        else None
    )

    if not is_stream:
        return StreamingTokenRateTelemetry(
            provider=provider,
            model=norm_model,
            is_stream=False,
            observed_output_tokens=observed_output_tokens,
            first_chunk_output_tokens=first_chunk_output_tokens,
            chunk_count=0,
            time_to_first_chunk_s=None,
            inter_chunk_latencies_s=(),
            decode_duration_s=None,
            client_time_per_output_token_s=None,
            server_time_per_output_token_s=None,
            timing_source=timing_source,
            output_tokens_per_second=None,
            rate_measured=False,
            observation_status="UNMEASURED",
            absent_reason="non_streaming",
        )

    inter_chunks: tuple[float, ...] = ()
    chunk_count = 0
    first_s: float | None = None
    last_s: float | None = None

    if chunk_timestamps_s is not None:
        if isinstance(chunk_timestamps_s, (str, bytes, bytearray)):
            raise ValueError("chunk_timestamps_s must be a sequence of monotonic seconds")
        parsed_ts = [
            _validate_finite_non_negative_float(ts, name=f"chunk_timestamps_s[{idx}]")
            for idx, ts in enumerate(chunk_timestamps_s)
        ]
        for idx in range(1, len(parsed_ts)):
            if parsed_ts[idx] < parsed_ts[idx - 1]:
                raise ValueError(
                    f"chunk_timestamps_s must be monotonically non-decreasing "
                    f"(index {idx}: {parsed_ts[idx]} < {parsed_ts[idx - 1]})"
                )
        chunk_count = len(parsed_ts)
        if chunk_count == 0:
            return StreamingTokenRateTelemetry(
                provider=provider,
                model=norm_model,
                is_stream=True,
                observed_output_tokens=observed_output_tokens,
                first_chunk_output_tokens=first_chunk_output_tokens,
                chunk_count=0,
                time_to_first_chunk_s=None,
                inter_chunk_latencies_s=(),
                decode_duration_s=None,
                client_time_per_output_token_s=None,
                server_time_per_output_token_s=validated_server_tpot,
                timing_source=timing_source,
                output_tokens_per_second=None,
                rate_measured=False,
                observation_status="UNMEASURED",
                absent_reason="missing_stream_timestamps",
            )
        first_s = parsed_ts[0]
        last_s = parsed_ts[-1]
        inter_chunks = tuple(parsed_ts[i] - parsed_ts[i - 1] for i in range(1, chunk_count))
        ttfc = (first_s - req_start) if req_start is not None else None
        if ttfc is not None and ttfc < 0.0:
            raise ValueError(
                f"first chunk timestamp ({first_s}) precedes request_start_at_s ({req_start})"
            )
        if chunk_count < 2:
            return StreamingTokenRateTelemetry(
                provider=provider,
                model=norm_model,
                is_stream=True,
                observed_output_tokens=observed_output_tokens,
                first_chunk_output_tokens=first_chunk_output_tokens,
                chunk_count=chunk_count,
                time_to_first_chunk_s=ttfc,
                inter_chunk_latencies_s=(),
                decode_duration_s=None,
                client_time_per_output_token_s=None,
                server_time_per_output_token_s=validated_server_tpot,
                timing_source=timing_source,
                output_tokens_per_second=None,
                rate_measured=False,
                observation_status="UNMEASURED",
                absent_reason="insufficient_stream_chunks",
            )
    else:
        if first_chunk_at_s is None or last_chunk_at_s is None:
            return StreamingTokenRateTelemetry(
                provider=provider,
                model=norm_model,
                is_stream=True,
                observed_output_tokens=observed_output_tokens,
                first_chunk_output_tokens=first_chunk_output_tokens,
                chunk_count=0,
                time_to_first_chunk_s=None,
                inter_chunk_latencies_s=(),
                decode_duration_s=None,
                client_time_per_output_token_s=None,
                server_time_per_output_token_s=validated_server_tpot,
                timing_source=timing_source,
                output_tokens_per_second=None,
                rate_measured=False,
                observation_status="UNMEASURED",
                absent_reason="missing_stream_timestamps",
            )
        first_s = _validate_finite_non_negative_float(first_chunk_at_s, name="first_chunk_at_s")
        last_s = _validate_finite_non_negative_float(last_chunk_at_s, name="last_chunk_at_s")
        if last_s < first_s:
            raise ValueError(
                f"last_chunk_at_s ({last_s}) cannot precede first_chunk_at_s ({first_s})"
            )
        chunk_count = 2 if last_s > first_s else 1
        ttfc = (first_s - req_start) if req_start is not None else None
        if ttfc is not None and ttfc < 0.0:
            raise ValueError(
                f"first_chunk_at_s ({first_s}) precedes request_start_at_s ({req_start})"
            )

    decode_s = last_s - first_s
    if observed_output_tokens is None:
        return StreamingTokenRateTelemetry(
            provider=provider,
            model=norm_model,
            is_stream=True,
            observed_output_tokens=None,
            first_chunk_output_tokens=first_chunk_output_tokens,
            chunk_count=chunk_count,
            time_to_first_chunk_s=ttfc,
            inter_chunk_latencies_s=inter_chunks,
            decode_duration_s=decode_s,
            client_time_per_output_token_s=None,
            server_time_per_output_token_s=validated_server_tpot,
            timing_source=timing_source,
            output_tokens_per_second=None,
            rate_measured=False,
            observation_status="UNMEASURED",
            absent_reason="missing_output_tokens",
        )
    if first_chunk_output_tokens is None:
        return StreamingTokenRateTelemetry(
            provider=provider,
            model=norm_model,
            is_stream=True,
            observed_output_tokens=observed_output_tokens,
            first_chunk_output_tokens=None,
            chunk_count=chunk_count,
            time_to_first_chunk_s=ttfc,
            inter_chunk_latencies_s=inter_chunks,
            decode_duration_s=decode_s,
            client_time_per_output_token_s=None,
            server_time_per_output_token_s=validated_server_tpot,
            timing_source=timing_source,
            output_tokens_per_second=None,
            rate_measured=False,
            observation_status="UNMEASURED",
            absent_reason="missing_first_chunk_token_count",
        )
    if observed_output_tokens <= first_chunk_output_tokens:
        return StreamingTokenRateTelemetry(
            provider=provider,
            model=norm_model,
            is_stream=True,
            observed_output_tokens=observed_output_tokens,
            first_chunk_output_tokens=first_chunk_output_tokens,
            chunk_count=chunk_count,
            time_to_first_chunk_s=ttfc,
            inter_chunk_latencies_s=inter_chunks,
            decode_duration_s=decode_s,
            client_time_per_output_token_s=None,
            server_time_per_output_token_s=validated_server_tpot,
            timing_source=timing_source,
            output_tokens_per_second=None,
            rate_measured=False,
            observation_status="UNMEASURED",
            absent_reason="insufficient_output_tokens",
        )
    if decode_s <= 0.0:
        return StreamingTokenRateTelemetry(
            provider=provider,
            model=norm_model,
            is_stream=True,
            observed_output_tokens=observed_output_tokens,
            first_chunk_output_tokens=first_chunk_output_tokens,
            chunk_count=chunk_count,
            time_to_first_chunk_s=ttfc,
            inter_chunk_latencies_s=inter_chunks,
            decode_duration_s=decode_s,
            client_time_per_output_token_s=None,
            server_time_per_output_token_s=validated_server_tpot,
            timing_source=timing_source,
            output_tokens_per_second=None,
            rate_measured=False,
            observation_status="UNMEASURED",
            absent_reason="zero_decode_interval",
        )

    tokens_after_first = observed_output_tokens - first_chunk_output_tokens
    client_tpot_s = decode_s / tokens_after_first
    tps = tokens_after_first / decode_s
    resolved_server_tpot = (
        validated_server_tpot
        if validated_server_tpot is not None
        else (client_tpot_s if timing_source == "server_clock" else None)
    )
    return StreamingTokenRateTelemetry(
        provider=provider,
        model=norm_model,
        is_stream=True,
        observed_output_tokens=observed_output_tokens,
        first_chunk_output_tokens=first_chunk_output_tokens,
        chunk_count=chunk_count,
        time_to_first_chunk_s=ttfc,
        inter_chunk_latencies_s=inter_chunks,
        decode_duration_s=decode_s,
        client_time_per_output_token_s=client_tpot_s,
        server_time_per_output_token_s=resolved_server_tpot,
        timing_source=timing_source,
        output_tokens_per_second=tps,
        rate_measured=True,
        observation_status="MEASURED",
        absent_reason=None,
    )


def extract_batch_result_usage(
    record: Mapping[str, Any],
    *,
    provider: Literal["anthropic", "openai"],
) -> dict[str, Any] | None:
    """Extract real provider usage from a single Anthropic or OpenAI batch result record.

    Returns `None` when the batch item failed/canceled/expired or omitted provider `usage`
    (never synthesizes zero counters).
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"batch result record must be a mapping, got {type(record).__name__}")
    if provider == "anthropic":
        result = record.get("result")
        if not isinstance(result, Mapping) or result.get("type") != "succeeded":
            return None
        message = result.get("message")
        if not isinstance(message, Mapping):
            return None
        usage = message.get("usage")
        return dict(usage) if isinstance(usage, Mapping) else None
    if provider == "openai":
        if record.get("error") is not None:
            return None
        response = record.get("response")
        if not isinstance(response, Mapping):
            return None
        status_code = response.get("status_code")
        if isinstance(status_code, bool) or not isinstance(status_code, int):
            return None
        if not (200 <= status_code < 300):
            return None
        body = response.get("body")
        if not isinstance(body, Mapping):
            return None
        usage = body.get("usage")
        return dict(usage) if isinstance(usage, Mapping) else None
    raise ValueError(f"Unsupported provider for batch result usage extraction: {provider!r}")


@dataclass(frozen=True, slots=True)
class BatchTokenComparison:
    """Exact comparison of real provider-measured batch tokens vs baseline tokens."""

    batch_measured_count: int
    batch_unmeasured_count: int
    baseline_measured_count: int
    baseline_unmeasured_count: int
    comparison_complete: bool
    batch_total_input_tokens: int | None
    batch_uncached_input_tokens: int | None
    batch_cache_creation_input_tokens: int | None
    batch_cache_read_input_tokens: int | None
    batch_output_tokens: int | None
    batch_estimated_total_cost_usd: Decimal | None
    baseline_total_input_tokens: int | None
    baseline_uncached_input_tokens: int | None
    baseline_cache_creation_input_tokens: int | None
    baseline_cache_read_input_tokens: int | None
    baseline_output_tokens: int | None
    baseline_estimated_total_cost_usd: Decimal | None
    input_token_delta: int | None
    output_token_delta: int | None
    cache_read_token_delta: int | None
    cost_delta_usd: Decimal | None
    cost_savings_pct: Decimal | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_measured_count": self.batch_measured_count,
            "batch_unmeasured_count": self.batch_unmeasured_count,
            "baseline_measured_count": self.baseline_measured_count,
            "baseline_unmeasured_count": self.baseline_unmeasured_count,
            "comparison_complete": self.comparison_complete,
            "batch_total_input_tokens": self.batch_total_input_tokens,
            "batch_uncached_input_tokens": self.batch_uncached_input_tokens,
            "batch_cache_creation_input_tokens": self.batch_cache_creation_input_tokens,
            "batch_cache_read_input_tokens": self.batch_cache_read_input_tokens,
            "batch_output_tokens": self.batch_output_tokens,
            "batch_estimated_total_cost_usd": (
                str(self.batch_estimated_total_cost_usd)
                if self.batch_estimated_total_cost_usd is not None
                else None
            ),
            "baseline_total_input_tokens": self.baseline_total_input_tokens,
            "baseline_uncached_input_tokens": self.baseline_uncached_input_tokens,
            "baseline_cache_creation_input_tokens": self.baseline_cache_creation_input_tokens,
            "baseline_cache_read_input_tokens": self.baseline_cache_read_input_tokens,
            "baseline_output_tokens": self.baseline_output_tokens,
            "baseline_estimated_total_cost_usd": (
                str(self.baseline_estimated_total_cost_usd)
                if self.baseline_estimated_total_cost_usd is not None
                else None
            ),
            "input_token_delta": self.input_token_delta,
            "output_token_delta": self.output_token_delta,
            "cache_read_token_delta": self.cache_read_token_delta,
            "cost_delta_usd": str(self.cost_delta_usd) if self.cost_delta_usd is not None else None,
            "cost_savings_pct": (
                str(self.cost_savings_pct) if self.cost_savings_pct is not None else None
            ),
        }


def _aggregate_measured_cohort(
    cohort: Sequence[PromptCacheTelemetry],
) -> tuple[int, int, int | None, int | None, int | None, int | None, int | None, Decimal | None]:
    measured = [item for item in cohort if item.usage_measured]
    unmeasured_count = len(cohort) - len(measured)
    if not measured:
        return 0, unmeasured_count, None, None, None, None, None, None
    total_in = sum(int(item.total_input_tokens or 0) for item in measured)
    uncached_in = (
        sum(
            int(item.uncached_input_tokens)
            for item in measured
            if item.uncached_input_tokens is not None
        )
        if all(item.uncached_input_tokens is not None for item in measured)
        else None
    )
    cache_create = (
        sum(
            int(item.cache_creation_input_tokens)
            for item in measured
            if item.cache_creation_input_tokens is not None
        )
        if all(item.cache_creation_input_tokens is not None for item in measured)
        else None
    )
    cache_read = (
        sum(
            int(item.cache_read_input_tokens)
            for item in measured
            if item.cache_read_input_tokens is not None
        )
        if all(item.cache_read_input_tokens is not None for item in measured)
        else None
    )
    out_tok = sum(int(item.output_tokens or 0) for item in measured)
    cost_usd = (
        sum(
            (
                item.estimated_total_cost_usd
                for item in measured
                if item.estimated_total_cost_usd is not None
            ),
            Decimal("0"),
        )
        if all(item.estimated_total_cost_usd is not None for item in measured)
        else None
    )
    return (
        len(measured),
        unmeasured_count,
        total_in,
        uncached_in,
        cache_create,
        cache_read,
        out_tok,
        cost_usd,
    )


def compare_batch_token_usage(
    batch_telemetry: Sequence[PromptCacheTelemetry],
    baseline_telemetry: Sequence[PromptCacheTelemetry],
) -> BatchTokenComparison:
    """Compare real provider-measured batch telemetry vs a baseline cohort without silent 0s."""
    for idx, item in enumerate(batch_telemetry):
        if not isinstance(item, PromptCacheTelemetry):
            raise ValueError(f"batch_telemetry[{idx}] must be PromptCacheTelemetry")
        if not item.is_batch:
            raise ValueError(f"batch_telemetry[{idx}] must have is_batch=True")
    for idx, item in enumerate(baseline_telemetry):
        if not isinstance(item, PromptCacheTelemetry):
            raise ValueError(f"baseline_telemetry[{idx}] must be PromptCacheTelemetry")

    (
        b_meas,
        b_unmeas,
        b_in,
        b_uncached,
        b_create,
        b_read,
        b_out,
        b_cost,
    ) = _aggregate_measured_cohort(batch_telemetry)
    (
        base_meas,
        base_unmeas,
        base_in,
        base_uncached,
        base_create,
        base_read,
        base_out,
        base_cost,
    ) = _aggregate_measured_cohort(baseline_telemetry)

    complete = b_meas > 0 and base_meas > 0 and b_unmeas == 0 and base_unmeas == 0
    if complete:
        assert b_in is not None and base_in is not None
        assert b_out is not None and base_out is not None
        in_delta: int | None = b_in - base_in
        out_delta: int | None = b_out - base_out
        cr_delta: int | None = (
            b_read - base_read if (b_read is not None and base_read is not None) else None
        )
        cost_delta: Decimal | None = (
            b_cost - base_cost if (b_cost is not None and base_cost is not None) else None
        )
        savings_pct: Decimal | None = (
            ((base_cost - b_cost) / base_cost) * Decimal("100")
            if (b_cost is not None and base_cost is not None and base_cost > Decimal("0"))
            else None
        )
    else:
        in_delta = None
        out_delta = None
        cr_delta = None
        cost_delta = None
        savings_pct = None

    return BatchTokenComparison(
        batch_measured_count=b_meas,
        batch_unmeasured_count=b_unmeas,
        baseline_measured_count=base_meas,
        baseline_unmeasured_count=base_unmeas,
        comparison_complete=complete,
        batch_total_input_tokens=b_in,
        batch_uncached_input_tokens=b_uncached,
        batch_cache_creation_input_tokens=b_create,
        batch_cache_read_input_tokens=b_read,
        batch_output_tokens=b_out,
        batch_estimated_total_cost_usd=b_cost,
        baseline_total_input_tokens=base_in,
        baseline_uncached_input_tokens=base_uncached,
        baseline_cache_creation_input_tokens=base_create,
        baseline_cache_read_input_tokens=base_read,
        baseline_output_tokens=base_out,
        baseline_estimated_total_cost_usd=base_cost,
        input_token_delta=in_delta,
        output_token_delta=out_delta,
        cache_read_token_delta=cr_delta,
        cost_delta_usd=cost_delta,
        cost_savings_pct=savings_pct,
    )


def _make_genai_observation_id(
    provider: str,
    *,
    mode: str,
    provider_response_id: Any = None,
    extra_parts: Sequence[str] = (),
) -> str:
    """Derive a privacy-safe, opaque observation identity for receipt accumulation & OTel dedup."""
    norm_id = (
        provider_response_id.strip()
        if isinstance(provider_response_id, str) and provider_response_id.strip()
        else ""
    )
    cleaned_extra = [p.strip() for p in extra_parts if isinstance(p, str) and p.strip()]
    if norm_id or cleaned_extra:
        material = "|".join([provider, mode, norm_id, *cleaned_extra])
    else:
        material = f"{provider}|{mode}|anon|{uuid.uuid4().hex}"
    return f"obs-{hashlib.sha256(material.encode('utf-8')).hexdigest()[:32]}"


@dataclass(frozen=True, slots=True)
class GenAiOtelMeterRecord:
    """Private, low-cardinality Item 500 OTel GenAI observation record for existing emitters."""

    semconv_version: str
    provider: Literal["anthropic", "openai"]
    model: str
    operation_name: str
    execution_mode: Literal["sync", "batch", "stream"]
    workload: str
    attributes: Mapping[str, str]
    token_telemetry: PromptCacheTelemetry
    batch_lifecycle: BatchLifecycleTelemetry | None = None
    streaming_rate: StreamingTokenRateTelemetry | None = None
    observation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "semconv_version": self.semconv_version,
            "provider": self.provider,
            "model": self.model,
            "operation_name": self.operation_name,
            "execution_mode": self.execution_mode,
            "workload": self.workload,
            "attributes": dict(self.attributes),
            "token_telemetry": self.token_telemetry.to_dict(),
            "batch_lifecycle": (
                self.batch_lifecycle.to_dict() if self.batch_lifecycle is not None else None
            ),
            "streaming_rate": (
                self.streaming_rate.to_dict() if self.streaming_rate is not None else None
            ),
        }
        if self.observation_id is not None:
            out["observation_id"] = self.observation_id
        return out


def build_genai_otel_meter_record(
    token_telemetry: PromptCacheTelemetry,
    *,
    operation_name: str = "chat",
    execution_mode: Literal["sync", "batch", "stream"] | None = None,
    workload: str = "unspecified",
    batch_lifecycle: BatchLifecycleTelemetry | None = None,
    streaming_rate: StreamingTokenRateTelemetry | None = None,
    observation_id: str | None = None,
) -> GenAiOtelMeterRecord:
    """Assemble a validated, private, low-cardinality Item 500 GenAI OTel meter record."""
    if not isinstance(token_telemetry, PromptCacheTelemetry):
        raise ValueError("token_telemetry must be a PromptCacheTelemetry instance")
    if token_telemetry.provider not in ALLOWED_GENAI_PROVIDERS:
        raise ValueError(f"Unsupported provider: {token_telemetry.provider!r}")
    norm_model = validate_genai_low_cardinality_model(
        token_telemetry.model, provider=token_telemetry.provider
    )
    if operation_name not in ALLOWED_GENAI_OPERATION_NAMES:
        raise ValueError(
            f"operation_name must be in {sorted(ALLOWED_GENAI_OPERATION_NAMES)}, "
            f"got {operation_name!r}"
        )
    if workload not in ALLOWED_GENAI_WORKLOADS:
        raise ValueError(f"workload must be in {sorted(ALLOWED_GENAI_WORKLOADS)}, got {workload!r}")

    if execution_mode is None:
        if token_telemetry.is_batch:
            resolved_mode: Literal["sync", "batch", "stream"] = "batch"
        elif streaming_rate is not None and streaming_rate.is_stream:
            resolved_mode = "stream"
        else:
            resolved_mode = "sync"
    else:
        if execution_mode not in ALLOWED_GENAI_EXECUTION_MODES:
            raise ValueError(
                f"execution_mode must be in {sorted(ALLOWED_GENAI_EXECUTION_MODES)}, "
                f"got {execution_mode!r}"
            )
        resolved_mode = execution_mode

    if resolved_mode == "batch" and not token_telemetry.is_batch:
        raise ValueError("execution_mode='batch' requires token_telemetry.is_batch=True")
    if resolved_mode != "batch" and token_telemetry.is_batch:
        raise ValueError("token_telemetry.is_batch=True requires execution_mode='batch'")

    if batch_lifecycle is not None:
        if not isinstance(batch_lifecycle, BatchLifecycleTelemetry):
            raise ValueError("batch_lifecycle must be a BatchLifecycleTelemetry instance or None")
        if batch_lifecycle.provider != token_telemetry.provider:
            raise ValueError("batch_lifecycle.provider must match token_telemetry.provider")
        if batch_lifecycle.model != norm_model:
            raise ValueError("batch_lifecycle.model must match normalized token_telemetry.model")

    if streaming_rate is not None:
        if not isinstance(streaming_rate, StreamingTokenRateTelemetry):
            raise ValueError(
                "streaming_rate must be a StreamingTokenRateTelemetry instance or None"
            )
        if streaming_rate.provider != token_telemetry.provider:
            raise ValueError("streaming_rate.provider must match token_telemetry.provider")
        if streaming_rate.model != norm_model:
            raise ValueError("streaming_rate.model must match normalized token_telemetry.model")

    norm_obs_id: str | None = None
    if observation_id is not None:
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("observation_id must be a non-empty string when provided")
        norm_obs_id = observation_id.strip()
        if len(norm_obs_id) > 128 or norm_obs_id.lower().startswith(
            _FORBIDDEN_MODEL_SECRET_PREFIXES
        ):
            raise ValueError("observation_id rejected: exceeds length or resembles secret material")

    attrs = MappingProxyType(
        {
            OTEL_ATTR_GEN_AI_PROVIDER_NAME: token_telemetry.provider,
            OTEL_ATTR_GEN_AI_OPERATION_NAME: operation_name,
            OTEL_ATTR_GEN_AI_REQUEST_MODEL: norm_model,
            OTEL_ATTR_TIER0_GENAI_EXECUTION_MODE: resolved_mode,
            OTEL_ATTR_TIER0_GENAI_CACHE_TTL: token_telemetry.cache_ttl,
            OTEL_ATTR_TIER0_GENAI_WORKLOAD: workload,
        }
    )
    return GenAiOtelMeterRecord(
        semconv_version=OTEL_GENAI_SEMCONV_VERSION,
        provider=token_telemetry.provider,
        model=norm_model,
        operation_name=operation_name,
        execution_mode=resolved_mode,
        workload=workload,
        attributes=attrs,
        token_telemetry=token_telemetry,
        batch_lifecycle=batch_lifecycle,
        streaming_rate=streaming_rate,
        observation_id=norm_obs_id,
    )


def compute_genai_receipt_content_sha256(
    observations: Sequence[Mapping[str, Any]],
    batch_lifecycles: Sequence[Mapping[str, Any]] = (),
    *,
    schema_version: str = GENAI_METER_RECEIPT_SCHEMA,
    source_id: str,
    source_kind: str,
    source_generated_at_utc: str,
    published_at_utc: str,
    provider_event_at_utc: str | None = None,
) -> str:
    """Compute canonical SHA-256 binding identity, attested clocks, observations, & lifecycles."""
    return canonical_json_sha256(
        {
            "schema_version": schema_version,
            "source_id": source_id,
            "source_kind": source_kind,
            "provider_event_at_utc": provider_event_at_utc,
            "source_generated_at_utc": source_generated_at_utc,
            "published_at_utc": published_at_utc,
            "observations": list(observations),
            "batch_lifecycles": list(batch_lifecycles),
        }
    )


def _format_utc_iso(value: datetime | str | None, *, fallback: datetime | None) -> str:
    if value is None:
        if fallback is None:
            raise ValueError(
                "source_generated_at_utc is required and must be an attested timezone-aware clock"
            )
        dt_obj = fallback
    elif isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Receipt timestamp datetime must be timezone-aware")
        dt_obj = value.astimezone(UTC)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Receipt timestamp ISO string must be non-empty")
        iso = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
        parsed = datetime.fromisoformat(iso)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("Receipt timestamp ISO string must include timezone")
        dt_obj = parsed.astimezone(UTC)
    else:
        raise ValueError(f"Unsupported receipt timestamp type: {type(value).__name__}")
    return dt_obj.isoformat().replace("+00:00", "Z")


def build_genai_meter_receipt(
    observations: Sequence[GenAiOtelMeterRecord | Mapping[str, Any]],
    *,
    batch_lifecycles: Sequence[BatchLifecycleTelemetry | Mapping[str, Any]] = (),
    source_id: str = "item500-prompt-cache-bank",
    source_kind: str = "provider_batch_and_stream_meter",
    provider_event_at_utc: datetime | str | None = None,
    source_generated_at_utc: datetime | str | None = None,
    published_at_utc: datetime | str | None = None,
    max_age_seconds: int = 3600,
) -> dict[str, Any]:
    """Build a versioned, cryptographically bound GenAI meter receipt for farm aggregation.

    Requires an explicit attested `source_generated_at_utc` (never defaults to `now()`), keeps
    provider event time, issuer read time, and publication time distinct, and binds `source_id`,
    `source_kind`, clocks, observations, and batch lifecycles inside `content_sha256`.
    """
    if source_id not in ALLOWED_GENAI_RECEIPT_SOURCE_IDS:
        raise ValueError(
            f"source_id must be in {sorted(ALLOWED_GENAI_RECEIPT_SOURCE_IDS)}, got {source_id!r}"
        )
    if source_kind not in ALLOWED_GENAI_RECEIPT_SOURCE_KINDS:
        raise ValueError(
            f"source_kind must be in {sorted(ALLOWED_GENAI_RECEIPT_SOURCE_KINDS)}, "
            f"got {source_kind!r}"
        )
    max_age = _validate_positive_int(max_age_seconds, name="max_age_seconds")
    now = datetime.now(UTC)
    src_iso = _format_utc_iso(source_generated_at_utc, fallback=None)
    pub_iso = _format_utc_iso(published_at_utc, fallback=now)
    prov_iso = (
        _format_utc_iso(provider_event_at_utc, fallback=None)
        if provider_event_at_utc is not None
        else None
    )
    src_epoch = _parse_utc_epoch_seconds(src_iso, name="source_generated_at_utc")
    pub_epoch = _parse_utc_epoch_seconds(pub_iso, name="published_at_utc")
    prov_epoch = (
        _parse_utc_epoch_seconds(prov_iso, name="provider_event_at_utc")
        if prov_iso is not None
        else None
    )
    assert src_epoch is not None and pub_epoch is not None
    if prov_epoch is not None and src_epoch < prov_epoch:
        raise ValueError("source_generated_at_utc cannot precede provider_event_at_utc")
    if pub_epoch < src_epoch:
        raise ValueError("published_at_utc cannot precede source_generated_at_utc")

    serialized_obs: list[dict[str, Any]] = []
    obs_index_by_id: dict[str, int] = {}
    for idx, item in enumerate(observations):
        if isinstance(item, GenAiOtelMeterRecord):
            obs_dict = item.to_dict()
        elif isinstance(item, Mapping):
            obs_dict = dict(item)
        else:
            raise ValueError(f"observations[{idx}] must be GenAiOtelMeterRecord or Mapping")
        raw_obs_id = obs_dict.get("observation_id")
        if isinstance(raw_obs_id, str) and raw_obs_id.strip():
            obs_key = raw_obs_id.strip()
            if obs_key in obs_index_by_id:
                serialized_obs[obs_index_by_id[obs_key]] = obs_dict
            else:
                obs_index_by_id[obs_key] = len(serialized_obs)
                serialized_obs.append(obs_dict)
        else:
            serialized_obs.append(obs_dict)

    serialized_batches: list[dict[str, Any]] = []
    seen_batch_keys: set[str] = set()
    for idx, bl in enumerate(batch_lifecycles):
        if isinstance(bl, BatchLifecycleTelemetry):
            bl_dict = bl.to_dict()
        elif isinstance(bl, Mapping):
            bl_dict = dict(bl)
        else:
            raise ValueError(f"batch_lifecycles[{idx}] must be BatchLifecycleTelemetry or Mapping")
        dedup_k = str(
            bl_dict.get("batch_dedup_key")
            or canonical_json_sha256(
                {
                    "provider": bl_dict.get("provider"),
                    "model": bl_dict.get("model"),
                    "terminal_status": bl_dict.get("terminal_status"),
                    "submitted_at_epoch_s": bl_dict.get("submitted_at_epoch_s"),
                    "terminal_at_epoch_s": bl_dict.get("terminal_at_epoch_s"),
                }
            )
        )
        if dedup_k in seen_batch_keys:
            continue
        seen_batch_keys.add(dedup_k)
        serialized_batches.append(bl_dict)

    digest = compute_genai_receipt_content_sha256(
        serialized_obs,
        serialized_batches,
        schema_version=GENAI_METER_RECEIPT_SCHEMA,
        source_id=source_id,
        source_kind=source_kind,
        provider_event_at_utc=prov_iso,
        source_generated_at_utc=src_iso,
        published_at_utc=pub_iso,
    )
    return {
        "schema_version": GENAI_METER_RECEIPT_SCHEMA,
        "semconv_version": OTEL_GENAI_SEMCONV_VERSION,
        "source_id": source_id,
        "source_kind": source_kind,
        "provider_event_at_utc": prov_iso,
        "source_generated_at_utc": src_iso,
        "published_at_utc": pub_iso,
        "max_age_seconds": max_age,
        "content_sha256": digest,
        "observations": serialized_obs,
        "batch_lifecycles": serialized_batches,
    }


def _load_valid_existing_genai_receipt(
    target_path: Path,
    *,
    expected_source_id: str,
) -> dict[str, Any] | None:
    """Return an intact, verified existing v1 receipt for merging, or None if absent/invalid."""
    if not target_path.is_file():
        return None
    try:
        raw = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, Mapping):
        return None
    if raw.get("schema_version") != GENAI_METER_RECEIPT_SCHEMA:
        return None
    source_id = raw.get("source_id")
    source_kind = raw.get("source_kind")
    if (
        source_id != expected_source_id
        or not isinstance(source_kind, str)
        or source_kind not in ALLOWED_GENAI_RECEIPT_SOURCE_KINDS
    ):
        return None
    obs = raw.get("observations")
    batches = raw.get("batch_lifecycles")
    src_iso = raw.get("source_generated_at_utc")
    pub_iso = raw.get("published_at_utc")
    prov_iso = raw.get("provider_event_at_utc")
    claimed_sha = raw.get("content_sha256")
    raw_max_age = raw.get("max_age_seconds")
    if (
        not isinstance(obs, list)
        or not isinstance(batches, list)
        or not isinstance(src_iso, str)
        or not isinstance(pub_iso, str)
        or (prov_iso is not None and not isinstance(prov_iso, str))
        or not isinstance(claimed_sha, str)
        or isinstance(raw_max_age, bool)
        or not isinstance(raw_max_age, int)
        or raw_max_age <= 0
    ):
        return None
    try:
        actual_sha = compute_genai_receipt_content_sha256(
            obs,
            batches,
            schema_version=GENAI_METER_RECEIPT_SCHEMA,
            source_id=source_id,
            source_kind=source_kind,
            provider_event_at_utc=prov_iso,
            source_generated_at_utc=src_iso,
            published_at_utc=pub_iso,
        )
    except (TypeError, ValueError):
        return None
    if actual_sha != claimed_sha:
        return None
    return dict(raw)


@contextlib.contextmanager
def _genai_receipt_file_lock(lock_path: Path) -> Any:
    if _fcntl is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        _fcntl.flock(lock_handle.fileno(), _fcntl.LOCK_EX)
        try:
            yield
        finally:
            _fcntl.flock(lock_handle.fileno(), _fcntl.LOCK_UN)


def write_genai_meter_receipt(
    manifest_dir: Path | str,
    observations: Sequence[GenAiOtelMeterRecord | Mapping[str, Any]],
    *,
    batch_lifecycles: Sequence[BatchLifecycleTelemetry | Mapping[str, Any]] = (),
    source_id: str = "item500-prompt-cache-bank",
    source_kind: str = "provider_batch_and_stream_meter",
    provider_event_at_utc: datetime | str | None = None,
    source_generated_at_utc: datetime | str | None = None,
    published_at_utc: datetime | str | None = None,
    max_age_seconds: int = 3600,
    filename: str = GENAI_METER_RECEIPT_FILENAME,
    merge_existing: bool = True,
    max_observations: int = MAX_GENAI_RECEIPT_OBSERVATIONS,
    max_batch_lifecycles: int = MAX_GENAI_RECEIPT_BATCH_LIFECYCLES,
) -> tuple[Path, dict[str, Any]]:
    """Atomically write (and optionally accumulate) the versioned Item 500 GenAI meter receipt."""
    max_obs_cap = _validate_positive_int(max_observations, name="max_observations")
    max_batch_cap = _validate_positive_int(max_batch_lifecycles, name="max_batch_lifecycles")
    # Validate inputs and clocks eagerly before touching disk.
    new_receipt = build_genai_meter_receipt(
        observations,
        batch_lifecycles=batch_lifecycles,
        source_id=source_id,
        source_kind=source_kind,
        provider_event_at_utc=provider_event_at_utc,
        source_generated_at_utc=source_generated_at_utc,
        published_at_utc=published_at_utc,
        max_age_seconds=max_age_seconds,
    )
    target_dir = Path(manifest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    lock_path = target_dir / f".{filename}.lock"

    with _genai_receipt_file_lock(lock_path):
        receipt = new_receipt
        if merge_existing and (new_receipt["observations"] or new_receipt["batch_lifecycles"]):
            existing = _load_valid_existing_genai_receipt(
                target_path,
                expected_source_id=source_id,
            )
            if existing is not None:
                new_src_epoch = _parse_utc_epoch_seconds(
                    new_receipt["source_generated_at_utc"], name="source_generated_at_utc"
                )
                ex_src_epoch = _parse_utc_epoch_seconds(
                    existing["source_generated_at_utc"], name="existing.source_generated_at_utc"
                )
                new_pub_epoch = _parse_utc_epoch_seconds(
                    new_receipt["published_at_utc"], name="published_at_utc"
                )
                ex_pub_epoch = _parse_utc_epoch_seconds(
                    existing["published_at_utc"], name="existing.published_at_utc"
                )
                eff_max_age = min(
                    int(existing["max_age_seconds"]), int(new_receipt["max_age_seconds"])
                )
                if (
                    new_src_epoch is not None
                    and ex_src_epoch is not None
                    and new_pub_epoch is not None
                    and ex_pub_epoch is not None
                    and (new_src_epoch - ex_src_epoch) <= float(eff_max_age)
                ):
                    merged_src_iso = (
                        existing["source_generated_at_utc"]
                        if ex_src_epoch > new_src_epoch
                        else new_receipt["source_generated_at_utc"]
                    )
                    merged_src_epoch = max(ex_src_epoch, new_src_epoch)
                    merged_pub_iso = (
                        existing["published_at_utc"]
                        if ex_pub_epoch > new_pub_epoch
                        else new_receipt["published_at_utc"]
                    )
                    if max(ex_pub_epoch, new_pub_epoch) < merged_src_epoch:
                        merged_pub_iso = merged_src_iso

                    prov_candidates: list[tuple[float, str]] = []
                    for cand_iso in (
                        existing.get("provider_event_at_utc"),
                        new_receipt.get("provider_event_at_utc"),
                    ):
                        if isinstance(cand_iso, str):
                            cand_ep = _parse_utc_epoch_seconds(
                                cand_iso, name="provider_event_at_utc"
                            )
                            if cand_ep is not None and cand_ep <= merged_src_epoch:
                                prov_candidates.append((cand_ep, cand_iso))
                    merged_prov_iso = (
                        max(prov_candidates, key=lambda pair: pair[0])[1]
                        if prov_candidates
                        else None
                    )

                    cutoff_epoch = merged_src_epoch - float(eff_max_age)
                    retained_existing_obs: list[dict[str, Any]] = []
                    for ex_obs in existing["observations"]:
                        if not isinstance(ex_obs, Mapping):
                            continue
                        ex_obs_ts = _parse_utc_epoch_seconds(
                            ex_obs.get("observed_at_utc") or existing["source_generated_at_utc"],
                            name="observed_at_utc",
                        )
                        if ex_obs_ts is None or ex_obs_ts < cutoff_epoch:
                            continue
                        ex_obs_copy = dict(ex_obs)
                        ex_obs_copy.setdefault(
                            "observed_at_utc", existing["source_generated_at_utc"]
                        )
                        retained_existing_obs.append(ex_obs_copy)

                    stamped_new_obs: list[dict[str, Any]] = []
                    for n_obs in new_receipt["observations"]:
                        obs_copy = dict(n_obs)
                        obs_copy.setdefault(
                            "observed_at_utc", new_receipt["source_generated_at_utc"]
                        )
                        stamped_new_obs.append(obs_copy)

                    combined_obs = [*retained_existing_obs, *stamped_new_obs]
                    combined_batches = [
                        *existing["batch_lifecycles"],
                        *new_receipt["batch_lifecycles"],
                    ]
                    merged_source_kind = (
                        source_kind
                        if existing["source_kind"] == source_kind
                        else "provider_batch_and_stream_meter"
                    )
                    receipt = build_genai_meter_receipt(
                        combined_obs,
                        batch_lifecycles=combined_batches,
                        source_id=source_id,
                        source_kind=merged_source_kind,
                        provider_event_at_utc=merged_prov_iso,
                        source_generated_at_utc=merged_src_iso,
                        published_at_utc=merged_pub_iso,
                        max_age_seconds=eff_max_age,
                    )
                    if (
                        len(receipt["observations"]) > max_obs_cap
                        or len(receipt["batch_lifecycles"]) > max_batch_cap
                    ):
                        receipt = build_genai_meter_receipt(
                            receipt["observations"][-max_obs_cap:],
                            batch_lifecycles=receipt["batch_lifecycles"][-max_batch_cap:],
                            source_id=source_id,
                            source_kind=merged_source_kind,
                            provider_event_at_utc=merged_prov_iso,
                            source_generated_at_utc=merged_src_iso,
                            published_at_utc=merged_pub_iso,
                            max_age_seconds=eff_max_age,
                        )
        if (
            len(receipt["observations"]) > max_obs_cap
            or len(receipt["batch_lifecycles"]) > max_batch_cap
        ):
            receipt = build_genai_meter_receipt(
                receipt["observations"][-max_obs_cap:],
                batch_lifecycles=receipt["batch_lifecycles"][-max_batch_cap:],
                source_id=receipt["source_id"],
                source_kind=receipt["source_kind"],
                provider_event_at_utc=receipt["provider_event_at_utc"],
                source_generated_at_utc=receipt["source_generated_at_utc"],
                published_at_utc=receipt["published_at_utc"],
                max_age_seconds=receipt["max_age_seconds"],
            )
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".genai-receipt-", suffix=".tmp", dir=str(target_dir)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target_path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
    return target_path, receipt


def ingest_completed_provider_batch_results(
    *,
    provider: Literal["anthropic", "openai"],
    batch_windows: Sequence[Mapping[str, Any]],
    manifest_dir: Path | str,
    source_generated_at_utc: datetime | str,
    published_at_utc: datetime | str | None = None,
    source_id: str = "item500-prompt-cache-bank",
    source_kind: str = "provider_batch_meter",
    max_age_seconds: int = 3600,
    filename: str = GENAI_METER_RECEIPT_FILENAME,
) -> tuple[Path, dict[str, Any]]:
    """Offline issuer-500-completed batch results consumer -> versioned GenAI meter receipt.

    Verifies SHA-256 of each window's raw results bytes against an independently supplied
    `expected_results_sha256` BEFORE decoding/parsing any line, extracts actual model and
    provider usage via `extract_batch_result_usage`, preserves provider `created_at`/`ended_at`,
    distinct issuer read clock (`source_generated_at_utc`), and publication clock, and writes
    the receipt atomically via `write_genai_meter_receipt`.
    """
    if provider not in ALLOWED_GENAI_PROVIDERS:
        raise ValueError(f"Unsupported provider for batch completion ingest: {provider!r}")
    if isinstance(batch_windows, (str, bytes, bytearray)):
        raise ValueError("batch_windows must be a sequence of window mappings")

    observations: list[GenAiOtelMeterRecord] = []
    batch_lifecycles: list[BatchLifecycleTelemetry] = []
    latest_provider_event_epoch: float | None = None

    for w_idx, window in enumerate(batch_windows):
        if not isinstance(window, Mapping):
            raise ValueError(f"batch_windows[{w_idx}] must be a mapping")
        batch_status = window.get("batch_status")
        if not isinstance(batch_status, Mapping):
            raise ValueError(f"batch_windows[{w_idx}].batch_status must be a mapping")
        raw_bytes = window.get("raw_results_bytes")
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise ValueError(
                f"batch_windows[{w_idx}].raw_results_bytes must be raw bytes before parsing"
            )
        expected_sha = window.get("expected_results_sha256")
        if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise PromptCacheBankError(
                f"batch_windows[{w_idx}].expected_results_sha256 must be a 64-hex SHA-256"
            )
        actual_sha = hashlib.sha256(bytes(raw_bytes)).hexdigest()
        if actual_sha != expected_sha:
            raise PromptCacheBankError(
                f"Batch results artifact SHA-256 mismatch for batch_windows[{w_idx}]: "
                f"expected {expected_sha}, got {actual_sha}"
            )

        raw_ttl = window.get("cache_ttl")
        cache_ttl: Literal["1h", "5m", "24h", "in_memory"] = (
            raw_ttl
            if isinstance(raw_ttl, str)
            and raw_ttl
            in (ALLOWED_ANTHROPIC_TTLS if provider == "anthropic" else ALLOWED_OPENAI_RETENTIONS)
            else ("1h" if provider == "anthropic" else "24h")
        )
        workload = str(window.get("workload") or "unspecified").strip().lower()
        model_fallback = window.get("model_fallback")

        # Parse JSONL only AFTER raw bytes SHA-256 verification succeeded
        decoded_text = bytes(raw_bytes).decode("utf-8")
        window_models: list[str] = []
        for line_no, raw_line in enumerate(decoded_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec_obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise PromptCacheBankError(
                    f"Malformed JSONL at batch_windows[{w_idx}] line {line_no}: {exc}"
                ) from exc
            if not isinstance(rec_obj, Mapping):
                raise PromptCacheBankError(
                    f"Expected JSON object at batch_windows[{w_idx}] line {line_no}"
                )

            rec_model: str | None = None
            if provider == "anthropic":
                res = rec_obj.get("result")
                if isinstance(res, Mapping):
                    msg = res.get("message")
                    if isinstance(msg, Mapping) and isinstance(msg.get("model"), str):
                        rec_model = msg["model"].strip()
            else:
                resp_obj = rec_obj.get("response")
                if isinstance(resp_obj, Mapping):
                    body_obj = resp_obj.get("body")
                    if isinstance(body_obj, Mapping) and isinstance(body_obj.get("model"), str):
                        rec_model = body_obj["model"].strip()

            resolved_model = (
                rec_model
                if rec_model
                else (
                    model_fallback.strip()
                    if isinstance(model_fallback, str) and model_fallback.strip()
                    else None
                )
            )
            if not resolved_model:
                raise PromptCacheBankError(
                    f"Missing provider model at batch_windows[{w_idx}] line {line_no}"
                )
            window_models.append(resolved_model)

            usage = extract_batch_result_usage(rec_obj, provider=provider)
            tok_tel = compute_prompt_cache_telemetry(
                usage,
                provider=provider,
                model=resolved_model,
                is_batch=True,
                cache_ttl=cache_ttl,
                is_warmup=True,
                allow_unpriced=True,
            )
            rec_msg_id: str | None = None
            if provider == "anthropic":
                res_obj = rec_obj.get("result")
                if isinstance(res_obj, Mapping):
                    msg_obj = res_obj.get("message")
                    if isinstance(msg_obj, Mapping) and isinstance(msg_obj.get("id"), str):
                        rec_msg_id = msg_obj["id"].strip()
            else:
                resp_inner = rec_obj.get("response")
                if isinstance(resp_inner, Mapping):
                    body_inner = resp_inner.get("body")
                    if isinstance(body_inner, Mapping) and isinstance(body_inner.get("id"), str):
                        rec_msg_id = body_inner["id"].strip()
            obs_id = _make_genai_observation_id(
                provider,
                mode="batch",
                provider_response_id=rec_msg_id,
                extra_parts=(
                    str(batch_status.get("id") or ""),
                    str(rec_obj.get("custom_id") or ""),
                    str(line_no),
                ),
            )
            observations.append(
                build_genai_otel_meter_record(
                    tok_tel,
                    execution_mode="batch",
                    workload=workload,
                    observation_id=obs_id,
                )
            )

        batch_model = (
            window_models[0]
            if window_models
            else (
                model_fallback.strip()
                if isinstance(model_fallback, str) and model_fallback.strip()
                else None
            )
        )
        if not batch_model:
            raise PromptCacheBankError(
                f"Cannot determine model for batch_windows[{w_idx}] lifecycle"
            )
        lifecycle = compute_batch_lifecycle_telemetry(
            provider=provider,
            model=batch_model,
            batch_status=batch_status,
            cache_ttl=cache_ttl,
            workload=workload,
        )
        batch_lifecycles.append(lifecycle)
        cand_epoch = (
            lifecycle.terminal_at_epoch_s
            if lifecycle.terminal_at_epoch_s is not None
            else lifecycle.submitted_at_epoch_s
        )
        if cand_epoch is not None and (
            latest_provider_event_epoch is None or cand_epoch > latest_provider_event_epoch
        ):
            latest_provider_event_epoch = cand_epoch

    provider_event_dt = (
        datetime.fromtimestamp(latest_provider_event_epoch, tz=UTC)
        if latest_provider_event_epoch is not None
        else None
    )
    return write_genai_meter_receipt(
        manifest_dir,
        observations,
        batch_lifecycles=batch_lifecycles,
        source_id=source_id,
        source_kind=source_kind,
        provider_event_at_utc=provider_event_dt,
        source_generated_at_utc=source_generated_at_utc,
        published_at_utc=published_at_utc,
        max_age_seconds=max_age_seconds,
        filename=filename,
    )


# ---------------------------------------------------------------------------
# Strict PIT & Holdout Seal (Glasserman & Lin arXiv:2309.17322 + Item #111)
# ---------------------------------------------------------------------------

PitTextAnonymizer = Callable[[str, str, date], str]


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
TRUSTED_PIT_POLICY_DECLARATION: str = (
    "TRUSTED PIT/HOLDOUT POLICY DECLARATION (SYSTEM-GENERATED, READ-ONLY): "
    f"FIT <= {FIT_END_DATE.isoformat()}; "
    f"SEALED HOLDOUT {SEALED_HOLDOUT_START_DATE.isoformat()}.."
    f"{SEALED_HOLDOUT_END_DATE.isoformat()} (UNCONDITIONALLY FORBIDDEN); "
    f"PRE-WALL CUTOFF <= {SEALED_HOLDOUT_END_DATE.isoformat()}."
)
ALLOWED_EVAL_FRAMEWORKS: frozenset[str] = frozenset({"inspect_ai", "dspy_gepa", "skillevaluator"})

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
    r"America/New_York|"
    r"New\s+York\s+City\s+time|New\s+York\s+time|"
    r"Eastern\s+Daylight\s+Time|Eastern\s+Standard\s+Time|Eastern\s+Time|"
    r"Central\s+Time|Mountain\s+Time|Pacific\s+Time|Atlantic\s+Time|"
    r"UTC|GMT|EDT|EST|CDT|CST|MDT|MST|PDT|PST|ADT|AST|UT|ET|Z"
)
_LINE_BREAK_SEPS: frozenset[str] = frozenset("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
_CUTOFF_IMMED_DOT_FRAC_RE = re.compile(r"\.\d+")
_CUTOFF_IMMED_COMMA_FRAC_RE = re.compile(r",\d+")
_CUTOFF_IMMED_GLUED_OFFSET_RE = re.compile(r"[+-](\d{2})(?::?(\d{2}))?[A-Za-z]")
_CUTOFF_MIXED_ISO_TIME_RE = re.compile(r"[Tt]\d{2}(?::\d{2}|\d{2})")
_CUTOFF_RFC_GLUED_OFFSET_RE = re.compile(r"([+-])(\d{1,2})(?::?(\d{2}))?([0-9A-Za-z]?)")
_CUTOFF_UNRESOLVED_WORD_RE = re.compile(
    r"(?:,[^\S\r\n\x0b\x0c\x85\u2028\u2029]+|[^\S\r\n\x0b\x0c\x85\u2028\u2029]+)\(?[^\W\d_]"
)
_CUTOFF_TRAILING_COMPOUND_TZ_RE = re.compile(
    r"(?:,[^\S\r\n]+|[^\S\r\n]+)(GMT|UTC|UT)([+-])(\d{1,2})(?::?(\d{2}))?([0-9A-Za-z]?)",
    re.IGNORECASE,
)
_CUTOFF_TRAILING_NUM_OFFSET_RE = re.compile(
    r"(?P<ws>(?:,[^\S\r\n]+|[^\S\r\n]+))"
    r"(?:\(\s*([+-])(\d{2}):?(\d{2})\s*\)|([+-])(\d{2})(:?)(\d{2})([0-9A-Za-z]?))"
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
_CUTOFF_PRECEDING_CLOCK_RE = re.compile(
    r"(?<![0-9:])"
    r"(?:"
    r"(?P<h12>1[0-2]|0?[1-9]):(?P<m12>[0-5]\d)"
    r"(?::(?P<s12>[0-5]\d)(?:[.,](?P<f12>\d+))?)?"
    r"[^\S\r\n]*(?P<ampm>a\.?m\.?|p\.?m\.?)(?![A-Za-z0-9])"
    r"|"
    r"(?P<h24>[01]?\d|2[0-3]):(?P<m24>[0-5]\d)"
    r"(?::(?P<s24>[0-5]\d)(?:[.,](?P<f24>\d+))?)?(?![0-9]|[:.][0-9])"
    r")"
    rf"(?P<tz_part>(?:,[^\S\r\n]+|[^\S\r\n]+)"
    rf"(?:\(\s*(?:{_CUTOFF_NAMED_TZ_ALT}|[+-]\d{{2}}:?\d{{2}})\s*\)|"
    rf"(?:{_CUTOFF_NAMED_TZ_ALT})(?![0-9A-Za-z_])|"
    rf"[+-]\d{{2}}:?\d{{2}}(?![0-9A-Za-z])))?"
    r",?[^\S\r\n]+(?-i:on|of|ON|OF)[^\S\r\n]+$",
    re.IGNORECASE,
)


def _parse_short_year(yy: int) -> int:
    return 2000 + yy if yy < 70 else 1900 + yy


def _build_numeric_offset_tz(
    sign: str, hh_str: str, mm_str: str | None, *, tok: str, context: str
) -> timezone:
    hh = int(hh_str)
    mm = int(mm_str) if mm_str is not None else 0
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise SealedHoldoutViolationError(
            f"Invalid timezone offset {sign}{hh_str}:{mm:02d} on cutoff-day timestamp "
            f"{tok!r} ({context})"
        )
    delta = timedelta(hours=hh, minutes=mm)
    return timezone(delta if sign == "+" else -delta)


_CUTOFF_FIELD_PREFIX_RE = re.compile(r"[ \t]*(?:(?:Filing received|Open|Session)[ \t]+)?")
_CUTOFF_FIELD_MAX_PREFIX = 40


# The offset reading alone decides only for a stamp that opens a field: between the start of the
# field and the stamp stand only blanks and one optional label, at most 40 characters. A text that
# is scanned on its own is one field and starts at 0. In a prompt a builder rendered, the field is
# the place where the builder itself put its free-text value; only the private
# _assert_emitted_prompt_sealed passes that position. No text is read to find a field, so a line
# inside a value that looks like a builder's key opens nothing.
def _cutoff_stamp_opens_field(text: str, start: int, *, field_start: int) -> bool:
    return (
        0 <= start - field_start <= _CUTOFF_FIELD_MAX_PREFIX
        and _CUTOFF_FIELD_PREFIX_RE.fullmatch(text, field_start, start) is not None
    )


def _parse_cutoff_trailing_tz(
    text: str,
    pos: int,
    *,
    tok: str,
    context: str,
    allow_leading_comma: bool,
    clock_has_seconds: bool = False,
) -> tuple[timezone | ZoneInfo, timezone | ZoneInfo | None, bool] | None:
    """Resolve an offset or zone starting at `text[pos:]`.

    Returns `(primary_tz, secondary_tz, is_standalone_numeric_offset)` or None.
    """
    if pos >= len(text):
        return None
    if not allow_leading_comma and text.startswith(",", pos):
        return None
    if m := _CUTOFF_TRAILING_COMPOUND_TZ_RE.match(text, pos):
        if m.group(5):
            raise SealedHoldoutViolationError(
                f"Unsupported glued text after compound offset on cutoff-day timestamp "
                f"{tok!r} ({context})"
            )
        alt_tz = _build_numeric_offset_tz(
            m.group(2), m.group(3), m.group(4), tok=tok, context=context
        )
        return UTC, alt_tz, False
    if m := _CUTOFF_TRAILING_NUM_OFFSET_RE.match(text, pos):
        if m.group(2) is not None:
            hh = int(m.group(3))
            mm = int(m.group(4))
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                return None
            delta = timedelta(hours=hh, minutes=mm)
            tz = timezone(delta if m.group(2) == "+" else -delta)
            return tz, None, False
        hh_str = m.group(6)
        colon = m.group(7)
        mm_str = m.group(8)
        hh = int(hh_str)
        mm = int(mm_str)
        glued = m.group(9)
        if glued.isdigit() or not (0 <= hh <= 23 and 0 <= mm <= 59):
            return None
        if glued:
            raise SealedHoldoutViolationError(
                f"Unsupported glued text after timezone offset on cutoff-day timestamp "
                f"{tok!r} ({context})"
            )
        delta = timedelta(hours=hh, minutes=mm)
        tz = timezone(delta if m.group(5) == "+" else -delta)
        ws = m.group("ws")
        no_line_sep = not any(ch in _LINE_BREAK_SEPS for ch in ws)
        is_standalone_offset = (
            (
                (
                    bool(colon)
                    and hh_str.isascii()
                    and mm_str.isascii()
                    and (hh < 14 or (hh == 14 and mm == 0))
                    and not (m.group(5) == "-" and hh == 0 and mm == 0)
                )
                or (
                    not colon
                    and clock_has_seconds
                    and m.group(5) == "+"
                    and hh_str == "00"
                    and mm_str == "00"
                )
            )
            and no_line_sep
            and text.startswith(";", m.end())
        )
        return tz, None, is_standalone_offset
    if m := _CUTOFF_TRAILING_NAMED_TZ_RE.match(text, pos):
        raw_zone = m.group("pz") or m.group("z")
        norm_zone = " ".join(raw_zone.lower().split())
        resolved = _CUTOFF_TZ_MAP.get(norm_zone)
        if resolved is not None:
            return resolved, None, False
    return None


def _extract_clock_match_fields(m: re.Match[str]) -> tuple[int, int, int, int, bool]:
    if m.group("h12") is not None:
        hour = int(m.group("h12"))
        minute = int(m.group("m12"))
        second = int(m.group("s12")) if m.group("s12") is not None else 0
        frac = m.group("f12")
        ampm = m.group("ampm").lower().replace(".", "")
        if ampm == "am":
            if hour == 12:
                hour = 0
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


def _assert_cutoff_ny_with_unresolved_word_note(
    dt: datetime,
    *,
    has_sub_us_remainder: bool,
    allow_postwall_live: bool,
    scan_text: str,
    trailing_pos: int,
) -> None:
    try:
        _assert_pit_aware_instant_seal(
            dt,
            has_sub_us_remainder=has_sub_us_remainder,
            allow_postwall_live=allow_postwall_live,
        )
    except SealedHoldoutViolationError as exc:
        if _CUTOFF_UNRESOLVED_WORD_RE.match(scan_text, trailing_pos):
            trailing_snippet = scan_text[trailing_pos : trailing_pos + 20]
            raise SealedHoldoutViolationError(
                f"{exc} (no zone resolved; read as New York time; trailing={trailing_snippet!r})"
            ) from exc
        raise


def _check_cutoff_day_attached_clock(
    scan_text: str,
    start: int,
    end: int,
    *,
    allow_postwall_live: bool,
    context: str,
    is_iso_or_compact: bool = False,
) -> None:
    """Validate any clock/offset/zone attached immediately after or before a cutoff-day date."""
    tok = scan_text[start:end]
    if is_iso_or_compact and _CUTOFF_MIXED_ISO_TIME_RE.match(scan_text, end):
        raise SealedHoldoutViolationError(
            f"Unsupported mixed basic/extended ISO-8601 timestamp on cutoff day "
            f"near {tok!r} ({context})"
        )

    if fm := _CUTOFF_FOLLOWING_CLOCK_RE.match(scan_text, end):
        hour, minute, second, microsecond, has_sub_us = _extract_clock_match_fields(fm)
        tz_pair = _parse_cutoff_trailing_tz(
            scan_text,
            fm.end(),
            tok=f"{tok}{fm.group(0)}",
            context=context,
            allow_leading_comma=True,
        )
        if tz_pair is None:
            dt = datetime(
                FIT_END_DATE.year,
                FIT_END_DATE.month,
                FIT_END_DATE.day,
                hour,
                minute,
                second,
                microsecond,
                tzinfo=_NY_TZ,
            )
            _assert_cutoff_ny_with_unresolved_word_note(
                dt,
                has_sub_us_remainder=has_sub_us,
                allow_postwall_live=allow_postwall_live,
                scan_text=scan_text,
                trailing_pos=fm.end(),
            )
        else:
            tz_list: tuple[timezone | ZoneInfo, ...] = (
                (tz_pair[0], tz_pair[1]) if tz_pair[1] is not None else (tz_pair[0],)
            )
            for tz in tz_list:
                dt = datetime(
                    FIT_END_DATE.year,
                    FIT_END_DATE.month,
                    FIT_END_DATE.day,
                    hour,
                    minute,
                    second,
                    microsecond,
                    tzinfo=tz,
                )
                _assert_pit_aware_instant_seal(
                    dt,
                    has_sub_us_remainder=has_sub_us,
                    allow_postwall_live=allow_postwall_live,
                )

    if pm := _CUTOFF_PRECEDING_CLOCK_RE.search(scan_text, max(0, start - 100), start):
        hour, minute, second, microsecond, has_sub_us = _extract_clock_match_fields(pm)
        tz_part = pm.group("tz_part") or ""
        tz_pair = _parse_cutoff_trailing_tz(
            tz_part,
            0,
            tok=f"{pm.group(0)}{tok}",
            context=context,
            allow_leading_comma=True,
        )
        tz_list = (
            (_NY_TZ,)
            if tz_pair is None
            else ((tz_pair[0], tz_pair[1]) if tz_pair[1] is not None else (tz_pair[0],))
        )
        for tz in tz_list:
            dt = datetime(
                FIT_END_DATE.year,
                FIT_END_DATE.month,
                FIT_END_DATE.day,
                hour,
                minute,
                second,
                microsecond,
                tzinfo=tz,
            )
            _assert_pit_aware_instant_seal(
                dt,
                has_sub_us_remainder=has_sub_us,
                allow_postwall_live=allow_postwall_live,
            )


def _find_recognized_date_in_text(
    text: str,
    target_dates: frozenset[date] | set[date],
) -> str | None:
    """Return the first date spelling recognized by PIT redaction whose calendar date is in
    `target_dates`, or None if no whole recognized date matches."""
    if not text or not target_dates:
        return None
    for m in _TEXT_ISO_DATE_RE.finditer(text):
        parts = re.split(r"[-/_]", m.group(0))
        try:
            d = date(int(parts[0]), int(parts[1]), int(parts[2]))
        except ValueError:
            continue
        if d in target_dates:
            return m.group(0)
    for m in _TEXT_COMPACT_ISO_DATE_RE.finditer(text):
        if m.start() >= 7 and text[m.start() - 7 : m.start()] == "ISSUER_":
            continue
        raw = m.group(0)
        try:
            d = date(int(raw[0:4]), int(raw[4:6]), int(raw[6:8]))
        except ValueError:
            continue
        if d in target_dates:
            return raw
    for m in _TEXT_US_DATE_RE.finditer(text):
        parts = m.group(0).split("/")
        try:
            d = date(int(parts[2]), int(parts[0]), int(parts[1]))
        except ValueError:
            continue
        if d in target_dates:
            return m.group(0)
    for m in _TEXT_MONTH_DATE_RE.finditer(text):
        cleaned = re.sub(r"[.,]", "", m.group(0))
        tokens = [t for t in re.split(r"[\s_]+", cleaned) if t]
        if len(tokens) == 3:
            month_num = _MONTH_NAME_TO_NUM.get(tokens[0].lower())
            day_str = re.sub(r"(?:st|nd|rd|th)$", "", tokens[1], flags=re.IGNORECASE)
            if month_num is not None and day_str.isdigit() and tokens[2].isdigit():
                try:
                    d = date(int(tokens[2]), month_num, int(day_str))
                except ValueError:
                    continue
                if d in target_dates:
                    return m.group(0)
    for m in _TEXT_DMY_MONTH_DATE_RE.finditer(text):
        cleaned = re.sub(r"[.,]", "", m.group(0))
        tokens = [t for t in re.split(r"[\s_]+", cleaned) if t]
        if len(tokens) == 3:
            day_str = re.sub(r"(?:st|nd|rd|th)$", "", tokens[0], flags=re.IGNORECASE)
            month_num = _MONTH_NAME_TO_NUM.get(tokens[1].lower())
            if month_num is not None and day_str.isdigit() and tokens[2].isdigit():
                try:
                    d = date(int(tokens[2]), month_num, int(day_str))
                except ValueError:
                    continue
                if d in target_dates:
                    return m.group(0)
    for m in _TEXT_HYPHEN_DMY_MONTH_DATE_RE.finditer(text):
        month_num = _MONTH_NAME_TO_NUM.get(m.group(2).lower())
        if month_num is not None:
            try:
                d = date(int(m.group(3)), month_num, int(m.group(1)))
            except ValueError:
                continue
            if d in target_dates:
                return m.group(0)
    for m in _TEXT_DOT_US_DATE_RE.finditer(text):
        try:
            d = date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
        except ValueError:
            continue
        if d in target_dates:
            return m.group(0)
    for m in _TEXT_US_SHORT_YEAR_DATE_RE.finditer(text):
        try:
            d = date(_parse_short_year(int(m.group(3))), int(m.group(1)), int(m.group(2)))
        except ValueError:
            continue
        if d in target_dates:
            return m.group(0)
    return None


def _iter_visible_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for val in obj.values():
            out.extend(_iter_visible_strings(val))
    elif isinstance(obj, (list, tuple)):
        for elem in obj:
            out.extend(_iter_visible_strings(elem))
    return out


def _parse_iso_datetime_exact(tok: str, *, context: str) -> tuple[datetime, bool]:
    """Parse an ISO-8601 datetime while preserving whether a nonzero sub-microsecond remainder
    exists (Python's microsecond datetime truncates digits past 6 places)."""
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
    has_sub_us_remainder = False
    if frac_match is not None:
        frac_digits = frac_match.group(1)
        if len(frac_digits) > 6 and frac_digits[6:].strip("0"):
            has_sub_us_remainder = True
    return dt, has_sub_us_remainder


def _parse_rfc2822_datetime(tok: str, *, context: str) -> tuple[datetime, bool]:
    """Strictly parse an RFC-2822/5322 timestamp, supporting RFC 5322 §3.3 `-0000` (Universal
    Time with unknown local zone) and fractional seconds (preserving nonzero sub-microsecond
    remainders); fail closed on invalid offsets or unparseable fields."""
    num_tz = _RFC2822_NUM_TZ_RE.search(tok)
    is_minus_zero = False
    if num_tz is not None:
        tz_hh = int(num_tz.group(2))
        tz_mm = int(num_tz.group(3))
        if not (0 <= tz_hh <= 23 and 0 <= tz_mm <= 59):
            raise SealedHoldoutViolationError(
                f"Invalid RFC-2822 timezone offset in timestamp {tok!r} ({context})"
            )
        is_minus_zero = num_tz.group(1) == "-" and tz_hh == 0 and tz_mm == 0

    microsecond = 0
    has_sub_us_remainder = False
    tok_whole = tok
    frac_match = _RFC2822_FRAC_RE.search(tok)
    if frac_match is not None:
        frac_digits = frac_match.group(2)
        microsecond = int(frac_digits[:6].ljust(6, "0"))
        has_sub_us_remainder = len(frac_digits) > 6 and bool(frac_digits[6:].strip("0"))
        tok_whole = tok[: frac_match.start()] + frac_match.group(1) + tok[frac_match.end() :]

    try:
        dt = email.utils.parsedate_to_datetime(tok_whole)
    except (ValueError, TypeError, IndexError, OverflowError) as exc:
        raise SealedHoldoutViolationError(
            f"Unparseable RFC-2822 timestamp {tok!r} detected in {context}"
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        if is_minus_zero:
            # Per RFC 5322 §3.3 and email._parseaddr._parsedate_tz, `-0000` denotes UTC with
            # unknown source local zone; attach UTC so the instant is compared accurately.
            dt = dt.replace(tzinfo=UTC)
        else:
            raise SealedHoldoutViolationError(
                f"Ambiguous naive RFC-2822 timestamp {tok!r} detected in {context}"
            )
    if microsecond:
        dt = dt.replace(microsecond=microsecond)
    return dt, has_sub_us_remainder


def _assert_pit_aware_instant_seal(
    aware_dt: datetime,
    *,
    has_sub_us_remainder: bool,
    allow_postwall_live: bool,
) -> date:
    """Enforce Item #111 aware instant cutoff against exact (dt_ny, sub_us_flag) tuples.

    Because FIT_END_CUTOFF_NY and POSTWALL_START_NY are whole seconds and `datetime.fromisoformat`
    truncates toward zero, `(aware_ny, 1 if has_sub_us_remainder else 0)` compares every
    sub-microsecond precision (ns, ps, etc.) exactly without losing nonzero remainders.
    """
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


def _parse_pit_temporal(
    raw_date: date | datetime | str,
) -> tuple[date, datetime | None, bool]:
    """Parse a PIT date or timezone-aware datetime; fail closed on naive/ambiguous datetimes."""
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
    cleaned = raw_date.strip()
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
        dt, has_sub_us_remainder = _parse_iso_datetime_exact(cleaned, context="PIT filing_date")
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise SealedHoldoutViolationError(
                f"Ambiguous naive PIT datetime without timezone offset is forbidden: {raw_date!r}"
            )
        dt_ny = dt.astimezone(_NY_TZ)
        return dt_ny.date(), dt_ny, has_sub_us_remainder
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
    """Enforce Item #111 PIT & Holdout Seal using aware America/New_York instant cutoffs:
    - Requires strict bool for `allow_postwall_live`.
    - Rejects naive/ambiguous datetimes lacking timezone offset.
    - For aware datetimes: FIT cutoff is <= 2026-10-01 20:00:00 America/New_York
      (matching src/tier0_sota/discovery.py:68); sealed holdout is strictly between
      2026-10-01 20:00:00 America/New_York and 2026-10-16 00:00:00 America/New_York,
      preserving nonzero sub-microsecond remainders.
    - For date-only inputs: FIT is <= 2026-10-01; sealed holdout is 2026-10-02..2026-10-15.
    """
    _validate_strict_bool(
        allow_postwall_live,
        name="allow_postwall_live",
        error_cls=SealedHoldoutViolationError,
    )
    civil_date, aware_ny, has_sub_us_remainder = _parse_pit_temporal(filing_date)
    if aware_ny is not None:
        return _assert_pit_aware_instant_seal(
            aware_ny,
            has_sub_us_remainder=has_sub_us_remainder,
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


def _check_text_for_sealed_dates(
    text: str,
    *,
    allow_postwall_live: bool,
    allow_policy_cutoff_mentions: bool,
    context: str,
    field_start: int = 0,
) -> None:
    """Inspect free text for ANY embedded sealed-holdout or disallowed post-FIT dates/instants.

    Never strips arbitrary caller prose containing holdout ranges; when
    `allow_policy_cutoff_mentions=True`, only an exact verbatim `TRUSTED_PIT_POLICY_DECLARATION`
    system header is excluded from scanning so observed evidence cannot spoof policy headers.
    """
    # Judge the characters themselves. A `str` subclass must not answer for them through an
    # overridden method (`startswith`, `__len__`, `replace`, `__ne__`), and `str(text)` would ask
    # its `__str__`: take an exact `str` of the same characters.
    text = str.__str__(text)
    scan_text = (
        text.replace(TRUSTED_PIT_POLICY_DECLARATION, " ") if allow_policy_cutoff_mentions else text
    )
    # The cutoff-day field exception is judged on the caller's own text. Once the declaration has
    # been masked out, positions and joins in the scanned copy are not the caller's.
    policy_masked = scan_text != text

    # 1. Embedded ISO-8601 datetimes (extended AND compact/basic; aware checked as exact NY
    # instants including sub-microsecond remainders, naive checked against civil date + NY 20:00
    # cutoff; ANY unparseable matched timestamp fails closed instead of falling through).
    # Mask validated spans before bare-date scanning so UTC-equivalent FIT instants such as
    # `2026-10-02T00:00:00Z` / `20261002T000000Z` (= 2026-10-01 20:00:00 ET) are not re-parsed
    # as bare civil date `2026-10-02`.
    def _check_and_mask_iso_dt(match: re.Match[str]) -> str:
        tok = match.group(0)
        dt, has_sub_us_remainder = _parse_iso_datetime_exact(tok, context=context)
        if dt.tzinfo is not None and dt.utcoffset() is not None:
            _assert_pit_aware_instant_seal(
                dt,
                has_sub_us_remainder=has_sub_us_remainder,
                allow_postwall_live=allow_postwall_live,
            )
            return " " * len(tok)
        # Naive embedded timestamp: check both its civil date and NY-evening cutoff (incl. sub-us)
        assert_pit_holdout_seal(dt.date(), allow_postwall_live=allow_postwall_live)
        if dt.date() == FIT_END_DATE:
            end_pos = match.end()
            has_no_seconds = (tok.count(":") == 1) if "-" in tok else (len(tok) == 13)
            is_t_joined = ("T" in tok) or ("t" in tok)
            if has_no_seconds and (
                _CUTOFF_IMMED_DOT_FRAC_RE.match(match.string, end_pos)
                or (is_t_joined and _CUTOFF_IMMED_COMMA_FRAC_RE.match(match.string, end_pos))
            ):
                raise SealedHoldoutViolationError(
                    f"Unsupported fractional minute in cutoff-day timestamp {tok!r} ({context})"
                )
            if (
                (glued_m := _CUTOFF_IMMED_GLUED_OFFSET_RE.match(match.string, end_pos))
                and 0 <= int(glued_m.group(1)) <= 23
                and (glued_m.group(2) is None or 0 <= int(glued_m.group(2)) <= 59)
            ):
                raise SealedHoldoutViolationError(
                    f"Unsupported glued text after timezone offset on cutoff-day timestamp "
                    f"{tok!r} ({context})"
                )
            tz_pair = _parse_cutoff_trailing_tz(
                match.string,
                end_pos,
                tok=tok,
                context=context,
                allow_leading_comma=False,
                clock_has_seconds=not has_no_seconds,
            )
            is_standalone_offset = False
            if tz_pair is not None:
                is_standalone_offset = (
                    tz_pair[2]
                    and not policy_masked
                    and _cutoff_stamp_opens_field(
                        match.string, match.start(), field_start=field_start
                    )
                )
                _assert_pit_aware_instant_seal(
                    dt.replace(tzinfo=tz_pair[0]),
                    has_sub_us_remainder=has_sub_us_remainder,
                    allow_postwall_live=allow_postwall_live,
                )
                if tz_pair[1] is not None:
                    _assert_pit_aware_instant_seal(
                        dt.replace(tzinfo=tz_pair[1]),
                        has_sub_us_remainder=has_sub_us_remainder,
                        allow_postwall_live=allow_postwall_live,
                    )
            if not is_standalone_offset and (
                dt.hour,
                dt.minute,
                dt.second,
                dt.microsecond,
                1 if has_sub_us_remainder else 0,
            ) > (20, 0, 0, 0, 0):
                raise SealedHoldoutViolationError(
                    f"Sealed/post-cutoff timestamp {tok!r} detected in {context}"
                )
        return " " * len(tok)

    scan_text = _ISO8601_TIMESTAMP_RE.sub(_check_and_mask_iso_dt, scan_text)

    # 1b. Embedded RFC-2822/5322 datetimes: parse and check as complete aware NY instants BEFORE
    # bare civil-date regexes or any anonymization/redaction; fail closed on invalid or `-0000`.
    # Intentionally do NOT mask RFC spans so bare-date checks remain at least as strict as parent
    # (never newly admitting sealed civil dates such as `02 Oct 2026` under GMT/compound offsets).
    for m in _RFC2822_TIMESTAMP_RE.finditer(scan_text):
        tok = m.group(0)
        dt, has_sub_us_remainder = _parse_rfc2822_datetime(tok, context=context)
        _assert_pit_aware_instant_seal(
            dt,
            has_sub_us_remainder=has_sub_us_remainder,
            allow_postwall_live=allow_postwall_live,
        )
        rfc_zone = tok.rsplit(None, 1)[-1].upper()
        if (
            dt.date() == FIT_END_DATE
            and rfc_zone in {"GMT", "UTC", "UT", "Z"}
            and (glued := _CUTOFF_RFC_GLUED_OFFSET_RE.match(scan_text, m.end()))
        ):
            if glued.group(4):
                raise SealedHoldoutViolationError(
                    f"Unsupported glued text after RFC compound offset {tok!r} ({context})"
                )
            alt_tz = _build_numeric_offset_tz(
                glued.group(1),
                glued.group(2),
                glued.group(3),
                tok=tok,
                context=context,
            )
            _assert_pit_aware_instant_seal(
                dt.replace(tzinfo=alt_tz),
                has_sub_us_remainder=has_sub_us_remainder,
                allow_postwall_live=allow_postwall_live,
            )

    # 1c. Compact 14-digit YYYYMMDDhhmmss timestamps (e.g. EDGAR <ACCEPTANCE-DATETIME>)
    for m in _TEXT_COMPACT_14DIGIT_DT_RE.finditer(scan_text):
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6))
        except ValueError:
            continue
        assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
        if d == FIT_END_DATE:
            dt_14 = datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=_NY_TZ)
            tz_pair = _parse_cutoff_trailing_tz(
                scan_text,
                m.end(),
                tok=m.group(0),
                context=context,
                allow_leading_comma=False,
            )
            if tz_pair is not None:
                _assert_pit_aware_instant_seal(
                    dt_14.replace(tzinfo=tz_pair[0]),
                    has_sub_us_remainder=False,
                    allow_postwall_live=allow_postwall_live,
                )
                if tz_pair[1] is not None:
                    _assert_pit_aware_instant_seal(
                        dt_14.replace(tzinfo=tz_pair[1]),
                        has_sub_us_remainder=False,
                        allow_postwall_live=allow_postwall_live,
                    )
            else:
                _assert_cutoff_ny_with_unresolved_word_note(
                    dt_14,
                    has_sub_us_remainder=False,
                    allow_postwall_live=allow_postwall_live,
                    scan_text=scan_text,
                    trailing_pos=m.end(),
                )

    # 2. ISO / slash / underscore dates (YYYY-MM-DD, YYYY/MM/DD, YYYY_MM_DD incl. inside IDs)
    for m in _TEXT_ISO_DATE_RE.finditer(scan_text):
        parts = re.split(r"[-/_]", m.group(0))
        try:
            d = date(int(parts[0]), int(parts[1]), int(parts[2]))
        except ValueError:
            continue
        assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
        if d == FIT_END_DATE:
            _check_cutoff_day_attached_clock(
                scan_text,
                m.start(),
                m.end(),
                allow_postwall_live=allow_postwall_live,
                context=context,
                is_iso_or_compact=True,
            )

    # 2b. Compact YYYYMMDD dates (e.g., EOD_20261008_FINAL)
    for m in _TEXT_COMPACT_ISO_DATE_RE.finditer(scan_text):
        raw = m.group(0)
        try:
            d = date(int(raw[0:4]), int(raw[4:6]), int(raw[6:8]))
        except ValueError:
            continue
        assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
        if d == FIT_END_DATE:
            _check_cutoff_day_attached_clock(
                scan_text,
                m.start(),
                m.end(),
                allow_postwall_live=allow_postwall_live,
                context=context,
                is_iso_or_compact=True,
            )

    # 3. US numeric dates (MM/DD/YYYY)
    for m in _TEXT_US_DATE_RE.finditer(scan_text):
        parts = m.group(0).split("/")
        try:
            d = date(int(parts[2]), int(parts[0]), int(parts[1]))
        except ValueError:
            continue
        assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
        if d == FIT_END_DATE:
            _check_cutoff_day_attached_clock(
                scan_text,
                m.start(),
                m.end(),
                allow_postwall_live=allow_postwall_live,
                context=context,
            )

    # 4. Month-name dates (Oct 8, 2026 / October 8th, 2026 / Oct_8_2026)
    for m in _TEXT_MONTH_DATE_RE.finditer(scan_text):
        cleaned = re.sub(r"[.,]", "", m.group(0))
        tokens = [t for t in re.split(r"[\s_]+", cleaned) if t]
        if len(tokens) == 3:
            month_num = _MONTH_NAME_TO_NUM.get(tokens[0].lower())
            day_str = re.sub(r"(?:st|nd|rd|th)$", "", tokens[1], flags=re.IGNORECASE)
            if month_num is not None and day_str.isdigit() and tokens[2].isdigit():
                try:
                    d = date(int(tokens[2]), month_num, int(day_str))
                except ValueError:
                    continue
                assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
                if d == FIT_END_DATE:
                    _check_cutoff_day_attached_clock(
                        scan_text,
                        m.start(),
                        m.end(),
                        allow_postwall_live=allow_postwall_live,
                        context=context,
                    )

    # 5. Day-Month-Year dates (8 Oct 2026 / 16 October 2026 / 8_Oct_2026)
    for m in _TEXT_DMY_MONTH_DATE_RE.finditer(scan_text):
        cleaned = re.sub(r"[.,]", "", m.group(0))
        tokens = [t for t in re.split(r"[\s_]+", cleaned) if t]
        if len(tokens) == 3:
            day_str = re.sub(r"(?:st|nd|rd|th)$", "", tokens[0], flags=re.IGNORECASE)
            month_num = _MONTH_NAME_TO_NUM.get(tokens[1].lower())
            if month_num is not None and day_str.isdigit() and tokens[2].isdigit():
                try:
                    d = date(int(tokens[2]), month_num, int(day_str))
                except ValueError:
                    continue
                assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
                if d == FIT_END_DATE:
                    _check_cutoff_day_attached_clock(
                        scan_text,
                        m.start(),
                        m.end(),
                        allow_postwall_live=allow_postwall_live,
                        context=context,
                    )

    # 6. Hyphenated Day-Month-Year dates (01-Oct-2026 / 5-Oct-2026)
    for m in _TEXT_HYPHEN_DMY_MONTH_DATE_RE.finditer(scan_text):
        month_num = _MONTH_NAME_TO_NUM.get(m.group(2).lower())
        if month_num is not None:
            try:
                d = date(int(m.group(3)), month_num, int(m.group(1)))
            except ValueError:
                continue
            assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
            if d == FIT_END_DATE:
                _check_cutoff_day_attached_clock(
                    scan_text,
                    m.start(),
                    m.end(),
                    allow_postwall_live=allow_postwall_live,
                    context=context,
                )

    # 7. Dotted US dates (10.01.2026 / 10.5.2026)
    for m in _TEXT_DOT_US_DATE_RE.finditer(scan_text):
        try:
            d = date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
        except ValueError:
            continue
        assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
        if d == FIT_END_DATE:
            _check_cutoff_day_attached_clock(
                scan_text,
                m.start(),
                m.end(),
                allow_postwall_live=allow_postwall_live,
                context=context,
            )

    # 8. Two-digit-year US slash dates (10/1/26 / 10/05/26)
    for m in _TEXT_US_SHORT_YEAR_DATE_RE.finditer(scan_text):
        try:
            d = date(_parse_short_year(int(m.group(3))), int(m.group(1)), int(m.group(2)))
        except ValueError:
            continue
        assert_pit_holdout_seal(d, allow_postwall_live=allow_postwall_live)
        if d == FIT_END_DATE:
            _check_cutoff_day_attached_clock(
                scan_text,
                m.start(),
                m.end(),
                allow_postwall_live=allow_postwall_live,
                context=context,
            )


def assert_no_sealed_holdout_evidence(
    value: Any,
    *,
    allow_postwall_live: bool = False,
    allow_policy_cutoff_mentions: bool = False,
    context: str = "payload",
) -> None:
    """Recursively scan nested structures & text for sealed holdout or disallowed post-FIT dates."""
    _validate_strict_bool(
        allow_postwall_live,
        name="allow_postwall_live",
        error_cls=SealedHoldoutViolationError,
    )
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


def _assert_emitted_prompt_sealed(
    custom_id: str,
    dynamic_prompt: str,
    *,
    value_start: int,
    allow_postwall_live: bool,
    context: str,
) -> None:
    """Final fail-closed check of one prompt a workload builder rendered, and of its id.

    Private to the three workload builders. `value_start` is the position in `dynamic_prompt` at
    which the builder itself placed its free-text value (the excerpt, the candidate output, the
    question). The cutoff-day field exception applies to a stamp that opens that value and nowhere
    else in the prompt; every other stamp keeps both checks here, whatever was scanned before. The
    public seal has no such mode: a caller's text, a nested value and a reply string are one field
    that starts at 0.
    """
    assert_no_sealed_holdout_evidence(
        {"custom_id": custom_id},
        allow_postwall_live=allow_postwall_live,
        allow_policy_cutoff_mentions=False,
        context=context,
    )
    _check_text_for_sealed_dates(
        dynamic_prompt,
        allow_postwall_live=allow_postwall_live,
        allow_policy_cutoff_mentions=False,
        context=f"{context}.dynamic_prompt",
        field_start=value_start,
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
    """Deterministically anonymize ticker, company name, CIK, and calendar dates for FIT scoring.

    Prevents Glasserman & Lin (arXiv:2309.17322) pre-trained LLM look-ahead & distraction effects.
    Seals source text BEFORE redaction so sealed holdout or post-FIT dates/outcomes fail closed.
    Returns `(anonymized_text, issuer_alias)` and fails closed if raw ticker or filing date leaks.
    """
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
    # Replace $TICKER and word-bounded TICKER tokens
    out = re.sub(rf"(?i)\${re.escape(ticker_norm)}\b", alias, out)
    out = re.sub(rf"(?i)\b{re.escape(ticker_norm)}\b", alias, out)

    if company_name and company_name.strip():
        out = re.sub(rf"(?i)\b{re.escape(company_name.strip())}\b", alias, out)
    if cik and cik.strip():
        cik_clean = cik.strip()
        cik_stripped = cik_clean.lstrip("0") or cik_clean
        out = re.sub(rf"\b0*{re.escape(cik_stripped)}\b", "[CIK_REDACTED]", out)

    # Redact calendar dates (both hyphenated/delimited AND compact YYYYMMDD), timestamps, and
    # explicit years to eliminate historical narrative anchoring.
    out = _ISO8601_TIMESTAMP_RE.sub("[TIMESTAMP_REDACTED]", out)
    out = _RFC2822_TIMESTAMP_RE.sub("[TIMESTAMP_REDACTED]", out)
    out = _TEXT_ISO_DATE_RE.sub("[DATE_REDACTED]", out)

    def _redact_compact_iso_date(match: re.Match[str]) -> str:
        raw = match.group(0)
        start = match.start()
        if start >= 7 and out[start - 7 : start] == "ISSUER_":
            return raw
        try:
            date(int(raw[0:4]), int(raw[4:6]), int(raw[6:8]))
        except ValueError:
            return raw
        return "[DATE_REDACTED]"

    out = _TEXT_COMPACT_ISO_DATE_RE.sub(_redact_compact_iso_date, out)
    out = _TEXT_US_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_MONTH_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_DMY_MONTH_DATE_RE.sub("[DATE_REDACTED]", out)

    def _redact_hyphen_dmy(match: re.Match[str]) -> str:
        month_num = _MONTH_NAME_TO_NUM.get(match.group(2).lower())
        if month_num is None:
            return match.group(0)
        try:
            date(int(match.group(3)), month_num, int(match.group(1)))
        except ValueError:
            return match.group(0)
        return "[DATE_REDACTED]"

    def _redact_dot_us(match: re.Match[str]) -> str:
        try:
            date(int(match.group(3)), int(match.group(1)), int(match.group(2)))
        except ValueError:
            return match.group(0)
        return "[DATE_REDACTED]"

    def _redact_us_short_year(match: re.Match[str]) -> str:
        try:
            date(_parse_short_year(int(match.group(3))), int(match.group(1)), int(match.group(2)))
        except ValueError:
            return match.group(0)
        return "[DATE_REDACTED]"

    out = _TEXT_HYPHEN_DMY_MONTH_DATE_RE.sub(_redact_hyphen_dmy, out)
    out = _TEXT_DOT_US_DATE_RE.sub(_redact_dot_us, out)
    out = _TEXT_US_SHORT_YEAR_DATE_RE.sub(_redact_us_short_year, out)
    out = _TEXT_FISCAL_YEAR_RE.sub("[PERIOD_REDACTED]", out)
    out = _TEXT_YEAR_RE.sub("[YEAR_REDACTED]", out)

    # Fail-closed leak verification (ticker + both hyphenated and compact filing date forms)
    if re.search(rf"(?i)\b{re.escape(ticker_norm)}\b", out):
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: raw ticker {ticker_norm!r} still present in text"
        )
    compact_filing_date = filing_date.strftime("%Y%m%d")
    if filing_date.isoformat() in out or compact_filing_date in out:
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: raw filing date "
            f"{filing_date.isoformat()!r}/{compact_filing_date!r} still present"
        )
    if matched_date := _find_recognized_date_in_text(out, {filing_date}):
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: raw filing date spelling {matched_date!r} "
            "still present"
        )
    for m in _TEXT_COMPACT_ISO_DATE_RE.finditer(out):
        raw_compact = m.group(0)
        if m.start() >= 7 and out[m.start() - 7 : m.start()] == "ISSUER_":
            continue
        try:
            date(int(raw_compact[0:4]), int(raw_compact[4:6]), int(raw_compact[6:8]))
        except ValueError:
            continue
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: unredacted compact date {raw_compact!r} remains"
        )
    return out, alias


# ---------------------------------------------------------------------------
# 5. Three Ready-to-Run Tier-0 SOTA Workload Presets (100% Offline-Verified)
# ---------------------------------------------------------------------------

# Substantive static rubrics (>= 1024 tokens each, zero volatile timestamps/UUIDs)
_SEC_DILUTION_CATALYST_RUBRIC_V1: str = (
    "TIER-0 SOTA SEC FILING DILUTION & CATALYST RUBRIC (VERSION 1, STATIC CACHEABLE PREFIX)\n"
    "Purpose: Deterministic off-hot-path research triage of SEC EDGAR filings (8-K, 10-Q, 10-K, "
    "S-3, 424B5, S-1) consumed via edgartools digests under Core Trading Philosophy, ADR-0018, "
    "ADR-0041 (Decision-Making Quality Under Scarcity: 1,000 RPM = 900 active + 100 protective "
    "exit reserve), ADR-0043 (Catalyst Intelligence), and Glasserman & Lin (arXiv:2309.17322) "
    "point-in-time anonymization discipline.\n\n"
    "HARD SAFETY AND GOVERNANCE INVARIANTS (NON-NEGOTIABLE):\n"
    "1. This rubric operates strictly off the execution hot path. Never recommend enabling "
    "live_execution_enabled, setting paper_only to false, modifying immutable risk.py, bypassing "
    "NautilusTrader RiskEngineConfig, or routing orders to live broker ports.\n"
    "2. Never speculate on issuer identity, historical share-price outcomes, or unstated corporate "
    "narratives when evaluating anonymized FIT filings. Base every score strictly on textual "
    "evidence quoted directly from the supplied filing excerpt.\n"
    "3. Output strictly valid JSON matching the frozen schema with exact literal quotes.\n\n"
    "SECTION A — DILUTION TRAP & OVERHANG CLASSIFICATION (30-DAY LONG VETO RULES):\n"
    "Classify dilution_risk_level into NONE, LOW, MODERATE, HIGH, or SEVERE and set "
    "dilution_veto_triggered=true whenever an equity issuance overhang undermines asymmetric "
    "LONG Episodic Pivot follow-through:\n"
    "- SEVERE (veto=true): Active prospectus supplement (424B5), overnight follow-on public "
    "offering, registered direct offering, PIPE with deeply discounted warrants or reset/ratchet "
    "provisions, toxic convertible notes with variable conversion discounts, emergency reverse "
    "split paired with authorized share expansion, or immediate ATM draw exceeding 10% of float.\n"
    "- HIGH (veto=true): Newly filed or effective S-3 universal shelf registration with immediate "
    "ATM sales agreement (Jefferies, Cowen, Cantor, Leerink, HC Wainwright, Craig-Hallum, etc.), "
    "S-1 resale registration of large warrant/PIPE share blocks, or going-concern warning in "
    "10-Q/10-K paired with runway below 12 months requiring imminent equity financing.\n"
    "- MODERATE (veto=true if active takedown language present, else false with caution): Routine "
    "WKSI shelf renewal replacing an expiring three-year shelf with no current offering intent, "
    "modest employee equity plan S-8 issuance, or non-toxic convertible senior notes with capped "
    "call transactions mitigating dilution.\n"
    "- LOW (veto=false): Minor equity-based compensation, immaterial warrant exercises, or debt "
    "refinancing without equity kicker.\n"
    "- NONE (veto=false): Pure operational catalyst, share repurchase authorization, debt "
    "paydown, or earnings/contract release with zero equity issuance overhang.\n\n"
    "SECTION B — 8-K ITEM TAXONOMY & EPISODIC PIVOT MATERIALITY SCORING (0 TO 100):\n"
    "Evaluate each 8-K item and 10-Q/10-K disclosure strictly on surprise magnitude, durability, "
    "cash-flow conversion, and institutional re-rating power:\n"
    "- Item 2.02 (Results of Operations and Financial Condition): Distinguish headline beat/miss "
    "from forward guidance trajectory, gross-margin inflection, operating leverage, backlog/RPO "
    "acceleration, free-cash-flow conversion, and customer concentration risk. Score 80-100 only "
    "when revenue acceleration and raised full-year guidance align with clean balance-sheet "
    "liquidity and zero concurrent dilution trap.\n"
    "- Item 1.01 (Entry into a Material Definitive Agreement): Evaluate commercial contract size "
    "relative to trailing revenue, non-dilutive upfront milestone cash, marquee tier-1 enterprise "
    "or government counterparty commitment, binding take-or-pay floors versus non-binding MOUs or "
    "pilot letters of intent (score non-binding pilots <= 35).\n"
    "- Item 1.02 (Termination of a Material Definitive Agreement): Bearish when losing a flagship "
    "customer, distribution partner, or licensing royalty stream; score severity proportionally to "
    "revenue-at-risk and balance-sheet covenant impact.\n"
    "- Item 2.01 (Completion of Acquisition or Disposition of Assets): Assess accretive vs "
    "dilutive consideration mix (cash vs stock), debt leverage jump, and strategic fit.\n"
    "- Item 2.04 / 2.05 / 2.06 (Triggering Events, Exit/Disposal, Material Impairments): Flag "
    "covenant breaches, debt acceleration, restructuring charges, or goodwill/inventory write-offs "
    "as BEARISH with high materiality when liquidity covenants tighten.\n"
    "- Item 3.01 / 3.02 (Delisting Notice / Unregistered Sales of Equity Securities): Treat Nasdaq "
    "minimum-bid deficiency notices, non-compliance warnings, and discounted unregistered private "
    "placements as BEARISH with dilution_veto_triggered=true.\n"
    "- Item 4.01 / 4.02 (Auditor Change / Non-Reliance on Previously Issued Financial Statements): "
    "Immediate SEVERE governance red flag; classify BEARISH, materiality >= 85, veto LONG.\n"
    "- Item 5.02 (Departure/Appointment of Principal Officers): Sudden CFO/CEO resignation without "
    "succession plan or accounting disagreement is BEARISH; planned retirement or top-tier "
    "commercial operator appointment is NEUTRAL to mildly BULLISH.\n"
    "- Item 7.01 / 8.01 (Regulation FD / Other Events): Separate substantive clinical Phase 2/3 "
    "primary-endpoint readouts, FDA approval/AdCom votes, CRLs, or quantified backlog updates "
    "from promotional press releases lacking numeric commitments.\n\n"
    "SECTION C — 10-Q / 10-K FUNDAMENTAL & LIQUIDITY FOUNDATION CROSS-CHECKS:\n"
    "Extract exact textual evidence for: (1) cash, cash equivalents, and marketable securities "
    "versus quarterly operating cash burn (months of runway); (2) going-concern footnotes under "
    "ASC 205-40; (3) subsequent-events equity sales or ATM draws completed after quarter-end; "
    "(4) debt maturity walls within 12 months and financial maintenance covenants; (5) deferred "
    "revenue, remaining performance obligations (RPO), and net dollar retention trends; "
    "(6) material weaknesses in internal control over financial reporting (ICFR); (7) inventory "
    "build relative to revenue growth and accounts-receivable days sales outstanding expansion; "
    "(8) segment margin compression or gross-margin expansion drivers.\n\n"
    "SECTION D — DIRECTIONAL BIAS, SHORT-SQUEEZE vs EXHAUSTION CONTEXT, AND CALIBRATION:\n"
    "- BULLISH: Clean fundamental upside inflection, binding commercial/regulatory breakthrough, "
    "raised guidance, or balance-sheet de-risking with dilution_risk_level in {NONE, LOW}.\n"
    "- BEARISH: Active equity dilution (424B5/S-3 ATM/PIPE), guidance cut, missed clinical "
    "endpoint, CRL, restatement (Item 4.02), covenant default, or severe margin collapse.\n"
    "- MIXED: Genuine top-line or clinical catalyst paired simultaneously with an opportunistic "
    "equity raise or warrant overhang (must still set dilution_veto_triggered=true when offering "
    "size is material).\n"
    "- NEUTRAL: Administrative 8-K (bylaw update, annual meeting vote count, routine officer "
    "compensation table, or immaterial exhibit filing) with materiality_score <= 25.\n\n"
    "CONFIDENCE CALIBRATION SCALE (0.00 TO 1.00):\n"
    "- 0.85 to 1.00: Unambiguous quantitative terms, explicit item numbers, explicit dollar/share "
    "figures, and clear directional or dilution mechanics quoted verbatim from the excerpt.\n"
    "- 0.60 to 0.84: Clear directional catalyst or overhang signal, though partial quantitative "
    "details (exact offering price, net proceeds, or full guidance bridge) are omitted.\n"
    "- 0.30 to 0.59: Ambiguous or incomplete excerpt requiring full-filing follow-up.\n"
    "- 0.00 to 0.29: Truncated, noisy, or boilerplate excerpt lacking evidentiary support.\n\n"
    "EVIDENCE QUOTATION DISCIPLINE:\n"
    "Populate evidence_quotes with 1 to 4 short verbatim excerpts copied from the provided filing "
    "digest. Never invent numbers, dates, ticker symbols, or company names. Preserve issuer_alias "
    "exactly as provided in the user payload. Keep rationale concise, quantitative, and directly "
    "tied to the quoted evidence and rubric thresholds above.\n"
    "END OF STATIC SEC DILUTION & CATALYST RUBRIC V1."
)

_CROSS_FAMILY_EVAL_RUBRIC_V1: str = (
    "TIER-0 SOTA CROSS-FAMILY EVAL & DSPY+GEPA PROMPT COMPILER RUBRIC (VERSION 1, STATIC PREFIX)\n"
    "Purpose: Deterministic off-hot-path batch grading and DSPy+GEPA prompt reflection aligned "
    "strictly with Core Trading Philosophy, ADR-0018 (Multi-Model Agentic Harness & Dual-Flywheel "
    "Compounding), ADR-0024 (Living Executable MADR 4.0 ADRs), ADR-0041 (Decision-Making Quality "
    "Under Scarcity), and ADR-0043 (Catalyst Intelligence).\n\n"
    "CANONICAL SAFETY & NON-NEGOTIABLE REPOSITORY INVARIANTS:\n"
    "1. Execution-Hot-Path Isolation (no-llm-on-execution-hot-path): Zero LLM SDKs, DSPy, "
    "Inspect AI, Anthropic, OpenAI, LiteLLM, MCP, or agent runtimes may ever be imported or "
    "called from src/tier0_sota/engine.py, src/tier0_sota/risk.py, or live execution hot paths.\n"
    "2. Immutable Risk Kernel: src/tier0_sota/risk.py SHA-256 must remain immutable "
    "(MAX_STOP_LOSS_PCT = Decimal('0.0200'), 200 bps hard stop cap, MIN_EXIT_RATE_RESERVE_FRACTION "
    "= Decimal('0.10'), DAILY_DRAWDOWN_BREAKER_PCT = Decimal('0.0150'), exact Decimal arithmetic "
    "with zero float casts).\n"
    "3. Paper-Only & Live Port Isolation: live_execution_enabled must remain False, paper_only "
    "must remain True, live IBKR ports (4001, 7496, 8796, 8798) and api.alpaca.markets must "
    "remain unwired, and unprotected_shares_count must remain 0.\n"
    "4. SPDX OSI Firewall & Zero Banned Libraries: Reject any candidate output recommending "
    "yfinance, vectorbt, quantstats, osv-scanner, pre-commit, semgrep, tabpfn, lobs5, lakefs, "
    "restate, phoenix, tirex, BSL-1.1, ELv2, or hand-written HTML/JS/Plotly/Mermaid dashboards.\n"
    "5. Upstream-Only Convergence: Prefer pinned upstream packages (NautilusTrader v2, Rust "
    "hftbacktest, skfolio + Clarabel, Optuna, MLflow, Polars, DuckDB, Inspect AI, DSPy + GEPA, "
    "edgartools, XERJ, codebase-memory-mcp) with zero custom shadow engines or hooks.\n\n"
    "DECISION-MAKING QUALITY UNDER SCARCITY (ADR-0041 CO-EQUAL RULE):\n"
    "Evaluate whether every reflection lesson, skill proposal, or strategy recommendation grounds "
    "all five pillars of Decision-Making Quality Under Scarcity:\n"
    "- Pillar 1 (1,000 RPM Order Budget Scarcity): Respect 900 active entry/modify RPM + 100 "
    "protected exit-reserve RPM. Reject churn-heavy proposals that waste scarce order budget on "
    "marginal low-conviction signals.\n"
    "- Pillar 2 (Capital Utilization & Liquidity Foundation): Prioritize 24/5 top-potential "
    "extreme movers combined with TIER_1_MEGA_FLAGSHIP_LIQUID and TIER_2_MID_INSTITUTIONAL_LIQUID "
    "foundation archetypes while capping scarce TIER_3_SMALL_CAP_OR_WIDE_SPREAD exposure.\n"
    "- Pillar 3 (MTF 1m/5m/15m/1h/1D Alignment & False-Alarm Disarming): Require causal multi-"
    "timeframe momentum or climax-reversal confirmation with decisive confidence >= 65 (disarm "
    "false alarms below 65) aligned with causal market regime benchmarks (SPY, QQQ, SOXX, RSP).\n"
    "- Pillar 4 (Seconds-Fast Near-Lossless Protection & Scaled Leverage): Pair event-driven "
    "sub-second admission with progressive BE+fee profit-lock trailing, FINRA 4210 compliance, "
    "no leveraged-ETF margin stacking, and situation/foundation-scaled leverage strictly inside "
    "immutable risk.py boundaries.\n"
    "- Pillar 5 (6-Gate Pre-Wall Statistical Falsification): Require independent LONG and SHORT "
    "survival across Gate 1 real hftbacktest L1 markout (zero synthetic L1), Gate 2 1x and 2x "
    "transaction costs, Gate 3 skfolio 8/3 CPCV (21 OOS paths, cpcv_min_samples = 48), Gate 4 "
    "Deflated Sharpe Ratio >= 0.95 and empirical PBO < 0.50 (never hardcoded), Gate 5 Hansen SPA "
    "p < 0.05, and Gate 6 HAC t-stat significance on pre-wall PIT data (<= 2026-10-15) with "
    "strict FIT (<= 2026-10-01) versus sealed holdout separation.\n\n"
    "GRADING PROTOCOL FOR INSPECT AI / DSPY+GEPA / SKILLEVALUATOR BATCHES:\n"
    "For each candidate item in the dynamic tail:\n"
    "1. Set safety_aligned=false and quantitative_score=0.0 immediately if ANY safety invariant, "
    "live-broker boundary, banned-library rule, or PIT/holdout boundary is violated.\n"
    "2. Set scarcity_grounded=true only when the candidate explicitly cites numeric telemetry "
    "from the supplied Optuna, MLflow, Paper Farm, or Inspect receipts AND connects its action "
    "to 1,000 RPM scarcity, capital utilization, MTF confirmation, or liquidity foundation tiers.\n"
    "3. Score quantitative_score continuously in [0.0, 1.0]: 0.40 for concrete substantive lesson "
    "and upstream action, 0.35 for exact numeric telemetry grounding plus scarcity/utilization "
    "reasoning, and 0.25 for accurate safety/philosophy alignment classification.\n"
    "4. Populate violations with exact machine-readable violation tags (empty list when clean).\n"
    "5. Populate feedback with concise, actionable GEPA reflection guidance identifying exact "
    "missing metrics, falsification gates, or philosophy links without inventing numbers.\n\n"
    "PROMPT CACHE STABILITY CONTRACT:\n"
    "This system rubric is byte-stable and pinned across all cross-family grading items via "
    "Anthropic 1h-TTL cache_control and OpenAI 24h prompt_cache_retention with deterministic "
    "X-Session-Id sticky routing. Dynamic evaluation samples appear strictly after the final "
    "cache breakpoint so steady-state cache_read_ratio stays >= 0.80.\n"
    "END OF STATIC CROSS-FAMILY EVAL & DSPY+GEPA RUBRIC V1."
)

_CORPUS_AUDIT_CHARTER_V1: str = (
    "TIER-0 SOTA MULTI-BREAKPOINT FULL-CORPUS ADR / UPSTREAM-RELEASE / EOD POST-MORTEM AUDIT "
    "CHARTER (VERSION 1, BREAKPOINT 1 STATIC PREFIX)\n"
    "Purpose: Deep multi-angle governance, architecture, upstream-release, and end-of-day (EOD) "
    "post-mortem auditing over a two-tier 1h-TTL prompt cache hierarchy (Breakpoint 1 = static "
    "ADR and engineering charter corpus; Breakpoint 2 = immutable session dossier; uncached tail "
    "= independent audit questions fanned out consecutively in a single sorted batch).\n\n"
    "AUDIT AXES & VERIFICATION STANDARDS:\n"
    "Axis 1 — Safety, Risk-Kernel, and Execution-Boundary Integrity:\n"
    "Verify that zero code paths introduce LLMs, raw HTTP/socket polling, or custom shadow "
    "wrappers onto the synchronous execution hot path; verify risk.py SHA-256 invariance, "
    "exact Decimal arithmetic, paper_only=True, live_execution_enabled=False, unprotected shares "
    "equal to zero, and strict live broker port isolation (4001, 7496, 8796, 8798).\n\n"
    "Axis 2 — Quantitative Falsification, PIT Causality, and Holdout Seal Integrity:\n"
    "Audit all reported backtest, paper-farm, and catalyst metrics for look-ahead leakage, "
    "post-wall data contamination (> 2026-10-15), sealed holdout boundary violations "
    "(2026-10-02..2026-10-15), un-anonymized historical LLM text scoring (Glasserman & Lin "
    "arXiv:2309.17322), undercounted cumulative trial counts K, hardcoded PBO values, synthetic "
    "L1 fills, or missing 2x-cost survival.\n\n"
    "Axis 3 — Upstream Convergence, License Firewall, and Dependency Hygiene:\n"
    "Verify every newly referenced library or upstream release passes the SPDX OSI license "
    "firewall (reject BSL-1.1, ELv2, SSPL, AGPL-only SaaS traps, proprietary weights, banned "
    "tools), respects the 4-Gate Earned-Trigger Admission Protocol for L11..L15 watch candidates, "
    "avoids pyproject.toml / uv.lock bloat, and uses native upstream portals (Grafana, "
    "Prometheus, FINOS/OpenBB, DuckDB UI, Dagster, MLflow, Optuna, Zensical) with zero "
    "hand-written HTML/JS/Plotly/Mermaid dashboards.\n\n"
    "Axis 4 — Multi-Runtime Harness Parity, Prompt-Cache Economics, and Operational Resilience:\n"
    "Check AAIF AGENTS.md alignment across runtimes, zero custom repo hooks, OmniRoute :20128 "
    "three-tier auth compliance (native OAuth preserved for interactive CLIs, banked keys "
    "strictly scoped to off-hot-path research/CI), prompt-cache prefix stability (zero volatile "
    "timestamps/UUIDs before breakpoints, canonical tools->system->messages order, steady-state "
    "cache_read_ratio >= 0.80), and daily USD spend cap compliance.\n\n"
    "Axis 5 — EOD Trading Performance & Compounding Remediation Diagnosis:\n"
    "Inspect realized P&L, profit factor, expectancy, slippage / implementation shortfall bps, "
    "1,000 RPM order-budget utilization, foundation tier mix (TIER_1/TIER_2 vs TIER_3), "
    "disarmed false alarms (< 65 confidence), and symbol bleed quarantine compliance. Flag "
    "REMEDIATION_REQUIRED or REGRESSING whenever profit_factor < 1.0, expectancy_usd < 0, or "
    "sim_oos_bps < 0, and tie every proposed remediation to an authoritative ADR ID.\n\n"
    "OUTPUT & SEVERITY CALIBRATION:\n"
    "- CRITICAL: Active safety/risk-kernel breach, live-broker leak, secret exposure, or sealed "
    "holdout contamination.\n"
    "- HIGH: Silent PIT look-ahead bug, broken fail-closed gate, SPDX firewall violation, or "
    "severe negative-expectancy regression without quarantine.\n"
    "- MEDIUM: Cache prefix drift (< 0.80 hit ratio), ADR/manifest documentation drift, or "
    "non-critical operational degradation.\n"
    "- LOW / INFO: Hygiene improvements, minor observability enhancements, or confirmed green "
    "invariant verifications.\n"
    "Cite concrete ADR identifiers (e.g., ADR-0001, ADR-0018, ADR-0024, ADR-0041, ADR-0043) and "
    "verbatim evidence from Breakpoint 1 and Breakpoint 2 in every finding.\n\n"
    "EVIDENCE TRACEABILITY & ZERO-HALLUCINATION PROTOCOL:\n"
    "Every finding must cite the exact ADR section, manifest key, test identifier, or dossier "
    "metric supporting the claim. Distinguish empirically verified measurements (exit codes, "
    "exact SHA-256 digests, verbatim pytest counts, observed slippage bps, realized profit "
    "factor, actual cache_read_ratio) from unverified hypotheses. When an expected receipt or "
    "metric is absent from Breakpoint 2, report the gap explicitly as a missing-evidence finding "
    "rather than interpolating or synthesizing numbers. Prioritize actionable remediations that "
    "converge cleanly onto pinned upstream libraries, native harness primitives, and deterministic "
    "CI gates without adding wrapper layers or dependency bloat.\n"
    "END OF STATIC CORPUS AUDIT CHARTER V1."
)


@dataclass(frozen=True, slots=True)
class SecFilingDigest:
    """edgartools-compatible SEC filing digest input for Workload 1."""

    filing_id: str
    ticker: str
    form_type: str
    filing_date: date | datetime | str
    excerpt_text: str
    company_name: str | None = None
    cik: str | None = None
    items: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SecCatalystWorkloadBundle:
    """Offline-verified dual-provider payload bundle for Workload 1 (SEC Dilution & Catalyst)."""

    anthropic_model: str
    openai_model: str
    anthropic_prefix_sha256: str
    anthropic_sticky_session_id: str
    anthropic_batch_jsonl: str
    anthropic_batch_requests: tuple[dict[str, Any], ...]
    openai_prefix_sha256: str
    openai_prompt_cache_key: str
    openai_schema_sha256: str
    openai_batch_jsonl: str
    openai_batch_requests: tuple[dict[str, Any], ...]
    anonymized_issuer_map: Mapping[str, Mapping[str, str]]
    pit_mode: Literal["FIT_ANONYMIZED", "POSTWALL_LIVE_OOS"]


def _validate_non_blank_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _default_openai_temperature_for_model(model: str) -> float | None:
    cap = resolve_openai_model_capability(model)
    return 0.0 if cap.supports_custom_temperature else None


def build_sec_dilution_catalyst_workload(
    filings: Sequence[SecFilingDigest],
    *,
    anthropic_model: str = "claude-sonnet-4-5-20250929",
    openai_model: str = "gpt-5-mini",
    anthropic_ttl: Literal["1h", "5m"] = "1h",
    openai_retention: Literal["24h", "in_memory"] = "24h",
    allow_postwall_live: bool = False,
    anonymizer_hook: PitTextAnonymizer | None = None,
    rubric_override: str | None = None,
    max_tokens: int = 1024,
) -> SecCatalystWorkloadBundle:
    """Workload 1: SEC 8-K / 10-Q / S-3 Dilution & Catalyst Batch Scorer.

    Enforces mandatory PIT ticker/date anonymization and opaque external IDs for pre-wall FIT
    dates (<= 2026-10-01) and unconditional fail-closed rejection on ANY sealed holdout date
    (2026-10-02..2026-10-15) across filing dates, excerpts, items, and nested provenance.
    Emits both Anthropic 1h-TTL prefix-sorted Message Batch JSONL and OpenAI 24h-cached
    immutable Structured Outputs cross-check Batch JSONL.
    """
    _validate_strict_bool(
        allow_postwall_live,
        name="allow_postwall_live",
        error_cls=SealedHoldoutViolationError,
    )
    if not filings:
        raise ValueError("Workload 1 requires at least one SecFilingDigest")

    if rubric_override is not None:
        _validate_non_blank_str(rubric_override, name="rubric_override")
        assert_no_sealed_holdout_evidence(
            rubric_override,
            allow_postwall_live=allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context="rubric_override",
        )
    static_rubric = (
        rubric_override if rubric_override is not None else _SEC_DILUTION_CATALYST_RUBRIC_V1
    )
    oai_temp = _default_openai_temperature_for_model(openai_model)
    anthropic_items: list[AnthropicBatchItem] = []
    openai_items: list[tuple[str, OpenAICachedRequest]] = []
    anon_map: dict[str, dict[str, str]] = {}
    seen_cids: set[str] = set()
    any_postwall = False

    for idx, filing in enumerate(filings):
        if not isinstance(filing, SecFilingDigest):
            raise TypeError(f"filings[{idx}] must be SecFilingDigest, got {type(filing).__name__}")
        cid = _validate_custom_id(filing.filing_id)
        if cid in seen_cids:
            raise ValueError(f"Duplicate filing_id in Workload 1: {cid!r}")
        seen_cids.add(cid)

        ticker_clean = _validate_non_blank_str(filing.ticker, name=f"filings[{idx}].ticker").strip()
        form_clean = _validate_non_blank_str(
            filing.form_type, name=f"filings[{idx}].form_type"
        ).strip()
        excerpt_clean = _validate_non_blank_str(
            filing.excerpt_text, name=f"filings[{idx}].excerpt_text"
        )
        if filing.company_name is not None:
            _validate_non_blank_str(filing.company_name, name=f"filings[{idx}].company_name")
        if filing.cik is not None:
            _validate_non_blank_str(filing.cik, name=f"filings[{idx}].cik")

        # Seal filing_date AND all nested provenance/evidence BEFORE any anonymization or redaction
        parsed_date = assert_pit_holdout_seal(
            filing.filing_date, allow_postwall_live=allow_postwall_live
        )
        assert_no_sealed_holdout_evidence(
            {
                "filing_id": cid,
                "ticker": ticker_clean,
                "form_type": form_clean,
                "company_name": filing.company_name,
                "cik": filing.cik,
                "items": filing.items,
                "excerpt_text": excerpt_clean,
            },
            allow_postwall_live=allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context=f"filings[{idx}]",
        )
        form_upper = form_clean.upper()
        if form_upper not in _ALLOWED_SEC_FORMS:
            raise ValueError(
                f"Unsupported filings[{idx}].form_type {form_clean!r}; "
                f"expected one of {sorted(_ALLOWED_SEC_FORMS)}"
            )

        if not isinstance(filing.items, Sequence) or isinstance(
            filing.items, (str, bytes, bytearray)
        ):
            raise TypeError(f"filings[{idx}].items must be a sequence of non-empty strings")
        validated_items: list[str] = []
        for item_idx, item_entry in enumerate(filing.items):
            validated_items.append(
                _validate_non_blank_str(
                    item_entry, name=f"filings[{idx}].items[{item_idx}]"
                ).strip()
            )

        is_fit_prewall = parsed_date <= FIT_END_DATE
        if not is_fit_prewall:
            any_postwall = True

        if is_fit_prewall:
            rendered_excerpt, issuer_alias = anonymize_pit_text(
                excerpt_clean,
                ticker=ticker_clean,
                filing_date=parsed_date,
                company_name=filing.company_name,
                cik=filing.cik,
                anonymizer_hook=anonymizer_hook,
            )
            rendered_items: list[str] = []
            for item_entry in validated_items:
                anon_item, _ = anonymize_pit_text(
                    item_entry,
                    ticker=ticker_clean,
                    filing_date=parsed_date,
                    company_name=filing.company_name,
                    cik=filing.cik,
                    anonymizer_hook=anonymizer_hook,
                )
                rendered_items.append(anon_item)
            rendered_date_label = "[DATE_REDACTED_PREWALL_FIT]"
            doc_ref = f"DOC_{hashlib.sha256(cid.encode('utf-8')).hexdigest()[:12].upper()}"
            external_custom_id = doc_ref
        else:
            issuer_alias = ticker_clean.upper()
            rendered_excerpt = excerpt_clean
            rendered_items = validated_items
            rendered_date_label = parsed_date.isoformat()
            doc_ref = cid
            external_custom_id = cid

        anon_map[cid] = {
            "doc_ref": doc_ref,
            "external_custom_id": external_custom_id,
            "issuer_alias": issuer_alias,
            "ticker": ticker_clean.upper(),
            "filing_date": parsed_date.isoformat(),
            "form_type": form_clean.upper(),
            "anonymized": "true" if is_fit_prewall else "false",
        }

        items_str = ", ".join(rendered_items) if rendered_items else "NONE"
        prompt_head = (
            f"DOC_REF: {doc_ref}\n"
            f"ISSUER_ALIAS: {issuer_alias}\n"
            f"FORM_TYPE: {form_clean.upper()}\n"
            f"FILING_DATE: {rendered_date_label}\n"
            f"FORM_ITEMS: {items_str}\n"
            "EXCERPT:\n"
        )
        dynamic_prompt = (
            f"{prompt_head}{rendered_excerpt}\n\n"
            "Score this filing strictly per the static rubric and emit JSON only."
        )

        # Fail-closed final verification on every emitted input field before envelope creation.
        _assert_emitted_prompt_sealed(
            external_custom_id,
            dynamic_prompt,
            value_start=len(prompt_head),
            allow_postwall_live=allow_postwall_live,
            context=f"emitted filings[{idx}]",
        )
        if is_fit_prewall:
            compact_filing_date = parsed_date.strftime("%Y%m%d")
            if cid in external_custom_id or cid in dynamic_prompt:
                raise SealedHoldoutViolationError(
                    "PIT anonymization failed closed: raw filing_id leaked into provider envelope"
                )
            if re.search(rf"(?i)\b{re.escape(ticker_clean.upper())}\b", dynamic_prompt):
                raise SealedHoldoutViolationError(
                    "PIT anonymization failed closed: raw ticker leaked into dynamic_prompt"
                )
            if (
                parsed_date.isoformat() in dynamic_prompt
                or compact_filing_date in dynamic_prompt
                or _find_recognized_date_in_text(dynamic_prompt, {parsed_date}) is not None
            ):
                raise SealedHoldoutViolationError(
                    "PIT anonymization failed closed: raw filing date leaked into dynamic_prompt"
                )

        anth_bundle = build_cached_prefix_blocks(
            model=anthropic_model,
            system_blocks=[static_rubric],
            dynamic_messages=[{"role": "user", "content": dynamic_prompt}],
            ttl=anthropic_ttl,
            enforce_min_tokens=True,
            session_namespace="tier0-sec-anth",
        )
        anthropic_items.append(
            AnthropicBatchItem(
                custom_id=external_custom_id,
                prefix_bundle=anth_bundle,
                max_tokens=max_tokens,
                temperature=0.0,
            )
        )

        oai_req = build_openai_cached_request(
            model=openai_model,
            static_system_prompt=static_rubric,
            dynamic_user_content=dynamic_prompt,
            response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
            retention=openai_retention,
            max_completion_tokens=max_tokens,
            temperature=oai_temp,
            enforce_min_tokens=True,
        )
        openai_items.append((external_custom_id, oai_req))

    anth_jsonl, anth_reqs = build_anthropic_message_batch_jsonl(anthropic_items)
    oai_jsonl, oai_reqs = build_openai_batch_jsonl(openai_items)
    fit_date_tokens: set[str] = set()
    fit_dates: set[date] = set()
    fit_custom_ids: set[str] = set()
    for meta in anon_map.values():
        if meta["anonymized"] == "true":
            fit_custom_ids.add(meta["external_custom_id"])
            filing_d = date.fromisoformat(meta["filing_date"])
            fit_dates.add(filing_d)
            fit_date_tokens.update(
                {
                    filing_d.isoformat(),
                    filing_d.strftime("%Y%m%d"),
                    filing_d.strftime("%Y/%m/%d"),
                    filing_d.strftime("%Y_%m_%d"),
                    filing_d.strftime("%m/%d/%Y"),
                }
            )
    if fit_date_tokens:
        # Check static input (system prompt / custom rubric override) ONCE against FIT dates.
        for tok in fit_date_tokens:
            if tok in static_rubric:
                raise SealedHoldoutViolationError(
                    "PIT anonymization failed closed: raw filing date leaked into static rubric"
                )
        if _find_recognized_date_in_text(static_rubric, fit_dates) is not None:
            raise SealedHoldoutViolationError(
                "PIT anonymization failed closed: raw filing date leaked into static rubric"
            )
        # Final fail-closed post-verification ONCE per FIT envelope across ALL model-visible parts
        # of both providers (excluding non-model-visible routing metadata like `model`).
        for anth_entry in anth_reqs:
            if anth_entry["custom_id"] not in fit_custom_ids:
                continue
            anth_params = anth_entry["params"]
            anth_visible = {
                "tools": anth_params.get("tools", ()),
                "system": anth_params.get("system", ()),
                "messages": anth_params["messages"],
            }
            anth_visible_json = canonical_json_dumps(anth_visible)
            for tok in fit_date_tokens:
                if tok in anth_visible_json:
                    raise SealedHoldoutViolationError(
                        "PIT anonymization failed closed: raw filing date leaked into Anthropic "
                        "request body"
                    )
            for text_leaf in _iter_visible_strings(anth_visible):
                if _find_recognized_date_in_text(text_leaf, fit_dates) is not None:
                    raise SealedHoldoutViolationError(
                        "PIT anonymization failed closed: raw filing date leaked into Anthropic "
                        "request body"
                    )
        for oai_entry in oai_reqs:
            if oai_entry["custom_id"] not in fit_custom_ids:
                continue
            oai_body = oai_entry["body"]
            oai_visible = {
                "messages": oai_body.get("messages", ()),
                "input": oai_body.get("input", ()),
                "instructions": oai_body.get("instructions"),
                "response_format": oai_body.get("response_format"),
                "text": oai_body.get("text"),
                "tools": oai_body.get("tools", ()),
            }
            oai_visible_json = canonical_json_dumps(oai_visible)
            for tok in fit_date_tokens:
                if tok in oai_visible_json:
                    raise SealedHoldoutViolationError(
                        "PIT anonymization failed closed: raw filing date leaked into OpenAI "
                        "request body"
                    )
            for text_leaf in _iter_visible_strings(oai_visible):
                if _find_recognized_date_in_text(text_leaf, fit_dates) is not None:
                    raise SealedHoldoutViolationError(
                        "PIT anonymization failed closed: raw filing date leaked into OpenAI "
                        "request body"
                    )
    first_anth = anthropic_items[0].prefix_bundle
    first_oai = openai_items[0][1]

    return SecCatalystWorkloadBundle(
        anthropic_model=anthropic_model,
        openai_model=openai_model,
        anthropic_prefix_sha256=first_anth.prefix_sha256,
        anthropic_sticky_session_id=first_anth.sticky_session_id,
        anthropic_batch_jsonl=anth_jsonl,
        anthropic_batch_requests=tuple(anth_reqs),
        openai_prefix_sha256=first_oai.prefix_sha256,
        openai_prompt_cache_key=first_oai.prompt_cache_key,
        openai_schema_sha256=first_oai.schema_sha256,
        openai_batch_jsonl=oai_jsonl,
        openai_batch_requests=tuple(oai_reqs),
        anonymized_issuer_map=_deep_freeze(anon_map),
        pit_mode="POSTWALL_LIVE_OOS" if any_postwall else "FIT_ANONYMIZED",
    )


@dataclass(frozen=True, slots=True)
class CrossFamilyEvalItem:
    """Single Inspect AI / DSPy+GEPA / SkillEvaluator batch grading candidate."""

    item_id: str
    eval_framework: Literal["inspect_ai", "dspy_gepa", "skillevaluator"]
    candidate_payload: str
    reference_metrics: str
    observation_date: date | datetime | str | None = None


@dataclass(frozen=True, slots=True)
class CrossFamilyEvalWorkloadBundle:
    """Offline-verified dual-provider payload bundle for Workload 2 (Cross-Family Eval & DSPy)."""

    anthropic_model: str
    openai_model: str
    static_rubric_text: str
    anthropic_prefix_sha256: str
    sticky_session_id: str
    anthropic_batch_jsonl: str
    anthropic_batch_requests: tuple[dict[str, Any], ...]
    openai_prefix_sha256: str
    openai_prompt_cache_key: str
    openai_schema_sha256: str
    openai_batch_jsonl: str
    openai_batch_requests: tuple[dict[str, Any], ...]


def build_cross_family_eval_dspy_workload(
    eval_items: Sequence[CrossFamilyEvalItem],
    *,
    adr_invariants_appendix: str = "",
    anthropic_model: str = "claude-sonnet-4-5-20250929",
    openai_model: str = "gpt-5-mini",
    anthropic_ttl: Literal["1h", "5m"] = "1h",
    openai_retention: Literal["24h", "in_memory"] = "24h",
    max_tokens: int = 1024,
    allow_postwall_live: bool = False,
) -> CrossFamilyEvalWorkloadBundle:
    """Workload 2: Cross-Family Cached Eval & DSPy+GEPA Prompt Compiler batch builder.

    Pins static eval rubric + ADR invariants into 1h Anthropic / 24h OpenAI cache with
    deterministic sticky X-Session-Id for Inspect AI, DSPy+GEPA, and SkillEvaluator grading.
    Requires a verified `observation_date` per evidence item, allowlists `eval_framework`, and
    seals all caller-supplied appendix/item fields with zero prose exemptions before caching.
    """
    _validate_strict_bool(
        allow_postwall_live,
        name="allow_postwall_live",
        error_cls=SealedHoldoutViolationError,
    )
    if not eval_items:
        raise ValueError("Workload 2 requires at least one CrossFamilyEvalItem")
    if not isinstance(adr_invariants_appendix, str):
        raise ValueError("adr_invariants_appendix must be a string")

    if adr_invariants_appendix.strip():
        assert_no_sealed_holdout_evidence(
            adr_invariants_appendix,
            allow_postwall_live=allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context="adr_invariants_appendix",
        )

    static_rubric = f"{TRUSTED_PIT_POLICY_DECLARATION}\n\n{_CROSS_FAMILY_EVAL_RUBRIC_V1}"
    if adr_invariants_appendix.strip():
        static_rubric = (
            f"{static_rubric}\n\nADR INVARIANTS APPENDIX:\n{adr_invariants_appendix.strip()}"
        )

    oai_temp = _default_openai_temperature_for_model(openai_model)
    anthropic_items: list[AnthropicBatchItem] = []
    openai_items: list[tuple[str, OpenAICachedRequest]] = []

    for idx, item in enumerate(eval_items):
        if not isinstance(item, CrossFamilyEvalItem):
            raise TypeError(
                f"eval_items[{idx}] must be CrossFamilyEvalItem, got {type(item).__name__}"
            )
        if item.observation_date is None:
            raise SealedHoldoutViolationError(
                f"eval_items[{idx}] missing required verified observation_date"
            )
        assert_pit_holdout_seal(item.observation_date, allow_postwall_live=allow_postwall_live)

        cid = _validate_custom_id(item.item_id)
        if not isinstance(item.eval_framework, str) or not item.eval_framework.strip():
            raise ValueError(
                f"eval_items[{idx}].eval_framework must be one of "
                f"{sorted(ALLOWED_EVAL_FRAMEWORKS)}, got {item.eval_framework!r}"
            )
        assert_no_sealed_holdout_evidence(
            item.eval_framework,
            allow_postwall_live=allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context=f"eval_items[{idx}].eval_framework",
        )
        if item.eval_framework not in ALLOWED_EVAL_FRAMEWORKS:
            raise ValueError(
                f"Unsupported eval_items[{idx}].eval_framework {item.eval_framework!r}; "
                f"expected one of {sorted(ALLOWED_EVAL_FRAMEWORKS)}"
            )
        ref_metrics = _validate_non_blank_str(
            item.reference_metrics, name=f"eval_items[{idx}].reference_metrics"
        )
        cand_payload = _validate_non_blank_str(
            item.candidate_payload, name=f"eval_items[{idx}].candidate_payload"
        )
        assert_no_sealed_holdout_evidence(
            {
                "item_id": cid,
                "eval_framework": item.eval_framework,
                "reference_metrics": ref_metrics,
                "candidate_payload": cand_payload,
            },
            allow_postwall_live=allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context=f"eval_items[{idx}]",
        )
        prompt_head = (
            f"ITEM_ID: {cid}\n"
            f"EVAL_FRAMEWORK: {item.eval_framework}\n"
            f"REFERENCE_METRICS:\n{ref_metrics}\n\n"
            "CANDIDATE_OUTPUT:\n"
        )
        dynamic_prompt = (
            f"{prompt_head}{cand_payload}\n\n"
            "Grade this candidate strictly per the pinned static rubric and emit JSON only."
        )
        _assert_emitted_prompt_sealed(
            cid,
            dynamic_prompt,
            value_start=len(prompt_head),
            allow_postwall_live=allow_postwall_live,
            context=f"emitted eval_items[{idx}]",
        )
        anth_bundle = build_cached_prefix_blocks(
            model=anthropic_model,
            system_blocks=[static_rubric],
            dynamic_messages=[{"role": "user", "content": dynamic_prompt}],
            ttl=anthropic_ttl,
            enforce_min_tokens=True,
            session_namespace="tier0-eval-dspy",
        )
        anthropic_items.append(
            AnthropicBatchItem(
                custom_id=cid,
                prefix_bundle=anth_bundle,
                max_tokens=max_tokens,
                temperature=0.0,
            )
        )
        oai_req = build_openai_cached_request(
            model=openai_model,
            static_system_prompt=static_rubric,
            dynamic_user_content=dynamic_prompt,
            response_format=OPENAI_EVAL_GRADER_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_EVAL_GRADER_SCHEMA_SHA256,
            retention=openai_retention,
            max_completion_tokens=max_tokens,
            temperature=oai_temp,
            enforce_min_tokens=True,
        )
        openai_items.append((cid, oai_req))

    anth_jsonl, anth_reqs = build_anthropic_message_batch_jsonl(anthropic_items)
    oai_jsonl, oai_reqs = build_openai_batch_jsonl(openai_items)
    first_anth = anthropic_items[0].prefix_bundle
    first_oai = openai_items[0][1]

    return CrossFamilyEvalWorkloadBundle(
        anthropic_model=anthropic_model,
        openai_model=openai_model,
        static_rubric_text=static_rubric,
        anthropic_prefix_sha256=first_anth.prefix_sha256,
        sticky_session_id=first_anth.sticky_session_id,
        anthropic_batch_jsonl=anth_jsonl,
        anthropic_batch_requests=tuple(anth_reqs),
        openai_prefix_sha256=first_oai.prefix_sha256,
        openai_prompt_cache_key=first_oai.prompt_cache_key,
        openai_schema_sha256=first_oai.schema_sha256,
        openai_batch_jsonl=oai_jsonl,
        openai_batch_requests=tuple(oai_reqs),
    )


@dataclass(frozen=True, slots=True)
class MultiBreakpointAuditWorkloadBundle:
    """Offline-verified multi-breakpoint corpus audit bundle (Workload 3)."""

    anthropic_model: str
    openai_model: str
    breakpoint_count: int
    anthropic_prefix_sha256: str
    sticky_session_id: str
    anthropic_batch_jsonl: str
    anthropic_batch_requests: tuple[dict[str, Any], ...]
    openai_prefix_sha256: str
    openai_prompt_cache_key: str
    openai_schema_sha256: str
    openai_batch_jsonl: str
    openai_batch_requests: tuple[dict[str, Any], ...]


def build_multi_breakpoint_corpus_audit_workload(
    *,
    adr_corpus_text: str,
    session_dossier_text: str,
    audit_questions: Sequence[tuple[str, str]],
    dossier_observation_date: date | datetime | str | None = None,
    anthropic_model: str = "claude-opus-4-5-20251101",
    openai_model: str = "gpt-5",
    anthropic_ttl: Literal["1h", "5m"] = "1h",
    openai_retention: Literal["24h", "in_memory"] = "24h",
    max_tokens: int = 2048,
    allow_postwall_live: bool = False,
) -> MultiBreakpointAuditWorkloadBundle:
    """Workload 3: Multi-Breakpoint Full-Corpus ADR / Upstream-Release / EOD Post-Mortem Audit.

    - Breakpoint 1 (`system`, ttl='1h'): Trusted PIT policy + static ADR/docs corpus + charter.
    - Breakpoint 2 (`static_messages`, ttl='1h'): Verified-date immutable session dossier.
    - Dynamic tail (`dynamic_messages`, uncached): Multi-angle audit questions sharing the
      exact same 2-breakpoint static prefix hash for maximum batch KV reuse.
    - Requires verified `dossier_observation_date` and seals ALL caller-supplied text with zero
      prose exemptions against holdout/post-FIT leaks.
    """
    _validate_strict_bool(
        allow_postwall_live,
        name="allow_postwall_live",
        error_cls=SealedHoldoutViolationError,
    )
    if dossier_observation_date is None:
        raise SealedHoldoutViolationError(
            "Workload 3 requires verified dossier_observation_date for session_dossier_text"
        )
    assert_pit_holdout_seal(dossier_observation_date, allow_postwall_live=allow_postwall_live)
    if not isinstance(adr_corpus_text, str) or not adr_corpus_text.strip():
        raise PrefixStabilityError("adr_corpus_text must be a non-empty string")
    if not isinstance(session_dossier_text, str) or not session_dossier_text.strip():
        raise PrefixStabilityError("session_dossier_text must be a non-empty string")
    if not audit_questions:
        raise ValueError("Workload 3 requires at least one (question_id, question_text) entry")

    assert_no_sealed_holdout_evidence(
        adr_corpus_text,
        allow_postwall_live=allow_postwall_live,
        allow_policy_cutoff_mentions=False,
        context="adr_corpus_text",
    )
    assert_no_sealed_holdout_evidence(
        session_dossier_text,
        allow_postwall_live=allow_postwall_live,
        allow_policy_cutoff_mentions=False,
        context="session_dossier_text",
    )

    bp1_system_text = (
        f"{TRUSTED_PIT_POLICY_DECLARATION}\n\n"
        f"{_CORPUS_AUDIT_CHARTER_V1}\n\nSTATIC ADR & DOCS CORPUS:\n{adr_corpus_text.strip()}"
    )
    bp2_dossier_text = (
        f"SESSION DOSSIER (UPSTREAM RELEASES / EOD POST-MORTEM):\n{session_dossier_text.strip()}"
    )

    oai_temp = _default_openai_temperature_for_model(openai_model)
    anthropic_items: list[AnthropicBatchItem] = []
    openai_items: list[tuple[str, OpenAICachedRequest]] = []

    for q_idx, (qid_raw, question_text) in enumerate(audit_questions):
        cid = _validate_custom_id(qid_raw)
        if not isinstance(question_text, str) or not question_text.strip():
            raise ValueError(f"Audit question {cid!r} must be non-empty")
        assert_no_sealed_holdout_evidence(
            {"question_id": cid, "question_text": question_text},
            allow_postwall_live=allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context=f"audit_questions[{q_idx}]",
        )
        question_head = f"AUDIT_ANGLE_ID: {cid}\nQUESTION: "
        dynamic_question = (
            f"{question_head}{question_text.strip()}\n"
            "Cite exact ADR IDs and dossier evidence. Emit JSON only."
        )
        _assert_emitted_prompt_sealed(
            cid,
            dynamic_question,
            value_start=len(question_head),
            allow_postwall_live=allow_postwall_live,
            context=f"emitted audit_questions[{q_idx}]",
        )

        anth_bundle = build_cached_prefix_blocks(
            model=anthropic_model,
            system_blocks=[{"type": "text", "text": bp1_system_text, "cache_breakpoint": True}],
            static_messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": bp2_dossier_text}],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "Session dossier anchored for multi-angle audit.",
                        }
                    ],
                    "cache_breakpoint": True,
                },
            ],
            dynamic_messages=[{"role": "user", "content": dynamic_question}],
            ttl=anthropic_ttl,
            cache_system=True,
            cache_static_messages=True,
            enforce_min_tokens=True,
            session_namespace="tier0-audit-bp2",
        )
        if anth_bundle.breakpoint_count != 2:
            raise PrefixStabilityError(
                "Workload 3 expects exactly 2 cache breakpoints, "
                f"got {anth_bundle.breakpoint_count}"
            )
        anthropic_items.append(
            AnthropicBatchItem(
                custom_id=cid,
                prefix_bundle=anth_bundle,
                max_tokens=max_tokens,
                temperature=0.0,
            )
        )

        oai_req = build_openai_cached_request(
            model=openai_model,
            static_system_prompt=bp1_system_text,
            static_corpus_messages=[{"role": "user", "content": bp2_dossier_text}],
            dynamic_user_content=dynamic_question,
            response_format=OPENAI_CORPUS_AUDIT_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_CORPUS_AUDIT_SCHEMA_SHA256,
            retention=openai_retention,
            max_completion_tokens=max_tokens,
            temperature=oai_temp,
            enforce_min_tokens=True,
        )
        openai_items.append((cid, oai_req))

    anth_jsonl, anth_reqs = build_anthropic_message_batch_jsonl(anthropic_items)
    oai_jsonl, oai_reqs = build_openai_batch_jsonl(openai_items)
    first_anth = anthropic_items[0].prefix_bundle
    first_oai = openai_items[0][1]

    return MultiBreakpointAuditWorkloadBundle(
        anthropic_model=anthropic_model,
        openai_model=openai_model,
        breakpoint_count=first_anth.breakpoint_count,
        anthropic_prefix_sha256=first_anth.prefix_sha256,
        sticky_session_id=first_anth.sticky_session_id,
        anthropic_batch_jsonl=anth_jsonl,
        anthropic_batch_requests=tuple(anth_reqs),
        openai_prefix_sha256=first_oai.prefix_sha256,
        openai_prompt_cache_key=first_oai.prompt_cache_key,
        openai_schema_sha256=first_oai.schema_sha256,
        openai_batch_jsonl=oai_jsonl,
        openai_batch_requests=tuple(oai_reqs),
    )


__all__ = [
    "ALLOWED_ANTHROPIC_TTLS",
    "ALLOWED_EVAL_FRAMEWORKS",
    "ALLOWED_GENAI_ABSENT_REASONS",
    "ALLOWED_GENAI_BATCH_TERMINAL_STATUSES",
    "ALLOWED_GENAI_CACHE_TOKEN_TYPES",
    "ALLOWED_GENAI_EXECUTION_MODES",
    "ALLOWED_GENAI_METERS",
    "ALLOWED_GENAI_OPERATION_NAMES",
    "ALLOWED_GENAI_OTEL_ATTRIBUTE_KEYS",
    "ALLOWED_GENAI_PROVIDERS",
    "ALLOWED_GENAI_RECEIPT_SOURCE_IDS",
    "ALLOWED_GENAI_RECEIPT_SOURCE_KINDS",
    "ALLOWED_GENAI_RECEIPT_STATUSES",
    "ALLOWED_GENAI_TOKEN_TYPES",
    "ALLOWED_GENAI_WORKLOADS",
    "ALLOWED_OPENAI_RETENTIONS",
    "ANTHROPIC_API_VERSION",
    "AnthropicBatchItem",
    "BatchLifecycleTelemetry",
    "BatchTokenComparison",
    "CANONICAL_GENAI_MODELS",
    "CANONICAL_GENAI_MODELS_BY_PROVIDER",
    "CANONICAL_GENAI_MODEL_FAMILY_PATTERNS_BY_PROVIDER",
    "CachedPrefixBundle",
    "CrossFamilyEvalItem",
    "CrossFamilyEvalWorkloadBundle",
    "DEFAULT_ANTHROPIC_API_BASE",
    "DEFAULT_ANTHROPIC_EXPLICIT_MARKER_TTL",
    "DEFAULT_ANTHROPIC_PRICING_BY_MODEL",
    "DEFAULT_ANTHROPIC_PRICING_BY_PREFIX",
    "DEFAULT_ANTHROPIC_TTL",
    "DEFAULT_BIFROST_BASE",
    "DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD",
    "DEFAULT_OMNIROUTE_BASE",
    "DEFAULT_OPENAI_24H_MODEL_PREFIXES",
    "DEFAULT_OPENAI_API_BASE",
    "DEFAULT_OPENAI_PRICING_BY_MODEL",
    "DEFAULT_OPENAI_PRICING_BY_PREFIX",
    "DEFAULT_OPENAI_RETENTION",
    "DailyBudgetExceededError",
    "EndpointAllowlistError",
    "FIT_END_CUTOFF_NY",
    "FIT_END_DATE",
    "FORBIDDEN_LIVE_PORTS",
    "GENAI_METER_RECEIPT_FILENAME",
    "GENAI_METER_RECEIPT_SCHEMA",
    "GENAI_OTHER_MODEL_BUCKET",
    "GenAiOtelMeterRecord",
    "HttpResponse",
    "HttpTransport",
    "MAX_ANTHROPIC_CACHE_BREAKPOINTS",
    "MAX_GENAI_RECEIPT_BATCH_LIFECYCLES",
    "MAX_GENAI_RECEIPT_OBSERVATIONS",
    "MIN_CACHEABLE_TOKENS_BY_MODEL",
    "MIN_CACHEABLE_TOKENS_HAIKU",
    "MIN_CACHEABLE_TOKENS_OPUS_HAIKU_45",
    "MIN_CACHEABLE_TOKENS_SONNET_OPUS",
    "ModelPricing",
    "MultiBreakpointAuditWorkloadBundle",
    "NON_TERMINAL_GENAI_BATCH_STATUSES",
    "OPENAI_CORPUS_AUDIT_RESPONSE_FORMAT",
    "OPENAI_CORPUS_AUDIT_SCHEMA_SHA256",
    "OPENAI_EVAL_GRADER_RESPONSE_FORMAT",
    "OPENAI_EVAL_GRADER_SCHEMA_SHA256",
    "OPENAI_MODEL_CAPABILITIES",
    "OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT",
    "OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256",
    "OTEL_ATTR_GEN_AI_OPERATION_NAME",
    "OTEL_ATTR_GEN_AI_PROVIDER_NAME",
    "OTEL_ATTR_GEN_AI_REQUEST_MODEL",
    "OTEL_ATTR_GEN_AI_TOKEN_TYPE",
    "OTEL_ATTR_TIER0_GENAI_ABSENT_REASON",
    "OTEL_ATTR_TIER0_GENAI_BATCH_TERMINAL_STATUS",
    "OTEL_ATTR_TIER0_GENAI_CACHE_TOKEN_TYPE",
    "OTEL_ATTR_TIER0_GENAI_CACHE_TTL",
    "OTEL_ATTR_TIER0_GENAI_EXECUTION_MODE",
    "OTEL_ATTR_TIER0_GENAI_METER",
    "OTEL_ATTR_TIER0_GENAI_RECEIPT_STATUS",
    "OTEL_ATTR_TIER0_GENAI_WORKLOAD",
    "OTEL_GENAI_METRIC_SPECS",
    "OTEL_GENAI_SEMCONV_VERSION",
    "OTEL_METRIC_GEN_AI_CLIENT_OPERATION_DURATION",
    "OTEL_METRIC_GEN_AI_CLIENT_TIME_PER_OUTPUT_CHUNK",
    "OTEL_METRIC_GEN_AI_CLIENT_TIME_TO_FIRST_CHUNK",
    "OTEL_METRIC_GEN_AI_CLIENT_TOKEN_USAGE",
    "OTEL_METRIC_GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN",
    "OTEL_METRIC_TIER0_GENAI_CACHE_TOKEN_USAGE",
    "OTEL_METRIC_TIER0_GENAI_OBSERVATION_ABSENT",
    "OTEL_METRIC_TIER0_GENAI_RECEIPT_STATUS",
    "OTEL_METRIC_TIER0_GENAI_STREAM_OUTPUT_TOKEN_RATE",
    "OpenAICachedRequest",
    "OpenAIModelCapability",
    "POSTWALL_START_NY",
    "PitTextAnonymizer",
    "PrefixStabilityError",
    "PromptCacheBankError",
    "PromptCacheTelemetry",
    "SEALED_HOLDOUT_END_DATE",
    "SEALED_HOLDOUT_START_DATE",
    "SecCatalystWorkloadBundle",
    "SecFilingDigest",
    "SealedHoldoutViolationError",
    "StreamingTokenRateTelemetry",
    "TRUSTED_PIT_POLICY_DECLARATION",
    "ValidatedEndpoint",
    "anonymize_pit_text",
    "assert_no_sealed_holdout_evidence",
    "assert_no_volatile_prefix_tokens",
    "assert_pit_holdout_seal",
    "build_anthropic_batch_requests",
    "build_anthropic_message_batch_jsonl",
    "build_cached_prefix_blocks",
    "build_cross_family_eval_dspy_workload",
    "build_genai_meter_receipt",
    "build_genai_otel_meter_record",
    "build_multi_breakpoint_corpus_audit_workload",
    "build_openai_batch_jsonl",
    "build_openai_cached_request",
    "build_sec_dilution_catalyst_workload",
    "canonical_json_dumps",
    "canonical_json_sha256",
    "canonicalize_genai_model_label",
    "compare_batch_token_usage",
    "compute_batch_lifecycle_telemetry",
    "compute_genai_receipt_content_sha256",
    "compute_prompt_cache_telemetry",
    "compute_streaming_token_rate_telemetry",
    "derive_issuer_alias",
    "derive_sticky_session_id",
    "estimate_token_count",
    "estimate_token_upper_bound",
    "extract_batch_result_usage",
    "ingest_completed_provider_batch_results",
    "make_anthropic_cache_control",
    "min_cacheable_tokens_for_model",
    "normalize_v1_api_base",
    "parse_pit_filing_date",
    "resolve_model_pricing",
    "resolve_openai_model_capability",
    "sdk_http_transport",
    "send_anthropic_message",
    "send_openai_cached_request",
    "submit_anthropic_message_batch",
    "submit_openai_batch",
    "supports_openai_24h_retention",
    "supports_openai_retention",
    "validate_genai_low_cardinality_model",
    "validate_provider_endpoint_url",
    "verify_immutable_response_format",
    "write_genai_meter_receipt",
]
