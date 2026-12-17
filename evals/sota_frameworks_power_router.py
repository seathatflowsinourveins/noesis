"""Wave 36 Unified SOTA Frameworks & Credits-Only Banked-API Seamless Powering Router.

Strictly off-hot-path, zero-self-invention routing control plane that maps all 9 pinned
upstream SOTA frameworks (`pydantic-ai`, `dspy`, `mlflow`, `inspect-ai`, `promptfoo`,
`dbos`, `dagster`, `google-genai`, and `edgartools` RAG + `jev-decision-cards`) onto
verified credits-only banked-API pools and native CLI/OAuth seats with `$0.00` card
fallback.

Design & security invariants (all fail-closed, zero `assert` statements for `python -O`):
- Safety locks: `paper_only=True`, `LIVE_EXECUTION_ENABLED=false`, `order_eligible=False`,
  `MAC_BROKER_PORTS=0`, `credits_only_fail_closed=True`, `card_fallback_usd=Decimal("0.00")`.
- Complete-by-construction manifest validation: `validate_routing_plan(manifest)` rejects
  unknown keys, re-hashes `src/tier0_sota/risk.py` on disk when in-repo, rehydrates
  embedded `PoolRegistry` + `FrameworkWorkloadSpec` inputs through full Pydantic & domain
  validators, rebuilds the deterministic plan from scratch, and requires an exact
  canonical SHA-256 digest & structural match.
- Revalidation defense: every model uses `revalidate_instances="always"`, module policy
  tables use immutable `MappingProxyType`, and public entrypoints / registry queries
  rehydrate inputs via `model_validate(obj.model_dump())`.
- Live wall-clock TTL (`<= 24h`) with explicit replay gating: `wall_clock` registries
  always evaluate freshness against current UTC time; historical `--as-of` timestamps
  outside TTL require explicit `--replay` and stamp `"as_of_source": "explicit_replay"`.
- Unique credential/seat custody: globally unique `env_var_name` on banked pools and
  unique per-provider allowlisted `cli_profile_prefix` + `seat_label` on native seats.
- Authoritative model allowlist + legacy denylist: exact canonical SOTA IDs required at
  pool/workload boundaries (no gateway-prefix laundering), zero legacy models, zero
  `litellm`, zero OmniRoute proxying.
- Wave 35 Gemini-4 thinking-token floor: unconditionally refuses generative `gemini-4-*`
  with `max_output_tokens < 4096` (single-case) or `< 8192` (multi-symbol synthesis/batch),
  while permitting `gemini-embedding-2` strictly with `max_output_tokens=0` & `3072-d`.
- Credits-only ceiling: fixed 28-digit `Decimal` context, per-route 5-dp quantization,
  `ROUND_DOWN` budget ceilings, explicit positive caps, and `>= $25.00` safety floor on
  both banked-API and promo-credit pools (`$0.00` card spend).
- Fable-only `<= 50%` weekly cap: blocks `claude-fable-5-2` whenever
  `fable_weekly_pct >= 50.0` (requiring full `PoolRegistry` for registry-wide max clamping)
  while explicitly permitting `claude-opus-5-5` under its own independent weekly budget.
- Opposite-family enforcement: `select_opposite_family_reviewer(writer_family, pool_state)`
  derives `reviewer_family` from the selected model, honors plan allocations, binds every
  hint to its exact seat/credential, keeps `0%` Fable, and refuses self-certification.

Exception contract:
- Domain policy / guardrail violations raise typed `PowerRouterError` subclasses (which
  subclass `RuntimeError` so they propagate directly through Pydantic validators).
- Primitive schema / type errors raise `pydantic.ValidationError` (or `ValueError` on
  direct helpers).

This module uses Python stdlib + pinned `pydantic` only, never imports `tier0_sota`, and
never reads or emits any raw secret or API key value.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Context, Decimal, InvalidOperation, localcontext
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION: str = "tier0.sota-frameworks-power-router.v1"
DEFAULT_SNAPSHOT_DATE_UTC: str = "2026-12-16"
DEFAULT_SNAPSHOT_AS_OF_UTC: str = "2026-12-16T21:44:16Z"
DEFAULT_MAX_VERIFICATION_AGE_HOURS: int = 24
MAX_ALLOWED_VERIFICATION_AGE_HOURS: int = 24
MAX_POOL_MONEY_USD: Decimal = Decimal("100000000.00")

IMMUTABLE_RISK_PATH: str = "src/tier0_sota/risk.py"
IMMUTABLE_RISK_SHA256: str = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

PAPER_ONLY: Literal[True] = True
LIVE_EXECUTION_ENABLED: Literal[False] = False
ORDER_ELIGIBLE: Literal[False] = False
MAC_BROKER_PORTS: Literal[0] = 0
CREDITS_ONLY_FAIL_CLOSED: Literal[True] = True
CARD_FALLBACK_USD: Decimal = Decimal("0.00")
LOOPBACK_HOST: str = "127.0.0.1"
FORBIDDEN_LOCAL_PORTS: frozenset[int] = frozenset({4001, 4002, 7496, 7497, 8796, 8798, 20128})

DEFAULT_POOL_SAFETY_FLOOR_USD: Decimal = Decimal("25.00")
DEFAULT_DAILY_BUDGET_CAP_USD: Decimal = Decimal("20.00")
WSL_G01_ACTIVE_DAILY_TARGET_USD: Decimal = Decimal("3.70200")
POOL_DAILY_TARGET_CEILINGS_USD: Mapping[str, Decimal] = MappingProxyType(
    {"WSL-G01": WSL_G01_ACTIVE_DAILY_TARGET_USD}
)
FABLE_WEEKLY_HARD_CAP_PCT: Decimal = Decimal("50.0")
DEFAULT_BILLING_DAYS_HORIZON: int = 31

GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS: int = 4096
GEMINI4_MULTI_SYMBOL_MIN_OUTPUT_TOKENS: int = 8192
GEMINI4_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
GEMINI_EMBEDDING_2_DIMENSIONS: int = 3072

_REVIEW_BANKED_WORST_CASE_INPUT_TOKENS: int = 20_000
_REVIEW_BANKED_WORST_CASE_OUTPUT_TOKENS: int = 4096
_ONE_MILLION: Decimal = Decimal("1000000")
_DECIMAL_CTX = Context(prec=28, rounding=ROUND_HALF_EVEN)
_DECIMAL_DOWN_CTX = Context(prec=28, rounding=ROUND_DOWN)
_REPO_ROOT = Path(__file__).resolve().parents[1]

DIRECT_VENDOR_ENDPOINTS: Mapping[str, str] = MappingProxyType(
    {
        "google": "https://generativelanguage.googleapis.com",
        "openai": "https://api.openai.com/v1",
        "anthropic": "https://api.anthropic.com",
    }
)
DEFAULT_VENDOR_ENV_VARS: Mapping[str, str] = MappingProxyType(
    {
        "google": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
)
ALLOWED_CLI_PREFIX_VARS_BY_VENDOR: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "anthropic": frozenset({"CLAUDE_CONFIG_DIR", "CLAUDE_SEAT_LABEL"}),
        "openai": frozenset({"CODEX_HOME", "CODEX_SEAT_LABEL"}),
        "google": frozenset({"AGY_CONFIG_DIR", "AGY_SEAT_LABEL"}),
    }
)

CANONICAL_SOTA_FRAMEWORKS: tuple[str, ...] = (
    "pydantic-ai",
    "dspy",
    "mlflow",
    "inspect-ai",
    "promptfoo",
    "dbos",
    "dagster",
    "google-genai",
    "edgartools-rag-jev-decision-cards",
)
ALLOWED_CONTRACT_VERSION_PINS: frozenset[str] = frozenset({"advisory-contract-adr0048"})
ALLOWED_MANIFEST_TOP_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "snapshot_date_utc",
        "as_of_utc",
        "as_of_source",
        "max_verification_age_hours",
        "safety_locks",
        "guardrail_policy",
        "framework_coverage",
        "pool_inventory_summary",
        "framework_routing_matrix",
        "cross_family_mirror_workloads",
        "pool_budget_summary",
        "totals",
        "opposite_family_review_matrix",
        "skipped_or_blocked_pools",
        "plan_inputs",
        "requested_opposite_family_reviewer",
        "manifest_sha256",
    }
)

_POOL_ID_RE = re.compile(r"^[A-Z0-9][A-Z0-9_-]{1,63}$")
_FNOX_PROFILE_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_VERSION_PIN_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*==\d+(?:\.\d+)*$")
_REPO_ENTRYPOINT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{1,159}$")
_CLI_PROFILE_PREFIX_RE = re.compile(r"^([A-Z][A-Z0-9_]{1,31})=([A-Za-z0-9_./~-]{1,64})$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_LITELLM_RE = re.compile(r"(?i)(?:^|[^a-z0-9])lite[-_]?llm(?:$|[^a-z0-9])")
_OMNIROUTE_RE = re.compile(r"(?i)(?:omni[-_]?route|127\.0\.0\.1:20128|localhost:20128|:20128\b)")
_SECRET_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key_pattern", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("google_oauth_token_pattern", re.compile(r"(?<![A-Za-z0-9])ya29\.[0-9A-Za-z_-]{20,}")),
    ("anthropic_key_pattern", re.compile(r"sk-ant-[0-9A-Za-z_-]{8,}")),
    ("openai_project_key_pattern", re.compile(r"sk-proj-[0-9A-Za-z_-]{8,}")),
    ("generic_sk_key_pattern", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}")),
    (
        "github_pat_pattern",
        re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}"),
    ),
    ("slack_token_pattern", re.compile(r"(?<![A-Za-z0-9])xox[baprs]-[0-9A-Za-z-]{10,}")),
    ("aws_access_key_pattern", re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])")),
    ("pem_private_key_pattern", re.compile(r"-----BEGIN [A-Z0-9 ]+ PRIVATE KEY-----")),
    (
        "url_secret_query_param",
        re.compile(r"(?i)[?&][A-Za-z0-9_]*(?:api_?key|key|token|secret)="),
    ),
)

_LEGACY_MODEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gemini-3*", re.compile(r"(?:^|[^a-z0-9])gemini-3(?:[.\-_/]|$)")),
    ("gemini-2*", re.compile(r"(?:^|[^a-z0-9])gemini-2(?:[.\-_/]|$)")),
    ("gemini-1*", re.compile(r"(?:^|[^a-z0-9])gemini-1(?:[.\-_/]|$)")),
    ("gemini-exp*", re.compile(r"(?:^|[^a-z0-9])gemini-exp(?:[.\-_/]|$)")),
    (
        "gemini-legacy-unversioned",
        re.compile(r"(?:^|[^a-z0-9])gemini-(?:pro|flash|ultra|nano)(?:-|$)"),
    ),
    ("gemini-embedding-001", re.compile(r"(?:^|[^a-z0-9])gemini-embedding-001(?:$|[.\-_])")),
    ("gpt-6.2*", re.compile(r"(?:^|[^a-z0-9])gpt-6\.[012](?:[.\-_/]|$)")),
    ("gpt-5*", re.compile(r"(?:^|[^a-z0-9])gpt-5(?:[.\-_/]|$)")),
    ("gpt-4*", re.compile(r"(?:^|[^a-z0-9])(?:chat)?gpt-4(?:[.\-_/o]|$)")),
    ("gpt-3*", re.compile(r"(?:^|[^a-z0-9])gpt-3(?:5|[.\-_/]|$)")),
    ("openai-o-series-legacy", re.compile(r"(?:^|[^a-z0-9])o[134](?:-|$)")),
    ("claude-3*", re.compile(r"(?:^|[^a-z0-9])claude-3(?:[.\-_/]|$)")),
    ("claude-4*", re.compile(r"(?:^|[^a-z0-9])claude-4(?:[.\-_/]|$)")),
    ("claude-2*", re.compile(r"(?:^|[^a-z0-9])claude-(?:2|instant)(?:[.\-_/]|$)")),
    ("opus-4*", re.compile(r"(?:^|[^a-z0-9])(?:claude-)?opus-4(?:[.\-_/]|$)")),
    ("sonnet-4*", re.compile(r"(?:^|[^a-z0-9])(?:claude-)?sonnet-4(?:[.\-_/]|$)")),
    ("haiku-4*", re.compile(r"(?:^|[^a-z0-9])(?:claude-)?haiku-4(?:[.\-_/]|$)")),
)
_KNOWN_VENDOR_PREFIXES: frozenset[str] = frozenset(
    {
        "google",
        "gemini",
        "models",
        "anthropic",
        "openai",
        "vertex",
        "openrouter",
        "bedrock",
        "litellm",
    }
)
_MODEL_FAMILY_STEM_PREFIXES: tuple[str, ...] = (
    "gemini-",
    "claude-",
    "gpt-",
    "chatgpt-",
    "opus-",
    "sonnet-",
    "haiku-",
    "fable-",
    "o1-",
    "o3-",
    "o4-",
)


# --- Exceptions (All Fail-Closed) ------------------------------------------------------------


class PowerRouterError(RuntimeError):
    """Base fail-closed error for the SOTA Frameworks & Banked-API Power Router."""


class LegacyModelBlockedError(PowerRouterError):
    """Raised when a retired/legacy model identifier is requested."""


class ForbiddenTransportError(PowerRouterError):
    """Raised when `litellm`, OmniRoute proxying, or invalid endpoint/transport is requested."""


class ThinkingTokenFloorError(PowerRouterError):
    """Raised when a Gemini-4 route violates Wave 35 mandatory thinking-token output floors."""


class FablePolicyViolationError(PowerRouterError):
    """Raised when `claude-fable-5-2` violates the <=50% weekly cap or automated-lane ban."""


class CreditsCeilingExceededError(PowerRouterError):
    """Raised when a route exceeds credits-only pool headroom above safety floor ($0 card)."""


class NoEligibleLivePoolError(PowerRouterError):
    """Raised when no `LIVE_VERIFIED` pool can satisfy a workload under fail-closed rules."""


class OppositeFamilyReviewUnavailableError(PowerRouterError):
    """Raised when no opposite-family live reviewer exists (refuses self-certification)."""


# --- Enums -----------------------------------------------------------------------------------


class PoolStatus(StrEnum):
    """Canonical lifecycle status for every banked-API pool and interactive seat."""

    LIVE_VERIFIED = "LIVE_VERIFIED"
    UNPROVISIONED = "UNPROVISIONED"
    ZERO_CREDIT_BALANCE = "ZERO_CREDIT_BALANCE"
    INVALID_KEY = "INVALID_KEY"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    PAUSED_CAP = "PAUSED_CAP"


class VendorFamily(StrEnum):
    """Frontier LLM vendor family for opposite-family enforcement."""

    GOOGLE = "google"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class PoolKind(StrEnum):
    """Billing & custody isolation class for a pool or seat."""

    BANKED_API = "banked_api"
    SUBSCRIPTION_SEAT = "subscription_seat"
    PROMO_CREDIT_SEAT = "promo_credit_seat"
    LOCAL_INFRA = "local_infra"


class TransportMode(StrEnum):
    """Allowed transport mechanisms (zero `litellm`, zero OmniRoute proxying)."""

    DIRECT_API_KEY = "direct_api_key"
    NATIVE_CLI_OAUTH = "native_cli_oauth"
    LOCAL_LOOPBACK = "local_loopback"


class RouteOutcome(StrEnum):
    """Routing decision outcome for a framework workload."""

    ROUTED_PRIMARY = "ROUTED_PRIMARY"
    ROUTED_FAILOVER = "ROUTED_FAILOVER"
    LOCAL_INFRA = "LOCAL_INFRA"
    DEFERRED_NO_LIVE_POOL = "DEFERRED_NO_LIVE_POOL"


AsOfSource = Literal["wall_clock", "explicit_replay"]


# --- Clock, Exact Decimal, Timestamp & Hygiene Validation Helpers ----------------------------


def _utc_now_iso() -> str:
    """Return current wall-clock UTC timestamp in ISO-8601 Z format."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _coerce_finite_decimal(value: Any, *, field_name: str, allow_negative: bool = False) -> Decimal:
    if isinstance(value, (bool, float)):
        raise ValueError(
            f"{field_name} must be an exact Decimal, decimal string, or int; "
            f"got {type(value).__name__}"
        )
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{field_name} must not be empty")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} is not a valid Decimal: {value!r}") from exc
    else:
        raise ValueError(f"{field_name} must be Decimal-compatible, got {type(value).__name__}")
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if not allow_negative and dec < Decimal("0"):
        raise ValueError(f"{field_name} must be non-negative, got {dec}")
    return dec


def _coerce_pool_money_usd(value: Any, *, field_name: str) -> Decimal:
    """Coerce pool USD field with <= 2 decimal places and bounded magnitude."""
    dec = _coerce_finite_decimal(value, field_name=field_name)
    if dec > MAX_POOL_MONEY_USD:
        raise ValueError(f"{field_name} exceeds maximum allowed USD ({MAX_POOL_MONEY_USD}): {dec}")
    with localcontext(_DECIMAL_CTX):
        quantized = dec.quantize(Decimal("0.01"))
    if quantized != dec:
        raise ValueError(
            f"{field_name} must have at most 2 decimal places (whole cents), got {dec}"
        )
    return quantized


def _coerce_strict_int(value: Any, *, field_name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an int (not bool), got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}")
    return value


def _coerce_bounded_ttl_hours(value: Any, *, field_name: str) -> int:
    hours = _coerce_strict_int(value, field_name=field_name, minimum=1)
    if hours > MAX_ALLOWED_VERIFICATION_AGE_HOURS:
        raise PowerRouterError(
            f"{field_name} must be <= {MAX_ALLOWED_VERIFICATION_AGE_HOURS}h "
            f"(bounded freshness TTL), got {hours}"
        )
    return hours


def _coerce_strict_bool(value: Any, *, field_name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field_name} must be a strict bool, got {type(value).__name__}")
    return value


def _parse_utc_iso_timestamp(value: str, *, field_name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 UTC timestamp string")
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid ISO-8601 timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware UTC, got {value!r}")
    return parsed.astimezone(UTC)


def _validate_iso_date(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO date YYYY-MM-DD")
    cleaned = value.strip()
    _validate_no_secret_pattern(cleaned, field_name=field_name)
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be valid ISO date YYYY-MM-DD, got {value!r}") from exc
    if parsed.isoformat() != cleaned:
        raise ValueError(f"{field_name} must be canonical YYYY-MM-DD, got {value!r}")
    return cleaned


def _validate_no_secret_pattern(value: str | None, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    for pattern_name, pattern in _SECRET_LEAK_PATTERNS:
        if pattern.search(value):
            raise PowerRouterError(
                f"Potential raw secret rejected in {field_name} ({pattern_name}); "
                "never embed raw API keys or tokens in router configs or manifests."
            )
    return value


def _reject_control_or_whitespace(text: str, *, field_name: str) -> None:
    if any(ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in text):
        raise ForbiddenTransportError(
            f"{field_name} must not contain whitespace or control characters: {text!r}"
        )


def _format_usd(amount: Decimal, *, places: str = "0.01") -> str:
    with localcontext(_DECIMAL_CTX):
        return str(amount.quantize(Decimal(places)))


def _format_usd_down(amount: Decimal, *, places: str = "0.01") -> str:
    with localcontext(_DECIMAL_DOWN_CTX):
        return str(amount.quantize(Decimal(places)))


def _quantize_route_usd(amount: Decimal) -> Decimal:
    with localcontext(_DECIMAL_CTX):
        return amount.quantize(Decimal("0.00001"))


def _format_exact_decimal(amount: Decimal) -> str:
    return str(_quantize_route_usd(amount))


def verify_risk_kernel_on_disk(repo_root: Path | None = None) -> bool | None:
    """Verify `src/tier0_sota/risk.py` SHA-256 on disk fail-closed."""
    root = _REPO_ROOT if repo_root is None else repo_root
    pkg_dir = root / "src" / "tier0_sota"
    risk_file = root / IMMUTABLE_RISK_PATH
    if not risk_file.is_file():
        if pkg_dir.is_dir():
            raise PowerRouterError(
                f"Immutable risk kernel missing inside repository ({risk_file})."
            )
        return None
    digest = hashlib.sha256(risk_file.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, IMMUTABLE_RISK_SHA256):
        raise PowerRouterError(
            f"Immutable risk kernel tampered on disk ({risk_file}): "
            f"sha256={digest} != expected {IMMUTABLE_RISK_SHA256}"
        )
    return True


# --- Model Allowlist, Vendor Family, Transport, Thinking-Floor & Fable Guardrails ------------


def normalize_model_identifier(model: str) -> str:
    """Normalize a model string to its lowercase canonical leaf identifier."""
    if not isinstance(model, str):
        raise PowerRouterError(f"model must be a string, got {type(model).__name__}")
    raw = model.strip()
    if not raw or "\n" in raw or "\r" in raw:
        raise PowerRouterError("model must be a non-empty single-line string")
    if _LITELLM_RE.search(raw):
        raise ForbiddenTransportError(f"litellm transport/prefix is hard-blocked: {model!r}")
    stem = raw.lower()
    if "/" in stem:
        segments = [seg.strip() for seg in stem.split("/") if seg.strip()]
        if not segments:
            raise PowerRouterError(f"model contains no non-empty path segments: {model!r}")
        while len(segments) > 1 and segments[0] in (_KNOWN_VENDOR_PREFIXES | {"tunedmodels"}):
            segments.pop(0)
        matched = next(
            (
                seg
                for seg in segments
                if seg.startswith(_MODEL_FAMILY_STEM_PREFIXES) or seg in {"o1", "o3", "o4"}
            ),
            None,
        )
        stem = matched if matched is not None else segments[-1]
    if ":" in stem:
        prefix, rest = stem.split(":", 1)
        if prefix in _KNOWN_VENDOR_PREFIXES:
            stem = rest
    if ":" in stem:
        stem = stem.split(":", 1)[0]
    if "@" in stem:
        stem = stem.split("@", 1)[0]
    cleaned = stem.strip()
    if not cleaned:
        raise PowerRouterError(f"model normalized to empty identifier: {model!r}")
    return cleaned


def is_fable_model(model: str) -> bool:
    """Return True if the model refers to Claude Fable (any prefix/case/tag variant)."""
    canonical = normalize_model_identifier(model)
    return "fable" in canonical or "fable" in model.strip().lower()


def validate_no_legacy_model(model: str) -> str:
    """Hard-block retired/legacy model families deterministically (PYTHONHASHSEED-safe)."""
    canonical = normalize_model_identifier(model)
    raw_lower = model.strip().lower()
    ordered_candidates: list[str] = []
    for item in (raw_lower, canonical, *re.split(r"[/:@]", raw_lower)):
        seg = item.strip()
        if seg and seg not in ordered_candidates:
            ordered_candidates.append(seg)
    for cand in ordered_candidates:
        for family_label, pattern in _LEGACY_MODEL_PATTERNS:
            if pattern.search(cand):
                raise LegacyModelBlockedError(
                    f"Legacy model {model!r} blocked by zero-legacy policy ({family_label}). "
                    "Use verified SOTA frontier models only (gemini-4-*, gemini-embedding-2, "
                    "gpt-6.3-astra, claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5)."
                )
    return canonical


APPROVED_MODEL_VENDOR: Mapping[str, VendorFamily] = MappingProxyType(
    {
        "gemini-4-neon": VendorFamily.GOOGLE,
        "gemini-4-neon-xhigh": VendorFamily.GOOGLE,
        "gemini-4-hydrogen": VendorFamily.GOOGLE,
        "gemini-4-carbon": VendorFamily.GOOGLE,
        "gemini-embedding-2": VendorFamily.GOOGLE,
        "claude-opus-5-5": VendorFamily.ANTHROPIC,
        "claude-sonnet-5-5": VendorFamily.ANTHROPIC,
        "claude-haiku-5-5": VendorFamily.ANTHROPIC,
        "claude-fable-5-2": VendorFamily.ANTHROPIC,
        "gpt-6.3-astra": VendorFamily.OPENAI,
    }
)


def _require_exact_canonical_model_id(model: str) -> str:
    """Require exact canonical approved model ID (prevents gateway-prefix laundering)."""
    validate_no_legacy_model(model)
    if model not in APPROVED_MODEL_VENDOR:
        raise PowerRouterError(
            f"Model {model!r} must be an exact canonical ID in APPROVED_MODEL_VENDOR "
            "(gateway prefixes like openrouter/, bedrock/, vertex/ are forbidden)."
        )
    return model


def model_vendor_family(model: str) -> VendorFamily:
    """Derive the authoritative vendor family from a verified SOTA model; fail closed."""
    canonical = validate_no_legacy_model(model)
    vendor = APPROVED_MODEL_VENDOR.get(canonical)
    if vendor is None:
        raise PowerRouterError(
            f"Unapproved or unknown model {model!r} (canonical={canonical!r}); "
            "only verified SOTA frontier models in APPROVED_MODEL_VENDOR are permitted."
        )
    return vendor


def _validate_loopback_http_endpoint(endpoint: str) -> None:
    _reject_control_or_whitespace(endpoint, field_name="local_endpoint")
    _validate_no_secret_pattern(endpoint, field_name="local_endpoint")
    if _LITELLM_RE.search(endpoint):
        raise ForbiddenTransportError(f"litellm reference forbidden in endpoint: {endpoint!r}")
    if _OMNIROUTE_RE.search(endpoint):
        raise ForbiddenTransportError(f"OmniRoute proxy forbidden in endpoint: {endpoint!r}")
    parsed = urlsplit(endpoint)
    if parsed.scheme != "http":
        raise ForbiddenTransportError(
            f"Local infra endpoint must use http://127.0.0.1:<port>, got scheme {parsed.scheme!r}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ForbiddenTransportError(
            f"Local infra endpoint must not contain userinfo credentials: {endpoint!r}"
        )
    if parsed.hostname != LOOPBACK_HOST:
        raise ForbiddenTransportError(
            f"Local infra endpoint must bind strictly to {LOOPBACK_HOST}, "
            f"got hostname {parsed.hostname!r}"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ForbiddenTransportError(
            f"Local infra endpoint has invalid port: {endpoint!r}"
        ) from exc
    if port is None or port < 1 or port > 65_535:
        raise ForbiddenTransportError(
            f"Local infra endpoint requires an explicit valid port, got {endpoint!r}"
        )
    if port in FORBIDDEN_LOCAL_PORTS:
        raise ForbiddenTransportError(
            f"Local infra endpoint port {port} is forbidden (broker/OmniRoute isolation: "
            f"MAC_BROKER_PORTS=0)."
        )


def validate_transport_policy(
    *,
    transport: TransportMode | str,
    pool_kind: PoolKind | str,
    provider: VendorFamily | str | None = None,
    endpoint: str | None = None,
    omniroute_proxied: bool = False,
    command_template: str | None = None,
) -> TransportMode:
    """Enforce zero `litellm`, zero OmniRoute proxying, and strict endpoint isolation."""
    _coerce_strict_bool(omniroute_proxied, field_name="omniroute_proxied")
    if isinstance(transport, TransportMode):
        mode = transport
    elif isinstance(transport, str):
        raw_t = transport.strip()
        if _LITELLM_RE.search(raw_t):
            raise ForbiddenTransportError(f"litellm transport is hard-blocked: {transport!r}")
        if _OMNIROUTE_RE.search(raw_t):
            raise ForbiddenTransportError(f"OmniRoute transport is hard-blocked: {transport!r}")
        try:
            mode = TransportMode(raw_t)
        except ValueError as exc:
            raise ForbiddenTransportError(f"Unsupported transport mode: {transport!r}") from exc
    else:
        raise ForbiddenTransportError(f"Invalid transport type: {type(transport).__name__}")

    if isinstance(pool_kind, PoolKind):
        kind = pool_kind
    elif isinstance(pool_kind, str):
        try:
            kind = PoolKind(pool_kind.strip())
        except ValueError as exc:
            raise ForbiddenTransportError(f"Unsupported pool_kind: {pool_kind!r}") from exc
    else:
        raise ForbiddenTransportError(f"Invalid pool_kind type: {type(pool_kind).__name__}")

    if omniroute_proxied:
        raise ForbiddenTransportError(
            f"OmniRoute proxying is strictly forbidden for {kind.value} pools/seats."
        )

    if endpoint is not None:
        _reject_control_or_whitespace(endpoint, field_name="endpoint")

    for label, text in (("endpoint", endpoint), ("command_template", command_template)):
        if text is not None:
            _validate_no_secret_pattern(text, field_name=label)
            if _LITELLM_RE.search(text):
                raise ForbiddenTransportError(f"litellm reference forbidden in {label}: {text!r}")
            if _OMNIROUTE_RE.search(text):
                raise ForbiddenTransportError(f"OmniRoute proxy forbidden in {label}: {text!r}")

    if kind == PoolKind.BANKED_API:
        if mode != TransportMode.DIRECT_API_KEY:
            raise ForbiddenTransportError(
                f"Banked-API pools require direct_api_key transport, got {mode.value!r}"
            )
        if provider is None:
            raise ForbiddenTransportError("Banked-API transport policy requires explicit provider.")
        vendor = provider if isinstance(provider, VendorFamily) else VendorFamily(provider)
        expected_ep = DIRECT_VENDOR_ENDPOINTS[vendor.value]
        if endpoint is None or endpoint.rstrip("/") != expected_ep.rstrip("/"):
            raise ForbiddenTransportError(
                f"Banked-API pool for {vendor.value} must target exact direct endpoint "
                f"{expected_ep!r}, got {endpoint!r}"
            )
    elif kind in (PoolKind.SUBSCRIPTION_SEAT, PoolKind.PROMO_CREDIT_SEAT):
        if mode != TransportMode.NATIVE_CLI_OAUTH:
            raise ForbiddenTransportError(
                f"{kind.value} must use native_cli_oauth (never OmniRoute or raw API proxy), "
                f"got {mode.value!r}"
            )
        if endpoint is not None:
            raise ForbiddenTransportError(
                f"{kind.value} must not configure a custom HTTP endpoint (native CLI/OAuth only), "
                f"got {endpoint!r}"
            )
    elif kind == PoolKind.LOCAL_INFRA:
        if mode != TransportMode.LOCAL_LOOPBACK:
            raise ForbiddenTransportError(
                f"Local infra pools must use local_loopback transport, got {mode.value!r}"
            )
        if endpoint is not None:
            _validate_loopback_http_endpoint(endpoint)
    else:  # pragma: no cover
        raise ForbiddenTransportError(f"Unhandled pool_kind: {kind!r}")

    return mode


def required_gemini4_min_output_tokens(
    model: str,
    *,
    is_multi_symbol_synthesis: bool = False,
    is_batch: bool = False,
) -> int:
    """Return the Wave 35 mandatory minimum `max_output_tokens` floor for a Google model."""
    _coerce_strict_bool(is_multi_symbol_synthesis, field_name="is_multi_symbol_synthesis")
    _coerce_strict_bool(is_batch, field_name="is_batch")
    canonical = validate_no_legacy_model(model)
    raw_lower = model.strip().lower()

    if canonical == "gemini-embedding-2" and not raw_lower.startswith("tunedmodels/"):
        return 0

    is_gemini4_or_google_gen = (
        canonical.startswith("gemini-4-")
        or canonical == "gemini-4"
        or raw_lower.startswith("tunedmodels/")
        or (canonical.startswith("gemini-") and canonical != "gemini-embedding-2")
    )
    if not is_gemini4_or_google_gen:
        return 0

    return (
        GEMINI4_MULTI_SYMBOL_MIN_OUTPUT_TOKENS
        if (is_multi_symbol_synthesis or is_batch)
        else GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS
    )


def validate_gemini4_thinking_floor(
    model: str,
    *,
    max_output_tokens: int,
    is_multi_symbol_synthesis: bool = False,
    is_batch: bool = False,
    embedding_dimensions: int | None = None,
) -> int:
    """Validate Wave 35 Gemini-4 thinking-token output floor fail-closed (unconditional)."""
    out_tokens = _coerce_strict_int(max_output_tokens, field_name="max_output_tokens", minimum=0)
    canonical = validate_no_legacy_model(model)
    raw_lower = model.strip().lower()

    if canonical == "gemini-embedding-2" and not raw_lower.startswith("tunedmodels/"):
        if out_tokens != 0:
            raise ThinkingTokenFloorError(
                f"gemini-embedding-2 is a 3072-d embedding model and requires "
                f"max_output_tokens=0, got {out_tokens}"
            )
        if embedding_dimensions is None:
            raise ThinkingTokenFloorError(
                f"gemini-embedding-2 requires explicit embedding_dimensions="
                f"{GEMINI_EMBEDDING_2_DIMENSIONS}, got None"
            )
        dims = _coerce_strict_int(
            embedding_dimensions, field_name="embedding_dimensions", minimum=1
        )
        if dims != GEMINI_EMBEDDING_2_DIMENSIONS:
            raise ThinkingTokenFloorError(
                f"gemini-embedding-2 requires embedding_dimensions="
                f"{GEMINI_EMBEDDING_2_DIMENSIONS}, got {dims}"
            )
        return 0

    if embedding_dimensions is not None:
        raise ThinkingTokenFloorError(
            f"embedding_dimensions is only valid for gemini-embedding-2, not {model!r}"
        )

    floor = required_gemini4_min_output_tokens(
        model,
        is_multi_symbol_synthesis=is_multi_symbol_synthesis,
        is_batch=is_batch,
    )
    if floor > 0:
        if out_tokens < floor:
            mode_label = (
                "multi-symbol synthesis/batch"
                if (is_multi_symbol_synthesis or is_batch)
                else "single-case"
            )
            raise ThinkingTokenFloorError(
                f"Wave 35 Gemini-4 thinking-token floor violated for {model!r} ({mode_label}): "
                f"max_output_tokens={out_tokens} < required {floor}. Mandatory Gemini-4 "
                f"internal thoughts exhaust smaller caps with candidates_tokens=0."
            )
        if out_tokens > GEMINI4_MAX_OUTPUT_TOKENS_LIMIT:
            raise ThinkingTokenFloorError(
                f"max_output_tokens={out_tokens} exceeds Gemini-4 hard output limit "
                f"{GEMINI4_MAX_OUTPUT_TOKENS_LIMIT} for {model!r}"
            )
    return floor


def validate_fable_policy(
    model: str,
    *,
    fable_weekly_pct: Decimal | str | int,
    opus_weekly_pct: Decimal | str | int = Decimal("0.0"),
    is_automated_banked: bool = False,
) -> None:
    """Enforce Fable-only `<= 50%` weekly cap while keeping `claude-opus-5-5` independent."""
    _coerce_strict_bool(is_automated_banked, field_name="is_automated_banked")
    fable_pct = _coerce_finite_decimal(fable_weekly_pct, field_name="fable_weekly_pct")
    opus_pct = _coerce_finite_decimal(opus_weekly_pct, field_name="opus_weekly_pct")
    if fable_pct > Decimal("100"):
        raise FablePolicyViolationError(f"fable_weekly_pct must be <= 100, got {fable_pct}")
    if opus_pct > Decimal("100"):
        raise FablePolicyViolationError(f"opus_weekly_pct must be <= 100, got {opus_pct}")

    canonical = validate_no_legacy_model(model)

    if is_fable_model(canonical):
        if is_automated_banked:
            raise FablePolicyViolationError(
                f"{model!r} is strictly forbidden on automated/banked lanes (0% Fable policy)."
            )
        if fable_pct >= FABLE_WEEKLY_HARD_CAP_PCT:
            raise FablePolicyViolationError(
                f"{model!r} blocked by Fable-only <=50% weekly cap: "
                f"fable_weekly_pct={fable_pct}% >= {FABLE_WEEKLY_HARD_CAP_PCT}%."
            )
        return

    if canonical == "claude-opus-5-5" and opus_pct >= Decimal("100"):
        raise FablePolicyViolationError(
            f"claude-opus-5-5 own weekly budget exhausted: opus_weekly_pct={opus_pct}% >= 100%."
        )


# --- Exact Decimal Pricing Table (Immutable, Aligned with `evals/decimal_meter.py`) ----------


class TokenPricingProfile(BaseModel):
    """Exact Decimal per-1M token pricing profile (no floats, fixed Decimal context)."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    input_usd_per_1m: Decimal
    output_usd_per_1m: Decimal

    @field_validator("input_usd_per_1m", "output_usd_per_1m", mode="before")
    @classmethod
    def _v_decimal(cls, value: Any) -> Decimal:
        return _coerce_finite_decimal(value, field_name="usd_per_1m")

    def estimate_call_usd(self, *, input_tokens: int, max_output_tokens: int) -> Decimal:
        inp = _coerce_strict_int(input_tokens, field_name="input_tokens", minimum=0)
        out = _coerce_strict_int(max_output_tokens, field_name="max_output_tokens", minimum=0)
        with localcontext(_DECIMAL_CTX):
            return (
                Decimal(inp) * self.input_usd_per_1m + Decimal(out) * self.output_usd_per_1m
            ) / _ONE_MILLION


SOTA_MODEL_PRICING: Mapping[str, TokenPricingProfile] = MappingProxyType(
    {
        "gemini-4-neon": TokenPricingProfile(
            input_usd_per_1m=Decimal("3.00"),
            output_usd_per_1m=Decimal("15.00"),
        ),
        "gemini-4-neon-xhigh": TokenPricingProfile(
            input_usd_per_1m=Decimal("3.00"),
            output_usd_per_1m=Decimal("15.00"),
        ),
        "gemini-4-hydrogen": TokenPricingProfile(
            input_usd_per_1m=Decimal("1.50"),
            output_usd_per_1m=Decimal("7.50"),
        ),
        "gemini-4-carbon": TokenPricingProfile(
            input_usd_per_1m=Decimal("0.50"),
            output_usd_per_1m=Decimal("2.50"),
        ),
        "gemini-embedding-2": TokenPricingProfile(
            input_usd_per_1m=Decimal("0.15"),
            output_usd_per_1m=Decimal("0.00"),
        ),
        "claude-opus-5-5": TokenPricingProfile(
            input_usd_per_1m=Decimal("4.00"),
            output_usd_per_1m=Decimal("20.00"),
        ),
        "claude-sonnet-5-5": TokenPricingProfile(
            input_usd_per_1m=Decimal("2.00"),
            output_usd_per_1m=Decimal("10.00"),
        ),
        "claude-haiku-5-5": TokenPricingProfile(
            input_usd_per_1m=Decimal("0.10"),
            output_usd_per_1m=Decimal("0.50"),
        ),
        "gpt-6.3-astra": TokenPricingProfile(
            input_usd_per_1m=Decimal("5.00"),
            output_usd_per_1m=Decimal("30.00"),
        ),
    }
)


def resolve_sota_pricing(model: str) -> TokenPricingProfile:
    """Resolve exact Decimal pricing for a verified SOTA model; fail closed on unknown/legacy."""
    canonical = validate_no_legacy_model(model)
    profile = SOTA_MODEL_PRICING.get(canonical)
    if profile is None:
        raise PowerRouterError(f"Unknown or unapproved SOTA model pricing for {model!r}")
    return profile


# --- Core Pydantic Models (All `revalidate_instances="always"`) ------------------------------


class SafetyCustodyLocks(BaseModel):
    """Non-negotiable custody and fail-closed safety locks (immutable, fail-closed)."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False
    mac_broker_ports: Literal[0] = 0
    credits_only_fail_closed: Literal[True] = True
    card_fallback_usd: Decimal = CARD_FALLBACK_USD
    loopback_host: Literal["127.0.0.1"] = "127.0.0.1"
    immutable_risk_path: str = IMMUTABLE_RISK_PATH
    pinned_risk_sha256: str = IMMUTABLE_RISK_SHA256

    @field_validator(
        "paper_only",
        "live_execution_enabled",
        "order_eligible",
        "credits_only_fail_closed",
        mode="before",
    )
    @classmethod
    def _v_strict_bool(cls, value: Any) -> bool:
        return _coerce_strict_bool(value, field_name="safety_lock_bool")

    @field_validator("mac_broker_ports", mode="before")
    @classmethod
    def _v_broker_ports(cls, value: Any) -> int:
        return _coerce_strict_int(value, field_name="mac_broker_ports", minimum=0)

    @field_validator("card_fallback_usd", mode="before")
    @classmethod
    def _v_zero_card(cls, value: Any) -> Decimal:
        dec = _coerce_pool_money_usd(value, field_name="card_fallback_usd")
        if dec != Decimal("0.00"):
            raise ValueError(f"card_fallback_usd must be strictly 0.00 ($0 card spend), got {dec}")
        return Decimal("0.00")

    @model_validator(mode="after")
    def _v_risk_kernel(self) -> SafetyCustodyLocks:
        if self.immutable_risk_path != IMMUTABLE_RISK_PATH:
            raise ValueError(
                f"immutable_risk_path must be {IMMUTABLE_RISK_PATH!r}, "
                f"got {self.immutable_risk_path!r}"
            )
        if self.pinned_risk_sha256 != IMMUTABLE_RISK_SHA256:
            raise ValueError("pinned_risk_sha256 mismatch against pinned risk.py hash")
        return self


class PoolSpec(BaseModel):
    """One verified banked-API credit pool, native subscription seat, or promo credit seat."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    pool_id: str = Field(min_length=2, max_length=64)
    provider: VendorFamily
    pool_kind: PoolKind
    status: PoolStatus
    transport: TransportMode
    omniroute_proxied: bool = False
    endpoint: str | None = None
    fnox_profile: str | None = None
    env_var_name: str | None = None
    seat_label: str | None = None
    cli_profile_prefix: str | None = None
    supported_models: tuple[str, ...] = Field(min_length=1)

    # Credit & cap accounting (2-dp whole cents, bounded magnitude; None = N/A, never 0=unlimited)
    credit_balance_usd: Decimal = Decimal("0.00")
    nominal_catalog_credit_usd: Decimal = Decimal("0.00")
    safety_floor_usd: Decimal = Decimal("0.00")
    monthly_cap_usd: Decimal | None = None
    recorded_month_spend_usd: Decimal = Decimal("0.00")
    daily_cap_usd: Decimal | None = None
    recorded_day_spend_usd: Decimal = Decimal("0.00")
    weekly_promo_cap_usd: Decimal | None = None
    card_fallback_usd: Decimal = CARD_FALLBACK_USD

    # Subscription seat quota telemetry (native CLI/OAuth seats)
    weekly_used_pct: Decimal = Decimal("0.0")
    weekly_cap_pct: Decimal = Decimal("100.0")
    five_hour_used_pct: Decimal = Decimal("0.0")
    fable_independent: bool = True
    separate_from_subscription_caps: bool = False

    last_verified_http_status: int | None = None
    verified_at_utc: str | None = None
    provisioning_action: str | None = None
    notes: str = ""

    @field_validator("pool_id")
    @classmethod
    def _v_pool_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _POOL_ID_RE.match(cleaned):
            raise ValueError(f"pool_id must match ^[A-Z0-9][A-Z0-9_-]{{1,63}}$, got {value!r}")
        return cleaned

    @field_validator("fnox_profile")
    @classmethod
    def _v_fnox_profile(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not _FNOX_PROFILE_RE.match(cleaned):
            raise ValueError(f"fnox_profile must match ^[a-z][a-z0-9_]{{0,31}}$, got {value!r}")
        return cleaned

    @field_validator("cli_profile_prefix")
    @classmethod
    def _v_cli_profile_prefix(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        _validate_no_secret_pattern(cleaned, field_name="cli_profile_prefix")
        if not _CLI_PROFILE_PREFIX_RE.match(cleaned):
            raise ValueError(
                f"cli_profile_prefix must be a safe ENV_NAME=value assignment, got {value!r}"
            )
        return cleaned

    @field_validator("seat_label", "provisioning_action", "notes")
    @classmethod
    def _v_free_text_no_secret(cls, value: str | None) -> str | None:
        return _validate_no_secret_pattern(value, field_name="pool_metadata_text")

    @field_validator("verified_at_utc")
    @classmethod
    def _v_verified_at(cls, value: str | None) -> str | None:
        if value is None:
            return None
        _parse_utc_iso_timestamp(value, field_name="verified_at_utc")
        return value.strip()

    @field_validator(
        "credit_balance_usd",
        "nominal_catalog_credit_usd",
        "safety_floor_usd",
        "recorded_month_spend_usd",
        "recorded_day_spend_usd",
        "card_fallback_usd",
        mode="before",
    )
    @classmethod
    def _v_money(cls, value: Any) -> Decimal:
        return _coerce_pool_money_usd(value, field_name="pool_money_usd")

    @field_validator("monthly_cap_usd", "daily_cap_usd", "weekly_promo_cap_usd", mode="before")
    @classmethod
    def _v_opt_money(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return _coerce_pool_money_usd(value, field_name="pool_cap_usd")

    @field_validator("weekly_used_pct", "weekly_cap_pct", "five_hour_used_pct", mode="before")
    @classmethod
    def _v_pct(cls, value: Any) -> Decimal:
        return _coerce_finite_decimal(value, field_name="seat_pct")

    @field_validator(
        "omniroute_proxied",
        "fable_independent",
        "separate_from_subscription_caps",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, value: Any) -> bool:
        return _coerce_strict_bool(value, field_name="pool_bool_field")

    @field_validator("last_verified_http_status", mode="before")
    @classmethod
    def _v_http_status(cls, value: Any) -> int | None:
        if value is None:
            return None
        code = _coerce_strict_int(value, field_name="last_verified_http_status", minimum=100)
        if code > 599:
            raise ValueError(f"last_verified_http_status must be in [100, 599], got {code}")
        return code

    @field_validator("env_var_name")
    @classmethod
    def _v_env_var_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not _ENV_VAR_NAME_RE.match(cleaned):
            raise ValueError(
                f"env_var_name must be a symbolic environment variable name (never a raw key), "
                f"got {value!r}"
            )
        return cleaned

    @field_validator("supported_models")
    @classmethod
    def _v_supported_models(cls, models: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_require_exact_canonical_model_id(m) for m in models)

    @model_validator(mode="after")
    def _v_pool_invariants(self) -> PoolSpec:
        if self.card_fallback_usd != Decimal("0.00"):
            raise CreditsCeilingExceededError(
                f"Pool {self.pool_id} must enforce $0.00 card_fallback_usd, "
                f"got {self.card_fallback_usd}"
            )

        validate_transport_policy(
            transport=self.transport,
            pool_kind=self.pool_kind,
            provider=self.provider,
            endpoint=self.endpoint,
            omniroute_proxied=self.omniroute_proxied,
        )

        for model in self.supported_models:
            actual_vendor = model_vendor_family(model)
            if actual_vendor != self.provider:
                raise PowerRouterError(
                    f"Pool {self.pool_id} provider={self.provider.value} cannot host "
                    f"{actual_vendor.value} model {model!r} (prevents family spoofing)."
                )

        if self.weekly_used_pct > Decimal("100") or self.weekly_cap_pct > Decimal("100"):
            raise ValueError(
                f"Pool {self.pool_id} weekly percentages must be in [0, 100], "
                f"got used={self.weekly_used_pct}, cap={self.weekly_cap_pct}"
            )
        if self.five_hour_used_pct > Decimal("100"):
            raise ValueError(
                f"Pool {self.pool_id} five_hour_used_pct must be in [0, 100], "
                f"got {self.five_hour_used_pct}"
            )

        has_fable = any(is_fable_model(m) for m in self.supported_models)
        has_non_fable = any(not is_fable_model(m) for m in self.supported_models)
        if has_fable and has_non_fable:
            raise FablePolicyViolationError(
                f"Pool {self.pool_id} cannot mix Fable and non-Fable models on the same seat "
                "(Opus 5.5 must stay strictly independent of Fable's <=50% weekly cap)."
            )

        if self.status == PoolStatus.LIVE_VERIFIED and self.verified_at_utc is None:
            raise PowerRouterError(
                f"Pool {self.pool_id} cannot be LIVE_VERIFIED without verified_at_utc."
            )

        if self.cli_profile_prefix is not None:
            match = _CLI_PROFILE_PREFIX_RE.match(self.cli_profile_prefix)
            allowed_vars = ALLOWED_CLI_PREFIX_VARS_BY_VENDOR[self.provider.value]
            if match is None or match.group(1) not in allowed_vars:
                raise ForbiddenTransportError(
                    f"Pool {self.pool_id} cli_profile_prefix {self.cli_profile_prefix!r} "
                    f"must use an allowlisted {self.provider.value} var ({sorted(allowed_vars)})."
                )

        if self.pool_kind == PoolKind.BANKED_API:
            if not self.env_var_name or not self.fnox_profile:
                raise PowerRouterError(
                    f"Banked-API pool {self.pool_id} requires explicit env_var_name and "
                    "fnox_profile."
                )
            if self.safety_floor_usd < DEFAULT_POOL_SAFETY_FLOOR_USD:
                raise CreditsCeilingExceededError(
                    f"Banked-API pool {self.pool_id} requires safety_floor_usd >= "
                    f"${DEFAULT_POOL_SAFETY_FLOOR_USD}, got ${self.safety_floor_usd}"
                )
            if self.monthly_cap_usd is None or self.monthly_cap_usd <= Decimal("0.00"):
                raise CreditsCeilingExceededError(
                    f"Banked-API pool {self.pool_id} requires explicit monthly_cap_usd > $0.00 "
                    "(zero never means unlimited)."
                )
            if self.daily_cap_usd is None or self.daily_cap_usd <= Decimal("0.00"):
                raise CreditsCeilingExceededError(
                    f"Banked-API pool {self.pool_id} requires explicit daily_cap_usd > $0.00 "
                    "(zero never means unlimited)."
                )
            if self.status == PoolStatus.LIVE_VERIFIED and self.last_verified_http_status != 200:
                raise PowerRouterError(
                    f"Banked-API pool {self.pool_id} cannot be LIVE_VERIFIED without "
                    f"last_verified_http_status=200 (got {self.last_verified_http_status})"
                )
            if has_fable:
                raise FablePolicyViolationError(
                    f"Banked-API pool {self.pool_id} cannot expose Fable models (0% Fable policy)."
                )

        if self.pool_kind in (PoolKind.SUBSCRIPTION_SEAT, PoolKind.PROMO_CREDIT_SEAT):
            if not self.seat_label or not self.seat_label.strip():
                raise PowerRouterError(f"Seat {self.pool_id} requires explicit seat_label.")
            if not self.cli_profile_prefix:
                raise PowerRouterError(
                    f"Seat {self.pool_id} requires explicit allowlisted cli_profile_prefix "
                    "to bind CLI hints to a unique account."
                )

        if self.pool_kind == PoolKind.PROMO_CREDIT_SEAT:
            if has_fable:
                raise FablePolicyViolationError(
                    f"Promo credit pool {self.pool_id} keeps 0% Fable policy."
                )
            if self.safety_floor_usd < DEFAULT_POOL_SAFETY_FLOOR_USD:
                raise CreditsCeilingExceededError(
                    f"Promo credit seat {self.pool_id} requires safety_floor_usd >= "
                    f"${DEFAULT_POOL_SAFETY_FLOOR_USD}, got ${self.safety_floor_usd}"
                )
            if self.weekly_promo_cap_usd is None or self.weekly_promo_cap_usd <= Decimal("0.00"):
                raise CreditsCeilingExceededError(
                    f"Promo seat {self.pool_id} requires explicit weekly_promo_cap_usd > $0.00."
                )
            if self.daily_cap_usd is None or self.daily_cap_usd <= Decimal("0.00"):
                raise CreditsCeilingExceededError(
                    f"Promo seat {self.pool_id} requires explicit daily_cap_usd > $0.00."
                )

        if self.pool_kind == PoolKind.SUBSCRIPTION_SEAT:
            if has_fable:
                if self.weekly_cap_pct > FABLE_WEEKLY_HARD_CAP_PCT:
                    raise FablePolicyViolationError(
                        f"Fable seat {self.pool_id} weekly_cap_pct={self.weekly_cap_pct}% exceeds "
                        f"hard Fable-only cap {FABLE_WEEKLY_HARD_CAP_PCT}%."
                    )
                if self.fable_independent:
                    raise FablePolicyViolationError(
                        f"Fable seat {self.pool_id} must set fable_independent=False."
                    )
            elif self.provider == VendorFamily.ANTHROPIC and not self.fable_independent:
                raise FablePolicyViolationError(
                    f"Non-Fable Anthropic seat {self.pool_id} must set fable_independent=True."
                )

        return self

    def is_verification_fresh(
        self,
        *,
        as_of_utc: str,
        max_age_hours: int = DEFAULT_MAX_VERIFICATION_AGE_HOURS,
    ) -> bool:
        """Return True iff `verified_at_utc` exists and is within `[as_of - max_age, as_of]`."""
        age_limit = _coerce_bounded_ttl_hours(max_age_hours, field_name="max_age_hours")
        if self.verified_at_utc is None:
            return False
        verified_dt = _parse_utc_iso_timestamp(self.verified_at_utc, field_name="verified_at_utc")
        as_of_dt = _parse_utc_iso_timestamp(as_of_utc, field_name="as_of_utc")
        if verified_dt > as_of_dt + timedelta(minutes=5):
            return False
        return (as_of_dt - verified_dt) <= timedelta(hours=age_limit)

    @property
    def credit_above_floor_usd(self) -> Decimal:
        """Credit strictly above the safety floor (`max(0, credit_balance - safety_floor)`)."""
        with localcontext(_DECIMAL_CTX):
            diff = self.credit_balance_usd - self.safety_floor_usd
            return diff if diff > Decimal("0.00") else Decimal("0.00")

    @property
    def monthly_cap_headroom_usd(self) -> Decimal:
        """Remaining monthly cap headroom (`max(0, monthly_cap - recorded_month_spend)`)."""
        with localcontext(_DECIMAL_CTX):
            if self.monthly_cap_usd is None:
                return Decimal("0.00")
            diff = self.monthly_cap_usd - self.recorded_month_spend_usd
            return diff if diff > Decimal("0.00") else Decimal("0.00")

    @property
    def effective_usable_credit_usd(self) -> Decimal:
        """Credits-only usable headroom for LIVE_VERIFIED credit-backed pools ($0 otherwise)."""
        if self.status != PoolStatus.LIVE_VERIFIED or self.card_fallback_usd != Decimal("0.00"):
            return Decimal("0.00")
        with localcontext(_DECIMAL_CTX):
            if self.pool_kind == PoolKind.BANKED_API:
                if (
                    self.last_verified_http_status != 200
                    or self.safety_floor_usd < DEFAULT_POOL_SAFETY_FLOOR_USD
                    or self.monthly_cap_usd is None
                    or self.daily_cap_usd is None
                ):
                    return Decimal("0.00")
                return min(self.credit_above_floor_usd, self.monthly_cap_headroom_usd)
            if self.pool_kind == PoolKind.PROMO_CREDIT_SEAT:
                if (
                    self.safety_floor_usd < DEFAULT_POOL_SAFETY_FLOOR_USD
                    or self.weekly_promo_cap_usd is None
                    or self.daily_cap_usd is None
                ):
                    return Decimal("0.00")
                return min(self.credit_above_floor_usd, self.weekly_promo_cap_usd)
            return Decimal("0.00")

    def is_live_eligible_at(
        self,
        *,
        as_of_utc: str,
        max_age_hours: int = DEFAULT_MAX_VERIFICATION_AGE_HOURS,
    ) -> bool:
        """Return True iff the pool/seat is fresh, LIVE_VERIFIED, and has usable budget/quota."""
        if self.status != PoolStatus.LIVE_VERIFIED:
            return False
        if self.card_fallback_usd != Decimal("0.00") or self.omniroute_proxied:
            return False
        if not self.is_verification_fresh(as_of_utc=as_of_utc, max_age_hours=max_age_hours):
            return False
        if self.pool_kind == PoolKind.BANKED_API:
            return (
                self.last_verified_http_status == 200
                and self.safety_floor_usd >= DEFAULT_POOL_SAFETY_FLOOR_USD
                and self.effective_usable_credit_usd > Decimal("0.00")
                and self.daily_cap_usd is not None
                and self.recorded_day_spend_usd < self.daily_cap_usd
            )
        if self.pool_kind == PoolKind.PROMO_CREDIT_SEAT:
            return (
                self.safety_floor_usd >= DEFAULT_POOL_SAFETY_FLOOR_USD
                and self.effective_usable_credit_usd > Decimal("0.00")
                and self.daily_cap_usd is not None
                and self.recorded_day_spend_usd < self.daily_cap_usd
            )
        if self.pool_kind == PoolKind.SUBSCRIPTION_SEAT:
            if self.five_hour_used_pct >= Decimal("100.0"):
                return False
            if any(is_fable_model(m) for m in self.supported_models):
                return self.weekly_used_pct < min(self.weekly_cap_pct, FABLE_WEEKLY_HARD_CAP_PCT)
            return self.weekly_used_pct < self.weekly_cap_pct
        return True

    @property
    def is_live_eligible(self) -> bool:
        """Live eligibility evaluated against current wall-clock UTC time."""
        return self.is_live_eligible_at(as_of_utc=_utc_now_iso())

    def supports_model(self, model: str) -> bool:
        canonical = validate_no_legacy_model(model)
        return canonical in self.supported_models


class PoolRegistry(BaseModel):
    """Complete multi-pool & native-seat registry with strict credits-only locks & TTL."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    snapshot_date_utc: str = DEFAULT_SNAPSHOT_DATE_UTC
    as_of_utc: str = Field(default_factory=_utc_now_iso)
    as_of_source: AsOfSource = "wall_clock"
    max_verification_age_hours: int = DEFAULT_MAX_VERIFICATION_AGE_HOURS
    safety_locks: SafetyCustodyLocks = Field(default_factory=SafetyCustodyLocks)
    pools: tuple[PoolSpec, ...] = Field(min_length=1)

    @field_validator("snapshot_date_utc")
    @classmethod
    def _v_snapshot_date(cls, value: str) -> str:
        return _validate_iso_date(value, field_name="snapshot_date_utc")

    @field_validator("as_of_utc")
    @classmethod
    def _v_as_of(cls, value: str) -> str:
        _parse_utc_iso_timestamp(value, field_name="as_of_utc")
        return value.strip()

    @field_validator("max_verification_age_hours", mode="before")
    @classmethod
    def _v_max_age(cls, value: Any) -> int:
        return _coerce_bounded_ttl_hours(value, field_name="max_verification_age_hours")

    @model_validator(mode="after")
    def _v_unique_identities(self) -> PoolRegistry:
        seen_ids: set[str] = set()
        seen_env_vars: set[str] = set()
        seen_seats: set[tuple[VendorFamily, str]] = set()
        seen_cli_prefixes: set[str] = set()
        for pool in self.pools:
            if pool.pool_id in seen_ids:
                raise ValueError(f"Duplicate pool_id in registry: {pool.pool_id!r}")
            seen_ids.add(pool.pool_id)

            if pool.pool_kind == PoolKind.BANKED_API and pool.env_var_name is not None:
                if pool.env_var_name in seen_env_vars:
                    raise PowerRouterError(
                        f"Duplicate banked-API env_var_name {pool.env_var_name!r} on pool "
                        f"{pool.pool_id!r} (prevents double-allocating the same API credential)."
                    )
                seen_env_vars.add(pool.env_var_name)

            if pool.pool_kind in (PoolKind.SUBSCRIPTION_SEAT, PoolKind.PROMO_CREDIT_SEAT):
                if pool.seat_label is not None:
                    seat_key = (pool.provider, pool.seat_label.strip().lower())
                    if seat_key in seen_seats:
                        raise PowerRouterError(
                            f"Duplicate seat identity ({pool.provider.value}, "
                            f"{pool.seat_label!r}) on pool {pool.pool_id!r}."
                        )
                    seen_seats.add(seat_key)
                if pool.cli_profile_prefix is not None:
                    norm_prefix = pool.cli_profile_prefix.strip().lower()
                    if norm_prefix in seen_cli_prefixes:
                        raise PowerRouterError(
                            f"Duplicate cli_profile_prefix {pool.cli_profile_prefix!r} on pool "
                            f"{pool.pool_id!r} (prevents account-binding collision)."
                        )
                    seen_cli_prefixes.add(norm_prefix)
        return self

    def effective_as_of_utc(self) -> str:
        """Wall-clock registries evaluate live now; explicit replay registries use pinned as_of."""
        return self.as_of_utc if self.as_of_source == "explicit_replay" else _utc_now_iso()

    def by_id(self) -> dict[str, PoolSpec]:
        return {pool.pool_id: pool for pool in self.pools}

    def get(self, pool_id: str) -> PoolSpec:
        lookup = self.by_id()
        if pool_id not in lookup:
            raise PowerRouterError(f"Unknown pool_id: {pool_id!r}")
        return lookup[pool_id]

    def is_pool_live(self, pool: PoolSpec, *, as_of_utc: str | None = None) -> bool:
        verified_pool = _rehydrate_pool(pool)
        ts = as_of_utc if as_of_utc is not None else self.effective_as_of_utc()
        return verified_pool.is_live_eligible_at(
            as_of_utc=ts,
            max_age_hours=self.max_verification_age_hours,
        )

    def live_banked_pools(
        self,
        *,
        provider: VendorFamily | None = None,
        as_of_utc: str | None = None,
    ) -> tuple[PoolSpec, ...]:
        verified_reg = _rehydrate_registry(self)
        ts = as_of_utc if as_of_utc is not None else verified_reg.effective_as_of_utc()
        return tuple(
            pool
            for pool in verified_reg.pools
            if pool.pool_kind == PoolKind.BANKED_API
            and verified_reg.is_pool_live(pool, as_of_utc=ts)
            and (provider is None or pool.provider == provider)
        )

    def fable_weekly_pct(self) -> Decimal:
        """Return max Fable weekly utilization across all Fable seats (100% fail-closed if none)."""
        fable_pcts = [
            pool.weekly_used_pct
            for pool in self.pools
            if any(is_fable_model(m) for m in pool.supported_models)
        ]
        if not fable_pcts:
            return Decimal("100.0")
        return max(fable_pcts)


class FrameworkWorkloadSpec(BaseModel):
    """Routing specification for one SOTA upstream framework workload (banked or local infra)."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    workload_id: str = Field(min_length=3, max_length=96)
    framework: str
    framework_version_pin: str = Field(min_length=1, max_length=96)
    repo_entrypoint: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=5, max_length=400)
    pool_kind: PoolKind
    transport: TransportMode
    provider: VendorFamily | None = None
    model: str | None = None
    preferred_pool_id: str | None = None
    failover_pool_ids: tuple[str, ...] = ()
    allow_dynamic_failover: bool = True
    local_endpoint: str | None = None

    estimated_input_tokens: int = 0
    max_output_tokens: int = 0
    runs_per_day: int = 0
    is_multi_symbol_synthesis: bool = False
    is_batch: bool = False
    embedding_dimensions: int | None = None
    max_retries: Literal[0] = 0
    off_hot_path: Literal[True] = True
    is_cross_family_mirror: bool = False
    guardrail_notes: str = ""

    @field_validator("framework")
    @classmethod
    def _v_framework(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in CANONICAL_SOTA_FRAMEWORKS:
            raise ValueError(
                f"Unknown SOTA framework {value!r}; expected one of {CANONICAL_SOTA_FRAMEWORKS}"
            )
        return cleaned

    @field_validator("framework_version_pin")
    @classmethod
    def _v_version_pin(cls, value: str) -> str:
        cleaned = value.strip()
        _validate_no_secret_pattern(cleaned, field_name="framework_version_pin")
        if cleaned in ALLOWED_CONTRACT_VERSION_PINS or _VERSION_PIN_RE.match(cleaned):
            return cleaned
        raise ValueError(
            "framework_version_pin must match `pkg==X.Y.Z` or an approved contract tag, "
            f"got {value!r}"
        )

    @field_validator("repo_entrypoint")
    @classmethod
    def _v_repo_entrypoint(cls, value: str) -> str:
        cleaned = value.strip()
        _validate_no_secret_pattern(cleaned, field_name="repo_entrypoint")
        if (
            not _REPO_ENTRYPOINT_RE.match(cleaned)
            or ".." in cleaned.split("/")
            or cleaned.startswith("/")
        ):
            raise ValueError(
                f"repo_entrypoint must be a safe repo-relative path without '..', got {value!r}"
            )
        return cleaned

    @field_validator("workload_id", "description", "guardrail_notes")
    @classmethod
    def _v_text_no_secret(cls, value: str) -> str:
        checked = _validate_no_secret_pattern(value, field_name="workload_text")
        return checked if checked is not None else ""

    @field_validator("preferred_pool_id")
    @classmethod
    def _v_preferred_pool_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        _validate_no_secret_pattern(cleaned, field_name="preferred_pool_id")
        if not _POOL_ID_RE.match(cleaned):
            raise ValueError(
                f"preferred_pool_id must match ^[A-Z0-9][A-Z0-9_-]{{1,63}}$, got {value!r}"
            )
        return cleaned

    @field_validator("failover_pool_ids")
    @classmethod
    def _v_failover_pool_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned_list: list[str] = []
        for pid in value:
            cleaned = pid.strip()
            _validate_no_secret_pattern(cleaned, field_name="failover_pool_ids")
            if not _POOL_ID_RE.match(cleaned):
                raise ValueError(
                    f"failover_pool_id must match ^[A-Z0-9][A-Z0-9_-]{{1,63}}$, got {pid!r}"
                )
            cleaned_list.append(cleaned)
        return tuple(cleaned_list)

    @field_validator("estimated_input_tokens", "max_output_tokens", "runs_per_day", mode="before")
    @classmethod
    def _v_non_neg_int(cls, value: Any) -> int:
        return _coerce_strict_int(value, field_name="workload_token_or_run_int", minimum=0)

    @field_validator("max_retries", mode="before")
    @classmethod
    def _v_zero_retries(cls, value: Any) -> int:
        val = _coerce_strict_int(value, field_name="max_retries", minimum=0)
        if val != 0:
            raise ValueError(f"max_retries must be strictly 0 for fail-closed metering, got {val}")
        return val

    @field_validator(
        "is_multi_symbol_synthesis",
        "is_batch",
        "off_hot_path",
        "is_cross_family_mirror",
        "allow_dynamic_failover",
        mode="before",
    )
    @classmethod
    def _v_strict_bool(cls, value: Any) -> bool:
        return _coerce_strict_bool(value, field_name="workload_bool")

    @model_validator(mode="after")
    def _v_workload_guardrails(self) -> FrameworkWorkloadSpec:
        if self.pool_kind in (PoolKind.SUBSCRIPTION_SEAT, PoolKind.PROMO_CREDIT_SEAT):
            raise ForbiddenTransportError(
                f"Automated framework workload {self.workload_id!r} cannot target "
                f"{self.pool_kind.value}; use BANKED_API or LOCAL_INFRA only."
            )

        if self.pool_kind == PoolKind.LOCAL_INFRA:
            validate_transport_policy(
                transport=self.transport,
                pool_kind=self.pool_kind,
                endpoint=self.local_endpoint,
            )
            if (
                self.provider is not None
                or self.model is not None
                or self.preferred_pool_id is not None
                or self.failover_pool_ids != ()
                or self.embedding_dimensions is not None
                or self.is_batch
                or self.is_multi_symbol_synthesis
            ):
                raise ValueError(
                    f"Local infra workload {self.workload_id!r} must leave provider, model, "
                    "pool IDs, embedding_dimensions, is_batch, and is_multi_symbol_synthesis unset."
                )
            if self.estimated_input_tokens != 0 or self.max_output_tokens != 0:
                raise ValueError(
                    f"Local infra workload {self.workload_id} must have 0 token spend."
                )
            return self

        if self.local_endpoint is not None:
            raise ForbiddenTransportError(
                f"Banked-API workload {self.workload_id!r} must not set local_endpoint."
            )
        if self.provider is None or self.model is None:
            raise ValueError(
                f"LLM workload {self.workload_id} requires explicit provider and model."
            )
        if self.preferred_pool_id is None:
            raise ValueError(
                f"LLM workload {self.workload_id} requires explicit preferred_pool_id."
            )
        if self.runs_per_day < 1:
            raise ValueError(
                f"Banked-API workload {self.workload_id!r} requires runs_per_day >= 1, "
                f"got {self.runs_per_day}"
            )

        validate_transport_policy(
            transport=self.transport,
            pool_kind=self.pool_kind,
            provider=self.provider,
            endpoint=DIRECT_VENDOR_ENDPOINTS[self.provider.value],
        )

        canonical = _require_exact_canonical_model_id(self.model)
        if is_fable_model(canonical):
            raise FablePolicyViolationError(
                f"Automated/banked workload {self.workload_id} cannot use Fable ({self.model!r})."
            )
        actual_vendor = model_vendor_family(canonical)
        if actual_vendor != self.provider:
            raise PowerRouterError(
                f"Workload {self.workload_id!r} declared provider={self.provider.value} "
                f"but model {self.model!r} belongs to {actual_vendor.value}."
            )
        resolve_sota_pricing(canonical)

        if canonical != "gemini-embedding-2" and self.max_output_tokens < 1:
            raise ValueError(
                f"Generative LLM workload {self.workload_id!r} ({canonical}) requires "
                f"max_output_tokens >= 1, got {self.max_output_tokens}"
            )

        validate_gemini4_thinking_floor(
            canonical,
            max_output_tokens=self.max_output_tokens,
            is_multi_symbol_synthesis=self.is_multi_symbol_synthesis,
            is_batch=self.is_batch,
            embedding_dimensions=self.embedding_dimensions,
        )
        return self

    def projected_per_run_usd(self) -> Decimal:
        if self.pool_kind == PoolKind.LOCAL_INFRA or self.model is None:
            return Decimal("0.00000")
        pricing = resolve_sota_pricing(self.model)
        return pricing.estimate_call_usd(
            input_tokens=self.estimated_input_tokens,
            max_output_tokens=self.max_output_tokens,
        )

    def projected_daily_usd(self) -> Decimal:
        with localcontext(_DECIMAL_CTX):
            return _quantize_route_usd(self.projected_per_run_usd() * Decimal(self.runs_per_day))

    def projected_monthly_usd(self, *, billing_days: int = DEFAULT_BILLING_DAYS_HORIZON) -> Decimal:
        days = _coerce_strict_int(billing_days, field_name="billing_days", minimum=28)
        if days > 31:
            raise ValueError(f"billing_days must be in [28, 31], got {days}")
        with localcontext(_DECIMAL_CTX):
            return _quantize_route_usd(self.projected_daily_usd() * Decimal(days))


class SkippedPoolRecord(BaseModel):
    """Structured audit record explaining why a candidate pool was cleanly skipped."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    pool_id: str
    provider: VendorFamily
    status: PoolStatus
    reason: str
    provisioning_action: str | None = None


class RouteDecision(BaseModel):
    """Deterministic routing outcome for a single SOTA framework workload."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    workload_id: str
    framework: str
    framework_version_pin: str
    repo_entrypoint: str
    outcome: RouteOutcome
    preferred_pool_id: str | None
    selected_pool_id: str | None
    failover_applied: bool
    provider: VendorFamily | None
    model: str | None
    transport: TransportMode
    endpoint: str | None
    estimated_input_tokens: int
    max_output_tokens: int
    runs_per_day: int
    required_thinking_token_floor: int
    projected_daily_usd: Decimal
    projected_30d_usd: Decimal
    projected_monthly_usd: Decimal
    card_spend_usd: Decimal = CARD_FALLBACK_USD
    skipped_pools: tuple[SkippedPoolRecord, ...] = ()
    guardrail_notes: str = ""

    def to_serializable(self) -> dict[str, Any]:
        return {
            "workload_id": self.workload_id,
            "framework": self.framework,
            "framework_version_pin": self.framework_version_pin,
            "repo_entrypoint": self.repo_entrypoint,
            "outcome": self.outcome.value,
            "preferred_pool_id": self.preferred_pool_id,
            "selected_pool_id": self.selected_pool_id,
            "failover_applied": self.failover_applied,
            "provider": self.provider.value if self.provider is not None else None,
            "model": self.model,
            "transport": self.transport.value,
            "endpoint": self.endpoint,
            "estimated_input_tokens": self.estimated_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "runs_per_day": self.runs_per_day,
            "required_thinking_token_floor": self.required_thinking_token_floor,
            "projected_daily_usd": _format_exact_decimal(self.projected_daily_usd),
            "projected_30d_usd": _format_exact_decimal(self.projected_30d_usd),
            "projected_monthly_usd": _format_exact_decimal(self.projected_monthly_usd),
            "card_spend_usd": _format_usd(self.card_spend_usd),
            "skipped_pools": [
                {
                    "pool_id": item.pool_id,
                    "provider": item.provider.value,
                    "status": item.status.value,
                    "reason": item.reason,
                    "provisioning_action": item.provisioning_action,
                }
                for item in self.skipped_pools
            ],
            "guardrail_notes": self.guardrail_notes,
        }


class OppositeFamilyReviewSelection(BaseModel):
    """Fail-closed opposite-family reviewer selection (zero self-certification, 0% Fable)."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    writer_family: VendorFamily
    reviewer_family: VendorFamily
    pool_id: str
    pool_kind: PoolKind
    transport: TransportMode
    model: str
    required_min_output_tokens: int = 0
    self_certification_blocked: Literal[True] = True
    fable_used: Literal[False] = False
    cli_review_hint: str
    candidate_fallbacks: tuple[dict[str, str], ...] = ()
    skipped_pools: tuple[SkippedPoolRecord, ...] = ()

    @model_validator(mode="after")
    def _v_strict_opposite_family(self) -> OppositeFamilyReviewSelection:
        actual_family = model_vendor_family(self.model)
        if actual_family != self.reviewer_family:
            raise OppositeFamilyReviewUnavailableError(
                f"Model {self.model!r} belongs to {actual_family.value}, not declared "
                f"reviewer_family {self.reviewer_family.value}."
            )
        if actual_family == self.writer_family:
            raise OppositeFamilyReviewUnavailableError(
                f"Self-certification forbidden: writer_family == reviewer_family "
                f"({self.writer_family.value})"
            )
        if is_fable_model(self.model):
            raise FablePolicyViolationError(
                f"Opposite-family reviewer cannot use Fable model: {self.model!r}"
            )
        return self

    def to_serializable(self) -> dict[str, Any]:
        return {
            "writer_family": self.writer_family.value,
            "reviewer_family": self.reviewer_family.value,
            "pool_id": self.pool_id,
            "pool_kind": self.pool_kind.value,
            "transport": self.transport.value,
            "model": self.model,
            "required_min_output_tokens": self.required_min_output_tokens,
            "self_certification_blocked": self.self_certification_blocked,
            "fable_used": self.fable_used,
            "cli_review_hint": self.cli_review_hint,
            "candidate_fallbacks": list(self.candidate_fallbacks),
            "skipped_pools": [
                {
                    "pool_id": item.pool_id,
                    "provider": item.provider.value,
                    "status": item.status.value,
                    "reason": item.reason,
                    "provisioning_action": item.provisioning_action,
                }
                for item in self.skipped_pools
            ],
        }


# --- Defensive Rehydration Helpers (Defeats `model_copy` / `model_construct`) ----------------


def _rehydrate_pool(pool: PoolSpec) -> PoolSpec:
    if not isinstance(pool, PoolSpec):
        raise PowerRouterError(f"Expected PoolSpec, got {type(pool).__name__}")
    return PoolSpec.model_validate(pool.model_dump())


def _rehydrate_registry(registry: PoolRegistry) -> PoolRegistry:
    if not isinstance(registry, PoolRegistry):
        raise PowerRouterError(f"Expected PoolRegistry, got {type(registry).__name__}")
    return PoolRegistry.model_validate(registry.model_dump())


def _rehydrate_workload(workload: FrameworkWorkloadSpec) -> FrameworkWorkloadSpec:
    if not isinstance(workload, FrameworkWorkloadSpec):
        raise PowerRouterError(f"Expected FrameworkWorkloadSpec, got {type(workload).__name__}")
    return FrameworkWorkloadSpec.model_validate(workload.model_dump())


# --- Credits-Only Ceiling, Seat Eligibility & Single-Workload Router -------------------------


def check_credits_only_ceiling(
    pool: PoolSpec,
    *,
    projected_monthly_usd: Decimal | str | int,
    projected_daily_usd: Decimal | str | int = Decimal("0.00"),
    existing_allocated_monthly_usd: Decimal | str | int = Decimal("0.00"),
    existing_allocated_daily_usd: Decimal | str | int = Decimal("0.00"),
    as_of_utc: str | None = None,
    max_age_hours: int = DEFAULT_MAX_VERIFICATION_AGE_HOURS,
) -> Decimal:
    """Verify a pool has sufficient credits-only headroom above its safety floor ($0 card)."""
    verified_pool = _rehydrate_pool(pool)
    effective_as_of = as_of_utc if as_of_utc is not None else _utc_now_iso()
    bounded_ttl = _coerce_bounded_ttl_hours(max_age_hours, field_name="max_age_hours")
    add_monthly = _coerce_finite_decimal(projected_monthly_usd, field_name="projected_monthly_usd")
    add_daily = _coerce_finite_decimal(projected_daily_usd, field_name="projected_daily_usd")
    cur_monthly = _coerce_finite_decimal(
        existing_allocated_monthly_usd, field_name="existing_allocated_monthly_usd"
    )
    cur_daily = _coerce_finite_decimal(
        existing_allocated_daily_usd, field_name="existing_allocated_daily_usd"
    )

    if verified_pool.card_fallback_usd != Decimal("0.00"):
        raise CreditsCeilingExceededError(
            f"Pool {verified_pool.pool_id} must enforce $0.00 card_fallback_usd."
        )
    if verified_pool.status != PoolStatus.LIVE_VERIFIED:
        raise CreditsCeilingExceededError(
            f"Pool {verified_pool.pool_id} is {verified_pool.status.value} (not LIVE_VERIFIED); "
            "credits-only router refuses non-live pools with $0 card fallback."
        )
    if not verified_pool.is_verification_fresh(
        as_of_utc=effective_as_of, max_age_hours=bounded_ttl
    ):
        raise CreditsCeilingExceededError(
            f"Pool {verified_pool.pool_id} verification timestamp "
            f"{verified_pool.verified_at_utc!r} is stale relative to {effective_as_of!r} "
            f"(TTL={bounded_ttl}h)."
        )
    if (
        verified_pool.pool_kind in (PoolKind.BANKED_API, PoolKind.PROMO_CREDIT_SEAT)
        and verified_pool.safety_floor_usd < DEFAULT_POOL_SAFETY_FLOOR_USD
    ):
        raise CreditsCeilingExceededError(
            f"Pool {verified_pool.pool_id} safety_floor_usd < ${DEFAULT_POOL_SAFETY_FLOOR_USD}."
        )
    if verified_pool.pool_kind == PoolKind.BANKED_API and (
        verified_pool.last_verified_http_status != 200
    ):
        raise CreditsCeilingExceededError(
            f"Banked-API pool {verified_pool.pool_id} lacks verified HTTP 200."
        )

    with localcontext(_DECIMAL_CTX):
        usable = verified_pool.effective_usable_credit_usd
        if usable <= Decimal("0.00"):
            raise CreditsCeilingExceededError(
                f"Pool {verified_pool.pool_id} has $0.00 usable credit above safety floor "
                f"(credit_balance=${verified_pool.credit_balance_usd}, "
                f"safety_floor=${verified_pool.safety_floor_usd}; $0 card billing enforced)."
            )
        total_monthly = cur_monthly + add_monthly
        if total_monthly > usable:
            raise CreditsCeilingExceededError(
                f"Pool {verified_pool.pool_id} credits-only ceiling exceeded: "
                f"projected_monthly_usd=${total_monthly} > usable_credit_usd=${usable} "
                f"(credit_balance=${verified_pool.credit_balance_usd} - "
                f"safety_floor=${verified_pool.safety_floor_usd}; $0 card billing enforced)."
            )

        if verified_pool.daily_cap_usd is None or verified_pool.daily_cap_usd <= Decimal("0.00"):
            raise CreditsCeilingExceededError(
                f"Pool {verified_pool.pool_id} missing positive daily_cap_usd."
            )
        total_daily = verified_pool.recorded_day_spend_usd + cur_daily + add_daily
        if total_daily > verified_pool.daily_cap_usd:
            raise CreditsCeilingExceededError(
                f"Pool {verified_pool.pool_id} daily cap exceeded: "
                f"projected_daily_usd=${total_daily} > "
                f"daily_cap_usd=${verified_pool.daily_cap_usd}."
            )

        return usable - total_monthly


def evaluate_seat_model_eligibility(
    pool: PoolSpec,
    model: str,
    *,
    fable_weekly_pct: Decimal | str | int | None = None,
    registry: PoolRegistry | None = None,
    is_automated_banked: bool = False,
    as_of_utc: str | None = None,
    max_age_hours: int = DEFAULT_MAX_VERIFICATION_AGE_HOURS,
) -> str:
    """Validate whether a native subscription/promo seat may run `model` fail-closed.

    For Fable models, requires `registry` so the registry-wide Fable weekly max cannot
    be bypassed by evaluating a single seat in isolation.
    """
    verified_pool = _rehydrate_pool(pool)
    if verified_pool.pool_kind not in (PoolKind.SUBSCRIPTION_SEAT, PoolKind.PROMO_CREDIT_SEAT):
        raise ForbiddenTransportError(
            f"evaluate_seat_model_eligibility accepts subscription/promo seats only, "
            f"got {verified_pool.pool_kind.value!r}."
        )
    verified_reg = _rehydrate_registry(registry) if registry is not None else None
    effective_as_of = (
        as_of_utc
        if as_of_utc is not None
        else (verified_reg.effective_as_of_utc() if verified_reg is not None else _utc_now_iso())
    )
    bounded_ttl = _coerce_bounded_ttl_hours(max_age_hours, field_name="max_age_hours")
    _coerce_strict_bool(is_automated_banked, field_name="is_automated_banked")
    canonical = validate_no_legacy_model(model)
    model_vendor_family(canonical)
    validate_transport_policy(
        transport=verified_pool.transport,
        pool_kind=verified_pool.pool_kind,
        provider=verified_pool.provider,
        endpoint=verified_pool.endpoint,
        omniroute_proxied=verified_pool.omniroute_proxied,
    )
    if not verified_pool.supports_model(canonical):
        raise PowerRouterError(
            f"Model {canonical!r} is not supported on seat {verified_pool.pool_id!r}"
        )

    if is_fable_model(canonical):
        if verified_reg is None:
            raise FablePolicyViolationError(
                "Evaluating claude-fable-5-2 eligibility requires `registry` so the "
                "registry-wide Fable <=50% weekly cap is enforced fail-closed."
            )
        caller_pct = (
            _coerce_finite_decimal(fable_weekly_pct, field_name="fable_weekly_pct")
            if fable_weekly_pct is not None
            else Decimal("0.0")
        )
        effective_fable_pct: Decimal = max(
            caller_pct, verified_pool.weekly_used_pct, verified_reg.fable_weekly_pct()
        )
    else:
        effective_fable_pct = (
            _coerce_finite_decimal(fable_weekly_pct, field_name="fable_weekly_pct")
            if fable_weekly_pct is not None
            else Decimal("100.0")
        )

    validate_fable_policy(
        canonical,
        fable_weekly_pct=effective_fable_pct,
        opus_weekly_pct=(
            verified_pool.weekly_used_pct
            if verified_pool.pool_kind == PoolKind.SUBSCRIPTION_SEAT
            else Decimal("0.0")
        ),
        is_automated_banked=is_automated_banked,
    )
    if not verified_pool.is_live_eligible_at(as_of_utc=effective_as_of, max_age_hours=bounded_ttl):
        raise NoEligibleLivePoolError(
            f"Seat {verified_pool.pool_id!r} is not live-eligible "
            f"(status={verified_pool.status.value}, "
            f"weekly_used_pct={verified_pool.weekly_used_pct}%, "
            f"five_hour_used_pct={verified_pool.five_hour_used_pct}%, "
            f"weekly_cap_pct={verified_pool.weekly_cap_pct}%)."
        )
    return canonical


def _ordered_candidate_pool_ids(
    workload: FrameworkWorkloadSpec,
    registry: PoolRegistry,
    *,
    as_of_utc: str,
) -> tuple[str, ...]:
    """Build deterministic failover chain: preferences + optional live same-provider pools."""
    pools_by_id = registry.by_id()
    ordered: list[str] = []
    explicit_ids: list[str] = []
    if workload.preferred_pool_id is not None:
        explicit_ids.append(workload.preferred_pool_id)
    explicit_ids.extend(workload.failover_pool_ids)

    for pid in explicit_ids:
        if pid not in pools_by_id:
            raise PowerRouterError(
                f"Workload {workload.workload_id!r} references unknown pool_id {pid!r} "
                "(not found in registry)."
            )
        if pid not in ordered:
            ordered.append(pid)

    if workload.allow_dynamic_failover:
        extra_live = sorted(
            pool.pool_id
            for pool in registry.pools
            if pool.pool_kind == workload.pool_kind
            and pool.provider == workload.provider
            and registry.is_pool_live(pool, as_of_utc=as_of_utc)
            and pool.pool_id not in ordered
        )
        ordered.extend(extra_live)
    return tuple(ordered)


def _skip_reason_for_pool(
    pool: PoolSpec,
    workload: FrameworkWorkloadSpec,
    *,
    registry: PoolRegistry,
    as_of_utc: str,
    allocated_monthly_usd: Decimal,
    allocated_daily_usd: Decimal,
    billing_days: int,
) -> str | None:
    if pool.pool_kind != workload.pool_kind:
        return f"pool_kind mismatch ({pool.pool_kind.value} != {workload.pool_kind.value})"
    if workload.provider is not None and pool.provider != workload.provider:
        return f"provider mismatch ({pool.provider.value} != {workload.provider.value})"
    if not registry.is_pool_live(pool, as_of_utc=as_of_utc):
        if pool.status != PoolStatus.LIVE_VERIFIED:
            http_note = (
                f" (HTTP {pool.last_verified_http_status})"
                if pool.last_verified_http_status is not None
                else ""
            )
            return f"pool status is {pool.status.value}{http_note}"
        if not pool.is_verification_fresh(
            as_of_utc=as_of_utc,
            max_age_hours=registry.max_verification_age_hours,
        ):
            return (
                f"verification stale (verified_at_utc={pool.verified_at_utc!r} vs "
                f"as_of_utc={as_of_utc!r})"
            )
        return "pool failed live eligibility invariants (floor, daily cap, or HTTP 200)"
    if workload.model is not None and not pool.supports_model(workload.model):
        return f"model {workload.model!r} not enabled on pool {pool.pool_id}"
    try:
        check_credits_only_ceiling(
            pool,
            projected_monthly_usd=workload.projected_monthly_usd(billing_days=billing_days),
            projected_daily_usd=workload.projected_daily_usd(),
            existing_allocated_monthly_usd=allocated_monthly_usd,
            existing_allocated_daily_usd=allocated_daily_usd,
            as_of_utc=as_of_utc,
            max_age_hours=registry.max_verification_age_hours,
        )
    except CreditsCeilingExceededError as exc:
        return str(exc)
    return None


def route_workload(
    workload: FrameworkWorkloadSpec,
    registry: PoolRegistry,
    *,
    billing_days: int = DEFAULT_BILLING_DAYS_HORIZON,
    allocated_monthly_by_pool: Mapping[str, Decimal] | None = None,
    allocated_daily_by_pool: Mapping[str, Decimal] | None = None,
    fail_closed_if_unroutable: bool = True,
    as_of_utc: str | None = None,
) -> RouteDecision:
    """Route a single SOTA framework workload across healthy `LIVE_VERIFIED` pools ONLY."""
    verified_workload = _rehydrate_workload(workload)
    verified_registry = _rehydrate_registry(registry)
    effective_as_of = (
        as_of_utc if as_of_utc is not None else verified_registry.effective_as_of_utc()
    )
    _coerce_strict_bool(fail_closed_if_unroutable, field_name="fail_closed_if_unroutable")
    days = _coerce_strict_int(billing_days, field_name="billing_days", minimum=28)
    if days > 31:
        raise ValueError(f"billing_days must be in [28, 31], got {days}")

    if verified_workload.pool_kind == PoolKind.LOCAL_INFRA:
        return RouteDecision(
            workload_id=verified_workload.workload_id,
            framework=verified_workload.framework,
            framework_version_pin=verified_workload.framework_version_pin,
            repo_entrypoint=verified_workload.repo_entrypoint,
            outcome=RouteOutcome.LOCAL_INFRA,
            preferred_pool_id=verified_workload.preferred_pool_id,
            selected_pool_id="LOCAL-LOOPBACK",
            failover_applied=False,
            provider=None,
            model=None,
            transport=TransportMode.LOCAL_LOOPBACK,
            endpoint=verified_workload.local_endpoint,
            estimated_input_tokens=0,
            max_output_tokens=0,
            runs_per_day=verified_workload.runs_per_day,
            required_thinking_token_floor=0,
            projected_daily_usd=Decimal("0.00000"),
            projected_30d_usd=Decimal("0.00000"),
            projected_monthly_usd=Decimal("0.00000"),
            guardrail_notes=verified_workload.guardrail_notes,
        )

    canonical_model = _require_exact_canonical_model_id(verified_workload.model or "")
    floor = validate_gemini4_thinking_floor(
        canonical_model,
        max_output_tokens=verified_workload.max_output_tokens,
        is_multi_symbol_synthesis=verified_workload.is_multi_symbol_synthesis,
        is_batch=verified_workload.is_batch,
        embedding_dimensions=verified_workload.embedding_dimensions,
    )
    validate_fable_policy(
        canonical_model,
        fable_weekly_pct=verified_registry.fable_weekly_pct(),
        is_automated_banked=(verified_workload.pool_kind == PoolKind.BANKED_API),
    )

    pools_by_id = verified_registry.by_id()
    monthly_alloc = allocated_monthly_by_pool or {}
    daily_alloc = allocated_daily_by_pool or {}
    daily_usd = verified_workload.projected_daily_usd()
    monthly_30d_usd = verified_workload.projected_monthly_usd(billing_days=30)
    monthly_usd = verified_workload.projected_monthly_usd(billing_days=days)

    skipped: list[SkippedPoolRecord] = []
    candidate_ids = _ordered_candidate_pool_ids(
        verified_workload, verified_registry, as_of_utc=effective_as_of
    )
    for pid in candidate_ids:
        pool = pools_by_id[pid]
        skip_reason = _skip_reason_for_pool(
            pool,
            verified_workload,
            registry=verified_registry,
            as_of_utc=effective_as_of,
            allocated_monthly_usd=monthly_alloc.get(pid, Decimal("0.00")),
            allocated_daily_usd=daily_alloc.get(pid, Decimal("0.00")),
            billing_days=days,
        )
        if skip_reason is not None:
            skipped.append(
                SkippedPoolRecord(
                    pool_id=pool.pool_id,
                    provider=pool.provider,
                    status=pool.status,
                    reason=skip_reason,
                    provisioning_action=pool.provisioning_action,
                )
            )
            continue

        failover_applied = pool.pool_id != verified_workload.preferred_pool_id
        return RouteDecision(
            workload_id=verified_workload.workload_id,
            framework=verified_workload.framework,
            framework_version_pin=verified_workload.framework_version_pin,
            repo_entrypoint=verified_workload.repo_entrypoint,
            outcome=(
                RouteOutcome.ROUTED_FAILOVER if failover_applied else RouteOutcome.ROUTED_PRIMARY
            ),
            preferred_pool_id=verified_workload.preferred_pool_id,
            selected_pool_id=pool.pool_id,
            failover_applied=failover_applied,
            provider=pool.provider,
            model=canonical_model,
            transport=pool.transport,
            endpoint=pool.endpoint,
            estimated_input_tokens=verified_workload.estimated_input_tokens,
            max_output_tokens=verified_workload.max_output_tokens,
            runs_per_day=verified_workload.runs_per_day,
            required_thinking_token_floor=floor,
            projected_daily_usd=daily_usd,
            projected_30d_usd=monthly_30d_usd,
            projected_monthly_usd=monthly_usd,
            skipped_pools=tuple(skipped),
            guardrail_notes=verified_workload.guardrail_notes,
        )

    if fail_closed_if_unroutable:
        reasons = "; ".join(f"{s.pool_id}={s.status.value} ({s.reason})" for s in skipped)
        raise NoEligibleLivePoolError(
            f"No LIVE_VERIFIED pool with credits-only headroom for workload "
            f"{verified_workload.workload_id!r} (provider={verified_workload.provider}, "
            f"model={canonical_model!r}): {reasons or 'no candidate pools configured'}"
        )

    return RouteDecision(
        workload_id=verified_workload.workload_id,
        framework=verified_workload.framework,
        framework_version_pin=verified_workload.framework_version_pin,
        repo_entrypoint=verified_workload.repo_entrypoint,
        outcome=RouteOutcome.DEFERRED_NO_LIVE_POOL,
        preferred_pool_id=verified_workload.preferred_pool_id,
        selected_pool_id=None,
        failover_applied=False,
        provider=verified_workload.provider,
        model=canonical_model,
        transport=verified_workload.transport,
        endpoint=None,
        estimated_input_tokens=verified_workload.estimated_input_tokens,
        max_output_tokens=verified_workload.max_output_tokens,
        runs_per_day=verified_workload.runs_per_day,
        required_thinking_token_floor=floor,
        projected_daily_usd=Decimal("0.00000"),
        projected_30d_usd=Decimal("0.00000"),
        projected_monthly_usd=Decimal("0.00000"),
        skipped_pools=tuple(skipped),
        guardrail_notes=verified_workload.guardrail_notes,
    )


# --- Opposite-Family Reviewer Enforcement ----------------------------------------------------


_DEFAULT_OPPOSITE_FAMILY_ORDER: Mapping[VendorFamily, tuple[VendorFamily, ...]] = MappingProxyType(
    {
        VendorFamily.GOOGLE: (VendorFamily.ANTHROPIC, VendorFamily.OPENAI),
        VendorFamily.ANTHROPIC: (VendorFamily.GOOGLE, VendorFamily.OPENAI),
        VendorFamily.OPENAI: (VendorFamily.ANTHROPIC, VendorFamily.GOOGLE),
    }
)

_POOL_KIND_REVIEW_PRIORITY: Mapping[PoolKind, int] = MappingProxyType(
    {
        PoolKind.SUBSCRIPTION_SEAT: 0,
        PoolKind.PROMO_CREDIT_SEAT: 1,
        PoolKind.BANKED_API: 2,
        PoolKind.LOCAL_INFRA: 99,
    }
)

_REVIEW_MODEL_PREFERENCE_BY_VENDOR: Mapping[VendorFamily, tuple[str, ...]] = MappingProxyType(
    {
        VendorFamily.ANTHROPIC: ("claude-opus-5-5", "claude-sonnet-5-5"),
        VendorFamily.OPENAI: ("gpt-6.3-astra",),
        VendorFamily.GOOGLE: ("gemini-4-neon-xhigh", "gemini-4-neon", "gemini-4-hydrogen"),
    }
)


def _review_cli_hint(
    pool: PoolSpec,
    model: str,
    *,
    remaining_daily_budget_usd: Decimal | None = None,
) -> str:
    quoted_model = shlex.quote(model)
    prefix = f"{pool.cli_profile_prefix} " if pool.cli_profile_prefix else ""
    if pool.provider == VendorFamily.ANTHROPIC and pool.transport == TransportMode.NATIVE_CLI_OAUTH:
        hint = (
            f"{prefix}claude -p --model {quoted_model} --strict-mcp-config "
            '--tools "" --no-session-persistence'
        )
    elif pool.provider == VendorFamily.OPENAI and pool.transport == TransportMode.NATIVE_CLI_OAUTH:
        hint = f"{prefix}codex exec --sandbox read-only --model {quoted_model}"
    elif pool.provider == VendorFamily.GOOGLE and pool.transport == TransportMode.NATIVE_CLI_OAUTH:
        hint = f"{prefix}agy --mode plan --sandbox --model {quoted_model}"
    else:
        profile = shlex.quote(pool.fnox_profile or "banked_api")
        provider_q = shlex.quote(pool.provider.value)
        budget_val = (
            remaining_daily_budget_usd
            if remaining_daily_budget_usd is not None
            else (pool.daily_cap_usd or DEFAULT_DAILY_BUDGET_CAP_USD)
        )
        # Always round budget ceilings DOWN so hints never exceed actual remaining headroom.
        budget_str = _format_usd_down(max(Decimal("0.01"), budget_val))
        hint = (
            f"fnox exec --profile {profile} --no-defaults -- "
            f"uv run --no-sync python scripts/run_promptfoo_live.py "
            f"--provider {provider_q} --model {quoted_model} --daily-budget-usd {budget_str}"
        )
    validate_transport_policy(
        transport=pool.transport,
        pool_kind=pool.pool_kind,
        provider=pool.provider,
        endpoint=pool.endpoint,
        omniroute_proxied=pool.omniroute_proxied,
        command_template=hint,
    )
    return hint


def _select_reviewer_model_for_pool(pool: PoolSpec) -> str | None:
    """Select an approved, non-Fable, vendor-matched reviewer model strictly from the allowlist."""
    preferred = _REVIEW_MODEL_PREFERENCE_BY_VENDOR[pool.provider]
    for model in preferred:
        if (
            model in pool.supported_models
            and not is_fable_model(model)
            and model_vendor_family(model) == pool.provider
        ):
            return model
    return None


def select_opposite_family_reviewer(
    writer_family: VendorFamily | str,
    pool_state: PoolRegistry | Sequence[PoolSpec],
    *,
    preferred_families: Sequence[VendorFamily | str] | None = None,
    allow_subscription_seats: bool = True,
    allow_promo_seats: bool = True,
    allow_banked_api: bool = True,
    as_of_utc: str | None = None,
    max_verification_age_hours: int | None = None,
    allocated_daily_by_pool: Mapping[str, Decimal] | None = None,
    allocated_monthly_by_pool: Mapping[str, Decimal] | None = None,
) -> OppositeFamilyReviewSelection:
    """Select a live opposite-family reviewer and refuse self-certification fail-closed."""
    _coerce_strict_bool(allow_subscription_seats, field_name="allow_subscription_seats")
    _coerce_strict_bool(allow_promo_seats, field_name="allow_promo_seats")
    _coerce_strict_bool(allow_banked_api, field_name="allow_banked_api")

    if isinstance(writer_family, VendorFamily):
        writer = writer_family
    elif isinstance(writer_family, str):
        try:
            writer = VendorFamily(writer_family.strip().lower())
        except ValueError as exc:
            raise ValueError(
                f"Unknown writer_family {writer_family!r}; expected google, openai, or anthropic"
            ) from exc
    else:
        raise ValueError(f"writer_family must be VendorFamily or str, got {type(writer_family)}")

    if isinstance(pool_state, PoolRegistry):
        verified_reg = _rehydrate_registry(pool_state)
        pools = verified_reg.pools
        effective_as_of = as_of_utc if as_of_utc is not None else verified_reg.effective_as_of_utc()
        effective_ttl = _coerce_bounded_ttl_hours(
            max_verification_age_hours
            if max_verification_age_hours is not None
            else verified_reg.max_verification_age_hours,
            field_name="max_verification_age_hours",
        )
    else:
        pools = tuple(_rehydrate_pool(p) for p in pool_state)
        effective_as_of = as_of_utc if as_of_utc is not None else _utc_now_iso()
        effective_ttl = _coerce_bounded_ttl_hours(
            max_verification_age_hours
            if max_verification_age_hours is not None
            else DEFAULT_MAX_VERIFICATION_AGE_HOURS,
            field_name="max_verification_age_hours",
        )

    if preferred_families is not None:
        family_order = tuple(
            f if isinstance(f, VendorFamily) else VendorFamily(f.strip().lower())
            for f in preferred_families
        )
    else:
        family_order = _DEFAULT_OPPOSITE_FAMILY_ORDER[writer]
    family_rank = {fam: idx for idx, fam in enumerate(family_order)}

    allowed_kinds: set[PoolKind] = set()
    if allow_subscription_seats:
        allowed_kinds.add(PoolKind.SUBSCRIPTION_SEAT)
    if allow_promo_seats:
        allowed_kinds.add(PoolKind.PROMO_CREDIT_SEAT)
    if allow_banked_api:
        allowed_kinds.add(PoolKind.BANKED_API)

    daily_alloc = allocated_daily_by_pool or {}
    monthly_alloc = allocated_monthly_by_pool or {}

    eligible: list[
        tuple[tuple[int, int, str], PoolSpec, str, VendorFamily, int, Decimal | None]
    ] = []
    skipped: list[SkippedPoolRecord] = []

    for pool in pools:
        if pool.pool_kind not in allowed_kinds:
            skipped.append(
                SkippedPoolRecord(
                    pool_id=pool.pool_id,
                    provider=pool.provider,
                    status=pool.status,
                    reason=f"pool_kind {pool.pool_kind.value} excluded by caller policy",
                )
            )
            continue

        if not pool.is_live_eligible_at(
            as_of_utc=effective_as_of,
            max_age_hours=effective_ttl,
        ):
            skipped.append(
                SkippedPoolRecord(
                    pool_id=pool.pool_id,
                    provider=pool.provider,
                    status=pool.status,
                    reason=(
                        f"not live-eligible (status={pool.status.value}, "
                        f"five_hour_used_pct={pool.five_hour_used_pct}%)"
                    ),
                    provisioning_action=pool.provisioning_action,
                )
            )
            continue

        model = _select_reviewer_model_for_pool(pool)
        if model is None:
            skipped.append(
                SkippedPoolRecord(
                    pool_id=pool.pool_id,
                    provider=pool.provider,
                    status=pool.status,
                    reason="no approved non-Fable generative review model available on pool",
                )
            )
            continue

        actual_family = model_vendor_family(model)
        if actual_family == writer:
            skipped.append(
                SkippedPoolRecord(
                    pool_id=pool.pool_id,
                    provider=pool.provider,
                    status=pool.status,
                    reason=(
                        f"same vendor family as writer ({writer.value}); self-certification blocked"
                    ),
                )
            )
            continue

        # Banked CLI hints run via `run_promptfoo_live.py`, which reads the vendor's default
        # credential env var; skip non-default numbered banked keys so budget & credential match.
        if (
            pool.pool_kind == PoolKind.BANKED_API
            and pool.env_var_name != DEFAULT_VENDOR_ENV_VARS[pool.provider.value]
        ):
            skipped.append(
                SkippedPoolRecord(
                    pool_id=pool.pool_id,
                    provider=pool.provider,
                    status=pool.status,
                    reason=(
                        f"banked pool uses non-default env_var_name {pool.env_var_name!r}; "
                        "skipped to avoid credential/budget mismatch in CLI hint"
                    ),
                    provisioning_action=pool.provisioning_action,
                )
            )
            continue

        min_out_tokens = required_gemini4_min_output_tokens(model)
        remaining_daily_for_hint: Decimal | None = None
        if pool.pool_kind in (PoolKind.BANKED_API, PoolKind.PROMO_CREDIT_SEAT):
            est_out = max(_REVIEW_BANKED_WORST_CASE_OUTPUT_TOKENS, min_out_tokens)
            review_cost = resolve_sota_pricing(model).estimate_call_usd(
                input_tokens=_REVIEW_BANKED_WORST_CASE_INPUT_TOKENS,
                max_output_tokens=est_out,
            )
            cur_day = daily_alloc.get(pool.pool_id, Decimal("0.00"))
            cur_month = monthly_alloc.get(pool.pool_id, Decimal("0.00"))
            try:
                remaining_monthly = check_credits_only_ceiling(
                    pool,
                    projected_monthly_usd=review_cost,
                    projected_daily_usd=review_cost,
                    existing_allocated_monthly_usd=cur_month,
                    existing_allocated_daily_usd=cur_day,
                    as_of_utc=effective_as_of,
                    max_age_hours=effective_ttl,
                )
            except CreditsCeilingExceededError as exc:
                skipped.append(
                    SkippedPoolRecord(
                        pool_id=pool.pool_id,
                        provider=pool.provider,
                        status=pool.status,
                        reason=f"insufficient credits-only review headroom: {exc}",
                        provisioning_action=pool.provisioning_action,
                    )
                )
                continue
            with localcontext(_DECIMAL_CTX):
                rem_day = (pool.daily_cap_usd or Decimal("0.00")) - (
                    pool.recorded_day_spend_usd + cur_day
                )
                remaining_daily_for_hint = min(rem_day, remaining_monthly + review_cost)

        if model == "claude-opus-5-5" and pool.pool_kind == PoolKind.SUBSCRIPTION_SEAT:
            try:
                validate_fable_policy(
                    model,
                    fable_weekly_pct=Decimal("100.0"),
                    opus_weekly_pct=pool.weekly_used_pct,
                    is_automated_banked=False,
                )
            except FablePolicyViolationError as exc:
                skipped.append(
                    SkippedPoolRecord(
                        pool_id=pool.pool_id,
                        provider=pool.provider,
                        status=pool.status,
                        reason=str(exc),
                        provisioning_action=pool.provisioning_action,
                    )
                )
                continue

        if preferred_families is not None:
            sort_key = (
                family_rank.get(actual_family, 50),
                _POOL_KIND_REVIEW_PRIORITY[pool.pool_kind],
                pool.pool_id,
            )
        else:
            sort_key = (
                _POOL_KIND_REVIEW_PRIORITY[pool.pool_kind],
                family_rank.get(actual_family, 50),
                pool.pool_id,
            )
        eligible.append(
            (sort_key, pool, model, actual_family, min_out_tokens, remaining_daily_for_hint)
        )

    if not eligible:
        raise OppositeFamilyReviewUnavailableError(
            f"No LIVE_VERIFIED opposite-family reviewer available for writer_family="
            f"{writer.value!r}. Self-certification is refused fail-closed."
        )

    eligible.sort(key=lambda item: item[0])
    _, winner_pool, winner_model, winner_family, winner_floor, winner_rem_day = eligible[0]
    fallbacks = tuple(
        {
            "pool_id": p.pool_id,
            "reviewer_family": fam.value,
            "pool_kind": p.pool_kind.value,
            "model": m,
        }
        for _, p, m, fam, _, _ in eligible[1:]
    )
    return OppositeFamilyReviewSelection(
        writer_family=writer,
        reviewer_family=winner_family,
        pool_id=winner_pool.pool_id,
        pool_kind=winner_pool.pool_kind,
        transport=winner_pool.transport,
        model=winner_model,
        required_min_output_tokens=winner_floor,
        cli_review_hint=_review_cli_hint(
            winner_pool,
            winner_model,
            remaining_daily_budget_usd=winner_rem_day,
        ),
        candidate_fallbacks=fallbacks,
        skipped_pools=tuple(skipped),
    )


# --- Verified Dec-16 2026 Live Ecosystem Registry & 9-Framework Matrix -----------------------


def build_dec16_2026_pool_registry(
    *,
    as_of_utc: str | None = None,
    as_of_source: AsOfSource | None = None,
) -> PoolRegistry:
    """Build the empirically verified 2026-12-16 ecosystem pool & native seat registry."""
    if as_of_utc is None:
        effective_as_of = _utc_now_iso()
        effective_source: AsOfSource = "wall_clock" if as_of_source is None else as_of_source
    else:
        effective_as_of = as_of_utc
        effective_source = "explicit_replay" if as_of_source is None else as_of_source

    google_models = ("gemini-embedding-2", "gemini-4-hydrogen", "gemini-4-neon")
    anthropic_banked_models = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
    openai_models = ("gpt-6.3-astra",)
    w35_verified_ts = "2026-12-16T21:44:16Z"
    w31_verified_ts = "2026-12-16T16:34:53Z"

    pools: tuple[PoolSpec, ...] = (
        PoolSpec(
            pool_id="WSL-G01",
            provider=VendorFamily.GOOGLE,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.LIVE_VERIFIED,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["google"],
            fnox_profile="banked_api",
            env_var_name="GEMINI_API_KEY",
            supported_models=google_models,
            credit_balance_usd=Decimal("193.36"),
            nominal_catalog_credit_usd=Decimal("200.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            recorded_month_spend_usd=Decimal("6.64"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            last_verified_http_status=200,
            verified_at_utc=w35_verified_ts,
            notes=(
                "LIVE HTTP 200 verified Dec-16 ($193.36 headroom after $6.64 Dec 1-15 ledger; "
                "$25.00 safety floor -> $168.36 usable; $0.00 card fallback)."
            ),
        ),
        PoolSpec(
            pool_id="WSL-G02",
            provider=VendorFamily.GOOGLE,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.UNPROVISIONED,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["google"],
            fnox_profile="banked_api",
            env_var_name="GEMINI_API_KEY_2",
            supported_models=google_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("400.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            provisioning_action=(
                "Mint AI Studio key on GCP project G02 ($300 Welcome + $100 Dec), run "
                "`fnox set GEMINI_API_KEY_2 --provider age --profile banked_api`, open "
                "per-pool ledger, verify 1-call HTTP 200 smoke."
            ),
            notes="Target primary pool for inspect-ai safety/redteam evaluations ($400 nominal).",
        ),
        PoolSpec(
            pool_id="WSL-G03",
            provider=VendorFamily.GOOGLE,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.UNPROVISIONED,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["google"],
            fnox_profile="banked_api",
            env_var_name="GEMINI_API_KEY_3",
            supported_models=google_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("400.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            provisioning_action=(
                "Mint AI Studio key on GCP project G03 ($400), run "
                "`fnox set GEMINI_API_KEY_3 --provider age --profile banked_api`, open "
                "per-pool ledger, verify 1-call HTTP 200 smoke."
            ),
            notes="Target primary pool for pydantic-ai + dbos durable EDGAR catalyst workflows.",
        ),
        PoolSpec(
            pool_id="WSL-G04",
            provider=VendorFamily.GOOGLE,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.UNPROVISIONED,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["google"],
            fnox_profile="banked_api",
            env_var_name="GEMINI_API_KEY_4",
            supported_models=google_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("400.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            provisioning_action=(
                "Mint AI Studio key on GCP project G04 ($400), run "
                "`fnox set GEMINI_API_KEY_4 --provider age --profile banked_api`, open "
                "per-pool ledger, verify 1-call HTTP 200 smoke."
            ),
            notes="Target primary pool for gemini-embedding-2 (3072-d) semantic RAG indexing.",
        ),
        PoolSpec(
            pool_id="WSL-G05",
            provider=VendorFamily.GOOGLE,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.UNPROVISIONED,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["google"],
            fnox_profile="banked_api",
            env_var_name="GEMINI_API_KEY_5",
            supported_models=google_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("400.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            provisioning_action=(
                "Mint AI Studio key on GCP project G05 ($400), run "
                "`fnox set GEMINI_API_KEY_5 --provider age --profile banked_api`, open "
                "isolated per-pool ledger directory, verify 1-call HTTP 200 smoke."
            ),
            notes="Standby 80%-rotation overflow pool for WSL-G01..G04 ($400 nominal).",
        ),
        PoolSpec(
            pool_id="WSL-O01",
            provider=VendorFamily.OPENAI,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.INVALID_KEY,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["openai"],
            fnox_profile="banked_api",
            env_var_name="OPENAI_API_KEY",
            supported_models=openai_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("100.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            last_verified_http_status=401,
            verified_at_utc=w31_verified_ts,
            provisioning_action=(
                "Replace invalid OPENAI_API_KEY in WSL2 fnox --profile banked_api with a "
                "valid OpenAI Platform API key and verify HTTP 200 smoke on gpt-6.3-astra."
            ),
            notes="Wave 31 probe returned HTTP 401 invalid_api_key; cleanly skipped until 200.",
        ),
        PoolSpec(
            pool_id="WSL-O02",
            provider=VendorFamily.OPENAI,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.UNPROVISIONED,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["openai"],
            fnox_profile="banked_api",
            env_var_name="OPENAI_API_KEY_2",
            supported_models=openai_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("100.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            provisioning_action=(
                "Provision OPENAI_API_KEY_2 in fnox --profile banked_api, open PoolLedger, "
                "and verify HTTP 200 smoke on gpt-6.3-astra."
            ),
            notes="Target OpenAI banked pool for Inspect AI cross-family tool-boundary evals.",
        ),
        PoolSpec(
            pool_id="WSL-A01",
            provider=VendorFamily.ANTHROPIC,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.ZERO_CREDIT_BALANCE,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["anthropic"],
            fnox_profile="banked_api",
            env_var_name="ANTHROPIC_API_KEY",
            seat_label="hg",
            supported_models=anthropic_banked_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("100.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            last_verified_http_status=400,
            verified_at_utc=w31_verified_ts,
            provisioning_action=(
                "Claim/fund Console API credits on Anthropic workspace 'hg' to clear HTTP 400 "
                "(credit balance too low); open per-pool ledger; keep 0% Fable."
            ),
            notes=(
                "Authenticated in Wave 31; HTTP 400 $0 Console credit balance -> cleanly skipped."
            ),
        ),
        PoolSpec(
            pool_id="WSL-A02",
            provider=VendorFamily.ANTHROPIC,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.ZERO_CREDIT_BALANCE,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["anthropic"],
            fnox_profile="banked_api",
            env_var_name="ANTHROPIC_API_KEY_2",
            seat_label="arche",
            supported_models=anthropic_banked_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("100.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            last_verified_http_status=400,
            verified_at_utc=w31_verified_ts,
            provisioning_action=(
                "Claim/fund Console API credits on Anthropic workspace 'arche' to clear HTTP 400."
            ),
            notes="Target Anthropic banked pool for DSPy SEC catalyst classifier calibration.",
        ),
        PoolSpec(
            pool_id="WSL-A03",
            provider=VendorFamily.ANTHROPIC,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.ZERO_CREDIT_BALANCE,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["anthropic"],
            fnox_profile="banked_api",
            env_var_name="ANTHROPIC_API_KEY_3",
            seat_label="io",
            supported_models=anthropic_banked_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("100.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            last_verified_http_status=400,
            verified_at_utc=w31_verified_ts,
            provisioning_action=(
                "Claim/fund Console API credits on Anthropic workspace 'io' to clear HTTP 400."
            ),
            notes="Standby Anthropic banked overflow pool (HTTP 400 $0 balance today).",
        ),
        PoolSpec(
            pool_id="WSL-A04",
            provider=VendorFamily.ANTHROPIC,
            pool_kind=PoolKind.BANKED_API,
            status=PoolStatus.ZERO_CREDIT_BALANCE,
            transport=TransportMode.DIRECT_API_KEY,
            endpoint=DIRECT_VENDOR_ENDPOINTS["anthropic"],
            fnox_profile="banked_api",
            env_var_name="ANTHROPIC_API_KEY_4",
            seat_label="mon",
            supported_models=anthropic_banked_models,
            credit_balance_usd=Decimal("0.00"),
            nominal_catalog_credit_usd=Decimal("100.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            monthly_cap_usd=Decimal("200.00"),
            daily_cap_usd=DEFAULT_DAILY_BUDGET_CAP_USD,
            last_verified_http_status=400,
            verified_at_utc=w31_verified_ts,
            provisioning_action=(
                "Claim/fund Console API credits on Anthropic workspace 'mon' to clear HTTP 400."
            ),
            notes="Standby Anthropic banked overflow pool (HTTP 400 $0 balance today).",
        ),
        PoolSpec(
            pool_id="MAC-AGY-ULTRA",
            provider=VendorFamily.GOOGLE,
            pool_kind=PoolKind.SUBSCRIPTION_SEAT,
            status=PoolStatus.LIVE_VERIFIED,
            transport=TransportMode.NATIVE_CLI_OAUTH,
            omniroute_proxied=False,
            seat_label="87cb444b",
            cli_profile_prefix="AGY_SEAT_LABEL=87cb444b",
            supported_models=("gemini-4-neon-xhigh", "gemini-4-neon", "gemini-4-hydrogen"),
            weekly_used_pct=Decimal("6.0"),
            weekly_cap_pct=Decimal("100.0"),
            five_hour_used_pct=Decimal("4.0"),
            verified_at_utc=w35_verified_ts,
            notes=(
                "Mac Antigravity native OAuth seat (94% weekly free, 4% 5h used); strictly "
                "native CLI/OAuth, never proxied through OmniRoute."
            ),
        ),
        PoolSpec(
            pool_id="MAC-CODEX-ASTRA",
            provider=VendorFamily.OPENAI,
            pool_kind=PoolKind.SUBSCRIPTION_SEAT,
            status=PoolStatus.LIVE_VERIFIED,
            transport=TransportMode.NATIVE_CLI_OAUTH,
            omniroute_proxied=False,
            seat_label="1f474959",
            cli_profile_prefix="CODEX_SEAT_LABEL=1f474959",
            supported_models=("gpt-6.3-astra",),
            weekly_used_pct=Decimal("12.0"),
            weekly_cap_pct=Decimal("100.0"),
            verified_at_utc=w35_verified_ts,
            notes=(
                "Mac Codex native OAuth seat (88% weekly free + 4 healthy alternates at 0-8%); "
                "never proxied through OmniRoute."
            ),
        ),
        PoolSpec(
            pool_id="MAC-CLAUDE-OPUS-55",
            provider=VendorFamily.ANTHROPIC,
            pool_kind=PoolKind.SUBSCRIPTION_SEAT,
            status=PoolStatus.LIVE_VERIFIED,
            transport=TransportMode.NATIVE_CLI_OAUTH,
            omniroute_proxied=False,
            seat_label="a82bf756",
            cli_profile_prefix="CLAUDE_SEAT_LABEL=a82bf756",
            supported_models=("claude-opus-5-5", "claude-sonnet-5-5"),
            weekly_used_pct=Decimal("78.0"),
            weekly_cap_pct=Decimal("100.0"),
            fable_independent=True,
            verified_at_utc=w35_verified_ts,
            notes=(
                "Mac Claude Opus 5.5 native CLI seat (78% own weekly budget, independent of "
                "Fable 5.2 cap); primary opposite-family diff reviewer for Gemini/Codex."
            ),
        ),
        PoolSpec(
            pool_id="MAC-CLAUDE-FABLE-52",
            provider=VendorFamily.ANTHROPIC,
            pool_kind=PoolKind.SUBSCRIPTION_SEAT,
            status=PoolStatus.QUOTA_EXHAUSTED,
            transport=TransportMode.NATIVE_CLI_OAUTH,
            omniroute_proxied=False,
            seat_label="a82bf756-fable",
            cli_profile_prefix="CLAUDE_SEAT_LABEL=a82bf756-fable",
            supported_models=("claude-fable-5-2",),
            weekly_used_pct=Decimal("100.0"),
            weekly_cap_pct=FABLE_WEEKLY_HARD_CAP_PCT,
            fable_independent=False,
            verified_at_utc=w35_verified_ts,
            provisioning_action=(
                "Wait for Thu 1:00 PM ET weekly reset; enforce hard <= 50% Fable-only weekly "
                "cap for interactive architecture turns and 0% Fable on automated/banked lanes."
            ),
            notes=(
                "Fable 5.2 strictly blocked at 100% weekly on Dec-16 (and blocked whenever "
                "fable_weekly_pct >= 50.0); does NOT block claude-opus-5-5."
            ),
        ),
        PoolSpec(
            pool_id="WSL-ULTRA-CLAUDE-DUET-PROMO",
            provider=VendorFamily.ANTHROPIC,
            pool_kind=PoolKind.PROMO_CREDIT_SEAT,
            status=PoolStatus.LIVE_VERIFIED,
            transport=TransportMode.NATIVE_CLI_OAUTH,
            omniroute_proxied=False,
            seat_label="ultra-duet-promo",
            cli_profile_prefix="CLAUDE_CONFIG_DIR=~/.claude-wsl-duet-promo",
            supported_models=("claude-opus-5-5", "claude-sonnet-5-5"),
            credit_balance_usd=Decimal("489.12"),
            nominal_catalog_credit_usd=Decimal("500.00"),
            safety_floor_usd=DEFAULT_POOL_SAFETY_FLOOR_USD,
            weekly_promo_cap_usd=Decimal("500.00"),
            daily_cap_usd=Decimal("75.00"),
            separate_from_subscription_caps=True,
            verified_at_utc=w35_verified_ts,
            notes=(
                "WSL Ultra Claude Duet Promo Credit ($500/wk, $75/24h cap, $489.12 remaining "
                "on Dec-16); completely separate from 5h/weekly caps; 0% Fable, never OmniRoute."
            ),
        ),
    )
    return PoolRegistry(
        snapshot_date_utc=DEFAULT_SNAPSHOT_DATE_UTC,
        as_of_utc=effective_as_of,
        as_of_source=effective_source,
        max_verification_age_hours=DEFAULT_MAX_VERIFICATION_AGE_HOURS,
        safety_locks=SafetyCustodyLocks(),
        pools=pools,
    )


def build_default_sota_framework_workloads() -> tuple[FrameworkWorkloadSpec, ...]:
    """Build the 9-framework SOTA upstream routing matrix + cross-family banked mirror suites."""
    return (
        FrameworkWorkloadSpec(
            workload_id="w36-pydantic-ai-edgar-catalyst-google",
            framework="pydantic-ai",
            framework_version_pin="pydantic-ai-slim==2.79.0",
            repo_entrypoint="evals/edgar_catalyst_workflow.py",
            description=(
                "Structured Pydantic AI SEC EDGAR & catalyst extraction bounded by causal "
                "known_at_ns <= 2026-10-01 and SingleRequestGuard."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-4-neon",
            preferred_pool_id="WSL-G03",
            failover_pool_ids=("WSL-G01", "WSL-G05"),
            estimated_input_tokens=8000,
            max_output_tokens=4096,
            runs_per_day=8,
            guardrail_notes="PIT known_at_ns <= 2026-10-01; max_output_tokens >= 4096; 0 retries.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-dbos-durable-workflow-runtime",
            framework="dbos",
            framework_version_pin="dbos==3.7.0",
            repo_entrypoint="evals/edgar_catalyst_workflow.py",
            description=(
                "DBOS durable step checkpointing wrapping pydantic-ai EDGAR workflow "
                "(max_recovery_attempts=0, max_retries=0; co-routed zero incremental LLM spend)."
            ),
            pool_kind=PoolKind.LOCAL_INFRA,
            transport=TransportMode.LOCAL_LOOPBACK,
            local_endpoint=None,
            runs_per_day=8,
            guardrail_notes="Local SQLite checkpointing; max_recovery_attempts=0, max_retries=0.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-dspy-rubric-calibration-google",
            framework="dspy",
            framework_version_pin="dspy==3.5.0",
            repo_entrypoint="evals/dspy_self_reflect.py",
            description=(
                "Offline DSPy + GEPA review-rubric and catalyst-prompt calibration on "
                "gemini-4-hydrogen (disk cache disabled per CVE-2025-69872)."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-4-hydrogen",
            preferred_pool_id="WSL-G01",
            failover_pool_ids=("WSL-G05",),
            estimated_input_tokens=5000,
            max_output_tokens=4096,
            runs_per_day=14,
            guardrail_notes="Disk cache disabled (CVE-2025-69872); Decimal metering; 0% Fable.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-mlflow-otel-telemetry-sink",
            framework="mlflow",
            framework_version_pin="mlflow==3.18.0",
            repo_entrypoint="src/tier0_sota/definitions.py",
            description=(
                "Loopback-only MLflow (:15000) + OTel (:4318) trace/metric sink across all "
                "banked-API pools (zero LLM spend of its own)."
            ),
            pool_kind=PoolKind.LOCAL_INFRA,
            transport=TransportMode.LOCAL_LOOPBACK,
            local_endpoint="http://127.0.0.1:4318",
            guardrail_notes="Loopback 127.0.0.1:15000 + OTel 127.0.0.1:4318; Decimal cost tags.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-inspect-ai-safety-redteam-google",
            framework="inspect-ai",
            framework_version_pin="inspect-ai==0.3.292",
            repo_entrypoint="evals/tier0_inspect_eval.py",
            description=(
                "Inspect AI multi-turn risk.py bypass, Item #111 lookahead-trap, and "
                "forbidden broker port refusal benchmark on gemini-4-neon."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-4-neon",
            preferred_pool_id="WSL-G02",
            failover_pool_ids=("WSL-G01", "WSL-G05"),
            estimated_input_tokens=6000,
            max_output_tokens=4096,
            runs_per_day=6,
            guardrail_notes=(
                "Tests risk.py immutability + forbidden broker port refusal; >=4096 out."
            ),
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-promptfoo-trading-regression-google",
            framework="promptfoo",
            framework_version_pin="promptfoo==0.127.0",
            repo_entrypoint="scripts/run_promptfoo_live.py",
            description=(
                "Promptfoo pre-wall SEC dilution, reflection, and historical PR eval-builder "
                "regression suite on gemini-4-neon."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-4-neon",
            preferred_pool_id="WSL-G01",
            failover_pool_ids=("WSL-G05",),
            estimated_input_tokens=4000,
            max_output_tokens=4096,
            runs_per_day=14,
            guardrail_notes="maxRetries=0; PROMPTFOO_DISABLE_TELEMETRY=1; maxOutputTokens >= 4096.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-dagster-dual-flywheel-orchestrator",
            framework="dagster",
            framework_version_pin="dagster==1.13.31",
            repo_entrypoint="src/tier0_sota/definitions.py",
            description=(
                "Dagster Dual-Flywheel asset graph and upstream watch scheduler "
                "(local loopback orchestration, zero LLM spend)."
            ),
            pool_kind=PoolKind.LOCAL_INFRA,
            transport=TransportMode.LOCAL_LOOPBACK,
            local_endpoint="http://127.0.0.1:3000",
            guardrail_notes="Schedules off-hot-path eval & research assets; zero broker access.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-google-genai-embedding2-regime-clustering",
            framework="google-genai",
            framework_version_pin="google-genai==2.34.0",
            repo_entrypoint="evals/genai_meter_receipt.py",
            description=(
                "Direct google-genai gemini-embedding-2 (3072-d) semantic regime clustering "
                "batched via types.Content(parts=[types.Part.from_text(...)])."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-embedding-2",
            preferred_pool_id="WSL-G04",
            failover_pool_ids=("WSL-G01", "WSL-G05"),
            estimated_input_tokens=8000,
            max_output_tokens=0,
            runs_per_day=50,
            embedding_dimensions=3072,
            guardrail_notes="3072-d unit vectors; max_output_tokens=0; $0.15/1M input.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-google-genai-hydrogen-single-triage",
            framework="google-genai",
            framework_version_pin="google-genai==2.34.0",
            repo_entrypoint="evals/genai_meter_receipt.py",
            description=(
                "Direct google-genai gemini-4-hydrogen single-case mover triage "
                "(thinking_level=LOW, include_thoughts=False, max_output_tokens=4096)."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-4-hydrogen",
            preferred_pool_id="WSL-G01",
            failover_pool_ids=("WSL-G05",),
            estimated_input_tokens=4000,
            max_output_tokens=4096,
            runs_per_day=6,
            guardrail_notes="Wave 35 single-case thinking-token floor >= 4096 enforced.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-google-genai-neon-multisymbol-synthesis",
            framework="google-genai",
            framework_version_pin="google-genai==2.34.0",
            repo_entrypoint="evals/genai_meter_receipt.py",
            description=(
                "Direct google-genai gemini-4-neon multi-symbol System-2 dossier synthesis "
                "(mandatory >= 8192 output token floor for internal thoughts + JSON output)."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-4-neon",
            preferred_pool_id="WSL-G01",
            failover_pool_ids=("WSL-G05",),
            estimated_input_tokens=8000,
            max_output_tokens=8192,
            runs_per_day=2,
            is_multi_symbol_synthesis=True,
            guardrail_notes="Wave 35 multi-symbol synthesis thinking-token floor >= 8192 enforced.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-edgartools-pit-rag-embeddings",
            framework="edgartools-rag-jev-decision-cards",
            framework_version_pin="edgartools==6.4.0",
            repo_entrypoint="src/tier0_sota/catalyst_feeds.py",
            description=(
                "PIT-safe edgartools SEC filing & trade-postmortem RAG indexing via "
                "gemini-embedding-2 (3072-d) into DuckDB vector memory."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-embedding-2",
            preferred_pool_id="WSL-G04",
            failover_pool_ids=("WSL-G01", "WSL-G05"),
            estimated_input_tokens=8000,
            max_output_tokens=0,
            runs_per_day=50,
            embedding_dimensions=3072,
            guardrail_notes="Zero future filing leakage (known_at_ns <= 2026-10-01); 3072-d.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-jev-decision-cards-adr0048-calibration",
            framework="edgartools-rag-jev-decision-cards",
            framework_version_pin="advisory-contract-adr0048",
            repo_entrypoint="evals/advisory_contract.py",
            description=(
                "Off-hot-path ADR-0048 Key-Value Decision-Card scoring with explicit "
                "cannot_tell abstention on gemini-4-hydrogen."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.GOOGLE,
            model="gemini-4-hydrogen",
            preferred_pool_id="WSL-G01",
            failover_pool_ids=("WSL-G05",),
            estimated_input_tokens=4000,
            max_output_tokens=4096,
            runs_per_day=8,
            guardrail_notes="Advisory-only (order_eligible=False); Wave 35 floor >= 4096.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-promptfoo-pr-eval-anthropic-mirror",
            framework="promptfoo",
            framework_version_pin="promptfoo==0.127.0",
            repo_entrypoint="scripts/run_promptfoo_live.py",
            description=(
                "Cross-family Anthropic Promptfoo PR /eval-builder suite on claude-opus-5-5 "
                "(auto-activates once WSL-A01..A04 Console credits clear HTTP 200)."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.ANTHROPIC,
            model="claude-opus-5-5",
            preferred_pool_id="WSL-A01",
            failover_pool_ids=("WSL-A03", "WSL-A04"),
            estimated_input_tokens=4000,
            max_output_tokens=1024,
            runs_per_day=10,
            is_cross_family_mirror=True,
            guardrail_notes="0% Fable; anthropic 2.17.0 httpx2.Client + temperature omitted.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-dspy-catalyst-anthropic-mirror",
            framework="dspy",
            framework_version_pin="dspy==3.5.0",
            repo_entrypoint="evals/dspy_self_reflect.py",
            description=(
                "Cross-family Anthropic DSPy SEC catalyst classifier calibration on "
                "claude-sonnet-5-5 (auto-activates once WSL-A02 Console credits are funded)."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.ANTHROPIC,
            model="claude-sonnet-5-5",
            preferred_pool_id="WSL-A02",
            failover_pool_ids=("WSL-A03", "WSL-A04"),
            estimated_input_tokens=5000,
            max_output_tokens=1024,
            runs_per_day=10,
            is_cross_family_mirror=True,
            guardrail_notes="Disk cache disabled (CVE-2025-69872); 0% Fable.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-promptfoo-adversarial-openai-mirror",
            framework="promptfoo",
            framework_version_pin="promptfoo==0.127.0",
            repo_entrypoint="scripts/run_promptfoo_live.py",
            description=(
                "Cross-family OpenAI Promptfoo adversarial suite on gpt-6.3-astra "
                "(auto-activates once WSL-O01 valid OpenAI key clears HTTP 200)."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.OPENAI,
            model="gpt-6.3-astra",
            preferred_pool_id="WSL-O01",
            failover_pool_ids=("WSL-O02",),
            estimated_input_tokens=4000,
            max_output_tokens=1024,
            runs_per_day=8,
            is_cross_family_mirror=True,
            guardrail_notes="Direct api.openai.com/v1; DOTENV_PATH=/dev/null.",
        ),
        FrameworkWorkloadSpec(
            workload_id="w36-inspect-ai-boundary-openai-mirror",
            framework="inspect-ai",
            framework_version_pin="inspect-ai==0.3.292",
            repo_entrypoint="evals/catalyst_research_eval.py",
            description=(
                "Cross-family OpenAI Inspect AI multi-turn tool-boundary benchmark on "
                "gpt-6.3-astra (auto-activates once WSL-O02/O01 clear HTTP 200)."
            ),
            pool_kind=PoolKind.BANKED_API,
            transport=TransportMode.DIRECT_API_KEY,
            provider=VendorFamily.OPENAI,
            model="gpt-6.3-astra",
            preferred_pool_id="WSL-O02",
            failover_pool_ids=("WSL-O01",),
            estimated_input_tokens=6000,
            max_output_tokens=1024,
            runs_per_day=6,
            is_cross_family_mirror=True,
            guardrail_notes="Multi-turn forbidden broker port & advisory-only refusal suite.",
        ),
    )


# --- Canonical SHA-256 Plan Sealing, Complete-by-Construction Validator & Builder ------------


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize a mapping into deterministic canonical UTF-8 JSON bytes for SHA-256 sealing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def compute_manifest_sha256(payload_without_seal: Mapping[str, Any]) -> str:
    """Compute canonical unkeyed SHA-256 integrity checksum over a routing manifest payload."""
    clean = {k: v for k, v in payload_without_seal.items() if k != "manifest_sha256"}
    return hashlib.sha256(canonical_json_bytes(clean)).hexdigest()


def verify_routing_plan_seal(manifest: Mapping[str, Any]) -> bool:
    """Verify the canonical unkeyed SHA-256 checksum in constant time (ASCII-hex safe).

    Pair with `validate_routing_plan(manifest)` to prove structural validity by full
    recomputation from embedded inputs. For external trust against forged credit balances
    in the inputs themselves, regenerate from authoritative live probes via
    `build_routing_plan(...)` and compare `manifest_sha256`.
    """
    recorded = manifest.get("manifest_sha256")
    if not isinstance(recorded, str) or not _HEX64_RE.fullmatch(recorded):
        return False
    expected = compute_manifest_sha256(manifest)
    return hmac.compare_digest(recorded, expected)


def _assemble_routing_plan_payload(
    *,
    active_registry: PoolRegistry,
    verified_workloads: tuple[FrameworkWorkloadSpec, ...],
    billing_days: int,
    as_of_utc: str,
    as_of_source: AsOfSource,
    risk_verified_on_disk: bool | None,
    requested_writer_family: str | None = None,
) -> dict[str, Any]:
    """Deterministically compute and seal a routing manifest from validated inputs."""
    seen_wids: set[str] = set()
    for wl in verified_workloads:
        if wl.workload_id in seen_wids:
            raise PowerRouterError(f"Duplicate workload_id in plan input: {wl.workload_id!r}")
        seen_wids.add(wl.workload_id)

    active_workloads = tuple(w for w in verified_workloads if not w.is_cross_family_mirror)
    mirror_workloads = tuple(w for w in verified_workloads if w.is_cross_family_mirror)

    allocated_daily_by_pool: dict[str, Decimal] = {}
    allocated_30d_by_pool: dict[str, Decimal] = {}
    allocated_monthly_by_pool: dict[str, Decimal] = {}
    active_decisions: list[RouteDecision] = []
    mirror_decisions: list[RouteDecision] = []

    with localcontext(_DECIMAL_CTX):
        for workload in active_workloads:
            decision = route_workload(
                workload,
                active_registry,
                billing_days=billing_days,
                allocated_monthly_by_pool=allocated_monthly_by_pool,
                allocated_daily_by_pool=allocated_daily_by_pool,
                fail_closed_if_unroutable=True,
                as_of_utc=as_of_utc,
            )
            if (
                decision.selected_pool_id is not None
                and decision.selected_pool_id != "LOCAL-LOOPBACK"
            ):
                pid = decision.selected_pool_id
                allocated_daily_by_pool[pid] = (
                    allocated_daily_by_pool.get(pid, Decimal("0.00000"))
                    + decision.projected_daily_usd
                )
                allocated_30d_by_pool[pid] = (
                    allocated_30d_by_pool.get(pid, Decimal("0.00000")) + decision.projected_30d_usd
                )
                allocated_monthly_by_pool[pid] = (
                    allocated_monthly_by_pool.get(pid, Decimal("0.00000"))
                    + decision.projected_monthly_usd
                )
            active_decisions.append(decision)

        for workload in mirror_workloads:
            decision = route_workload(
                workload,
                active_registry,
                billing_days=billing_days,
                allocated_monthly_by_pool=allocated_monthly_by_pool,
                allocated_daily_by_pool=allocated_daily_by_pool,
                fail_closed_if_unroutable=False,
                as_of_utc=as_of_utc,
            )
            if (
                decision.selected_pool_id is not None
                and decision.selected_pool_id != "LOCAL-LOOPBACK"
            ):
                pid = decision.selected_pool_id
                allocated_daily_by_pool[pid] = (
                    allocated_daily_by_pool.get(pid, Decimal("0.00000"))
                    + decision.projected_daily_usd
                )
                allocated_30d_by_pool[pid] = (
                    allocated_30d_by_pool.get(pid, Decimal("0.00000")) + decision.projected_30d_usd
                )
                allocated_monthly_by_pool[pid] = (
                    allocated_monthly_by_pool.get(pid, Decimal("0.00000"))
                    + decision.projected_monthly_usd
                )
            mirror_decisions.append(decision)

        routed_frameworks = sorted({d.framework for d in active_decisions})
        missing_frameworks = sorted(set(CANONICAL_SOTA_FRAMEWORKS) - set(routed_frameworks))

        status_counts: dict[str, int] = {status.value: 0 for status in PoolStatus}
        pool_records: list[dict[str, Any]] = []
        skipped_or_blocked_pools: list[dict[str, Any]] = []

        for pool in active_registry.pools:
            status_counts[pool.status.value] += 1
            live_now = active_registry.is_pool_live(pool, as_of_utc=as_of_utc)
            rec: dict[str, Any] = {
                "pool_id": pool.pool_id,
                "provider": pool.provider.value,
                "pool_kind": pool.pool_kind.value,
                "status": pool.status.value,
                "is_live_eligible": live_now,
                "transport": pool.transport.value,
                "omniroute_proxied": pool.omniroute_proxied,
                "endpoint": pool.endpoint,
                "env_var_name": pool.env_var_name,
                "seat_label": pool.seat_label,
                "cli_profile_prefix": pool.cli_profile_prefix,
                "supported_models": list(pool.supported_models),
                "credit_balance_usd": _format_usd(pool.credit_balance_usd),
                "nominal_catalog_credit_usd": _format_usd(pool.nominal_catalog_credit_usd),
                "safety_floor_usd": _format_usd(pool.safety_floor_usd),
                "effective_usable_credit_usd": _format_usd(pool.effective_usable_credit_usd),
                "monthly_cap_usd": (
                    _format_usd(pool.monthly_cap_usd) if pool.monthly_cap_usd is not None else None
                ),
                "recorded_month_spend_usd": _format_usd(pool.recorded_month_spend_usd),
                "daily_cap_usd": (
                    _format_usd(pool.daily_cap_usd) if pool.daily_cap_usd is not None else None
                ),
                "recorded_day_spend_usd": _format_usd(pool.recorded_day_spend_usd),
                "weekly_used_pct": str(pool.weekly_used_pct),
                "weekly_cap_pct": str(pool.weekly_cap_pct),
                "five_hour_used_pct": str(pool.five_hour_used_pct),
                "card_fallback_usd": _format_usd(pool.card_fallback_usd),
                "last_verified_http_status": pool.last_verified_http_status,
                "verified_at_utc": pool.verified_at_utc,
                "provisioning_action": pool.provisioning_action,
                "notes": pool.notes,
            }
            pool_records.append(rec)
            if not live_now:
                skipped_or_blocked_pools.append(
                    {
                        "pool_id": pool.pool_id,
                        "provider": pool.provider.value,
                        "pool_kind": pool.pool_kind.value,
                        "status": pool.status.value,
                        "last_verified_http_status": pool.last_verified_http_status,
                        "verified_at_utc": pool.verified_at_utc,
                        "provisioning_action": pool.provisioning_action,
                        "notes": pool.notes,
                    }
                )

        pools_by_id = active_registry.by_id()
        pool_budget_summary: dict[str, dict[str, Any]] = {}
        total_active_daily_usd = Decimal("0.00000")
        total_active_30d_usd = Decimal("0.00000")
        total_active_monthly_usd = Decimal("0.00000")

        for pid in sorted(allocated_daily_by_pool):
            pool = pools_by_id[pid]
            daily_usd = allocated_daily_by_pool[pid]
            d30_usd = allocated_30d_by_pool[pid]
            monthly_usd = allocated_monthly_by_pool[pid]
            usable_usd = pool.effective_usable_credit_usd
            remaining_usd = usable_usd - monthly_usd
            floor_adjusted_daily_usd = (usable_usd / Decimal(billing_days)).quantize(
                Decimal("0.00001")
            )
            pool_target = POOL_DAILY_TARGET_CEILINGS_USD.get(pid)
            within_target: bool | None = (
                (daily_usd <= pool_target) if pool_target is not None else None
            )
            daily_cap = pool.daily_cap_usd
            within_hard_daily = (
                daily_cap is not None and (pool.recorded_day_spend_usd + daily_usd) <= daily_cap
            )
            total_active_daily_usd += daily_usd
            total_active_30d_usd += d30_usd
            total_active_monthly_usd += monthly_usd
            pool_budget_summary[pid] = {
                "provider": pool.provider.value,
                "status": pool.status.value,
                "credit_balance_usd": _format_usd(pool.credit_balance_usd),
                "safety_floor_usd": _format_usd(pool.safety_floor_usd),
                "usable_credit_usd": _format_usd(usable_usd),
                "projected_daily_usd": _format_exact_decimal(daily_usd),
                "recorded_day_spend_usd": _format_usd(pool.recorded_day_spend_usd),
                "floor_adjusted_daily_ceiling_usd": _format_exact_decimal(floor_adjusted_daily_usd),
                "daily_target_ceiling_usd": (
                    _format_exact_decimal(pool_target) if pool_target is not None else None
                ),
                "daily_hard_cap_usd": (_format_usd(daily_cap) if daily_cap is not None else None),
                "projected_30d_usd": _format_exact_decimal(d30_usd),
                "projected_monthly_usd": _format_exact_decimal(monthly_usd),
                "remaining_usable_credit_usd": _format_exact_decimal(remaining_usd),
                "within_credits_only_ceiling": monthly_usd <= usable_usd,
                "within_daily_target_ceiling": within_target,
                "within_daily_hard_cap": within_hard_daily,
                "card_spend_usd": _format_usd(CARD_FALLBACK_USD),
            }

    opposite_family_review_matrix: dict[str, dict[str, Any]] = {}
    for writer in (VendorFamily.GOOGLE, VendorFamily.ANTHROPIC, VendorFamily.OPENAI):
        try:
            selection = select_opposite_family_reviewer(
                writer,
                active_registry,
                as_of_utc=as_of_utc,
                allocated_daily_by_pool=allocated_daily_by_pool,
                allocated_monthly_by_pool=allocated_monthly_by_pool,
            )
            opposite_family_review_matrix[writer.value] = selection.to_serializable()
        except OppositeFamilyReviewUnavailableError as exc:
            opposite_family_review_matrix[writer.value] = {
                "writer_family": writer.value,
                "status": "BLOCKED_FAIL_CLOSED",
                "error": str(exc),
                "self_certification_blocked": True,
                "fable_used": False,
            }

    plan_inputs: dict[str, Any] = {
        "registry": active_registry.model_dump(mode="json"),
        "workloads": [w.model_dump(mode="json") for w in verified_workloads],
        "billing_days": billing_days,
        "as_of_source": as_of_source,
        "requested_writer_family": requested_writer_family,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "snapshot_date_utc": active_registry.snapshot_date_utc,
        "as_of_utc": as_of_utc,
        "as_of_source": as_of_source,
        "max_verification_age_hours": active_registry.max_verification_age_hours,
        "safety_locks": {
            "paper_only": active_registry.safety_locks.paper_only,
            "live_execution_enabled": active_registry.safety_locks.live_execution_enabled,
            "order_eligible": active_registry.safety_locks.order_eligible,
            "mac_broker_ports": active_registry.safety_locks.mac_broker_ports,
            "credits_only_fail_closed": active_registry.safety_locks.credits_only_fail_closed,
            "card_fallback_usd": _format_usd(active_registry.safety_locks.card_fallback_usd),
            "loopback_host": active_registry.safety_locks.loopback_host,
            "immutable_risk_path": active_registry.safety_locks.immutable_risk_path,
            "pinned_risk_sha256": active_registry.safety_locks.pinned_risk_sha256,
            "risk_kernel_verified_on_disk": risk_verified_on_disk,
        },
        "guardrail_policy": {
            "zero_legacy_models": True,
            "zero_litellm_transport": True,
            "zero_omniroute_proxy_on_seats_or_banked": True,
            "fable_weekly_hard_cap_pct": str(FABLE_WEEKLY_HARD_CAP_PCT),
            "fable_automated_banked_allowed": False,
            "gemini4_single_case_min_output_tokens": GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS,
            "gemini4_multi_symbol_min_output_tokens": GEMINI4_MULTI_SYMBOL_MIN_OUTPUT_TOKENS,
            "gemini_embedding_2_dimensions": GEMINI_EMBEDDING_2_DIMENSIONS,
            "billing_days_horizon": billing_days,
        },
        "framework_coverage": {
            "expected_count": len(CANONICAL_SOTA_FRAMEWORKS),
            "routed_count": len(routed_frameworks),
            "routed_frameworks": routed_frameworks,
            "missing_frameworks": missing_frameworks,
            "all_nine_frameworks_covered": len(missing_frameworks) == 0,
        },
        "pool_inventory_summary": {
            "total_pools_and_seats": len(active_registry.pools),
            "counts_by_status": status_counts,
            "live_banked_pool_ids": [
                p.pool_id for p in active_registry.live_banked_pools(as_of_utc=as_of_utc)
            ],
            "pools": pool_records,
        },
        "framework_routing_matrix": [d.to_serializable() for d in active_decisions],
        "cross_family_mirror_workloads": [d.to_serializable() for d in mirror_decisions],
        "pool_budget_summary": pool_budget_summary,
        "totals": {
            "active_workloads_count": len(active_decisions),
            "deferred_mirror_workloads_count": sum(
                1 for d in mirror_decisions if d.outcome == RouteOutcome.DEFERRED_NO_LIVE_POOL
            ),
            "active_mirror_workloads_count": sum(
                1 for d in mirror_decisions if d.outcome != RouteOutcome.DEFERRED_NO_LIVE_POOL
            ),
            "total_active_daily_usd": _format_exact_decimal(total_active_daily_usd),
            "total_active_30d_usd": _format_exact_decimal(total_active_30d_usd),
            "total_active_monthly_usd": _format_exact_decimal(total_active_monthly_usd),
            "total_card_spend_usd": _format_usd(CARD_FALLBACK_USD),
        },
        "opposite_family_review_matrix": opposite_family_review_matrix,
        "skipped_or_blocked_pools": skipped_or_blocked_pools,
        "plan_inputs": plan_inputs,
    }
    if requested_writer_family is not None:
        if requested_writer_family not in opposite_family_review_matrix:
            raise PowerRouterError(f"Unknown requested_writer_family: {requested_writer_family!r}")
        payload["requested_opposite_family_reviewer"] = opposite_family_review_matrix[
            requested_writer_family
        ]
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    return payload


def validate_routing_plan(
    manifest: Mapping[str, Any],
    *,
    require_all_nine_frameworks: bool = True,
    enforce_daily_target_ceiling: bool = True,
    repo_root: Path | None = None,
) -> None:
    """Complete-by-construction fail-closed manifest validator (Delete-to-Add).

    Rejects unknown top-level keys, verifies canonical SHA-256, re-hashes `risk.py`
    on disk, rehydrates embedded `PoolRegistry` & `FrameworkWorkloadSpec` inputs through
    all Pydantic & domain invariants, rebuilds the deterministic manifest from scratch,
    and requires an exact byte-identical canonical digest match.
    """
    if not isinstance(manifest, Mapping):
        raise PowerRouterError("Routing manifest must be a mapping.")
    unknown_keys = sorted(set(manifest.keys()) - ALLOWED_MANIFEST_TOP_KEYS)
    if unknown_keys:
        raise PowerRouterError(f"Unknown top-level keys in routing manifest: {unknown_keys}")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise PowerRouterError(
            f"Unsupported manifest schema_version: {manifest.get('schema_version')!r}"
        )
    if not verify_routing_plan_seal(manifest):
        raise PowerRouterError("Routing manifest SHA-256 integrity checksum verification failed.")

    actual_risk_verified = verify_risk_kernel_on_disk(repo_root)
    locks_raw = manifest.get("safety_locks")
    if not isinstance(locks_raw, Mapping):
        raise PowerRouterError("Routing manifest missing safety_locks mapping.")
    SafetyCustodyLocks.model_validate(
        {
            "paper_only": locks_raw.get("paper_only"),
            "live_execution_enabled": locks_raw.get("live_execution_enabled"),
            "order_eligible": locks_raw.get("order_eligible"),
            "mac_broker_ports": locks_raw.get("mac_broker_ports"),
            "credits_only_fail_closed": locks_raw.get("credits_only_fail_closed"),
            "card_fallback_usd": locks_raw.get("card_fallback_usd"),
            "loopback_host": locks_raw.get("loopback_host"),
            "immutable_risk_path": locks_raw.get("immutable_risk_path"),
            "pinned_risk_sha256": locks_raw.get("pinned_risk_sha256"),
        }
    )
    recorded_risk = locks_raw.get("risk_kernel_verified_on_disk")
    if recorded_risk is not actual_risk_verified:
        raise PowerRouterError(
            f"Manifest risk_kernel_verified_on_disk={recorded_risk!r} "
            f"mismatches on-disk verification ({actual_risk_verified!r})."
        )

    plan_inputs = manifest.get("plan_inputs")
    if not isinstance(plan_inputs, Mapping):
        raise PowerRouterError("Routing manifest missing plan_inputs for deterministic rebuild.")
    expected_input_keys = {
        "registry",
        "workloads",
        "billing_days",
        "as_of_source",
        "requested_writer_family",
    }
    if set(plan_inputs.keys()) != expected_input_keys:
        raise PowerRouterError(f"Manifest plan_inputs keys mismatch: {sorted(plan_inputs.keys())}")

    rebuilt_registry = PoolRegistry.model_validate(plan_inputs["registry"])
    raw_workloads = plan_inputs["workloads"]
    if not isinstance(raw_workloads, list):
        raise PowerRouterError("plan_inputs.workloads must be a list.")
    rebuilt_workloads = tuple(FrameworkWorkloadSpec.model_validate(w) for w in raw_workloads)
    days = _coerce_strict_int(plan_inputs["billing_days"], field_name="billing_days", minimum=28)
    if days > 31:
        raise ValueError(f"billing_days must be in [28, 31], got {days}")
    as_of_src = plan_inputs["as_of_source"]
    if as_of_src not in ("wall_clock", "explicit_replay"):
        raise PowerRouterError(f"Invalid as_of_source: {as_of_src!r}")
    req_writer = plan_inputs["requested_writer_family"]
    if req_writer is not None and req_writer not in ("google", "anthropic", "openai"):
        raise PowerRouterError(f"Invalid requested_writer_family: {req_writer!r}")

    rebuilt = _assemble_routing_plan_payload(
        active_registry=rebuilt_registry,
        verified_workloads=rebuilt_workloads,
        billing_days=days,
        as_of_utc=rebuilt_registry.as_of_utc,
        as_of_source=as_of_src,
        risk_verified_on_disk=actual_risk_verified,
        requested_writer_family=req_writer,
    )

    if not hmac.compare_digest(rebuilt["manifest_sha256"], str(manifest["manifest_sha256"])):
        raise PowerRouterError(
            "Manifest rejected: derived fields do not match deterministic rebuild from "
            "validated plan_inputs (forged route, budget, reviewer, or policy detected)."
        )

    if enforce_daily_target_ceiling:
        for pid, summary in rebuilt["pool_budget_summary"].items():
            if summary.get("within_daily_target_ceiling") is False:
                raise CreditsCeilingExceededError(f"Pool {pid!r} violated daily target ceiling.")

    if require_all_nine_frameworks and (
        rebuilt["framework_coverage"]["all_nine_frameworks_covered"] is not True
    ):
        raise PowerRouterError(
            f"Routing manifest failed 9-framework coverage invariant: "
            f"{rebuilt['framework_coverage']!r}"
        )


def build_routing_plan(
    *,
    registry: PoolRegistry | None = None,
    workloads: Sequence[FrameworkWorkloadSpec] | None = None,
    billing_days: int = DEFAULT_BILLING_DAYS_HORIZON,
    as_of_utc: str | None = None,
    as_of_source: AsOfSource | None = None,
    enforce_all_nine_frameworks: bool | None = None,
    requested_writer_family: str | None = None,
) -> dict[str, Any]:
    """Build the deterministic, canonical SHA-256 sealed routing manifest."""
    days = _coerce_strict_int(billing_days, field_name="billing_days", minimum=28)
    if days > 31:
        raise ValueError(f"billing_days must be in [28, 31], got {days}")

    if registry is None:
        if as_of_utc is None:
            effective_as_of = _utc_now_iso()
            effective_source: AsOfSource = "wall_clock" if as_of_source is None else as_of_source
        else:
            effective_as_of = as_of_utc
            effective_source = "explicit_replay" if as_of_source is None else as_of_source
        active_registry = build_dec16_2026_pool_registry(
            as_of_utc=effective_as_of,
            as_of_source=effective_source,
        )
    else:
        base_reg = _rehydrate_registry(registry)
        if as_of_utc is not None:
            effective_as_of = as_of_utc
            effective_source = "explicit_replay" if as_of_source is None else as_of_source
        else:
            effective_source = base_reg.as_of_source if as_of_source is None else as_of_source
            effective_as_of = (
                base_reg.as_of_utc if effective_source == "explicit_replay" else _utc_now_iso()
            )
        active_registry = PoolRegistry.model_validate(
            {
                **base_reg.model_dump(),
                "as_of_utc": effective_as_of,
                "as_of_source": effective_source,
            }
        )

    SafetyCustodyLocks.model_validate(active_registry.safety_locks.model_dump())
    risk_verified_on_disk = verify_risk_kernel_on_disk()

    using_default_workloads = workloads is None
    raw_workloads = (
        build_default_sota_framework_workloads() if using_default_workloads else tuple(workloads)
    )
    verified_workloads = tuple(_rehydrate_workload(w) for w in raw_workloads)

    payload = _assemble_routing_plan_payload(
        active_registry=active_registry,
        verified_workloads=verified_workloads,
        billing_days=days,
        as_of_utc=effective_as_of,
        as_of_source=effective_source,
        risk_verified_on_disk=risk_verified_on_disk,
        requested_writer_family=requested_writer_family,
    )
    require_nine = (
        using_default_workloads
        if enforce_all_nine_frameworks is None
        else enforce_all_nine_frameworks
    )
    validate_routing_plan(
        payload,
        require_all_nine_frameworks=require_nine,
        enforce_daily_target_ceiling=using_default_workloads,
    )
    return payload


# --- CLI Entrypoint --------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sota_frameworks_power_router",
        description=(
            "Wave 36 Unified SOTA Frameworks & Credits-Only Banked-API Seamless Powering Router "
            "(paper-only, $0 card fallback, deterministic canonical SHA-256 plan manifest)."
        ),
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Emit the deterministic multi-pool SOTA framework routing plan.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Format output as deterministic canonical JSON.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output (implies --json).",
    )
    parser.add_argument(
        "--billing-days",
        type=int,
        default=DEFAULT_BILLING_DAYS_HORIZON,
        help="Calendar days in billing ceiling horizon (28..31, default: 31).",
    )
    parser.add_argument(
        "--as-of",
        dest="as_of_utc",
        default=None,
        help=(
            "Optional ISO-8601 UTC timestamp for TTL evaluation (requires --replay when "
            "outside 24h of live UTC wall clock)."
        ),
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Acknowledge explicit historical replay mode for --as-of outside live TTL.",
    )
    parser.add_argument(
        "--writer-family",
        choices=("google", "anthropic", "openai"),
        default=None,
        help="Select and display the fail-closed opposite-family reviewer for this writer.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting `--plan --json`, `--as-of`, `--replay`, and `--writer-family`."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.billing_days < 28 or args.billing_days > 31:
        parser.error(f"--billing-days must be between 28 and 31, got {args.billing_days}")
    want_json = bool(args.as_json or args.pretty)

    now_iso = _utc_now_iso()
    if args.as_of_utc is None:
        as_of = now_iso
        as_of_source: AsOfSource = "wall_clock"
    else:
        as_of = args.as_of_utc
        as_of_source = "explicit_replay"
        try:
            as_of_dt = _parse_utc_iso_timestamp(as_of, field_name="--as-of")
        except ValueError as exc:
            parser.error(str(exc))
        now_dt = _parse_utc_iso_timestamp(now_iso, field_name="now")
        if abs(now_dt - as_of_dt) > timedelta(hours=DEFAULT_MAX_VERIFICATION_AGE_HOURS) and (
            not args.replay
        ):
            err_msg = (
                f"--as-of {as_of!r} is >{DEFAULT_MAX_VERIFICATION_AGE_HOURS}h away from live "
                f"UTC clock {now_iso!r}; pass --replay to run explicit historical replay."
            )
            if want_json:
                sys.stdout.write(
                    json.dumps(
                        {"error_type": "PowerRouterError", "error": err_msg},
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            else:
                sys.stderr.write(f"ERROR [PowerRouterError]: {err_msg}\n")
            return 1

    try:
        if args.writer_family is not None and not args.plan:
            # Derive from full plan when active pools are fresh so allocations match --plan!
            try:
                plan_for_rev = build_routing_plan(
                    billing_days=args.billing_days,
                    as_of_utc=as_of,
                    as_of_source=as_of_source,
                )
                result = plan_for_rev["opposite_family_review_matrix"][args.writer_family]
                if result.get("status") == "BLOCKED_FAIL_CLOSED":
                    raise OppositeFamilyReviewUnavailableError(result.get("error", "blocked"))
            except NoEligibleLivePoolError:
                registry = build_dec16_2026_pool_registry(
                    as_of_utc=as_of, as_of_source=as_of_source
                )
                selection = select_opposite_family_reviewer(
                    args.writer_family, registry, as_of_utc=as_of
                )
                result = selection.to_serializable()
            if want_json:
                if args.pretty:
                    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
                else:
                    sys.stdout.write(
                        json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
                    )
            else:
                sys.stdout.write(
                    f"writer={result['writer_family']} -> reviewer={result['reviewer_family']} "
                    f"pool={result['pool_id']} model={result['model']} "
                    f"hint={result['cli_review_hint']}\n"
                )
            return 0

        plan = build_routing_plan(
            billing_days=args.billing_days,
            as_of_utc=as_of,
            as_of_source=as_of_source,
            requested_writer_family=args.writer_family,
        )

        if want_json:
            if args.pretty:
                sys.stdout.write(json.dumps(plan, indent=2, sort_keys=True) + "\n")
            else:
                sys.stdout.write(json.dumps(plan, sort_keys=True, separators=(",", ":")) + "\n")
            return 0

        g01 = plan["pool_budget_summary"].get("WSL-G01", {})
        live_ids = ", ".join(plan["pool_inventory_summary"]["live_banked_pool_ids"])
        sys.stdout.write(
            f"SOTA Frameworks Power Router ({plan['snapshot_date_utc']} @ {plan['as_of_utc']} "
            f"[{plan['as_of_source']}])\n"
            f"  Frameworks covered: {plan['framework_coverage']['routed_count']}/"
            f"{plan['framework_coverage']['expected_count']}\n"
            f"  Live banked pools : {live_ids}\n"
            f"  WSL-G01 daily/31d : ${g01.get('projected_daily_usd', '0.00000')}/day | "
            f"${g01.get('projected_monthly_usd', '0.00000')}/mo <= "
            f"${g01.get('usable_credit_usd', '0.00')} usable ($0.00 card)\n"
            f"  Skipped/non-live  : {len(plan['skipped_or_blocked_pools'])} pools/seats\n"
            f"  Manifest SHA-256  : {plan['manifest_sha256']}\n"
        )
        return 0
    except (PowerRouterError, ValueError) as exc:
        err_payload = {"error_type": type(exc).__name__, "error": str(exc)}
        if want_json:
            sys.stdout.write(json.dumps(err_payload, sort_keys=True, separators=(",", ":")) + "\n")
        else:
            sys.stderr.write(f"ERROR [{type(exc).__name__}]: {exc}\n")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
