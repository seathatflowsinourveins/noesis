"""Deterministic 3-Tier Multi-Account & Multi-Key Banked-API Failover Runtime (Wave 43F).

Thin, zero-self-invention runtime adapter composing strictly over:
- `evals.pr_review_eval_v2.meter_and_grade` (`WorstCaseDecimalBudgetGuard`,
  `validate_reviewer_model_policy`, `MIN_NEON_VISIBLE_HEADROOM_TOKENS=2048`), and
- `evals.decimal_meter` (`resolve_banked_api_transport`, `OMNIROUTE_EMERGENCY_FALLBACK=false`).

Fail-closed invariants (zero `assert` statements so `python` and `python -O` behave identically):
- Ordered 3-tier seamless failover across:
  1. Tier 1 — Healthy native subscription seats (decoupled `<= 50%` Fable-only weekly ceiling
     independent of `claude-opus-5-5`; strictly enforces MASTER standing account exclusions and
     never selects `"system"`).
  2. Tier 2 — Loopback `omniroute-direct` (`http://127.0.0.1:20128`,
     `OMNIROUTE_EMERGENCY_FALLBACK=false`) using explicit frontier slugs only (hard-blocks
     `combo/*`, `auto/*`, bare combo aliases such as `sota-workhorse-auto`, untrusted community
     namespaces, and `0%` Fable on banked lanes).
  3. Tier 3 — Direct official SDK multi-key pools (`GEMINI_API_KEY` + `_2.._5`,
     `ANTHROPIC_API_KEY` + `_2.._4`, `OPENAI_API_KEY` + `_2.._6`) with W42C `thinking_budget`
     visible-headroom enforcement (`max_output_tokens - thinking_budget >= 2048` on Neon).
- Atomic per-attempt reserve-then-settle via `WorstCaseDecimalBudgetGuard`: an unbilled
  `402`/`429`/`503`/`529` failure releases its reservation cleanly before rotating to the next
  candidate; an ambiguous billed/timeout failure settles conservatively at worst-case so cumulative
  spend mathematically cannot overshoot `budget_guard.cap_usd` (`$0.00000000` overshoot).
- Zero secret values are ever stored, logged, or emitted in errors or receipts.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from evals.decimal_meter import (
    BANKED_API_TRANSPORT_DIRECT,
    BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
    DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL,
    FORBIDDEN_GOOGLE_KEY_ENV_VARS,
    resolve_banked_api_transport,
)
from evals.pr_review_eval_v2.meter_and_grade import (
    FRONTIER_PRICING,
    LEGACY_OR_BANNED_MODEL_RE,
    MIN_NEON_VISIBLE_HEADROOM_TOKENS,
    MIN_THINKING_OUTPUT_TOKENS,
    QUANT_8,
    BudgetExhaustedError,
    BudgetReservation,
    WorstCaseDecimalBudgetGuard,
    validate_reviewer_model_policy,
)
from evals.tiers_review_policy import (
    CANONICAL_CARBON_MODEL,
    GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS,
)

ProviderName = Literal["openai", "google", "anthropic"]
AttemptOutcome = Literal[
    "succeeded",
    "skipped_seat_unavailable",
    "skipped_fable_cap",
    "skipped_missing_key",
    "skipped_budget",
    "failed_failover_released",
    "failed_failover_settled_worst_case",
]

ZERO_USD: Decimal = Decimal("0.00000000")
FABLE_WEEKLY_CAP_PCT: Decimal = Decimal("50.0")
SEAT_WEEKLY_CAP_PCT: Decimal = Decimal("100.0")
DEFAULT_NEON_THINKING_BUDGET: int = 3072
DEFAULT_NEON_MAX_OUTPUT_TOKENS: int = 5120

FAILOVER_HTTP_STATUSES: frozenset[int] = frozenset({402, 429, 503, 529})

EXCLUDE_PREFIXES_ENV: str = "ORCA_ACCOUNT_EXCLUDE_PREFIXES"
BANKED_API_EXCLUDE_PREFIXES_ENV: str = "BANKED_API_EXCLUDED_ACCOUNT_IDS"
_SAFE_EXCLUDE_PREFIX_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

# Owner-agnostic standing default: only 'system' is hardcoded in tracked source;
# host-specific standing exclusions load from ORCA_ACCOUNT_EXCLUDE_PREFIXES,
# BANKED_API_EXCLUDED_ACCOUNT_IDS, exclude_prefixes, or exclude_file.
MASTER_EXCLUDED_ACCOUNT_IDS: frozenset[str] = frozenset({"system"})

BANNED_OMNIROUTE_COMBO_NAMES: frozenset[str] = frozenset(
    {
        "auto",
        "combo",
        "sota-workhorse-auto",
        "sota-fast-eval-auto",
        "sota-adversary-cross-family",
        "sota-embedding-auto",
    }
)

BANNED_OMNIROUTE_NAMESPACES: frozenset[str] = frozenset(
    {
        "combo",
        "auto",
        "dva",
        "aihorde",
        "cfp",
        "ddgw",
        "mmcode",
        "unc",
        "veo-free",
        "veoaifree-web",
        "oauth",
        "openrouter",
        "bedrock",
        "vertex",
        "litellm",
    }
)

OMNIROUTE_PREFIX_BY_PROVIDER: Mapping[ProviderName, str] = MappingProxyType(
    {
        "google": "gemini",
        "openai": "openai",
        "anthropic": "anthropic",
    }
)

DIRECT_API_KEY_CHAINS: Mapping[ProviderName, tuple[str, ...]] = MappingProxyType(
    {
        "google": (
            "GEMINI_API_KEY",
            "GEMINI_API_KEY_2",
            "GEMINI_API_KEY_3",
            "GEMINI_API_KEY_4",
            "GEMINI_API_KEY_5",
        ),
        "anthropic": (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_API_KEY_2",
            "ANTHROPIC_API_KEY_3",
            "ANTHROPIC_API_KEY_4",
        ),
        "openai": (
            "OPENAI_API_KEY",
            "OPENAI_API_KEY_2",
            "OPENAI_API_KEY_3",
            "OPENAI_API_KEY_4",
            "OPENAI_API_KEY_5",
            "OPENAI_API_KEY_6",
        ),
    }
)

_INTERACTIVE_FABLE_MODEL_IDS: frozenset[str] = frozenset(
    {"claude-fable-5-2", "anthropic/claude-fable-5-2"}
)

_OMNIROUTE_SECRET_ENVS: tuple[str, ...] = (
    "OMNIROUTE_MASTER_API_KEY",
    "OMNIROUTE_API_KEY",
)

_SECRET_SCRUB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("[REDACTED_ANTHROPIC_KEY]", re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}")),
    ("[REDACTED_OPENAI_KEY]", re.compile(r"sk-(?:proj|live|test)-[A-Za-z0-9_-]{8,}")),
    ("[REDACTED_SK_KEY]", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}")),
    ("[REDACTED_GOOGLE_KEY]", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("[REDACTED_GOOGLE_AQ_KEY]", re.compile(r"(?<![A-Za-z0-9])AQ\.[A-Za-z0-9_-]{20,}")),
    ("[REDACTED_OAUTH_TOKEN]", re.compile(r"(?<![A-Za-z0-9])ya29\.[0-9A-Za-z_-]{16,}")),
    ("[REDACTED_AGE_KEY]", re.compile(r"AGE-SECRET-KEY-[0-9A-Za-z]+")),
    (
        "[REDACTED_GH_TOKEN]",
        re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{16,}"),
    ),
    ("[REDACTED_AUTH_HEADER]", re.compile(r"(?i)Authorization\s*:\s*\S+(?:\s+\S+)?")),
    ("[REDACTED_BEARER]", re.compile(r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("[REDACTED_HEADER_KEY]", re.compile(r"(?i)(?:x-api-key|api[_-]?key)\s*[:=]\s*[^\s,;\"']+")),
    ("[REDACTED_QUERY_KEY]", re.compile(r"(?i)([?&](?:api_?)?key=)[^\s&;\"']+")),
    ("[REDACTED_EMAIL]", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
)


class FailoverTier(StrEnum):
    """Canonical 3-tier execution hierarchy for ecosystem multi-account failover."""

    TIER1_SUBSCRIPTION_SEAT = "tier1_subscription_seat"
    TIER2_OMNIROUTE_DIRECT = "tier2_omniroute_direct"
    TIER3_DIRECT_SDK = "tier3_direct_sdk"


class FailoverPolicyError(ValueError):
    """Raised fail-closed when a candidate violates hard security/routing/model invariants."""


class ProviderCallFailure(RuntimeError):
    """Typed provider execution error carrying HTTP status and billing-ambiguity metadata."""

    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        unbilled: bool = True,
    ) -> None:
        if http_status is not None and (
            isinstance(http_status, bool) or not isinstance(http_status, int)
        ):
            raise ValueError("http_status must be an int or None")
        if type(unbilled) is not bool:
            raise ValueError("unbilled must be a strict bool")
        super().__init__(redact_sensitive_text(message))
        self.http_status: int | None = http_status
        self.unbilled: bool = unbilled


@dataclass(frozen=True, slots=True)
class FailoverCandidate:
    """One explicit candidate seat, OmniRoute slug, or direct SDK key slot in a failover chain."""

    tier: FailoverTier
    provider: ProviderName
    model_id: str
    pool_id: str
    effort_or_thinking: str = "high"
    max_output_tokens: int = MIN_THINKING_OUTPUT_TOKENS
    thinking_budget: int | None = None
    standalone_pr_review: bool = True
    account_id: str | None = None
    seat_status: str = "healthy"
    weekly_pct: Decimal | None = None
    fable_weekly_pct: Decimal | None = None
    api_key_env: str | None = None
    base_url: str | None = None


@dataclass(frozen=True, slots=True)
class ProviderCallResult:
    """Verified provider output and token usage returned by the caller-supplied invoker."""

    output_text: str
    prompt_tokens: int
    billed_output_tokens: int
    cached_tokens: int = 0
    finish_reason: str = "stop"
    model_returned: str | None = None


@dataclass(frozen=True, slots=True)
class FailoverAttemptRecord:
    """Redacted per-attempt audit record (zero secret values, exact 8-decimal USD)."""

    attempt_index: int
    tier: FailoverTier
    pool_id: str
    model_id: str
    credential_label: str
    outcome: AttemptOutcome
    http_status: int | None
    reserved_usd: str
    settled_list_usd: str
    settled_effective_usd: str
    reason: str


@dataclass(frozen=True, slots=True)
class FailoverExecutionReceipt:
    """Final machine-auditable receipt proving zero-overshoot seamless failover."""

    succeeded: bool
    selected_candidate: FailoverCandidate | None
    result: ProviderCallResult | None
    attempts: tuple[FailoverAttemptRecord, ...]
    total_spent_list_usd: Decimal
    total_spent_effective_usd: Decimal
    budget_cap_usd: Decimal
    budget_available_usd: Decimal
    overshoot_usd: Decimal


class AllCandidatesExhaustedError(RuntimeError):
    """Raised when every candidate in the 3-tier chain was skipped or failed over."""

    def __init__(self, message: str, *, receipt: FailoverExecutionReceipt) -> None:
        super().__init__(redact_sensitive_text(message))
        self.receipt: FailoverExecutionReceipt = receipt


def redact_sensitive_text(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
) -> str:
    """Scrub potential API keys, OAuth tokens, query keys, auth headers, emails, and env secrets."""
    cleaned = str(text)
    if extra_secrets:
        ordered_secrets = sorted(
            {s for s in extra_secrets if isinstance(s, str) and len(s) >= 8},
            key=len,
            reverse=True,
        )
        for secret in ordered_secrets:
            cleaned = cleaned.replace(secret, "[REDACTED_ENV_SECRET]")
    for replacement, pattern in _SECRET_SCRUB_PATTERNS:
        if replacement == "[REDACTED_QUERY_KEY]":
            cleaned = pattern.sub(r"\1[REDACTED_QUERY_KEY]", cleaned)
        else:
            cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def _collect_configured_secrets(source: Mapping[str, str]) -> tuple[str, ...]:
    """Collect non-empty configured API key values (len >= 8) solely for in-memory scrubbing."""
    env_names: list[str] = [
        *_OMNIROUTE_SECRET_ENVS,
        *FORBIDDEN_GOOGLE_KEY_ENV_VARS,
    ]
    for chain in DIRECT_API_KEY_CHAINS.values():
        env_names.extend(chain)
    secrets: list[str] = []
    for name in env_names:
        val = str(source.get(name, "")).strip()
        if len(val) >= 8:
            secrets.append(val)
    return tuple(secrets)


def _validate_pct(value: Decimal | None, *, field_name: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Decimal) or not value.is_finite():
        raise FailoverPolicyError(f"{field_name} must be a finite Decimal or None")
    if value < Decimal("0") or value > Decimal("100"):
        raise FailoverPolicyError(f"{field_name} must be within [0, 100], got {value}")
    return value


def _parse_exclude_tokens(raw_text: str) -> tuple[str, ...]:
    tokens: list[str] = []
    for raw_line in raw_text.splitlines():
        body = raw_line.split("#", 1)[0].strip()
        if not body:
            continue
        for piece in re.split(r"[\s,]+", body):
            cleaned = piece.strip()
            if cleaned:
                tokens.append(cleaned)
    return tuple(tokens)


def load_exclude_prefixes_file(path: Path | str) -> tuple[str, ...]:
    """Load local standing account exclusion prefixes from a file (fail-closed)."""
    file_path = Path(path).expanduser()
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FailoverPolicyError(f"Unable to read exclude_file {file_path}: {exc}") from exc
    return _parse_exclude_tokens(raw_text)


def resolve_excluded_account_ids(
    *,
    env: Mapping[str, str] | None = None,
    exclude_prefixes: Sequence[str] = (),
    exclude_file: Path | str | None = None,
) -> frozenset[str]:
    """Resolve standing excluded account prefixes from defaults + env + explicit args/file."""
    source = os.environ if env is None else env
    prefixes: set[str] = set(MASTER_EXCLUDED_ACCOUNT_IDS)
    raw_items: list[str] = []
    for env_key in (EXCLUDE_PREFIXES_ENV, BANKED_API_EXCLUDE_PREFIXES_ENV):
        raw = source.get(env_key, "")
        if isinstance(raw, str) and raw.strip():
            raw_items.extend(_parse_exclude_tokens(raw))
    if exclude_file is not None:
        raw_items.extend(load_exclude_prefixes_file(exclude_file))
    raw_items.extend(exclude_prefixes)
    for item in raw_items:
        if not isinstance(item, str):
            raise FailoverPolicyError(
                f"exclude_prefixes entries must be str, got {type(item).__name__}"
            )
        cleaned = item.strip().lower()
        if not cleaned:
            raise FailoverPolicyError("exclude_prefixes entries must be non-empty")
        if "@" in cleaned or not _SAFE_EXCLUDE_PREFIX_RE.fullmatch(cleaned):
            raise FailoverPolicyError(
                "exclude_prefixes entry must be an account ID prefix or 'system' "
                "(no emails or whitespace)"
            )
        prefixes.add(cleaned)
    return frozenset(prefixes)


def _is_master_excluded_account(
    account_id: str,
    *,
    excluded_ids: frozenset[str] = MASTER_EXCLUDED_ACCOUNT_IDS,
) -> bool:
    norm = account_id.strip().lower()
    if not norm:
        return True
    if norm in excluded_ids or "system" in norm:
        return True
    return any(norm.startswith(excluded) for excluded in excluded_ids)


def _is_fable_slug(model_id: str) -> bool:
    return "fable" in model_id.strip().lower()


def _reject_banned_route_or_legacy(model_id: str, *, allow_interactive_fable: bool) -> str:
    """Hard-block combo/*, bare combos, auto/*, untrusted namespaces, and legacy model families."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise FailoverPolicyError("model_id must be a non-empty string")
    clean = model_id.strip()
    if any(ch.isspace() or ord(ch) < 0x20 for ch in clean):
        raise FailoverPolicyError(f"model_id contains invalid whitespace/control chars: {clean!r}")
    lowered = clean.lower()
    if lowered in BANNED_OMNIROUTE_COMBO_NAMES:
        raise FailoverPolicyError(
            f"Opaque combo/auto alias {clean!r} is hard-blocked (explicit frontier model IDs only)"
        )
    if "/" in lowered:
        namespace, rest = lowered.split("/", 1)
        if namespace in BANNED_OMNIROUTE_NAMESPACES:
            raise FailoverPolicyError(
                f"Forbidden namespace {namespace!r} in model_id {clean!r} "
                "(explicit paid frontier namespaces only)"
            )
        if rest in BANNED_OMNIROUTE_COMBO_NAMES:
            raise FailoverPolicyError(f"Forbidden combo target {clean!r}")
    if "combo/" in lowered or "auto/" in lowered:
        raise FailoverPolicyError(f"combo/* and auto/* routing slugs are hard-blocked: {clean!r}")
    if _is_fable_slug(clean):
        if not allow_interactive_fable:
            raise FailoverPolicyError(
                f"Fable model {clean!r} is strictly forbidden on banked/OmniRoute lanes (0% Fable)"
            )
        if lowered not in _INTERACTIVE_FABLE_MODEL_IDS:
            raise FailoverPolicyError(
                f"Unapproved or retired Fable model rejected on Tier 1: {clean!r}"
            )
        return lowered
    if LEGACY_OR_BANNED_MODEL_RE.search(clean):
        raise FailoverPolicyError(f"Legacy or banned model rejected: {clean!r}")
    return clean


def canonicalize_pricing_model_id(
    model_id: str,
    *,
    provider: ProviderName,
    allow_interactive_fable: bool = False,
) -> str:
    """Validate and map explicit slug to the canonical key in `meter_and_grade.FRONTIER_PRICING`."""
    clean = _reject_banned_route_or_legacy(
        model_id,
        allow_interactive_fable=allow_interactive_fable,
    )
    if _is_fable_slug(clean):
        if provider != "anthropic":
            raise FailoverPolicyError(
                f"Fable model {clean!r} belongs to anthropic, not {provider!r}"
            )
        return "claude-fable-5-2"

    lowered = clean.lower()
    if lowered in FRONTIER_PRICING:
        canonical = lowered
    elif provider == "google" and lowered.startswith(("gemini/", "google/")):
        leaf = lowered.split("/", 1)[1]
        if leaf not in FRONTIER_PRICING:
            raise FailoverPolicyError(f"Unregistered Google frontier model: {model_id!r}")
        canonical = leaf
    elif provider == "openai" and "/" not in lowered and f"openai/{lowered}" in FRONTIER_PRICING:
        canonical = f"openai/{lowered}"
    elif (
        provider == "anthropic"
        and "/" not in lowered
        and f"anthropic/{lowered}" in FRONTIER_PRICING
    ):
        canonical = f"anthropic/{lowered}"
    else:
        raise FailoverPolicyError(
            f"Model {model_id!r} is not an approved frontier model for provider {provider!r}"
        )

    expected_prefix_map: Mapping[ProviderName, tuple[str, ...]] = {
        "google": ("gemini-",),
        "openai": ("openai/",),
        "anthropic": ("anthropic/",),
    }
    if not canonical.startswith(expected_prefix_map[provider]):
        raise FailoverPolicyError(
            f"Provider mismatch: {provider!r} cannot execute canonical model {canonical!r}"
        )
    return canonical


def resolve_available_direct_keys(
    provider: ProviderName,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return ordered env-var NAMES (never values) present and non-empty for a Tier 3 provider."""
    if provider not in DIRECT_API_KEY_CHAINS:
        raise FailoverPolicyError(f"Unsupported provider: {provider!r}")
    source = os.environ if env is None else env
    return tuple(
        key_name
        for key_name in DIRECT_API_KEY_CHAINS[provider]
        if str(source.get(key_name, "")).strip()
    )


def validate_candidate_policy(
    candidate: FailoverCandidate,
    *,
    env: Mapping[str, str] | None = None,
    exclude_prefixes: Sequence[str] = (),
    exclude_file: Path | str | None = None,
) -> str:
    """Validate hard fail-closed policy invariants for a candidate; return canonical pricing ID.

    Raises `FailoverPolicyError` immediately on any security, routing, exclusion, legacy-model,
    banked-Fable, or Gemini-4 thinking-headroom violation.
    """
    if not isinstance(candidate.pool_id, str) or not candidate.pool_id.strip():
        raise FailoverPolicyError("candidate.pool_id must be non-empty")
    if candidate.provider not in DIRECT_API_KEY_CHAINS:
        raise FailoverPolicyError(f"Unsupported provider: {candidate.provider!r}")

    allow_tier1_fable = candidate.tier == FailoverTier.TIER1_SUBSCRIPTION_SEAT
    pricing_id = canonicalize_pricing_model_id(
        candidate.model_id,
        provider=candidate.provider,
        allow_interactive_fable=allow_tier1_fable,
    )

    if pricing_id == "claude-fable-5-2":
        if (
            isinstance(candidate.max_output_tokens, bool)
            or not isinstance(candidate.max_output_tokens, int)
            or candidate.max_output_tokens < MIN_THINKING_OUTPUT_TOKENS
        ):
            raise FailoverPolicyError(
                f"claude-fable-5-2 requires max_output_tokens >= {MIN_THINKING_OUTPUT_TOKENS}"
            )
    else:
        try:
            validate_reviewer_model_policy(
                pricing_id,
                max_output_tokens=candidate.max_output_tokens,
                effort_or_thinking=candidate.effort_or_thinking,
                standalone_pr_review=candidate.standalone_pr_review,
                thinking_budget=candidate.thinking_budget,
            )
        except ValueError as exc:
            raise FailoverPolicyError(str(exc)) from exc
        if (
            candidate.standalone_pr_review
            and pricing_id == CANONICAL_CARBON_MODEL
            and (
                isinstance(candidate.max_output_tokens, bool)
                or not isinstance(candidate.max_output_tokens, int)
                or candidate.max_output_tokens < GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS
            )
        ):
            raise FailoverPolicyError(
                f"Standalone PR review on {CANONICAL_CARBON_MODEL!r} requires "
                f"max_output_tokens >= {GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS} "
                f"(got {candidate.max_output_tokens}; fail-closed)"
            )

    source = os.environ if env is None else env

    if candidate.tier == FailoverTier.TIER1_SUBSCRIPTION_SEAT:
        if not isinstance(candidate.account_id, str) or not candidate.account_id.strip():
            raise FailoverPolicyError("Tier 1 subscription seat requires a redacted account_id")
        excluded_ids = resolve_excluded_account_ids(
            env=source,
            exclude_prefixes=exclude_prefixes,
            exclude_file=exclude_file,
        )
        if _is_master_excluded_account(candidate.account_id, excluded_ids=excluded_ids):
            raise FailoverPolicyError(
                f"Account {candidate.account_id!r} is forbidden by MASTER standing exclusions"
            )
        _validate_pct(candidate.weekly_pct, field_name="weekly_pct")
        _validate_pct(candidate.fable_weekly_pct, field_name="fable_weekly_pct")
        return pricing_id

    if candidate.tier == FailoverTier.TIER2_OMNIROUTE_DIRECT:
        expected_prefix = f"{OMNIROUTE_PREFIX_BY_PROVIDER[candidate.provider]}/"
        if not candidate.model_id.strip().lower().startswith(expected_prefix):
            raise FailoverPolicyError(
                f"Tier 2 omniroute-direct requires explicit {expected_prefix!r} slug, "
                f"got {candidate.model_id!r}"
            )
        try:
            resolve_banked_api_transport(
                mode=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
                model=candidate.model_id,
                base_url=candidate.base_url or DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL,
                env=source,
            )
        except (PermissionError, ValueError) as exc:
            raise FailoverPolicyError(str(exc)) from exc
        return pricing_id

    # Tier 3 — direct official SDK multi-key pool
    allowed_keys = DIRECT_API_KEY_CHAINS[candidate.provider]
    if candidate.api_key_env not in allowed_keys:
        raise FailoverPolicyError(
            f"Tier 3 direct candidate for {candidate.provider!r} requires api_key_env in "
            f"{allowed_keys}, got {candidate.api_key_env!r}"
        )
    if candidate.provider == "google":
        forbidden_present = [
            name for name in FORBIDDEN_GOOGLE_KEY_ENV_VARS if str(source.get(name, "")).strip()
        ]
        if forbidden_present:
            raise FailoverPolicyError(
                f"Refusing Tier 3 Google direct call while forbidden env(s) set: "
                f"{', '.join(forbidden_present)}"
            )
    try:
        resolve_banked_api_transport(
            mode=BANKED_API_TRANSPORT_DIRECT,
            model=candidate.model_id,
            env=source,
        )
    except (PermissionError, ValueError) as exc:
        raise FailoverPolicyError(str(exc)) from exc
    return pricing_id


def _credential_label(candidate: FailoverCandidate) -> str:
    if candidate.tier == FailoverTier.TIER1_SUBSCRIPTION_SEAT:
        return f"seat:{(candidate.account_id or 'unknown')[:8]}"
    if candidate.tier == FailoverTier.TIER2_OMNIROUTE_DIRECT:
        return f"omniroute:{candidate.pool_id}"
    return f"env:{candidate.api_key_env or 'unset'}"


def build_default_3tier_chain(
    *,
    tier1_seats: Sequence[FailoverCandidate] = (),
    env: Mapping[str, str] | None = None,
    include_tier2_omniroute: bool = True,
    include_tier3_direct: bool = True,
    omniroute_base_url: str = DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL,
) -> tuple[FailoverCandidate, ...]:
    """Build deterministic Tier 1 -> Tier 2 (OmniRoute 13-key) -> Tier 3 (direct SDK) chain."""
    chain: list[FailoverCandidate] = []
    for seat in tier1_seats:
        if seat.tier != FailoverTier.TIER1_SUBSCRIPTION_SEAT:
            raise FailoverPolicyError(
                f"tier1_seats entries must use {FailoverTier.TIER1_SUBSCRIPTION_SEAT.value}"
            )
        chain.append(seat)

    if include_tier2_omniroute:
        chain.extend(
            (
                FailoverCandidate(
                    tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
                    provider="openai",
                    model_id="openai/gpt-6.3-astra",
                    pool_id="OMNI-OPENAI-6X",
                    effort_or_thinking="high",
                    max_output_tokens=MIN_THINKING_OUTPUT_TOKENS,
                    base_url=omniroute_base_url,
                ),
                FailoverCandidate(
                    tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
                    provider="google",
                    model_id="gemini/gemini-4-neon",
                    pool_id="OMNI-GEMINI-5X",
                    effort_or_thinking="medium",
                    max_output_tokens=DEFAULT_NEON_MAX_OUTPUT_TOKENS,
                    thinking_budget=DEFAULT_NEON_THINKING_BUDGET,
                    base_url=omniroute_base_url,
                ),
                FailoverCandidate(
                    tier=FailoverTier.TIER2_OMNIROUTE_DIRECT,
                    provider="anthropic",
                    model_id="anthropic/claude-opus-5-5",
                    pool_id="OMNI-ANTHROPIC-2X",
                    effort_or_thinking="adaptive",
                    max_output_tokens=MIN_THINKING_OUTPUT_TOKENS,
                    base_url=omniroute_base_url,
                ),
            )
        )

    if include_tier3_direct:
        google_present = set(resolve_available_direct_keys("google", env=env))
        for slot_idx, key_env in enumerate(DIRECT_API_KEY_CHAINS["google"], start=1):
            if key_env not in google_present:
                continue
            chain.append(
                FailoverCandidate(
                    tier=FailoverTier.TIER3_DIRECT_SDK,
                    provider="google",
                    model_id="gemini-4-neon",
                    pool_id=f"WSL-G{slot_idx:02d}",
                    effort_or_thinking="medium",
                    max_output_tokens=DEFAULT_NEON_MAX_OUTPUT_TOKENS,
                    thinking_budget=DEFAULT_NEON_THINKING_BUDGET,
                    api_key_env=key_env,
                )
            )
        openai_present = set(resolve_available_direct_keys("openai", env=env))
        for slot_idx, key_env in enumerate(DIRECT_API_KEY_CHAINS["openai"], start=1):
            if key_env not in openai_present:
                continue
            chain.append(
                FailoverCandidate(
                    tier=FailoverTier.TIER3_DIRECT_SDK,
                    provider="openai",
                    model_id="openai/gpt-6.3-astra",
                    pool_id=f"WSL-O{slot_idx:02d}",
                    effort_or_thinking="high",
                    max_output_tokens=MIN_THINKING_OUTPUT_TOKENS,
                    api_key_env=key_env,
                )
            )
        anthropic_present = set(resolve_available_direct_keys("anthropic", env=env))
        for slot_idx, key_env in enumerate(DIRECT_API_KEY_CHAINS["anthropic"], start=1):
            if key_env not in anthropic_present:
                continue
            chain.append(
                FailoverCandidate(
                    tier=FailoverTier.TIER3_DIRECT_SDK,
                    provider="anthropic",
                    model_id="anthropic/claude-opus-5-5",
                    pool_id=f"WSL-A{slot_idx:02d}",
                    effort_or_thinking="adaptive",
                    max_output_tokens=MIN_THINKING_OUTPUT_TOKENS,
                    api_key_env=key_env,
                )
            )

    return tuple(chain)


def _compute_overshoot(budget_guard: WorstCaseDecimalBudgetGuard) -> Decimal:
    over = (budget_guard.spent_list_usd - budget_guard.cap_usd).quantize(QUANT_8)
    return over if over > ZERO_USD else ZERO_USD


def execute_with_3tier_failover(
    candidates: Sequence[FailoverCandidate],
    *,
    budget_guard: WorstCaseDecimalBudgetGuard,
    estimated_input_tokens: int,
    invoker: Callable[[FailoverCandidate], ProviderCallResult],
    env: Mapping[str, str] | None = None,
    exclude_prefixes: Sequence[str] = (),
    exclude_file: Path | str | None = None,
) -> FailoverExecutionReceipt:
    """Execute one request across the ordered 3-tier chain with atomic reserve-then-settle.

    Hard policy violations (`combo/*`, `sota-workhorse-auto`, `auto/*`, legacy models, `0%` Fable
    on banked lanes, `< 2048` Neon visible headroom, `OMNIROUTE_EMERGENCY_FALLBACK != false`,
    non-loopback OmniRoute, MASTER-excluded accounts) ALWAYS fail closed via `FailoverPolicyError`
    before any request is dispatched.

    Operational capacity/availability failures (unhealthy/exhausted Tier 1 seat, Tier 1 Fable
    `>= 50%`, missing Tier 3 key env, insufficient remaining budget for a high-cost tier, or HTTP
    `402`/`429`/`503`/`529`) release unused reservations cleanly and rotate to the next candidate.
    """
    if not candidates:
        raise FailoverPolicyError("candidates must contain at least one FailoverCandidate")
    if (
        isinstance(estimated_input_tokens, bool)
        or not isinstance(estimated_input_tokens, int)
        or estimated_input_tokens <= 0
    ):
        raise FailoverPolicyError("estimated_input_tokens must be a positive int")

    source = os.environ if env is None else env
    configured_secrets = _collect_configured_secrets(source)

    # Pre-flight validate EVERY candidate's hard security/model/transport invariants upfront.
    validated_pairs: list[tuple[FailoverCandidate, str]] = [
        (
            cand,
            validate_candidate_policy(
                cand,
                env=source,
                exclude_prefixes=exclude_prefixes,
                exclude_file=exclude_file,
            ),
        )
        for cand in candidates
    ]

    attempts: list[FailoverAttemptRecord] = []
    cooldown_keys: set[tuple[FailoverTier, str, str]] = set()

    for idx, (cand, pricing_id) in enumerate(validated_pairs, start=1):
        cred_label = _credential_label(cand)
        dedup_key = (cand.tier, cand.pool_id, cred_label)
        if dedup_key in cooldown_keys:
            attempts.append(
                FailoverAttemptRecord(
                    attempt_index=idx,
                    tier=cand.tier,
                    pool_id=cand.pool_id,
                    model_id=cand.model_id,
                    credential_label=cred_label,
                    outcome="skipped_seat_unavailable",
                    http_status=None,
                    reserved_usd=f"{ZERO_USD:.8f}",
                    settled_list_usd=f"{ZERO_USD:.8f}",
                    settled_effective_usd=f"{ZERO_USD:.8f}",
                    reason="pool/credential in per-run failover cooldown after prior error",
                )
            )
            continue

        # Tier 1 operational seat & decoupled <= 50% Fable gating
        if cand.tier == FailoverTier.TIER1_SUBSCRIPTION_SEAT:
            if cand.seat_status.strip().lower() != "healthy":
                attempts.append(
                    FailoverAttemptRecord(
                        attempt_index=idx,
                        tier=cand.tier,
                        pool_id=cand.pool_id,
                        model_id=cand.model_id,
                        credential_label=cred_label,
                        outcome="skipped_seat_unavailable",
                        http_status=None,
                        reserved_usd=f"{ZERO_USD:.8f}",
                        settled_list_usd=f"{ZERO_USD:.8f}",
                        settled_effective_usd=f"{ZERO_USD:.8f}",
                        reason=redact_sensitive_text(
                            f"Tier 1 seat status={cand.seat_status!r} != 'healthy'",
                            extra_secrets=configured_secrets,
                        ),
                    )
                )
                continue
            if pricing_id == "claude-fable-5-2" and (
                cand.fable_weekly_pct is None or cand.fable_weekly_pct >= FABLE_WEEKLY_CAP_PCT
            ):
                attempts.append(
                    FailoverAttemptRecord(
                        attempt_index=idx,
                        tier=cand.tier,
                        pool_id=cand.pool_id,
                        model_id=cand.model_id,
                        credential_label=cred_label,
                        outcome="skipped_fable_cap",
                        http_status=None,
                        reserved_usd=f"{ZERO_USD:.8f}",
                        settled_list_usd=f"{ZERO_USD:.8f}",
                        settled_effective_usd=f"{ZERO_USD:.8f}",
                        reason=(
                            f"Fable-only <= {FABLE_WEEKLY_CAP_PCT}% weekly cap enforced "
                            f"(fable_weekly_pct={cand.fable_weekly_pct})"
                        ),
                    )
                )
                continue
            if cand.weekly_pct is not None and cand.weekly_pct >= SEAT_WEEKLY_CAP_PCT:
                attempts.append(
                    FailoverAttemptRecord(
                        attempt_index=idx,
                        tier=cand.tier,
                        pool_id=cand.pool_id,
                        model_id=cand.model_id,
                        credential_label=cred_label,
                        outcome="skipped_seat_unavailable",
                        http_status=None,
                        reserved_usd=f"{ZERO_USD:.8f}",
                        settled_list_usd=f"{ZERO_USD:.8f}",
                        settled_effective_usd=f"{ZERO_USD:.8f}",
                        reason=f"Tier 1 seat weekly quota exhausted ({cand.weekly_pct}%)",
                    )
                )
                continue

        # Tier 3 operational env presence check (never reads value into logs/receipts)
        if cand.tier == FailoverTier.TIER3_DIRECT_SDK:
            key_name = cand.api_key_env or ""
            if not str(source.get(key_name, "")).strip():
                attempts.append(
                    FailoverAttemptRecord(
                        attempt_index=idx,
                        tier=cand.tier,
                        pool_id=cand.pool_id,
                        model_id=cand.model_id,
                        credential_label=cred_label,
                        outcome="skipped_missing_key",
                        http_status=None,
                        reserved_usd=f"{ZERO_USD:.8f}",
                        settled_list_usd=f"{ZERO_USD:.8f}",
                        settled_effective_usd=f"{ZERO_USD:.8f}",
                        reason=f"Direct API key env {key_name} is unset in environment",
                    )
                )
                continue

        # Atomic pre-call worst-case reservation for banked API tiers (Tier 2 & Tier 3)
        reservation: BudgetReservation | None = None
        if cand.tier != FailoverTier.TIER1_SUBSCRIPTION_SEAT:
            try:
                reservation = budget_guard.reserve(
                    pricing_id,
                    estimated_input_tokens=estimated_input_tokens,
                    max_output_tokens=cand.max_output_tokens,
                    effort_or_thinking=cand.effort_or_thinking,
                    standalone_pr_review=cand.standalone_pr_review,
                    thinking_budget=cand.thinking_budget,
                )
            except BudgetExhaustedError as exc:
                attempts.append(
                    FailoverAttemptRecord(
                        attempt_index=idx,
                        tier=cand.tier,
                        pool_id=cand.pool_id,
                        model_id=cand.model_id,
                        credential_label=cred_label,
                        outcome="skipped_budget",
                        http_status=None,
                        reserved_usd=f"{ZERO_USD:.8f}",
                        settled_list_usd=f"{ZERO_USD:.8f}",
                        settled_effective_usd=f"{ZERO_USD:.8f}",
                        reason=redact_sensitive_text(
                            str(exc),
                            extra_secrets=configured_secrets,
                        ),
                    )
                )
                continue

        reserved_str = f"{(reservation.reserved_usd if reservation else ZERO_USD):.8f}"

        try:
            call_result = invoker(cand)
        except ProviderCallFailure as exc:
            scrubbed_err = redact_sensitive_text(str(exc), extra_secrets=configured_secrets)
            if exc.http_status in FAILOVER_HTTP_STATUSES:
                cooldown_keys.add(dedup_key)
                if reservation is not None:
                    if exc.unbilled:
                        budget_guard.release(reservation)
                        settled_list, settled_eff = ZERO_USD, ZERO_USD
                        outcome: AttemptOutcome = "failed_failover_released"
                    else:
                        settled_list, settled_eff = budget_guard.settle(
                            reservation,
                            prompt_tokens=reservation.estimated_input_tokens,
                            billed_output_tokens=reservation.max_output_tokens,
                            cached_tokens=0,
                        )
                        outcome = "failed_failover_settled_worst_case"
                else:
                    settled_list, settled_eff = ZERO_USD, ZERO_USD
                    outcome = "failed_failover_released"
                attempts.append(
                    FailoverAttemptRecord(
                        attempt_index=idx,
                        tier=cand.tier,
                        pool_id=cand.pool_id,
                        model_id=cand.model_id,
                        credential_label=cred_label,
                        outcome=outcome,
                        http_status=exc.http_status,
                        reserved_usd=reserved_str,
                        settled_list_usd=f"{settled_list:.8f}",
                        settled_effective_usd=f"{settled_eff:.8f}",
                        reason=scrubbed_err,
                    )
                )
                continue
            if reservation is not None:
                if exc.unbilled:
                    budget_guard.release(reservation)
                else:
                    budget_guard.settle(
                        reservation,
                        prompt_tokens=reservation.estimated_input_tokens,
                        billed_output_tokens=reservation.max_output_tokens,
                        cached_tokens=0,
                    )
            raise ProviderCallFailure(
                scrubbed_err,
                http_status=exc.http_status,
                unbilled=exc.unbilled,
            ) from None
        except Exception as exc:
            if reservation is not None:
                budget_guard.settle(
                    reservation,
                    prompt_tokens=reservation.estimated_input_tokens,
                    billed_output_tokens=reservation.max_output_tokens,
                    cached_tokens=0,
                )
            raise RuntimeError(
                redact_sensitive_text(
                    f"Unexpected invoker error: {exc}",
                    extra_secrets=configured_secrets,
                )
            ) from None

        # Guard malformed ProviderCallResult & settle atomically (zero reservation leak)
        if not isinstance(call_result, ProviderCallResult):
            if reservation is not None:
                budget_guard.settle(
                    reservation,
                    prompt_tokens=reservation.estimated_input_tokens,
                    billed_output_tokens=reservation.max_output_tokens,
                    cached_tokens=0,
                )
            raise ValueError(
                f"invoker must return ProviderCallResult, got {type(call_result).__name__}"
            )

        if reservation is not None:
            try:
                settled_list, settled_eff = budget_guard.settle(
                    reservation,
                    prompt_tokens=call_result.prompt_tokens,
                    billed_output_tokens=call_result.billed_output_tokens,
                    cached_tokens=call_result.cached_tokens,
                )
            except ValueError:
                budget_guard.settle(
                    reservation,
                    prompt_tokens=reservation.estimated_input_tokens,
                    billed_output_tokens=reservation.max_output_tokens,
                    cached_tokens=0,
                )
                raise
        else:
            for field_name, token_val in (
                ("prompt_tokens", call_result.prompt_tokens),
                ("billed_output_tokens", call_result.billed_output_tokens),
                ("cached_tokens", call_result.cached_tokens),
            ):
                if isinstance(token_val, bool) or not isinstance(token_val, int) or token_val < 0:
                    raise ValueError(f"{field_name} must be a non-negative int")
            if call_result.cached_tokens > call_result.prompt_tokens:
                raise ValueError("cached_tokens cannot exceed prompt_tokens")
            settled_list, settled_eff = ZERO_USD, ZERO_USD

        # Post-settlement fail-closed verification of server-returned model identity
        if call_result.model_returned is not None:
            if not isinstance(call_result.model_returned, str):
                raise FailoverPolicyError("model_returned must be a string or None")
            if call_result.model_returned.strip():
                allow_returned_fable = (
                    cand.tier == FailoverTier.TIER1_SUBSCRIPTION_SEAT
                    and pricing_id == "claude-fable-5-2"
                )
                _reject_banned_route_or_legacy(
                    call_result.model_returned,
                    allow_interactive_fable=allow_returned_fable,
                )

        attempts.append(
            FailoverAttemptRecord(
                attempt_index=idx,
                tier=cand.tier,
                pool_id=cand.pool_id,
                model_id=cand.model_id,
                credential_label=cred_label,
                outcome="succeeded",
                http_status=200,
                reserved_usd=reserved_str,
                settled_list_usd=f"{settled_list:.8f}",
                settled_effective_usd=f"{settled_eff:.8f}",
                reason=f"completed finish_reason={call_result.finish_reason}",
            )
        )
        return FailoverExecutionReceipt(
            succeeded=True,
            selected_candidate=cand,
            result=call_result,
            attempts=tuple(attempts),
            total_spent_list_usd=budget_guard.spent_list_usd,
            total_spent_effective_usd=budget_guard.spent_effective_usd,
            budget_cap_usd=budget_guard.cap_usd,
            budget_available_usd=budget_guard.available_usd,
            overshoot_usd=_compute_overshoot(budget_guard),
        )

    exhausted_receipt = FailoverExecutionReceipt(
        succeeded=False,
        selected_candidate=None,
        result=None,
        attempts=tuple(attempts),
        total_spent_list_usd=budget_guard.spent_list_usd,
        total_spent_effective_usd=budget_guard.spent_effective_usd,
        budget_cap_usd=budget_guard.cap_usd,
        budget_available_usd=budget_guard.available_usd,
        overshoot_usd=_compute_overshoot(budget_guard),
    )
    raise AllCandidatesExhaustedError(
        f"All {len(candidates)} failover candidates exhausted across 3 tiers "
        f"(spent=${budget_guard.spent_list_usd:.8f} / cap=${budget_guard.cap_usd:.8f})",
        receipt=exhausted_receipt,
    )


__all__ = [
    "AllCandidatesExhaustedError",
    "BANKED_API_EXCLUDE_PREFIXES_ENV",
    "BANNED_OMNIROUTE_COMBO_NAMES",
    "BANNED_OMNIROUTE_NAMESPACES",
    "DEFAULT_NEON_MAX_OUTPUT_TOKENS",
    "DEFAULT_NEON_THINKING_BUDGET",
    "DIRECT_API_KEY_CHAINS",
    "EXCLUDE_PREFIXES_ENV",
    "FABLE_WEEKLY_CAP_PCT",
    "FAILOVER_HTTP_STATUSES",
    "FailoverAttemptRecord",
    "FailoverCandidate",
    "FailoverExecutionReceipt",
    "FailoverPolicyError",
    "FailoverTier",
    "MASTER_EXCLUDED_ACCOUNT_IDS",
    "MIN_NEON_VISIBLE_HEADROOM_TOKENS",
    "ProviderCallFailure",
    "ProviderCallResult",
    "build_default_3tier_chain",
    "canonicalize_pricing_model_id",
    "execute_with_3tier_failover",
    "load_exclude_prefixes_file",
    "redact_sensitive_text",
    "resolve_available_direct_keys",
    "resolve_excluded_account_ids",
    "validate_candidate_policy",
]
