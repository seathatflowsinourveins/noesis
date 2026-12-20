"""Review policy for disjoint model families. Paid Fable is disabled."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal

from evals.decimal_meter import GenAiProvider

TIERS_REVIEW_POLICY_SCHEMA_VERSION: str = "tier0.tiers-review-policy.v1"

ProviderFamily = GenAiProvider
ReviewChannel = Literal["consumer_cli", "paid_api_omniroute"]
GoogleTierSPreference = Literal["gemini-4-neon", "gemini-4-carbon"]
AstraReviewEffort = Literal["high", "max"]
FableEffortTier = Literal["default", "high", "xhigh", "max"]
CacheWriteTtlMode = Literal["none", "5m", "1h"]

ALL_PROVIDER_FAMILIES: frozenset[ProviderFamily] = frozenset({"google", "openai", "anthropic"})
ALLOWED_REVIEW_CHANNELS: frozenset[str] = frozenset({"consumer_cli", "paid_api_omniroute"})
ALLOWED_GOOGLE_TIER_S_PREFERENCES: frozenset[str] = frozenset({"gemini-4-neon", "gemini-4-carbon"})
ALLOWED_ASTRA_REVIEW_EFFORTS: frozenset[str] = frozenset({"high", "max"})
ALLOWED_FABLE_EFFORT_TIERS: frozenset[str] = frozenset({"default", "high", "xhigh", "max"})
ALLOWED_CACHE_WRITE_TTL_MODES: frozenset[str] = frozenset({"none", "5m", "1h"})

TIER_S_AA_INDEX_MIN: int = 60
TIER_S_AA_INDEX_MAX: int = 65

# Canonical frontier model IDs.
CANONICAL_FABLE_MODEL: str = "claude-fable-5-2"
CANONICAL_OPUS_SPILL_MODEL: str = "claude-opus-5-5"
CANONICAL_SONNET_MODEL: str = "claude-sonnet-5-5"
CANONICAL_HAIKU_MODEL: str = "claude-haiku-5-5"
CANONICAL_ASTRA_MODEL: str = "gpt-6.3-astra"
CANONICAL_NEON_MODEL: str = "gemini-4-neon"
CANONICAL_CARBON_MODEL: str = "gemini-4-carbon"
CANONICAL_HYDROGEN_MODEL: str = "gemini-4-hydrogen"

# Output token floors and ceilings.
GEMINI4_MIN_MAX_OUTPUT_TOKENS: int = 4096
GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS: int = 8192
GEMINI4_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS: int = 4096
ANTHROPIC_FRONTIER_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS: int = 8192
PAID_API_FABLE_HIGH_MIN_MAX_OUTPUT_TOKENS: int = 16_384
OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS: int = 4096
OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536

OMNIROUTE_WIRE_PREFIX_BY_PROVIDER: Mapping[ProviderFamily, str] = MappingProxyType(
    {
        "google": "gemini",
        "openai": "openai",
        "anthropic": "anthropic",
    }
)

# Default 0% Fable frontier allowlist on omniroute-direct (identical to Wave 38 #457).
OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER: Mapping[ProviderFamily, frozenset[str]] = MappingProxyType(
    {
        "google": frozenset(
            {CANONICAL_HYDROGEN_MODEL, CANONICAL_NEON_MODEL, CANONICAL_CARBON_MODEL}
        ),
        "openai": frozenset({CANONICAL_ASTRA_MODEL}),
        "anthropic": frozenset(
            {CANONICAL_OPUS_SPILL_MODEL, CANONICAL_SONNET_MODEL, CANONICAL_HAIKU_MODEL}
        ),
    }
)

PAID_API_OPT_IN_FABLE_MODELS: frozenset[str] = frozenset()

_FAMILY_ALIASES: Mapping[str, ProviderFamily] = MappingProxyType(
    {
        "google": "google",
        "gemini": "google",
        "openai": "openai",
        "codex": "openai",
        "anthropic": "anthropic",
        "claude": "anthropic",
    }
)

FORBIDDEN_VIRTUAL_NAMESPACES: frozenset[str] = frozenset(
    {
        "combo",
        "auto",
        "dva",
        "cfp",
        "aihorde",
        "ddgw",
        "devin-cli-agentic",
        "cloudflare-playground",
        "veoaifree-web",
        "duckduckgo-web",
        "minimax-code",
        "uncloseai",
    }
)

FORBIDDEN_MODEL_SECRET_PREFIXES: tuple[str, ...] = (
    "sk-",
    "sk_",
    "pk-",
    "ak-",
    "rk-",
    "bearer",
    "ghp_",
    "gho_",
    "aiza",
    "xox",
    "akia",
    "eyj",
)

FABLE_MODEL_RE = re.compile(r"(?i)(?:^|[/:_.-])(?:claude-?)?fable(?![a-z])")
LEGACY_MODEL_RE = re.compile(
    r"^(?:gemini-[123](?:[.-]|$)|gpt-(?:3|4|5|6\.[012])(?:[.-]|$)|"
    r"o[134](?:-|$)|claude-(?:[1234]|(?:opus|sonnet|haiku)-[34])(?:-|$))"
)


class NoDisjointReviewerFamilyError(PermissionError):
    """Raised fail-closed when no disjoint opposite-family reviewer exists."""


@dataclass(frozen=True, slots=True)
class TierSReviewerSpec:
    """Immutable specification of a Tier-S (or Anthropic spill) opposite-family reviewer."""

    family: ProviderFamily
    canonical_model: str
    wire_model: str
    aa_index: int | None
    default_effort: str
    allowed_efforts: tuple[str, ...]
    min_output_tokens: int
    configured_output_tokens: int
    max_output_tokens_limit: int
    is_fable: bool
    is_tier_s_primary: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "canonical_model": self.canonical_model,
            "wire_model": self.wire_model,
            "aa_index": self.aa_index,
            "default_effort": self.default_effort,
            "allowed_efforts": list(self.allowed_efforts),
            "min_output_tokens": self.min_output_tokens,
            "configured_output_tokens": self.configured_output_tokens,
            "max_output_tokens_limit": self.max_output_tokens_limit,
            "is_fable": self.is_fable,
            "is_tier_s_primary": self.is_tier_s_primary,
        }


TIER_S_ASTRA_SPEC = TierSReviewerSpec(
    family="openai",
    canonical_model=CANONICAL_ASTRA_MODEL,
    wire_model=f"openai/{CANONICAL_ASTRA_MODEL}",
    aa_index=64,
    default_effort="high",
    allowed_efforts=("high", "max"),
    min_output_tokens=OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS,
    configured_output_tokens=OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS,
    max_output_tokens_limit=OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT,
    is_fable=False,
    is_tier_s_primary=True,
)

ANTHROPIC_OPUS_SPILL_SPEC = TierSReviewerSpec(
    family="anthropic",
    canonical_model=CANONICAL_OPUS_SPILL_MODEL,
    wire_model=f"anthropic/{CANONICAL_OPUS_SPILL_MODEL}",
    aa_index=None,
    default_effort="high",
    allowed_efforts=("high", "adaptive"),
    min_output_tokens=ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS,
    configured_output_tokens=ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS,
    max_output_tokens_limit=ANTHROPIC_FRONTIER_MAX_OUTPUT_TOKENS_LIMIT,
    is_fable=False,
    is_tier_s_primary=False,
)

TIER_S_NEON_SPEC = TierSReviewerSpec(
    family="google",
    canonical_model=CANONICAL_NEON_MODEL,
    wire_model=f"gemini/{CANONICAL_NEON_MODEL}",
    aa_index=62,
    default_effort="high",
    allowed_efforts=("medium", "high", "xhigh"),
    min_output_tokens=GEMINI4_MIN_MAX_OUTPUT_TOKENS,
    configured_output_tokens=GEMINI4_MIN_MAX_OUTPUT_TOKENS,
    max_output_tokens_limit=GEMINI4_MAX_OUTPUT_TOKENS_LIMIT,
    is_fable=False,
    is_tier_s_primary=True,
)

TIER_S_CARBON_SPEC = TierSReviewerSpec(
    family="google",
    canonical_model=CANONICAL_CARBON_MODEL,
    wire_model=f"gemini/{CANONICAL_CARBON_MODEL}",
    aa_index=60,
    default_effort="high",
    allowed_efforts=("high", "xhigh"),
    min_output_tokens=GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS,
    configured_output_tokens=GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS,
    max_output_tokens_limit=GEMINI4_MAX_OUTPUT_TOKENS_LIMIT,
    is_fable=False,
    is_tier_s_primary=True,
)

TIER_S_REVIEWER_CATALOG: Mapping[str, TierSReviewerSpec] = MappingProxyType(
    {
        CANONICAL_ASTRA_MODEL: TIER_S_ASTRA_SPEC,
        CANONICAL_NEON_MODEL: TIER_S_NEON_SPEC,
        CANONICAL_CARBON_MODEL: TIER_S_CARBON_SPEC,
    }
)


@dataclass(frozen=True, slots=True)
class PaidApiFableGuardReceipt:
    """Fail-closed paid-API Fable opt-in guard receipt (omniroute-direct + Decimal credit caps)."""

    fable_permitted: bool
    fable_model: str
    transport_mode: str
    credits_only_fail_closed: bool
    per_call_budget_usd: Decimal
    daily_budget_usd: Decimal
    prior_daily_spend_usd: Decimal
    projected_call_usd: Decimal
    min_output_tokens_floor: int
    max_output_tokens: int
    estimated_input_tokens: int
    cache_write_ttl: CacheWriteTtlMode = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "fable_permitted": self.fable_permitted,
            "fable_model": self.fable_model,
            "transport_mode": self.transport_mode,
            "credits_only_fail_closed": self.credits_only_fail_closed,
            "per_call_budget_usd": str(self.per_call_budget_usd),
            "daily_budget_usd": str(self.daily_budget_usd),
            "prior_daily_spend_usd": str(self.prior_daily_spend_usd),
            "projected_call_usd": str(self.projected_call_usd),
            "min_output_tokens_floor": self.min_output_tokens_floor,
            "max_output_tokens": self.max_output_tokens,
            "estimated_input_tokens": self.estimated_input_tokens,
            "cache_write_ttl": self.cache_write_ttl,
        }


class PaidApiFableDailyLedger:
    def __init__(self) -> None:
        raise PermissionError("Fable is prohibited")


class PaidApiFableRuntimeBudgetGuard:
    """Keep the old DSPy interface closed until the caller is removed."""

    fable_model: str
    cache_write_ttl: CacheWriteTtlMode
    default_max_output_tokens: int

    def reserve_call(
        self,
        *,
        max_output_tokens: int | None = None,
        estimated_input_tokens: int | None = None,
        num_choices: int = 1,
    ) -> Decimal:
        raise PermissionError("Fable is prohibited")

    def __init__(
        self,
        receipt: PaidApiFableGuardReceipt,
        *,
        budget_ledger: PaidApiFableDailyLedger | None = None,
    ) -> None:
        raise PermissionError("Fable is prohibited")


@dataclass(frozen=True, slots=True)
class TierSReviewPlan:
    """Resolved Tier-S opposite-family review plan with fail-closed Fable & Carbon guards."""

    schema_version: str
    author_families: tuple[ProviderFamily, ...]
    disjoint_families: tuple[ProviderFamily, ...]
    channel: ReviewChannel
    primary: TierSReviewerSpec
    secondary: TierSReviewerSpec | None
    google_tier_s_alternatives: tuple[TierSReviewerSpec, ...]
    fable_permitted: bool
    fable_spilled_to_opus: bool
    fable_spill_reason: str | None
    opus_decoupled_from_fable_cap: bool
    credits_only_fail_closed: bool
    paid_api_fable_receipt: PaidApiFableGuardReceipt | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "author_families": list(self.author_families),
            "disjoint_families": list(self.disjoint_families),
            "channel": self.channel,
            "primary": self.primary.to_dict(),
            "secondary": self.secondary.to_dict() if self.secondary is not None else None,
            "google_tier_s_alternatives": [
                spec.to_dict() for spec in self.google_tier_s_alternatives
            ],
            "fable_permitted": self.fable_permitted,
            "fable_spilled_to_opus": self.fable_spilled_to_opus,
            "fable_spill_reason": self.fable_spill_reason,
            "opus_decoupled_from_fable_cap": self.opus_decoupled_from_fable_cap,
            "credits_only_fail_closed": self.credits_only_fail_closed,
            "consumer_fable_decision": None,
            "paid_api_fable_receipt": (
                self.paid_api_fable_receipt.to_dict()
                if self.paid_api_fable_receipt is not None
                else None
            ),
        }


def validate_strict_bool(value: Any, *, name: str) -> bool:
    """Enforce strict `bool` (rejects `int`, `str`, `None`; safe under `python -O`)."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a strict bool, got {type(value).__name__}")
    return value


def assert_credits_only_fail_closed(credits_only_fail_closed: Any) -> None:
    """Enforce $0 card-fallback lock fail-closed (identical under `python` and `python -O`)."""
    if type(credits_only_fail_closed) is not bool or not credits_only_fail_closed:
        raise PermissionError(
            "credits_only_fail_closed must be True ($0.00 card fallback policy; fail-closed)"
        )


def _validate_strict_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_raw_identifier_hygiene(raw: Any, *, name: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty string")
    norm = raw.strip().lower()
    if any(ch in norm for ch in ("\r", "\n", "\x00", " ", "\t")):
        raise ValueError(f"{name} contains forbidden whitespace/control characters")
    segments = [seg for seg in re.split(r"[/:]+", norm) if seg]
    if norm.startswith(FORBIDDEN_MODEL_SECRET_PREFIXES) or any(
        seg.startswith(FORBIDDEN_MODEL_SECRET_PREFIXES) for seg in segments
    ):
        raise ValueError(f"{name} rejected: resembles secret/token material")
    for seg in segments:
        if seg in FORBIDDEN_VIRTUAL_NAMESPACES:
            raise PermissionError(
                f"Virtual/unverified routing namespace {seg!r} in {name}={raw!r} is forbidden "
                "(fail-closed; explicit frontier family/model required)"
            )
    return norm


def resolve_provider_family(identifier: str) -> ProviderFamily:
    """Resolve a canonical provider family (`google`, `openai`, `anthropic`) fail-closed.

    Accepts canonical family names, runtime aliases (`gemini`, `codex`, `claude`), or Dec-2026
    frontier model IDs (including `claude-fable-5-2` when recording author/feedback families).
    Rejects virtual namespaces, secret-like prefixes, legacy models, and unknown identifiers.
    """
    norm = _validate_raw_identifier_hygiene(identifier, name="identifier")
    if norm in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[norm]

    all_frontier_anthropic = OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER["anthropic"] | {
        CANONICAL_FABLE_MODEL
    }
    all_frontier_by_provider: dict[ProviderFamily, frozenset[str]] = {
        "google": OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER["google"],
        "openai": OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER["openai"],
        "anthropic": all_frontier_anthropic,
    }

    if "/" in norm:
        parts = norm.split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"identifier {identifier!r} must use single '<provider>/<model>' format"
            )
        prefix, bare = parts
        if prefix not in {"anthropic", "gemini", "google", "openai"}:
            raise ValueError(
                f"Unsupported provider prefix {prefix!r} in {identifier!r}; "
                "expected one of ['anthropic', 'gemini', 'google', 'openai']"
            )
        family: ProviderFamily = (
            "google"
            if prefix in {"gemini", "google"}
            else ("anthropic" if prefix == "anthropic" else "openai")
        )
        if LEGACY_MODEL_RE.match(bare):
            raise ValueError(f"Legacy model {identifier!r} is forbidden (Dec-2026 frontier only)")
        if bare not in all_frontier_by_provider[family]:
            raise ValueError(
                f"Model {bare!r} is not an allowlisted Dec-2026 frontier model for "
                f"family={family!r}: {sorted(all_frontier_by_provider[family])}"
            )
        return family

    if LEGACY_MODEL_RE.match(norm):
        raise ValueError(f"Legacy model {identifier!r} is forbidden (Dec-2026 frontier only)")
    for fam, models in all_frontier_by_provider.items():
        if norm in models:
            return fam
    raise ValueError(f"Cannot resolve canonical frontier provider family for {identifier!r}")


def resolve_author_families(author: str | Iterable[str]) -> frozenset[ProviderFamily]:
    """Normalize one or more author/feedback families or models into a non-empty frozenset."""
    if isinstance(author, str):
        return frozenset({resolve_provider_family(author)})
    if isinstance(author, (bytes, bytearray, Mapping)):
        raise ValueError(
            f"author must be a provider/model string or iterable of strings, got "
            f"{type(author).__name__}"
        )
    if not isinstance(author, Iterable):
        raise ValueError(
            f"author must be a provider/model string or iterable of strings, got "
            f"{type(author).__name__}"
        )
    resolved: set[ProviderFamily] = set()
    for item in author:
        resolved.add(resolve_provider_family(item))
    if not resolved:
        raise ValueError("author must specify at least one frontier family or model")
    return frozenset(resolved)


def assert_opposite_family_reviewer(
    *,
    author: str | Iterable[str],
    reviewer: str,
) -> tuple[frozenset[ProviderFamily], ProviderFamily]:
    """Fail-closed check ensuring `reviewer` belongs to a family strictly disjoint from `author`."""
    author_families = resolve_author_families(author)
    reviewer_family = resolve_provider_family(reviewer)
    if reviewer_family in author_families:
        raise PermissionError(
            f"Same-family review forbidden (fail-closed): reviewer family {reviewer_family!r} "
            f"overlaps author families {sorted(author_families)}"
        )
    if FABLE_MODEL_RE.search(reviewer):
        raise PermissionError("Fable is prohibited")
    return author_families, reviewer_family


def normalize_paid_api_fable_model(fable_model: str = CANONICAL_FABLE_MODEL) -> str:
    raise PermissionError("Fable is prohibited")


def validate_paid_api_fable_output_tokens(
    max_tokens: int | None,
    *,
    fable_model: str = CANONICAL_FABLE_MODEL,
) -> int:
    raise PermissionError("Fable is prohibited")


def validate_paid_api_fable_opt_in(
    *,
    allow_paid_api_fable: bool = False,
    fable_model: str = CANONICAL_FABLE_MODEL,
    transport_mode: str,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal | None,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    max_output_tokens: int | None = None,
    estimated_input_tokens: int = 0,
    cache_write_ttl: CacheWriteTtlMode = "none",
) -> PaidApiFableGuardReceipt:
    raise PermissionError("Fable is prohibited")


def validate_gemini_carbon_output_tokens(
    max_tokens: int | None,
    *,
    enforce_8192_floor: bool = True,
) -> int:
    """Resolve and validate `gemini/gemini-4-carbon` max_output_tokens (`>= 8192` default/review).

    When `max_tokens is None`, always defaults to `8192` (`GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS`).
    When `enforce_8192_floor=True` (all Tier-S review paths), rejects `< 8192` fail-closed.
    """
    strict_floor = validate_strict_bool(enforce_8192_floor, name="enforce_8192_floor")
    if max_tokens is None:
        return GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS
    resolved = _validate_strict_positive_int(max_tokens, name="max_tokens")
    min_floor = (
        GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS if strict_floor else GEMINI4_MIN_MAX_OUTPUT_TOKENS
    )
    if resolved < min_floor:
        raise ValueError(
            f"Gemini-4 Carbon generative call requires max_output_tokens >= {min_floor} "
            f"(got {resolved}; prevents thinking-token truncation)"
        )
    if resolved > GEMINI4_MAX_OUTPUT_TOKENS_LIMIT:
        raise ValueError(
            f"Gemini-4 Carbon generative call max_output_tokens={resolved} exceeds model limit "
            f"({GEMINI4_MAX_OUTPUT_TOKENS_LIMIT})"
        )
    return resolved


def resolve_tier_s_review_plan(
    author: str | Iterable[str],
    *,
    channel: ReviewChannel = "consumer_cli",
    consumer_fable_weekly_usage_pct: Decimal | None = None,
    projected_fable_call_pct: Decimal = Decimal("0"),
    allow_paid_api_fable: bool = False,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal | None = None,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    fable_effort: FableEffortTier = "default",
    fable_max_output_tokens: int | None = None,
    google_preference: GoogleTierSPreference = "gemini-4-neon",
    carbon_max_output_tokens: int | None = None,
    astra_effort: AstraReviewEffort = "high",
    strict_paid_api_fable: bool = False,
) -> TierSReviewPlan:
    """Choose disjoint reviewers from Astra, Opus, Neon and Carbon."""
    if channel not in ALLOWED_REVIEW_CHANNELS:
        raise ValueError(
            f"Unsupported review channel {channel!r}; expected one of "
            f"{sorted(ALLOWED_REVIEW_CHANNELS)}"
        )
    if google_preference not in ALLOWED_GOOGLE_TIER_S_PREFERENCES:
        raise ValueError(
            f"Unsupported google_preference {google_preference!r}; expected one of "
            f"{sorted(ALLOWED_GOOGLE_TIER_S_PREFERENCES)}"
        )
    if astra_effort not in ALLOWED_ASTRA_REVIEW_EFFORTS:
        raise ValueError(
            f"Unsupported astra_effort {astra_effort!r}; expected one of "
            f"{sorted(ALLOWED_ASTRA_REVIEW_EFFORTS)}"
        )
    if fable_effort not in ALLOWED_FABLE_EFFORT_TIERS:
        raise ValueError(
            f"Unsupported fable_effort {fable_effort!r}; expected one of "
            f"{sorted(ALLOWED_FABLE_EFFORT_TIERS)}"
        )

    assert_credits_only_fail_closed(credits_only_fail_closed)
    opt_in_paid_fable = validate_strict_bool(allow_paid_api_fable, name="allow_paid_api_fable")
    strict_paid_fable = validate_strict_bool(strict_paid_api_fable, name="strict_paid_api_fable")

    if (
        opt_in_paid_fable
        or strict_paid_fable
        or fable_effort != "default"
        or fable_max_output_tokens is not None
    ):
        raise PermissionError("Fable is prohibited")
    validated_carbon_tokens = validate_gemini_carbon_output_tokens(
        carbon_max_output_tokens, enforce_8192_floor=True
    )

    author_families = resolve_author_families(author)
    disjoint_set = ALL_PROVIDER_FAMILIES - author_families
    if not disjoint_set:
        raise NoDisjointReviewerFamilyError(
            "All 3 frontier provider families (anthropic, google, openai) already contributed; "
            "zero disjoint opposite-family reviewer available (fail-closed)"
        )

    # Build provider-specific reviewer specs.
    astra_spec = TierSReviewerSpec(
        family=TIER_S_ASTRA_SPEC.family,
        canonical_model=TIER_S_ASTRA_SPEC.canonical_model,
        wire_model=TIER_S_ASTRA_SPEC.wire_model,
        aa_index=TIER_S_ASTRA_SPEC.aa_index,
        default_effort=astra_effort,
        allowed_efforts=TIER_S_ASTRA_SPEC.allowed_efforts,
        min_output_tokens=TIER_S_ASTRA_SPEC.min_output_tokens,
        configured_output_tokens=TIER_S_ASTRA_SPEC.configured_output_tokens,
        max_output_tokens_limit=TIER_S_ASTRA_SPEC.max_output_tokens_limit,
        is_fable=False,
        is_tier_s_primary=True,
    )
    carbon_spec = TierSReviewerSpec(
        family=TIER_S_CARBON_SPEC.family,
        canonical_model=TIER_S_CARBON_SPEC.canonical_model,
        wire_model=TIER_S_CARBON_SPEC.wire_model,
        aa_index=TIER_S_CARBON_SPEC.aa_index,
        default_effort=TIER_S_CARBON_SPEC.default_effort,
        allowed_efforts=TIER_S_CARBON_SPEC.allowed_efforts,
        min_output_tokens=GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS,
        configured_output_tokens=validated_carbon_tokens,
        max_output_tokens_limit=TIER_S_CARBON_SPEC.max_output_tokens_limit,
        is_fable=False,
        is_tier_s_primary=True,
    )
    if google_preference == CANONICAL_CARBON_MODEL:
        google_spec = carbon_spec
        google_alts: tuple[TierSReviewerSpec, ...] = (carbon_spec, TIER_S_NEON_SPEC)
    else:
        google_spec = TIER_S_NEON_SPEC
        google_alts = (TIER_S_NEON_SPEC, carbon_spec)

    spec_by_family: dict[ProviderFamily, TierSReviewerSpec] = {
        "openai": astra_spec,
        "anthropic": ANTHROPIC_OPUS_SPILL_SPEC,
        "google": google_spec,
    }

    # Exact Tier-S priority ordering per author set.
    ordered_disjoint_families: list[ProviderFamily]
    if len(author_families) == 1:
        sole_author = next(iter(author_families))
        if sole_author == "google":
            ordered_disjoint_families = ["openai", "anthropic"]
        elif sole_author == "openai":
            ordered_disjoint_families = ["anthropic", "google"]
        else:
            ordered_disjoint_families = ["openai", "google"]
    else:
        # 2-family author: ONLY the single disjoint 3rd family.
        only_family = next(iter(disjoint_set))
        ordered_disjoint_families = [only_family]

    primary = spec_by_family[ordered_disjoint_families[0]]
    secondary = (
        spec_by_family[ordered_disjoint_families[1]] if len(ordered_disjoint_families) > 1 else None
    )

    # Explicit runtime invariant checks (zero `assert` — safe under `python -O`).
    if primary.family in author_families:
        raise RuntimeError(
            f"Invariant violation: primary reviewer family {primary.family!r} overlaps author"
        )
    if secondary is not None and (
        secondary.family in author_families or secondary.family == primary.family
    ):
        raise RuntimeError(
            f"Invariant violation: secondary reviewer family {secondary.family!r} is not disjoint"
        )
    if len(author_families) == 2 and secondary is not None:
        raise RuntimeError(
            "Invariant violation: 2-family author must resolve to exactly 1 disjoint reviewer"
        )

    return TierSReviewPlan(
        schema_version=TIERS_REVIEW_POLICY_SCHEMA_VERSION,
        author_families=tuple(sorted(author_families)),
        disjoint_families=tuple(ordered_disjoint_families),
        channel=channel,
        primary=primary,
        secondary=secondary,
        google_tier_s_alternatives=google_alts if "google" in disjoint_set else (),
        fable_permitted=False,
        fable_spilled_to_opus="anthropic" in disjoint_set,
        fable_spill_reason="prohibited" if "anthropic" in disjoint_set else None,
        opus_decoupled_from_fable_cap=True,
        credits_only_fail_closed=True,
        paid_api_fable_receipt=None,
    )
