"""Tier-S Default Opposite-Family Review Contract (AA Index 60-65, Off-Hot-Path).

Fail-closed policy module governing opposite-family adversarial code & eval review routing
across the three Dec-2026 frontier model families (`google`, `openai`, `anthropic`):

- Author family `google` (Gemini 4 Neon/Carbon/Hydrogen):
  - Default Reviewer #1: `openai/gpt-6.3-astra` (AA Index 64, effort `high`/`max`).
  - Default Reviewer #2: `anthropic/claude-fable-5-2` (AA Index 65, guarded under `<= 50%`
    consumer Fable-only weekly cap OR explicit paid-API `allow_paid_api_fable=True` on
    `omniroute-direct` with `credits_only_fail_closed=True` and strict Decimal per-call &
    daily credit caps), auto-spilling cleanly to `anthropic/claude-opus-5-5` when the
    consumer Fable cap is reached or paid-API Fable opt-in is disabled.
- Author family `openai`:
  - Default Reviewer #1: `anthropic/claude-fable-5-2` (guarded) / `anthropic/claude-opus-5-5`.
  - Default Reviewer #2: `gemini/gemini-4-neon` (AA Index 62) / `gemini/gemini-4-carbon`
    (AA Index 60, `>= 8192` output token floor).
- Author family `anthropic`:
  - Default Reviewer #1: `openai/gpt-6.3-astra` (AA Index 64).
  - Default Reviewer #2: `gemini/gemini-4-neon` (AA Index 62) / `gemini/gemini-4-carbon`
    (AA Index 60, `>= 8192` output token floor).
- Multi-family author (2 families contributed, e.g. Gemini + Claude feedback folded):
  - Fail-closed selects ONLY the single disjoint 3rd family (`secondary=None`).
- All 3 families contributed:
  - Fail-closed raises `NoDisjointReviewerFamilyError` (`PermissionError` subclass).

Safety invariants:
- Zero runtime `assert` statements (`python` and `python -O` behave identically).
- Zero `litellm`, zero `combo/*`/`auto/*`/legacy models, zero raw secrets.
- Exact finite `Decimal` arithmetic (explicitly rejects `float`, `bool`, `NaN`, `Infinity`).
- Consumer `<= 50%` weekly quota cap applies strictly to `claude-fable-5-2` and is completely
  decoupled from `claude-opus-5-5`.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal, localcontext
from types import MappingProxyType
from typing import Any, Literal

from evals.decimal_meter import (
    BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
    DailyBudgetExceededError,
    GenAiProvider,
    _validate_required_daily_budget_usd,
    resolve_model_pricing,
)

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

# Strictly Fable-only consumer weekly quota ceiling (completely decoupled from claude-opus-5-5).
CONSUMER_FABLE_WEEKLY_CAP_PCT: Decimal = Decimal("50")
_ONE_HUNDRED_PCT: Decimal = Decimal("100")
_ONE_MILLION: Decimal = Decimal("1000000")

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
# Wave 42 live empirical finding (#648/#649): `anthropic/claude-fable-5-2-high` at 4096 spent
# all 4096/4096 tokens on internal thinking (0 visible chars, stop_reason=max_tokens).
# Paid-API Fable therefore enforces >= 8192 for base `claude-fable-5-2` and >= 16384 for
# `-high`/`-xhigh`/`-max` variants.
GEMINI4_MIN_MAX_OUTPUT_TOKENS: int = 4096
GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS: int = 8192
GEMINI4_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS: int = 4096
ANTHROPIC_FRONTIER_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS: int = 8192
PAID_API_FABLE_HIGH_MIN_MAX_OUTPUT_TOKENS: int = 16_384
OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS: int = 4096
OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536

# Strict Decimal credit caps for explicit paid-API Fable opt-in (`allow_paid_api_fable=True`).
DEFAULT_PAID_API_FABLE_PER_CALL_BUDGET_USD: Decimal = Decimal("0.50")
MAX_PAID_API_FABLE_PER_CALL_BUDGET_USD_CEILING: Decimal = Decimal("2.00")
DEFAULT_PAID_API_FABLE_DAILY_BUDGET_USD: Decimal = Decimal("2.50")
MAX_PAID_API_FABLE_DAILY_BUDGET_USD_CEILING: Decimal = Decimal("10.00")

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

# Live OmniRoute :20128 exposes claude-fable-5-2 up to `-xhigh` (no `-max` wire ID).
OMNIROUTE_LIVE_FABLE_WIRE_MODELS: frozenset[str] = frozenset(
    {
        f"anthropic/{CANONICAL_FABLE_MODEL}",
        f"anthropic/{CANONICAL_FABLE_MODEL}-low",
        f"anthropic/{CANONICAL_FABLE_MODEL}-medium",
        f"anthropic/{CANONICAL_FABLE_MODEL}-high",
        f"anthropic/{CANONICAL_FABLE_MODEL}-xhigh",
    }
)
_OMNIROUTE_FABLE_WIRE_ALIAS_MAP: Mapping[str, str] = MappingProxyType(
    {
        f"{CANONICAL_FABLE_MODEL}-max": f"{CANONICAL_FABLE_MODEL}-xhigh",
    }
)

# Explicit opt-in paid-API Fable allowlist (only unlocked when allow_paid_api_fable=True).
# `-max` effort requests map deterministically onto live `:20128` `-xhigh` wire slug while
# preserving the 16384 output-token floor and payload `effort="max"` forwarding.
PAID_API_OPT_IN_FABLE_HIGH_VARIANTS: frozenset[str] = frozenset(
    {
        f"{CANONICAL_FABLE_MODEL}-high",
        f"{CANONICAL_FABLE_MODEL}-xhigh",
    }
)
_PAID_API_OPT_IN_FABLE_ACCEPTED_ALIASES: frozenset[str] = frozenset(
    {
        CANONICAL_FABLE_MODEL,
        *PAID_API_OPT_IN_FABLE_HIGH_VARIANTS,
        *_OMNIROUTE_FABLE_WIRE_ALIAS_MAP.keys(),
    }
)
PAID_API_OPT_IN_FABLE_MODELS: frozenset[str] = (
    frozenset({CANONICAL_FABLE_MODEL}) | PAID_API_OPT_IN_FABLE_HIGH_VARIANTS
)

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

TIER_S_FABLE_SPEC = TierSReviewerSpec(
    family="anthropic",
    canonical_model=CANONICAL_FABLE_MODEL,
    wire_model=f"anthropic/{CANONICAL_FABLE_MODEL}",
    aa_index=65,
    default_effort="default",
    allowed_efforts=("default", "high", "xhigh", "max"),
    min_output_tokens=PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS,
    configured_output_tokens=PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS,
    max_output_tokens_limit=ANTHROPIC_FRONTIER_MAX_OUTPUT_TOKENS_LIMIT,
    is_fable=True,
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
        CANONICAL_FABLE_MODEL: TIER_S_FABLE_SPEC,
        CANONICAL_ASTRA_MODEL: TIER_S_ASTRA_SPEC,
        CANONICAL_NEON_MODEL: TIER_S_NEON_SPEC,
        CANONICAL_CARBON_MODEL: TIER_S_CARBON_SPEC,
    }
)


@dataclass(frozen=True, slots=True)
class ConsumerFableCapDecision:
    """Deterministic consumer Fable <=50% weekly cap evaluation (decoupled from Opus 5.5)."""

    fable_permitted: bool
    selected_model: str
    spilled_to_opus: bool
    opus_decoupled_from_fable_cap: bool
    cap_pct: Decimal
    observed_usage_pct: Decimal | None
    projected_call_pct: Decimal
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "fable_permitted": self.fable_permitted,
            "selected_model": self.selected_model,
            "spilled_to_opus": self.spilled_to_opus,
            "opus_decoupled_from_fable_cap": self.opus_decoupled_from_fable_cap,
            "cap_pct": str(self.cap_pct),
            "observed_usage_pct": (
                str(self.observed_usage_pct) if self.observed_usage_pct is not None else None
            ),
            "projected_call_pct": str(self.projected_call_pct),
            "reason": self.reason,
        }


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
    """Thread-safe process-wide cumulative daily spend ledger for paid-API Fable calls.

    Keyed by `(utc_date_iso, canonical_fable_model)` so independent Inspect AI and DSPy
    builders share a single cumulative daily ceiling fail-closed across the process.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spend_by_key: dict[tuple[str, str], Decimal] = {}
        self._calls_by_key: dict[tuple[str, str], int] = {}

    @staticmethod
    def _make_key(fable_model: str, utc_date: str | None = None) -> tuple[str, str]:
        normalize_paid_api_fable_model(fable_model)
        day = utc_date if utc_date is not None else datetime.now(UTC).strftime("%Y-%m-%d")
        return (day, CANONICAL_FABLE_MODEL)

    def current_spend(self, fable_model: str, utc_date: str | None = None) -> Decimal:
        key = self._make_key(fable_model, utc_date)
        with self._lock:
            return self._spend_by_key.get(key, Decimal("0"))

    def calls_dispatched(self, fable_model: str, utc_date: str | None = None) -> int:
        key = self._make_key(fable_model, utc_date)
        with self._lock:
            return self._calls_by_key.get(key, 0)

    def reserve(
        self,
        *,
        fable_model: str,
        projected_call_usd: Decimal,
        daily_budget_usd: Decimal,
        prior_daily_spend_usd: Decimal,
        utc_date: str | None = None,
    ) -> tuple[Decimal, int]:
        key = self._make_key(fable_model, utc_date)
        with self._lock:
            current = self._spend_by_key.get(key, Decimal("0"))
            effective_spend = current if current >= prior_daily_spend_usd else prior_daily_spend_usd
            next_total = _exact_upper_add(effective_spend, projected_call_usd)
            if next_total > daily_budget_usd:
                raise DailyBudgetExceededError(
                    f"Paid-API Fable cumulative daily spend {next_total} "
                    f"(ledger={current}, prior={prior_daily_spend_usd}, "
                    f"projected={projected_call_usd}) exceeds "
                    f"daily_budget_usd={daily_budget_usd} after "
                    f"{self._calls_by_key.get(key, 0)} dispatched call(s) (fail-closed)"
                )
            self._spend_by_key[key] = next_total
            calls = self._calls_by_key.get(key, 0) + 1
            self._calls_by_key[key] = calls
            return next_total, calls

    def reset(self) -> None:
        with self._lock:
            self._spend_by_key.clear()
            self._calls_by_key.clear()


_DEFAULT_PAID_API_FABLE_DAILY_LEDGER = PaidApiFableDailyLedger()


def get_default_paid_api_fable_daily_ledger() -> PaidApiFableDailyLedger:
    """Return the process-wide shared paid-API Fable daily spend ledger."""
    return _DEFAULT_PAID_API_FABLE_DAILY_LEDGER


def reset_default_paid_api_fable_daily_ledger() -> None:
    """Reset the process-wide shared paid-API Fable daily spend ledger (test helper)."""
    _DEFAULT_PAID_API_FABLE_DAILY_LEDGER.reset()


class PaidApiFableRuntimeBudgetGuard:
    """Thread-safe cumulative fail-closed runtime budget guard for paid-API Fable calls.

    Enforces `per_call_budget_usd`, `cache_write_ttl` pricing, input-token floors,
    single-choice (`n == 1`) dispatch, and cumulative `daily_budget_usd` backed by a
    shared `PaidApiFableDailyLedger` (process-wide default so independent builders share
    cumulative daily spend fail-closed).
    """

    def __init__(
        self,
        receipt: PaidApiFableGuardReceipt,
        *,
        budget_ledger: PaidApiFableDailyLedger | None = None,
        utc_date: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.fable_model = receipt.fable_model
        self.per_call_budget_usd = receipt.per_call_budget_usd
        self.daily_budget_usd = receipt.daily_budget_usd
        self.prior_daily_spend_usd = receipt.prior_daily_spend_usd
        self.default_max_output_tokens = receipt.max_output_tokens
        self.default_estimated_input_tokens = receipt.estimated_input_tokens
        self.cache_write_ttl: CacheWriteTtlMode = receipt.cache_write_ttl
        self._ledger = (
            _DEFAULT_PAID_API_FABLE_DAILY_LEDGER if budget_ledger is None else budget_ledger
        )
        self._utc_date = utc_date
        self._calls_dispatched = 0

    @property
    def ledger(self) -> PaidApiFableDailyLedger:
        return self._ledger

    @property
    def cumulative_spend_usd(self) -> Decimal:
        ledger_spend = self._ledger.current_spend(self.fable_model, self._utc_date)
        return (
            ledger_spend
            if ledger_spend >= self.prior_daily_spend_usd
            else self.prior_daily_spend_usd
        )

    @property
    def remaining_daily_budget_usd(self) -> Decimal:
        rem = self.daily_budget_usd - self.cumulative_spend_usd
        return rem if rem > Decimal("0") else Decimal("0")

    @property
    def calls_dispatched(self) -> int:
        with self._lock:
            return self._calls_dispatched

    def reserve_call(
        self,
        *,
        max_output_tokens: int | None = None,
        estimated_input_tokens: int | None = None,
        num_choices: int = 1,
    ) -> Decimal:
        """Reserve worst-case USD for one runtime call; raise on any cap or policy breach."""
        if isinstance(num_choices, bool) or not isinstance(num_choices, int) or num_choices <= 0:
            raise ValueError(f"num_choices must be a positive int, got {num_choices!r}")
        if num_choices != 1:
            raise PermissionError(
                f"Paid-API Fable multi-choice dispatch (n={num_choices}) is forbidden "
                "(fail-closed; only n=1 permitted)"
            )
        if max_output_tokens is None:
            out_tokens = self.default_max_output_tokens
        else:
            validated_out = validate_paid_api_fable_output_tokens(
                max_output_tokens, fable_model=self.fable_model
            )
            out_tokens = max(self.default_max_output_tokens, validated_out)
        if estimated_input_tokens is None:
            in_tokens = self.default_estimated_input_tokens
        else:
            if (
                isinstance(estimated_input_tokens, bool)
                or not isinstance(estimated_input_tokens, int)
                or estimated_input_tokens < 0
            ):
                raise ValueError(
                    "estimated_input_tokens must be a non-negative int, "
                    f"got {estimated_input_tokens!r}"
                )
            # Never allow runtime input estimate below the validated receipt floor.
            in_tokens = max(self.default_estimated_input_tokens, estimated_input_tokens)
        projected = project_fable_worst_case_call_usd(
            fable_model=self.fable_model,
            estimated_input_tokens=in_tokens,
            max_output_tokens=out_tokens,
            cache_write_ttl=self.cache_write_ttl,
        )
        if projected > self.per_call_budget_usd:
            raise DailyBudgetExceededError(
                f"Paid-API Fable runtime call projected cost {projected} exceeds "
                f"per_call_budget_usd={self.per_call_budget_usd} (fail-closed)"
            )
        self._ledger.reserve(
            fable_model=self.fable_model,
            projected_call_usd=projected,
            daily_budget_usd=self.daily_budget_usd,
            prior_daily_spend_usd=self.prior_daily_spend_usd,
            utc_date=self._utc_date,
        )
        with self._lock:
            self._calls_dispatched += 1
        return projected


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
    consumer_fable_decision: ConsumerFableCapDecision | None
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
            "consumer_fable_decision": (
                self.consumer_fable_decision.to_dict()
                if self.consumer_fable_decision is not None
                else None
            ),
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


def _validate_strict_non_negative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _validate_strict_non_negative_decimal(value: Any, *, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{name} must be a finite non-negative Decimal, got {value!r}")
    if value < Decimal("0"):
        raise ValueError(f"{name} must be a finite non-negative Decimal, got {value!r}")
    return value


def _exact_upper_add(a: Decimal, b: Decimal) -> Decimal:
    """Add two finite Decimals immune to ambient thread-local precision/rounding tampering."""
    prec = max(50, len(a.as_tuple().digits) + len(b.as_tuple().digits) + 16)
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_CEILING
        return a + b


def _validate_strict_percentage_decimal(value: Any, *, name: str) -> Decimal:
    val = _validate_strict_non_negative_decimal(value, name=name)
    if val > _ONE_HUNDRED_PCT:
        raise ValueError(f"{name} must be within [0, 100], got {val}")
    return val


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

    all_frontier_anthropic = (
        OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER["anthropic"] | _PAID_API_OPT_IN_FABLE_ACCEPTED_ALIASES
    )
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
    return author_families, reviewer_family


def evaluate_consumer_fable_cap(
    *,
    consumer_fable_weekly_usage_pct: Decimal | None,
    projected_fable_call_pct: Decimal = Decimal("0"),
) -> ConsumerFableCapDecision:
    """Enforce the <= 50% consumer Fable-only weekly quota cap, auto-spilling to Opus 5.5.

    Owner policy:
    - Applies strictly to `claude-fable-5-2`.
    - Completely decoupled from `claude-opus-5-5` (Opus 5.5 remains eligible regardless of Fable
      weekly quota saturation).
    - Fail-closed when `consumer_fable_weekly_usage_pct` is `None` (unknown usage spills to Opus).
    - Spills cleanly to `claude-opus-5-5` whenever usage has reached/exceeded 50% OR when
      `observed_usage_pct + projected_fable_call_pct > 50%`.
    """
    projected = _validate_strict_percentage_decimal(
        projected_fable_call_pct, name="projected_fable_call_pct"
    )
    if consumer_fable_weekly_usage_pct is None:
        return ConsumerFableCapDecision(
            fable_permitted=False,
            selected_model=ANTHROPIC_OPUS_SPILL_SPEC.wire_model,
            spilled_to_opus=True,
            opus_decoupled_from_fable_cap=True,
            cap_pct=CONSUMER_FABLE_WEEKLY_CAP_PCT,
            observed_usage_pct=None,
            projected_call_pct=projected,
            reason="consumer_fable_usage_unknown_fail_closed",
        )
    observed = _validate_strict_percentage_decimal(
        consumer_fable_weekly_usage_pct, name="consumer_fable_weekly_usage_pct"
    )
    if observed >= CONSUMER_FABLE_WEEKLY_CAP_PCT:
        return ConsumerFableCapDecision(
            fable_permitted=False,
            selected_model=ANTHROPIC_OPUS_SPILL_SPEC.wire_model,
            spilled_to_opus=True,
            opus_decoupled_from_fable_cap=True,
            cap_pct=CONSUMER_FABLE_WEEKLY_CAP_PCT,
            observed_usage_pct=observed,
            projected_call_pct=projected,
            reason="consumer_fable_cap_reached",
        )
    if _exact_upper_add(observed, projected) > CONSUMER_FABLE_WEEKLY_CAP_PCT:
        return ConsumerFableCapDecision(
            fable_permitted=False,
            selected_model=ANTHROPIC_OPUS_SPILL_SPEC.wire_model,
            spilled_to_opus=True,
            opus_decoupled_from_fable_cap=True,
            cap_pct=CONSUMER_FABLE_WEEKLY_CAP_PCT,
            observed_usage_pct=observed,
            projected_call_pct=projected,
            reason="consumer_fable_projected_cap_exceeded",
        )
    return ConsumerFableCapDecision(
        fable_permitted=True,
        selected_model=TIER_S_FABLE_SPEC.wire_model,
        spilled_to_opus=False,
        opus_decoupled_from_fable_cap=True,
        cap_pct=CONSUMER_FABLE_WEEKLY_CAP_PCT,
        observed_usage_pct=observed,
        projected_call_pct=projected,
        reason="within_consumer_fable_50pct_cap",
    )


def normalize_paid_api_fable_model(fable_model: str = CANONICAL_FABLE_MODEL) -> str:
    """Validate and return canonical live `:20128` paid-API Fable slug; fail closed otherwise."""
    norm = _validate_raw_identifier_hygiene(fable_model, name="fable_model")
    if "/" in norm:
        parts = norm.split("/")
        if len(parts) != 2 or parts[0] != "anthropic":
            raise PermissionError(
                f"Only allowlisted Anthropic Fable models {sorted(PAID_API_OPT_IN_FABLE_MODELS)} "
                f"are admitted when allow_paid_api_fable=True (got {fable_model!r}; fail-closed)"
            )
        bare = parts[1]
    else:
        bare = norm
    if bare not in _PAID_API_OPT_IN_FABLE_ACCEPTED_ALIASES:
        raise PermissionError(
            f"Only allowlisted Anthropic Fable models {sorted(PAID_API_OPT_IN_FABLE_MODELS)} "
            f"are admitted when allow_paid_api_fable=True (got {fable_model!r}; fail-closed)"
        )
    return _OMNIROUTE_FABLE_WIRE_ALIAS_MAP.get(bare, bare)


def resolve_paid_api_fable_min_output_tokens(fable_model: str = CANONICAL_FABLE_MODEL) -> int:
    """Return empirical thinking-safe output floor (`8192` base; `16384` for -high/-xhigh/-max)."""
    canonical = normalize_paid_api_fable_model(fable_model)
    if canonical in PAID_API_OPT_IN_FABLE_HIGH_VARIANTS:
        return PAID_API_FABLE_HIGH_MIN_MAX_OUTPUT_TOKENS
    return PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS


def validate_paid_api_fable_output_tokens(
    max_tokens: int | None,
    *,
    fable_model: str = CANONICAL_FABLE_MODEL,
) -> int:
    """Resolve & enforce paid-API Fable output floor (`>= 8192` base; `>= 16384` high variants)."""
    canonical = normalize_paid_api_fable_model(fable_model)
    min_floor = resolve_paid_api_fable_min_output_tokens(canonical)
    if max_tokens is None:
        return min_floor
    resolved = _validate_strict_positive_int(max_tokens, name="max_output_tokens")
    if resolved < min_floor:
        raise ValueError(
            f"Paid-API Fable call {canonical!r} requires max_output_tokens >= {min_floor} "
            f"(got {resolved}; prevents 100% internal-thinking truncation empirically proven "
            "at 4096 in Wave 42)"
        )
    if resolved > ANTHROPIC_FRONTIER_MAX_OUTPUT_TOKENS_LIMIT:
        raise ValueError(
            f"Paid-API Fable call {canonical!r} max_output_tokens={resolved} exceeds model limit "
            f"({ANTHROPIC_FRONTIER_MAX_OUTPUT_TOKENS_LIMIT})"
        )
    return resolved


def project_fable_worst_case_call_usd(
    *,
    fable_model: str = CANONICAL_FABLE_MODEL,
    estimated_input_tokens: int = 0,
    max_output_tokens: int | None = None,
    cache_write_ttl: CacheWriteTtlMode = "none",
) -> Decimal:
    """Compute exact finite Decimal worst-case USD liability for one `claude-fable-5-2*` call."""
    canonical = normalize_paid_api_fable_model(fable_model)
    in_tokens = _validate_strict_non_negative_int(
        estimated_input_tokens, name="estimated_input_tokens"
    )
    out_tokens = validate_paid_api_fable_output_tokens(max_output_tokens, fable_model=canonical)
    if cache_write_ttl not in ALLOWED_CACHE_WRITE_TTL_MODES:
        raise ValueError(
            f"cache_write_ttl must be in {sorted(ALLOWED_CACHE_WRITE_TTL_MODES)}, "
            f"got {cache_write_ttl!r}"
        )
    pricing = resolve_model_pricing(
        "anthropic",
        CANONICAL_FABLE_MODEL,
        total_input_tokens=in_tokens,
    )
    if cache_write_ttl == "1h":
        input_mult = pricing.cache_write_1h_multiplier
    elif cache_write_ttl == "5m":
        input_mult = pricing.cache_write_5m_multiplier
    else:
        input_mult = Decimal("1")
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = ROUND_CEILING
        return (
            Decimal(in_tokens) * input_mult * pricing.input_usd_per_1m
            + Decimal(out_tokens) * pricing.output_usd_per_1m
        ) / _ONE_MILLION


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
    """Fail-closed validation for explicit paid-API `claude-fable-5-2*` opt-in on omniroute-direct.

    Default `allow_paid_api_fable=False` always fails closed (`0% Fable policy`).
    Opt-in `allow_paid_api_fable=True` requires ALL of:
    1. Allowlisted Fable model (`claude-fable-5-2` with `max_output_tokens >= 8192`, or
       `-high`/`-xhigh`/`-max` with `max_output_tokens >= 16384`).
    2. `transport_mode == "omniroute-direct"` (never `direct`).
    3. `credits_only_fail_closed is True` (strict bool; $0 card fallback).
    4. Strict finite positive Decimal `daily_budget_usd <= $10.00` ceiling.
    5. Strict finite positive Decimal `per_call_budget_usd <= min($2.00 ceiling, daily_budget_usd)`
       (defaults to `min($0.50, daily_budget_usd)` when omitted).
    6. Exact Decimal worst-case projected call cost within BOTH `per_call_budget_usd` AND
       remaining `daily_budget_usd - prior_daily_spend_usd`.
    """
    opt_in = validate_strict_bool(allow_paid_api_fable, name="allow_paid_api_fable")
    if not opt_in:
        raise PermissionError(
            "Model 'anthropic/claude-fable-5-2' is forbidden on banked-API / OmniRoute routes "
            "(0% Fable policy; set allow_paid_api_fable=True on omniroute-direct with "
            "credits_only_fail_closed=True and strict Decimal per-call & daily caps to opt in)"
        )
    assert_credits_only_fail_closed(credits_only_fail_closed)
    if transport_mode != BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        raise PermissionError(
            f"Paid-API Fable opt-in requires transport={BANKED_API_TRANSPORT_OMNIROUTE_DIRECT!r} "
            f"(got {transport_mode!r}; fail-closed)"
        )
    canonical_fable = normalize_paid_api_fable_model(fable_model)
    min_floor = resolve_paid_api_fable_min_output_tokens(canonical_fable)
    resolved_out_tokens = validate_paid_api_fable_output_tokens(
        max_output_tokens, fable_model=canonical_fable
    )

    daily_cap = _validate_required_daily_budget_usd(daily_budget_usd)
    if daily_cap > MAX_PAID_API_FABLE_DAILY_BUDGET_USD_CEILING:
        raise DailyBudgetExceededError(
            f"Paid-API Fable daily_budget_usd={daily_cap} exceeds hard ceiling "
            f"{MAX_PAID_API_FABLE_DAILY_BUDGET_USD_CEILING} (fail-closed)"
        )
    prior_spend = _validate_strict_non_negative_decimal(
        prior_daily_spend_usd, name="prior_daily_spend_usd"
    )
    if prior_spend >= daily_cap:
        raise DailyBudgetExceededError(
            f"Paid-API Fable daily budget exhausted before call: "
            f"prior_daily_spend_usd={prior_spend} >= daily_budget_usd={daily_cap}"
        )

    if per_call_budget_usd is None:
        per_call_cap = min(DEFAULT_PAID_API_FABLE_PER_CALL_BUDGET_USD, daily_cap)
    else:
        if isinstance(per_call_budget_usd, bool) or not isinstance(per_call_budget_usd, Decimal):
            raise ValueError(
                f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
            )
        if not per_call_budget_usd.is_finite():
            raise ValueError(
                f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
            )
        if per_call_budget_usd <= Decimal("0"):
            raise DailyBudgetExceededError(
                f"Paid-API Fable per_call_budget_usd must be > 0 (got {per_call_budget_usd})"
            )
        if per_call_budget_usd > MAX_PAID_API_FABLE_PER_CALL_BUDGET_USD_CEILING:
            raise DailyBudgetExceededError(
                f"Paid-API Fable per_call_budget_usd={per_call_budget_usd} exceeds hard ceiling "
                f"{MAX_PAID_API_FABLE_PER_CALL_BUDGET_USD_CEILING} (fail-closed)"
            )
        if per_call_budget_usd > daily_cap:
            raise DailyBudgetExceededError(
                f"Paid-API Fable per_call_budget_usd={per_call_budget_usd} exceeds "
                f"daily_budget_usd={daily_cap} (fail-closed)"
            )
        per_call_cap = per_call_budget_usd

    projected_call_usd = project_fable_worst_case_call_usd(
        fable_model=canonical_fable,
        estimated_input_tokens=estimated_input_tokens,
        max_output_tokens=resolved_out_tokens,
        cache_write_ttl=cache_write_ttl,
    )
    if projected_call_usd > per_call_cap:
        raise DailyBudgetExceededError(
            f"Paid-API Fable projected worst-case call cost {projected_call_usd} exceeds "
            f"per_call_budget_usd={per_call_cap} (fail-closed)"
        )
    projected_daily_spend = _exact_upper_add(prior_spend, projected_call_usd)
    if projected_daily_spend > daily_cap:
        raise DailyBudgetExceededError(
            f"Paid-API Fable projected daily spend {projected_daily_spend} exceeds "
            f"daily_budget_usd={daily_cap} (fail-closed)"
        )
    return PaidApiFableGuardReceipt(
        fable_permitted=True,
        fable_model=canonical_fable,
        transport_mode=transport_mode,
        credits_only_fail_closed=True,
        per_call_budget_usd=per_call_cap,
        daily_budget_usd=daily_cap,
        prior_daily_spend_usd=prior_spend,
        projected_call_usd=projected_call_usd,
        min_output_tokens_floor=min_floor,
        max_output_tokens=resolved_out_tokens,
        estimated_input_tokens=estimated_input_tokens,
        cache_write_ttl=cache_write_ttl,
    )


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
    """Resolve the fail-closed Tier-S (AA Index 60-65) opposite-family review plan.

    Routing matrix:
    - 1-family author:
      - `google`    -> #1 `openai/gpt-6.3-astra` (64),
                       #2 `anthropic/claude-fable-5-2` (65, guarded, >=8192 / >=16384 high)
                          or spill `claude-opus-5-5`
      - `openai`    -> #1 `anthropic/claude-fable-5-2` (65, guarded, >=8192 / >=16384 high)
                          or spill `claude-opus-5-5`,
                       #2 `gemini/gemini-4-neon` (62) / `gemini/gemini-4-carbon` (60, >=8192)
      - `anthropic` -> #1 `openai/gpt-6.3-astra` (64),
                       #2 `gemini/gemini-4-neon` (62) / `gemini/gemini-4-carbon` (60, >=8192)
    - 2-family author -> ONLY the single disjoint 3rd family (`secondary=None`).
    - 3-family author -> raises `NoDisjointReviewerFamilyError` (fail-closed).
    """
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

    # Reject ambiguous cross-channel option combinations fail-closed.
    if channel == "consumer_cli" and (opt_in_paid_fable or strict_paid_fable):
        raise ValueError(
            "allow_paid_api_fable / strict_paid_api_fable is only valid for "
            "channel='paid_api_omniroute', not 'consumer_cli' (fail-closed)"
        )
    validated_projected_pct = _validate_strict_percentage_decimal(
        projected_fable_call_pct, name="projected_fable_call_pct"
    )
    if channel == "paid_api_omniroute" and (
        consumer_fable_weekly_usage_pct is not None or validated_projected_pct != Decimal("0")
    ):
        raise ValueError(
            "consumer_fable_weekly_usage_pct / projected_fable_call_pct are only valid for "
            "channel='consumer_cli', not 'paid_api_omniroute' (fail-closed)"
        )

    # Validate output token floors up-front (fail-closed regardless of active channel/branch).
    raw_fable_canonical = (
        CANONICAL_FABLE_MODEL
        if fable_effort == "default"
        else f"{CANONICAL_FABLE_MODEL}-{fable_effort}"
    )
    fable_canonical = (
        normalize_paid_api_fable_model(raw_fable_canonical)
        if channel == "paid_api_omniroute"
        else raw_fable_canonical
    )
    fable_min_floor = resolve_paid_api_fable_min_output_tokens(raw_fable_canonical)
    validated_fable_tokens = validate_paid_api_fable_output_tokens(
        fable_max_output_tokens, fable_model=raw_fable_canonical
    )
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
    fable_spec = TierSReviewerSpec(
        family=TIER_S_FABLE_SPEC.family,
        canonical_model=fable_canonical,
        wire_model=f"anthropic/{fable_canonical}",
        aa_index=TIER_S_FABLE_SPEC.aa_index,
        default_effort=fable_effort,
        allowed_efforts=TIER_S_FABLE_SPEC.allowed_efforts,
        min_output_tokens=fable_min_floor,
        configured_output_tokens=validated_fable_tokens,
        max_output_tokens_limit=TIER_S_FABLE_SPEC.max_output_tokens_limit,
        is_fable=True,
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

    # Validate paid-API Fable opt-in even if caller requested it on a non-Anthropic-disjoint plan,
    # so broken credit caps never silently pass.
    consumer_decision: ConsumerFableCapDecision | None = None
    paid_fable_receipt: PaidApiFableGuardReceipt | None = None
    anthropic_spec: TierSReviewerSpec = ANTHROPIC_OPUS_SPILL_SPEC
    fable_spilled_to_opus = False
    fable_spill_reason: str | None = None

    if channel == "paid_api_omniroute" and opt_in_paid_fable:
        paid_fable_receipt = validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            fable_model=fable_canonical,
            transport_mode=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            max_output_tokens=validated_fable_tokens,
            estimated_input_tokens=estimated_input_tokens,
        )

    if "anthropic" in disjoint_set:
        if channel == "consumer_cli":
            consumer_decision = evaluate_consumer_fable_cap(
                consumer_fable_weekly_usage_pct=consumer_fable_weekly_usage_pct,
                projected_fable_call_pct=validated_projected_pct,
            )
            if consumer_decision.fable_permitted:
                anthropic_spec = fable_spec
            else:
                anthropic_spec = ANTHROPIC_OPUS_SPILL_SPEC
                fable_spilled_to_opus = True
                fable_spill_reason = consumer_decision.reason
        elif opt_in_paid_fable:
            anthropic_spec = fable_spec
        else:
            if strict_paid_fable:
                validate_paid_api_fable_opt_in(
                    allow_paid_api_fable=False,
                    fable_model=fable_canonical,
                    transport_mode=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
                    credits_only_fail_closed=credits_only_fail_closed,
                    daily_budget_usd=daily_budget_usd,
                    per_call_budget_usd=per_call_budget_usd,
                    prior_daily_spend_usd=prior_daily_spend_usd,
                    max_output_tokens=validated_fable_tokens,
                    estimated_input_tokens=estimated_input_tokens,
                )
            anthropic_spec = ANTHROPIC_OPUS_SPILL_SPEC
            fable_spilled_to_opus = True
            fable_spill_reason = "paid_api_fable_opt_in_required"

    spec_by_family: dict[ProviderFamily, TierSReviewerSpec] = {
        "openai": astra_spec,
        "anthropic": anthropic_spec,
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

    fable_selected = primary.is_fable or (secondary is not None and secondary.is_fable)
    return TierSReviewPlan(
        schema_version=TIERS_REVIEW_POLICY_SCHEMA_VERSION,
        author_families=tuple(sorted(author_families)),
        disjoint_families=tuple(ordered_disjoint_families),
        channel=channel,
        primary=primary,
        secondary=secondary,
        google_tier_s_alternatives=google_alts if "google" in disjoint_set else (),
        fable_permitted=fable_selected,
        fable_spilled_to_opus=fable_spilled_to_opus,
        fable_spill_reason=fable_spill_reason,
        opus_decoupled_from_fable_cap=True,
        credits_only_fail_closed=True,
        consumer_fable_decision=consumer_decision,
        paid_api_fable_receipt=paid_fable_receipt if fable_selected else None,
    )


__all__ = [
    "ALL_PROVIDER_FAMILIES",
    "ALLOWED_ASTRA_REVIEW_EFFORTS",
    "ALLOWED_CACHE_WRITE_TTL_MODES",
    "ALLOWED_FABLE_EFFORT_TIERS",
    "ALLOWED_GOOGLE_TIER_S_PREFERENCES",
    "ALLOWED_REVIEW_CHANNELS",
    "ANTHROPIC_FRONTIER_MAX_OUTPUT_TOKENS_LIMIT",
    "ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS",
    "ANTHROPIC_OPUS_SPILL_SPEC",
    "AstraReviewEffort",
    "CANONICAL_ASTRA_MODEL",
    "CANONICAL_CARBON_MODEL",
    "CANONICAL_FABLE_MODEL",
    "CANONICAL_HAIKU_MODEL",
    "CANONICAL_HYDROGEN_MODEL",
    "CANONICAL_NEON_MODEL",
    "CANONICAL_OPUS_SPILL_MODEL",
    "CANONICAL_SONNET_MODEL",
    "CONSUMER_FABLE_WEEKLY_CAP_PCT",
    "CacheWriteTtlMode",
    "ConsumerFableCapDecision",
    "DEFAULT_PAID_API_FABLE_DAILY_BUDGET_USD",
    "DEFAULT_PAID_API_FABLE_PER_CALL_BUDGET_USD",
    "FABLE_MODEL_RE",
    "FORBIDDEN_MODEL_SECRET_PREFIXES",
    "FORBIDDEN_VIRTUAL_NAMESPACES",
    "FableEffortTier",
    "GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS",
    "GEMINI4_MAX_OUTPUT_TOKENS_LIMIT",
    "GEMINI4_MIN_MAX_OUTPUT_TOKENS",
    "GoogleTierSPreference",
    "LEGACY_MODEL_RE",
    "MAX_PAID_API_FABLE_DAILY_BUDGET_USD_CEILING",
    "MAX_PAID_API_FABLE_PER_CALL_BUDGET_USD_CEILING",
    "NoDisjointReviewerFamilyError",
    "OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER",
    "OMNIROUTE_LIVE_FABLE_WIRE_MODELS",
    "OMNIROUTE_WIRE_PREFIX_BY_PROVIDER",
    "OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT",
    "OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS",
    "PAID_API_FABLE_HIGH_MIN_MAX_OUTPUT_TOKENS",
    "PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS",
    "PAID_API_OPT_IN_FABLE_HIGH_VARIANTS",
    "PAID_API_OPT_IN_FABLE_MODELS",
    "PaidApiFableGuardReceipt",
    "ProviderFamily",
    "ReviewChannel",
    "TIERS_REVIEW_POLICY_SCHEMA_VERSION",
    "TIER_S_AA_INDEX_MAX",
    "TIER_S_AA_INDEX_MIN",
    "TIER_S_ASTRA_SPEC",
    "TIER_S_CARBON_SPEC",
    "TIER_S_FABLE_SPEC",
    "TIER_S_NEON_SPEC",
    "TIER_S_REVIEWER_CATALOG",
    "TierSReviewPlan",
    "TierSReviewerSpec",
    "assert_credits_only_fail_closed",
    "assert_opposite_family_reviewer",
    "evaluate_consumer_fable_cap",
    "normalize_paid_api_fable_model",
    "project_fable_worst_case_call_usd",
    "resolve_author_families",
    "resolve_paid_api_fable_min_output_tokens",
    "resolve_provider_family",
    "resolve_tier_s_review_plan",
    "validate_gemini_carbon_output_tokens",
    "validate_paid_api_fable_opt_in",
    "validate_paid_api_fable_output_tokens",
    "validate_strict_bool",
]
