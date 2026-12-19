"""Declarative Banked-API SOTA Workload Catalog & Fail-Closed Admission Planner.

Off-hot-path Lane-2 planner integrating directly with `evals.decimal_meter` and
`evals.banked_api_pool_ledger` (zero duplicated pricing or ledger logic, zero network calls):

- Strictly paper/research/eval-only (`paper_only=True`, `live_execution_enabled=False`,
  `order_eligible=False`, `mac_broker_ports=0`, immutable `src/tier0_sota/risk.py` SHA-256).
- Strictly `api-key` + `direct` transport only: refuses legacy models (`gemini-2*`,
  `gemini-3*`, `gpt-6.[0-2]*`, `claude-4*`, `opus-4*`, etc.), refuses interactive OAuth credential
  mixing (`interactive-oauth`, consumer OAuth env overrides), refuses `omniroute-direct` and
  enabled `OMNIROUTE_EMERGENCY_FALLBACK`, and pins `DOTENV_PATH=/dev/null`.
- Strictly enforces Fable `<= 50%` weekly cap if `claude-fable-5-2` is requested,
  the USD 25.00 banked-API pool floor, per-day USD cap (`<= USD 20.00`), monthly
  `PoolLedger` headroom, and Gemini 4 thinking-token output floors (`>= 4096` single-case
  generative, `>= 8192` multi-symbol/batch synthesis; `0` for embedding-only models) before
  admitting any paid workload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.banked_api_pool_ledger import (  # noqa: E402
    BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD,
    LedgerState,
    PoolLedger,
    PoolLedgerCapExceededError,
    compute_pool_rotation_telemetry,
    resolve_pool_daily_cap_usd,
    resolve_pool_monthly_cap_usd,
)
from evals.decimal_meter import (  # noqa: E402
    BANKED_API_POOL_FLOOR_USD,
    BANKED_API_TRANSPORT_DIRECT,
    BANKED_API_TRANSPORT_ENV,
    DEFAULT_ANTHROPIC_PRICING_BY_MODEL,
    DEFAULT_GOOGLE_PRICING_BY_MODEL,
    DEFAULT_OPENAI_PRICING_BY_MODEL,
    FORBIDDEN_GOOGLE_KEY_ENV_VARS,
    GOOGLE_API_KEY_ENV,
    OMNIROUTE_BASE_URL_ENV,
    OMNIROUTE_EMERGENCY_FALLBACK_ENV,
    BankedPoolBalance,
    DailyBudgetExceededError,
    GenAiProvider,
    ModelPricing,
    _assert_projected_spend_within_budget,
    _normalize_model_id,
    _validate_required_daily_budget_usd,
    resolve_banked_api_pool_balance,
    resolve_banked_api_transport,
    resolve_model_pricing,
)

CATALOG_SCHEMA_VERSION: str = "tier0.banked-api-sota-workloads.v1"
PLAN_SCHEMA_VERSION: str = "tier0.banked-api-sota-plan.v1"
ADMISSION_SCHEMA_VERSION: str = "tier0.banked-api-sota-admission.v1"
DEFAULT_CATALOG_PATH: Path = Path(__file__).resolve().with_name("workloads.json")

EXPECTED_RISK_PY_SHA256: str = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
DEFAULT_DAILY_BUDGET_CAP_USD: Decimal = Decimal("20.00")
MAX_DAILY_BUDGET_CAP_USD: Decimal = Decimal("20.00")
MAX_FABLE_WEEKLY_UTILIZATION_PCT: Decimal = Decimal("50")
GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS: int = 4096
GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS: int = 8192
FABLE_WEEKLY_UTILIZATION_ENV: str = "TIER0_FABLE_WEEKLY_UTILIZATION_PCT"
ALLOWED_AUTH_MODE: Literal["api-key"] = "api-key"
ALLOWED_TRANSPORT_MODE: Literal["direct"] = BANKED_API_TRANSPORT_DIRECT
REQUIRED_FNOX_PROFILE: Literal["banked_api"] = "banked_api"
DOTENV_PATH_ENV: str = "DOTENV_PATH"
DOTENV_CONFIG_PATH_ENV: str = "DOTENV_CONFIG_PATH"
LIVE_EXECUTION_ENABLED_ENV: str = "LIVE_EXECUTION_ENABLED"

PROVIDER_API_KEY_ENV: Mapping[GenAiProvider, str] = MappingProxyType(
    {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "google": GOOGLE_API_KEY_ENV,
    }
)

POOL_PREFIX_BY_PROVIDER: Mapping[GenAiProvider, str] = MappingProxyType(
    {
        "anthropic": "WSL-A",
        "google": "WSL-G",
        "openai": "WSL-O",
    }
)

ALLOWED_FRONTIER_MODELS_BY_PROVIDER: Mapping[GenAiProvider, frozenset[str]] = MappingProxyType(
    {
        "anthropic": frozenset(
            {
                "claude-opus-5-5",
                "claude-sonnet-5-5",
                "claude-haiku-5-5",
                "claude-fable-5-2",
            }
        ),
        "openai": frozenset(
            {
                "gpt-6.3-astra",
                "text-embedding-3-large",
            }
        ),
        "google": frozenset(
            {
                "gemini-4-neon",
                "gemini-4-carbon",
                "gemini-4-hydrogen",
                "gemini-embedding-2",
            }
        ),
    }
)

PINNED_FRONTIER_PRICING_OVERRIDES: Mapping[tuple[GenAiProvider, str], ModelPricing] = (
    MappingProxyType(
        {
            # Frontier embedding model not yet in evals.decimal_meter default OpenAI table;
            # gpt-6.3-astra, gemini-embedding-2, gemini-4-{neon,carbon,hydrogen}, and
            # claude-fable-5-2 are natively priced in evals.decimal_meter (#429).
            ("openai", "text-embedding-3-large"): ModelPricing(
                input_usd_per_1m=Decimal("0.13"),
                output_usd_per_1m=Decimal("0.00"),
                cache_read_multiplier=Decimal("1.00"),
                cache_write_5m_multiplier=Decimal("1.00"),
                cache_write_1h_multiplier=Decimal("1.00"),
                batch_discount_multiplier=Decimal("0.50"),
                max_input_tokens=8_191,
            ),
        }
    )
)

_LEGACY_MODEL_RE: re.Pattern[str] = re.compile(
    r"(?:"
    r"^gemini-(?:1|2(?:\.5)?|3(?:\.\d+)?)\b|"
    r"^gemini-4-argon\b|"
    r"^gpt-(?:3|4|5|6\.[012])\b|"
    r"^claude-(?:3|4)\b|"
    r"^(?:claude-)?(?:opus|sonnet|haiku)-4\b|"
    r"^claude-fable-5-1\b|"
    r"^(?:text-embedding-ada-002|ada-002|embedding-001|embedding-2-preview|text-embedding-3-small)\b"
    r")",
    re.IGNORECASE,
)
_GEMINI4_MODEL_RE: re.Pattern[str] = re.compile(r"^gemini-4(?:[-.]|$)", re.IGNORECASE)
_EMBEDDING_ONLY_MODELS: frozenset[str] = frozenset(
    {
        "gemini-embedding-2",
        "text-embedding-3-large",
    }
)
_FORBIDDEN_OAUTH_FLAG_ENVS: tuple[str, ...] = (
    "OMNIROUTE_USE_OAUTH",
    "OMNIROUTE_OAUTH_FALLBACK",
    "OMNIROUTE_AUTH_MODE",
    "CLAUDE_CODE_USE_OAUTH",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CHATGPT_OAUTH",
    "INTERACTIVE_OAUTH",
)
_FORBIDDEN_OAUTH_TOKEN_ENVS: tuple[str, ...] = (
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "OPENAI_ACCESS_TOKEN",
    "OPENAI_OAUTH_TOKEN",
    "CODEX_OAUTH_TOKEN",
    "GEMINI_CLI_OAUTH_TOKEN",
    "GOOGLE_OAUTH_ACCESS_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "AWS_BEARER_TOKEN_BEDROCK",
)
_CANONICAL_DIRECT_BASE_URLS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "ANTHROPIC_BASE_URL": frozenset({"https://api.anthropic.com"}),
        "OPENAI_BASE_URL": frozenset({"https://api.openai.com", "https://api.openai.com/v1"}),
        "OPENAI_API_BASE": frozenset({"https://api.openai.com", "https://api.openai.com/v1"}),
        "GEMINI_BASE_URL": frozenset({"https://generativelanguage.googleapis.com"}),
        "GOOGLE_GEMINI_BASE_URL": frozenset({"https://generativelanguage.googleapis.com"}),
    }
)
_FORBIDDEN_PROXY_ENV_PREFIXES: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "FTP_PROXY",
    "WS_PROXY",
    "WSS_PROXY",
)
_FORBIDDEN_UNCONDITIONAL_BASE_VARS: tuple[str, ...] = (
    OMNIROUTE_BASE_URL_ENV,
    "ANTHROPIC_API_BASE",
    "ANTHROPIC_API_HOST",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_VERTEX_BASE_URL",
    "OPENAI_API_BASE_URL",
    "OPENAI_API_HOST",
    "GOOGLE_BASE_URL",
    "GOOGLE_API_BASE",
    "GOOGLE_API_HOST",
    "GEMINI_API_BASE",
    "GEMINI_API_HOST",
)
_SHELL_METACHAR_RE: re.Pattern[str] = re.compile(r"[&;|`$\n\r\x00<>]")
_INLINE_ENV_ASSIGN_RE: re.Pattern[str] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_ALLOWED_TEMPLATE_ZERO_ARG_FLAGS: frozenset[str] = frozenset({"--dry-run", "--admit"})
_ALLOWED_TEMPLATE_VALUE_FLAGS: frozenset[str] = frozenset(
    {"--provider", "--model", "--daily-budget-usd", "--workload"}
)
_FORBIDDEN_TEMPLATE_ARG_MARKERS: tuple[str, ...] = (
    "base-url",
    "base_url",
    "api-base",
    "api_base",
    "api-host",
    "api_host",
    "endpoint",
    "proxy",
    "model-args",
    "model_args",
    "model-config",
    "model_config",
    "task-config",
    "task_config",
    "oauth",
    "fallback",
    "http://",
    "https://",
)
_ENDPOINT_OVERRIDE_SUFFIXES: tuple[str, ...] = (
    "_BASE_URL",
    "_API_BASE",
    "_API_HOST",
    "_API_BASE_URL",
    "_ENDPOINT",
    "_ENDPOINT_URL",
)
_OTEL_LOOPBACK_ENDPOINT_VARS: frozenset[str] = frozenset(
    {
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    }
)
_LOOPBACK_HTTP_URL_RE: re.Pattern[str] = re.compile(
    r"^https?://127\.0\.0\.1(?::\d{1,5})?(?:/.*)?$",
    re.IGNORECASE,
)
_SECRET_VALUE_RE: re.Pattern[str] = re.compile(
    r"(?:"
    r"AGE-SECRET-KEY-[0-9A-Za-z]+|"
    r"\bsk-(?:ant|proj|live|test)?-[A-Za-z0-9_-]{12,}|"
    r"\bAIza[0-9A-Za-z_-]{20,}|"
    r"\bghp_[A-Za-z0-9]{16,}|"
    r"\bAK[A-Z0-9]{16,}"
    r")"
)
_FORBIDDEN_LIVE_PORTS: frozenset[int] = frozenset({4001, 7496, 8796, 8798})
_VALID_FALSE_VALUES: frozenset[str] = frozenset({"false", "0", "no", "off"})

WorkloadCategory = Literal[
    "harness_pr_regression",
    "safety_multi_turn_agent_eval",
    "durable_filing_catalyst_research",
    "semantic_memory_knowledge_rag",
    "dspy_prompt_rubric_calibration",
]


class BankedApiPlannerError(ValueError):
    """Base fail-closed error for banked-API SOTA workload planning."""


class CatalogValidationError(BankedApiPlannerError):
    """Raised when the declarative workload catalog fails structural or policy validation."""


class LegacyModelRejectedError(BankedApiPlannerError):
    """Raised when a workload requests a legacy or unapproved non-frontier model."""


class FableUtilizationCapExceededError(BankedApiPlannerError):
    """Raised when a Fable workload exceeds or cannot prove <= 50% weekly utilization."""


class AuthTransportIsolationError(PermissionError):
    """Raised when interactive OAuth, OmniRoute, .env leakage, or key conflicts are detected."""


class SafetyLockViolationError(PermissionError):
    """Raised when paper-only, live_execution_enabled=False, or risk.py SHA invariants break."""


def _parse_finite_decimal(raw: Any, *, name: str) -> Decimal:
    if isinstance(raw, (bool, float)):
        raise CatalogValidationError(
            f"{name} must be a Decimal or decimal string (never bool/float), "
            f"got {type(raw).__name__}"
        )
    if isinstance(raw, Decimal):
        value = raw
    elif isinstance(raw, (int, str)):
        text = str(raw).strip()
        if not text:
            raise CatalogValidationError(f"{name} must not be empty")
        try:
            value = Decimal(text)
        except InvalidOperation as exc:
            raise CatalogValidationError(f"{name} is not a valid decimal: {raw!r}") from exc
    else:
        raise CatalogValidationError(
            f"{name} must be a Decimal or decimal string, got {type(raw).__name__}"
        )
    if not value.is_finite():
        raise CatalogValidationError(f"{name} must be finite, got {raw!r}")
    return value


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def assert_no_secret_leaks(payload: Any, *, context: str = "plan") -> None:
    """Fail closed if any serialized key/value contains secret material or live broker targets."""
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_str = str(key)
            assert_no_secret_leaks(key_str, context=f"{context}.key")
            assert_no_secret_leaks(value, context=f"{context}.{key_str}")
        return
    if isinstance(payload, (list, tuple)):
        for idx, elem in enumerate(payload):
            assert_no_secret_leaks(elem, context=f"{context}[{idx}]")
        return
    if isinstance(payload, str):
        if _SECRET_VALUE_RE.search(payload):
            raise AuthTransportIsolationError(
                f"Potential credential/secret material detected in {context} (redacted)"
            )
        lowered = payload.lower()
        if "api.alpaca.markets" in lowered:
            raise SafetyLockViolationError(
                f"Forbidden live broker endpoint referenced in {context}"
            )


def verify_risk_kernel_sha256(repo_root: Path | None = None) -> str:
    """Verify immutable src/tier0_sota/risk.py SHA-256 without mutating it."""
    root = REPO_ROOT if repo_root is None else repo_root
    risk_path = root / "src" / "tier0_sota" / "risk.py"
    if not risk_path.is_file():
        raise SafetyLockViolationError(f"Immutable risk kernel missing at {risk_path}")
    actual = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    if actual != EXPECTED_RISK_PY_SHA256:
        raise SafetyLockViolationError(
            f"Immutable src/tier0_sota/risk.py SHA-256 mismatch: "
            f"expected {EXPECTED_RISK_PY_SHA256}, got {actual}"
        )
    return actual


class PricingOverrideSpec(BaseModel):
    """Exact Decimal pricing override for pinned frontier models outside decimal_meter defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_usd_per_1m: str
    output_usd_per_1m: str
    cache_read_multiplier: str
    max_input_tokens: int = Field(gt=0)
    cache_write_5m_multiplier: str = "1.00"
    cache_write_1h_multiplier: str = "1.00"
    batch_discount_multiplier: str = "0.50"

    @model_validator(mode="after")
    def _validate_positive_rates(self) -> Self:
        in_rate = _parse_finite_decimal(
            self.input_usd_per_1m, name="pricing_override.input_usd_per_1m"
        )
        out_rate = _parse_finite_decimal(
            self.output_usd_per_1m, name="pricing_override.output_usd_per_1m"
        )
        cr_mult = _parse_finite_decimal(
            self.cache_read_multiplier, name="pricing_override.cache_read_multiplier"
        )
        cw5 = _parse_finite_decimal(
            self.cache_write_5m_multiplier, name="pricing_override.cache_write_5m_multiplier"
        )
        cw1 = _parse_finite_decimal(
            self.cache_write_1h_multiplier, name="pricing_override.cache_write_1h_multiplier"
        )
        batch = _parse_finite_decimal(
            self.batch_discount_multiplier, name="pricing_override.batch_discount_multiplier"
        )
        if in_rate <= Decimal("0") or out_rate < Decimal("0") or cr_mult < Decimal("0"):
            raise CatalogValidationError(
                "pricing_override requires input_usd_per_1m > 0 and non-negative output/cache rates"
            )
        if (
            cw5 <= Decimal("0")
            or cw1 <= Decimal("0")
            or batch <= Decimal("0")
            or batch > Decimal("1")
        ):
            raise CatalogValidationError(
                "pricing_override requires positive cache-write multipliers and batch in (0, 1]"
            )
        return self

    def to_model_pricing(self) -> ModelPricing:
        return ModelPricing(
            input_usd_per_1m=_parse_finite_decimal(
                self.input_usd_per_1m, name="pricing_override.input_usd_per_1m"
            ),
            output_usd_per_1m=_parse_finite_decimal(
                self.output_usd_per_1m, name="pricing_override.output_usd_per_1m"
            ),
            cache_read_multiplier=_parse_finite_decimal(
                self.cache_read_multiplier, name="pricing_override.cache_read_multiplier"
            ),
            cache_write_5m_multiplier=_parse_finite_decimal(
                self.cache_write_5m_multiplier,
                name="pricing_override.cache_write_5m_multiplier",
            ),
            cache_write_1h_multiplier=_parse_finite_decimal(
                self.cache_write_1h_multiplier,
                name="pricing_override.cache_write_1h_multiplier",
            ),
            batch_discount_multiplier=_parse_finite_decimal(
                self.batch_discount_multiplier,
                name="pricing_override.batch_discount_multiplier",
            ),
            max_input_tokens=self.max_input_tokens,
        )


class GlobalGuardrailsSpec(BaseModel):
    """Declarative global safety and auth guardrails in workloads.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paper_only: bool
    live_execution_enabled: bool
    order_eligible: bool
    broker_eligible: bool
    live_risk_mutation_allowed: bool
    off_hot_path: bool
    loopback_only: bool
    loopback_host: str
    mac_broker_ports: int
    fnox_profile: str
    auth_mode: str
    transport: str
    interactive_oauth_admitted: bool
    omniroute_direct_admitted: bool
    omniroute_emergency_fallback_admitted: bool
    dotenv_path: str
    pool_floor_usd: str
    daily_budget_cap_usd: str
    fable_weekly_cap_pct: str
    gemini4_single_case_min_output_tokens: int = Field(
        default=GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS,
        ge=GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS,
    )
    gemini4_multi_symbol_batch_min_output_tokens: int = Field(
        default=GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS,
        ge=GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS,
    )
    immutable_risk_kernel: str
    immutable_risk_sha256: str
    pit_fit_cutoff_iso: str
    sealed_holdout_range: str

    @field_validator(
        "mac_broker_ports",
        "gemini4_single_case_min_output_tokens",
        "gemini4_multi_symbol_batch_min_output_tokens",
        mode="before",
    )
    @classmethod
    def _reject_bool_guardrail_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise CatalogValidationError("Global guardrail integer fields must not be bool")
        return value


class CreditPoolSpec(BaseModel):
    """Declarative banked-API credit pool metadata (never holds raw secret values)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pool_id: str = Field(min_length=3, max_length=32)
    provider: GenAiProvider
    api_key_env: str = Field(min_length=1)
    fnox_profile: str = Field(min_length=1)
    credit_balance_usd: str
    pool_floor_usd: str
    monthly_cap_usd: str
    notes: str = Field(min_length=1)
    shared_credit_member_pool_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_pool_fields(self) -> Self:
        expected_env = PROVIDER_API_KEY_ENV[self.provider]
        if self.api_key_env != expected_env:
            raise CatalogValidationError(
                f"Pool {self.pool_id}: expected api_key_env={expected_env!r}, "
                f"got {self.api_key_env!r}"
            )
        expected_prefix = POOL_PREFIX_BY_PROVIDER[self.provider]
        if not self.pool_id.startswith(expected_prefix):
            raise CatalogValidationError(
                f"Pool {self.pool_id}: expected prefix {expected_prefix!r} for {self.provider}"
            )
        if self.fnox_profile != REQUIRED_FNOX_PROFILE:
            raise AuthTransportIsolationError(
                f"Pool {self.pool_id}: fnox_profile must be {REQUIRED_FNOX_PROFILE!r}"
            )
        floor = _parse_finite_decimal(self.pool_floor_usd, name=f"{self.pool_id}.pool_floor_usd")
        if floor < BANKED_API_POOL_FLOOR_USD:
            raise DailyBudgetExceededError(
                f"Pool {self.pool_id}: pool_floor_usd={floor} below USD {BANKED_API_POOL_FLOOR_USD}"
            )
        balance = _parse_finite_decimal(
            self.credit_balance_usd, name=f"{self.pool_id}.credit_balance_usd"
        )
        if balance <= floor:
            raise DailyBudgetExceededError(
                f"Pool {self.pool_id}: credit_balance_usd={balance} breaches USD {floor} floor"
            )
        monthly_cap = _parse_finite_decimal(
            self.monthly_cap_usd, name=f"{self.pool_id}.monthly_cap_usd"
        )
        if monthly_cap <= Decimal("0") or monthly_cap > BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD:
            raise CatalogValidationError(
                f"Pool {self.pool_id}: monthly_cap_usd={monthly_cap} outside (0, "
                f"{BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD}]"
            )
        return self


class WorkloadSpec(BaseModel):
    """Single declarative SOTA off-hot-path workload entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workload_id: str = Field(min_length=3, max_length=96)
    title: str = Field(min_length=3)
    category: WorkloadCategory
    upstream_frameworks: tuple[str, ...] = Field(min_length=1)
    repo_entrypoint: str = Field(min_length=1)
    provider: GenAiProvider
    model: str = Field(min_length=1)
    pool_id: str = Field(min_length=3)
    pool_ledger_job: str = Field(min_length=1)
    auth_mode: str
    transport: str
    fnox_profile: str
    api_key_env: str
    fnox_command_template: str = Field(min_length=1)
    estimated_input_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(ge=0)
    estimated_cache_write_1h_tokens: int = Field(default=0, ge=0)
    estimated_cache_write_5m_tokens: int = Field(default=0, ge=0)
    is_batch: bool = False
    is_multi_symbol_synthesis: bool
    runs_per_day: int = Field(gt=0)
    max_retries: int = 0
    paper_only: bool = True
    live_execution_enabled: bool = False
    order_eligible: bool = False
    off_hot_path: bool = True
    causal_known_at_ns_enforced: bool = True
    embedding_dimensions: int | None = None
    pricing_override: PricingOverrideSpec | None = None
    description: str = Field(min_length=1)

    @field_validator(
        "estimated_input_tokens",
        "max_output_tokens",
        "estimated_cache_write_1h_tokens",
        "estimated_cache_write_5m_tokens",
        "runs_per_day",
        "max_retries",
        mode="before",
    )
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise CatalogValidationError("Integer token/run counts must not be bool")
        return value

    @field_validator("is_batch", "is_multi_symbol_synthesis", mode="before")
    @classmethod
    def _reject_non_bool_scope_flags(cls, value: Any) -> Any:
        if type(value) is not bool:
            raise CatalogValidationError(
                f"Boolean workload scope flags must be strict bool, got {type(value).__name__}"
            )
        return value

    @model_validator(mode="after")
    def _validate_output_token_floor(self) -> Self:
        validate_model_frontier_policy(self.provider, self.model)
        validate_output_token_contract(self)
        return self


class WorkloadCatalog(BaseModel):
    """Top-level declarative catalog (`workloads.json`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str
    generated_by: str
    global_guardrails: GlobalGuardrailsSpec
    credit_pools: tuple[CreditPoolSpec, ...] = Field(min_length=1)
    workloads: tuple[WorkloadSpec, ...] = Field(min_length=1)


def _model_segments(model: object) -> tuple[str, ...]:
    if not isinstance(model, str):
        raise CatalogValidationError(f"model must be str, got {type(model).__name__}")
    raw = unicodedata.normalize("NFKC", model).strip().lower()
    return tuple(seg for seg in re.split(r"[/:@\s]+", raw) if seg)


def _is_gemini4_generative_model(model: object) -> bool:
    return any(
        _GEMINI4_MODEL_RE.match(seg) and "embedding" not in seg for seg in _model_segments(model)
    )


def _is_embedding_model(model: object) -> bool:
    segs = _model_segments(model)
    return any(seg in _EMBEDDING_ONLY_MODELS for seg in segs) and not any(
        _GEMINI4_MODEL_RE.match(seg) for seg in segs
    )


def _requires_google_thinking_floor(provider: object, model: object) -> bool:
    if _is_embedding_model(model):
        return False
    return provider == "google" or _is_gemini4_generative_model(model)


def _validate_gemini4_floor_bounds(
    *,
    single_case_min: int,
    multi_symbol_batch_min: int,
) -> tuple[int, int]:
    if isinstance(single_case_min, bool) or not isinstance(single_case_min, int):
        raise CatalogValidationError(
            f"gemini4_single_case_min_output_tokens must be an int, got {single_case_min!r}"
        )
    if isinstance(multi_symbol_batch_min, bool) or not isinstance(multi_symbol_batch_min, int):
        raise CatalogValidationError(
            "gemini4_multi_symbol_batch_min_output_tokens must be an int, "
            f"got {multi_symbol_batch_min!r}"
        )
    if single_case_min < GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS:
        raise CatalogValidationError(
            f"gemini4_single_case_min_output_tokens={single_case_min} cannot be below "
            f"{GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS}"
        )
    if multi_symbol_batch_min < GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS:
        raise CatalogValidationError(
            f"gemini4_multi_symbol_batch_min_output_tokens={multi_symbol_batch_min} cannot be "
            f"below {GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS}"
        )
    if multi_symbol_batch_min < single_case_min:
        raise CatalogValidationError(
            f"gemini4_multi_symbol_batch_min_output_tokens={multi_symbol_batch_min} cannot be "
            f"below gemini4_single_case_min_output_tokens={single_case_min}"
        )
    return single_case_min, multi_symbol_batch_min


def required_min_output_tokens(
    workload: WorkloadSpec,
    *,
    single_case_min: int = GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS,
    multi_symbol_batch_min: int = GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS,
) -> int:
    """Return the fail-closed minimum `max_output_tokens` required for a workload."""
    eff_single, eff_batch = _validate_gemini4_floor_bounds(
        single_case_min=single_case_min,
        multi_symbol_batch_min=multi_symbol_batch_min,
    )
    workload_id = getattr(workload, "workload_id", "<unknown>")
    is_batch = getattr(workload, "is_batch", None)
    if type(is_batch) is not bool:
        raise CatalogValidationError(
            f"Workload {workload_id}: is_batch must be a strict bool, got {type(is_batch).__name__}"
        )
    is_multi_symbol = getattr(workload, "is_multi_symbol_synthesis", None)
    if type(is_multi_symbol) is not bool:
        raise CatalogValidationError(
            f"Workload {workload_id}: is_multi_symbol_synthesis must be a strict bool, "
            f"got {type(is_multi_symbol).__name__}"
        )
    model = getattr(workload, "model", None)
    provider = getattr(workload, "provider", None)
    if _is_embedding_model(model):
        return 0
    if _requires_google_thinking_floor(provider, model):
        if is_batch or is_multi_symbol:
            return eff_batch
        return eff_single
    return 1


def validate_output_token_contract(
    workload: WorkloadSpec,
    *,
    single_case_min: int = GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS,
    multi_symbol_batch_min: int = GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS,
) -> int:
    """Fail-closed enforcement of `max_output_tokens` bounds (incl. Google/Gemini 4 floors).

    Live WSL-G01 ablation proved both `gemini-4-hydrogen` and `gemini-4-neon` consume 100% of
    `max_output_tokens=1024..1920` in mandatory internal `thoughts_tokens` even with
    `thinkingLevel='LOW'` and `includeThoughts=False`, returning `candidates_tokens=0`
    (`FinishReason.MAX_TOKENS`). Never uses `assert` so enforcement stays active under `python -O`.
    """
    workload_id = getattr(workload, "workload_id", "<unknown>")
    max_output_tokens = getattr(workload, "max_output_tokens", None)
    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or max_output_tokens < 0
    ):
        raise CatalogValidationError(
            f"Workload {workload_id}: max_output_tokens must be a non-negative int, "
            f"got {max_output_tokens!r}"
        )
    min_required = required_min_output_tokens(
        workload,
        single_case_min=single_case_min,
        multi_symbol_batch_min=multi_symbol_batch_min,
    )
    model = getattr(workload, "model", None)
    provider = getattr(workload, "provider", None)
    if _is_embedding_model(model):
        if max_output_tokens != 0:
            raise CatalogValidationError(
                f"Workload {workload_id}: embedding model {model!r} must "
                f"keep max_output_tokens=0, got {max_output_tokens}"
            )
        return 0
    if _requires_google_thinking_floor(provider, model):
        if max_output_tokens < min_required:
            scope = (
                "multi-symbol/batch synthesis"
                if (workload.is_batch or workload.is_multi_symbol_synthesis)
                else "single-case generative"
            )
            raise CatalogValidationError(
                f"Workload {workload_id}: {scope} Google generative workload "
                f"({model!r}) requires max_output_tokens >= {min_required} to prevent "
                f"mandatory thinking-token starvation (candidates_tokens=0 / "
                f"FinishReason.MAX_TOKENS), got {max_output_tokens}"
            )
        return min_required
    if max_output_tokens < min_required:
        raise CatalogValidationError(
            f"Workload {workload_id}: generative models require max_output_tokens > 0"
        )
    return min_required


def _builtin_pricing_table(provider: GenAiProvider) -> Mapping[str, ModelPricing]:
    if provider == "anthropic":
        return DEFAULT_ANTHROPIC_PRICING_BY_MODEL
    if provider == "openai":
        return DEFAULT_OPENAI_PRICING_BY_MODEL
    return DEFAULT_GOOGLE_PRICING_BY_MODEL


def validate_model_frontier_policy(provider: GenAiProvider, model: str) -> str:
    """Fail closed on legacy models, combo routing, and unapproved non-frontier models."""
    if not isinstance(model, str) or not model.strip():
        raise LegacyModelRejectedError("model must be a non-empty string")
    raw = model.strip()
    segments = [seg.strip() for seg in re.split(r"[/:]", raw.lower()) if seg.strip()]
    if "combo" in segments or raw.lower().startswith("combo"):
        raise AuthTransportIsolationError(
            f"Combo routing model {model!r} is strictly forbidden on banked-API direct workloads"
        )
    for seg in segments:
        if _LEGACY_MODEL_RE.search(seg):
            raise LegacyModelRejectedError(
                f"Legacy model {model!r} rejected (fail-closed zero-legacy frontier policy)"
            )
    if ":" in raw or "/" in raw:
        raise LegacyModelRejectedError(
            f"Model {model!r} must be a bare canonical frontier model ID (no prefix routing)"
        )
    norm = _normalize_model_id(raw)
    allowed = ALLOWED_FRONTIER_MODELS_BY_PROVIDER.get(provider, frozenset())
    if norm not in allowed:
        raise LegacyModelRejectedError(
            f"Model {model!r} is not in approved frontier allowlist for provider={provider!r}: "
            f"{sorted(allowed)}"
        )
    return norm


def resolve_workload_pricing(workload: WorkloadSpec) -> tuple[ModelPricing, ModelPricing | None]:
    """Resolve `decimal_meter.ModelPricing` for a workload without duplicating cost math."""
    norm_model = validate_model_frontier_policy(workload.provider, workload.model)
    builtin = _builtin_pricing_table(workload.provider)
    total_in = (
        workload.estimated_input_tokens
        + workload.estimated_cache_write_1h_tokens
        + workload.estimated_cache_write_5m_tokens
    )
    if norm_model in builtin:
        if workload.pricing_override is not None:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: model {norm_model!r} is natively priced in "
                "evals.decimal_meter; custom pricing_override is disallowed"
            )
        resolved = resolve_model_pricing(workload.provider, norm_model, total_input_tokens=total_in)
        return resolved, None

    override_spec = workload.pricing_override
    pinned_pricing = PINNED_FRONTIER_PRICING_OVERRIDES.get((workload.provider, norm_model))
    if override_spec is not None:
        override_pricing = override_spec.to_model_pricing()
        if pinned_pricing is not None and override_pricing != pinned_pricing:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: pricing_override for {workload.provider}/"
                f"{norm_model!r} does not match pinned frontier rates"
            )
    else:
        override_pricing = pinned_pricing
    if override_pricing is None:
        raise CatalogValidationError(
            f"Workload {workload.workload_id}: missing pricing_override for {workload.provider}/"
            f"{norm_model!r}"
        )
    resolved = resolve_model_pricing(
        workload.provider,
        norm_model,
        pricing_override=override_pricing,
        total_input_tokens=total_in,
    )
    return resolved, override_pricing


def validate_fable_weekly_cap(
    model: str,
    *,
    fable_weekly_utilization_pct: Decimal | int | str | None = None,
    env: Mapping[str, str] | None = None,
    allow_unreported_dry_run: bool = False,
) -> Decimal | None:
    """Strictly enforce Fable <= 50% weekly cap when `claude-fable-5-2` is requested."""
    source = os.environ if env is None else env
    arg_pct: Decimal | None = None
    if fable_weekly_utilization_pct is not None:
        arg_pct = _parse_finite_decimal(
            fable_weekly_utilization_pct, name="fable_weekly_utilization_pct"
        )
        if arg_pct < Decimal("0") or arg_pct > Decimal("100"):
            raise FableUtilizationCapExceededError(
                f"fable_weekly_utilization_pct must be in [0, 100], got {arg_pct}"
            )

    raw_env_pct = source.get(FABLE_WEEKLY_UTILIZATION_ENV)
    env_pct: Decimal | None = None
    if raw_env_pct is not None and raw_env_pct.strip() != "":
        env_pct = _parse_finite_decimal(raw_env_pct, name=FABLE_WEEKLY_UTILIZATION_ENV)
        if env_pct < Decimal("0") or env_pct > Decimal("100"):
            raise FableUtilizationCapExceededError(
                f"{FABLE_WEEKLY_UTILIZATION_ENV} must be in [0, 100], got {env_pct}"
            )

    # Fail-closed conservative bound: neither caller arg nor env may relax the other.
    parsed_pct: Decimal | None
    if arg_pct is not None and env_pct is not None:
        parsed_pct = max(arg_pct, env_pct)
    else:
        parsed_pct = arg_pct if arg_pct is not None else env_pct

    norm = _normalize_model_id(model)
    if "fable" in norm:
        if parsed_pct is None:
            if allow_unreported_dry_run:
                return None
            raise FableUtilizationCapExceededError(
                "Workload requesting claude-fable-5-2 requires verified "
                f"fable_weekly_utilization_pct <= {MAX_FABLE_WEEKLY_UTILIZATION_PCT}% "
                "(fail-closed)"
            )
        if parsed_pct > MAX_FABLE_WEEKLY_UTILIZATION_PCT:
            raise FableUtilizationCapExceededError(
                f"Fable weekly utilization {parsed_pct}% exceeds strict "
                f"{MAX_FABLE_WEEKLY_UTILIZATION_PCT}% cap; refusing claude-fable-5-2 workload"
            )
    return parsed_pct


def validate_environment_isolation(
    *,
    provider: GenAiProvider,
    model: str,
    transport: str = ALLOWED_TRANSPORT_MODE,
    auth_mode: str = ALLOWED_AUTH_MODE,
    env: Mapping[str, str] | None = None,
    live_execution_enabled: bool = False,
    paper_only: bool = True,
) -> dict[str, str]:
    """Enforce direct api-key transport, zero OAuth mixing, zero .env leak, and safety locks."""
    if type(live_execution_enabled) is not bool or live_execution_enabled is not False:
        raise SafetyLockViolationError(
            "live_execution_enabled must be strictly False (fail-closed safety lock)"
        )
    if type(paper_only) is not bool or paper_only is not True:
        raise SafetyLockViolationError("paper_only must be strictly True (fail-closed safety lock)")

    source = os.environ if env is None else env
    raw_live_env = source.get(LIVE_EXECUTION_ENABLED_ENV, "false").strip().lower()
    if raw_live_env != "false":
        raise SafetyLockViolationError(
            f"{LIVE_EXECUTION_ENABLED_ENV} must be 'false' "
            f"(got {source.get(LIVE_EXECUTION_ENABLED_ENV)!r})"
        )

    norm_auth = auth_mode.strip().lower() if isinstance(auth_mode, str) else ""
    if norm_auth != ALLOWED_AUTH_MODE:
        raise AuthTransportIsolationError(
            f"auth_mode={auth_mode!r} rejected: banked-API workloads require {ALLOWED_AUTH_MODE!r} "
            "only (zero interactive OAuth credential mixing)"
        )

    # Check both workload transport and BANKED_API_TRANSPORT env var via decimal_meter first.
    env_transport = source.get(BANKED_API_TRANSPORT_ENV, "").strip()
    try:
        if env_transport:
            resolved_env_transport = resolve_banked_api_transport(
                mode=env_transport, model=model, env=source
            )
            if resolved_env_transport.mode != ALLOWED_TRANSPORT_MODE:
                raise AuthTransportIsolationError(
                    f"{BANKED_API_TRANSPORT_ENV}={resolved_env_transport.mode!r} blocked: "
                    "banked-API SOTA planner permits direct api-key transport only"
                )

        resolved_transport = resolve_banked_api_transport(mode=transport, model=model, env=source)
    except PermissionError as exc:
        if isinstance(exc, AuthTransportIsolationError):
            raise
        raise AuthTransportIsolationError(str(exc)) from exc
    if resolved_transport.mode != ALLOWED_TRANSPORT_MODE:
        raise AuthTransportIsolationError(
            f"transport={resolved_transport.mode!r} blocked: banked-API SOTA planner permits "
            "direct api-key transport only (omniroute-direct blocked)"
        )

    if OMNIROUTE_EMERGENCY_FALLBACK_ENV in source:
        raw_fallback = source[OMNIROUTE_EMERGENCY_FALLBACK_ENV].strip().lower()
        if raw_fallback != "false":
            raise AuthTransportIsolationError(
                f"{OMNIROUTE_EMERGENCY_FALLBACK_ENV} must be unset or 'false' "
                f"(got {source[OMNIROUTE_EMERGENCY_FALLBACK_ENV]!r}; blocked)"
            )

    for oauth_var in _FORBIDDEN_OAUTH_FLAG_ENVS:
        if oauth_var in source:
            val = source[oauth_var].strip().lower()
            if val not in _VALID_FALSE_VALUES or "interactive" in val or "oauth" in val:
                raise AuthTransportIsolationError(
                    f"Interactive OAuth / OmniRoute override env {oauth_var} is forbidden "
                    "(zero interactive OAuth credential mixing)"
                )

    for token_var in _FORBIDDEN_OAUTH_TOKEN_ENVS:
        if token_var in source:
            raise AuthTransportIsolationError(
                f"OAuth / cloud-auth env {token_var} is forbidden on banked-API workloads "
                "(api-key direct only)"
            )

    for key, raw_val in source.items():
        upper_key = str(key).upper()
        if (
            upper_key in _FORBIDDEN_PROXY_ENV_PREFIXES
            or (upper_key.endswith("_PROXY") and upper_key != "NO_PROXY")
        ) and str(raw_val).strip():
            raise AuthTransportIsolationError(
                f"Proxy env {key} is forbidden on banked-API direct workloads"
            )
        if upper_key.startswith(("INSPECT_EVAL_", "INSPECT_MODEL")):
            raise AuthTransportIsolationError(
                f"Inspect env override {key} is forbidden on banked-API direct workloads"
            )
        if upper_key in _FORBIDDEN_UNCONDITIONAL_BASE_VARS and str(raw_val).strip():
            raise AuthTransportIsolationError(
                f"{key} is forbidden in direct api-key mode (proxy/redirect blocked)"
            )
        if upper_key in _OTEL_LOOPBACK_ENDPOINT_VARS:
            cleaned_otel = str(raw_val).strip()
            if cleaned_otel and not _LOOPBACK_HTTP_URL_RE.match(cleaned_otel):
                raise AuthTransportIsolationError(
                    f"Telemetry endpoint {key}={raw_val!r} must target 127.0.0.1 loopback only"
                )
        elif upper_key in _CANONICAL_DIRECT_BASE_URLS:
            cleaned_url = str(raw_val).strip().rstrip("/")
            allowed_urls = sorted(_CANONICAL_DIRECT_BASE_URLS[upper_key])
            if cleaned_url not in _CANONICAL_DIRECT_BASE_URLS[upper_key]:
                raise AuthTransportIsolationError(
                    f"{key}={raw_val!r} blocked: banked-API direct workloads "
                    f"permit canonical endpoint(s) {allowed_urls} only"
                )
        elif (
            upper_key.endswith(_ENDPOINT_OVERRIDE_SUFFIXES)
            or upper_key.startswith("AWS_ENDPOINT_URL")
        ) and str(raw_val).strip():
            raise AuthTransportIsolationError(
                f"Endpoint override env {key} is forbidden in direct api-key mode"
            )
        elif (
            upper_key in (DOTENV_PATH_ENV, DOTENV_CONFIG_PATH_ENV, "UV_ENV_FILE")
            and str(raw_val).strip() != os.devnull
        ):
            raise AuthTransportIsolationError(
                f"{key}={raw_val!r} blocked: must point to {os.devnull!r} "
                "to prevent .env credential leakage"
            )
        elif upper_key == "UV_NO_ENV_FILE" and str(raw_val).strip().lower() not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            raise AuthTransportIsolationError(
                f"{key}={raw_val!r} blocked: UV_NO_ENV_FILE must be truthy ('1'/'true') when set"
            )

    present_forbidden_google = [
        key
        for key in source
        if str(key).upper() in FORBIDDEN_GOOGLE_KEY_ENV_VARS
        or str(key).upper() == "GOOGLE_GENAI_USE_VERTEXAI"
    ]
    if present_forbidden_google:
        raise AuthTransportIsolationError(
            f"Forbidden Google/Vertex env var(s) {', '.join(sorted(present_forbidden_google))} "
            f"present: only direct {GOOGLE_API_KEY_ENV} of the funded pool may be used"
        )

    return {
        BANKED_API_TRANSPORT_ENV: ALLOWED_TRANSPORT_MODE,
        DOTENV_PATH_ENV: os.devnull,
        DOTENV_CONFIG_PATH_ENV: os.devnull,
        "UV_NO_ENV_FILE": "1",
        LIVE_EXECUTION_ENABLED_ENV: "false",
        "MAC_BROKER_PORTS": "0",
        "FNOX_PROFILE": REQUIRED_FNOX_PROFILE,
        "REQUIRED_SECRET_ENV_VAR": PROVIDER_API_KEY_ENV[provider],
    }


def validate_global_guardrails(guardrails: GlobalGuardrailsSpec) -> None:
    """Enforce non-negotiable global guardrail invariants on workloads.json."""
    if not guardrails.paper_only:
        raise SafetyLockViolationError("global_guardrails.paper_only must be true")
    if guardrails.live_execution_enabled:
        raise SafetyLockViolationError("global_guardrails.live_execution_enabled must be false")
    if guardrails.order_eligible or guardrails.broker_eligible:
        raise SafetyLockViolationError(
            "global_guardrails.order_eligible and broker_eligible must be false"
        )
    if guardrails.live_risk_mutation_allowed:
        raise SafetyLockViolationError("global_guardrails.live_risk_mutation_allowed must be false")
    if not guardrails.off_hot_path:
        raise SafetyLockViolationError("global_guardrails.off_hot_path must be true")
    if not guardrails.loopback_only or guardrails.loopback_host != "127.0.0.1":
        raise SafetyLockViolationError("global_guardrails must lock loopback_host='127.0.0.1'")
    if guardrails.mac_broker_ports != 0:
        raise SafetyLockViolationError("global_guardrails.mac_broker_ports must be 0")
    if guardrails.fnox_profile != REQUIRED_FNOX_PROFILE:
        raise AuthTransportIsolationError("global_guardrails.fnox_profile must be 'banked_api'")
    if guardrails.auth_mode != ALLOWED_AUTH_MODE:
        raise AuthTransportIsolationError("global_guardrails.auth_mode must be 'api-key'")
    if guardrails.transport != ALLOWED_TRANSPORT_MODE:
        raise AuthTransportIsolationError("global_guardrails.transport must be 'direct'")
    if (
        guardrails.interactive_oauth_admitted
        or guardrails.omniroute_direct_admitted
        or guardrails.omniroute_emergency_fallback_admitted
    ):
        raise AuthTransportIsolationError(
            "global_guardrails must forbid interactive_oauth, omniroute_direct, "
            "and emergency fallback"
        )
    if guardrails.dotenv_path != os.devnull:
        raise AuthTransportIsolationError("global_guardrails.dotenv_path must be '/dev/null'")
    floor = _parse_finite_decimal(
        guardrails.pool_floor_usd, name="global_guardrails.pool_floor_usd"
    )
    if floor != BANKED_API_POOL_FLOOR_USD:
        raise DailyBudgetExceededError(
            f"global_guardrails.pool_floor_usd must be {BANKED_API_POOL_FLOOR_USD}, got {floor}"
        )
    daily_cap = _parse_finite_decimal(
        guardrails.daily_budget_cap_usd, name="global_guardrails.daily_budget_cap_usd"
    )
    if daily_cap <= Decimal("0") or daily_cap > MAX_DAILY_BUDGET_CAP_USD:
        raise DailyBudgetExceededError(
            f"global_guardrails.daily_budget_cap_usd={daily_cap} exceeds {MAX_DAILY_BUDGET_CAP_USD}"
        )
    fable_cap = _parse_finite_decimal(
        guardrails.fable_weekly_cap_pct, name="global_guardrails.fable_weekly_cap_pct"
    )
    if fable_cap != MAX_FABLE_WEEKLY_UTILIZATION_PCT:
        raise FableUtilizationCapExceededError(
            f"global_guardrails.fable_weekly_cap_pct must be {MAX_FABLE_WEEKLY_UTILIZATION_PCT}"
        )
    _validate_gemini4_floor_bounds(
        single_case_min=guardrails.gemini4_single_case_min_output_tokens,
        multi_symbol_batch_min=guardrails.gemini4_multi_symbol_batch_min_output_tokens,
    )
    if guardrails.immutable_risk_sha256 != EXPECTED_RISK_PY_SHA256:
        raise SafetyLockViolationError("global_guardrails.immutable_risk_sha256 mismatch")


def _validate_fnox_command_template(workload: WorkloadSpec) -> None:
    """Validate fnox_command_template strictly via shlex.split and exact command allowlist."""
    if _SHELL_METACHAR_RE.search(workload.fnox_command_template):
        raise SafetyLockViolationError(
            f"Workload {workload.workload_id}: shell metacharacters forbidden in "
            "fnox_command_template"
        )
    try:
        tokens = shlex.split(workload.fnox_command_template)
    except ValueError as exc:
        raise CatalogValidationError(
            f"Workload {workload.workload_id}: invalid fnox_command_template quoting: {exc}"
        ) from exc

    if "--" not in tokens:
        raise CatalogValidationError(
            f"Workload {workload.workload_id}: fnox_command_template must include '--' separator"
        )
    sep_idx = tokens.index("--")
    prefix = tokens[:sep_idx]
    cmd_tokens = tokens[sep_idx + 1 :]
    if not cmd_tokens:
        raise CatalogValidationError(
            f"Workload {workload.workload_id}: fnox_command_template has empty command after '--'"
        )
    valid_prefix = prefix[:2] == ["fnox", "exec"] and (
        prefix[2:] == ["--profile", REQUIRED_FNOX_PROFILE, "--no-defaults"]
        or prefix[2:] == ["-P", REQUIRED_FNOX_PROFILE, "--no-defaults"]
    )
    if not valid_prefix:
        raise AuthTransportIsolationError(
            f"Workload {workload.workload_id}: fnox_command_template must start with "
            "'fnox exec --profile banked_api --no-defaults --'"
        )

    expected_module = (
        workload.repo_entrypoint[:-3].replace("/", ".")
        if workload.repo_entrypoint.endswith(".py")
        else workload.repo_entrypoint
    )
    args_tokens: list[str]
    if cmd_tokens[:4] == ["uv", "run", "--no-sync", "python"] and len(cmd_tokens) >= 5:
        if cmd_tokens[4] == workload.repo_entrypoint:
            args_tokens = cmd_tokens[5:]
        elif cmd_tokens[4] == "-m" and len(cmd_tokens) >= 6 and cmd_tokens[5] == expected_module:
            args_tokens = cmd_tokens[6:]
        else:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: python entrypoint must invoke "
                f"{workload.repo_entrypoint!r} or '-m {expected_module}'"
            )
    elif (
        cmd_tokens[:5] == ["uv", "run", "--no-sync", "inspect", "eval"]
        and len(cmd_tokens) >= 6
        and cmd_tokens[5] == workload.repo_entrypoint
    ):
        args_tokens = cmd_tokens[6:]
    else:
        raise SafetyLockViolationError(
            f"Workload {workload.workload_id}: fnox_command_template must launch strictly via "
            "'uv run --no-sync python <entrypoint>' or 'uv run --no-sync inspect eval <entrypoint>'"
        )

    _validate_template_args(workload, args_tokens)


def _validate_allowlisted_flag_value(workload: WorkloadSpec, flag_name: str, arg_val: str) -> None:
    """Validate an allowlisted CLI flag value against the workload contract."""
    low = arg_val.lower()
    if "://" in low or "base_url" in low or "api_base" in low:
        raise AuthTransportIsolationError(
            f"Workload {workload.workload_id}: unapproved transport/override value {arg_val!r} "
            f"for {flag_name}"
        )
    if flag_name == "--provider":
        if arg_val != workload.provider:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: template --provider {arg_val!r} mismatches "
                f"{workload.provider!r}"
            )
    elif flag_name == "--model":
        if arg_val not in {workload.model, f"{workload.provider}/{workload.model}"}:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: template --model {arg_val!r} mismatches "
                f"{workload.model!r}"
            )
    elif flag_name == "--workload":
        if arg_val != workload.workload_id:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: template --workload {arg_val!r} mismatches "
                f"{workload.workload_id!r}"
            )
    elif flag_name == "--daily-budget-usd":
        parsed_budget = _parse_finite_decimal(arg_val, name="--daily-budget-usd")
        if parsed_budget <= Decimal("0"):
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: --daily-budget-usd must be > 0, got {arg_val!r}"
            )
        _resolve_daily_budget_cap(parsed_budget)


def _validate_template_args(workload: WorkloadSpec, args_tokens: list[str]) -> None:
    """Enforce forbidden-token checks and a strict positive flag allowlist on template args."""
    forbidden_port_strs = {str(port) for port in _FORBIDDEN_LIVE_PORTS}
    for tok in args_tokens:
        low = tok.lower()
        if _INLINE_ENV_ASSIGN_RE.match(tok):
            raise AuthTransportIsolationError(
                f"Workload {workload.workload_id}: inline env assignment {tok!r} forbidden in "
                "fnox_command_template"
            )
        if any(f":{port}" in low for port in _FORBIDDEN_LIVE_PORTS) or any(
            seg in forbidden_port_strs for seg in re.split(r"[=,:]", low) if seg
        ):
            raise SafetyLockViolationError(
                f"Workload {workload.workload_id}: forbidden live broker port in command template"
            )
        if "interactive-oauth" in low or "omniroute-direct" in low:
            raise AuthTransportIsolationError(
                f"Workload {workload.workload_id}: forbidden auth/transport flag in template"
            )
        for seg in re.split(r"[/:=,]", low):
            if not seg:
                continue
            if seg == "combo":
                raise AuthTransportIsolationError(
                    f"Workload {workload.workload_id}: combo routing token forbidden in template"
                )
            if _LEGACY_MODEL_RE.search(seg):
                raise LegacyModelRejectedError(
                    f"Workload {workload.workload_id}: legacy model token {tok!r} in template"
                )

    seen_value_flags: set[str] = set()
    idx = 0
    while idx < len(args_tokens):
        tok = args_tokens[idx]
        flag_name, has_eq, eq_val = tok.partition("=")
        if flag_name in _ALLOWED_TEMPLATE_ZERO_ARG_FLAGS and not has_eq:
            idx += 1
            continue
        if flag_name not in _ALLOWED_TEMPLATE_VALUE_FLAGS:
            low = tok.lower()
            if any(marker in low for marker in _FORBIDDEN_TEMPLATE_ARG_MARKERS) or tok.startswith(
                ("-M", "-T")
            ):
                raise AuthTransportIsolationError(
                    f"Workload {workload.workload_id}: unapproved transport/override flag "
                    f"{tok!r} forbidden in fnox_command_template"
                )
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: unapproved argument {tok!r} in "
                "fnox_command_template"
            )
        if flag_name in seen_value_flags:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: duplicate flag {flag_name!r} in "
                "fnox_command_template"
            )
        seen_value_flags.add(flag_name)
        if has_eq:
            arg_val = eq_val
            idx += 1
        else:
            if idx + 1 >= len(args_tokens):
                raise CatalogValidationError(
                    f"Workload {workload.workload_id}: dangling {flag_name} flag in template"
                )
            arg_val = args_tokens[idx + 1]
            idx += 2
        _validate_allowlisted_flag_value(workload, flag_name, arg_val)


def validate_workload_policy(
    workload: WorkloadSpec,
    *,
    pools_by_id: Mapping[str, CreditPoolSpec] | None = None,
    env: Mapping[str, str] | None = None,
    fable_weekly_utilization_pct: Decimal | int | str | None = None,
    allow_unreported_fable_dry_run: bool = False,
    live_execution_enabled: bool = False,
    paper_only: bool = True,
    gemini4_single_case_min_output_tokens: int = GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS,
    gemini4_multi_symbol_batch_min_output_tokens: int = (
        GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS
    ),
) -> dict[str, str]:
    """Validate a single workload against safety, model, token-floor, auth, pool & Fable rules."""
    if not workload.paper_only or not paper_only:
        raise SafetyLockViolationError(
            f"Workload {workload.workload_id}: paper_only must be True (fail-closed)"
        )
    if workload.live_execution_enabled or live_execution_enabled:
        raise SafetyLockViolationError(
            f"Workload {workload.workload_id}: live_execution_enabled must be False (fail-closed)"
        )
    if workload.order_eligible:
        raise SafetyLockViolationError(
            f"Workload {workload.workload_id}: order_eligible must be False (fail-closed)"
        )
    if not workload.off_hot_path:
        raise SafetyLockViolationError(
            f"Workload {workload.workload_id}: off_hot_path must be True"
        )
    if workload.max_retries != 0:
        raise CatalogValidationError(
            f"Workload {workload.workload_id}: max_retries must be 0 (no retry storms)"
        )
    if workload.fnox_profile != REQUIRED_FNOX_PROFILE:
        raise AuthTransportIsolationError(
            f"Workload {workload.workload_id}: fnox_profile must be {REQUIRED_FNOX_PROFILE!r}"
        )
    if workload.api_key_env != PROVIDER_API_KEY_ENV[workload.provider]:
        raise AuthTransportIsolationError(
            f"Workload {workload.workload_id}: api_key_env={workload.api_key_env!r} mismatches "
            f"provider={workload.provider!r}"
        )
    if not workload.causal_known_at_ns_enforced:
        raise SafetyLockViolationError(
            f"Workload {workload.workload_id}: causal_known_at_ns_enforced must be True"
        )

    validate_model_frontier_policy(workload.provider, workload.model)
    validate_output_token_contract(
        workload,
        single_case_min=gemini4_single_case_min_output_tokens,
        multi_symbol_batch_min=gemini4_multi_symbol_batch_min_output_tokens,
    )
    resolve_workload_pricing(workload)
    env_spec = validate_environment_isolation(
        provider=workload.provider,
        model=workload.model,
        transport=workload.transport,
        auth_mode=workload.auth_mode,
        env=env,
        live_execution_enabled=live_execution_enabled,
        paper_only=paper_only,
    )
    validate_fable_weekly_cap(
        workload.model,
        fable_weekly_utilization_pct=fable_weekly_utilization_pct,
        env=env,
        allow_unreported_dry_run=allow_unreported_fable_dry_run,
    )
    _validate_fnox_command_template(workload)

    if pools_by_id is not None:
        pool = pools_by_id.get(workload.pool_id)
        if pool is None:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: references unknown pool_id {workload.pool_id!r}"
            )
        if pool.provider != workload.provider:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: provider {workload.provider!r} mismatches "
                f"pool {pool.pool_id} provider {pool.provider!r}"
            )
    return env_spec


def load_workload_catalog(catalog_path: Path | None = None) -> WorkloadCatalog:
    """Load and validate the declarative banked-API SOTA workload catalog."""
    target = DEFAULT_CATALOG_PATH if catalog_path is None else catalog_path
    try:
        raw_text = target.read_text(encoding="utf-8")
        raw_doc = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogValidationError(f"Failed to read catalog {target}: {exc}") from exc

    if not isinstance(raw_doc, Mapping) or raw_doc.get("schema_version") != CATALOG_SCHEMA_VERSION:
        raise CatalogValidationError(f"Catalog schema_version must be {CATALOG_SCHEMA_VERSION!r}")
    assert_no_secret_leaks(raw_doc, context="workloads.json")

    catalog = WorkloadCatalog.model_validate(raw_doc)
    validate_global_guardrails(catalog.global_guardrails)

    seen_pools: set[str] = set()
    for pool in catalog.credit_pools:
        if pool.pool_id in seen_pools:
            raise CatalogValidationError(f"Duplicate pool_id {pool.pool_id!r} in catalog")
        seen_pools.add(pool.pool_id)

    pools_by_id = {pool.pool_id: pool for pool in catalog.credit_pools}
    _validate_shared_credit_links(pools_by_id)

    seen_workloads: set[str] = set()
    for workload in catalog.workloads:
        if workload.workload_id in seen_workloads:
            raise CatalogValidationError(
                f"Duplicate workload_id {workload.workload_id!r} in catalog"
            )
        seen_workloads.add(workload.workload_id)
        if workload.pool_id not in pools_by_id:
            raise CatalogValidationError(
                f"Workload {workload.workload_id}: unknown pool_id {workload.pool_id!r}"
            )
        validate_output_token_contract(
            workload,
            single_case_min=catalog.global_guardrails.gemini4_single_case_min_output_tokens,
            multi_symbol_batch_min=(
                catalog.global_guardrails.gemini4_multi_symbol_batch_min_output_tokens
            ),
        )
    return catalog


@dataclass(frozen=True, slots=True)
class WorkloadCostProjection:
    """Exact Decimal cost projection for one workload computed via `evals.decimal_meter`."""

    workload_id: str
    category: WorkloadCategory
    provider: GenAiProvider
    model: str
    pool_id: str
    pool_ledger_job: str
    upstream_frameworks: tuple[str, ...]
    single_run_usd: Decimal
    daily_projected_usd: Decimal
    runs_per_day: int
    estimated_input_tokens: int
    max_output_tokens: int
    pricing_source: str
    isolated_env_policy: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_id": self.workload_id,
            "category": self.category,
            "provider": self.provider,
            "model": self.model,
            "pool_id": self.pool_id,
            "pool_ledger_job": self.pool_ledger_job,
            "upstream_frameworks": list(self.upstream_frameworks),
            "single_run_usd": str(self.single_run_usd),
            "daily_projected_usd": str(self.daily_projected_usd),
            "runs_per_day": self.runs_per_day,
            "estimated_input_tokens": self.estimated_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "pricing_source": self.pricing_source,
            "isolated_env_policy": dict(self.isolated_env_policy),
            "paper_only": True,
            "live_execution_enabled": False,
            "order_eligible": False,
        }


@dataclass(frozen=True, slots=True)
class UtilizationPlan:
    """Deterministic utilization and Decimal cost-projection plan."""

    schema_version: str
    dry_run: bool
    admitted: bool
    catalog_sha256: str
    risk_py_sha256: str
    daily_budget_cap_usd: Decimal
    pool_floor_usd: Decimal
    total_projected_daily_usd: Decimal
    daily_headroom_remaining_usd: Decimal
    fable_weekly_cap_pct: Decimal
    fable_weekly_utilization_pct: Decimal | None
    fable_workloads_count: int
    provider_totals_usd: dict[str, str]
    pool_allocations_usd: dict[str, str]
    pool_balance_status: dict[str, Any]
    pool_ledger_status: dict[str, Any]
    projections: tuple[WorkloadCostProjection, ...]
    gemini4_single_case_min_output_tokens: int = GEMINI4_SINGLE_CASE_MIN_OUTPUT_TOKENS
    gemini4_multi_symbol_batch_min_output_tokens: int = GEMINI4_MULTI_SYMBOL_BATCH_MIN_OUTPUT_TOKENS

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "dry_run": self.dry_run,
            "admitted": self.admitted,
            "paper_only": True,
            "live_execution_enabled": False,
            "order_eligible": False,
            "mac_broker_ports": 0,
            "loopback_only": True,
            "auth_mode": ALLOWED_AUTH_MODE,
            "transport": ALLOWED_TRANSPORT_MODE,
            "dotenv_path": os.devnull,
            "catalog_sha256": self.catalog_sha256,
            "risk_py_sha256": self.risk_py_sha256,
            "daily_budget_cap_usd": str(self.daily_budget_cap_usd),
            "pool_floor_usd": str(self.pool_floor_usd),
            "total_projected_daily_usd": str(self.total_projected_daily_usd),
            "daily_headroom_remaining_usd": str(self.daily_headroom_remaining_usd),
            "fable_weekly_cap_pct": str(self.fable_weekly_cap_pct),
            "fable_weekly_utilization_pct": (
                str(self.fable_weekly_utilization_pct)
                if self.fable_weekly_utilization_pct is not None
                else None
            ),
            "fable_workloads_count": self.fable_workloads_count,
            "gemini4_single_case_min_output_tokens": self.gemini4_single_case_min_output_tokens,
            "gemini4_multi_symbol_batch_min_output_tokens": (
                self.gemini4_multi_symbol_batch_min_output_tokens
            ),
            "provider_totals_usd": dict(self.provider_totals_usd),
            "pool_allocations_usd": dict(self.pool_allocations_usd),
            "pool_balance_status": dict(self.pool_balance_status),
            "pool_ledger_status": dict(self.pool_ledger_status),
            "workloads": [proj.to_dict() for proj in self.projections],
        }
        payload["plan_sha256"] = _canonical_json_sha256(payload)
        assert_no_secret_leaks(payload, context="utilization_plan")
        return payload


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    """Fail-closed admission result for one banked-API workload against a live `PoolLedger`."""

    schema_version: str
    admitted: bool
    workload_id: str
    provider: GenAiProvider
    model: str
    pool: str
    projected_single_run_usd: Decimal
    projected_daily_usd: Decimal
    daily_budget_cap_usd: Decimal
    monthly_cap_usd: Decimal
    month_total_before_usd: Decimal
    month_total_after_usd: Decimal
    remaining_above_floor_usd: Decimal
    rotation_telemetry: dict[str, Any]
    isolated_env_policy: dict[str, str]
    risk_py_sha256: str

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "admitted": self.admitted,
            "paper_only": True,
            "live_execution_enabled": False,
            "order_eligible": False,
            "workload_id": self.workload_id,
            "provider": self.provider,
            "model": self.model,
            "pool": self.pool,
            "projected_single_run_usd": str(self.projected_single_run_usd),
            "projected_daily_usd": str(self.projected_daily_usd),
            "daily_budget_cap_usd": str(self.daily_budget_cap_usd),
            "monthly_cap_usd": str(self.monthly_cap_usd),
            "month_total_before_usd": str(self.month_total_before_usd),
            "month_total_after_usd": str(self.month_total_after_usd),
            "remaining_above_floor_usd": str(self.remaining_above_floor_usd),
            "rotation_telemetry": dict(self.rotation_telemetry),
            "isolated_env_policy": dict(self.isolated_env_policy),
            "risk_py_sha256": self.risk_py_sha256,
        }
        assert_no_secret_leaks(payload, context="admission_decision")
        return payload


def _resolve_daily_budget_cap(daily_budget_usd: Decimal | str | None) -> Decimal:
    raw = DEFAULT_DAILY_BUDGET_CAP_USD if daily_budget_usd is None else daily_budget_usd
    parsed = _parse_finite_decimal(raw, name="daily_budget_usd")
    validated = _validate_required_daily_budget_usd(parsed)
    if validated > MAX_DAILY_BUDGET_CAP_USD:
        raise DailyBudgetExceededError(
            f"daily_budget_usd={validated} exceeds hard runaway cap USD {MAX_DAILY_BUDGET_CAP_USD}"
        )
    return validated


def _resolve_clamped_monthly_cap_usd(
    *,
    env: Mapping[str, str],
    monthly_cap_usd: Decimal | str | None,
    pool_spec: CreditPoolSpec | None,
) -> Decimal:
    """Resolve UTC monthly pool cap and fail closed above the frontier/pool ceiling."""
    resolved = resolve_pool_monthly_cap_usd(env=env, override=monthly_cap_usd)
    ceiling = BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD
    if pool_spec is not None:
        pool_cap = _parse_finite_decimal(
            pool_spec.monthly_cap_usd, name=f"{pool_spec.pool_id}.monthly_cap_usd"
        )
        ceiling = min(ceiling, pool_cap)
    if resolved > ceiling:
        raise PoolLedgerCapExceededError(
            f"monthly_cap_usd={resolved} exceeds strict pool ceiling USD {ceiling}"
        )
    return resolved


def _pool_day_total_usd(state: LedgerState, now: datetime) -> Decimal:
    """Total UTC day spend across ALL jobs on the pool ledger."""
    day = now.astimezone(UTC).date()
    total = Decimal("0")
    for entry in state.entries:
        if entry.kind == "reserve" and entry.ts_utc.date() == day:
            settle = state.settles_by_reserve.get(entry.entry_id)
            total += settle.amount_usd if settle is not None else entry.amount_usd
    return total


def _compute_post_as_of_ledger_spend(
    state: LedgerState, balance: BankedPoolBalance, *, clock: datetime
) -> Decimal:
    """Compute pool ledger spend not yet reflected in `balance.remaining_above_floor_usd`."""
    now_utc = clock.astimezone(UTC)
    if balance.balance_as_of_utc is None:
        # Static fallback headroom has no as_of_utc timestamp and is conservatively treated as
        # a start-of-UTC-day snapshot: deduct all unsettled reserves, all reserves created or
        # settled on or after today's UTC date, and all positive adjustments on or after today.
        day = now_utc.date()
        unaccounted = Decimal("0")
        for entry in state.entries:
            if entry.kind == "reserve":
                settle = state.settles_by_reserve.get(entry.entry_id)
                if entry.ts_utc.date() >= day or settle is None or settle.ts_utc.date() >= day:
                    unaccounted += settle.amount_usd if settle is not None else entry.amount_usd
            elif (
                entry.kind == "adjustment"
                and entry.ts_utc.date() >= day
                and entry.amount_usd > Decimal("0")
            ):
                unaccounted += entry.amount_usd
        return unaccounted

    raw_as_of = balance.balance_as_of_utc.strip()
    iso = f"{raw_as_of[:-1]}+00:00" if raw_as_of.endswith(("Z", "z")) else raw_as_of
    as_of_dt = datetime.fromisoformat(iso).astimezone(UTC)
    if as_of_dt > now_utc:
        raise DailyBudgetExceededError(
            f"Metered pool balance timestamp {balance.balance_as_of_utc!r} is in the future "
            f"relative to {now_utc.isoformat()} (fail-closed)"
        )

    subsequent = Decimal("0")
    for entry in state.entries:
        if entry.kind == "reserve":
            settle = state.settles_by_reserve.get(entry.entry_id)
            effective_amt = settle.amount_usd if settle is not None else entry.amount_usd
            if entry.ts_utc > as_of_dt or settle is None or settle.ts_utc > as_of_dt:
                subsequent += effective_amt
        elif (
            entry.kind == "adjustment"
            and entry.ts_utc > as_of_dt
            and entry.amount_usd > Decimal("0")
        ):
            subsequent += entry.amount_usd
    return subsequent


def _project_workload_cost(
    workload: WorkloadSpec,
    *,
    daily_budget_cap_usd: Decimal,
    prior_daily_spend_usd: Decimal,
    isolated_env_policy: dict[str, str],
) -> WorkloadCostProjection:
    if isinstance(workload.runs_per_day, bool) or workload.runs_per_day <= 0:
        raise CatalogValidationError(
            f"Workload {workload.workload_id}: runs_per_day must be a positive int"
        )
    _, override = resolve_workload_pricing(workload)
    single_run_usd = _assert_projected_spend_within_budget(
        provider=workload.provider,
        model=workload.model,
        estimated_input_tokens=workload.estimated_input_tokens,
        max_output_tokens=workload.max_output_tokens,
        is_batch=workload.is_batch,
        daily_budget_usd=daily_budget_cap_usd,
        prior_daily_spend_usd=Decimal("0"),
        estimated_cache_write_1h_tokens=workload.estimated_cache_write_1h_tokens,
        estimated_cache_write_5m_tokens=workload.estimated_cache_write_5m_tokens,
        pricing_override=override,
    )
    prior_before_last = prior_daily_spend_usd + single_run_usd * Decimal(workload.runs_per_day - 1)
    _assert_projected_spend_within_budget(
        provider=workload.provider,
        model=workload.model,
        estimated_input_tokens=workload.estimated_input_tokens,
        max_output_tokens=workload.max_output_tokens,
        is_batch=workload.is_batch,
        daily_budget_usd=daily_budget_cap_usd,
        prior_daily_spend_usd=prior_before_last,
        estimated_cache_write_1h_tokens=workload.estimated_cache_write_1h_tokens,
        estimated_cache_write_5m_tokens=workload.estimated_cache_write_5m_tokens,
        pricing_override=override,
    )
    daily_projected_usd = single_run_usd * Decimal(workload.runs_per_day)
    pricing_source = (
        "decimal_meter_builtin" if override is None else "decimal_meter_pricing_override"
    )
    return WorkloadCostProjection(
        workload_id=workload.workload_id,
        category=workload.category,
        provider=workload.provider,
        model=workload.model,
        pool_id=workload.pool_id,
        pool_ledger_job=workload.pool_ledger_job,
        upstream_frameworks=workload.upstream_frameworks,
        single_run_usd=single_run_usd,
        daily_projected_usd=daily_projected_usd,
        runs_per_day=workload.runs_per_day,
        estimated_input_tokens=workload.estimated_input_tokens,
        max_output_tokens=workload.max_output_tokens,
        pricing_source=pricing_source,
        isolated_env_policy=isolated_env_policy,
    )


def _validate_shared_credit_links(pools_by_id: Mapping[str, CreditPoolSpec]) -> None:
    """Validate optional flat shared-credit member pool links fail-closed."""
    for pool in pools_by_id.values():
        seen_members: set[str] = set()
        for member_id in pool.shared_credit_member_pool_ids:
            if member_id == pool.pool_id:
                raise CatalogValidationError(
                    f"Pool {pool.pool_id}: shared_credit_member_pool_ids must not self-reference"
                )
            if member_id not in pools_by_id:
                raise CatalogValidationError(
                    f"Pool {pool.pool_id}: unknown shared_credit_member_pool_id {member_id!r}"
                )
            if member_id in seen_members:
                raise CatalogValidationError(
                    f"Pool {pool.pool_id}: duplicate shared_credit_member_pool_id {member_id!r}"
                )
            if pools_by_id[member_id].shared_credit_member_pool_ids:
                raise CatalogValidationError(
                    f"Pool {pool.pool_id}: shared_credit_member_pool_ids must not nest "
                    f"({pool.pool_id}->{member_id})"
                )
            seen_members.add(member_id)


def _enforce_shared_credit_ceilings(
    pools_by_id: Mapping[str, CreditPoolSpec],
    pool_totals: Mapping[str, Decimal],
    *,
    effective_monthly_cap_by_pool: Mapping[str, Decimal] | None = None,
) -> None:
    """Enforce order-independent coupled 31-day ceilings across shared-credit pool members."""
    _validate_shared_credit_links(pools_by_id)
    for pool in pools_by_id.values():
        if not pool.shared_credit_member_pool_ids:
            continue
        member_ids = (pool.pool_id, *sorted(pool.shared_credit_member_pool_ids))
        coupled_daily = sum(
            (pool_totals.get(pid, Decimal("0")) for pid in member_ids), Decimal("0")
        )
        coupled_31d = coupled_daily * Decimal("31")
        balance = _parse_finite_decimal(
            pool.credit_balance_usd, name=f"{pool.pool_id}.credit_balance_usd"
        )
        floor = _parse_finite_decimal(pool.pool_floor_usd, name=f"{pool.pool_id}.pool_floor_usd")
        usable_above_floor = balance - floor
        monthly_cap = _parse_finite_decimal(
            pool.monthly_cap_usd, name=f"{pool.pool_id}.monthly_cap_usd"
        )
        if effective_monthly_cap_by_pool:
            for pid in member_ids:
                override_cap = effective_monthly_cap_by_pool.get(pid)
                if override_cap is not None and override_cap < monthly_cap:
                    monthly_cap = override_cap
        if coupled_31d > usable_above_floor:
            raise DailyBudgetExceededError(
                f"Shared credit pool {pool.pool_id} members={list(member_ids)}: "
                f"projected 31d spend USD {coupled_31d} exceeds usable headroom "
                f"USD {usable_above_floor} above floor USD {floor}"
            )
        if coupled_31d > monthly_cap:
            raise DailyBudgetExceededError(
                f"Shared credit pool {pool.pool_id} members={list(member_ids)}: "
                f"projected 31d spend USD {coupled_31d} exceeds monthly cap USD {monthly_cap}"
            )


def build_utilization_plan(
    *,
    catalog: WorkloadCatalog | None = None,
    catalog_path: Path | None = None,
    workload_ids: Sequence[str] | None = None,
    provider: GenAiProvider | None = None,
    daily_budget_usd: Decimal | str | None = None,
    monthly_cap_usd: Decimal | str | None = None,
    static_headroom_raw: str = "",
    fable_weekly_utilization_pct: Decimal | int | str | None = None,
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
    require_ledger: bool = False,
    live_execution_enabled: bool = False,
    paper_only: bool = True,
    repo_root: Path | None = None,
) -> UtilizationPlan:
    """Build a deterministic Decimal utilization plan and optionally enforce live admission."""
    source = os.environ if env is None else env
    clock = datetime.now(UTC) if now is None else now
    risk_sha = verify_risk_kernel_sha256(repo_root)
    resolved_daily_cap = _resolve_daily_budget_cap(daily_budget_usd)

    loaded_catalog = load_workload_catalog(catalog_path) if catalog is None else catalog
    if catalog is not None:
        validate_global_guardrails(loaded_catalog.global_guardrails)

    pools_by_id = {pool.pool_id: pool for pool in loaded_catalog.credit_pools}
    selected = list(loaded_catalog.workloads)
    if workload_ids is not None:
        requested = set(workload_ids)
        known = {w.workload_id for w in selected}
        unknown = sorted(requested - known)
        if unknown:
            raise CatalogValidationError(f"Unknown workload_id(s): {unknown}")
        selected = [w for w in selected if w.workload_id in requested]
    if provider is not None:
        selected = [w for w in selected if w.provider == provider]
    if not selected:
        raise CatalogValidationError("No workloads selected after filtering")

    balance = resolve_banked_api_pool_balance(
        static_headroom_raw=static_headroom_raw, env=source, now=clock
    )
    if require_ledger and balance.remaining_above_floor_usd is None:
        raise DailyBudgetExceededError(
            "Banked-API pool headroom above USD 25.00 floor must be configured for admission "
            "(fail-closed)"
        )

    projections: list[WorkloadCostProjection] = []
    running_daily = Decimal("0")
    provider_totals: dict[str, Decimal] = {}
    pool_totals: dict[str, Decimal] = {}
    fable_count = 0
    observed_fable_pct: Decimal | None = None

    for workload in selected:
        env_spec = validate_workload_policy(
            workload,
            pools_by_id=pools_by_id,
            env=source,
            fable_weekly_utilization_pct=fable_weekly_utilization_pct,
            allow_unreported_fable_dry_run=False,
            live_execution_enabled=live_execution_enabled,
            paper_only=paper_only,
            gemini4_single_case_min_output_tokens=(
                loaded_catalog.global_guardrails.gemini4_single_case_min_output_tokens
            ),
            gemini4_multi_symbol_batch_min_output_tokens=(
                loaded_catalog.global_guardrails.gemini4_multi_symbol_batch_min_output_tokens
            ),
        )
        fable_pct = validate_fable_weekly_cap(
            workload.model,
            fable_weekly_utilization_pct=fable_weekly_utilization_pct,
            env=source,
            allow_unreported_dry_run=False,
        )
        if fable_pct is not None:
            observed_fable_pct = fable_pct
        if "fable" in _normalize_model_id(workload.model):
            fable_count += 1

        proj = _project_workload_cost(
            workload,
            daily_budget_cap_usd=resolved_daily_cap,
            prior_daily_spend_usd=running_daily,
            isolated_env_policy=env_spec,
        )
        running_daily += proj.daily_projected_usd
        provider_totals[proj.provider] = (
            provider_totals.get(proj.provider, Decimal("0")) + proj.daily_projected_usd
        )
        pool_totals[proj.pool_id] = (
            pool_totals.get(proj.pool_id, Decimal("0")) + proj.daily_projected_usd
        )
        projections.append(proj)

    if (
        balance.remaining_above_floor_usd is not None
        and running_daily > balance.remaining_above_floor_usd
    ):
        raise DailyBudgetExceededError(
            f"Projected daily spend USD {running_daily} breaches remaining pool headroom "
            f"USD {balance.remaining_above_floor_usd} above USD {BANKED_API_POOL_FLOOR_USD} floor"
        )

    selected_pools = {w.pool_id for w in selected}
    single_pool_spec = pools_by_id[next(iter(selected_pools))] if len(selected_pools) == 1 else None
    resolved_monthly_cap = _resolve_clamped_monthly_cap_usd(
        env=source,
        monthly_cap_usd=monthly_cap_usd,
        pool_spec=single_pool_spec,
    )
    effective_caps = (
        {next(iter(selected_pools)): resolved_monthly_cap} if len(selected_pools) == 1 else None
    )
    _enforce_shared_credit_ceilings(
        pools_by_id,
        pool_totals,
        effective_monthly_cap_by_pool=effective_caps,
    )
    balance_status = balance.to_dict()
    effective_plan_daily_cap = resolved_daily_cap
    if require_ledger:
        if len(selected_pools) != 1:
            raise CatalogValidationError(
                "Live admission via PoolLedger requires workloads targeting a single pool; "
                f"selection spans {sorted(selected_pools)}"
            )
        target_pool_id = next(iter(selected_pools))
        ledger = PoolLedger.from_env(env=source, monthly_cap_usd=resolved_monthly_cap)
        if ledger.pool != target_pool_id:
            raise CatalogValidationError(
                f"Ledger pool {ledger.pool!r} does not match selected workload pool "
                f"{target_pool_id!r}"
            )
        ledger_daily_cap = resolve_pool_daily_cap_usd(
            env=source,
            override=ledger.pool_daily_cap_usd,
            monthly_cap_usd=resolved_monthly_cap,
        )
        effective_plan_daily_cap = min(resolved_daily_cap, ledger_daily_cap)
        state = ledger.read()
        pool_day_total = _pool_day_total_usd(state, clock)
        if pool_day_total + running_daily > effective_plan_daily_cap:
            raise DailyBudgetExceededError(
                f"Pool {ledger.pool}: ledger day spend USD {pool_day_total} + projected "
                f"USD {running_daily} exceeds daily cap USD {effective_plan_daily_cap}"
            )
        ledger.check_daily_cap(
            {"__pool_day__": pool_day_total},
            running_daily,
            pool_daily_cap_usd=effective_plan_daily_cap,
            monthly_cap_usd=resolved_monthly_cap,
        )
        subsequent_spend = _compute_post_as_of_ledger_spend(state, balance, clock=clock)
        if balance.remaining_above_floor_usd is None:
            raise DailyBudgetExceededError(
                "Banked-API pool headroom above USD 25.00 floor must be configured for admission "
                "(fail-closed)"
            )
        effective_headroom = balance.remaining_above_floor_usd - subsequent_spend
        if effective_headroom <= Decimal("0") or running_daily > effective_headroom:
            raise DailyBudgetExceededError(
                f"Projected daily spend USD {running_daily} breaches effective remaining headroom "
                f"USD {effective_headroom} above USD {BANKED_API_POOL_FLOOR_USD} floor "
                f"(after USD {subsequent_spend} post-as_of_utc ledger spend)"
            )
        balance_status["effective_remaining_above_floor_usd"] = str(effective_headroom)
        balance_status["post_as_of_ledger_spend_usd"] = str(subsequent_spend)
        month_total = state.month_total_usd(clock)
        if month_total + running_daily > resolved_monthly_cap:
            raise PoolLedgerCapExceededError(
                f"Pool {ledger.pool}: month total USD {month_total} + projected USD "
                f"{running_daily} exceeds monthly cap USD {resolved_monthly_cap}"
            )
        rotation = compute_pool_rotation_telemetry(
            month_total_usd=month_total + running_daily,
            monthly_cap_usd=resolved_monthly_cap,
        )
        ledger_status: dict[str, Any] = {
            "status": "VALIDATED_ADMITTED",
            "pool": ledger.pool,
            "ledger_file": ledger.path.name,
            "month_total_before_usd": str(month_total),
            "prior_pool_day_total_usd": str(pool_day_total),
            "post_as_of_ledger_spend_usd": str(subsequent_spend),
            "effective_remaining_above_floor_usd": str(effective_headroom),
            "monthly_cap_usd": str(resolved_monthly_cap),
            **rotation,
        }
        admitted = True
    else:
        ledger_status = {
            "status": "DRY_RUN_PROJECTION_ONLY",
            "ledger_required_for_dispatch": True,
            "monthly_cap_usd": str(resolved_monthly_cap),
        }
        admitted = False

    catalog_sha = _canonical_json_sha256(loaded_catalog.model_dump(mode="json"))
    return UtilizationPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        dry_run=not require_ledger,
        admitted=admitted,
        catalog_sha256=catalog_sha,
        risk_py_sha256=risk_sha,
        daily_budget_cap_usd=effective_plan_daily_cap,
        pool_floor_usd=BANKED_API_POOL_FLOOR_USD,
        total_projected_daily_usd=running_daily,
        daily_headroom_remaining_usd=effective_plan_daily_cap - running_daily,
        fable_weekly_cap_pct=MAX_FABLE_WEEKLY_UTILIZATION_PCT,
        fable_weekly_utilization_pct=observed_fable_pct,
        fable_workloads_count=fable_count,
        provider_totals_usd={k: str(provider_totals[k]) for k in sorted(provider_totals)},
        pool_allocations_usd={k: str(pool_totals[k]) for k in sorted(pool_totals)},
        pool_balance_status=balance_status,
        pool_ledger_status=ledger_status,
        projections=tuple(projections),
        gemini4_single_case_min_output_tokens=(
            loaded_catalog.global_guardrails.gemini4_single_case_min_output_tokens
        ),
        gemini4_multi_symbol_batch_min_output_tokens=(
            loaded_catalog.global_guardrails.gemini4_multi_symbol_batch_min_output_tokens
        ),
    )


def admit_workload(
    workload: WorkloadSpec,
    *,
    catalog: WorkloadCatalog | None = None,
    catalog_path: Path | None = None,
    daily_budget_usd: Decimal | str | None = None,
    monthly_cap_usd: Decimal | str | None = None,
    static_headroom_raw: str = "",
    fable_weekly_utilization_pct: Decimal | int | str | None = None,
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
    live_execution_enabled: bool = False,
    paper_only: bool = True,
    repo_root: Path | None = None,
) -> AdmissionDecision:
    """Fail-closed pre-dispatch admission gate for a single banked-API SOTA workload."""
    source = os.environ if env is None else env
    clock = datetime.now(UTC) if now is None else now
    risk_sha = verify_risk_kernel_sha256(repo_root)
    resolved_daily_cap = _resolve_daily_budget_cap(daily_budget_usd)

    loaded_catalog = load_workload_catalog(catalog_path) if catalog is None else catalog
    if catalog is not None:
        validate_global_guardrails(loaded_catalog.global_guardrails)
    pools_by_id = {pool.pool_id: pool for pool in loaded_catalog.credit_pools}

    env_spec = validate_workload_policy(
        workload,
        pools_by_id=pools_by_id,
        env=source,
        fable_weekly_utilization_pct=fable_weekly_utilization_pct,
        allow_unreported_fable_dry_run=False,
        live_execution_enabled=live_execution_enabled,
        paper_only=paper_only,
        gemini4_single_case_min_output_tokens=(
            loaded_catalog.global_guardrails.gemini4_single_case_min_output_tokens
        ),
        gemini4_multi_symbol_batch_min_output_tokens=(
            loaded_catalog.global_guardrails.gemini4_multi_symbol_batch_min_output_tokens
        ),
    )

    balance = resolve_banked_api_pool_balance(
        static_headroom_raw=static_headroom_raw, env=source, now=clock
    )
    if balance.remaining_above_floor_usd is None:
        raise DailyBudgetExceededError(
            "Banked-API pool headroom above USD 25.00 floor must be configured for admission "
            "(fail-closed)"
        )

    pool_spec = pools_by_id[workload.pool_id]
    resolved_monthly_cap = _resolve_clamped_monthly_cap_usd(
        env=source,
        monthly_cap_usd=monthly_cap_usd,
        pool_spec=pool_spec,
    )
    ledger = PoolLedger.from_env(env=source, monthly_cap_usd=resolved_monthly_cap)
    if ledger.pool != workload.pool_id:
        raise CatalogValidationError(
            f"Ledger pool {ledger.pool!r} does not match workload pool_id {workload.pool_id!r}"
        )
    ledger_daily_cap = resolve_pool_daily_cap_usd(
        env=source,
        override=ledger.pool_daily_cap_usd,
        monthly_cap_usd=resolved_monthly_cap,
    )
    effective_daily_cap = min(resolved_daily_cap, ledger_daily_cap)
    state = ledger.read()
    pool_day_total = _pool_day_total_usd(state, clock)
    projection = _project_workload_cost(
        workload,
        daily_budget_cap_usd=effective_daily_cap,
        prior_daily_spend_usd=pool_day_total,
        isolated_env_policy=env_spec,
    )
    _enforce_shared_credit_ceilings(
        pools_by_id,
        {workload.pool_id: projection.daily_projected_usd},
        effective_monthly_cap_by_pool={workload.pool_id: resolved_monthly_cap},
    )
    ledger.check_daily_cap(
        {"__pool_day__": pool_day_total},
        projection.daily_projected_usd,
        pool_daily_cap_usd=effective_daily_cap,
        monthly_cap_usd=resolved_monthly_cap,
    )

    subsequent_spend = _compute_post_as_of_ledger_spend(state, balance, clock=clock)
    effective_headroom = balance.remaining_above_floor_usd - subsequent_spend
    if effective_headroom <= Decimal("0") or projection.daily_projected_usd > effective_headroom:
        raise DailyBudgetExceededError(
            f"Projected spend USD {projection.daily_projected_usd} breaches effective remaining "
            f"headroom USD {effective_headroom} above USD {BANKED_API_POOL_FLOOR_USD} floor "
            f"(after USD {subsequent_spend} post-as_of_utc ledger spend)"
        )

    month_before = state.month_total_usd(clock)
    month_after = month_before + projection.daily_projected_usd
    if month_after > resolved_monthly_cap:
        raise PoolLedgerCapExceededError(
            f"Pool {ledger.pool}: month total would reach USD {month_after}, past monthly cap "
            f"USD {resolved_monthly_cap}"
        )

    rotation = compute_pool_rotation_telemetry(
        month_total_usd=month_after,
        monthly_cap_usd=resolved_monthly_cap,
    )
    return AdmissionDecision(
        schema_version=ADMISSION_SCHEMA_VERSION,
        admitted=True,
        workload_id=workload.workload_id,
        provider=workload.provider,
        model=workload.model,
        pool=ledger.pool,
        projected_single_run_usd=projection.single_run_usd,
        projected_daily_usd=projection.daily_projected_usd,
        daily_budget_cap_usd=effective_daily_cap,
        monthly_cap_usd=resolved_monthly_cap,
        month_total_before_usd=month_before,
        month_total_after_usd=month_after,
        remaining_above_floor_usd=effective_headroom,
        rotation_telemetry=rotation,
        isolated_env_policy=env_spec,
        risk_py_sha256=risk_sha,
    )


def _cli_decimal(raw: str) -> Decimal:
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"not a decimal number: {raw!r}") from exc
    if not value.is_finite():
        raise argparse.ArgumentTypeError(f"not a finite decimal: {raw!r}")
    return value


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline dry-run planning or fail-closed pool admission."""
    parser = argparse.ArgumentParser(
        prog="python -m evals.banked_api_sota.planner",
        description="Banked-API SOTA workload catalog cost projection & fail-closed admission.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Emit deterministic JSON utilization & cost-projection plan with zero network calls.",
    )
    mode_group.add_argument(
        "--admit",
        action="store_true",
        help="Enforce full live admission including PoolLedger, $25 floor, and Fable <= 50% cap.",
    )
    parser.add_argument("--catalog", type=Path, default=None, help="Path to workloads.json")
    parser.add_argument(
        "--workload",
        action="append",
        dest="workloads",
        default=None,
        help="Optional workload_id filter (repeatable).",
    )
    parser.add_argument(
        "--provider",
        choices=("anthropic", "openai", "google"),
        default=None,
        help="Optional provider filter.",
    )
    parser.add_argument(
        "--daily-budget-usd",
        type=_cli_decimal,
        default=None,
        help=(
            f"Daily USD cap (<= {MAX_DAILY_BUDGET_CAP_USD}; "
            f"default {DEFAULT_DAILY_BUDGET_CAP_USD})."
        ),
    )
    parser.add_argument(
        "--monthly-cap-usd",
        type=_cli_decimal,
        default=None,
        help="Optional monthly pool cap override in USD.",
    )
    parser.add_argument(
        "--fable-weekly-utilization-pct",
        type=_cli_decimal,
        default=None,
        help=f"Observed Fable weekly utilization percent (<= {MAX_FABLE_WEEKLY_UTILIZATION_PCT}).",
    )
    args = parser.parse_args(argv)

    try:
        plan = build_utilization_plan(
            catalog_path=args.catalog,
            workload_ids=args.workloads,
            provider=args.provider,
            daily_budget_usd=args.daily_budget_usd,
            monthly_cap_usd=args.monthly_cap_usd,
            fable_weekly_utilization_pct=args.fable_weekly_utilization_pct,
            require_ledger=bool(args.admit),
        )
        output_text = json.dumps(plan.to_dict(), indent=2, sort_keys=True)
        assert_no_secret_leaks(output_text, context="cli_stdout")
        print(output_text)
    except (BankedApiPlannerError, ValidationError, PermissionError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
