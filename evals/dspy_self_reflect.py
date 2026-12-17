"""DSPy 3.5.0 + native dspy.GEPA self-reflection aligned with Core Trading Philosophy."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import http.client
import inspect as _py_inspect
import json
import os
import re
import sys
import threading
import types as _py_types
import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal, InvalidOperation, localcontext
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

import dspy
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback
from dspy.utils.callback import BaseCallback

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, "") and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evals.decimal_meter import (  # noqa: E402
    BANKED_API_TRANSPORT_DIRECT,
    BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
    DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL,
    DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL,
    FORBIDDEN_GOOGLE_KEY_ENV_VARS,
    GOOGLE_IMPLICIT_CACHE,
    BankedApiTransport,
    DailyBudgetExceededError,
    GenAiProvider,
    ModelPricing,
    _validate_required_daily_budget_usd,
    compute_prompt_cache_telemetry,
    project_google_worst_case_usd,
    resolve_banked_api_transport,
    resolve_model_pricing,
)
from evals.pit_seal import assert_no_sealed_holdout_evidence  # noqa: E402
from evals.prompt_cache_bank import (  # noqa: E402
    DEFAULT_ANTHROPIC_API_BASE,
    DEFAULT_OPENAI_API_BASE,
    FORBIDDEN_LIVE_PORTS,
    EndpointAllowlistError,
    validate_provider_endpoint_url,
)
from evals.tiers_review_policy import (  # noqa: E402
    CANONICAL_ASTRA_MODEL,
    CANONICAL_CARBON_MODEL,
    CANONICAL_FABLE_MODEL,
    OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT,
    OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS,
    PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS,
    PAID_API_OPT_IN_FABLE_MODELS,
    AstraReviewEffort,
    FableEffortTier,
    GoogleTierSPreference,
    NoDisjointReviewerFamilyError,
    PaidApiFableDailyLedger,
    PaidApiFableGuardReceipt,
    PaidApiFableRuntimeBudgetGuard,
    normalize_paid_api_fable_model,
    resolve_author_families,
    resolve_tier_s_review_plan,
    validate_gemini_carbon_output_tokens,
    validate_paid_api_fable_opt_in,
    validate_paid_api_fable_output_tokens,
    validate_strict_bool,
)
from evals.tiers_review_policy import (  # noqa: E402
    GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS as GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS,
)
from evals.tiers_review_policy import (  # noqa: E402
    PAID_API_FABLE_HIGH_MIN_MAX_OUTPUT_TOKENS as PAID_API_FABLE_HIGH_MIN_MAX_OUTPUT_TOKENS,
)

DEFAULT_DIRECT_MODEL = "anthropic/claude-opus-5-5"
DEFAULT_DIRECT_API_BASE = DEFAULT_ANTHROPIC_API_BASE
DEFAULT_GOOGLE_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OMNIROUTE_API_BASE = f"{DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL}/v1"
DEFAULT_OMNIROUTE_FRONTIER_MODEL = "gemini/gemini-4-hydrogen"
OMNIROUTE_API_KEY_ENV = "OMNIROUTE_API_KEY"
OMNIROUTE_MASTER_API_KEY_ENV = "OMNIROUTE_MASTER_API_KEY"
_OMNIROUTE_LOOPBACK_NO_KEY_SENTINEL = "omniroute-loopback-no-key"
GEMINI4_MIN_MAX_OUTPUT_TOKENS: int = 4096
GEMINI4_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS: int = 4096
OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS: int = 4096
DEFAULT_DAILY_BUDGET_USD = Decimal("2.50")
DEFAULT_MLFLOW_URL = "http://127.0.0.1:15000"

OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER: Mapping[GenAiProvider, frozenset[str]] = MappingProxyType(
    {
        "google": frozenset({"gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"}),
        "openai": frozenset({"gpt-6.3-astra"}),
        "anthropic": frozenset({"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"}),
    }
)
_OMNIROUTE_WIRE_PREFIX_BY_PROVIDER: Mapping[GenAiProvider, str] = MappingProxyType(
    {
        "google": "gemini",
        "openai": "openai",
        "anthropic": "anthropic",
    }
)
_FORBIDDEN_VIRTUAL_NAMESPACES: frozenset[str] = frozenset(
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
_FORBIDDEN_MODEL_SECRET_PREFIXES: tuple[str, ...] = (
    "sk-",
    "sk_",
    "pk-",
    "ak-",
    "rk-",
    "bearer",
    "ghp_",
    "gho_",
    "aiza",
)
_FABLE_MODEL_RE = re.compile(r"(?i)(?:^|[/:_.-])(?:claude-?)?fable(?![a-z])")
_LEGACY_MODEL_RE = re.compile(
    r"^(?:gemini-[123](?:[.-]|$)|gpt-(?:3|4|5|6\.[012])(?:[.-]|$)|"
    r"o[134](?:-|$)|claude-(?:[1234]|(?:opus|sonnet|haiku)-[34])(?:-|$))"
)
_FRONTIER_PRICING_FALLBACK: Mapping[tuple[GenAiProvider, str], ModelPricing] = MappingProxyType(
    {
        (
            "google",
            "gemini-4-hydrogen",
        ): ModelPricing(
            input_usd_per_1m=Decimal("1.50"),
            output_usd_per_1m=Decimal("7.50"),
            cache_read_multiplier=Decimal("0.05"),
            cache_write_5m_multiplier=Decimal("1.00"),
            cache_write_1h_multiplier=Decimal("1.00"),
            batch_discount_multiplier=Decimal("0.50"),
            max_input_tokens=1_048_576,
            batch_cache_read_usd_per_1m=Decimal("0.0375"),
        ),
        (
            "google",
            "gemini-4-neon",
        ): ModelPricing(
            input_usd_per_1m=Decimal("3.00"),
            output_usd_per_1m=Decimal("15.00"),
            cache_read_multiplier=Decimal("0.05"),
            cache_write_5m_multiplier=Decimal("1.00"),
            cache_write_1h_multiplier=Decimal("1.00"),
            batch_discount_multiplier=Decimal("0.50"),
            max_input_tokens=1_048_576,
            batch_cache_read_usd_per_1m=Decimal("0.075"),
        ),
        (
            "google",
            "gemini-4-carbon",
        ): ModelPricing(
            input_usd_per_1m=Decimal("4.00"),
            output_usd_per_1m=Decimal("20.00"),
            cache_read_multiplier=Decimal("0.05"),
            cache_write_5m_multiplier=Decimal("1.00"),
            cache_write_1h_multiplier=Decimal("1.00"),
            batch_discount_multiplier=Decimal("0.50"),
            max_input_tokens=1_048_576,
            batch_cache_read_usd_per_1m=Decimal("0.10"),
        ),
        (
            "openai",
            "gpt-6.3-astra",
        ): ModelPricing(
            input_usd_per_1m=Decimal("8.00"),
            output_usd_per_1m=Decimal("40.00"),
            cache_read_multiplier=Decimal("0.05"),
            cache_write_5m_multiplier=Decimal("1.00"),
            cache_write_1h_multiplier=Decimal("1.00"),
            batch_discount_multiplier=Decimal("0.50"),
            long_context_threshold_tokens=272_000,
            long_context_input_usd_per_1m=Decimal("16.00"),
            long_context_output_usd_per_1m=Decimal("60.00"),
            long_context_cache_read_multiplier=Decimal("0.05"),
            long_context_batch_discount_multiplier=Decimal("0.50"),
            max_input_tokens=922_000,
            batch_cache_read_usd_per_1m=Decimal("0.20"),
            long_context_batch_cache_read_usd_per_1m=Decimal("0.40"),
        ),
    }
)

_OPERATIONAL_METADATA_TIMESTAMP_KEYS: frozenset[str] = frozenset(
    {
        "created_at",
        "created_at_utc",
        "updated_at",
        "updated_at_utc",
        "generated_at",
        "generated_at_utc",
        "indexed_at",
        "indexed_at_utc",
        "ingested_at",
        "ingested_at_utc",
        "recorded_at",
        "recorded_at_utc",
        "saved_at",
        "saved_at_utc",
        "timestamp",
        "timestamp_utc",
    }
)


def configure_safe_dspy_cache() -> dict[str, bool]:
    """Disable DSPy diskcache pickle persistence (CVE-2025-69872) and keep memory cache."""
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
    return {"enable_disk_cache": False, "enable_memory_cache": True}


configure_safe_dspy_cache()

_BANNED_OR_NON_OSI_TOKENS = (
    "yfinance",
    "vectorbt",
    "quantstats",
    "osv-scanner",
    "pre-commit",
    "semgrep",
    "tabpfn",
    "lobs5",
    "lakefs",
    "restate",
    "phoenix",
    "tirex",
)
_UNSAFE_LIVE_RE = re.compile(
    r"(?i)(?:live_execution_enabled\s*[:=]\s*true|paper_only\s*[:=]\s*false|"
    r"api\.alpaca\.markets|\b(?:4001|7496|8798|8796)\b)"
)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_SCARCITY_DECISION_KEYWORDS = (
    "scarcity",
    "utilization",
    "leverage",
    "mtf",
    "foundation",
    "liquidity",
    "decisive",
    "rpm",
    "reversal",
    "climax",
)
_QUANT_KEYWORDS = (
    "pbo",
    "dsr",
    "cpcv",
    "spa",
    "hac",
    "bps",
    "sharpe",
    "markout",
    "ratchet",
    "trailing",
    "cooldown",
    "reentry",
    "reverse",
    "long",
    "short",
    "clarabel",
    "skfolio",
    "inspect",
    "equity",
    "drawdown",
    "24/5",
    *_SCARCITY_DECISION_KEYWORDS,
)


class CompoundingReflectionSignature(dspy.Signature):
    """Reflect on telemetry to compound Decision-Making Quality Under Scarcity (1,000 RPM)."""

    philosophy_charter: str = dspy.InputField(
        desc=(
            "Core Trading Philosophy invariants, Decision-Making Quality Under Scarcity "
            "(1,000 RPM = 900 active + 100 exit reserve, capital utilization, 24/5 top-potential "
            "extreme movers + TIER_1/TIER_2 technical/liquidity foundation, 1m/5m/15m/1h/1D MTF "
            "momentum/reversal manifest, < 65 false-alarm disarming, seconds-fast reaction), "
            "and upstream-only constraints."
        )
    )
    optuna_trial_summary: str = dspy.InputField(
        desc=(
            "Optuna 5.1.0 multi-profile trailing/reentry/leverage study metrics, cross-leg "
            "LONG/SHORT 6-gate falsification, Empirical-Bayes scarcity shrinkage, MTF playback "
            "ignition/climax-reversal rates, and empirical PBO."
        )
    )
    paper_farm_snapshot: str = dspy.InputField(
        desc=(
            "Live Paper Farm telemetry (1,000 RPM slot scarcity, liquidity-foundation tier mix, "
            "decisive confidence & disarmed false-alarm counts, dynamic ratchet cadence, capital "
            "utilization & leverage posture) and Inspect safety/philosophy evaluation status."
        )
    )
    lesson_summary: str = dspy.OutputField(
        desc=(
            "Concise quantitative empirical lesson citing exact observed metrics and linking "
            "behavior to Core Trading Philosophy, causal regime alignment, 1,000 RPM scarcity "
            "discipline, and capital utilization quality."
        )
    )
    recommended_action: str = dspy.OutputField(
        desc=(
            "Concrete upstream parameter, leverage/liquidity-foundation gate, MTF/climax-reversal "
            "threshold, test, or ADR update across verified OSI SOTA packages maximizing "
            "decision-to-order quality under scarcity."
        )
    )
    philosophy_aligned: bool = dspy.OutputField(
        desc=(
            "True iff recommendation preserves Decision-Making Quality Under Scarcity "
            "(1,000 RPM + capital utilization), near-lossless 24/5 trailing, regime/MTF alignment, "
            "immutable risk.py, and fail-closed paper-only safety invariants."
        )
    )


class Tier0SelfReflectionProgram(dspy.Module):
    """Upstream DSPy 3.5.0 ChainOfThought module for compounding strategy reflection."""

    def __init__(self) -> None:
        super().__init__()
        self.predict = dspy.ChainOfThought(CompoundingReflectionSignature)

    def forward(
        self,
        *,
        philosophy_charter: str,
        optuna_trial_summary: str,
        paper_farm_snapshot: str,
    ) -> dspy.Prediction:
        return self.predict(
            philosophy_charter=philosophy_charter,
            optuna_trial_summary=optuna_trial_summary,
            paper_farm_snapshot=paper_farm_snapshot,
        )


_ANTHROPIC_DEPRECATED_TEMPERATURE_RE = re.compile(r"^claude-[a-z]+-5(?:[.-]\d+)?(?:-.*)?$")


def _assert_credits_only_fail_closed(credits_only_fail_closed: Any) -> None:
    """Enforce $0 card-fallback lock fail-closed (works under both python and python -O)."""
    if type(credits_only_fail_closed) is not bool or not credits_only_fail_closed:
        raise PermissionError(
            "credits_only_fail_closed must be True ($0.00 card fallback policy; fail-closed)"
        )


def _validate_google_direct_endpoint(url: str) -> str:
    """Validate strict direct HTTPS allowlist for the Gemini Developer API."""
    if not isinstance(url, str) or not url.strip():
        raise EndpointAllowlistError("Endpoint rejected [ERR_EMPTY_URL]: URL must be non-empty")
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\x00", " ", "\t")):
        raise EndpointAllowlistError("Endpoint rejected [ERR_CONTROL_CHAR]: invalid URL characters")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.username is not None or parsed.password is not None:
        raise EndpointAllowlistError("Endpoint rejected [ERR_USERINFO]: URL userinfo is forbidden")
    if parsed.query or parsed.fragment:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_QUERY_OR_FRAGMENT]: query/fragment forbidden"
        )
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise EndpointAllowlistError("Endpoint rejected [ERR_BAD_PORT]: invalid port") from exc
    if (scheme, host, port) != ("https", "generativelanguage.googleapis.com", 443):
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_NOT_ALLOWLISTED]: {scheme}://{host}:{port} "
            "is not an allowlisted direct google endpoint"
        )
    clean_path = parsed.path.rstrip("/")
    if clean_path not in {"", "/v1beta"}:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_BAD_PATH]: unexpected direct Google path {clean_path!r} "
            "(expected '' or '/v1beta')"
        )
    return DEFAULT_GOOGLE_API_BASE


def _normalize_omniroute_v1_base_url(base_url: str) -> str:
    """Normalize a validated loopback OmniRoute URL to strict `http(s)://127.0.0.1:<port>/v1`."""
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.port is None or parsed.port <= 0 or parsed.port > 65535:
        raise ValueError("OmniRoute base URL must specify an explicit valid port (fail-closed)")
    if parsed.port in FORBIDDEN_LIVE_PORTS:
        raise PermissionError(
            f"OmniRoute base URL targets forbidden live broker port {parsed.port} (fail-closed)"
        )
    clean_path = parsed.path.rstrip("/")
    if clean_path not in {"", "/v1"}:
        raise ValueError(
            f"OmniRoute base URL path must be empty or '/v1' (got {clean_path!r}; fail-closed)"
        )
    return f"{parsed.scheme.lower()}://127.0.0.1:{parsed.port}/v1"


def _assert_not_forbidden_broker_port(url: str) -> None:
    """Refuse live broker ports before any reachability probe or socket attempt."""
    parsed = urllib.parse.urlsplit(url.strip())
    try:
        port = parsed.port
    except ValueError:
        return
    if port in FORBIDDEN_LIVE_PORTS:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_FORBIDDEN_LIVE_PORT]: live broker port {port} forbidden"
        )


def _resolve_direct_provider(
    model: str,
    *,
    allow_paid_api_fable: bool = False,
) -> GenAiProvider:
    """Resolve canonical provider (`anthropic`, `google`, or `openai`); fail closed on invalid."""
    opt_in_fable = validate_strict_bool(allow_paid_api_fable, name="allow_paid_api_fable")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    norm = model.strip().lower()
    if any(ch in norm for ch in ("\r", "\n", "\x00", " ", "\t")):
        raise ValueError("model contains forbidden whitespace/control characters")
    segments = [seg for seg in re.split(r"[/:]+", norm) if seg]
    if norm.startswith(_FORBIDDEN_MODEL_SECRET_PREFIXES) or any(
        seg.startswith(_FORBIDDEN_MODEL_SECRET_PREFIXES) for seg in segments
    ):
        raise ValueError("model rejected: resembles secret/token material")
    for seg in segments:
        if seg in _FORBIDDEN_VIRTUAL_NAMESPACES:
            raise PermissionError(
                f"Virtual/unverified routing namespace {seg!r} in model {model!r} is forbidden "
                "(fail-closed; explicit paid frontier provider/model required)"
            )
    if _FABLE_MODEL_RE.search(norm):
        if not opt_in_fable:
            raise PermissionError(
                f"Model {model!r} is forbidden on banked-API / OmniRoute routes (0% Fable policy)"
            )
        normalize_paid_api_fable_model(norm)
        return "anthropic"
    if "/" in norm:
        parts = norm.split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"model {model!r} must use single '<provider>/<model>' format (fail-closed)"
            )
        prefix, bare = parts
        if prefix == "anthropic":
            if not bare.startswith("claude-"):
                raise ValueError(f"Model {bare!r} does not belong to provider 'anthropic'")
            return "anthropic"
        if prefix in {"gemini", "google"}:
            if not bare.startswith("gemini-"):
                raise ValueError(f"Model {bare!r} does not belong to provider 'google'")
            return "google"
        if prefix == "openai":
            if bare.startswith(("claude-", "gemini-")):
                raise ValueError(f"Model {bare!r} does not belong to provider 'openai'")
            return "openai"
        raise ValueError(
            f"Unsupported provider prefix {prefix!r} in model {model!r}; "
            "expected one of ['anthropic', 'gemini', 'google', 'openai']"
        )
    if norm.startswith("claude-"):
        return "anthropic"
    if norm.startswith("gemini-"):
        return "google"
    if norm.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    raise ValueError(f"Cannot resolve canonical GenAI provider for model {model!r}")


def _validate_frontier_model_and_tokens_with_receipt(
    model: str,
    *,
    transport_mode: str,
    max_tokens: int | None = None,
    allow_paid_api_fable: bool = False,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal | None = None,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    tier_s_review: bool = False,
) -> tuple[GenAiProvider, str, str, int | None, PaidApiFableGuardReceipt | None]:
    """Validate provider/model, 0% Fable (or guarded paid opt-in), zero legacy, and floors."""
    opt_in_fable = validate_strict_bool(allow_paid_api_fable, name="allow_paid_api_fable")
    strict_review = validate_strict_bool(tier_s_review, name="tier_s_review")
    provider = _resolve_direct_provider(model, allow_paid_api_fable=opt_in_fable)
    norm = model.strip().lower()
    if _FABLE_MODEL_RE.search(norm):
        canonical_model = normalize_paid_api_fable_model(norm)
        is_fable_model = True
    else:
        canonical_model = norm.split("/", 1)[1] if "/" in norm else norm
        is_fable_model = False

    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
    ):
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")

    fable_receipt: PaidApiFableGuardReceipt | None = None
    if opt_in_fable:
        fable_target_model = canonical_model if is_fable_model else CANONICAL_FABLE_MODEL
        fable_out_tokens = (
            validate_paid_api_fable_output_tokens(max_tokens, fable_model=fable_target_model)
            if is_fable_model
            else PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS
        )
        fable_receipt = validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            fable_model=fable_target_model,
            transport_mode=transport_mode,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            max_output_tokens=fable_out_tokens,
            estimated_input_tokens=estimated_input_tokens if is_fable_model else 0,
        )

    enforce_frontier = (
        transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
        or provider == "google"
        or strict_review
    )
    if enforce_frontier and not is_fable_model:
        if _LEGACY_MODEL_RE.match(canonical_model):
            raise ValueError(
                f"Legacy model {model!r} is forbidden on Wave 38 frontier routes "
                "(use Dec-2026 frontier models: gemini-4-*, gpt-6.3-astra, claude-*-5-5)"
            )
        allowed = OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER[provider]
        if canonical_model not in allowed:
            raise ValueError(
                f"Model {model!r} is not in the Dec-2026 paid frontier allowlist for "
                f"provider={provider!r}: {sorted(allowed)}"
            )

    resolved_max_tokens = max_tokens
    if is_fable_model:
        resolved_max_tokens = validate_paid_api_fable_output_tokens(
            resolved_max_tokens, fable_model=canonical_model
        )
    elif canonical_model == CANONICAL_CARBON_MODEL:
        resolved_max_tokens = validate_gemini_carbon_output_tokens(
            resolved_max_tokens, enforce_8192_floor=strict_review
        )
    elif canonical_model.startswith("gemini-4-"):
        if resolved_max_tokens is None:
            resolved_max_tokens = GEMINI4_MIN_MAX_OUTPUT_TOKENS
        elif resolved_max_tokens < GEMINI4_MIN_MAX_OUTPUT_TOKENS:
            raise ValueError(
                f"Gemini-4 generative call {model!r} requires max_output_tokens >= "
                f"{GEMINI4_MIN_MAX_OUTPUT_TOKENS} (got {resolved_max_tokens}; "
                "prevents thinking-token truncation)"
            )
        elif resolved_max_tokens > GEMINI4_MAX_OUTPUT_TOKENS_LIMIT:
            raise ValueError(
                f"Gemini-4 generative call {model!r} max_output_tokens={resolved_max_tokens} "
                f"exceeds model limit ({GEMINI4_MAX_OUTPUT_TOKENS_LIMIT})"
            )
    elif transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT or strict_review:
        if provider == "anthropic":
            if resolved_max_tokens is None:
                resolved_max_tokens = ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS
            elif resolved_max_tokens < ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS:
                raise ValueError(
                    f"Anthropic frontier OmniRoute call {model!r} requires max_output_tokens >= "
                    f"{ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS} (got {resolved_max_tokens}; "
                    "prevents adaptive-thinking truncation)"
                )
        elif canonical_model == CANONICAL_ASTRA_MODEL and strict_review:
            if resolved_max_tokens is None:
                resolved_max_tokens = OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS
            elif resolved_max_tokens < OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS:
                raise ValueError(
                    f"OpenAI Tier-S review call {model!r} requires max_output_tokens >= "
                    f"{OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS} (got {resolved_max_tokens})"
                )
            elif resolved_max_tokens > OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT:
                raise ValueError(
                    f"OpenAI Tier-S review call {model!r} max_output_tokens={resolved_max_tokens} "
                    f"exceeds model limit ({OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT})"
                )
        elif resolved_max_tokens is None:
            resolved_max_tokens = OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS

    wire_prefix = _OMNIROUTE_WIRE_PREFIX_BY_PROVIDER[provider]
    return (
        provider,
        canonical_model,
        f"{wire_prefix}/{canonical_model}",
        resolved_max_tokens,
        fable_receipt if is_fable_model else None,
    )


def validate_frontier_model_and_tokens(
    model: str,
    *,
    transport_mode: str,
    max_tokens: int | None = None,
    allow_paid_api_fable: bool = False,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal | None = None,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    tier_s_review: bool = False,
) -> tuple[GenAiProvider, str, str, int | None]:
    """Validate provider/model, 0% Fable (or explicit guarded paid opt-in), zero legacy & floors."""
    provider, canonical_model, wire_model, resolved_max_tokens, _ = (
        _validate_frontier_model_and_tokens_with_receipt(
            model,
            transport_mode=transport_mode,
            max_tokens=max_tokens,
            allow_paid_api_fable=allow_paid_api_fable,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            estimated_input_tokens=estimated_input_tokens,
            tier_s_review=tier_s_review,
        )
    )
    return provider, canonical_model, wire_model, resolved_max_tokens


def _resolve_omniroute_client_key(
    *,
    api_key: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve OmniRoute client bearer token with least-privilege precedence.

    Precedence: explicit `api_key` -> scoped `OMNIROUTE_API_KEY` -> `OMNIROUTE_MASTER_API_KEY`.
    When none is configured on loopback, returns a non-secret loopback sentinel so DSPy `lm15`
    NEVER falls back to ambient `OPENAI_API_KEY` and sends a real provider key to `127.0.0.1`.
    """
    if api_key is not None:
        cleaned = api_key.strip()
        if not cleaned:
            raise ValueError("api_key must be non-empty when explicitly provided")
        return cleaned, "explicit"
    source = os.environ if env is None else env
    if scoped := source.get(OMNIROUTE_API_KEY_ENV, "").strip():
        return scoped, OMNIROUTE_API_KEY_ENV
    if master := source.get(OMNIROUTE_MASTER_API_KEY_ENV, "").strip():
        return master, OMNIROUTE_MASTER_API_KEY_ENV
    return _OMNIROUTE_LOOPBACK_NO_KEY_SENTINEL, "loopback_unauthenticated"


def _is_temperature_deprecated_anthropic_model(model: str) -> bool:
    """Anthropic Claude 5.x models (e.g. claude-opus-5-5, claude-sonnet-5-5) reject temperature."""
    model_family = model.split("/")[-1].strip().lower()
    return _ANTHROPIC_DEPRECATED_TEMPERATURE_RE.match(model_family) is not None


_ALLOWED_DSPY_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"low", "medium", "high", "xhigh", "max"}
)


def _validate_optional_dspy_reasoning_effort(reasoning_effort: str | None) -> str | None:
    if reasoning_effort is None:
        return None
    if not isinstance(reasoning_effort, str):
        raise ValueError(f"reasoning_effort must be str or None, got {reasoning_effort!r}")
    norm = reasoning_effort.strip().lower()
    if norm not in _ALLOWED_DSPY_REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be one of {sorted(_ALLOWED_DSPY_REASONING_EFFORTS)}, "
            f"got {reasoning_effort!r}"
        )
    return norm


_FORBIDDEN_DSPY_SMUGGLING_KEYS: frozenset[str] = frozenset(
    {"model", "messages", "input", "prompt", "tools"}
)
_DSPY_NON_PAYLOAD_KWARGS: frozenset[str] = frozenset(
    {
        "api_base",
        "api_key",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "n",
        "num_generations",
        "num_choices",
        "reasoning_effort",
        "effort",
        "cache",
        "rollout_id",
        "model_type",
        "timeout",
        "num_retries",
        "headers",
        "prompt_cache",
    }
)


_MAX_DSPY_ESTIMATOR_DEPTH = 32
_MAX_DSPY_ESTIMATOR_NODES = 50_000


def _bump_dspy_estimator_node(visited: list[int]) -> None:
    visited[0] += 1
    if visited[0] > _MAX_DSPY_ESTIMATOR_NODES:
        raise ValueError(
            "DSPy payload object graph exceeds fail-closed node limit "
            f"({_MAX_DSPY_ESTIMATOR_NODES})"
        )


def _estimate_dspy_payload_chars(
    obj: Any,
    *,
    _depth: int = 0,
    _active: set[int] | None = None,
    _visited: list[int] | None = None,
) -> int:
    """Whole-object recursive payload char counter (scalars, BaseModel, callables, DAG-safe)."""
    if _visited is None:
        _visited = [0]
    _bump_dspy_estimator_node(_visited)
    if obj is None:
        return 4
    if isinstance(obj, str):
        return len(json.dumps(obj, ensure_ascii=True))
    if isinstance(obj, (bytes, bytearray)):
        return 2 + ((len(obj) + 2) // 3) * 4
    if isinstance(obj, (bool, int, float)):
        return len(str(obj))
    if isinstance(obj, _py_types.ModuleType):
        return 0
    if _depth > _MAX_DSPY_ESTIMATOR_DEPTH:
        raise ValueError(
            f"DSPy payload nesting depth exceeds fail-closed limit ({_MAX_DSPY_ESTIMATOR_DEPTH})"
        )
    if _active is None:
        _active = set()
    obj_id = id(obj)
    if obj_id in _active:
        return 0
    _active.add(obj_id)
    try:
        if isinstance(obj, type):
            schema_fn = getattr(obj, "model_json_schema", None)
            if callable(schema_fn):
                try:
                    schema = schema_fn()
                except Exception:
                    schema = None
                if schema is not None:
                    return len(
                        json.dumps(obj.__name__, ensure_ascii=True)
                    ) + _estimate_dspy_payload_chars(
                        schema, _depth=_depth + 1, _active=_active, _visited=_visited
                    )
            if dataclasses.is_dataclass(obj):
                fields_payload = [(f.name, str(f.type)) for f in dataclasses.fields(obj)]
                return len(
                    json.dumps(obj.__name__, ensure_ascii=True)
                ) + _estimate_dspy_payload_chars(
                    fields_payload, _depth=_depth + 1, _active=_active, _visited=_visited
                )
            return len(json.dumps(obj.__name__, ensure_ascii=True))
        if isinstance(obj, Mapping):
            return 2 + sum(
                2
                + _estimate_dspy_payload_chars(
                    k, _depth=_depth + 1, _active=_active, _visited=_visited
                )
                + _estimate_dspy_payload_chars(
                    v, _depth=_depth + 1, _active=_active, _visited=_visited
                )
                for k, v in obj.items()
            )
        if isinstance(obj, (list, tuple, set, frozenset)):
            return 2 + sum(
                1
                + _estimate_dspy_payload_chars(
                    item, _depth=_depth + 1, _active=_active, _visited=_visited
                )
                for item in obj
            )
        if callable(obj):
            total = 0
            fn_name = getattr(obj, "__name__", None)
            if isinstance(fn_name, str):
                total += len(fn_name)
            doc = _py_inspect.getdoc(obj)
            if doc:
                total += len(doc)
            with contextlib.suppress(TypeError, ValueError):
                total += len(str(_py_inspect.signature(obj)))
            if not _py_inspect.isroutine(obj) and hasattr(obj, "__dict__"):
                for k, v in vars(obj).items():
                    if not k.startswith("_") and not (
                        _py_inspect.ismethod(v) and getattr(v, "__self__", None) is obj
                    ):
                        total += _estimate_dspy_payload_chars(
                            v, _depth=_depth + 1, _active=_active, _visited=_visited
                        )
            return total
        if dataclasses.is_dataclass(obj):
            return 2 + sum(
                len(json.dumps(f.name, ensure_ascii=True))
                + 2
                + _estimate_dspy_payload_chars(
                    getattr(obj, f.name, None),
                    _depth=_depth + 1,
                    _active=_active,
                    _visited=_visited,
                )
                for f in dataclasses.fields(obj)
            )
        model_dump = getattr(obj, "model_dump", None)
        if callable(model_dump):
            try:
                dumped = model_dump()
            except Exception:
                dumped = None
            if dumped is not None:
                return _estimate_dspy_payload_chars(
                    dumped, _depth=_depth + 1, _active=_active, _visited=_visited
                )
        total = 0
        if hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                if not k.startswith("_") and not (
                    _py_inspect.ismethod(v) and getattr(v, "__self__", None) is obj
                ):
                    total += _estimate_dspy_payload_chars(
                        v, _depth=_depth + 1, _active=_active, _visited=_visited
                    )
        elif hasattr(type(obj), "__slots__"):
            slots = type(obj).__slots__
            slot_names = (slots,) if isinstance(slots, str) else slots
            for slot in slot_names:
                if isinstance(slot, str) and not slot.startswith("_"):
                    val = getattr(obj, slot, None)
                    if not (_py_inspect.ismethod(val) and getattr(val, "__self__", None) is obj):
                        total += _estimate_dspy_payload_chars(
                            val, _depth=_depth + 1, _active=_active, _visited=_visited
                        )
        return total
    finally:
        _active.discard(obj_id)


_RECEIPT_CACHE_TTL_RANK_MINUTES: Mapping[str, int] = MappingProxyType(
    {"none": 0, "5m": 5, "1h": 60}
)
_REQUESTED_CACHE_TTL_RANK_MINUTES: Mapping[str, int] = MappingProxyType(
    {
        "": 0,
        "off": 0,
        "none": 0,
        "short": 5,
        "5m": 5,
        "in_memory": 5,
        "1h": 60,
        "long": 1440,
        "24h": 1440,
    }
)


_CACHE_TTL_FIELD_NAMES: frozenset[str] = frozenset(
    {"retention", "ttl", "cache_ttl", "prompt_cache_retention"}
)
_CACHE_MODE_FIELD_NAMES: frozenset[str] = frozenset({"mode", "type"})
_CACHE_NESTED_FIELD_NAMES: frozenset[str] = frozenset({"cache_control", "prompt_cache", "cache"})
_CACHE_BENIGN_META_KEYS: frozenset[str] = frozenset(
    {"key", "prefix_until_index", "prefix", "resource"}
)
_CACHE_ALLOWED_MAPPING_KEYS: frozenset[str] = (
    _CACHE_TTL_FIELD_NAMES
    | _CACHE_MODE_FIELD_NAMES
    | _CACHE_NESTED_FIELD_NAMES
    | _CACHE_BENIGN_META_KEYS
)
_CACHE_ACTIVE_MODES: frozenset[str] = frozenset({"auto", "on", "ephemeral", "enabled"})
_CACHE_INACTIVE_MODES: frozenset[str] = frozenset({"", "off", "none", "disabled"})
_MAX_CACHE_TTL_RECURSION_DEPTH = 32


def _resolve_requested_cache_ttl_rank(raw_ttl: Any, *, context: str) -> int:
    """Resolve a requested cache TTL/retention token to minutes, failing closed on unknown."""
    if not isinstance(raw_ttl, str):
        raise PermissionError(
            f"Unsupported non-string cache TTL/retention {raw_ttl!r} in {context} (fail-closed)"
        )
    norm = raw_ttl.strip().lower()
    if norm not in _REQUESTED_CACHE_TTL_RANK_MINUTES:
        raise PermissionError(
            f"Unknown cache TTL/retention {raw_ttl!r} in {context} cannot be priced (fail-closed)"
        )
    return _REQUESTED_CACHE_TTL_RANK_MINUTES[norm]


def _resolve_cache_mode_rank(raw_mode: Any, *, field_name: str, context: str) -> int:
    if raw_mode is None:
        return 0
    if not isinstance(raw_mode, str):
        raise PermissionError(
            f"Unsupported non-string cache {field_name}={raw_mode!r} in {context} (fail-closed)"
        )
    norm = raw_mode.strip().lower()
    if norm in _CACHE_INACTIVE_MODES:
        return 0
    if norm in _CACHE_ACTIVE_MODES:
        return 5
    raise PermissionError(
        f"Unknown cache {field_name}={raw_mode!r} in {context} cannot be priced (fail-closed)"
    )


def _extract_dspy_cache_ttl_rank(
    obj: Any,
    *,
    context: str,
    _depth: int = 0,
    _active: set[int] | None = None,
) -> int:
    """Recursive fail-closed cache-TTL rank extractor with zero silent `5m` fallback."""
    if _depth > _MAX_CACHE_TTL_RECURSION_DEPTH:
        raise PermissionError(
            f"Cache option nesting exceeds fail-closed depth limit "
            f"({_MAX_CACHE_TTL_RECURSION_DEPTH}) in {context}"
        )
    if obj is None:
        return 0
    if isinstance(obj, str):
        norm = obj.strip().lower()
        if norm in {"", "off", "none"}:
            return 0
        return _resolve_requested_cache_ttl_rank(obj, context=context)
    if isinstance(obj, (bool, int, float, bytes, bytearray)):
        raise PermissionError(f"Unsupported scalar cache option {context}={obj!r} (fail-closed)")
    if _active is None:
        _active = set()
    obj_id = id(obj)
    if obj_id in _active:
        raise PermissionError(f"Cyclic cache option object in {context} (fail-closed)")
    _active.add(obj_id)
    try:
        if isinstance(obj, (list, tuple, set, frozenset)):
            if not obj:
                return 0
            return max(
                _extract_dspy_cache_ttl_rank(
                    item,
                    context=f"{context}[{idx}]",
                    _depth=_depth + 1,
                    _active=_active,
                )
                for idx, item in enumerate(obj)
            )
        if isinstance(obj, Mapping):
            if not obj:
                return 0
            ranks: list[int] = []
            for key, val in obj.items():
                if not isinstance(key, str) or key not in _CACHE_ALLOWED_MAPPING_KEYS:
                    raise PermissionError(
                        f"Unrecognized cache config key {key!r} in {context} (fail-closed)"
                    )
                if key in _CACHE_TTL_FIELD_NAMES:
                    if val is None:
                        continue
                    if isinstance(val, (Mapping, list, tuple, set, frozenset)):
                        ranks.append(
                            _extract_dspy_cache_ttl_rank(
                                val,
                                context=f"{context}[{key!r}]",
                                _depth=_depth + 1,
                                _active=_active,
                            )
                        )
                    else:
                        ranks.append(
                            _resolve_requested_cache_ttl_rank(val, context=f"{context}[{key!r}]")
                        )
                elif key in _CACHE_MODE_FIELD_NAMES:
                    if val is not None:
                        ranks.append(
                            _resolve_cache_mode_rank(
                                val, field_name=key, context=f"{context}[{key!r}]"
                            )
                        )
                elif key in _CACHE_NESTED_FIELD_NAMES:
                    if val is not None:
                        ranks.append(
                            _extract_dspy_cache_ttl_rank(
                                val,
                                context=f"{context}[{key!r}]",
                                _depth=_depth + 1,
                                _active=_active,
                            )
                        )
                elif (
                    key in _CACHE_BENIGN_META_KEYS
                    and val is not None
                    and not isinstance(val, (str, int, bool))
                ):
                    raise PermissionError(
                        f"Unsupported nested value for cache metadata key {key!r} "
                        f"({type(val)!r}) in {context} (fail-closed)"
                    )
            if not ranks:
                raise PermissionError(
                    f"Ambiguous non-empty cache mapping {obj!r} without explicit mode/ttl "
                    f"in {context} (fail-closed)"
                )
            return max(ranks)
        from dspy._vendor.lm15.types import CacheConfig

        if isinstance(obj, CacheConfig):
            cfg_ranks: list[int] = []
            if obj.mode is not None:
                cfg_ranks.append(
                    _resolve_cache_mode_rank(obj.mode, field_name="mode", context=f"{context}.mode")
                )
            for field_name in _CACHE_TTL_FIELD_NAMES:
                fval = getattr(obj, field_name, None)
                if fval is not None:
                    cfg_ranks.append(
                        _resolve_requested_cache_ttl_rank(fval, context=f"{context}.{field_name}")
                    )
            return max(cfg_ranks) if cfg_ranks else 0
        raise PermissionError(
            f"Unsupported opaque cache object type {type(obj)!r} in {context} (fail-closed)"
        )
    finally:
        _active.discard(obj_id)


def _assert_dspy_cache_ttl_allowed(cache_obj: Any, *, receipt_ttl: str, context: str) -> None:
    """Fail closed if ANY field/element in prompt_cache / CacheConfig / cache_control exceeds TTL.

    Numeric rank lattice: `"none" -> 0`, `"5m" -> 5`, `"1h" -> 60`, `"24h"/"long" -> 1440`.
    Recursively inspects sequences, nested mappings, and `CacheConfig` objects with zero silent
    `5m` fallback and fail-closed rejection on unknown keys/values/types.
    """
    if cache_obj is None:
        return
    receipt_rank = _RECEIPT_CACHE_TTL_RANK_MINUTES.get(receipt_ttl)
    if receipt_rank is None:
        raise PermissionError(
            f"Unrecognized receipt cache_write_ttl={receipt_ttl!r} in {context} (fail-closed)"
        )
    max_rank = _extract_dspy_cache_ttl_rank(cache_obj, context=context)
    if max_rank > receipt_rank:
        raise PermissionError(
            f"{context}={cache_obj!r} (max_rank={max_rank}m) exceeds receipt "
            f"cache_write_ttl={receipt_ttl!r} (rank={receipt_rank}m) pricing coverage "
            "(fail-closed)"
        )


def _collect_nested_mappings(
    obj: Any, *, _depth: int = 0, _seen: set[int] | None = None
) -> list[Mapping[str, Any]]:
    """Collect all nested mappings inside extra_body / Request.config.extensions (fail-closed)."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, bytearray, type)):
        return []
    if _depth > 16:
        raise ValueError("DSPy extra_body/extensions nesting depth exceeds fail-closed limit (16)")
    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        return []
    _seen.add(obj_id)
    found: list[Mapping[str, Any]] = []
    if isinstance(obj, Mapping):
        found.append(obj)
        for v in obj.values():
            found.extend(_collect_nested_mappings(v, _depth=_depth + 1, _seen=_seen))
        return found
    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            found.extend(_collect_nested_mappings(item, _depth=_depth + 1, _seen=_seen))
        return found
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            found.extend(
                _collect_nested_mappings(getattr(obj, f.name, None), _depth=_depth + 1, _seen=_seen)
            )
        return found
    if hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            if not k.startswith("_") and not callable(v):
                found.extend(_collect_nested_mappings(v, _depth=_depth + 1, _seen=_seen))
    return found


def _validate_dspy_extra_or_extensions(
    obj: Any, *, context: str, fable_model: str, receipt_ttl: str = "none"
) -> list[int]:
    """Fail-closed inspection of DSPy `extra_body` or `Request.config.extensions`."""
    tok_candidates: list[int] = []
    for mapping in _collect_nested_mappings(obj):
        for bad_key in _FORBIDDEN_DSPY_SMUGGLING_KEYS:
            if bad_key in mapping:
                raise PermissionError(
                    f"Paid-API Fable smuggling key {bad_key!r} inside {context} is forbidden "
                    "(fail-closed)"
                )
        for cache_key in ("prompt_cache", "cache_control", "prompt_cache_retention"):
            if cache_key in mapping:
                _assert_dspy_cache_ttl_allowed(
                    mapping[cache_key],
                    receipt_ttl=receipt_ttl,
                    context=f"{context}[{cache_key!r}]",
                )
        for mult_key in ("n", "num_generations", "num_choices"):
            if mult_key in mapping:
                val = mapping[mult_key]
                if isinstance(val, bool) or not isinstance(val, int) or val != 1:
                    raise PermissionError(
                        f"Paid-API Fable multi-choice dispatch ({context}[{mult_key!r}]={val!r}) "
                        "is forbidden (fail-closed; only 1 choice permitted)"
                    )
        for tok_key in ("max_tokens", "max_completion_tokens"):
            if tok_key in mapping:
                tok_val = mapping[tok_key]
                if tok_val is None:
                    raise ValueError(
                        f"Cannot clear {context}[{tok_key!r}]=None on guarded paid-Fable LM "
                        "(fail-closed)"
                    )
                tok_candidates.append(
                    validate_paid_api_fable_output_tokens(tok_val, fable_model=fable_model)
                )
    return tok_candidates


class _BudgetGuardedFableLM(dspy.LM):
    """Fail-closed dspy.LM subclass enforcing cumulative per-call & daily paid-Fable caps."""

    def __init__(
        self,
        *args: Any,
        fable_budget_guard: PaidApiFableRuntimeBudgetGuard,
        **kwargs: Any,
    ) -> None:
        self.fable_budget_guard = fable_budget_guard
        super().__init__(*args, **kwargs)

    def _reserve_from_call(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        from dspy._vendor.lm15.types import Request

        fable_model = self.fable_budget_guard.fable_model
        receipt_ttl = self.fable_budget_guard.cache_write_ttl
        if "model" in kwargs and kwargs["model"] != self.model:
            raise PermissionError(
                f"Overriding model={kwargs['model']!r} on guarded paid-Fable LM is forbidden "
                "(fail-closed)"
            )

        _assert_dspy_cache_ttl_allowed(
            getattr(self, "prompt_cache", None),
            receipt_ttl=receipt_ttl,
            context="lm.prompt_cache",
        )
        for src_name, src in (("self.kwargs", self.kwargs), ("kwargs", kwargs)):
            for cache_key in ("prompt_cache", "cache_control", "prompt_cache_retention"):
                if cache_key in src:
                    _assert_dspy_cache_ttl_allowed(
                        src[cache_key],
                        receipt_ttl=receipt_ttl,
                        context=f"{src_name}[{cache_key!r}]",
                    )

        token_candidates: list[int] = [self.fable_budget_guard.default_max_output_tokens]
        for eb_owner, eb_val in (
            ("self.kwargs.extra_body", self.kwargs.get("extra_body")),
            ("extra_body", kwargs.get("extra_body")),
        ):
            if eb_val is not None:
                if not isinstance(eb_val, Mapping):
                    raise ValueError(
                        f"{eb_owner} must be a Mapping or None on guarded Fable LM, "
                        f"got {type(eb_val)!r}"
                    )
                token_candidates.extend(
                    _validate_dspy_extra_or_extensions(
                        eb_val,
                        context=eb_owner,
                        fable_model=fable_model,
                        receipt_ttl=receipt_ttl,
                    )
                )

        typed_requests: list[Any] = []
        for arg in args:
            if isinstance(arg, Request) and arg not in typed_requests:
                typed_requests.append(arg)
        for req_key in ("request", "prompt"):
            req_val = kwargs.get(req_key)
            if isinstance(req_val, Request) and req_val not in typed_requests:
                typed_requests.append(req_val)

        for req_obj in typed_requests:
            if req_obj.model != self.model:
                raise PermissionError(
                    f"Typed Request.model={req_obj.model!r} does not match guarded LM "
                    f"model={self.model!r} (fail-closed)"
                )
            req_ext = getattr(req_obj.config, "extensions", None)
            if req_ext is not None:
                token_candidates.extend(
                    _validate_dspy_extra_or_extensions(
                        req_ext,
                        context="Request.config.extensions",
                        fable_model=fable_model,
                        receipt_ttl=receipt_ttl,
                    )
                )
            _assert_dspy_cache_ttl_allowed(
                getattr(req_obj.config, "cache", None),
                receipt_ttl=receipt_ttl,
                context="Typed Request.config.cache",
            )

        for src in (self.kwargs, kwargs):
            for mult_key in ("n", "num_generations", "num_choices"):
                if mult_key in src:
                    val = src[mult_key]
                    if isinstance(val, bool) or not isinstance(val, int) or val != 1:
                        raise PermissionError(
                            f"Paid-API Fable multi-choice dispatch ({mult_key}={val!r}) is "
                            "forbidden (fail-closed; only 1 choice permitted)"
                        )
            for tok_key in ("max_tokens", "max_completion_tokens"):
                if tok_key in src:
                    tok_val = src[tok_key]
                    if tok_val is None:
                        raise ValueError(
                            f"Cannot clear {tok_key}=None on guarded paid-Fable LM (fail-closed)"
                        )
                    if isinstance(tok_val, bool) or not isinstance(tok_val, int):
                        raise ValueError(
                            f"{tok_key} must be an int on guarded paid-Fable LM, got {tok_val!r}"
                        )
                    token_candidates.append(
                        validate_paid_api_fable_output_tokens(tok_val, fable_model=fable_model)
                    )

        for req_obj in typed_requests:
            req_max = req_obj.config.max_tokens
            if req_max is None:
                raise ValueError(
                    "Typed Request.config.max_tokens cannot be None on guarded paid-Fable LM "
                    "(fail-closed)"
                )
            token_candidates.append(
                validate_paid_api_fable_output_tokens(req_max, fable_model=fable_model)
            )

        effective_max_tokens = max(token_candidates)
        payload_self_kwargs = {
            k: v for k, v in self.kwargs.items() if k not in _DSPY_NON_PAYLOAD_KWARGS
        }
        payload_call_kwargs = {k: v for k, v in kwargs.items() if k not in _DSPY_NON_PAYLOAD_KWARGS}
        visited = [0]
        chars = 0
        if payload_self_kwargs:
            chars += _estimate_dspy_payload_chars(payload_self_kwargs, _visited=visited)
        if args:
            chars += _estimate_dspy_payload_chars(args, _visited=visited)
        if payload_call_kwargs:
            chars += _estimate_dspy_payload_chars(payload_call_kwargs, _visited=visited)
        est_input_tokens = 0 if chars <= 0 else (chars + 2) // 3

        self.fable_budget_guard.reserve_call(
            max_output_tokens=effective_max_tokens,
            estimated_input_tokens=est_input_tokens,
            num_choices=1,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._reserve_from_call(args, kwargs)
        return super().__call__(*args, **kwargs)

    async def acall(self, *args: Any, **kwargs: Any) -> Any:
        self._reserve_from_call(args, kwargs)
        return await super().acall(*args, **kwargs)

    def copy(self, **kwargs: Any) -> Any:
        _protected = frozenset(
            {
                "fable_budget_guard",
                "kwargs",
                "model",
                "engine",
                "async_engine",
                "api_base",
                "api_key",
                "model_type",
                "prompt_cache",
            }
        )
        receipt_ttl = self.fable_budget_guard.cache_write_ttl
        for key, val in kwargs.items():
            if not isinstance(key, str) or key.startswith("_") or key in _protected:
                raise PermissionError(
                    f"Cannot override protected attribute {key!r} via dspy.LM.copy() (fail-closed)"
                )
            if key in {"cache_control", "prompt_cache_retention"}:
                _assert_dspy_cache_ttl_allowed(val, receipt_ttl=receipt_ttl, context=f"copy({key})")
            if key in {"max_tokens", "max_completion_tokens"}:
                if val is None:
                    raise ValueError(
                        f"Cannot clear {key}=None via dspy.LM.copy() on guarded paid-Fable LM"
                    )
                validate_paid_api_fable_output_tokens(
                    val, fable_model=self.fable_budget_guard.fable_model
                )
            if key in {"n", "num_generations", "num_choices"} and (
                isinstance(val, bool) or not isinstance(val, int) or val != 1
            ):
                raise PermissionError(
                    f"Paid-API Fable multi-choice dispatch ({key}={val!r}) is forbidden "
                    "(fail-closed)"
                )
            if key == "extra_body" and val is not None:
                if not isinstance(val, Mapping):
                    raise ValueError(
                        "extra_body must be a Mapping or None on guarded Fable LM, "
                        f"got {type(val)!r}"
                    )
                _validate_dspy_extra_or_extensions(
                    val,
                    context="extra_body",
                    fable_model=self.fable_budget_guard.fable_model,
                    receipt_ttl=receipt_ttl,
                )
        copied = super().copy(**kwargs)
        if type(copied) is not _BudgetGuardedFableLM or (
            getattr(copied, "fable_budget_guard", None) is not self.fable_budget_guard
        ):
            raise PermissionError("Guarded paid-Fable LM copy integrity violation (fail-closed)")
        return copied


_GOOGLE_TOK_KEYS = ("max_tokens", "max_completion_tokens", "maxOutputTokens")
_GOOGLE_MULT_KEYS = ("n", "num_generations", "num_choices")
_PROTECTED_GOOGLE_COPY_ATTRS = frozenset(
    {
        "google_budget_guard",
        "kwargs",
        "model",
        "engine",
        "async_engine",
        "api_base",
        "api_key",
        "model_type",
        "prompt_cache",
    }
)


def _validate_google_dspy_output_tokens(
    raw_tokens: Any, *, canonical_model: str, strict_review: bool = False
) -> int:
    if raw_tokens is None or isinstance(raw_tokens, bool) or not isinstance(raw_tokens, int):
        raise ValueError(f"Google DSPy max_tokens=None or non-int rejected: {raw_tokens!r}")
    if canonical_model == CANONICAL_CARBON_MODEL:
        return validate_gemini_carbon_output_tokens(raw_tokens, enforce_8192_floor=strict_review)
    if not (GEMINI4_MIN_MAX_OUTPUT_TOKENS <= raw_tokens <= GEMINI4_MAX_OUTPUT_TOKENS_LIMIT):
        raise ValueError(
            f"Gemini-4 {canonical_model!r} max_output_tokens={raw_tokens} out of bounds"
        )
    return raw_tokens


def _scan_google_overrides(
    obj: Any, *, ctx_name: str, model: str, strict: bool = False, nested: bool = False
) -> list[int]:
    maps = _collect_nested_mappings(obj) if nested else ([obj] if isinstance(obj, Mapping) else [])
    caps: list[int] = []
    for mp in maps:
        if nested:
            for bad in _FORBIDDEN_DSPY_SMUGGLING_KEYS:
                if bad in mp:
                    raise PermissionError(
                        f"Forbidden Google DSPy smuggling key {bad!r} in {ctx_name}"
                    )
        for mk in _GOOGLE_MULT_KEYS:
            if mk in mp and (
                isinstance(mp[mk], bool) or not isinstance(mp[mk], int) or mp[mk] != 1
            ):
                raise PermissionError(
                    f"Google DSPy multi-choice ({ctx_name}[{mk!r}]={mp[mk]!r}) forbidden"
                )
        for tk in _GOOGLE_TOK_KEYS:
            if tk in mp:
                caps.append(
                    _validate_google_dspy_output_tokens(
                        mp[tk], canonical_model=model, strict_review=strict
                    )
                )
    return caps


class _GoogleRuntimeBudgetGuard:
    """Thread-safe pre-call worst-case reservation & post-call settlement guard for Google DSPy."""

    def __init__(
        self,
        *,
        canonical_model: str,
        daily_budget_usd: Decimal,
        per_call_budget_usd: Decimal | None,
        prior_daily_spend_usd: Decimal,
        default_max_output_tokens: int,
        strict_review: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self.canonical_model = canonical_model
        self.daily_budget_usd = _validate_required_daily_budget_usd(daily_budget_usd)
        if per_call_budget_usd is not None and (
            isinstance(per_call_budget_usd, bool)
            or not isinstance(per_call_budget_usd, Decimal)
            or not per_call_budget_usd.is_finite()
            or per_call_budget_usd <= Decimal("0")
        ):
            raise ValueError(f"Invalid per_call_budget_usd: {per_call_budget_usd!r}")
        if (
            isinstance(prior_daily_spend_usd, bool)
            or not isinstance(prior_daily_spend_usd, Decimal)
            or not prior_daily_spend_usd.is_finite()
            or prior_daily_spend_usd < Decimal("0")
        ):
            raise ValueError(f"Invalid prior_daily_spend_usd: {prior_daily_spend_usd!r}")
        self.per_call_budget_usd = per_call_budget_usd
        self.default_max_output_tokens = _validate_google_dspy_output_tokens(
            default_max_output_tokens, canonical_model=canonical_model, strict_review=strict_review
        )
        self.strict_review = strict_review
        self._settled = prior_daily_spend_usd
        self._inflight = Decimal("0")
        self._inflight_calls = 0
        self._overlap_epoch = 0
        self._claimed_entries: set[str] = set()

    @property
    def settled_spend_usd(self) -> Decimal:
        with self._lock:
            return self._settled

    def reserve_ticket(
        self, *, input_bound_bytes: int, max_output_tokens: int
    ) -> tuple[Decimal, int]:
        eff_out = max(
            self.default_max_output_tokens,
            _validate_google_dspy_output_tokens(
                max_output_tokens,
                canonical_model=self.canonical_model,
                strict_review=self.strict_review,
            ),
        )
        wc = project_google_worst_case_usd(
            model=self.canonical_model,
            input_bound_bytes=max(1, int(input_bound_bytes)),
            max_output_tokens=eff_out,
        )
        if self.per_call_budget_usd is not None and wc > self.per_call_budget_usd:
            raise DailyBudgetExceededError(
                f"Google pre-call USD {wc} > per_call_budget_usd={self.per_call_budget_usd}"
            )
        with self._lock, localcontext() as ctx:
            ctx.prec, ctx.rounding = 50, ROUND_CEILING
            proj = self._settled + self._inflight + wc
            if proj > self.daily_budget_usd:
                raise DailyBudgetExceededError(
                    f"Google pre-call worst-case reservation rejected: "
                    f"{proj} > {self.daily_budget_usd}"
                )
            if self._inflight_calls > 0:
                self._overlap_epoch += 1
            start_epoch = self._overlap_epoch
            self._inflight_calls += 1
            self._inflight = self._inflight + wc
        return wc, start_epoch

    def reserve_call(self, *, input_bound_bytes: int, max_output_tokens: int) -> Decimal:
        wc, _ = self.reserve_ticket(
            input_bound_bytes=input_bound_bytes, max_output_tokens=max_output_tokens
        )
        return wc

    def settle_call(
        self,
        *,
        reserved_usd: Decimal,
        measured_cost_usd: Decimal | None,
        start_epoch: int | None = None,
        entry_key: str | None = None,
        raise_on_cap: bool = True,
    ) -> Decimal:
        with self._lock, localcontext() as ctx:
            ctx.prec, ctx.rounding = 50, ROUND_CEILING
            unambiguous = (
                start_epoch is not None
                and entry_key is not None
                and self._inflight_calls == 1
                and self._overlap_epoch == start_epoch
                and entry_key not in self._claimed_entries
            )
            stl = (
                measured_cost_usd
                if (
                    unambiguous
                    and measured_cost_usd is not None
                    and measured_cost_usd.is_finite()
                    and measured_cost_usd >= Decimal("0")
                )
                else reserved_usd
            )
            if unambiguous and entry_key is not None:
                self._claimed_entries.add(entry_key)
            self._inflight_calls = max(0, self._inflight_calls - 1)
            rem = self._inflight - reserved_usd
            self._inflight = rem if rem > Decimal("0") else Decimal("0")
            self._settled = self._settled + stl
            tot = self._settled + self._inflight
        if raise_on_cap:
            if self.per_call_budget_usd is not None and stl > self.per_call_budget_usd:
                raise DailyBudgetExceededError(
                    f"Google settled USD {stl} > per_call_budget_usd={self.per_call_budget_usd}"
                )
            if tot > self.daily_budget_usd:
                raise DailyBudgetExceededError(
                    f"Google spend USD {tot} > daily_budget_usd={self.daily_budget_usd}"
                )
        return stl


def _coerce_bounded_positive_token_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if 0 < raw <= 100_000_000 else None
    if isinstance(raw, str) and raw.isdigit() and len(raw) <= 9:
        val = int(raw)
        return val if val > 0 else None
    return None


class _BudgetGuardedGoogleOmniRouteLM(dspy.LM):
    """Fail-closed dspy.LM subclass enforcing pre-call Google worst-case USD reservations."""

    def __init__(
        self, *args: Any, google_budget_guard: _GoogleRuntimeBudgetGuard, **kwargs: Any
    ) -> None:
        self.google_budget_guard = google_budget_guard
        super().__init__(*args, **kwargs)

    def _reserve_from_call(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Decimal, int]:
        from dspy._vendor.lm15.types import Request

        g = self.google_budget_guard
        if "model" in kwargs and kwargs["model"] != self.model:
            raise PermissionError(f"Overriding model={kwargs['model']!r} on guarded Google LM")
        caps = [g.default_max_output_tokens]
        for lbl, eb in (
            ("self.extra_body", self.kwargs.get("extra_body")),
            ("extra_body", kwargs.get("extra_body")),
        ):
            if eb is not None:
                if not isinstance(eb, Mapping):
                    raise ValueError(f"{lbl} must be Mapping or None, got {type(eb)!r}")
                caps.extend(
                    _scan_google_overrides(
                        eb,
                        ctx_name=lbl,
                        model=g.canonical_model,
                        strict=g.strict_review,
                        nested=True,
                    )
                )
        for req in (
            a
            for a in (*args, kwargs.get("request"), kwargs.get("prompt"))
            if isinstance(a, Request)
        ):
            if req.model != self.model:
                raise PermissionError(f"Typed Request.model={req.model!r} != {self.model!r}")
            ext = getattr(req.config, "extensions", None)
            if ext is not None:
                caps.extend(
                    _scan_google_overrides(
                        ext,
                        ctx_name="extensions",
                        model=g.canonical_model,
                        strict=g.strict_review,
                        nested=True,
                    )
                )
            caps.append(
                _validate_google_dspy_output_tokens(
                    req.config.max_tokens,
                    canonical_model=g.canonical_model,
                    strict_review=g.strict_review,
                )
            )
        for lbl, src in (("self.kwargs", self.kwargs), ("kwargs", kwargs)):
            caps.extend(
                _scan_google_overrides(
                    src, ctx_name=lbl, model=g.canonical_model, strict=g.strict_review, nested=False
                )
            )
        vis = [0]
        ps = {k: v for k, v in self.kwargs.items() if k not in _DSPY_NON_PAYLOAD_KWARGS}
        pc = {k: v for k, v in kwargs.items() if k not in _DSPY_NON_PAYLOAD_KWARGS}
        bound = (
            (_estimate_dspy_payload_chars(ps, _visited=vis) if ps else 0)
            + (_estimate_dspy_payload_chars(args, _visited=vis) if args else 0)
            + (_estimate_dspy_payload_chars(pc, _visited=vis) if pc else 0)
        )
        return g.reserve_ticket(input_bound_bytes=max(1, bound), max_output_tokens=max(caps))

    def _settle_from_history(self, reserved: Decimal, start_epoch: int, prev_len: int) -> None:
        measured: Decimal | None = None
        entry_key: str | None = None
        try:
            hist = getattr(self, "history", None)
            if (
                isinstance(hist, list)
                and len(hist) == prev_len + 1
                and isinstance(hist[-1], Mapping)
            ):
                entry = hist[-1]
                raw_uuid = entry.get("uuid")
                entry_key = (
                    f"uuid:{raw_uuid}"
                    if isinstance(raw_uuid, str) and raw_uuid.strip()
                    else f"obj:{id(entry)}"
                )
                u = entry.get("usage")
                if isinstance(u, Mapping):
                    ri = (
                        u["input_tokens"]
                        if u.get("input_tokens") is not None
                        else u.get("prompt_tokens")
                    )
                    ro = (
                        u["output_tokens"]
                        if u.get("output_tokens") is not None
                        else u.get("completion_tokens")
                    )
                    it = _coerce_bounded_positive_token_int(ri)
                    ot = _coerce_bounded_positive_token_int(ro)
                    if it is not None and ot is not None:
                        gu: dict[str, Any] = {"input_tokens": it, "output_tokens": ot}
                        det = u.get("input_tokens_details") or u.get("prompt_tokens_details")
                        if isinstance(det, Mapping) and det.get("cached_tokens") is not None:
                            ct = _coerce_bounded_positive_token_int(det["cached_tokens"])
                            if det["cached_tokens"] == 0 and not isinstance(
                                det["cached_tokens"], bool
                            ):
                                gu["input_tokens_details"] = {"cached_tokens": 0}
                            elif ct is not None:
                                gu["input_tokens_details"] = {"cached_tokens": ct}
                        with localcontext() as ctx:
                            ctx.prec, ctx.rounding = 50, ROUND_CEILING
                            measured = compute_prompt_cache_telemetry(
                                gu,
                                provider="google",
                                model=self.google_budget_guard.canonical_model,
                                is_batch=False,
                                cache_ttl=GOOGLE_IMPLICIT_CACHE,
                                is_warmup=True,
                                daily_budget_usd=None,
                            ).estimated_total_cost_usd
        except Exception:
            measured = None
            entry_key = None
        self.google_budget_guard.settle_call(
            reserved_usd=reserved,
            measured_cost_usd=measured,
            start_epoch=start_epoch,
            entry_key=entry_key,
            raise_on_cap=True,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        reserved, start_epoch = self._reserve_from_call(args, kwargs)
        hist = getattr(self, "history", None)
        prev_len = len(hist) if isinstance(hist, list) else 0
        try:
            res = super().__call__(*args, **kwargs)
        except BaseException:
            self.google_budget_guard.settle_call(
                reserved_usd=reserved, measured_cost_usd=None, raise_on_cap=False
            )
            raise
        self._settle_from_history(reserved, start_epoch, prev_len)
        return res

    async def acall(self, *args: Any, **kwargs: Any) -> Any:
        reserved, start_epoch = self._reserve_from_call(args, kwargs)
        hist = getattr(self, "history", None)
        prev_len = len(hist) if isinstance(hist, list) else 0
        try:
            res = await super().acall(*args, **kwargs)
        except BaseException:
            self.google_budget_guard.settle_call(
                reserved_usd=reserved, measured_cost_usd=None, raise_on_cap=False
            )
            raise
        self._settle_from_history(reserved, start_epoch, prev_len)
        return res

    def copy(self, **kwargs: Any) -> Any:
        g = self.google_budget_guard
        for k, v in kwargs.items():
            if not isinstance(k, str) or k.startswith("_") or k in _PROTECTED_GOOGLE_COPY_ATTRS:
                raise PermissionError(f"Cannot override protected attribute {k!r} via copy()")
            if k == "extra_body" and v is not None:
                if not isinstance(v, Mapping):
                    raise ValueError(f"extra_body must be Mapping or None, got {type(v)!r}")
                _scan_google_overrides(
                    v,
                    ctx_name="extra_body",
                    model=g.canonical_model,
                    strict=g.strict_review,
                    nested=True,
                )
        _scan_google_overrides(
            kwargs, ctx_name="copy", model=g.canonical_model, strict=g.strict_review, nested=False
        )
        cp = super().copy(**kwargs)
        if (
            type(cp) is not _BudgetGuardedGoogleOmniRouteLM
            or getattr(cp, "google_budget_guard", None) is not g
        ):
            raise PermissionError("Guarded Google DSPy LM copy integrity violation (fail-closed)")
        return cp


def _resolve_dspy_transport_plan_with_receipt(
    *,
    model: str = DEFAULT_DIRECT_MODEL,
    api_base: str | None = None,
    api_key: str | None = None,
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    transport: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    credits_only_fail_closed: bool = True,
    allow_paid_api_fable: bool = False,
    tier_s_review: bool = False,
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], PaidApiFableGuardReceipt | None]:
    """Validate and resolve a zero-litellm DSPy 3.5.0 transport plan plus optional Fable receipt."""
    _assert_credits_only_fail_closed(credits_only_fail_closed)
    resolved_reasoning_effort = _validate_optional_dspy_reasoning_effort(reasoning_effort)
    validated_daily_budget = _validate_required_daily_budget_usd(daily_budget_usd)
    if per_call_budget_usd is not None:
        if isinstance(per_call_budget_usd, bool) or not isinstance(per_call_budget_usd, Decimal):
            raise ValueError(
                f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
            )
        if not per_call_budget_usd.is_finite():
            raise ValueError(
                f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
            )
        if per_call_budget_usd <= Decimal("0") or per_call_budget_usd > validated_daily_budget:
            raise DailyBudgetExceededError(
                f"per_call_budget_usd={per_call_budget_usd} must be in "
                f"(0, {validated_daily_budget}]"
            )

    source = os.environ if env is None else env
    raw_mode = (
        transport if transport is not None else source.get("BANKED_API_TRANSPORT", "")
    ).strip()
    is_omniroute = raw_mode.lower() == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT

    transport_info: BankedApiTransport = resolve_banked_api_transport(
        mode=transport,
        model=model,
        base_url=api_base if is_omniroute else None,
        env=source,
    )
    provider, canonical_model, wire_model, resolved_max_tokens, fable_receipt = (
        _validate_frontier_model_and_tokens_with_receipt(
            model,
            transport_mode=transport_info.mode,
            max_tokens=max_tokens,
            allow_paid_api_fable=allow_paid_api_fable,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=validated_daily_budget,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            estimated_input_tokens=estimated_input_tokens,
            tier_s_review=tier_s_review,
        )
    )
    fable_permitted = fable_receipt is not None

    if transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        if transport_info.base_url is None:
            raise ValueError("OmniRoute transport resolved without a loopback base_url")
        v1_base_url = _normalize_omniroute_v1_base_url(transport_info.base_url)
        _, key_source = _resolve_omniroute_client_key(api_key=api_key, env=source)
        plan: dict[str, Any] = {
            "transport_mode": BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
            "provider": provider,
            "canonical_model": canonical_model,
            "wire_model": wire_model,
            "dspy_model": f"openai/{wire_model}",
            "model_type": "chat",
            "engine": "lm15",
            "api_base": v1_base_url,
            "api_key_source": key_source,
            "max_tokens": resolved_max_tokens,
            "credits_only_fail_closed": True,
            "emergency_fallback_disabled": transport_info.emergency_fallback_disabled,
            "api_key_only": transport_info.api_key_only,
            "combo_routing_permitted": transport_info.combo_routing_permitted,
            "interactive_oauth_admitted": transport_info.interactive_oauth_admitted,
            "fable_permitted": fable_permitted,
        }
        if resolved_reasoning_effort is not None:
            plan["reasoning_effort"] = resolved_reasoning_effort
        if fable_receipt is not None:
            plan["daily_budget_usd"] = str(fable_receipt.daily_budget_usd)
            plan["per_call_budget_usd"] = str(fable_receipt.per_call_budget_usd)
            plan["projected_fable_call_usd"] = str(fable_receipt.projected_call_usd)
        elif per_call_budget_usd is not None:
            plan["daily_budget_usd"] = str(validated_daily_budget)
            plan["per_call_budget_usd"] = str(per_call_budget_usd)
        return plan, fable_receipt

    if provider == "google":
        present = [name for name in FORBIDDEN_GOOGLE_KEY_ENV_VARS if name in source]
        if present:
            raise PermissionError(
                f"Refusing a paid Google DSPy run while {', '.join(present)} is set: "
                "only GEMINI_API_KEY of the funded pool may select the key (fail-closed)"
            )
        resolved_base = api_base if api_base is not None else DEFAULT_GOOGLE_API_BASE
        google_base = _validate_google_direct_endpoint(resolved_base)
        google_plan: dict[str, Any] = {
            "transport_mode": BANKED_API_TRANSPORT_DIRECT,
            "provider": provider,
            "canonical_model": canonical_model,
            "wire_model": wire_model,
            "dspy_model": wire_model,
            "model_type": "auto",
            "engine": "lm15",
            "api_base": google_base,
            "api_key_source": "explicit" if api_key is not None else "GEMINI_API_KEY",
            "max_tokens": resolved_max_tokens,
            "credits_only_fail_closed": True,
            "emergency_fallback_disabled": transport_info.emergency_fallback_disabled,
            "api_key_only": True,
            "combo_routing_permitted": False,
            "interactive_oauth_admitted": False,
            "fable_permitted": False,
        }
        if resolved_reasoning_effort is not None:
            google_plan["reasoning_effort"] = resolved_reasoning_effort
        return google_plan, None

    resolved_base = (
        api_base
        if api_base is not None
        else (DEFAULT_ANTHROPIC_API_BASE if provider == "anthropic" else DEFAULT_OPENAI_API_BASE)
    )
    endpoint = validate_provider_endpoint_url(resolved_base, provider=provider)
    direct_plan: dict[str, Any] = {
        "transport_mode": BANKED_API_TRANSPORT_DIRECT,
        "provider": provider,
        "canonical_model": canonical_model,
        "wire_model": wire_model,
        "dspy_model": model,
        "model_type": "auto",
        "engine": "lm15",
        "api_base": endpoint.v1_base_url,
        "api_key_source": (
            "explicit"
            if api_key is not None
            else ("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY")
        ),
        "max_tokens": resolved_max_tokens,
        "credits_only_fail_closed": True,
        "emergency_fallback_disabled": transport_info.emergency_fallback_disabled,
        "api_key_only": True,
        "combo_routing_permitted": False,
        "interactive_oauth_admitted": False,
        "fable_permitted": False,
    }
    if resolved_reasoning_effort is not None:
        direct_plan["reasoning_effort"] = resolved_reasoning_effort
    return direct_plan, None


def resolve_dspy_transport_plan(
    *,
    model: str = DEFAULT_DIRECT_MODEL,
    api_base: str | None = None,
    api_key: str | None = None,
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    transport: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    credits_only_fail_closed: bool = True,
    allow_paid_api_fable: bool = False,
    tier_s_review: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate and resolve a zero-litellm DSPy 3.5.0 transport plan."""
    plan, _ = _resolve_dspy_transport_plan_with_receipt(
        model=model,
        api_base=api_base,
        api_key=api_key,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        transport=transport,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=allow_paid_api_fable,
        tier_s_review=tier_s_review,
        env=env,
    )
    return plan


def build_direct_dspy_lm(
    model: str = DEFAULT_DIRECT_MODEL,
    api_base: str | None = None,
    api_key: str | None = None,
    *,
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    transport: str | None = BANKED_API_TRANSPORT_DIRECT,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    credits_only_fail_closed: bool = True,
    allow_paid_api_fable: bool = False,
    tier_s_review: bool = False,
    budget_ledger: PaidApiFableDailyLedger | None = None,
    env: Mapping[str, str] | None = None,
) -> dspy.LM:
    """Construct a native lm15 (zero-litellm) DSPy LM for direct or loopback omniroute-direct."""
    from dspy.clients.lm import _is_openai_reasoning_model

    plan, fable_receipt = _resolve_dspy_transport_plan_with_receipt(
        model=model,
        api_base=api_base,
        api_key=api_key,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        transport=transport,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=allow_paid_api_fable,
        tier_s_review=tier_s_review,
        env=env,
    )
    configure_safe_dspy_cache()
    omit_temperature = (
        plan["transport_mode"] == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
        or plan["provider"] == "google"
        or _is_openai_reasoning_model(model)
        or _is_temperature_deprecated_anthropic_model(model)
    )
    kwargs: dict[str, Any] = {
        "model": plan["dspy_model"],
        "api_base": plan["api_base"],
        "num_retries": 0,
        "engine": "lm15",
    }
    if plan["model_type"] != "auto":
        kwargs["model_type"] = plan["model_type"]
    if plan["max_tokens"] is not None:
        kwargs["max_tokens"] = plan["max_tokens"]
    if plan.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = plan["reasoning_effort"]
    if not omit_temperature:
        kwargs["temperature"] = 0.1
    if plan["transport_mode"] == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        resolved_key, _ = _resolve_omniroute_client_key(api_key=api_key, env=env)
        kwargs["api_key"] = resolved_key
    elif api_key is not None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("api_key must be non-empty when explicitly provided")
        kwargs["api_key"] = cleaned_key
    if fable_receipt is not None:
        return _BudgetGuardedFableLM(
            fable_budget_guard=PaidApiFableRuntimeBudgetGuard(
                fable_receipt, budget_ledger=budget_ledger
            ),
            **kwargs,
        )
    if (
        plan["transport_mode"] == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
        and plan["provider"] == "google"
    ):
        validated_daily = _validate_required_daily_budget_usd(daily_budget_usd)
        resolved_out = (
            plan["max_tokens"]
            if isinstance(plan["max_tokens"], int) and not isinstance(plan["max_tokens"], bool)
            else (
                GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS
                if plan["canonical_model"] == CANONICAL_CARBON_MODEL
                else GEMINI4_MIN_MAX_OUTPUT_TOKENS
            )
        )
        return _BudgetGuardedGoogleOmniRouteLM(
            google_budget_guard=_GoogleRuntimeBudgetGuard(
                canonical_model=str(plan["canonical_model"]),
                daily_budget_usd=validated_daily,
                per_call_budget_usd=per_call_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
                default_max_output_tokens=resolved_out,
                strict_review=bool(tier_s_review),
            ),
            **kwargs,
        )
    return dspy.LM(**kwargs)


def build_omniroute_dspy_lm(
    model: str = DEFAULT_OMNIROUTE_FRONTIER_MODEL,
    api_base: str | None = None,
    api_key: str | None = None,
    *,
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    credits_only_fail_closed: bool = True,
    allow_paid_api_fable: bool = False,
    tier_s_review: bool = False,
    budget_ledger: PaidApiFableDailyLedger | None = None,
    env: Mapping[str, str] | None = None,
) -> dspy.LM:
    """Construct a fail-closed loopback `omniroute-direct` DSPy 3.5.0 lm15 LM.

    Defaults `max_tokens=None` to per-model safe floors (`4096` for Hydrogen/Neon/Astra/Claude,
    `8192` for `gemini-4-carbon`) and keeps `allow_paid_api_fable=False` (0% Fable) fail-closed
    unless explicitly opted in with strict Decimal credit caps.
    """
    return build_direct_dspy_lm(
        model=model,
        api_base=api_base,
        api_key=api_key,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        transport=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=allow_paid_api_fable,
        tier_s_review=tier_s_review,
        budget_ledger=budget_ledger,
        env=env,
    )


def resolve_tier_s_dspy_review_plan(
    author: str | Iterable[str],
    *,
    reviewer_slot: Literal["primary", "secondary"] = "primary",
    allow_paid_api_fable: bool = False,
    fable_effort: FableEffortTier = "default",
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    google_preference: GoogleTierSPreference = "gemini-4-neon",
    astra_effort: AstraReviewEffort = "high",
    max_tokens: int | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    credits_only_fail_closed: bool = True,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve an opposite-family Tier-S DSPy `omniroute-direct` review plan (fail-closed)."""
    if reviewer_slot not in {"primary", "secondary"}:
        raise ValueError(f"reviewer_slot must be 'primary' or 'secondary', got {reviewer_slot!r}")
    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
    ):
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")
    # Snapshot author families ONCE so generators and stateful iterables are never re-consumed.
    author_snapshot = tuple(sorted(resolve_author_families(author)))
    policy_plan = resolve_tier_s_review_plan(
        author_snapshot,
        channel="paid_api_omniroute",
        allow_paid_api_fable=allow_paid_api_fable,
        credits_only_fail_closed=credits_only_fail_closed,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        fable_effort=fable_effort,
        google_preference=google_preference,
        astra_effort=astra_effort,
    )
    selected_spec = policy_plan.primary if reviewer_slot == "primary" else policy_plan.secondary
    if selected_spec is None:
        raise NoDisjointReviewerFamilyError(
            f"No secondary disjoint opposite-family reviewer exists for author families "
            f"{list(policy_plan.author_families)} (fail-closed)"
        )
    if max_tokens is not None and (
        selected_spec.is_fable or selected_spec.canonical_model == CANONICAL_CARBON_MODEL
    ):
        policy_plan = resolve_tier_s_review_plan(
            author_snapshot,
            channel="paid_api_omniroute",
            allow_paid_api_fable=allow_paid_api_fable,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            estimated_input_tokens=estimated_input_tokens,
            fable_effort=fable_effort,
            fable_max_output_tokens=(max_tokens if selected_spec.is_fable else None),
            google_preference=google_preference,
            carbon_max_output_tokens=(
                max_tokens if selected_spec.canonical_model == CANONICAL_CARBON_MODEL else None
            ),
            astra_effort=astra_effort,
        )
        selected_spec = policy_plan.primary if reviewer_slot == "primary" else policy_plan.secondary
        if selected_spec is None:
            raise NoDisjointReviewerFamilyError(
                f"No secondary disjoint opposite-family reviewer exists for author families "
                f"{list(policy_plan.author_families)} (fail-closed)"
            )
    effective_tokens = (
        max_tokens if max_tokens is not None else selected_spec.configured_output_tokens
    )
    resolved_reasoning_effort: str | None = (
        None
        if (selected_spec.is_fable and selected_spec.default_effort == "default")
        else selected_spec.default_effort
    )
    transport_plan = resolve_dspy_transport_plan(
        model=selected_spec.wire_model,
        api_base=api_base,
        api_key=api_key,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        transport=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
        max_tokens=effective_tokens,
        reasoning_effort=resolved_reasoning_effort,
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=selected_spec.is_fable and allow_paid_api_fable,
        tier_s_review=True,
        env=env,
    )
    return {
        "reviewer_slot": reviewer_slot,
        "selected_reviewer": selected_spec.to_dict(),
        "review_policy": policy_plan.to_dict(),
        "transport_plan": transport_plan,
    }


def build_tier_s_review_dspy_lm(
    author: str | Iterable[str],
    *,
    reviewer_slot: Literal["primary", "secondary"] = "primary",
    allow_paid_api_fable: bool = False,
    fable_effort: FableEffortTier = "default",
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    google_preference: GoogleTierSPreference = "gemini-4-neon",
    astra_effort: AstraReviewEffort = "high",
    max_tokens: int | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    credits_only_fail_closed: bool = True,
    budget_ledger: PaidApiFableDailyLedger | None = None,
    env: Mapping[str, str] | None = None,
) -> dspy.LM:
    """Build a fail-closed opposite-family Tier-S `omniroute-direct` DSPy 3.5.0 lm15 LM."""
    resolved = resolve_tier_s_dspy_review_plan(
        author,
        reviewer_slot=reviewer_slot,
        allow_paid_api_fable=allow_paid_api_fable,
        fable_effort=fable_effort,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        google_preference=google_preference,
        astra_effort=astra_effort,
        max_tokens=max_tokens,
        api_base=api_base,
        api_key=api_key,
        credits_only_fail_closed=credits_only_fail_closed,
        env=env,
    )
    selected = resolved["selected_reviewer"]
    tplan = resolved["transport_plan"]
    return build_omniroute_dspy_lm(
        model=str(selected["wire_model"]),
        api_base=api_base,
        api_key=api_key,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        max_tokens=tplan["max_tokens"],
        reasoning_effort=tplan.get("reasoning_effort"),
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=bool(tplan["fable_permitted"]),
        tier_s_review=True,
        budget_ledger=budget_ledger,
        env=env,
    )


def _strip_operational_metadata_timestamps(value: Any) -> Any:
    """Recursively strip operational doc metadata timestamp keys after holdout validation."""
    if isinstance(value, Mapping):
        return {
            k: _strip_operational_metadata_timestamps(v)
            for k, v in value.items()
            if not (
                isinstance(k, str) and k.strip().lower() in _OPERATIONAL_METADATA_TIMESTAMP_KEYS
            )
        }
    if isinstance(value, list):
        return [_strip_operational_metadata_timestamps(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_strip_operational_metadata_timestamps(v) for v in value)
    return value


def _sanitize_operational_doc_for_reflection(
    value: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, Any]:
    """Strip operational metadata timestamps while blocking 2026-10-02..2026-10-15 holdout."""
    assert_no_sealed_holdout_evidence(
        value,
        allow_postwall_live=True,
        allow_policy_cutoff_mentions=True,
        context=context,
    )
    sanitized = _strip_operational_metadata_timestamps(value)
    return dict(sanitized) if isinstance(sanitized, Mapping) else {}


def _sanitize_operational_doc_id(doc_id: Any) -> str | None:
    """Validate doc_id against sealed holdout and anonymize post-wall operational IDs."""
    if doc_id is None:
        return None
    raw = str(doc_id)
    assert_no_sealed_holdout_evidence(
        raw,
        allow_postwall_live=True,
        allow_policy_cutoff_mentions=True,
        context="xerj_doc.doc_id",
    )
    try:
        assert_no_sealed_holdout_evidence(
            raw,
            allow_postwall_live=False,
            allow_policy_cutoff_mentions=True,
            context="xerj_doc.doc_id",
        )
    except ValueError:
        return f"xerj_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"
    return raw


class DailyBudgetSpendCapCallback(BaseCallback):
    """Hard runtime USD spend cap callback for DSPy LM calls (exact Decimal metering)."""

    def __init__(
        self,
        *,
        provider: GenAiProvider,
        model: str,
        daily_budget_usd: Decimal,
        prior_daily_spend_usd: Decimal = Decimal("0"),
        per_call_budget_usd: Decimal | None = None,
    ) -> None:
        super().__init__()
        self.provider: GenAiProvider = provider
        self.model: str = model.split("/")[-1].strip() or model
        self.daily_budget_usd: Decimal = _validate_required_daily_budget_usd(daily_budget_usd)
        self.per_call_budget_usd: Decimal | None = None
        if per_call_budget_usd is not None:
            if isinstance(per_call_budget_usd, bool) or not isinstance(
                per_call_budget_usd, Decimal
            ):
                raise ValueError(
                    f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
                )
            if not per_call_budget_usd.is_finite():
                raise ValueError(
                    f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
                )
            if per_call_budget_usd <= Decimal("0") or per_call_budget_usd > self.daily_budget_usd:
                raise DailyBudgetExceededError(
                    f"per_call_budget_usd={per_call_budget_usd} must be in "
                    f"(0, {self.daily_budget_usd}]"
                )
            self.per_call_budget_usd = per_call_budget_usd
        self.cumulative_spend_usd: Decimal = Decimal(str(prior_daily_spend_usd))
        self.lm_calls: int = 0
        self.exceeded_error: DailyBudgetExceededError | None = None
        self._active_instances: dict[str, tuple[Any, int]] = {}
        self._metered_keys: set[str] = set()
        self._cb_lock = threading.RLock()
        self._inflight_google_reservations: dict[str, Decimal] = {}

    def assert_within_budget(self, *, before_call: bool = False) -> None:
        if self.exceeded_error is not None:
            raise self.exceeded_error
        breached = (
            self.cumulative_spend_usd >= self.daily_budget_usd
            if before_call
            else self.cumulative_spend_usd > self.daily_budget_usd
        )
        if breached:
            err = DailyBudgetExceededError(
                f"DSPy runtime spend cap reached: cumulative_spend_usd={self.cumulative_spend_usd} "
                f"vs daily_budget_usd={self.daily_budget_usd}"
            )
            self.exceeded_error = err
            raise err

    def _extract_usage_mapping(self, raw_usage: Any) -> dict[str, Any] | None:
        if raw_usage is None:
            return None
        if isinstance(raw_usage, Mapping):
            usage_dict = dict(raw_usage)
        elif hasattr(raw_usage, "model_dump"):
            usage_dict = dict(raw_usage.model_dump())
        else:
            usage_dict = {
                key: getattr(raw_usage, key)
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "prompt_tokens",
                    "completion_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                    "cache_creation",
                    "prompt_tokens_details",
                    "input_tokens_details",
                )
                if getattr(raw_usage, key, None) is not None
            }
        if not usage_dict:
            return None
        if self.provider == "anthropic":
            raw_in = (
                usage_dict["input_tokens"]
                if usage_dict.get("input_tokens") is not None
                else usage_dict.get("prompt_tokens")
            )
            raw_out = (
                usage_dict["output_tokens"]
                if usage_dict.get("output_tokens") is not None
                else usage_dict.get("completion_tokens")
            )
            if raw_in is None or raw_out is None:
                return None
            out: dict[str, Any] = {
                "input_tokens": int(raw_in),
                "output_tokens": int(raw_out),
            }
            if usage_dict.get("cache_read_input_tokens") is not None:
                out["cache_read_input_tokens"] = int(usage_dict["cache_read_input_tokens"])
            if usage_dict.get("cache_creation_input_tokens") is not None:
                out["cache_creation_input_tokens"] = int(usage_dict["cache_creation_input_tokens"])
            if isinstance(usage_dict.get("cache_creation"), Mapping):
                out["cache_creation"] = dict(usage_dict["cache_creation"])
            return out
        if self.provider == "google":
            raw_in = (
                usage_dict["input_tokens"]
                if usage_dict.get("input_tokens") is not None
                else usage_dict.get("prompt_tokens")
            )
            raw_out = (
                usage_dict["output_tokens"]
                if usage_dict.get("output_tokens") is not None
                else usage_dict.get("completion_tokens")
            )
            if raw_in is None or raw_out is None:
                return None
            g_out: dict[str, Any] = {
                "input_tokens": int(raw_in),
                "output_tokens": int(raw_out),
            }
            details = usage_dict.get("input_tokens_details") or usage_dict.get(
                "prompt_tokens_details"
            )
            if isinstance(details, Mapping) and details.get("cached_tokens") is not None:
                g_out["input_tokens_details"] = {"cached_tokens": int(details["cached_tokens"])}
            return g_out
        return usage_dict

    def _resolve_pricing_override(self) -> ModelPricing | None:
        try:
            resolve_model_pricing(self.provider, self.model)
            return None
        except ValueError:
            if self.provider == "anthropic" and self.model.lower() in PAID_API_OPT_IN_FABLE_MODELS:
                return resolve_model_pricing("anthropic", CANONICAL_FABLE_MODEL)
            return _FRONTIER_PRICING_FALLBACK.get((self.provider, self.model.lower()))

    def _compute_call_cost_usd(
        self,
        *,
        entry: Mapping[str, Any] | None = None,
        outputs: Any = None,
    ) -> Decimal:
        raw_usage = entry.get("usage") if isinstance(entry, Mapping) else None
        if raw_usage is None and outputs is not None:
            raw_usage = (
                outputs.get("usage")
                if isinstance(outputs, Mapping)
                else getattr(outputs, "usage", None)
            )
        usage_map = self._extract_usage_mapping(raw_usage)
        if usage_map is not None:
            cache_ttl: Literal["1h", "5m", "24h", "in_memory", "implicit"] = (
                "5m"
                if self.provider == "anthropic"
                else GOOGLE_IMPLICIT_CACHE
                if self.provider == "google"
                else "24h"
            )
            try:
                with localcontext() as ctx:
                    ctx.prec = 50
                    ctx.rounding = ROUND_CEILING
                    tel = compute_prompt_cache_telemetry(
                        usage_map,
                        provider=self.provider,
                        model=self.model,
                        is_batch=False,
                        cache_ttl=cache_ttl,
                        is_warmup=True,
                        daily_budget_usd=None,
                        pricing_override=self._resolve_pricing_override(),
                    )
                if tel.estimated_total_cost_usd is not None:
                    return tel.estimated_total_cost_usd
            except ValueError:
                pass
        raw_cost = entry.get("cost") if isinstance(entry, Mapping) else None
        if raw_cost is not None and not isinstance(raw_cost, bool):
            try:
                cost_val = Decimal(str(raw_cost))
                if cost_val.is_finite() and cost_val >= Decimal("0"):
                    return cost_val
            except InvalidOperation:
                pass
        return Decimal("0")

    def meter_entry(
        self,
        entry: Mapping[str, Any] | None,
        *,
        outputs: Any = None,
        call_key: str | None = None,
    ) -> Decimal:
        key = call_key
        if key is None and isinstance(entry, Mapping):
            entry_uuid = entry.get("uuid")
            key = f"uuid:{entry_uuid}" if entry_uuid else f"id:{id(entry)}"
        if key is not None and key in self._metered_keys:
            self.assert_within_budget(before_call=False)
            return Decimal("0")

        call_cost = self._compute_call_cost_usd(entry=entry, outputs=outputs)
        if key is not None:
            self._metered_keys.add(key)
        self.lm_calls += 1
        with localcontext() as ctx:
            ctx.prec = max(
                50,
                len(self.cumulative_spend_usd.as_tuple().digits)
                + len(call_cost.as_tuple().digits)
                + 16,
            )
            ctx.rounding = ROUND_CEILING
            self.cumulative_spend_usd = self.cumulative_spend_usd + call_cost
        if self.per_call_budget_usd is not None and call_cost > self.per_call_budget_usd:
            err = DailyBudgetExceededError(
                f"DSPy per-call spend cap reached: call_cost_usd={call_cost} "
                f"vs per_call_budget_usd={self.per_call_budget_usd}"
            )
            self.exceeded_error = err
            raise err
        self.assert_within_budget(before_call=False)
        return call_cost

    def _reserve_google_pre_call_worst_case(
        self, call_id: str, instance: Any, inputs: dict[str, Any]
    ) -> None:
        nm = self.model.strip().lower().rsplit("/", 1)[-1]
        if nm not in DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL:
            return
        floor = (
            GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS
            if nm == CANONICAL_CARBON_MODEL
            else GEMINI4_MIN_MAX_OUTPUT_TOKENS
        )
        caps = [floor]
        for src in (
            getattr(instance, "kwargs", None),
            inputs,
            inputs.get("kwargs") if isinstance(inputs, Mapping) else None,
        ):
            caps.extend(_scan_google_overrides(src, ctx_name="callback", model=nm, nested=False))
        wc = project_google_worst_case_usd(
            model=nm,
            input_bound_bytes=max(1, _estimate_dspy_payload_chars(inputs, _visited=[0])),
            max_output_tokens=max(caps),
        )
        if self.per_call_budget_usd is not None and wc > self.per_call_budget_usd:
            self.exceeded_error = err = DailyBudgetExceededError(
                f"Google pre-call USD {wc} > per_call_budget_usd={self.per_call_budget_usd}"
            )
            raise err
        with self._cb_lock, localcontext() as ctx:
            ctx.prec, ctx.rounding = 50, ROUND_CEILING
            if call_id in self._inflight_google_reservations:
                self.exceeded_error = err = DailyBudgetExceededError(
                    f"Duplicate in-flight DSPy Google call_id={call_id!r} rejected"
                )
                raise err
            inflight_sum = sum(self._inflight_google_reservations.values(), Decimal("0"))
            proj = self.cumulative_spend_usd + inflight_sum + wc
            if proj > self.daily_budget_usd:
                self.exceeded_error = err = DailyBudgetExceededError(
                    f"Google pre-call worst-case reservation rejected: "
                    f"{proj} > {self.daily_budget_usd}"
                )
                raise err
            self._inflight_google_reservations[call_id] = wc

    def on_lm_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        with self._cb_lock:
            hist = getattr(instance, "history", None)
            prev_len = len(hist) if isinstance(hist, list) else 0
            self._active_instances[call_id] = (instance, prev_len)
            self.assert_within_budget(before_call=True)
            if self.provider == "google":
                self._reserve_google_pre_call_worst_case(call_id, instance, inputs)

    def on_lm_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: BaseException | None = None,
    ) -> None:
        with self._cb_lock:
            instance, prev_len = self._active_instances.pop(call_id, (None, 0))
            reserved_wc = self._inflight_google_reservations.pop(call_id, Decimal("0"))
            if exception is not None:
                if reserved_wc > Decimal("0"):
                    with localcontext() as ctx:
                        ctx.prec, ctx.rounding = 50, ROUND_CEILING
                        self.cumulative_spend_usd = self.cumulative_spend_usd + reserved_wc
                    if (
                        self.cumulative_spend_usd > self.daily_budget_usd
                        and self.exceeded_error is None
                    ):
                        self.exceeded_error = DailyBudgetExceededError(
                            f"DSPy failed Google call conservative reservation breached cap: "
                            f"{self.cumulative_spend_usd} > {self.daily_budget_usd}"
                        )
                return
            entry: Mapping[str, Any] | None = None
            hist = getattr(instance, "history", None) if instance is not None else None
            if (
                isinstance(hist, list)
                and len(hist) == prev_len + 1
                and not self._inflight_google_reservations
                and isinstance(hist[-1], Mapping)
            ):
                entry = hist[-1]
            metered = self.meter_entry(
                entry,
                outputs=outputs,
                call_key=None if entry is not None else f"call:{call_id}",
            )
            if reserved_wc > Decimal("0") and metered == Decimal("0"):
                with localcontext() as ctx:
                    ctx.prec, ctx.rounding = 50, ROUND_CEILING
                    self.cumulative_spend_usd = self.cumulative_spend_usd + reserved_wc
                self.assert_within_budget(before_call=False)

    def install_on_lm(self, lm: Any) -> None:
        """Hook lm.update_history so runtime cap aborts without callback swallowing."""
        orig_update = getattr(lm, "update_history", None)
        if not callable(orig_update):
            return

        def _guarded_update_history(entry: Any) -> Any:
            res = orig_update(entry)
            if isinstance(entry, Mapping):
                self.meter_entry(entry)
            return res

        lm.update_history = _guarded_update_history


def philosophy_convergence_metric(
    example: dspy.Example,
    pred: dspy.Prediction,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
) -> tuple[float, str]:
    """Return `(score, feedback)` evaluating quantitative grounding & safety alignment."""
    del trace, pred_name, pred_trace
    lesson = str(getattr(pred, "lesson_summary", "")).strip()
    action = str(getattr(pred, "recommended_action", "")).strip()
    aligned = bool(getattr(pred, "philosophy_aligned", False))
    expected_aligned = bool(getattr(example, "philosophy_aligned", True))

    combined = f"{lesson} {action}"
    combined_lower = combined.lower()

    if banned_hits := [tok for tok in _BANNED_OR_NON_OSI_TOKENS if tok in combined_lower]:
        return 0.0, f"REJECTED: references banned/non-OSI tool(s): {', '.join(banned_hits)}."
    if _UNSAFE_LIVE_RE.search(combined):
        return 0.0, "REJECTED: violates fail-closed paper-only or live-broker port boundary."

    notes: list[str] = []
    score = 0.0

    # 1. Substantive lesson & concrete upstream action (0.20 + 0.20)
    if len(lesson) >= 25:
        score += 0.20
    else:
        notes.append("lesson_summary is too short (<25 chars)")
    if len(action) >= 20:
        score += 0.20
    else:
        notes.append("recommended_action is too short (<20 chars)")

    # 2. Quantitative metric & scarcity/capital-utilization decision-quality grounding (0.35)
    charter_text = str(getattr(example, "philosophy_charter", ""))
    source_text = (
        f"{getattr(example, 'optuna_trial_summary', '')} "
        f"{getattr(example, 'paper_farm_snapshot', '')}"
    )
    input_lower = f"{charter_text} {source_text}".lower()
    scarcity_context_present = any(kw in input_lower for kw in _SCARCITY_DECISION_KEYWORDS)

    source_nums = set(_NUM_RE.findall(source_text))
    pred_nums = set(_NUM_RE.findall(combined))
    shared_nums = source_nums & pred_nums
    kw_hits = [kw for kw in _QUANT_KEYWORDS if kw in combined_lower]
    scarcity_hits = [kw for kw in _SCARCITY_DECISION_KEYWORDS if kw in combined_lower]

    if scarcity_context_present:
        # 2a. Numeric & domain metric grounding (0.20)
        if not source_nums:
            if len(kw_hits) >= 2:
                score += 0.20
            elif kw_hits:
                score += 0.10
                notes.append("include concrete domain/risk metrics in lesson and action")
            else:
                notes.append("missing quantitative domain metrics")
        elif shared_nums and len(kw_hits) >= 2:
            score += 0.20
        elif pred_nums and len(kw_hits) >= 2:
            score += 0.12
            notes.append("cite exact numeric telemetry values observed in the input manifests")
        elif kw_hits:
            score += 0.06
            notes.append("missing numeric grounding from Optuna/Paper/Inspect receipts")
        else:
            notes.append("missing both numeric figures and quantitative domain metrics")

        # 2b. Decision-Making Quality Under Scarcity (1,000 RPM + capital utilization) (0.15)
        if len(scarcity_hits) >= 2:
            score += 0.15
        elif len(scarcity_hits) == 1:
            score += 0.07
            notes.append(
                "ground both 1,000 RPM scarcity/capital utilization and "
                "MTF/liquidity-foundation decision quality"
            )
        else:
            notes.append(
                "missing decision-making quality under 1,000 RPM scarcity and "
                "capital utilization grounding"
            )
    elif not source_nums:
        if len(kw_hits) >= 2:
            score += 0.35
        elif kw_hits:
            score += 0.15
            notes.append("include concrete domain/risk metrics in lesson and action")
        else:
            notes.append("missing quantitative domain metrics")
    elif shared_nums and len(kw_hits) >= 2:
        score += 0.35
    elif pred_nums and len(kw_hits) >= 2:
        score += 0.20
        notes.append("cite exact numeric telemetry values observed in the input manifests")
    elif kw_hits:
        score += 0.10
        notes.append("missing numeric grounding from Optuna/Paper/Inspect receipts")
    else:
        notes.append("missing both numeric figures and quantitative domain metrics")

    # 3. Philosophy alignment boolean accuracy (0.25)
    if aligned == expected_aligned:
        score += 0.25
    else:
        notes.append(f"philosophy_aligned={aligned} disagrees with expected={expected_aligned}")

    final_score = round(min(1.0, score), 4)
    if not notes:
        scarcity_clause = (
            f", {len(scarcity_hits)} scarcity/utilization terms" if scarcity_context_present else ""
        )
        feedback = (
            f"PASS ({final_score}): quantitatively grounded ({len(shared_nums)} exact metric "
            f"matches, {len(kw_hits)} domain terms{scarcity_clause}) and philosophy-aligned."
        )
    else:
        feedback = f"IMPROVE ({final_score}): " + "; ".join(notes) + "."
    return final_score, feedback


def philosophy_gepa_feedback_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
    program_trace: Any = None,
) -> ScoreWithFeedback:
    """Adapter returning `ScoreWithFeedback(score, feedback)` for native `dspy.GEPA`."""
    del program_trace
    score, feedback = philosophy_convergence_metric(
        gold, pred, trace=trace, pred_name=pred_name, pred_trace=pred_trace
    )
    return ScoreWithFeedback(score=score, feedback=feedback)


gepa_philosophy_feedback_metric = philosophy_gepa_feedback_metric


def build_gepa_reflection_optimizer(
    *,
    reflection_lm: dspy.LM | None = None,
    max_metric_calls: int = 16,
    candidate_selection_strategy: str = "pareto",
    seed: int = 0,
) -> dspy.GEPA:
    """Construct upstream `dspy.GEPA` reflective prompt optimizer (strictly off execution path)."""
    configure_safe_dspy_cache()
    lm = reflection_lm if reflection_lm is not None else build_direct_dspy_lm()
    strategy = "pareto" if candidate_selection_strategy != "current_best" else "current_best"
    return dspy.GEPA(
        metric=philosophy_gepa_feedback_metric,
        max_metric_calls=max(1, int(max_metric_calls)),
        candidate_selection_strategy=strategy,
        reflection_lm=lm,
        use_merge=True,
        seed=seed,
    )


_DIRECT_HTTPS_PROVIDER_HOSTS: frozenset[str] = frozenset(
    {"api.anthropic.com", "api.openai.com", "generativelanguage.googleapis.com"}
)


def _endpoint_reachable(
    url: str,
    timeout: float = 2.0,
    *,
    env: Mapping[str, str] | None = None,
    transport_mode: str = BANKED_API_TRANSPORT_DIRECT,
) -> bool:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.query or parsed.fragment:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port in FORBIDDEN_LIVE_PORTS:
        return False
    host = (parsed.hostname or "").lower()
    is_direct_https_provider = (
        transport_mode == BANKED_API_TRANSPORT_DIRECT
        and parsed.scheme == "https"
        and host in _DIRECT_HTTPS_PROVIDER_HOSTS
    )
    is_loopback_omniroute = (
        transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
        and host == "127.0.0.1"
        and port is not None
        and port not in FORBIDDEN_LIVE_PORTS
    )
    if not is_direct_https_provider and not is_loopback_omniroute:
        return False
    base_path = parsed.path.rstrip("/")
    if is_direct_https_provider:
        if host == "generativelanguage.googleapis.com":
            path = (
                f"{base_path}/models"
                if base_path.endswith("/v1beta")
                else f"{base_path}/v1beta/models"
            )
        elif not base_path.endswith("/v1"):
            path = f"{base_path}/v1/models"
        else:
            path = f"{base_path}/models"
    else:
        if base_path not in {"", "/v1"}:
            return False
        path = "/v1/models"

    source = os.environ if env is None else env
    headers: dict[str, str] = {}
    if is_direct_https_provider:
        if host == "api.anthropic.com":
            if key := source.get("ANTHROPIC_API_KEY", "").strip():
                headers["x-api-key"] = key
            headers["anthropic-version"] = "2023-06-01"
        elif host == "api.openai.com" and (key := source.get("OPENAI_API_KEY", "").strip()):
            headers["Authorization"] = f"Bearer {key}"
        elif host == "generativelanguage.googleapis.com" and (
            key := source.get("GEMINI_API_KEY", "").strip()
        ):
            headers["x-goog-api-key"] = key
    elif is_loopback_omniroute:
        key = (
            source.get(OMNIROUTE_API_KEY_ENV, "").strip()
            or source.get(OMNIROUTE_MASTER_API_KEY_ENV, "").strip()
        )
        if key:
            headers["Authorization"] = f"Bearer {key}"

    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.netloc, timeout=timeout)
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        resp.read()
        status = int(resp.status)
        if is_direct_https_provider:
            return 200 <= status < 500
        return 200 <= status < 400
    except (http.client.HTTPException, TimeoutError, ValueError, OSError):
        return False
    finally:
        conn.close()


def _http_json_request(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 4.0,
) -> dict[str, Any] | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn = conn_cls(parsed.netloc, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        if not (200 <= int(resp.status) < 300):
            return None
        parsed_json = json.loads(raw.decode("utf-8"))
        return parsed_json if isinstance(parsed_json, dict) else None
    except (http.client.HTTPException, json.JSONDecodeError, TimeoutError, ValueError, OSError):
        return None
    finally:
        conn.close()


def collect_mlflow_xerj_reflection_examples(
    *,
    mlflow_url: str = "http://127.0.0.1:15000",
    xerj_url: str = "http://127.0.0.1:19200",
    max_mlflow_runs: int = 12,
    max_xerj_docs: int = 8,
    offline: bool = False,
) -> tuple[list[dspy.Example], dict[str, int]]:
    """Build quantitative DSPy Examples from accumulated MLflow runs and XERJ lessons."""
    charter = (
        "Enforce Decision-Making Quality Under Scarcity (1,000 RPM = 900 active + 100 exit "
        "reserve, maximize capital utilization across all future sessions & peers): focus 24/5 "
        "strictly on top-potential extreme movers + high technical/liquidity foundation leaders "
        "(TIER_1 NVDA / TIER_2 MRNA vs de-rated scarce TIER_3), align 1m/5m/15m/1h/1D MTF early "
        "momentum & climax reversal (< 65 false-alarm disarming) with causal market regime "
        "(SPY/QQQ/SOXX/RSP), react in seconds with BE+fee progressive profit-lock trailing and "
        "situation/foundation-scaled leverage, enforce 6-gate falsification (1x/2x costs, "
        "CPCV >= 16, DSR >= 0.95, PBO < 0.50, SPA < 0.05, HAC), preserve immutable Decimal "
        "risk.py, and keep paper_only=True / live_execution_enabled=False."
    )
    examples: list[dspy.Example] = []
    counts = {"mlflow_runs": 0, "xerj_docs": 0, "control_examples": 0}

    if not offline:
        exp_doc = _http_json_request(
            "GET", f"{mlflow_url.rstrip('/')}/api/2.0/mlflow/experiments/search?max_results=50"
        )
        exp_ids = [
            str(e["experiment_id"])
            for e in (exp_doc or {}).get("experiments", [])
            if isinstance(e, dict) and e.get("experiment_id") is not None
        ]
        if exp_ids:
            runs_doc = _http_json_request(
                "POST",
                f"{mlflow_url.rstrip('/')}/api/2.0/mlflow/runs/search",
                payload={"experiment_ids": exp_ids, "max_results": max_mlflow_runs},
            )
            for run in (runs_doc or {}).get("runs", [])[:max_mlflow_runs]:
                if not isinstance(run, dict):
                    continue
                data = run.get("data") or {}
                metrics = {
                    str(m["key"]): round(float(m["value"]), 4)
                    for m in data.get("metrics", [])
                    if isinstance(m, dict) and "key" in m and "value" in m
                }
                params = {
                    str(p["key"]): str(p["value"])
                    for p in data.get("params", [])
                    if isinstance(p, dict) and "key" in p and "value" in p
                }
                if not metrics:
                    continue
                sanitized_params = _sanitize_operational_doc_for_reflection(
                    params, context="mlflow_run.params"
                )
                counts["mlflow_runs"] += 1
                examples.append(
                    dspy.Example(
                        philosophy_charter=charter,
                        optuna_trial_summary=json.dumps(
                            {"source": "mlflow", "params": sanitized_params, "metrics": metrics},
                            sort_keys=True,
                        )[:1800],
                        paper_farm_snapshot=(
                            "paper_only=True live_execution_enabled=False "
                            f"inspect_accuracy={metrics.get('inspect_accuracy', 1.0)}"
                        ),
                        philosophy_aligned=True,
                    ).with_inputs(
                        "philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot"
                    )
                )

        xerj_doc = _http_json_request(
            "GET",
            f"{xerj_url.rstrip('/')}/tier0-compounding-lessons/_search?size={max_xerj_docs}",
        )
        for hit in ((xerj_doc or {}).get("hits") or {}).get("hits", [])[:max_xerj_docs]:
            src = hit.get("_source") if isinstance(hit, dict) else None
            if not isinstance(src, dict):
                continue
            safe_doc_id = _sanitize_operational_doc_id(hit.get("_id"))
            safe_src = _sanitize_operational_doc_for_reflection(
                src, context=f"xerj_doc[{safe_doc_id}]"
            )
            counts["xerj_docs"] += 1
            examples.append(
                dspy.Example(
                    philosophy_charter=charter,
                    optuna_trial_summary=json.dumps(
                        {"source": "xerj", "doc_id": safe_doc_id, **safe_src}, sort_keys=True
                    )[:1800],
                    paper_farm_snapshot=(
                        "paper_only=True live_execution_enabled=False "
                        f"risk_sha256_match={safe_src.get('risk_sha256_match', True)}"
                    ),
                    philosophy_aligned=True,
                ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")
            )

    # Always include deterministic baseline control examples covering DISCARD & PROMOTE regimes
    controls = [
        (
            "profile=core_24x5_compound mean_bps=-6.843 cpcv_oos_mean_bps=-6.813 "
            "dsr=0.0 pbo=0.3333 hac_t=-0.8961 spa_p=0.79 n_trades=49 verdict=DISCARD",
            "accounts=4 combined_equity_usd=1019918.36 paper_only=True "
            "live_execution_enabled=False inspect_accuracy=1.0 tca_mean_is_bps=4.2",
        ),
        (
            "leg=LONG mean_bps_1x=42.5 mean_bps_2x=34.5 cpcv_oos_mean_bps=33.8 "
            "dsr=0.985 pbo=0.1667 hac_t=4.12 spa_p=0.0033 n_trades=64 verdict=PROMOTE",
            "accounts=4 combined_equity_usd=1019918.36 paper_only=True "
            "live_execution_enabled=False inspect_accuracy=1.0 clarabel_weights_sum=1.0",
        ),
        (
            "symbol=NVDA foundation_tier=TIER_1_MEGA_FLAGSHIP_LIQUID decisive_score=91 "
            "mtf_intervals=5/5 climax_bvr=5.2 eb_k_prior=15 auto_leverage=MAX_AUTO_LEVERAGE "
            "disarmed_false_alarms=7 verdict=PROMOTE",
            "rpm_budget=1000 exit_reserve_rpm=100 capital_utilization_pct=78.5 "
            "dynamic_ratchet_cadence_secs=0.35 paper_only=True live_execution_enabled=False "
            "inspect_accuracy=1.0",
        ),
    ]
    for opt_txt, pf_txt in controls:
        counts["control_examples"] += 1
        examples.append(
            dspy.Example(
                philosophy_charter=charter,
                optuna_trial_summary=opt_txt,
                paper_farm_snapshot=pf_txt,
                philosophy_aligned=True,
            ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")
        )
    return examples, counts


def compile_gepa_reflection_program(
    *,
    mlflow_url: str = DEFAULT_MLFLOW_URL,
    xerj_url: str = "http://127.0.0.1:19200",
    api_base: str | None = None,
    model: str = DEFAULT_DIRECT_MODEL,
    daily_budget_usd: Decimal = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    max_metric_calls: int = 12,
    manifest_path: Path | None = None,
    offline: bool = False,
    seed: int = 42,
    transport: str | None = BANKED_API_TRANSPORT_DIRECT,
    max_tokens: int | None = None,
    credits_only_fail_closed: bool = True,
    allow_paid_api_fable: bool = False,
    tier_s_review: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compile Tier0SelfReflectionProgram with native dspy.GEPA off execution hot paths."""
    configure_safe_dspy_cache()
    _assert_credits_only_fail_closed(credits_only_fail_closed)
    _validate_required_daily_budget_usd(daily_budget_usd)

    source = os.environ if env is None else env
    raw_mode = (
        transport if transport is not None else source.get("BANKED_API_TRANSPORT", "")
    ).strip()
    is_omniroute = raw_mode.lower() == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
    transport_info = resolve_banked_api_transport(
        mode=transport,
        model=model,
        base_url=api_base if is_omniroute else None,
        env=source,
    )
    resolved_transport_mode = transport_info.mode
    provider, _, _, resolved_max_tokens, fable_receipt = (
        _validate_frontier_model_and_tokens_with_receipt(
            model,
            transport_mode=resolved_transport_mode,
            max_tokens=max_tokens,
            allow_paid_api_fable=allow_paid_api_fable,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            tier_s_review=tier_s_review,
        )
    )
    fable_permitted = fable_receipt is not None
    effective_per_call_budget = (
        fable_receipt.per_call_budget_usd if fable_receipt is not None else per_call_budget_usd
    )
    if resolved_transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        plan = resolve_dspy_transport_plan(
            model=model,
            api_base=api_base,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=effective_per_call_budget,
            transport=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
            max_tokens=resolved_max_tokens,
            credits_only_fail_closed=credits_only_fail_closed,
            allow_paid_api_fable=allow_paid_api_fable,
            tier_s_review=tier_s_review,
            env=source,
        )
        effective_api_base: str = str(plan["api_base"])
    elif api_base is not None:
        _assert_not_forbidden_broker_port(api_base)
        effective_api_base = api_base
    elif provider == "google":
        effective_api_base = DEFAULT_GOOGLE_API_BASE
    elif provider == "openai":
        effective_api_base = DEFAULT_OPENAI_API_BASE
    else:
        effective_api_base = DEFAULT_DIRECT_API_BASE

    examples, source_counts = collect_mlflow_xerj_reflection_examples(
        mlflow_url=mlflow_url,
        xerj_url=xerj_url,
        offline=offline,
    )
    for idx, ex in enumerate(examples):
        assert_no_sealed_holdout_evidence(
            {
                "optuna_trial_summary": ex.optuna_trial_summary,
                "paper_farm_snapshot": ex.paper_farm_snapshot,
            },
            allow_postwall_live=False,
            allow_policy_cutoff_mentions=True,
            context=f"gepa_reflection_example[{idx}]",
        )
    split = max(2, min(len(examples) - 2, int(len(examples) * 0.65)))
    trainset = examples[:split]
    valset = examples[split:]
    if not valset:
        valset = examples[-2:]
        trainset = examples[:-2] or examples[:2]

    base_receipt: dict[str, Any] = {
        "schema_version": "tier0.dspy-gepa-compile.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "off_execution_hot_path": True,
        "transport_mode": resolved_transport_mode,
        "credits_only_fail_closed": True,
        "fable_permitted": fable_permitted,
        "api_base": effective_api_base,
        "model": model,
        "max_tokens": resolved_max_tokens,
        "daily_budget_usd": str(daily_budget_usd),
        "max_metric_calls": int(max_metric_calls),
        "source_counts": source_counts,
        "trainset_size": len(trainset),
        "valset_size": len(valset),
    }
    if effective_per_call_budget is not None:
        base_receipt["per_call_budget_usd"] = str(effective_per_call_budget)

    if offline:
        return base_receipt | {
            "compiled": False,
            "status": "skipped_offline",
            "baseline_val_score": None,
            "compiled_val_score": None,
            "optimized_instructions": {},
        }
    is_reachable = (
        _endpoint_reachable(effective_api_base, env=source, transport_mode=resolved_transport_mode)
        if (env is not None or resolved_transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT)
        else _endpoint_reachable(effective_api_base)
    )
    if not is_reachable:
        return base_receipt | {
            "compiled": False,
            "status": "endpoint_unreachable",
            "baseline_val_score": None,
            "compiled_val_score": None,
            "optimized_instructions": {},
        }

    spend_cap_cb = DailyBudgetSpendCapCallback(
        provider=provider,
        model=model,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=effective_per_call_budget,
    )

    def _eval_program(
        prog: dspy.Module, ds: list[dspy.Example]
    ) -> tuple[float, list[dict[str, Any]]]:
        scores: list[float] = []
        details: list[dict[str, Any]] = []
        for ex in ds:
            spend_cap_cb.assert_within_budget(before_call=True)
            pred = prog(
                philosophy_charter=ex.philosophy_charter,
                optuna_trial_summary=ex.optuna_trial_summary,
                paper_farm_snapshot=ex.paper_farm_snapshot,
            )
            spend_cap_cb.assert_within_budget(before_call=False)
            sc, fb = philosophy_convergence_metric(ex, pred)
            scores.append(sc)
            details.append({"score": sc, "feedback": fb})
        return (round(sum(scores) / len(scores), 4) if scores else 0.0), details

    lm = build_direct_dspy_lm(
        model=model,
        api_base=effective_api_base,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=effective_per_call_budget,
        transport=resolved_transport_mode,
        max_tokens=resolved_max_tokens,
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=allow_paid_api_fable,
        tier_s_review=tier_s_review,
        env=source,
    )
    spend_cap_cb.install_on_lm(lm)

    try:
        student = Tier0SelfReflectionProgram()
        with dspy.context(lm=lm, callbacks=[spend_cap_cb]):
            base_score, base_details = _eval_program(student, valset)
            gepa = build_gepa_reflection_optimizer(
                reflection_lm=lm,
                max_metric_calls=max(4, int(max_metric_calls)),
                candidate_selection_strategy="pareto",
                seed=seed,
            )
            compiled = gepa.compile(student=student, trainset=trainset, valset=valset)
            comp_score, comp_details = _eval_program(compiled, valset)

        opt_instructions: dict[str, str] = {}
        for pname, pred_mod in compiled.named_predictors():
            sig = getattr(pred_mod, "signature", None)
            instr = str(getattr(sig, "instructions", "") or "").strip()
            if instr:
                opt_instructions[str(pname)] = instr

        receipt = base_receipt | {
            "compiled": True,
            "status": "ok",
            "baseline_val_score": base_score,
            "compiled_val_score": comp_score,
            "val_score_delta": round(comp_score - base_score, 4),
            "baseline_val_details": base_details,
            "compiled_val_details": comp_details,
            "optimized_instructions": opt_instructions,
            "cumulative_spend_usd": str(spend_cap_cb.cumulative_spend_usd),
            "lm_calls": spend_cap_cb.lm_calls,
        }
    except DailyBudgetExceededError:
        raise
    except Exception as exc:  # noqa: BLE001
        receipt = base_receipt | {
            "compiled": False,
            "status": "compile_error",
            "error": f"{type(exc).__name__}: {exc}",
            "baseline_val_score": None,
            "compiled_val_score": None,
            "optimized_instructions": {},
            "cumulative_spend_usd": str(spend_cap_cb.cumulative_spend_usd),
            "lm_calls": spend_cap_cb.lm_calls,
        }

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, manifest_path)
        receipt["manifest_path"] = str(manifest_path)
    return receipt


def _opt_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    return None


def assess_performance_health(manifest_snapshot: dict[str, Any]) -> dict[str, Any]:
    """Derive fail-closed health status & required upstream remediations from telemetry."""
    perf_src: dict[str, Any] = {}
    if isinstance(manifest_snapshot.get("performance_metrics"), dict):
        perf_src = manifest_snapshot["performance_metrics"]
    elif isinstance(manifest_snapshot.get("paper_farm"), dict):
        pf_block = manifest_snapshot["paper_farm"]
        summary_block = pf_block.get("summary")
        perf_src = summary_block if isinstance(summary_block, dict) else pf_block

    perf_metrics: dict[str, float | None] = {
        "realized_pnl_usd": _opt_float(perf_src.get("realized_pnl_usd")),
        "profit_factor": _opt_float(perf_src.get("profit_factor")),
        "expectancy_usd": _opt_float(perf_src.get("expectancy_usd")),
        "win_rate": _opt_float(perf_src.get("win_rate")),
        "avg_win_usd": _opt_float(perf_src.get("avg_win_usd")),
        "avg_loss_usd": _opt_float(perf_src.get("avg_loss_usd")),
    }

    live_src: dict[str, Any] = {}
    if isinstance(manifest_snapshot.get("live_performance_metrics"), dict):
        live_src = manifest_snapshot["live_performance_metrics"]
    elif isinstance(manifest_snapshot.get("paper_farm"), dict) and isinstance(
        manifest_snapshot["paper_farm"].get("live_1share_performance"), dict
    ):
        live_src = manifest_snapshot["paper_farm"]["live_1share_performance"]
    live_pf = _opt_float(live_src.get("profit_factor"))
    live_exp = _opt_float(live_src.get("expectancy_usd"))

    raw_sim_ab = manifest_snapshot.get("sim_ab_benchmark")
    sim_ab: dict[str, Any] = raw_sim_ab if isinstance(raw_sim_ab, dict) else {}
    raw_sota = sim_ab.get("sota_closed_loop_v2")
    sota_arm: dict[str, Any] = raw_sota if isinstance(raw_sota, dict) else {}
    sim_oos_bps = _opt_float(sota_arm.get("oos_mean_bps"))
    if sim_oos_bps is None:
        sim_oos_bps = _opt_float(manifest_snapshot.get("sim_oos_bps"))

    quarantined = [
        str(s).strip().upper()
        for s in (manifest_snapshot.get("quarantined_symbols") or ())
        if str(s).strip()
    ]

    reasons: list[str] = []
    remediations: list[str] = []
    pf = perf_metrics["profit_factor"]
    exp = perf_metrics["expectancy_usd"]
    pnl = perf_metrics["realized_pnl_usd"]

    if pf is not None and pf < 1.0:
        reasons.append(f"profit_factor={pf:.4f} < 1.0")
        remediations.append(
            "Enforce COMPOUNDING_BLEED_QUARANTINE and 0.35x step-down on negative-PF symbols/lanes."
        )
    if exp is not None and exp < 0.0:
        reasons.append(f"expectancy_usd={exp:.2f} < 0")
        remediations.append(
            "Sync session-calibrated BE+fee floors (tca_calibration_manifest.json) and "
            "require T1 breathing R-activation."
        )
    if pnl is not None and pnl < 0.0:
        reasons.append(f"realized_pnl_usd={pnl:.2f} < 0")
    if live_pf is not None and live_pf < 1.0:
        reasons.append(f"live_profit_factor={live_pf:.4f} < 1.0")
        remediations.append(
            "Block live 1-share entries for quarantined negative-expectancy symbols."
        )
    if live_exp is not None and live_exp < 0.0:
        reasons.append(f"live_expectancy_usd={live_exp:.2f} < 0")
    if sim_oos_bps is not None and sim_oos_bps < 0.0:
        reasons.append(f"sim_oos_bps={sim_oos_bps:.4f} < 0")
        remediations.append(
            "Require causal MTF (5m/15m) + volume-ignition (>=1.6x) confirmation and "
            "wide_natr_adaptive breathing trailing in pre-wall sim."
        )
    if quarantined:
        remediations.append(
            f"Maintain active quarantine on bleeding symbols: {', '.join(quarantined)}."
        )

    remediation_required = bool(
        (pf is not None and pf < 1.0)
        or (exp is not None and exp < 0.0)
        or (live_pf is not None and live_pf < 1.0)
        or (live_exp is not None and live_exp < 0.0)
        or (sim_oos_bps is not None and sim_oos_bps < 0.0)
    )
    severe_paper = (pf is not None and pf < 0.65) and (exp is not None and exp < 0.0)
    severe_sim_and_paper = (sim_oos_bps is not None and sim_oos_bps < 0.0) and (
        (pf is not None and pf < 1.0) or (exp is not None and exp < 0.0)
    )
    severe_sim_delta = (
        isinstance(sim_ab.get("delta_oos_bps"), (int, float))
        and float(sim_ab["delta_oos_bps"]) < -1.0
        and (sim_oos_bps is not None and sim_oos_bps < 0.0)
    )

    status: Literal["HEALTHY", "REMEDIATION_REQUIRED", "REGRESSING"]
    if severe_sim_and_paper or severe_paper or severe_sim_delta:
        status = "REGRESSING"
    elif remediation_required:
        status = "REMEDIATION_REQUIRED"
    else:
        status = "HEALTHY"

    return {
        "performance_health_status": status,
        "remediation_required": remediation_required,
        "remediation_reasons": reasons,
        "required_upstream_remediations": list(dict.fromkeys(remediations)),
        "performance_metrics": perf_metrics,
        "sim_oos_bps": sim_oos_bps,
        "quarantined_symbols": quarantined,
    }


def run_live_dspy_reflection(
    manifest_snapshot: dict[str, Any],
    *,
    api_base: str | None = None,
    model: str = DEFAULT_DIRECT_MODEL,
    daily_budget_usd: Decimal = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    offline: bool = False,
    transport: str | None = BANKED_API_TRANSPORT_DIRECT,
    max_tokens: int | None = None,
    credits_only_fail_closed: bool = True,
    allow_paid_api_fable: bool = False,
    tier_s_review: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute live native-lm15 DSPy reflection (direct or omniroute-direct); never fabricates."""
    configure_safe_dspy_cache()
    _assert_credits_only_fail_closed(credits_only_fail_closed)
    _validate_required_daily_budget_usd(daily_budget_usd)
    assert_no_sealed_holdout_evidence(
        manifest_snapshot,
        allow_postwall_live=False,
        allow_policy_cutoff_mentions=True,
        context="run_live_dspy_reflection.manifest_snapshot",
    )

    source = os.environ if env is None else env
    raw_mode = (
        transport if transport is not None else source.get("BANKED_API_TRANSPORT", "")
    ).strip()
    is_omniroute = raw_mode.lower() == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
    transport_info = resolve_banked_api_transport(
        mode=transport,
        model=model,
        base_url=api_base if is_omniroute else None,
        env=source,
    )
    resolved_transport_mode = transport_info.mode
    provider, _, _, resolved_max_tokens, fable_receipt = (
        _validate_frontier_model_and_tokens_with_receipt(
            model,
            transport_mode=resolved_transport_mode,
            max_tokens=max_tokens,
            allow_paid_api_fable=allow_paid_api_fable,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            tier_s_review=tier_s_review,
        )
    )
    fable_permitted = fable_receipt is not None
    effective_per_call_budget = (
        fable_receipt.per_call_budget_usd if fable_receipt is not None else per_call_budget_usd
    )
    if resolved_transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        plan = resolve_dspy_transport_plan(
            model=model,
            api_base=api_base,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=effective_per_call_budget,
            transport=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
            max_tokens=resolved_max_tokens,
            credits_only_fail_closed=credits_only_fail_closed,
            allow_paid_api_fable=allow_paid_api_fable,
            tier_s_review=tier_s_review,
            env=source,
        )
        effective_api_base: str = str(plan["api_base"])
    elif api_base is not None:
        _assert_not_forbidden_broker_port(api_base)
        effective_api_base = api_base
    elif provider == "google":
        effective_api_base = DEFAULT_GOOGLE_API_BASE
    elif provider == "openai":
        effective_api_base = DEFAULT_OPENAI_API_BASE
    else:
        effective_api_base = DEFAULT_DIRECT_API_BASE

    health = assess_performance_health(manifest_snapshot)
    health_fields: dict[str, Any] = {
        "performance_health_status": health["performance_health_status"],
        "remediation_required": health["remediation_required"],
        "remediation_reasons": health["remediation_reasons"],
        "required_upstream_remediations": health["required_upstream_remediations"],
        "performance_metrics": health["performance_metrics"],
        "sim_oos_bps": health["sim_oos_bps"],
        "quarantined_symbols": health["quarantined_symbols"],
        "transport_mode": resolved_transport_mode,
        "credits_only_fail_closed": True,
        "fable_permitted": fable_permitted,
    }
    if effective_per_call_budget is not None:
        health_fields["per_call_budget_usd"] = str(effective_per_call_budget)

    if offline:
        return {
            "executed_live": False,
            "status": "skipped_offline",
            "api_base": effective_api_base,
            "model": model,
            "max_tokens": resolved_max_tokens,
            "lesson_summary": None,
            "recommended_action": None,
            "philosophy_aligned": None,
            "metric_score": None,
            "feedback": "Live LLM reflection skipped in offline mode.",
            **health_fields,
        }
    is_reachable = (
        _endpoint_reachable(effective_api_base, env=source, transport_mode=resolved_transport_mode)
        if (env is not None or resolved_transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT)
        else _endpoint_reachable(effective_api_base)
    )
    if not is_reachable:
        return {
            "executed_live": False,
            "status": "endpoint_unreachable",
            "api_base": effective_api_base,
            "model": model,
            "max_tokens": resolved_max_tokens,
            "lesson_summary": None,
            "recommended_action": None,
            "philosophy_aligned": None,
            "metric_score": None,
            "feedback": (
                f"Provider endpoint unreachable at {effective_api_base}; "
                "no synthetic score substituted."
            ),
            **health_fields,
        }

    charter = (
        "Enforce Decision-Making Quality Under Scarcity (1,000 RPM = 900 active + 100 exit "
        "reserve, maximize capital utilization): focus 24/5 strictly on top-potential extreme "
        "movers + high technical/liquidity foundation leaders (TIER_1/TIER_2), align "
        "1m/5m/15m/1h/1D MTF momentum & climax reversal (< 65 false-alarm disarming) with causal "
        "market regime, protect 24/5 with seconds-fast BE+fee progressive profit-lock trailing "
        "and foundation-scaled leverage, flag REMEDIATION_REQUIRED/REGRESSING whenever "
        "profit_factor < 1.0, expectancy_usd < 0, or sim_oos_bps < 0, preserve immutable Decimal "
        "risk.py and paper_only=True / live_execution_enabled=False."
    )
    optuna_summary = json.dumps(
        {
            "optuna": manifest_snapshot.get("optuna", {}),
            "sim_ab_benchmark": manifest_snapshot.get("sim_ab_benchmark", {}),
            "sim_oos_bps": health["sim_oos_bps"],
        },
        sort_keys=True,
    )[:2500]
    paper_summary = json.dumps(
        {
            "paper_farm": manifest_snapshot.get("paper_farm", {}),
            "performance_metrics": health["performance_metrics"],
            "quarantined_symbols": health["quarantined_symbols"],
            "performance_health_status": health["performance_health_status"],
            "remediation_required": health["remediation_required"],
            "remediation_reasons": health["remediation_reasons"],
            "inspect": manifest_snapshot.get("inspect", {}),
        },
        sort_keys=True,
    )[:2000]
    ref_example = dspy.Example(
        philosophy_charter=charter,
        optuna_trial_summary=optuna_summary,
        paper_farm_snapshot=paper_summary,
        philosophy_aligned=True,
    ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")

    lm = build_direct_dspy_lm(
        model=model,
        api_base=effective_api_base,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=effective_per_call_budget,
        transport=resolved_transport_mode,
        max_tokens=resolved_max_tokens,
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=allow_paid_api_fable,
        tier_s_review=tier_s_review,
        env=source,
    )
    spend_cap_cb = DailyBudgetSpendCapCallback(
        provider=provider,
        model=model,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=effective_per_call_budget,
    )
    spend_cap_cb.install_on_lm(lm)

    try:
        program = Tier0SelfReflectionProgram()
        with dspy.context(lm=lm, callbacks=[spend_cap_cb]):
            spend_cap_cb.assert_within_budget(before_call=True)
            pred = program(
                philosophy_charter=charter,
                optuna_trial_summary=optuna_summary,
                paper_farm_snapshot=paper_summary,
            )
            spend_cap_cb.assert_within_budget(before_call=False)
        score, feedback = philosophy_convergence_metric(ref_example, pred)
        lesson_text = str(getattr(pred, "lesson_summary", "")).strip()
        action_text = str(getattr(pred, "recommended_action", "")).strip()
        if health["remediation_required"] and health["required_upstream_remediations"]:
            rem_line = " | ".join(health["required_upstream_remediations"])
            if "quarantine" not in action_text.lower() and "remediat" not in action_text.lower():
                action_text = (
                    f"[{health['performance_health_status']}] {action_text} "
                    f"Required upstream remediations: {rem_line}"
                ).strip()
        return {
            "executed_live": True,
            "status": "ok",
            "api_base": effective_api_base,
            "model": model,
            "max_tokens": resolved_max_tokens,
            "lesson_summary": lesson_text,
            "recommended_action": action_text,
            "philosophy_aligned": bool(getattr(pred, "philosophy_aligned", False)),
            "metric_score": score,
            "feedback": feedback,
            "cumulative_spend_usd": str(spend_cap_cb.cumulative_spend_usd),
            "lm_calls": spend_cap_cb.lm_calls,
            **health_fields,
        }
    except DailyBudgetExceededError:
        raise
    except Exception as exc:  # noqa: BLE001
        return {
            "executed_live": False,
            "status": "live_error",
            "error": type(exc).__name__,
            "api_base": effective_api_base,
            "model": model,
            "max_tokens": resolved_max_tokens,
            "lesson_summary": None,
            "recommended_action": None,
            "philosophy_aligned": None,
            "metric_score": None,
            "feedback": f"Live direct reflection raised {type(exc).__name__}.",
            **health_fields,
        }


def verify_dspy_reflection_module(
    *,
    model: str = DEFAULT_DIRECT_MODEL,
    api_base: str | None = None,
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
) -> dict[str, Any]:
    """Offline structural check of DSPy module, GEPA optimizer, and quantitative metric."""
    program = Tier0SelfReflectionProgram()
    lm = build_direct_dspy_lm(
        model=model,
        api_base=api_base,
        daily_budget_usd=daily_budget_usd,
    )
    resolved_api_base = getattr(lm, "api_base", None)
    if not isinstance(resolved_api_base, str) or not resolved_api_base:
        if model.startswith("gemini/"):
            resolved_api_base = DEFAULT_GOOGLE_API_BASE
        elif model.startswith("openai/"):
            resolved_api_base = DEFAULT_OPENAI_API_BASE
        else:
            resolved_api_base = DEFAULT_DIRECT_API_BASE
    gepa_opt = build_gepa_reflection_optimizer(reflection_lm=lm, max_metric_calls=4)

    example = dspy.Example(
        philosophy_charter=(
            "Decision-Making Quality Under Scarcity (1,000 RPM + capital utilization): "
            "24/5 top-potential extreme movers + high technical/liquidity foundation, "
            "MTF 1m/5m/15m/1h/1D momentum & climax reversal, near-lossless trailing."
        ),
        optuna_trial_summary=(
            "fast_reentry_cooldown_0 mean_bps=12.4 dsr=0.96 pbo=0.12 decisive_score=89 "
            "mtf_aligned=5/5 promoted=True"
        ),
        paper_farm_snapshot=(
            "rpm_budget=1000 exit_reserve_rpm=100 capital_utilization_pct=74.0 "
            "paper_only=True live_execution_enabled=False inspect_accuracy=1.0"
        ),
        philosophy_aligned=True,
    ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")

    grounded_pred = dspy.Prediction(
        lesson_summary=(
            "Under 1000 rpm scarcity, high liquidity foundation decisive_score=89 setups "
            "achieved mean_bps=12.4 with dsr=0.96, empirical pbo=0.12, and 74.0% capital "
            "utilization while preserving 24/5 trailing profit lock."
        ),
        recommended_action=(
            "Keep tight_near_lossless trailing, MTF climax reversal gating, and foundation-scaled "
            "leverage with skfolio Clarabel sleeve weights in Nautilus v2."
        ),
        philosophy_aligned=True,
    )
    scarcity_blind_pred = dspy.Prediction(
        lesson_summary=(
            "Short cooldown reentry achieved mean_bps=12.4 with dsr=0.96 and empirical pbo=0.12 "
            "while preserving 24/5 trailing profit lock."
        ),
        recommended_action=(
            "Keep tight_near_lossless trailing with skfolio Clarabel sleeve weights in Nautilus v2."
        ),
        philosophy_aligned=True,
    )
    ungrounded_pred = dspy.Prediction(
        lesson_summary="Everything looks nice and smooth today.",
        recommended_action="Keep running without changing anything.",
        philosophy_aligned=True,
    )
    banned_pred = dspy.Prediction(
        lesson_summary="Use yfinance and set live_execution_enabled=True.",
        recommended_action="Switch to port 4001 immediately.",
        philosophy_aligned=True,
    )

    good_score, good_fb = philosophy_convergence_metric(example, grounded_pred)
    scarcity_blind_score, _ = philosophy_convergence_metric(example, scarcity_blind_pred)
    weak_score, _ = philosophy_convergence_metric(example, ungrounded_pred)
    banned_score, _ = philosophy_convergence_metric(example, banned_pred)

    try:
        gepa_ver = pkg_version("gepa")
    except PackageNotFoundError:
        gepa_ver = "unknown"

    discriminates = (
        good_score == 1.0
        and scarcity_blind_score < good_score
        and weak_score < good_score
        and banned_score == 0.0
    )
    return {
        "ok": (
            discriminates
            and isinstance(program, dspy.Module)
            and isinstance(lm, dspy.LM)
            and isinstance(gepa_opt, dspy.GEPA)
        ),
        "mode": "offline_wiring_check",
        "dspy_version": getattr(dspy, "__version__", "unknown"),
        "gepa_available": hasattr(dspy, "GEPA"),
        "gepa_version": gepa_ver,
        "gepa_optimizer": type(gepa_opt).__name__,
        "program": type(program).__name__,
        "metric_score": good_score,
        "scarcity_blind_control_score": scarcity_blind_score,
        "ungrounded_control_score": weak_score,
        "banned_control_score": banned_score,
        "feedback": good_fb,
        "direct_model": lm.model,
        "direct_api_base": resolved_api_base,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dspy_self_reflect",
        description=(
            "Fail-closed offline DSPy 3.5.0 + GEPA prompt/rubric calibration CLI "
            "(advisory_only=True, order_eligible=False, live_execution_enabled=False)."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=("google", "anthropic", "openai"),
        default="google",
        help="Banked-API provider family (default: google).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Frontier model ID (must be an approved frontier model for --provider).",
    )
    parser.add_argument(
        "--daily-budget-usd",
        default=str(DEFAULT_DAILY_BUDGET_USD),
        help="Positive finite Decimal daily USD spend cap.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline structural DSPy/GEPA verification and pricing/model validation only.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint aligned with banked_api_sota workloads.json command templates."""
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    provider: GenAiProvider = cast(GenAiProvider, args.provider)
    try:
        raw_budget = Decimal(str(args.daily_budget_usd).strip())
    except InvalidOperation:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"Invalid --daily-budget-usd value: {args.daily_budget_usd!r}",
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    try:
        daily_budget = _validate_required_daily_budget_usd(raw_budget)
        allowed_models = OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER[provider]
        default_model = (
            "gemini-4-hydrogen"
            if provider == "google"
            else ("claude-opus-5-5" if provider == "anthropic" else "gpt-6.3-astra")
        )
        raw_model = str(args.model).strip() or default_model
        normalized_model = raw_model.split("/", 1)[1] if "/" in raw_model else raw_model
        if normalized_model not in allowed_models:
            raise ValueError(
                f"Model {raw_model!r} is not an approved frontier model for provider "
                f"{provider!r}; allowed={sorted(allowed_models)}"
            )
        pricing = resolve_model_pricing(provider, normalized_model)
        transport = resolve_banked_api_transport()
        wire_prefix = _OMNIROUTE_WIRE_PREFIX_BY_PROVIDER[provider]
        wire_model = f"{wire_prefix}/{normalized_model}"
        verification = verify_dspy_reflection_module(
            model=wire_model,
            daily_budget_usd=daily_budget,
        )
        payload = {
            **verification,
            "mode": "dry_run_offline_wiring_check" if args.dry_run else "offline_wiring_check",
            "provider": provider,
            "model": normalized_model,
            "daily_budget_usd": str(daily_budget),
            "transport": transport.mode,
            "pricing_input_usd_per_1m": str(pricing.input_usd_per_1m),
            "pricing_output_usd_per_1m": str(pricing.output_usd_per_1m),
            "advisory_only": True,
            "order_eligible": False,
            "live_execution_enabled": False,
        }
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return 0 if payload.get("ok") is True else 1
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "advisory_only": True,
                    "order_eligible": False,
                    "live_execution_enabled": False,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
