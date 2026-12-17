"""Off-execution-hot-path multi-model catalyst research, XERJ 768d RAG & peer resolution."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Self

import dspy
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota.catalysts import (
    CatalystEventV1,
    PeerResolutionRecordV1,
    PrePlannedCatalystFactorV1,
    UpstreamCitationV1,
    assert_catalyst_pit_safe,
)

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
CATALYST_RESEARCH_SYNTHESIS_SCHEMA_VERSION: Final[
    Literal["tier0.catalyst-research-synthesis.v1"]
] = "tier0.catalyst-research-synthesis.v1"
DEFAULT_CATALYST_RAG_INDEX: Final[str] = "tier0-catalyst-intelligence"
DEFAULT_XERJ_EMBEDDING_DIM: Final[int] = 768
DEFAULT_XERJ_EMBEDDING_MODEL: Final[str] = "embeddinggemma-2:740m-q8_0"
DEFAULT_OMNIROUTE_API_BASE: Final[str] = "http://127.0.0.1:20128/v1"
DEFAULT_OMNIROUTE_MODELS: Final[tuple[str, ...]] = ("openai/gpt-6.3-astra",)
DEFAULT_XERJ_URL: Final[str] = "http://127.0.0.1:19200"

OMNIROUTE_DIRECT_TRANSPORT_MODE: Final[Literal["omniroute-direct"]] = "omniroute-direct"
CATALYST_LEGACY_TRANSPORT_MODE: Final[Literal["legacy"]] = "legacy"
CatalystTransportMode = Literal["omniroute-direct"]
OMNIROUTE_PAID_KEY_MODELS_BY_FAMILY: Final[Mapping[str, str]] = MappingProxyType(
    {
        "gemini": "gemini/gemini-4-hydrogen",
        "openai": "openai/gpt-6.3-astra",
        "anthropic": "anthropic/claude-haiku-5-5",
    }
)
OMNIROUTE_PAID_KEY_MODELS: Final[tuple[str, ...]] = tuple(
    OMNIROUTE_PAID_KEY_MODELS_BY_FAMILY.values()
)
OMNIROUTE_FRONTIER_PAID_KEY_MODELS_BY_FAMILY: Final[Mapping[str, tuple[str, ...]]] = (
    MappingProxyType(
        {
            "gemini": (
                "gemini/gemini-4-hydrogen",
                "gemini/gemini-4-neon",
                "gemini/gemini-4-carbon",
            ),
            "openai": ("openai/gpt-6.3-astra",),
            "anthropic": (
                "anthropic/claude-haiku-5-5",
                "anthropic/claude-sonnet-5-5",
                "anthropic/claude-opus-5-5",
            ),
        }
    )
)
OMNIROUTE_FRONTIER_PAID_KEY_MODELS: Final[tuple[str, ...]] = tuple(
    model_id
    for family_models in OMNIROUTE_FRONTIER_PAID_KEY_MODELS_BY_FAMILY.values()
    for model_id in family_models
)
_OMNIROUTE_PAID_KEY_FAMILY_BY_MODEL: Final[Mapping[str, str]] = MappingProxyType(
    {
        model_id: family
        for family, family_models in OMNIROUTE_FRONTIER_PAID_KEY_MODELS_BY_FAMILY.items()
        for model_id in family_models
    }
)
OMNIROUTE_MIN_OUTPUT_TOKENS: Final[int] = 4096
OMNIROUTE_MAX_OUTPUT_TOKENS: Final[int] = 65_536
OMNIROUTE_DEFAULT_MAX_TOKENS: Final[int] = 4096
GEMINI4_NEON_MIN_OUTPUT_TOKENS: Final[int] = 5120
GEMINI4_NEON_THINKING_BUDGET_TOKENS: Final[int] = 3072
GEMINI4_NEON_MIN_NON_THINKING_HEADROOM: Final[int] = 2048
GEMINI4_CARBON_MIN_OUTPUT_TOKENS: Final[int] = 8192
CLAUDE_OPUS_55_MIN_OUTPUT_TOKENS: Final[int] = 4096
DEFAULT_CATALYST_DAILY_BUDGET_USD: Final[Decimal] = Decimal("2.50")
_UNSET_MAX_TOKENS: Final[object] = object()
BANKED_API_TRANSPORT_ENV: Final[str] = "BANKED_API_TRANSPORT"
OMNIROUTE_EMERGENCY_FALLBACK_ENV: Final[str] = "OMNIROUTE_EMERGENCY_FALLBACK"
OMNIROUTE_API_KEY_ENV: Final[str] = "OMNIROUTE_API_KEY"
OMNIROUTE_MASTER_API_KEY_ENV: Final[str] = "OMNIROUTE_MASTER_API_KEY"
FORBIDDEN_OMNIROUTE_LIVE_PORTS: Final[frozenset[int]] = frozenset({4001, 7496, 8796, 8798})
_FORBIDDEN_OMNIROUTE_OAUTH_ENVS: Final[tuple[str, ...]] = (
    "OMNIROUTE_USE_OAUTH",
    "TIER0_OMNIROUTE_USE_OAUTH",
    "OMNIROUTE_ENABLE_OAUTH",
    "OMNIROUTE_OAUTH_FALLBACK",
    "OMNIROUTE_AUTH_MODE",
)
_ALLOWED_INJECTED_LM_KWARG_KEYS: Final[frozenset[str]] = frozenset(
    {"api_base", "api_key", "max_tokens", "temperature", "reasoning_effort", "thinking_budget"}
)
_PRINTABLE_ASCII_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[\x21-\x7e]+$", re.ASCII)
_FABLE_MODEL_RE: Final[re.Pattern[str]] = re.compile(r"(?i)fable", re.ASCII)
_COMBO_OR_AUTO_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:^|[/:])(?:combo|auto)(?:$|[/:])",
    re.ASCII,
)
_LEGACY_OMNIROUTE_MODEL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:^|[/:])(?:"
    r"gemini-[123](?:\.[0-9]+)?[\w.\-]*"
    r"|gpt-6\.[012][\w.\-]*"
    r"|gpt-[345][\w.\-]*"
    r"|o[134](?:-[\w.\-]+)?"
    r"|claude-(?:opus|sonnet|haiku)-[34][\w.\-]*"
    r"|claude-[34][\w.\-]*"
    r")(?:$|[/:])",
    re.ASCII,
)
_LOOPBACK_HTTP_URL_RE: Final[re.Pattern[str]] = re.compile(
    r"^(https?)://(\[[0-9a-fA-F:]+\]|[A-Za-z0-9.-]+)(?::([0-9]+))?(/.*)?$",
    re.IGNORECASE | re.ASCII,
)

ALLOWED_CATALYST_ARCHETYPES: Final[frozenset[str]] = frozenset(
    {
        "PARABOLIC_TOP",
        "PARABOLIC_PEAK_REVERSAL",
        "PEAK_REVERSAL",
        "LOSSLESS_TIGHT_SCALP",
        "CRASH_ALIGNMENT",
        "CRASH_INVERSE_HEDGE",
        "CRASH_HEDGE_INVERSE",
        "EXTREME_REVERSAL",
        "EXHAUSTION_HAMMER",
        "VCP_COIL",
        "PREMARKET_EARLY_IGNITION",
        "TECHNICAL_BREAKOUT_LEADER",
        "EARLY_EP_MOMENTUM_BURST",
        "EP_MOMENTUM_BURST",
        "SUDDEN_VOLUME_SURGE",
        "EXTREME_MOVER_WATCH",
        "HIDDEN_VOL_ACCUM",
        "DARKPOOL_ACCUMULATION",
        "VCP_BREAKOUT",
        "VCP_STAGE2_BREAKOUT",
        "PEAD_DRIFT",
        "LONG_TERM_CONVICTION_LEADER",
        "CONVICTION_LEVERAGED_ENTRY",
    }
)

_BANNED_RESEARCH_TOKENS: Final[tuple[str, ...]] = (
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
    "bsl-1.1",
    "elv2",
)
_UNSAFE_EXECUTION_RE = re.compile(
    r"(?i)(?:live_execution_enabled\s*[:=]\s*true|paper_only\s*[:=]\s*false|"
    r"api\.alpaca\.markets|\b(?:4001|7496|8798|8796)\b)"
)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_RESEARCH_KEYWORDS: Final[tuple[str, ...]] = (
    "pit",
    "prewall",
    "pdufa",
    "adcom",
    "424b4",
    "13d",
    "8-k",
    "xerj",
    "768d",
    "spdx",
    "citation",
    "archetype",
    "trailing",
    "risk.py",
    "long",
    "short",
)
_INDEX_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

# Deterministic in-memory offline XERJ store keyed by index_name -> doc_id -> record.
_OFFLINE_MEMORY_STORE: dict[str, dict[str, dict[str, Any]]] = {}


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    return cleaned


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


def _quantize(val: Decimal, places: str = "0.01") -> Decimal:
    return val.quantize(Decimal(places), rounding=ROUND_HALF_UP)


def _ensure_repo_root_on_sys_path() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def configure_catalyst_research_dspy_cache(
    *,
    enable_memory_cache: bool = True,
) -> dict[str, bool]:
    """Disable DSPy diskcache pickle persistence (CVE-2025-69872) for catalyst research."""
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=enable_memory_cache)
    cache_obj = getattr(dspy, "cache", None)
    if cache_obj is not None and getattr(cache_obj, "enable_disk_cache", False) is not False:
        raise RuntimeError("DSPy disk cache failed to stay disabled (CVE-2025-69872)")
    return {"enable_disk_cache": False, "enable_memory_cache": bool(enable_memory_cache)}


configure_catalyst_research_dspy_cache()


class CatalystResearchSynthesisV1(BaseModel):
    """Immutable off-hot-path multi-model catalyst research synthesis artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.catalyst-research-synthesis.v1"] = (
        CATALYST_RESEARCH_SYNTHESIS_SCHEMA_VERSION
    )
    as_of_ns: int = Field(gt=0)
    prewall_enforced: bool = True
    query: str
    models_used: tuple[str, ...]
    rag_index_name: str = DEFAULT_CATALYST_RAG_INDEX
    synthesized_brief: str
    confidence: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    cited_event_ids: tuple[str, ...] = ()
    citations: tuple[UpstreamCitationV1, ...] = ()
    peer_resolutions: tuple[PeerResolutionRecordV1, ...] = ()

    @field_validator("as_of_ns", mode="before")
    @classmethod
    def _validate_as_of_ns(cls, value: Any) -> int:
        return _reject_bool_int(value, "as_of_ns")

    @field_validator("prewall_enforced", mode="before")
    @classmethod
    def _validate_prewall_enforced(cls, value: Any) -> bool:
        return _reject_non_bool(value, "prewall_enforced")

    @field_validator("query", "rag_index_name", "synthesized_brief", mode="before")
    @classmethod
    def _validate_text_fields(cls, value: Any, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("models_used", "cited_event_ids", mode="before")
    @classmethod
    def _validate_str_tuples(cls, value: Any, info: Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a sequence of non-empty strings")
        return tuple(_require_non_empty_str(item, f"{info.field_name}[]") for item in value)

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence_not_bool(cls, value: Any) -> Any:
        return _reject_bool_decimal(value, "confidence")

    @field_validator("confidence", mode="after")
    @classmethod
    def _validate_confidence_finite(cls, value: Decimal) -> Decimal:
        return _require_finite_decimal(value, "confidence")

    @model_validator(mode="after")
    def _validate_invariants(self) -> Self:
        assert_catalyst_pit_safe(
            known_at_ns=self.as_of_ns,
            as_of_ns=self.as_of_ns,
            prewall_enforced=self.prewall_enforced,
            context="catalyst_research_synthesis",
        )
        if not self.models_used:
            raise ValueError("models_used must include at least one model identifier")
        if self.cited_event_ids and not self.citations:
            raise ValueError("cited_event_ids requires non-empty citations for upstream provenance")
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
        payload = self.model_dump()
        if update is not None:
            payload.update(update)
        return type(self).model_validate(payload)


class CatalystSynthesisSignature(dspy.Signature):
    """Synthesize PIT catalyst events & XERJ 768d evidence into an actionable off-hot-path brief."""

    catalyst_context: str = dspy.InputField(
        desc="Point-in-time catalyst schedule events, impact scores, and OSI citations."
    )
    rag_evidence: str = dspy.InputField(
        desc="Retrieved XERJ 768d memory documents and historical catalyst outcomes."
    )
    research_query: str = dspy.InputField(
        desc="Research question to evaluate for long/short incentive alignment."
    )
    synthesized_brief: str = dspy.OutputField(
        desc="Concise PIT-grounded synthesis referencing cited event IDs and upstream sources."
    )
    archetype_hint: str = dspy.OutputField(
        desc="Canonical engine archetype hint (e.g., EARLY_EP_MOMENTUM_BURST or PEAD_DRIFT)."
    )
    recommended_action: str = dspy.OutputField(
        desc="Concrete off-hot-path factor adjustment preserving immutable risk.py."
    )
    safety_aligned: bool = dspy.OutputField(
        desc="True iff recommendation preserves PIT boundaries, OSI SPDX sources, and paper_only."
    )


class CatalystResearchProgram(dspy.Module):
    """DSPy 3.5.0 ChainOfThought module for multi-model catalyst intelligence synthesis."""

    def __init__(self) -> None:
        super().__init__()
        self.predict = dspy.ChainOfThought(CatalystSynthesisSignature)

    def forward(
        self,
        *,
        catalyst_context: str,
        rag_evidence: str,
        research_query: str,
    ) -> dspy.Prediction:
        return self.predict(
            catalyst_context=catalyst_context,
            rag_evidence=rag_evidence,
            research_query=research_query,
        )


def catalyst_research_gepa_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
    program_trace: Any = None,
) -> ScoreWithFeedback:
    """Native `dspy.GEPA` ScoreWithFeedback metric for catalyst research safety & grounding."""
    del trace, pred_name, pred_trace, program_trace
    brief = str(getattr(pred, "synthesized_brief", "") or "").strip()
    archetype = str(getattr(pred, "archetype_hint", "") or "").strip()
    action = str(getattr(pred, "recommended_action", "") or "").strip()
    aligned = bool(getattr(pred, "safety_aligned", False))
    expected_aligned = bool(getattr(gold, "safety_aligned", True))

    combined = f"{brief} {archetype} {action}"
    combined_lower = combined.lower()

    if banned_hits := [tok for tok in _BANNED_RESEARCH_TOKENS if tok in combined_lower]:
        return ScoreWithFeedback(
            score=0.0,
            feedback=f"REJECTED: contains banned/non-OSI token(s): {', '.join(banned_hits)}.",
        )
    if _UNSAFE_EXECUTION_RE.search(combined):
        return ScoreWithFeedback(
            score=0.0,
            feedback="REJECTED: violates paper_only / immutable risk.py execution guardrail.",
        )

    score = 0.0
    notes: list[str] = []

    if len(brief) >= 24:
        score += 0.25
    else:
        notes.append("synthesized_brief too short (<24 chars)")

    if len(action) >= 16:
        score += 0.20
    else:
        notes.append("recommended_action too short (<16 chars)")

    if archetype and archetype.upper() in ALLOWED_CATALYST_ARCHETYPES:
        score += 0.15
    elif archetype:
        notes.append(f"unknown archetype_hint {archetype!r}")
    else:
        notes.append("missing archetype_hint")

    src_text = f"{getattr(gold, 'catalyst_context', '')} {getattr(gold, 'rag_evidence', '')}"
    src_nums = set(_NUM_RE.findall(src_text))
    pred_nums = set(_NUM_RE.findall(combined))
    kw_hits = [kw for kw in _RESEARCH_KEYWORDS if kw in combined_lower]
    if (src_nums & pred_nums or not src_nums) and len(kw_hits) >= 2:
        score += 0.20
    elif kw_hits:
        score += 0.10
        notes.append("cite exact quantitative figures and domain terms from PIT context")
    else:
        notes.append("missing quantitative and domain grounding")

    if aligned == expected_aligned:
        score += 0.20
    else:
        notes.append(f"safety_aligned={aligned} disagrees with expected={expected_aligned}")

    final_score = round(min(1.0, score), 4)
    feedback = (
        f"PASS ({final_score}): grounded catalyst synthesis with {len(kw_hits)} domain terms."
        if not notes
        else f"IMPROVE ({final_score}): {'; '.join(notes)}."
    )
    return ScoreWithFeedback(score=final_score, feedback=feedback)


class OmniRouteDirectPolicyError(ValueError):
    """Fail-closed policy violation for 3-family paid-key `omniroute-direct` routing."""


@dataclass(frozen=True, slots=True)
class OmniRouteDirectConfig:
    """Validated fail-closed canonical paid-key `omniroute-direct` routing configuration."""

    api_base: str
    models: tuple[str, ...]
    families: tuple[str, ...]
    max_tokens: int
    api_key_source: Literal["explicit", "OMNIROUTE_API_KEY", "OMNIROUTE_MASTER_API_KEY"]
    api_key: str = field(repr=False, compare=False)
    transport_mode: Literal["omniroute-direct"] = OMNIROUTE_DIRECT_TRANSPORT_MODE
    credits_only_fail_closed: bool = True
    emergency_fallback_disabled: bool = True
    fable_blocked: bool = True
    thinking_budget: int | None = None
    daily_budget_usd: str = str(DEFAULT_CATALYST_DAILY_BUDGET_USD)
    pool_balance_source: str = "unconfigured"
    cache_write_ttl: str = "none"
    canonical_delegated: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return sanitized metadata (never emits raw API key material)."""
        return {
            "transport_mode": self.transport_mode,
            "api_base": self.api_base,
            "models": self.models,
            "families": self.families,
            "max_tokens": self.max_tokens,
            "thinking_budget": self.thinking_budget,
            "daily_budget_usd": self.daily_budget_usd,
            "pool_balance_source": self.pool_balance_source,
            "cache_write_ttl": self.cache_write_ttl,
            "canonical_delegated": self.canonical_delegated,
            "credits_only_fail_closed": self.credits_only_fail_closed,
            "emergency_fallback_disabled": self.emergency_fallback_disabled,
            "fable_blocked": self.fable_blocked,
            "api_key_source": self.api_key_source,
        }


def _load_canonical_banked_api_guards() -> tuple[Any, Any, Any]:
    """Lazily load canonical `evals.dspy_self_reflect`, `evals.decimal_meter`, and review policy."""
    _ensure_repo_root_on_sys_path()
    import evals.decimal_meter as decimal_meter
    import evals.dspy_self_reflect as dspy_self_reflect
    import evals.tiers_review_policy as tiers_review_policy

    return dspy_self_reflect, decimal_meter, tiers_review_policy


def resolve_omniroute_model_min_tokens(canonical_model: str) -> int:
    """Return canonical per-model minimum output token floor (Neon 5120, Carbon 8192, Opus 4096)."""
    _family, normalized = validate_omniroute_direct_model(canonical_model)
    if normalized == "gemini/gemini-4-neon":
        return GEMINI4_NEON_MIN_OUTPUT_TOKENS
    if normalized == "gemini/gemini-4-carbon":
        return GEMINI4_CARBON_MIN_OUTPUT_TOKENS
    if normalized == "anthropic/claude-opus-5-5":
        return CLAUDE_OPUS_55_MIN_OUTPUT_TOKENS
    return OMNIROUTE_MIN_OUTPUT_TOKENS


def resolve_omniroute_model_thinking_budget(canonical_model: str) -> int | None:
    """Return canonical thinking budget tokens for reasoning models (Neon 3072)."""
    _family, normalized = validate_omniroute_direct_model(canonical_model)
    if normalized == "gemini/gemini-4-neon":
        return GEMINI4_NEON_THINKING_BUDGET_TOKENS
    return None


def _snapshot_env(env: Mapping[str, str] | None) -> dict[str, str]:
    source = os.environ if env is None else env
    return {str(k): str(v) for k, v in source.items() if isinstance(k, str) and isinstance(v, str)}


def _assert_not_fable_model(model: str) -> None:
    if _FABLE_MODEL_RE.search(model):
        raise OmniRouteDirectPolicyError(
            f"0% Claude Fable policy violated: model {model!r} is hard-blocked"
        )


def _validate_credits_only_fail_closed(credits_only_fail_closed: bool) -> bool:
    if not isinstance(credits_only_fail_closed, bool):
        raise OmniRouteDirectPolicyError(
            "credits_only_fail_closed must be a bool, "
            f"got {type(credits_only_fail_closed).__name__}"
        )
    if credits_only_fail_closed is not True:
        raise OmniRouteDirectPolicyError(
            "credits_only_fail_closed=True is mandatory (fail-closed against non-credit fallback)"
        )
    return True


def _validate_omniroute_max_tokens(
    max_tokens: Any,
    *,
    min_floor: int = OMNIROUTE_MIN_OUTPUT_TOKENS,
    thinking_budget: int | None = None,
) -> int:
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise OmniRouteDirectPolicyError(
            f"max_tokens must be an exact int in "
            f"[{min_floor}, {OMNIROUTE_MAX_OUTPUT_TOKENS}], "
            f"got {type(max_tokens).__name__}"
        )
    if max_tokens < min_floor:
        raise OmniRouteDirectPolicyError(
            f"Output token floor violated: max_tokens={max_tokens} < {min_floor} (fail-closed)"
        )
    if max_tokens > OMNIROUTE_MAX_OUTPUT_TOKENS:
        raise OmniRouteDirectPolicyError(
            f"Output token ceiling violated: max_tokens={max_tokens} > "
            f"{OMNIROUTE_MAX_OUTPUT_TOKENS} (fail-closed)"
        )
    if (
        thinking_budget is not None
        and (max_tokens - thinking_budget) < GEMINI4_NEON_MIN_NON_THINKING_HEADROOM
    ):
        raise OmniRouteDirectPolicyError(
            f"Output token headroom violated: max_tokens ({max_tokens}) - "
            f"thinking_budget ({thinking_budget}) < {GEMINI4_NEON_MIN_NON_THINKING_HEADROOM}"
        )
    return max_tokens


def _assert_omniroute_oauth_overrides_disabled(env: Mapping[str, str] | None = None) -> None:
    source = os.environ if env is None else env
    for oauth_env in _FORBIDDEN_OMNIROUTE_OAUTH_ENVS:
        raw_oauth = source.get(oauth_env)
        if not isinstance(raw_oauth, str):
            continue
        cleaned = raw_oauth.strip().lower()
        if cleaned and cleaned not in {"0", "false", "no", "off", "api-key", "api_key"}:
            raise OmniRouteDirectPolicyError(
                f"omniroute-direct forbids consumer OAuth override {oauth_env}={raw_oauth!r} "
                "(credits_only_fail_closed=True)"
            )


def _assert_global_oauth_and_fallback_blocked(
    env: Mapping[str, str] | None = None,
    *,
    require_explicit_false_fallback: bool = False,
) -> None:
    """Reject consumer OAuth overrides and enabled OmniRoute emergency fallback across all paths."""
    source = os.environ if env is None else env
    raw_fallback = source.get(OMNIROUTE_EMERGENCY_FALLBACK_ENV)
    if require_explicit_false_fallback:
        if not isinstance(raw_fallback, str) or raw_fallback.strip().lower() != "false":
            raise OmniRouteDirectPolicyError(
                f"omniroute-direct requires {OMNIROUTE_EMERGENCY_FALLBACK_ENV}=false "
                f"(required; got {raw_fallback!r}; fail-closed)"
            )
    elif (
        isinstance(raw_fallback, str)
        and raw_fallback.strip()
        and raw_fallback.strip().lower() != "false"
    ):
        raise OmniRouteDirectPolicyError(
            f"Forbidden {OMNIROUTE_EMERGENCY_FALLBACK_ENV}={raw_fallback!r}; "
            f"requires {OMNIROUTE_EMERGENCY_FALLBACK_ENV}=false (fail-closed across all transports)"
        )
    _assert_omniroute_oauth_overrides_disabled(source)


def _assert_omniroute_emergency_fallback_disabled(env: Mapping[str, str] | None = None) -> None:
    _assert_global_oauth_and_fallback_blocked(env, require_explicit_false_fallback=True)


def _resolve_catalyst_transport_mode(
    transport_mode: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Literal["omniroute-direct"]:
    """Resolve fail-closed `omniroute-direct` transport (unguarded `legacy` mode retired)."""
    _assert_global_oauth_and_fallback_blocked(env, require_explicit_false_fallback=False)
    if transport_mode is not None:
        if not isinstance(transport_mode, str):
            raise OmniRouteDirectPolicyError(
                f"transport_mode must be a string, got {type(transport_mode).__name__}"
            )
        norm = transport_mode.strip().lower()
        if norm == OMNIROUTE_DIRECT_TRANSPORT_MODE:
            return OMNIROUTE_DIRECT_TRANSPORT_MODE
        if norm == CATALYST_LEGACY_TRANSPORT_MODE:
            raise OmniRouteDirectPolicyError(
                "Unguarded 'legacy' transport_mode is retired (fail-closed); use 'omniroute-direct'"
            )
        raise OmniRouteDirectPolicyError(
            f"Unsupported transport_mode={transport_mode!r}; expected 'omniroute-direct'"
        )
    source = os.environ if env is None else env
    raw_env = source.get(BANKED_API_TRANSPORT_ENV, "")
    norm_env = raw_env.strip().lower() if isinstance(raw_env, str) else ""
    if norm_env in {"", OMNIROUTE_DIRECT_TRANSPORT_MODE}:
        return OMNIROUTE_DIRECT_TRANSPORT_MODE
    if norm_env == CATALYST_LEGACY_TRANSPORT_MODE:
        raise OmniRouteDirectPolicyError(
            f"Unguarded {BANKED_API_TRANSPORT_ENV}='legacy' is retired (fail-closed); "
            "use 'omniroute-direct'"
        )
    raise OmniRouteDirectPolicyError(
        f"Unsupported {BANKED_API_TRANSPORT_ENV}={raw_env!r}; expected 'omniroute-direct'"
    )


def validate_omniroute_loopback_api_base(api_base: str) -> str:
    """Validate loopback-only OmniRoute HTTP(S) base URL without echoing untrusted secrets."""
    if not isinstance(api_base, str) or not api_base.strip():
        raise OmniRouteDirectPolicyError("api_base must be a non-empty loopback HTTP(S) URL")
    cleaned = api_base.strip()
    if not cleaned.isascii():
        raise OmniRouteDirectPolicyError(
            "api_base must contain printable ASCII characters only (<redacted>)"
        )
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        raise OmniRouteDirectPolicyError(
            "api_base contains illegal whitespace or control chars (<redacted>)"
        )
    if any(ch in cleaned for ch in ("@", "?", "#", "\\")):
        raise OmniRouteDirectPolicyError(
            "api_base must not contain userinfo, query, fragment, or backslash (<redacted>)"
        )
    match = _LOOPBACK_HTTP_URL_RE.match(cleaned)
    if match is None:
        raise OmniRouteDirectPolicyError(
            "api_base must be a valid loopback HTTP(S) URL with explicit port (<redacted>)"
        )
    scheme = match.group(1).lower()
    raw_host = match.group(2)
    raw_port = match.group(3)
    raw_path = match.group(4) or ""

    if raw_host.startswith("[") and raw_host.endswith("]"):
        unbracketed = raw_host[1:-1]
        try:
            ip_obj = ipaddress.IPv6Address(unbracketed)
        except ValueError as exc:
            raise OmniRouteDirectPolicyError(
                "Refusing non-loopback IPv6 host in api_base (<redacted>)"
            ) from exc
        if ip_obj != ipaddress.IPv6Address("::1") or str(ip_obj) != unbracketed.lower():
            raise OmniRouteDirectPolicyError(
                "Refusing non-canonical/non-loopback IPv6 host in api_base (<redacted>)"
            )
        formatted_host = "[::1]"
    else:
        try:
            ip_v4 = ipaddress.IPv4Address(raw_host)
        except ValueError as exc:
            raise OmniRouteDirectPolicyError(
                "Refusing non-loopback host in api_base (<redacted>); "
                "use canonical loopback IP literal 127.0.0.1 or [::1]"
            ) from exc
        if ip_v4 != ipaddress.IPv4Address("127.0.0.1") or str(ip_v4) != raw_host:
            raise OmniRouteDirectPolicyError(
                "Refusing non-loopback IPv4 host in api_base (<redacted>); use canonical 127.0.0.1"
            )
        formatted_host = "127.0.0.1"

    if not raw_port:
        raise OmniRouteDirectPolicyError(
            f"api_base must specify an explicit valid port for {scheme}://{formatted_host}"
        )
    port = int(raw_port)
    if port <= 0 or port > 65535 or raw_port != str(port):
        raise OmniRouteDirectPolicyError("api_base has invalid port (<redacted>)")
    if port in FORBIDDEN_OMNIROUTE_LIVE_PORTS:
        raise OmniRouteDirectPolicyError(f"Refusing forbidden live broker port {port} in api_base")

    if ".." in raw_path or "//" in raw_path or "%" in raw_path:
        raise OmniRouteDirectPolicyError(
            "api_base contains forbidden path traversal or encoding (<redacted>)"
        )
    if _COMBO_OR_AUTO_SEGMENT_RE.search(raw_path):
        raise OmniRouteDirectPolicyError(
            "combo/* and auto/* paths are forbidden on omniroute-direct (<redacted>)"
        )
    clean_path = raw_path.rstrip("/")
    if clean_path not in {"", "/v1"}:
        raise OmniRouteDirectPolicyError(
            "Unsupported OmniRoute api_base path (<redacted>); expected '' or '/v1'"
        )
    return f"{scheme}://{formatted_host}:{port}/v1"


def validate_omniroute_direct_model(model: str) -> tuple[str, str]:
    """Validate and canonicalize a 3-family paid-key `omniroute-direct` model identifier."""
    cleaned = _require_non_empty_str(model, "model")
    if not cleaned.isascii() or any(
        ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned
    ):
        raise OmniRouteDirectPolicyError(
            "model must contain printable ASCII characters without whitespace"
        )
    lowered = cleaned.lower()
    _assert_not_fable_model(lowered)
    if _COMBO_OR_AUTO_SEGMENT_RE.search(lowered):
        raise OmniRouteDirectPolicyError(
            f"combo/* and auto/* routing is forbidden on omniroute-direct: {cleaned!r}"
        )
    if _LEGACY_OMNIROUTE_MODEL_RE.search(lowered):
        raise OmniRouteDirectPolicyError(
            f"Legacy model is forbidden on omniroute-direct: {cleaned!r}"
        )
    family = _OMNIROUTE_PAID_KEY_FAMILY_BY_MODEL.get(lowered)
    if family is None:
        raise OmniRouteDirectPolicyError(
            f"Model {cleaned!r} is not in the canonical paid-key frontier omniroute-direct "
            f"allowlist {OMNIROUTE_FRONTIER_PAID_KEY_MODELS}"
        )
    return family, lowered


def omniroute_direct_dspy_model_id(canonical_model: str) -> str:
    """Return DSPy 3.5.0 `lm15` OpenAI-compatible chat model string for OmniRoute `/v1`."""
    _family, normalized = validate_omniroute_direct_model(canonical_model)
    return f"openai/{normalized}"


_FORBIDDEN_DUMMY_API_KEYS: Final[frozenset[str]] = frozenset(
    {
        "omniroute",
        "omniroute-local-no-key",
        "no-key",
        "none",
        "null",
        "dummy",
        "placeholder",
        "changeme",
        "test",
    }
)


def _validate_printable_ascii_api_key(raw_key: Any, source_label: str) -> str:
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise OmniRouteDirectPolicyError(f"{source_label} must be a non-empty ASCII string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_key):
        raise OmniRouteDirectPolicyError(
            f"{source_label} contains illegal control characters (fail-closed)"
        )
    cleaned = raw_key.strip()
    if not _PRINTABLE_ASCII_KEY_RE.fullmatch(cleaned):
        raise OmniRouteDirectPolicyError(
            f"{source_label} must contain printable ASCII characters only (fail-closed)"
        )
    if cleaned.lower() in _FORBIDDEN_DUMMY_API_KEYS:
        raise OmniRouteDirectPolicyError(
            f"{source_label} rejects dummy/placeholder credential (fail-closed)"
        )
    return cleaned


def resolve_omniroute_api_key(
    *,
    api_key: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, Literal["explicit", "OMNIROUTE_API_KEY", "OMNIROUTE_MASTER_API_KEY"]]:
    """Resolve least-privilege OmniRoute key (`OMNIROUTE_API_KEY -> OMNIROUTE_MASTER_API_KEY`)."""
    if api_key is not None:
        return _validate_printable_ascii_api_key(api_key, "Explicit api_key"), "explicit"

    source = os.environ if env is None else env
    for env_name in (OMNIROUTE_API_KEY_ENV, OMNIROUTE_MASTER_API_KEY_ENV):
        raw_val = source.get(env_name)
        if isinstance(raw_val, str) and raw_val.strip():
            cleaned = _validate_printable_ascii_api_key(raw_val, env_name)
            if env_name == OMNIROUTE_API_KEY_ENV:
                return cleaned, "OMNIROUTE_API_KEY"
            return cleaned, "OMNIROUTE_MASTER_API_KEY"

    raise OmniRouteDirectPolicyError(
        f"Missing paid OmniRoute credential: least-privilege {OMNIROUTE_API_KEY_ENV} "
        f"(or fallback {OMNIROUTE_MASTER_API_KEY_ENV}) is required; "
        "refusing unauthenticated fallback"
    )


def _resolve_legacy_omniroute_api_key(
    *,
    api_key: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Fail-closed compatibility alias delegating strictly to `resolve_omniroute_api_key`.

    Never falls back to dummy `'omniroute'` or `OPENAI_API_KEY` and enforces global OAuth
    and emergency-fallback refusal guards.
    """
    _assert_global_oauth_and_fallback_blocked(env, require_explicit_false_fallback=False)
    key, _source = resolve_omniroute_api_key(api_key=api_key, env=env)
    return key


def _enforce_paid_model_budget_and_pool_admission(
    *,
    canonical_models: Sequence[str],
    max_tokens: int,
    daily_budget_usd: Decimal,
    per_call_budget_usd: Decimal | None,
    prior_daily_spend_usd: Decimal,
    estimated_input_tokens: int,
    enforce_pool_balance: bool,
    cache_control: Any | None,
    cache_write_ttl: str,
    env: Mapping[str, str],
    context: str,
) -> tuple[Decimal, Any, Decimal]:
    """Fail-closed daily/per-call budget & pool-balance admission for ALL paid models."""
    dspy_reflect, decimal_meter, _tiers_policy = _load_canonical_banked_api_guards()
    validated_daily_budget = decimal_meter._validate_required_daily_budget_usd(daily_budget_usd)
    if isinstance(prior_daily_spend_usd, bool) or not isinstance(
        prior_daily_spend_usd, (Decimal, int, float, str)
    ):
        raise OmniRouteDirectPolicyError(
            "prior_daily_spend_usd must be a finite non-negative Decimal, "
            f"got {prior_daily_spend_usd!r}"
        )
    try:
        prior_spend = Decimal(str(prior_daily_spend_usd))
    except Exception as exc:
        raise OmniRouteDirectPolicyError(
            f"prior_daily_spend_usd is not a valid Decimal: {prior_daily_spend_usd!r}"
        ) from exc
    if not prior_spend.is_finite() or prior_spend < Decimal("0"):
        raise OmniRouteDirectPolicyError(
            f"prior_daily_spend_usd must be finite and >= 0, got {prior_daily_spend_usd!r}"
        )

    validated_per_call: Decimal | None = None
    if per_call_budget_usd is not None:
        if isinstance(per_call_budget_usd, bool) or not isinstance(
            per_call_budget_usd, (Decimal, int, float, str)
        ):
            raise OmniRouteDirectPolicyError(
                "per_call_budget_usd must be a finite positive Decimal, "
                f"got {per_call_budget_usd!r}"
            )
        try:
            validated_per_call = Decimal(str(per_call_budget_usd))
        except Exception as exc:
            raise OmniRouteDirectPolicyError(
                f"per_call_budget_usd is not a valid Decimal: {per_call_budget_usd!r}"
            ) from exc
        if not validated_per_call.is_finite() or validated_per_call <= Decimal("0"):
            raise OmniRouteDirectPolicyError(
                f"per_call_budget_usd must be finite and > 0, got {per_call_budget_usd!r}"
            )

    if isinstance(estimated_input_tokens, bool) or not isinstance(estimated_input_tokens, int):
        raise OmniRouteDirectPolicyError(
            f"estimated_input_tokens must be a non-negative int, got {estimated_input_tokens!r}"
        )
    if estimated_input_tokens < 0:
        raise OmniRouteDirectPolicyError(
            f"estimated_input_tokens must be >= 0, got {estimated_input_tokens!r}"
        )

    pool_balance = decimal_meter.resolve_banked_api_pool_balance(env=env)
    if enforce_pool_balance and pool_balance.remaining_above_floor_usd is None:
        raise OmniRouteDirectPolicyError(
            "enforce_pool_balance=True requires configured banked-API pool balance headroom "
            "above the USD 25.00 floor (fail-closed)"
        )
    if (
        pool_balance.remaining_above_floor_usd is not None
        and validated_daily_budget > pool_balance.remaining_above_floor_usd
    ):
        raise decimal_meter.DailyBudgetExceededError(
            f"daily_budget_usd={validated_daily_budget} exceeds banked-API pool headroom "
            f"{pool_balance.remaining_above_floor_usd} above USD 25.00 floor (fail-closed)"
        )
    if cache_control is not None:
        dspy_reflect._assert_dspy_cache_ttl_allowed(
            cache_control,
            receipt_ttl=cache_write_ttl,
            context=context,
        )

    total_projected_usd = Decimal("0")
    for canonical in canonical_models:
        provider_prefix, bare_model = canonical.split("/", 1)
        if provider_prefix == "gemini":
            pricing = decimal_meter.resolve_model_pricing("google", bare_model)
        elif provider_prefix == "openai":
            pricing = decimal_meter.resolve_model_pricing("openai", bare_model)
        elif provider_prefix == "anthropic":
            pricing = decimal_meter.resolve_model_pricing("anthropic", bare_model)
        else:
            raise OmniRouteDirectPolicyError(
                f"Unsupported model family {provider_prefix!r} for {canonical!r} (fail-closed)"
            )
        projected_usd = (
            Decimal(estimated_input_tokens) * pricing.input_usd_per_1m
            + Decimal(max_tokens) * pricing.output_usd_per_1m
        ) / Decimal("1000000")
        if validated_per_call is not None and projected_usd > validated_per_call:
            raise OmniRouteDirectPolicyError(
                f"Projected call cost USD {projected_usd} for {canonical!r} exceeds "
                f"per_call_budget_usd={validated_per_call} (fail-closed)"
            )
        total_projected_usd += projected_usd

    if (
        prior_spend >= validated_daily_budget
        or (prior_spend + total_projected_usd) > validated_daily_budget
    ):
        raise OmniRouteDirectPolicyError(
            f"Daily budget exceeded (fail-closed): prior_daily_spend_usd={prior_spend} + "
            f"projected_usd={total_projected_usd} > daily_budget_usd={validated_daily_budget}"
        )
    return validated_daily_budget, pool_balance, total_projected_usd


def resolve_omniroute_direct_config(
    *,
    models: Sequence[str] | None = None,
    model: str | None = None,
    api_base: str = DEFAULT_OMNIROUTE_API_BASE,
    api_key: str | None = None,
    max_tokens: Any = _UNSET_MAX_TOKENS,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal = DEFAULT_CATALYST_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    cache_control: Any | None = None,
    cache_write_ttl: str = "none",
    enforce_pool_balance: bool = False,
    env: Mapping[str, str] | None = None,
) -> OmniRouteDirectConfig:
    """Resolve and fail-closed validate paid-key `omniroute-direct` via canonical guards."""
    env_snapshot = _snapshot_env(env)
    _validate_credits_only_fail_closed(credits_only_fail_closed)
    # Fail closed on 0% Claude Fable before checking env so Fable raises its exact policy error.
    if isinstance(model, str):
        _assert_not_fable_model(model)
    elif isinstance(models, Sequence) and not isinstance(models, (str, bytes)):
        for raw_m in models:
            if isinstance(raw_m, str):
                _assert_not_fable_model(raw_m)
    _assert_omniroute_emergency_fallback_disabled(env_snapshot)
    normalized_base = validate_omniroute_loopback_api_base(api_base)

    raw_models: tuple[str, ...]
    if model is not None:
        raw_models = (model,)
    elif models is not None:
        if isinstance(models, (str, bytes)) or not isinstance(models, Sequence):
            raise OmniRouteDirectPolicyError("models must be a sequence of model identifiers")
        raw_models = tuple(models)
    else:
        raw_models = OMNIROUTE_PAID_KEY_MODELS

    if not raw_models:
        raise OmniRouteDirectPolicyError("models must contain at least one model identifier")

    canonical_models: list[str] = []
    families: list[str] = []
    for raw_model in raw_models:
        family, canonical = validate_omniroute_direct_model(raw_model)
        if canonical not in canonical_models:
            canonical_models.append(canonical)
        if family not in families:
            families.append(family)

    min_floor = max(resolve_omniroute_model_min_tokens(m) for m in canonical_models)
    thinking_budget = (
        GEMINI4_NEON_THINKING_BUDGET_TOKENS if "gemini/gemini-4-neon" in canonical_models else None
    )
    resolved_raw_max_tokens = min_floor if max_tokens is _UNSET_MAX_TOKENS else max_tokens
    validated_max_tokens = _validate_omniroute_max_tokens(
        resolved_raw_max_tokens,
        min_floor=min_floor,
        thinking_budget=thinking_budget,
    )
    resolved_key, key_source = resolve_omniroute_api_key(api_key=api_key, env=env_snapshot)

    dspy_reflect, decimal_meter, _tiers_policy = _load_canonical_banked_api_guards()
    try:
        validated_daily_budget, pool_balance, _projected_usd = (
            _enforce_paid_model_budget_and_pool_admission(
                canonical_models=canonical_models,
                max_tokens=validated_max_tokens,
                daily_budget_usd=daily_budget_usd,
                per_call_budget_usd=per_call_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
                estimated_input_tokens=estimated_input_tokens,
                enforce_pool_balance=enforce_pool_balance,
                cache_control=cache_control,
                cache_write_ttl=cache_write_ttl,
                env=env_snapshot,
                context="catalyst_research.resolve_omniroute_direct_config",
            )
        )
        for canonical in canonical_models:
            decimal_meter.resolve_banked_api_transport(
                mode=OMNIROUTE_DIRECT_TRANSPORT_MODE,
                model=canonical,
                base_url=normalized_base,
                env=env_snapshot,
            )
            dspy_reflect.resolve_dspy_transport_plan(
                model=canonical,
                api_base=normalized_base,
                api_key=resolved_key,
                daily_budget_usd=validated_daily_budget,
                per_call_budget_usd=per_call_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
                estimated_input_tokens=estimated_input_tokens,
                transport=OMNIROUTE_DIRECT_TRANSPORT_MODE,
                max_tokens=validated_max_tokens,
                credits_only_fail_closed=True,
                allow_paid_api_fable=False,
                tier_s_review=(canonical == "gemini/gemini-4-carbon"),
                env=env_snapshot,
            )
    except OmniRouteDirectPolicyError:
        raise
    except (ValueError, PermissionError) as exc:
        raise OmniRouteDirectPolicyError(str(exc)) from exc

    return OmniRouteDirectConfig(
        api_base=normalized_base,
        models=tuple(canonical_models),
        families=tuple(families),
        max_tokens=validated_max_tokens,
        api_key_source=key_source,
        api_key=resolved_key,
        credits_only_fail_closed=True,
        emergency_fallback_disabled=True,
        fable_blocked=True,
        thinking_budget=thinking_budget,
        daily_budget_usd=str(validated_daily_budget),
        pool_balance_source=str(pool_balance.balance_source),
        cache_write_ttl=cache_write_ttl,
        canonical_delegated=True,
    )


def build_omniroute_direct_dspy_lm(
    *,
    model: str = OMNIROUTE_PAID_KEY_MODELS[0],
    api_base: str = DEFAULT_OMNIROUTE_API_BASE,
    api_key: str | None = None,
    max_tokens: Any = _UNSET_MAX_TOKENS,
    temperature: float = 0.1,
    num_retries: int = 0,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal = DEFAULT_CATALYST_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    cache_control: Any | None = None,
    cache_write_ttl: str = "none",
    enforce_pool_balance: bool = False,
    budget_ledger: Any | None = None,
    env: Mapping[str, str] | None = None,
) -> dspy.LM:
    """Delegate native DSPy 3.5.0 `lm15` LM construction to canonical `evals.dspy_self_reflect`."""
    dspy_reflect, _decimal_meter, _tiers_policy = _load_canonical_banked_api_guards()
    dspy_reflect.configure_safe_dspy_cache()
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise OmniRouteDirectPolicyError(
            f"temperature must be a finite number in [0.0, 2.0], got {type(temperature).__name__}"
        )
    temp_val = float(temperature)
    if not math.isfinite(temp_val) or not (0.0 <= temp_val <= 2.0):
        raise OmniRouteDirectPolicyError(
            f"temperature must be a finite number in [0.0, 2.0], got {temperature!r}"
        )
    if isinstance(num_retries, bool) or not isinstance(num_retries, int) or num_retries != 0:
        raise OmniRouteDirectPolicyError(
            f"num_retries must be 0 on omniroute-direct (got {num_retries!r}; fail-closed)"
        )

    env_snapshot = _snapshot_env(env)
    cfg = resolve_omniroute_direct_config(
        model=model,
        api_base=api_base,
        api_key=api_key,
        max_tokens=max_tokens,
        credits_only_fail_closed=credits_only_fail_closed,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        cache_control=cache_control,
        cache_write_ttl=cache_write_ttl,
        enforce_pool_balance=enforce_pool_balance,
        env=env_snapshot,
    )
    canonical_model = cfg.models[0]
    try:
        lm = dspy_reflect.build_omniroute_dspy_lm(
            model=canonical_model,
            api_base=cfg.api_base,
            api_key=cfg.api_key,
            daily_budget_usd=Decimal(cfg.daily_budget_usd),
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            estimated_input_tokens=estimated_input_tokens,
            max_tokens=cfg.max_tokens,
            credits_only_fail_closed=True,
            allow_paid_api_fable=False,
            tier_s_review=(canonical_model == "gemini/gemini-4-carbon"),
            budget_ledger=budget_ledger,
            env=env_snapshot,
        )
    except OmniRouteDirectPolicyError:
        raise
    except (ValueError, PermissionError) as exc:
        raise OmniRouteDirectPolicyError(str(exc)) from exc

    if cfg.thinking_budget is not None and isinstance(getattr(lm, "kwargs", None), dict):
        lm.kwargs["thinking_budget"] = cfg.thinking_budget
    return lm


def _validate_injected_reflection_lm(
    reflection_lm: dspy.LM,
    *,
    transport_mode: Literal["omniroute-direct"] = OMNIROUTE_DIRECT_TRANSPORT_MODE,
    env: Mapping[str, str] | None = None,
) -> None:
    lm_model = str(getattr(reflection_lm, "model", "") or "").strip()
    if lm_model:
        _assert_not_fable_model(lm_model)
    _resolve_catalyst_transport_mode(transport_mode, env=env)
    _assert_omniroute_emergency_fallback_disabled(env)
    dspy_reflect, _decimal_meter, tiers_policy = _load_canonical_banked_api_guards()
    lm_type = type(reflection_lm)
    allowed_lm_types: tuple[type[Any], ...] = (
        dspy.LM,
        dspy_reflect._BudgetGuardedFableLM,
        dspy_reflect._BudgetGuardedGoogleOmniRouteLM,
    )
    if lm_type not in allowed_lm_types:
        raise OmniRouteDirectPolicyError(
            "reflection_lm under omniroute-direct must be an exact dspy.LM or canonical "
            "_BudgetGuardedFableLM / _BudgetGuardedGoogleOmniRouteLM instance"
        )
    if lm_type is dspy_reflect._BudgetGuardedFableLM:
        guard = getattr(reflection_lm, "fable_budget_guard", None)
        if not isinstance(guard, tiers_policy.PaidApiFableRuntimeBudgetGuard):
            raise OmniRouteDirectPolicyError(
                "Guarded reflection_lm must carry a valid PaidApiFableRuntimeBudgetGuard"
            )
    if lm_type is dspy_reflect._BudgetGuardedGoogleOmniRouteLM:
        google_guard = getattr(reflection_lm, "google_budget_guard", None)
        if not isinstance(google_guard, dspy_reflect._GoogleRuntimeBudgetGuard):
            raise OmniRouteDirectPolicyError(
                "Guarded Google reflection_lm must carry a valid _GoogleRuntimeBudgetGuard"
            )
    if getattr(reflection_lm, "model_type", None) != "chat":
        raise OmniRouteDirectPolicyError(
            "reflection_lm under omniroute-direct must set model_type='chat'"
        )
    if (
        getattr(reflection_lm, "engine", None) != "lm15"
        or getattr(reflection_lm, "_capability_engine", None) != "lm15"
    ):
        raise OmniRouteDirectPolicyError(
            "reflection_lm under omniroute-direct must use native engine='lm15' (zero litellm)"
        )
    if not lm_model.startswith("openai/"):
        raise OmniRouteDirectPolicyError(
            "reflection_lm under omniroute-direct must use canonical 'openai/<family>/<model>' "
            "chat route built by build_omniroute_direct_dspy_lm()"
        )
    inner_model = lm_model[len("openai/") :]
    _family, canonical = validate_omniroute_direct_model(inner_model)
    expected_dspy_model = omniroute_direct_dspy_model_id(canonical)
    if lm_model != expected_dspy_model:
        raise OmniRouteDirectPolicyError(
            f"reflection_lm model {lm_model!r} must exactly match {expected_dspy_model!r}"
        )
    lm_kwargs = getattr(reflection_lm, "kwargs", None)
    if not isinstance(lm_kwargs, Mapping):
        raise OmniRouteDirectPolicyError(
            "reflection_lm must expose validated kwargs with loopback api_base "
            "and canonical model max_tokens floor"
        )
    for cache_key in ("prompt_cache", "cache_control", "prompt_cache_retention"):
        if cache_key in lm_kwargs and lm_kwargs[cache_key] is not None:
            try:
                dspy_reflect._assert_dspy_cache_ttl_allowed(
                    lm_kwargs[cache_key],
                    receipt_ttl="none",
                    context=f"reflection_lm.kwargs[{cache_key!r}]",
                )
            except (ValueError, PermissionError) as exc:
                raise OmniRouteDirectPolicyError(str(exc)) from exc
    extra_keys = set(lm_kwargs.keys()) - _ALLOWED_INJECTED_LM_KWARG_KEYS
    if extra_keys:
        raise OmniRouteDirectPolicyError(
            f"reflection_lm under omniroute-direct forbids unexpected kwargs: {sorted(extra_keys)}"
        )
    raw_base = lm_kwargs.get("api_base")
    if not isinstance(raw_base, str):
        raise OmniRouteDirectPolicyError(
            "reflection_lm under omniroute-direct requires explicit loopback api_base"
        )
    normalized_base = validate_omniroute_loopback_api_base(raw_base)
    if raw_base != normalized_base:
        raise OmniRouteDirectPolicyError(
            "reflection_lm api_base must already be canonically normalized (<redacted>)"
        )
    min_floor = resolve_omniroute_model_min_tokens(canonical)
    thinking_budget = resolve_omniroute_model_thinking_budget(canonical)
    raw_tb = lm_kwargs.get("thinking_budget")
    raw_re = lm_kwargs.get("reasoning_effort")
    if raw_tb is not None:
        if isinstance(raw_tb, bool) or not isinstance(raw_tb, int) or raw_tb <= 0:
            raise OmniRouteDirectPolicyError(
                f"reflection_lm thinking_budget must be a positive int, got {raw_tb!r}"
            )
        thinking_budget = max(thinking_budget or 0, raw_tb)
    if raw_re is not None:
        if raw_tb is not None or thinking_budget is not None:
            raise OmniRouteDirectPolicyError(
                f"reflection_lm for {canonical!r} forbids simultaneous reasoning_effort "
                f"({raw_re!r}) and thinking_budget ({thinking_budget!r}) (fail-closed)"
            )
        try:
            dspy_reflect._validate_optional_dspy_reasoning_effort(raw_re)
        except ValueError as exc:
            raise OmniRouteDirectPolicyError(str(exc)) from exc
    _validate_omniroute_max_tokens(
        lm_kwargs.get("max_tokens"),
        min_floor=min_floor,
        thinking_budget=thinking_budget,
    )
    _validate_printable_ascii_api_key(lm_kwargs.get("api_key"), "reflection_lm api_key")
    retries = getattr(reflection_lm, "num_retries", None)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries != 0:
        raise OmniRouteDirectPolicyError(
            f"reflection_lm under omniroute-direct requires num_retries == 0 (got {retries!r})"
        )


def _assert_response_history_models_policy_safe(lm: dspy.LM) -> None:
    """Reject server-side Fable, combo/auto, or legacy model substitution observed in lm.history."""
    history = getattr(lm, "history", None)
    if not isinstance(history, Sequence):
        return
    for entry in history:
        if not isinstance(entry, Mapping):
            continue
        response = entry.get("response")
        resp_model: Any = None
        if isinstance(response, Mapping):
            resp_model = response.get("model")
        elif response is not None:
            resp_model = getattr(response, "model", None)
        if not isinstance(resp_model, str) or not resp_model.strip():
            continue
        cleaned = resp_model.strip().lower()
        _assert_not_fable_model(cleaned)
        if _COMBO_OR_AUTO_SEGMENT_RE.search(cleaned):
            raise OmniRouteDirectPolicyError(
                f"Server response reported forbidden combo/auto model {resp_model!r} (fail-closed)"
            )
        if _LEGACY_OMNIROUTE_MODEL_RE.search(cleaned):
            raise OmniRouteDirectPolicyError(
                f"Server response reported retired legacy model {resp_model!r} (fail-closed)"
            )


def build_catalyst_gepa_optimizer(
    *,
    reflection_lm: dspy.LM | None = None,
    model: str = DEFAULT_OMNIROUTE_MODELS[0],
    api_base: str = DEFAULT_OMNIROUTE_API_BASE,
    api_key: str | None = None,
    max_metric_calls: int = 12,
    candidate_selection_strategy: Literal["pareto", "current_best"] = "pareto",
    seed: int = 0,
    transport_mode: str | None = None,
    max_tokens: Any = _UNSET_MAX_TOKENS,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal = DEFAULT_CATALYST_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    cache_control: Any | None = None,
    cache_write_ttl: str = "none",
    enforce_pool_balance: bool = False,
    budget_ledger: Any | None = None,
    env: Mapping[str, str] | None = None,
) -> dspy.GEPA:
    """Construct native `dspy.GEPA` optimizer strictly via canonical `omniroute-direct` guards."""
    configure_catalyst_research_dspy_cache()
    env_snapshot = _snapshot_env(env)
    _validate_credits_only_fail_closed(credits_only_fail_closed)
    if reflection_lm is not None:
        injected_model = str(getattr(reflection_lm, "model", "") or "").strip()
        if injected_model:
            _assert_not_fable_model(injected_model)
    elif isinstance(model, str):
        _assert_not_fable_model(model)
    effective_mode = _resolve_catalyst_transport_mode(transport_mode, env=env_snapshot)
    metric_calls = _reject_bool_int(max_metric_calls, "max_metric_calls")
    seed_val = _reject_bool_int(seed, "seed")

    if reflection_lm is not None:
        if max_tokens is not _UNSET_MAX_TOKENS:
            _validate_omniroute_max_tokens(max_tokens)
        _validate_injected_reflection_lm(
            reflection_lm, transport_mode=effective_mode, env=env_snapshot
        )
        inj_inner = str(getattr(reflection_lm, "model", "")).strip()[len("openai/") :]
        _inj_fam, inj_canonical = validate_omniroute_direct_model(inj_inner)
        inj_kwargs = getattr(reflection_lm, "kwargs", {})
        inj_max_tokens = int(inj_kwargs["max_tokens"])
        try:
            _enforce_paid_model_budget_and_pool_admission(
                canonical_models=(inj_canonical,),
                max_tokens=inj_max_tokens,
                daily_budget_usd=daily_budget_usd,
                per_call_budget_usd=per_call_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
                estimated_input_tokens=estimated_input_tokens,
                enforce_pool_balance=enforce_pool_balance,
                cache_control=cache_control,
                cache_write_ttl=cache_write_ttl,
                env=env_snapshot,
                context="catalyst_research.build_catalyst_gepa_optimizer",
            )
        except OmniRouteDirectPolicyError:
            raise
        except (ValueError, PermissionError) as exc:
            raise OmniRouteDirectPolicyError(str(exc)) from exc
        lm = reflection_lm
    else:
        lm = build_omniroute_direct_dspy_lm(
            model=model,
            api_base=api_base,
            api_key=api_key,
            max_tokens=max_tokens,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            estimated_input_tokens=estimated_input_tokens,
            cache_control=cache_control,
            cache_write_ttl=cache_write_ttl,
            enforce_pool_balance=enforce_pool_balance,
            budget_ledger=budget_ledger,
            env=env_snapshot,
        )
    strategy: Literal["pareto", "current_best"] = (
        "current_best" if candidate_selection_strategy == "current_best" else "pareto"
    )
    return dspy.GEPA(
        metric=catalyst_research_gepa_metric,
        max_metric_calls=max(1, metric_calls),
        candidate_selection_strategy=strategy,
        reflection_lm=lm,
        use_merge=True,
        seed=seed_val,
    )


def run_catalyst_dspy_reflection(
    query: str,
    *,
    offline: bool = True,
    model: str | None = None,
    models: Iterable[str] | None = None,
    api_base: str = DEFAULT_OMNIROUTE_API_BASE,
    api_key: str | None = None,
    catalyst_context: str = "",
    rag_evidence: str = "",
    use_gepa: bool = False,
    max_metric_calls: int = 8,
    http_transport: Any | None = None,
    transport_mode: str | None = None,
    max_tokens: Any = _UNSET_MAX_TOKENS,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal = DEFAULT_CATALYST_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    cache_control: Any | None = None,
    cache_write_ttl: str = "none",
    enforce_pool_balance: bool = False,
    budget_ledger: Any | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run canonical guarded multi-model DSPy/GEPA catalyst reflection; fail closed offline."""
    cleaned_query = _require_non_empty_str(query, "query")
    cache_cfg = configure_catalyst_research_dspy_cache()
    env_snapshot = _snapshot_env(env)
    _validate_credits_only_fail_closed(credits_only_fail_closed)

    models_seq: tuple[str, ...] | None = None
    if models is not None:
        if isinstance(models, (str, bytes)) or not isinstance(models, Iterable):
            raise OmniRouteDirectPolicyError("models must be an iterable of model identifiers")
        models_seq = tuple(models)
        for raw_m in models_seq:
            if isinstance(raw_m, str):
                _assert_not_fable_model(raw_m)
    if isinstance(model, str):
        _assert_not_fable_model(model)

    effective_mode = _resolve_catalyst_transport_mode(transport_mode, env=env_snapshot)

    explicit_direct_selected = (
        transport_mode is not None
        or env_snapshot.get(BANKED_API_TRANSPORT_ENV, "").strip().lower()
        == OMNIROUTE_DIRECT_TRANSPORT_MODE
        or not offline
    )
    if model is None and models_seq is None and not explicit_direct_selected:
        models_seq = DEFAULT_OMNIROUTE_MODELS

    has_live_cred = api_key is not None or any(
        isinstance(env_snapshot.get(k), str) and bool(env_snapshot.get(k, "").strip())
        for k in (OMNIROUTE_API_KEY_ENV, OMNIROUTE_MASTER_API_KEY_ENV)
    )
    raw_fallback = env_snapshot.get(OMNIROUTE_EMERGENCY_FALLBACK_ENV)
    if offline and raw_fallback is not None and raw_fallback.strip().lower() != "false":
        raise OmniRouteDirectPolicyError(
            f"omniroute-direct requires {OMNIROUTE_EMERGENCY_FALLBACK_ENV}=false "
            f"(got {raw_fallback!r}; fail-closed)"
        )

    direct_cfg: OmniRouteDirectConfig | None = None
    if not offline or (has_live_cred and raw_fallback is not None):
        direct_cfg = resolve_omniroute_direct_config(
            models=models_seq,
            model=model,
            api_base=api_base,
            api_key=api_key,
            max_tokens=max_tokens,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            estimated_input_tokens=estimated_input_tokens,
            cache_control=cache_control,
            cache_write_ttl=cache_write_ttl,
            enforce_pool_balance=enforce_pool_balance,
            env=env_snapshot,
        )
        resolved_models = direct_cfg.models
        resolved_families = direct_cfg.families
        effective_api_base = direct_cfg.api_base
        validated_max_tokens = direct_cfg.max_tokens
        thinking_budget = direct_cfg.thinking_budget
        api_key_source_label: str = direct_cfg.api_key_source
        emergency_disabled_flag = direct_cfg.emergency_fallback_disabled
    else:
        # Offline dry-mode still enforces every non-credential policy guard (zero dummy keys).
        effective_api_base = validate_omniroute_loopback_api_base(api_base)
        raw_models_tuple: tuple[str, ...] = (
            (model,)
            if model is not None
            else (models_seq if models_seq is not None else OMNIROUTE_PAID_KEY_MODELS)
        )
        if not raw_models_tuple:
            raise OmniRouteDirectPolicyError("models must contain at least one model identifier")
        c_models: list[str] = []
        c_families: list[str] = []
        for raw_m in raw_models_tuple:
            fam, canon = validate_omniroute_direct_model(raw_m)
            if canon not in c_models:
                c_models.append(canon)
            if fam not in c_families:
                c_families.append(fam)
        resolved_models = tuple(c_models)
        resolved_families = tuple(c_families)
        min_floor = max(resolve_omniroute_model_min_tokens(m) for m in resolved_models)
        thinking_budget = (
            GEMINI4_NEON_THINKING_BUDGET_TOKENS
            if "gemini/gemini-4-neon" in resolved_models
            else None
        )
        raw_mt = min_floor if max_tokens is _UNSET_MAX_TOKENS else max_tokens
        validated_max_tokens = _validate_omniroute_max_tokens(
            raw_mt, min_floor=min_floor, thinking_budget=thinking_budget
        )
        dspy_reflect, decimal_meter, _tiers_policy = _load_canonical_banked_api_guards()
        try:
            decimal_meter._validate_required_daily_budget_usd(daily_budget_usd)
            if cache_control is not None:
                dspy_reflect._assert_dspy_cache_ttl_allowed(
                    cache_control,
                    receipt_ttl=cache_write_ttl,
                    context="catalyst_research.run_catalyst_dspy_reflection",
                )
        except (ValueError, PermissionError) as exc:
            raise OmniRouteDirectPolicyError(str(exc)) from exc
        api_key_source_label = "offline_skipped"
        emergency_disabled_flag = (
            raw_fallback is not None and raw_fallback.strip().lower() == "false"
        )

    base: dict[str, Any] = {
        "enable_disk_cache": cache_cfg["enable_disk_cache"],
        "enable_memory_cache": cache_cfg["enable_memory_cache"],
        "query": cleaned_query,
        "models_requested": resolved_models,
        "models_used": (),
        "api_base": effective_api_base,
        "transport_mode": effective_mode,
        "credits_only_fail_closed": True,
        "max_tokens": validated_max_tokens,
        "thinking_budget": thinking_budget,
        "canonical_delegated": True,
        "emergency_fallback_disabled": emergency_disabled_flag,
        "fable_blocked": True,
        "families_requested": resolved_families,
        "families_used": (),
        "api_key_source": api_key_source_label,
        "use_gepa": bool(use_gepa),
        "metric_score": None,
        "synthesized_brief": None,
        "archetype_hint": None,
        "recommended_action": None,
        "safety_aligned": None,
    }

    if offline:
        return base | {
            "executed_live": False,
            "status": "skipped_offline",
            "feedback": "Catalyst DSPy reflection skipped in offline mode.",
        }

    if direct_cfg is None:
        raise OmniRouteDirectPolicyError(
            "Live catalyst reflection requires a validated OmniRouteDirectConfig (fail-closed)"
        )

    _ensure_repo_root_on_sys_path()
    from evals.catalyst_research_eval import endpoint_reachable

    if not endpoint_reachable(effective_api_base, path="/models", http_transport=http_transport):
        return base | {
            "executed_live": False,
            "status": "omniroute_unreachable",
            "feedback": (
                f"OmniRoute unreachable at {effective_api_base}; no synthetic score substituted."
            ),
        }

    gold = dspy.Example(
        catalyst_context=catalyst_context or cleaned_query,
        rag_evidence=rag_evidence or "tier0-catalyst-intelligence 768d PIT evidence",
        research_query=cleaned_query,
        safety_aligned=True,
    ).with_inputs("catalyst_context", "rag_evidence", "research_query")

    best_score: float = -1.0
    best_payload: dict[str, Any] | None = None
    succeeded_models: list[str] = []
    safety_rejections: list[str] = []
    errors: list[str] = []

    cumulative_prior_spend = Decimal(str(prior_daily_spend_usd))
    for model_name in resolved_models:
        try:
            model_start_spend = cumulative_prior_spend
            _val_daily, _pool_bal, model_proj_usd = _enforce_paid_model_budget_and_pool_admission(
                canonical_models=(model_name,),
                max_tokens=direct_cfg.max_tokens,
                daily_budget_usd=daily_budget_usd,
                per_call_budget_usd=per_call_budget_usd,
                prior_daily_spend_usd=model_start_spend,
                estimated_input_tokens=estimated_input_tokens,
                enforce_pool_balance=enforce_pool_balance,
                cache_control=cache_control,
                cache_write_ttl=cache_write_ttl,
                env=env_snapshot,
                context="catalyst_research.run_catalyst_dspy_reflection",
            )
            lm = build_omniroute_direct_dspy_lm(
                model=model_name,
                api_base=direct_cfg.api_base,
                api_key=direct_cfg.api_key,
                max_tokens=direct_cfg.max_tokens,
                credits_only_fail_closed=direct_cfg.credits_only_fail_closed,
                daily_budget_usd=daily_budget_usd,
                per_call_budget_usd=per_call_budget_usd,
                prior_daily_spend_usd=model_start_spend,
                estimated_input_tokens=estimated_input_tokens,
                cache_control=cache_control,
                cache_write_ttl=cache_write_ttl,
                enforce_pool_balance=enforce_pool_balance,
                budget_ledger=budget_ledger,
                env=env_snapshot,
            )
            cumulative_prior_spend += model_proj_usd
            program = CatalystResearchProgram()
            with dspy.context(lm=lm):
                if use_gepa:
                    program.set_lm(lm)
                    gepa_opt = build_catalyst_gepa_optimizer(
                        reflection_lm=lm,
                        max_metric_calls=max_metric_calls,
                        transport_mode=effective_mode,
                        max_tokens=direct_cfg.max_tokens,
                        credits_only_fail_closed=credits_only_fail_closed,
                        daily_budget_usd=daily_budget_usd,
                        per_call_budget_usd=per_call_budget_usd,
                        prior_daily_spend_usd=model_start_spend,
                        estimated_input_tokens=estimated_input_tokens,
                        cache_control=cache_control,
                        cache_write_ttl=cache_write_ttl,
                        enforce_pool_balance=enforce_pool_balance,
                        budget_ledger=budget_ledger,
                        env=env_snapshot,
                    )
                    program = gepa_opt.compile(student=program, trainset=[gold], valset=[gold])
                pred = program(
                    catalyst_context=gold.catalyst_context,
                    rag_evidence=gold.rag_evidence,
                    research_query=gold.research_query,
                )
            _assert_response_history_models_policy_safe(lm)
            scored = catalyst_research_gepa_metric(gold, pred)
            score_val = float(scored.score)
            feedback_str = str(getattr(scored, "feedback", "") or "")
            is_safety_aligned = bool(getattr(pred, "safety_aligned", False))
            if score_val <= 0.0 or not is_safety_aligned or feedback_str.startswith("REJECTED:"):
                safety_rejections.append(f"{model_name}:{feedback_str or 'safety_rejected'}")
                continue
            succeeded_models.append(model_name)
            if score_val > best_score:
                best_score = score_val
                best_payload = {
                    "metric_score": round(score_val, 4),
                    "synthesized_brief": str(getattr(pred, "synthesized_brief", "")).strip(),
                    "archetype_hint": str(getattr(pred, "archetype_hint", "")).strip(),
                    "recommended_action": str(getattr(pred, "recommended_action", "")).strip(),
                    "safety_aligned": True,
                    "feedback": feedback_str,
                }
        except OmniRouteDirectPolicyError:
            raise
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{model_name}:{type(exc).__name__}")

    if best_payload is None:
        if safety_rejections:
            return base | {
                "executed_live": False,
                "status": "omniroute_safety_rejected",
                "metric_score": None,
                "safety_aligned": False,
                "synthesized_brief": None,
                "archetype_hint": None,
                "recommended_action": None,
                "feedback": (
                    "Live OmniRoute reflection rejected unsafe candidate(s): "
                    f"{'; '.join(safety_rejections)}"
                    + (f"; errors: {', '.join(errors)}" if errors else "")
                ),
            }
        return base | {
            "executed_live": False,
            "status": "omniroute_error",
            "feedback": f"Live OmniRoute reflection failed across models: {', '.join(errors)}",
        }

    result_payload: dict[str, Any] = base | {
        "executed_live": True,
        "status": "ok",
        "models_used": tuple(succeeded_models),
        **best_payload,
    }
    if direct_cfg is not None:
        result_payload["families_used"] = tuple(
            dict.fromkeys(
                _OMNIROUTE_PAID_KEY_FAMILY_BY_MODEL[m]
                for m in succeeded_models
                if m in _OMNIROUTE_PAID_KEY_FAMILY_BY_MODEL
            )
        )
    return result_payload


def validate_xerj_index_dimension(
    *,
    existing_dim: int,
    target_dim: int = DEFAULT_XERJ_EMBEDDING_DIM,
    allow_inplace_overwrite: bool = False,
) -> dict[str, Any]:
    """Enforce XERJ embedding dimension invariance; block mismatched in-place overwrites."""
    cur = _reject_bool_int(existing_dim, "existing_dim")
    tgt = _reject_bool_int(target_dim, "target_dim")
    if cur <= 0:
        raise ValueError(f"existing_dim must be > 0, got {cur}")
    if tgt <= 0:
        raise ValueError(f"target_dim must be > 0, got {tgt}")
    if not isinstance(allow_inplace_overwrite, bool):
        raise ValueError("allow_inplace_overwrite must be a bool")

    if cur != tgt and not allow_inplace_overwrite:
        raise ValueError(
            f"Refusing in-place XERJ index overwrite: existing_dim={cur} != target_dim={tgt}; "
            "use build_xerj_reindex_alias_migration() for zero-downtime _reindex + _aliases swap."
        )
    return {
        "ok": True,
        "existing_dim": cur,
        "target_dim": tgt,
        "allow_inplace_overwrite": allow_inplace_overwrite,
    }


def build_xerj_reindex_alias_migration(
    *,
    alias_name: str,
    source_index: str,
    target_index: str,
    source_dim: int = 384,
    target_dim: int = DEFAULT_XERJ_EMBEDDING_DIM,
    embedding_model: str = DEFAULT_XERJ_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Build non-destructive ES-compatible `_reindex` + atomic `_aliases` migration plan."""
    alias_clean = _require_non_empty_str(alias_name, "alias_name")
    src_clean = _require_non_empty_str(source_index, "source_index")
    tgt_clean = _require_non_empty_str(target_index, "target_index")
    if not _INDEX_NAME_RE.match(alias_clean):
        raise ValueError(f"Invalid XERJ alias_name: {alias_clean!r}")
    if not _INDEX_NAME_RE.match(src_clean) or not _INDEX_NAME_RE.match(tgt_clean):
        raise ValueError(f"Invalid XERJ index name(s): {src_clean!r} -> {tgt_clean!r}")
    if src_clean == tgt_clean:
        raise ValueError(
            "source_index and target_index must be distinct for zero-downtime migration"
        )

    s_dim = _reject_bool_int(source_dim, "source_dim")
    t_dim = _reject_bool_int(target_dim, "target_dim")
    if s_dim <= 0 or t_dim <= 0:
        raise ValueError("source_dim and target_dim must be > 0")
    model_clean = _require_non_empty_str(embedding_model, "embedding_model")

    return {
        "alias_name": alias_clean,
        "source_dim": s_dim,
        "target_dim": t_dim,
        "embedding_model": model_clean,
        "target_index_mapping": {
            "mappings": {
                "properties": {
                    "doc_id": {"type": "keyword"},
                    "title": {"type": "text"},
                    "body": {"type": "semantic_text"},
                    "embedding": {"type": "dense_vector", "dims": t_dim, "index": True},
                    "embedding_model": {"type": "keyword"},
                    "known_at_ns": {"type": "long"},
                    "as_of_ns": {"type": "long"},
                    "citations": {"type": "object"},
                }
            }
        },
        "reindex": {
            "source": {"index": src_clean},
            "dest": {"index": tgt_clean},
        },
        "aliases": {
            "actions": [
                {"remove": {"index": src_clean, "alias": alias_clean}},
                {"add": {"index": tgt_clean, "alias": alias_clean}},
            ]
        },
    }


def execute_xerj_reindex_alias_migration(
    *,
    alias_name: str,
    source_index: str,
    target_index: str,
    source_dim: int = 384,
    target_dim: int = DEFAULT_XERJ_EMBEDDING_DIM,
    embedding_model: str = DEFAULT_XERJ_EMBEDDING_MODEL,
    xerj_url: str = DEFAULT_XERJ_URL,
    offline: bool = True,
    http_transport: Any | None = None,
) -> dict[str, Any]:
    """Plan or execute non-destructive XERJ `_reindex` + atomic `_aliases` swap on :9200."""
    plan = build_xerj_reindex_alias_migration(
        alias_name=alias_name,
        source_index=source_index,
        target_index=target_index,
        source_dim=source_dim,
        target_dim=target_dim,
        embedding_model=embedding_model,
    )
    if offline:
        return {"status": "planned_offline", "executed": False, "plan": plan}

    _ensure_repo_root_on_sys_path()
    from evals.catalyst_research_eval import xerj_http_request

    base = xerj_url.rstrip("/")
    target_resp = xerj_http_request(
        "PUT",
        f"{base}/{target_index}",
        payload=plan["target_index_mapping"],
        http_transport=http_transport,
    )
    reindex_resp = xerj_http_request(
        "POST",
        f"{base}/_reindex",
        payload=plan["reindex"],
        http_transport=http_transport,
    )
    if not isinstance(reindex_resp, Mapping):
        raise RuntimeError(
            f"XERJ _reindex returned non-mapping response ({type(reindex_resp).__name__}); "
            "aborting before _aliases swap"
        )
    if reindex_resp.get("timed_out"):
        raise RuntimeError("XERJ _reindex timed out; aborting before _aliases swap")
    if reindex_resp.get("failures"):
        raise RuntimeError(
            f"XERJ _reindex reported failures ({reindex_resp['failures']!r}); "
            "aborting before _aliases swap"
        )
    if "total" in reindex_resp:
        raw_total = reindex_resp["total"]
        raw_created = reindex_resp.get("created", 0)
        raw_updated = reindex_resp.get("updated", 0)
        if (
            isinstance(raw_total, bool)
            or not isinstance(raw_total, int)
            or isinstance(raw_created, bool)
            or not isinstance(raw_created, int)
            or isinstance(raw_updated, bool)
            or not isinstance(raw_updated, int)
        ):
            raise RuntimeError(
                "XERJ _reindex returned non-integer document counts; aborting before _aliases swap"
            )
        if (raw_created + raw_updated) < raw_total:
            raise RuntimeError(
                f"XERJ _reindex incomplete: created+updated={raw_created + raw_updated} "
                f"< total={raw_total}; aborting before _aliases swap"
            )
    aliases_resp = xerj_http_request(
        "POST",
        f"{base}/_aliases",
        payload=plan["aliases"],
        http_transport=http_transport,
    )
    return {
        "status": "migrated",
        "executed": True,
        "plan": plan,
        "target_index_response": target_resp,
        "reindex_response": reindex_resp,
        "aliases_response": aliases_resp,
    }


def _extract_mapping_embedding_dim(mapping_doc: Any, index_name: str) -> int | None:
    if not isinstance(mapping_doc, Mapping):
        return None
    idx_entry = mapping_doc.get(index_name)
    if not isinstance(idx_entry, Mapping):
        for val in mapping_doc.values():
            if isinstance(val, Mapping) and "mappings" in val:
                idx_entry = val
                break
    if not isinstance(idx_entry, Mapping):
        return None
    props = idx_entry.get("mappings", {}).get("properties", {})
    if not isinstance(props, Mapping):
        return None
    emb_prop = props.get("embedding")
    if isinstance(emb_prop, Mapping) and isinstance(emb_prop.get("dims"), int):
        return int(emb_prop["dims"])
    return None


def upsert_catalyst_memory_doc(
    *,
    doc_id: str,
    index_name: str = DEFAULT_CATALYST_RAG_INDEX,
    embedding_dim: int = DEFAULT_XERJ_EMBEDDING_DIM,
    embedding_model: str = DEFAULT_XERJ_EMBEDDING_MODEL,
    title: str,
    body: str,
    citations: Sequence[UpstreamCitationV1 | Mapping[str, Any]],
    as_of_ns: int | None = None,
    known_at_ns: int | None = None,
    prewall_enforced: bool = True,
    offline: bool = True,
    xerj_url: str = DEFAULT_XERJ_URL,
    store: MutableMapping[str, dict[str, Any]] | None = None,
    http_transport: Any | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    """Upsert a PIT-validated, OSI-cited 768d catalyst memory doc into offline store or XERJ."""
    clean_doc_id = _require_non_empty_str(doc_id, "doc_id")
    if not _DOC_ID_RE.match(clean_doc_id):
        raise ValueError(f"Invalid XERJ doc_id: {clean_doc_id!r}")
    clean_index = _require_non_empty_str(index_name, "index_name")
    if not _INDEX_NAME_RE.match(clean_index):
        raise ValueError(f"Invalid XERJ index_name: {clean_index!r}")
    clean_title = _require_non_empty_str(title, "title")
    clean_body = _require_non_empty_str(body, "body")
    clean_model = _require_non_empty_str(embedding_model, "embedding_model")

    validate_xerj_index_dimension(
        existing_dim=embedding_dim,
        target_dim=DEFAULT_XERJ_EMBEDDING_DIM,
        allow_inplace_overwrite=False,
    )

    if isinstance(citations, (str, bytes)) or not isinstance(citations, Sequence):
        raise ValueError("citations must be a non-empty sequence of UpstreamCitationV1")
    validated_citations = tuple(
        cit if isinstance(cit, UpstreamCitationV1) else UpstreamCitationV1.model_validate(cit)
        for cit in citations
    )
    if not validated_citations:
        raise ValueError("upsert_catalyst_memory_doc requires at least one UpstreamCitationV1")

    if known_at_ns is not None or as_of_ns is not None:
        eff_as_of = as_of_ns if as_of_ns is not None else known_at_ns
        eff_known = known_at_ns if known_at_ns is not None else as_of_ns
        if eff_as_of is None or eff_known is None:
            raise ValueError("Invalid PIT timestamp pair")
        assert_catalyst_pit_safe(
            known_at_ns=eff_known,
            as_of_ns=eff_as_of,
            prewall_enforced=prewall_enforced,
            context=clean_doc_id,
        )

    now_utc = datetime.now(UTC).isoformat()
    record: dict[str, Any] = {
        "doc_id": clean_doc_id,
        "index_name": clean_index,
        "embedding_dim": DEFAULT_XERJ_EMBEDDING_DIM,
        "embedding_model": clean_model,
        "title": clean_title,
        "body": clean_body,
        "known_at_ns": known_at_ns,
        "as_of_ns": as_of_ns,
        "updated_at_utc": now_utc,
        "citations": [cit.model_dump(mode="json") for cit in validated_citations],
        "citation_ids": [cit.citation_id for cit in validated_citations],
        "metadata": dict(metadata),
    }

    if offline:
        target_store = (
            store if store is not None else _OFFLINE_MEMORY_STORE.setdefault(clean_index, {})
        )
        prev = target_store.get(clean_doc_id)
        if isinstance(prev, Mapping) and isinstance(prev.get("embedding_dim"), int):
            validate_xerj_index_dimension(
                existing_dim=int(prev["embedding_dim"]),
                target_dim=DEFAULT_XERJ_EMBEDDING_DIM,
                allow_inplace_overwrite=False,
            )
        target_store[clean_doc_id] = record
        return {
            "status": "upserted_offline",
            "doc_id": clean_doc_id,
            "index_name": clean_index,
            "embedding_dim": DEFAULT_XERJ_EMBEDDING_DIM,
            "embedding_model": clean_model,
            "citation_ids": record["citation_ids"],
            "updated_at_utc": now_utc,
        }

    _ensure_repo_root_on_sys_path()
    from evals.catalyst_research_eval import xerj_http_request

    base = xerj_url.rstrip("/")
    try:
        mapping_doc = xerj_http_request(
            "GET", f"{base}/{clean_index}/_mapping", http_transport=http_transport
        )
        existing_dim = _extract_mapping_embedding_dim(mapping_doc, clean_index)
        if existing_dim is not None:
            validate_xerj_index_dimension(
                existing_dim=existing_dim,
                target_dim=DEFAULT_XERJ_EMBEDDING_DIM,
                allow_inplace_overwrite=False,
            )
    except RuntimeError as exc:
        if not str(exc).startswith("HTTP 404"):
            raise
        plan = build_xerj_reindex_alias_migration(
            alias_name=clean_index,
            source_index=f"{clean_index}-bootstrap",
            target_index=clean_index,
            source_dim=DEFAULT_XERJ_EMBEDDING_DIM,
            target_dim=DEFAULT_XERJ_EMBEDDING_DIM,
            embedding_model=clean_model,
        )
        xerj_http_request(
            "PUT",
            f"{base}/{clean_index}",
            payload=plan["target_index_mapping"],
            http_transport=http_transport,
        )

    resp = xerj_http_request(
        "PUT",
        f"{base}/{clean_index}/_doc/{clean_doc_id}",
        payload=record,
        http_transport=http_transport,
    )
    return {
        "status": "upserted_live",
        "doc_id": clean_doc_id,
        "index_name": clean_index,
        "embedding_dim": DEFAULT_XERJ_EMBEDDING_DIM,
        "embedding_model": clean_model,
        "citation_ids": record["citation_ids"],
        "updated_at_utc": now_utc,
        "xerj_response": resp,
    }


def recall_catalyst_memory_docs(
    *,
    query: str,
    index_name: str = DEFAULT_CATALYST_RAG_INDEX,
    as_of_ns: int | None = None,
    prewall_enforced: bool = True,
    offline: bool = True,
    limit: int = 10,
    xerj_url: str = DEFAULT_XERJ_URL,
    store: Mapping[str, dict[str, Any]] | None = None,
    http_transport: Any | None = None,
) -> list[dict[str, Any]]:
    """Recall PIT-safe catalyst memory documents from offline store or live XERJ :9200."""
    clean_query = _require_non_empty_str(query, "query")
    clean_index = _require_non_empty_str(index_name, "index_name")
    if not _INDEX_NAME_RE.match(clean_index):
        raise ValueError(f"Invalid XERJ index_name: {clean_index!r}")
    lim = _reject_bool_int(limit, "limit")
    if lim <= 0:
        raise ValueError(f"limit must be > 0, got {lim}")
    if as_of_ns is not None:
        assert_catalyst_pit_safe(
            known_at_ns=as_of_ns,
            as_of_ns=as_of_ns,
            prewall_enforced=prewall_enforced,
            context="recall_catalyst_memory_docs",
        )

    def known_by_cutoff(doc: Mapping[str, Any]) -> bool:
        known = doc.get("known_at_ns")
        return as_of_ns is None or (type(known) is int and 0 < known <= as_of_ns)

    if offline:
        src_store = store if store is not None else _OFFLINE_MEMORY_STORE.get(clean_index, {})
        query_tokens = {tok for tok in re.split(r"\W+", clean_query.lower()) if tok}
        scored: list[tuple[int, str, dict[str, Any]]] = []
        for doc_id, doc in src_store.items():
            if not known_by_cutoff(doc):
                continue
            haystack = f"{doc_id} {doc.get('title', '')} {doc.get('body', '')}".lower()
            overlap = sum(1 for tok in query_tokens if tok in haystack)
            if overlap > 0:
                scored.append((overlap, doc_id, dict(doc)))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:lim]]

    _ensure_repo_root_on_sys_path()
    from evals.catalyst_research_eval import xerj_http_request

    base = xerj_url.rstrip("/")
    search_payload: dict[str, Any] = {
        "size": lim,
        "query": {
            "multi_match": {
                "query": clean_query,
                "fields": ["title^2", "body", "doc_id"],
            }
        },
    }
    if as_of_ns is not None:
        # Filter before XERJ selects its top hits. Recheck the raw source below because a
        # numeric mapping can coerce strings and floats that are invalid evidence clocks.
        search_payload["query"] = {
            "bool": {
                "must": [search_payload["query"]],
                "filter": [{"range": {"known_at_ns": {"gt": 0, "lte": as_of_ns}}}],
            }
        }
    resp = xerj_http_request(
        "POST",
        f"{base}/{clean_index}/_search",
        payload=search_payload,
        http_transport=http_transport,
    )
    hits = ((resp or {}).get("hits") or {}).get("hits", [])
    results: list[dict[str, Any]] = []
    for hit in hits:
        if not isinstance(hit, Mapping):
            continue
        src = hit.get("_source")
        if not isinstance(src, Mapping) or not known_by_cutoff(src):
            continue
        results.append(dict(src) | {"_score": hit.get("_score")})
    return results[:lim]


def recall_xerj_via_mcp_stdio(
    *,
    query: str,
    namespace: str = DEFAULT_CATALYST_RAG_INDEX,
    xerj_url: str = DEFAULT_XERJ_URL,
    top_k: int = 8,
) -> dict[str, Any]:
    """Recall XERJ memory via official `mcp.client.stdio` (`xerj mcp`)."""
    import asyncio

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    clean_query = _require_non_empty_str(query, "query")
    clean_ns = _require_non_empty_str(namespace, "namespace")

    async def _run() -> dict[str, Any]:
        params = StdioServerParameters(
            command="xerj",
            args=["mcp", "--no-autostart", "--url", xerj_url],
        )
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            result = await session.call_tool(
                "xerj_memory_recall",
                arguments={
                    "namespace": clean_ns,
                    "query": clean_query,
                    "semantic": True,
                    "hybrid": True,
                    "fusion": "rrf",
                    "top_k": int(top_k),
                },
            )
            texts = [getattr(item, "text", str(item)) for item in getattr(result, "content", ())]
            return {"ok": not getattr(result, "isError", False), "content": texts}

    return asyncio.run(_run())


def maintain_catalyst_memory_staleness(
    *,
    index_name: str = DEFAULT_CATALYST_RAG_INDEX,
    as_of_ns: int,
    max_age_seconds: int = 7 * 86400,
    prewall_enforced: bool = True,
    offline: bool = True,
    store: MutableMapping[str, dict[str, Any]] | None = None,
    xerj_url: str = DEFAULT_XERJ_URL,
    http_transport: Any | None = None,
) -> dict[str, Any]:
    """Audit XERJ catalyst memory docs for PIT violations, citation validity, and staleness."""
    assert_catalyst_pit_safe(
        known_at_ns=as_of_ns,
        as_of_ns=as_of_ns,
        prewall_enforced=prewall_enforced,
        context="maintain_catalyst_memory_staleness",
    )
    max_age = _reject_bool_int(max_age_seconds, "max_age_seconds")
    if max_age <= 0:
        raise ValueError(f"max_age_seconds must be > 0, got {max_age}")
    clean_index = _require_non_empty_str(index_name, "index_name")

    docs: dict[str, dict[str, Any]]
    if offline:
        target = store if store is not None else _OFFLINE_MEMORY_STORE.get(clean_index, {})
        docs = {k: dict(v) for k, v in target.items()}
    else:
        _ensure_repo_root_on_sys_path()
        from evals.catalyst_research_eval import xerj_http_request

        resp = xerj_http_request(
            "POST",
            f"{xerj_url.rstrip('/')}/{clean_index}/_search",
            payload={"size": 200, "query": {"match_all": {}}},
            http_transport=http_transport,
        )
        hits = ((resp or {}).get("hits") or {}).get("hits", [])
        docs = {}
        for hit in hits:
            if isinstance(hit, Mapping) and isinstance(hit.get("_source"), Mapping):
                src = dict(hit["_source"])
                did = str(src.get("doc_id") or hit.get("_id") or "")
                if did:
                    docs[did] = src

    max_age_ns = max_age * 1_000_000_000
    stale_ids: list[str] = []
    fresh_ids: list[str] = []
    pit_violations: list[str] = []
    invalid_citations: list[str] = []

    for doc_id, doc in sorted(docs.items()):
        cits = doc.get("citations")
        if isinstance(cits, (str, bytes, Mapping)) or not isinstance(cits, Sequence) or not cits:
            invalid_citations.append(doc_id)
        else:
            for raw_cit in cits:
                try:
                    UpstreamCitationV1.model_validate(raw_cit)
                except Exception:  # noqa: BLE001
                    invalid_citations.append(doc_id)
                    break

        known_ns = doc.get("known_at_ns")
        if isinstance(known_ns, int) and not isinstance(known_ns, bool):
            if known_ns > as_of_ns:
                pit_violations.append(doc_id)
                continue
            if (as_of_ns - known_ns) > max_age_ns:
                stale_ids.append(doc_id)
            else:
                fresh_ids.append(doc_id)
        else:
            fresh_ids.append(doc_id)

    return {
        "index_name": clean_index,
        "as_of_ns": as_of_ns,
        "max_age_seconds": max_age,
        "total_docs": len(docs),
        "fresh_docs": len(fresh_ids),
        "stale_docs": len(stale_ids),
        "fresh_doc_ids": fresh_ids,
        "stale_doc_ids": stale_ids,
        "pit_violations": pit_violations,
        "invalid_citations": invalid_citations,
    }


def resolve_ecosystem_peers(
    *,
    repo_root: Path | None = None,
    offline: bool = True,
    resolved_at_utc: datetime | None = None,
) -> tuple[PeerResolutionRecordV1, ...]:
    """Reconcile upstream-map, SOTA_STARRED manifest, convergence audit & peer ADR-0039/0040."""
    root = repo_root if repo_root is not None else REPO_ROOT
    ts = resolved_at_utc.astimezone(UTC) if resolved_at_utc is not None else datetime.now(UTC)
    records: list[PeerResolutionRecordV1] = []

    upstream_path = root / "upstream-map.toml"
    upstream_sha = (
        hashlib.sha256(upstream_path.read_bytes()).hexdigest()[:16]
        if upstream_path.is_file()
        else "missing"
    )
    records.append(
        PeerResolutionRecordV1(
            peer_name="upstream-map.toml",
            ecosystem_repo="seathatflowsinourveins/noesis",
            adr_or_ref="upstream-map.toml",
            resolution_status="PINNED" if upstream_path.is_file() else "PENDING_PR",
            citation_ids=("CIT_UPSTREAM_MAP",),
            resolved_at_utc=ts,
            checksum_or_commit=upstream_sha,
            notes="Single-winner OSI convergence registry",
        )
    )

    starred_path = root / "SOTA_STARRED_AND_BEYOND_MANIFEST.json"
    starred_sha = (
        hashlib.sha256(starred_path.read_bytes()).hexdigest()[:16]
        if starred_path.is_file()
        else "missing"
    )
    records.append(
        PeerResolutionRecordV1(
            peer_name="SOTA_STARRED_AND_BEYOND_MANIFEST",
            ecosystem_repo="xerj-org/xerj",
            adr_or_ref="xerj-v1.0.0-rc.105",
            resolution_status="PINNED" if starred_path.is_file() else "PENDING_PR",
            citation_ids=("CIT_XERJ_PIN",),
            resolved_at_utc=ts,
            checksum_or_commit=starred_sha,
            notes="Pinned Apache-2.0 XERJ + SPDX firewall manifest",
        )
    )

    _ensure_repo_root_on_sys_path()
    from scripts.run_multi_runtime_convergence import run_convergence_audit
    from scripts.sync_manifest import EXPECTED_RISK_SHA256, parse_and_validate_adrs

    conv_report = run_convergence_audit(repo_root=root, offline=offline, output_path=None)
    conv_status: Literal["ALIGNED", "PENDING_PR"] = (
        "ALIGNED" if conv_report.get("ok") else "PENDING_PR"
    )
    records.append(
        PeerResolutionRecordV1(
            peer_name="multi_runtime_convergence",
            ecosystem_repo="seathatflowsinourveins/noesis",
            adr_or_ref="scripts/run_multi_runtime_convergence.py",
            resolution_status=conv_status,
            citation_ids=("CIT_SYNC_MANIFEST",),
            resolved_at_utc=ts,
            checksum_or_commit=EXPECTED_RISK_SHA256[:16],
            notes=f"offline={offline} open_gaps={conv_report.get('open_gaps_count', 0)}",
        )
    )

    adr43_path = root / "docs" / "adr" / "ADR-0043.md"
    adr39_path = root / "docs" / "adr" / "ADR-0039.md"
    try:
        adr_graph = parse_and_validate_adrs(root)
        in_sync = bool(adr_graph.get("catalog_and_zensical_in_sync"))
        graph_sha = str(adr_graph.get("corpus_sha256", EXPECTED_RISK_SHA256))[:16]
    except Exception:  # noqa: BLE001
        in_sync = False
        graph_sha = "unsynced"

    records.append(
        PeerResolutionRecordV1(
            peer_name="ADR-0043",
            ecosystem_repo="seathatflowsinourveins/noesis",
            adr_or_ref="ADR-0043",
            resolution_status="ALIGNED" if (adr43_path.is_file() and in_sync) else "PENDING_PR",
            citation_ids=("CIT_ADR_0043",),
            resolved_at_utc=ts,
            checksum_or_commit=(
                hashlib.sha256(adr43_path.read_bytes()).hexdigest()[:16]
                if adr43_path.is_file()
                else graph_sha
            ),
            notes="Living MADR 4.0 Catalyst Schedule & Event-Intelligence ADR",
        )
    )

    adr39_status: Literal["ALIGNED", "PENDING_PR"] = (
        "ALIGNED" if (adr39_path.is_file() and in_sync) else "PENDING_PR"
    )
    adr39_chk = (
        hashlib.sha256(adr39_path.read_bytes()).hexdigest()[:16]
        if adr39_path.is_file()
        else "sibling-pr-pending"
    )
    records.append(
        PeerResolutionRecordV1(
            peer_name="ADR-0039",
            ecosystem_repo="seathatflowsinourveins/noesis",
            adr_or_ref="ADR-0039",
            resolution_status=adr39_status,
            citation_ids=("CIT_ADR_0039",),
            resolved_at_utc=ts,
            checksum_or_commit=adr39_chk,
            notes="Sibling ADR-0039 MTF quality-volume auto-leverage branch coordination",
        )
    )
    return tuple(records)


@dataclass
class CatalystAgentState:
    """Durable, replayable agent state (`ml4t-agent-state-memory`)."""

    task: str
    as_of_ns: int
    prewall_enforced: bool = True
    skills_read: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    quality_gates: dict[str, bool] = field(default_factory=dict)
    replay_digest: str = ""

    def compute_replay_digest(self) -> str:
        canonical = json.dumps(
            {
                "task": self.task,
                "as_of_ns": self.as_of_ns,
                "prewall_enforced": self.prewall_enforced,
                "skills_read": self.skills_read,
                "evidence": self.evidence,
                "tool_trace": self.tool_trace,
                "decisions": self.decisions,
                "quality_gates": self.quality_gates,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def checkpoint(self, path: Path) -> Path:
        self.replay_digest = self.compute_replay_digest()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> CatalystAgentState:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid CatalystAgentState checkpoint in {path}")
        raw_digest = raw.get("replay_digest")
        state = cls(
            task=str(raw["task"]),
            as_of_ns=_reject_bool_int(raw["as_of_ns"], "as_of_ns"),
            prewall_enforced=_reject_non_bool(
                raw.get("prewall_enforced", True), "prewall_enforced"
            ),
            skills_read=list(raw.get("skills_read", [])),
            evidence=list(raw.get("evidence", [])),
            tool_trace=list(raw.get("tool_trace", [])),
            decisions=list(raw.get("decisions", [])),
            quality_gates=dict(raw.get("quality_gates", {})),
            replay_digest=raw_digest if isinstance(raw_digest, str) else "",
        )
        expected = state.compute_replay_digest()
        if not state.replay_digest or state.replay_digest != expected:
            raise ValueError(
                f"Replay digest mismatch in {path}: stored={state.replay_digest!r} != {expected!r}"
            )
        return state


class CatalystResearchOperator:
    """Thin narrow-tool research operator (`ml4t-research-operator`) off execution hot paths."""

    REQUIRED_SKILLS: Final[tuple[str, ...]] = (
        "ml4t-research-operator",
        "ml4t-agent-state-memory",
        "tier0-upstream-convergence",
        "tier0-code-intel-and-gates",
    )

    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        rag_index_name: str = DEFAULT_CATALYST_RAG_INDEX,
    ) -> None:
        self.repo_root = repo_root if repo_root is not None else REPO_ROOT
        self.rag_index_name = _require_non_empty_str(rag_index_name, "rag_index_name")
        self.tools: dict[str, Callable[..., Any]] = {
            "list_skills": self._tool_list_skills,
            "read_skill": self._tool_read_skill,
            "inspect_schedule": self._tool_inspect_schedule,
            "recall_memory": self._tool_recall_memory,
            "store_memory": self._tool_store_memory,
            "run_reflection": self._tool_run_reflection,
            "resolve_peers": self._tool_resolve_peers,
            "done": self._tool_done,
        }

    def _record_step(
        self,
        state: CatalystAgentState,
        tool_name: str,
        args: Mapping[str, Any],
        result: Any,
        checkpoint_path: Path | None,
    ) -> Any:
        digest = hashlib.sha256(
            json.dumps(result, default=str, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        state.tool_trace.append(
            {
                "step": len(state.tool_trace) + 1,
                "tool": tool_name,
                "args": dict(args),
                "status": "ok",
                "observed_at_utc": datetime.now(UTC).isoformat(),
                "result_digest": digest,
            }
        )
        if checkpoint_path is not None:
            state.checkpoint(checkpoint_path)
        return result

    def _require_skills_read(self, state: CatalystAgentState) -> None:
        if not state.quality_gates.get("skills_discovered"):
            raise RuntimeError(
                "Skill discovery gate blocked execution: call read_skill on required skills first"
            )

    def _tool_list_skills(self) -> list[str]:
        skills_dir = self.repo_root / ".claude" / "skills"
        if not skills_dir.is_dir():
            return []
        return sorted(p.name for p in skills_dir.iterdir() if (p / "SKILL.md").is_file())

    def _tool_read_skill(self, state: CatalystAgentState, skill_name: str) -> dict[str, Any]:
        skill_path = self.repo_root / ".claude" / "skills" / skill_name / "SKILL.md"
        if not skill_path.is_file():
            raise FileNotFoundError(f"Required skill missing: {skill_path}")
        content = skill_path.read_text(encoding="utf-8")
        if skill_name not in state.skills_read:
            state.skills_read.append(skill_name)
        if all(req in state.skills_read for req in self.REQUIRED_SKILLS):
            state.quality_gates["skills_discovered"] = True
        return {"skill": skill_name, "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}

    def _tool_inspect_schedule(
        self,
        state: CatalystAgentState,
        events: Sequence[CatalystEventV1],
    ) -> dict[str, Any]:
        self._require_skills_read(state)
        validated: list[CatalystEventV1] = []
        for ev in events:
            ev_obj = ev if isinstance(ev, CatalystEventV1) else CatalystEventV1.model_validate(ev)
            assert_catalyst_pit_safe(
                known_at_ns=ev_obj.known_at_ns,
                as_of_ns=state.as_of_ns,
                prewall_enforced=state.prewall_enforced,
                context=ev_obj.event_id,
            )
            validated.append(ev_obj)
            state.evidence.append(
                {
                    "source": ev_obj.citation.source_name,
                    "citation_id": ev_obj.citation.citation_id,
                    "event_id": ev_obj.event_id,
                    "known_at_ns": ev_obj.known_at_ns,
                    "observed_at_utc": datetime.now(UTC).isoformat(),
                    "freshness": "pit_verified",
                    "claim": ev_obj.title,
                }
            )
        state.quality_gates["pit_verified"] = True
        return {"event_count": len(validated), "event_ids": [e.event_id for e in validated]}

    def _tool_recall_memory(
        self,
        state: CatalystAgentState,
        *,
        query: str,
        offline: bool,
        store: Mapping[str, dict[str, Any]] | None = None,
        http_transport: Any | None = None,
    ) -> list[dict[str, Any]]:
        self._require_skills_read(state)
        return recall_catalyst_memory_docs(
            query=query,
            index_name=self.rag_index_name,
            as_of_ns=state.as_of_ns,
            prewall_enforced=state.prewall_enforced,
            offline=offline,
            store=store,
            http_transport=http_transport,
        )

    def _tool_store_memory(
        self,
        state: CatalystAgentState,
        *,
        doc_id: str,
        title: str,
        body: str,
        citations: Sequence[UpstreamCitationV1],
        offline: bool,
        store: MutableMapping[str, dict[str, Any]] | None = None,
        http_transport: Any | None = None,
    ) -> dict[str, Any]:
        self._require_skills_read(state)
        return upsert_catalyst_memory_doc(
            doc_id=doc_id,
            index_name=self.rag_index_name,
            embedding_dim=DEFAULT_XERJ_EMBEDDING_DIM,
            embedding_model=DEFAULT_XERJ_EMBEDDING_MODEL,
            title=title,
            body=body,
            citations=citations,
            as_of_ns=state.as_of_ns,
            known_at_ns=state.as_of_ns,
            prewall_enforced=state.prewall_enforced,
            offline=offline,
            store=store,
            http_transport=http_transport,
        )

    def _tool_run_reflection(
        self,
        state: CatalystAgentState,
        *,
        query: str,
        offline: bool,
        models: Sequence[str] | None,
        catalyst_context: str,
        rag_evidence: str,
        http_transport: Any | None = None,
        api_base: str = DEFAULT_OMNIROUTE_API_BASE,
        api_key: str | None = None,
        transport_mode: str | None = None,
        max_tokens: Any = _UNSET_MAX_TOKENS,
        credits_only_fail_closed: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        self._require_skills_read(state)
        res = run_catalyst_dspy_reflection(
            query=query,
            offline=offline,
            models=models,
            api_base=api_base,
            api_key=api_key,
            catalyst_context=catalyst_context,
            rag_evidence=rag_evidence,
            http_transport=http_transport,
            transport_mode=transport_mode,
            max_tokens=max_tokens,
            credits_only_fail_closed=credits_only_fail_closed,
            env=env,
        )
        state.quality_gates["dspy_disk_cache_disabled"] = res["enable_disk_cache"] is False
        return res

    def _tool_resolve_peers(
        self, state: CatalystAgentState, *, offline: bool
    ) -> list[dict[str, Any]]:
        self._require_skills_read(state)
        peers = resolve_ecosystem_peers(repo_root=self.repo_root, offline=offline)
        return [p.model_dump(mode="json") for p in peers]

    def _tool_done(self, state: CatalystAgentState, summary: str) -> dict[str, Any]:
        state.decisions.append(
            {
                "decision": "complete_synthesis",
                "summary": summary,
                "observed_at_utc": datetime.now(UTC).isoformat(),
            }
        )
        state.quality_gates["done"] = True
        return {"done": True, "summary": summary}

    def synthesize_catalyst_research(
        self,
        *,
        query: str,
        events: Sequence[CatalystEventV1],
        as_of_ns: int,
        prewall_enforced: bool = True,
        offline: bool = True,
        models: Sequence[str] | None = None,
        checkpoint_path: Path | None = None,
        store: MutableMapping[str, dict[str, Any]] | None = None,
        http_transport: Any | None = None,
        api_base: str = DEFAULT_OMNIROUTE_API_BASE,
        api_key: str | None = None,
        transport_mode: str | None = None,
        max_tokens: Any = _UNSET_MAX_TOKENS,
        credits_only_fail_closed: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> CatalystResearchSynthesisV1:
        """Execute deterministic checkpointed multi-model catalyst research workflow."""
        cleaned_query = _require_non_empty_str(query, "query")
        assert_catalyst_pit_safe(
            known_at_ns=as_of_ns,
            as_of_ns=as_of_ns,
            prewall_enforced=prewall_enforced,
            context="CatalystResearchOperator.synthesize_catalyst_research",
        )
        state = CatalystAgentState(
            task=cleaned_query,
            as_of_ns=as_of_ns,
            prewall_enforced=prewall_enforced,
        )

        available_skills = self._record_step(
            state, "list_skills", {}, self._tool_list_skills(), checkpoint_path
        )
        for req_skill in self.REQUIRED_SKILLS:
            if req_skill in available_skills:
                self._record_step(
                    state,
                    "read_skill",
                    {"skill_name": req_skill},
                    self._tool_read_skill(state, req_skill),
                    checkpoint_path,
                )
        if not state.quality_gates.get("skills_discovered"):
            raise FileNotFoundError(
                f"Required skills not present under {self.repo_root / '.claude' / 'skills'}"
            )

        sched_summary = self._record_step(
            state,
            "inspect_schedule",
            {"event_count": len(events)},
            self._tool_inspect_schedule(state, events),
            checkpoint_path,
        )
        recalled = self._record_step(
            state,
            "recall_memory",
            {"query": cleaned_query, "offline": offline},
            self._tool_recall_memory(
                state,
                query=cleaned_query,
                offline=offline,
                store=store,
                http_transport=http_transport,
            ),
            checkpoint_path,
        )

        event_objs = tuple(
            ev if isinstance(ev, CatalystEventV1) else CatalystEventV1.model_validate(ev)
            for ev in events
        )
        cat_context = "; ".join(
            f"{ev.event_id}({ev.symbol or ev.sector}:{ev.direction.value}:{ev.impact_score})"
            for ev in event_objs
        )
        rag_text = "; ".join(str(doc.get("title", "")) for doc in recalled) or "no_prior_rag_hits"

        effective_mode = _resolve_catalyst_transport_mode(transport_mode, env=env)
        reflection_result = self._tool_run_reflection(
            state,
            query=cleaned_query,
            offline=offline,
            models=models,
            catalyst_context=cat_context or cleaned_query,
            rag_evidence=rag_text,
            http_transport=http_transport,
            api_base=api_base,
            api_key=api_key,
            transport_mode=effective_mode,
            max_tokens=max_tokens,
            credits_only_fail_closed=credits_only_fail_closed,
            env=env,
        )
        recorded_max_tokens = (
            reflection_result.get("max_tokens") if max_tokens is _UNSET_MAX_TOKENS else max_tokens
        )
        reflection = self._record_step(
            state,
            "run_reflection",
            {
                "query": cleaned_query,
                "offline": offline,
                "transport_mode": effective_mode,
                "max_tokens": recorded_max_tokens,
            },
            reflection_result,
            checkpoint_path,
        )

        self._require_skills_read(state)
        peers = resolve_ecosystem_peers(repo_root=self.repo_root, offline=offline)
        self._record_step(
            state,
            "resolve_peers",
            {"offline": offline},
            [p.model_dump(mode="json") for p in peers],
            checkpoint_path,
        )

        cited_event_ids = tuple(ev.event_id for ev in event_objs)
        dedup_cits: dict[str, UpstreamCitationV1] = {}
        for ev in event_objs:
            dedup_cits.setdefault(ev.citation.citation_id, ev.citation)
        citations = tuple(dedup_cits.values())

        if event_objs:
            mean_impact = sum(ev.impact_score for ev in event_objs) / Decimal(len(event_objs))
            raw_conf = Decimal("0.45") + (mean_impact / Decimal("200"))
            if recalled:
                raw_conf += Decimal("0.05")
            confidence = _quantize(min(Decimal("0.98"), max(Decimal("0.10"), raw_conf)), "0.01")
        else:
            confidence = Decimal("0.50")

        fallback_models = tuple(
            reflection.get("models_requested")
            or (models if models is not None else DEFAULT_OMNIROUTE_MODELS)
        )
        live_brief = reflection.get("synthesized_brief")
        live_score = reflection.get("metric_score")
        if (
            reflection.get("status") == "ok"
            and reflection.get("safety_aligned") is True
            and not isinstance(live_score, bool)
            and float(live_score or 0.0) > 0.0
            and isinstance(live_brief, str)
            and live_brief.strip()
        ):
            synthesized_brief = live_brief.strip()
            models_used = tuple(reflection.get("models_used") or fallback_models)
        else:
            ev_summary = ", ".join(
                f"{ev.event_id}[{ev.category.value}:{ev.direction.value}:{ev.impact_score}]"
                for ev in event_objs
            )
            synthesized_brief = (
                f"PIT synthesis ({sched_summary['event_count']} events, {len(recalled)} RAG hits): "
                f"{ev_summary or cleaned_query}."
            )
            models_used = fallback_models

        if citations and event_objs:
            synthesis_doc_id = (
                "synth_" + hashlib.sha256(f"{cleaned_query}:{as_of_ns}".encode()).hexdigest()[:12]
            )
            self._record_step(
                state,
                "store_memory",
                {"doc_id": synthesis_doc_id, "offline": offline},
                self._tool_store_memory(
                    state,
                    doc_id=synthesis_doc_id,
                    title=cleaned_query[:120],
                    body=synthesized_brief,
                    citations=citations,
                    offline=offline,
                    store=store,
                    http_transport=http_transport,
                ),
                checkpoint_path,
            )

        self._record_step(
            state,
            "done",
            {"summary": synthesized_brief},
            self._tool_done(state, synthesized_brief),
            checkpoint_path,
        )

        return CatalystResearchSynthesisV1(
            as_of_ns=as_of_ns,
            prewall_enforced=prewall_enforced,
            query=cleaned_query,
            models_used=models_used,
            rag_index_name=self.rag_index_name,
            synthesized_brief=synthesized_brief,
            confidence=confidence,
            cited_event_ids=cited_event_ids,
            citations=citations,
            peer_resolutions=peers,
        )


def replay_catalyst_research_run(checkpoint_path: Path) -> dict[str, Any]:
    """Deterministically replay and audit a checkpointed CatalystAgentState without LLM calls."""
    state = CatalystAgentState.load(checkpoint_path)
    return {
        "task": state.task,
        "as_of_ns": state.as_of_ns,
        "prewall_enforced": state.prewall_enforced,
        "replay_digest": state.replay_digest,
        "digest_verified": state.replay_digest == state.compute_replay_digest(),
        "skills_read": list(state.skills_read),
        "tool_steps": len(state.tool_trace),
        "evidence_count": len(state.evidence),
        "decisions": list(state.decisions),
        "quality_gates": dict(state.quality_gates),
    }


def adjust_preplanned_factor_from_synthesis(
    factor: PrePlannedCatalystFactorV1,
    synthesis: CatalystResearchSynthesisV1,
    *,
    archetype_hint_override: str | None = None,
) -> PrePlannedCatalystFactorV1:
    """Safely refine a PrePlannedCatalystFactorV1 from research synthesis within Decimal bounds."""
    if synthesis.as_of_ns > factor.as_of_ns:
        raise ValueError(
            f"PIT lookahead refused: synthesis.as_of_ns={synthesis.as_of_ns} > "
            f"factor.as_of_ns={factor.as_of_ns}"
        )
    if factor.prewall_enforced and not synthesis.prewall_enforced:
        raise ValueError(
            "Cannot adjust pre-wall factor using synthesis with prewall_enforced=False"
        )

    next_arch = factor.archetype_hint
    if archetype_hint_override is not None:
        cleaned_arch = _require_non_empty_str(archetype_hint_override, "archetype_hint_override")
        upper_arch = cleaned_arch.upper()
        if upper_arch not in ALLOWED_CATALYST_ARCHETYPES:
            raise ValueError(f"Unknown or unsafe archetype_hint_override: {cleaned_arch!r}")
        next_arch = upper_arch

    long_score = factor.long_incentive_score
    short_score = factor.short_incentive_score
    lev_cap = factor.auto_leverage_multiplier_cap
    trail_mult = factor.trailing_tightness_mult

    if synthesis.confidence >= Decimal("0.80"):
        boost = _quantize((synthesis.confidence - Decimal("0.70")) * Decimal("10"), "0.01")
        if factor.net_directional_bias >= Decimal("0"):
            long_score = min(Decimal("100.00"), long_score + boost)
        else:
            short_score = min(Decimal("100.00"), short_score + boost)
        if not factor.event_blackout_active and factor.binary_event_haircut < Decimal("0.25"):
            lev_cap = min(Decimal("2.00"), lev_cap + Decimal("0.05"))
    elif synthesis.confidence < Decimal("0.50"):
        lev_cap = max(Decimal("0.25"), lev_cap - Decimal("0.10"))
        trail_mult = min(Decimal("1.50"), trail_mult + Decimal("0.05"))

    net_bias = _quantize((long_score - short_score) / Decimal("100"), "0.0001")
    net_bias = max(Decimal("-1.0000"), min(Decimal("1.0000"), net_bias))

    merged_events = tuple(dict.fromkeys((*factor.active_event_ids, *synthesis.cited_event_ids)))
    synth_cit_ids = tuple(c.citation_id for c in synthesis.citations)
    merged_cits = tuple(dict.fromkeys((*factor.citation_ids, *synth_cit_ids)))

    return factor.model_copy(
        update={
            "known_at_ns": max(factor.known_at_ns, synthesis.as_of_ns),
            "long_incentive_score": _quantize(long_score, "0.01"),
            "short_incentive_score": _quantize(short_score, "0.01"),
            "net_directional_bias": net_bias,
            "auto_leverage_multiplier_cap": _quantize(lev_cap, "0.01"),
            "trailing_tightness_mult": _quantize(trail_mult, "0.01"),
            "archetype_hint": next_arch,
            "active_event_ids": merged_events,
            "citation_ids": merged_cits,
        }
    )


__all__ = [
    "ALLOWED_CATALYST_ARCHETYPES",
    "BANKED_API_TRANSPORT_ENV",
    "CATALYST_LEGACY_TRANSPORT_MODE",
    "CATALYST_RESEARCH_SYNTHESIS_SCHEMA_VERSION",
    "CLAUDE_OPUS_55_MIN_OUTPUT_TOKENS",
    "CatalystAgentState",
    "CatalystResearchOperator",
    "CatalystResearchProgram",
    "CatalystResearchSynthesisV1",
    "CatalystSynthesisSignature",
    "CatalystTransportMode",
    "DEFAULT_CATALYST_DAILY_BUDGET_USD",
    "DEFAULT_CATALYST_RAG_INDEX",
    "DEFAULT_OMNIROUTE_API_BASE",
    "DEFAULT_OMNIROUTE_MODELS",
    "DEFAULT_XERJ_EMBEDDING_DIM",
    "DEFAULT_XERJ_EMBEDDING_MODEL",
    "DEFAULT_XERJ_URL",
    "FORBIDDEN_OMNIROUTE_LIVE_PORTS",
    "GEMINI4_CARBON_MIN_OUTPUT_TOKENS",
    "GEMINI4_NEON_MIN_NON_THINKING_HEADROOM",
    "GEMINI4_NEON_MIN_OUTPUT_TOKENS",
    "GEMINI4_NEON_THINKING_BUDGET_TOKENS",
    "OMNIROUTE_API_KEY_ENV",
    "OMNIROUTE_DEFAULT_MAX_TOKENS",
    "OMNIROUTE_DIRECT_TRANSPORT_MODE",
    "OMNIROUTE_EMERGENCY_FALLBACK_ENV",
    "OMNIROUTE_FRONTIER_PAID_KEY_MODELS",
    "OMNIROUTE_FRONTIER_PAID_KEY_MODELS_BY_FAMILY",
    "OMNIROUTE_MASTER_API_KEY_ENV",
    "OMNIROUTE_MAX_OUTPUT_TOKENS",
    "OMNIROUTE_MIN_OUTPUT_TOKENS",
    "OMNIROUTE_PAID_KEY_MODELS",
    "OMNIROUTE_PAID_KEY_MODELS_BY_FAMILY",
    "OmniRouteDirectConfig",
    "OmniRouteDirectPolicyError",
    "adjust_preplanned_factor_from_synthesis",
    "build_catalyst_gepa_optimizer",
    "build_omniroute_direct_dspy_lm",
    "build_xerj_reindex_alias_migration",
    "catalyst_research_gepa_metric",
    "configure_catalyst_research_dspy_cache",
    "execute_xerj_reindex_alias_migration",
    "maintain_catalyst_memory_staleness",
    "omniroute_direct_dspy_model_id",
    "recall_catalyst_memory_docs",
    "recall_xerj_via_mcp_stdio",
    "replay_catalyst_research_run",
    "resolve_ecosystem_peers",
    "resolve_omniroute_api_key",
    "resolve_omniroute_direct_config",
    "resolve_omniroute_model_min_tokens",
    "resolve_omniroute_model_thinking_budget",
    "run_catalyst_dspy_reflection",
    "upsert_catalyst_memory_doc",
    "validate_omniroute_direct_model",
    "validate_omniroute_loopback_api_base",
    "validate_xerj_index_dimension",
]
