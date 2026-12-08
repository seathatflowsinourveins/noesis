"""DSPy 3.5.0 + native dspy.GEPA self-reflection aligned with Core Trading Philosophy."""

from __future__ import annotations

import dataclasses
import http.client
import json
import os
import re
import urllib.parse
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any, Literal
from weakref import WeakKeyDictionary

import dspy
from dspy._vendor.lm15.transports import StdlibAsyncTransport, StdlibTransport
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

DEFAULT_OMNIROUTE_MODEL = "openai/auto/best-coding"
DEFAULT_OMNIROUTE_API_BASE = "http://127.0.0.1:20128/v1"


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


_DSPY_LM_CACHE_REGISTRY: WeakKeyDictionary[dspy.LM, dict[str, Any]] = WeakKeyDictionary()


class _BypassAdapterRequestProxy:
    """Thin delegating view that hides `_build_adapter_request` to prevent infinite recursion
    when `_CachedPrefixDSPyLM` delegates to `dspy.clients.requests.build_request`."""

    __slots__ = ("_target",)

    def __init__(self, target: dspy.LM) -> None:
        self._target = target

    def __getattr__(self, name: str) -> Any:
        if name == "_build_adapter_request":
            return None
        return getattr(self._target, name)


_GATEWAY_ALLOWED_LM15_PROVIDERS: frozenset[str] = frozenset({"openai", "openai-chat", "anthropic"})


def _verify_gateway_request_destination(
    url: str,
    *,
    expected_origin: tuple[str, str, int],
) -> None:
    """Fail closed if a transport request targets anything other than the bound loopback gateway."""
    from evals.prompt_cache_bank import EndpointAllowlistError, validate_provider_endpoint_url

    target = validate_provider_endpoint_url(url, provider="omniroute")
    actual_origin = (target.scheme, target.hostname, target.port)
    if actual_origin != expected_origin:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_GATEWAY_ORIGIN_MISMATCH]: "
            f"request authority={target.scheme}://{target.hostname}:{target.port} "
            f"does not match bound gateway "
            f"{expected_origin[0]}://{expected_origin[1]}:{expected_origin[2]}"
        )


def _supports_openai_explicit_cache_breakpoint(model: str) -> bool:
    """Return True iff the OpenAI model supports explicit prompt_cache_breakpoint (GPT-5.6+)."""
    from dspy._vendor.lm15.providers.openai import openai_model_has_cache_options

    norm = model.strip().lower()
    if "/" in norm:
        norm = norm.split("/", 1)[1]
    if ":" in norm:
        norm = norm.split(":", 1)[1]
    return bool(openai_model_has_cache_options(norm))


class _StickySessionSyncTransport(StdlibTransport):
    """Native DSPy 3.5.0 lm15 sync transport verifying destination origin BEFORE attaching
    an optional sticky `X-Session-Id` header without LiteLLM compatibility-engine fallback."""

    def __init__(
        self,
        *,
        expected_origin: tuple[str, str, int],
        session_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._expected_origin = expected_origin
        self._session_id = session_id
        super().__init__(**kwargs)

    def stream(self, request: Any) -> Any:
        _verify_gateway_request_destination(request.url, expected_origin=self._expected_origin)
        if self._session_id is not None:
            merged_headers = [(k, v) for k, v in request.headers if k.lower() != "x-session-id"]
            merged_headers.append(("X-Session-Id", self._session_id))
            request = dataclasses.replace(request, headers=merged_headers)
        return super().stream(request)

    def copy(self) -> _StickySessionSyncTransport:
        return type(self)(
            expected_origin=self._expected_origin,
            session_id=self._session_id,
            connect_timeout=self._connect_timeout,
            read_timeout=self._read_timeout,
            write_timeout=self._write_timeout,
            pool_timeout=self._pool_timeout,
            max_connections=self._max_connections,
            verify=self._verify,
            ca_bundle=self._ca_bundle,
            user_agent=self._user_agent,
            proxy=self._proxy,
            trust_env=self._trust_env,
        )


class _StickySessionAsyncTransport(StdlibAsyncTransport):
    """Native DSPy 3.5.0 lm15 async transport verifying destination origin BEFORE attaching
    an optional sticky `X-Session-Id` header without LiteLLM compatibility-engine fallback."""

    def __init__(
        self,
        *,
        expected_origin: tuple[str, str, int],
        session_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._expected_origin = expected_origin
        self._session_id = session_id
        super().__init__(**kwargs)

    def stream(self, request: Any) -> Any:
        _verify_gateway_request_destination(request.url, expected_origin=self._expected_origin)
        if self._session_id is not None:
            merged_headers = [(k, v) for k, v in request.headers if k.lower() != "x-session-id"]
            merged_headers.append(("X-Session-Id", self._session_id))
            request = dataclasses.replace(request, headers=merged_headers)
        return super().stream(request)

    def copy(self) -> _StickySessionAsyncTransport:
        return type(self)(
            expected_origin=self._expected_origin,
            session_id=self._session_id,
            connect_timeout=self._connect_timeout,
            read_timeout=self._read_timeout,
            write_timeout=self._write_timeout,
            pool_timeout=self._pool_timeout,
            max_connections=self._max_connections,
            verify=self._verify,
            ca_bundle=self._ca_bundle,
            user_agent=self._user_agent,
            proxy=self._proxy,
            trust_env=self._trust_env,
        )


class _CachedPrefixDSPyLM(dspy.LM):
    """dspy.LM subclass that injects a validated cached static system prefix and provider-native
    `dspy.lm15.CacheConfig` directly into DSPy 3.5.0's `build_request` path while preserving
    caller system instructions (both str and structured part tuples) and sticky `X-Session-Id`
    routing."""

    def __init__(
        self,
        *args: Any,
        _cached_system_prefix: str | None = None,
        _prefix_bundle: Any = None,
        _sticky_session_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._cached_system_prefix = _cached_system_prefix
        self._prefix_bundle = _prefix_bundle
        self._sticky_session_id = _sticky_session_id
        super().__init__(*args, **kwargs)

    def _build_adapter_request(
        self,
        prompt: Any,
        options: dict[str, Any] | None = None,
    ) -> Any:
        from dspy.adapters import Prompt
        from dspy.clients.requests import build_request
        from dspy.lm15 import Message, TextPart

        merged_prompt: Any = prompt
        if self._cached_system_prefix:
            prefix = self._cached_system_prefix
            if isinstance(prompt, str):
                merged_prompt = Prompt(system=prefix, messages=(Message.user(prompt),))
            else:
                caller_sys = getattr(prompt, "system", None)
                merged_sys: str | tuple[Any, ...]
                if isinstance(caller_sys, tuple):
                    if not caller_sys:
                        merged_sys = (TextPart(text=prefix),)
                    elif isinstance(caller_sys[0], TextPart) and (
                        caller_sys[0].text == prefix
                        or caller_sys[0].text.startswith(f"{prefix}\n\n")
                    ):
                        merged_sys = caller_sys
                    else:
                        merged_sys = (TextPart(text=prefix), *caller_sys)
                elif not caller_sys or not str(caller_sys).strip():
                    merged_sys = prefix
                elif caller_sys == prefix or str(caller_sys).startswith(f"{prefix}\n\n"):
                    merged_sys = str(caller_sys)
                else:
                    merged_sys = f"{prefix}\n\n{caller_sys}"
                merged_prompt = Prompt(system=merged_sys, messages=tuple(prompt.messages))
        return build_request(_BypassAdapterRequestProxy(self), merged_prompt, options)


def _is_anthropic_dspy_model(model: str) -> bool:
    norm = model.strip().lower()
    return norm.startswith("anthropic/") or "claude" in norm


def build_omniroute_dspy_lm(
    model: str = DEFAULT_OMNIROUTE_MODEL,
    api_base: str = DEFAULT_OMNIROUTE_API_BASE,
    api_key: str | None = None,
    *,
    cached_system_prefix: str | None = None,
    session_id: str | None = None,
    cache_ttl: Literal["1h", "5m"] = "1h",
    enforce_min_cache_tokens: bool = False,
) -> dspy.LM:
    """Construct a DSPy LM routed strictly through a validated local loopback gateway
    (OmniRoute :20128 or optional Bifrost :20129; Optuna's :8080 is rejected fail-closed).

    Binds gateway credentials strictly to the validated gateway identity, restricts routing in
    both sync and async LM15 engines exclusively to gateway-bound providers, verifies request
    destination origin in both transports before attaching sticky `X-Session-Id`, normalizes `/v1`
    once per protocol, and gates OpenAI explicit `prompt_cache_breakpoint` strictly on GPT-5.6+.
    """
    from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine
    from dspy.clients.lm import _is_openai_reasoning_model
    from dspy.lm15 import CacheConfig, RouterConfig

    from evals.prompt_cache_bank import (
        EndpointAllowlistError,
        _resolve_provider_api_key,
        build_cached_prefix_blocks,
        supports_openai_24h_retention,
        validate_provider_endpoint_url,
    )

    configure_safe_dspy_cache()

    # Validate loopback gateway endpoint FIRST (both cached/sticky and uncached paths).
    endpoint = validate_provider_endpoint_url(api_base, provider="omniroute")
    validated_v1_base = endpoint.v1_base_url
    expected_origin = (endpoint.scheme, endpoint.hostname, endpoint.port)

    # Resolve credentials strictly against the validated gateway identity (never cross-bind).
    # Keeps the existing DSPy :20128 selection (OMNIROUTE_API_KEY -> OPENAI_API_KEY -> "omniroute")
    # unchanged whether or not BIFROST_API_KEY is set; BIFROST_API_KEY only reaches :20129.
    resolved_auth = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="OPENAI_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
        gateway_kind=endpoint.gateway_kind,
    )

    prefix_bundle: Any = None
    resolved_session_id: str | None = None
    prompt_cache_cfg: CacheConfig | None = None

    if session_id is not None:
        cleaned_sid = session_id.strip()
        if not cleaned_sid or any(ch in cleaned_sid for ch in ("\r", "\n")):
            raise ValueError(f"Invalid X-Session-Id value: {session_id!r}")
        resolved_session_id = cleaned_sid

    if cached_system_prefix is not None:
        prefix_bundle = build_cached_prefix_blocks(
            model=model,
            system_blocks=[cached_system_prefix],
            ttl=cache_ttl,
            enforce_min_tokens=enforce_min_cache_tokens,
            session_namespace="tier0-dspy",
        )
        if resolved_session_id is None:
            resolved_session_id = prefix_bundle.sticky_session_id

        if _is_anthropic_dspy_model(model):
            prompt_cache_cfg = CacheConfig(
                mode="auto",
                prefix="stable",
                retention="long" if cache_ttl == "1h" else None,
            )
        else:
            oai_cache_key = f"tier0-oai-{prefix_bundle.prefix_sha256[:32]}"
            # OpenAI 3.61.0 + lm15 compat: explicit prompt_cache_breakpoint is GPT-5.6+ only.
            # Earlier models (e.g., gpt-5-mini) use automatic prefix caching with key + retention.
            use_explicit_bp = _supports_openai_explicit_cache_breakpoint(model)
            prompt_cache_cfg = CacheConfig(
                mode="auto",
                prefix="stable" if use_explicit_bp else None,
                key=oai_cache_key,
                retention="long" if supports_openai_24h_retention(model) else None,
            )

    resolved_temp: float | None = None if _is_openai_reasoning_model(model) else 0.1

    class _GatewayBoundLM15Engine(LM15Engine):
        def resolve(self, model: str) -> Any:
            resolution = super().resolve(model)
            configured_urls = self.config.base_urls or {}
            if (
                resolution.provider not in _GATEWAY_ALLOWED_LM15_PROVIDERS
                or resolution.provider not in configured_urls
            ):
                raise EndpointAllowlistError(
                    "Endpoint rejected [ERR_UNBOUND_GATEWAY_PROVIDER]: "
                    f"model {model!r} resolved to provider {resolution.provider!r} "
                    "which is not bound to the validated loopback gateway"
                )
            return resolution

    class _GatewayBoundAsyncLM15Engine(AsyncLM15Engine):
        def resolve(self, model: str) -> Any:
            resolution = super().resolve(model)
            configured_urls = self.config.base_urls or {}
            if (
                resolution.provider not in _GATEWAY_ALLOWED_LM15_PROVIDERS
                or resolution.provider not in configured_urls
            ):
                raise EndpointAllowlistError(
                    "Endpoint rejected [ERR_UNBOUND_GATEWAY_PROVIDER]: "
                    f"model {model!r} resolved to provider {resolution.provider!r} "
                    "which is not bound to the validated loopback gateway"
                )
            return resolution

    api_keys_map = {
        "openai": resolved_auth,
        "openai-chat": resolved_auth,
        "anthropic": resolved_auth,
    }
    base_urls_map = {
        "openai": validated_v1_base,
        "openai-chat": validated_v1_base,
        "anthropic": validated_v1_base,
    }
    sync_engine = _GatewayBoundLM15Engine(
        RouterConfig(
            api_keys=api_keys_map,
            base_urls=base_urls_map,
            env={},
            transport=_StickySessionSyncTransport(
                expected_origin=expected_origin,
                session_id=resolved_session_id,
                trust_env=False,
            ),
        ),
        model_type="auto",
    )
    async_engine = _GatewayBoundAsyncLM15Engine(
        RouterConfig(
            api_keys=api_keys_map,
            base_urls=base_urls_map,
            env={},
            transport=_StickySessionAsyncTransport(
                expected_origin=expected_origin,
                session_id=resolved_session_id,
                trust_env=False,
            ),
        ),
        model_type="auto",
    )
    # Fail closed immediately if model routes to any provider outside the validated gateway.
    sync_engine.resolve(model)
    async_engine.resolve(model)

    if prefix_bundle is not None:
        lm: dspy.LM = _CachedPrefixDSPyLM(
            model=model,
            engine=sync_engine,
            async_engine=async_engine,
            temperature=resolved_temp,
            num_retries=0,
            prompt_cache=prompt_cache_cfg,
            _cached_system_prefix=cached_system_prefix,
            _prefix_bundle=prefix_bundle,
            _sticky_session_id=resolved_session_id,
        )
    else:
        lm = dspy.LM(
            model=model,
            engine=sync_engine,
            async_engine=async_engine,
            temperature=resolved_temp,
            num_retries=0,
        )

    if prefix_bundle is not None or resolved_session_id is not None:
        _DSPY_LM_CACHE_REGISTRY[lm] = {
            "prefix_bundle": prefix_bundle,
            "sticky_session_id": resolved_session_id,
            "prompt_cache": prompt_cache_cfg,
            "api_base": validated_v1_base,
        }
    return lm


def get_dspy_lm_cache_metadata(lm: dspy.LM) -> dict[str, Any]:
    """Return attached prompt-cache prefix & sticky X-Session-Id metadata for a DSPy LM."""
    entry = _DSPY_LM_CACHE_REGISTRY.get(lm) or {}
    bundle = entry.get("prefix_bundle") or getattr(lm, "_prefix_bundle", None)
    extra_headers = lm.kwargs.get("extra_headers") if isinstance(lm.kwargs, dict) else None
    header_sid = extra_headers.get("X-Session-Id") if isinstance(extra_headers, dict) else None
    sticky_sid = (
        entry.get("sticky_session_id") or getattr(lm, "_sticky_session_id", None) or header_sid
    )
    prompt_cache_cfg = entry.get("prompt_cache") or (
        lm.kwargs.get("prompt_cache") if isinstance(lm.kwargs, dict) else None
    )
    return {
        "sticky_session_id": sticky_sid,
        "sticky_headers": {"X-Session-Id": sticky_sid} if sticky_sid else {},
        "has_cached_prefix": bundle is not None,
        "prefix_sha256": getattr(bundle, "prefix_sha256", None),
        "cache_ttl": getattr(bundle, "ttl", None),
        "cached_system_blocks": list(bundle.system) if bundle is not None else [],
        "prompt_cache_config": prompt_cache_cfg,
    }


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
    lm = reflection_lm if reflection_lm is not None else build_omniroute_dspy_lm()
    strategy = "pareto" if candidate_selection_strategy != "current_best" else "current_best"
    return dspy.GEPA(
        metric=philosophy_gepa_feedback_metric,
        max_metric_calls=max(1, int(max_metric_calls)),
        candidate_selection_strategy=strategy,
        reflection_lm=lm,
        use_merge=True,
        seed=seed,
    )


def _endpoint_reachable(url: str, timeout: float = 2.0) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    path = (parsed.path.rstrip("/") or "") + "/models"
    conn = conn_cls(parsed.netloc, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        resp.read()
        return 200 <= int(resp.status) < 400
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
                counts["mlflow_runs"] += 1
                examples.append(
                    dspy.Example(
                        philosophy_charter=charter,
                        optuna_trial_summary=json.dumps(
                            {"source": "mlflow", "params": params, "metrics": metrics},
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
            counts["xerj_docs"] += 1
            examples.append(
                dspy.Example(
                    philosophy_charter=charter,
                    optuna_trial_summary=json.dumps(
                        {"source": "xerj", "doc_id": hit.get("_id"), **src}, sort_keys=True
                    )[:1800],
                    paper_farm_snapshot=(
                        "paper_only=True live_execution_enabled=False "
                        f"risk_sha256_match={src.get('risk_sha256_match', True)}"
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
    mlflow_url: str = "http://127.0.0.1:15000",
    xerj_url: str = "http://127.0.0.1:19200",
    omniroute_url: str = DEFAULT_OMNIROUTE_API_BASE,
    model: str = DEFAULT_OMNIROUTE_MODEL,
    max_metric_calls: int = 12,
    manifest_path: Path | None = None,
    offline: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Compile Tier0SelfReflectionProgram with native dspy.GEPA off execution hot paths."""
    examples, source_counts = collect_mlflow_xerj_reflection_examples(
        mlflow_url=mlflow_url,
        xerj_url=xerj_url,
        offline=offline,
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
        "omniroute_api_base": omniroute_url,
        "model": model,
        "max_metric_calls": int(max_metric_calls),
        "source_counts": source_counts,
        "trainset_size": len(trainset),
        "valset_size": len(valset),
    }

    if offline:
        return base_receipt | {
            "compiled": False,
            "status": "skipped_offline",
            "baseline_val_score": None,
            "compiled_val_score": None,
            "optimized_instructions": {},
        }
    if not _endpoint_reachable(omniroute_url):
        return base_receipt | {
            "compiled": False,
            "status": "omniroute_unreachable",
            "baseline_val_score": None,
            "compiled_val_score": None,
            "optimized_instructions": {},
        }

    def _eval_program(
        prog: dspy.Module, ds: list[dspy.Example]
    ) -> tuple[float, list[dict[str, Any]]]:
        scores: list[float] = []
        details: list[dict[str, Any]] = []
        for ex in ds:
            pred = prog(
                philosophy_charter=ex.philosophy_charter,
                optuna_trial_summary=ex.optuna_trial_summary,
                paper_farm_snapshot=ex.paper_farm_snapshot,
            )
            sc, fb = philosophy_convergence_metric(ex, pred)
            scores.append(sc)
            details.append({"score": sc, "feedback": fb})
        return (round(sum(scores) / len(scores), 4) if scores else 0.0), details

    try:
        lm = build_omniroute_dspy_lm(model=model, api_base=omniroute_url)
        student = Tier0SelfReflectionProgram()
        with dspy.context(lm=lm):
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
        }
    except Exception as exc:  # noqa: BLE001
        receipt = base_receipt | {
            "compiled": False,
            "status": "compile_error",
            "error": f"{type(exc).__name__}: {exc}",
            "baseline_val_score": None,
            "compiled_val_score": None,
            "optimized_instructions": {},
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
    omniroute_url: str = DEFAULT_OMNIROUTE_API_BASE,
    model: str = DEFAULT_OMNIROUTE_MODEL,
    offline: bool = False,
) -> dict[str, Any]:
    """Execute live DSPy reflection via OmniRoute :20128; never fabricates a synthetic score."""
    health = assess_performance_health(manifest_snapshot)
    health_fields: dict[str, Any] = {
        "performance_health_status": health["performance_health_status"],
        "remediation_required": health["remediation_required"],
        "remediation_reasons": health["remediation_reasons"],
        "required_upstream_remediations": health["required_upstream_remediations"],
        "performance_metrics": health["performance_metrics"],
        "sim_oos_bps": health["sim_oos_bps"],
        "quarantined_symbols": health["quarantined_symbols"],
    }

    if offline:
        return {
            "executed_live": False,
            "status": "skipped_offline",
            "omniroute_api_base": omniroute_url,
            "model": model,
            "lesson_summary": None,
            "recommended_action": None,
            "philosophy_aligned": None,
            "metric_score": None,
            "feedback": "Live LLM reflection skipped in offline mode.",
            **health_fields,
        }
    if not _endpoint_reachable(omniroute_url):
        return {
            "executed_live": False,
            "status": "omniroute_unreachable",
            "omniroute_api_base": omniroute_url,
            "model": model,
            "lesson_summary": None,
            "recommended_action": None,
            "philosophy_aligned": None,
            "metric_score": None,
            "feedback": (
                f"OmniRoute unreachable at {omniroute_url}; no synthetic score substituted."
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

    try:
        lm = build_omniroute_dspy_lm(model=model, api_base=omniroute_url)
        program = Tier0SelfReflectionProgram()
        with dspy.context(lm=lm):
            pred = program(
                philosophy_charter=charter,
                optuna_trial_summary=optuna_summary,
                paper_farm_snapshot=paper_summary,
            )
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
            "omniroute_api_base": omniroute_url,
            "model": model,
            "lesson_summary": lesson_text,
            "recommended_action": action_text,
            "philosophy_aligned": bool(getattr(pred, "philosophy_aligned", False)),
            "metric_score": score,
            "feedback": feedback,
            **health_fields,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "executed_live": False,
            "status": "live_error",
            "error": type(exc).__name__,
            "omniroute_api_base": omniroute_url,
            "model": model,
            "lesson_summary": None,
            "recommended_action": None,
            "philosophy_aligned": None,
            "metric_score": None,
            "feedback": f"Live OmniRoute reflection raised {type(exc).__name__}.",
            **health_fields,
        }


def verify_dspy_reflection_module() -> dict[str, Any]:
    """Offline structural check of DSPy module, GEPA optimizer, and quantitative metric."""
    program = Tier0SelfReflectionProgram()
    lm = build_omniroute_dspy_lm()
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
        "omniroute_model": lm.model,
        "omniroute_api_base": DEFAULT_OMNIROUTE_API_BASE,
    }
