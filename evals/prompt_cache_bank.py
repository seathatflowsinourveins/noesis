"""Thin Off-Hot-Path SDK Transport Core & PIT/Meter Re-exports (Wave 13 Delete-to-Add).

Strictly off the execution hot path (ADR-0018, no-llm-on-execution-hot-path):
- Direct official HTTPS provider allowlist (`https://api.anthropic.com`, `https://api.openai.com`).
- Strict `httpx2.Client` / `httpx2.AsyncClient` factory (`follow_redirects=False`,
  `trust_env=False`) bound to lazily imported `anthropic` / `openai` SDK clients (`max_retries=0`).
- Re-exports the Item #111 PIT/holdout firewall (`evals.pit_seal`) and exact Decimal 5-category
  token/budget meter (`evals.decimal_meter`).
- Retired in Wave 13 (MASTER Item 712): legacy `urllib.request` openers, deferred
  `omniroute`/`bifrost` URL plumbing, custom OTel JSON receipt builders, and bloated hardcoded
  workload presets.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
import re
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType
from typing import Any, Literal

from evals.decimal_meter import (
    ALLOWED_ANTHROPIC_TTLS,
    ALLOWED_OPENAI_RETENTIONS,
    DEFAULT_ANTHROPIC_PRICING_BY_MODEL,
    DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD,
    DEFAULT_OPENAI_PRICING_BY_MODEL,
    DailyBudgetExceededError,
    ModelPricing,
    PromptCacheTelemetry,
    _assert_projected_spend_within_budget,
    _validate_required_daily_budget_usd,
    canonicalize_genai_model_label,
    compute_prompt_cache_telemetry,
    resolve_model_pricing,
    validate_genai_low_cardinality_model,
)
from evals.pit_seal import (
    FIT_END_CUTOFF_NY,
    FIT_END_DATE,
    POSTWALL_START_NY,
    SEALED_HOLDOUT_END_DATE,
    SEALED_HOLDOUT_START_DATE,
    TRUSTED_PIT_POLICY_DECLARATION,
    PitTextAnonymizer,
    PreWallViolationError,
    SealedHoldoutViolationError,
    _find_recognized_date_in_text,
    anonymize_pit_text,
    assert_no_sealed_holdout_evidence,
    assert_pit_holdout_seal,
    derive_issuer_alias,
    parse_pit_filing_date,
)

DEFAULT_ANTHROPIC_API_BASE: str = "https://api.anthropic.com"
DEFAULT_OPENAI_API_BASE: str = "https://api.openai.com"
FORBIDDEN_LIVE_PORTS: frozenset[int] = frozenset({4001, 7496, 8796, 8798})

_ALLOWED_DIRECT_TARGETS: Mapping[str, frozenset[tuple[str, str, int]]] = MappingProxyType(
    {
        "anthropic": frozenset({("https", "api.anthropic.com", 443)}),
        "openai": frozenset({("https", "api.openai.com", 443)}),
    }
)


class PromptCacheBankError(ValueError):
    """Base fail-closed error for the off-hot-path SDK transport layer."""


class PrefixStabilityError(PromptCacheBankError):
    """Raised when immutable structured output schemas or prefix constraints drift."""


class EndpointAllowlistError(PromptCacheBankError):
    """Raised when a provider URL violates direct HTTPS allowlists or live-port guards."""


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(k): _deep_freeze(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
        )
    if isinstance(value, list):
        return tuple(_deep_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_deep_freeze(v) for v in value)
    return value


def _deep_thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _deep_thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_deep_thaw(v) for v in value]
    return value


def canonical_json_dumps(obj: Any) -> str:
    return json.dumps(_deep_thaw(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ValidatedEndpoint:
    """Strict allowlisted direct HTTPS provider endpoint."""

    provider: Literal["anthropic", "openai"]
    scheme: str
    hostname: str
    port: int
    base_url: str
    v1_base_url: str


def validate_provider_endpoint_url(
    url: str,
    *,
    provider: Literal["anthropic", "openai"],
) -> ValidatedEndpoint:
    """Validate that `url` targets an exact allowlisted direct HTTPS provider origin."""
    if provider not in _ALLOWED_DIRECT_TARGETS:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_UNSUPPORTED_PROVIDER]: unsupported provider {provider!r}"
        )
    if not isinstance(url, str) or not url.strip():
        raise EndpointAllowlistError("Endpoint rejected [ERR_EMPTY_URL]: URL must be non-empty")
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\x00", " ")):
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
    if port in FORBIDDEN_LIVE_PORTS:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_FORBIDDEN_LIVE_PORT]: live broker port {port} forbidden"
        )
    if (scheme, host, port) not in _ALLOWED_DIRECT_TARGETS[provider]:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_NOT_ALLOWLISTED]: {scheme}://{host}:{port} "
            f"is not an allowlisted direct {provider} endpoint"
        )
    base = f"{scheme}://{host}"
    return ValidatedEndpoint(
        provider=provider,
        scheme=scheme,
        hostname=host,
        port=port,
        base_url=base,
        v1_base_url=f"{base}/v1",
    )


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Minimal typed HTTP response for official SDK and offline test transports."""

    status: int
    body: bytes
    headers: Mapping[str, str]

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


HttpTransport = Callable[[str, str, Mapping[str, str], bytes | None, float], HttpResponse]


def _build_strict_sdk_http_client(timeout: float) -> Any:
    """Build a strict httpx2.Client with ambient proxies disabled and 3xx redirects blocked."""
    try:
        httpx2 = importlib.import_module("httpx2")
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


def _build_strict_async_sdk_http_client(timeout: float) -> Any:
    """Build a strict httpx2.AsyncClient with ambient proxies disabled and redirects blocked."""
    try:
        httpx2 = importlib.import_module("httpx2")
    except ImportError as exc:
        raise RuntimeError(
            "Official 'httpx2' client is required for async live SDK transport; "
            "install the off-hot-path group via `uv sync --group off-hot-path-llm`"
        ) from exc
    return httpx2.AsyncClient(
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
    """Construct official `anthropic.Anthropic` or `openai.OpenAI` with `max_retries=0`."""
    endpoint = validate_provider_endpoint_url(base_url, provider=provider)
    if provider == "anthropic":
        try:
            anthropic = importlib.import_module("anthropic")
        except ImportError as exc:
            raise RuntimeError(
                "Official 'anthropic' SDK is required; run `uv sync --group off-hot-path-llm`"
            ) from exc
        return anthropic.Anthropic(
            api_key=api_key,
            base_url=endpoint.base_url,
            max_retries=0,
            timeout=float(timeout),
            http_client=http_client,
        )
    try:
        openai = importlib.import_module("openai")
    except ImportError as exc:
        raise RuntimeError(
            "Official 'openai' SDK is required; run `uv sync --group off-hot-path-llm`"
        ) from exc
    return openai.OpenAI(
        api_key=api_key,
        base_url=endpoint.v1_base_url,
        max_retries=0,
        timeout=float(timeout),
        http_client=http_client,
    )


def _build_async_provider_sdk_client(
    provider: Literal["anthropic", "openai"],
    *,
    base_url: str,
    api_key: str,
    timeout: float,
    http_client: Any,
) -> Any:
    """Construct official `anthropic.AsyncAnthropic` or `openai.AsyncOpenAI` (max_retries=0)."""
    endpoint = validate_provider_endpoint_url(base_url, provider=provider)
    if provider == "anthropic":
        try:
            anthropic = importlib.import_module("anthropic")
        except ImportError as exc:
            raise RuntimeError(
                "Official 'anthropic' SDK is required; run `uv sync --group off-hot-path-llm`"
            ) from exc
        return anthropic.AsyncAnthropic(
            api_key=api_key,
            base_url=endpoint.base_url,
            max_retries=0,
            timeout=float(timeout),
            http_client=http_client,
        )
    try:
        openai = importlib.import_module("openai")
    except ImportError as exc:
        raise RuntimeError(
            "Official 'openai' SDK is required; run `uv sync --group off-hot-path-llm`"
        ) from exc
    return openai.AsyncOpenAI(
        api_key=api_key,
        base_url=endpoint.v1_base_url,
        max_retries=0,
        timeout=float(timeout),
        http_client=http_client,
    )


def _resolve_provider_api_key(
    *,
    explicit_key: str | None,
    env_var: str,
) -> str:
    """Resolve a direct provider API key from explicit arg or required environment variable."""
    if explicit_key is not None:
        if not explicit_key.strip():
            raise ValueError(f"Explicit API key for {env_var} must be non-empty")
        return explicit_key.strip()
    val = os.environ.get(env_var, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable {env_var} for live invocation")
    return val


def sdk_http_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    """Direct HTTPS transport via official `anthropic`/`openai` SDK + strict `httpx2.Client`."""
    if not isinstance(method, str) or not re.fullmatch(r"[A-Za-z]{1,16}", method.strip()):
        raise ValueError("HTTP method must be a valid ASCII verb")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("HTTP timeout must be a finite positive number")
    if not math.isfinite(float(timeout)) or float(timeout) <= 0:
        raise ValueError("HTTP timeout must be a finite positive number")

    provider: Literal["anthropic", "openai"] = (
        "anthropic" if ("/messages" in url or "anthropic" in url.lower()) else "openai"
    )
    endpoint = validate_provider_endpoint_url(url, provider=provider)
    sanitized_authority = f"{endpoint.scheme}://{endpoint.hostname}:{endpoint.port}"
    lowered = {k.lower(): v for k, v in headers.items()}
    raw_auth = lowered.get("x-api-key") or lowered.get("authorization", "")
    sdk_key = raw_auth.removeprefix("Bearer ").strip() or "sdk-transport-placeholder"
    sdk_base = endpoint.v1_base_url if provider == "openai" else endpoint.base_url

    redirect_status: int | None = None
    transport_error_type: str | None = None
    result: HttpResponse | None = None
    http_client: Any = None
    sdk_client: Any = None
    try:
        http_client = _build_strict_sdk_http_client(float(timeout))
        sdk_client = _build_provider_sdk_client(
            provider,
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
                result = HttpResponse(
                    status=status,
                    body=resp.read(),
                    headers={k.lower(): v for k, v in resp.headers.items()},
                )
        finally:
            with contextlib.suppress(Exception):
                resp.close()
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

    if redirect_status is not None:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_REDIRECT_FORBIDDEN]: HTTP {redirect_status} redirect refused"
        )
    if transport_error_type is not None or result is None:
        err = transport_error_type or "EmptyResponse"
        raise RuntimeError(f"HTTP transport error ({err}) for authority={sanitized_authority}")
    return result


# ---------------------------------------------------------------------------
# Thin SEC Catalyst Verifier Schema & Digest (used by catalyst_research_eval)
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
                    "evidence_quotes": {"type": "array", "items": {"type": "string"}},
                    "rationale": {"type": "string", "minLength": 1},
                },
            },
        },
    }
)
OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256: str = canonical_json_sha256(
    OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT
)


def verify_immutable_response_format(
    response_format: Mapping[str, Any],
    expected_sha256: str,
) -> str:
    """Verify canonical SHA-256 of response_format to prevent structured-output schema drift."""
    actual = canonical_json_sha256(response_format)
    if actual != expected_sha256:
        raise PrefixStabilityError(
            f"Immutable response_format drift: expected {expected_sha256}, got {actual}"
        )
    return actual


@dataclass(frozen=True, slots=True)
class SecFilingDigest:
    """Minimal PIT-checked SEC filing digest consumed by off-hot-path catalyst triage."""

    filing_id: str
    ticker: str
    form_type: str
    filing_date: date | datetime | str
    excerpt_text: str
    company_name: str | None = None
    cik: str | None = None
    items: tuple[str, ...] = ()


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
) -> dict[str, Any]:
    """Build PIT-sealed, anonymized SEC filing triage payloads (off-hot-path)."""
    if not filings:
        raise ValueError("filings must be non-empty")
    if anthropic_ttl not in ALLOWED_ANTHROPIC_TTLS:
        raise ValueError(f"Unsupported anthropic_ttl: {anthropic_ttl!r}")
    if openai_retention not in ALLOWED_OPENAI_RETENTIONS:
        raise ValueError(f"Unsupported openai_retention: {openai_retention!r}")
    if rubric_override is not None:
        assert_no_sealed_holdout_evidence(
            rubric_override,
            allow_postwall_live=allow_postwall_live,
            context="rubric_override",
        )
    records: list[dict[str, Any]] = []
    for digest in filings:
        pit_date = assert_pit_holdout_seal(
            digest.filing_date, allow_postwall_live=allow_postwall_live
        )
        assert_no_sealed_holdout_evidence(
            {
                "filing_id": digest.filing_id,
                "form_type": digest.form_type,
                "excerpt_text": digest.excerpt_text,
                "items": digest.items,
            },
            allow_postwall_live=allow_postwall_live,
            context=f"SecFilingDigest[{digest.filing_id}]",
        )
        if allow_postwall_live:
            alias = derive_issuer_alias(digest.ticker)
            body_text = digest.excerpt_text
        else:
            body_text, alias = anonymize_pit_text(
                digest.excerpt_text,
                ticker=digest.ticker,
                filing_date=pit_date,
                company_name=digest.company_name,
                cik=digest.cik,
                anonymizer_hook=anonymizer_hook,
            )
        records.append(
            {
                "filing_id": digest.filing_id,
                "issuer_alias": alias,
                "form_type": digest.form_type,
                "pit_date": pit_date.isoformat(),
                "excerpt_text": body_text,
                "items": list(digest.items),
            }
        )
    return {
        "anthropic_model": anthropic_model,
        "openai_model": openai_model,
        "anthropic_ttl": anthropic_ttl,
        "openai_retention": openai_retention,
        "max_tokens": max_tokens,
        "schema_sha256": OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        "records": records,
    }


__all__ = [
    "ALLOWED_ANTHROPIC_TTLS",
    "ALLOWED_OPENAI_RETENTIONS",
    "DEFAULT_ANTHROPIC_API_BASE",
    "DEFAULT_ANTHROPIC_PRICING_BY_MODEL",
    "DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD",
    "DEFAULT_OPENAI_API_BASE",
    "DEFAULT_OPENAI_PRICING_BY_MODEL",
    "FIT_END_CUTOFF_NY",
    "FIT_END_DATE",
    "FORBIDDEN_LIVE_PORTS",
    "OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT",
    "OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256",
    "POSTWALL_START_NY",
    "SEALED_HOLDOUT_END_DATE",
    "SEALED_HOLDOUT_START_DATE",
    "TRUSTED_PIT_POLICY_DECLARATION",
    "DailyBudgetExceededError",
    "EndpointAllowlistError",
    "HttpResponse",
    "HttpTransport",
    "ModelPricing",
    "PitTextAnonymizer",
    "PreWallViolationError",
    "PrefixStabilityError",
    "PromptCacheBankError",
    "PromptCacheTelemetry",
    "SealedHoldoutViolationError",
    "SecFilingDigest",
    "ValidatedEndpoint",
    "_assert_projected_spend_within_budget",
    "_build_async_provider_sdk_client",
    "_build_provider_sdk_client",
    "_build_strict_async_sdk_http_client",
    "_build_strict_sdk_http_client",
    "_find_recognized_date_in_text",
    "_resolve_provider_api_key",
    "_validate_required_daily_budget_usd",
    "anonymize_pit_text",
    "assert_no_sealed_holdout_evidence",
    "assert_pit_holdout_seal",
    "build_sec_dilution_catalyst_workload",
    "canonical_json_dumps",
    "canonical_json_sha256",
    "canonicalize_genai_model_label",
    "compute_prompt_cache_telemetry",
    "derive_issuer_alias",
    "parse_pit_filing_date",
    "resolve_model_pricing",
    "sdk_http_transport",
    "validate_genai_low_cardinality_model",
    "validate_provider_endpoint_url",
    "verify_immutable_response_format",
]
