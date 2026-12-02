"""Banked Anthropic 1h-TTL Prompt Cache + Batch & OpenAI 24h Cache/Structured Outputs Engine.

Strictly off the execution hot path (ADR-0018, no-llm-on-execution-hot-path).
Uses Python standard library only (zero dependency bloat, zero secret reads at import time).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal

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
MAX_ANTHROPIC_CACHE_BREAKPOINTS: int = 4
MIN_CACHEABLE_TOKENS_SONNET_OPUS: int = 1024
MIN_CACHEABLE_TOKENS_HAIKU: int = 2048

ALLOWED_OPENAI_RETENTIONS: frozenset[str] = frozenset({"24h", "in_memory"})
DEFAULT_OPENAI_RETENTION: Literal["24h", "in_memory"] = "24h"
DEFAULT_OPENAI_24H_MODEL_PREFIXES: tuple[str, ...] = (
    "gpt-4.1",
    "gpt-5",
    "o3",
    "o4-mini",
    "openai/gpt-4.1",
    "openai/gpt-5",
    "openai/o3",
    "openai/o4-mini",
)

DEFAULT_ANTHROPIC_API_BASE: str = "https://api.anthropic.com"
DEFAULT_OPENAI_API_BASE: str = "https://api.openai.com"
DEFAULT_OMNIROUTE_BASE: str = "http://127.0.0.1:20128"
ANTHROPIC_API_VERSION: str = "2023-06-01"

FORBIDDEN_LIVE_PORTS: frozenset[int] = frozenset({4001, 7496, 8796, 8798})
_ALLOWED_OMNIROUTE_TARGETS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("http", "127.0.0.1", 20128),
        ("http", "localhost", 20128),
    }
)
_ALLOWED_ANTHROPIC_TARGETS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("https", "api.anthropic.com", 443),
        *_ALLOWED_OMNIROUTE_TARGETS,
    }
)
_ALLOWED_OPENAI_TARGETS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("https", "api.openai.com", 443),
        *_ALLOWED_OMNIROUTE_TARGETS,
    }
)

# Item #111 Ruling & Glasserman & Lin (arXiv:2309.17322) PIT/Holdout Seal
FIT_END_DATE: date = date(2026, 10, 1)
SEALED_HOLDOUT_START_DATE: date = date(2026, 10, 2)
SEALED_HOLDOUT_END_DATE: date = date(2026, 10, 15)

DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD: Decimal = Decimal("0.80")
_ONE_MILLION: Decimal = Decimal("1000000")

# Volatile patterns banned anywhere BEFORE a cache breakpoint
_ISO8601_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_RFC2822_TIMESTAMP_RE = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+\d{1,2}\s+"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\s+"
    r"\d{2}:\d{2}:\d{2}\s+(?:GMT|UTC|[+-]\d{4})\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_CUSTOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$"
)
_TEXT_ISO_DATE_RE = re.compile(
    r"\b(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])\b"
)
_TEXT_US_DATE_RE = re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b")
_TEXT_MONTH_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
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


def min_cacheable_tokens_for_model(model: str, *, override: int | None = None) -> int:
    """Return Anthropic/OpenAI minimum cacheable prefix token threshold for a model."""
    if override is not None:
        if isinstance(override, bool) or not isinstance(override, int) or override <= 0:
            raise PrefixStabilityError(
                f"min_cacheable_tokens override must be a positive int, got {override!r}"
            )
        return override
    norm = model.strip().lower()
    if not norm:
        raise PrefixStabilityError("model must be a non-empty string")
    if "haiku" in norm:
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


def _validate_custom_id(custom_id: str) -> str:
    if not isinstance(custom_id, str) or not _CUSTOM_ID_RE.fullmatch(custom_id):
        raise ValueError(f"custom_id must match ^[A-Za-z0-9_-]{{1,64}}$, got {custom_id!r}")
    return custom_id


# ---------------------------------------------------------------------------
# Strict Endpoint Allowlist & Mockable stdlib urllib.request Transport
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ValidatedEndpoint:
    """Parsed and allowlist-verified provider endpoint."""

    provider: Literal["anthropic", "openai", "omniroute"]
    scheme: str
    hostname: str
    port: int
    base_url: str
    is_omniroute_loopback: bool


def validate_provider_endpoint_url(
    url: str,
    *,
    provider: Literal["anthropic", "openai", "omniroute"],
) -> ValidatedEndpoint:
    """Fail-closed endpoint allowlist validator (scheme, host, port, zero userinfo)."""
    if not isinstance(url, str) or not url.strip():
        raise EndpointAllowlistError("Endpoint URL must be a non-empty string")
    cleaned = url.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        raise EndpointAllowlistError(
            f"Endpoint URL contains control chars or whitespace: {cleaned!r}"
        )

    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise EndpointAllowlistError(f"Endpoint URL must use http/https with host: {cleaned!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise EndpointAllowlistError(f"Endpoint URL must not contain userinfo: {cleaned!r}")
    if parsed.query or parsed.fragment:
        raise EndpointAllowlistError(
            f"Endpoint base URL must not embed query or fragment: {cleaned!r}"
        )

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise EndpointAllowlistError(f"Endpoint URL has empty hostname: {cleaned!r}")
    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise EndpointAllowlistError(f"Endpoint URL has invalid port: {cleaned!r}") from exc

    if port in FORBIDDEN_LIVE_PORTS:
        raise EndpointAllowlistError(
            f"Refusing forbidden live broker port {port} in URL: {cleaned!r}"
        )

    allowed: frozenset[tuple[str, str, int]]
    if provider == "anthropic":
        allowed = _ALLOWED_ANTHROPIC_TARGETS
    elif provider == "openai":
        allowed = _ALLOWED_OPENAI_TARGETS
    elif provider == "omniroute":
        allowed = _ALLOWED_OMNIROUTE_TARGETS
    else:
        raise EndpointAllowlistError(f"Unsupported provider allowlist: {provider!r}")

    target = (scheme, hostname, port)
    if target not in allowed:
        raise EndpointAllowlistError(
            f"Endpoint {cleaned!r} ({scheme}://{hostname}:{port}) is not in strict "
            f"{provider} allowlist"
        )

    normalized_path = parsed.path.rstrip("/")
    is_default_https = scheme == "https" and port == 443
    authority = hostname if is_default_https else f"{hostname}:{port}"
    base_url = f"{scheme}://{authority}{normalized_path}"
    return ValidatedEndpoint(
        provider=provider,
        scheme=scheme,
        hostname=hostname,
        port=port,
        base_url=base_url,
        is_omniroute_loopback=target in _ALLOWED_OMNIROUTE_TARGETS,
    )


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Minimal typed HTTP response for mockable stdlib urllib.request transports."""

    status: int
    body: bytes
    headers: Mapping[str, str]

    def json(self) -> Any:
        """Decode UTF-8 response bytes as JSON."""
        return json.loads(self.body.decode("utf-8"))


HttpTransport = Callable[[str, str, Mapping[str, str], bytes | None, float], HttpResponse]


def urllib_http_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    """Live HTTP transport using stdlib urllib.request; enforces scheme+host allowlist first."""
    parsed = urllib.parse.urlparse(url)
    base_only = f"{parsed.scheme}://{parsed.netloc}"
    # Verify target is within the union of Anthropic/OpenAI/OmniRoute allowlists before opening.
    try:
        validate_provider_endpoint_url(base_only, provider="anthropic")
    except EndpointAllowlistError:
        validate_provider_endpoint_url(base_only, provider="openai")

    # URL scheme, hostname, port, and userinfo have been strictly allowlist-validated above.
    req = urllib.request.Request(  # noqa: S310
        url=url,
        data=body,
        headers=dict(headers),
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return HttpResponse(status=int(resp.status), body=raw, headers=resp_headers)
    except urllib.error.HTTPError as exc:
        err_body = exc.read() if exc.fp is not None else b""
        err_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return HttpResponse(status=int(exc.code), body=err_body, headers=err_headers)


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
    if not isinstance(cc, Mapping):
        raise PrefixStabilityError(f"cache_control in {context} must be a mapping, got {cc!r}")
    cc_type = cc.get("type")
    if cc_type != "ephemeral":
        raise PrefixStabilityError(
            f"Unsupported cache_control type {cc_type!r} in {context}; expected 'ephemeral'"
        )
    ttl = cc.get("ttl", DEFAULT_ANTHROPIC_TTL)
    if ttl not in ALLOWED_ANTHROPIC_TTLS:
        raise PrefixStabilityError(
            f"Unsupported cache_control ttl {ttl!r} in {context}; expected one of "
            f"{sorted(ALLOWED_ANTHROPIC_TTLS)}"
        )
    return {"type": "ephemeral", "ttl": str(ttl)}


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
    """Byte-stable, validated Anthropic cached prefix + dynamic tail message bundle."""

    model: str
    ttl: Literal["1h", "5m"]
    tools: tuple[dict[str, Any], ...]
    system: tuple[dict[str, Any], ...]
    static_messages: tuple[dict[str, Any], ...]
    dynamic_messages: tuple[dict[str, Any], ...]
    messages: tuple[dict[str, Any], ...]
    prefix_sha256: str
    sticky_session_id: str
    breakpoint_count: int
    estimated_prefix_tokens: int
    min_cacheable_tokens: int
    canonical_prefix_json: str

    def to_anthropic_params(
        self,
        *,
        max_tokens: int = 1024,
        temperature: float | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Emit canonical Anthropic Messages API params dict (tools -> system -> messages)."""
        validated_max_tokens = _validate_positive_int(max_tokens, name="max_tokens")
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
            params["temperature"] = float(temperature)
        if extra_params:
            for k, v in sorted(extra_params.items(), key=lambda kv: str(kv[0])):
                if k in {"model", "max_tokens", "tools", "system", "messages"}:
                    raise PrefixStabilityError(
                        f"extra_params must not override canonical field {k!r}"
                    )
                params[str(k)] = _deep_thaw(v)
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
    - volatile ISO-8601/RFC-2822 timestamps or UUIDs anywhere before a cache breakpoint
    - > 4 total cache breakpoints per request (Anthropic API limit)
    - cache_control placed inside dynamic tail messages
    - cached prefix below minimum cacheable token threshold (1024 Sonnet/Opus, 2048 Haiku)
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

    # 1. Tools (sorted canonically by tool name for byte-stability)
    normalized_tools: list[dict[str, Any]] = []
    for idx, raw_tool in enumerate(tools):
        if not isinstance(raw_tool, Mapping):
            raise PrefixStabilityError(f"tools[{idx}] must be a mapping")
        tool_obj = _deep_thaw(raw_tool)
        if not isinstance(tool_obj.get("name"), str) or not tool_obj["name"].strip():
            raise PrefixStabilityError(f"tools[{idx}] missing non-empty string 'name'")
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

    # 5. Breakpoint count validation (1..max_breakpoints <= 4)
    breakpoint_count = (
        sum(1 for t in normalized_tools if "cache_control" in t)
        + sum(1 for s in normalized_system if "cache_control" in s)
        + sum(1 for m in normalized_static_msgs for blk in m["content"] if "cache_control" in blk)
    )
    if breakpoint_count == 0:
        raise PrefixStabilityError("Cached prefix must declare at least 1 cache_control breakpoint")
    if breakpoint_count > max_breakpoints:
        raise PrefixStabilityError(
            f"Anthropic allows at most {max_breakpoints} cache breakpoints per request; "
            f"found {breakpoint_count}"
        )

    # 6. Volatility check across the entire cached prefix (tools + system + static_messages)
    prefix_payload = {
        "tools": normalized_tools,
        "system": normalized_system,
        "static_messages": normalized_static_msgs,
    }
    canonical_prefix = canonical_json_dumps(prefix_payload)
    assert_no_volatile_prefix_tokens(canonical_prefix, context="Anthropic cached prefix")

    # 7. Minimum cacheable token threshold check
    est_tokens = (
        int(token_counter(canonical_prefix))
        if token_counter is not None
        else estimate_token_count(canonical_prefix)
    )
    if enforce_min_tokens and est_tokens < threshold:
        raise PrefixStabilityError(
            f"Cached prefix estimated at {est_tokens} tokens, below minimum cacheable threshold "
            f"{threshold} for model {model!r}"
        )

    prefix_sha256 = hashlib.sha256(canonical_prefix.encode("utf-8")).hexdigest()
    sticky_session_id = derive_sticky_session_id(prefix_sha256, namespace=session_namespace)
    all_messages = tuple(normalized_static_msgs + normalized_dynamic_msgs)

    return CachedPrefixBundle(
        model=model,
        ttl=ttl,
        tools=tuple(normalized_tools),
        system=tuple(normalized_system),
        static_messages=tuple(normalized_static_msgs),
        dynamic_messages=tuple(normalized_dynamic_msgs),
        messages=all_messages,
        prefix_sha256=prefix_sha256,
        sticky_session_id=sticky_session_id,
        breakpoint_count=breakpoint_count,
        estimated_prefix_tokens=est_tokens,
        min_cacheable_tokens=threshold,
        canonical_prefix_json=canonical_prefix,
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
) -> str:
    if explicit_key is not None:
        if not explicit_key.strip():
            raise ValueError(f"Explicit API key for {env_var} must be non-empty")
        return explicit_key
    if is_omniroute_loopback:
        return os.environ.get("OMNIROUTE_API_KEY") or os.environ.get(env_var) or "omniroute"
    val = os.environ.get(env_var, "").strip()
    if not val:
        raise RuntimeError(
            f"Missing required environment variable {env_var} for live provider invocation"
        )
    return val


def _assert_projected_spend_within_budget(
    *,
    provider: Literal["anthropic", "openai"],
    model: str,
    estimated_input_tokens: int,
    max_output_tokens: int,
    is_batch: bool,
    daily_budget_usd: Decimal | None,
    prior_daily_spend_usd: Decimal,
) -> Decimal:
    """Fail-closed pre-flight daily USD spend cap check before issuing live HTTP traffic."""
    if not isinstance(prior_daily_spend_usd, Decimal) or prior_daily_spend_usd < Decimal("0"):
        raise ValueError(
            f"prior_daily_spend_usd must be non-negative Decimal, got {prior_daily_spend_usd!r}"
        )
    if daily_budget_usd is None:
        return prior_daily_spend_usd
    if not isinstance(daily_budget_usd, Decimal) or daily_budget_usd < Decimal("0"):
        raise ValueError(f"daily_budget_usd must be non-negative Decimal, got {daily_budget_usd!r}")

    pricing = resolve_model_pricing(provider, model)
    batch_mult = pricing.batch_discount_multiplier if is_batch else Decimal("1")
    projected_input = (
        Decimal(max(0, estimated_input_tokens))
        * batch_mult
        * pricing.input_usd_per_1m
        / _ONE_MILLION
    )
    projected_output = (
        Decimal(max(0, max_output_tokens)) * batch_mult * pricing.output_usd_per_1m / _ONE_MILLION
    )
    projected_total = prior_daily_spend_usd + projected_input + projected_output
    if projected_total > daily_budget_usd:
        raise DailyBudgetExceededError(
            f"Pre-flight daily budget cap exceeded: projected_daily_spend_usd={projected_total} > "
            f"daily_budget_usd={daily_budget_usd}"
        )
    return projected_total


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
    http_transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Send a single cached Anthropic Messages request via direct API or loopback OmniRoute."""
    endpoint = validate_provider_endpoint_url(base_url, provider="anthropic")
    payload = bundle.to_anthropic_params(max_tokens=max_tokens, temperature=temperature)
    _assert_projected_spend_within_budget(
        provider="anthropic",
        model=bundle.model,
        estimated_input_tokens=bundle.estimated_prefix_tokens
        + estimate_token_count(bundle.dynamic_messages),
        max_output_tokens=int(payload["max_tokens"]),
        is_batch=False,
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
    )
    resolved_key = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="ANTHROPIC_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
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

    url = f"{endpoint.base_url}/v1/messages"
    transport = http_transport if http_transport is not None else urllib_http_transport
    resp = transport("POST", url, headers, canonical_json_dumps(payload).encode("utf-8"), timeout)
    if not (200 <= resp.status < 300):
        raise RuntimeError(f"Anthropic Messages API returned HTTP {resp.status}")
    parsed = resp.json()
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Expected JSON object from Anthropic Messages API, got {type(parsed).__name__}"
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
    http_transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Submit a prefix-sorted Anthropic Message Batch via direct API or loopback OmniRoute."""
    endpoint = validate_provider_endpoint_url(base_url, provider="anthropic")
    requests = build_anthropic_batch_requests(items)
    if daily_budget_usd is not None:
        running = prior_daily_spend_usd
        for item in items:
            running = _assert_projected_spend_within_budget(
                provider="anthropic",
                model=item.prefix_bundle.model,
                estimated_input_tokens=item.prefix_bundle.estimated_prefix_tokens
                + estimate_token_count(item.prefix_bundle.dynamic_messages),
                max_output_tokens=item.max_tokens,
                is_batch=True,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=running,
            )
    resolved_key = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="ANTHROPIC_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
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

    url = f"{endpoint.base_url}/v1/messages/batches"
    transport = http_transport if http_transport is not None else urllib_http_transport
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


def supports_openai_24h_retention(
    model: str,
    *,
    supported_prefixes: Sequence[str] = DEFAULT_OPENAI_24H_MODEL_PREFIXES,
) -> bool:
    """Return True iff the OpenAI model supports prompt_cache_retention='24h'."""
    norm = model.strip().lower()
    return any(norm.startswith(prefix.lower()) for prefix in supported_prefixes)


@dataclass(frozen=True, slots=True)
class OpenAICachedRequest:
    """Deterministic OpenAI 24h-cached + Structured Outputs chat completion request."""

    model: str
    prefix_sha256: str
    prompt_cache_key: str
    sticky_session_id: str
    schema_sha256: str
    prompt_cache_retention: Literal["24h", "in_memory"]
    estimated_prefix_tokens: int
    payload: Mapping[str, Any]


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
    temperature: float | None = 0.0,
    min_cacheable_tokens: int = 1024,
    enforce_min_tokens: bool = True,
    supported_24h_prefixes: Sequence[str] = DEFAULT_OPENAI_24H_MODEL_PREFIXES,
    token_counter: Callable[[str], int] | None = None,
) -> OpenAICachedRequest:
    """Construct a byte-stable OpenAI request with 24h cache retention & immutable JSON schema."""
    if not isinstance(model, str) or not model.strip():
        raise PrefixStabilityError("OpenAI model must be a non-empty string")
    if not isinstance(static_system_prompt, str) or not static_system_prompt.strip():
        raise PrefixStabilityError("static_system_prompt must be a non-empty string")
    if not isinstance(dynamic_user_content, str) or not dynamic_user_content.strip():
        raise PrefixStabilityError("dynamic_user_content must be a non-empty string")
    if retention not in ALLOWED_OPENAI_RETENTIONS:
        raise PrefixStabilityError(
            f"Unsupported OpenAI prompt_cache_retention {retention!r}; "
            f"expected one of {sorted(ALLOWED_OPENAI_RETENTIONS)}"
        )
    if retention == "24h" and not supports_openai_24h_retention(
        model, supported_prefixes=supported_24h_prefixes
    ):
        raise PrefixStabilityError(f"Model {model!r} does not support prompt_cache_retention='24h'")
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
    )


def build_openai_batch_jsonl(
    items: Sequence[tuple[str, OpenAICachedRequest]],
    *,
    endpoint: str = "/v1/chat/completions",
) -> tuple[str, list[dict[str, Any]]]:
    """Build prefix-sorted OpenAI Batch API .jsonl grouped consecutively by prefix_sha256."""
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
        body = _deep_thaw(req.payload)
        max_comp = body.get("max_completion_tokens")
        if isinstance(max_comp, bool) or not isinstance(max_comp, int) or max_comp <= 0:
            raise PrefixStabilityError(
                f"Dummy pre-warmer forbidden: OpenAI batch item {cid!r} has "
                f"max_completion_tokens={max_comp!r}"
            )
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
    http_transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Send a single OpenAI 24h-cached Structured Outputs request via direct API or OmniRoute."""
    endpoint = validate_provider_endpoint_url(base_url, provider="openai")
    max_comp = int(request.payload.get("max_completion_tokens", 1024))
    _assert_projected_spend_within_budget(
        provider="openai",
        model=request.model,
        estimated_input_tokens=request.estimated_prefix_tokens
        + estimate_token_count(request.payload.get("messages", ())),
        max_output_tokens=max_comp,
        is_batch=False,
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
    )
    resolved_key = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="OPENAI_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
    )
    headers = {
        "content-type": "application/json",
        "authorization": f"Bearer {resolved_key}",
        "X-Session-Id": request.sticky_session_id,
    }
    url = f"{endpoint.base_url}/v1/chat/completions"
    transport = http_transport if http_transport is not None else urllib_http_transport
    body = canonical_json_dumps(request.payload).encode("utf-8")
    resp = transport("POST", url, headers, body, timeout)
    if not (200 <= resp.status < 300):
        raise RuntimeError(f"OpenAI Chat Completions API returned HTTP {resp.status}")
    parsed = resp.json()
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from OpenAI API, got {type(parsed).__name__}")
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
    resolved_key = _resolve_provider_api_key(
        explicit_key=api_key,
        env_var="OPENAI_API_KEY",
        is_omniroute_loopback=endpoint.is_omniroute_loopback,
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
    url = f"{endpoint.base_url}/v1/batches"
    payload = {
        "input_file_id": input_file_id,
        "endpoint": endpoint_path,
        "completion_window": completion_window,
    }
    transport = http_transport if http_transport is not None else urllib_http_transport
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
    """Exact Decimal token pricing profile (USD per 1M tokens + cache/batch multipliers)."""

    input_usd_per_1m: Decimal
    output_usd_per_1m: Decimal
    cache_read_multiplier: Decimal
    cache_write_5m_multiplier: Decimal = Decimal("1.25")
    cache_write_1h_multiplier: Decimal = Decimal("2.00")
    batch_discount_multiplier: Decimal = Decimal("0.50")


DEFAULT_ANTHROPIC_PRICING_BY_PREFIX: Mapping[str, ModelPricing] = MappingProxyType(
    {
        "claude-opus": ModelPricing(
            input_usd_per_1m=Decimal("15.00"),
            output_usd_per_1m=Decimal("75.00"),
            cache_read_multiplier=Decimal("0.10"),
        ),
        "claude-sonnet": ModelPricing(
            input_usd_per_1m=Decimal("3.00"),
            output_usd_per_1m=Decimal("15.00"),
            cache_read_multiplier=Decimal("0.10"),
        ),
        "claude-haiku": ModelPricing(
            input_usd_per_1m=Decimal("1.00"),
            output_usd_per_1m=Decimal("5.00"),
            cache_read_multiplier=Decimal("0.10"),
        ),
    }
)

DEFAULT_OPENAI_PRICING_BY_PREFIX: Mapping[str, ModelPricing] = MappingProxyType(
    {
        "gpt-5": ModelPricing(
            input_usd_per_1m=Decimal("1.25"),
            output_usd_per_1m=Decimal("10.00"),
            cache_read_multiplier=Decimal("0.10"),
            cache_write_5m_multiplier=Decimal("1.00"),
            cache_write_1h_multiplier=Decimal("1.00"),
        ),
        "gpt-4.1": ModelPricing(
            input_usd_per_1m=Decimal("2.00"),
            output_usd_per_1m=Decimal("8.00"),
            cache_read_multiplier=Decimal("0.25"),
            cache_write_5m_multiplier=Decimal("1.00"),
            cache_write_1h_multiplier=Decimal("1.00"),
        ),
        "o3": ModelPricing(
            input_usd_per_1m=Decimal("2.00"),
            output_usd_per_1m=Decimal("8.00"),
            cache_read_multiplier=Decimal("0.25"),
            cache_write_5m_multiplier=Decimal("1.00"),
            cache_write_1h_multiplier=Decimal("1.00"),
        ),
        "o4-mini": ModelPricing(
            input_usd_per_1m=Decimal("1.10"),
            output_usd_per_1m=Decimal("4.40"),
            cache_read_multiplier=Decimal("0.25"),
            cache_write_5m_multiplier=Decimal("1.00"),
            cache_write_1h_multiplier=Decimal("1.00"),
        ),
    }
)


def resolve_model_pricing(
    provider: Literal["anthropic", "openai"],
    model: str,
    *,
    pricing_override: ModelPricing | None = None,
) -> ModelPricing:
    """Resolve exact Decimal pricing profile for Anthropic or OpenAI model."""
    if pricing_override is not None:
        return pricing_override
    norm = model.strip().lower()
    if "/" in norm:
        norm = norm.split("/", 1)[1]
    table = (
        DEFAULT_ANTHROPIC_PRICING_BY_PREFIX
        if provider == "anthropic"
        else DEFAULT_OPENAI_PRICING_BY_PREFIX
    )
    for prefix, prof in table.items():
        if norm.startswith(prefix):
            return prof
    if provider == "anthropic":
        return DEFAULT_ANTHROPIC_PRICING_BY_PREFIX["claude-sonnet"]
    return DEFAULT_OPENAI_PRICING_BY_PREFIX["gpt-4.1"]


@dataclass(frozen=True, slots=True)
class PromptCacheTelemetry:
    """Exact token-economics telemetry and prefix-drift gate output."""

    provider: Literal["anthropic", "openai"]
    model: str
    is_batch: bool
    cache_ttl: str
    uncached_input_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    total_input_tokens: int
    output_tokens: int
    cache_read_ratio: Decimal
    effective_input_cost_multiplier: Decimal
    input_savings_pct: Decimal
    estimated_input_cost_usd: Decimal
    estimated_output_cost_usd: Decimal
    estimated_total_cost_usd: Decimal
    prefix_drift_alert: bool
    alert_threshold: Decimal
    is_warmup: bool
    cumulative_daily_spend_usd: Decimal
    daily_budget_usd: Decimal | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry with stringified Decimals for deterministic JSON receipts."""
        return {
            "provider": self.provider,
            "model": self.model,
            "is_batch": self.is_batch,
            "cache_ttl": self.cache_ttl,
            "uncached_input_tokens": self.uncached_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "total_input_tokens": self.total_input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_ratio": str(self.cache_read_ratio),
            "effective_input_cost_multiplier": str(self.effective_input_cost_multiplier),
            "input_savings_pct": str(self.input_savings_pct),
            "estimated_input_cost_usd": str(self.estimated_input_cost_usd),
            "estimated_output_cost_usd": str(self.estimated_output_cost_usd),
            "estimated_total_cost_usd": str(self.estimated_total_cost_usd),
            "prefix_drift_alert": self.prefix_drift_alert,
            "alert_threshold": str(self.alert_threshold),
            "is_warmup": self.is_warmup,
            "cumulative_daily_spend_usd": str(self.cumulative_daily_spend_usd),
            "daily_budget_usd": str(self.daily_budget_usd)
            if self.daily_budget_usd is not None
            else None,
        }


def compute_prompt_cache_telemetry(
    usage: Mapping[str, Any],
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
) -> PromptCacheTelemetry:
    """Compute exact Decimal cache-hit ratio, effective cost multiplier, USD spend, & drift alert.

    - Parses Anthropic `usage` (`input_tokens`, `cache_creation_input_tokens`,
      `cache_read_input_tokens`, `output_tokens`).
    - Parses OpenAI `usage` (`prompt_tokens`, `prompt_tokens_details.cached_tokens`,
      `completion_tokens`, plus Responses API `input_tokens`/`input_tokens_details.cached_tokens`).
    - Flags `prefix_drift_alert=True` whenever steady-state `cache_read_ratio < alert_threshold`
      (default `0.80`).
    - Fails closed with `DailyBudgetExceededError` if cumulative spend exceeds `daily_budget_usd`.
    """
    if not isinstance(usage, Mapping):
        raise ValueError("usage must be a mapping")
    if not isinstance(alert_threshold, Decimal) or not (
        Decimal("0") <= alert_threshold <= Decimal("1")
    ):
        raise ValueError(f"alert_threshold must be Decimal in [0, 1], got {alert_threshold!r}")
    if not isinstance(prior_daily_spend_usd, Decimal) or prior_daily_spend_usd < Decimal("0"):
        raise ValueError(
            f"prior_daily_spend_usd must be non-negative Decimal, got {prior_daily_spend_usd!r}"
        )
    if daily_budget_usd is not None and (
        not isinstance(daily_budget_usd, Decimal) or daily_budget_usd < Decimal("0")
    ):
        raise ValueError(f"daily_budget_usd must be non-negative Decimal, got {daily_budget_usd!r}")

    pricing = resolve_model_pricing(provider, model, pricing_override=pricing_override)

    if provider == "anthropic":
        if cache_ttl not in ALLOWED_ANTHROPIC_TTLS:
            raise ValueError(
                f"Anthropic telemetry requires cache_ttl in {sorted(ALLOWED_ANTHROPIC_TTLS)}, "
                f"got {cache_ttl!r}"
            )
        uncached_input = _validate_non_negative_int(
            usage.get("input_tokens", 0), name="input_tokens"
        )
        cache_write = _validate_non_negative_int(
            usage.get("cache_creation_input_tokens", 0), name="cache_creation_input_tokens"
        )
        cache_read = _validate_non_negative_int(
            usage.get("cache_read_input_tokens", 0), name="cache_read_input_tokens"
        )
        output_tokens = _validate_non_negative_int(
            usage.get("output_tokens", 0), name="output_tokens"
        )
        total_input = uncached_input + cache_write + cache_read
        write_mult = (
            pricing.cache_write_1h_multiplier
            if cache_ttl == "1h"
            else pricing.cache_write_5m_multiplier
        )
    elif provider == "openai":
        if cache_ttl not in ALLOWED_OPENAI_RETENTIONS:
            raise ValueError(
                f"OpenAI telemetry requires cache_ttl in {sorted(ALLOWED_OPENAI_RETENTIONS)}, "
                f"got {cache_ttl!r}"
            )
        if "prompt_tokens" in usage:
            total_input = _validate_non_negative_int(usage["prompt_tokens"], name="prompt_tokens")
            details = usage.get("prompt_tokens_details") or {}
        else:
            total_input = _validate_non_negative_int(
                usage.get("input_tokens", 0), name="input_tokens"
            )
            details = usage.get("input_tokens_details") or {}
        if not isinstance(details, Mapping):
            raise ValueError("OpenAI token details field must be a mapping")
        cache_read = _validate_non_negative_int(
            details.get("cached_tokens", 0), name="cached_tokens"
        )
        if cache_read > total_input:
            raise ValueError(
                f"OpenAI cached_tokens ({cache_read}) cannot exceed "
                f"total input tokens ({total_input})"
            )
        cache_write = 0
        uncached_input = total_input - cache_read
        output_tokens = _validate_non_negative_int(
            usage.get("completion_tokens", usage.get("output_tokens", 0)),
            name="completion_tokens",
        )
        write_mult = Decimal("1.00")
    else:
        raise ValueError(f"Unsupported provider for telemetry: {provider!r}")

    batch_mult = pricing.batch_discount_multiplier if is_batch else Decimal("1")

    if total_input > 0:
        cache_read_ratio = Decimal(cache_read) / Decimal(total_input)
        weighted_input_units = (
            Decimal(uncached_input)
            + Decimal(cache_write) * write_mult
            + Decimal(cache_read) * pricing.cache_read_multiplier
        )
        effective_input_cost_multiplier = (weighted_input_units * batch_mult) / Decimal(total_input)
        input_savings_pct = (Decimal("1") - effective_input_cost_multiplier) * Decimal("100")
        est_input_cost = weighted_input_units * batch_mult * pricing.input_usd_per_1m / _ONE_MILLION
    else:
        cache_read_ratio = Decimal("0")
        effective_input_cost_multiplier = Decimal("0")
        input_savings_pct = Decimal("0")
        est_input_cost = Decimal("0")

    est_output_cost = Decimal(output_tokens) * batch_mult * pricing.output_usd_per_1m / _ONE_MILLION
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
        uncached_input_tokens=uncached_input,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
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
    )


# ---------------------------------------------------------------------------
# Strict PIT & Holdout Seal (Glasserman & Lin arXiv:2309.17322 + Item #111)
# ---------------------------------------------------------------------------

PitTextAnonymizer = Callable[[str, str, date], str]


def parse_pit_filing_date(raw_date: date | datetime | str) -> date:
    """Strictly parse a PIT filing date; fail closed on invalid, bool, or unparseable inputs."""
    if isinstance(raw_date, bool) or raw_date is None:
        raise SealedHoldoutViolationError(f"Invalid PIT date value: {raw_date!r}")
    if isinstance(raw_date, datetime):
        return raw_date.date()
    if isinstance(raw_date, date):
        return raw_date
    if not isinstance(raw_date, str):
        raise SealedHoldoutViolationError(
            f"PIT date must be date, datetime, or ISO str, got {type(raw_date).__name__}"
        )
    cleaned = raw_date.strip()
    if not cleaned:
        raise SealedHoldoutViolationError("PIT date string must be non-empty")
    if _ISO_DATE_ONLY_RE.fullmatch(cleaned):
        try:
            return date.fromisoformat(cleaned)
        except ValueError as exc:
            raise SealedHoldoutViolationError(
                f"Unparseable calendar PIT date: {raw_date!r}"
            ) from exc
    if _ISO_DATETIME_RE.fullmatch(cleaned):
        iso_norm = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
        try:
            return datetime.fromisoformat(iso_norm).date()
        except ValueError as exc:
            raise SealedHoldoutViolationError(
                f"Unparseable ISO PIT datetime: {raw_date!r}"
            ) from exc
    raise SealedHoldoutViolationError(
        f"Unparseable PIT date format (expected YYYY-MM-DD or ISO-8601): {raw_date!r}"
    )


def assert_pit_holdout_seal(
    filing_date: date | datetime | str,
    *,
    allow_postwall_live: bool = False,
) -> date:
    """Enforce Item #111 PIT & Holdout Seal:
    - Unconditionally fails closed on ANY sealed holdout date in 2026-10-02..2026-10-15.
    - In historical FIT mode (allow_postwall_live=False), allows ONLY <= 2026-10-01.
    - Fails closed on invalid/unparseable date inputs.
    """
    parsed = parse_pit_filing_date(filing_date)
    if SEALED_HOLDOUT_START_DATE <= parsed <= SEALED_HOLDOUT_END_DATE:
        raise SealedHoldoutViolationError(
            f"Refusing sealed holdout date {parsed.isoformat()} inside sealed window "
            f"{SEALED_HOLDOUT_START_DATE.isoformat()}..{SEALED_HOLDOUT_END_DATE.isoformat()} "
            "(Item #111 holdout seal)"
        )
    if not allow_postwall_live and parsed > FIT_END_DATE:
        raise SealedHoldoutViolationError(
            f"Historical FIT scoring admits only dates <= {FIT_END_DATE.isoformat()}; "
            f"refusing {parsed.isoformat()} "
            "(set allow_postwall_live=True only for post-wall live OOS)"
        )
    return parsed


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
    Returns `(anonymized_text, issuer_alias)` and fails closed if raw ticker or filing date leaks.
    """
    alias = derive_issuer_alias(ticker, salt=salt)
    out = anonymizer_hook(text, ticker, filing_date) if anonymizer_hook is not None else text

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

    # Redact calendar dates and explicit years to eliminate historical narrative anchoring
    out = _TEXT_ISO_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_US_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_MONTH_DATE_RE.sub("[DATE_REDACTED]", out)
    out = _TEXT_FISCAL_YEAR_RE.sub("[PERIOD_REDACTED]", out)
    out = _TEXT_YEAR_RE.sub("[YEAR_REDACTED]", out)

    # Fail-closed leak verification
    if re.search(rf"(?i)\b{re.escape(ticker_norm)}\b", out):
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: raw ticker {ticker_norm!r} still present in text"
        )
    if filing_date.isoformat() in out:
        raise SealedHoldoutViolationError(
            f"PIT anonymization failed closed: raw filing date {filing_date.isoformat()!r} "
            "still present"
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

    Enforces mandatory PIT ticker/date anonymization for pre-wall FIT dates (<= 2026-10-01)
    and unconditional fail-closed rejection on ANY sealed holdout date (2026-10-02..2026-10-15).
    Emits both Anthropic 1h-TTL prefix-sorted Message Batch JSONL and OpenAI 24h-cached
    immutable Structured Outputs cross-check Batch JSONL.
    """
    if not filings:
        raise ValueError("Workload 1 requires at least one SecFilingDigest")

    static_rubric = (
        rubric_override if rubric_override is not None else _SEC_DILUTION_CATALYST_RUBRIC_V1
    )
    anthropic_items: list[AnthropicBatchItem] = []
    openai_items: list[tuple[str, OpenAICachedRequest]] = []
    anon_map: dict[str, dict[str, str]] = {}
    any_postwall = False

    for filing in filings:
        cid = _validate_custom_id(filing.filing_id)
        parsed_date = assert_pit_holdout_seal(
            filing.filing_date, allow_postwall_live=allow_postwall_live
        )
        is_fit_prewall = parsed_date <= FIT_END_DATE
        if not is_fit_prewall:
            any_postwall = True

        if is_fit_prewall:
            rendered_excerpt, issuer_alias = anonymize_pit_text(
                filing.excerpt_text,
                ticker=filing.ticker,
                filing_date=parsed_date,
                company_name=filing.company_name,
                cik=filing.cik,
                anonymizer_hook=anonymizer_hook,
            )
            rendered_date_label = "[DATE_REDACTED_PREWALL_FIT]"
            doc_ref = f"DOC_{hashlib.sha256(cid.encode('utf-8')).hexdigest()[:12].upper()}"
        else:
            issuer_alias = filing.ticker.strip().upper()
            if not issuer_alias:
                raise ValueError(f"Filing {cid!r} has empty ticker")
            rendered_excerpt = filing.excerpt_text
            rendered_date_label = parsed_date.isoformat()
            doc_ref = cid

        anon_map[cid] = {
            "doc_ref": doc_ref,
            "issuer_alias": issuer_alias,
            "ticker": filing.ticker.strip().upper(),
            "filing_date": parsed_date.isoformat(),
            "form_type": filing.form_type.strip().upper(),
            "anonymized": "true" if is_fit_prewall else "false",
        }

        items_str = ", ".join(filing.items) if filing.items else "NONE"
        dynamic_prompt = (
            f"DOC_REF: {doc_ref}\n"
            f"ISSUER_ALIAS: {issuer_alias}\n"
            f"FORM_TYPE: {filing.form_type.strip().upper()}\n"
            f"FILING_DATE: {rendered_date_label}\n"
            f"FORM_ITEMS: {items_str}\n"
            f"EXCERPT:\n{rendered_excerpt}\n\n"
            "Score this filing strictly per the static rubric and emit JSON only."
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
            response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
            retention=openai_retention,
            max_completion_tokens=max_tokens,
            temperature=0.0,
            enforce_min_tokens=True,
        )
        openai_items.append((cid, oai_req))

    anth_jsonl, anth_reqs = build_anthropic_message_batch_jsonl(anthropic_items)
    oai_jsonl, oai_reqs = build_openai_batch_jsonl(openai_items)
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
) -> CrossFamilyEvalWorkloadBundle:
    """Workload 2: Cross-Family Cached Eval & DSPy+GEPA Prompt Compiler batch builder.

    Pins static eval rubric + ADR invariants into 1h Anthropic / 24h OpenAI cache with
    deterministic sticky X-Session-Id for Inspect AI, DSPy+GEPA, and SkillEvaluator grading.
    """
    if not eval_items:
        raise ValueError("Workload 2 requires at least one CrossFamilyEvalItem")

    static_rubric = _CROSS_FAMILY_EVAL_RUBRIC_V1
    if adr_invariants_appendix.strip():
        static_rubric = (
            f"{static_rubric}\n\nADR INVARIANTS APPENDIX:\n{adr_invariants_appendix.strip()}"
        )

    anthropic_items: list[AnthropicBatchItem] = []
    openai_items: list[tuple[str, OpenAICachedRequest]] = []

    for item in eval_items:
        cid = _validate_custom_id(item.item_id)
        dynamic_prompt = (
            f"ITEM_ID: {cid}\n"
            f"EVAL_FRAMEWORK: {item.eval_framework}\n"
            f"REFERENCE_METRICS:\n{item.reference_metrics}\n\n"
            f"CANDIDATE_OUTPUT:\n{item.candidate_payload}\n\n"
            "Grade this candidate strictly per the pinned static rubric and emit JSON only."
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
            temperature=0.0,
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
    anthropic_model: str = "claude-opus-4-5-20251101",
    openai_model: str = "gpt-5",
    anthropic_ttl: Literal["1h", "5m"] = "1h",
    openai_retention: Literal["24h", "in_memory"] = "24h",
    max_tokens: int = 2048,
) -> MultiBreakpointAuditWorkloadBundle:
    """Workload 3: Multi-Breakpoint Full-Corpus ADR / Upstream-Release / EOD Post-Mortem Audit.

    - Breakpoint 1 (`system`, ttl='1h'): Static ADR/docs corpus + audit charter.
    - Breakpoint 2 (`static_messages`, ttl='1h'): Immutable session dossier (releases / EOD report).
    - Dynamic tail (`dynamic_messages`, uncached): Multi-angle audit questions sharing the
      exact same 2-breakpoint static prefix hash for maximum batch KV reuse.
    """
    if not isinstance(adr_corpus_text, str) or not adr_corpus_text.strip():
        raise PrefixStabilityError("adr_corpus_text must be a non-empty string")
    if not isinstance(session_dossier_text, str) or not session_dossier_text.strip():
        raise PrefixStabilityError("session_dossier_text must be a non-empty string")
    if not audit_questions:
        raise ValueError("Workload 3 requires at least one (question_id, question_text) entry")

    bp1_system_text = (
        f"{_CORPUS_AUDIT_CHARTER_V1}\n\nSTATIC ADR & DOCS CORPUS:\n{adr_corpus_text.strip()}"
    )
    bp2_dossier_text = (
        f"SESSION DOSSIER (UPSTREAM RELEASES / EOD POST-MORTEM):\n{session_dossier_text.strip()}"
    )

    anthropic_items: list[AnthropicBatchItem] = []
    openai_items: list[tuple[str, OpenAICachedRequest]] = []

    for qid_raw, question_text in audit_questions:
        cid = _validate_custom_id(qid_raw)
        if not isinstance(question_text, str) or not question_text.strip():
            raise ValueError(f"Audit question {cid!r} must be non-empty")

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
            dynamic_messages=[
                {
                    "role": "user",
                    "content": (
                        f"AUDIT_ANGLE_ID: {cid}\n"
                        f"QUESTION: {question_text.strip()}\n"
                        "Cite exact ADR IDs and dossier evidence. Emit JSON only."
                    ),
                }
            ],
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
            dynamic_user_content=(
                f"AUDIT_ANGLE_ID: {cid}\n"
                f"QUESTION: {question_text.strip()}\n"
                "Cite exact ADR IDs and dossier evidence. Emit JSON only."
            ),
            response_format=OPENAI_CORPUS_AUDIT_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_CORPUS_AUDIT_SCHEMA_SHA256,
            retention=openai_retention,
            max_completion_tokens=max_tokens,
            temperature=0.0,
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
    "ALLOWED_OPENAI_RETENTIONS",
    "ANTHROPIC_API_VERSION",
    "AnthropicBatchItem",
    "CachedPrefixBundle",
    "CrossFamilyEvalItem",
    "CrossFamilyEvalWorkloadBundle",
    "DEFAULT_ANTHROPIC_API_BASE",
    "DEFAULT_ANTHROPIC_PRICING_BY_PREFIX",
    "DEFAULT_ANTHROPIC_TTL",
    "DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD",
    "DEFAULT_OMNIROUTE_BASE",
    "DEFAULT_OPENAI_24H_MODEL_PREFIXES",
    "DEFAULT_OPENAI_API_BASE",
    "DEFAULT_OPENAI_PRICING_BY_PREFIX",
    "DEFAULT_OPENAI_RETENTION",
    "DailyBudgetExceededError",
    "EndpointAllowlistError",
    "FIT_END_DATE",
    "FORBIDDEN_LIVE_PORTS",
    "HttpResponse",
    "HttpTransport",
    "MAX_ANTHROPIC_CACHE_BREAKPOINTS",
    "MIN_CACHEABLE_TOKENS_HAIKU",
    "MIN_CACHEABLE_TOKENS_SONNET_OPUS",
    "ModelPricing",
    "MultiBreakpointAuditWorkloadBundle",
    "OPENAI_CORPUS_AUDIT_RESPONSE_FORMAT",
    "OPENAI_CORPUS_AUDIT_SCHEMA_SHA256",
    "OPENAI_EVAL_GRADER_RESPONSE_FORMAT",
    "OPENAI_EVAL_GRADER_SCHEMA_SHA256",
    "OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT",
    "OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256",
    "OpenAICachedRequest",
    "PitTextAnonymizer",
    "PrefixStabilityError",
    "PromptCacheBankError",
    "PromptCacheTelemetry",
    "SEALED_HOLDOUT_END_DATE",
    "SEALED_HOLDOUT_START_DATE",
    "SecCatalystWorkloadBundle",
    "SecFilingDigest",
    "SealedHoldoutViolationError",
    "ValidatedEndpoint",
    "anonymize_pit_text",
    "assert_no_volatile_prefix_tokens",
    "assert_pit_holdout_seal",
    "build_anthropic_batch_requests",
    "build_anthropic_message_batch_jsonl",
    "build_cached_prefix_blocks",
    "build_cross_family_eval_dspy_workload",
    "build_multi_breakpoint_corpus_audit_workload",
    "build_openai_batch_jsonl",
    "build_openai_cached_request",
    "build_sec_dilution_catalyst_workload",
    "canonical_json_dumps",
    "canonical_json_sha256",
    "compute_prompt_cache_telemetry",
    "derive_issuer_alias",
    "derive_sticky_session_id",
    "estimate_token_count",
    "make_anthropic_cache_control",
    "min_cacheable_tokens_for_model",
    "parse_pit_filing_date",
    "resolve_model_pricing",
    "send_anthropic_message",
    "send_openai_cached_request",
    "submit_anthropic_message_batch",
    "submit_openai_batch",
    "supports_openai_24h_retention",
    "urllib_http_transport",
    "validate_provider_endpoint_url",
    "verify_immutable_response_format",
]
