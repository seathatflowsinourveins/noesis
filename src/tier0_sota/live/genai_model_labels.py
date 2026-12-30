"""Pure-stdlib single source of truth for canonical GenAI model-family labels.

Shared directly by `tier0_sota.live.performance` (package import) and
`evals.prompt_cache_bank` (loaded via `importlib.util.spec_from_file_location`
without importing `tier0_sota` package `__init__`), so isolated `src/`-only
trees and frozen live releases have zero dependency on `evals/`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

ALLOWED_GENAI_PROVIDERS: frozenset[str] = frozenset({"anthropic", "openai", "google"})
GENAI_OTHER_MODEL_BUCKET: str = "other"

CANONICAL_GENAI_MODELS_BY_PROVIDER: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "anthropic": frozenset(
            {
                "claude-3-5-haiku-20241022",
                "claude-3-5-haiku-latest",
                "claude-fable-5-2",
                "claude-haiku-4-5",
                "claude-haiku-4-5-20251001",
                "claude-haiku-5-5",
                "claude-opus-4-5",
                "claude-opus-4-5-20251101",
                "claude-opus-4-6",
                "claude-opus-4-6-20260205",
                "claude-opus-4-7",
                "claude-opus-4-7-20260416",
                "claude-opus-4-8",
                "claude-opus-5-5",
                "claude-opus-5-6",
                "claude-sonnet-4-5",
                "claude-sonnet-4-5-20250929",
                "claude-sonnet-4-6",
                "claude-sonnet-5-5",
                "claude-sonnet-5-6",
            }
        ),
        "google": frozenset(
            {
                "gemini-3.5-flash-lite",
                "gemini-3.8-flash",
                "gemini-4-carbon",
                "gemini-4-hydrogen",
                "gemini-4-neon",
                "gemini-embedding-2",
            }
        ),
        "openai": frozenset(
            {
                "gpt-4.1",
                "gpt-4.1-2025-04-14",
                "gpt-4.1-mini",
                "gpt-4.1-mini-2025-04-14",
                "gpt-4.1-nano",
                "gpt-4.1-nano-2025-04-14",
                "gpt-4o",
                "gpt-4o-2024-08-06",
                "gpt-4o-2024-11-20",
                "gpt-4o-mini",
                "gpt-4o-mini-2024-07-18",
                "gpt-5",
                "gpt-5-2025-08-07",
                "gpt-5-mini",
                "gpt-5-mini-2025-08-07",
                "gpt-5-nano",
                "gpt-5-nano-2025-08-07",
                "gpt-5.1",
                "gpt-5.1-2025-11-13",
                "gpt-5.2",
                "gpt-5.2-2025-12-11",
                "gpt-5.4",
                "gpt-5.4-2026-03-05",
                "gpt-5.4-mini",
                "gpt-5.4-mini-2026-03-17",
                "gpt-5.4-nano",
                "gpt-5.4-nano-2026-03-17",
                "gpt-5.5",
                "gpt-5.5-2026-04-23",
                "gpt-5.6",
                "gpt-6.3-astra",
                "o3",
                "o3-2025-04-16",
                "o3-mini",
                "o3-mini-2025-01-31",
                "o4-mini",
                "o4-mini-2025-04-16",
            }
        ),
    }
)
CANONICAL_GENAI_MODELS: frozenset[str] = frozenset().union(
    *CANONICAL_GENAI_MODELS_BY_PROVIDER.values()
)

CANONICAL_GENAI_MODEL_FAMILY_PATTERNS_BY_PROVIDER: Mapping[str, tuple[re.Pattern[str], ...]] = (
    MappingProxyType(
        {
            "anthropic": (
                re.compile(
                    r"^claude-(?:opus|sonnet|haiku|fable)-[45](?:-[0-9]{1,2})?"
                    r"(?:-20[2-9][0-9](?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])|-latest)?$"
                ),
                re.compile(
                    r"^claude-3(?:-[57])?-(?:opus|sonnet|haiku)"
                    r"(?:-202[4-9](?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])|-latest)?$"
                ),
            ),
            "openai": (
                re.compile(
                    r"^gpt-5(?:\.[1-9])?(?:-(?:mini|nano|pro|codex))?"
                    r"(?:-20[2-9][0-9]-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01]))?$"
                ),
                re.compile(
                    r"^gpt-(?:4\.1|4o)(?:-(?:mini|nano))?"
                    r"(?:-202[4-9]-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01]))?$"
                ),
                re.compile(
                    r"^o[134](?:-(?:mini|pro))?"
                    r"(?:-202[4-9]-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01]))?$"
                ),
            ),
        }
    )
)

LOW_CARDINALITY_MODEL_RE: re.Pattern[str] = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")
FORBIDDEN_MODEL_SECRET_PREFIXES: tuple[str, ...] = ("sk-", "pk-", "ak-", "bearer", "ghp_", "gho_")


def is_canonical_genai_model_for_provider(norm_model: str, provider: str) -> bool:
    if norm_model in CANONICAL_GENAI_MODELS_BY_PROVIDER.get(provider, frozenset()):
        return True
    patterns = CANONICAL_GENAI_MODEL_FAMILY_PATTERNS_BY_PROVIDER.get(provider, ())
    return any(pat.fullmatch(norm_model) is not None for pat in patterns)


def canonicalize_genai_model_label(
    raw_model: Any,
    *,
    provider: Literal["anthropic", "openai", "google"] | None = None,
    allow_other_fallback: bool = True,
) -> tuple[str, str]:
    """Shared producer+consumer rule: validate model and return (normalized, canonical|'other')."""
    if not isinstance(raw_model, str):
        raise ValueError(f"model must be a non-empty string, got {type(raw_model).__name__}")
    norm = raw_model.strip().lower()
    if not norm or not LOW_CARDINALITY_MODEL_RE.match(norm):
        raise ValueError(
            f"model {raw_model!r} rejected by low-cardinality GenAI attribute policy "
            "(expected ^[a-z0-9][a-z0-9._:-]{0,63}$)"
        )
    if norm.startswith(FORBIDDEN_MODEL_SECRET_PREFIXES):
        raise ValueError("model rejected: resembles secret/token material")
    if provider is not None:
        if provider not in ALLOWED_GENAI_PROVIDERS:
            raise ValueError(f"Unsupported provider: {provider!r}")
        for other_prov in ALLOWED_GENAI_PROVIDERS:
            if other_prov != provider and is_canonical_genai_model_for_provider(norm, other_prov):
                raise ValueError(
                    f"model {norm!r} belongs to provider {other_prov!r}, not {provider!r}"
                )
        if is_canonical_genai_model_for_provider(norm, provider):
            return norm, norm
    elif any(is_canonical_genai_model_for_provider(norm, prov) for prov in ALLOWED_GENAI_PROVIDERS):
        return norm, norm
    if allow_other_fallback:
        return norm, GENAI_OTHER_MODEL_BUCKET
    raise ValueError(f"model {norm!r} is not in CANONICAL_GENAI_MODELS allowlist")


def validate_genai_low_cardinality_model(
    model: str,
    *,
    provider: Literal["anthropic", "openai", "google"] | None = None,
    allow_other_fallback: bool = True,
) -> str:
    """Normalize and map a GenAI model ID onto the bounded canonical family rule or 'other'."""
    _, canon = canonicalize_genai_model_label(
        model,
        provider=provider,
        allow_other_fallback=allow_other_fallback,
    )
    return canon


__all__ = [
    "ALLOWED_GENAI_PROVIDERS",
    "CANONICAL_GENAI_MODELS",
    "CANONICAL_GENAI_MODELS_BY_PROVIDER",
    "CANONICAL_GENAI_MODEL_FAMILY_PATTERNS_BY_PROVIDER",
    "FORBIDDEN_MODEL_SECRET_PREFIXES",
    "GENAI_OTHER_MODEL_BUCKET",
    "LOW_CARDINALITY_MODEL_RE",
    "canonicalize_genai_model_label",
    "is_canonical_genai_model_for_provider",
    "validate_genai_low_cardinality_model",
]
