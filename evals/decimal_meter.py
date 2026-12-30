"""Exact Decimal 5-Category LLM Token & USD Budget Meter (Off-Hot-Path).

Fail-closed daily USD budget validation, exact Decimal Anthropic/OpenAI 5-category usage
costing (uncached input, 1h cache write, 5m cache write, cache read, output), and pure-stdlib
delegation to `src/tier0_sota/live/genai_model_labels.py` without importing `tier0_sota`.

Google (the Gemini Developer API) is priced here too: uncached input, implicitly cached input
and output, where output includes thinking tokens. Google labels also require a price row.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, Literal

import tiktoken

ALLOWED_ANTHROPIC_TTLS: frozenset[str] = frozenset({"1h", "5m"})
ALLOWED_OPENAI_RETENTIONS: frozenset[str] = frozenset({"24h", "in_memory"})
# Gemini caches a repeated prefix on its own ("implicit caching"): there is nothing to configure,
# no write fee and no storage fee. Explicit caches, which do carry a storage fee, are not used.
GOOGLE_IMPLICIT_CACHE: Literal["implicit"] = "implicit"
ALLOWED_GOOGLE_CACHE_MODES: frozenset[str] = frozenset({GOOGLE_IMPLICIT_CACHE})
GenAiProvider = Literal["anthropic", "openai", "google"]
DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD: Decimal = Decimal("0.80")
_ONE_MILLION: Decimal = Decimal("1000000")


class DailyBudgetExceededError(ValueError):
    """Raised when required daily_budget_usd is missing/<=0 or cumulative spend exceeds cap."""


def _validate_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_non_negative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _validate_finite_non_negative_decimal(value: Any, *, name: str) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value < Decimal("0"):
        raise ValueError(f"{name} must be a finite non-negative Decimal, got {value!r}")
    return value


def validate_strict_bool(value: Any, *, name: str) -> bool:
    """Enforce strict `bool` (rejects `int`, `str`, `None`; safe under `python -O`)."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a strict bool, got {type(value).__name__}")
    return value


_validate_strict_bool = validate_strict_bool


def _normalize_model_id(model: str) -> str:
    norm = model.strip().lower()
    if "/" in norm:
        norm = norm.rsplit("/", 1)[-1]
    return norm


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Exact Decimal token pricing profile (USD per 1M tokens + cache/batch/long-context tiers)."""

    input_usd_per_1m: Decimal
    output_usd_per_1m: Decimal
    cache_read_multiplier: Decimal
    cache_write_5m_multiplier: Decimal = Decimal("1.25")
    cache_write_1h_multiplier: Decimal = Decimal("2.00")
    batch_discount_multiplier: Decimal = Decimal("0.50")
    long_context_threshold_tokens: int | None = None
    long_context_input_usd_per_1m: Decimal | None = None
    long_context_output_usd_per_1m: Decimal | None = None
    long_context_cache_read_multiplier: Decimal | None = None
    long_context_batch_discount_multiplier: Decimal | None = None
    max_input_tokens: int | None = None
    batch_cache_read_usd_per_1m: Decimal | None = None
    long_context_batch_cache_read_usd_per_1m: Decimal | None = None

    def __post_init__(self) -> None:
        _validate_finite_non_negative_decimal(self.input_usd_per_1m, name="input_usd_per_1m")
        _validate_finite_non_negative_decimal(self.output_usd_per_1m, name="output_usd_per_1m")
        _validate_finite_non_negative_decimal(
            self.cache_read_multiplier, name="cache_read_multiplier"
        )
        _validate_finite_non_negative_decimal(
            self.cache_write_5m_multiplier, name="cache_write_5m_multiplier"
        )
        _validate_finite_non_negative_decimal(
            self.cache_write_1h_multiplier, name="cache_write_1h_multiplier"
        )
        _validate_finite_non_negative_decimal(
            self.batch_discount_multiplier, name="batch_discount_multiplier"
        )
        if self.long_context_threshold_tokens is not None:
            _validate_positive_int(
                self.long_context_threshold_tokens, name="long_context_threshold_tokens"
            )
        if self.max_input_tokens is not None:
            _validate_positive_int(self.max_input_tokens, name="max_input_tokens")

    def for_input_tokens(self, total_input_tokens: int, *, model_label: str = "") -> ModelPricing:
        _validate_non_negative_int(total_input_tokens, name="total_input_tokens")
        if self.max_input_tokens is not None and total_input_tokens > self.max_input_tokens:
            label = f" for {model_label}" if model_label else ""
            raise ValueError(
                f"Input length {total_input_tokens} tokens exceeds max_input_tokens "
                f"{self.max_input_tokens}{label}"
            )
        if (
            self.long_context_threshold_tokens is not None
            and total_input_tokens > self.long_context_threshold_tokens
        ):
            if (
                self.long_context_input_usd_per_1m is None
                or self.long_context_output_usd_per_1m is None
            ):
                raise ValueError(
                    f"Input length {total_input_tokens} exceeds "
                    f"{self.long_context_threshold_tokens} "
                    "with no long-context rates pinned"
                )
            return ModelPricing(
                input_usd_per_1m=self.long_context_input_usd_per_1m,
                output_usd_per_1m=self.long_context_output_usd_per_1m,
                cache_read_multiplier=(
                    self.long_context_cache_read_multiplier or self.cache_read_multiplier
                ),
                cache_write_5m_multiplier=self.cache_write_5m_multiplier,
                cache_write_1h_multiplier=self.cache_write_1h_multiplier,
                batch_discount_multiplier=(
                    self.long_context_batch_discount_multiplier or self.batch_discount_multiplier
                ),
                long_context_threshold_tokens=self.long_context_threshold_tokens,
                long_context_input_usd_per_1m=self.long_context_input_usd_per_1m,
                long_context_output_usd_per_1m=self.long_context_output_usd_per_1m,
                max_input_tokens=self.max_input_tokens,
                batch_cache_read_usd_per_1m=self.long_context_batch_cache_read_usd_per_1m,
                long_context_batch_cache_read_usd_per_1m=(
                    self.long_context_batch_cache_read_usd_per_1m
                ),
            )
        return self


def _anth_pricing(
    in_1m: str,
    out_1m: str,
    *,
    max_input_tokens: int,
    batch_cache_read_1m: str,
    cache_read_multiplier: str = "0.10",
) -> ModelPricing:
    return ModelPricing(
        input_usd_per_1m=Decimal(in_1m),
        output_usd_per_1m=Decimal(out_1m),
        cache_read_multiplier=Decimal(cache_read_multiplier),
        cache_write_5m_multiplier=Decimal("1.25"),
        cache_write_1h_multiplier=Decimal("2.00"),
        batch_discount_multiplier=Decimal("0.50"),
        max_input_tokens=max_input_tokens,
        batch_cache_read_usd_per_1m=Decimal(batch_cache_read_1m),
    )


def _oai_pricing(
    in_1m: str,
    out_1m: str,
    cr_mult: str,
    *,
    max_input_tokens: int,
    batch_cache_read_1m: str | None = None,
    long_threshold: int | None = None,
    long_in_1m: str | None = None,
    long_out_1m: str | None = None,
    long_batch_cache_read_1m: str | None = None,
) -> ModelPricing:
    return ModelPricing(
        input_usd_per_1m=Decimal(in_1m),
        output_usd_per_1m=Decimal(out_1m),
        cache_read_multiplier=Decimal(cr_mult),
        cache_write_5m_multiplier=Decimal("1.00"),
        cache_write_1h_multiplier=Decimal("1.00"),
        batch_discount_multiplier=Decimal("0.50"),
        long_context_threshold_tokens=long_threshold,
        long_context_input_usd_per_1m=Decimal(long_in_1m) if long_in_1m is not None else None,
        long_context_output_usd_per_1m=Decimal(long_out_1m) if long_out_1m is not None else None,
        long_context_cache_read_multiplier=Decimal(cr_mult) if long_threshold else None,
        long_context_batch_discount_multiplier=Decimal("0.50") if long_threshold else None,
        max_input_tokens=max_input_tokens,
        batch_cache_read_usd_per_1m=(
            Decimal(batch_cache_read_1m) if batch_cache_read_1m is not None else None
        ),
        long_context_batch_cache_read_usd_per_1m=(
            Decimal(long_batch_cache_read_1m) if long_batch_cache_read_1m is not None else None
        ),
    )


_ANTH_OPUS_45 = _anth_pricing("5.00", "25.00", max_input_tokens=200_000, batch_cache_read_1m="0.25")
_ANTH_OPUS_1M = _anth_pricing(
    "5.00", "25.00", max_input_tokens=1_000_000, batch_cache_read_1m="0.25"
)
# https://platform.claude.com/docs/en/about-claude/pricing (2026-12-12).
# 5m and 1h writes are 1.25x and 2x. The 0.50x batch discount stacks with caching.
# Both Opus and Sonnet 5.5 hits cost 0.05x input. Haiku hits cost 0.10x in either tier.
_ANTH_OPUS_55 = _anth_pricing(
    "4.00",
    "20.00",
    max_input_tokens=1_000_000,
    batch_cache_read_1m="0.10",
    cache_read_multiplier="0.05",
)
# https://platform.claude.com/docs/en/about-claude/pricing (2026-12-30).
# Opus 5.6 and Sonnet 5.6 rates match 5.5, including 0.05x cache reads ($0.20 / $0.10).
_ANTH_OPUS_56 = _anth_pricing(
    "4.00",
    "20.00",
    max_input_tokens=1_000_000,
    batch_cache_read_1m="0.10",
    cache_read_multiplier="0.05",
)
_ANTH_SONNET_45 = _anth_pricing(
    "3.00", "15.00", max_input_tokens=200_000, batch_cache_read_1m="0.15"
)
_ANTH_SONNET_1M = _anth_pricing(
    "3.00", "15.00", max_input_tokens=1_000_000, batch_cache_read_1m="0.15"
)
_ANTH_SONNET_55 = _anth_pricing(
    "2.00",
    "10.00",
    max_input_tokens=1_000_000,
    batch_cache_read_1m="0.05",
    cache_read_multiplier="0.05",
)
_ANTH_SONNET_56 = _anth_pricing(
    "2.00",
    "10.00",
    max_input_tokens=1_000_000,
    batch_cache_read_1m="0.05",
    cache_read_multiplier="0.05",
)
_ANTH_HAIKU_55 = replace(
    _anth_pricing("0.10", "0.50", max_input_tokens=1_000_000, batch_cache_read_1m="0.005"),
    long_context_threshold_tokens=100_000,
    long_context_input_usd_per_1m=Decimal("0.50"),
    long_context_output_usd_per_1m=Decimal("2.50"),
    long_context_batch_cache_read_usd_per_1m=Decimal("0.025"),
)
_ANTH_HAIKU_45 = _anth_pricing("1.00", "5.00", max_input_tokens=200_000, batch_cache_read_1m="0.05")

DEFAULT_ANTHROPIC_PRICING_BY_MODEL: Mapping[str, ModelPricing] = MappingProxyType(
    {
        "claude-opus-4-5": _ANTH_OPUS_45,
        "claude-opus-4-5-20251101": _ANTH_OPUS_45,
        "claude-opus-4-6": _ANTH_OPUS_1M,
        "claude-opus-4-6-20260205": _ANTH_OPUS_1M,
        "claude-opus-4-7": _ANTH_OPUS_1M,
        "claude-opus-4-7-20260416": _ANTH_OPUS_1M,
        "claude-opus-4-8": _ANTH_OPUS_1M,
        "claude-opus-5-5": _ANTH_OPUS_55,
        "claude-opus-5-6": _ANTH_OPUS_56,
        "claude-sonnet-4-5": _ANTH_SONNET_45,
        "claude-sonnet-4-5-20250929": _ANTH_SONNET_45,
        "claude-sonnet-4-6": _ANTH_SONNET_1M,
        "claude-sonnet-5-5": _ANTH_SONNET_55,
        "claude-sonnet-5-6": _ANTH_SONNET_56,
        "claude-haiku-4-5": _ANTH_HAIKU_45,
        "claude-haiku-4-5-20251001": _ANTH_HAIKU_45,
        "claude-haiku-5-5": _ANTH_HAIKU_55,
    }
)

_OAI_GPT5 = _oai_pricing(
    "1.25", "10.00", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.0625"
)
_OAI_GPT5_MINI = _oai_pricing(
    "0.25", "2.00", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.0125"
)
_OAI_GPT5_NANO = _oai_pricing(
    "0.05", "0.40", "0.10", max_input_tokens=272_000, batch_cache_read_1m="0.0025"
)
_OAI_GPT5_4 = _oai_pricing(
    "2.50",
    "15.00",
    "0.10",
    max_input_tokens=1_050_000,
    batch_cache_read_1m="0.13",
    long_threshold=272_000,
    long_in_1m="5.00",
    long_out_1m="22.50",
    long_batch_cache_read_1m="0.25",
)
_OAI_GPT5_5 = _oai_pricing(
    "5.00",
    "30.00",
    "0.10",
    max_input_tokens=1_050_000,
    batch_cache_read_1m="0.25",
    long_threshold=272_000,
    long_in_1m="10.00",
    long_out_1m="45.00",
    long_batch_cache_read_1m="0.50",
)

# Standard text rates and whole-request long tier, verified 2026-12-15:
# https://developers.openai.com/api/docs/models/gpt-6.3-astra
# https://developers.openai.com/api/docs/guides/prompt-caching
OPENAI_ASTRA_MODEL = "gpt-6.3-astra"
CANONICAL_ASTRA_MODEL: str = OPENAI_ASTRA_MODEL
CANONICAL_CARBON_MODEL: str = "gemini-4-carbon"
GEMINI4_MIN_MAX_OUTPUT_TOKENS: int = 4096
GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS: int = 8192
GEMINI4_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS: int = 4096
OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
_ASTRA_WRITE_30M = Decimal("1.25")
_ASTRA_WRITE_12H = Decimal("2.50")
_OAI_ASTRA_63 = _oai_pricing(
    "8.00",
    "40.00",
    "0.05",
    max_input_tokens=922_000,
    batch_cache_read_1m="0.20",
    long_threshold=272_000,
    long_in_1m="16.00",
    long_out_1m="60.00",
    long_batch_cache_read_1m="0.40",
)

DEFAULT_OPENAI_PRICING_BY_MODEL: Mapping[str, ModelPricing] = MappingProxyType(
    {
        OPENAI_ASTRA_MODEL: _OAI_ASTRA_63,
        "text-embedding-3-large": _oai_pricing("0.13", "0.00", "1.00", max_input_tokens=8_191),
        "gpt-5": _OAI_GPT5,
        "gpt-5-2025-08-07": _OAI_GPT5,
        "gpt-5-mini": _OAI_GPT5_MINI,
        "gpt-5-mini-2025-08-07": _OAI_GPT5_MINI,
        "gpt-5-nano": _OAI_GPT5_NANO,
        "gpt-5-nano-2025-08-07": _OAI_GPT5_NANO,
        "gpt-5.4": _OAI_GPT5_4,
        "gpt-5.4-2026-03-05": _OAI_GPT5_4,
        "gpt-5.5": _OAI_GPT5_5,
        "gpt-5.5-2026-04-23": _OAI_GPT5_5,
        "gpt-4.1": _oai_pricing("2.00", "8.00", "0.25", max_input_tokens=1_047_576),
        "gpt-4.1-mini": _oai_pricing("0.40", "1.60", "0.25", max_input_tokens=1_047_576),
        "gpt-4o": _oai_pricing("2.50", "10.00", "0.50", max_input_tokens=128_000),
        "gpt-4o-mini": _oai_pricing("0.15", "0.60", "0.50", max_input_tokens=128_000),
        "o3": _oai_pricing("2.00", "8.00", "0.25", max_input_tokens=200_000),
        "o4-mini": _oai_pricing("1.10", "4.40", "0.25", max_input_tokens=200_000),
    }
)

# Gemini 3.5 Flash-Lite on the Gemini Developer API, Standard paid tier, USD per 1M tokens:
# 0.30 input (text, image, video and audio alike), 2.50 output "including thinking tokens",
# 0.03 cached input. One price for every prompt size: the page lists no long-context tier for
# this model. Read on 2026-12-11 at https://aistudio.google.com/docs/pricing .
# Implicit caching has no write fee and no storage fee (https://aistudio.google.com/docs/caching ,
# same date), so both cache-write multipliers are 1.00 and are never applied. The Batch tier is
# half price (0.15 / 1.25 / 0.015); the Flex and Priority tiers are not priced here, and a
# response that reports either is settled at the reserved worst case and stops the job.
_GOOGLE_FLASH_LITE_35 = ModelPricing(
    input_usd_per_1m=Decimal("0.30"),
    output_usd_per_1m=Decimal("2.50"),
    cache_read_multiplier=Decimal("0.10"),
    cache_write_5m_multiplier=Decimal("1.00"),
    cache_write_1h_multiplier=Decimal("1.00"),
    batch_discount_multiplier=Decimal("0.50"),
    max_input_tokens=1_048_576,
    batch_cache_read_usd_per_1m=Decimal("0.015"),
)

# Gemini 4 implicit cache-write pricing takes effect 2027-01-12 UTC (1.25x base input rate,
# 5m minimum TTL; cached reads remain 0.05x). Prior to 2027-01-12 UTC, implicit writes carry no
# surcharge (1.00x). Verified at:
# https://aistudio.google.com/docs/caching#gemini-4-caching-pricing-changes
GEMINI_4_CACHE_WRITE_EFFECTIVE_AT_UTC: datetime = datetime(2027, 1, 12, 0, 0, tzinfo=UTC)
GEMINI_4_CACHE_WRITE_MULTIPLIER: Decimal = Decimal("1.25")
GEMINI_4_MODELS: frozenset[str] = frozenset(
    {"gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen"}
)

# Gemini 4 Neon on the Gemini Developer API, Standard paid tier, USD per 1M tokens:
# 3.00 input, 15.00 output "including thinking tokens", 0.15 cached input (0.05x input),
# 1.25x implicit cache-write rate effective 2027-01-12 UTC. Batch tier is half price
# (1.50 / 7.50 / 0.075). Read on 2026-12-14 at
# https://ai.google.dev/gemini-api/docs/pricing , https://aistudio.google.com/docs/pricing ,
# and https://aistudio.google.com/docs/caching#gemini-4-caching-pricing-changes .
_GOOGLE_NEON_4 = ModelPricing(
    input_usd_per_1m=Decimal("3.00"),
    output_usd_per_1m=Decimal("15.00"),
    cache_read_multiplier=Decimal("0.05"),
    cache_write_5m_multiplier=GEMINI_4_CACHE_WRITE_MULTIPLIER,
    cache_write_1h_multiplier=Decimal("1.00"),
    batch_discount_multiplier=Decimal("0.50"),
    max_input_tokens=1_048_576,
    batch_cache_read_usd_per_1m=Decimal("0.075"),
)

# Gemini 3.8 Flash on the Gemini Developer API, conservative Standard paid tier (effective
# 2027-01-01), USD per 1M tokens: 1.50 input, 7.50 output "including thinking tokens",
# 0.15 cached input (0.10x input). Batch tier is half price (0.75 / 3.75 / 0.075).
# Gemini 3.x models are unaffected by the 2027-01-12 Gemini 4 cache-write surcharge.
# Read on 2026-12-14 at https://ai.google.dev/gemini-api/docs/pricing and
# https://aistudio.google.com/docs/pricing .
_GOOGLE_FLASH_38 = ModelPricing(
    input_usd_per_1m=Decimal("1.50"),
    output_usd_per_1m=Decimal("7.50"),
    cache_read_multiplier=Decimal("0.10"),
    cache_write_5m_multiplier=Decimal("1.00"),
    cache_write_1h_multiplier=Decimal("1.00"),
    batch_discount_multiplier=Decimal("0.50"),
    max_input_tokens=1_048_576,
    batch_cache_read_usd_per_1m=Decimal("0.075"),
)

# Standard and Batch text rates, verified 2026-12-15 at
# https://aistudio.google.com/docs/pricing . Carbon and Hydrogen have flat text rates
# across the unified input/output window. Implicit caching only (1.25x write rate effective
# 2027-01-12 UTC per https://aistudio.google.com/docs/caching#gemini-4-caching-pricing-changes ),
# no long decode.
# https://aistudio.google.com/docs/models/gemini-4-carbon
# https://aistudio.google.com/docs/models/gemini-4-hydrogen
_GOOGLE_CARBON_4 = ModelPricing(
    input_usd_per_1m=Decimal("4.00"),
    output_usd_per_1m=Decimal("20.00"),
    cache_read_multiplier=Decimal("0.05"),
    cache_write_5m_multiplier=GEMINI_4_CACHE_WRITE_MULTIPLIER,
    cache_write_1h_multiplier=Decimal("1.00"),
    batch_discount_multiplier=Decimal("0.50"),
    long_context_threshold_tokens=None,
    max_input_tokens=1_048_576,
    batch_cache_read_usd_per_1m=Decimal("0.10"),
)
_GOOGLE_HYDROGEN_4 = ModelPricing(
    input_usd_per_1m=Decimal("1.50"),
    output_usd_per_1m=Decimal("7.50"),
    cache_read_multiplier=Decimal("0.05"),
    cache_write_5m_multiplier=GEMINI_4_CACHE_WRITE_MULTIPLIER,
    cache_write_1h_multiplier=Decimal("1.00"),
    batch_discount_multiplier=Decimal("0.50"),
    long_context_threshold_tokens=None,
    max_input_tokens=1_048_576,
    batch_cache_read_usd_per_1m=Decimal("0.0375"),
)

# Embedding 2 is text input only here, never generateContent.
_GOOGLE_EMBEDDING_MODEL = "gemini-embedding-2"
_GOOGLE_EMBEDDING_2 = ModelPricing(
    input_usd_per_1m=Decimal("0.20"),
    output_usd_per_1m=Decimal("0"),
    cache_read_multiplier=Decimal("1"),
    cache_write_5m_multiplier=Decimal("1"),
    cache_write_1h_multiplier=Decimal("1"),
    max_input_tokens=8192,
)

DEFAULT_GOOGLE_PRICING_BY_MODEL: Mapping[str, ModelPricing] = MappingProxyType(
    {
        "gemini-3.5-flash-lite": _GOOGLE_FLASH_LITE_35,
        "gemini-3.8-flash": _GOOGLE_FLASH_38,
        "gemini-4-neon": _GOOGLE_NEON_4,
        "gemini-4-carbon": _GOOGLE_CARBON_4,
        "gemini-4-hydrogen": _GOOGLE_HYDROGEN_4,
        _GOOGLE_EMBEDDING_MODEL: _GOOGLE_EMBEDDING_2,
    }
)


@dataclass(frozen=True, slots=True)
class GoogleOutputBound:
    """What bounds the billed output of one Gemini `generateContent` request.

    `lowest_thinking_level` is the lowest thinking level the model accepts; it cannot be turned
    off. `output_cap_bounds_thinking` records that `maxOutputTokens` caps thinking tokens and
    response tokens together, so the cap itself is the bound on billed output and the thinking
    bound adds nothing to it. `max_output_tokens_limit` is the model's output limit: a cap above
    it bounds nothing, and is also where a response could be continued in a further request.
    """

    lowest_thinking_level: str
    output_cap_bounds_thinking: bool
    max_output_tokens_limit: int
    unified_context: bool = False


# Read on 2026-12-11 (3.5 Flash-Lite) and 2026-12-14 (4 Neon, 3.8 Flash) at
# https://aistudio.google.com/docs/thinking?generate-content=true and
# https://ai.google.dev/gemini-api/docs/models :
# - gemini-3.5-flash-lite: minimal/low/medium/high (lowest: MINIMAL), 65,536 output limit.
# - gemini-4-neon: low/medium/high (lowest: LOW; minimal unsupported), 65,536 output limit.
# - gemini-3.8-flash: low/medium/high (lowest: LOW; minimal unsupported), 65,536 output limit.
# Carbon and Hydrogen use the same 65,536 synchronous limit, with long decode disabled.
# https://aistudio.google.com/docs/thinking and /docs/models/gemini-4-{carbon,hydrogen}
# (2026-12-15). The output cap includes both thoughts and response tokens.
DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL: Mapping[str, GoogleOutputBound] = MappingProxyType(
    {
        "gemini-3.5-flash-lite": GoogleOutputBound(
            lowest_thinking_level="MINIMAL",
            output_cap_bounds_thinking=True,
            max_output_tokens_limit=65_536,
        ),
        "gemini-3.8-flash": GoogleOutputBound(
            lowest_thinking_level="LOW",
            output_cap_bounds_thinking=True,
            max_output_tokens_limit=65_536,
        ),
        "gemini-4-neon": GoogleOutputBound(
            lowest_thinking_level="LOW",
            output_cap_bounds_thinking=True,
            max_output_tokens_limit=65_536,
        ),
        "gemini-4-carbon": GoogleOutputBound(
            lowest_thinking_level="LOW",
            output_cap_bounds_thinking=True,
            max_output_tokens_limit=65_536,
            unified_context=True,
        ),
        "gemini-4-hydrogen": GoogleOutputBound(
            lowest_thinking_level="LOW",
            output_cap_bounds_thinking=True,
            max_output_tokens_limit=65_536,
            unified_context=True,
        ),
    }
)


class UnknownModelPricingError(ValueError):
    """No pinned price or explicit rate is available for this model."""


def resolve_model_pricing(
    provider: GenAiProvider,
    model: str,
    *,
    pricing_override: ModelPricing | None = None,
    total_input_tokens: int | None = None,
) -> ModelPricing:
    """Resolve exact pinned Decimal pricing profile; fail closed on unknown models."""
    if isinstance(model, str) and "fable" in model.casefold():
        raise ValueError("Fable is prohibited, including pricing overrides")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    table = (
        DEFAULT_ANTHROPIC_PRICING_BY_MODEL
        if provider == "anthropic"
        else DEFAULT_OPENAI_PRICING_BY_MODEL
        if provider == "openai"
        else DEFAULT_GOOGLE_PRICING_BY_MODEL
        if provider == "google"
        else None
    )
    if table is None:
        raise ValueError(f"Unsupported provider for pricing: {provider!r}")
    prof = table.get(_normalize_model_id(model))
    if pricing_override is not None:
        if prof is not None:
            raise ValueError("pricing_override cannot replace a pinned price")
        if not isinstance(pricing_override, ModelPricing):
            raise ValueError("pricing_override must be ModelPricing")
        prof = pricing_override
    if prof is None:
        raise UnknownModelPricingError(
            f"Unknown model pricing for {provider}/{model!r}; "
            "supply pricing_override or pinned model"
        )
    return (
        prof.for_input_tokens(total_input_tokens, model_label=f"{provider}/{model!r}")
        if total_input_tokens is not None
        else prof
    )


def _validate_required_daily_budget_usd(daily_budget_usd: Decimal | None) -> Decimal:
    """Fail closed with DailyBudgetExceededError when daily_budget_usd is None or <= 0."""
    if daily_budget_usd is None:
        raise DailyBudgetExceededError(
            "Pre-flight daily budget cap required: daily_budget_usd must be a positive finite "
            "Decimal (got None)"
        )
    if not isinstance(daily_budget_usd, Decimal) or not daily_budget_usd.is_finite():
        raise ValueError(f"daily_budget_usd must be a finite Decimal, got {daily_budget_usd!r}")
    if daily_budget_usd <= Decimal("0"):
        raise DailyBudgetExceededError(
            f"Pre-flight daily budget cap must be > 0: daily_budget_usd={daily_budget_usd}"
        )
    return daily_budget_usd


def _resolve_as_of_utc(as_of: datetime | None) -> datetime:
    if as_of is None:
        return datetime.now(UTC)
    if not isinstance(as_of, datetime) or as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be a timezone-aware datetime")
    return as_of.astimezone(UTC)


def google_reservation_pricing_as_of(
    now: datetime | None,
    *,
    request_window_seconds: float = 0.0,
) -> datetime:
    """Return the conservative UTC pricing timestamp for a request starting at `now`.

    A request starting before a scheduled price increase (such as the Gemini 4 1.25x
    implicit cache-write surcharge effective 2027-01-12T00:00:00Z) can finish and settle
    after the cutoff if `now + request_window_seconds` reaches or crosses it. Pricing
    pre-call budget checks and pool reservations at `now + request_window_seconds` bounds
    liability conservatively before invocation while keeping point-in-time settlement exact.
    """
    moment = _resolve_as_of_utc(now)
    if (
        isinstance(request_window_seconds, bool)
        or not isinstance(request_window_seconds, (int, float))
        or not math.isfinite(request_window_seconds)
        or request_window_seconds < 0
    ):
        raise ValueError(
            "request_window_seconds must be a finite non-negative number, got "
            f"{request_window_seconds!r}"
        )
    return moment + timedelta(seconds=float(request_window_seconds))


def google_cache_write_multiplier(
    model: str,
    *,
    as_of: datetime | None = None,
    pricing: ModelPricing | None = None,
) -> Decimal:
    """Return the active Gemini implicit cache-write multiplier at `as_of` (UTC).

    Gemini 4 models incur a 1.25x cache-write surcharge on/after 2027-01-12T00:00:00Z
    (https://aistudio.google.com/docs/caching#gemini-4-caching-pricing-changes). Prior to that
    date, and for Gemini 3.x or embedding models, implicit cache writes carry 1.00x.
    """
    moment = _resolve_as_of_utc(as_of)
    if (
        _normalize_model_id(model) in GEMINI_4_MODELS
        and moment >= GEMINI_4_CACHE_WRITE_EFFECTIVE_AT_UTC
    ):
        return (
            pricing.cache_write_5m_multiplier
            if pricing is not None
            else GEMINI_4_CACHE_WRITE_MULTIPLIER
        )
    return Decimal("1.00")


def _check_google_context(model: str, pricing: ModelPricing, inputs: int, outputs: int) -> None:
    bound = DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL.get(_normalize_model_id(model))
    if bound is None or not bound.unified_context:
        return
    if pricing.max_input_tokens is None or inputs + outputs > pricing.max_input_tokens:
        raise ValueError(f"Input and output bounds exceed the unified context for {model}")


def _assert_projected_spend_within_budget(
    *,
    provider: GenAiProvider,
    model: str,
    estimated_input_tokens: int,
    max_output_tokens: int,
    is_batch: bool,
    daily_budget_usd: Decimal | None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_cache_write_1h_tokens: int = 0,
    estimated_cache_write_5m_tokens: int = 0,
    pricing_override: ModelPricing | None = None,
    as_of: datetime | None = None,
) -> Decimal:
    """Fail-closed pre-flight daily USD spend cap check before issuing live API traffic."""
    _validate_finite_non_negative_decimal(prior_daily_spend_usd, name="prior_daily_spend_usd")
    resolved_budget = _validate_required_daily_budget_usd(daily_budget_usd)

    uncached_in = _validate_non_negative_int(estimated_input_tokens, name="estimated_input_tokens")
    write_1h = _validate_non_negative_int(
        estimated_cache_write_1h_tokens, name="estimated_cache_write_1h_tokens"
    )
    write_5m = _validate_non_negative_int(
        estimated_cache_write_5m_tokens, name="estimated_cache_write_5m_tokens"
    )
    _validate_non_negative_int(max_output_tokens, name="max_output_tokens")
    total_projected_input = uncached_in + write_1h + write_5m

    pricing = resolve_model_pricing(
        provider,
        model,
        pricing_override=pricing_override,
        total_input_tokens=total_projected_input,
    )
    batch_mult = pricing.batch_discount_multiplier if is_batch else Decimal("1")
    weighted_input = (
        Decimal(uncached_in)
        + Decimal(write_1h) * pricing.cache_write_1h_multiplier
        + Decimal(write_5m) * pricing.cache_write_5m_multiplier
    )
    if provider == "openai" and _normalize_model_id(model) == OPENAI_ASTRA_MODEL:
        # The SDK may write the entire prefix. Reserve the longest billable retention.
        weighted_input = Decimal(total_projected_input) * _ASTRA_WRITE_12H
    if (
        provider == "google"
        and _normalize_model_id(model) == _GOOGLE_EMBEDDING_MODEL
        and (max_output_tokens != 0 or write_1h or write_5m)
    ):
        raise ValueError("Gemini Embedding 2 accepts only text input for this meter")
    if provider == "google":
        _check_google_context(model, pricing, total_projected_input, max_output_tokens)
        google_write_mult = google_cache_write_multiplier(model, as_of=as_of, pricing=pricing)
        if google_write_mult > Decimal("1"):
            # Implicit caching may write the entire prompt at 1.25x from 2027-01-12 UTC.
            weighted_input = Decimal(total_projected_input) * google_write_mult
    projected_input = weighted_input * batch_mult * pricing.input_usd_per_1m / _ONE_MILLION
    projected_output = (
        Decimal(max_output_tokens) * batch_mult * pricing.output_usd_per_1m / _ONE_MILLION
    )
    projected_total = prior_daily_spend_usd + projected_input + projected_output
    if projected_total > resolved_budget:
        raise DailyBudgetExceededError(
            f"Pre-flight daily budget cap exceeded: projected_daily_spend_usd={projected_total} > "
            f"daily_budget_usd={resolved_budget}"
        )
    return projected_total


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
    resolved = _validate_positive_int(max_tokens, name="max_tokens")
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


def resolve_google_output_bound_tokens(model: str, max_output_tokens: int | None) -> int:
    """Worst-case billed output tokens of one Gemini request: the output cap plus a thinking bound.

    Refused when the cap is missing, when the model has no recorded bound, or when its cap does
    not bound thinking. Where the cap covers thinking and response tokens together, the thinking
    bound adds nothing to it and the cap is the result.
    """
    if max_output_tokens is None:
        raise ValueError(
            "A paid Google call needs an explicit output cap: without one the billed output, "
            "thinking included, has no bound"
        )
    cap = _validate_positive_int(max_output_tokens, name="max_output_tokens")
    bound = DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL.get(_normalize_model_id(model))
    if bound is None or not bound.output_cap_bounds_thinking:
        raise ValueError(
            f"Thinking tokens of google/{model!r} cannot be bounded: no documented output bound "
            "is pinned for it"
        )
    if cap > bound.max_output_tokens_limit:
        raise ValueError(
            f"max_output_tokens={cap} is above the output limit of google/{model!r} "
            f"({bound.max_output_tokens_limit}), so it bounds nothing"
        )
    return cap


def resolve_google_lowest_thinking_level(model: str) -> str:
    """The lowest thinking level the model accepts; refused for a model with no recorded bound."""
    bound = DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL.get(_normalize_model_id(model))
    if bound is None:
        raise ValueError(f"No thinking level is pinned for google/{model!r}")
    return bound.lowest_thinking_level


def project_google_worst_case_usd(
    *,
    model: str,
    input_bound_bytes: int,
    max_output_tokens: int | None,
    as_of: datetime | None = None,
) -> Decimal:
    """Worst-case USD of one Gemini request, priced conservatively at the Standard tier.

    `input_bound_bytes` is the UTF-8 byte length of everything sent as prompt. A token is at
    least one byte, so the byte count bounds the input tokens. On/after 2027-01-12 UTC, Gemini 4
    implicit cache writes cost 1.25x base input, so every input byte is reserved at the active
    `google_cache_write_multiplier`. The output bound is the output cap plus the thinking bound of
    `resolve_google_output_bound_tokens`.
    """
    input_bound = _validate_positive_int(input_bound_bytes, name="input_bound_bytes")
    output_bound = resolve_google_output_bound_tokens(model, max_output_tokens)
    pricing = resolve_model_pricing("google", model, total_input_tokens=input_bound)
    _check_google_context(model, pricing, input_bound, output_bound)
    input_mult = google_cache_write_multiplier(model, as_of=as_of, pricing=pricing)
    return (
        Decimal(input_bound) * input_mult * pricing.input_usd_per_1m
        + Decimal(output_bound) * pricing.output_usd_per_1m
    ) / _ONE_MILLION


GOOGLE_API_KEY_ENV: str = "GEMINI_API_KEY"
# pydantic-ai and promptfoo both prefer GOOGLE_API_KEY over GEMINI_API_KEY, promptfoo also
# accepts PALM_API_KEY and VERTEX_API_KEY, and GOOGLE_GENAI_USE_VERTEXAI moves the Google SDK to
# another billing path. With any of them set, the key that would be billed is not the funded
# pool's, so a paid Google run refuses to start.
FORBIDDEN_GOOGLE_KEY_ENV_VARS: tuple[str, ...] = (
    "GOOGLE_API_KEY",
    "PALM_API_KEY",
    "VERTEX_API_KEY",
    "GOOGLE_GENAI_USE_VERTEXAI",
)


def resolve_google_api_key(
    *, explicit_key: str | None = None, env: Mapping[str, str] | None = None
) -> str:
    """Return the Gemini key of the funded pool; refuse when another Google key could win.

    The key is `GEMINI_API_KEY` (or the explicit argument). A forbidden variable that is present
    at all, even empty, is a refusal: only its name is reported, never a value.
    """
    source = os.environ if env is None else env
    present = [name for name in FORBIDDEN_GOOGLE_KEY_ENV_VARS if name in source]
    if present:
        raise PermissionError(
            f"Refusing a paid Google run while {', '.join(present)} is set: only "
            f"{GOOGLE_API_KEY_ENV} of the funded pool may select the key (fail-closed)"
        )
    key = (explicit_key if explicit_key is not None else source.get(GOOGLE_API_KEY_ENV, "")).strip()
    if not key:
        raise PermissionError(
            f"Missing banked-API credential {GOOGLE_API_KEY_ENV} for provider='google' "
            "(fail-closed; zero paid-card fallback and zero silent fake-green)"
        )
    return key


BANKED_API_TRANSPORT_ENV: str = "BANKED_API_TRANSPORT"
BANKED_API_TRANSPORT_DIRECT: Literal["direct"] = "direct"
BANKED_API_TRANSPORT_OMNIROUTE_DIRECT: Literal["omniroute-direct"] = "omniroute-direct"
ALLOWED_BANKED_API_TRANSPORTS: frozenset[str] = frozenset(
    {BANKED_API_TRANSPORT_DIRECT, BANKED_API_TRANSPORT_OMNIROUTE_DIRECT}
)
OMNIROUTE_EMERGENCY_FALLBACK_ENV: str = "OMNIROUTE_EMERGENCY_FALLBACK"
OMNIROUTE_BASE_URL_ENV: str = "OMNIROUTE_BASE_URL"
DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL: str = "http://127.0.0.1:20128"
_FORBIDDEN_TRANSPORT_LIVE_PORTS: frozenset[int] = frozenset({4001, 7496, 8796, 8798})
_FORBIDDEN_OMNIROUTE_OAUTH_ENVS: tuple[str, ...] = (
    "OMNIROUTE_USE_OAUTH",
    "OMNIROUTE_OAUTH_FALLBACK",
    "OMNIROUTE_AUTH_MODE",
)
BankedApiTransportMode = Literal["direct", "omniroute-direct"]


@dataclass(frozen=True, slots=True)
class BankedApiTransport:
    """Validated Lane-2 banked-API transport (`direct` or loopback `omniroute-direct`)."""

    mode: BankedApiTransportMode
    base_url: str | None
    emergency_fallback_disabled: bool
    api_key_only: bool = True
    combo_routing_permitted: bool = False
    interactive_oauth_admitted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "base_url": self.base_url,
            "emergency_fallback_disabled": self.emergency_fallback_disabled,
            "api_key_only": self.api_key_only,
            "combo_routing_permitted": self.combo_routing_permitted,
            "interactive_oauth_admitted": self.interactive_oauth_admitted,
        }


def resolve_banked_api_transport(
    *,
    mode: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> BankedApiTransport:
    """Resolve and fail-closed validate Lane-2 `direct` <-> `omniroute-direct` transport.

    When `omniroute-direct` is selected, requires:
    - `OMNIROUTE_EMERGENCY_FALLBACK=false` (fail-closed against silent OAuth/combo fallback),
    - strict loopback `127.0.0.1` HTTP(S) origin with explicit non-live-broker port,
    - zero `combo/*` model or path routing,
    - zero consumer OAuth overrides (`interactive_oauth_admitted=false`, `api_key_only=true`).
    """
    import urllib.parse

    source = os.environ if env is None else env
    raw_mode = (mode if mode is not None else source.get(BANKED_API_TRANSPORT_ENV, "")).strip()
    norm_mode = raw_mode.lower() if raw_mode else BANKED_API_TRANSPORT_DIRECT
    if norm_mode not in ALLOWED_BANKED_API_TRANSPORTS:
        raise ValueError(
            f"Unsupported {BANKED_API_TRANSPORT_ENV}={raw_mode!r}; expected one of "
            f"{sorted(ALLOWED_BANKED_API_TRANSPORTS)}"
        )

    if model is not None:
        if not isinstance(model, str):
            raise ValueError(f"model must be a string, got {type(model).__name__}")
        norm_model = model.strip().lower()
        if "fable" in norm_model:
            raise PermissionError("0% Fable policy prohibits this model on banked transports")
        if (
            norm_model == "combo"
            or norm_model.startswith("combo/")
            or "/combo/" in norm_model
            or ":combo/" in norm_model
        ):
            raise PermissionError(
                f"Combo routing model {model!r} is forbidden on Lane-2 banked_api transport "
                "(combo_routing_permitted=false)"
            )

    raw_fallback = source.get(OMNIROUTE_EMERGENCY_FALLBACK_ENV, "").strip().lower()
    if norm_mode == BANKED_API_TRANSPORT_DIRECT:
        return BankedApiTransport(
            mode=BANKED_API_TRANSPORT_DIRECT,
            base_url=None,
            emergency_fallback_disabled=(raw_fallback == "false"),
        )

    # `omniroute-direct` strict fail-closed validation.
    if raw_fallback != "false":
        raise PermissionError(
            f"{BANKED_API_TRANSPORT_ENV}=omniroute-direct requires "
            f"{OMNIROUTE_EMERGENCY_FALLBACK_ENV}=false "
            f"(got {source.get(OMNIROUTE_EMERGENCY_FALLBACK_ENV)!r}; fail-closed)"
        )

    for oauth_env in _FORBIDDEN_OMNIROUTE_OAUTH_ENVS:
        val = source.get(oauth_env, "").strip().lower()
        if val and val not in ("0", "false", "no", "off", "api-key", "api_key"):
            raise PermissionError(
                f"{BANKED_API_TRANSPORT_ENV}=omniroute-direct forbids consumer OAuth override "
                f"{oauth_env}={source.get(oauth_env)!r} (interactive_oauth_admitted=false)"
            )

    raw_url = (base_url if base_url is not None else source.get(OMNIROUTE_BASE_URL_ENV, "")).strip()
    if base_url is not None and not raw_url:
        raise ValueError("omniroute_base_url must be a non-empty loopback 127.0.0.1 URL")
    candidate = raw_url or DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL
    if any(ch in candidate for ch in ("\r", "\n", "\x00", " ", "\t")):
        raise ValueError(f"Invalid characters in OmniRoute base URL: {candidate!r}")
    parsed = urllib.parse.urlsplit(candidate)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("OmniRoute base URL must not contain userinfo")
    if parsed.query or parsed.fragment:
        raise ValueError("OmniRoute base URL must not contain query or fragment")
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"OmniRoute base URL must use http(s):// (got {candidate!r})")
    host = (parsed.hostname or "").lower()
    if host != "127.0.0.1":
        raise PermissionError(
            f"{BANKED_API_TRANSPORT_ENV}=omniroute-direct requires loopback 127.0.0.1 "
            f"(got host {host!r}; fail-closed)"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in OmniRoute base URL: {candidate!r}") from exc
    if port is None or port <= 0 or port > 65535:
        raise ValueError(f"OmniRoute base URL must specify an explicit valid port: {candidate!r}")
    if port in _FORBIDDEN_TRANSPORT_LIVE_PORTS:
        raise PermissionError(
            f"OmniRoute base URL targets forbidden live broker port {port} (fail-closed)"
        )
    clean_path = parsed.path.rstrip("/")
    path_lower = clean_path.lower()
    if path_lower == "/combo" or "/combo/" in path_lower or path_lower.endswith("/combo"):
        raise PermissionError(
            f"Combo routing path is forbidden on {BANKED_API_TRANSPORT_ENV}=omniroute-direct "
            "(combo_routing_permitted=false)"
        )
    normalized_url = f"{scheme}://127.0.0.1:{port}{clean_path}"
    return BankedApiTransport(
        mode=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
        base_url=normalized_url,
        emergency_fallback_disabled=True,
    )


BANKED_API_POOL_FLOOR_USD: Decimal = Decimal("25.00")
POOL_METERED_BALANCE_ENV: str = "TIER0_BANKED_API_POOL_METERED_BALANCE_USD"
POOL_METERED_BALANCE_AS_OF_ENV: str = "TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC"
POOL_STATIC_HEADROOM_ENV: str = "TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD"
POOL_LABEL_ENV: str = "TIER0_BANKED_API_POOL_LABEL"
DEFAULT_POOL_LABEL: str = "unlabeled"
# A metered balance is a reading taken at one moment, so it is only trusted for a while. The
# funded off-hot-path jobs each run once per weekday under an explicit daily budget, so a reading
# up to a day old has at most one run of each behind it. An older one spans spend it cannot show.
POOL_METERED_BALANCE_MAX_AGE_SECONDS: int = 24 * 60 * 60
# How far the reading's clock may run ahead of this host's. Beyond it the timestamp is wrong.
POOL_METERED_BALANCE_MAX_FUTURE_SKEW_SECONDS: int = 5 * 60
PoolBalanceSource = Literal["env_metered_balance", "static_fallback", "unconfigured"]
_POOL_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
_SECRET_LIKE_PREFIXES: tuple[str, ...] = ("sk-", "sk_", "pk-", "rk-", "ghp_", "xox", "akia", "eyj")


@dataclass(frozen=True, slots=True)
class BankedPoolBalance:
    """Headroom above the USD 25.00 pool floor and where that number came from.

    `env_metered_balance` is a balance reading the operator or a metering job supplied through
    the environment. `static_fallback` is a fixed configured allowance. Neither is read from
    the provider by this process, and no field here claims a provider balance readback.

    `balance_source` names where the enforced `remaining_above_floor_usd` came from. When both a
    metered reading and a static allowance are supplied the smaller one is enforced, and
    `metered_balance_usd` and `balance_as_of_utc` record the reading either way.
    """

    balance_source: PoolBalanceSource
    remaining_above_floor_usd: Decimal | None
    metered_balance_usd: Decimal | None
    balance_as_of_utc: str | None
    pool_label: str
    pool_floor_usd: Decimal = BANKED_API_POOL_FLOOR_USD

    def to_dict(self) -> dict[str, Any]:
        return {
            "balance_source": self.balance_source,
            "remaining_above_floor_usd": str(self.remaining_above_floor_usd)
            if self.remaining_above_floor_usd is not None
            else None,
            "metered_balance_usd": str(self.metered_balance_usd)
            if self.metered_balance_usd is not None
            else None,
            "balance_as_of_utc": self.balance_as_of_utc,
            "pool_label": self.pool_label,
            "pool_floor_usd": str(self.pool_floor_usd),
            "provider_balance_readback": False,
        }


def resolve_pool_label(raw: str | None = None, *, env: Mapping[str, str] | None = None) -> str:
    """Return a short, non-secret label for the banked-API pool (default `unlabeled`)."""
    source = os.environ if env is None else env
    candidate = (raw if raw is not None else source.get(POOL_LABEL_ENV, "")).strip()
    if not candidate:
        return DEFAULT_POOL_LABEL
    if not _POOL_LABEL_RE.fullmatch(candidate) or candidate.lower().startswith(
        _SECRET_LIKE_PREFIXES
    ):
        raise ValueError(
            f"{POOL_LABEL_ENV} must be 1-48 characters of [A-Za-z0-9_.-] starting with a letter "
            "or digit, and must not look like a credential"
        )
    return candidate


def _parse_pool_usd(raw: str, *, name: str) -> Decimal:
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise DailyBudgetExceededError(f"Invalid {name}={raw!r}") from exc
    if not value.is_finite():
        raise DailyBudgetExceededError(f"Invalid {name}={raw!r}")
    return value


def _assert_metered_reading_is_current(raw_as_of: str, *, now: datetime) -> None:
    """Fail closed unless the metered balance's as-of is present, well formed and recent."""
    if not raw_as_of:
        raise DailyBudgetExceededError(
            f"{POOL_METERED_BALANCE_ENV} needs {POOL_METERED_BALANCE_AS_OF_ENV}: a balance reading "
            "with no time cannot be told from a stale one (fail-closed; USD 25.00 pool floor)"
        )
    iso = f"{raw_as_of[:-1]}+00:00" if raw_as_of.endswith(("Z", "z")) else raw_as_of
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise ValueError(f"{POOL_METERED_BALANCE_AS_OF_ENV} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{POOL_METERED_BALANCE_AS_OF_ENV} must include a timezone")
    age_seconds = (now - parsed).total_seconds()
    if age_seconds > POOL_METERED_BALANCE_MAX_AGE_SECONDS:
        raise DailyBudgetExceededError(
            f"{POOL_METERED_BALANCE_AS_OF_ENV}={raw_as_of!r} is stale: older than "
            f"{POOL_METERED_BALANCE_MAX_AGE_SECONDS} seconds, so spend since that reading is "
            "unknown (fail-closed; USD 25.00 pool floor)"
        )
    if age_seconds < -POOL_METERED_BALANCE_MAX_FUTURE_SKEW_SECONDS:
        raise DailyBudgetExceededError(
            f"{POOL_METERED_BALANCE_AS_OF_ENV}={raw_as_of!r} is in the future by more than "
            f"{POOL_METERED_BALANCE_MAX_FUTURE_SKEW_SECONDS} seconds (fail-closed; USD 25.00 pool "
            "floor)"
        )


def resolve_banked_api_pool_balance(
    *,
    static_headroom_raw: str = "",
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> BankedPoolBalance:
    """Resolve pool headroom above the USD 25.00 floor, recording its true source.

    Two inputs can set it:
    - a metered balance from `TIER0_BANKED_API_POOL_METERED_BALANCE_USD`, whose headroom is the
      balance minus the floor. It must come with its time of reading in
      `TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC`, no older than
      `POOL_METERED_BALANCE_MAX_AGE_SECONDS` and no further ahead of `now` than
      `POOL_METERED_BALANCE_MAX_FUTURE_SKEW_SECONDS`;
    - a static allowance from `static_headroom_raw` (the caller's explicit cap) or, without one,
      `TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD`.

    When both are present the smaller headroom is enforced, so a metered reading never loosens
    an explicit cap; on a tie the source is the metered balance. With neither, the source is
    `unconfigured` and the headroom is None. An input that is set but malformed, stale or not
    above zero fails closed: it is never passed over in favour of the other one.
    """
    source = os.environ if env is None else env
    clock = datetime.now(UTC) if now is None else now
    if clock.tzinfo is None or clock.utcoffset() is None:
        raise ValueError("now must include a timezone")
    label = resolve_pool_label(env=source)

    metered_balance: Decimal | None = None
    metered_headroom: Decimal | None = None
    as_of: str | None = None
    raw_metered = source.get(POOL_METERED_BALANCE_ENV, "").strip()
    if raw_metered:
        metered_balance = _parse_pool_usd(raw_metered, name=POOL_METERED_BALANCE_ENV)
        metered_headroom = metered_balance - BANKED_API_POOL_FLOOR_USD
        if metered_headroom <= Decimal("0"):
            raise DailyBudgetExceededError(
                "Banked-API pool headroom above USD 25.00 floor must be > 0 "
                f"(metered balance {raw_metered!r}; USD 0.00 card liability policy)"
            )
        as_of = source.get(POOL_METERED_BALANCE_AS_OF_ENV, "").strip()
        _assert_metered_reading_is_current(as_of, now=clock)

    static_headroom: Decimal | None = None
    raw_static = static_headroom_raw.strip() or source.get(POOL_STATIC_HEADROOM_ENV, "").strip()
    if raw_static:
        static_headroom = _parse_pool_usd(raw_static, name=POOL_STATIC_HEADROOM_ENV)
        if static_headroom <= Decimal("0"):
            raise DailyBudgetExceededError(
                "Banked-API pool headroom above USD 25.00 floor must be > 0 "
                f"(got {raw_static!r}; USD 0.00 card liability policy)"
            )

    if metered_headroom is not None and (
        static_headroom is None or metered_headroom <= static_headroom
    ):
        balance_source: PoolBalanceSource = "env_metered_balance"
        headroom: Decimal | None = metered_headroom
    elif static_headroom is not None:
        balance_source, headroom = "static_fallback", static_headroom
    else:
        balance_source, headroom = "unconfigured", None
    return BankedPoolBalance(
        balance_source=balance_source,
        remaining_above_floor_usd=headroom,
        metered_balance_usd=metered_balance,
        balance_as_of_utc=as_of,
        pool_label=label,
    )


@dataclass(frozen=True, slots=True)
class PromptCacheTelemetry:
    """Exact Decimal 5-category token-economics telemetry and drift alert."""

    provider: GenAiProvider
    model: str
    is_batch: bool
    cache_ttl: str
    uncached_input_tokens: int | None
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None
    total_input_tokens: int | None
    output_tokens: int | None
    cache_read_ratio: Decimal | None
    effective_input_cost_multiplier: Decimal | None
    input_savings_pct: Decimal | None
    estimated_input_cost_usd: Decimal | None
    estimated_output_cost_usd: Decimal | None
    estimated_total_cost_usd: Decimal | None
    prefix_drift_alert: bool
    alert_threshold: Decimal
    is_warmup: bool
    cumulative_daily_spend_usd: Decimal | None
    daily_budget_usd: Decimal | None
    usage_measured: bool = True
    usage_status: Literal["MEASURED", "UNMEASURED"] = "MEASURED"
    cache_creation_1h_input_tokens: int | None = 0
    cache_creation_5m_input_tokens: int | None = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "is_batch": self.is_batch,
            "cache_ttl": self.cache_ttl,
            "usage_measured": self.usage_measured,
            "usage_status": self.usage_status,
            "uncached_input_tokens": self.uncached_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_creation_1h_input_tokens": self.cache_creation_1h_input_tokens,
            "cache_creation_5m_input_tokens": self.cache_creation_5m_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "total_input_tokens": self.total_input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_ratio": str(self.cache_read_ratio)
            if self.cache_read_ratio is not None
            else None,
            "effective_input_cost_multiplier": str(self.effective_input_cost_multiplier)
            if self.effective_input_cost_multiplier is not None
            else None,
            "input_savings_pct": str(self.input_savings_pct)
            if self.input_savings_pct is not None
            else None,
            "estimated_input_cost_usd": str(self.estimated_input_cost_usd)
            if self.estimated_input_cost_usd is not None
            else None,
            "estimated_output_cost_usd": str(self.estimated_output_cost_usd)
            if self.estimated_output_cost_usd is not None
            else None,
            "estimated_total_cost_usd": str(self.estimated_total_cost_usd)
            if self.estimated_total_cost_usd is not None
            else None,
            "prefix_drift_alert": self.prefix_drift_alert,
            "alert_threshold": str(self.alert_threshold),
            "is_warmup": self.is_warmup,
            "cumulative_daily_spend_usd": str(self.cumulative_daily_spend_usd)
            if self.cumulative_daily_spend_usd is not None
            else None,
            "daily_budget_usd": str(self.daily_budget_usd)
            if self.daily_budget_usd is not None
            else None,
        }


def _unmeasured_telemetry(
    *,
    provider: GenAiProvider,
    model: str,
    is_batch: bool,
    cache_ttl: str,
    alert_threshold: Decimal,
    is_warmup: bool,
    daily_budget_usd: Decimal | None,
    prior_daily_spend_usd: Decimal,
) -> PromptCacheTelemetry:
    if daily_budget_usd is not None and prior_daily_spend_usd > daily_budget_usd:
        raise DailyBudgetExceededError(
            f"Daily budget cap exceeded: prior_daily_spend_usd={prior_daily_spend_usd} > "
            f"daily_budget_usd={daily_budget_usd}"
        )
    return PromptCacheTelemetry(
        provider=provider,
        model=model,
        is_batch=is_batch,
        cache_ttl=cache_ttl,
        uncached_input_tokens=None,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
        total_input_tokens=None,
        output_tokens=None,
        cache_read_ratio=None,
        effective_input_cost_multiplier=None,
        input_savings_pct=None,
        estimated_input_cost_usd=None,
        estimated_output_cost_usd=None,
        estimated_total_cost_usd=None,
        prefix_drift_alert=not is_warmup,
        alert_threshold=alert_threshold,
        is_warmup=is_warmup,
        cumulative_daily_spend_usd=None,
        daily_budget_usd=daily_budget_usd,
        usage_measured=False,
        usage_status="UNMEASURED",
        cache_creation_1h_input_tokens=None,
        cache_creation_5m_input_tokens=None,
    )


def _astra_cache_writes(details: Mapping[str, Any]) -> tuple[int, Decimal]:
    """OpenAI writes are included in input. An unsplit write costs the higher rate."""
    writes = _validate_non_negative_int(details["cache_write_tokens"], name="cache_write_tokens")
    split = details.get("cache_write_tokens_details")
    if split is None:
        return writes, Decimal(writes) * _ASTRA_WRITE_12H
    if not isinstance(split, Mapping):
        raise ValueError("cache_write_tokens_details must be a mapping")
    short = _validate_non_negative_int(split.get("ttl_30m_tokens", 0), name="ttl_30m_tokens")
    long = _validate_non_negative_int(split.get("ttl_12h_tokens", 0), name="ttl_12h_tokens")
    if short + long != writes:
        raise ValueError("cache_write_tokens disagrees with the retention breakdown")
    return writes, Decimal(short) * _ASTRA_WRITE_30M + Decimal(long) * _ASTRA_WRITE_12H


def compute_prompt_cache_telemetry(
    usage: Mapping[str, Any] | None,
    *,
    provider: GenAiProvider,
    model: str,
    is_batch: bool = False,
    cache_ttl: Literal["1h", "5m", "24h", "in_memory", "implicit"] = "1h",
    alert_threshold: Decimal = DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD,
    is_warmup: bool = False,
    daily_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    pricing_override: ModelPricing | None = None,
    allow_unpriced: bool = False,
    as_of: datetime | None = None,
) -> PromptCacheTelemetry:
    """Compute exact Decimal 5-category usage cost, cache-hit ratio, and daily budget check."""
    if usage is not None and not isinstance(usage, Mapping):
        raise ValueError("usage must be a mapping or None")
    _validate_strict_bool(is_batch, name="is_batch")
    _validate_strict_bool(is_warmup, name="is_warmup")
    _validate_strict_bool(allow_unpriced, name="allow_unpriced")
    _validate_finite_non_negative_decimal(alert_threshold, name="alert_threshold")
    if alert_threshold > Decimal("1"):
        raise ValueError(f"alert_threshold must be in [0, 1], got {alert_threshold!r}")
    _validate_finite_non_negative_decimal(prior_daily_spend_usd, name="prior_daily_spend_usd")
    if daily_budget_usd is not None:
        _validate_finite_non_negative_decimal(daily_budget_usd, name="daily_budget_usd")

    def _maybe_pricing(total_input_tokens: int | None = None) -> ModelPricing | None:
        try:
            return resolve_model_pricing(
                provider,
                model,
                pricing_override=pricing_override,
                total_input_tokens=total_input_tokens,
            )
        except UnknownModelPricingError:
            if allow_unpriced and daily_budget_usd is None:
                return None
            raise

    pricing = _maybe_pricing()
    if provider == "anthropic":
        if cache_ttl not in ALLOWED_ANTHROPIC_TTLS:
            raise ValueError(f"Anthropic cache_ttl must be in {sorted(ALLOWED_ANTHROPIC_TTLS)}")
        if usage is None or usage.get("input_tokens") is None or usage.get("output_tokens") is None:
            return _unmeasured_telemetry(
                provider=provider,
                model=model,
                is_batch=is_batch,
                cache_ttl=cache_ttl,
                alert_threshold=alert_threshold,
                is_warmup=is_warmup,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
            )
        uncached_input = _validate_non_negative_int(usage["input_tokens"], name="input_tokens")
        output_tokens = _validate_non_negative_int(usage["output_tokens"], name="output_tokens")
        raw_cr = usage.get("cache_read_input_tokens")
        cache_read_obs = (
            _validate_non_negative_int(raw_cr, name="cache_read_input_tokens")
            if raw_cr is not None
            else None
        )
        cache_read = cache_read_obs or 0
        raw_cw = usage.get("cache_creation_input_tokens")
        if raw_cw is not None:
            _validate_non_negative_int(raw_cw, name="cache_creation_input_tokens")
        raw_cc = usage.get("cache_creation")
        if raw_cc is not None:
            if not isinstance(raw_cc, Mapping):
                raise ValueError("Anthropic usage.cache_creation must be a mapping")
            write_1h = _validate_non_negative_int(
                raw_cc.get("ephemeral_1h_input_tokens", 0), name="ephemeral_1h_input_tokens"
            )
            write_5m = _validate_non_negative_int(
                raw_cc.get("ephemeral_5m_input_tokens", 0), name="ephemeral_5m_input_tokens"
            )
            if raw_cw is not None and int(raw_cw) != write_1h + write_5m:
                raise ValueError(
                    f"cache_creation sum ({write_1h + write_5m}) != "
                    f"cache_creation_input_tokens ({raw_cw})"
                )
            cache_write_obs: int | None = write_1h + write_5m
            write_1h_obs: int | None = write_1h
            write_5m_obs: int | None = write_5m
        elif raw_cw is not None:
            cache_write_obs = int(raw_cw)
            write_1h = cache_write_obs if cache_ttl == "1h" else 0
            write_5m = cache_write_obs if cache_ttl == "5m" else 0
            write_1h_obs, write_5m_obs = write_1h, write_5m
        else:
            cache_write_obs = None
            write_1h = write_5m = 0
            write_1h_obs = write_5m_obs = None

        cache_write = cache_write_obs or 0
        total_input = uncached_input + cache_write + cache_read
        pricing = _maybe_pricing(total_input)
        weighted_writes = (
            Decimal(write_1h) * pricing.cache_write_1h_multiplier
            + Decimal(write_5m) * pricing.cache_write_5m_multiplier
            if pricing is not None
            else Decimal("0")
        )
        uncached_obs: int | None = uncached_input
    elif provider == "openai":
        if cache_ttl not in ALLOWED_OPENAI_RETENTIONS:
            raise ValueError(f"OpenAI cache_ttl must be in {sorted(ALLOWED_OPENAI_RETENTIONS)}")
        if usage is None:
            return _unmeasured_telemetry(
                provider=provider,
                model=model,
                is_batch=is_batch,
                cache_ttl=cache_ttl,
                alert_threshold=alert_threshold,
                is_warmup=is_warmup,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
            )
        if usage.get("prompt_tokens") is not None:
            raw_in = _validate_non_negative_int(usage["prompt_tokens"], name="prompt_tokens")
            raw_out = usage.get("completion_tokens")
            details = usage.get("prompt_tokens_details") or {}
        elif usage.get("input_tokens") is not None:
            raw_in = _validate_non_negative_int(usage["input_tokens"], name="input_tokens")
            raw_out = usage.get("output_tokens")
            details = usage.get("input_tokens_details") or {}
        else:
            raw_in = None
            raw_out = None
            details = {}
        if raw_in is None or raw_out is None:
            return _unmeasured_telemetry(
                provider=provider,
                model=model,
                is_batch=is_batch,
                cache_ttl=cache_ttl,
                alert_threshold=alert_threshold,
                is_warmup=is_warmup,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
            )
        output_tokens = _validate_non_negative_int(raw_out, name="output_tokens")
        if not isinstance(details, Mapping):
            raise ValueError("OpenAI token details must be a mapping")
        raw_cached = details.get("cached_tokens")
        cache_read_obs = (
            _validate_non_negative_int(raw_cached, name="cached_tokens")
            if raw_cached is not None
            else None
        )
        if cache_read_obs is not None and cache_read_obs > raw_in:
            raise ValueError(f"OpenAI cached_tokens ({cache_read_obs}) > total input ({raw_in})")
        cache_read = cache_read_obs or 0
        total_input = raw_in
        uncached_input = total_input - cache_read
        uncached_obs = total_input - cache_read_obs if cache_read_obs is not None else None
        cache_write_obs = write_1h_obs = write_5m_obs = None
        weighted_writes = Decimal("0")
        if _normalize_model_id(model) == OPENAI_ASTRA_MODEL:
            if details.get("cache_write_tokens") is None:
                # Without a write count every non-read could be a 12h write. Price that
                # bound without reporting an invented split. Batch applies once below.
                weighted_writes = Decimal(uncached_input) * _ASTRA_WRITE_12H
                uncached_input = 0
                uncached_obs = None
            else:
                cache_write_obs, weighted_writes = _astra_cache_writes(details)
                if cache_write_obs > uncached_input:
                    raise ValueError(
                        "OpenAI cached_tokens + cache_write_tokens exceeds total input"
                    )
                uncached_input -= cache_write_obs
                uncached_obs = uncached_input if cache_read_obs is not None else None
        pricing = _maybe_pricing(total_input)
    elif provider == "google":
        # `input_tokens` is the whole prompt, implicitly cached tokens included, and
        # `output_tokens` is the billed output, thinking tokens included. Gemini can answer with
        # usage missing or all zero; a paid call that reports no input or no output is unknown
        # usage, never free, so it is returned unmeasured and the caller settles at worst case.
        if cache_ttl not in ALLOWED_GOOGLE_CACHE_MODES:
            raise ValueError(f"Google cache_ttl must be in {sorted(ALLOWED_GOOGLE_CACHE_MODES)}")
        raw_in = usage.get("input_tokens") if usage is not None else None
        raw_out = usage.get("output_tokens") if usage is not None else None
        details = (usage.get("input_tokens_details") or {}) if usage is not None else {}
        if not isinstance(details, Mapping):
            raise ValueError("Google token details must be a mapping")
        embedding = _normalize_model_id(model) == _GOOGLE_EMBEDDING_MODEL
        if embedding:
            if raw_out is not None and _validate_non_negative_int(raw_out, name="output_tokens"):
                raise ValueError("Gemini Embedding 2 cannot report generation output")
            if details.get("cached_tokens") or details.get("modality", "text") != "text":
                raise ValueError("Gemini Embedding 2 is priced for uncached text only")
        if raw_in is None or raw_in == 0 or (not embedding and (raw_out is None or raw_out == 0)):
            return _unmeasured_telemetry(
                provider=provider,
                model=model,
                is_batch=is_batch,
                cache_ttl=cache_ttl,
                alert_threshold=alert_threshold,
                is_warmup=is_warmup,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=prior_daily_spend_usd,
            )
        total_input = _validate_positive_int(raw_in, name="input_tokens")
        output_tokens = 0 if embedding else _validate_positive_int(raw_out, name="output_tokens")
        raw_cached = details.get("cached_tokens")
        cache_read_obs = (
            _validate_non_negative_int(raw_cached, name="cached_tokens")
            if raw_cached is not None
            else None
        )
        if cache_read_obs is not None and cache_read_obs > total_input:
            raise ValueError(
                f"Google cached_tokens ({cache_read_obs}) > total input ({total_input})"
            )
        cache_read = cache_read_obs or 0
        non_cached_input = total_input - cache_read
        raw_writes = details.get("cache_write_tokens")
        if raw_writes is not None:
            if embedding:
                raise ValueError("Gemini Embedding 2 is priced for uncached text only")
            cache_write_obs = _validate_non_negative_int(raw_writes, name="cache_write_tokens")
            if cache_write_obs > non_cached_input:
                raise ValueError("Google cached_tokens + cache_write_tokens exceeds total input")
        else:
            cache_write_obs = None
        pricing = _maybe_pricing(total_input)
        write_mult = (
            google_cache_write_multiplier(model, as_of=as_of, pricing=pricing)
            if not embedding
            else Decimal("1.00")
        )
        write_1h_obs = None
        if write_mult > Decimal("1"):
            if cache_write_obs is None:
                # From 2027-01-12 UTC, any non-cached Gemini 4 input token may incur the 1.25x
                # implicit cache-write rate. Price conservatively without inventing a split.
                weighted_writes = Decimal(non_cached_input) * write_mult
                uncached_input = 0
                uncached_obs = None
                write_5m_obs = None
            else:
                weighted_writes = Decimal(cache_write_obs) * write_mult
                uncached_input = non_cached_input - cache_write_obs
                uncached_obs = uncached_input if cache_read_obs is not None else None
                write_5m_obs = cache_write_obs
        elif cache_write_obs is not None:
            weighted_writes = Decimal(cache_write_obs) * write_mult
            uncached_input = non_cached_input - cache_write_obs
            uncached_obs = uncached_input if cache_read_obs is not None else None
            write_5m_obs = cache_write_obs
        else:
            weighted_writes = Decimal("0")
            uncached_input = non_cached_input
            uncached_obs = total_input - cache_read_obs if cache_read_obs is not None else None
            write_5m_obs = None
    else:
        raise ValueError(f"Unsupported provider: {provider!r}")

    cache_read_ratio = (
        Decimal(cache_read) / Decimal(total_input) if total_input > 0 else Decimal("0")
    )
    if pricing is None:
        eff_mult = savings_pct = est_in = est_out = est_total = cumulative = None
    else:
        batch_mult = pricing.batch_discount_multiplier if is_batch else Decimal("1")
        if total_input > 0:
            if is_batch and pricing.batch_cache_read_usd_per_1m is not None:
                est_in = (
                    Decimal(uncached_input) + weighted_writes
                ) * batch_mult * pricing.input_usd_per_1m / _ONE_MILLION + Decimal(
                    cache_read
                ) * pricing.batch_cache_read_usd_per_1m / _ONE_MILLION
                full_uncached = Decimal(total_input) * pricing.input_usd_per_1m / _ONE_MILLION
                eff_mult = est_in / full_uncached if full_uncached > Decimal("0") else Decimal("0")
            else:
                weighted_total = (
                    Decimal(uncached_input)
                    + weighted_writes
                    + Decimal(cache_read) * pricing.cache_read_multiplier
                )
                eff_mult = (weighted_total * batch_mult) / Decimal(total_input)
                est_in = weighted_total * batch_mult * pricing.input_usd_per_1m / _ONE_MILLION
            savings_pct = (Decimal("1") - eff_mult) * Decimal("100")
        else:
            eff_mult = savings_pct = est_in = Decimal("0")
        est_out = Decimal(output_tokens) * batch_mult * pricing.output_usd_per_1m / _ONE_MILLION
        est_total = est_in + est_out
        cumulative = prior_daily_spend_usd + est_total
        if daily_budget_usd is not None and cumulative > daily_budget_usd:
            raise DailyBudgetExceededError(
                f"Daily budget cap exceeded: cumulative_daily_spend_usd={cumulative} > "
                f"daily_budget_usd={daily_budget_usd}"
            )

    return PromptCacheTelemetry(
        provider=provider,
        model=model,
        is_batch=is_batch,
        cache_ttl=cache_ttl,
        uncached_input_tokens=uncached_obs,
        cache_creation_input_tokens=cache_write_obs,
        cache_read_input_tokens=cache_read_obs,
        total_input_tokens=total_input,
        output_tokens=output_tokens,
        cache_read_ratio=cache_read_ratio,
        effective_input_cost_multiplier=eff_mult,
        input_savings_pct=savings_pct,
        estimated_input_cost_usd=est_in,
        estimated_output_cost_usd=est_out,
        estimated_total_cost_usd=est_total,
        prefix_drift_alert=(not is_warmup)
        and total_input > 0
        and cache_read_ratio < alert_threshold,
        alert_threshold=alert_threshold,
        is_warmup=is_warmup,
        cumulative_daily_spend_usd=cumulative,
        daily_budget_usd=daily_budget_usd,
        usage_measured=True,
        usage_status="MEASURED",
        cache_creation_1h_input_tokens=write_1h_obs,
        cache_creation_5m_input_tokens=write_5m_obs,
    )


def _load_genai_model_labels_module() -> ModuleType:
    """Load `src/tier0_sota/live/genai_model_labels.py` without importing `tier0_sota`."""
    mod_name = "_tier0_sota_genai_model_labels_ssot"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    labels_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "tier0_sota"
        / "live"
        / "genai_model_labels.py"
    )
    spec = importlib.util.spec_from_file_location(mod_name, labels_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load canonical GenAI model labels from {labels_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


def canonicalize_genai_model_label(
    model: str,
    *,
    provider: GenAiProvider,
    allow_other_fallback: bool = True,
) -> tuple[str, str]:
    """Delegate to pure-stdlib SSOT in `src/tier0_sota/live/genai_model_labels.py`.

    `google` is handled here: only an id with a Google price row is accepted.
    """
    mod = _load_genai_model_labels_module()
    if provider == "google":
        if isinstance(model, str) and model.strip().lower() not in DEFAULT_GOOGLE_PRICING_BY_MODEL:
            raise ValueError("Model has no Google price row")
        allow_other_fallback = False
    return mod.canonicalize_genai_model_label(
        model, provider=provider, allow_other_fallback=allow_other_fallback
    )


def validate_genai_low_cardinality_model(
    model: str,
    *,
    provider: GenAiProvider,
) -> str:
    """Delegate low-cardinality OTel/Prometheus model label validation to pure-stdlib SSOT."""
    return canonicalize_genai_model_label(model, provider=provider)[1]


def resolve_otel_genai_provider_name(provider: GenAiProvider) -> str:
    """The `gen_ai.system` / `gen_ai.provider.name` value for a provider.

    `anthropic` and `openai` are already the convention's own values. The Gemini Developer API
    is `gcp.gemini`: it is read from the installed OpenTelemetry semantic conventions (0.66b2,
    the version `evals.genai_meter_receipt` pins), not spelled out here.
    """
    if provider != "google":
        return provider
    semconv = importlib.import_module(
        "opentelemetry.semconv._incubating.attributes.gen_ai_attributes"
    )
    # Looked up by name: the enum is marked as moved to the separate GenAI conventions package,
    # and it is still the value set the pinned version ships.
    return str(getattr(semconv, "GenAiProviderNameValues").GCP_GEMINI.value)  # noqa: B009


PREFIX_DIGEST_SCHEMA: str = "tier0.genai-prefix-digest.v1"


def compute_prefix_digest_sha256(
    *,
    provider: GenAiProvider,
    model: str,
    prefix_parts: Any,
) -> str:
    """SHA-256 of the stable request prefix an emitter controls (provider, model, prompt text).

    Two runs with the same digest sent the same cacheable prefix, so a drop in cache reads
    between them is not explained by a prompt edit. `prefix_parts` is any JSON value: the system
    prompt string, or the unrendered prompt templates of a suite.
    """
    canonical = json.dumps(
        {
            "schema": PREFIX_DIGEST_SCHEMA,
            "provider": provider,
            "model": _normalize_model_id(model),
            "prefix_parts": prefix_parts,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_single_shot_cache_exempt(request_count: int | None) -> bool:
    """True when a run made exactly one request, which cannot read a cache it just wrote.

    Such a run is exempt from cache-read-ratio expectations; a run of several requests is not.
    """
    if isinstance(request_count, bool) or not isinstance(request_count, int):
        return False
    return request_count == 1


TELEMETRY_FAILED_STATUS: str = "TELEMETRY_FAILED"


def build_failed_telemetry_observability(
    exc: BaseException, *, mlflow_tracking_uri: str
) -> dict[str, Any]:
    """Observability record for a run whose MLflow or OTel logging raised after the paid call.

    It carries the keys a successful emit returns, with nothing claimed as logged or flushed,
    plus `telemetry_error`. The caller reports `TELEMETRY_FAILED_STATUS`, never `OK`.
    """
    return {
        "mlflow_tracking_uri": mlflow_tracking_uri,
        "experiment_id": None,
        "run_id": None,
        "otel_trace_id_hex": None,
        "otel_traces_flushed": False,
        "otel_metrics_flushed": None,
        "otel_flush_ok": False,
        "otel_flush_failures": ["telemetry_emit_failed"],
        "mlflow_trace_flush": "not_attempted",
        "telemetry_error": f"{type(exc).__name__}: {str(exc)[:300]}",
    }


def flush_mlflow_trace_logging(mlflow_module: Any) -> str:
    """Call `mlflow.flush_trace_async_logging()` when the installed MLflow exposes it.

    Returns `flushed`, `unavailable` or `error:<type>`. This drains MLflow's own trace queue; a
    span sent through a separate OTLP exporter is flushed by that exporter, not by this call.
    """
    flush = getattr(mlflow_module, "flush_trace_async_logging", None)
    if not callable(flush):
        return "unavailable"
    try:
        flush()
    except Exception as exc:  # the run is already recorded; report, never mask
        return f"error:{type(exc).__name__}"
    return "flushed"


def count_tokens_o200k(text: str) -> int:
    """Measure exact token count with pinned tiktoken o200k_base encoding."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return len(tiktoken.get_encoding("o200k_base").encode(text, disallowed_special=()))


__all__ = [
    "ALLOWED_ANTHROPIC_TTLS",
    "ALLOWED_BANKED_API_TRANSPORTS",
    "ALLOWED_GOOGLE_CACHE_MODES",
    "ALLOWED_OPENAI_RETENTIONS",
    "BANKED_API_POOL_FLOOR_USD",
    "BANKED_API_TRANSPORT_DIRECT",
    "BANKED_API_TRANSPORT_ENV",
    "BANKED_API_TRANSPORT_OMNIROUTE_DIRECT",
    "BankedApiTransport",
    "BankedApiTransportMode",
    "BankedPoolBalance",
    "CANONICAL_ASTRA_MODEL",
    "CANONICAL_CARBON_MODEL",
    "DEFAULT_ANTHROPIC_PRICING_BY_MODEL",
    "DEFAULT_CACHE_READ_RATIO_ALERT_THRESHOLD",
    "DEFAULT_GOOGLE_OUTPUT_BOUND_BY_MODEL",
    "DEFAULT_GOOGLE_PRICING_BY_MODEL",
    "DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL",
    "DEFAULT_OPENAI_PRICING_BY_MODEL",
    "DailyBudgetExceededError",
    "FORBIDDEN_GOOGLE_KEY_ENV_VARS",
    "GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS",
    "GEMINI4_MAX_OUTPUT_TOKENS_LIMIT",
    "GEMINI4_MIN_MAX_OUTPUT_TOKENS",
    "GEMINI_4_CACHE_WRITE_EFFECTIVE_AT_UTC",
    "GEMINI_4_CACHE_WRITE_MULTIPLIER",
    "GEMINI_4_MODELS",
    "GOOGLE_API_KEY_ENV",
    "GOOGLE_IMPLICIT_CACHE",
    "OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT",
    "OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS",
    "OPENAI_ASTRA_MODEL",
    "GenAiProvider",
    "GoogleOutputBound",
    "ModelPricing",
    "OMNIROUTE_BASE_URL_ENV",
    "OMNIROUTE_EMERGENCY_FALLBACK_ENV",
    "POOL_METERED_BALANCE_MAX_AGE_SECONDS",
    "POOL_METERED_BALANCE_MAX_FUTURE_SKEW_SECONDS",
    "PromptCacheTelemetry",
    "TELEMETRY_FAILED_STATUS",
    "_assert_projected_spend_within_budget",
    "_validate_required_daily_budget_usd",
    "build_failed_telemetry_observability",
    "canonicalize_genai_model_label",
    "compute_prefix_digest_sha256",
    "compute_prompt_cache_telemetry",
    "count_tokens_o200k",
    "flush_mlflow_trace_logging",
    "google_cache_write_multiplier",
    "google_reservation_pricing_as_of",
    "is_single_shot_cache_exempt",
    "project_google_worst_case_usd",
    "resolve_banked_api_pool_balance",
    "resolve_banked_api_transport",
    "resolve_google_api_key",
    "resolve_google_lowest_thinking_level",
    "resolve_google_output_bound_tokens",
    "resolve_model_pricing",
    "resolve_otel_genai_provider_name",
    "resolve_pool_label",
    "validate_gemini_carbon_output_tokens",
    "validate_genai_low_cardinality_model",
    "validate_strict_bool",
]
