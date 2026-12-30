#!/usr/bin/env python3
"""Budget-Gated Off-Hot-Path Promptfoo 0.127.0 Runner & MLflow/OTel Telemetry Emitter.

Invoked off the execution hot path:
- Enforces mandatory `--daily-budget-usd` (> 0, finite Decimal) fail-closed before any call.
- Preserves CI `--network none` offline default via `--offline` (zero paid API calls).
- Only offline evaluation runs a subprocess. Its allowlist omits keys and disables dotenv.
- Google supports planning only. The pinned provider loses HTTP status on errors.
- Parses exact Promptfoo pass/fail counts and token usage via `evals.decimal_meter`.
- Logs live MLflow `:15000` run (rejects `sqlite:`/`file:`) and emits real OTel `gen_ai.*`
  spans to `:4318/v1/traces` and metrics to `:4318/v1/metrics` when live telemetry is enabled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

import yaml
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.decimal_meter import (  # noqa: E402
    GEMINI_4_CACHE_WRITE_EFFECTIVE_AT_UTC,
    GOOGLE_API_KEY_ENV,
    GOOGLE_IMPLICIT_CACHE,
    OPENAI_ASTRA_MODEL,
    TELEMETRY_FAILED_STATUS,
    BankedPoolBalance,
    DailyBudgetExceededError,
    GenAiProvider,
    _assert_projected_spend_within_budget,
    _normalize_model_id,
    _validate_positive_int,
    _validate_required_daily_budget_usd,
    build_failed_telemetry_observability,
    canonicalize_genai_model_label,
    compute_prefix_digest_sha256,
    compute_prompt_cache_telemetry,
    flush_mlflow_trace_logging,
    google_cache_write_multiplier,
    google_reservation_pricing_as_of,
    is_single_shot_cache_exempt,
    project_google_worst_case_usd,
    resolve_banked_api_pool_balance,
    resolve_banked_api_transport,
    resolve_google_lowest_thinking_level,
    resolve_google_output_bound_tokens,
    resolve_model_pricing,
)
from evals.genai_meter_receipt import (  # noqa: E402
    genai_otel_attributes,
    publish_genai_meter_observations,
)
from evals.pr_review_eval_v2.meter_and_grade import (  # noqa: E402
    LEGACY_OR_BANNED_MODEL_RE,
    MIN_NEON_VISIBLE_HEADROOM_TOKENS,
    MIN_THINKING_OUTPUT_TOKENS,
)

# Reject virtual routes and unfunded namespaces even in offline cost projections.
BANNED_OMNIROUTE_COMBO_NAMES: frozenset[str] = frozenset(
    {
        "auto",
        "combo",
        "sota-workhorse-auto",
        "sota-fast-eval-auto",
        "sota-adversary-cross-family",
        "sota-embedding-auto",
    }
)

BANNED_OMNIROUTE_NAMESPACES: frozenset[str] = frozenset(
    {
        "combo",
        "auto",
        "dva",
        "aihorde",
        "cfp",
        "ddgw",
        "mmcode",
        "unc",
        "veo-free",
        "veoaifree-web",
        "oauth",
        "openrouter",
        "bedrock",
        "vertex",
        "litellm",
    }
)

# Funded suites on Google's Gemini Developer API (frontier hydrogen default + neon quality-first).
DEFAULT_LIVE_CONFIG: Path = REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.yaml"
FRONTIER_NEON_LIVE_CONFIG: Path = (
    REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.neon.yaml"
)
FRONTIER_NEON_BUDGET3072_LIVE_CONFIG: Path = (
    REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.neon.budget3072.yaml"
)
DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL: Mapping[str, Path] = {
    "gemini-4-hydrogen": DEFAULT_LIVE_CONFIG,
    "gemini-4-neon": FRONTIER_NEON_LIVE_CONFIG,
}
# The same suite for Anthropic, used when the provider is anthropic and no config is named.
DEFAULT_ANTHROPIC_LIVE_CONFIG: Path = (
    REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.anthropic.yaml"
)
DEFAULT_OFFLINE_CONFIG: Path = (
    REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.offline.yaml"
)
DEFAULT_MLFLOW_URI: str = "http://127.0.0.1:15000"
DEFAULT_OTEL_TRACES_URL: str = "http://127.0.0.1:4318/v1/traces"
DEFAULT_OTEL_METRICS_URL: str = "http://127.0.0.1:4318/v1/metrics"
DEFAULT_EXPERIMENT_NAME: str = "noesis-promptfoo-live-regression"
FRAMEWORK_LABEL: str = "promptfoo"
DEFAULT_MODEL_ID: str = "claude-opus-5-6"
ANTHROPIC_CACHE_TTL: Literal["5m"] = "5m"
DEFAULT_GOOGLE_MODEL_ID: str = "gemini-4-hydrogen"
FRONTIER_GOOGLE_MODEL_ID: str = "gemini-4-neon"
PROMPTFOO_MODEL_ENV: str = "TIER0_PROMPTFOO_MODEL"
PINNED_PROMPTFOO_VERSION: str = "0.127.0"
# Dry-run projections allow for the full case and startup windows.
DEFAULT_CASE_TIMEOUT_SECONDS: float = 120.0
PROMPTFOO_RESERVATION_BOUNDARY_MARGIN_SECONDS: float = 300.0
PROMPTFOO_VERSION_PROBE_TIMEOUT_SECONDS: float = 60.0
# Only PATH, HOME and these flags reach the offline process. No retry flag
# (PROMPTFOO_RETRY_5XX) is among them, and the dotenv names point the bundle's `.env` loader at
# the null device: it reads DOTENV_PATH, then DOTENV_CONFIG_PATH, before `<cwd>/.env`.
PROMPTFOO_ENV_FLAGS: Mapping[str, str] = {
    "PROMPTFOO_DISABLE_TELEMETRY": "1",
    "PROMPTFOO_DISABLE_UPDATE": "1",
    "PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER": "1",
    "DOTENV_PATH": os.devnull,
    "DOTENV_CONFIG_PATH": os.devnull,
}
PROMPTFOO_ENV_PASSTHROUGH: tuple[str, ...] = ("PATH", "HOME")
_PROVIDER_KEY_ENV: Mapping[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": GOOGLE_API_KEY_ENV,
}
# This provider always reports synthetic usage (evals/promptfoo_live/offline_provider.cjs).
_OFFLINE_INPUT_TOKENS = 120
_OFFLINE_OUTPUT_TOKENS = 32


def _estimate_prompt_tokens(template: str, case: Any, tools: list[Any]) -> int:
    """Conservative offline estimate for one text packet, including serialized tool schemas."""
    if not isinstance(case, dict) or case.keys() - {"description", "vars"}:
        raise ValueError("Unsupported case overrides or missing token estimate")
    variables = case.get("vars")
    if not isinstance(variables, dict) or not all(isinstance(v, str) for v in variables.values()):
        raise ValueError("Expected scalar text variables for one request per case")
    packet = variables.get("packet_json")
    if not packet or packet.startswith("file://"):
        raise ValueError("Missing inline packet_json for prompt token estimate")
    rendered = template.replace("{{packet_json}}", packet)
    # Count one token per escaped byte of the text request, including message framing.
    # Reject any expansion that could change the payload after this measurement.
    payload = json.dumps({"messages": [{"role": "user", "content": rendered}], "tools": tools})
    if any(marker in payload for marker in ("{{", "{%", "{#", "file://", "${")):
        raise ValueError("Cannot estimate dynamic Promptfoo content")
    # Auto tool choice adds a system prompt: 286 tokens on Haiku 5.5, 285 on Opus and Sonnet 5.6.
    return len(payload.encode("utf-8")) + (286 if tools else 0)


@dataclass(frozen=True)
class _Preflight:
    estimates: list[int]
    max_tokens: int
    cases_path: Path
    config: dict[str, Any]


def _resolve_promptfoo_preflight_spec(
    cfg: Path, *, offline: bool, provider: str, model: str
) -> _Preflight:
    """Accept only the single-call text suite whose full cost can be bounded offline."""
    loaded = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or loaded.keys() - {
        "description",
        "providers",
        "prompts",
        "defaultTest",
        "tests",
    }:
        raise ValueError("Unsupported Promptfoo config or unpriced overrides")
    if loaded.get("tests") != "file://cases.json":
        raise ValueError("Expected explicit Promptfoo tests: file://cases.json")
    cases_path = (cfg.parent / "cases.json").resolve()
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Promptfoo cases must be a non-empty JSON list")
    # Dispatch the exact inputs we priced. No later YAML parsing, globbing or case reload.
    loaded["tests"] = cases
    providers = loaded.get("providers")
    if offline:
        if providers != ["file://offline_provider.cjs"] or cfg.resolve() != DEFAULT_OFFLINE_CONFIG:
            raise ValueError("Offline dispatch requires the tracked offline provider")
        return _Preflight(
            [_OFFLINE_INPUT_TOKENS] * len(cases), _OFFLINE_OUTPUT_TOKENS, cases_path, loaded
        )

    if not isinstance(providers, list) or len(providers) != 1 or not isinstance(providers[0], dict):
        raise ValueError("Expected a single priced Promptfoo provider")
    entry = providers[0]
    if (
        provider != "anthropic"
        or model not in {"claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"}
        or entry.get("id") != f"anthropic:messages:{model}"
        or entry.keys() != {"id", "config"}
    ):
        raise ValueError("Missing, unsupported or mismatched Promptfoo model id")
    config = entry["config"]
    if not isinstance(config, dict) or config.keys() - {
        "max_tokens",
        "temperature",
        "cache_control",
        "tools",
    }:
        raise ValueError("Only standard global Messages pricing is supported")
    max_tokens = _validate_positive_int(config.get("max_tokens"), name="max_tokens")
    if "cache_control" in config and config["cache_control"] != {"type": "ephemeral"}:
        raise ValueError("Expected 5-minute ephemeral cache writes")
    tools = config.get("tools", [])
    if not isinstance(tools, list) or any(
        not isinstance(tool, dict)
        or tool.keys() - {"name", "description", "input_schema"}
        or not tool.get("name")
        or not isinstance(tool.get("input_schema"), dict)
        for tool in tools
    ):
        raise ValueError("Expected inline client tool definitions")
    if "defaultTest" in loaded and loaded["defaultTest"] != {
        "assert": [{"type": "javascript", "value": "file://grade_live_harness.cjs"}]
    }:
        raise ValueError("Unsupported test overrides or paid graders")
    if "defaultTest" in loaded:
        grader = cfg.resolve().parent / "grade_live_harness.cjs"
        loaded["defaultTest"]["assert"][0]["value"] = f"file://{grader}"
    prompts = loaded.get("prompts")
    if (
        not isinstance(prompts, list)
        or len(prompts) != 1
        or not isinstance(prompts[0], str)
        or not prompts[0].strip()
    ):
        raise ValueError("Expected one non-empty inline text prompt")
    template = prompts[0]
    if template.lstrip().startswith(("[", "{")) and not template.startswith("{{"):
        messages = json.loads(template)
        if not isinstance(messages, list) or not messages:
            raise ValueError("Expected inline text messages")
        for message in messages:
            if not isinstance(message, dict) or message.keys() != {"role", "content"}:
                raise ValueError("Unsupported message shape")
            content = message["content"]
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or any(
                not isinstance(block, dict)
                or block.get("type") != "text"
                or not isinstance(block.get("text"), str)
                or block.keys() - {"type", "text", "cache_control"}
                or ("cache_control" in block and block["cache_control"] != {"type": "ephemeral"})
                for block in content
            ):
                raise ValueError("Only text and 5-minute cache blocks are priced")
    return _Preflight(
        [_estimate_prompt_tokens(template, case, tools) for case in cases],
        max_tokens,
        cases_path,
        loaded,
    )


def _project_cold_suite(
    estimates: list[int],
    *,
    model: str,
    max_tokens: int,
    cap: Decimal,
    is_batch: bool,
    cache_ttl: Literal["5m", "1h"],
    inference_geo: str,
) -> Decimal:
    """Price each request in its own tier, then enforce the cumulative cap."""
    if is_batch is not False or cache_ttl != ANTHROPIC_CACHE_TTL or inference_geo != "global":
        raise ValueError("Unpriced Promptfoo billing mode")
    if not estimates:
        raise ValueError("Missing prompt token estimates")
    projected = Decimal("0")
    for tokens in estimates:
        cost = compute_prompt_cache_telemetry(
            {
                "input_tokens": 0,
                "cache_creation_input_tokens": _validate_positive_int(tokens, name="prompt tokens"),
                "output_tokens": max_tokens,
            },
            provider="anthropic",
            model=model,
            is_batch=is_batch,
            cache_ttl=cache_ttl,
        )
        if not cost.estimated_input_cost_usd or not cost.estimated_output_cost_usd:
            raise ValueError("Missing positive Promptfoo input or output rate")
        projected += cost.estimated_input_cost_usd + cost.estimated_output_cost_usd
    if projected > cap:
        raise DailyBudgetExceededError(
            f"Pre-flight daily budget cap exceeded: projected_daily_spend_usd={projected} > "
            f"daily_budget_usd={cap}"
        )
    return projected


def compute_promptfoo_prefix_digest(
    cfg: Path,
    *,
    provider: GenAiProvider,
    model: str,
) -> str:
    """Digest of the suite's unrendered prompt templates, the prefix every case shares."""
    loaded = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    prompts = loaded.get("prompts") if isinstance(loaded, Mapping) else None
    return compute_prefix_digest_sha256(provider=provider, model=model, prefix_parts=prompts)


def resolve_live_mlflow_uri(uri: str | None = None) -> str:
    """Validate HTTP(S) MLflow URI fail-closed (prohibits sqlite:/file: split-brain)."""
    candidate = (uri if uri is not None else os.environ.get("MLFLOW_TRACKING_URI", "")).strip()
    if not candidate:
        candidate = DEFAULT_MLFLOW_URI
    parsed = urllib.parse.urlsplit(candidate)
    if (parsed.scheme or "").lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"MLflow tracking URI must be http(s):// (got {candidate!r}); sqlite:/file: rejected"
        )
    return candidate.rstrip("/")


def _google_row_usage(usage: Any) -> tuple[int, int, int] | None:
    """Uncached input, billed output and cached input of one Google result row, or None.

    Promptfoo 0.127.0 reports `prompt` with cached tokens included, `cached` beside it, and
    `completion` WITHOUT thinking tokens, which are in `completionDetails.reasoning`. Thinking
    is billed as output, so it is added here. A row with no input or no output is unknown usage,
    not a free call.
    """
    if not isinstance(usage, Mapping) or (
        "numRequests" in usage
        and (type(usage["numRequests"]) is not int or usage["numRequests"] != 1)
    ):
        return None
    details = usage.get("completionDetails")
    raw = (
        usage.get("prompt"),
        usage.get("completion"),
        usage.get("cached") or 0,
        (details.get("reasoning") if isinstance(details, Mapping) else 0) or 0,
    )
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in raw):
        return None
    prompt, completion, cached, reasoning = raw
    if prompt <= 0 or completion + reasoning <= 0 or cached > prompt:
        return None
    return prompt - cached, completion + reasoning, cached


def _case_usage_map(
    provider: GenAiProvider,
    *,
    uncached_input: int,
    output: int,
    cache_read: int,
    cache_creation: int,
) -> dict[str, Any]:
    if provider == "google":
        return {
            "input_tokens": uncached_input + cache_read,
            "output_tokens": output,
            "input_tokens_details": {"cached_tokens": cache_read},
        }
    if provider == "anthropic":
        return {
            "input_tokens": uncached_input,
            "output_tokens": output,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_creation,
        }
    return {
        "prompt_tokens": uncached_input + cache_read + cache_creation,
        "completion_tokens": output,
        "prompt_tokens_details": {
            "cached_tokens": cache_read,
            **({"cache_write_tokens": cache_creation} if cache_creation else {}),
        },
    }


def _cache_ttl_for(provider: GenAiProvider) -> Literal["5m", "24h", "implicit"]:
    if provider == "anthropic":
        return ANTHROPIC_CACHE_TTL
    return GOOGLE_IMPLICIT_CACHE if provider == "google" else "24h"


def parse_promptfoo_output(
    raw_output: Mapping[str, Any],
    *,
    provider: GenAiProvider = "anthropic",
    model: str = DEFAULT_MODEL_ID,
    daily_budget_usd: Decimal,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    expected_cases: int | None = None,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Extract pass/fail counts and exact Decimal 5-category cost from Promptfoo JSON output."""
    summary, _ = _parse_promptfoo_output_with_cases(
        raw_output,
        provider=provider,
        model=model,
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        expected_cases=expected_cases,
        as_of=as_of,
    )
    return summary


def _parse_promptfoo_output_with_cases(
    raw_output: Mapping[str, Any],
    *,
    provider: GenAiProvider = "anthropic",
    model: str = DEFAULT_MODEL_ID,
    daily_budget_usd: Decimal,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    expected_cases: int | None = None,
    as_of: datetime | None = None,
    case_as_of: Sequence[datetime | None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any] | None]]:
    """Return the suite summary and, per result row, its usage map (None when unmeasured)."""
    _validate_required_daily_budget_usd(daily_budget_usd)
    malformed = False
    if not isinstance(raw_output, Mapping):
        malformed = True
        rows: list[Any] = []
    else:
        results_block = raw_output.get("results")
        if not isinstance(results_block, Mapping):
            malformed = True
            rows = []
        else:
            raw_rows = results_block.get("results")
            if not isinstance(raw_rows, list):
                malformed = True
                rows = []
            else:
                rows = raw_rows

    passed = 0
    failed = 0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_creation_tokens = 0
    measured_usage_rows = 0
    missing_usage_rows = 0
    case_usages: list[dict[str, Any] | None] = []

    for row in rows:
        if not isinstance(row, Mapping):
            malformed = True
            continue
        if bool(row.get("success")):
            passed += 1
        else:
            failed += 1
        resp = row.get("response")
        usage = resp.get("tokenUsage") if isinstance(resp, Mapping) else None
        if provider == "google":
            google_usage = _google_row_usage(usage)
            if google_usage is None:
                missing_usage_rows += 1
                case_usages.append(None)
                continue
            row_uncached, row_output, row_cache_read = google_usage
            input_tokens += row_uncached
            output_tokens += row_output
            cache_read_tokens += row_cache_read
            measured_usage_rows += 1
            case_usages.append(
                _case_usage_map(
                    provider,
                    uncached_input=row_uncached,
                    output=row_output,
                    cache_read=row_cache_read,
                    cache_creation=0,
                )
            )
            continue
        raw_in = (
            usage.get("prompt")
            if isinstance(usage, Mapping) and usage.get("prompt") is not None
            else (usage.get("input_tokens") if isinstance(usage, Mapping) else None)
        )
        raw_out = (
            usage.get("completion")
            if isinstance(usage, Mapping) and usage.get("completion") is not None
            else (usage.get("output_tokens") if isinstance(usage, Mapping) else None)
        )
        if (
            isinstance(usage, Mapping)
            and raw_in is not None
            and raw_out is not None
            and not isinstance(raw_in, bool)
            and not isinstance(raw_out, bool)
        ):
            details = (
                usage.get("completionDetails")
                if isinstance(usage.get("completionDetails"), Mapping)
                else {}
            )
            raw_cache_read = (
                details.get("cacheReadInputTokens")
                if details.get("cacheReadInputTokens") is not None
                else (
                    usage.get("cache_read_input_tokens")
                    if usage.get("cache_read_input_tokens") is not None
                    else usage.get("cached")
                )
            )
            raw_cache_create = (
                details.get("cacheCreationInputTokens")
                if details.get("cacheCreationInputTokens") is not None
                else usage.get("cache_creation_input_tokens")
            )
            row_cache_read = int(raw_cache_read or 0)
            row_cache_create = int(raw_cache_create or 0)
            if usage.get("prompt") is not None:
                row_uncached = max(0, int(raw_in) - row_cache_read - row_cache_create)
            else:
                row_uncached = int(raw_in)
            input_tokens += row_uncached
            output_tokens += int(raw_out)
            cache_read_tokens += row_cache_read
            cache_creation_tokens += row_cache_create
            measured_usage_rows += 1
            case_usages.append(
                _case_usage_map(
                    provider,
                    uncached_input=row_uncached,
                    output=int(raw_out),
                    cache_read=row_cache_read,
                    cache_creation=row_cache_create,
                )
            )
        else:
            missing_usage_rows += 1
            case_usages.append(None)

    total_cases = passed + failed
    # Tier and context limits belong to a request. Summing tokens first can reprice
    # every Haiku case or reject a valid suite as a single oversized message.
    ttl = _cache_ttl_for(provider)
    telemetry = compute_prompt_cache_telemetry(
        None,
        provider=provider,
        model=model,
        is_batch=False,
        cache_ttl=ttl,
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        as_of=as_of,
    )
    if total_cases and not missing_usage_rows and not malformed:
        input_cost = output_cost = full_cost = Decimal("0")
        cumulative = prior_daily_spend_usd
        active_as_of: list[datetime | None] = []
        for idx, case_usage in enumerate(case_usages):
            row_as_of = (
                case_as_of[idx] if case_as_of is not None and idx < len(case_as_of) else as_of
            )
            active_as_of.append(row_as_of)
            telemetry = compute_prompt_cache_telemetry(
                case_usage,
                provider=provider,
                model=model,
                is_batch=False,
                cache_ttl=ttl,
                daily_budget_usd=daily_budget_usd,
                prior_daily_spend_usd=cumulative,
                as_of=row_as_of,
            )
            if (
                telemetry.estimated_input_cost_usd is None
                or telemetry.estimated_output_cost_usd is None
                or telemetry.total_input_tokens is None
                or telemetry.cumulative_daily_spend_usd is None
            ):
                raise ValueError("Missing cost for a measured Promptfoo case")
            cumulative = telemetry.cumulative_daily_spend_usd
            input_cost += telemetry.estimated_input_cost_usd
            output_cost += telemetry.estimated_output_cost_usd
            n = telemetry.total_input_tokens
            rate = resolve_model_pricing(provider, model, total_input_tokens=n)
            full_cost += n * rate.input_usd_per_1m / 1_000_000
        total_input = input_tokens + cache_read_tokens + cache_creation_tokens
        ratio = Decimal(cache_read_tokens) / total_input if total_input else Decimal("0")
        effective = input_cost / full_cost if full_cost else Decimal("0")
        astra = provider == "openai" and _normalize_model_id(model) == OPENAI_ASTRA_MODEL
        google_paid_writes = provider == "google" and any(
            google_cache_write_multiplier(model, as_of=moment) > Decimal("1")
            for moment in (active_as_of or [as_of])
        )
        known_writes = provider == "anthropic" or (
            astra
            and all(
                case and "cache_write_tokens" in case["prompt_tokens_details"]
                for case in case_usages
            )
        )
        telemetry = replace(
            telemetry,
            uncached_input_tokens=(
                input_tokens if (not astra and not google_paid_writes) or known_writes else None
            ),
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read_tokens,
            total_input_tokens=total_input,
            cache_creation_input_tokens=cache_creation_tokens if known_writes else None,
            cache_creation_5m_input_tokens=cache_creation_tokens
            if provider == "anthropic"
            else None,
            estimated_input_cost_usd=input_cost,
            estimated_output_cost_usd=output_cost,
            estimated_total_cost_usd=input_cost + output_cost,
            cache_read_ratio=ratio,
            effective_input_cost_multiplier=effective,
            input_savings_pct=(1 - effective) * 100 if full_cost else Decimal("0"),
            prefix_drift_alert=total_input > 0 and ratio < telemetry.alert_threshold,
        )
    case_count_matches = (
        total_cases == expected_cases if expected_cases is not None else total_cases > 0
    )
    output_valid = (not malformed) and (total_cases > 0) and case_count_matches
    summary: dict[str, Any] = {
        "total_cases": total_cases,
        "expected_cases": expected_cases,
        "case_count_matches": case_count_matches,
        "output_valid": output_valid,
        "malformed_output": malformed,
        "passed_cases": passed,
        "failed_cases": failed,
        "pass_rate": round(passed / total_cases, 4) if total_cases > 0 else 0.0,
        "measured_usage_rows": measured_usage_rows,
        "missing_usage_rows": missing_usage_rows,
        "telemetry": telemetry.to_dict(),
    }
    return summary, case_usages


def emit_promptfoo_telemetry(
    summary: Mapping[str, Any],
    *,
    provider: GenAiProvider = "anthropic",
    model: str = DEFAULT_MODEL_ID,
    mlflow_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    otel_traces_url: str = DEFAULT_OTEL_TRACES_URL,
    otel_metrics_url: str = DEFAULT_OTEL_METRICS_URL,
    emit_live: bool = False,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
    run_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit OTel gen_ai.* span/metrics and optionally log run to live MLflow :15000.

    `run_context` carries the non-secret run facts recorded beside the token counts: the prefix
    digest, request count, single-shot cache exemption, pool label and balance source.
    """
    resolved_uri = resolve_live_mlflow_uri(mlflow_uri)
    ctx_facts: dict[str, Any] = dict(run_context or {})
    prefix_digest = str(ctx_facts.get("prefix_digest_sha256") or "")
    pool_label = str(ctx_facts.get("pool_label") or "")
    mlflow_trace_flush = "not_attempted"
    tel = summary.get("telemetry") or {}
    usage_measured = bool(tel.get("usage_measured"))
    usage_status = str(tel.get("usage_status") or ("MEASURED" if usage_measured else "UNMEASURED"))
    raw_in = tel.get("total_input_tokens")
    raw_out = tel.get("output_tokens")
    raw_cost = tel.get("estimated_total_cost_usd")
    raw_cache_create = tel.get("cache_creation_input_tokens")
    raw_cache_read = tel.get("cache_read_input_tokens")
    in_tok = int(raw_in) if raw_in is not None else None
    out_tok = int(raw_out) if raw_out is not None else None
    cost_usd = float(Decimal(str(raw_cost))) if raw_cost is not None else None
    exp_id = "offline"
    run_id = "offline"

    if emit_live:
        import mlflow

        mlflow.set_tracking_uri(resolved_uri)
        # set_experiment before any span: the trace then belongs to this experiment, and the
        # ids below are the ones the OTLP exporter sends as x-mlflow-* headers.
        exp_id = str(mlflow.set_experiment(experiment_name).experiment_id)
        if not exp_id:
            raise ValueError("Live MLflow experiment_id must be non-null")
        with mlflow.start_run(experiment_id=exp_id, run_name="promptfoo-live-regression") as run:
            run_id = str(run.info.run_id)
            if not run_id:
                raise ValueError("Live MLflow run_id must be non-null")
            mlflow.log_params(
                {
                    "provider": provider,
                    "model": model,
                    **{
                        key: str(ctx_facts[key])
                        for key in (
                            "prefix_digest_sha256",
                            "request_count",
                            "single_shot_cache_exempt",
                            "pool_label",
                            "balance_source",
                            "provider_request_id",
                        )
                        if ctx_facts.get(key) is not None
                    },
                }
            )
            mlflow.set_tag("noesis.usage_status", usage_status)
            mlflow.set_tag("noesis.usage_measured", str(usage_measured))
            metrics_payload: dict[str, float] = {
                "total_cases": float(summary["total_cases"]),
                "passed_cases": float(summary["passed_cases"]),
                "failed_cases": float(summary["failed_cases"]),
                "pass_rate": float(summary["pass_rate"]),
            }
            if in_tok is not None:
                metrics_payload["input_tokens"] = float(in_tok)
            if out_tok is not None:
                metrics_payload["output_tokens"] = float(out_tok)
            if raw_cache_create is not None:
                metrics_payload["cache_creation_input_tokens"] = float(raw_cache_create)
            if raw_cache_read is not None:
                metrics_payload["cache_read_input_tokens"] = float(raw_cache_read)
            if cost_usd is not None:
                metrics_payload["estimated_total_cost_usd"] = cost_usd
            mlflow.log_metrics(metrics_payload)

    _, canonical_model = canonicalize_genai_model_label(
        model, provider=provider, allow_other_fallback=True
    )
    attributes = {
        **genai_otel_attributes(provider, canonical_model),
        "noesis.framework": FRAMEWORK_LABEL,
    }
    resource = Resource.create({"service.name": "noesis-promptfoo-live"})
    tp = TracerProvider(resource=resource)
    exporter_to_use = span_exporter
    if exporter_to_use is None and emit_live:
        exporter_to_use = OTLPSpanExporter(
            endpoint=otel_traces_url,
            headers={"x-mlflow-experiment-id": exp_id, "x-mlflow-run-id": run_id},
            timeout=10,
        )
    if exporter_to_use is not None:
        tp.add_span_processor(SimpleSpanProcessor(exporter_to_use))

    tracer = tp.get_tracer("noesis.promptfoo_live", "1.0.0")
    with tracer.start_as_current_span("gen_ai.promptfoo.live_regression") as span:
        span.set_attributes(attributes)
        span.set_attribute("noesis.usage_status", usage_status)
        span.set_attribute("noesis.usage_measured", usage_measured)
        if in_tok is not None:
            span.set_attribute("gen_ai.usage.input_tokens", in_tok)
        if out_tok is not None:
            span.set_attribute("gen_ai.usage.output_tokens", out_tok)
        if raw_cache_read is not None:
            span.set_attribute("gen_ai.usage.cache_read_input_tokens", int(raw_cache_read))
        if raw_cache_create is not None:
            span.set_attribute("gen_ai.usage.cache_creation_input_tokens", int(raw_cache_create))
        if cost_usd is not None:
            span.set_attribute("gen_ai.cost.usd", cost_usd)
        if prefix_digest:
            span.set_attribute("noesis.prefix_digest_sha256", prefix_digest)
        span.set_attribute(
            "noesis.single_shot_cache_exempt", bool(ctx_facts.get("single_shot_cache_exempt"))
        )
        if pool_label:
            span.set_attribute("noesis.pool_label", pool_label)
        span.set_attribute("noesis.promptfoo.passed", int(summary["passed_cases"]))
        span.set_attribute("noesis.promptfoo.failed", int(summary["failed_cases"]))
        trace_id_hex = format(span.get_span_context().trace_id, "032x")
    trace_flushed = bool(tp.force_flush(5000))
    tp.shutdown()
    if emit_live:
        import mlflow

        # After the span is out: drain MLflow's own trace queue before the run is checked.
        mlflow_trace_flush = flush_mlflow_trace_logging(mlflow)

    metrics_flushed: bool | None = None
    if emit_live or metric_reader is not None:
        if metric_reader is not None:
            active_reader: MetricReader = metric_reader
        else:
            m_exp = OTLPMetricExporter(endpoint=otel_metrics_url, timeout=10)
            active_reader = PeriodicExportingMetricReader(m_exp, export_interval_millis=60000)
        mp = MeterProvider(
            resource=resource,
            metric_readers=[active_reader],
        )
        meter = mp.get_meter("noesis.promptfoo_live", "1.0.0")
        tok_counter = meter.create_counter("gen_ai_client_token_usage")
        cost_counter = meter.create_counter("gen_ai_client_cost_usd")
        if in_tok is not None:
            tok_counter.add(
                in_tok,
                {**attributes, "gen_ai.token.type": "input"},
            )
        if out_tok is not None:
            tok_counter.add(
                out_tok,
                {**attributes, "gen_ai.token.type": "output"},
            )
        if cost_usd is not None:
            cost_counter.add(
                cost_usd,
                {**attributes, "gen_ai.token.type": "total"},
            )
        metrics_flushed = bool(mp.force_flush(5000))
        mp.shutdown()

    flush_failures: list[str] = []
    if emit_live:
        if not trace_flushed:
            flush_failures.append("otel_traces_flush_failed")
        if metrics_flushed is False:
            flush_failures.append("otel_metrics_flush_failed")

    return {
        "mlflow_tracking_uri": resolved_uri,
        "experiment_id": exp_id,
        "run_id": run_id,
        "otel_trace_id_hex": trace_id_hex,
        "otel_traces_flushed": trace_flushed,
        "otel_metrics_flushed": metrics_flushed,
        "otel_flush_ok": len(flush_failures) == 0,
        "otel_flush_failures": flush_failures,
        "mlflow_trace_flush": mlflow_trace_flush,
    }


def _resolve_promptfoo_bin(promptfoo_bin: str | None) -> str:
    return (
        promptfoo_bin
        or shutil.which("promptfoo")
        or str(Path.home() / ".local" / "npm-global" / "bin" / "promptfoo")
    )


def build_promptfoo_command(
    *,
    config_path: Path,
    output_path: Path,
    promptfoo_bin: str | None = None,
    max_concurrency: int = 1,
    case_index: int | None = None,
) -> list[str]:
    """Construct fail-closed Promptfoo CLI invocation (--no-share --no-cache).

    With `case_index` the run is narrowed to that one case through promptfoo's own
    `--filter-range <start:end>`, whose bounds are zero-based with an exclusive end.
    """
    cmd = [
        _resolve_promptfoo_bin(promptfoo_bin),
        "eval",
        "-c",
        str(config_path),
        "--no-share",
        "--no-cache",
        "--max-concurrency",
        str(max(1, int(max_concurrency))),
    ]
    if case_index is not None:
        if isinstance(case_index, bool) or not isinstance(case_index, int) or case_index < 0:
            raise ValueError(f"case_index must be a non-negative int, got {case_index!r}")
        cmd += ["--filter-range", f"{case_index}:{case_index + 1}"]
    return [*cmd, "-o", str(output_path)]


def build_promptfoo_subprocess_env(
    *,
    provider: GenAiProvider | None = None,
    api_key: str | None = None,
    parent_env: Mapping[str, str] | None = None,
    omniroute_base_url: str | None = None,
) -> dict[str, str]:
    """The whole environment of a promptfoo process, built from an allowlist.

    PATH and HOME come from the parent, the promptfoo flags are fixed, and at most one provider
    key is added under its own name. When explicit loopback `omniroute_base_url` is requested for
    `anthropic` or `openai`, only the validated `127.0.0.1` base URL and
    `OMNIROUTE_EMERGENCY_FALLBACK=false` are added (never for native `google:` which ignores host
    overrides).
    """
    source = os.environ if parent_env is None else parent_env
    env = {name: source[name] for name in PROMPTFOO_ENV_PASSTHROUGH if source.get(name)}
    env.update(PROMPTFOO_ENV_FLAGS)
    if provider is not None and api_key:
        env[_PROVIDER_KEY_ENV[provider]] = api_key
    if omniroute_base_url is not None:
        if provider not in ("anthropic", "openai"):
            raise PermissionError(
                "Promptfoo omniroute-direct host injection is restricted to anthropic/openai "
                "(Promptfoo 0.127.0 native google provider ignores custom base URL env vars)"
            )
        check_env = dict(source)
        check_env.setdefault("OMNIROUTE_EMERGENCY_FALLBACK", "false")
        validated = resolve_banked_api_transport(
            mode="omniroute-direct",
            base_url=omniroute_base_url,
            env=check_env,
        )
        assert_base = (validated.base_url or "").rstrip("/")
        env["OMNIROUTE_EMERGENCY_FALLBACK"] = "false"
        if provider == "anthropic":
            env["ANTHROPIC_BASE_URL"] = assert_base.removesuffix("/v1")
        else:
            env["OPENAI_BASE_URL"] = (
                assert_base if assert_base.endswith("/v1") else f"{assert_base}/v1"
            )
    return env


# Google dry-run config and cost projections.
_PAID_GOOGLE_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"description", "providers", "prompts", "defaultTest", "tests"}
)
# Assertions that are computed locally. A model-graded assertion would call promptfoo's default
# grader, which with a Gemini key present is another, unpriced model outside the ledger.
_PAID_GOOGLE_ASSERT_TYPES: frozenset[str] = frozenset(
    {"javascript", "equals", "contains", "icontains", "regex", "starts-with", "is-json"}
)


@dataclass(frozen=True, slots=True)
class PaidGoogleSuite:
    """A funded Google suite that passed the config contract, with its per-case worst cases."""

    config_path: Path
    cases_path: Path
    model: str
    provider_id: str
    max_output_tokens: int
    prompt_template: str
    cases: tuple[Mapping[str, Any], ...]
    case_input_bound_bytes: tuple[int, ...]
    case_worst_case_usd: tuple[Decimal, ...]

    @property
    def suite_worst_case_usd(self) -> Decimal:
        return sum(self.case_worst_case_usd, Decimal("0"))


def _contract_error(cfg: Path, problem: str) -> ValueError:
    return ValueError(f"Paid Google Promptfoo config {cfg.name} refused: {problem}")


def _require_exact_keys(cfg: Path, what: str, value: Any, allowed: frozenset[str]) -> None:
    if not isinstance(value, Mapping):
        raise _contract_error(cfg, f"{what} must be a mapping")
    extra = sorted(set(value) - allowed)
    if extra:
        raise _contract_error(cfg, f"{what} has keys outside the paid contract: {extra}")


def load_paid_google_suite(
    cfg: Path, *, model: str, as_of: datetime | None = None
) -> PaidGoogleSuite:
    """Validate a funded Google config strictly and price every case at its worst.

    Only what is listed is allowed. One provider, `google:<model>`, with `maxRetries: 0`, an
    explicit `generationConfig.maxOutputTokens` and the lowest thinking level; no API key, host,
    passthrough, streaming or env block; one inline prompt; locally computed assertions only, so
    no grader model is ever called; cases that carry only a description and scalar vars.

    The worst case of a case is the UTF-8 byte length of its fully rendered prompt (the template
    plus every var value in its JSON-escaped form, which is never shorter than what is sent)
    priced as uncached input, plus the output cap with its thinking bound.
    """
    loaded = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    _require_exact_keys(cfg, "the config", loaded, _PAID_GOOGLE_TOP_LEVEL_KEYS)
    providers = loaded.get("providers")
    if not isinstance(providers, list) or len(providers) != 1:
        raise _contract_error(cfg, "it must name exactly one provider")
    entry = providers[0]
    _require_exact_keys(cfg, "the provider", entry, frozenset({"id", "config"}))
    provider_id = f"google:{_normalize_model_id(model)}"
    if entry.get("id") != provider_id:
        raise _contract_error(
            cfg, f"the provider id must be {provider_id!r}, got {entry.get('id')!r}"
        )
    provider_cfg = entry.get("config")
    _require_exact_keys(
        cfg, "the provider config", provider_cfg, frozenset({"maxRetries", "generationConfig"})
    )
    max_retries = provider_cfg.get("maxRetries")
    if isinstance(max_retries, bool) or max_retries != 0:
        raise _contract_error(cfg, "the provider config must set maxRetries: 0 (one attempt)")
    generation = provider_cfg.get("generationConfig")
    _require_exact_keys(
        cfg, "generationConfig", generation, frozenset({"maxOutputTokens", "thinkingConfig"})
    )
    raw_cap = generation.get("maxOutputTokens")
    if raw_cap is None:
        raise _contract_error(
            cfg, "generationConfig.maxOutputTokens is missing: a paid run needs an output cap"
        )
    max_output_tokens = resolve_google_output_bound_tokens(model, raw_cap)
    lowest_level = resolve_google_lowest_thinking_level(model)
    thinking_cfg = generation.get("thinkingConfig")
    if not isinstance(thinking_cfg, Mapping) or not thinking_cfg:
        raise _contract_error(
            cfg,
            f"generationConfig.thinkingConfig must be exactly thinkingLevel: {lowest_level} "
            "or a bounded thinkingBudget",
        )
    unknown_thinking_keys = set(thinking_cfg.keys()) - {"thinkingLevel", "thinkingBudget"}
    if unknown_thinking_keys or len(thinking_cfg) != 1:
        raise _contract_error(
            cfg,
            f"generationConfig.thinkingConfig must be exactly thinkingLevel: {lowest_level} "
            f"or a single bounded thinkingBudget (cannot combine both; got "
            f"{sorted(thinking_cfg.keys())})",
        )
    if "thinkingLevel" in thinking_cfg and thinking_cfg.get("thinkingLevel") != lowest_level:
        raise _contract_error(
            cfg, f"generationConfig.thinkingConfig must be exactly thinkingLevel: {lowest_level}"
        )
    if "thinkingBudget" in thinking_cfg:
        budget_val = thinking_cfg.get("thinkingBudget")
        if isinstance(budget_val, bool) or not isinstance(budget_val, int) or budget_val <= 0:
            raise _contract_error(
                cfg,
                f"generationConfig.thinkingConfig must be exactly thinkingLevel: {lowest_level} "
                f"or a positive int thinkingBudget (got {budget_val!r})",
            )
        if budget_val >= max_output_tokens:
            raise _contract_error(
                cfg,
                f"generationConfig.thinkingConfig must be exactly thinkingLevel: {lowest_level} "
                f"or a bounded thinkingBudget < maxOutputTokens "
                f"({budget_val} >= {max_output_tokens})",
            )
        norm_google_model = _normalize_model_id(model)
        if norm_google_model == "gemini-4-neon":
            if max_output_tokens < MIN_THINKING_OUTPUT_TOKENS:
                raise _contract_error(
                    cfg,
                    f"generationConfig.thinkingConfig must be exactly "
                    f"thinkingLevel: {lowest_level} or gemini-4-neon thinkingBudget with "
                    f"maxOutputTokens >= {MIN_THINKING_OUTPUT_TOKENS}",
                )
            visible_headroom = max_output_tokens - budget_val
            if visible_headroom < MIN_NEON_VISIBLE_HEADROOM_TOKENS:
                raise _contract_error(
                    cfg,
                    f"generationConfig.thinkingConfig must be exactly "
                    f"thinkingLevel: {lowest_level} or gemini-4-neon thinkingBudget leaving "
                    f">= {MIN_NEON_VISIBLE_HEADROOM_TOKENS} visible tokens "
                    f"(got {visible_headroom})",
                )

    prompts = loaded.get("prompts")
    if not isinstance(prompts, list) or len(prompts) != 1 or not isinstance(prompts[0], str):
        raise _contract_error(cfg, "it must carry exactly one inline prompt")
    prompt_template = prompts[0]
    if prompt_template.lstrip().startswith("file://"):
        raise _contract_error(cfg, "the prompt must be inline, not a file reference")

    default_test = loaded.get("defaultTest", {})
    _require_exact_keys(cfg, "defaultTest", default_test, frozenset({"assert"}))
    asserts = default_test.get("assert", [])
    if not isinstance(asserts, list) or not asserts:
        raise _contract_error(cfg, "defaultTest.assert must list at least one assertion")
    for item in asserts:
        _require_exact_keys(cfg, "an assertion", item, frozenset({"type", "value"}))
        if item.get("type") not in _PAID_GOOGLE_ASSERT_TYPES:
            raise _contract_error(
                cfg,
                f"assertion type {item.get('type')!r} is not computed locally; a model-graded "
                "assertion would call a grader model outside the ledger",
            )

    tests_ref = loaded.get("tests")
    if not isinstance(tests_ref, str) or not tests_ref.strip().startswith("file://"):
        raise _contract_error(cfg, "tests must be a file:// reference to the cases file")
    cases_path = (cfg.parent / tests_ref.strip().removeprefix("file://")).resolve()
    if not cases_path.is_file():
        raise FileNotFoundError(f"Promptfoo cases file not found: {cases_path}")
    cases_data = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(cases_data, list) or len(cases_data) == 0:
        raise ValueError(f"Promptfoo cases file must be a non-empty JSON list: {cases_path}")

    if len(cases_data) > 40:
        raise _contract_error(cfg, "paid suites allow at most 40 calls per run")
    template_bytes = len(prompt_template.encode("utf-8"))
    bounds: list[int] = []
    worst: list[Decimal] = []
    for index, case in enumerate(cases_data):
        _require_exact_keys(cfg, f"case {index}", case, frozenset({"description", "vars"}))
        case_vars = case.get("vars")
        if not isinstance(case_vars, Mapping) or not case_vars:
            raise _contract_error(cfg, f"case {index} has no vars")
        rendered_vars_bytes = 0
        for name, value in case_vars.items():
            if not isinstance(name, str) or not isinstance(value, (str, int, float, bool)):
                raise _contract_error(cfg, f"case {index} var {name!r} is not a scalar")
            text = value if isinstance(value, str) else str(value)
            if "{{" in text or "{%" in text:
                raise _contract_error(cfg, f"case {index} var {name!r} holds template syntax")
            rendered_vars_bytes += len(json.dumps(text))
        bound = template_bytes + rendered_vars_bytes
        bounds.append(bound)
        worst.append(
            project_google_worst_case_usd(
                model=model,
                input_bound_bytes=bound,
                max_output_tokens=max_output_tokens,
                as_of=as_of,
            )
        )
    return PaidGoogleSuite(
        config_path=cfg,
        cases_path=cases_path,
        model=model,
        provider_id=provider_id,
        max_output_tokens=max_output_tokens,
        prompt_template=prompt_template,
        cases=tuple(cases_data),
        case_input_bound_bytes=tuple(bounds),
        case_worst_case_usd=tuple(worst),
    )


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _plan_google_suite(
    *,
    cfg: Path,
    resolved_budget: Decimal,
    resolved_mlflow: str,
    model: str,
    output_json_path: Path | None,
    promptfoo_bin: str | None,
    pool_balance: BankedPoolBalance | None,
    clock: Callable[[], datetime] | None,
    case_timeout_seconds: float,
) -> dict[str, Any]:
    """Price the Google suite without a key, probe, reservation or dispatch."""
    now = clock or _utc_now
    started_preflight = now()
    single_case_window = max(
        float(case_timeout_seconds), PROMPTFOO_RESERVATION_BOUNDARY_MARGIN_SECONDS
    )
    first_pricing_as_of = google_reservation_pricing_as_of(
        started_preflight,
        request_window_seconds=single_case_window + float(PROMPTFOO_VERSION_PROBE_TIMEOUT_SECONDS),
    )
    suite = load_paid_google_suite(cfg, model=model, as_of=first_pricing_as_of)
    num_cases = len(suite.cases)
    suite_pricing_as_of = google_reservation_pricing_as_of(
        started_preflight,
        request_window_seconds=(
            num_cases * float(case_timeout_seconds)
            + float(PROMPTFOO_VERSION_PROBE_TIMEOUT_SECONDS)
            + PROMPTFOO_RESERVATION_BOUNDARY_MARGIN_SECONDS
        ),
    )
    if (
        suite_pricing_as_of >= GEMINI_4_CACHE_WRITE_EFFECTIVE_AT_UTC
        and first_pricing_as_of < GEMINI_4_CACHE_WRITE_EFFECTIVE_AT_UTC
    ):
        suite = replace(
            suite,
            case_worst_case_usd=tuple(
                project_google_worst_case_usd(
                    model=model,
                    input_bound_bytes=bound,
                    max_output_tokens=suite.max_output_tokens,
                    as_of=suite_pricing_as_of,
                )
                for bound in suite.case_input_bound_bytes
            ),
        )
    suite_worst_case = suite.suite_worst_case_usd
    if suite_worst_case > resolved_budget:
        raise DailyBudgetExceededError(
            f"Pre-flight daily budget cap exceeded: whole-suite worst case USD {suite_worst_case} "
            f"> daily_budget_usd={resolved_budget}"
        )
    # The floor variables are not required for Google: the ledger is its pool guard. When an
    # operator sets them they still apply, through the same check the other providers get.
    pool = pool_balance if pool_balance is not None else resolve_banked_api_pool_balance()
    if (
        pool.remaining_above_floor_usd is not None
        and suite_worst_case > pool.remaining_above_floor_usd
    ):
        raise DailyBudgetExceededError(
            "Projected suite spend breaches remaining headroom above USD 25.00 pool floor"
        )
    prefix_digest = compute_promptfoo_prefix_digest(cfg, provider="google", model=model)
    out_file = (
        output_json_path
        if output_json_path is not None
        else Path(tempfile.gettempdir()) / f"noesis_promptfoo_{uuid.uuid4().hex}.json"
    )
    resolved_bin = _resolve_promptfoo_bin(promptfoo_bin)
    plan: dict[str, Any] = {
        "offline": False,
        "config_path": str(cfg),
        "cases_path": str(suite.cases_path),
        "expected_cases": num_cases,
        "max_tokens_per_case": suite.max_output_tokens,
        "projected_max_output_tokens": num_cases * suite.max_output_tokens,
        "projected_input_bound_bytes": sum(suite.case_input_bound_bytes),
        "projected_worst_case_usd": str(suite_worst_case),
        "daily_budget_usd": str(resolved_budget),
        "prefix_digest_sha256": prefix_digest,
        "pool_balance": pool.to_dict(),
        "provider_id": suite.provider_id,
        "pinned_promptfoo_version": PINNED_PROMPTFOO_VERSION,
    }
    return {
        "status": "DRY_RUN_OK",
        **plan,
        "cases_count": num_cases,
        "mlflow_tracking_uri": resolved_mlflow,
        "command": build_promptfoo_command(
            config_path=cfg, output_path=out_file, promptfoo_bin=resolved_bin, case_index=0
        ),
    }


def run_promptfoo_suite(
    *,
    daily_budget_usd: Decimal | None,
    offline: bool = True,
    dry_run: bool = False,
    config_path: Path | None = None,
    output_json_path: Path | None = None,
    provider: GenAiProvider = "anthropic",
    model: str = DEFAULT_MODEL_ID,
    mlflow_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    otel_traces_url: str = DEFAULT_OTEL_TRACES_URL,
    otel_metrics_url: str = DEFAULT_OTEL_METRICS_URL,
    emit_live_telemetry: bool = False,
    max_concurrency: int = 1,
    promptfoo_bin: str | None = None,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
    genai_meter_receipt_dir: Path | None = None,
    pool_balance: BankedPoolBalance | None = None,
    clock: Callable[[], datetime] | None = None,
    case_timeout_seconds: float = DEFAULT_CASE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Pre-flight budget-check and run Promptfoo 0.127.0 suite (offline default for CI).

    Google dry runs price the suite. Funded Google dispatch is blocked until the native
    provider preserves the HTTP status. Only the tracked offline suite can execute.
    """
    if "fable" in model.lower():
        raise PermissionError("Forbidden Promptfoo model")
    resolved_budget = _validate_required_daily_budget_usd(daily_budget_usd)
    resolved_mlflow = resolve_live_mlflow_uri(mlflow_uri)
    if not offline:
        transport = resolve_banked_api_transport(model=model)
        if transport.mode == "omniroute-direct":
            if not dry_run:
                raise PermissionError(
                    "Promptfoo refuses paid omniroute-direct dispatch, no silent direct fallback"
                )
            if not isinstance(model, str) or not model.strip():
                raise PermissionError(
                    "Model must be a non-empty string on BANKED_API_TRANSPORT=omniroute-direct"
                )
            norm_m = model.strip().lower()
            if any(ch.isspace() or ord(ch) < 0x20 for ch in norm_m):
                raise PermissionError(
                    f"Model {model!r} contains whitespace/control chars (forbidden on "
                    "BANKED_API_TRANSPORT=omniroute-direct)"
                )
            segments = [seg for seg in re.split(r"[/:@]+", norm_m) if seg]
            if (
                not segments
                or "fable" in norm_m
                or "auto/" in norm_m
                or any(
                    seg in BANNED_OMNIROUTE_COMBO_NAMES
                    or seg in BANNED_OMNIROUTE_NAMESPACES
                    or "fable" in seg
                    or LEGACY_OR_BANNED_MODEL_RE.search(seg) is not None
                    for seg in segments
                )
            ):
                raise PermissionError(
                    f"Model {model!r} is forbidden on BANKED_API_TRANSPORT=omniroute-direct "
                    "(explicit non-combo, non-auto, non-legacy, 0% Fable frontier slug required)"
                )
    if config_path is not None:
        cfg = config_path
    elif offline:
        cfg = DEFAULT_OFFLINE_CONFIG
    elif provider == "anthropic":
        cfg = DEFAULT_ANTHROPIC_LIVE_CONFIG
    else:
        cfg = DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL.get(
            _normalize_model_id(model), DEFAULT_LIVE_CONFIG
        )
    if not cfg.is_file():
        raise FileNotFoundError(f"Promptfoo config not found: {cfg}")
    if provider == "google" and not offline:
        if not dry_run:
            raise PermissionError(
                "GOOGLE_HTTP_STATUS_UNAVAILABLE: Promptfoo 0.127.0 AIStudioChatProvider "
                "drops HTTP status and can accept a candidate on HTTP 402. Funded dispatch refused."
            )
        return _plan_google_suite(
            cfg=cfg,
            resolved_budget=resolved_budget,
            resolved_mlflow=resolved_mlflow,
            model=model,
            output_json_path=output_json_path,
            promptfoo_bin=promptfoo_bin,
            pool_balance=pool_balance,
            clock=clock,
            case_timeout_seconds=case_timeout_seconds,
        )

    spec = _resolve_promptfoo_preflight_spec(cfg, offline=offline, provider=provider, model=model)
    estimates = spec.estimates
    max_tokens_per_case = spec.max_tokens
    num_cases = len(estimates)
    projected_max_output_tokens = num_cases * max_tokens_per_case
    if offline and provider != "anthropic":
        projected = _assert_projected_spend_within_budget(
            provider=provider,
            model=model,
            estimated_input_tokens=sum(estimates),
            max_output_tokens=projected_max_output_tokens,
            is_batch=False,
            daily_budget_usd=resolved_budget,
        )
    else:
        projected = _project_cold_suite(
            estimates,
            model=model,
            max_tokens=max_tokens_per_case,
            cap=resolved_budget,
            is_batch=False,
            cache_ttl=ANTHROPIC_CACHE_TTL,
            inference_geo="global",
        )
    # Resolved before any spend. When a metered balance and a static allowance are both set the
    # smaller headroom is enforced, and the receipt names the source of the enforced number.
    pool = pool_balance if pool_balance is not None else resolve_banked_api_pool_balance()
    if pool.remaining_above_floor_usd is None:
        if not offline and not dry_run:
            # A funded run with nothing to hold its spend above the pool floor is refused.
            # An offline run or a dry run spends nothing and may stay unconfigured.
            raise DailyBudgetExceededError(
                "A funded Promptfoo run needs the banked-API pool headroom configured "
                "(USD 25.00 pool floor; fail-closed): set "
                "TIER0_BANKED_API_POOL_METERED_BALANCE_USD with "
                "TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC, or "
                "TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD"
            )
    elif projected > pool.remaining_above_floor_usd:
        raise DailyBudgetExceededError(
            "Projected suite spend breaches remaining headroom above USD 25.00 pool floor"
        )
    prefix_digest = compute_prefix_digest_sha256(
        provider=provider, model=model, prefix_parts=spec.config["prompts"]
    )
    out_file = (
        output_json_path
        if output_json_path is not None
        else Path(tempfile.gettempdir()) / f"noesis_promptfoo_{uuid.uuid4().hex}.json"
    )
    cmd = build_promptfoo_command(
        config_path=cfg,
        output_path=out_file,
        promptfoo_bin=promptfoo_bin,
        max_concurrency=max_concurrency,
    )
    if dry_run:
        return {
            "status": "DRY_RUN_OK",
            "offline": offline,
            "config_path": str(cfg),
            "cases_path": str(spec.cases_path),
            "cases_count": num_cases,
            "max_tokens_per_case": max_tokens_per_case,
            "projected_max_output_tokens": projected_max_output_tokens,
            "projected_input_tokens": sum(estimates),
            "daily_budget_usd": str(resolved_budget),
            "projected_worst_case_usd": str(projected),
            "mlflow_tracking_uri": resolved_mlflow,
            "command": cmd,
            "prefix_digest_sha256": prefix_digest,
            "pool_balance": pool.to_dict(),
        }

    if not offline:
        raise PermissionError("No funded Promptfoo provider outside the Google pool")
    env = build_promptfoo_subprocess_env(provider=None, api_key=None)
    # Never silently reuse a stale output file from a prior run.
    if out_file.exists():
        out_file.unlink()
    pre_run_epoch = time.time()

    proc = subprocess.run(  # noqa: S603
        cmd, env=env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0 or not out_file.is_file():
        raise RuntimeError(
            f"Promptfoo invocation failed (exit={proc.returncode}): {proc.stderr.strip()[:400]}"
        )
    stat_after = out_file.stat()
    if stat_after.st_size == 0:
        raise RuntimeError(f"Promptfoo produced an empty output file: {out_file}")
    if stat_after.st_mtime < pre_run_epoch - 1.0:
        raise RuntimeError(
            f"Promptfoo output file appears stale (mtime={stat_after.st_mtime} < "
            f"run_start={pre_run_epoch}): {out_file}"
        )

    raw_bytes = out_file.read_bytes()
    output_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    output_mtime_utc = datetime.fromtimestamp(stat_after.st_mtime, tz=UTC).isoformat()
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Malformed Promptfoo JSON output in {out_file}: {exc}") from exc

    summary, case_usages = _parse_promptfoo_output_with_cases(
        raw,
        provider=provider,
        model=model,
        daily_budget_usd=resolved_budget,
        expected_cases=num_cases,
    )
    request_count = int(summary["total_cases"])
    run_context: dict[str, Any] = {
        "prefix_digest_sha256": prefix_digest,
        "request_count": request_count,
        "single_shot_cache_exempt": is_single_shot_cache_exempt(request_count),
        "pool_label": pool.pool_label,
        "balance_source": pool.balance_source,
        # Promptfoo's JSON output carries no provider request id, so none is claimed.
        "provider_request_id": None,
    }
    # The tracked offline provider is synthetic and must not feed the live meter.
    meter_receipt = publish_genai_meter_observations([], workload="unspecified", receipt_dir=None)
    telemetry_failed = False
    try:
        obs = emit_promptfoo_telemetry(
            summary,
            provider=provider,
            model=model,
            mlflow_uri=resolved_mlflow,
            experiment_name=experiment_name,
            otel_traces_url=otel_traces_url,
            otel_metrics_url=otel_metrics_url,
            emit_live=False,
            span_exporter=span_exporter,
            metric_reader=metric_reader,
            run_context=run_context,
        )
    except Exception as exc:
        obs = build_failed_telemetry_observability(exc, mlflow_tracking_uri=resolved_mlflow)
        telemetry_failed = True
    # A wrong suite result outranks a telemetry failure: it is the more important thing to see.
    if summary["malformed_output"] or summary["total_cases"] == 0:
        status = "MALFORMED_OUTPUT"
    elif summary["total_cases"] != num_cases:
        status = "CASE_COUNT_MISMATCH"
    elif summary["failed_cases"] > 0:
        status = "REGRESSION_FAILED"
    elif meter_receipt.get("error"):
        status = "METER_FAILED"
    elif telemetry_failed:
        status = TELEMETRY_FAILED_STATUS
    else:
        status = "OK"

    return {
        "status": status,
        "offline": offline,
        "config_path": str(cfg),
        "expected_cases": num_cases,
        "projected_worst_case_usd": str(projected),
        "projected_input_tokens": sum(estimates),
        "max_tokens_per_case": max_tokens_per_case,
        "projected_max_output_tokens": projected_max_output_tokens,
        "output_receipt": {
            "output_path": str(out_file),
            "output_sha256": output_sha256,
            "output_mtime_epoch": stat_after.st_mtime,
            "output_mtime_utc": output_mtime_utc,
            "freshly_created": True,
            "expected_cases": num_cases,
            "total_cases": summary["total_cases"],
            "case_count_matches": summary["total_cases"] == num_cases,
        },
        "summary": summary,
        "observability": obs,
        **run_context,
        "pool_balance": pool.to_dict(),
        "genai_meter_receipt": meter_receipt,
    }


def _parse_decimal_arg(raw: str) -> Decimal:
    try:
        val = Decimal(raw)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"Invalid Decimal value: {raw!r}") from exc
    return val


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run budget-gated Promptfoo 0.127.0 pre-wall regression suite."
    )
    parser.add_argument(
        "--daily-budget-usd",
        type=_parse_decimal_arg,
        required=True,
        help="Mandatory positive Decimal daily USD spend cap (fail-closed).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Run the funded live config of the provider (default is the CI zero-network "
            "offline config). Google supports dry runs only until HTTP status is preserved."
        ),
    )
    parser.add_argument("--provider", choices=("google", "anthropic", "openai"))
    parser.add_argument(
        "--model", default=None, help="Model id (default: the provider's pinned suite model)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate budget & config only.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--emit-live-telemetry", action="store_true")
    parser.add_argument("--max-concurrency", type=int, default=1)
    args = parser.parse_args(argv)
    args.provider = args.provider or ("google" if args.live else "anthropic")
    model = (
        args.model
        or os.environ.get(PROMPTFOO_MODEL_ENV, "").strip()
        or (DEFAULT_GOOGLE_MODEL_ID if args.provider == "google" else DEFAULT_MODEL_ID)
    )

    try:
        result = run_promptfoo_suite(
            daily_budget_usd=args.daily_budget_usd,
            offline=not args.live,
            dry_run=args.dry_run,
            config_path=args.config,
            output_json_path=args.output_json,
            provider=args.provider,
            model=model,
            mlflow_uri=args.mlflow_uri,
            experiment_name=args.experiment_name,
            emit_live_telemetry=args.emit_live_telemetry,
            max_concurrency=args.max_concurrency,
        )
    except (ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] in {"OK", "DRY_RUN_OK"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
