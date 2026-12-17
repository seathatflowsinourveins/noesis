#!/usr/bin/env python3
"""Budget-Gated Off-Hot-Path Promptfoo 0.127.0 Runner & MLflow/OTel Telemetry Emitter.

Invoked off the execution hot path:
- Enforces mandatory `--daily-budget-usd` (> 0, finite Decimal) fail-closed before any call.
- Preserves CI `--network none` offline default via `--offline` (zero paid API calls).
- Runs promptfoo with an environment built from an allowlist (PATH, HOME, the promptfoo flags
  and one provider key), never the parent environment, and with dotenv loading pointed at the
  null device, so no `.env` file can add a key or a retry flag.
- A funded Google run (the scheduled job's default) is one `promptfoo eval` per case, selected
  with `--filter-range`. Each case is reserved in the monthly pool ledger first and settled
  after, retries are off in the config and the environment, and the suite stops at the first
  provider error. It refuses any promptfoo version other than the pinned one, whose retry,
  filter and Google routing code was read.
- Parses exact Promptfoo pass/fail counts and token usage via `evals.decimal_meter`.
- Logs live MLflow `:15000` run (rejects `sqlite:`/`file:`) and emits real OTel `gen_ai.*`
  spans to `:4318/v1/traces` and metrics to `:4318/v1/metrics` when live telemetry is enabled.
- Records the prefix digest, cache-token counts, pool label and the true source of the pool
  headroom, and publishes one GenAI meter receipt observation per case for the paper-farm
  performance tick.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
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
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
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

from evals.banked_api_failover import (  # noqa: E402
    BANNED_OMNIROUTE_COMBO_NAMES,
    BANNED_OMNIROUTE_NAMESPACES,
)
from evals.banked_api_pool_ledger import (  # noqa: E402
    USAGE_SOURCE_PROVIDER,
    USAGE_SOURCE_WORST_CASE,
    PoolLedger,
    PoolLedgerCapExceededError,
    PoolLedgerError,
    UsageSource,
    compute_pool_rotation_telemetry,
    resolve_pool_monthly_cap_usd,
)
from evals.decimal_meter import (  # noqa: E402
    GEMINI_4_CACHE_WRITE_EFFECTIVE_AT_UTC,
    GOOGLE_API_KEY_ENV,
    GOOGLE_IMPLICIT_CACHE,
    OPENAI_ASTRA_MODEL,
    TELEMETRY_FAILED_STATUS,
    BankedPoolBalance,
    DailyBudgetExceededError,
    GenAiProvider,
    PromptCacheTelemetry,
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
    resolve_google_api_key,
    resolve_google_lowest_thinking_level,
    resolve_google_output_bound_tokens,
    resolve_model_pricing,
)
from evals.genai_meter_receipt import (  # noqa: E402
    GOOGLE_METER_RECEIPT_SKIPPED_REASON,
    genai_otel_attributes,
    publish_genai_meter_observations,
    resolve_genai_meter_receipt_dir,
)
from evals.pr_review_eval_v2.meter_and_grade import (  # noqa: E402
    LEGACY_OR_BANNED_MODEL_RE,
    MIN_NEON_VISIBLE_HEADROOM_TOKENS,
    MIN_THINKING_OUTPUT_TOKENS,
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
DEFAULT_MODEL_ID: str = "claude-opus-5-5"
ANTHROPIC_CACHE_TTL: Literal["5m"] = "5m"
DEFAULT_GOOGLE_MODEL_ID: str = "gemini-4-hydrogen"
FRONTIER_GOOGLE_MODEL_ID: str = "gemini-4-neon"
PROMPTFOO_MODEL_ENV: str = "TIER0_PROMPTFOO_MODEL"
# The installed version whose bundle was read for this runner: `--filter-range` is zero-based
# with an exclusive end, `maxRetries: 0` reaches the fetch layer as one attempt,
# PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER turns the adaptive scheduler off, and `google:<model>`
# routes to `:generateContent`. Another version may differ in any of these, so it is refused.
PINNED_PROMPTFOO_VERSION: str = "0.127.0"
POOL_LEDGER_JOB: str = "promptfoo_regression"
# One case is one process and one request. A case that has not returned by then is killed and
# its reserve is settled at the worst case. The unit's start timeout covers 40 of these.
DEFAULT_CASE_TIMEOUT_SECONDS: float = 120.0
PROMPTFOO_VERSION_PROBE_TIMEOUT_SECONDS: float = 60.0
STOPPED_STATUS_PREFIX: str = "STOPPED_"
# Everything promptfoo is given besides PATH, HOME and one provider key. No retry flag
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
LIVE_LOCK_PATH = Path.home() / ".cache" / "noesis" / "promptfoo-live.lock"
# This provider always reports synthetic usage (evals/promptfoo_live/offline_provider.cjs).
_OFFLINE_INPUT_TOKENS = 120
_OFFLINE_OUTPUT_TOKENS = 32


@contextmanager
def _exclusive_live_run() -> Generator[tuple[int]]:
    """Serialize funded Promptfoo invocations across worktrees and temporary directories."""
    lock = LIVE_LOCK_PATH
    lock.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Never unlink the inode while another process might hold it open.
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise DailyBudgetExceededError("Another live Promptfoo run is in flight") from exc
        yield (handle.fileno(),)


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
    # Claude 5.5 adds a 286-token system prompt for auto tool choice.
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
        or model not in {"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"}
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


def probe_promptfoo_version(promptfoo_bin: str, *, env: Mapping[str, str]) -> str:
    """Run `promptfoo --version` with the eval's own environment and working directory."""
    try:
        proc = subprocess.run(  # noqa: S603
            [promptfoo_bin, "--version"],
            env=dict(env),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=PROMPTFOO_VERSION_PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"promptfoo --version could not be run: {exc}") from exc
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(
            f"promptfoo --version failed (exit={proc.returncode}): {proc.stderr.strip()[:300]}"
        )
    return lines[-1]


def assert_pinned_promptfoo_version(promptfoo_bin: str, *, env: Mapping[str, str]) -> str:
    """Refuse any promptfoo other than the version whose bundle was read for the paid path."""
    version = probe_promptfoo_version(promptfoo_bin, env=env)
    if version != PINNED_PROMPTFOO_VERSION:
        raise RuntimeError(
            f"Refusing promptfoo {version!r}: a paid run needs exactly "
            f"{PINNED_PROMPTFOO_VERSION}, the version whose retry, filter and Google routing "
            "code was read"
        )
    return version


# --- Funded Google suite: a strict config contract and one ledger-gated process per case -----

_PAID_GOOGLE_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"description", "providers", "prompts", "defaultTest", "tests"}
)
# Assertions that are computed locally. A model-graded assertion would call promptfoo's default
# grader, which with a Gemini key present is another, unpriced model outside the ledger.
_PAID_GOOGLE_ASSERT_TYPES: frozenset[str] = frozenset(
    {"javascript", "equals", "contains", "icontains", "regex", "starts-with", "is-json"}
)
_HTTP_STATUS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bHTTP (\d{3})\b"),
    re.compile(r'"code"\s*:\s*(\d{3})\b'),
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


def classify_promptfoo_provider_error(error_text: Any) -> str:
    """Name the HTTP status in a provider-error row: `402`, `429` or `other`.

    Promptfoo 0.127.0 reports a 429 as "... HTTP 429 Too Many Requests" and every other error
    status through the response body it could not use, which carries `"code":<status>`. The
    label is for the receipt only: any provider error stops the suite, whatever it parses as.
    """
    text = error_text if isinstance(error_text, str) else ""
    for pattern in _HTTP_STATUS_PATTERNS:
        match = pattern.search(text)
        if match and match.group(1) in ("402", "429"):
            return match.group(1)
    return "other"


def _vars_match(row_vars: Any, case_vars: Any) -> bool:
    """True when a result row holds the vars of the case it was run for.

    Promptfoo 0.127.0 parses a var that holds JSON and writes it back in JavaScript's spelling
    (`5.0` becomes `5`), so a JSON-valued var is compared by value, any other var exactly.
    """
    if not isinstance(row_vars, Mapping) or not isinstance(case_vars, Mapping):
        return False
    if set(row_vars) != set(case_vars):
        return False
    for name, expected in case_vars.items():
        got = row_vars[name]
        if got == expected:
            continue
        if not isinstance(got, str) or not isinstance(expected, str):
            return False
        try:
            if json.loads(got) != json.loads(expected):
                return False
        except json.JSONDecodeError:
            return False
    return True


PROMPTFOO_RESERVATION_BOUNDARY_MARGIN_SECONDS: float = 300.0


@dataclass(frozen=True, slots=True)
class _PaidCaseOutcome:
    """What one funded case settles at and whether it stops the suite."""

    settle_usd: Decimal
    usage_source: UsageSource
    stop_status: str | None = None
    detail: str | None = None
    row: Mapping[str, Any] | None = None
    exit_code: int | None = None
    usage_known: bool = False
    served_model: str | None = None
    service_tier: str | None = None
    settled_at: datetime | None = None


def _run_one_paid_google_case(
    *,
    suite: PaidGoogleSuite,
    index: int,
    case_output_path: Path,
    reserved_usd: Decimal,
    env: Mapping[str, str],
    promptfoo_bin: str,
    case_timeout_seconds: float,
    as_of: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
) -> _PaidCaseOutcome:
    """Run one case in its own promptfoo process and decide what its reserve settles at.

    Every way of not getting one clean row for this case settles at the reserved worst case and
    stops the suite: a timeout, an exit code other than 0 or 100, a missing, empty, stale or
    malformed output file, a row count other than one, a row for another case or provider, a
    provider error, a cached response, another served model or service tier, or a rendered
    prompt longer than the bound it was priced on. Exit 100 is a graded failure: its row is
    parsed and settled like any other. A row without usable token counts is unknown usage: it
    settles at the worst case and the suite goes on.
    """

    def stop(status: str, detail: str, **facts: Any) -> _PaidCaseOutcome:
        return _PaidCaseOutcome(
            settle_usd=reserved_usd,
            usage_source=USAGE_SOURCE_WORST_CASE,
            stop_status=f"{STOPPED_STATUS_PREFIX}{status}",
            detail=detail[:600],
            **facts,
        )

    case = suite.cases[index]
    cmd = build_promptfoo_command(
        config_path=suite.config_path,
        output_path=case_output_path,
        promptfoo_bin=promptfoo_bin,
        max_concurrency=1,
        case_index=index,
    )
    pre_run_epoch = time.time()
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            env=dict(env),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=case_timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return stop("CASE_TIMEOUT", f"case {index} did not return in {case_timeout_seconds} s")
    except OSError as exc:
        return stop("PROMPTFOO_NOT_RUN", f"case {index}: {type(exc).__name__}: {exc}")
    exit_code = proc.returncode
    if exit_code not in (0, 100):
        return stop(
            "PROMPTFOO_EXIT",
            f"case {index} exit={exit_code}",
            exit_code=exit_code,
        )
    if not case_output_path.is_file():
        return stop("OUTPUT_MISSING", f"case {index} wrote no output file", exit_code=exit_code)
    stat_after = case_output_path.stat()
    if stat_after.st_size == 0:
        return stop("OUTPUT_EMPTY", f"case {index} wrote an empty output", exit_code=exit_code)
    if stat_after.st_mtime < pre_run_epoch - 1.0:
        return stop("OUTPUT_STALE", f"case {index} output predates its run", exit_code=exit_code)
    try:
        raw = json.loads(case_output_path.read_bytes().decode("utf-8"))
        rows = raw["results"]["results"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        return stop("OUTPUT_MALFORMED", f"case {index}: {type(exc).__name__}", exit_code=exit_code)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], Mapping):
        count = len(rows) if isinstance(rows, list) else "no"
        return stop(
            "ROW_COUNT", f"case {index} gave {count} result rows, not one", exit_code=exit_code
        )
    row = rows[0]
    facts: dict[str, Any] = {"row": row, "exit_code": exit_code}
    # `testIdx` restarts at 0 under --filter-range, so the row is matched on its vars.
    if not _vars_match(row.get("vars"), case.get("vars")):
        return stop("ROW_NOT_THIS_CASE", f"case {index}: the row holds other vars", **facts)
    row_provider = row.get("provider")
    if not isinstance(row_provider, Mapping) or row_provider.get("id") != suite.provider_id:
        return stop(
            "ROW_PROVIDER", f"case {index}: the row is not from {suite.provider_id}", **facts
        )
    resp = row.get("response")
    if row.get("failureReason") == 2 or not isinstance(resp, Mapping) or resp.get("error"):
        error_text = (resp.get("error") if isinstance(resp, Mapping) else None) or row.get("error")
        label = classify_promptfoo_provider_error(error_text)
        status = f"PROVIDER_HTTP_{label}" if label != "other" else "PROVIDER_ERROR"
        return stop(status, f"case {index}: {status}", **facts)
    if resp.get("cached") is True:
        return stop(
            "CACHED_RESPONSE", f"case {index}: served from a cache under --no-cache", **facts
        )
    response_raw = resp.get("raw")
    served = response_raw.get("modelVersion") if isinstance(response_raw, Mapping) else None
    facts["served_model"] = str(served) if served else None
    if not isinstance(served, str) or _normalize_model_id(served) != _normalize_model_id(
        suite.model
    ):
        return stop(
            "SERVED_MODEL_MISMATCH",
            f"case {index}: the response names model {served!r}, not {suite.model!r}",
            **facts,
        )
    metadata = resp.get("metadata")
    raw_usage = response_raw.get("usageMetadata") if isinstance(response_raw, Mapping) else None
    tier = (metadata.get("serviceTier") if isinstance(metadata, Mapping) else None) or (
        raw_usage.get("serviceTier") if isinstance(raw_usage, Mapping) else None
    )
    facts["service_tier"] = str(tier).lower() if tier else None
    if tier and str(tier).lower() != "standard":
        return stop(
            "SERVICE_TIER_NOT_STANDARD",
            f"case {index}: service tier {tier!r} was reported",
            **facts,
        )
    row_prompt = row.get("prompt")
    rendered = row_prompt.get("raw") if isinstance(row_prompt, Mapping) else None
    if (
        not isinstance(rendered, str)
        or len(rendered.encode("utf-8")) > (suite.case_input_bound_bytes[index])
    ):
        return stop(
            "PROMPT_ABOVE_BOUND",
            f"case {index}: the rendered prompt is missing or longer than its priced bound",
            **facts,
        )
    usage = _google_row_usage(resp.get("tokenUsage"))
    settled_at = as_of if as_of is not None else (clock or _utc_now)()
    if usage is None:
        # Unknown usage is never zero: the reserve stands in for it, and the suite goes on.
        return _PaidCaseOutcome(
            settle_usd=reserved_usd,
            usage_source=USAGE_SOURCE_WORST_CASE,
            settled_at=settled_at,
            **facts,
        )
    uncached, billed_output, cached = usage
    cost = compute_prompt_cache_telemetry(
        _case_usage_map(
            "google",
            uncached_input=uncached,
            output=billed_output,
            cache_read=cached,
            cache_creation=0,
        ),
        provider="google",
        model=suite.model,
        is_batch=False,
        cache_ttl=GOOGLE_IMPLICIT_CACHE,
        as_of=settled_at,
    ).estimated_total_cost_usd
    if cost is None:
        return _PaidCaseOutcome(
            settle_usd=reserved_usd,
            usage_source=USAGE_SOURCE_WORST_CASE,
            settled_at=settled_at,
            **facts,
        )
    return _PaidCaseOutcome(
        settle_usd=cost,
        usage_source=USAGE_SOURCE_PROVIDER,
        usage_known=True,
        settled_at=settled_at,
        **facts,
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(dict(payload), sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _require_google_http_status() -> None:
    """Refuse before key lookup, version probe, reservation or evaluation (item 827 e26737)."""
    raise PermissionError(
        "GOOGLE_HTTP_STATUS_UNAVAILABLE: Promptfoo 0.127.0 AIStudioChatProvider "
        "drops HTTP status and can accept a candidate on HTTP 402. Funded dispatch refused."
    )


def _run_google_paid_suite(
    *,
    cfg: Path,
    resolved_budget: Decimal,
    resolved_mlflow: str,
    model: str,
    dry_run: bool,
    output_json_path: Path | None,
    experiment_name: str,
    otel_traces_url: str,
    otel_metrics_url: str,
    emit_live_telemetry: bool,
    promptfoo_bin: str | None,
    span_exporter: SpanExporter | None,
    metric_reader: MetricReader | None,
    pool_balance: BankedPoolBalance | None,
    clock: Callable[[], datetime] | None,
    case_timeout_seconds: float,
) -> dict[str, Any]:
    """The funded Google suite: refuse early, then reserve, run and settle one case at a time."""
    if not dry_run:
        _require_google_http_status()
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
    if dry_run:
        return {
            "status": "DRY_RUN_OK",
            **plan,
            "cases_count": num_cases,
            "mlflow_tracking_uri": resolved_mlflow,
            "command": build_promptfoo_command(
                config_path=cfg, output_path=out_file, promptfoo_bin=resolved_bin, case_index=0
            ),
        }

    api_key = resolve_google_api_key()
    monthly_cap_usd = resolve_pool_monthly_cap_usd()
    ledger = PoolLedger.from_env(monthly_cap_usd=monthly_cap_usd)
    state = ledger.read()
    started = started_preflight
    totals = state.job_day_totals_usd(started)
    prior_today = totals.get(POOL_LEDGER_JOB, Decimal("0"))
    if prior_today + suite_worst_case > resolved_budget:
        raise DailyBudgetExceededError(
            f"Today's Promptfoo spend of USD {prior_today} plus the whole-suite worst case of "
            f"USD {suite_worst_case} exceeds daily_budget_usd={resolved_budget}; the run is refused"
        )
    month_total = state.month_total_usd(started)
    if month_total + suite_worst_case > monthly_cap_usd:
        raise PoolLedgerCapExceededError(
            f"Pool {ledger.pool}: this month's spend of USD {month_total} plus the whole-suite "
            f"worst case of USD {suite_worst_case} would pass the monthly cap of USD "
            f"{monthly_cap_usd}; the run is refused"
        )
    ledger.check_daily_cap(totals, suite_worst_case)
    env = build_promptfoo_subprocess_env(provider="google", api_key=api_key)
    promptfoo_version = assert_pinned_promptfoo_version(resolved_bin, env=env)

    rows: list[Mapping[str, Any]] = []
    row_settled_at: list[datetime] = []
    case_records: list[dict[str, Any]] = []
    stop: dict[str, Any] | None = None
    reserved_total = Decimal("0")
    settled_total = Decimal("0")
    for index in range(num_cases):
        case_output = out_file.with_name(f"{out_file.name}.case-{index:04d}.json")
        # Stale-output guard, before the reserve: a leftover file is never read as this run's.
        if case_output.exists():
            case_output.unlink()
        reserve_now = now()
        case_pricing_as_of = google_reservation_pricing_as_of(
            reserve_now, request_window_seconds=single_case_window
        )
        worst_case = max(
            suite.case_worst_case_usd[index],
            project_google_worst_case_usd(
                model=model,
                input_bound_bytes=suite.case_input_bound_bytes[index],
                max_output_tokens=suite.max_output_tokens,
                as_of=case_pricing_as_of,
            ),
        )
        try:
            reservation = ledger.reserve(
                job=POOL_LEDGER_JOB,
                provider="google",
                model=model,
                worst_case_usd=worst_case,
                now=reserve_now,
                monthly_cap_usd=monthly_cap_usd,
                job_daily_budget_usd=resolved_budget,
            )
        except (PoolLedgerError, DailyBudgetExceededError) as exc:
            stop = {
                "status": f"{STOPPED_STATUS_PREFIX}POOL_LEDGER_REFUSED",
                "case_index": index,
                "detail": str(exc)[:600],
            }
            break
        reserved_total += reservation.amount_usd
        outcome = _PaidCaseOutcome(
            settle_usd=reservation.amount_usd, usage_source=USAGE_SOURCE_WORST_CASE
        )
        settle_now: datetime | None = None
        try:
            outcome = _run_one_paid_google_case(
                suite=suite,
                index=index,
                case_output_path=case_output,
                reserved_usd=reservation.amount_usd,
                env=env,
                promptfoo_bin=resolved_bin,
                case_timeout_seconds=case_timeout_seconds,
                clock=now,
            )
        finally:
            # Written before anything later can raise. Uses the exact settlement instant
            # captured when pricing the case so ledger and emitted telemetry never disagree.
            settle_now = outcome.settled_at if outcome.settled_at is not None else now()
            settlement = ledger.settle(
                reservation,
                amount_usd=outcome.settle_usd,
                usage_source=outcome.usage_source,
                now=settle_now,
            )
        settled_total += settlement.amount_usd
        with contextlib.suppress(OSError):
            case_output.unlink()
        if outcome.row is not None:
            rows.append(outcome.row)
            row_settled_at.append(settle_now)
        stop_status = outcome.stop_status
        detail = outcome.detail
        if stop_status is None and settlement.above_reserve:
            stop_status = f"{STOPPED_STATUS_PREFIX}SETTLE_ABOVE_RESERVE"
            detail = f"case {index} cost USD {settlement.amount_usd}, above its reserve"
        case_records.append(
            {
                "index": index,
                "description": suite.cases[index].get("description"),
                "exit_code": outcome.exit_code,
                "usage_known": outcome.usage_known,
                "served_model": outcome.served_model,
                "service_tier": outcome.service_tier,
                "stop_status": stop_status,
                **reservation.to_dict(),
                **settlement.to_dict(),
            }
        )
        if stop_status is not None:
            stop = {"status": stop_status, "case_index": index, "detail": detail}
            break

    # Every reserve of this run is settled. From here on a failure can lose a receipt, not money.
    combined: dict[str, Any] = {
        "results": {"results": rows},
        "noesis": {
            "per_case_invocations": len(case_records),
            "promptfoo_version": promptfoo_version,
            "provider_id": suite.provider_id,
        },
    }
    _write_json_atomic(out_file, combined)
    stat_after = out_file.stat()
    output_sha256 = hashlib.sha256(out_file.read_bytes()).hexdigest()
    output_mtime_utc = datetime.fromtimestamp(stat_after.st_mtime, tz=UTC).isoformat()
    summary, _case_usages = _parse_promptfoo_output_with_cases(
        combined,
        provider="google",
        model=model,
        daily_budget_usd=resolved_budget,
        prior_daily_spend_usd=prior_today,
        expected_cases=num_cases,
        as_of=row_settled_at[-1] if row_settled_at else started,
        case_as_of=row_settled_at,
    )
    request_count = len(case_records)
    run_context: dict[str, Any] = {
        "prefix_digest_sha256": prefix_digest,
        "request_count": request_count,
        "single_shot_cache_exempt": is_single_shot_cache_exempt(request_count),
        "pool_label": ledger.pool,
        "balance_source": pool.balance_source,
        "provider_request_id": None,
    }
    telemetry_failed = False
    try:
        obs = emit_promptfoo_telemetry(
            summary,
            provider="google",
            model=model,
            mlflow_uri=resolved_mlflow,
            experiment_name=experiment_name,
            otel_traces_url=otel_traces_url,
            otel_metrics_url=otel_metrics_url,
            emit_live=emit_live_telemetry,
            span_exporter=span_exporter,
            metric_reader=metric_reader,
            run_context=run_context,
        )
    except Exception as exc:
        obs = build_failed_telemetry_observability(exc, mlflow_tracking_uri=resolved_mlflow)
        telemetry_failed = True
    # A stopped run is neither a pass nor a regression, so its own status comes first.
    if stop is not None:
        status = str(stop["status"])
    elif summary["malformed_output"] or summary["total_cases"] == 0:
        status = "MALFORMED_OUTPUT"
    elif summary["total_cases"] != num_cases:
        status = "CASE_COUNT_MISMATCH"
    elif summary["failed_cases"] > 0:
        status = "REGRESSION_FAILED"
    elif telemetry_failed:
        status = TELEMETRY_FAILED_STATUS
    else:
        status = "OK"
    return {
        "status": status,
        **plan,
        "promptfoo_version": promptfoo_version,
        "stop": stop,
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
        "pool_ledger": {
            "pool": ledger.pool,
            "ledger_file": ledger.path.name,
            "job": POOL_LEDGER_JOB,
            "monthly_cap_usd": str(monthly_cap_usd),
            "month_total_before_usd": str(month_total),
            "job_day_total_before_usd": str(prior_today),
            "reserved_usd": str(reserved_total),
            "settled_usd": str(settled_total),
            "unknown_usage_cases": sum(1 for record in case_records if not record["usage_known"]),
            **compute_pool_rotation_telemetry(
                month_total_usd=month_total + settled_total,
                monthly_cap_usd=monthly_cap_usd,
            ),
        },
        "cases": case_records,
        "genai_meter_receipt": {
            "written": False,
            "status": "skipped",
            "skipped_reason": GOOGLE_METER_RECEIPT_SKIPPED_REASON,
            "observation_count": 0,
            "error": None,
        },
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
    allow_omniroute_direct: bool = False,
) -> dict[str, Any]:
    """Pre-flight budget-check and run Promptfoo 0.127.0 suite (offline default for CI).

    Google dry runs price the suite. Funded Google dispatch is blocked until the native
    provider preserves the HTTP status. Offline and Anthropic runs use one invocation.
    """
    resolved_budget = _validate_required_daily_budget_usd(daily_budget_usd)
    resolved_mlflow = resolve_live_mlflow_uri(mlflow_uri)
    omniroute_base_url: str | None = None
    if not offline:
        transport = resolve_banked_api_transport(model=model)
        if transport.mode == "omniroute-direct":
            if not dry_run and (not allow_omniroute_direct or provider == "google"):
                raise PermissionError(
                    "Promptfoo live runner strips custom API host env vars from its subprocess "
                    "allowlist (no silent direct fallback when "
                    "BANKED_API_TRANSPORT=omniroute-direct); pass allow_omniroute_direct=True "
                    "for explicit-slug anthropic/openai loopback OmniRoute or use "
                    "BANKED_API_TRANSPORT=direct"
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
            if not dry_run:
                omniroute_base_url = transport.base_url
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
        return _run_google_paid_suite(
            cfg=cfg,
            resolved_budget=resolved_budget,
            resolved_mlflow=resolved_mlflow,
            model=model,
            dry_run=dry_run,
            output_json_path=output_json_path,
            experiment_name=experiment_name,
            otel_traces_url=otel_traces_url,
            otel_metrics_url=otel_metrics_url,
            emit_live_telemetry=emit_live_telemetry,
            promptfoo_bin=promptfoo_bin,
            span_exporter=span_exporter,
            metric_reader=metric_reader,
            pool_balance=pool_balance,
            clock=clock,
            case_timeout_seconds=case_timeout_seconds,
        )

    with nullcontext(()) if offline or dry_run else _exclusive_live_run() as lock_fds:
        spec = _resolve_promptfoo_preflight_spec(
            cfg, offline=offline, provider=provider, model=model
        )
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

        resolved_key: str | None = None
        if not offline:
            if omniroute_base_url is not None:
                resolved_key = (
                    os.environ.get("OMNIROUTE_API_KEY")
                    or os.environ.get("OMNIROUTE_MASTER_API_KEY")
                    or ""
                ).strip()
                if not resolved_key:
                    raise PermissionError(
                        "BANKED_API_TRANSPORT=omniroute-direct requires OMNIROUTE_API_KEY or "
                        "OMNIROUTE_MASTER_API_KEY to be set (fail-closed; zero direct vendor key "
                        "fallback)"
                    )
            else:
                resolved_key = os.environ.get(_PROVIDER_KEY_ENV[provider])
        env = build_promptfoo_subprocess_env(
            provider=None if offline else provider,
            api_key=resolved_key,
            omniroute_base_url=None if offline else omniroute_base_url,
        )
        # Never silently reuse a stale output file from a prior run.
        if out_file.exists():
            out_file.unlink()
        pre_run_epoch = time.time()

        with tempfile.TemporaryDirectory(prefix="promptfoo-") as directory:
            if not offline:
                snapshot = Path(directory) / "promptfooconfig.json"
                snapshot.write_text(json.dumps(spec.config, allow_nan=False), encoding="utf-8")
                cmd[cmd.index("-c") + 1] = str(snapshot)
            # Retain the lock in the child even if this process exits early.
            proc = subprocess.run(  # noqa: S603
                cmd, env=env, capture_output=True, text=True, check=False, pass_fds=lock_fds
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
        live_telemetry = emit_live_telemetry and not offline
        # The suite has run and, when live, been paid for, so nothing after this point may lose it.
        # The meter receipt goes first: the performance tick reads it.
        # One observation per case: each is one provider chat call. Written for a live run or when
        # a directory is named explicitly, never for an offline run that names none.
        # A case without token usage is published as an unmeasured observation, which the consumer
        # counts as absent rather than as zero tokens.
        cache_ttl = _cache_ttl_for(provider)
        meter_items: list[tuple[str, PromptCacheTelemetry]] = []
        meter_build_error: str | None = None
        try:
            meter_items = [
                (
                    f"promptfoo-{output_sha256[:40]}-{index:04d}",
                    compute_prompt_cache_telemetry(
                        usage, provider=provider, model=model, is_batch=False, cache_ttl=cache_ttl
                    ),
                )
                for index, usage in enumerate(case_usages)
            ]
        except (TypeError, ValueError) as exc:
            # The suite has already run and been paid for: report this in the receipt, never raise.
            meter_build_error = f"{type(exc).__name__}: {exc}"
        meter_receipt = publish_genai_meter_observations(
            meter_items,
            workload="unspecified",
            receipt_dir=(
                resolve_genai_meter_receipt_dir(genai_meter_receipt_dir)
                if provider != "google" and (live_telemetry or genai_meter_receipt_dir is not None)
                else None
            ),
            source_generated_at_utc=output_mtime_utc,
        )
        if provider == "google":
            meter_receipt["skipped_reason"] = GOOGLE_METER_RECEIPT_SKIPPED_REASON
        if meter_build_error is not None:
            meter_receipt["error"] = meter_build_error
        # MLflow and OTel logging can fail for reasons that have nothing to do with the suite (the
        # tracking server is down). That is recorded and gives a status that is not OK; it is not
        # raised, so the caller still gets the case counts and writes its receipt.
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
                emit_live=live_telemetry,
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
