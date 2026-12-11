#!/usr/bin/env python3
"""Budget-Gated Off-Hot-Path Promptfoo 0.126.0 Runner & MLflow/OTel Telemetry Emitter.

Invoked off the execution hot path:
- Enforces mandatory `--daily-budget-usd` (> 0, finite Decimal) fail-closed before any call.
- Preserves CI `--network none` offline default via `--offline` (zero paid API calls).
- Sets `PROMPTFOO_DISABLE_TELEMETRY=1` and `PROMPTFOO_DISABLE_UPDATE=1`.
- Parses exact Promptfoo pass/fail counts and token usage via `evals.decimal_meter`.
- Logs live MLflow `:15000` run (rejects `sqlite:`/`file:`) and emits real OTel `gen_ai.*`
  spans to `:4318/v1/traces` and metrics to `:4318/v1/metrics` when live telemetry is enabled.
- Records the prefix digest, cache-token counts, pool label and the true source of the pool
  headroom, and publishes one GenAI meter receipt observation per case for the paper-farm
  performance tick.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from collections.abc import Mapping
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
    TELEMETRY_FAILED_STATUS,
    BankedPoolBalance,
    DailyBudgetExceededError,
    PromptCacheTelemetry,
    _assert_projected_spend_within_budget,
    _validate_required_daily_budget_usd,
    build_failed_telemetry_observability,
    canonicalize_genai_model_label,
    compute_prefix_digest_sha256,
    compute_prompt_cache_telemetry,
    flush_mlflow_trace_logging,
    is_single_shot_cache_exempt,
    resolve_banked_api_pool_balance,
)
from evals.genai_meter_receipt import (  # noqa: E402
    publish_genai_meter_observations,
    resolve_genai_meter_receipt_dir,
)

DEFAULT_LIVE_CONFIG: Path = REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.yaml"
DEFAULT_OFFLINE_CONFIG: Path = (
    REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.offline.yaml"
)
DEFAULT_MLFLOW_URI: str = "http://127.0.0.1:15000"
DEFAULT_OTEL_TRACES_URL: str = "http://127.0.0.1:4318/v1/traces"
DEFAULT_OTEL_METRICS_URL: str = "http://127.0.0.1:4318/v1/metrics"
DEFAULT_EXPERIMENT_NAME: str = "noesis-promptfoo-live-regression"
FRAMEWORK_LABEL: str = "promptfoo"
DEFAULT_MODEL_ID: str = "claude-opus-5-5"
DEFAULT_MAX_OUTPUT_TOKENS_PER_CASE: int = 512


def _extract_max_tokens_from_config(cfg_doc: Mapping[str, Any]) -> int | None:
    providers = cfg_doc.get("providers")
    if not isinstance(providers, list):
        return None
    found: list[int] = []
    for entry in providers:
        if not isinstance(entry, Mapping):
            continue
        p_cfg = entry.get("config")
        if not isinstance(p_cfg, Mapping):
            continue
        raw_mt = p_cfg.get("max_tokens")
        if raw_mt is not None and not isinstance(raw_mt, bool):
            val = int(raw_mt)
            if val <= 0:
                raise ValueError(f"Promptfoo provider max_tokens must be positive, got {raw_mt!r}")
            found.append(val)
    return max(found) if found else None


def _resolve_promptfoo_preflight_spec(cfg: Path) -> tuple[int, int, Path]:
    """Fail-closed resolution of expected cases count and worst-case max_tokens per case."""
    loaded = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Promptfoo config must be a YAML mapping: {cfg}")

    tests_ref = loaded.get("tests")
    if isinstance(tests_ref, str) and tests_ref.strip().startswith("file://"):
        cases_path = (cfg.parent / tests_ref.strip().removeprefix("file://")).resolve()
    else:
        cases_path = (cfg.parent / "cases.json").resolve()
    if not cases_path.is_file():
        raise FileNotFoundError(f"Promptfoo cases file not found: {cases_path}")
    cases_data = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(cases_data, list) or len(cases_data) == 0:
        raise ValueError(f"Promptfoo cases file must be a non-empty JSON list: {cases_path}")

    max_tokens = _extract_max_tokens_from_config(loaded)
    if max_tokens is None:
        sibling_live = cfg.parent / "promptfooconfig.live.yaml"
        if sibling_live.is_file() and sibling_live.resolve() != cfg.resolve():
            sib_loaded = yaml.safe_load(sibling_live.read_text(encoding="utf-8"))
            if isinstance(sib_loaded, Mapping):
                max_tokens = _extract_max_tokens_from_config(sib_loaded)
    if max_tokens is None:
        max_tokens = DEFAULT_MAX_OUTPUT_TOKENS_PER_CASE
    return len(cases_data), max_tokens, cases_path


def compute_promptfoo_prefix_digest(
    cfg: Path,
    *,
    provider: Literal["anthropic", "openai"],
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


def _case_usage_map(
    provider: Literal["anthropic", "openai"],
    *,
    uncached_input: int,
    output: int,
    cache_read: int,
    cache_creation: int,
) -> dict[str, Any]:
    if provider == "anthropic":
        return {
            "input_tokens": uncached_input,
            "output_tokens": output,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_creation,
        }
    return {
        "prompt_tokens": uncached_input + cache_read,
        "completion_tokens": output,
        "prompt_tokens_details": {"cached_tokens": cache_read},
    }


def parse_promptfoo_output(
    raw_output: Mapping[str, Any],
    *,
    provider: Literal["anthropic", "openai"] = "anthropic",
    model: str = DEFAULT_MODEL_ID,
    daily_budget_usd: Decimal,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    expected_cases: int | None = None,
) -> dict[str, Any]:
    """Extract pass/fail counts and exact Decimal 5-category cost from Promptfoo JSON output."""
    summary, _ = _parse_promptfoo_output_with_cases(
        raw_output,
        provider=provider,
        model=model,
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        expected_cases=expected_cases,
    )
    return summary


def _parse_promptfoo_output_with_cases(
    raw_output: Mapping[str, Any],
    *,
    provider: Literal["anthropic", "openai"] = "anthropic",
    model: str = DEFAULT_MODEL_ID,
    daily_budget_usd: Decimal,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    expected_cases: int | None = None,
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
    usage_map: dict[str, Any] | None
    if total_cases > 0 and missing_usage_rows == 0 and not malformed:
        usage_map = _case_usage_map(
            provider,
            uncached_input=input_tokens,
            output=output_tokens,
            cache_read=cache_read_tokens,
            cache_creation=cache_creation_tokens,
        )
    else:
        usage_map = None

    telemetry = compute_prompt_cache_telemetry(
        usage_map,
        provider=provider,
        model=model,
        is_batch=False,
        cache_ttl="5m" if provider == "anthropic" else "24h",
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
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
    provider: Literal["anthropic", "openai"] = "anthropic",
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
        span.set_attribute("gen_ai.system", provider)
        span.set_attribute("gen_ai.request.model", canonical_model)
        span.set_attribute("noesis.framework", FRAMEWORK_LABEL)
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
                {
                    "gen_ai.system": provider,
                    "gen_ai.token.type": "input",
                    "gen_ai.request.model": canonical_model,
                    "noesis.framework": FRAMEWORK_LABEL,
                },
            )
        if out_tok is not None:
            tok_counter.add(
                out_tok,
                {
                    "gen_ai.system": provider,
                    "gen_ai.token.type": "output",
                    "gen_ai.request.model": canonical_model,
                    "noesis.framework": FRAMEWORK_LABEL,
                },
            )
        if cost_usd is not None:
            cost_counter.add(
                cost_usd,
                {
                    "gen_ai.system": provider,
                    "gen_ai.token.type": "total",
                    "gen_ai.request.model": canonical_model,
                    "noesis.framework": FRAMEWORK_LABEL,
                },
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


def build_promptfoo_command(
    *,
    config_path: Path,
    output_path: Path,
    promptfoo_bin: str | None = None,
    max_concurrency: int = 1,
) -> list[str]:
    """Construct fail-closed Promptfoo CLI invocation (--no-share --no-cache)."""
    resolved_bin = (
        promptfoo_bin
        or shutil.which("promptfoo")
        or str(Path.home() / ".local" / "npm-global" / "bin" / "promptfoo")
    )
    return [
        resolved_bin,
        "eval",
        "-c",
        str(config_path),
        "--no-share",
        "--no-cache",
        "--max-concurrency",
        str(max(1, int(max_concurrency))),
        "-o",
        str(output_path),
    ]


def run_promptfoo_suite(
    *,
    daily_budget_usd: Decimal | None,
    offline: bool = True,
    dry_run: bool = False,
    config_path: Path | None = None,
    output_json_path: Path | None = None,
    provider: Literal["anthropic", "openai"] = "anthropic",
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
) -> dict[str, Any]:
    """Pre-flight budget-check and run Promptfoo 0.126.0 suite (offline default for CI)."""
    resolved_budget = _validate_required_daily_budget_usd(daily_budget_usd)
    resolved_mlflow = resolve_live_mlflow_uri(mlflow_uri)
    cfg = (
        config_path
        if config_path is not None
        else (DEFAULT_OFFLINE_CONFIG if offline else DEFAULT_LIVE_CONFIG)
    )
    if not cfg.is_file():
        raise FileNotFoundError(f"Promptfoo config not found: {cfg}")

    num_cases, max_tokens_per_case, cases_path = _resolve_promptfoo_preflight_spec(cfg)
    projected_max_output_tokens = num_cases * max_tokens_per_case
    projected = _assert_projected_spend_within_budget(
        provider=provider,
        model=model,
        estimated_input_tokens=num_cases * 400,
        max_output_tokens=projected_max_output_tokens,
        is_batch=False,
        daily_budget_usd=resolved_budget,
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
    prefix_digest = compute_promptfoo_prefix_digest(cfg, provider=provider, model=model)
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
    env = dict(os.environ)
    env["PROMPTFOO_DISABLE_TELEMETRY"] = "1"
    env["PROMPTFOO_DISABLE_UPDATE"] = "1"

    if dry_run:
        return {
            "status": "DRY_RUN_OK",
            "offline": offline,
            "config_path": str(cfg),
            "cases_path": str(cases_path),
            "cases_count": num_cases,
            "max_tokens_per_case": max_tokens_per_case,
            "projected_max_output_tokens": projected_max_output_tokens,
            "daily_budget_usd": str(resolved_budget),
            "projected_worst_case_usd": str(projected),
            "mlflow_tracking_uri": resolved_mlflow,
            "command": cmd,
            "prefix_digest_sha256": prefix_digest,
            "pool_balance": pool.to_dict(),
        }

    # Never silently reuse a stale output file from a prior run.
    if out_file.exists():
        out_file.unlink()
    pre_run_epoch = time.time()

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)  # noqa: S603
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
    cache_ttl: Literal["5m", "24h"] = "5m" if provider == "anthropic" else "24h"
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
            if live_telemetry or genai_meter_receipt_dir is not None
            else None
        ),
        source_generated_at_utc=output_mtime_utc,
    )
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
    elif telemetry_failed:
        status = TELEMETRY_FAILED_STATUS
    else:
        status = "OK"

    return {
        "status": status,
        "offline": offline,
        "config_path": str(cfg),
        "expected_cases": num_cases,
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
        description="Run budget-gated Promptfoo 0.126.0 pre-wall regression suite."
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
        help="Run funded live Anthropic config (default is CI zero-network offline config).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate budget & config only.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--emit-live-telemetry", action="store_true")
    parser.add_argument("--max-concurrency", type=int, default=1)
    args = parser.parse_args(argv)

    try:
        result = run_promptfoo_suite(
            daily_budget_usd=args.daily_budget_usd,
            offline=not args.live,
            dry_run=args.dry_run,
            config_path=args.config,
            output_json_path=args.output_json,
            mlflow_uri=args.mlflow_uri,
            experiment_name=args.experiment_name,
            emit_live_telemetry=args.emit_live_telemetry,
            max_concurrency=args.max_concurrency,
        )
    except (DailyBudgetExceededError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] in {"OK", "DRY_RUN_OK"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
