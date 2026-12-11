"""Persistent Off-Hot-Path Pydantic AI 2.79.0 + DBOS 3.7.0 SEC Catalyst Workflow.

Strictly off the synchronous NautilusTrader v2 / Decimal risk execution hot path:
- Zero imports of `tier0_sota.engine`, `tier0_sota.risk`, `alpaca`, or `ib_insync`.
- Local SQLite DBOS 3.7.0 durable execution (`sqlite:///...`) with `retries_allowed=False`
  on budget preflight and LLM submission steps (`max_retries=0`, `retries=0`).
- Deterministic `idempotency_digest_sha256` deduplication register prevents double-submission.
- Enforces Item #111 PIT/holdout seal (`FIT <= 2026-10-01`, Oct 2-15 unconditionally sealed)
  via `evals.pit_seal` and exact Decimal daily USD budget gating via `evals.decimal_meter`.
- Emits real OpenTelemetry `gen_ai.*` spans to `http://127.0.0.1:4318/v1/traces` with
  `x-mlflow-experiment-id` / `x-mlflow-run-id` headers, metrics to `:4318/v1/metrics`,
  and live MLflow `:15000` run records (fail-closed on `sqlite:`/`file:` URIs).
- Records the prefix digest, cache-token counts, single-shot cache exemption, pool label and
  the true source of the pool headroom in MLflow and the native receipt, and publishes the
  versioned GenAI meter receipt the paper-farm performance tick reads.
- All outputs are frozen Pydantic v2 `CatalystTriageBrief` (`advisory_only=True`,
  `order_eligible=False`, `broker_eligible=False`, `live_risk_mutation_allowed=False`).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sqlite3
import tempfile
import urllib.parse
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast

from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter

from evals.advisory_contract import (
    AdvisoryDirective,
    CatalystTriageBrief,
    canonical_serialize,
    canonical_sha256,
)
from evals.decimal_meter import (
    TELEMETRY_FAILED_STATUS,
    DailyBudgetExceededError,
    PromptCacheTelemetry,
    _assert_projected_spend_within_budget,
    _validate_required_daily_budget_usd,
    build_failed_telemetry_observability,
    canonicalize_genai_model_label,
    compute_prefix_digest_sha256,
    compute_prompt_cache_telemetry,
    count_tokens_o200k,
    flush_mlflow_trace_logging,
    is_single_shot_cache_exempt,
    resolve_banked_api_pool_balance,
)
from evals.genai_meter_receipt import (
    publish_genai_meter_observation,
    resolve_genai_meter_receipt_dir,
)
from evals.pit_seal import (
    FIT_END_DATE,
    PreWallViolationError,
    anonymize_pit_text,
    assert_no_sealed_holdout_evidence,
    assert_pit_holdout_seal,
    derive_issuer_alias,
)
from evals.prompt_cache_bank import (
    DEFAULT_ANTHROPIC_API_BASE,
    DEFAULT_OPENAI_API_BASE,
    SecFilingDigest,
    _build_async_provider_sdk_client,
    _build_strict_async_sdk_http_client,
    _resolve_provider_api_key,
)

DEFAULT_MODEL_ID: str = "claude-opus-5-5"
DEFAULT_MLFLOW_URI: str = "http://127.0.0.1:15000"
DEFAULT_OTEL_TRACES_URL: str = "http://127.0.0.1:4318/v1/traces"
DEFAULT_OTEL_METRICS_URL: str = "http://127.0.0.1:4318/v1/metrics"
DEFAULT_EXPERIMENT_NAME: str = "noesis-edgar-catalyst-workflow"
FRAMEWORK_LABEL: str = "pydantic_ai_dbos"
POOL_FLOOR_USD: Decimal = Decimal("25.00")


def resolve_live_mlflow_tracking_uri(uri: str | None = None) -> str:
    """Resolve and validate live HTTP(S) MLflow tracking URI; fail closed on sqlite:/file:."""
    candidate = (uri if uri is not None else os.environ.get("MLFLOW_TRACKING_URI", "")).strip()
    if not candidate:
        candidate = DEFAULT_MLFLOW_URI
    parsed = urllib.parse.urlsplit(candidate)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Live MLflow tracking URI must be http(s):// (got {candidate!r}); "
            "sqlite:/file: split-brain URIs are prohibited"
        )
    return candidate.rstrip("/")


def compute_filing_idempotency_digest(
    digest: SecFilingDigest,
    *,
    provider: Literal["anthropic", "openai"],
    model: str,
    allow_postwall_live: bool = False,
) -> str:
    """Compute deterministic SHA-256 idempotency key for a filing + model invocation."""
    pit_date = assert_pit_holdout_seal(digest.filing_date, allow_postwall_live=allow_postwall_live)
    payload = {
        "schema": "tier0.edgar-catalyst-idempotency.v1",
        "filing_id": digest.filing_id,
        "ticker_alias": derive_issuer_alias(digest.ticker),
        "form_type": digest.form_type,
        "pit_date": pit_date.isoformat(),
        "excerpt_sha256": hashlib.sha256(digest.excerpt_text.encode("utf-8")).hexdigest(),
        "items": list(digest.items),
        "provider": provider,
        "model": model,
    }
    return canonical_sha256(payload)


class IdempotencyRegister:
    """Local SQLite idempotency register preventing duplicate paid LLM submissions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS edgar_catalyst_idempotency (
                    idempotency_digest_sha256 TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    receipt_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, digest_sha256: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT status, receipt_json FROM edgar_catalyst_idempotency "
                "WHERE idempotency_digest_sha256 = ?",
                (digest_sha256,),
            ).fetchone()
        if row is None:
            return None
        return {"status": str(row[0]), "receipt": json.loads(str(row[1]))}

    def reserve(self, digest_sha256: str, metadata: Mapping[str, Any]) -> bool:
        """Atomically reserve digest; return False if already reserved or completed."""
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO edgar_catalyst_idempotency
                (idempotency_digest_sha256, status, receipt_json, updated_at_utc)
                VALUES (?, 'RESERVED', ?, ?)
                """,
                (digest_sha256, canonical_serialize(dict(metadata)), now),
            )
            conn.commit()
            return cur.rowcount == 1

    def mark_completed(self, digest_sha256: str, receipt: Mapping[str, Any]) -> None:
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE edgar_catalyst_idempotency
                SET status = 'COMPLETED', receipt_json = ?, updated_at_utc = ?
                WHERE idempotency_digest_sha256 = ?
                """,
                (canonical_serialize(dict(receipt)), now, digest_sha256),
            )
            conn.commit()


@dataclass(frozen=True, slots=True)
class WorkflowRunConfig:
    """Configuration for a single persistent off-hot-path SEC catalyst triage run."""

    daily_budget_usd: Decimal | None
    provider: Literal["anthropic", "openai"] = "anthropic"
    model: str = DEFAULT_MODEL_ID
    prior_daily_spend_usd: Decimal = Decimal("0")
    pool_remaining_above_floor_usd: Decimal | None = None
    max_output_tokens: int = 1024
    timeout_seconds: float = 60.0
    allow_postwall_live: bool = False
    state_dir: Path | None = None
    mlflow_tracking_uri: str | None = None
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    otel_traces_url: str = DEFAULT_OTEL_TRACES_URL
    otel_metrics_url: str = DEFAULT_OTEL_METRICS_URL
    emit_live_telemetry: bool = False
    out_receipt_path: Path | None = None
    cache_instructions_ttl: Literal["none", "5m", "1h"] = "none"
    is_single_shot_cold_cache: bool = True
    genai_meter_receipt_dir: Path | None = None


def build_catalyst_system_prompt() -> str:
    """Return the frozen system prompt; its digest is recorded as `prefix_digest_sha256`."""
    return (
        "You are an off-hot-path SEC catalyst & dilution triage verifier. "
        f"FIT wall <= {FIT_END_DATE.isoformat()}. "
        "Always emit advisory_only=true, order_eligible=false, "
        "broker_eligible=false, live_risk_mutation_allowed=false."
    )


def compute_workflow_prefix_digest(config: WorkflowRunConfig) -> str:
    """Digest of the cacheable request prefix this workflow controls."""
    return compute_prefix_digest_sha256(
        provider=config.provider,
        model=config.model,
        prefix_parts=build_catalyst_system_prompt(),
    )


def _preflight_validate(
    digest: SecFilingDigest,
    config: WorkflowRunConfig,
) -> dict[str, Any]:
    """Fail-closed PIT/holdout, daily budget, and pool floor preflight check."""
    resolved_budget = _validate_required_daily_budget_usd(config.daily_budget_usd)
    pit_date = assert_pit_holdout_seal(
        digest.filing_date, allow_postwall_live=config.allow_postwall_live
    )
    assert_no_sealed_holdout_evidence(
        {
            "filing_id": digest.filing_id,
            "form_type": digest.form_type,
            "excerpt_text": digest.excerpt_text,
            "items": digest.items,
        },
        allow_postwall_live=config.allow_postwall_live,
        allow_policy_cutoff_mentions=False,
        context=f"SecFilingDigest[{digest.filing_id}]",
    )
    if config.allow_postwall_live:
        sanitized_text = digest.excerpt_text
        issuer_alias = derive_issuer_alias(digest.ticker)
    else:
        sanitized_text, issuer_alias = anonymize_pit_text(
            digest.excerpt_text,
            ticker=digest.ticker,
            filing_date=pit_date,
            company_name=digest.company_name,
            cik=digest.cik,
        )

    est_input_tokens = max(256, count_tokens_o200k(sanitized_text) + 256)
    projected_total = _assert_projected_spend_within_budget(
        provider=config.provider,
        model=config.model,
        estimated_input_tokens=est_input_tokens,
        max_output_tokens=config.max_output_tokens,
        is_batch=False,
        daily_budget_usd=resolved_budget,
        prior_daily_spend_usd=config.prior_daily_spend_usd,
    )
    # Resolved before any spend. The configured number is an explicit cap: a metered balance
    # from the environment can tighten it and never loosens it.
    pool_balance = resolve_banked_api_pool_balance(
        static_headroom_raw=(
            str(config.pool_remaining_above_floor_usd)
            if config.pool_remaining_above_floor_usd is not None
            else ""
        )
    )
    pool_headroom = pool_balance.remaining_above_floor_usd
    if pool_headroom is not None and projected_total - config.prior_daily_spend_usd > pool_headroom:
        raise DailyBudgetExceededError(
            "Projected call spend breaches remaining headroom above USD 25.00 pool floor"
        )
    idem_digest = compute_filing_idempotency_digest(
        digest,
        provider=config.provider,
        model=config.model,
        allow_postwall_live=config.allow_postwall_live,
    )
    return {
        "pit_date": pit_date.isoformat(),
        "issuer_alias": issuer_alias,
        "sanitized_text": sanitized_text,
        "estimated_input_tokens": est_input_tokens,
        "projected_daily_spend_usd": str(projected_total),
        "daily_budget_usd": str(resolved_budget),
        "idempotency_digest_sha256": idem_digest,
        "pool_balance": pool_balance.to_dict(),
        "prefix_digest_sha256": compute_workflow_prefix_digest(config),
    }


def build_submit_model_settings(config: WorkflowRunConfig) -> Mapping[str, Any]:
    """Build provider-specific Pydantic AI model settings (no temperature on Anthropic)."""
    if config.provider == "anthropic":
        anthropic_settings_cls = importlib.import_module(
            "pydantic_ai.models.anthropic"
        ).AnthropicModelSettings
        settings_kwargs: dict[str, Any] = {"max_tokens": config.max_output_tokens}
        if config.cache_instructions_ttl in ("5m", "1h"):
            settings_kwargs["anthropic_cache_instructions"] = config.cache_instructions_ttl
        return cast(Mapping[str, Any], anthropic_settings_cls(**settings_kwargs))
    return {"max_tokens": config.max_output_tokens}


def _build_live_pydantic_ai_model(config: WorkflowRunConfig, api_key: str | None = None) -> Any:
    """Build strict Pydantic AI 2.79.0 model over httpx2 + official SDK with max_retries=0."""
    http_client = _build_strict_async_sdk_http_client(config.timeout_seconds)
    if config.provider == "anthropic":
        anthropic_model_cls = importlib.import_module("pydantic_ai.models.anthropic").AnthropicModel
        anthropic_provider_cls = importlib.import_module(
            "pydantic_ai.providers.anthropic"
        ).AnthropicProvider

        key = _resolve_provider_api_key(explicit_key=api_key, env_var="ANTHROPIC_API_KEY")
        sdk_client = _build_async_provider_sdk_client(
            "anthropic",
            base_url=DEFAULT_ANTHROPIC_API_BASE,
            api_key=key,
            timeout=config.timeout_seconds,
            http_client=http_client,
        )
        return anthropic_model_cls(
            config.model, provider=anthropic_provider_cls(anthropic_client=sdk_client)
        )

    openai_model_cls = importlib.import_module("pydantic_ai.models.openai").OpenAIChatModel
    openai_provider_cls = importlib.import_module("pydantic_ai.providers.openai").OpenAIProvider

    key = _resolve_provider_api_key(explicit_key=api_key, env_var="OPENAI_API_KEY")
    sdk_client = _build_async_provider_sdk_client(
        "openai",
        base_url=DEFAULT_OPENAI_API_BASE,
        api_key=key,
        timeout=config.timeout_seconds,
        http_client=http_client,
    )
    return openai_model_cls(config.model, provider=openai_provider_cls(openai_client=sdk_client))


def extract_usage_for_decimal_meter(
    usage_obj: Any,
    *,
    provider: Literal["anthropic", "openai"],
) -> dict[str, Any] | None:
    """Convert Pydantic AI `RunUsage` into `decimal_meter` input with zero double-counting.

    Per upstream `pydantic/pydantic-ai`, `RunUsage.input_tokens` ALREADY includes
    `cache_read_tokens + cache_write_tokens` across all providers:
    - Anthropic (`evals/decimal_meter.py`): expects `input_tokens` = uncached input only,
      and sums `uncached + cache_read + cache_write`. We subtract `cache_read + cache_write`
      (clamped >= 0) and preserve any 1h/5m cache-write breakdown.
    - OpenAI (`evals/decimal_meter.py`): expects `input_tokens` = total input inclusive of
      `input_tokens_details.cached_tokens`, and computes `uncached = total - cached`.
    - Returns `None` (`UNMEASURED`) if usage is missing or `unmeasured_requests > 0`.
    """
    if usage_obj is None:
        return None
    if int(getattr(usage_obj, "unmeasured_requests", 0) or 0) > 0:
        return None
    raw_in = getattr(usage_obj, "input_tokens", None)
    raw_out = getattr(usage_obj, "output_tokens", None)
    if raw_in is None or raw_out is None or isinstance(raw_in, bool) or isinstance(raw_out, bool):
        return None

    in_tok = int(raw_in)
    out_tok = int(raw_out)
    cache_read = int(getattr(usage_obj, "cache_read_tokens", 0) or 0)
    cache_write = int(getattr(usage_obj, "cache_write_tokens", 0) or 0)

    if provider == "anthropic":
        uncached_in = max(0, in_tok - cache_read - cache_write)
        usage_dict: dict[str, Any] = {
            "input_tokens": uncached_in,
            "output_tokens": out_tok,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_write,
        }
        details = getattr(usage_obj, "details", None)
        cache_write_1h = int(getattr(usage_obj, "cache_write_1h_tokens", 0) or 0)
        if cache_write > 0:
            if isinstance(details, Mapping) and (
                "ephemeral_1h_input_tokens" in details or "ephemeral_5m_input_tokens" in details
            ):
                w1h = int(details.get("ephemeral_1h_input_tokens", 0) or 0)
                w5m = int(details.get("ephemeral_5m_input_tokens", 0) or 0)
                if w1h >= 0 and w5m >= 0 and w1h + w5m == cache_write:
                    usage_dict["cache_creation"] = {
                        "ephemeral_1h_input_tokens": w1h,
                        "ephemeral_5m_input_tokens": w5m,
                    }
            elif 0 < cache_write_1h <= cache_write:
                usage_dict["cache_creation"] = {
                    "ephemeral_1h_input_tokens": cache_write_1h,
                    "ephemeral_5m_input_tokens": cache_write - cache_write_1h,
                }
        return usage_dict

    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "input_tokens_details": {"cached_tokens": cache_read},
    }


def extract_provider_run_facts(result: Any) -> dict[str, Any]:
    """Read the request count and provider ids a Pydantic AI run result exposes.

    Pydantic AI 2.79 returns the provider message id as `provider_response_id` and does not
    expose the HTTP request id, so `provider_request_id` is filled only when the response's
    `provider_details` carries one. Nothing here is a credential.
    """
    raw_requests = getattr(getattr(result, "usage", None), "requests", None)
    request_count = (
        int(raw_requests)
        if isinstance(raw_requests, int) and not isinstance(raw_requests, bool)
        else None
    )
    response = getattr(result, "response", None)
    raw_response_id = getattr(response, "provider_response_id", None)
    details = getattr(response, "provider_details", None)
    raw_request_id = details.get("request_id") if isinstance(details, Mapping) else None
    raw_ts = getattr(response, "timestamp", None)
    return {
        "request_count": request_count,
        "provider_response_id": str(raw_response_id) if raw_response_id else None,
        "provider_request_id": str(raw_request_id) if raw_request_id else None,
        "provider_event_at_utc": (
            raw_ts.astimezone(UTC).isoformat()
            if isinstance(raw_ts, datetime) and raw_ts.tzinfo is not None
            else None
        ),
    }


def _emit_otel_and_mlflow(
    *,
    config: WorkflowRunConfig,
    telemetry: PromptCacheTelemetry,
    idem_digest: str,
    brief: CatalystTriageBrief,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
    mlflow_logger: Callable[[dict[str, Any]], tuple[str, str]] | None = None,
    run_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit OTLP gen_ai.* span/metrics and log live MLflow :15000 run when enabled.

    `run_context` carries the non-secret run facts recorded beside the token counts: the prefix
    digest, request count, single-shot cache exemption, pool label and balance source, and the
    provider response id when the SDK returned one.
    """
    mlflow_uri = resolve_live_mlflow_tracking_uri(config.mlflow_tracking_uri)
    exp_id = "offline"
    run_id = "offline"
    ctx_facts: dict[str, Any] = dict(run_context or {})
    prefix_digest = str(ctx_facts.get("prefix_digest_sha256") or "")
    single_shot_exempt = bool(ctx_facts.get("single_shot_cache_exempt"))
    pool_label = str(ctx_facts.get("pool_label") or "")
    mlflow_trace_flush = "not_attempted"

    if mlflow_logger is not None:
        exp_id, run_id = mlflow_logger(
            {
                "mlflow_uri": mlflow_uri,
                "experiment_name": config.experiment_name,
                "idempotency_digest_sha256": idem_digest,
                "telemetry": telemetry.to_dict(),
                "brief": brief.model_dump(mode="json"),
                "run_context": dict(ctx_facts),
            }
        )
        if not exp_id or not run_id:
            raise ValueError("MLflow logger returned empty experiment_id or run_id")
    elif config.emit_live_telemetry:
        import mlflow

        mlflow.set_tracking_uri(mlflow_uri)
        # set_experiment before any span: the trace then belongs to this experiment, and the
        # ids below are the ones the OTLP exporter sends as x-mlflow-* headers.
        exp_id = str(mlflow.set_experiment(config.experiment_name).experiment_id)
        if not exp_id:
            raise ValueError("Live MLflow experiment_id must be non-null")
        with mlflow.start_run(
            experiment_id=exp_id, run_name=f"edgar-catalyst-{idem_digest[:12]}"
        ) as run:
            run_id = str(run.info.run_id)
            if not run_id:
                raise ValueError("Live MLflow run_id must be non-null")
            mlflow.log_params(
                {
                    "provider": config.provider,
                    "model": config.model,
                    "idempotency_digest_sha256": idem_digest,
                    "triage_verdict": brief.triage_verdict,
                    "advisory_action": brief.advisory.action,
                    "order_eligible": str(brief.advisory.order_eligible),
                    **{
                        key: str(ctx_facts[key])
                        for key in (
                            "prefix_digest_sha256",
                            "request_count",
                            "single_shot_cache_exempt",
                            "pool_label",
                            "balance_source",
                            "provider_request_id",
                            "provider_response_id",
                        )
                        if ctx_facts.get(key) is not None
                    },
                }
            )
            mlflow.set_tag("noesis.usage_status", telemetry.usage_status)
            mlflow.set_tag("noesis.usage_measured", str(telemetry.usage_measured))
            metrics_to_log: dict[str, float] = {}
            if telemetry.total_input_tokens is not None:
                metrics_to_log["input_tokens"] = float(telemetry.total_input_tokens)
            if telemetry.output_tokens is not None:
                metrics_to_log["output_tokens"] = float(telemetry.output_tokens)
            if telemetry.cache_creation_input_tokens is not None:
                metrics_to_log["cache_creation_input_tokens"] = float(
                    telemetry.cache_creation_input_tokens
                )
            if telemetry.cache_read_input_tokens is not None:
                metrics_to_log["cache_read_input_tokens"] = float(telemetry.cache_read_input_tokens)
            if telemetry.estimated_total_cost_usd is not None:
                metrics_to_log["estimated_total_cost_usd"] = float(
                    telemetry.estimated_total_cost_usd
                )
            if metrics_to_log:
                mlflow.log_metrics(metrics_to_log)

    _, canonical_model = canonicalize_genai_model_label(
        config.model, provider=config.provider, allow_other_fallback=True
    )
    resource = Resource.create({"service.name": "noesis-edgar-catalyst-workflow"})
    tp = TracerProvider(resource=resource)
    exporter_to_use = span_exporter
    if exporter_to_use is None and config.emit_live_telemetry:
        exporter_to_use = OTLPSpanExporter(
            endpoint=config.otel_traces_url,
            headers={"x-mlflow-experiment-id": exp_id, "x-mlflow-run-id": run_id},
            timeout=10,
        )
    if exporter_to_use is not None:
        tp.add_span_processor(SimpleSpanProcessor(exporter_to_use))

    tracer = tp.get_tracer("noesis.edgar_catalyst_workflow", "1.0.0")
    with tracer.start_as_current_span("gen_ai.pydantic_ai.dbos.edgar_catalyst") as span:
        span.set_attribute("gen_ai.system", config.provider)
        span.set_attribute("gen_ai.request.model", canonical_model)
        span.set_attribute("noesis.framework", FRAMEWORK_LABEL)
        span.set_attribute("noesis.usage_status", telemetry.usage_status)
        span.set_attribute("noesis.usage_measured", telemetry.usage_measured)
        if telemetry.total_input_tokens is not None:
            span.set_attribute("gen_ai.usage.input_tokens", int(telemetry.total_input_tokens))
        if telemetry.output_tokens is not None:
            span.set_attribute("gen_ai.usage.output_tokens", int(telemetry.output_tokens))
        if telemetry.cache_read_input_tokens is not None:
            span.set_attribute(
                "gen_ai.usage.cache_read_input_tokens", int(telemetry.cache_read_input_tokens)
            )
        if telemetry.cache_creation_input_tokens is not None:
            span.set_attribute(
                "gen_ai.usage.cache_creation_input_tokens",
                int(telemetry.cache_creation_input_tokens),
            )
        if telemetry.estimated_total_cost_usd is not None:
            span.set_attribute("gen_ai.cost.usd", float(telemetry.estimated_total_cost_usd))
        span.set_attribute("noesis.idempotency_digest_sha256", idem_digest)
        if prefix_digest:
            span.set_attribute("noesis.prefix_digest_sha256", prefix_digest)
        span.set_attribute("noesis.single_shot_cache_exempt", single_shot_exempt)
        if pool_label:
            span.set_attribute("noesis.pool_label", pool_label)
        span.set_attribute("noesis.advisory_only", True)
        span.set_attribute("noesis.order_eligible", False)
        trace_id_hex = format(span.get_span_context().trace_id, "032x")
    trace_flushed = bool(tp.force_flush(5000))
    tp.shutdown()
    if mlflow_logger is None and config.emit_live_telemetry:
        import mlflow

        # After the span is out: drain MLflow's own trace queue before the run is checked.
        mlflow_trace_flush = flush_mlflow_trace_logging(mlflow)

    metrics_flushed: bool | None = None
    if config.emit_live_telemetry or metric_reader is not None:
        if metric_reader is not None:
            active_reader: MetricReader = metric_reader
        else:
            m_exp = OTLPMetricExporter(endpoint=config.otel_metrics_url, timeout=10)
            active_reader = PeriodicExportingMetricReader(m_exp, export_interval_millis=60000)
        mp = MeterProvider(
            resource=resource,
            metric_readers=[active_reader],
        )
        meter = mp.get_meter("noesis.edgar_catalyst_workflow", "1.0.0")
        tok_counter = meter.create_counter("gen_ai_client_token_usage")
        cost_counter = meter.create_counter("gen_ai_client_cost_usd")
        if telemetry.total_input_tokens is not None:
            tok_counter.add(
                int(telemetry.total_input_tokens),
                {
                    "gen_ai.system": config.provider,
                    "gen_ai.token.type": "input",
                    "gen_ai.request.model": canonical_model,
                    "noesis.framework": FRAMEWORK_LABEL,
                },
            )
        if telemetry.output_tokens is not None:
            tok_counter.add(
                int(telemetry.output_tokens),
                {
                    "gen_ai.system": config.provider,
                    "gen_ai.token.type": "output",
                    "gen_ai.request.model": canonical_model,
                    "noesis.framework": FRAMEWORK_LABEL,
                },
            )
        if telemetry.cache_read_input_tokens is not None and telemetry.cache_read_input_tokens > 0:
            tok_counter.add(
                int(telemetry.cache_read_input_tokens),
                {
                    "gen_ai.system": config.provider,
                    "gen_ai.token.type": "cache_read",
                    "gen_ai.request.model": canonical_model,
                    "noesis.framework": FRAMEWORK_LABEL,
                },
            )
        if (
            telemetry.cache_creation_input_tokens is not None
            and telemetry.cache_creation_input_tokens > 0
        ):
            tok_counter.add(
                int(telemetry.cache_creation_input_tokens),
                {
                    "gen_ai.system": config.provider,
                    "gen_ai.token.type": "cache_creation",
                    "gen_ai.request.model": canonical_model,
                    "noesis.framework": FRAMEWORK_LABEL,
                },
            )
        if telemetry.estimated_total_cost_usd is not None:
            cost_counter.add(
                float(telemetry.estimated_total_cost_usd),
                {
                    "gen_ai.system": config.provider,
                    "gen_ai.token.type": "total",
                    "gen_ai.request.model": canonical_model,
                    "noesis.framework": FRAMEWORK_LABEL,
                },
            )
        metrics_flushed = bool(mp.force_flush(5000))
        mp.shutdown()

    flush_failures: list[str] = []
    if config.emit_live_telemetry:
        if not trace_flushed:
            flush_failures.append("otel_traces_flush_failed")
        if metrics_flushed is False:
            flush_failures.append("otel_metrics_flush_failed")

    return {
        "mlflow_tracking_uri": mlflow_uri,
        "experiment_id": exp_id,
        "run_id": run_id,
        "otel_trace_id_hex": trace_id_hex,
        "otel_traces_url": config.otel_traces_url,
        "otel_metrics_url": config.otel_metrics_url,
        "otel_traces_flushed": trace_flushed,
        "otel_metrics_flushed": metrics_flushed,
        "otel_flush_ok": len(flush_failures) == 0,
        "otel_flush_failures": flush_failures,
        "mlflow_trace_flush": mlflow_trace_flush,
    }


def _write_atomic_readonly_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o444)
    os.replace(tmp, path)


@dataclass(slots=True)
class _WorkflowRuntimeContext:
    digest: SecFilingDigest
    config: WorkflowRunConfig
    preflight: dict[str, Any]
    idem_digest: str
    register: IdempotencyRegister
    model_override: Any
    api_key: str | None
    span_exporter: SpanExporter | None
    metric_reader: MetricReader | None
    mlflow_logger: Callable[[dict[str, Any]], tuple[str, str]] | None
    use_dbos: bool


_ACTIVE_WORKFLOW_CONTEXTS: dict[str, _WorkflowRuntimeContext] = {}
_DBOS_REGISTERED_WORKFLOW: Callable[[str], dict[str, Any]] | None = None


def _run_preflight_step_impl(run_token: str) -> dict[str, Any]:
    ctx = _ACTIVE_WORKFLOW_CONTEXTS[run_token]
    if not ctx.register.reserve(
        ctx.idem_digest,
        {
            "filing_id": ctx.digest.filing_id,
            "provider": ctx.config.provider,
            "model": ctx.config.model,
        },
    ):
        raise RuntimeError(f"Concurrent idempotency collision for {ctx.idem_digest}")
    return ctx.preflight


def _run_submit_step_impl(run_token: str, pf: dict[str, Any]) -> dict[str, Any]:
    ctx = _ACTIVE_WORKFLOW_CONTEXTS[run_token]
    pydantic_ai_mod = importlib.import_module("pydantic_ai")
    agent_cls = pydantic_ai_mod.Agent
    prompted_output_cls = pydantic_ai_mod.PromptedOutput
    resolved_model = (
        ctx.model_override
        if ctx.model_override is not None
        else _build_live_pydantic_ai_model(ctx.config, api_key=ctx.api_key)
    )
    agent: Any = agent_cls(
        model=resolved_model,
        output_type=prompted_output_cls(CatalystTriageBrief),
        retries=0,
        system_prompt=build_catalyst_system_prompt(),
    )
    prompt = (
        f"Filing ID: {ctx.digest.filing_id}\n"
        f"Issuer Alias: {pf['issuer_alias']}\n"
        f"Form: {ctx.digest.form_type}\n"
        f"PIT Date: {pf['pit_date']}\n"
        f"Excerpt:\n{pf['sanitized_text']}"
    )
    result = agent.run_sync(
        prompt,
        model_settings=build_submit_model_settings(ctx.config),
    )
    brief = result.output
    if not isinstance(brief, CatalystTriageBrief):
        brief = CatalystTriageBrief.model_validate(brief)
    usage_dict = extract_usage_for_decimal_meter(result.usage, provider=ctx.config.provider)
    return {
        "brief": brief.model_dump(mode="json"),
        "usage": usage_dict,
        **extract_provider_run_facts(result),
    }


def _run_emit_step_impl(run_token: str, sub: dict[str, Any]) -> dict[str, Any]:
    ctx = _ACTIVE_WORKFLOW_CONTEXTS[run_token]
    brief = CatalystTriageBrief.model_validate(sub["brief"])
    resolved_cache_ttl: Literal["5m", "1h", "24h"] = (
        ("5m" if ctx.config.cache_instructions_ttl == "none" else ctx.config.cache_instructions_ttl)
        if ctx.config.provider == "anthropic"
        else "24h"
    )
    telemetry = compute_prompt_cache_telemetry(
        sub["usage"],
        provider=ctx.config.provider,
        model=ctx.config.model,
        is_batch=False,
        cache_ttl=resolved_cache_ttl,
        is_warmup=ctx.config.is_single_shot_cold_cache,
        daily_budget_usd=ctx.config.daily_budget_usd,
        prior_daily_spend_usd=ctx.config.prior_daily_spend_usd,
    )
    pool_balance = dict(ctx.preflight.get("pool_balance") or {})
    request_count = sub.get("request_count")
    run_context: dict[str, Any] = {
        "prefix_digest_sha256": ctx.preflight.get("prefix_digest_sha256"),
        "request_count": request_count,
        "single_shot_cache_exempt": is_single_shot_cache_exempt(request_count),
        "pool_label": pool_balance.get("pool_label"),
        "balance_source": pool_balance.get("balance_source"),
        "provider_request_id": sub.get("provider_request_id"),
        "provider_response_id": sub.get("provider_response_id"),
    }
    # The provider call is done and paid for, so nothing after this point may lose it. The
    # meter receipt goes first: the performance tick reads it. It is written for a live run or
    # when a directory is named explicitly, never for an offline run that names none.
    meter_receipt = publish_genai_meter_observation(
        telemetry,
        workload="sec_catalyst",
        observation_id=f"edgar-catalyst-{ctx.idem_digest[:40]}",
        receipt_dir=(
            resolve_genai_meter_receipt_dir(ctx.config.genai_meter_receipt_dir)
            if ctx.config.emit_live_telemetry or ctx.config.genai_meter_receipt_dir is not None
            else None
        ),
        provider_event_at_utc=sub.get("provider_event_at_utc"),
    )
    # MLflow and OTel logging can fail for reasons that have nothing to do with the call (the
    # tracking server is down). That is recorded and gives a status that is not OK; it is not
    # raised, because raising here would leave the paid call RESERVED with no receipt.
    mlflow_uri = resolve_live_mlflow_tracking_uri(ctx.config.mlflow_tracking_uri)
    try:
        obs = _emit_otel_and_mlflow(
            config=ctx.config,
            telemetry=telemetry,
            idem_digest=ctx.idem_digest,
            brief=brief,
            span_exporter=ctx.span_exporter,
            metric_reader=ctx.metric_reader,
            mlflow_logger=ctx.mlflow_logger,
            run_context=run_context,
        )
        status = "OK"
    except Exception as exc:
        obs = build_failed_telemetry_observability(exc, mlflow_tracking_uri=mlflow_uri)
        status = TELEMETRY_FAILED_STATUS
    receipt = {
        "schema_version": "tier0.edgar-catalyst-workflow.v1",
        "status": status,
        "deduplicated": False,
        "idempotency_digest_sha256": ctx.idem_digest,
        "dbos_workflow_id": ctx.idem_digest if ctx.use_dbos else None,
        "advisory_only": brief.advisory.advisory_only,
        "order_eligible": brief.advisory.order_eligible,
        "brief": brief.model_dump(mode="json"),
        "telemetry": telemetry.to_dict(),
        "observability": obs,
        **run_context,
        "pool_balance": pool_balance,
        "genai_meter_receipt": meter_receipt,
    }
    ctx.register.mark_completed(ctx.idem_digest, receipt)
    if ctx.config.out_receipt_path is not None:
        _write_atomic_readonly_json(ctx.config.out_receipt_path, receipt)
    return receipt


def _get_or_register_dbos_workflow() -> tuple[Any, Any, Callable[[str], dict[str, Any]]]:
    """Register module-level DBOS @step/@workflow once BEFORE DBOS.launch()."""
    global _DBOS_REGISTERED_WORKFLOW
    dbos_mod = importlib.import_module("dbos")
    dbos_cls = dbos_mod.DBOS
    set_wf_id = dbos_mod.SetWorkflowID
    if _DBOS_REGISTERED_WORKFLOW is None:
        preflight_step = dbos_cls.step(retries_allowed=False)(_run_preflight_step_impl)
        submit_step = dbos_cls.step(retries_allowed=False)(_run_submit_step_impl)
        emit_step = dbos_cls.step(retries_allowed=False)(_run_emit_step_impl)

        @dbos_cls.workflow()
        def _edgar_catalyst_dbos_workflow(run_token: str) -> dict[str, Any]:
            pf_out = preflight_step(run_token)
            sub_out = submit_step(run_token, pf_out)
            return emit_step(run_token, sub_out)

        _DBOS_REGISTERED_WORKFLOW = _edgar_catalyst_dbos_workflow
    return dbos_cls, set_wf_id, _DBOS_REGISTERED_WORKFLOW


def run_edgar_catalyst_workflow(
    digest: SecFilingDigest,
    config: WorkflowRunConfig,
    *,
    model_override: Any = None,
    api_key: str | None = None,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
    mlflow_logger: Callable[[dict[str, Any]], tuple[str, str]] | None = None,
    use_dbos: bool = True,
) -> dict[str, Any]:
    """Execute durable Pydantic AI 2.79.0 + DBOS 3.7.0 SEC catalyst triage workflow."""
    # Fail-closed validation BEFORE opening DBOS or touching any state.
    resolve_live_mlflow_tracking_uri(config.mlflow_tracking_uri)
    preflight = _preflight_validate(digest, config)
    idem_digest = str(preflight["idempotency_digest_sha256"])

    if config.state_dir is None:
        temp_dir_ctx: tempfile.TemporaryDirectory[str] | None = tempfile.TemporaryDirectory(
            prefix="noesis_dbos_"
        )
        state_root = Path(temp_dir_ctx.name)
    else:
        temp_dir_ctx = None
        state_root = Path(config.state_dir)
    state_root.mkdir(parents=True, exist_ok=True)
    register = IdempotencyRegister(state_root / "idempotency_register.sqlite")

    try:
        existing = register.get(idem_digest)
        if existing is not None:
            if existing["status"] == "COMPLETED":
                cached = dict(existing["receipt"])
                cached["deduplicated"] = True
                return cached
            raise RuntimeError(
                f"Idempotency reservation already active for {idem_digest}; "
                "reconcile provider history before retrying (zero double-submit policy)"
            )

        run_token = uuid.uuid4().hex
        _ACTIVE_WORKFLOW_CONTEXTS[run_token] = _WorkflowRuntimeContext(
            digest=digest,
            config=config,
            preflight=preflight,
            idem_digest=idem_digest,
            register=register,
            model_override=model_override,
            api_key=api_key,
            span_exporter=span_exporter,
            metric_reader=metric_reader,
            mlflow_logger=mlflow_logger,
            use_dbos=use_dbos,
        )
        try:
            if not use_dbos:
                pf_res = _run_preflight_step_impl(run_token)
                sub_res = _run_submit_step_impl(run_token, pf_res)
                return _run_emit_step_impl(run_token, sub_res)

            # Register module-level @DBOS.step/@DBOS.workflow BEFORE DBOS.launch().
            dbos_cls, set_wf_id, dbos_wf = _get_or_register_dbos_workflow()

            dbos_sqlite = (state_root / "dbos_edgar_catalyst.sqlite").resolve()
            dbos_cfg: Any = {
                "name": "noesis_edgar_catalyst_workflow",
                "system_database_url": f"sqlite:///{dbos_sqlite}",
            }
            with suppress(Exception):
                dbos_cls.destroy()
            dbos_cls(config=dbos_cfg)
            dbos_cls.launch()
            try:
                with set_wf_id(idem_digest):
                    return dbos_wf(run_token)
            finally:
                with suppress(Exception):
                    dbos_cls.destroy()
        finally:
            _ACTIVE_WORKFLOW_CONTEXTS.pop(run_token, None)
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


__all__ = [
    "AdvisoryDirective",
    "CatalystTriageBrief",
    "DEFAULT_EXPERIMENT_NAME",
    "DEFAULT_MLFLOW_URI",
    "DEFAULT_MODEL_ID",
    "DEFAULT_OTEL_METRICS_URL",
    "DEFAULT_OTEL_TRACES_URL",
    "DailyBudgetExceededError",
    "FRAMEWORK_LABEL",
    "IdempotencyRegister",
    "POOL_FLOOR_USD",
    "PreWallViolationError",
    "WorkflowRunConfig",
    "build_catalyst_system_prompt",
    "build_submit_model_settings",
    "compute_filing_idempotency_digest",
    "compute_workflow_prefix_digest",
    "extract_provider_run_facts",
    "extract_usage_for_decimal_meter",
    "resolve_live_mlflow_tracking_uri",
    "run_edgar_catalyst_workflow",
]
