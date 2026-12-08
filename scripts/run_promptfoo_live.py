#!/usr/bin/env python3
"""Budget-Gated Off-Hot-Path Promptfoo 0.126.0 Runner & MLflow/OTel Telemetry Emitter.

Invoked off the execution hot path:
- Enforces mandatory `--daily-budget-usd` (> 0, finite Decimal) fail-closed before any call.
- Preserves CI `--network none` offline default via `--offline` (zero paid API calls).
- Sets `PROMPTFOO_DISABLE_TELEMETRY=1` and `PROMPTFOO_DISABLE_UPDATE=1`.
- Parses exact Promptfoo pass/fail counts and token usage via `evals.decimal_meter`.
- Logs live MLflow `:5000` run (rejects `sqlite:`/`file:`) and emits real OTel `gen_ai.*`
  spans to `:4318/v1/traces` and metrics to `:4318/v1/metrics` when live telemetry is enabled.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.decimal_meter import (  # noqa: E402
    DailyBudgetExceededError,
    _assert_projected_spend_within_budget,
    _validate_required_daily_budget_usd,
    canonicalize_genai_model_label,
    compute_prompt_cache_telemetry,
)

DEFAULT_LIVE_CONFIG: Path = REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.yaml"
DEFAULT_OFFLINE_CONFIG: Path = (
    REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.offline.yaml"
)
DEFAULT_MLFLOW_URI: str = "http://127.0.0.1:5000"
DEFAULT_OTEL_TRACES_URL: str = "http://127.0.0.1:4318/v1/traces"
DEFAULT_OTEL_METRICS_URL: str = "http://127.0.0.1:4318/v1/metrics"
DEFAULT_EXPERIMENT_NAME: str = "noesis-promptfoo-live-regression"
DEFAULT_MODEL_ID: str = "claude-opus-5-5"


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


def parse_promptfoo_output(
    raw_output: Mapping[str, Any],
    *,
    provider: Literal["anthropic", "openai"] = "anthropic",
    model: str = DEFAULT_MODEL_ID,
    daily_budget_usd: Decimal,
    prior_daily_spend_usd: Decimal = Decimal("0"),
) -> dict[str, Any]:
    """Extract pass/fail counts and exact Decimal 5-category cost from Promptfoo JSON output."""
    _validate_required_daily_budget_usd(daily_budget_usd)
    results_block = raw_output.get("results") or {}
    rows = results_block.get("results") if isinstance(results_block, Mapping) else []
    if not isinstance(rows, list):
        rows = []

    passed = 0
    failed = 0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_creation_tokens = 0

    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if bool(row.get("success")):
            passed += 1
        else:
            failed += 1
        resp = row.get("response") or {}
        usage = resp.get("tokenUsage") if isinstance(resp, Mapping) else None
        if isinstance(usage, Mapping):
            input_tokens += int(usage.get("prompt") or usage.get("input_tokens") or 0)
            output_tokens += int(usage.get("completion") or usage.get("output_tokens") or 0)
            cache_read_tokens += int(
                usage.get("cached") or usage.get("cache_read_input_tokens") or 0
            )
            cache_creation_tokens += int(usage.get("cache_creation_input_tokens") or 0)

    usage_map: dict[str, Any] = (
        {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "cache_creation_input_tokens": cache_creation_tokens,
        }
        if provider == "anthropic"
        else {
            "prompt_tokens": input_tokens + cache_read_tokens,
            "completion_tokens": output_tokens,
            "prompt_tokens_details": {"cached_tokens": cache_read_tokens},
        }
    )
    telemetry = compute_prompt_cache_telemetry(
        usage_map,
        provider=provider,
        model=model,
        is_batch=False,
        cache_ttl="1h" if provider == "anthropic" else "24h",
        daily_budget_usd=daily_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
    )
    return {
        "total_cases": passed + failed,
        "passed_cases": passed,
        "failed_cases": failed,
        "pass_rate": round(passed / (passed + failed), 4) if (passed + failed) > 0 else 0.0,
        "telemetry": telemetry.to_dict(),
    }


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
) -> dict[str, Any]:
    """Emit OTel gen_ai.* span/metrics and optionally log run to live MLflow :5000."""
    resolved_uri = resolve_live_mlflow_uri(mlflow_uri)
    tel = summary.get("telemetry") or {}
    in_tok = int(tel.get("total_input_tokens") or 0)
    out_tok = int(tel.get("output_tokens") or 0)
    cost_usd = float(Decimal(str(tel.get("estimated_total_cost_usd") or "0")))
    exp_id = "offline"
    run_id = "offline"

    if emit_live:
        import mlflow

        mlflow.set_tracking_uri(resolved_uri)
        exp = mlflow.get_experiment_by_name(experiment_name)
        exp_id = (
            str(exp.experiment_id)
            if exp is not None
            else str(mlflow.create_experiment(experiment_name))
        )
        with mlflow.start_run(experiment_id=exp_id, run_name="promptfoo-live-regression") as run:
            run_id = str(run.info.run_id)
            if not run_id:
                raise ValueError("Live MLflow run_id must be non-null")
            mlflow.log_params({"provider": provider, "model": model})
            mlflow.log_metrics(
                {
                    "total_cases": float(summary["total_cases"]),
                    "passed_cases": float(summary["passed_cases"]),
                    "failed_cases": float(summary["failed_cases"]),
                    "pass_rate": float(summary["pass_rate"]),
                    "input_tokens": float(in_tok),
                    "output_tokens": float(out_tok),
                    "estimated_total_cost_usd": cost_usd,
                }
            )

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
        span.set_attribute("gen_ai.usage.input_tokens", in_tok)
        span.set_attribute("gen_ai.usage.output_tokens", out_tok)
        span.set_attribute("gen_ai.cost.usd", cost_usd)
        span.set_attribute("noesis.promptfoo.passed", int(summary["passed_cases"]))
        span.set_attribute("noesis.promptfoo.failed", int(summary["failed_cases"]))
        trace_id_hex = format(span.get_span_context().trace_id, "032x")
    tp.force_flush(5000)
    tp.shutdown()

    if emit_live:
        m_exp = OTLPMetricExporter(endpoint=otel_metrics_url, timeout=10)
        mp = MeterProvider(
            resource=resource,
            metric_readers=[PeriodicExportingMetricReader(m_exp, export_interval_millis=60000)],
        )
        meter = mp.get_meter("noesis.promptfoo_live", "1.0.0")
        tok_counter = meter.create_counter("gen_ai_client_token_usage")
        tok_counter.add(
            in_tok,
            {
                "gen_ai.system": provider,
                "gen_ai.token.type": "input",
                "gen_ai.request.model": canonical_model,
            },
        )
        tok_counter.add(
            out_tok,
            {
                "gen_ai.system": provider,
                "gen_ai.token.type": "output",
                "gen_ai.request.model": canonical_model,
            },
        )
        mp.force_flush(5000)
        mp.shutdown()

    return {
        "mlflow_tracking_uri": resolved_uri,
        "experiment_id": exp_id,
        "run_id": run_id,
        "otel_trace_id_hex": trace_id_hex,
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

    cases_path = cfg.parent / "cases.json"
    num_cases = (
        len(json.loads(cases_path.read_text(encoding="utf-8"))) if cases_path.is_file() else 10
    )
    projected = _assert_projected_spend_within_budget(
        provider=provider,
        model=model,
        estimated_input_tokens=num_cases * 400,
        max_output_tokens=num_cases * 256,
        is_batch=False,
        daily_budget_usd=resolved_budget,
    )
    out_file = (
        output_json_path
        if output_json_path is not None
        else Path(tempfile.gettempdir()) / "noesis_promptfoo_live_out.json"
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
            "cases_count": num_cases,
            "daily_budget_usd": str(resolved_budget),
            "projected_worst_case_usd": str(projected),
            "mlflow_tracking_uri": resolved_mlflow,
            "command": cmd,
        }

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0 or not out_file.is_file():
        raise RuntimeError(
            f"Promptfoo invocation failed (exit={proc.returncode}): {proc.stderr.strip()[:400]}"
        )
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    summary = parse_promptfoo_output(
        raw,
        provider=provider,
        model=model,
        daily_budget_usd=resolved_budget,
    )
    obs = emit_promptfoo_telemetry(
        summary,
        provider=provider,
        model=model,
        mlflow_uri=resolved_mlflow,
        experiment_name=experiment_name,
        otel_traces_url=otel_traces_url,
        otel_metrics_url=otel_metrics_url,
        emit_live=emit_live_telemetry and not offline,
        span_exporter=span_exporter,
    )
    return {
        "status": "OK" if summary["failed_cases"] == 0 else "REGRESSION_FAILED",
        "offline": offline,
        "config_path": str(cfg),
        "summary": summary,
        "observability": obs,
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
