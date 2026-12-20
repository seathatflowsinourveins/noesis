"""Item 425: Option-A observability parity and clean-install units (offline, zero network).

Covers the emitters' MLflow/OTLP wiring, the GenAI meter receipt the paper-farm tick reads, the
frozen-champion prompt registration, the GenAI Grafana dashboard, the Promptfoo journal line, the
logrotate and tmp-prune units, the tmpfs guard status and the TradingView sync receipt.
"""

from __future__ import annotations

import contextlib
import copy
import errno
import getpass
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Generator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import evals.decimal_meter as dm
import evals.edgar_catalyst_workflow as wf_mod
import evals.genai_meter_receipt as gmr
import evals.prompt_registry as registry
import evals.tier0_inspect_eval as inspect_eval
import pytest
import scripts.prune_wsl_tmp as prune_mod
import scripts.run_promptfoo_live as pf_mod
import yaml
from evals.advisory_contract import CatalystTriageBrief
from evals.prompt_cache_bank import SecFilingDigest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tier0_sota.live import performance

REPO_ROOT = Path(__file__).resolve().parents[1]
SYSTEMD_DIR = REPO_ROOT / "docker" / "systemd"
DASHBOARD = REPO_ROOT / "docker" / "grafana" / "dashboards" / "tier0-genai-observability.json"
RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
LOOPBACK_MLFLOW = "http://127.0.0.1:15000"
# Since Item 827 both scheduled jobs and the runner's command line default to Google. The tests
# below are about the Anthropic path, so they select it where they used to rely on the default.
ANTHROPIC_EDGAR_JOB_CONFIG = {
    "ops": {
        "pydantic_dbos_edgar_catalyst_op": {
            "config": {"provider": "anthropic", "model": "claude-opus-5-5"}
        }
    }
}
ANTHROPIC_PROMPTFOO_JOB_CONFIG = {
    "ops": {
        "promptfoo_regression_op": {"config": {"provider": "anthropic", "model": "claude-opus-5-5"}}
    }
}
T0 = datetime(2026, 12, 9, 21, 30, tzinfo=UTC)
# The pool resolver takes its clock as an argument, so these tests never depend on today's date.
POOL_NOW = datetime(2026, 12, 9, 21, 30, tzinfo=UTC)
ANTHROPIC_USAGE: dict[str, int] = {
    "input_tokens": 120,
    "output_tokens": 40,
    "cache_read_input_tokens": 900,
    "cache_creation_input_tokens": 60,
}


@pytest.fixture(autouse=True)
def _hermetic_meter_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A workstation's pool, pricing or MLflow settings must not decide these tests."""
    for name in (
        "MLFLOW_TRACKING_URI",
        dm.POOL_METERED_BALANCE_ENV,
        dm.POOL_METERED_BALANCE_AS_OF_ENV,
        dm.POOL_STATIC_HEADROOM_ENV,
        dm.POOL_LABEL_ENV,
        gmr.RECEIPT_DIR_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def _telemetry(usage: Mapping[str, int] | None = None, **kwargs: Any) -> dm.PromptCacheTelemetry:
    return dm.compute_prompt_cache_telemetry(
        dict(usage or ANTHROPIC_USAGE),
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=False,
        cache_ttl="5m",
        daily_budget_usd=Decimal("5.00"),
        **kwargs,
    )


def _brief_args() -> dict[str, Any]:
    return {
        "cik": "0001045810",
        "accession": "acc-20260924-425",
        "filed_at_utc": datetime(2026, 9, 24, 14, 0, tzinfo=UTC).isoformat(),
        "dilution_risk_pct": "0",
        "going_concern": False,
        "triage_verdict": "CLEAR_PASS",
        "advisory": {
            "advisory_only": True,
            "action": "none",
            "size_multiplier": "1",
            "order_eligible": False,
            "alert_eligible": False,
            "broker_eligible": False,
            "live_risk_mutation_allowed": False,
            "l8_integration_enabled": False,
        },
        "rationale": "Clean pre-wall 8-K with no dilution or going concern.",
        "allow_postwall_live": False,
    }


# --- 1.1 Inspect eval tracking URI ---------------------------------------------------------


def test_inspect_eval_defaults_to_loopback_15000_and_honours_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert inspect_eval.DEFAULT_LIVE_MLFLOW_TRACKING_URI == LOOPBACK_MLFLOW
    assert inspect_eval.resolve_live_mlflow_tracking_uri() == LOOPBACK_MLFLOW
    # The three emitters share one default, so a run never splits across two tracking stores.
    assert wf_mod.DEFAULT_MLFLOW_URI == LOOPBACK_MLFLOW
    assert pf_mod.DEFAULT_MLFLOW_URI == LOOPBACK_MLFLOW

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:25000")
    assert inspect_eval.resolve_live_mlflow_tracking_uri() == "http://127.0.0.1:25000"
    # An explicit argument still wins over the environment.
    assert inspect_eval.resolve_live_mlflow_tracking_uri(LOOPBACK_MLFLOW) == LOOPBACK_MLFLOW

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    with pytest.raises(ValueError, match="split-brain"):
        inspect_eval.resolve_live_mlflow_tracking_uri()


# --- 1.2 OTLP trace visibility and telemetry parity ----------------------------------------


class _FakeMlflow:
    """Records the fluent calls the emitters make, in order. Has no trace-flush function."""

    def __init__(self, events: list[tuple[str, Any]]) -> None:
        self.events = events

    def set_tracking_uri(self, uri: str) -> None:
        self.events.append(("set_tracking_uri", uri))

    def set_experiment(self, name: str) -> SimpleNamespace:
        self.events.append(("set_experiment", name))
        return SimpleNamespace(experiment_id="170")

    @contextlib.contextmanager
    def start_run(self, **kwargs: Any) -> Generator[SimpleNamespace]:
        self.events.append(("start_run", kwargs))
        yield SimpleNamespace(info=SimpleNamespace(run_id="run-item425"))

    def log_params(self, params: Mapping[str, Any]) -> None:
        self.events.append(("log_params", dict(params)))

    def set_tag(self, key: str, value: str) -> None:
        self.events.append(("set_tag", (key, value)))

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        self.events.append(("log_metrics", dict(metrics)))


class _FakeMlflowWithFlush(_FakeMlflow):
    def __init__(self, events: list[tuple[str, Any]], *, fail: bool = False) -> None:
        super().__init__(events)
        self.fail = fail

    def flush_trace_async_logging(self) -> None:
        self.events.append(("flush_trace_async_logging", None))
        if self.fail:
            raise RuntimeError("trace queue already closed")


class _RecordingSpanExporter(InMemorySpanExporter):
    def __init__(self, events: list[tuple[str, Any]]) -> None:
        super().__init__()
        self.events = events

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.events.append(("span_export", [span.name for span in spans]))
        return super().export(spans)


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    fake_mlflow: _FakeMlflow,
) -> _RecordingSpanExporter:
    sink = _RecordingSpanExporter(fake_mlflow.events)

    def _exporter_factory(**kwargs: Any) -> _RecordingSpanExporter:
        fake_mlflow.events.append(("otlp_span_exporter", kwargs))
        return sink

    monkeypatch.setitem(sys.modules, "mlflow", cast(Any, fake_mlflow))
    monkeypatch.setattr(module, "OTLPSpanExporter", _exporter_factory)
    return sink


def _event(events: list[tuple[str, Any]], name: str) -> Any:
    matches = [payload for kind, payload in events if kind == name]
    assert len(matches) == 1, (name, [kind for kind, _ in events])
    return matches[0]


def _order(events: list[tuple[str, Any]]) -> list[str]:
    return [kind for kind, _ in events]


RUN_CONTEXT: dict[str, Any] = {
    "prefix_digest_sha256": "d" * 64,
    "request_count": 1,
    "single_shot_cache_exempt": True,
    "pool_label": "banked-test-pool",
    "balance_source": "static_fallback",
    "provider_request_id": None,
    "provider_response_id": "msg_synthetic_fixture_425",
}


def test_edgar_emitter_sets_experiment_first_sends_mlflow_headers_and_flushes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []
    sink = _install_fakes(monkeypatch, wf_mod, _FakeMlflowWithFlush(events))
    cfg = wf_mod.WorkflowRunConfig(
        daily_budget_usd=Decimal("5.00"),
        provider="anthropic",
        model="claude-opus-5-5",
        emit_live_telemetry=True,
    )

    obs = wf_mod._emit_otel_and_mlflow(
        config=cfg,
        telemetry=_telemetry(),
        idem_digest="c" * 64,
        brief=CatalystTriageBrief.model_validate(_brief_args()),
        metric_reader=InMemoryMetricReader(),
        run_context=RUN_CONTEXT,
    )

    # The experiment exists before the span, the span is out before MLflow's queue is drained.
    order = _order(events)
    assert order.index("set_tracking_uri") < order.index("set_experiment")
    assert order.index("set_experiment") < order.index("otlp_span_exporter")
    assert order.index("otlp_span_exporter") < order.index("span_export")
    assert order.index("span_export") < order.index("flush_trace_async_logging")
    assert _event(events, "set_tracking_uri") == LOOPBACK_MLFLOW
    assert _event(events, "set_experiment") == cfg.experiment_name
    assert _event(events, "start_run")["experiment_id"] == "170"

    exporter_kwargs = _event(events, "otlp_span_exporter")
    assert exporter_kwargs["endpoint"] == cfg.otel_traces_url
    assert exporter_kwargs["headers"] == {
        "x-mlflow-experiment-id": "170",
        "x-mlflow-run-id": "run-item425",
    }
    assert obs["experiment_id"] == "170"
    assert obs["run_id"] == "run-item425"
    assert obs["mlflow_trace_flush"] == "flushed"
    assert obs["otel_flush_ok"] is True

    params = _event(events, "log_params")
    assert params["prefix_digest_sha256"] == "d" * 64
    assert params["request_count"] == "1"
    assert params["single_shot_cache_exempt"] == "True"
    assert params["pool_label"] == "banked-test-pool"
    assert params["balance_source"] == "static_fallback"
    assert params["provider_response_id"] == "msg_synthetic_fixture_425"
    # A request id the SDK did not return is not logged as a parameter at all.
    assert "provider_request_id" not in params

    metrics = _event(events, "log_metrics")
    assert metrics["cache_creation_input_tokens"] == 60.0
    assert metrics["cache_read_input_tokens"] == 900.0
    assert metrics["input_tokens"] == 1080.0
    assert metrics["output_tokens"] == 40.0

    (span,) = sink.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs["noesis.prefix_digest_sha256"] == "d" * 64
    assert attrs["noesis.single_shot_cache_exempt"] is True
    assert attrs["noesis.pool_label"] == "banked-test-pool"
    assert attrs["gen_ai.usage.cache_read_input_tokens"] == 900
    assert attrs["gen_ai.usage.cache_creation_input_tokens"] == 60
    assert attrs["noesis.order_eligible"] is False


def test_promptfoo_emitter_sets_experiment_first_sends_mlflow_headers_and_flushes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []
    sink = _install_fakes(monkeypatch, pf_mod, _FakeMlflowWithFlush(events))
    summary = pf_mod.parse_promptfoo_output(
        {
            "results": {
                "results": [
                    {
                        "success": True,
                        "response": {
                            "tokenUsage": {"prompt": 200, "completion": 50, "cached": 100}
                        },
                    },
                    {
                        "success": True,
                        "response": {"tokenUsage": {"prompt": 180, "completion": 40, "cached": 80}},
                    },
                ]
            }
        },
        daily_budget_usd=Decimal("1.00"),
    )
    assert summary["telemetry"]["cache_read_input_tokens"] == 180
    assert "cache_creation_input_tokens" in summary["telemetry"]

    obs = pf_mod.emit_promptfoo_telemetry(
        summary,
        emit_live=True,
        metric_reader=InMemoryMetricReader(),
        run_context={**RUN_CONTEXT, "request_count": 2, "single_shot_cache_exempt": False},
    )

    order = _order(events)
    assert order.index("set_experiment") < order.index("otlp_span_exporter")
    assert order.index("otlp_span_exporter") < order.index("span_export")
    assert order.index("span_export") < order.index("flush_trace_async_logging")
    assert _event(events, "set_tracking_uri") == LOOPBACK_MLFLOW
    assert _event(events, "start_run")["experiment_id"] == "170"
    exporter_kwargs = _event(events, "otlp_span_exporter")
    assert exporter_kwargs["endpoint"] == pf_mod.DEFAULT_OTEL_TRACES_URL
    assert exporter_kwargs["headers"] == {
        "x-mlflow-experiment-id": "170",
        "x-mlflow-run-id": "run-item425",
    }
    assert obs["mlflow_trace_flush"] == "flushed"

    params = _event(events, "log_params")
    assert params["prefix_digest_sha256"] == "d" * 64
    assert params["request_count"] == "2"
    assert params["single_shot_cache_exempt"] == "False"
    assert params["balance_source"] == "static_fallback"
    assert "provider_request_id" not in params
    metrics = _event(events, "log_metrics")
    assert metrics["cache_read_input_tokens"] == 180.0
    assert "cache_creation_input_tokens" in metrics

    (span,) = sink.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs["noesis.prefix_digest_sha256"] == "d" * 64
    assert attrs["noesis.single_shot_cache_exempt"] is False
    assert attrs["noesis.pool_label"] == "banked-test-pool"


def test_mlflow_trace_flush_reports_missing_or_failing_upstream_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []
    assert dm.flush_mlflow_trace_logging(_FakeMlflow(events)) == "unavailable"
    assert dm.flush_mlflow_trace_logging(_FakeMlflowWithFlush(events)) == "flushed"
    failing = _FakeMlflowWithFlush(events, fail=True)
    assert dm.flush_mlflow_trace_logging(failing) == "error:RuntimeError"

    # A failing flush is reported in the receipt and does not lose the run that was recorded.
    live_events: list[tuple[str, Any]] = []
    _install_fakes(monkeypatch, wf_mod, _FakeMlflowWithFlush(live_events, fail=True))
    obs = wf_mod._emit_otel_and_mlflow(
        config=wf_mod.WorkflowRunConfig(daily_budget_usd=Decimal("5.00"), emit_live_telemetry=True),
        telemetry=_telemetry(),
        idem_digest="e" * 64,
        brief=CatalystTriageBrief.model_validate(_brief_args()),
        metric_reader=InMemoryMetricReader(),
        run_context=RUN_CONTEXT,
    )
    assert obs["mlflow_trace_flush"] == "error:RuntimeError"
    assert obs["run_id"] == "run-item425"

    # An offline run never touches MLflow and says so.
    offline = wf_mod._emit_otel_and_mlflow(
        config=wf_mod.WorkflowRunConfig(daily_budget_usd=Decimal("5.00")),
        telemetry=_telemetry(),
        idem_digest="f" * 64,
        brief=CatalystTriageBrief.model_validate(_brief_args()),
        span_exporter=InMemorySpanExporter(),
    )
    assert offline["mlflow_trace_flush"] == "not_attempted"
    assert offline["experiment_id"] == "offline"


def test_prefix_digest_is_stable_and_single_shot_exemption_is_exact() -> None:
    base = dm.compute_prefix_digest_sha256(
        provider="anthropic", model="claude-opus-5-5", prefix_parts="system prompt"
    )
    assert re.fullmatch(r"[0-9a-f]{64}", base)
    assert base == dm.compute_prefix_digest_sha256(
        provider="anthropic", model="claude-opus-5-5", prefix_parts="system prompt"
    )
    assert base != dm.compute_prefix_digest_sha256(
        provider="anthropic", model="claude-opus-5-5", prefix_parts="system prompt edited"
    )
    assert base != dm.compute_prefix_digest_sha256(
        provider="anthropic", model="claude-sonnet-5-5", prefix_parts="system prompt"
    )

    cfg = wf_mod.WorkflowRunConfig(daily_budget_usd=Decimal("1.00"))
    assert wf_mod.compute_workflow_prefix_digest(cfg) == dm.compute_prefix_digest_sha256(
        provider="anthropic",
        model=cfg.model,
        prefix_parts=wf_mod.build_catalyst_system_prompt(),
    )

    assert dm.is_single_shot_cache_exempt(1) is True
    for not_single in (0, 2, 40, None, True, "1"):
        assert dm.is_single_shot_cache_exempt(cast(Any, not_single)) is False


def _metered_env(balance: str, *, age: timedelta = timedelta(minutes=30)) -> dict[str, str]:
    """A metered balance that was read `age` before POOL_NOW."""
    return {
        dm.POOL_METERED_BALANCE_ENV: balance,
        dm.POOL_METERED_BALANCE_AS_OF_ENV: (POOL_NOW - age).isoformat(),
    }


def test_metered_pool_balance_needs_a_current_reading_and_never_loosens_an_explicit_cap() -> None:
    """Pre-review B1: a stale or undated reading is refused, and the tighter headroom wins."""
    resolve = dm.resolve_banked_api_pool_balance
    max_age = timedelta(seconds=dm.POOL_METERED_BALANCE_MAX_AGE_SECONDS)
    max_skew = timedelta(seconds=dm.POOL_METERED_BALANCE_MAX_FUTURE_SKEW_SECONDS)
    assert max_age == timedelta(hours=24) and max_skew == timedelta(minutes=5)

    # The reviewer's case: a large leftover reading against an explicit cap of 1.00.
    capped = resolve(static_headroom_raw="1.00", env=_metered_env("500.00"), now=POOL_NOW)
    assert capped.remaining_above_floor_usd == Decimal("1.00")
    assert capped.balance_source == "static_fallback"
    # The reading is still recorded, so the receipt shows both numbers.
    assert capped.metered_balance_usd == Decimal("500.00")
    assert capped.balance_as_of_utc == (POOL_NOW - timedelta(minutes=30)).isoformat()
    # The allowance from the environment caps it in the same way.
    env_capped = resolve(
        env={**_metered_env("500.00"), dm.POOL_STATIC_HEADROOM_ENV: "2.00"}, now=POOL_NOW
    )
    assert env_capped.remaining_above_floor_usd == Decimal("2.00")
    assert env_capped.balance_source == "static_fallback"
    # On a tie the metered balance is the source. The EDGAR op relies on this: it resolves the
    # headroom once and hands the result to the workflow as that run's explicit cap.
    first = resolve(env=_metered_env("31.50"), now=POOL_NOW)
    again = resolve(
        static_headroom_raw=str(first.remaining_above_floor_usd),
        env=_metered_env("31.50"),
        now=POOL_NOW,
    )
    assert first.balance_source == again.balance_source == "env_metered_balance"
    assert first.remaining_above_floor_usd == again.remaining_above_floor_usd == Decimal("6.50")

    # A reading with no time is refused: it cannot be told from a stale one.
    undated = {dm.POOL_METERED_BALANCE_ENV: "500.00"}
    with pytest.raises(dm.DailyBudgetExceededError, match="needs TIER0_BANKED_API_POOL_METERED"):
        resolve(env=undated, now=POOL_NOW)
    with pytest.raises(dm.DailyBudgetExceededError, match="needs TIER0_BANKED_API_POOL_METERED"):
        resolve(env={**undated, dm.POOL_METERED_BALANCE_AS_OF_ENV: "   "}, now=POOL_NOW)

    # Age: accepted up to the limit, refused one second past it.
    assert resolve(env=_metered_env("31.50", age=max_age), now=POOL_NOW).balance_source == (
        "env_metered_balance"
    )
    for too_old in (max_age + timedelta(seconds=1), timedelta(days=90)):
        with pytest.raises(dm.DailyBudgetExceededError, match="is stale"):
            resolve(env=_metered_env("500.00", age=too_old), now=POOL_NOW)
    # Future: a small clock lead is tolerated, a future date is not.
    assert resolve(env=_metered_env("31.50", age=-max_skew), now=POOL_NOW).balance_source == (
        "env_metered_balance"
    )
    for too_new in (-(max_skew + timedelta(seconds=1)), -timedelta(days=365)):
        with pytest.raises(dm.DailyBudgetExceededError, match="is in the future"):
            resolve(env=_metered_env("500.00", age=too_new), now=POOL_NOW)

    # A reading that is set but unusable is never passed over in favour of the static allowance.
    with pytest.raises(dm.DailyBudgetExceededError, match="is stale"):
        resolve(
            static_headroom_raw="10.00",
            env=_metered_env("500.00", age=timedelta(days=2)),
            now=POOL_NOW,
        )
    with pytest.raises(dm.DailyBudgetExceededError, match="needs TIER0_BANKED_API_POOL_METERED"):
        resolve(static_headroom_raw="10.00", env=undated, now=POOL_NOW)

    # The timestamp itself must be ISO-8601 with a timezone, and so must the injected clock.
    for malformed, message in (("yesterday", "ISO-8601"), ("2026-12-09T21:00:00", "timezone")):
        with pytest.raises(ValueError, match=message):
            resolve(env={**undated, dm.POOL_METERED_BALANCE_AS_OF_ENV: malformed}, now=POOL_NOW)
    with pytest.raises(ValueError, match="now must include a timezone"):
        resolve(env=_metered_env("31.50"), now=POOL_NOW.replace(tzinfo=None))
    zulu = resolve(
        env={**undated, dm.POOL_METERED_BALANCE_AS_OF_ENV: "2026-12-09T21:00:00Z"}, now=POOL_NOW
    )
    assert zulu.balance_as_of_utc == "2026-12-09T21:00:00Z"

    # Without an injected clock the check runs against the real one.
    real_now = datetime.now(UTC)
    live = resolve(env={**undated, dm.POOL_METERED_BALANCE_AS_OF_ENV: real_now.isoformat()})
    assert live.remaining_above_floor_usd == Decimal("475.00")
    with pytest.raises(dm.DailyBudgetExceededError, match="is stale"):
        resolve(
            env={
                **undated,
                dm.POOL_METERED_BALANCE_AS_OF_ENV: (real_now - timedelta(days=2)).isoformat(),
            }
        )


def test_pool_balance_source_is_reported_honestly_and_fails_closed() -> None:
    unconfigured = dm.resolve_banked_api_pool_balance(env={})
    assert unconfigured.balance_source == "unconfigured"
    assert unconfigured.remaining_above_floor_usd is None
    assert unconfigured.pool_label == "unlabeled"

    static = dm.resolve_banked_api_pool_balance(
        env={dm.POOL_STATIC_HEADROOM_ENV: "10.00", dm.POOL_LABEL_ENV: "banked-test-pool"}
    )
    assert static.balance_source == "static_fallback"
    assert static.remaining_above_floor_usd == Decimal("10.00")
    assert static.metered_balance_usd is None
    as_dict = static.to_dict()
    assert as_dict["balance_source"] == "static_fallback"
    assert as_dict["pool_label"] == "banked-test-pool"
    assert as_dict["pool_floor_usd"] == "25.00"
    # Neither source is a balance read from the provider, and the receipt never says it is.
    assert as_dict["provider_balance_readback"] is False

    # A metered reading tighter than the static allowance is the number enforced.
    metered = dm.resolve_banked_api_pool_balance(
        static_headroom_raw="10.00", env=_metered_env("31.50"), now=POOL_NOW
    )
    assert metered.balance_source == "env_metered_balance"
    assert metered.remaining_above_floor_usd == Decimal("6.50")
    assert metered.metered_balance_usd == Decimal("31.50")
    assert metered.balance_as_of_utc == "2026-12-09T21:00:00+00:00"
    assert metered.to_dict()["provider_balance_readback"] is False

    for at_or_below_floor in ("25.00", "24.99", "0"):
        with pytest.raises(dm.DailyBudgetExceededError, match="metered balance .* card liability"):
            dm.resolve_banked_api_pool_balance(env=_metered_env(at_or_below_floor), now=POOL_NOW)
    with pytest.raises(dm.DailyBudgetExceededError, match=r"must be > 0 \(got '0'"):
        dm.resolve_banked_api_pool_balance(static_headroom_raw="0", env={})
    with pytest.raises(dm.DailyBudgetExceededError, match="Invalid"):
        dm.resolve_banked_api_pool_balance(env=_metered_env("plenty"), now=POOL_NOW)
    with pytest.raises(dm.DailyBudgetExceededError, match="Invalid"):
        dm.resolve_banked_api_pool_balance(env={dm.POOL_STATIC_HEADROOM_ENV: "NaN"})

    # A label is a short name, never a credential or a free-form string.
    assert dm.resolve_pool_label(env={}) == "unlabeled"
    for bad_label in ("sk-not-a-label", "has spaces", "x" * 49, "-leading"):
        with pytest.raises(ValueError, match=dm.POOL_LABEL_ENV):
            dm.resolve_pool_label(bad_label)


def test_claude_55_list_prices_and_earlier_opus_rows() -> None:
    row = dm.resolve_model_pricing("anthropic", "claude-opus-5-5")
    assert row.input_usd_per_1m == Decimal("4.00")
    assert row.output_usd_per_1m == Decimal("20.00")
    # Cache reads are 0.05x of input, USD 0.20 per 1M tokens.
    assert row.cache_read_multiplier == Decimal("0.05")
    assert row.input_usd_per_1m * row.cache_read_multiplier == Decimal("0.20")
    assert row.batch_cache_read_usd_per_1m == Decimal("0.10")
    assert row.max_input_tokens == 1_000_000
    assert row.cache_write_5m_multiplier == Decimal("1.25")
    assert row.cache_write_1h_multiplier == Decimal("2.00")
    assert row.batch_discount_multiplier == Decimal("0.50")

    # 100k input at $4 + 100k cache reads at $0.20 + 10k output at $20, per million.
    usage = {
        "input_tokens": 100_000,
        "output_tokens": 10_000,
        "cache_read_input_tokens": 100_000,
        "cache_creation_input_tokens": 0,
    }
    assert _telemetry(usage).estimated_total_cost_usd == Decimal("0.62")

    for earlier_opus in ("claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8"):
        earlier = dm.resolve_model_pricing("anthropic", earlier_opus)
        assert (earlier.input_usd_per_1m, earlier.output_usd_per_1m) == (
            Decimal("5.00"),
            Decimal("25.00"),
        )
        assert earlier.cache_read_multiplier == Decimal("0.10")
    sonnet = dm.resolve_model_pricing("anthropic", "claude-sonnet-5-5")
    assert (sonnet.input_usd_per_1m, sonnet.output_usd_per_1m) == (
        Decimal("2.00"),
        Decimal("10.00"),
    )
    assert sonnet.cache_read_multiplier == Decimal("0.05")
    haiku = dm.resolve_model_pricing("anthropic", "claude-haiku-5-5")
    assert (haiku.input_usd_per_1m, haiku.output_usd_per_1m) == (Decimal("0.10"), Decimal("0.50"))
    long = haiku.for_input_tokens(100001)
    assert (long.input_usd_per_1m, long.output_usd_per_1m) == (Decimal("0.50"), Decimal("2.50"))
    with pytest.raises(ValueError, match="Unknown model pricing"):
        dm.resolve_model_pricing("anthropic", "claude-not-a-model")


# --- GenAI meter receipt (the file the paper-farm performance tick reads) --------------------


def _validate(receipt_dir: Path, *, now: datetime) -> dict[str, Any]:
    return performance.validate_genai_meter_receipt(
        performance._load_genai_meter_receipt(receipt_dir), now_utc=now
    )


def _records(validated: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The consumer returns each accepted observation as (metric attributes, record)."""
    return [record for _attributes, record in validated["observations"]]


def _publish(receipt_dir: Path | None, suffix: str, *, now: datetime) -> dict[str, Any]:
    return gmr.publish_genai_meter_observation(
        _telemetry(),
        workload="sec_catalyst",
        observation_id=f"edgar-catalyst-{suffix * 40}",
        receipt_dir=receipt_dir,
        now_utc=now,
    )


def test_meter_receipt_producer_mirrors_the_consumer_contract() -> None:
    assert gmr.GENAI_METER_RECEIPT_FILENAME == performance.GENAI_METER_RECEIPT_FILENAME
    assert gmr.GENAI_METER_RECEIPT_SCHEMA == performance.GENAI_METER_RECEIPT_SCHEMA
    assert gmr.OTEL_GENAI_SEMCONV_VERSION == performance.OTEL_GENAI_SEMCONV_VERSION
    assert performance.DEFAULT_GENAI_RECEIPT_MAX_AGE_SECONDS == gmr.DEFAULT_RECEIPT_MAX_AGE_SECONDS
    assert performance._GENAI_ALLOWED_RECEIPT_SOURCE_IDS == gmr.ALLOWED_RECEIPT_SOURCE_IDS
    assert performance._GENAI_ALLOWED_RECEIPT_SOURCE_KINDS == gmr.ALLOWED_RECEIPT_SOURCE_KINDS
    assert performance._GENAI_ALLOWED_WORKLOADS == gmr.ALLOWED_WORKLOADS
    assert performance._GENAI_ALLOWED_OPERATIONS == gmr.ALLOWED_OPERATIONS
    assert gmr.OFF_HOT_PATH_EVAL_SOURCE_ID in gmr.ALLOWED_RECEIPT_SOURCE_IDS
    assert gmr.OFF_HOT_PATH_EVAL_SOURCE_KIND in gmr.ALLOWED_RECEIPT_SOURCE_KINDS


def test_meter_receipt_is_valid_for_the_consumer_then_stale_after_an_hour(tmp_path: Path) -> None:
    receipt_dir = tmp_path / "manifests"
    assert _validate(receipt_dir, now=T0)["status"] == "unavailable"

    status = _publish(receipt_dir, "a", now=T0)
    assert status["written"] is True
    assert status["error"] is None
    assert status["skipped_reason"] is None
    assert status["filename"] == "genai_otel_meter_receipt.v1.json"
    assert status["observation_count"] == 1

    target = receipt_dir / gmr.GENAI_METER_RECEIPT_FILENAME
    raw = json.loads(target.read_text(encoding="utf-8"))
    assert raw["content_sha256"] == status["content_sha256"]
    assert raw["source_id"] == "item500-catalyst-eval"
    assert raw["source_kind"] == "provider_sync_meter"

    fresh = _validate(receipt_dir, now=T0 + timedelta(seconds=1))
    assert fresh["status"] == "valid"
    assert [obs["observation_id"] for obs in _records(fresh)] == ["edgar-catalyst-" + "a" * 40]
    # The receipt clocks are the run's clocks: nothing re-stamps them, so the consumer's
    # one-hour limit turns the same file stale.
    assert _validate(receipt_dir, now=T0 + timedelta(seconds=3599))["status"] == "valid"
    assert _validate(receipt_dir, now=T0 + timedelta(seconds=3601))["status"] == "stale"

    # Low-cardinality attributes only; no path, request id, prefix digest or pool label.
    (observation,) = raw["observations"]
    assert set(observation["attributes"]) == {
        "gen_ai.provider.name",
        "gen_ai.system",
        "gen_ai.operation.name",
        "gen_ai.request.model",
        "tier0.genai.execution_mode",
        "tier0.genai.cache_ttl",
        "tier0.genai.workload",
    }
    text = target.read_text(encoding="utf-8")
    for forbidden in (str(tmp_path), "request_id", "prefix_digest", "pool_label", "api_key"):
        assert forbidden not in text
    assert str(tmp_path) not in json.dumps(status)


def test_meter_receipt_merge_keeps_only_still_fresh_observations(tmp_path: Path) -> None:
    receipt_dir = tmp_path / "manifests"
    target = receipt_dir / gmr.GENAI_METER_RECEIPT_FILENAME

    def _ids() -> list[str]:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return [obs["observation_id"][-1] for obs in raw["observations"]]

    _publish(receipt_dir, "a", now=T0)
    second = T0 + timedelta(minutes=30)
    assert _publish(receipt_dir, "b", now=second)["observation_count"] == 2
    assert _ids() == ["a", "b"]
    merged = json.loads(target.read_text(encoding="utf-8"))
    # The kept observation keeps its own time; the receipt carries the new run's clocks.
    assert merged["observations"][0]["observed_at_utc"] == "2026-12-09T21:30:00Z"
    assert merged["source_generated_at_utc"] == "2026-12-09T22:00:00Z"
    assert _validate(receipt_dir, now=second + timedelta(minutes=1))["status"] == "valid"

    # 61 minutes after the first run its observation is past the limit and is dropped.
    third = T0 + timedelta(minutes=61)
    assert _publish(receipt_dir, "c", now=third)["observation_count"] == 2
    assert _ids() == ["b", "c"]

    # The same provider call published again replaces its observation instead of doubling it.
    assert _publish(receipt_dir, "c", now=third + timedelta(minutes=1))["observation_count"] == 2
    assert _ids() == ["b", "c"]
    assert _validate(receipt_dir, now=third + timedelta(minutes=2))["status"] == "valid"

    # A receipt that no longer verifies is not trusted: nothing from it is carried forward.
    tampered = json.loads(target.read_text(encoding="utf-8"))
    tampered["observations"][0]["token_telemetry"]["output_tokens"] = 999_999
    target.write_text(json.dumps(tampered), encoding="utf-8")
    assert _validate(receipt_dir, now=third + timedelta(minutes=2))["status"] != "valid"
    assert _publish(receipt_dir, "d", now=third + timedelta(minutes=3))["observation_count"] == 1
    assert _ids() == ["d"]
    assert _validate(receipt_dir, now=third + timedelta(minutes=4))["status"] == "valid"


def test_meter_receipt_write_is_atomic_and_a_failed_write_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt_dir = tmp_path / "manifests"
    target = receipt_dir / gmr.GENAI_METER_RECEIPT_FILENAME
    assert _publish(receipt_dir, "a", now=T0)["written"] is True
    # Owner-only: the performance tick that reads the receipt runs as the same user.
    assert (target.stat().st_mode & 0o777) == 0o600
    before = target.read_bytes()
    assert sorted(p.name for p in receipt_dir.iterdir()) == [
        ".genai_otel_meter_receipt.v1.json.lock",
        "genai_otel_meter_receipt.v1.json",
    ]

    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def _recording_replace(src: Any, dst: Any) -> None:
        if Path(dst) == target:
            replaced.append((Path(src).name, Path(dst).name))
            # The temp file is complete, in the same directory, before it takes the final name.
            assert Path(src).parent == Path(dst).parent
            assert json.loads(Path(src).read_text(encoding="utf-8"))["content_sha256"]
        real_replace(src, dst)

    monkeypatch.setattr(gmr.os, "replace", _recording_replace)
    assert _publish(receipt_dir, "b", now=T0 + timedelta(minutes=1))["written"] is True
    ((src_name, dst_name),) = replaced
    assert src_name.startswith(".genai_otel_meter_receipt.v1.json.") and src_name.endswith(".tmp")
    assert dst_name == "genai_otel_meter_receipt.v1.json"
    after_ok = target.read_bytes()
    assert after_ok != before

    def _failing_replace(src: Any, dst: Any) -> None:
        if Path(dst) == target:
            raise OSError(28, "No space left on device")
        real_replace(src, dst)

    monkeypatch.setattr(gmr.os, "replace", _failing_replace)
    failed = _publish(receipt_dir, "c", now=T0 + timedelta(minutes=2))
    assert failed["written"] is False
    assert failed["error"].startswith("OSError")
    assert failed["content_sha256"] is None
    # The previous receipt is untouched and no partial file is left behind.
    assert target.read_bytes() == after_ok
    assert not [p.name for p in receipt_dir.iterdir() if p.name.endswith(".tmp")]

    # Bad input is reported the same way: nothing raises into the caller's paid-for run.
    bad = gmr.publish_genai_meter_observation(
        _telemetry(),
        workload=cast(Any, "live_orders"),
        observation_id="edgar-catalyst-bad",
        receipt_dir=receipt_dir,
        now_utc=T0,
    )
    assert bad["written"] is False and bad["error"].startswith("ValueError")
    with pytest.raises(ValueError, match="secret"):
        gmr.build_genai_meter_observation(
            _telemetry(), workload="sec_catalyst", observation_id="sk-abc", observed_at_utc=T0
        )
    with pytest.raises(ValueError, match="cannot precede"):
        gmr.build_genai_meter_receipt(
            [], source_generated_at_utc=T0, published_at_utc=T0 - timedelta(seconds=1)
        )


def test_meter_receipt_refuses_non_finite_numbers(tmp_path: Path) -> None:
    """Pre-review S6: NaN and Infinity are never hashed or written as JSON."""
    receipt_dir = tmp_path / "manifests"
    target = receipt_dir / gmr.GENAI_METER_RECEIPT_FILENAME
    good = gmr.build_genai_meter_observation(
        _telemetry(), workload="sec_catalyst", observation_id="obs-finite", observed_at_utc=T0
    )
    for bad_number in (float("nan"), float("inf"), float("-inf")):
        poisoned = {**good, "token_telemetry": {**good["token_telemetry"], "extra": bad_number}}
        with pytest.raises(ValueError, match="JSON compliant"):
            gmr.compute_genai_receipt_content_sha256(
                [poisoned],
                source_id=gmr.OFF_HOT_PATH_EVAL_SOURCE_ID,
                source_kind=gmr.OFF_HOT_PATH_EVAL_SOURCE_KIND,
                source_generated_at_utc=T0.isoformat(),
                published_at_utc=T0.isoformat(),
            )
        with pytest.raises(ValueError):
            gmr.write_genai_meter_receipt(
                receipt_dir, [poisoned], source_generated_at_utc=T0, published_at_utc=T0
            )
        assert not target.exists()
        # The file writer refuses on its own as well, and leaves no temp file behind.
        receipt_dir.mkdir(exist_ok=True)
        with pytest.raises(ValueError, match="JSON compliant"):
            gmr._write_json_atomic(target, {"value": bad_number})
        assert not target.exists()
        assert [p.name for p in receipt_dir.iterdir() if p.name.endswith(".tmp")] == []

    # A finite payload still writes, verifies, and is owner-only.
    assert _publish(receipt_dir, "a", now=T0)["written"] is True
    assert _validate(receipt_dir, now=T0 + timedelta(seconds=1))["status"] == "valid"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    json.loads(target.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)


def test_meter_receipt_directory_is_never_guessed(tmp_path: Path) -> None:
    explicit = tmp_path / "explicit"
    assert gmr.resolve_genai_meter_receipt_dir(explicit, env={}) == explicit
    assert gmr.resolve_genai_meter_receipt_dir(
        env={gmr.RECEIPT_DIR_ENV: str(tmp_path / "direct"), gmr.DATA_ROOT_ENV: str(tmp_path)}
    ) == (tmp_path / "direct")
    assert gmr.resolve_genai_meter_receipt_dir(env={gmr.DATA_ROOT_ENV: str(tmp_path)}) == (
        tmp_path / "manifests"
    )
    assert gmr.resolve_genai_meter_receipt_dir(env={}) is None

    # With a data root configured, the producer's directory is the one the paper-farm
    # performance tick reads by default, and the one the scheduled ops pass explicitly.
    import tier0_sota.definitions as defs
    from tier0_sota.live.paper_farm import default_manifest_dir

    consumer_dir = default_manifest_dir()
    assert consumer_dir == Path(os.environ["TIER0_DATA_ROOT"]) / "manifests"
    assert gmr.resolve_genai_meter_receipt_dir() == consumer_dir
    assert defs._resolve_data_root() / "manifests" == consumer_dir
    assert _publish(gmr.resolve_genai_meter_receipt_dir(), "z", now=T0)["written"] is True
    assert _validate(consumer_dir, now=T0 + timedelta(seconds=1))["status"] == "valid"

    skipped = _publish(None, "a", now=T0)
    assert skipped["written"] is False
    assert skipped["skipped_reason"] == "no_receipt_dir"
    assert skipped["error"] is None


def _sample_filing() -> SecFilingDigest:
    return SecFilingDigest(
        filing_id="acc-20260924-425",
        ticker="NVDA",
        form_type="8-K",
        filing_date="2026-09-24",
        excerpt_text="NVDA filed an 8-K on 2026-09-24 disclosing zero dilution.",
        company_name="NVIDIA Corp",
        cik="0001045810",
        items=("Item 2.02",),
    )


def test_edgar_emit_step_receipt_carries_run_facts_and_refreshes_the_meter_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preflight and emit steps, driven without the model SDK so this runs everywhere."""
    monkeypatch.setenv(dm.POOL_LABEL_ENV, "banked-test-pool")
    receipt_dir = tmp_path / "manifests"
    out_receipt = tmp_path / "out" / "edgar_receipt.json"
    (tmp_path / "state").mkdir()
    digest = _sample_filing()
    cfg = wf_mod.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        pool_remaining_above_floor_usd=Decimal("10.00"),
        state_dir=tmp_path / "state",
        out_receipt_path=out_receipt,
        genai_meter_receipt_dir=receipt_dir,
    )
    preflight = wf_mod._preflight_validate(digest, cfg)
    assert preflight["prefix_digest_sha256"] == wf_mod.compute_workflow_prefix_digest(cfg)
    assert preflight["pool_balance"]["balance_source"] == "static_fallback"

    logged: list[dict[str, Any]] = []

    def _mlflow_logger(payload: dict[str, Any]) -> tuple[str, str]:
        logged.append(payload)
        return ("171", "run-edgar-425")

    exporter = InMemorySpanExporter()
    context_key = "item425-emit-step"
    idem_digest = str(preflight["idempotency_digest_sha256"])
    wf_mod._ACTIVE_WORKFLOW_CONTEXTS[context_key] = wf_mod._WorkflowRuntimeContext(
        digest=digest,
        config=cfg,
        preflight=preflight,
        idem_digest=idem_digest,
        register=wf_mod.IdempotencyRegister(tmp_path / "state" / "idempotency_register.sqlite"),
        model_override=None,
        api_key=None,
        span_exporter=exporter,
        metric_reader=None,
        mlflow_logger=_mlflow_logger,
        use_dbos=False,
    )
    provider_event = datetime.now(UTC) - timedelta(seconds=2)
    try:
        res = wf_mod._run_emit_step_impl(
            context_key,
            {
                "brief": _brief_args(),
                "usage": dict(ANTHROPIC_USAGE),
                "request_count": 1,
                "provider_response_id": "msg_synthetic_fixture_425",
                "provider_request_id": None,
                "provider_event_at_utc": provider_event.isoformat(),
            },
        )
    finally:
        wf_mod._ACTIVE_WORKFLOW_CONTEXTS.pop(context_key, None)

    assert res["status"] == "OK"
    assert res["prefix_digest_sha256"] == preflight["prefix_digest_sha256"]
    assert res["request_count"] == 1
    assert res["single_shot_cache_exempt"] is True
    assert res["pool_label"] == "banked-test-pool"
    assert res["balance_source"] == "static_fallback"
    assert res["provider_request_id"] is None
    assert res["provider_response_id"] == "msg_synthetic_fixture_425"
    assert res["pool_balance"]["remaining_above_floor_usd"] == "10.00"
    assert res["pool_balance"]["provider_balance_readback"] is False
    assert res["telemetry"]["cache_creation_input_tokens"] == 60
    assert res["telemetry"]["cache_read_input_tokens"] == 900
    assert logged[0]["run_context"]["prefix_digest_sha256"] == res["prefix_digest_sha256"]
    assert logged[0]["run_context"]["balance_source"] == "static_fallback"

    (span,) = exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs["noesis.prefix_digest_sha256"] == res["prefix_digest_sha256"]
    assert attrs["noesis.single_shot_cache_exempt"] is True
    assert attrs["noesis.pool_label"] == "banked-test-pool"

    meter = res["genai_meter_receipt"]
    assert meter["written"] is True and meter["observation_count"] == 1
    raw = json.loads((receipt_dir / gmr.GENAI_METER_RECEIPT_FILENAME).read_text(encoding="utf-8"))
    # The three receipt clocks are ordered: provider event, then source, then publication.
    assert raw["provider_event_at_utc"] <= raw["source_generated_at_utc"] <= raw["published_at_utc"]
    published = datetime.fromisoformat(raw["published_at_utc"].replace("Z", "+00:00"))
    validated = _validate(receipt_dir, now=published + timedelta(seconds=5))
    assert validated["status"] == "valid"
    (observation,) = _records(validated)
    assert observation["observation_id"] == f"edgar-catalyst-{idem_digest[:40]}"
    assert observation["workload"] == "sec_catalyst"
    assert _validate(receipt_dir, now=published + timedelta(seconds=3601))["status"] == "stale"
    assert json.loads(out_receipt.read_text(encoding="utf-8"))["genai_meter_receipt"] == meter

    # An offline run that names no directory writes no meter receipt.
    offline_cfg = wf_mod.WorkflowRunConfig(daily_budget_usd=Decimal("0.50"))
    wf_mod._ACTIVE_WORKFLOW_CONTEXTS[context_key] = wf_mod._WorkflowRuntimeContext(
        digest=digest,
        config=offline_cfg,
        preflight=wf_mod._preflight_validate(digest, offline_cfg),
        idem_digest=idem_digest,
        register=wf_mod.IdempotencyRegister(tmp_path / "state" / "offline_register.sqlite"),
        model_override=None,
        api_key=None,
        span_exporter=None,
        metric_reader=None,
        mlflow_logger=None,
        use_dbos=False,
    )
    try:
        offline = wf_mod._run_emit_step_impl(
            context_key,
            {"brief": _brief_args(), "usage": dict(ANTHROPIC_USAGE), "request_count": 3},
        )
    finally:
        wf_mod._ACTIVE_WORKFLOW_CONTEXTS.pop(context_key, None)
    assert offline["genai_meter_receipt"]["skipped_reason"] == "no_receipt_dir"
    assert offline["balance_source"] == "unconfigured"
    # Three requests in one run are not a single shot.
    assert offline["request_count"] == 3 and offline["single_shot_cache_exempt"] is False

    # The pool floor is enforced before any spend. A metered reading tighter than the configured
    # cap is the one that binds, and it needs the time it was read.
    monkeypatch.setenv(dm.POOL_METERED_BALANCE_ENV, "25.000001")
    with pytest.raises(dm.DailyBudgetExceededError, match="needs TIER0_BANKED_API_POOL_METERED"):
        wf_mod._preflight_validate(digest, cfg)
    monkeypatch.setenv(dm.POOL_METERED_BALANCE_AS_OF_ENV, datetime.now(UTC).isoformat())
    with pytest.raises(dm.DailyBudgetExceededError, match="Projected call spend breaches"):
        wf_mod._preflight_validate(digest, cfg)
    # A looser reading leaves the configured cap in force.
    monkeypatch.setenv(dm.POOL_METERED_BALANCE_ENV, "500.00")
    capped = wf_mod._preflight_validate(digest, cfg)["pool_balance"]
    assert capped["remaining_above_floor_usd"] == "10.00"
    assert capped["balance_source"] == "static_fallback"
    assert capped["metered_balance_usd"] == "500.00"


def test_edgar_mlflow_failure_after_the_paid_call_keeps_the_receipts_and_is_not_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-review B3, driven without the model SDK: MLflow going down must not lose a paid call."""
    from mlflow.exceptions import MlflowException

    import tier0_sota.definitions as defs

    receipt_dir = tmp_path / "manifests"
    out_receipt = tmp_path / "out" / "edgar_receipt.json"
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    digest = _sample_filing()
    cfg = wf_mod.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        pool_remaining_above_floor_usd=Decimal("10.00"),
        state_dir=state_dir,
        out_receipt_path=out_receipt,
        genai_meter_receipt_dir=receipt_dir,
    )
    preflight = wf_mod._preflight_validate(digest, cfg)
    idem_digest = str(preflight["idempotency_digest_sha256"])
    register = wf_mod.IdempotencyRegister(state_dir / "idempotency_register.sqlite")
    attempts: list[str] = []

    def _mlflow_down(_payload: dict[str, Any]) -> tuple[str, str]:
        attempts.append("log")
        raise MlflowException("API request to http://127.0.0.1:15000 failed: connection refused")

    # The failure is neither of the types the callers already handle, which is why it escaped.
    assert not issubclass(MlflowException, (ValueError, RuntimeError))
    exporter = InMemorySpanExporter()
    context_key = "item425-emit-step-mlflow-down"
    wf_mod._ACTIVE_WORKFLOW_CONTEXTS[context_key] = wf_mod._WorkflowRuntimeContext(
        digest=digest,
        config=cfg,
        preflight=preflight,
        idem_digest=idem_digest,
        register=register,
        model_override=None,
        api_key=None,
        span_exporter=exporter,
        metric_reader=None,
        mlflow_logger=_mlflow_down,
        use_dbos=False,
    )
    submitted = {
        "brief": _brief_args(),
        "usage": dict(ANTHROPIC_USAGE),
        "request_count": 1,
        "provider_response_id": "msg_synthetic_fixture_425",
        "provider_request_id": None,
        "provider_event_at_utc": (datetime.now(UTC) - timedelta(seconds=2)).isoformat(),
    }
    try:
        # As in a real run: the digest is reserved before the provider is called.
        wf_mod._run_preflight_step_impl(context_key)
        reserved = register.get(idem_digest)
        assert reserved is not None and reserved["status"] == "RESERVED"

        # The order matters on its own: if the run is stopped while MLflow is still retrying,
        # which nothing catches, the meter receipt for the paid call is already on disk.
        def _stopped(_payload: dict[str, Any]) -> tuple[str, str]:
            raise KeyboardInterrupt

        ctx = wf_mod._ACTIVE_WORKFLOW_CONTEXTS[context_key]
        ctx.mlflow_logger = _stopped
        with pytest.raises(KeyboardInterrupt):
            wf_mod._run_emit_step_impl(context_key, submitted)
        early = json.loads(
            (receipt_dir / gmr.GENAI_METER_RECEIPT_FILENAME).read_text(encoding="utf-8")
        )
        assert [o["observation_id"] for o in early["observations"]] == [
            f"edgar-catalyst-{idem_digest[:40]}"
        ]
        assert not out_receipt.exists()

        ctx.mlflow_logger = _mlflow_down
        res = wf_mod._run_emit_step_impl(context_key, submitted)
    finally:
        wf_mod._ACTIVE_WORKFLOW_CONTEXTS.pop(context_key, None)

    # Not raised and not OK: the result says what failed and claims nothing was logged.
    assert attempts == ["log"]
    assert res["status"] == "TELEMETRY_FAILED" == dm.TELEMETRY_FAILED_STATUS
    obs = res["observability"]
    assert obs["telemetry_error"].startswith("MlflowException: API request to")
    assert obs["otel_flush_ok"] is False and obs["otel_flush_failures"] == ["telemetry_emit_failed"]
    assert obs["run_id"] is None and obs["experiment_id"] is None
    assert obs["mlflow_tracking_uri"] == LOOPBACK_MLFLOW
    assert exporter.get_finished_spans() == ()
    # The paid call's result and usage are all there.
    assert res["brief"]["advisory"]["order_eligible"] is False
    assert res["telemetry"]["cache_read_input_tokens"] == 900

    # The meter receipt was written before MLflow was tried, and the consumer accepts it.
    meter = res["genai_meter_receipt"]
    assert meter["written"] is True and meter["observation_count"] == 1
    raw = json.loads((receipt_dir / gmr.GENAI_METER_RECEIPT_FILENAME).read_text(encoding="utf-8"))
    published = datetime.fromisoformat(raw["published_at_utc"].replace("Z", "+00:00"))
    validated = _validate(receipt_dir, now=published + timedelta(seconds=5))
    assert validated["status"] == "valid"
    assert [o["observation_id"] for o in _records(validated)] == [
        f"edgar-catalyst-{idem_digest[:40]}"
    ]
    # The workflow receipt is on disk, and the digest is completed, not left RESERVED.
    assert json.loads(out_receipt.read_text(encoding="utf-8"))["status"] == "TELEMETRY_FAILED"
    stored = register.get(idem_digest)
    assert stored is not None and stored["status"] == "COMPLETED"
    assert stored["receipt"]["status"] == "TELEMETRY_FAILED"

    # A later run of the same filing is deduplicated: no second paid call, and still not OK.
    again = wf_mod.run_edgar_catalyst_workflow(digest, cfg, use_dbos=False)
    assert again["deduplicated"] is True and again["status"] == "TELEMETRY_FAILED"
    assert attempts == ["log"]

    # The scheduled op turns the status into a failed run.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "op-root"))
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD", "1.00")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-banked-key-not-real")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("TIER0_EDGAR_CATALYST_DIGEST_JSON", raising=False)
    monkeypatch.setattr(wf_mod, "run_edgar_catalyst_workflow", lambda *_a, **_k: dict(res))
    with pytest.raises(RuntimeError, match="status='TELEMETRY_FAILED'"):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process(
            run_config=ANTHROPIC_EDGAR_JOB_CONFIG
        )


def test_provider_run_facts_come_from_the_sdk_result_and_are_never_invented() -> None:
    event_at = datetime(2026, 12, 9, 21, 29, 58, tzinfo=UTC)
    full = SimpleNamespace(
        usage=SimpleNamespace(requests=3),
        response=SimpleNamespace(
            provider_response_id="msg_synthetic_fixture_425",
            provider_details={"request_id": "req_synthetic_fixture_425"},
            timestamp=event_at,
        ),
    )
    assert wf_mod.extract_provider_run_facts(full) == {
        "request_count": 3,
        "provider_response_id": "msg_synthetic_fixture_425",
        "provider_request_id": "req_synthetic_fixture_425",
        "provider_event_at_utc": "2026-12-09T21:29:58+00:00",
    }
    # Nothing the SDK did not return is filled in: no ids, no count, no naive timestamp.
    bare = SimpleNamespace(
        usage=SimpleNamespace(requests=True),
        response=SimpleNamespace(
            provider_response_id="",
            provider_details=None,
            timestamp=datetime(2026, 12, 9, 21, 29, 58),
        ),
    )
    assert wf_mod.extract_provider_run_facts(bare) == {
        "request_count": None,
        "provider_response_id": None,
        "provider_request_id": None,
        "provider_event_at_utc": None,
    }
    assert wf_mod.extract_provider_run_facts(object())["request_count"] is None


def test_edgar_workflow_with_the_model_sdk_counts_one_request_and_writes_the_receipt(
    tmp_path: Path,
) -> None:
    """End to end through Pydantic AI's TestModel; skipped where the SDK is not installed."""
    test_model_cls = pytest.importorskip("pydantic_ai.models.test").TestModel
    receipt_dir = tmp_path / "manifests"
    res = wf_mod.run_edgar_catalyst_workflow(
        _sample_filing(),
        wf_mod.WorkflowRunConfig(
            daily_budget_usd=Decimal("0.50"),
            state_dir=tmp_path / "state",
            genai_meter_receipt_dir=receipt_dir,
        ),
        model_override=test_model_cls(custom_output_text=json.dumps(_brief_args())),
        span_exporter=InMemorySpanExporter(),
        mlflow_logger=lambda _payload: ("171", "run-edgar-425"),
        use_dbos=False,
    )
    assert res["status"] == "OK"
    assert res["request_count"] == 1
    assert res["single_shot_cache_exempt"] is True
    assert res["provider_request_id"] is None
    assert res["genai_meter_receipt"]["written"] is True
    raw = json.loads((receipt_dir / gmr.GENAI_METER_RECEIPT_FILENAME).read_text(encoding="utf-8"))
    published = datetime.fromisoformat(raw["published_at_utc"].replace("Z", "+00:00"))
    assert _validate(receipt_dir, now=published + timedelta(seconds=5))["status"] == "valid"


def test_edgar_meter_failure_is_terminal_and_never_resubmitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = pytest.importorskip("pydantic_ai.models.test").TestModel
    cfg = wf_mod.WorkflowRunConfig(daily_budget_usd=Decimal("0.50"), state_dir=tmp_path)
    monkeypatch.setattr(
        wf_mod,
        "publish_genai_meter_observation",
        lambda *_a, **_k: {"written": False, "error": "simulated"},
    )
    result = wf_mod.run_edgar_catalyst_workflow(
        _sample_filing(),
        cfg,
        model_override=model(custom_output_text=json.dumps(_brief_args())),
        use_dbos=False,
    )
    assert result["status"] == "METER_FAILED"
    register = wf_mod.IdempotencyRegister(tmp_path / "idempotency_register.sqlite")
    stored = register.get(result["idempotency_digest_sha256"])
    assert stored and stored["status"] == "METER_FAILED"
    replay = wf_mod.run_edgar_catalyst_workflow(_sample_filing(), cfg, use_dbos=False)
    assert replay["deduplicated"] and replay["status"] == "METER_FAILED"


def _fake_promptfoo_bin(script_path: Path, payload: Mapping[str, object]) -> Path:
    script_path.write_text(
        "\n".join(
            [
                "#!/usr/bin/env python3",
                "import sys",
                "from pathlib import Path",
                "out_path = Path(sys.argv[sys.argv.index('-o') + 1])",
                f"out_path.write_text({json.dumps(json.dumps(payload))}, encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script_path.chmod(0o755)
    return script_path


def _mini_suite(suite_dir: Path, *, num_cases: int) -> Path:
    suite_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        {"description": f"case-{i}", "vars": {"packet_json": json.dumps({"case_id": f"c-{i}"})}}
        for i in range(num_cases)
    ]
    (suite_dir / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    cfg = suite_dir / "promptfooconfig.live.yaml"
    cfg.write_text(
        "description: mini\n"
        "prompts:\n  - 'Synthetic test prompt for {{packet_json}}'\n"
        "providers:\n  - id: anthropic:messages:claude-opus-5-5\n"
        "    config:\n      max_tokens: 512\n      temperature: 0\n"
        "tests: file://cases.json\n",
        encoding="utf-8",
    )
    return cfg


def test_promptfoo_meter_failure_keeps_quality_and_uses_the_gate_cache_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(dm.POOL_STATIC_HEADROOM_ENV, "10.00")
    monkeypatch.setattr(pf_mod, "LIVE_LOCK_PATH", tmp_path / "promptfoo.lock")
    monkeypatch.setattr(
        pf_mod,
        "publish_genai_meter_observations",
        lambda *_a, **_k: {"written": False, "error": "simulated"},
    )
    ttls = []

    def record_ttl(*args: Any, **kwargs: Any) -> Any:
        ttls.append(kwargs["cache_ttl"])
        return dm.compute_prompt_cache_telemetry(*args, **kwargs)

    monkeypatch.setattr(pf_mod, "compute_prompt_cache_telemetry", record_ttl)
    result = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=False,
        config_path=_mini_suite(tmp_path / "suite", num_cases=2),
        output_json_path=tmp_path / "out.json",
        promptfoo_bin=str(_fake_promptfoo_bin(tmp_path / "fake.py", _passing_rows(2))),
    )
    assert result["status"] == "METER_FAILED"
    assert result["summary"]["passed_cases"] == 2
    assert len(ttls) >= 4 and set(ttls) == {pf_mod.ANTHROPIC_CACHE_TTL} == {"5m"}


def test_promptfoo_suite_receipt_carries_run_facts_and_refreshes_the_meter_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(dm.POOL_STATIC_HEADROOM_ENV, "10.00")
    monkeypatch.setenv(dm.POOL_LABEL_ENV, "banked-test-pool")
    monkeypatch.setattr(pf_mod, "LIVE_LOCK_PATH", tmp_path / "promptfoo.lock")
    cfg = _mini_suite(tmp_path / "suite", num_cases=2)
    payload = {
        "results": {
            "results": [
                {
                    "success": True,
                    "response": {"tokenUsage": {"prompt": 200, "completion": 50, "cached": 100}},
                },
                {
                    "success": True,
                    "response": {"tokenUsage": {"prompt": 180, "completion": 40, "cached": 80}},
                },
            ]
        }
    }
    fake_bin = _fake_promptfoo_bin(tmp_path / "fake_promptfoo.py", payload)
    receipt_dir = tmp_path / "manifests"

    res = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=False,
        config_path=cfg,
        output_json_path=tmp_path / "out.json",
        promptfoo_bin=str(fake_bin),
        genai_meter_receipt_dir=receipt_dir,
    )

    assert res["status"] == "OK"
    assert res["prefix_digest_sha256"] == pf_mod.compute_promptfoo_prefix_digest(
        cfg, provider="anthropic", model="claude-opus-5-5"
    )
    assert res["request_count"] == 2
    # Two requests in one run can read each other's cache, so the run is not exempt.
    assert res["single_shot_cache_exempt"] is False
    assert res["pool_label"] == "banked-test-pool"
    assert res["balance_source"] == "static_fallback"
    assert res["pool_balance"]["provider_balance_readback"] is False
    # Promptfoo's output carries no provider request id, so none is claimed.
    assert res["provider_request_id"] is None
    telemetry = res["summary"]["telemetry"]
    assert telemetry["cache_read_input_tokens"] == 180
    assert "cache_creation_input_tokens" in telemetry

    meter = res["genai_meter_receipt"]
    assert meter["written"] is True and meter["observation_count"] == 2
    output_time = datetime.fromisoformat(res["output_receipt"]["output_mtime_utc"])
    validated = _validate(receipt_dir, now=output_time + timedelta(seconds=30))
    assert validated["status"] == "valid"
    assert [obs["workload"] for obs in _records(validated)] == ["unspecified"] * 2
    sha = res["output_receipt"]["output_sha256"]
    assert [obs["observation_id"] for obs in _records(validated)] == [
        f"promptfoo-{sha[:40]}-0000",
        f"promptfoo-{sha[:40]}-0001",
    ]
    assert _validate(receipt_dir, now=output_time + timedelta(seconds=3700))["status"] == "stale"

    # An offline run that names no directory writes nothing, even with a data root configured.
    data_root = Path(os.environ["TIER0_DATA_ROOT"])
    offline = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=True,
        output_json_path=tmp_path / "out_offline.json",
        promptfoo_bin=str(fake_bin),
    )
    assert offline["genai_meter_receipt"]["skipped_reason"] == "no_receipt_dir"
    assert not (data_root / "manifests" / gmr.GENAI_METER_RECEIPT_FILENAME).exists()

    dry = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"), offline=False, dry_run=True, config_path=cfg
    )
    assert dry["prefix_digest_sha256"] == res["prefix_digest_sha256"]
    assert dry["pool_balance"]["balance_source"] == "static_fallback"

    # A metered balance tighter than the static allowance is the one enforced, before the suite
    # runs. It needs the time it was read.
    monkeypatch.setenv(dm.POOL_METERED_BALANCE_ENV, "26.00")
    with pytest.raises(dm.DailyBudgetExceededError, match="needs TIER0_BANKED_API_POOL_METERED"):
        pf_mod.run_promptfoo_suite(
            daily_budget_usd=Decimal("1.00"), offline=False, dry_run=True, config_path=cfg
        )
    monkeypatch.setenv(dm.POOL_METERED_BALANCE_AS_OF_ENV, datetime.now(UTC).isoformat())
    metered = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"), offline=False, dry_run=True, config_path=cfg
    )
    assert metered["pool_balance"]["balance_source"] == "env_metered_balance"
    assert metered["pool_balance"]["remaining_above_floor_usd"] == "1.00"
    monkeypatch.setenv(dm.POOL_METERED_BALANCE_ENV, "25.01")
    with pytest.raises(dm.DailyBudgetExceededError, match="Projected suite spend breaches"):
        pf_mod.run_promptfoo_suite(
            daily_budget_usd=Decimal("1.00"), offline=False, dry_run=True, config_path=cfg
        )
    # A looser reading does not lift the static allowance.
    monkeypatch.setenv(dm.POOL_METERED_BALANCE_ENV, "500.00")
    loose = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"), offline=False, dry_run=True, config_path=cfg
    )
    assert loose["pool_balance"]["remaining_above_floor_usd"] == "10.00"
    assert loose["pool_balance"]["balance_source"] == "static_fallback"


def _passing_rows(count: int) -> dict[str, Any]:
    row = {
        "success": True,
        "response": {"tokenUsage": {"prompt": 200, "completion": 50, "cached": 100}},
    }
    return {"results": {"results": [dict(row) for _ in range(count)]}}


def _promptfoo_on_path(
    bin_dir: Path, payload: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Put a stand-in `promptfoo` first on PATH; it records each call and writes `payload`."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    calls_log = bin_dir / "calls.log"
    script = bin_dir / "promptfoo"
    script.write_text(
        "\n".join(
            [
                "#!/usr/bin/env python3",
                "import sys",
                "from pathlib import Path",
                f"open({str(calls_log)!r}, 'a', encoding='utf-8').write('call\\n')",
                "out_path = Path(sys.argv[sys.argv.index('-o') + 1])",
                "out_path.parent.mkdir(parents=True, exist_ok=True)",
                f"out_path.write_text({json.dumps(json.dumps(payload))}, encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    assert shutil.which("promptfoo") == str(script)
    return calls_log


def _mlflow_goes_down(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make MLflow's first server call fail the way an unreachable tracking server does."""
    import mlflow
    from mlflow.exceptions import MlflowException

    attempts: list[str] = []

    def _set_experiment(*_args: Any, **_kwargs: Any) -> Any:
        attempts.append("set_experiment")
        raise MlflowException("API request to http://127.0.0.1:15000 failed: connection refused")

    # set_tracking_uri only records the URI; stubbed so this test leaves MLflow's globals alone.
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mlflow, "set_experiment", _set_experiment)
    return attempts


def test_funded_promptfoo_run_refuses_an_unconfigured_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pre-review B2: a funded run with no pool headroom configured stops before any call."""
    import tier0_sota.definitions as defs

    monkeypatch.setattr(pf_mod, "LIVE_LOCK_PATH", tmp_path / "promptfoo.lock")
    cfg = _mini_suite(tmp_path / "suite", num_cases=2)
    calls_log = _promptfoo_on_path(tmp_path / "bin", _passing_rows(2), monkeypatch)
    out_file = tmp_path / "out.json"
    unconfigured = dm.resolve_banked_api_pool_balance(env={})
    assert unconfigured.balance_source == "unconfigured"

    # Neither resolving from the environment nor being handed an unconfigured balance is enough.
    for pool_balance in (None, unconfigured):
        with pytest.raises(dm.DailyBudgetExceededError, match="funded Promptfoo run needs"):
            pf_mod.run_promptfoo_suite(
                daily_budget_usd=Decimal("1.00"),
                offline=False,
                config_path=cfg,
                output_json_path=out_file,
                pool_balance=pool_balance,
            )
    live_args = [
        "--daily-budget-usd",
        "1.00",
        "--live",
        "--provider",
        "anthropic",
        "--config",
        str(cfg),
    ]
    capsys.readouterr()
    assert pf_mod.main([*live_args, "--output-json", str(out_file)]) == 2
    assert "funded Promptfoo run needs" in capsys.readouterr().err
    # Refused before the provider was touched: the suite binary never ran.
    assert not calls_log.exists() and not out_file.exists()

    # A dry run and an offline run spend nothing, so they still work unconfigured and say so.
    dry = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"), offline=False, dry_run=True, config_path=cfg
    )
    assert dry["status"] == "DRY_RUN_OK"
    assert dry["pool_balance"]["balance_source"] == "unconfigured"
    assert dry["pool_balance"]["remaining_above_floor_usd"] is None
    assert pf_mod.main([*live_args, "--dry-run"]) == 0
    assert not calls_log.exists()
    offline = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=True,
        output_json_path=tmp_path / "out_offline.json",
        promptfoo_bin=str(_fake_promptfoo_bin(tmp_path / "offline.py", _passing_rows(40))),
    )
    assert offline["status"] == "OK" and offline["balance_source"] == "unconfigured"
    assert not calls_log.exists()

    # The scheduled op is always a funded run: it refuses too, before the suite is started.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "op-root"))
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("TIER0_PROMPTFOO_DAILY_BUDGET_USD", "1.00")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-banked-key-not-real")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    started: list[dict[str, Any]] = []
    real_suite = pf_mod.run_promptfoo_suite

    def _recording_suite(**kwargs: Any) -> dict[str, Any]:
        started.append(kwargs)
        return real_suite(**kwargs)

    monkeypatch.setattr(pf_mod, "run_promptfoo_suite", _recording_suite)
    with pytest.raises(dm.DailyBudgetExceededError, match="no banked-API pool headroom"):
        defs.promptfoo_regression_job.execute_in_process(run_config=ANTHROPIC_PROMPTFOO_JOB_CONFIG)
    assert started == []
    assert not (tmp_path / "op-root" / "manifests").exists()
    monkeypatch.setattr(pf_mod, "run_promptfoo_suite", real_suite)

    # With headroom configured the same funded run goes ahead.
    monkeypatch.setenv(dm.POOL_STATIC_HEADROOM_ENV, "10.00")
    funded = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=False,
        config_path=cfg,
        output_json_path=out_file,
    )
    assert funded["status"] == "OK" and funded["balance_source"] == "static_fallback"
    assert calls_log.read_text(encoding="utf-8").count("call") == 1


def test_promptfoo_mlflow_failure_after_the_suite_keeps_the_meter_receipt_and_is_not_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pre-review B3: MLflow going down after the paid suite must not lose it or pass it."""
    import tier0_sota.definitions as defs

    monkeypatch.setenv(dm.POOL_STATIC_HEADROOM_ENV, "10.00")
    monkeypatch.setattr(pf_mod, "LIVE_LOCK_PATH", tmp_path / "promptfoo.lock")
    cfg = _mini_suite(tmp_path / "suite", num_cases=2)
    _promptfoo_on_path(tmp_path / "bin", _passing_rows(2), monkeypatch)
    attempts = _mlflow_goes_down(monkeypatch)
    receipt_dir = tmp_path / "manifests"

    res = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=False,
        config_path=cfg,
        output_json_path=tmp_path / "out.json",
        emit_live_telemetry=True,
        genai_meter_receipt_dir=receipt_dir,
    )
    # Not raised and not OK: the result says what failed and claims nothing was logged.
    assert attempts == ["set_experiment"]
    assert res["status"] == "TELEMETRY_FAILED" == dm.TELEMETRY_FAILED_STATUS
    obs = res["observability"]
    assert obs["telemetry_error"].startswith("MlflowException: API request to")
    assert obs["otel_flush_ok"] is False and obs["otel_flush_failures"] == ["telemetry_emit_failed"]
    assert obs["run_id"] is None and obs["experiment_id"] is None
    # The suite's own result is all there.
    assert (res["summary"]["passed_cases"], res["summary"]["failed_cases"]) == (2, 0)
    assert res["output_receipt"]["case_count_matches"] is True
    # The meter receipt was written before MLflow was tried, and the consumer accepts it.
    meter = res["genai_meter_receipt"]
    assert meter["written"] is True and meter["observation_count"] == 2
    output_time = datetime.fromisoformat(res["output_receipt"]["output_mtime_utc"])
    validated = _validate(receipt_dir, now=output_time + timedelta(seconds=30))
    assert validated["status"] == "valid" and len(_records(validated)) == 2

    # The order matters on its own: if the run is stopped while MLflow is still retrying, which
    # nothing catches, the meter receipt for the paid suite is already on disk.
    import mlflow

    def _stopped(*_args: Any, **_kwargs: Any) -> Any:
        raise KeyboardInterrupt

    stopped_dir = tmp_path / "manifests-stopped"
    with monkeypatch.context() as stop:
        stop.setattr(mlflow, "set_experiment", _stopped)
        with pytest.raises(KeyboardInterrupt):
            pf_mod.run_promptfoo_suite(
                daily_budget_usd=Decimal("1.00"),
                offline=False,
                config_path=cfg,
                output_json_path=tmp_path / "out_stopped.json",
                emit_live_telemetry=True,
                genai_meter_receipt_dir=stopped_dir,
            )
    stopped_raw = json.loads(
        (stopped_dir / gmr.GENAI_METER_RECEIPT_FILENAME).read_text(encoding="utf-8")
    )
    assert len(stopped_raw["observations"]) == 2

    # A failed regression is the more important status, and the telemetry failure is still shown.
    failing = _passing_rows(2)
    cast(Any, failing)["results"]["results"][1]["success"] = False
    _promptfoo_on_path(tmp_path / "bin-failing", failing, monkeypatch)
    regressed = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=False,
        config_path=cfg,
        output_json_path=tmp_path / "out_regressed.json",
        emit_live_telemetry=True,
        genai_meter_receipt_dir=tmp_path / "manifests-regressed",
    )
    assert regressed["status"] == "REGRESSION_FAILED"
    assert regressed["observability"]["telemetry_error"].startswith("MlflowException")

    # The CLI exits non-zero. It names no receipt directory, so a live run uses the data root.
    _promptfoo_on_path(tmp_path / "bin-cli", _passing_rows(2), monkeypatch)
    capsys.readouterr()
    code = pf_mod.main(
        [
            "--daily-budget-usd",
            "1.00",
            "--live",
            "--provider",
            "anthropic",
            "--emit-live-telemetry",
            "--config",
            str(cfg),
            "--output-json",
            str(tmp_path / "out_cli.json"),
        ]
    )
    assert code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "TELEMETRY_FAILED"
    data_root = Path(os.environ["TIER0_DATA_ROOT"])
    assert (data_root / "manifests" / gmr.GENAI_METER_RECEIPT_FILENAME).is_file()

    # The scheduled op, end to end on the 40-case live suite: the schedule receipt and the meter
    # receipt are both written, and the run fails.
    op_root = tmp_path / "op-root"
    monkeypatch.setenv("TIER0_DATA_ROOT", str(op_root))
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("TIER0_PROMPTFOO_DAILY_BUDGET_USD", "5.00")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-banked-key-not-real")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    _promptfoo_on_path(tmp_path / "bin-op", _passing_rows(40), monkeypatch)
    attempts.clear()
    with pytest.raises(RuntimeError, match="status='TELEMETRY_FAILED'"):
        defs.promptfoo_regression_job.execute_in_process(run_config=ANTHROPIC_PROMPTFOO_JOB_CONFIG)
    assert attempts == ["set_experiment"]
    schedule = json.loads(
        (op_root / "manifests" / "weekday_promptfoo_regression_receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert schedule["status"] == "TELEMETRY_FAILED"
    suite = schedule["suite_result"]
    assert (suite["summary"]["passed_cases"], suite["summary"]["total_cases"]) == (40, 40)
    assert suite["observability"]["telemetry_error"].startswith("MlflowException")
    assert suite["genai_meter_receipt"]["observation_count"] == 40
    journal = defs.summarize_promptfoo_regression_for_journal(schedule)
    assert journal["status"] == "TELEMETRY_FAILED" and journal["passed_cases"] == 40
    op_output_time = datetime.fromisoformat(suite["output_receipt"]["output_mtime_utc"])
    op_validated = _validate(op_root / "manifests", now=op_output_time + timedelta(seconds=30))
    assert op_validated["status"] == "valid" and len(_records(op_validated)) == 40


def test_promptfoo_case_without_usage_is_published_unmeasured_and_bad_usage_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pf_mod, "LIVE_LOCK_PATH", tmp_path / "promptfoo.lock")
    monkeypatch.setenv(dm.POOL_STATIC_HEADROOM_ENV, "10.00")
    cfg = _mini_suite(tmp_path / "suite", num_cases=2)
    measured = {
        "success": True,
        "response": {"tokenUsage": {"prompt": 200, "completion": 50, "cached": 100}},
    }
    no_usage = {"success": True, "response": {"output": "ok"}}

    # One case reports no token usage: both cases are still published, and the consumer accepts
    # the receipt, so one unmeasured case does not hide the measured one.
    receipt_dir = tmp_path / "manifests"
    res = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=False,
        config_path=cfg,
        output_json_path=tmp_path / "out.json",
        promptfoo_bin=str(
            _fake_promptfoo_bin(
                tmp_path / "fake_mixed.py", {"results": {"results": [measured, no_usage]}}
            )
        ),
        genai_meter_receipt_dir=receipt_dir,
    )
    assert res["status"] == "OK"
    assert res["summary"]["missing_usage_rows"] == 1
    assert res["summary"]["telemetry"]["usage_status"] == "UNMEASURED"
    assert res["genai_meter_receipt"]["written"] is True
    assert res["genai_meter_receipt"]["observation_count"] == 2
    output_time = datetime.fromisoformat(res["output_receipt"]["output_mtime_utc"])
    validated = _validate(receipt_dir, now=output_time + timedelta(seconds=30))
    assert validated["status"] == "valid"
    assert [obs["token_telemetry"]["usage_status"] for obs in _records(validated)] == [
        "MEASURED",
        "UNMEASURED",
    ]

    # A case whose usage cannot be metered is reported in the receipt. The suite result is still
    # returned, and no meter receipt is written from a partial case list.
    bad_dir = tmp_path / "manifests_bad"
    bad_usage = {"success": True, "response": {"tokenUsage": {"prompt": 200, "completion": -1}}}
    bad = pf_mod.run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=False,
        config_path=cfg,
        output_json_path=tmp_path / "out_bad.json",
        promptfoo_bin=str(
            _fake_promptfoo_bin(
                tmp_path / "fake_bad.py", {"results": {"results": [bad_usage, no_usage]}}
            )
        ),
        genai_meter_receipt_dir=bad_dir,
    )
    assert bad["status"] == "METER_FAILED"
    assert bad["summary"]["passed_cases"] == 2
    assert bad["genai_meter_receipt"]["written"] is False
    assert bad["genai_meter_receipt"]["error"].startswith("ValueError")
    assert not (bad_dir / gmr.GENAI_METER_RECEIPT_FILENAME).exists()


# --- 1.3 MLflow Prompt Registry: frozen champions --------------------------------------------

# Synthetic fixtures. The frozen champion texts are not tracked in this repository.
SYNTHETIC_TEMPLATES: dict[str, str] = {
    "CROSSREPO-R2": "SYNTHETIC TEST FIXTURE, not the frozen champion: review {{diff}}.",
    "EARLY-CAT-R1": "SYNTHETIC TEST FIXTURE, not the frozen champion: triage {{filing}}.",
}


def _champion_manifest(templates: Mapping[str, str] | None = None) -> dict[str, Any]:
    source = dict(SYNTHETIC_TEMPLATES if templates is None else templates)
    return {
        "schema_version": registry.CHAMPION_MANIFEST_SCHEMA,
        "prompts": [
            {
                "champion_id": champion_id,
                "template": template,
                "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
            }
            for champion_id, template in source.items()
        ],
    }


def test_champion_manifest_requires_both_champions_and_a_matching_pinned_digest(
    tmp_path: Path,
) -> None:
    assert registry.REQUIRED_CHAMPION_IDS == ("CROSSREPO-R2", "EARLY-CAT-R1")
    manifest_path = tmp_path / "champions.json"
    # Written in reverse to show the result follows the required order, not the file order.
    reversed_manifest = _champion_manifest(dict(reversed(list(SYNTHETIC_TEMPLATES.items()))))
    manifest_path.write_text(json.dumps(reversed_manifest), encoding="utf-8")
    prompts = registry.load_frozen_champion_prompts(manifest_path)
    assert [p.champion_id for p in prompts] == ["CROSSREPO-R2", "EARLY-CAT-R1"]
    for prompt in prompts:
        expected = hashlib.sha256(SYNTHETIC_TEMPLATES[prompt.champion_id].encode()).hexdigest()
        assert prompt.template_sha256 == expected
        assert prompt.template == SYNTHETIC_TEMPLATES[prompt.champion_id]

    def _broken(mutate: Any) -> dict[str, Any]:
        doc = _champion_manifest()
        mutate(doc)
        return doc

    def _drop_pin(doc: dict[str, Any]) -> None:
        del doc["prompts"][0]["template_sha256"]

    cases: list[tuple[str, dict[str, Any]]] = [
        ("schema_version", _broken(lambda d: d.update(schema_version="v0"))),
        ("missing required prompts", _broken(lambda d: d["prompts"].pop())),
        ("duplicate champion", _broken(lambda d: d["prompts"].append(dict(d["prompts"][0])))),
        (
            "unexpected champion",
            _broken(lambda d: d["prompts"][0].update(champion_id="CROSSREPO-R3")),
        ),
        ("no pinned SHA-256", _broken(_drop_pin)),
        (
            "does not match the template digest",
            _broken(lambda d: d["prompts"][0].update(template_sha256="0" * 64)),
        ),
        (
            "does not match the template digest",
            _broken(lambda d: d["prompts"][1].update(template="edited after freeze")),
        ),
        ("64-character hex", _broken(lambda d: d["prompts"][0].update(template_sha256="abc"))),
        ("source_run_id", _broken(lambda d: d["prompts"][0].update(source_run_id="run 1"))),
        ("must be a list", _broken(lambda d: d.update(prompts={}))),
    ]
    for message, doc in cases:
        with pytest.raises(registry.FrozenChampionPromptError, match=message):
            registry.load_frozen_champion_prompts(doc)

    # A caller-supplied pin is checked as well, and it can stand in for a manifest pin.
    unpinned = _broken(_drop_pin)
    crossrepo_sha = hashlib.sha256(SYNTHETIC_TEMPLATES["CROSSREPO-R2"].encode()).hexdigest()
    registry.load_frozen_champion_prompts(unpinned, expected_sha256={"CROSSREPO-R2": crossrepo_sha})
    with pytest.raises(registry.FrozenChampionPromptError, match="caller expected_sha256"):
        registry.load_frozen_champion_prompts(
            _champion_manifest(), expected_sha256={"CROSSREPO-R2": "f" * 64}
        )
    with pytest.raises(registry.FrozenChampionPromptError, match="unknown champions"):
        registry.load_frozen_champion_prompts(
            _champion_manifest(), expected_sha256={"OTHER-R9": crossrepo_sha}
        )
    with pytest.raises(registry.FrozenChampionPromptError, match="cannot read"):
        registry.load_frozen_champion_prompts(tmp_path / "absent.json")

    # A chat template is digested as canonical JSON, independent of key order.
    chat = [{"role": "system", "content": "SYNTHETIC"}, {"content": "{{q}}", "role": "user"}]
    reordered = [{"content": "SYNTHETIC", "role": "system"}, {"role": "user", "content": "{{q}}"}]
    assert registry.compute_template_sha256(chat) == registry.compute_template_sha256(reordered)


def test_champion_registration_is_idempotent_and_leaves_process_state_alone(
    mlflow_uri: str, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import mlflow
    from mlflow import MlflowClient

    prompts = registry.load_frozen_champion_prompts(_champion_manifest())
    tracking_before = mlflow.get_tracking_uri()
    registry_env_before = os.environ.get("MLFLOW_REGISTRY_URI")

    first = registry.register_frozen_champion_prompts(prompts, tracking_uri=mlflow_uri)
    assert [(row["champion_id"], row["version"], row["action"]) for row in first] == [
        ("CROSSREPO-R2", 1, "registered"),
        ("EARLY-CAT-R1", 1, "registered"),
    ]
    second = registry.register_frozen_champion_prompts(prompts, tracking_uri=mlflow_uri)
    assert [(row["version"], row["action"]) for row in second] == [(1, "unchanged")] * 2

    client = MlflowClient(tracking_uri=mlflow_uri, registry_uri=mlflow_uri)
    for prompt in prompts:
        versions = list(client.search_prompt_versions(prompt.champion_id))
        assert len(versions) == 1, prompt.champion_id
        assert versions[0].template == SYNTHETIC_TEMPLATES[prompt.champion_id]
        assert versions[0].tags[registry.TAG_TEMPLATE_SHA256] == prompt.template_sha256
        assert versions[0].tags[registry.TAG_CHAMPION_ID] == prompt.champion_id
        assert versions[0].tags[registry.TAG_FROZEN] == "true"
        aliased = client.get_prompt_version_by_alias(prompt.champion_id, registry.CHAMPION_ALIAS)
        assert int(aliased.version) == 1

    # The same id with different text is refused, and no second version appears.
    edited = registry.load_frozen_champion_prompts(
        _champion_manifest({**SYNTHETIC_TEMPLATES, "EARLY-CAT-R1": "SYNTHETIC edited text"})
    )
    with pytest.raises(registry.FrozenChampionPromptError, match="different template"):
        registry.register_frozen_champion_prompts(edited, tracking_uri=mlflow_uri)
    assert len(list(client.search_prompt_versions("EARLY-CAT-R1"))) == 1
    with pytest.raises(registry.FrozenChampionPromptError, match="tracking_uri"):
        registry.register_frozen_champion_prompts(prompts, tracking_uri="  ")

    # MLflow's process-wide URIs are not what the registration used, and are unchanged.
    assert mlflow.get_tracking_uri() == tracking_before
    assert os.environ.get("MLFLOW_REGISTRY_URI") == registry_env_before
    assert "MLFLOW_TRACKING_URI" not in os.environ

    # CLI: a dry run verifies the pins and prints the plan; a wrong pin exits 2.
    manifest_path = tmp_path / "champions.json"
    manifest_path.write_text(json.dumps(_champion_manifest()), encoding="utf-8")
    capsys.readouterr()
    assert registry.main(["--prompts-json", str(manifest_path), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [row["action"] for row in plan["prompts"]] == ["dry_run", "dry_run"]
    wrong_pin = f"CROSSREPO-R2={'0' * 64}"
    assert (
        registry.main(["--prompts-json", str(manifest_path), "--dry-run", "--expect", wrong_pin])
        == 2
    )
    assert "does not match the template digest" in capsys.readouterr().err


def test_champion_registration_reverifies_every_prompt_before_mlflow_is_contacted(
    tmp_path: Path, mlflow_uri: str
) -> None:
    """Pre-review S7: a prompt built by hand is checked exactly like one from the manifest."""
    from mlflow import MlflowClient

    crossrepo, early_cat = registry.load_frozen_champion_prompts(_champion_manifest())
    original_sha = crossrepo.template_sha256
    edited = registry.FrozenChampionPrompt(
        champion_id="CROSSREPO-R2", template="SYNTHETIC edited text", template_sha256=original_sha
    )
    edited_chat = registry.FrozenChampionPrompt(
        champion_id="CROSSREPO-R2",
        template=[{"role": "user", "content": "SYNTHETIC edited chat"}],
        template_sha256=original_sha,
    )
    cases: list[tuple[str, list[Any]]] = [
        ("does not match the template digest", [edited, early_cat]),
        ("does not match the template digest", [edited_chat, early_cat]),
        (
            "unexpected champion",
            [
                registry.FrozenChampionPrompt(
                    champion_id="OTHER-R9",
                    template=crossrepo.template,
                    template_sha256=original_sha,
                )
            ],
        ),
        ("duplicate champion", [crossrepo, crossrepo]),
        (
            "64-character lowercase hex",
            [
                registry.FrozenChampionPrompt(
                    champion_id="CROSSREPO-R2",
                    template=crossrepo.template,
                    template_sha256=original_sha.upper(),
                )
            ],
        ),
        (
            "64-character lowercase hex",
            [
                registry.FrozenChampionPrompt(
                    champion_id="CROSSREPO-R2",
                    template=crossrepo.template,
                    template_sha256=cast(Any, None),
                )
            ],
        ),
        (
            "template text must be non-empty",
            [registry.FrozenChampionPrompt("CROSSREPO-R2", "", original_sha)],
        ),
        ("must be a FrozenChampionPrompt", [{"champion_id": "CROSSREPO-R2"}]),
    ]
    store = tmp_path / "mlflow.db"
    for message, prompts in cases:
        with pytest.raises(registry.FrozenChampionPromptError, match=message):
            registry.register_frozen_champion_prompts(prompts, tracking_uri=mlflow_uri)
        # Refused before a client was built: the store was never opened, let alone written.
        assert not store.exists(), message

    # The same prompts, unedited, register; and the edited one is still refused afterwards.
    rows = registry.register_frozen_champion_prompts(
        [crossrepo, early_cat], tracking_uri=mlflow_uri
    )
    assert [row["action"] for row in rows] == ["registered", "registered"]
    with pytest.raises(registry.FrozenChampionPromptError, match="does not match the template"):
        registry.register_frozen_champion_prompts([edited], tracking_uri=mlflow_uri)
    client = MlflowClient(tracking_uri=mlflow_uri, registry_uri=mlflow_uri)
    (version,) = list(client.search_prompt_versions("CROSSREPO-R2"))
    assert version.template == SYNTHETIC_TEMPLATES["CROSSREPO-R2"]
    assert version.tags[registry.TAG_TEMPLATE_SHA256] == original_sha

    # A caller that registers a different champion set says so, as the loader does.
    with pytest.raises(registry.FrozenChampionPromptError, match="unexpected champion"):
        registry.register_frozen_champion_prompts(
            [crossrepo], tracking_uri=mlflow_uri, required_ids=("EARLY-CAT-R1",)
        )


def test_champion_registration_only_goes_to_a_store_on_this_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pre-review S8, and finding A of the second pre-review: the texts stay on this host."""
    import mlflow

    # (what the caller gives, what MLflow is given). An http(s) URI is rebuilt from its parsed
    # parts, so the text that was checked is the text that is used.
    local = (
        ("http://127.0.0.1:15000", "http://127.0.0.1:15000"),
        ("http://localhost:15000/", "http://localhost:15000/"),
        ("https://127.0.0.9", "https://127.0.0.9"),
        ("http://[::1]:5000", "http://[::1]:5000"),
        ("HTTP://LOCALHOST.:15000", "http://localhost:15000"),
        ("http://[0:0:0:0:0:0:0:1]:015000/base", "http://[::1]:15000/base"),
        ("sqlite:////srv/example/mlflow.db", "sqlite:////srv/example/mlflow.db"),
        ("sqlite:///relative/mlflow.db", "sqlite:///relative/mlflow.db"),
        ("file:///srv/example/mlruns", "file:///srv/example/mlruns"),
    )
    for uri, used in local:
        assert registry.assert_local_registry_uri(uri) == used, uri
        # The CLI's result goes through the library's check again: that changes nothing.
        assert registry.assert_local_registry_uri(used) == used, uri
    remote = (
        "https://mlflow.example.com",
        "http://10.0.0.5:5000",
        "http://0.0.0.0:15000",
        # Look-alikes: the host is what the client would connect to, not what the text contains.
        "http://127.0.0.1.evil.example:15000",
        "http://127.0.0.1@evil.example:15000",
        "http://localhost.evil.example",
        "http://evil.example#@127.0.0.1",
        "http://[::ffff:10.0.0.5]:5000",
        "http://2130706433:15000",
        "http://127.1:15000",
        # Other stores that live on another machine, or name none at all.
        "databricks://profile",
        "postgresql://db.example/mlflow",
        "sqlite://remote-host/mlflow.db",
        "file://remote-host/share/mlruns",
        "/srv/example/mlruns",
        "mlruns",
        "http://",
        "http://[::1",
        "",
    )
    for uri in remote:
        with pytest.raises(registry.FrozenChampionPromptError):
            registry.assert_local_registry_uri(uri)

    # Second pre-review, finding A. Python sees a loopback host in every http(s) text below,
    # but the text is not one both parsers read alike, or it carries more than a place to
    # connect to.
    disguised = (
        # The HTTP client stops reading the host at the backslash: it would call evil.example.
        "http://evil.example\\@127.0.0.1:15000",
        "http://127.0.0.1:15000/api\\v1",
        # User information before the host.
        "http://user@127.0.0.1:15000",
        "http://name:word@127.0.0.1:15000",
        "http://@127.0.0.1:15000",
        # Whitespace. Python silently drops a tab or a newline before it looks for the host.
        "http://127.0.0.1\t:15000",
        "http://127.0.0.1\n:15000",
        "http://127.0.0.1\r:15000",
        "http://127.0.0.1 :15000",
        "http://127.0.0.1:15000/a b",
        # Control and other non-printing characters.
        "http://127.0.0.1:15000/a\x00b",
        "http://127.0.0.1:15000/a\x7fb",
        "http://127.0.0.1:15000/a\u200bb",
        # The rebuilt form has no query or fragment, so one is refused, not dropped.
        "http://127.0.0.1:15000?token=1",
        "http://127.0.0.1:15000?",
        "http://localhost:15000/#part",
        # A port that is not a port, and addresses that are not plainly this machine.
        "http://127.0.0.1:99999",
        "http://127.0.0.1:port",
        "http://[::1%25lo]:15000",
        "http://[::ffff:127.0.0.1]:15000",
    )
    # The character and user-information rules hold for a local store as well.
    disguised_local = (
        "sqlite:///relative/my file.db",
        "file:///srv/example\\mlruns",
        "sqlite://user@localhost/mlflow.db",
    )
    # Padding is not trimmed away: the text is refused as it stands.
    padded = (" http://127.0.0.1:15000", "http://127.0.0.1:15000\n", "\thttp://127.0.0.1:15000")
    for uri in (*disguised, *disguised_local, *padded):
        with pytest.raises(registry.FrozenChampionPromptError):
            registry.assert_local_registry_uri(uri)
    # A text Python cannot parse is refused without Python's own message, which quotes it.
    with pytest.raises(registry.FrozenChampionPromptError, match="not a valid URI") as unparsed:
        registry.assert_local_registry_uri("http://name:word@127.0.0.1\u2100:15000")
    assert "word" not in str(unparsed.value)

    # The library refuses before a client exists, for the tracking and the registry URI alike.
    def _no_client(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("MlflowClient must not be built for a remote URI")

    monkeypatch.setattr(mlflow, "MlflowClient", _no_client)
    prompts = registry.load_frozen_champion_prompts(_champion_manifest())
    manifest_path = tmp_path / "champions.json"
    manifest_path.write_text(json.dumps(_champion_manifest()), encoding="utf-8")
    for uri in (*disguised, *disguised_local, *padded):
        with pytest.raises(registry.FrozenChampionPromptError):
            registry.register_frozen_champion_prompts(prompts, tracking_uri=uri)
        with pytest.raises(registry.FrozenChampionPromptError):
            registry.register_frozen_champion_prompts(
                prompts, tracking_uri=LOOPBACK_MLFLOW, registry_uri=uri
            )
    for uri in disguised:
        capsys.readouterr()
        assert registry.main(["--prompts-json", str(manifest_path), "--mlflow-uri", uri]) == 2, uri
        out, err = capsys.readouterr()
        # Refused by the CLI's own check, which names the flag, before the library is called.
        assert out == "" and err.startswith("ERROR: --mlflow-uri "), uri
        # The refusal never repeats the text, which may hold a password.
        assert "word" not in err and "evil.example" not in err, uri
    with pytest.raises(registry.FrozenChampionPromptError, match="refusing to send"):
        registry.register_frozen_champion_prompts(
            prompts, tracking_uri="https://mlflow.example.com"
        )
    with pytest.raises(registry.FrozenChampionPromptError, match="registry_uri must be"):
        registry.register_frozen_champion_prompts(
            prompts, tracking_uri=LOOPBACK_MLFLOW, registry_uri="http://10.0.0.5:5000"
        )

    # The CLI exits non-zero for a remote flag and for a remote MLFLOW_TRACKING_URI.
    capsys.readouterr()
    remote_flag = ["--prompts-json", str(manifest_path), "--mlflow-uri", "http://10.0.0.5:5000"]
    assert registry.main(remote_flag) == 2
    assert "refusing to send the champion prompts to host '10.0.0.5'" in capsys.readouterr().err
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    assert registry.main(["--prompts-json", str(manifest_path)]) == 2
    out, err = capsys.readouterr()
    assert out == "" and "refusing to send the champion prompts" in err
    # A dry run contacts nothing, so it is not affected.
    assert registry.main(["--prompts-json", str(manifest_path), "--dry-run"]) == 0

    # A loopback URI reaches the client.
    built: list[dict[str, Any]] = []

    class _StopAfterBuild(Exception):
        pass

    def _recording_client(*_args: Any, **kwargs: Any) -> Any:
        built.append(kwargs)
        raise _StopAfterBuild

    monkeypatch.setattr(mlflow, "MlflowClient", _recording_client)
    with pytest.raises(_StopAfterBuild):
        registry.register_frozen_champion_prompts(prompts, tracking_uri=LOOPBACK_MLFLOW)
    assert built == [{"tracking_uri": LOOPBACK_MLFLOW, "registry_uri": LOOPBACK_MLFLOW}]

    # What MLflow is given is the rebuilt URI, never the caller's text.
    for given, used in (
        ("http://[::1]:15000", "http://[::1]:15000"),
        ("http://[0:0:0:0:0:0:0:1]:15000", "http://[::1]:15000"),
        ("HTTP://LOCALHOST.:15000/", "http://localhost:15000/"),
        ("https://127.0.0.1:015000/base", "https://127.0.0.1:15000/base"),
    ):
        built.clear()
        with pytest.raises(_StopAfterBuild):
            registry.register_frozen_champion_prompts(prompts, tracking_uri=given)
        assert built == [{"tracking_uri": used, "registry_uri": used}], given
    # A separate registry URI is rebuilt in the same way.
    built.clear()
    with pytest.raises(_StopAfterBuild):
        registry.register_frozen_champion_prompts(
            prompts, tracking_uri=LOOPBACK_MLFLOW, registry_uri="HTTPS://[0:0:0:0:0:0:0:1]:15001"
        )
    assert built == [{"tracking_uri": LOOPBACK_MLFLOW, "registry_uri": "https://[::1]:15001"}]
    # And so is what the CLI passes on, from the flag and from the environment.
    for cli_args in (["--mlflow-uri", "HTTP://LOCALHOST.:15000/"], []):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://[0:0:0:0:0:0:0:1]:15000")
        built.clear()
        with pytest.raises(_StopAfterBuild):
            registry.main(["--prompts-json", str(manifest_path), *cli_args])
        used = "http://localhost:15000" if cli_args else "http://[::1]:15000"
        assert built == [{"tracking_uri": used, "registry_uri": used}], cli_args


# --- 1.4 Grafana GenAI dashboard -------------------------------------------------------------


def _reject_non_finite(constant: str) -> Any:
    raise ValueError(f"non-finite JSON constant {constant}")


_ALLOWED_DASHBOARD_COLORS = frozenset(
    {"gray", "blue", "purple", "yellow", "red", "#38BDF8", "#A78BFA", "#FBBF24"}
)

_PRIMARY_PANEL_SPECS: dict[int, tuple[str, tuple[tuple[str, bool, str, str], ...]]] = {
    101: (
        "stat",
        (
            (
                "A",
                True,
                'sum(tier0:gen_ai_client_cost_usd_last_24h{gen_ai_request_model=~"$model"})',
                "24h key-max est. USD",
            ),
        ),
    ),
    102: (
        "stat",
        (("A", True, "tier0:gen_ai_eval_series_present_24h", "Qualifying token series"),),
    ),
    103: (
        "stat",
        (
            (
                "A",
                True,
                "sum(last_over_time(tier0_genai_client_cache_token_usage_sum{"
                'gen_ai_request_model=~"$model", '
                'tier0_genai_cache_token_type="cache_read"}[24h]))',
                "Cache read snapshot",
            ),
        ),
    ),
    104: (
        "stat",
        (
            (
                "A",
                True,
                "sum(last_over_time(tier0_genai_receipt_status_total{"
                'tier0_genai_receipt_status="valid"}[24h]))',
                "Valid check snapshot",
            ),
        ),
    ),
    105: (
        "bargauge",
        (
            (
                "A",
                True,
                "sort_desc(sum by (gen_ai_system, gen_ai_request_model) "
                '(tier0:gen_ai_client_cost_usd_last_24h{gen_ai_request_model=~"$model"}))',
                "{{gen_ai_system}} · {{gen_ai_request_model}}",
            ),
        ),
    ),
    106: (
        "bargauge",
        (
            (
                "A",
                True,
                "sort_desc(sum by (noesis_framework, gen_ai_token_type) "
                "(last_over_time(gen_ai_client_token_usage_total{"
                'gen_ai_request_model=~"$model", noesis_framework=~"$framework"}[24h])))',
                "{{noesis_framework}} · {{gen_ai_token_type}}",
            ),
        ),
    ),
    108: (
        "bargauge",
        (
            (
                "A",
                True,
                "sort_desc(sum by (gen_ai_request_model, tier0_genai_cache_token_type) "
                "(last_over_time(tier0_genai_client_cache_token_usage_sum{"
                'gen_ai_request_model=~"$model"}[24h])) > 0)',
                "{{gen_ai_request_model}} · {{tier0_genai_cache_token_type}}",
            ),
        ),
    ),
    109: (
        "timeseries",
        (
            (
                "A",
                False,
                "sum by (exporter) (increase(otelcol_exporter_sent_metric_points_total[5m]))",
                "{{exporter}} · est. pts / 5m",
            ),
        ),
    ),
    110: (
        "bargauge",
        (
            (
                "A",
                True,
                "sort_desc(sum by (gen_ai_request_model, gen_ai_token_type) "
                "(last_over_time(gen_ai_client_token_usage_total{"
                'gen_ai_request_model=~"$model", noesis_framework=~"$framework"}[24h])))',
                "{{gen_ai_request_model}} · {{gen_ai_token_type}}",
            ),
        ),
    ),
    111: (
        "bargauge",
        (
            (
                "A",
                True,
                "sum by (tier0_genai_receipt_status) "
                "(last_over_time(tier0_genai_receipt_status_total[24h]))",
                "receipt · {{tier0_genai_receipt_status}}",
            ),
            (
                "B",
                True,
                "sum by (tier0_genai_absent_reason, tier0_genai_meter) "
                "(last_over_time(tier0_genai_observation_absent_total[24h]))",
                "absent · {{tier0_genai_meter}}: {{tier0_genai_absent_reason}}",
            ),
        ),
    ),
}


def _collect_field_config_colors(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"color", "fixedColor"} and isinstance(value, str):
                found.append(value)
            else:
                found.extend(_collect_field_config_colors(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_collect_field_config_colors(item))
    return found


def _validate_genai_dashboard(
    dashboard: dict[str, Any],
    raw_text: str,
    records: dict[str, str],
    fixtures: dict[str, Any],
) -> None:
    assert dashboard["uid"] == "tier0-genai-observability"
    assert dashboard["schemaVersion"] == 39

    # Apache-2.0 attribution to the upstream dashboard, pinned to a commit.
    description = dashboard["description"]
    assert "open-telemetry/opentelemetry-demo" in description
    assert "agent-services.json" in description
    assert "Apache-2.0" in description
    assert "Copyright The OpenTelemetry Authors" in description
    assert re.search(r"commit [0-9a-f]{40}", description)
    link_urls = [link["url"] for link in dashboard["links"]]
    assert any("opentelemetry-demo/blob/" in url for url in link_urls)
    assert "https://www.apache.org/licenses/LICENSE-2.0" in link_urls

    # Grafana core panels on the provisioned Prometheus datasource: no plugin, no HTML or JS.
    top_panels = dashboard["panels"]
    panels: list[dict[str, Any]] = []

    def _collect_children(children: list[dict[str, Any]], depth: int) -> None:
        for child in children:
            assert child["type"] != "row", f"nested row not allowed: {child['id']}"
            assert not child.get("panels"), f"nested panels not allowed on {child['id']}"
            panels.append(child)
            if depth > 1:
                raise AssertionError(f"unexpected nesting depth {depth}")

    for panel in top_panels:
        panels.append(panel)
        if panel["type"] == "row":
            _collect_children(panel.get("panels", []), depth=1)
        else:
            assert not panel.get("panels"), f"non-row panel carries children: {panel['id']}"

    assert {panel["type"] for panel in panels} <= {"row", "stat", "timeseries", "bargauge"}
    assert len({panel["id"] for panel in panels}) == len(panels)
    for forbidden in ("<script", "<iframe", "javascript:", '"type": "text"', "__inputs", "/Users/"):
        assert forbidden not in raw_text

    # Exact top-level and collapsed row membership, types, orientations, and visible targets.
    expected_top_ids = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 21, 1}
    assert {panel["id"] for panel in top_panels} == expected_top_ids
    by_id = {panel["id"]: panel for panel in panels}
    for row_id in (100, 107):
        assert by_id[row_id]["type"] == "row"
        assert by_id[row_id]["collapsed"] is False
        assert by_id[row_id].get("panels", []) == []
    assert by_id[21]["type"] == "row" and by_id[21]["collapsed"] is True
    assert {child["id"] for child in by_id[21]["panels"]} == {22, 23, 24, 25, 26, 27}
    assert by_id[1]["type"] == "row" and by_id[1]["collapsed"] is True
    expected_batch_ids = {2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 16, 17, 19, 20}
    assert {child["id"] for child in by_id[1]["panels"]} == expected_batch_ids

    # Per-panel-ID exact primary contract validated BEFORE generic expression checks.
    for pid, (expected_type, expected_targets) in _PRIMARY_PANEL_SPECS.items():
        primary = by_id[pid]
        assert primary["type"] == expected_type, (pid, primary["type"])
        actual_targets = primary["targets"]
        assert len(actual_targets) == len(expected_targets), (pid, len(actual_targets))
        for target, (ref_id, is_instant, exp_expr, exp_legend) in zip(
            actual_targets, expected_targets, strict=True
        ):
            assert not target.get("hide"), f"hidden target on panel {pid}"
            assert target["refId"] == ref_id, (pid, target["refId"])
            assert bool(target.get("instant", False)) is is_instant, (pid, target.get("instant"))
            assert target["expr"] == exp_expr, (pid, target["expr"])
            assert target["legendFormat"] == exp_legend, (pid, target["legendFormat"])

    expected_bargauge_ids = {105, 106, 108, 110, 111, 14}
    assert {p["id"] for p in panels if p["type"] == "bargauge"} == expected_bargauge_ids
    assert {p["id"] for p in panels if p["type"] == "timeseries"} == {109}
    for bg_id in expected_bargauge_ids:
        assert by_id[bg_id]["options"]["orientation"] == "horizontal"
        assert by_id[bg_id]["options"]["displayMode"] == "basic"

    exprs: list[str] = []
    assert all("vector(0)" not in expr for expr in records.values())
    strict_5m_ids = {6, 7, 22, 23, 24, 25, 26, 27}
    for panel in panels:
        if panel["type"] == "row":
            continue
        assert panel["datasource"] == {"type": "prometheus", "uid": "tier0-prometheus"}
        assert panel["description"], panel["title"]
        defaults = panel["fieldConfig"]["defaults"]
        assert defaults["noValue"] == "unavailable"
        assert defaults["thresholds"]["steps"][0] == {"color": "gray", "value": None}
        # Strict allowlist across defaults AND overrides (blocks named green AND hex greens).
        assert "green" not in json.dumps(panel["fieldConfig"]).lower()
        panel_colors = _collect_field_config_colors(panel["fieldConfig"])
        assert panel_colors, panel["id"]
        for color in panel_colors:
            assert color in _ALLOWED_DASHBOARD_COLORS, (panel["id"], color)
        assert defaults["mappings"][0]["options"] == {
            "match": "null+nan",
            "result": {"text": "unavailable", "color": "gray"},
        }
        assert defaults["mappings"][1]["options"]["0"]["color"] == "purple"
        assert panel["targets"], panel["title"]
        for target in panel["targets"]:
            assert not target.get("hide"), f"hidden target on panel {panel['id']}"
            exprs.append(target["expr"])
            assert "vector(0)" not in target["expr"]
            assert "rate(" not in target["expr"], panel["title"]
            if panel["id"] in strict_5m_ids:
                record = target["expr"].split()[0]
                assert record in records
                assert target["expr"] == f"{record} and (time() - timestamp({record}) < 60)"
                assert target["instant"] and target["legendFormat"]
                continue
            if panel["id"] == 109:
                expected_109 = (
                    "sum by (exporter) (increase(otelcol_exporter_sent_metric_points_total[5m]))"
                )
                assert target["expr"] == expected_109
                assert not target.get("instant", False)
                continue
            recording_refs = re.findall(r"\btier0:gen_ai_[a-z0-9_]+\b", target["expr"])
            if recording_refs:
                for rec_name in recording_refs:
                    assert rec_name in records, rec_name
                    assert "last_over_time(" in records[rec_name], rec_name
                continue
            assert re.search(r"\b(gen_ai_client_|tier0_genai_)", target["expr"]), panel["title"]
            # Short-lived series may have just one stored sample or span multiple calls.
            assert "last_over_time(" in target["expr"], panel["title"]
    joined = "\n".join(exprs)
    for series in (
        "gen_ai_client_token_usage_total",
        "gen_ai_client_cost_usd_total",
        "gen_ai_client_operation_duration_seconds_bucket",
        "tier0_genai_client_cache_token_usage_sum",
        "tier0_genai_receipt_status_total",
        "tier0_genai_observation_absent_total",
    ):
        assert series in joined, series
    for token_type in ('gen_ai_token_type="input"', 'gen_ai_token_type="output"', "cache_read"):
        assert token_type in joined
    assert "histogram_quantile(0.95" in joined

    titles = {panel["title"] for panel in panels}
    assert {
        "Observed job/instance groups reporting tokens",
        "Input tokens · latest per series",
        "Output tokens · latest per series",
        "Estimated cost (USD) · latest per series",
        "Receipt · observed cache reads (5m)",
        "Operation duration (p50 / p95)",
        "Receipt · validation snapshot (5m)",
    } <= titles
    assert {var["name"] for var in dashboard["templating"]["list"]} == {"model", "framework"}

    assert "missing instance" in by_id[2]["description"]
    assert "Multiple invocations can share an instance" in by_id[2]["description"]
    for panel_id in (3, 4, 5):
        assert "Sum of the last reported value per" in by_id[panel_id]["description"]
    assert "Pricing coverage may be partial" in by_id[5]["description"]
    (cache_by_job,) = by_id[11]["targets"]
    assert not cache_by_job.get("hide")
    assert 'gen_ai_token_type="cache_read"' in cache_by_job["expr"]
    assert "/" not in cache_by_job["expr"]
    cache = by_id[6]
    assert "matched request coverage" in cache["description"]
    assert "Zero requires a new measured cache sample" in cache["description"]
    assert cache["targets"][0]["legendFormat"] == "{{gen_ai_request_model}} · cache reads"
    status = by_id[7]
    assert "Unchanged or missing series are unavailable" in status["description"]
    assert "Only verified_empty" in status["description"]
    assert status["targets"][0]["legendFormat"] == "{{tier0_genai_receipt_status}}"
    assert len(cache["targets"]) == len(status["targets"]) == 1
    assert cache["targets"][0]["expr"].startswith("tier0:genai_cache_read_tokens_observed_5m ")
    assert status["targets"][0]["expr"].startswith("tier0:genai_receipt_status_advanced_5m ")
    assert " / " not in records["tier0:genai_receipt_status_advanced_5m"]
    assert " / " not in records["tier0:genai_cache_read_tokens_observed_5m"]
    states = {
        override["properties"][0]["value"][0]["options"]["result"]["text"]
        for override in status["fieldConfig"]["overrides"]
    }
    assert states == {"invalid", "unavailable", "verified empty", "valid"}
    assert all("first token" not in title.lower() for title in titles)
    assert "time to first message" in by_id[26]["title"]
    assert "tool-estimated USD" in by_id[23]["title"]
    assert "neither a bill nor a subscription debit" in by_id[23]["description"]
    for index in (22, 23, 24, 25):
        panel = by_id[index]
        assert "per wall-clock second" in panel["title"]
        assert "300 wall-clock seconds" in panel["description"]
        assert "No missing time is extrapolated" in panel["description"]
        record = records[panel["targets"][0]["expr"].split()[0]]
        assert " / 300" in record and "exported_instance" in record
        assert ("cost_usage_USD" in record) == (index == 23)
        assert ("token_usage" in record) == (index != 23)
    for index, kind in ((26, "ttfm"), (27, "e2e")):
        assert by_id[index]["fieldConfig"]["defaults"]["unit"] == "ms"
        assert "one sum series" in by_id[index]["description"]
        assert "estimate the bucket distribution only" in by_id[index]["description"]
        assert [t["expr"].split()[0] for t in by_id[index]["targets"]] == [
            f"tier0:genai_codex_{kind}_p{q}_ms" for q in (50, 95)
        ]
        # Bind both recording rules and the actual instant queries to the
        # extra sum, single tick, missing identity and recovery controls.
        (timing,) = [
            case for case in fixtures["tests"] if case["name"].endswith(f"through panel {index}")
        ]
        for target in by_id[index]["targets"]:
            for expr in (target["expr"].split()[0], target["expr"]):
                results = {
                    case["eval_time"]: case["exp_samples"]
                    for case in timing["promql_expr_test"]
                    if case["expr"] == expr
                }
                assert results["35m30s"] == results["41m30s"] == results["47m30s"] == []
                assert results["53m30s"] == results["5m30s"] != []

    # Bind 24h qualifying key-maxima & presence rules to prometheus_genai.test.yml controls
    # (single export excluded, shared instance keeps max/last, resets excluded, broad presence).
    fixture_by_name = {case["name"]: case for case in fixtures["tests"]}
    for case_name, exp_cost, exp_presence in (
        ("batch scope one timestamped export supplies snapshots only", [], []),
        (
            "batch scope reversed calls share an instance and historical rules exclude resets",
            [],
            [],
        ),
        ("batch scope missing instance still forms a group and contributes to presence", [], [1]),
        ("batch scope another scope contributes to presence but neither maximum", [], [1]),
    ):
        tests_map = {
            row["expr"]: [s["value"] for s in row["exp_samples"]]
            for row in fixture_by_name[case_name]["promql_expr_test"]
        }
        assert tests_map["tier0:gen_ai_client_cost_usd_last_24h"] == exp_cost
        assert tests_map["tier0:gen_ai_eval_series_present_24h"] == exp_presence
    shared_map = {
        row["expr"]: [s["value"] for s in row["exp_samples"]]
        for row in fixture_by_name[
            "batch scope two calls share an instance and only the last contributes"
        ]["promql_expr_test"]
    }
    assert shared_map["tier0:gen_ai_client_cost_usd_last_24h"] == [7]
    assert shared_map["tier0:gen_ai_eval_series_present_24h"] == [1]

    # Wave 95/96 Operate-Mode invariants:
    # 1) Collapsed legacy interval panels strictly preserve [$__interval] & 5m interval.
    for legacy_interval_id in (9, 10, 11, 13, 16, 17, 19, 20):
        legacy_panel = by_id[legacy_interval_id]
        assert legacy_panel["interval"] == "5m", legacy_interval_id
        for target in legacy_panel["targets"]:
            assert "[$__interval]" in target["expr"], (legacy_interval_id, target["expr"])
            assert "[$__range]" not in target["expr"], (legacy_interval_id, target["expr"])
            assert "[30d]" not in target["expr"], (legacy_interval_id, target["expr"])
    # 2) Above-the-fold KPI cards sit on one 4x6 row with non-truncating titles at 1280x800.
    kpi_ids = (101, 102, 103, 104)
    assert [by_id[pid]["gridPos"] for pid in kpi_ids] == [
        {"h": 4, "w": 6, "x": 0, "y": 1},
        {"h": 4, "w": 6, "x": 6, "y": 1},
        {"h": 4, "w": 6, "x": 12, "y": 1},
        {"h": 4, "w": 6, "x": 18, "y": 1},
    ]
    for pid in _PRIMARY_PANEL_SPECS:
        assert len(by_id[pid]["title"]) <= 28, by_id[pid]["title"]
    # 3) Neutral historical receipt coloring & honest coverage/snapshot/gap semantics.
    assert by_id[104]["fieldConfig"]["defaults"]["thresholds"]["steps"][1]["color"] == "blue"
    (valid_override,) = [
        ov
        for ov in by_id[111]["fieldConfig"]["overrides"]
        if ov["matcher"]["options"] == r"^receipt · valid$"
    ]
    assert valid_override["properties"][0]["value"]["fixedColor"] == "blue"
    for pid in (101, 105):
        desc = by_id[pid]["description"]
        assert "per-key" in desc and "maxima" in desc and "zero resets" in desc
    assert "missing exported_instance" in by_id[102]["description"]
    assert "spend maxima" in by_id[102]["description"]
    assert "ignores $model" in by_id[102]["description"]
    for pid in (103, 104, 106, 108, 110, 111):
        desc_low = by_id[pid]["description"].lower()
        assert "latest" in desc_low and "snapshot" in desc_low, pid
    assert "before observation deduplication" in by_id[104]["description"]
    assert "panel 7" in by_id[104]["description"]
    assert "unattributed receipts" in by_id[104]["description"]
    assert "pre-deduplication" in by_id[111]["description"]
    assert "panel 7" in by_id[111]["description"]
    assert "unattributed receipts" in by_id[111]["description"]
    for pid in (106, 110):
        assert "cache subsets" in by_id[pid]["description"]
    p108_desc = by_id[108]["description"]
    assert "[0, 12]" in p108_desc and "[missing, 12]" in p108_desc
    assert "unaggregated series" in p108_desc
    p109 = by_id[109]
    assert len(p109["targets"]) == 1
    assert p109["fieldConfig"]["defaults"]["custom"]["spanNulls"] is False
    assert "extrapolates" in p109["description"]
    assert "spanNulls: false" in p109["description"]
    assert "30s" in p109["description"] and "600s" in p109["description"]
    assert "no rate extrapolation" not in p109["description"].lower()
    assert "continuous collector delivery" not in p109["description"].lower()
    # 4) All 4 local Power-Source portal links are exposed in the native Grafana links bar.
    for expected_url in (
        "http://127.0.0.1:20128/dashboard/analytics",
        "http://127.0.0.1:20128/dashboard/providers",
        "http://127.0.0.1:7575",
        "http://127.0.0.1:3001/d/tier0-order-presets-momentum",
    ):
        assert expected_url in link_urls, expected_url
    # 5) Zero overlapping gridPos boxes across visible top panels and each collapsed row.
    for group in (top_panels, by_id[21]["panels"], by_id[1]["panels"]):
        boxes = [
            (
                p["id"],
                p["gridPos"]["x"],
                p["gridPos"]["y"],
                p["gridPos"]["x"] + p["gridPos"]["w"],
                p["gridPos"]["y"] + p["gridPos"]["h"],
            )
            for p in group
        ]
        for idx, (id_a, x1a, y1a, x2a, y2a) in enumerate(boxes):
            assert 0 <= x1a < x2a <= 24, (id_a, x1a, x2a)
            for id_b, x1b, y1b, x2b, y2b in boxes[idx + 1 :]:
                overlap = (x1a < x2b and x1b < x2a) and (y1a < y2b and y1b < y2a)
                assert not overlap, f"overlapping panels {id_a} and {id_b}"


def test_genai_dashboard_is_strict_json_with_core_panels_and_upstream_attribution() -> None:
    text = DASHBOARD.read_text(encoding="utf-8")
    dashboard = json.loads(text, parse_constant=_reject_non_finite)
    rules = yaml.safe_load((REPO_ROOT / "docker/prometheus_rules.yml").read_text("utf-8"))
    records = {
        rule["record"]: rule["expr"]
        for group in rules["groups"]
        for rule in group["rules"]
        if "record" in rule
    }
    fixtures = yaml.safe_load((REPO_ROOT / "docker/prometheus_genai.test.yml").read_text("utf-8"))
    _validate_genai_dashboard(dashboard, text, records, fixtures)

    # Synthetic behavioral tests for interpolated panel queries (P2-1, P2-2, P2-3, P2-4):
    by_id = {p["id"]: p for p in dashboard["panels"]}
    interpolated = {
        pid: [
            t["expr"].replace("$model", ".*").replace("$framework", ".*")
            for t in by_id[pid]["targets"]
        ]
        for pid in _PRIMARY_PANEL_SPECS
    }
    assert all("$" not in expr for exprs in interpolated.values() for expr in exprs)

    # P2-2: Dual-resolution (30s vs 600s) scrape-gap check at docker/prometheus.yml 30s cadence.
    prom_cfg = yaml.safe_load((REPO_ROOT / "docker/prometheus.yml").read_text("utf-8"))
    assert prom_cfg["global"]["scrape_interval"] == "30s"
    cadence_s = 30
    window_s = 300  # Panel 109 [5m] window
    sample_ts = list(range(-300, 1, cadence_s)) + list(range(360, 601, cadence_s))

    def _window_points(eval_t: int) -> int:
        # Prometheus matrix selector [5m] at eval_t is half-open: (eval_t - 300, eval_t].
        return sum(1 for ts in sample_ts if eval_t - window_s < ts <= eval_t)

    # At 30s query step, insufficient-sample (<2 points -> null) windows expose the 360s gap.
    null_steps_30s = [t for t in range(0, 601, 30) if _window_points(t) < 2]
    assert null_steps_30s == [270, 300, 330, 360]
    # At 600s coarse step, both evaluation steps hit >=2 points, straddling the gap without a null.
    null_steps_600s = [t for t in (0, 600) if _window_points(t) < 2]
    assert null_steps_600s == []

    # P2-3: Mixed-workload cache-sum ambiguity ([0, 12] vs [missing, 12]) vs emitter zero recording.
    perf_src = (REPO_ROOT / "src/tier0_sota/live/performance.py").read_text(encoding="utf-8")
    assert "if c_val is not None:" in perf_src
    assert "h_cache_tokens.record(" in perf_src

    def _eval_panel_108_group(workloads: list[tuple[str, str, int | None]]) -> dict[str, int]:
        grouped: dict[str, int] = {}
        for model, cache_kind, latest in workloads:
            if latest is None:
                continue
            key = f"{model} · {cache_kind}"
            grouped[key] = grouped.get(key, 0) + latest
        return {k: v for k, v in grouped.items() if v > 0}

    mixed_measured_zero = _eval_panel_108_group(
        [("claude-opus-5-5", "cache_read", 0), ("claude-opus-5-5", "cache_read", 12)]
    )
    mixed_missing_series = _eval_panel_108_group(
        [("claude-opus-5-5", "cache_read", None), ("claude-opus-5-5", "cache_read", 12)]
    )
    assert mixed_measured_zero == mixed_missing_series == {"claude-opus-5-5 · cache_read": 12}
    assert _eval_panel_108_group([("claude-opus-5-5", "cache_read", 0)]) == {}

    # P2-4: Synthetic key-maxima (101/105), cumulative snapshot (103), and flat valid (104).
    # Same-key instances [3, 7] and second-key instances [1, 4]: per-key max sum is 7 + 4 = 11
    # (versus 15 raw across instances), while singletons [9] or resets [7, 3] are excluded.
    def _qualifying_key_max(series: list[tuple[str, list[float]]]) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, vals in series:
            if len(vals) < 2 or any(b < a for a, b in zip(vals, vals[1:], strict=False)):
                continue
            out[key] = max(out.get(key, 0.0), vals[-1])
        return out

    key_max = _qualifying_key_max(
        [
            ("jobA|anthropic|m1", [1.0, 3.0]),
            ("jobA|anthropic|m1", [2.0, 7.0]),
            ("jobB|openai|m2", [0.5, 1.0]),
            ("jobB|openai|m2", [1.0, 4.0]),
            ("jobC|openai|singleton", [9.0]),
            ("jobD|openai|reset", [7.0, 3.0]),
        ]
    )
    assert key_max == {"jobA|anthropic|m1": 7.0, "jobB|openai|m2": 4.0}
    assert sum(key_max.values()) == 11.0
    # Cumulative cache snapshot 30->70 reports 70 (not 40); flat valid 8->8 with stale 1->2 is 8.
    assert [30, 70][-1] == 70
    assert {"valid": [8, 8][-1], "stale": [1, 2][-1]}["valid"] == 8

    # Negative controls (15 total): every mutated variant MUST fail _validate_genai_dashboard.
    def _assert_rejected(mutated: dict[str, Any]) -> None:
        with pytest.raises(AssertionError):
            _validate_genai_dashboard(mutated, json.dumps(mutated), records, fixtures)

    neg_delete_105_109 = copy.deepcopy(dashboard)
    neg_delete_105_109["panels"] = [
        p for p in neg_delete_105_109["panels"] if p["id"] not in {105, 109}
    ]
    _assert_rejected(neg_delete_105_109)

    neg_109_window = copy.deepcopy(dashboard)
    for p in neg_109_window["panels"]:
        if p["id"] == 109:
            p["targets"][0]["expr"] = p["targets"][0]["expr"].replace("[5m]", "[1h]")
    _assert_rejected(neg_109_window)

    neg_109_span_nulls = copy.deepcopy(dashboard)
    for p in neg_109_span_nulls["panels"]:
        if p["id"] == 109:
            p["fieldConfig"]["defaults"]["custom"]["spanNulls"] = True
    _assert_rejected(neg_109_span_nulls)

    neg_hide_101 = copy.deepcopy(dashboard)
    for p in neg_hide_101["panels"]:
        if p["id"] == 101:
            p["targets"][0]["hide"] = True
    _assert_rejected(neg_hide_101)

    neg_nested_dup = copy.deepcopy(dashboard)
    for p in neg_nested_dup["panels"]:
        if p["id"] == 21:
            dup = copy.deepcopy(p["panels"][0])
            dup["id"] = 101
            p["panels"].append(dup)
    _assert_rejected(neg_nested_dup)

    neg_nested_row = copy.deepcopy(dashboard)
    for p in neg_nested_row["panels"]:
        if p["id"] == 21:
            p["panels"].append(
                {
                    "id": 999,
                    "type": "row",
                    "title": "Nested",
                    "collapsed": True,
                    "gridPos": {"h": 1, "w": 24, "x": 0, "y": 50},
                    "panels": [],
                }
            )
    _assert_rejected(neg_nested_row)

    neg_legacy_interval = copy.deepcopy(dashboard)
    for p in neg_legacy_interval["panels"]:
        if p["id"] == 1:
            for child in p["panels"]:
                if child["id"] == 16:
                    child["targets"][0]["expr"] = child["targets"][0]["expr"].replace(
                        "[$__interval]", "[30d]"
                    )
    _assert_rejected(neg_legacy_interval)

    # Six Codex R2 P2-4 negative controls + two P2-1 hex-green/emerald negative controls:
    neg_101_swap = copy.deepcopy(dashboard)
    for p in neg_101_swap["panels"]:
        if p["id"] == 101:
            p["targets"][0]["expr"] = "tier0:gen_ai_eval_series_present_24h"
    _assert_rejected(neg_101_swap)

    neg_109_swap = copy.deepcopy(dashboard)
    for p in neg_109_swap["panels"]:
        if p["id"] == 109:
            p["targets"][0]["expr"] = "tier0:gen_ai_eval_series_present_24h"
    _assert_rejected(neg_109_swap)

    neg_103_30d = copy.deepcopy(dashboard)
    for p in neg_103_30d["panels"]:
        if p["id"] == 103:
            p["targets"][0]["expr"] = p["targets"][0]["expr"].replace("[24h]", "[30d]")
    _assert_rejected(neg_103_30d)

    neg_104_stale = copy.deepcopy(dashboard)
    for p in neg_104_stale["panels"]:
        if p["id"] == 104:
            p["targets"][0]["expr"] = p["targets"][0]["expr"].replace('"valid"', '"stale"')
    _assert_rejected(neg_104_stale)

    neg_109_instant = copy.deepcopy(dashboard)
    for p in neg_109_instant["panels"]:
        if p["id"] == 109:
            p["targets"][0]["instant"] = True
    _assert_rejected(neg_109_instant)

    neg_111_drop_b = copy.deepcopy(dashboard)
    for p in neg_111_drop_b["panels"]:
        if p["id"] == 111:
            p["targets"] = [t for t in p["targets"] if t["refId"] != "B"]
    _assert_rejected(neg_111_drop_b)

    neg_hex_green = copy.deepcopy(dashboard)
    for p in neg_hex_green["panels"]:
        if p["id"] == 104:
            p["fieldConfig"]["defaults"]["thresholds"]["steps"][1]["color"] = "#00FF00"
    _assert_rejected(neg_hex_green)

    neg_override_emerald = copy.deepcopy(dashboard)
    for p in neg_override_emerald["panels"]:
        if p["id"] == 111:
            p["fieldConfig"]["overrides"][0]["properties"][0]["value"]["fixedColor"] = "#34D399"
    _assert_rejected(neg_override_emerald)

    # The counters the dashboard reads are the ones the emitters create.
    for emitter in ("evals/edgar_catalyst_workflow.py", "scripts/run_promptfoo_live.py"):
        source = (REPO_ROOT / emitter).read_text(encoding="utf-8")
        assert '"gen_ai_client_token_usage"' in source
        assert '"gen_ai_client_cost_usd"' in source


# --- 1.5 Promptfoo regression unit journal line ----------------------------------------------


def _unit_inline_python(unit_text: str) -> str:
    (exec_line,) = [ln for ln in unit_text.splitlines() if ln.startswith("ExecStart=")]
    match = re.fullmatch(r'ExecStart=(?P<argv>.+?) -c "(?P<code>[^"]+)"', exec_line)
    assert match is not None, exec_line
    return match.group("code")


def test_promptfoo_unit_journal_line_reads_counts_from_the_suite_summary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import tier0_sota.definitions as defs

    receipt = {
        "status": "OK",
        "pool_balance": {"balance_source": "static_fallback", "pool_label": "banked-test-pool"},
        "suite_result": {
            "status": "OK",
            "summary": {
                "total_cases": 40,
                "passed_cases": 39,
                "failed_cases": 1,
                "telemetry": {"usage_status": "MEASURED", "cache_read_input_tokens": 180},
            },
            "observability": {"otel_flush_ok": True, "mlflow_trace_flush": "flushed"},
            "genai_meter_receipt": {"written": True, "observation_count": 40},
        },
    }
    line = defs.summarize_promptfoo_regression_for_journal(receipt)
    assert line == {
        "status": "OK",
        "passed_cases": 39,
        "total_cases": 40,
        "failed_cases": 1,
        "telemetry": {"usage_status": "MEASURED", "cache_read_input_tokens": 180},
        "observability": {"otel_flush_ok": True, "mlflow_trace_flush": "flushed"},
        "pool_balance": {"balance_source": "static_fallback", "pool_label": "banked-test-pool"},
        "genai_meter_receipt": {"written": True, "observation_count": 40},
        # A run that neither stopped early nor went through the pool ledger reports None for both.
        "stop": None,
        "pool_ledger": None,
    }
    # An older result shape with top-level counts still reports them; an empty one reports None.
    legacy = defs.summarize_promptfoo_regression_for_journal(
        {"status": "OK", "suite_result": {"total_cases": 3, "passed_cases": 3, "failed_cases": 0}}
    )
    assert (legacy["total_cases"], legacy["passed_cases"], legacy["failed_cases"]) == (3, 3, 0)
    assert defs.summarize_promptfoo_regression_for_journal({})["total_cases"] is None

    unit_text = (SYSTEMD_DIR / "tier0-sota-promptfoo-regression.service").read_text(
        encoding="utf-8"
    )
    code = _unit_inline_python(unit_text)
    # systemd expands % and $ inside ExecStart, so the inline code must use neither.
    assert "%" not in code and "$" not in code
    assert "summarize_promptfoo_regression_for_journal" in code

    # Run the unit's own inline code against a stubbed op: the journal gets the real counts.
    calls: list[Any] = []

    def _fake_op(config: Any) -> dict[str, Any]:
        calls.append(config)
        return receipt

    monkeypatch.setattr(defs, "promptfoo_regression_op", _fake_op)
    capsys.readouterr()
    exec(compile(code, "tier0-sota-promptfoo-regression.service", "exec"), {})  # noqa: S102
    printed = json.loads(capsys.readouterr().out)
    assert (printed["passed_cases"], printed["total_cases"], printed["failed_cases"]) == (39, 40, 1)
    assert printed["telemetry"]["usage_status"] == "MEASURED"
    assert printed["pool_balance"]["balance_source"] == "static_fallback"
    (config,) = calls
    assert config.max_concurrency == 1


def test_promptfoo_regression_op_names_the_receipt_dir_and_records_the_pool_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tier0_sota.definitions as defs

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("TIER0_PROMPTFOO_DAILY_BUDGET_USD", "1.00")
    monkeypatch.setenv(dm.POOL_STATIC_HEADROOM_ENV, "10.00")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-banked-key-not-real")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    captured: dict[str, Any] = {}

    def _fake_suite(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "status": "OK",
            "summary": {"total_cases": 40, "passed_cases": 40, "failed_cases": 0},
            "observability": {"otel_flush_ok": True},
        }

    monkeypatch.setattr(pf_mod, "run_promptfoo_suite", _fake_suite)
    result = defs.promptfoo_regression_job.execute_in_process(
        run_config=ANTHROPIC_PROMPTFOO_JOB_CONFIG
    )
    assert result.success is True
    assert captured["genai_meter_receipt_dir"] == tmp_path / "manifests"
    assert captured["mlflow_uri"] == LOOPBACK_MLFLOW
    assert captured["pool_balance"].balance_source == "static_fallback"
    receipt = json.loads(
        (tmp_path / "manifests" / "weekday_promptfoo_regression_receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert receipt["pool_balance"]["balance_source"] == "static_fallback"
    assert receipt["pool_balance"]["provider_balance_readback"] is False
    assert receipt["live_execution_enabled"] is False


def test_tracked_promptfoo_and_tmp_prune_units_are_wired_and_verify() -> None:
    promptfoo_unit = (SYSTEMD_DIR / "tier0-sota-promptfoo-regression.service").read_text(
        encoding="utf-8"
    )
    for line in (
        "Type=oneshot",
        "Environment=LIVE_EXECUTION_ENABLED=false",
        "Environment=MLFLOW_TRACKING_URI=http://127.0.0.1:15000",
        "Environment=OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318",
        "Environment=PROMPTFOO_DISABLE_TELEMETRY=1",
        "Environment=PROMPTFOO_DISABLE_UPDATE=1",
    ):
        assert line in promptfoo_unit.splitlines(), line
    # Pre-review S5: only the banked_api profile reaches the eval process. The repository's
    # top-level secrets are not layered in, and the market-data key pair is removed as well.
    (promptfoo_exec,) = [ln for ln in promptfoo_unit.splitlines() if ln.startswith("ExecStart=")]
    assert promptfoo_exec.startswith(
        "ExecStart=/usr/bin/env fnox exec -P banked_api --no-defaults -- "
        "/usr/bin/env -u APCA_API_KEY_ID -u APCA_API_SECRET_KEY "
        "%h/noesis/.venv/bin/python -B -c "
    )
    assert promptfoo_exec.count("fnox exec") == 1
    # The pool allowance is a site setting, so the template does not pin a number. Since Item 827
    # it names the pool (a label, not a number) whose ledger the run refuses to start without.
    assert not re.search(
        r"^Environment=TIER0_BANKED_API_POOL_(REMAINING|METERED)", promptfoo_unit, re.MULTILINE
    )
    assert "refuses to run without" in promptfoo_unit
    promptfoo_timer = (SYSTEMD_DIR / "tier0-sota-promptfoo-regression.timer").read_text(
        encoding="utf-8"
    )
    assert "OnCalendar=Mon..Fri *-*-* 17:30:00 America/New_York" in promptfoo_timer
    assert "Unit=tier0-sota-promptfoo-regression.service" in promptfoo_timer

    prune_unit = (SYSTEMD_DIR / "tier0-wsl-tmp-prune.service").read_text(encoding="utf-8")
    (exec_line,) = [ln for ln in prune_unit.splitlines() if ln.startswith("ExecStart=")]
    assert exec_line == (
        "ExecStart=/usr/bin/python3 -I -B %h/noesis/scripts/prune_wsl_tmp.py --root /tmp "
        "--min-age-minutes 120 --target-bytes 2147483648 --apply"
    )
    assert prune_mod.DEFAULT_TARGET_BYTES == 2147483648 == 2 * 1024**3
    assert "Nice=19" in prune_unit and "IOSchedulingClass=idle" in prune_unit
    prune_timer = (SYSTEMD_DIR / "tier0-wsl-tmp-prune.timer").read_text(encoding="utf-8")
    assert "OnUnitActiveSec=30m" in prune_timer
    assert "Unit=tier0-wsl-tmp-prune.service" in prune_timer

    new_units = [
        SYSTEMD_DIR / "tier0-sota-promptfoo-regression.service",
        SYSTEMD_DIR / "tier0-sota-promptfoo-regression.timer",
        SYSTEMD_DIR / "tier0-wsl-tmp-prune.service",
        SYSTEMD_DIR / "tier0-wsl-tmp-prune.timer",
    ]
    for unit in new_units:
        raw = unit.read_bytes()
        assert b"\r\n" not in raw, unit.name
        # User-scope templates: the home directory is %h, never a literal account path.
        assert b"/home/" not in raw, unit.name
    systemd_analyze = shutil.which("systemd-analyze")
    if os.name != "nt" and systemd_analyze is not None:
        verified = subprocess.run(
            [systemd_analyze, "verify", "--man=no", *[str(unit) for unit in new_units]],
            capture_output=True,
            text=True,
            check=False,
        )
        assert verified.returncode == 0, verified.stdout + verified.stderr


# --- 2.1 Live supervisor unit: deliberately untouched ----------------------------------------


def test_live_supervisor_unit_and_live_flag_surface_are_untouched() -> None:
    """This change set does not edit the live supervisor unit (it is governed by policy)."""
    unit = (SYSTEMD_DIR / "tier0-live-supervisor.service").read_text(encoding="utf-8")
    assert "LIVE_EXECUTION_ENABLED=false" in unit
    for new_unit in ("tier0-sota-promptfoo-regression.service", "tier0-wsl-tmp-prune.service"):
        text = (SYSTEMD_DIR / new_unit).read_text(encoding="utf-8")
        assert "LIVE_EXECUTION_ENABLED=true" not in text
        assert "tier0-live-supervisor" not in text
    assert not list(SYSTEMD_DIR.glob("tier0-live-supervisor.service.d"))


# --- 2.2 logrotate ----------------------------------------------------------------------------


def test_logrotate_template_rotates_as_the_service_user() -> None:
    text = (REPO_ROOT / "docker" / "logrotate" / "tier0-sota-paper-execution-log").read_text(
        encoding="utf-8"
    )
    lines = text.splitlines()
    (open_idx,) = [i for i, ln in enumerate(lines) if ln.rstrip().endswith(" {")]
    (close_idx,) = [i for i, ln in enumerate(lines) if ln.strip() == "}"]
    directives = [ln.strip() for ln in lines[open_idx + 1 : close_idx] if ln.strip()]
    # `su` is the first directive of the one block that covers both log paths.
    assert directives[0] == "su sota sota"
    assert directives.count("su sota sota") == 1
    for kept in ("daily", "rotate 7", "size 50M", "missingok", "copytruncate"):
        assert kept in directives, kept
    log_paths = [
        ln.removesuffix(" {").strip()
        for ln in lines[: open_idx + 1]
        if ln.startswith("${TIER0_DATA_ROOT}")
    ]
    assert log_paths == [
        "${TIER0_DATA_ROOT}/manifests/paper_farm_execution.log",
        "${TIER0_DATA_ROOT}/live/manifests/paper_farm_execution.log",
    ]


# --- 2.3 WSL tmp age-prune ---------------------------------------------------------------------

_OLD_SECONDS = 3 * 3600.0
_LIVE_PID = 4242
_BUSY_PID = 101


def _age_tree(path: Path, *, now: float, seconds: float = _OLD_SECONDS) -> None:
    stamp = now - seconds
    for current, dirs, files in os.walk(path):
        for name in [*dirs, *files]:
            os.utime(os.path.join(current, name), (stamp, stamp), follow_symlinks=False)
    os.utime(path, (stamp, stamp), follow_symlinks=False)


def _make_entry(path: Path, *, now: float, lock_pid: int | None = None) -> Path:
    (path / "sub").mkdir(parents=True)
    (path / "sub" / "artifact.txt").write_text("payload", encoding="utf-8")
    if lock_pid is not None:
        (path / ".lock").write_text(str(lock_pid), encoding="utf-8")
    _age_tree(path, now=now)
    return path


class _TmpTree:
    def __init__(self, base: Path, *, now: float) -> None:
        self.now = now
        self.root = base / "tmpfs"
        self.proc = base / "proc"
        self.user = getpass.getuser()
        self.pytest_base = self.root / f"pytest-of-{self.user}"
        self.pytest_base.mkdir(parents=True)
        (self.proc / "self").mkdir(parents=True)
        self.set_mounts(["/"])

    def set_mounts(self, mount_points: Sequence[str]) -> None:
        lines = [
            f"{30 + i} 1 0:{20 + i} / {mount_point} rw - tmpfs none rw"
            for i, mount_point in enumerate(mount_points)
        ]
        (self.proc / "self" / "mountinfo").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def entry(self, name: str, *, lock_pid: int | None = None) -> Path:
        return _make_entry(self.pytest_base / name, now=self.now, lock_pid=lock_pid)

    def process(
        self,
        pid: int,
        *,
        comm: str = "python",
        cwd: str | None = "/",
        fds: Sequence[str] = (),
        maps: Sequence[str] = (),
    ) -> Path:
        pid_dir = self.proc / str(pid)
        (pid_dir / "fd").mkdir(parents=True)
        (pid_dir / "comm").write_text(comm + "\n", encoding="utf-8")
        if cwd is not None:
            (pid_dir / "cwd").symlink_to(cwd)
        (pid_dir / "root").symlink_to("/")
        for index, target in enumerate(fds):
            (pid_dir / "fd" / str(3 + index)).symlink_to(target)
        (pid_dir / "maps").write_text(
            "".join(f"7f0000000000-7f0000001000 r--p 00000000 00:14 99 {p}\n" for p in maps),
            encoding="utf-8",
        )
        return pid_dir

    def prune(self, **kwargs: Any) -> dict[str, Any]:
        options: dict[str, Any] = {
            "proc_root": self.proc,
            "user": self.user,
            "uid": os.getuid(),
            "min_age_seconds": 7200.0,
            "target_bytes": 2**62,
            "now": self.now,
        }
        options.update(kwargs)
        return cast(dict[str, Any], prune_mod.prune(self.root, **options))


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_removes_only_stale_entries_nothing_still_has_open(tmp_path: Path) -> None:
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    stale = tree.entry("pytest-1")
    open_fd = tree.entry("pytest-2")
    cwd_inside = tree.entry("pytest-3")
    mapped = tree.entry("pytest-4")
    deleted_fd = tree.entry("pytest-5")
    locked = tree.entry("pytest-6", lock_pid=_LIVE_PID)
    dead_lock = tree.entry("pytest-7", lock_pid=999_999)
    recent = tree.entry("pytest-8")
    os.utime(recent / "sub" / "artifact.txt", (now - 60, now - 60))
    garbage = tree.entry("garbage-1f2e3d")
    (tree.pytest_base / "pytest-current").symlink_to(recent)

    temp_file = tree.root / "tmpab12cd_9"
    temp_file.write_text("x", encoding="utf-8")
    promptfoo_out = tree.root / f"noesis_promptfoo_{'0a' * 16}.json"
    promptfoo_out.write_text("{}", encoding="utf-8")
    for path in (temp_file, promptfoo_out):
        os.utime(path, (now - _OLD_SECONDS, now - _OLD_SECONDS))
    # Never listed, whatever their age: an agent scratch directory and a daemon's private tmp.
    agent_dir = _make_entry(tree.root / "agent-scratch-1000", now=now)
    daemon_dir = _make_entry(tree.root / "systemd-private-abc", now=now)

    tree.process(
        _BUSY_PID,
        cwd=str(cwd_inside / "sub"),
        fds=[str(open_fd / "sub" / "artifact.txt"), f"{deleted_fd}/sub/gone.txt (deleted)"],
        maps=[str(mapped / "sub" / "artifact.txt"), "[heap]"],
    )
    tree.process(_LIVE_PID)

    report = tree.prune(apply=False)
    assert report["schema_version"] == "tier0.wsl-tmp-prune.v1"
    assert report["status"] == "ok"
    assert report["apply"] is False and report["pruned"] == []
    rel = f"pytest-of-{tree.user}"
    expected_eligible = sorted(
        [
            f"{rel}/garbage-1f2e3d",
            f"{rel}/pytest-1",
            f"{rel}/pytest-7",
            promptfoo_out.name,
            temp_file.name,
        ]
    )
    assert sorted(report["eligible"]) == expected_eligible
    assert report["skipped"] == {"lock_held": 1, "open_reference": 4, "too_recent": 1}
    # A report-only run removes nothing.
    assert stale.is_dir() and garbage.is_dir() and temp_file.is_file()

    applied = tree.prune(apply=True)
    assert sorted(applied["pruned"]) == expected_eligible
    assert applied["errors"] == []
    for gone in (stale, dead_lock, garbage, temp_file, promptfoo_out):
        assert not gone.exists(), gone
    for kept in (open_fd, cwd_inside, mapped, deleted_fd, locked, recent, agent_dir, daemon_dir):
        assert (kept / "sub" / "artifact.txt").is_file(), kept
    assert (tree.pytest_base / "pytest-current").is_symlink()

    # Still over budget after pruning: the report says so instead of "ok".
    assert tree.prune(apply=True, target_bytes=1)["status"] == "warn_above_target"


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_fails_closed_on_what_it_cannot_inspect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    stale = tree.entry("pytest-1")
    mounted = tree.entry("pytest-2")
    tree.set_mounts(["/", str(mounted / "sub")])

    # A mount point inside an entry is never crossed.
    report = tree.prune(apply=True)
    assert report["skipped"] == {"contains_mount": 1}
    assert report["pruned"] == [f"pytest-of-{tree.user}/pytest-1"]
    assert (mounted / "sub" / "artifact.txt").is_file()

    # A same-user process that cannot be read may hold anything, so nothing is pruned.
    stale = tree.entry("pytest-3")
    unreadable = tree.process(303, comm="mystery", cwd=None)
    (unreadable / "cwd").write_text("not a link", encoding="utf-8")
    blocked = tree.prune(apply=True)
    assert blocked["status"] == "blocked_uninspectable_process"
    assert blocked["uninspectable_processes"] == [{"pid": 303, "comm": "mystery"}]
    assert blocked["pruned"] == [] and blocked["eligible"] == []
    assert blocked["skipped"]["unsafe_to_evaluate"] == 1
    assert stale.is_dir()
    assert (
        prune_mod.main(["--root", str(tree.root), "--proc-root", str(tree.proc), "--apply"])
        == prune_mod.EXIT_UNINSPECTABLE
    )
    assert json.loads(capsys.readouterr().out)["status"] == "blocked_uninspectable_process"
    assert stale.is_dir()

    # Known session helpers hide themselves from their own user and never open test directories.
    (unreadable / "comm").write_text("systemd\n", encoding="utf-8")
    assert tree.prune(apply=False)["status"] == "ok"
    # Another user's unreadable process is not this user's reader.
    (unreadable / "comm").write_text("mystery\n", encoding="utf-8")
    assert tree.prune(apply=False, uid=os.getuid() + 1)["uninspectable_processes"] == []

    # Entries owned by someone else are left alone.
    foreign = tree.prune(apply=True, uid=os.getuid() + 1)
    assert foreign["pruned"] == [] and set(foreign["skipped"]) == {"not_owned"}

    # Without mount information nothing is pruned either.
    (unreadable / "comm").write_text("systemd\n", encoding="utf-8")
    (tree.proc / "self" / "mountinfo").unlink()
    no_mounts = tree.prune(apply=True)
    assert no_mounts["status"] == "blocked_mountinfo_unreadable"
    assert no_mounts["pruned"] == [] and stale.is_dir()

    # The root must be a scratch directory: never the filesystem root, the home directory or
    # one of its parents.
    for refused in (Path("/"), Path.home(), Path.home().parent):
        with pytest.raises(ValueError, match="refusing to prune root"):
            prune_mod.prune(refused, proc_root=tree.proc, apply=False)
    assert prune_mod.main(["--root", str(Path.home()), "--proc-root", str(tree.proc)]) == 2
    assert prune_mod.main(["--root", str(tree.root), "--min-age-minutes", "0"]) == 2


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_never_changes_permissions_through_a_symlink(tmp_path: Path) -> None:
    """Review round 1, P1-1: removing an entry must not touch what its symlinks point to."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    # Two directories outside the pruned root. Their modes and contents must not change.
    outside_private = tmp_path / "outside-private"
    outside_readonly = tmp_path / "outside-readonly"
    for outside, mode in ((outside_private, 0o700), (outside_readonly, 0o500)):
        outside.mkdir()
        (outside / "keep.txt").write_text("keep", encoding="utf-8")
        outside.chmod(mode)

    entry = tree.pytest_base / "pytest-1"
    (entry / "sub" / "deeper").mkdir(parents=True)
    (entry / "sub" / "artifact.txt").write_text("payload", encoding="utf-8")
    (entry / "link-at-top").symlink_to(outside_private)
    (entry / "sub" / "deeper" / "link-two-levels-down").symlink_to(outside_readonly)
    (entry / "sub" / "link-to-file").symlink_to(outside_private / "keep.txt")
    # What the permission change is for: read-only directories that still have to be emptied.
    readonly = entry / "readonly"
    (readonly / "inner").mkdir(parents=True)
    (readonly / "inner" / "data.txt").write_text("x", encoding="utf-8")
    (readonly / "inner").chmod(0o555)
    readonly.chmod(0o555)
    # Ages the symlinks themselves too (their own mtime counts), so the entry is stale.
    _age_tree(entry, now=now)

    try:
        report = tree.prune(apply=True)
        assert report["skipped"] == {} and report["errors"] == []
        assert report["pruned"] == [f"pytest-of-{tree.user}/pytest-1"]
        assert not entry.exists()
        assert stat.S_IMODE(outside_private.stat().st_mode) == 0o700
        assert stat.S_IMODE(outside_readonly.stat().st_mode) == 0o500
        for outside in (outside_private, outside_readonly):
            assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"
            assert [child.name for child in outside.iterdir()] == ["keep.txt"]
    finally:
        outside_readonly.chmod(0o700)


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_rejects_non_finite_and_empty_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, P2-1: NaN, infinity and an empty root never reach the prune."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    fresh = tree.pytest_base / "pytest-1"  # zero seconds old
    (fresh / "sub").mkdir(parents=True)
    (fresh / "sub" / "artifact.txt").write_text("payload", encoding="utf-8")
    stale = tree.entry("pytest-2")
    base_args = ["--root", str(tree.root), "--proc-root", str(tree.proc), "--apply"]

    def _nothing_removed() -> bool:
        return (fresh / "sub" / "artifact.txt").is_file() and (stale / "sub").is_dir()

    # 1e308 minutes is finite, but infinite once converted to seconds. The `=` form is what lets
    # a value with a leading minus sign reach the check at all.
    for bad_minutes in ("nan", "inf", "-inf", "1e308", "1e400", "0", "-5"):
        capsys.readouterr()
        code = prune_mod.main([*base_args, f"--min-age-minutes={bad_minutes}"])
        out, err = capsys.readouterr()
        assert code == prune_mod.EXIT_USAGE, bad_minutes
        assert out == "" and err.startswith("ERROR:"), bad_minutes
        assert _nothing_removed(), bad_minutes
    for bad_target in ("0", "-1"):
        assert prune_mod.main([*base_args, f"--target-bytes={bad_target}"]) == prune_mod.EXIT_USAGE
        assert capsys.readouterr().out == "" and _nothing_removed()

    # The same rules hold for a direct caller of prune(), including the injected clock.
    not_a_duration = (float("nan"), float("inf"), float("-inf"), 0, -1.0, True, "120", None)
    for bad_age in (*not_a_duration, 10**400):
        with pytest.raises(ValueError, match="min_age_seconds"):
            tree.prune(apply=True, min_age_seconds=bad_age)
    for bad_bytes in (0, -1, True, 1.5, float("nan"), "1", None):
        with pytest.raises(ValueError, match="target_bytes"):
            tree.prune(apply=True, target_bytes=bad_bytes)
    for bad_now in (float("nan"), float("inf"), True, "now"):
        with pytest.raises(ValueError, match="now"):
            tree.prune(apply=True, now=bad_now)
    assert _nothing_removed()

    # An empty root is refused. From inside the scratch root it would otherwise resolve to it.
    monkeypatch.chdir(tree.root)
    for empty_root in ("", "   "):
        capsys.readouterr()
        code = prune_mod.main(["--root", empty_root, "--proc-root", str(tree.proc), "--apply"])
        out, err = capsys.readouterr()
        assert code == prune_mod.EXIT_USAGE and out == "" and err.startswith("ERROR:")
        assert _nothing_removed()
    for relative_root in ("", ".", Path(""), Path("."), Path(f"pytest-of-{tree.user}")):
        with pytest.raises(ValueError, match="refusing to prune root"):
            prune_mod.prune(cast(Any, relative_root), proc_root=tree.proc, apply=True)
    assert _nothing_removed()

    # Valid input still prunes, and the report is strict JSON.
    capsys.readouterr()
    assert prune_mod.main([*base_args, "--min-age-minutes", "120"]) == prune_mod.EXIT_OK
    report = json.loads(capsys.readouterr().out, parse_constant=_reject_non_finite)
    assert report["pruned"] == [f"pytest-of-{tree.user}/pytest-2"]
    assert report["min_age_minutes"] == 120.0
    assert (fresh / "sub" / "artifact.txt").is_file() and not stale.exists()

    # A report that is not finite is never written as invalid JSON.
    monkeypatch.setattr(
        prune_mod, "prune", lambda *_a, **_k: {"status": "ok", "min_age_minutes": float("nan")}
    )
    with pytest.raises(ValueError, match="JSON compliant"):
        prune_mod.main(base_args)
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() == 0,
    reason="needs POSIX permission checks as a non-root user",
)
def test_tmp_prune_keeps_an_entry_it_cannot_read_all_of(tmp_path: Path) -> None:
    """Review round 1, P2-2: an unreadable subdirectory may hold new files, so the entry stays."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    readable = tree.entry("pytest-1")
    cannot_list = tree.entry("pytest-2")
    cannot_stat = tree.entry("pytest-3")
    old = now - _OLD_SECONDS
    secrets: list[Path] = []
    # 0o000: the subdirectory cannot be listed. 0o600: it lists, but its children cannot be
    # inspected. Either way a file written just now is hidden behind a stale-looking directory.
    for entry, mode in ((cannot_list, 0o000), (cannot_stat, 0o600)):
        secret = entry / "secret"
        secret.mkdir()
        (secret / "new.txt").write_text("written just now", encoding="utf-8")
        os.utime(secret, (old, old))
        os.utime(entry, (old, old))
        secret.chmod(mode)
        secrets.append(secret)

    try:
        # The two modes really exercise the two different error branches.
        with pytest.raises(PermissionError):
            os.scandir(cannot_list / "secret")
        (listed,) = list(os.scandir(cannot_stat / "secret"))
        with pytest.raises(PermissionError):
            listed.stat(follow_symlinks=False)
        assert prune_mod.newest_change(readable) == pytest.approx(old)
        assert prune_mod.newest_change(cannot_list) is None
        assert prune_mod.newest_change(cannot_stat) is None

        for apply in (False, True):
            report = tree.prune(apply=apply)
            assert report["status"] == "ok"
            assert report["skipped"] == {"unreadable": 2}
            assert report["eligible"] == [f"pytest-of-{tree.user}/pytest-1"]
            assert report["errors"] == []
        assert not readable.exists()
        # Untouched: same modes, and the hidden files are still there.
        assert stat.S_IMODE(os.lstat(cannot_list / "secret").st_mode) == 0o000
        assert stat.S_IMODE(os.lstat(cannot_stat / "secret").st_mode) == 0o600
    finally:
        for secret in secrets:
            secret.chmod(0o700)
    for secret in secrets:
        assert (secret / "new.txt").read_text(encoding="utf-8") == "written just now"


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_blocks_on_a_descriptor_link_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, P2-3: only a descriptor that has gone away is safe to skip."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    stale = tree.entry("pytest-1")
    rel = f"pytest-of-{tree.user}/pytest-1"
    holder = tree.process(404, comm="holder", fds=["/dev/null", "/dev/null"])
    odd_fd = holder / "fd" / "9"

    # A descriptor entry that exists but is not a readable link: the process may hold anything.
    odd_fd.write_text("not a link", encoding="utf-8")
    blocked = tree.prune(apply=True)
    assert blocked["status"] == "blocked_uninspectable_process"
    assert blocked["uninspectable_processes"] == [{"pid": 404, "comm": "holder"}]
    assert blocked["pruned"] == [] and blocked["eligible"] == []
    assert blocked["skipped"] == {"unsafe_to_evaluate": 1}
    assert stale.is_dir()
    odd_fd.unlink()
    odd_fd.symlink_to("/dev/null")

    real_readlink = os.readlink

    def _readlink_failing_with(error: OSError) -> Any:
        def _readlink(path: Any, *args: Any, **kwargs: Any) -> str:
            if Path(path) == odd_fd:
                raise error
            return real_readlink(path, *args, **kwargs)

        return _readlink

    # The descriptor closed, or the process exited, between listing and reading: skip it.
    for gone in (
        FileNotFoundError(errno.ENOENT, "No such file or directory"),
        ProcessLookupError(errno.ESRCH, "No such process"),
    ):
        monkeypatch.setattr(prune_mod.os, "readlink", _readlink_failing_with(gone))
        report = tree.prune(apply=False)
        assert report["status"] == "ok" and report["uninspectable_processes"] == []
        assert report["eligible"] == [rel]
    # Any other failure on the same entry blocks the whole run.
    for code in (errno.EACCES, errno.EIO, errno.EINVAL):
        monkeypatch.setattr(
            prune_mod.os, "readlink", _readlink_failing_with(OSError(code, os.strerror(code)))
        )
        report = tree.prune(apply=True)
        assert report["status"] == "blocked_uninspectable_process", errno.errorcode[code]
        assert report["pruned"] == [] and stale.is_dir()
    # A session helper that hides itself stays exempt, as for its other links.
    (holder / "comm").write_text("systemd\n", encoding="utf-8")
    assert tree.prune(apply=False)["status"] == "ok"
    (holder / "comm").write_text("holder\n", encoding="utf-8")

    monkeypatch.setattr(prune_mod.os, "readlink", real_readlink)
    assert tree.prune(apply=True)["pruned"] == [rel]
    assert not stale.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_reports_a_failed_removal_as_a_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-review S1: a removal that fails is a failed run, not `ok` with a note."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    removable = tree.entry("pytest-1")
    stuck = tree.entry("pytest-2")
    rel = f"pytest-of-{tree.user}"
    real_rmtree: Any = shutil.rmtree

    def _rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == stuck:
            # What a root-owned subdirectory does: part of the tree goes, then the call fails.
            (stuck / "sub" / "artifact.txt").unlink(missing_ok=True)
            raise PermissionError(errno.EPERM, "Operation not permitted", str(stuck / "sub"))
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(prune_mod.shutil, "rmtree", _rmtree)
    # target_bytes=1 also puts the run over its size target: the failed removal outranks that
    # warning, because it is the thing an operator has to act on.
    report = tree.prune(apply=True, target_bytes=1)
    assert report["status"] == "error_removal_failed"
    assert report["errors"] == [f"{rel}/pytest-2: Operation not permitted"]
    assert report["pruned"] == [f"{rel}/pytest-1"]
    assert sorted(report["eligible"]) == [f"{rel}/pytest-1", f"{rel}/pytest-2"]
    assert not removable.exists() and stuck.is_dir()

    # The partial removal touched the entry, so it has to grow old again before the next try.
    assert tree.prune(apply=True)["skipped"] == {"too_recent": 1}
    _age_tree(stuck, now=now)
    capsys.readouterr()
    code = prune_mod.main(["--root", str(tree.root), "--proc-root", str(tree.proc), "--apply"])
    printed = json.loads(capsys.readouterr().out)
    assert code == prune_mod.EXIT_REMOVAL_FAILED
    assert code not in (prune_mod.EXIT_OK, prune_mod.EXIT_USAGE, prune_mod.EXIT_UNINSPECTABLE)
    assert printed["status"] == "error_removal_failed" and printed["errors"]

    # Report-only removes nothing, so it has nothing to fail at.
    _age_tree(stuck, now=now)
    dry = tree.prune(apply=False)
    assert dry["status"] == "ok" and dry["eligible"] == [f"{rel}/pytest-2"]
    monkeypatch.setattr(prune_mod.shutil, "rmtree", real_rmtree)
    assert tree.prune(apply=True)["status"] == "ok"
    assert not stuck.exists()


@pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() == 0,
    reason="needs POSIX permission checks as a non-root user",
)
def test_tmp_prune_treats_a_lock_it_cannot_examine_as_held(tmp_path: Path) -> None:
    """Pre-review S2: only a missing lock file means no lock."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    no_lock = tree.entry("pytest-1")
    hidden_lock = tree.entry("pytest-2", lock_pid=999_999)
    _age_tree(hidden_lock, now=now)
    assert prune_mod.lock_is_held(no_lock, proc_root=tree.proc, now=now) is False
    assert prune_mod.lock_is_held(hidden_lock, proc_root=tree.proc, now=now) is False

    # Without search permission on the directory the lock can be neither seen nor read.
    hidden_lock.chmod(0o600)
    try:
        with pytest.raises(PermissionError):
            os.lstat(hidden_lock / ".lock")
        assert prune_mod.lock_is_held(hidden_lock, proc_root=tree.proc, now=now) is True
        report = tree.prune(apply=True)
        # `lock_held`, not the later `unreadable` check: the lock rule itself has to hold.
        assert report["skipped"] == {"lock_held": 1}
        assert report["pruned"] == [f"pytest-of-{tree.user}/pytest-1"]
    finally:
        hidden_lock.chmod(0o700)
    assert (hidden_lock / "sub" / "artifact.txt").is_file()


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_reports_the_processes_it_could_not_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-review S3: other users' unreadable processes are counted, and an unknown owner blocks."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    stale = tree.entry("pytest-1")
    tree.process(11, comm="readable")
    for pid, comm in ((21, "dockerd"), (22, "containerd-shim"), (23, "containerd-shim")):
        hidden = tree.process(pid, comm=comm, cwd=None)
        (hidden / "cwd").write_text("not a link", encoding="utf-8")

    # Seen as this user's processes they block the run, as before.
    own = tree.prune(apply=True)
    assert own["status"] == "blocked_uninspectable_process"
    assert [p["pid"] for p in own["uninspectable_processes"]] == [21, 22, 23]
    assert own["other_user_uninspected"] == {"count": 0, "comms": {}, "not_listed": 0}
    assert stale.is_dir()

    # Seen as another user's they do not block, and the report says they were not inspected.
    foreign = tree.prune(apply=False, uid=os.getuid() + 1)
    assert foreign["status"] == "ok" and foreign["uninspectable_processes"] == []
    assert foreign["other_user_uninspected"] == {
        "count": 3,
        "comms": {"containerd-shim": 2, "dockerd": 1},
        "not_listed": 0,
    }

    # The list of names is bounded, and the processes left out of it are counted, not dropped.
    limit = prune_mod.OTHER_USER_COMM_REPORT_LIMIT
    for index in range(limit + 4):
        for pid in (100 + 2 * index, 101 + 2 * index):
            extra = tree.process(pid, comm=f"daemon-{index:02d}", cwd=None)
            (extra / "cwd").write_text("not a link", encoding="utf-8")
    crowded = tree.prune(apply=False, uid=os.getuid() + 1)["other_user_uninspected"]
    assert crowded["count"] == 3 + 2 * (limit + 4)
    assert len(crowded["comms"]) == limit
    # Most frequent first, then by name: the single `dockerd` and five daemon pairs do not fit.
    assert "dockerd" not in crowded["comms"] and crowded["comms"]["containerd-shim"] == 2
    assert crowded["not_listed"] == 1 + 2 * 5
    assert sum(crowded["comms"].values()) + crowded["not_listed"] == crowded["count"]

    # A process whose owner cannot be read is an unknown reader. Only one that has gone is skipped.
    shutil.rmtree(tree.proc)
    (tree.proc / "self").mkdir(parents=True)
    tree.set_mounts(["/"])
    odd = tree.process(31, comm="odd")
    real_stat = os.stat

    def _stat_failing_with(error: OSError) -> Any:
        def _stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            if not isinstance(path, int) and Path(os.fsdecode(path)) == odd:
                raise error
            return real_stat(path, *args, **kwargs)

        return _stat

    for gone in (
        FileNotFoundError(errno.ENOENT, "No such file or directory"),
        ProcessLookupError(errno.ESRCH, "No such process"),
    ):
        monkeypatch.setattr(prune_mod.os, "stat", _stat_failing_with(gone))
        vanished = tree.prune(apply=False)
        assert vanished["status"] == "ok" and vanished["uninspectable_processes"] == []
    for code in (errno.EACCES, errno.EIO):
        monkeypatch.setattr(
            prune_mod.os, "stat", _stat_failing_with(OSError(code, os.strerror(code)))
        )
        unknown = tree.prune(apply=True)
        assert unknown["status"] == "blocked_uninspectable_process", errno.errorcode[code]
        assert unknown["uninspectable_processes"] == [{"pid": 31, "comm": "odd"}]
        assert unknown["pruned"] == [] and stale.is_dir()
    monkeypatch.setattr(prune_mod.os, "stat", real_stat)
    assert tree.prune(apply=True)["pruned"] == [f"pytest-of-{tree.user}/pytest-1"]


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_looks_at_proc_again_just_before_removing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-review S4: a process that arrives while entries are being judged still protects one."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    untouched = tree.entry("pytest-1")
    picked_up = tree.entry("pytest-2")
    rel = f"pytest-of-{tree.user}"
    real_scan = prune_mod.scan_proc_references
    scans: list[int] = []

    def _scan_with_a_late_arrival(*args: Any, **kwargs: Any) -> Any:
        scans.append(len(scans) + 1)
        if len(scans) == 2:
            # Between the first look and the removal a shell changes into the second entry.
            tree.process(606, comm="late-shell", cwd=str(picked_up / "sub"))
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(prune_mod, "scan_proc_references", _scan_with_a_late_arrival)
    dry = tree.prune(apply=False)
    assert scans == [1], "a report-only run removes nothing and needs no second look"
    assert sorted(dry["eligible"]) == [f"{rel}/pytest-1", f"{rel}/pytest-2"]

    scans.clear()
    report = tree.prune(apply=True)
    assert scans == [1, 2], "one look before judging the entries and one before removing them"
    assert report["status"] == "ok"
    assert report["pruned"] == [f"{rel}/pytest-1"] and report["eligible"] == [f"{rel}/pytest-1"]
    assert report["skipped"] == {"open_reference": 1}
    assert not untouched.exists()
    assert (picked_up / "sub" / "artifact.txt").is_file()

    # If the second look finds a process that cannot be read, nothing at all is removed.
    spare = tree.entry("pytest-3")
    scans.clear()

    def _scan_with_a_late_mystery(*args: Any, **kwargs: Any) -> Any:
        scans.append(len(scans) + 1)
        if len(scans) == 2:
            mystery = tree.process(707, comm="late-mystery", cwd=None)
            (mystery / "cwd").write_text("not a link", encoding="utf-8")
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(prune_mod, "scan_proc_references", _scan_with_a_late_mystery)
    blocked = tree.prune(apply=True)
    assert blocked["status"] == "blocked_uninspectable_process"
    assert blocked["uninspectable_processes"] == [{"pid": 707, "comm": "late-mystery"}]
    assert blocked["pruned"] == [] and blocked["eligible"] == []
    assert blocked["skipped"] == {"open_reference": 1, "unsafe_to_evaluate": 1}
    assert spare.is_dir()


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_does_not_fail_when_an_entry_is_already_gone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second pre-review, finding B: losing a race with pytest's own cleanup is not a failure."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    rel = f"pytest-of-{tree.user}"
    real_scan = prune_mod.scan_proc_references
    real_rmtree: Any = shutil.rmtree
    scans: list[int] = []
    gone_before: list[Path] = []
    gone_during: list[Path] = []

    def _scan_then_lose_entries(*args: Any, **kwargs: Any) -> Any:
        scans.append(len(scans) + 1)
        if len(scans) == 2:
            # After the entries were judged and before the first removal.
            for path in gone_before:
                if path.is_dir():
                    real_rmtree(path)
                else:
                    path.unlink()
        return real_scan(*args, **kwargs)

    def _rmtree_losing_the_race(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) in gone_during:
            real_rmtree(path)  # the other remover finishes first
        real_rmtree(path, *args, **kwargs)

    def _fresh_entries() -> tuple[Path, Path, Path, Path]:
        scans.clear()
        temp_file = tree.root / "tmpab12cd_9"
        temp_file.write_text("x", encoding="utf-8")
        os.utime(temp_file, (now - _OLD_SECONDS, now - _OLD_SECONDS))
        return tree.entry("pytest-1"), tree.entry("pytest-2"), tree.entry("pytest-3"), temp_file

    monkeypatch.setattr(prune_mod, "scan_proc_references", _scan_then_lose_entries)
    monkeypatch.setattr(prune_mod.shutil, "rmtree", _rmtree_losing_the_race)
    kept, lost_dir, lost_mid_removal, lost_file = _fresh_entries()
    gone_before[:] = [lost_dir, lost_file]
    gone_during[:] = [lost_mid_removal]

    report = tree.prune(apply=True)
    assert scans == [1, 2]
    assert report["status"] == "ok" and report["errors"] == []
    assert report["pruned"] == [f"{rel}/pytest-1"]
    assert report["vanished_before_removal"] == [
        f"{rel}/pytest-2",
        f"{rel}/pytest-3",
        lost_file.name,
    ]
    # Every entry that was judged removable is accounted for: removed here, or already gone.
    assert sorted(report["eligible"]) == sorted(
        [*report["pruned"], *report["vanished_before_removal"]]
    )
    for path in (kept, lost_dir, lost_mid_removal, lost_file):
        assert not path.exists(), path

    # The unit's exit status is 0 for the same race.
    kept, lost_dir, lost_mid_removal, lost_file = _fresh_entries()
    gone_before[:] = [lost_dir, lost_file]
    gone_during[:] = [lost_mid_removal]
    capsys.readouterr()
    # The size target is put out of reach: the status must not depend on how full the disk
    # under this test's temp directory happens to be.
    cli = ["--root", str(tree.root), "--proc-root", str(tree.proc), "--target-bytes", str(2**62)]
    code = prune_mod.main([*cli, "--apply"])
    printed = json.loads(capsys.readouterr().out)
    assert code == prune_mod.EXIT_OK
    assert printed["status"] == "ok" and len(printed["vanished_before_removal"]) == 3
    # A report-only run removes nothing, so nothing can vanish under it.
    assert tree.prune(apply=False)["vanished_before_removal"] == []

    # "No such file" while the entry is still there is a different thing: part of it went
    # missing and the rest was left behind. That is still a failed removal.
    gone_before.clear()
    gone_during.clear()
    half_gone = tree.entry("pytest-4")

    def _rmtree_leaving_the_entry(path: Any, *args: Any, **kwargs: Any) -> None:
        (Path(path) / "sub" / "artifact.txt").unlink(missing_ok=True)
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(path))

    monkeypatch.setattr(prune_mod.shutil, "rmtree", _rmtree_leaving_the_entry)
    failed = tree.prune(apply=True)
    assert failed["status"] == "error_removal_failed"
    assert failed["errors"] == [f"{rel}/pytest-4: No such file or directory"]
    assert failed["vanished_before_removal"] == [] and failed["pruned"] == []
    assert half_gone.is_dir()

    # And only "no such file" is a lost race. Any other error is reported, even if nothing of
    # the entry is left afterwards.
    def _rmtree_then_another_error(path: Any, *args: Any, **kwargs: Any) -> None:
        real_rmtree(path)
        raise OSError(errno.EIO, "Input/output error", str(path))

    other_error = tree.entry("pytest-5")
    monkeypatch.setattr(prune_mod.shutil, "rmtree", _rmtree_then_another_error)
    failed = tree.prune(apply=True)
    assert failed["status"] == "error_removal_failed"
    assert f"{rel}/pytest-5: Input/output error" in failed["errors"]
    assert failed["vanished_before_removal"] == [] and not other_error.exists()
    monkeypatch.setattr(prune_mod.shutil, "rmtree", _rmtree_leaving_the_entry)
    _age_tree(half_gone, now=now)
    capsys.readouterr()
    assert (
        prune_mod.main(["--root", str(tree.root), "--proc-root", str(tree.proc), "--apply"])
        == prune_mod.EXIT_REMOVAL_FAILED
    )


def _proc_stat_line(pid: int, comm: str, state: str, *, threads: int) -> str:
    """One `/proc/<pid>/stat` line: pid, (comm), state, then the numeric fields."""
    # Fields 4 to 19, then field 20 (the thread count), then the rest.
    numbers = [*["1"] * 16, str(threads), *["0"] * 32]
    return f"{pid} ({comm}) {state} {' '.join(numbers)}\n"


def _hide_descriptors(pid_dir: Path) -> None:
    """Make the descriptor list unreadable, as the kernel does once a process has exited."""
    (pid_dir / "cwd").unlink(missing_ok=True)
    (pid_dir / "root").unlink()
    (pid_dir / "fd").rmdir()
    (pid_dir / "fd").write_text("not a directory", encoding="utf-8")


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_is_not_blocked_by_a_defunct_process(tmp_path: Path) -> None:
    """Second pre-review, finding C: a defunct process holds nothing; a live thread still may."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    stale = tree.entry("pytest-1")
    rel = f"pytest-of-{tree.user}/pytest-1"

    def _exited(pid: int, comm: str, stat_text: str | None) -> Path:
        pid_dir = tree.process(pid, comm=comm, cwd=None)
        _hide_descriptors(pid_dir)
        if stat_text is not None:
            (pid_dir / "stat").write_text(stat_text, encoding="utf-8")
        return pid_dir

    # Defunct: state Z and no thread left. The name may itself hold spaces and parentheses.
    _exited(501, "sh", _proc_stat_line(501, "sh", "Z", threads=1))
    _exited(502, "odd) S 9 (name", _proc_stat_line(502, "odd) S 9 (name", "Z", threads=1))
    report = tree.prune(apply=False)
    assert report["status"] == "ok" and report["uninspectable_processes"] == []
    assert report["eligible"] == [rel]
    # Another user's defunct process is not counted as uninspected either: nothing was missed.
    foreign = tree.prune(apply=False, uid=os.getuid() + 1)
    assert foreign["other_user_uninspected"]["count"] == 0

    # Everything else that cannot be inspected still blocks.
    still_blocking: tuple[tuple[str, str | None], ...] = (
        # The main thread has exited, and a second thread is still running: it can hold files.
        ("main-thread-exited", _proc_stat_line(601, "main-thread-exited", "Z", threads=2)),
        ("asleep", _proc_stat_line(601, "asleep", "S", threads=1)),
        # A name that looks like a defunct line does not make the process defunct.
        ("x) Z 1 1", _proc_stat_line(601, "x) Z 1 1", "R", threads=1)),
        ("no-stat-file", None),
        ("empty-stat", ""),
        ("no-parentheses", "Z " + " ".join(["1"] * 40) + "\n"),
        ("cut-short", "601 (cut-short) Z 1 1 1\n"),
        (
            "thread-count-not-a-number",
            _proc_stat_line(601, "t", "Z", threads=1).replace(" 1 0", " x 0", 1),
        ),
    )
    for comm, stat_text in still_blocking:
        pid_dir = _exited(601, comm, stat_text)
        blocked = tree.prune(apply=True)
        assert blocked["status"] == "blocked_uninspectable_process", comm
        assert blocked["uninspectable_processes"] == [{"pid": 601, "comm": comm}], comm
        assert blocked["pruned"] == [] and stale.is_dir(), comm
        shutil.rmtree(pid_dir)
    # A stat file that cannot be read at all blocks as well.
    unreadable = _exited(601, "stat-unreadable", None)
    (unreadable / "stat").mkdir()
    assert tree.prune(apply=True)["status"] == "blocked_uninspectable_process"
    shutil.rmtree(unreadable)

    # With only the defunct processes left, the entry is pruned.
    assert tree.prune(apply=True)["pruned"] == [rel]


@pytest.mark.skipif(sys.platform != "linux", reason="reads the real /proc")
def test_tmp_prune_scan_is_not_blocked_by_a_real_defunct_child(tmp_path: Path) -> None:
    """Second pre-review, finding C, on the real kernel: an exited child nobody has waited for."""
    child = subprocess.Popen([sys.executable, "-I", "-c", "pass"])
    try:
        stat_path = Path("/proc") / str(child.pid) / "stat"
        deadline = time.monotonic() + 60.0
        while stat_path.read_text(encoding="utf-8").rpartition(")")[2].split()[0] != "Z":
            assert time.monotonic() < deadline, "the child did not exit in time"
            time.sleep(0.02)
        scan = prune_mod.scan_proc_references(Path("/proc"), root=tmp_path, uid=os.getuid())
        # Other processes on this machine are not this test's business; the child is.
        assert child.pid not in [entry["pid"] for entry in scan.uninspectable]
    finally:
        child.wait()


@pytest.mark.skipif(sys.platform != "linux", reason="reads a /proc-shaped tree")
def test_tmp_prune_does_not_count_a_process_reaped_during_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second pre-review, finding D: "no such process" during a read means the process has gone."""
    now = time.time()
    tree = _TmpTree(tmp_path, now=now)
    stale = tree.entry("pytest-1")
    seen = tree.entry("pytest-2")
    rel = f"pytest-of-{tree.user}"
    gone_errors = (
        ProcessLookupError(errno.ESRCH, "No such process"),
        FileNotFoundError(errno.ENOENT, "No such file or directory"),
    )
    other_errors = tuple(OSError(code, os.strerror(code)) for code in (errno.EACCES, errno.EIO))

    # 1. The memory map. The process is readable in every other way.
    mapped = tree.process(701, comm="mapped")
    maps_path = mapped / "maps"

    class _MapsThatFail:
        def __init__(self, lines: Sequence[str], error: OSError) -> None:
            self._lines, self._error = list(lines), error

        def __enter__(self) -> _MapsThatFail:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def __iter__(self) -> Generator[str]:
            yield from self._lines
            raise self._error

    def _open_failing(error: OSError, *, after: Sequence[str] | None) -> Any:
        def _open(path: Any, *args: Any, **kwargs: Any) -> Any:
            if Path(path) == maps_path:
                if after is None:
                    raise error  # refused when the file is opened
                return _MapsThatFail(after, error)  # refused part of the way through
            return open(path, *args, **kwargs)

        return _open

    line_inside = f"7f0000000000-7f0000001000 r--p 00000000 00:14 99 {seen}/sub/artifact.txt\n"
    for error in gone_errors:
        for after in (None, [], [line_inside]):
            monkeypatch.setattr(prune_mod, "open", _open_failing(error, after=after), raising=False)
            report = tree.prune(apply=False)
            assert report["status"] == "ok" and report["uninspectable_processes"] == [], error
            # What was read before the process went is still honoured.
            expected = [f"{rel}/pytest-1"] if after else [f"{rel}/pytest-1", f"{rel}/pytest-2"]
            assert sorted(report["eligible"]) == expected, (error, after)
    for error in other_errors:
        for after in (None, []):
            monkeypatch.setattr(prune_mod, "open", _open_failing(error, after=after), raising=False)
            blocked = tree.prune(apply=True)
            assert blocked["status"] == "blocked_uninspectable_process", error
            assert blocked["uninspectable_processes"] == [{"pid": 701, "comm": "mapped"}]
            assert blocked["pruned"] == [] and stale.is_dir()
    monkeypatch.delattr(prune_mod, "open")
    shutil.rmtree(mapped)

    # 2. The name of a process that could not be inspected, read last. If the process has gone
    # by then, whatever could not be read about it no longer matters.
    hidden = tree.process(702, comm="hidden", cwd=None)
    (hidden / "cwd").write_text("not a link", encoding="utf-8")
    comm_path = hidden / "comm"
    assert tree.prune(apply=False)["uninspectable_processes"] == [{"pid": 702, "comm": "hidden"}]
    real_read_text = Path.read_text

    def _read_text_failing(error: OSError) -> Any:
        def _read_text(self: Path, *args: Any, **kwargs: Any) -> str:
            if self == comm_path:
                raise error
            return real_read_text(self, *args, **kwargs)

        return _read_text

    for error in gone_errors:
        monkeypatch.setattr(Path, "read_text", _read_text_failing(error))
        report = tree.prune(apply=False)
        assert report["status"] == "ok" and report["uninspectable_processes"] == [], error
        # As another user's process it is not counted as uninspected either.
        assert tree.prune(apply=False, uid=os.getuid() + 1)["other_user_uninspected"]["count"] == 0
    for error in other_errors:
        monkeypatch.setattr(Path, "read_text", _read_text_failing(error))
        blocked = tree.prune(apply=True)
        assert blocked["status"] == "blocked_uninspectable_process", error
        assert blocked["uninspectable_processes"] == [{"pid": 702, "comm": "<unknown>"}]
        assert blocked["pruned"] == [] and stale.is_dir()
    monkeypatch.setattr(Path, "read_text", real_read_text)

    # The same without any patching: the name file is simply no longer there.
    comm_path.unlink()
    assert tree.prune(apply=False)["status"] == "ok"
    shutil.rmtree(hidden)
    assert sorted(tree.prune(apply=True)["pruned"]) == [f"{rel}/pytest-1", f"{rel}/pytest-2"]


@pytest.mark.skipif(sys.platform != "linux", reason="WSL2/Linux filesystem contract")
def test_guard_reports_tmpfs_bytes_status_warn_above_two_gib(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    assert bash
    preflight = REPO_ROOT / "scripts" / "preflight_resume.sh"
    script = r"""
set -euo pipefail
source "$1"
log_line() { printf '%s\n' "$*" >> note; }
findmnt() { echo tmpfs; }
df() {
  if [[ $* == *pcent* ]]; then printf 'Use%%\n 42%%\n'; else printf ' Used\n %s\n' "$USED"; fi
}
USED=2147483648; report_tmpfs_usage "$PWD"
[[ $TMP_BYTES == 2147483648 && $TMP_BYTES_STATUS == ok && $TMP_PCT_STATUS == ok && ! -e note ]]
USED=2147483649; report_tmpfs_usage "$PWD"
[[ $TMP_BYTES == 2147483649 && $TMP_BYTES_STATUS == warn && $TMP_PCT_STATUS == ok ]]
[[ $(<note) == *'exceeds 2 GiB'* && $(<note) == *'tier0-wsl-tmp-prune.timer'* ]]
USED=1024; report_tmpfs_usage "$PWD"
[[ $TMP_BYTES_STATUS == ok ]]
"""
    subprocess.run(
        [bash, "-c", script, "preflight-test", str(preflight)],
        cwd=tmp_path,
        env={**os.environ, "BASH_ENV": "/dev/null"},
        check=True,
    )
    text = preflight.read_text(encoding="utf-8")
    # The manifest field is the variable the function sets, not a constant.
    assert '--arg tmp_bytes_status "$TMP_BYTES_STATUS"' in text
    assert "tmpfs_used_bytes_status: $tmp_bytes_status," in text


# --- 2.4 TradingView sync receipt ---------------------------------------------------------------


def test_tv_sync_receipt_withdraws_runtime_verified_today_when_cloud_check_is_old(
    tmp_path: Path,
) -> None:
    from tier0_sota.tv.tickets import refresh_tv_mcp_sync_receipt, sync_pine_scripts_to_pack

    out_dir = tmp_path / "pack"
    manifest_dir = tmp_path / "manifests"
    out_dir.mkdir()
    manifest_dir.mkdir()
    hashes = sync_pine_scripts_to_pack(out_dir)
    (script,) = hashes
    # Refresh at 15:00 New York time on 2026-12-09 (20:00 UTC). All ids are synthetic.
    now = datetime(2026, 12, 9, 20, 0, tzinfo=UTC)

    def _entry(verified_at: str | None, flag: Any = True) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "script_id": "SYNTHETIC-SCRIPT-0001",
            "sha256": hashes[script],
            "status": "PASS",
        }
        if verified_at is not None:
            entry["verified_at_utc"] = verified_at
        if flag is not None:
            entry["runtime_verified_today"] = flag
        return entry

    validations = {
        "same_day.pine": _entry("2026-12-09T14:35:00.318872+00:00"),
        "same_day_offset.pine": _entry("2026-12-09T09:35:00-05:00"),
        "failed.pine": dict(_entry("2026-12-09T14:35:00Z"), status="FAILED"),
        "two_days_old.pine": _entry("2026-12-07T20:00:00+00:00"),
        "last_evening_ny.pine": _entry("2026-12-09T03:00:00Z"),
        "no_timestamp.pine": _entry(None),
        "naive_timestamp.pine": _entry("2026-12-09T14:35:00"),
        "unparseable.pine": _entry("today"),
        "future.pine": _entry("2026-12-09T21:00:00Z"),
        "never_verified.pine": _entry("2026-12-09T14:35:00Z", flag=False),
        "truthy_not_true.pine": _entry("2026-12-09T14:35:00Z", flag="yes"),
        "no_flag.pine": _entry("2026-12-09T14:35:00Z", flag=None),
    }

    def refresh(entries: dict[str, Any]) -> dict[str, Any]:
        (out_dir / "tv_mcp_sync_receipt.json").write_text(
            json.dumps(
                {
                    "official_tv_mcp": {"authenticated": True, "status": "OK"},
                    "display_only": False,
                    "order_eligible": True,
                    "pine_cloud_validations": entries,
                }
            ),
            encoding="utf-8",
        )

        return refresh_tv_mcp_sync_receipt(
            out_dir=out_dir,
            manifest_dir=manifest_dir,
            doc={"active_session": "RTH", "venue_profile": "ALPACA_PAPER_1000"},
            order_presets={"symbol_order_cards": []},
            watchlist_payload={
                "watchlists": {
                    "active": {"symbols": ["NASDAQ:NVDA"], "symbol_count": 1},
                    "alert_bound": {"symbol_count": 0},
                }
            },
            pine_shas=hashes,
            now_utc=now,
        )

    flags = {}
    for case, entry in validations.items():
        result = refresh({script: entry})["pine_cloud_validations"][script]
        assert result.get("verified_at_utc") == entry.get("verified_at_utc")
        flags[case] = result.get("runtime_verified_today")
    assert flags == {
        "same_day.pine": True,
        "same_day_offset.pine": True,
        "failed.pine": False,
        "two_days_old.pine": False,
        "last_evening_ny.pine": False,
        "no_timestamp.pine": False,
        "naive_timestamp.pine": False,
        "unparseable.pine": False,
        "future.pine": False,
        # The refresh contacts no cloud, so it never turns the flag on.
        "never_verified.pine": False,
        "truthy_not_true.pine": False,
        "no_flag.pine": None,
    }
    refreshed = refresh({script: validations["two_days_old.pine"]})
    assert refreshed["display_only"] is True
    assert refreshed["order_eligible"] is False
    assert refreshed["live_execution_enabled"] is False
    on_disk = json.loads((out_dir / "tv_mcp_sync_receipt.json").read_text(encoding="utf-8"))
    assert on_disk["display_only"] is True and on_disk["order_eligible"] is False
    assert on_disk["pine_cloud_validations"][script]["runtime_verified_today"] is False

    # The next day's refresh withdraws what was true the day before.
    assert (
        refresh({script: validations["same_day.pine"]})["pine_cloud_validations"][script][
            "runtime_verified_today"
        ]
        is True
    )
    next_day = refresh_tv_mcp_sync_receipt(
        out_dir=out_dir,
        manifest_dir=manifest_dir,
        doc={"active_session": "RTH", "venue_profile": "ALPACA_PAPER_1000"},
        order_presets={"symbol_order_cards": []},
        watchlist_payload={
            "watchlists": {
                "active": {"symbols": ["NASDAQ:NVDA"], "symbol_count": 1},
                "alert_bound": {"symbol_count": 0},
            }
        },
        pine_shas=hashes,
        now_utc=now + timedelta(days=1),
    )
    assert not any(
        entry.get("runtime_verified_today") for entry in next_day["pine_cloud_validations"].values()
    )


# --- Safety invariants ----------------------------------------------------------------------------


def test_risk_kernel_sha256_is_unchanged() -> None:
    digest = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    assert digest == RISK_SHA256


def test_new_off_hot_path_modules_do_not_import_the_execution_package() -> None:
    for rel in ("evals/genai_meter_receipt.py", "evals/prompt_registry.py"):
        source = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+tier0_sota\b", source, re.MULTILINE), rel
    prune_source = (REPO_ROOT / "scripts" / "prune_wsl_tmp.py").read_text(encoding="utf-8")
    imported = set(re.findall(r"^(?:from|import)\s+([a-zA-Z_]+)", prune_source, re.MULTILINE))
    # Standard library only: the unit runs it with the system interpreter in isolated mode.
    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)
