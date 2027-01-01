"""Item 736 regression tests: edgar_catalyst_workflow fixes, Dagster schedules, & OTel gen_ai."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import evals.edgar_catalyst_workflow as wf_mod
import pytest
import scripts.run_promptfoo_live as pf_mod
import yaml
from dagster import AssetsDefinition, DefaultScheduleStatus
from evals.advisory_contract import CatalystTriageBrief
from evals.decimal_meter import DailyBudgetExceededError, compute_prompt_cache_telemetry
from evals.edgar_catalyst_workflow import (
    DEFAULT_MLFLOW_URI,
    FRAMEWORK_LABEL,
    WorkflowRunConfig,
    _emit_otel_and_mlflow,
    build_submit_model_settings,
    resolve_live_mlflow_tracking_uri,
    run_edgar_catalyst_workflow,
)
from evals.prompt_cache_bank import SecFilingDigest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tier0_sota.definitions import (
    EXPECTED_RISK_SHA256,
    daily_compounding_reflection_schedule,
    daily_frontier_and_parity_schedule,
    defs,
    promptfoo_regression_job,
    pydantic_dbos_edgar_catalyst_job,
    weekday_promptfoo_regression_schedule,
    weekday_pydantic_dbos_edgar_catalyst_schedule,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_digest() -> SecFilingDigest:
    return SecFilingDigest(
        filing_id="acc-20260924-001",
        ticker="NVDA",
        form_type="8-K",
        filing_date="2026-09-24",
        excerpt_text="NVDA filed a pre-wall 8-K on 2026-09-24 with zero dilution.",
        company_name="NVIDIA Corp",
        cik="0001045810",
        items=("Item 2.02",),
    )


def _sample_brief_dict() -> dict[str, Any]:
    return {
        "cik": "0001045810",
        "accession": "acc-20260924-001",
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


def _collect_counter_points(
    reader: InMemoryMetricReader,
) -> dict[str, list[tuple[dict[str, Any], float]]]:
    data = reader.get_metrics_data()
    out: dict[str, list[tuple[dict[str, Any], float]]] = {}
    if data is None:
        return out
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                pts = out.setdefault(metric.name, [])
                for dp in metric.data.data_points:
                    if isinstance(dp, NumberDataPoint):
                        pts.append((dict(dp.attributes or {}), float(dp.value)))
    return out


def test_edgar_workflow_three_live_wiring_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MLflow :15000 default, PromptedOutput(CatalystTriageBrief), and no temperature."""
    # Fix 1: DEFAULT_MLFLOW_URI == http://127.0.0.1:15000 (preserving MLFLOW_TRACKING_URI override).
    assert DEFAULT_MLFLOW_URI == "http://127.0.0.1:15000"
    assert pf_mod.DEFAULT_MLFLOW_URI == "http://127.0.0.1:15000"
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert resolve_live_mlflow_tracking_uri() == "http://127.0.0.1:15000"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000/")
    assert resolve_live_mlflow_tracking_uri() == "http://mlflow:5000"
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    # Fix 3: AnthropicModelSettings sets max_tokens, no temperature; default single-shot omits
    # instruction cache while explicit cache_instructions_ttl="1h" preserves 1h batch caching.
    default_cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="anthropic",
        model="claude-opus-5-6",
        max_output_tokens=768,
        state_dir=tmp_path / "state-default",
    )
    pytest.importorskip("pydantic_ai.models.anthropic")
    default_settings = build_submit_model_settings(default_cfg)
    assert default_settings["max_tokens"] == 768
    assert "anthropic_cache_instructions" not in default_settings
    assert "temperature" not in default_settings

    cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="anthropic",
        model="claude-opus-5-6",
        max_output_tokens=768,
        state_dir=tmp_path / "state",
        cache_instructions_ttl="1h",
        is_single_shot_cold_cache=False,
    )
    settings = build_submit_model_settings(cfg)
    assert settings["max_tokens"] == 768
    assert settings["anthropic_cache_instructions"] == "1h"
    assert "temperature" not in settings

    # Fix 2 & 3 end-to-end inside _run_submit_step_impl via Agent spy.
    pydantic_ai_mod = pytest.importorskip("pydantic_ai")
    prompted_output_cls = pydantic_ai_mod.PromptedOutput
    captured: dict[str, Any] = {}

    class _SpyAgent:
        def __init__(self, *, model: Any, output_type: Any, retries: int, system_prompt: str):
            captured["model"] = model
            captured["output_type"] = output_type
            captured["retries"] = retries
            captured["system_prompt"] = system_prompt

        def run_sync(self, prompt: str, *, model_settings: Any = None) -> Any:
            captured["prompt"] = prompt
            captured["model_settings"] = model_settings
            brief = CatalystTriageBrief.model_validate(_sample_brief_dict())
            usage = SimpleNamespace(
                input_tokens=600,
                output_tokens=120,
                cache_read_tokens=200,
                cache_write_tokens=100,
                unmeasured_requests=0,
            )
            return SimpleNamespace(output=brief, usage=usage)

    orig_import = wf_mod.importlib.import_module

    def _patched_import(name: str, package: str | None = None) -> Any:
        mod = orig_import(name, package)
        if name == "pydantic_ai":
            return SimpleNamespace(Agent=_SpyAgent, PromptedOutput=prompted_output_cls)
        return mod

    monkeypatch.setattr(wf_mod.importlib, "import_module", _patched_import)

    res = run_edgar_catalyst_workflow(
        _sample_digest(),
        cfg,
        model_override=pytest.importorskip("pydantic_ai.models.test").TestModel(),
        mlflow_logger=lambda _payload: ("10", "run-736"),
        use_dbos=False,
    )
    assert res["status"] == "OK"
    assert isinstance(captured["output_type"], prompted_output_cls)
    assert captured["output_type"].outputs is CatalystTriageBrief
    assert captured["retries"] == 0
    assert captured["model_settings"]["max_tokens"] == 768
    assert captured["model_settings"]["anthropic_cache_instructions"] == "1h"
    assert "temperature" not in captured["model_settings"]


def test_otel_genai_token_and_cost_counters_both_frameworks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify gen_ai_client_token_usage and gen_ai_client_cost_usd counters with required labels."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    brief = CatalystTriageBrief.model_validate(_sample_brief_dict())
    telemetry = compute_prompt_cache_telemetry(
        {
            "input_tokens": 500,
            "output_tokens": 125,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 200,
        },
        provider="anthropic",
        model="claude-opus-5-6",
        is_batch=False,
        cache_ttl="1h",
        daily_budget_usd=Decimal("2.00"),
    )
    assert telemetry.estimated_total_cost_usd is not None

    span_exp = InMemorySpanExporter()
    metric_reader = InMemoryMetricReader()
    obs = _emit_otel_and_mlflow(
        config=WorkflowRunConfig(
            daily_budget_usd=Decimal("2.00"),
            provider="anthropic",
            model="claude-opus-5-6",
            emit_live_telemetry=False,
        ),
        telemetry=telemetry,
        idem_digest="f" * 64,
        brief=brief,
        span_exporter=span_exp,
        metric_reader=metric_reader,
        mlflow_logger=lambda _payload: ("11", "run-otel-edgar"),
    )
    assert obs["mlflow_tracking_uri"] == "http://127.0.0.1:15000"
    assert obs["otel_metrics_flushed"] is True

    spans = span_exp.get_finished_spans()
    assert len(spans) == 1
    span_attrs = dict(spans[0].attributes or {})
    assert span_attrs["noesis.framework"] == FRAMEWORK_LABEL == "pydantic_ai_dbos"
    assert span_attrs["gen_ai.system"] == "anthropic"

    pts = _collect_counter_points(metric_reader)
    assert "gen_ai_client_token_usage" in pts
    assert "gen_ai_client_cost_usd" in pts

    tok_by_type = {
        attrs["gen_ai.token.type"]: (attrs, val) for attrs, val in pts["gen_ai_client_token_usage"]
    }
    assert tok_by_type["input"][1] == 1000.0
    assert tok_by_type["output"][1] == 125.0
    assert tok_by_type["cache_read"][1] == 300.0
    assert tok_by_type["cache_creation"][1] == 200.0
    for token_type in ("input", "output", "cache_read", "cache_creation"):
        attrs = tok_by_type[token_type][0]
        assert attrs["gen_ai.system"] == "anthropic"
        assert attrs["gen_ai.request.model"] == "claude-opus-5-6"
        assert attrs["noesis.framework"] == "pydantic_ai_dbos"

    cost_pts = pts["gen_ai_client_cost_usd"]
    assert len(cost_pts) == 1
    cost_attrs, cost_val = cost_pts[0]
    assert cost_val == pytest.approx(float(telemetry.estimated_total_cost_usd))
    assert cost_attrs["gen_ai.system"] == "anthropic"
    assert cost_attrs["gen_ai.token.type"] == "total"
    assert cost_attrs["gen_ai.request.model"] == "claude-opus-5-6"
    assert cost_attrs["noesis.framework"] == "pydantic_ai_dbos"

    # Promptfoo runner emits the same two counters with noesis.framework="promptfoo".
    pf_span_exp = InMemorySpanExporter()
    pf_metric_reader = InMemoryMetricReader()
    pf_summary = {
        "total_cases": 2,
        "passed_cases": 2,
        "failed_cases": 0,
        "pass_rate": 1.0,
        "telemetry": telemetry.to_dict(),
    }
    pf_obs = pf_mod.emit_promptfoo_telemetry(
        pf_summary,
        provider="anthropic",
        model="claude-opus-5-6",
        emit_live=False,
        span_exporter=pf_span_exp,
        metric_reader=pf_metric_reader,
    )
    assert pf_obs["mlflow_tracking_uri"] == "http://127.0.0.1:15000"
    assert pf_obs["otel_metrics_flushed"] is True
    pf_pts = _collect_counter_points(pf_metric_reader)
    pf_tok = {
        attrs["gen_ai.token.type"]: (attrs, val)
        for attrs, val in pf_pts["gen_ai_client_token_usage"]
    }
    assert pf_tok["input"][0]["noesis.framework"] == "promptfoo"
    assert pf_tok["output"][0]["noesis.framework"] == "promptfoo"
    assert len(pf_pts["gen_ai_client_cost_usd"]) == 1
    assert pf_pts["gen_ai_client_cost_usd"][0][0]["noesis.framework"] == "promptfoo"


def test_dagster_weekday_schedules_registered_and_non_regressing() -> None:
    """Verify both weekday schedules are registered with safe crons & STOPPED default."""
    schedules_by_name = {s.name: s for s in (defs.schedules or [])}
    jobs_by_name = {j.name: j for j in defs.resolve_all_job_defs()}

    # Existing schedules and exact 12 assets preserved intact.
    assert daily_compounding_reflection_schedule.default_status == DefaultScheduleStatus.RUNNING
    assert daily_compounding_reflection_schedule.cron_schedule == "0 21 * * 1-5"
    assert daily_frontier_and_parity_schedule.default_status == DefaultScheduleStatus.STOPPED
    asset_names = [
        a.key.to_user_string() for a in (defs.assets or []) if isinstance(a, AssetsDefinition)
    ]
    assert len(asset_names) == 12

    # New Item 736 schedules & jobs registered.
    assert "weekday_pydantic_dbos_edgar_catalyst_schedule" in schedules_by_name
    assert "weekday_promptfoo_regression_schedule" in schedules_by_name
    assert "pydantic_dbos_edgar_catalyst_job" in jobs_by_name
    assert "promptfoo_regression_job" in jobs_by_name

    for sched, expected_cron, expected_job in (
        (
            weekday_pydantic_dbos_edgar_catalyst_schedule,
            "15 17 * * 1-5",
            "pydantic_dbos_edgar_catalyst_job",
        ),
        (
            weekday_promptfoo_regression_schedule,
            "30 17 * * 1-5",
            "promptfoo_regression_job",
        ),
    ):
        assert sched.default_status == DefaultScheduleStatus.STOPPED
        assert sched.cron_schedule == expected_cron
        assert sched.execution_timezone == "America/New_York"
        assert sched.job_name == expected_job
        minute_s, hour_s, dom, month, dow = str(sched.cron_schedule).split()
        assert (dom, month, dow) == ("*", "*", "1-5")
        cron_minutes = int(hour_s) * 60 + int(minute_s)
        # Strictly after RTH close (16:00 ET) and outside 18:00-20:30 ET live exclusion window.
        assert cron_minutes >= 16 * 60
        assert not (18 * 60 <= cron_minutes <= 20 * 60 + 30)


def test_dagster_edgar_and_promptfoo_jobs_passing_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify passing atomic receipts and fail-closed budget/credential/live-safety guards."""
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD", raising=False)
    monkeypatch.delenv("TIER0_PROMPTFOO_DAILY_BUDGET_USD", raising=False)
    monkeypatch.delenv("TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Both jobs default to Google since Item 827. This test is about the Anthropic path, so it
    # selects it in the run config where it used to rely on the default.
    anthropic = {"config": {"provider": "anthropic", "model": "claude-opus-5-6"}}
    edgar_config = {"ops": {"pydantic_dbos_edgar_catalyst_op": anthropic}}
    promptfoo_config = {"ops": {"promptfoo_regression_op": anthropic}}

    # 1. Fail-closed on missing daily budget cap.
    with pytest.raises(DailyBudgetExceededError):
        pydantic_dbos_edgar_catalyst_job.execute_in_process(run_config=edgar_config)
    with pytest.raises(DailyBudgetExceededError):
        promptfoo_regression_job.execute_in_process(run_config=promptfoo_config)

    # 2. Fail-closed on zero/negative budget cap.
    monkeypatch.setenv("TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD", "0")
    with pytest.raises(DailyBudgetExceededError):
        pydantic_dbos_edgar_catalyst_job.execute_in_process(run_config=edgar_config)
    monkeypatch.setenv("TIER0_PROMPTFOO_DAILY_BUDGET_USD", "-1.00")
    with pytest.raises(DailyBudgetExceededError):
        promptfoo_regression_job.execute_in_process(run_config=promptfoo_config)

    # 3. Fail-closed on missing banked-API credential (zero paid-card fallback / silent fake-green).
    monkeypatch.setenv("TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD", "1.00")
    monkeypatch.setenv("TIER0_PROMPTFOO_DAILY_BUDGET_USD", "2.00")
    with pytest.raises(PermissionError, match="ANTHROPIC_API_KEY"):
        pydantic_dbos_edgar_catalyst_job.execute_in_process(run_config=edgar_config)
    with pytest.raises(PermissionError, match="ANTHROPIC_API_KEY"):
        promptfoo_regression_job.execute_in_process(run_config=promptfoo_config)

    # 4. Fail-closed on LIVE_EXECUTION_ENABLED=true.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-banked-key-not-real")
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    with pytest.raises(PermissionError, match="LIVE_EXECUTION_ENABLED"):
        pydantic_dbos_edgar_catalyst_job.execute_in_process(run_config=edgar_config)
    with pytest.raises(PermissionError, match="LIVE_EXECUTION_ENABLED"):
        promptfoo_regression_job.execute_in_process(run_config=promptfoo_config)
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")

    # 5. Fail-closed on $25 pool floor breach (headroom <= 0).
    monkeypatch.setenv("TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD", "0")
    with pytest.raises(DailyBudgetExceededError, match="USD 25.00"):
        pydantic_dbos_edgar_catalyst_job.execute_in_process(run_config=edgar_config)
    with pytest.raises(DailyBudgetExceededError, match="USD 25.00"):
        promptfoo_regression_job.execute_in_process(run_config=promptfoo_config)
    monkeypatch.setenv("TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD", "10.00")

    from tests.test_item827_google_meter_and_jobs import _write_test_filing

    _write_test_filing(tmp_path)
    # 6. Passing execution for pydantic_dbos_edgar_catalyst_job (mocked runner, zero network).
    captured_edgar: dict[str, Any] = {}

    def _fake_edgar_runner(
        digest: SecFilingDigest, config: WorkflowRunConfig, *, use_dbos: bool = True
    ) -> dict[str, Any]:
        captured_edgar["digest"] = digest
        captured_edgar["config"] = config
        captured_edgar["use_dbos"] = use_dbos
        expected_idem = wf_mod.compute_filing_idempotency_digest(
            digest, provider=config.provider, model=config.model, allow_postwall_live=False
        )
        return {
            "schema_version": "tier0.edgar-catalyst-workflow.v1",
            "status": "OK",
            "deduplicated": False,
            "filing_id": digest.filing_id,
            "run_id": config.run_id,
            "idempotency_digest_sha256": expected_idem,
            "dbos_workflow_id": expected_idem,
            "advisory_only": True,
            "order_eligible": False,
            "brief": {**_sample_brief_dict(), "accession": digest.filing_id},
            "stop_flags": [],
            "observability": {
                "mlflow_tracking_uri": config.mlflow_tracking_uri,
                "otel_traces_url": config.otel_traces_url,
                "otel_metrics_url": config.otel_metrics_url,
            },
        }

    monkeypatch.setattr(wf_mod, "run_edgar_catalyst_workflow", _fake_edgar_runner)
    edgar_res = pydantic_dbos_edgar_catalyst_job.execute_in_process(run_config=edgar_config)
    assert edgar_res.success is True
    assert captured_edgar["use_dbos"] is True
    assert captured_edgar["config"].allow_postwall_live is False
    assert captured_edgar["config"].mlflow_tracking_uri == "http://127.0.0.1:15000"
    assert captured_edgar["config"].otel_traces_url == "http://127.0.0.1:4318/v1/traces"
    assert captured_edgar["config"].otel_metrics_url == "http://127.0.0.1:4318/v1/metrics"
    assert captured_edgar["config"].emit_live_telemetry is True
    edgar_receipt_file = (
        tmp_path / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    assert edgar_receipt_file.is_file()
    edgar_receipt = json.loads(edgar_receipt_file.read_text(encoding="utf-8"))
    assert edgar_receipt["status"] == "OK"
    assert edgar_receipt["fit_cutoff_iso"] == "2026-10-01"
    assert edgar_receipt["pool_floor_usd"] == "25.00"
    assert edgar_receipt["card_liability_usd"] == "0.00"
    assert edgar_receipt["order_eligible"] is False

    # 7. Passing execution + fail-closed status gate for promptfoo_regression_job.
    captured_pf: dict[str, Any] = {}

    def _fake_promptfoo_ok(**kwargs: Any) -> dict[str, Any]:
        captured_pf.update(kwargs)
        return {
            "status": "OK",
            "offline": False,
            "summary": {"total_cases": 40, "passed_cases": 40, "failed_cases": 0},
            "observability": {"otel_flush_ok": True},
        }

    monkeypatch.setattr(pf_mod, "run_promptfoo_suite", _fake_promptfoo_ok)
    pf_res = promptfoo_regression_job.execute_in_process(run_config=promptfoo_config)
    assert pf_res.success is True
    assert captured_pf["offline"] is False
    assert captured_pf["emit_live_telemetry"] is True
    assert captured_pf["mlflow_uri"] == "http://127.0.0.1:15000"
    assert captured_pf["otel_traces_url"] == "http://127.0.0.1:4318/v1/traces"
    assert captured_pf["otel_metrics_url"] == "http://127.0.0.1:4318/v1/metrics"
    pf_receipt_file = tmp_path / "manifests" / "weekday_promptfoo_regression_receipt.json"
    assert pf_receipt_file.is_file()
    pf_receipt = json.loads(pf_receipt_file.read_text(encoding="utf-8"))
    assert pf_receipt["status"] == "OK"
    assert pf_receipt["promptfoo_disable_telemetry"] == "1"
    assert pf_receipt["promptfoo_disable_update"] == "1"

    # Non-OK Promptfoo status MUST fail closed (raise RuntimeError, never silent green).
    monkeypatch.setattr(
        pf_mod,
        "run_promptfoo_suite",
        lambda **_kw: {"status": "REGRESSION_FAILED", "summary": {"failed_cases": 2}},
    )
    with pytest.raises(RuntimeError, match="REGRESSION_FAILED"):
        promptfoo_regression_job.execute_in_process(run_config=promptfoo_config)


def test_otel_collector_prometheus_pipeline_and_risk_kernel_sha256() -> None:
    """Verify OTel :4318 -> :9464 -> Prometheus :19090, traces -> mlflow:5000, & risk SHA."""
    otel_cfg = yaml.safe_load(
        (REPO_ROOT / "docker" / "otel-collector-config.yaml").read_text(encoding="utf-8")
    )
    assert otel_cfg["receivers"]["otlp"]["protocols"]["http"]["endpoint"] == "0.0.0.0:4318"
    metrics_pipe = otel_cfg["service"]["pipelines"]["metrics"]
    assert "otlp" in metrics_pipe["receivers"]
    assert "prometheus" in metrics_pipe["exporters"]
    # Zero attribute-dropping or filtering processors in metrics pipeline.
    assert all(
        "filter" not in proc and "attributes" not in proc for proc in metrics_pipe["processors"]
    )
    prom_exp = otel_cfg["exporters"]["prometheus"]
    assert prom_exp["endpoint"] == "0.0.0.0:9464"
    assert prom_exp["enable_open_metrics"] is True

    # Traces pipeline preserved -> http://mlflow:5000/v1/traces.
    traces_pipe = otel_cfg["service"]["pipelines"]["traces"]
    assert traces_pipe["receivers"] == ["otlp"]
    assert traces_pipe["exporters"] == ["otlp_http/mlflow"]
    assert otel_cfg["exporters"]["otlp_http/mlflow"]["traces_endpoint"] == (
        "http://mlflow:5000/v1/traces"
    )

    # Prometheus scrapes telemetry-exporter:9464.
    prom_cfg = yaml.safe_load((REPO_ROOT / "docker" / "prometheus.yml").read_text(encoding="utf-8"))
    scrape_targets = [
        target
        for job in prom_cfg.get("scrape_configs", [])
        for sc in job.get("static_configs", [])
        for target in sc.get("targets", [])
    ]
    assert "telemetry-exporter:9464" in scrape_targets

    # Docker Compose port mappings & Dagster OTel endpoint wiring.
    compose_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "compose.sota.yml").read_text(encoding="utf-8")
    )
    svcs = compose_doc["services"]
    assert "127.0.0.1:4318:4318" in svcs["telemetry-exporter"]["ports"]
    assert "127.0.0.1:9464:9464" in svcs["telemetry-exporter"]["ports"]
    assert "127.0.0.1:19090:9090" in svcs["prometheus"]["ports"]
    assert "127.0.0.1:15000:5000" in svcs["mlflow"]["ports"]
    assert (
        svcs["dagster-code-server"]["environment"]["OTEL_EXPORTER_OTLP_ENDPOINT"]
        == "http://telemetry-exporter:4318"
    )
    assert (
        svcs["dagster-daemon"]["environment"]["OTEL_EXPORTER_OTLP_ENDPOINT"]
        == "http://telemetry-exporter:4318"
    )

    # Immutable risk.py SHA-256 unchanged.
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256

    # Verify OTel collector memory/filelog/queue bounds and Prometheus OTel/gen_ai rules.
    mem_lim = otel_cfg["processors"]["memory_limiter"]
    assert mem_lim["check_interval"] == "1s"
    collector = svcs["telemetry-exporter"]
    assert collector["mem_limit"].endswith("m")
    container_mib = int(collector["mem_limit"][:-1])
    hard = mem_lim["limit_mib"]
    spike = mem_lim["spike_limit_mib"]
    assert container_mib <= 1024
    assert hard * 5 == container_mib * 4
    assert spike * 5 == hard
    assert hard - spike > 563  # Headroom above the previous peak RSS in MiB.
    assert [v for v in collector["environment"] if v.startswith("GOMEMLIMIT=")] == [
        f"GOMEMLIMIT={hard - spike}MiB"
    ]

    filelog = otel_cfg["receivers"]["filelog"]
    assert filelog["retry_on_failure"]["enabled"] is True
    assert filelog["max_log_size"] == "64KiB"
    assert 0 < filelog["max_concurrent_files"] <= 4
    assert filelog["poll_interval"] == "5s"

    assert 0 < otel_cfg["processors"]["batch"]["send_batch_max_size"] <= 512
    assert 0 < otel_cfg["processors"]["batch/logs"]["send_batch_max_size"] <= 256
    assert 0 < otel_cfg["processors"]["batch/mlflow"]["send_batch_max_size"] <= 128
    assert otel_cfg["exporters"]["otlp_http/loki"]["sending_queue"]["enabled"] is False
    mlflow_sq = otel_cfg["exporters"]["otlp_http/mlflow"]["sending_queue"]
    assert mlflow_sq["enabled"] is True
    assert mlflow_sq["sizer"] == "bytes"
    assert 0 < mlflow_sq["queue_size"] <= 8388608

    pipelines = otel_cfg["service"]["pipelines"]
    for pname in ("metrics", "logs", "logs/filelog", "traces"):
        assert "memory_limiter" in pipelines[pname]["processors"]
    assert "batch/logs" in pipelines["logs"]["processors"]
    assert pipelines["logs/filelog"]["receivers"] == ["filelog"]
    assert not any(proc.startswith("batch") for proc in pipelines["logs/filelog"]["processors"])
    assert "memory_limiter" not in pipelines["metrics/self"]["processors"]
    assert "prometheus" in pipelines["metrics/self"]["receivers"]

    rules_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "prometheus_rules.yml").read_text(encoding="utf-8")
    )
    rules_by_alert = {
        r["alert"]: r
        for grp in rules_doc.get("groups", [])
        for r in grp.get("rules", [])
        if "alert" in r
    }
    record_by_name = {
        r["record"]: r
        for grp in rules_doc.get("groups", [])
        for r in grp.get("rules", [])
        if "record" in r
    }
    assert {
        "Tier0OtelCollectorTargetDown",
        "Tier0OtelCollectorMemoryRefusingData",
        "Tier0OtelCollectorExporterSendFailed",
        "Tier0OtelCollectorTelemetryMissing",
        "Tier0OtelCollectorHighMemoryRss",
    }.issubset(rules_by_alert.keys())
    assert 'exported_job=""' in str(rules_by_alert["Tier0OtelCollectorTargetDown"]["expr"])
    rss = rules_by_alert["Tier0OtelCollectorHighMemoryRss"]
    assert rss["expr"].endswith(f" > {container_mib * 1024**2 * 3 // 4}")
    assert f"{container_mib} MiB" in rss["annotations"]["summary"]
    # The workstation memory alert reads a metric that the collector leaves off by default.
    memory_metrics = otel_cfg["receivers"]["host_metrics"]["scrapers"]["memory"]["metrics"]
    assert memory_metrics["system.memory.utilization"]["enabled"] is True
    # Compare the whole rule: without `100 *`, for example, it could never fire.
    assert rules_by_alert["Tier0WorkstationHighMemoryUsed"]["expr"] == (
        '100 * max(system_memory_utilization_ratio{state="used"}) > 85'
    )
    refusal_expr = str(rules_by_alert["Tier0OtelCollectorMemoryRefusingData"]["expr"])
    assert "absent(" not in refusal_expr
    assert "otelcol_processor_memory_limiter_refused_log_records_total" in refusal_expr
    assert "otelcol_processor_memory_limiter_refused_metric_points_total" in refusal_expr
    assert "otelcol_receiver_refused_spans_total" in refusal_expr
    assert "otelcol_processor_memory_limiter_refused_spans_total" in refusal_expr
    assert "offset 5m" in refusal_expr
    assert "spans" in str(
        rules_by_alert["Tier0OtelCollectorMemoryRefusingData"]["annotations"]["summary"]
    )
    exporter_fail_expr = str(rules_by_alert["Tier0OtelCollectorExporterSendFailed"]["expr"])
    for metric in (
        "otelcol_exporter_send_failed_log_records_total",
        "otelcol_exporter_send_failed_metric_points_total",
        "otelcol_exporter_send_failed_spans_total",
        "otelcol_exporter_enqueue_failed_log_records_total",
        "otelcol_exporter_enqueue_failed_metric_points_total",
        "otelcol_exporter_enqueue_failed_spans_total",
    ):
        assert metric in exporter_fail_expr
    assert "offset 5m" in exporter_fail_expr
    prom_tests_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "prometheus_genai.test.yml").read_text(encoding="utf-8")
    )
    expected_refusal_metrics = {
        "otelcol_receiver_refused_log_records_total",
        "otelcol_receiver_refused_metric_points_total",
        "otelcol_receiver_refused_spans_total",
        "otelcol_processor_memory_limiter_refused_log_records_total",
        "otelcol_processor_memory_limiter_refused_metric_points_total",
        "otelcol_processor_memory_limiter_refused_spans_total",
    }
    expected_exporter_metrics = {
        "otelcol_exporter_send_failed_log_records_total",
        "otelcol_exporter_send_failed_metric_points_total",
        "otelcol_exporter_send_failed_spans_total",
        "otelcol_exporter_enqueue_failed_log_records_total",
        "otelcol_exporter_enqueue_failed_metric_points_total",
        "otelcol_exporter_enqueue_failed_spans_total",
    }
    positive_series_by_alert: dict[str, set[str]] = {
        "Tier0OtelCollectorMemoryRefusingData": set(),
        "Tier0OtelCollectorExporterSendFailed": set(),
    }
    negative_controls_by_alert: dict[str, int] = {
        "Tier0OtelCollectorMemoryRefusingData": 0,
        "Tier0OtelCollectorExporterSendFailed": 0,
    }
    for case in prom_tests_doc.get("tests", []):
        series_names = {
            str(entry["series"]).split("{", 1)[0].strip() for entry in case.get("input_series", [])
        }
        for alert_check in case.get("alert_rule_test", []):
            aname = str(alert_check.get("alertname", ""))
            if aname not in positive_series_by_alert:
                continue
            exp_alerts = alert_check.get("exp_alerts") or []
            if exp_alerts:
                positive_series_by_alert[aname].update(series_names)
            else:
                negative_controls_by_alert[aname] += 1
    assert expected_refusal_metrics.issubset(
        positive_series_by_alert["Tier0OtelCollectorMemoryRefusingData"]
    )
    assert expected_exporter_metrics.issubset(
        positive_series_by_alert["Tier0OtelCollectorExporterSendFailed"]
    )
    assert negative_controls_by_alert["Tier0OtelCollectorMemoryRefusingData"] >= 1
    assert negative_controls_by_alert["Tier0OtelCollectorExporterSendFailed"] >= 1
    assert "absent(otelcol_process_memory_rss" in str(
        rules_by_alert["Tier0OtelCollectorTelemetryMissing"]["expr"]
    )
    for rec_name in (
        "tier0:gen_ai_client_operation_duration_snapshot_p50_seconds",
        "tier0:gen_ai_client_operation_duration_snapshot_p95_seconds",
    ):
        assert rec_name in record_by_name
        assert "last_over_time(" in str(record_by_name[rec_name]["expr"])

    prom_cfg = yaml.safe_load((REPO_ROOT / "docker" / "prometheus.yml").read_text(encoding="utf-8"))
    for job in prom_cfg.get("scrape_configs", []):
        for sc in job.get("static_configs", []):
            for tgt in sc.get("targets", []):
                assert ":20128" not in str(tgt), (job, tgt)
