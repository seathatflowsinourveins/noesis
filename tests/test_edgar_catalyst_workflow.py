"""Passing and rejecting offline tests for evals/edgar_catalyst_workflow.py."""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import evals.edgar_catalyst_workflow as wf_mod
import pytest
from evals.advisory_contract import AdvisoryDirective, CatalystTriageBrief
from evals.decimal_meter import DailyBudgetExceededError, compute_prompt_cache_telemetry
from evals.edgar_catalyst_workflow import (
    WorkflowRunConfig,
    _emit_otel_and_mlflow,
    compute_filing_idempotency_digest,
    extract_usage_for_decimal_meter,
    resolve_live_mlflow_tracking_uri,
    run_edgar_catalyst_workflow,
)
from evals.pit_seal import PreWallViolationError
from evals.prompt_cache_bank import SecFilingDigest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_digest(filing_date: str = "2026-09-24") -> SecFilingDigest:
    return SecFilingDigest(
        filing_id="acc-20260924-001",
        ticker="NVDA",
        form_type="8-K",
        filing_date=filing_date,
        excerpt_text="NVDA filed an 8-K on 2026-09-24 disclosing zero dilution.",
        company_name="NVIDIA Corp",
        cik="0001045810",
        items=("Item 2.02",),
    )


def _mock_brief_args() -> dict[str, Any]:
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


def test_edgar_catalyst_workflow_passing_dbos_testmodel_and_dedup(tmp_path: Path) -> None:
    pytest.importorskip("dbos")
    test_model_cls = pytest.importorskip("pydantic_ai.models.test").TestModel
    exporter = InMemorySpanExporter()
    receipt_path = tmp_path / "out" / "brief_receipt.json"
    cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="anthropic",
        model="claude-opus-5-5",
        state_dir=tmp_path / "state",
        mlflow_tracking_uri="http://127.0.0.1:5000",
        emit_live_telemetry=False,
        out_receipt_path=receipt_path,
    )
    mock_model = test_model_cls(custom_output_text=json.dumps(_mock_brief_args()))
    digest = _sample_digest()

    res = run_edgar_catalyst_workflow(
        digest,
        cfg,
        model_override=mock_model,
        span_exporter=exporter,
        mlflow_logger=lambda _payload: ("42", "run-abc123"),
        use_dbos=True,
    )
    assert res["status"] == "OK"
    assert res["deduplicated"] is False
    assert res["advisory_only"] is True
    assert res["order_eligible"] is False
    assert res["observability"]["experiment_id"] == "42"
    assert res["observability"]["run_id"] == "run-abc123"
    assert receipt_path.is_file()
    assert (receipt_path.stat().st_mode & 0o777) == 0o444

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs["gen_ai.system"] == "anthropic"
    assert attrs["noesis.advisory_only"] is True
    assert attrs["noesis.order_eligible"] is False
    assert attrs["noesis.idempotency_digest_sha256"] == compute_filing_idempotency_digest(
        digest, provider="anthropic", model="claude-opus-5-5"
    )
    assert "gen_ai.cost.usd" in attrs

    # Replay with identical filing must deduplicate without invoking model again.
    replay = run_edgar_catalyst_workflow(
        digest,
        cfg,
        model_override=mock_model,
        use_dbos=True,
    )
    assert replay["deduplicated"] is True
    assert replay["idempotency_digest_sha256"] == res["idempotency_digest_sha256"]


def test_edgar_catalyst_workflow_rejects_budget_fit_mlflow_and_order_eligible(
    tmp_path: Path,
) -> None:
    digest = _sample_digest()

    # Missing or non-positive daily_budget_usd -> DailyBudgetExceededError
    for bad_budget in (None, Decimal("0"), Decimal("-1.00")):
        with pytest.raises(DailyBudgetExceededError):
            run_edgar_catalyst_workflow(
                digest,
                WorkflowRunConfig(daily_budget_usd=bad_budget, state_dir=tmp_path),
                use_dbos=False,
            )

    # Sealed Oct 2-15 and post-FIT dates -> PreWallViolationError
    for bad_date in ("2026-10-02", "2026-10-08", "2026-10-15"):
        with pytest.raises(PreWallViolationError):
            run_edgar_catalyst_workflow(
                _sample_digest(filing_date=bad_date),
                WorkflowRunConfig(daily_budget_usd=Decimal("1.00"), state_dir=tmp_path),
                use_dbos=False,
            )

    # sqlite:// and file:// MLflow URIs -> ValueError
    for bad_uri in ("sqlite:///tmp/mlflow.db", "file:///tmp/mlruns"):
        with pytest.raises(ValueError, match="http\\(s\\)://"):
            resolve_live_mlflow_tracking_uri(bad_uri)
        with pytest.raises(ValueError, match="http\\(s\\)://"):
            run_edgar_catalyst_workflow(
                digest,
                WorkflowRunConfig(
                    daily_budget_usd=Decimal("1.00"),
                    mlflow_tracking_uri=bad_uri,
                    state_dir=tmp_path,
                ),
                use_dbos=False,
            )

    # order_eligible=True fails Pydantic validation
    with pytest.raises(ValidationError):
        AdvisoryDirective.model_validate(
            {"action": "none", "size_multiplier": Decimal("1"), "order_eligible": True}
        )

    with pytest.raises(ValidationError):
        brief_payload = _mock_brief_args()
        CatalystTriageBrief.model_validate(
            {
                **brief_payload,
                "advisory": {**brief_payload["advisory"], "order_eligible": True},
            }
        )


def test_edgar_catalyst_workflow_ast_zero_execution_hotpath_imports() -> None:
    wf_path = REPO_ROOT / "evals" / "edgar_catalyst_workflow.py"
    tree = ast.parse(wf_path.read_text(encoding="utf-8"), filename=str(wf_path))
    banned = ("tier0_sota.engine", "tier0_sota.risk", "tier0_sota", "alpaca", "ib_insync")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(banned), f"Banned import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(banned), f"Banned import-from: {node.module}"


def test_extract_usage_for_decimal_meter_no_double_counting_and_unmeasured() -> None:
    run_usage_cls = pytest.importorskip("pydantic_ai.usage").RunUsage

    # Anthropic: non-zero cache_read_tokens + cache_write_tokens must not double-count total input.
    anth_usage = run_usage_cls(
        input_tokens=10_000,
        output_tokens=400,
        cache_read_tokens=7_000,
        cache_write_tokens=2_000,
        details={"ephemeral_1h_input_tokens": 1_500, "ephemeral_5m_input_tokens": 500},
    )
    anth_dict = extract_usage_for_decimal_meter(anth_usage, provider="anthropic")
    assert anth_dict == {
        "input_tokens": 1_000,
        "output_tokens": 400,
        "cache_read_input_tokens": 7_000,
        "cache_creation_input_tokens": 2_000,
        "cache_creation": {
            "ephemeral_1h_input_tokens": 1_500,
            "ephemeral_5m_input_tokens": 500,
        },
    }
    anth_tel = compute_prompt_cache_telemetry(
        anth_dict,
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=False,
        cache_ttl="1h",
        daily_budget_usd=Decimal("5.00"),
    )
    assert anth_tel.usage_measured is True
    assert anth_tel.usage_status == "MEASURED"
    assert anth_tel.total_input_tokens == anth_usage.input_tokens == 10_000
    assert anth_tel.uncached_input_tokens == 1_000
    assert anth_tel.cache_read_input_tokens == 7_000
    assert anth_tel.cache_creation_input_tokens == 2_000
    assert anth_tel.cache_creation_1h_input_tokens == 1_500
    assert anth_tel.cache_creation_5m_input_tokens == 500

    # Anthropic fallback via RunUsage.cache_write_1h_tokens when details dict lacks ephemeral keys.
    anth_1h_usage = run_usage_cls(
        input_tokens=8_000,
        output_tokens=250,
        cache_read_tokens=5_000,
        cache_write_tokens=2_000,
        cache_write_1h_tokens=2_000,
    )
    anth_1h_dict = extract_usage_for_decimal_meter(anth_1h_usage, provider="anthropic")
    assert anth_1h_dict is not None
    anth_1h_tel = compute_prompt_cache_telemetry(
        anth_1h_dict,
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=False,
        cache_ttl="1h",
        daily_budget_usd=Decimal("5.00"),
    )
    assert anth_1h_tel.total_input_tokens == anth_1h_usage.input_tokens == 8_000
    assert anth_1h_tel.cache_creation_1h_input_tokens == 2_000
    assert anth_1h_tel.cache_creation_5m_input_tokens == 0

    # OpenAI: non-zero cache_read_tokens + cache_write_tokens preserves total_input == input_tokens.
    oai_usage = run_usage_cls(
        input_tokens=10_000,
        output_tokens=400,
        cache_read_tokens=6_000,
        cache_write_tokens=1_000,
    )
    oai_dict = extract_usage_for_decimal_meter(oai_usage, provider="openai")
    assert oai_dict == {
        "input_tokens": 10_000,
        "output_tokens": 400,
        "input_tokens_details": {"cached_tokens": 6_000},
    }
    oai_tel = compute_prompt_cache_telemetry(
        oai_dict,
        provider="openai",
        model="gpt-5-mini",
        is_batch=False,
        cache_ttl="24h",
        daily_budget_usd=Decimal("5.00"),
    )
    assert oai_tel.usage_measured is True
    assert oai_tel.usage_status == "MEASURED"
    assert oai_tel.total_input_tokens == oai_usage.input_tokens == 10_000
    assert oai_tel.cache_read_input_tokens == 6_000
    assert oai_tel.uncached_input_tokens == 4_000

    # UNMEASURED non-coercion: missing, bool, or unmeasured_requests > 0 -> None -> UNMEASURED.
    assert extract_usage_for_decimal_meter(None, provider="anthropic") is None
    assert (
        extract_usage_for_decimal_meter(
            run_usage_cls(input_tokens=500, output_tokens=100, unmeasured_requests=1),
            provider="anthropic",
        )
        is None
    )
    assert (
        extract_usage_for_decimal_meter(
            SimpleNamespace(input_tokens=None, output_tokens=50),
            provider="openai",
        )
        is None
    )
    assert (
        extract_usage_for_decimal_meter(
            SimpleNamespace(input_tokens=True, output_tokens=50),
            provider="openai",
        )
        is None
    )

    unmeasured_tel = compute_prompt_cache_telemetry(
        None,
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=False,
        cache_ttl="1h",
        daily_budget_usd=Decimal("5.00"),
    )
    assert unmeasured_tel.usage_measured is False
    assert unmeasured_tel.usage_status == "UNMEASURED"
    assert unmeasured_tel.total_input_tokens is None
    assert unmeasured_tel.output_tokens is None
    assert unmeasured_tel.estimated_total_cost_usd is None

    exporter = InMemorySpanExporter()
    brief = CatalystTriageBrief.model_validate(_mock_brief_args())
    cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("5.00"),
        provider="anthropic",
        model="claude-opus-5-5",
        emit_live_telemetry=False,
    )
    _emit_otel_and_mlflow(
        config=cfg,
        telemetry=unmeasured_tel,
        idem_digest="0" * 64,
        brief=brief,
        span_exporter=exporter,
        mlflow_logger=lambda _payload: ("7", "run-unmeasured"),
    )
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs["noesis.usage_status"] == "UNMEASURED"
    assert attrs["noesis.usage_measured"] is False
    for numeric_attr in (
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.cache_read_input_tokens",
        "gen_ai.usage.cache_creation_input_tokens",
        "gen_ai.cost.usd",
    ):
        assert numeric_attr not in attrs


def test_emit_otel_and_mlflow_surfaces_force_flush_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    brief = CatalystTriageBrief.model_validate(_mock_brief_args())
    telemetry = compute_prompt_cache_telemetry(
        {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 0,
        },
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=False,
        cache_ttl="1h",
        daily_budget_usd=Decimal("5.00"),
    )
    cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("5.00"),
        provider="anthropic",
        model="claude-opus-5-5",
        emit_live_telemetry=True,
    )

    monkeypatch.setattr(wf_mod, "OTLPSpanExporter", lambda **_kw: InMemorySpanExporter())
    monkeypatch.setattr(wf_mod, "OTLPMetricExporter", lambda **_kw: object())
    monkeypatch.setattr(
        wf_mod, "PeriodicExportingMetricReader", lambda *_a, **_kw: InMemoryMetricReader()
    )

    # Both trace and metric force_flush() failures must surface explicitly.
    monkeypatch.setattr(TracerProvider, "force_flush", lambda _self, _timeout=5000: False)
    monkeypatch.setattr(MeterProvider, "force_flush", lambda _self, _timeout=5000: False)
    failed_obs = _emit_otel_and_mlflow(
        config=cfg,
        telemetry=telemetry,
        idem_digest="a" * 64,
        brief=brief,
        mlflow_logger=lambda _payload: ("9", "run-flush-fail"),
    )
    assert failed_obs["otel_traces_flushed"] is False
    assert failed_obs["otel_metrics_flushed"] is False
    assert failed_obs["otel_flush_ok"] is False
    assert failed_obs["otel_flush_failures"] == [
        "otel_traces_flush_failed",
        "otel_metrics_flush_failed",
    ]

    # When both succeed, otel_flush_ok is True with empty failure list.
    monkeypatch.setattr(TracerProvider, "force_flush", lambda _self, _timeout=5000: True)
    monkeypatch.setattr(MeterProvider, "force_flush", lambda _self, _timeout=5000: True)
    ok_obs = _emit_otel_and_mlflow(
        config=cfg,
        telemetry=telemetry,
        idem_digest="b" * 64,
        brief=brief,
        mlflow_logger=lambda _payload: ("9", "run-flush-ok"),
    )
    assert ok_obs["otel_traces_flushed"] is True
    assert ok_obs["otel_metrics_flushed"] is True
    assert ok_obs["otel_flush_ok"] is True
    assert ok_obs["otel_flush_failures"] == []


def test_edgar_catalyst_workflow_rejects_embedded_holdout_date_in_excerpt(tmp_path: Path) -> None:
    for bad_excerpt in (
        "Holdout evidence disclosed on 2026-10-15 after FIT cutoff.",
        "Secondary update recorded on 2026-10-08T14:30:00Z.",
    ):
        digest = SecFilingDigest(
            filing_id="acc-20260924-holdout",
            ticker="NVDA",
            form_type="8-K",
            filing_date="2026-09-24",
            excerpt_text=bad_excerpt,
            company_name="NVIDIA Corp",
            cik="0001045810",
            items=("Item 2.02",),
        )
        with pytest.raises(PreWallViolationError):
            run_edgar_catalyst_workflow(
                digest,
                WorkflowRunConfig(daily_budget_usd=Decimal("1.00"), state_dir=tmp_path),
                use_dbos=False,
            )


def test_edgar_catalyst_workflow_single_shot_vs_batch_cache_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gap 1B: single-shot defaults avoid 1h write penalty and false prefix_drift_alert;
    multi-filing batch caching supports 5m/1h with fail-closed drift alerts."""
    pydantic_ai_mod = pytest.importorskip("pydantic_ai")
    pytest.importorskip("pydantic_ai.models.anthropic")
    prompted_output_cls = pydantic_ai_mod.PromptedOutput

    # Default single-shot config omits anthropic_cache_instructions (1.00x input cost).
    single_cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("1.00"),
        provider="anthropic",
        model="claude-opus-5-5",
        state_dir=tmp_path / "single",
    )
    assert single_cfg.cache_instructions_ttl == "none"
    assert single_cfg.is_single_shot_cold_cache is True
    single_settings = wf_mod.build_submit_model_settings(single_cfg)
    assert "anthropic_cache_instructions" not in single_settings
    assert "temperature" not in single_settings

    # Batch config with 5m TTL sets anthropic_cache_instructions="5m".
    batch_cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("1.00"),
        provider="anthropic",
        model="claude-opus-5-5",
        state_dir=tmp_path / "batch",
        cache_instructions_ttl="5m",
        is_single_shot_cold_cache=False,
    )
    batch_settings = wf_mod.build_submit_model_settings(batch_cfg)
    assert batch_settings["anthropic_cache_instructions"] == "5m"
    assert "temperature" not in batch_settings

    captured_settings: list[Any] = []
    usage_queue: list[Any] = [
        # Single-shot cold run: 0 cache reads, 0 cache writes -> 1.00x multiplier, no drift alert.
        SimpleNamespace(
            input_tokens=900,
            output_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=0,
            unmeasured_requests=0,
        ),
        # Multi-filing batch hit: 85% cache read ratio -> no drift alert.
        SimpleNamespace(
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=850,
            cache_write_tokens=0,
            unmeasured_requests=0,
        ),
        # Multi-filing batch miss: 0% cache read ratio -> fail-closed prefix_drift_alert=True.
        SimpleNamespace(
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=850,
            unmeasured_requests=0,
        ),
    ]

    class _SpyAgent:
        def __init__(self, *, model: Any, output_type: Any, retries: int, system_prompt: str):
            del model, output_type, retries, system_prompt

        def run_sync(self, prompt: str, *, model_settings: Any = None) -> Any:
            del prompt
            captured_settings.append(model_settings)
            return SimpleNamespace(
                output=CatalystTriageBrief.model_validate(_mock_brief_args()),
                usage=usage_queue.pop(0),
            )

    orig_import = wf_mod.importlib.import_module

    def _patched_import(name: str, package: str | None = None) -> Any:
        mod = orig_import(name, package)
        if name == "pydantic_ai":
            return SimpleNamespace(Agent=_SpyAgent, PromptedOutput=prompted_output_cls)
        return mod

    monkeypatch.setattr(wf_mod.importlib, "import_module", _patched_import)

    single_res = run_edgar_catalyst_workflow(
        _sample_digest(),
        single_cfg,
        model_override=pytest.importorskip("pydantic_ai.models.test").TestModel(),
        mlflow_logger=lambda _p: ("1", "run-single"),
        use_dbos=False,
    )
    assert "anthropic_cache_instructions" not in captured_settings[-1]
    assert Decimal(str(single_res["telemetry"]["effective_input_cost_multiplier"])) == Decimal("1")
    assert single_res["telemetry"]["prefix_drift_alert"] is False
    assert single_res["telemetry"]["is_warmup"] is True

    batch_hit_res = run_edgar_catalyst_workflow(
        _sample_digest(),
        batch_cfg,
        model_override=pytest.importorskip("pydantic_ai.models.test").TestModel(),
        mlflow_logger=lambda _p: ("1", "run-batch-hit"),
        use_dbos=False,
    )
    assert captured_settings[-1]["anthropic_cache_instructions"] == "5m"
    assert batch_hit_res["telemetry"]["cache_ttl"] == "5m"
    assert batch_hit_res["telemetry"]["prefix_drift_alert"] is False

    batch_miss_cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("1.00"),
        provider="anthropic",
        model="claude-opus-5-5",
        state_dir=tmp_path / "batch_miss",
        cache_instructions_ttl="5m",
        is_single_shot_cold_cache=False,
    )
    batch_miss_res = run_edgar_catalyst_workflow(
        _sample_digest(),
        batch_miss_cfg,
        model_override=pytest.importorskip("pydantic_ai.models.test").TestModel(),
        mlflow_logger=lambda _p: ("1", "run-batch-miss"),
        use_dbos=False,
    )
    assert batch_miss_res["telemetry"]["cache_ttl"] == "5m"
    assert batch_miss_res["telemetry"]["prefix_drift_alert"] is True
