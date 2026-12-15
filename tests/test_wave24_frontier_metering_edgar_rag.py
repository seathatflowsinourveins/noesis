"""Wave 24 funding, scheduled filing identity and point-in-time retrieval contracts."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import evals.decimal_meter as dm
import evals.edgar_catalyst_workflow as wf
import pytest
from evals.banked_api_pool_ledger import PoolLedger, PoolLedgerCapExceededError, PoolLedgerError
from evals.genai_meter_receipt import build_genai_meter_observation
from evals.prompt_cache_bank import SecFilingDigest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from scripts.run_promptfoo_live import emit_promptfoo_telemetry, run_promptfoo_suite

from tier0_sota.catalyst_research import recall_catalyst_memory_docs, run_catalyst_dspy_reflection
from tier0_sota.live.performance import _validate_genai_base_attributes

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
NOW = datetime(2026, 12, 15, 23, 59, tzinfo=UTC)


@pytest.mark.parametrize(
    ("provider", "model", "input_rate", "output_rate", "cached_rate"),
    [
        ("openai", "gpt-6.3-astra", "8", "40", "0.40"),
        ("google", "gemini-4-carbon", "4", "20", "0.20"),
        ("google", "gemini-4-hydrogen", "1.50", "7.50", "0.075"),
        ("anthropic", "claude-fable-5-2", "8", "40", "0.20"),
        ("anthropic", "claude-opus-5-5", "4", "20", "0.20"),
        ("anthropic", "claude-sonnet-5-5", "2", "10", "0.10"),
        ("google", "gemini-embedding-2", "0.20", "0", None),
    ],
)
def test_frontier_text_rates_and_admission(
    provider: dm.GenAiProvider,
    model: str,
    input_rate: str,
    output_rate: str,
    cached_rate: str | None,
) -> None:
    price = dm.resolve_model_pricing(provider, f"{provider}/{model}", total_input_tokens=1000)
    assert price.input_usd_per_1m == Decimal(input_rate)
    assert price.output_usd_per_1m == Decimal(output_rate)
    if cached_rate is not None:
        assert price.input_usd_per_1m * price.cache_read_multiplier == Decimal(cached_rate)
    assert dm.canonicalize_genai_model_label(
        model, provider=provider, allow_other_fallback=False
    ) == (model, model)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
def test_unknown_model_cannot_spend(provider: dm.GenAiProvider) -> None:
    with pytest.raises(ValueError, match="Unknown model pricing"):
        dm._assert_projected_spend_within_budget(
            provider=provider,
            model="future-unpriced",
            estimated_input_tokens=100,
            max_output_tokens=20,
            daily_budget_usd=Decimal("1"),
            is_batch=False,
        )


def test_astra_long_context_and_write_costs() -> None:
    model = "gpt-6.3-astra"
    price = dm.resolve_model_pricing("openai", model, total_input_tokens=272_001)
    assert (price.input_usd_per_1m, price.output_usd_per_1m) == (16, 60)
    with pytest.raises(ValueError, match="max_input_tokens"):
        dm.resolve_model_pricing("openai", model, total_input_tokens=922_001)
    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "input_tokens_details": {
            "cached_tokens": 100,
            "cache_write_tokens": 500,
            "cache_write_tokens_details": {"ttl_30m_tokens": 300, "ttl_12h_tokens": 200},
        },
    }
    measured = dm.compute_prompt_cache_telemetry(
        usage, provider="openai", model=model, cache_ttl="in_memory"
    )
    # 400 regular, 100 cached, 300 short writes, 200 long writes and 100 output.
    assert measured.estimated_total_cost_usd == Decimal("0.01424")
    assert measured.uncached_input_tokens == 400
    assert measured.cache_creation_input_tokens == 500
    with pytest.raises(ValueError, match="cache_write_tokens"):
        dm.compute_prompt_cache_telemetry(
            {**usage, "input_tokens": 599}, provider="openai", model=model, cache_ttl="in_memory"
        )


def test_astra_unsplit_sdk_writes_are_reserved_and_metered_conservatively() -> None:
    model = "gpt-6.3-astra"
    usage = wf.extract_usage_for_decimal_meter(
        SimpleNamespace(input_tokens=1000, output_tokens=100, cache_write_tokens=1000),
        provider="openai",
        model=model,
    )
    measured = dm.compute_prompt_cache_telemetry(
        usage, provider="openai", model=model, cache_ttl="in_memory"
    )
    assert measured.estimated_total_cost_usd == Decimal("0.024")
    with pytest.raises(dm.DailyBudgetExceededError):
        dm._assert_projected_spend_within_budget(
            provider="openai",
            model=model,
            estimated_input_tokens=1000,
            max_output_tokens=100,
            daily_budget_usd=Decimal("0.02399"),
            is_batch=False,
        )


@pytest.mark.parametrize(
    ("model", "cost"), [("gemini-4-carbon", "0.006"), ("gemini-4-hydrogen", "0.00225")]
)
def test_bounded_google_generation(model: str, cost: str) -> None:
    assert dm.project_google_worst_case_usd(
        model=model, input_bound_bytes=1000, max_output_tokens=100
    ) == Decimal(cost)
    with pytest.raises(ValueError, match="output limit"):
        dm.resolve_google_output_bound_tokens(model, 65_537)


def test_embedding_is_input_only_and_cannot_be_admitted_to_generation() -> None:
    model = "gemini-embedding-2"
    measured = dm.compute_prompt_cache_telemetry(
        {"input_tokens": 1000}, provider="google", model=model, cache_ttl="implicit"
    )
    assert measured.estimated_total_cost_usd == Decimal("0.0002")
    with pytest.raises(ValueError):
        dm.project_google_worst_case_usd(model=model, input_bound_bytes=100, max_output_tokens=1)
    with pytest.raises(ValueError):
        dm.compute_prompt_cache_telemetry(
            {"input_tokens": 100, "output_tokens": 1},
            provider="google",
            model=model,
            cache_ttl="implicit",
        )


def test_pool_daily_breaker_counts_open_and_settled_calls_across_jobs(tmp_path: Path) -> None:
    ledger = PoolLedger.from_env(
        env={
            "TIER0_DATA_ROOT": str(tmp_path),
            "TIER0_BANKED_API_POOL_LABEL": "WSL-G01",
            "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD": "200",
        }
    )
    ledger.open(month_to_date_spend_usd=Decimal("70"), reason="earlier days", now=NOW)

    def reserve(job: str, cost: str, now: datetime = NOW) -> Any:
        return ledger.reserve(
            job=job,
            provider="google",
            model="gemini-4-carbon",
            worst_case_usd=Decimal(cost),
            now=now,
            job_daily_budget_usd=Decimal("20"),
        )

    first = reserve("edgar", "15")
    original = ledger.path.read_bytes()
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        reserve("promptfoo", "6")
    assert ledger.path.read_bytes() == original
    ledger.settle(first, amount_usd=Decimal("14"), usage_source="provider_usage", now=NOW)
    reserve("promptfoo", "6")
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        reserve("third", "0.000001")
    reserve("promptfoo", "20", NOW + timedelta(minutes=1))


def test_custom_pool_cap_and_invalid_values(funded_google_pool: Any) -> None:
    pool = funded_google_pool

    def reserve(cap: Decimal) -> None:
        pool.ledger.reserve(
            job="another",
            provider="google",
            model="gemini-4-hydrogen",
            now=pool.now,
            worst_case_usd=Decimal("1.01"),
            pool_daily_cap_usd=cap,
        )

    for cap in (Decimal("NaN"), Decimal("0"), Decimal("-1"), Decimal("Infinity")):
        with pytest.raises(PoolLedgerError):
            reserve(cap)
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        reserve(Decimal("1"))
    assert pool.kinds() == ["opening"]


def test_both_jobs_refuse_at_the_shared_limit_before_any_invocation(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    monkeypatch.setenv("TIER0_BANKED_API_POOL_DAILY_CAP_USD", "1")
    pool.ledger.reserve(
        job="other",
        provider="google",
        model="gemini-4-neon",
        now=pool.now,
        worst_case_usd=Decimal("1"),
    )
    config = wf.WorkflowRunConfig(
        provider="google",
        model="gemini-4-carbon",
        daily_budget_usd=Decimal("20"),
    )
    digest = SecFilingDigest("acc-001", "AMD", "8-K", "2026-09-24", "Results")
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        wf.run_edgar_catalyst_workflow(digest, config, clock=lambda: pool.now)
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        run_promptfoo_suite(
            daily_budget_usd=Decimal("20"),
            offline=False,
            provider="google",
            model="gemini-3.5-flash-lite",
            config_path=fake_promptfoo.config_path,
            output_json_path=tmp_path / "out.json",
            promptfoo_bin=str(fake_promptfoo.bin_path),
            clock=lambda: pool.now,
        )
    assert fake_promptfoo.invocations() == []
    assert pool.kinds() == ["opening", "reserve"]


def test_filing_identity_survives_model_rotation_and_legacy_run_suffix(tmp_path: Path) -> None:
    digest = SecFilingDigest("acc-001", "AMD", "8-K", "2026-09-24", "Results")
    key = wf.compute_filing_idempotency_digest(digest, provider="google", model="gemini-4-neon")
    legacy = replace(digest, filing_id="acc-001-run-a12345678900")
    assert (
        wf.compute_filing_idempotency_digest(legacy, provider="google", model="gemini-4-carbon")
        == key
    )
    assert (
        wf.compute_filing_idempotency_digest(
            replace(digest, filing_id="acc-002"), provider="google", model="gemini-4-neon"
        )
        != key
    )
    register = wf.IdempotencyRegister(tmp_path / "idempotency_register.sqlite")
    assert register.reserve("b" * 64, {"filing_id": legacy.filing_id})
    config = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("1"), provider="google", model="gemini-4-neon", state_dir=tmp_path
    )
    with pytest.raises(RuntimeError, match="reservation already active"):
        wf.run_edgar_catalyst_workflow(digest, config)


def test_dbos_two_run_ids_one_funded_submission(
    funded_google_pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("dbos")
    httpx2 = pytest.importorskip("httpx2")
    from tests.test_item827_edgar_google_sdk import Wire, _config, _digest

    wire = Wire()
    monkeypatch.setattr(
        httpx2,
        "AsyncClient",
        partial(httpx2.AsyncClient, transport=httpx2.MockTransport(wire.answer)),
    )
    exporter = InMemorySpanExporter()
    pool = funded_google_pool
    config = _config(tmp_path, run_id="schedule-1")
    first = wf.run_edgar_catalyst_workflow(
        _digest(), config, span_exporter=exporter, clock=lambda: pool.now
    )
    assert first["status"] == "OK" and not first["deduplicated"]
    replay = wf.run_edgar_catalyst_workflow(
        _digest(), replace(config, run_id="schedule-2"), clock=lambda: pool.now
    )
    assert replay["deduplicated"] and replay["request_count"] == 0
    assert replay["run_id"] == "schedule-2" and first["run_id"] == "schedule-1"
    assert replay["filing_id"] == first["filing_id"] == _digest().filing_id
    assert (
        replay["dbos_workflow_id"]
        == first["dbos_workflow_id"]
        == first["idempotency_digest_sha256"]
    )
    assert pool.kinds() == ["opening", "reserve", "settle"]
    assert len(wire.requests) == 1
    (span,) = exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs["gen_ai.provider.name"] == attrs["gen_ai.system"] == "gcp.gemini"


def test_receipt_and_promptfoo_emit_both_provider_attributes() -> None:
    telemetry = dm.compute_prompt_cache_telemetry(
        {"input_tokens": 100, "output_tokens": 25}, provider="anthropic", model="claude-opus-5-5"
    )
    obs = build_genai_meter_observation(
        telemetry, workload="sec_catalyst", observation_id="one", observed_at_utc=NOW
    )
    attrs = obs["attributes"]
    assert attrs["gen_ai.provider.name"] == attrs["gen_ai.system"] == "anthropic"
    assert _validate_genai_base_attributes(obs)["gen_ai.provider.name"] == "anthropic"
    with pytest.raises(ValueError, match="provider mismatch"):
        _validate_genai_base_attributes({**obs, "attributes": {**attrs, "gen_ai.system": "openai"}})

    exporter = InMemorySpanExporter()
    reader = InMemoryMetricReader()
    emit_promptfoo_telemetry(
        {"passed_cases": 1, "failed_cases": 0, "telemetry": telemetry.to_dict()},
        span_exporter=exporter,
        metric_reader=reader,
    )
    (span,) = exporter.get_finished_spans()
    data = reader.get_metrics_data()
    assert data is not None
    points = [
        dict(point.attributes or {})
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        for point in metric.data.data_points
    ]
    assert len(points) == 3
    for labels in [dict(span.attributes or {}), *points]:
        assert labels["gen_ai.provider.name"] == labels["gen_ai.system"] == "anthropic"


def test_reflection_uses_one_frontier_default_and_preserves_overrides() -> None:
    result = run_catalyst_dspy_reflection("filing")
    assert result["models_requested"] == ("openai/gpt-6.3-astra",)
    custom = ("openai/auto/best-reasoning", "other/model")
    assert run_catalyst_dspy_reflection("filing", models=custom)["models_requested"] == custom
    assert run_catalyst_dspy_reflection("filing", model="custom")["models_requested"] == ("custom",)


def test_causal_recall_filters_before_top_k_and_rechecks_xerj_hits() -> None:
    store: dict[str, dict[str, Any]] = {
        str(i): {"title": "earnings report", "known_at_ns": ts}
        for i, ts in enumerate([None, True, False, "1", 1.5, 0, -1, 101, {}, []])
    }
    store["missing"] = {"title": "earnings report"}
    valid = {"title": "earnings", "known_at_ns": 100}
    store["valid"] = valid
    query = "earnings report"
    assert recall_catalyst_memory_docs(query=query, store=store, limit=1, as_of_ns=100) == [valid]
    assert len(recall_catalyst_memory_docs(query=query, store=store, limit=25)) == len(store)

    def search(method: str, url: str, payload: Any, timeout: float) -> tuple[int, Any]:
        assert method == "POST" and url.endswith("/_search")
        clause = payload["query"]["bool"]
        assert clause["filter"] == [{"range": {"known_at_ns": {"gt": 0, "lte": 100}}}]
        assert clause["must"][0]["multi_match"]["query"] == query
        return 200, {"hits": {"hits": [{"_source": doc, "_score": 1} for doc in store.values()]}}

    assert recall_catalyst_memory_docs(
        query=query, offline=False, http_transport=search, as_of_ns=100, limit=1
    ) == [{**valid, "_score": 1}]


def test_risk_is_unchanged() -> None:
    path = Path(__file__).resolve().parents[1] / "src/tier0_sota/risk.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
