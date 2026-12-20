"""Item 827: the funded EDGAR call through the real Pydantic AI and Google SDK code.

These tests need `pydantic_ai`, `google.genai` and `httpx2`, so the module skips where they are
not installed. Run them where they are, with exactly:

    uv run --frozen --group off-hot-path-llm python -m pytest -p no:xdist \
        tests/test_item827_edgar_google_sdk.py

The transport tests use production builders and replace only the client's transport, so every
request the SDK would send is counted and answered here. The model evidence tests feed a reply
directly through the response hook and SDK parser without constructing a provider or a ledger.
No test reaches a network.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import stat
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pydantic_ai = pytest.importorskip("pydantic_ai")
pytest.importorskip("google.genai")
httpx2 = pytest.importorskip("httpx2")

import evals.decimal_meter as dm  # noqa: E402
import evals.edgar_catalyst_workflow as wf  # noqa: E402
from evals.banked_api_pool_ledger import PoolLedgerCapExceededError  # noqa: E402
from evals.prompt_cache_bank import SecFilingDigest  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from tests.item827_support import POOL_FIXTURE_GEMINI_KEY  # noqa: E402

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

MODEL = "gemini-3.5-flash-lite"
MILLION = Decimal(1_000_000)
GENERATE_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

BRIEF: dict[str, Any] = {
    "cik": "0001045810",
    "accession": "acc-20260924-001",
    "filed_at_utc": "2026-09-24T14:00:00+00:00",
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


def _ok_body(**overrides: Any) -> dict[str, Any]:
    """A `generateContent` answer in the API's own shape: 900 prompt, 120 + 30 thinking out."""
    body: dict[str, Any] = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": json.dumps(BRIEF)}]},
                "finishReason": "STOP",
            }
        ],
        "modelVersion": MODEL,
        "responseId": "resp-1",
        "usageMetadata": {
            "promptTokenCount": 900,
            "cachedContentTokenCount": 0,
            "candidatesTokenCount": 120,
            "thoughtsTokenCount": 30,
            "totalTokenCount": 1050,
        },
    }
    body.update(overrides)
    return body


def _error_body(status: int) -> dict[str, Any]:
    # Google answers a billing stop and an exhausted quota with the same status string.
    return {"error": {"code": status, "message": "refused", "status": "RESOURCE_EXHAUSTED"}}


OK_COST = (Decimal(900) * Decimal("0.30") + Decimal(150) * Decimal("2.50")) / MILLION


def _digest(suffix: str = "001") -> SecFilingDigest:
    return SecFilingDigest(
        filing_id=f"acc-20260924-{suffix}",
        ticker="NVDA",
        form_type="8-K",
        filing_date="2026-09-24",
        excerpt_text=(
            "Pre-wall FIT reference 8-K filed 2026-09-24 reporting quarterly operational "
            "results with no equity dilution, no ATM shelf expansion, and no going-concern "
            "notice."
        ),
        company_name="NVIDIA Corp",
        cik="0001045810",
        items=("Item 2.02",),
    )


@dataclass
class Wire:
    """The mock transport under the production HTTP client: what was sent, what to answer."""

    status: int = 200
    body: dict[str, Any] = field(default_factory=_ok_body)
    headers: dict[str, str] = field(default_factory=lambda: {"x-gemini-service-tier": "standard"})
    requests: list[Any] = field(default_factory=list)
    client_kwargs: list[dict[str, Any]] = field(default_factory=list)
    before_response: Callable[[], None] | None = None

    def answer(self, request: Any) -> Any:
        if self.before_response is not None:
            self.before_response()
        self.requests.append(request)
        return httpx2.Response(self.status, json=self.body, headers=self.headers)

    def sent_json(self, index: int = 0) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    """Replace only the transport of the client the production builder makes."""
    wire = Wire()
    real_client = httpx2.AsyncClient

    class WiredAsyncClient(real_client):
        def __init__(self, **kwargs: Any) -> None:
            wire.client_kwargs.append(dict(kwargs))
            super().__init__(transport=httpx2.MockTransport(wire.answer), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", WiredAsyncClient)
    return wire


def _config(tmp_path: Path, **overrides: Any) -> wf.WorkflowRunConfig:
    kwargs: dict[str, Any] = {
        "daily_budget_usd": Decimal("0.50"),
        "provider": "google",
        "model": MODEL,
        "state_dir": tmp_path / "edgar-state",
        "mlflow_tracking_uri": "http://127.0.0.1:9",
        "out_receipt_path": tmp_path / "out" / "brief.json",
    }
    kwargs.update(overrides)
    return wf.WorkflowRunConfig(**kwargs)


def _run(
    pool: Any,
    tmp_path: Path,
    *,
    suffix: str = "001",
    use_dbos: bool = False,
    mlflow_logger: Callable[[dict[str, Any]], tuple[str, str]] | None = None,
    **config_overrides: Any,
) -> dict[str, Any]:
    return wf.run_edgar_catalyst_workflow(
        _digest(suffix),
        _config(tmp_path, **config_overrides),
        mlflow_logger=mlflow_logger or (lambda _payload: ("1", "run-1")),
        use_dbos=use_dbos,
        clock=lambda: pool.now,
    )


def _worst_case(tmp_path: Path) -> Decimal:
    preflight = wf._preflight_validate(_digest(), _config(tmp_path))
    return Decimal(preflight["projected_worst_case_usd"])


def _settle(pool: Any) -> dict[str, Any]:
    (settle,) = [line for line in pool.lines() if line["kind"] == "settle"]
    return settle


def _assert_stopped_at_worst_case(pool: Any, tmp_path: Path) -> None:
    assert pool.kinds() == ["opening", "reserve", "settle"]
    settle = _settle(pool)
    assert settle["usage_source"] == "reserved_worst_case"
    assert Decimal(settle["amount_usd"]) == _worst_case(tmp_path)
    assert pool.ledger.read().unsettled_reserves() == ()


@pytest.fixture
def evidence_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> wf._WorkflowRuntimeContext:
    """A receipt sink in memory. No client, ledger, external telemetry or durable state."""
    ctx = wf._WorkflowRuntimeContext(
        digest=_digest(),
        config=_config(tmp_path, out_receipt_path=None, state_dir=None),
        preflight={
            "projected_worst_case_usd": "0.0037573",
            "issuer_alias": "fixture",
            "pit_date": "2026-09-24",
            "sanitized_text": "Synthetic filing.",
        },
        idem_digest="a" * 64,
        register=Mock(spec=wf.IdempotencyRegister),
        model_override=None,
        api_key=None,
        span_exporter=None,
        metric_reader=None,
        mlflow_logger=None,
        use_dbos=False,
    )
    monkeypatch.setitem(wf._ACTIVE_WORKFLOW_CONTEXTS, "evidence", ctx)
    monkeypatch.setattr(wf, "_emit_otel_and_mlflow", lambda **kwargs: {})
    monkeypatch.setattr(wf.PoolLedger, "from_env", lambda: pytest.fail("unexpected ledger access"))
    return ctx


def _parse_in_memory(body: dict[str, Any], tier: str, guard: wf.SingleRequestGuard) -> Any:
    """Run the production hook and locked non-streaming SDK parser on the same HTTP reply."""
    raw = httpx2.Response(200, json=body, headers={"x-gemini-service-tier": tier})
    asyncio.run(guard.validate_response(raw))
    types = importlib.import_module("google.genai.types")
    models = importlib.import_module("pydantic_ai.models")
    google = importlib.import_module("pydantic_ai.models.google")
    response = types.GenerateContentResponse.model_validate(raw.json())
    response.sdk_http_response = types.HttpResponse(headers=dict(raw.headers))
    # Only the SDK's response conversion runs. Supply its metadata without a provider client.
    processor: Any = SimpleNamespace(
        _model_name=MODEL,
        _provider=SimpleNamespace(name="google", base_url=wf.DEFAULT_GOOGLE_API_BASE + "/"),
        profile={},
        _canonical_system_stamp=None,
    )
    parsed = google.GoogleModel._process_response(
        processor, response, models.ModelRequestParameters()
    )
    usage = importlib.import_module("pydantic_ai.usage").RunUsage(requests=1)
    usage.incr(parsed.usage)
    return SimpleNamespace(response=parsed, usage=usage)


@pytest.mark.parametrize(
    ("case", "version", "tier", "observed", "sdk_name", "fallback", "flags"),
    [
        ("match", MODEL, "standard", MODEL, MODEL, False, []),
        ("mismatch", "other", "standard", "other", "other", False, ["served_model_mismatch"]),
        ("absent", None, "standard", "UNKNOWN", MODEL, True, ["served_model_mismatch"]),
        ("null", None, "standard", "UNKNOWN", MODEL, True, ["served_model_mismatch"]),
        ("empty", "", "standard", "UNKNOWN", MODEL, True, ["served_model_mismatch"]),
        ("spaces", "  ", "standard", "UNKNOWN", "  ", False, ["served_model_mismatch"]),
        ("priority", MODEL, "priority", MODEL, MODEL, False, ["service_tier_not_standard"]),
        ("flex", MODEL, "flex", MODEL, MODEL, False, ["service_tier_not_standard"]),
        ("no_usage", MODEL, "standard", MODEL, MODEL, False, []),
        (
            "both",
            "other",
            "flex",
            "other",
            "other",
            False,
            ["served_model_mismatch", "service_tier_not_standard"],
        ),
    ],
)
def test_model_evidence_preserves_the_assessment(
    evidence_context: wf._WorkflowRuntimeContext,
    case: str,
    version: str | None,
    tier: str,
    observed: str,
    sdk_name: str,
    fallback: bool,
    flags: list[str],
) -> None:
    body = _ok_body(modelVersion=version)
    if case == "absent":
        del body["modelVersion"]
    if case == "no_usage":
        del body["usageMetadata"]
    guard = wf.SingleRequestGuard(max_request_bytes=10_000, sent=1)
    result = _parse_in_memory(body, tier, guard)
    amount, source, stops, usage, facts, _telemetry = wf._assess_google_response(
        result, config=evidence_context.config, guard=guard, reserved_usd=Decimal("0.0037573")
    )
    receipt = wf._run_emit_step_impl(
        "evidence",
        {
            "brief": json.loads(result.response.text),
            "google_response": facts,
            "stop_flags": stops,
            "usage": usage,
            "pool_ledger": None,
            **wf.extract_provider_run_facts(result),
        },
    )
    # Exact 920f0f56 policy results. USD 0.000645 covers 900 inputs and 150 outputs.
    held = bool(flags) or case == "no_usage"
    assert str(amount) == ("0.0037573" if held else "0.000645")
    assert source == ("reserved_worst_case" if held else "provider_usage")
    assert receipt["stop_flags"] == flags
    assert receipt["status"] == ("STOPPED_" + flags[0].upper() if flags else "OK")
    assert receipt["google_response"]["usage_known"] is (
        case != "no_usage" and "served_model_mismatch" not in flags
    )
    assert receipt["google_response"]["service_tier"] == tier
    assert receipt["request_count"] == 1
    assert result.response.model_name == sdk_name
    assert receipt["schema_version"] == "tier0.edgar-catalyst-workflow.v2"
    evidence = receipt["google_response"]
    assert evidence["requested_model"] == MODEL
    assert evidence["served_model"] == observed
    assert evidence["sdk_fallback_used"] is fallback
    assert evidence["sdk_model_name"] == sdk_name


def test_model_evidence_without_a_raw_hook(evidence_context: wf._WorkflowRuntimeContext) -> None:
    test_model = importlib.import_module("pydantic_ai.models.test").TestModel
    evidence_context.model_override = test_model(
        model_name=MODEL, custom_output_text=json.dumps(BRIEF)
    )
    submitted = wf._run_submit_step_impl("evidence", evidence_context.preflight)
    receipt = wf._run_emit_step_impl("evidence", submitted)
    assert receipt["pool_ledger"] is None
    assert receipt["status"] == "OK"
    assert receipt["stop_flags"] == []
    assert receipt["schema_version"] == "tier0.edgar-catalyst-workflow.v2"
    evidence = receipt["google_response"]
    assert evidence["requested_model"] == evidence["sdk_model_name"] == MODEL
    assert evidence["served_model"] == evidence["sdk_fallback_used"] == "UNKNOWN"


# --- The fixture run: one request, reserved before and settled after ---------------------------


def test_fixture_run_sends_one_request_reserved_before_and_settled_after(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool
    expected = _worst_case(tmp_path)

    def check_reserve() -> None:
        assert pool.kinds() == ["opening", "reserve"]
        assert Decimal(pool.lines()[-1]["amount_usd"]) == expected

    wire.before_response = check_reserve
    exporter = InMemorySpanExporter()
    receipt = wf.run_edgar_catalyst_workflow(
        _digest(),
        _config(tmp_path),
        span_exporter=exporter,
        mlflow_logger=lambda _payload: ("1", "run-1"),
        use_dbos=False,
        clock=lambda: pool.now,
    )
    assert receipt["status"] == "OK"
    assert receipt["stop_flags"] == []
    assert len(wire.requests) == 1
    assert pool.kinds() == ["opening", "reserve", "settle"]
    reserve, settle = pool.lines()[1:]
    assert (reserve["job"], reserve["provider"], reserve["model"]) == (
        "edgar_catalyst",
        "google",
        MODEL,
    )
    assert Decimal(reserve["amount_usd"]) == _worst_case(tmp_path)
    assert reserve["ts_utc"] == "2026-12-11T20:00:00.000000Z"
    assert settle["reserve_id"] == reserve["entry_id"]
    assert settle["usage_source"] == "provider_usage"
    assert Decimal(settle["amount_usd"]) == OK_COST == Decimal("0.000645")
    ledger_part = receipt["pool_ledger"]
    assert ledger_part["reserve_id"] == reserve["entry_id"]
    assert Decimal(ledger_part["settled_usd"]) == OK_COST
    assert ledger_part["settle_above_reserve"] is False
    assert receipt["pool_ledger_preflight"]["month_total_usd"] == "4.84"
    assert Decimal(receipt["projected_worst_case_usd"]) == _worst_case(tmp_path)
    assert receipt["google_response"] == {
        "requested_model": MODEL,
        "served_model": MODEL,
        "sdk_model_name": MODEL,
        "sdk_fallback_used": False,
        "service_tier": "standard",
        "finish_reason": "STOP",
        "thinking_tokens": 30,
        "usage_known": True,
    }
    assert receipt["request_count"] == 1
    assert receipt["advisory_only"] is True and receipt["order_eligible"] is False
    written = tmp_path / "out" / "brief.json"
    assert stat.S_IMODE(written.stat().st_mode) == 0o444
    assert POOL_FIXTURE_GEMINI_KEY not in written.read_text()
    (span,) = exporter.get_finished_spans()
    # The provider name of the pinned OpenTelemetry GenAI conventions for the Gemini API.
    assert dict(span.attributes or {})["gen_ai.system"] == "gcp.gemini"


def test_the_request_is_the_native_non_streamed_call_with_the_cap_and_lowest_thinking(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Neither a base URL from the environment nor the SDK's own key lookup moves the request.
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://127.0.0.1:1")
    assert _run(funded_google_pool, tmp_path)["status"] == "OK"
    (request,) = wire.requests
    assert request.method == "POST"
    # `:generateContent`, not `:streamGenerateContent`: nothing is streamed.
    assert str(request.url) == GENERATE_URL
    assert request.headers["x-goog-api-key"] == POOL_FIXTURE_GEMINI_KEY
    sent = wire.sent_json()
    generation = sent["generationConfig"]
    assert generation["maxOutputTokens"] == 1024
    # google-genai 2.34.0 writes these two fields under their proto names; the API reads a field
    # by its proto name or its camelCase name, so either spelling is the lowest level here.
    thinking = generation["thinkingConfig"]
    assert thinking.get("thinking_level", thinking.get("thinkingLevel")) == "MINIMAL"
    assert thinking.get("include_thoughts", thinking.get("includeThoughts")) is False
    assert set(thinking) <= {
        "thinking_level",
        "thinkingLevel",
        "include_thoughts",
        "includeThoughts",
    }
    assert "systemInstruction" in sent
    assert len(sent["contents"]) == 1
    # The production client: no redirects followed and no proxy or netrc taken from the host.
    assert wire.client_kwargs == [{"follow_redirects": False, "trust_env": False, "timeout": 60.0}]


def test_the_priced_bound_covers_the_bytes_actually_sent(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    """The reserve is priced on a byte bound; the request the SDK builds must fit inside it."""
    assert _run(funded_google_pool, tmp_path)["status"] == "OK"
    preflight = wf._preflight_validate(_digest(), _config(tmp_path))
    bound = preflight["google_request_bound_bytes"]
    body_bytes = len(wire.requests[0].content)
    assert 0 < body_bytes <= bound
    # And the reported prompt tokens of a real answer are far below the byte count priced.
    assert bound >= 900
    assert (
        Decimal(preflight["projected_worst_case_usd"])
        == (Decimal(bound) * Decimal("0.30") + Decimal(1024) * Decimal("2.50")) / MILLION
    )


def test_the_key_is_passed_explicitly_not_taken_from_the_sdk_environment_lookup(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool
    receipt = wf.run_edgar_catalyst_workflow(
        _digest(),
        _config(tmp_path),
        api_key="explicit-key-not-real",
        mlflow_logger=lambda _payload: ("1", "run-1"),
        use_dbos=False,
        clock=lambda: pool.now,
    )
    assert receipt["status"] == "OK"
    assert wire.requests[0].headers["x-goog-api-key"] == "explicit-key-not-real"


# --- No retry at any layer -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (402, "http_402_payment_required"),
        (429, "http_429_quota_or_rate_limit"),
        (408, "http_408"),
        (500, "http_500"),
        (502, "http_502"),
        (503, "http_503"),
        (504, "http_504"),
    ],
)
def test_an_error_status_is_one_request_settled_at_the_worst_case(
    funded_google_pool: Any,
    wire: Wire,
    tmp_path: Path,
    status: int,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 402 or a 429 (or any status the SDK would retry) stops the job after one request."""
    pool = funded_google_pool
    # This funded Google model has flat rates. Give it two test tiers so a
    # reservation based on the short rate or the response usage cannot pass.
    rates = dict(dm.DEFAULT_GOOGLE_PRICING_BY_MODEL)
    rates[MODEL] = replace(
        rates[MODEL],
        long_context_threshold_tokens=1000,
        long_context_input_usd_per_1m=Decimal("1"),
        long_context_output_usd_per_1m=Decimal("3"),
    )
    monkeypatch.setattr(dm, "DEFAULT_GOOGLE_PRICING_BY_MODEL", rates)
    bound = int(wf._preflight_validate(_digest(), _config(tmp_path))["google_request_bound_bytes"])
    assert bound > 1000
    expected = Decimal(bound + 3 * 1024) / MILLION

    def check_long_reserve() -> None:
        assert pool.kinds() == ["opening", "reserve"]
        assert Decimal(pool.lines()[-1]["amount_usd"]) == expected

    wire.before_response = check_long_reserve
    wire.status, wire.body = status, _error_body(status)
    with pytest.raises(wf.PaidCallStoppedError) as raised:
        _run(pool, tmp_path)
    assert len(wire.requests) == 1
    meter = pool.data_root / "manifests" / "genai_otel_meter_receipt.v1.json"
    observations = json.loads(meter.read_text())["observations"]
    assert len(observations) == 1
    assert observations[0]["provider"] == "google"
    assert raised.value.http_status == status
    # Told apart by the HTTP status code: the body's status string is the same for both.
    assert raised.value.stop_reason == reason
    _assert_stopped_at_worst_case(pool, tmp_path)
    assert not (tmp_path / "out" / "brief.json").exists()


@pytest.mark.parametrize("status", [200, 402, 403, 429, 500])
def test_candidate_cannot_hide_an_error(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, status: int
) -> None:
    wire.status = status
    if status == 200:
        wire.body.update(_error_body(402))
    with pytest.raises(wf.PaidCallStoppedError):
        _run(funded_google_pool, tmp_path)
    assert len(wire.requests) == 1
    _assert_stopped_at_worst_case(funded_google_pool, tmp_path)


def test_timeout_is_not_retried(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def timeout(request: Any) -> None:
        wire.requests.append(request)
        raise httpx2.ReadTimeout("offline timeout", request=request)

    monkeypatch.setattr(wire, "answer", timeout)
    with pytest.raises(wf.PaidCallStoppedError):
        _run(funded_google_pool, tmp_path)
    assert len(wire.requests) == 1
    _assert_stopped_at_worst_case(funded_google_pool, tmp_path)


@pytest.mark.parametrize("status", [402, 429])
def test_a_stopped_run_is_not_repeated_by_dbos_or_by_a_second_start(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, status: int
) -> None:
    pytest.importorskip("dbos")
    pool = funded_google_pool
    wire.status, wire.body = status, _error_body(status)
    with pytest.raises(wf.PaidCallStoppedError):
        _run(pool, tmp_path, use_dbos=True)
    assert len(wire.requests) == 1
    _assert_stopped_at_worst_case(pool, tmp_path)
    # A second start of the same filing is refused from the register: still one request.
    with pytest.raises(RuntimeError, match="reservation already active"):
        _run(pool, tmp_path, use_dbos=True)
    assert len(wire.requests) == 1
    assert pool.kinds() == ["opening", "reserve", "settle"]


def test_a_continued_response_is_not_followed_by_a_second_billed_request(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    """google-genai would go on requesting while the finish reason is CONTINUATION."""
    pool = funded_google_pool
    wire.body = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "{"}]},
                "finishReason": "CONTINUATION",
                "continuationToken": "dG9rZW4=",
            }
        ],
        "modelVersion": MODEL,
        "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 1},
    }
    with pytest.raises(wf.PaidCallStoppedError) as raised:
        _run(pool, tmp_path)
    # The second request was asked for and refused before it was sent.
    assert len(wire.requests) == 1
    assert raised.value.stop_reason == "second_request_refused"
    _assert_stopped_at_worst_case(pool, tmp_path)


def test_a_request_larger_than_its_priced_bound_is_never_sent(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    monkeypatch.setattr(wf, "compute_google_request_bound_bytes", lambda **_kwargs: 64)
    with pytest.raises(wf.PaidCallStoppedError) as raised:
        _run(pool, tmp_path)
    assert wire.requests == []
    assert raised.value.stop_reason == "request_above_priced_bound"
    assert pool.kinds() == ["opening", "reserve", "settle"]
    assert _settle(pool)["usage_source"] == "reserved_worst_case"


def test_the_sdk_and_the_agent_are_built_for_one_attempt(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every retry setting between the workflow and the wire, read where it is handed over."""
    google_provider_mod = importlib.import_module("pydantic_ai.providers.google")

    provider_kwargs: list[dict[str, Any]] = []
    agent_kwargs: list[dict[str, Any]] = []
    run_kwargs: list[dict[str, Any]] = []
    real_provider = google_provider_mod.GoogleProvider
    real_agent = pydantic_ai.Agent

    class RecordingProvider(real_provider):
        def __init__(self, **kwargs: Any) -> None:
            provider_kwargs.append(dict(kwargs))
            super().__init__(**kwargs)

    class RecordingAgent(real_agent):
        def __init__(self, **kwargs: Any) -> None:
            agent_kwargs.append(dict(kwargs))
            super().__init__(**kwargs)

        def run_sync(self, *args: Any, **kwargs: Any) -> Any:
            run_kwargs.append(dict(kwargs))
            return super().run_sync(*args, **kwargs)

    monkeypatch.setattr(google_provider_mod, "GoogleProvider", RecordingProvider)
    monkeypatch.setattr(pydantic_ai, "Agent", RecordingAgent)
    assert _run(funded_google_pool, tmp_path)["status"] == "OK"

    (provider,) = provider_kwargs
    assert provider["retry_options"].attempts == 1
    assert provider["api_key"] == POOL_FIXTURE_GEMINI_KEY
    assert provider["base_url"] == "https://generativelanguage.googleapis.com"
    (guard,) = provider["http_client"].event_hooks["request"]
    assert isinstance(guard, wf.SingleRequestGuard)
    assert guard.sent == 1
    (agent,) = agent_kwargs
    assert agent["retries"] == 0
    (run,) = run_kwargs
    assert run["usage_limits"].request_limit == 1
    assert run["model_settings"]["max_retries"] == 0
    assert run["model_settings"]["max_tokens"] == 1024
    assert len(wire.requests) == 1


def test_dbos_steps_and_workflow_are_registered_without_retry_or_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dbos_mod = pytest.importorskip("dbos")
    step_kwargs: list[dict[str, Any]] = []
    workflow_kwargs: list[dict[str, Any]] = []

    def recording_step(**kwargs: Any) -> Any:
        step_kwargs.append(kwargs)
        return lambda fn: fn

    def recording_workflow(**kwargs: Any) -> Any:
        workflow_kwargs.append(kwargs)
        return lambda fn: fn

    monkeypatch.setattr(wf, "_DBOS_REGISTERED_WORKFLOW", None)
    monkeypatch.setattr(dbos_mod.DBOS, "step", staticmethod(recording_step))
    monkeypatch.setattr(dbos_mod.DBOS, "workflow", staticmethod(recording_workflow))
    wf._get_or_register_dbos_workflow()
    # Three steps, none retried by DBOS.
    assert step_kwargs == [{"retries_allowed": False}] * 3
    # The lowest recovery count DBOS takes: an interrupted workflow is never executed again.
    assert workflow_kwargs == [{"max_recovery_attempts": 0}]


@pytest.mark.parametrize("use_dbos", [False, True])
def test_cap_refusal_after_preflight_does_not_poison_the_next_filing_run(
    funded_google_pool: Any,
    wire: Wire,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dbos: bool,
) -> None:
    if use_dbos:
        pytest.importorskip("dbos")
    pool = funded_google_pool
    gate = wf._funded_run_gate

    def spend_after_check(*args: Any, **kwargs: Any) -> wf.WorkflowRunConfig:
        gated = gate(*args, **kwargs)
        pool.ledger.reserve(
            job="other", provider="google", model=MODEL, worst_case_usd=Decimal("1"), now=pool.now
        )
        return gated

    with monkeypatch.context() as patch:
        patch.setenv("TIER0_BANKED_API_POOL_DAILY_CAP_USD", "1")
        patch.setattr(wf, "_funded_run_gate", spend_after_check)
        with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
            _run(pool, tmp_path, use_dbos=use_dbos)
    assert not wire.requests and pool.kinds() == ["opening", "reserve"]
    receipt = _run(pool, tmp_path, use_dbos=use_dbos)
    assert receipt["status"] == "OK" and len(wire.requests) == 1
    assert pool.kinds() == ["opening", "reserve", "reserve", "settle"]


def test_a_dbos_run_makes_one_request_and_records_its_workflow_id(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pytest.importorskip("dbos")
    receipt = _run(funded_google_pool, tmp_path, use_dbos=True)
    assert receipt["status"] == "OK"
    assert receipt["dbos_workflow_id"] == receipt["idempotency_digest_sha256"]
    assert len(wire.requests) == 1
    assert funded_google_pool.kinds() == ["opening", "reserve", "settle"]


# --- What the response says about how it was served --------------------------------------------


def test_another_served_model_settles_at_the_worst_case_and_stops_the_job(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool
    wire.body = _ok_body(modelVersion="gemini-3.8-flash")
    receipt = _run(pool, tmp_path)
    assert receipt["status"] == "STOPPED_SERVED_MODEL_MISMATCH"
    meter = funded_google_pool.data_root / "manifests" / "genai_otel_meter_receipt.v1.json"
    usage = json.loads(meter.read_text())["observations"][0]["token_telemetry"]
    assert receipt["telemetry"]["usage_status"] == "UNMEASURED"
    assert usage["usage_status"] == "UNMEASURED"
    assert usage["estimated_total_cost_usd"] is None
    assert receipt["stop_flags"] == ["served_model_mismatch"]
    assert receipt["google_response"]["served_model"] == "gemini-3.8-flash"
    assert len(wire.requests) == 1
    _assert_stopped_at_worst_case(pool, tmp_path)


@pytest.mark.parametrize("tier", ["priority", "flex"])
def test_a_service_tier_other_than_standard_settles_at_the_worst_case_and_stops_the_job(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, tier: str
) -> None:
    pool = funded_google_pool
    wire.headers = {"x-gemini-service-tier": tier}
    receipt = _run(pool, tmp_path)
    assert receipt["status"] == "STOPPED_SERVICE_TIER_NOT_STANDARD"
    assert receipt["google_response"]["service_tier"] == tier
    _assert_stopped_at_worst_case(pool, tmp_path)


def test_a_stopped_receipt_is_kept_and_replayed_not_called_again(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool
    wire.headers = {"x-gemini-service-tier": "priority"}
    first = _run(pool, tmp_path)
    again = _run(pool, tmp_path)
    assert again["deduplicated"] is True
    assert again["status"] == first["status"] == "STOPPED_SERVICE_TIER_NOT_STANDARD"
    assert len(wire.requests) == 1
    assert pool.kinds() == ["opening", "reserve", "settle"]


# --- Usage ----------------------------------------------------------------------------------------


def test_thinking_tokens_are_billed_as_output(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    """Pydantic AI adds thinking tokens into `output_tokens`; they are priced once, as output."""
    pool = funded_google_pool
    assert _run(pool, tmp_path, suffix="001")["status"] == "OK"
    usage = dict(_ok_body()["usageMetadata"], thoughtsTokenCount=0, totalTokenCount=1020)
    brief_002 = {**BRIEF, "accession": "acc-20260924-002"}
    wire.body = _ok_body(
        candidates=[
            {
                "content": {"role": "model", "parts": [{"text": json.dumps(brief_002)}]},
                "finishReason": "STOP",
            }
        ],
        usageMetadata=usage,
    )
    assert _run(pool, tmp_path, suffix="002", state_dir=tmp_path / "state-2")["status"] == "OK"
    with_thinking, without = (
        Decimal(line["amount_usd"]) for line in pool.lines() if line["kind"] == "settle"
    )
    input_cost = Decimal(900) * Decimal("0.30")
    assert with_thinking == (input_cost + Decimal(150) * Decimal("2.50")) / MILLION
    assert without == (input_cost + Decimal(120) * Decimal("2.50")) / MILLION
    assert with_thinking - without == 30 * Decimal("2.50") / MILLION


@pytest.mark.parametrize("total", [1140, 1890, 1110])
def test_google_usage_counts_tool_and_thought_tokens_once(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, total: int
) -> None:
    wire.body["usageMetadata"] = {
        "promptTokenCount": 1000,
        "cachedContentTokenCount": 750,
        "toolUsePromptTokenCount": 40,
        "candidatesTokenCount": 70,
        "thoughtsTokenCount": 30,
        "totalTokenCount": total,
    }
    if total != 1140:
        with pytest.raises(wf.PaidCallStoppedError):
            _run(funded_google_pool, tmp_path)
        _assert_stopped_at_worst_case(funded_google_pool, tmp_path)
    else:
        receipt = _run(funded_google_pool, tmp_path)
        assert receipt["status"] == "OK"
        assert Decimal(_settle(funded_google_pool)["amount_usd"]) == Decimal("0.0003595")
    assert len(wire.requests) == 1


def test_cached_prompt_tokens_are_priced_at_the_cached_rate(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool
    usage = dict(_ok_body()["usageMetadata"], cachedContentTokenCount=200)
    wire.body = _ok_body(usageMetadata=usage)
    assert _run(pool, tmp_path)["status"] == "OK"
    assert (
        Decimal(_settle(pool)["amount_usd"])
        == (
            Decimal(700) * Decimal("0.30")
            + Decimal(200) * Decimal("0.03")
            + Decimal(150) * Decimal("2.50")
        )
        / MILLION
    )


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0},
        {"promptTokenCount": 900, "candidatesTokenCount": 0, "totalTokenCount": 900},
        {"candidatesTokenCount": 120, "totalTokenCount": 120},
    ],
)
def test_unknown_usage_settles_at_the_worst_case_not_at_zero(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, usage: dict[str, int] | None
) -> None:
    pool = funded_google_pool
    body = _ok_body()
    if usage is None:
        body.pop("usageMetadata")
    else:
        body["usageMetadata"] = usage
    wire.body = body
    receipt = _run(pool, tmp_path)
    # Unknown usage is recorded and paid for in full; it is not by itself a stop.
    assert receipt["status"] == "OK"
    assert receipt["stop_flags"] == []
    assert receipt["google_response"]["usage_known"] is False
    assert receipt["telemetry"]["usage_status"] == "UNMEASURED"
    assert receipt["pool_ledger"]["usage_source"] == "reserved_worst_case"
    assert len(wire.requests) == 1
    _assert_stopped_at_worst_case(pool, tmp_path)
    replay = _run(pool, tmp_path)
    assert replay["original_receipt"] == receipt
    assert replay["original_usage_status"] == "UNMEASURED"
    assert replay["dedup_cost_usd"] == "0" and len(wire.requests) == 1
    for key in ("reserved_worst_case_usd", "settled_usd"):
        altered = {**receipt, "pool_ledger": {**receipt["pool_ledger"], key: "9.99"}}
        with pytest.raises(RuntimeError):
            wf.validate_original_edgar_settlement(altered)


def test_a_usage_extraction_warning_is_an_error_and_settles_at_the_worst_case(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pydantic AI answers a failed usage extraction with zero tokens and only a warning."""
    pool = funded_google_pool
    real_run_sync = pydantic_ai.Agent.run_sync

    def run_sync_then_warn(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = real_run_sync(self, *args, **kwargs)
        warnings.warn(
            "usage could not be read", pydantic_ai.UsageExtractionFailedWarning, stacklevel=2
        )
        return result

    monkeypatch.setattr(pydantic_ai.Agent, "run_sync", run_sync_then_warn)
    with pytest.raises(wf.PaidCallStoppedError) as raised:
        _run(pool, tmp_path)
    assert raised.value.stop_reason == "call_failed_UsageExtractionFailedWarning"
    assert len(wire.requests) == 1
    _assert_stopped_at_worst_case(pool, tmp_path)


# --- The settle is written whatever happens after the call ---------------------------------------


def test_settle_is_written_when_the_step_after_the_call_raises(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("assessment broke after the provider answered")

    monkeypatch.setattr(wf, "_assess_google_response", boom)
    with pytest.raises(wf.PaidCallStoppedError, match="call_failed_RuntimeError") as raised:
        _run(pool, tmp_path)
    assert "assessment broke" not in str(raised.value)
    assert "assessment broke" in str(raised.value.__cause__)
    assert len(wire.requests) == 1
    _assert_stopped_at_worst_case(pool, tmp_path)


def test_settle_is_written_before_the_receipt_step_can_fail(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    kinds_when_receipt_failed: list[list[str]] = []

    def failing_mark_completed(self: Any, *_args: Any, **_kwargs: Any) -> None:
        kinds_when_receipt_failed.append(pool.kinds())
        raise OSError("state store is full")

    monkeypatch.setattr(wf.IdempotencyRegister, "mark_completed", failing_mark_completed)
    with pytest.raises(OSError, match="state store is full"):
        _run(pool, tmp_path)
    assert kinds_when_receipt_failed == [["opening", "reserve", "settle"]]
    settle = _settle(pool)
    assert settle["usage_source"] == "provider_usage"
    assert Decimal(settle["amount_usd"]) == OK_COST


def test_a_telemetry_failure_after_the_call_keeps_the_settle_and_is_not_ok(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool

    def mlflow_down(_payload: dict[str, Any]) -> tuple[str, str]:
        raise ConnectionError("tracking server is down")

    receipt = _run(pool, tmp_path, mlflow_logger=mlflow_down)
    assert receipt["status"] == dm.TELEMETRY_FAILED_STATUS
    assert Decimal(_settle(pool)["amount_usd"]) == OK_COST


# --- The gate, the day total and the replay ------------------------------------------------------


def test_no_request_is_sent_when_the_monthly_cap_is_reached(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    for provider, model in (
        ("anthropic", "claude-opus-5-5"),
        ("openai", "gpt-6.3-astra"),
        ("anthropic", "claude-fable-5-2"),
        ("google", MODEL),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pydantic_ai, "Agent", lambda **kw: pytest.fail("unguarded agent"))
            patch.setattr(
                wf, "_build_live_pydantic_ai_model", lambda *a, **kw: object(), raising=False
            )
            patch.setattr(wf.PoolLedger, "from_env", lambda **kw: pytest.fail("unexpected ledger"))
            with pytest.raises((PermissionError, ValueError)):
                wf.run_edgar_catalyst_workflow(
                    _digest(),
                    _config(
                        tmp_path,
                        provider=provider,
                        model=model,
                        pool_remaining_above_floor_usd=Decimal("10"),
                    ),
                    use_dbos=False,
                    model_override="google-gla:gemini-4-hydrogen" if provider == "google" else None,
                )

    pool = funded_google_pool
    target = Decimal("25.00") - _worst_case(tmp_path) + Decimal("0.0000001")
    pool.ledger.adjust(amount_usd=target - Decimal("4.84"), reason="test: near cap", now=pool.now)
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerCapExceededError):
        _run(pool, tmp_path)
    assert wire.requests == []
    assert wire.client_kwargs == []
    assert pool.ledger.path.read_bytes() == before


@pytest.mark.parametrize(
    "name", ["GOOGLE_API_KEY", "PALM_API_KEY", "VERTEX_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI"]
)
def test_no_request_is_sent_with_a_forbidden_key_variable_set(
    funded_google_pool: Any,
    wire: Wire,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    monkeypatch.setenv(name, "another-key")
    with pytest.raises(PermissionError, match=name):
        _run(funded_google_pool, tmp_path)
    assert wire.requests == []
    assert funded_google_pool.kinds() == ["opening"]


def test_the_second_run_of_a_day_starts_from_the_ledger_day_total(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool
    assert _run(pool, tmp_path, suffix="001")["status"] == "OK"
    brief_002 = {**BRIEF, "accession": "acc-20260924-002"}
    wire.body = _ok_body(
        candidates=[
            {
                "content": {"role": "model", "parts": [{"text": json.dumps(brief_002)}]},
                "finishReason": "STOP",
            }
        ]
    )
    second = _run(pool, tmp_path, suffix="002", state_dir=tmp_path / "state-2")
    assert second["pool_ledger_preflight"]["job_day_total_usd"] == str(OK_COST)
    assert second["pool_ledger_preflight"]["month_total_usd"] == str(Decimal("4.84") + OK_COST)
    assert Decimal(second["telemetry"]["cumulative_daily_spend_usd"]) == 2 * OK_COST
    # A third run under a budget that today's spend has used up is refused before any request.
    budget = 2 * OK_COST + _worst_case(tmp_path) - Decimal("0.0000001")
    with pytest.raises(dm.DailyBudgetExceededError):
        _run(
            pool,
            tmp_path,
            suffix="003",
            state_dir=tmp_path / "state-3",
            daily_budget_usd=budget,
        )
    assert len(wire.requests) == 2


def test_a_completed_filing_is_replayed_without_a_request_a_key_or_a_ledger(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    first = _run(pool, tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY")
    pool.ledger.path.unlink()
    again = _run(pool, tmp_path)
    assert again["deduplicated"] is True
    assert again["original_receipt"]["pool_ledger"] == first["pool_ledger"]
    assert again["dedup_cost_usd"] == "0"
    assert "pool_ledger" not in again and "telemetry" not in again
    assert len(wire.requests) == 1


# --- The meter receipt ---------------------------------------------------------------------------


def test_over_budget_settlement_is_metered_final_and_never_retried(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool
    wire.body = _ok_body(
        usageMetadata={
            "promptTokenCount": 10000,
            "candidatesTokenCount": 10000,
            "totalTokenCount": 20000,
        }
    )
    config: dict[str, Any] = {
        "daily_budget_usd": Decimal("0.02"),
        "genai_meter_receipt_dir": tmp_path / "meter",
    }
    receipt = _run(pool, tmp_path, **config)
    assert receipt["status"] == "STOPPED_SETTLE_ABOVE_RESERVE"
    assert "daily_budget_exceeded" in receipt["stop_flags"]
    assert receipt["genai_meter_receipt"]["written"]
    assert Decimal(_settle(pool)["amount_usd"]) > Decimal("0.02")
    assert _run(pool, tmp_path, **config)["original_receipt"] == receipt
    assert len(wire.requests) == 1


def test_paid_edgar_refuses_proxy_before_reserving(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BANKED_API_TRANSPORT", "omniroute-direct")
    monkeypatch.setenv("OMNIROUTE_EMERGENCY_FALLBACK", "false")
    monkeypatch.setenv("OMNIROUTE_BASE_URL", "http://127.0.0.1:20128")
    with pytest.raises(PermissionError, match="omniroute-direct"):
        _run(funded_google_pool, tmp_path)
    assert funded_google_pool.kinds() == ["opening"]
    assert not wire.requests


def test_missing_wire_model_stops_without_credit_and_keeps_receipt(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    del wire.body["modelVersion"]
    receipt = _run(funded_google_pool, tmp_path)
    assert receipt["status"] == "STOPPED_SERVED_MODEL_MISMATCH"
    meter = funded_google_pool.data_root / "manifests" / "genai_otel_meter_receipt.v1.json"
    usage = json.loads(meter.read_text())["observations"][0]["token_telemetry"]
    assert receipt["telemetry"]["usage_status"] == "UNMEASURED"
    assert usage["usage_status"] == "UNMEASURED"
    assert usage["estimated_total_cost_usd"] is None
    assert receipt["google_response"]["served_model"] == "UNKNOWN"
    assert receipt["genai_meter_receipt"]["written"]
    _assert_stopped_at_worst_case(funded_google_pool, tmp_path)


def test_google_edgar_requires_and_publishes_item_500_receipt(
    funded_google_pool: Any, wire: Wire, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The historical exclusion is reversed. Refuse missing or unusable destinations."""
    pool = funded_google_pool
    with monkeypatch.context() as patch:
        patch.delenv("TIER0_DATA_ROOT", raising=False)
        patch.delenv("TIER0_GENAI_METER_RECEIPT_DIR", raising=False)
        with pytest.raises(PermissionError, match="Item 500"):
            _run(pool, tmp_path)
    broken = tmp_path / "broken"
    (broken / "genai_otel_meter_receipt.v1.json").mkdir(parents=True)
    with pytest.raises(ValueError, match="Item 500"):
        _run(pool, tmp_path, genai_meter_receipt_dir=broken)
    assert not wire.requests

    receipt_dir = tmp_path / "meter-receipts"
    receipt = _run(pool, tmp_path, genai_meter_receipt_dir=receipt_dir)
    assert receipt["status"] == "OK"
    assert receipt["genai_meter_receipt"]["written"]
    assert receipt["genai_meter_receipt"]["observation_count"] == 1
    data = json.loads((receipt_dir / receipt["genai_meter_receipt"]["filename"]).read_text())
    assert data["observations"][0]["provider"] == "google"


def test_edgar_timer_two_run_ids_one_funded_submission(
    funded_google_pool: Any,
    wire: Wire,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import redirect_stdout
    from dataclasses import replace
    from datetime import UTC, datetime
    from io import StringIO

    from tests.test_item827_google_meter_and_jobs import (
        _EDGAR_SERVICE,
        _job_env,
        _unit,
        _unit_inline_python,
    )

    _job_env(monkeypatch)
    scheduled_brief = {**BRIEF, "accession": "acc-20260924-scheduled-ref-001"}
    wire.body = _ok_body(
        candidates=[
            {
                "content": {"role": "model", "parts": [{"text": json.dumps(scheduled_brief)}]},
                "finishReason": "STOP",
            }
        ],
        modelVersion="gemini-4-hydrogen",
    )
    exporter = InMemorySpanExporter()
    pool = funded_google_pool
    now_wall = datetime.now(UTC)
    run = wf.run_edgar_catalyst_workflow

    def offline_run(
        digest: wf.SecFilingDigest, config: wf.WorkflowRunConfig, *, use_dbos: bool
    ) -> dict[str, Any]:
        assert use_dbos
        return run(
            digest,
            replace(config, emit_live_telemetry=False),
            span_exporter=exporter,
            clock=lambda: now_wall,
        )

    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", offline_run)
    code = compile(_unit_inline_python(_unit(_EDGAR_SERVICE)), _EDGAR_SERVICE, "exec")
    path = pool.data_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"

    # DBOS keeps its stderr handler between initializations. Capture only the CLI stdout.
    def run_timer() -> dict[str, Any]:
        with redirect_stdout(StringIO()) as output:
            exec(code, {})  # noqa: S102
        return json.loads(output.getvalue())

    first_stdout = run_timer()
    assert first_stdout["status"] == "OK" and first_stdout["deduplicated"] is False
    first = json.loads(path.read_text())["workflow_receipt"]
    assert first["status"] == "OK" and first["deduplicated"] is False
    ledger = pool.ledger.path.read_bytes()
    replay_stdout = run_timer()
    replay_raw = path.read_text()
    replay = json.loads(replay_raw)
    assert replay_stdout["status"] == "REUSED" and replay_stdout["deduplicated"] is True
    assert replay_stdout["request_count"] == 0 and replay_stdout["dedup_cost_usd"] == "0"
    assert replay["status"] == "REUSED" and replay["deduplicated"] is True
    assert replay["request_count"] == 0 and replay["dedup_cost_usd"] == "0"
    assert replay["run_id"] != first["run_id"] == replay["original_run_id"]
    assert replay["filing_id"] == first["filing_id"]
    assert replay["original_receipt_id"] == first["idempotency_digest_sha256"]
    assert replay["original_status"] == "OK"
    assert replay["original_updated_at_utc"] == now_wall.isoformat().replace("+00:00", "Z")
    assert "telemetry" not in replay and "pool_ledger" not in replay
    assert "settled_usd" not in replay_raw
    assert pool.ledger.path.read_bytes() == ledger
    assert first["dbos_workflow_id"] == first["idempotency_digest_sha256"]
    assert pool.kinds() == ["opening", "reserve", "settle"]
    assert len(wire.requests) == 1
    (span,) = exporter.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert attrs["gen_ai.provider.name"] == attrs["gen_ai.system"] == "gcp.gemini"


def test_legacy_meter_failed_rows_replay_offline_sdk_with_fresh_control(
    funded_google_pool: Any, wire: Wire, tmp_path: Path
) -> None:
    pool = funded_google_pool
    state_dir = tmp_path / "legacy-mf-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    register = wf.IdempotencyRegister(state_dir / "idempotency_register.sqlite")

    exact_digest = _digest("mf-exact")
    suffix_digest = _digest("mf-suffix")
    fresh_digest = _digest("mf-fresh")
    base_cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model=MODEL,
        max_output_tokens=1024,
        state_dir=state_dir,
        emit_live_telemetry=False,
    )

    exact_key = wf._legacy_invocation_digest(exact_digest, base_cfg)
    exact_receipt = {
        "schema_version": "tier0.edgar-catalyst-receipt.v1",
        "status": "METER_FAILED",
        "filing_id": exact_digest.filing_id,
        "advisory_only": True,
        "order_eligible": False,
        "stop_flags": ["METER_PUBLISH_FAILED"],
    }
    assert register.reserve(exact_key, {"filing_id": exact_digest.filing_id})
    register.mark_completed(exact_key, exact_receipt)

    suffix_key = "d" * 64
    suffix_receipt = {
        "schema_version": "tier0.edgar-catalyst-receipt.v1",
        "status": "METER_FAILED",
        "filing_id": f"{suffix_digest.filing_id}-run-abcdef012345",
        "advisory_only": True,
        "order_eligible": False,
        "stop_flags": ["METER_PUBLISH_FAILED"],
    }
    assert register.reserve(suffix_key, {"filing_id": suffix_receipt["filing_id"]})
    register.mark_completed(suffix_key, suffix_receipt)

    ledger_before = pool.ledger.path.read_bytes()
    for target, expected in ((exact_digest, exact_receipt), (suffix_digest, suffix_receipt)):
        replay = wf.run_edgar_catalyst_workflow(
            target, base_cfg, use_dbos=True, clock=lambda: pool.now
        )
        assert replay["deduplicated"] is True
        assert replay["status"] == "METER_FAILED"
        assert replay["request_count"] == 0 and replay["dedup_cost_usd"] == "0"
        assert replay["original_receipt"] == expected
        assert "telemetry" not in replay and "pool_ledger" not in replay
    assert wire.requests == []
    assert pool.ledger.path.read_bytes() == ledger_before
    assert pool.kinds() == ["opening"]

    # Fresh filing control makes exactly one offline mocked SDK call and settles normally.
    fresh_brief = {**BRIEF, "accession": fresh_digest.filing_id}
    wire.body = _ok_body(
        candidates=[
            {
                "content": {"role": "model", "parts": [{"text": json.dumps(fresh_brief)}]},
                "finishReason": "STOP",
            }
        ]
    )
    fresh = wf.run_edgar_catalyst_workflow(
        fresh_digest, base_cfg, use_dbos=True, clock=lambda: pool.now
    )
    assert fresh["status"] == "OK" and fresh["deduplicated"] is False
    assert len(wire.requests) == 1
    assert pool.kinds() == ["opening", "reserve", "settle"]


def test_item1242_mismatched_brief_accession_never_publishes_ok_sdk_workflow_systemd_dagster(
    funded_google_pool: Any,
    wire: Wire,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Item 1242 negative fixture (pre-abec537a): model returns acc-20260924-001 for scheduled ref.

    Across workflow (DBOS), systemd inline unit, and Dagster op:
    - Tick 1 MUST NOT publish OK (stdout, manifest, systemd, or Dagster);
    - Settled ONCE at worst case and recorded ONCE in SQLite;
    - Tick 2 makes ZERO second paid call, ZERO second reservation, ZERO double settlement,
      and NEVER publishes OK or REUSED.
    """
    import sqlite3
    from dataclasses import replace
    from datetime import UTC, datetime

    from tests.test_item827_google_meter_and_jobs import (
        _EDGAR_SERVICE,
        _job_env,
        _unit,
        _unit_inline_python,
    )

    import tier0_sota.definitions as defs

    pytest.importorskip("dbos")
    _job_env(monkeypatch)
    pool = funded_google_pool
    now_wall = datetime.now(UTC)

    # Exact pre-abec537a mismatched response: BRIEF['accession'] == 'acc-20260924-001'
    # while the scheduled reference filing is 'acc-20260924-scheduled-ref-001'.
    assert BRIEF["accession"] == "acc-20260924-001"
    wire.body = _ok_body()

    # 1. Direct DBOS workflow path.
    wf_state = tmp_path / "wf-mismatched-state"
    wf_out = tmp_path / "wf-out" / "brief.json"
    scheduled_digest = _digest("scheduled-ref-001")
    wf_cfg = _config(
        tmp_path,
        state_dir=wf_state,
        out_receipt_path=wf_out,
        run_id="item1242-wf-tick-1",
    )
    first = wf.run_edgar_catalyst_workflow(
        scheduled_digest,
        wf_cfg,
        mlflow_logger=lambda _p: ("1", "run-1242-wf"),
        use_dbos=True,
        clock=lambda: now_wall,
    )
    assert first["status"] == "STOPPED_BRIEF_FILING_MISMATCH"
    assert first["deduplicated"] is False
    assert "brief_filing_mismatch" in first["stop_flags"]
    assert len(wire.requests) == 1
    assert pool.kinds() == ["opening", "reserve", "settle"]
    settle_1 = _settle(pool)
    assert settle_1["usage_source"] == "reserved_worst_case"
    assert wf_out.is_file() and json.loads(wf_out.read_text(encoding="utf-8"))["status"] != "OK"
    wf_db = wf_state / "idempotency_register.sqlite"
    with sqlite3.connect(wf_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1

    ledger_after_wf_tick1 = pool.ledger.path.read_bytes()
    second = wf.run_edgar_catalyst_workflow(
        scheduled_digest,
        replace(wf_cfg, run_id="item1242-wf-tick-2"),
        mlflow_logger=lambda _p: ("1", "run-1242-wf-2"),
        use_dbos=True,
        clock=lambda: now_wall,
    )
    assert second["deduplicated"] is True
    assert second["status"] == "STOPPED_BRIEF_FILING_MISMATCH"
    assert second["request_count"] == 0 and second["dedup_cost_usd"] == "0"
    assert len(wire.requests) == 1
    assert pool.ledger.path.read_bytes() == ledger_after_wf_tick1
    assert pool.kinds() == ["opening", "reserve", "settle"]
    with sqlite3.connect(wf_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1

    # 2. Systemd inline unit path (fresh isolated state under pool.data_root).
    # Unset TIER0_EDGAR_CATALYST_MODEL resolves to DEFAULT_GOOGLE_MODEL_ID ('gemini-4-hydrogen'),
    # so keep #455's modelVersion expectation intact so the stop reason is strictly brief mismatch.
    wire.body = _ok_body(modelVersion=wf.DEFAULT_GOOGLE_MODEL_ID)
    real_run = wf.run_edgar_catalyst_workflow
    exporter = InMemorySpanExporter()

    def offline_run(
        digest: wf.SecFilingDigest, config: wf.WorkflowRunConfig, *, use_dbos: bool
    ) -> dict[str, Any]:
        assert use_dbos is True
        return real_run(
            digest,
            replace(config, emit_live_telemetry=False),
            span_exporter=exporter,
            clock=lambda: now_wall,
        )

    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", offline_run)
    code = compile(_unit_inline_python(_unit(_EDGAR_SERVICE)), _EDGAR_SERVICE, "exec")
    schedule_receipt = (
        pool.data_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    systemd_db = (
        pool.data_root / "manifests" / "edgar_catalyst_state" / "idempotency_register.sqlite"
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as sys_tick1:
        exec(code, {})  # noqa: S102
    assert sys_tick1.value.code not in (0, None)
    tick1_out = capsys.readouterr().out
    assert '"status": "OK"' not in tick1_out
    assert not schedule_receipt.exists()
    assert len(wire.requests) == 2
    assert pool.kinds() == ["opening", "reserve", "settle", "reserve", "settle"]
    with sqlite3.connect(systemd_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1
    ledger_after_sys_tick1 = pool.ledger.path.read_bytes()

    # Systemd Tick 2: still fails closed, zero additional HTTP calls/reserves/settlements.
    with pytest.raises(SystemExit) as sys_tick2:
        exec(code, {})  # noqa: S102
    assert sys_tick2.value.code not in (0, None)
    tick2_out = capsys.readouterr().out
    assert '"status": "OK"' not in tick2_out and '"status": "REUSED"' not in tick2_out
    assert not schedule_receipt.exists()
    assert len(wire.requests) == 2
    assert pool.ledger.path.read_bytes() == ledger_after_sys_tick1
    with sqlite3.connect(systemd_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1

    # 3. Dagster op path (fresh isolated data_root for a fresh Dagster call + Tick 2 replay).
    from tests.test_item827_google_meter_and_jobs import _write_test_filing

    dag_root = tmp_path / "dagster-mismatched-root"
    (dag_root / "manifests").mkdir(parents=True, exist_ok=True)
    _write_test_filing(dag_root)
    dag_ledger = dag_root / "manifests" / pool.ledger.path.name
    dag_ledger.write_bytes(ledger_after_sys_tick1)
    dag_ledger.chmod(0o600)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(dag_root))
    dag_schedule_receipt = (
        dag_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    dag_db = dag_root / "manifests" / "edgar_catalyst_state" / "idempotency_register.sqlite"

    with pytest.raises(RuntimeError, match="STOPPED_BRIEF_FILING_MISMATCH"):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    assert not dag_schedule_receipt.exists()
    assert len(wire.requests) == 3
    dag_ledger_after_tick1 = dag_ledger.read_bytes()
    with sqlite3.connect(dag_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1

    # Dagster Tick 2: still raises RuntimeError, zero new HTTP call, zero new reserve/settle.
    with pytest.raises(RuntimeError, match="STOPPED_BRIEF_FILING_MISMATCH"):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    assert not dag_schedule_receipt.exists()
    assert len(wire.requests) == 3
    assert dag_ledger.read_bytes() == dag_ledger_after_tick1
    with sqlite3.connect(dag_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1
