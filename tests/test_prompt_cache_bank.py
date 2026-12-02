"""100% offline test suite for Item #291 Track B banked prompt-cache & batch engine."""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Mapping
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import dspy
import pytest
from evals.catalyst_research_eval import (
    EXPECTED_RISK_SHA256,
    build_cached_sec_catalyst_rubric_batch,
    enforce_catalyst_pit_holdout_seal,
    verify_openai_sec_catalyst_structured_output,
)
from evals.dspy_self_reflect import build_omniroute_dspy_lm, get_dspy_lm_cache_metadata
from evals.prompt_cache_bank import (
    FIT_END_DATE,
    MAX_ANTHROPIC_CACHE_BREAKPOINTS,
    MIN_CACHEABLE_TOKENS_HAIKU,
    MIN_CACHEABLE_TOKENS_SONNET_OPUS,
    OPENAI_CORPUS_AUDIT_RESPONSE_FORMAT,
    OPENAI_CORPUS_AUDIT_SCHEMA_SHA256,
    OPENAI_EVAL_GRADER_RESPONSE_FORMAT,
    OPENAI_EVAL_GRADER_SCHEMA_SHA256,
    OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
    OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
    SEALED_HOLDOUT_END_DATE,
    SEALED_HOLDOUT_START_DATE,
    AnthropicBatchItem,
    CrossFamilyEvalItem,
    DailyBudgetExceededError,
    EndpointAllowlistError,
    HttpResponse,
    PrefixStabilityError,
    SealedHoldoutViolationError,
    SecFilingDigest,
    anonymize_pit_text,
    assert_pit_holdout_seal,
    build_anthropic_message_batch_jsonl,
    build_cached_prefix_blocks,
    build_cross_family_eval_dspy_workload,
    build_multi_breakpoint_corpus_audit_workload,
    build_openai_batch_jsonl,
    build_openai_cached_request,
    build_sec_dilution_catalyst_workload,
    compute_prompt_cache_telemetry,
    derive_issuer_alias,
    make_anthropic_cache_control,
    send_anthropic_message,
    send_openai_cached_request,
    submit_anthropic_message_batch,
    submit_openai_batch,
    validate_provider_endpoint_url,
    verify_immutable_response_format,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_STATIC_SONNET_PREFIX = "tier0 invariant static rubric token " * 150  # > 1024 and < 2048 tokens
_STATIC_HAIKU_PREFIX = "tier0 invariant static haiku rubric token " * 300  # > 2048 tokens


def test_prefix_builder_canonical_order_determinism_and_tail_isolation() -> None:
    tools_a = [
        {"name": "z_tool", "description": "Z", "input_schema": {"b": 2, "a": 1}},
        {"name": "a_tool", "description": "A", "input_schema": {"y": 9, "x": 8}},
    ]
    tools_b = [
        {"name": "a_tool", "input_schema": {"x": 8, "y": 9}, "description": "A"},
        {"input_schema": {"a": 1, "b": 2}, "description": "Z", "name": "z_tool"},
    ]
    bundle_1 = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        tools=tools_a,
        system_blocks=[_STATIC_SONNET_PREFIX],
        static_messages=[{"role": "user", "content": "Static corpus checkpoint alpha"}],
        dynamic_messages=[
            {
                "role": "user",
                "content": (
                    "Dynamic tail may contain volatile 2026-10-01T14:30:00Z and "
                    "550e8400-e29b-41d4-a716-446655440000 safely."
                ),
            }
        ],
        cache_tools=True,
    )
    bundle_2 = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        tools=tools_b,
        system_blocks=[_STATIC_SONNET_PREFIX],
        static_messages=[{"role": "user", "content": "Static corpus checkpoint alpha"}],
        dynamic_messages=[{"role": "user", "content": "Completely different tail item #2"}],
        cache_tools=True,
    )
    assert bundle_1.prefix_sha256 == bundle_2.prefix_sha256
    assert bundle_1.sticky_session_id == bundle_2.sticky_session_id
    assert bundle_1.breakpoint_count == 3  # tools + system + static_messages
    assert [t["name"] for t in bundle_1.tools] == ["a_tool", "z_tool"]
    assert bundle_1.tools[-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert bundle_1.system[-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert bundle_1.static_messages[-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }

    params = bundle_1.to_anthropic_params(max_tokens=512)
    assert list(params.keys())[:5] == ["model", "max_tokens", "tools", "system", "messages"]
    assert len(params["messages"]) == 2
    assert "cache_control" not in params["messages"][-1]["content"][0]


def test_prefix_builder_rejects_volatile_timestamps_uuids_thresholds_ttls_and_breakpoints() -> None:
    # ISO-8601 timestamp before breakpoint -> fail closed
    with pytest.raises(PrefixStabilityError, match="ISO-8601"):
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            system_blocks=[f"{_STATIC_SONNET_PREFIX} generated_at=2026-10-01T14:30:00Z"],
        )

    # UUID before breakpoint -> fail closed
    with pytest.raises(PrefixStabilityError, match="UUID"):
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            system_blocks=[_STATIC_SONNET_PREFIX],
            static_messages=[
                {
                    "role": "user",
                    "content": "request_id=550e8400-e29b-41d4-a716-446655440000",
                }
            ],
        )

    # cache_control on dynamic tail -> fail closed
    with pytest.raises(PrefixStabilityError, match="dynamic tail"):
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            system_blocks=[_STATIC_SONNET_PREFIX],
            dynamic_messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "dynamic",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                }
            ],
        )

    # Unknown TTL -> fail closed
    assert make_anthropic_cache_control("1h") == {"type": "ephemeral", "ttl": "1h"}
    assert make_anthropic_cache_control("5m") == {"type": "ephemeral", "ttl": "5m"}
    with pytest.raises(PrefixStabilityError, match="TTL"):
        make_anthropic_cache_control(cast(Any, "24h"))

    # Minimum cacheable token thresholds: 1024 for Sonnet/Opus, 2048 for Haiku
    with pytest.raises(PrefixStabilityError, match=str(MIN_CACHEABLE_TOKENS_SONNET_OPUS)):
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            system_blocks=["too short prefix"],
        )
    with pytest.raises(PrefixStabilityError, match=str(MIN_CACHEABLE_TOKENS_HAIKU)):
        build_cached_prefix_blocks(
            model="claude-haiku-4-5-20251001",
            system_blocks=[_STATIC_SONNET_PREFIX],  # >1024 but <2048
        )
    haiku_ok = build_cached_prefix_blocks(
        model="claude-haiku-4-5-20251001",
        system_blocks=[_STATIC_HAIKU_PREFIX],
    )
    assert haiku_ok.estimated_prefix_tokens >= MIN_CACHEABLE_TOKENS_HAIKU

    # Max 4 cache breakpoints: 4 accepted, 5 rejected
    four_bp = build_cached_prefix_blocks(
        model="claude-opus-4-5-20251101",
        tools=[{"name": "tool_a", "description": "desc"}],
        cache_tools=True,
        system_blocks=[
            {"type": "text", "text": _STATIC_SONNET_PREFIX, "cache_breakpoint": True},
            {"type": "text", "text": "System layer two", "cache_breakpoint": True},
        ],
        static_messages=[{"role": "user", "content": "Dossier", "cache_breakpoint": True}],
    )
    assert four_bp.breakpoint_count == MAX_ANTHROPIC_CACHE_BREAKPOINTS

    with pytest.raises(PrefixStabilityError, match="at most 4 cache breakpoints"):
        build_cached_prefix_blocks(
            model="claude-opus-4-5-20251101",
            tools=[{"name": "tool_a", "description": "desc"}],
            cache_tools=True,
            system_blocks=[
                {"type": "text", "text": _STATIC_SONNET_PREFIX, "cache_breakpoint": True},
                {"type": "text", "text": "System layer two", "cache_breakpoint": True},
            ],
            static_messages=[
                {"role": "user", "content": "Dossier 1", "cache_breakpoint": True},
                {"role": "assistant", "content": "Dossier 2", "cache_breakpoint": True},
            ],
        )


def test_anthropic_batch_prefix_sorting_dummy_prewarmer_ban_and_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix_a = _STATIC_SONNET_PREFIX + " alpha_rubric"
    prefix_b = _STATIC_SONNET_PREFIX + " beta_rubric"
    b_a1 = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[prefix_a],
        dynamic_messages=[{"role": "user", "content": "item A1"}],
    )
    b_a2 = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[prefix_a],
        dynamic_messages=[{"role": "user", "content": "item A2"}],
    )
    b_b1 = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[prefix_b],
        dynamic_messages=[{"role": "user", "content": "item B1"}],
    )
    b_b2 = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[prefix_b],
        dynamic_messages=[{"role": "user", "content": "item B2"}],
    )
    assert b_a1.prefix_sha256 == b_a2.prefix_sha256
    assert b_b1.prefix_sha256 == b_b2.prefix_sha256
    assert b_a1.prefix_sha256 != b_b1.prefix_sha256

    # Interleaved input order MUST be grouped consecutively by prefix_sha256
    interleaved = [
        AnthropicBatchItem(custom_id="item_a2", prefix_bundle=b_a2, max_tokens=512),
        AnthropicBatchItem(custom_id="item_b2", prefix_bundle=b_b2, max_tokens=512),
        AnthropicBatchItem(custom_id="item_a1", prefix_bundle=b_a1, max_tokens=512),
        AnthropicBatchItem(custom_id="item_b1", prefix_bundle=b_b1, max_tokens=512),
    ]
    jsonl, reqs = build_anthropic_message_batch_jsonl(interleaved)
    lines = [json.loads(line) for line in jsonl.strip().splitlines()]
    assert len(lines) == 4 and len(reqs) == 4
    cids = [r["custom_id"] for r in lines]
    # Both A items must be contiguous and both B items must be contiguous
    assert {tuple(cids[:2]), tuple(cids[2:])} == {("item_a1", "item_a2"), ("item_b1", "item_b2")}

    # Dummy pre-warmers with max_tokens <= 0 or bool MUST fail closed
    for bad_max in (0, -5, False, True):
        with pytest.raises(PrefixStabilityError, match="Dummy pre-warmer forbidden"):
            build_anthropic_message_batch_jsonl(
                [
                    AnthropicBatchItem(
                        custom_id="bad_prewarm", prefix_bundle=b_a1, max_tokens=bad_max
                    )
                ]
            )

    # Duplicate custom_id fails closed
    with pytest.raises(ValueError, match="Duplicate custom_id"):
        build_anthropic_message_batch_jsonl(
            [
                AnthropicBatchItem(custom_id="dup_1", prefix_bundle=b_a1, max_tokens=256),
                AnthropicBatchItem(custom_id="dup_1", prefix_bundle=b_a2, max_tokens=256),
            ]
        )

    # Offline mock transport verification: direct Anthropic + loopback OmniRoute
    captured: list[tuple[str, str, Mapping[str, str], bytes | None]] = []

    def mock_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        del timeout
        captured.append((method, url, dict(headers), body))
        return HttpResponse(
            status=200,
            body=json.dumps(
                {"id": "msgbatch_test_01", "processing_status": "in_progress"}
            ).encode(),
            headers={"content-type": "application/json"},
        )

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        send_anthropic_message(b_a1, http_transport=mock_transport)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-ephemeral-key-never-committed")
    res_direct = send_anthropic_message(b_a1, max_tokens=256, http_transport=mock_transport)
    assert res_direct["id"] == "msgbatch_test_01"
    assert captured[-1][1] == "https://api.anthropic.com/v1/messages"
    assert captured[-1][2]["x-api-key"] == "test-ephemeral-key-never-committed"
    assert captured[-1][2]["X-Session-Id"] == b_a1.sticky_session_id

    res_omni = submit_anthropic_message_batch(
        interleaved,
        base_url="http://127.0.0.1:20128",
        http_transport=mock_transport,
    )
    assert res_omni["processing_status"] == "in_progress"
    assert captured[-1][1] == "http://127.0.0.1:20128/v1/messages/batches"
    assert captured[-1][2]["X-Session-Id"].startswith("tier0-anth-batch-")


def test_endpoint_allowlist_fail_closed() -> None:
    assert (
        validate_provider_endpoint_url("https://api.anthropic.com", provider="anthropic").port
        == 443
    )
    assert (
        validate_provider_endpoint_url(
            "http://127.0.0.1:20128", provider="anthropic"
        ).is_omniroute_loopback
        is True
    )
    assert (
        validate_provider_endpoint_url(
            "http://localhost:20128/v1", provider="openai"
        ).is_omniroute_loopback
        is True
    )
    assert validate_provider_endpoint_url("https://api.openai.com", provider="openai").port == 443

    bad_urls: list[tuple[str, Any]] = [
        ("http://api.anthropic.com", "anthropic"),  # non-TLS direct
        ("https://api.anthropic.com:8443", "anthropic"),  # wrong port
        ("https://api.openai.com", "anthropic"),  # cross-provider mismatch
        ("https://api.anthropic.com", "openai"),  # cross-provider mismatch
        ("https://evil.example.com", "openai"),  # arbitrary host
        ("https://user:pass@api.anthropic.com", "anthropic"),  # embedded userinfo
        ("http://127.0.0.1:4001", "anthropic"),  # forbidden live broker port
        ("http://127.0.0.1:7496", "openai"),  # forbidden live broker port
        ("http://127.0.0.1:8796", "omniroute"),  # forbidden live broker port
        ("http://127.0.0.1:8798", "omniroute"),  # forbidden live broker port
        ("http://127.0.0.1:8080", "omniroute"),  # non-20128 loopback port
        ("https://127.0.0.1:20128", "omniroute"),  # wrong loopback scheme
        ("file:///etc/passwd", "anthropic"),  # non-HTTP scheme
        ("https://api.openai.com?foo=bar", "openai"),  # query injection
    ]
    for url, prov in bad_urls:
        with pytest.raises(EndpointAllowlistError):
            validate_provider_endpoint_url(url, provider=prov)


def test_openai_24h_cache_immutable_schema_batch_and_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Frozen schema constants cannot be mutated
    mutable_alias = cast(Any, OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT)
    with pytest.raises(TypeError):
        mutable_alias["type"] = "mutated"

    assert (
        verify_immutable_response_format(
            OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        )
        == OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256
    )
    assert (
        verify_immutable_response_format(
            OPENAI_EVAL_GRADER_RESPONSE_FORMAT, OPENAI_EVAL_GRADER_SCHEMA_SHA256
        )
        == OPENAI_EVAL_GRADER_SCHEMA_SHA256
    )
    assert (
        verify_immutable_response_format(
            OPENAI_CORPUS_AUDIT_RESPONSE_FORMAT, OPENAI_CORPUS_AUDIT_SCHEMA_SHA256
        )
        == OPENAI_CORPUS_AUDIT_SCHEMA_SHA256
    )

    # Schema drift fails closed immediately
    drifted = json.loads(
        json.dumps(dict(OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT), default=dict)
    )
    drifted["json_schema"]["name"] = "drifted_schema_name"
    with pytest.raises(PrefixStabilityError, match="schema drift"):
        build_openai_cached_request(
            model="gpt-5-mini",
            static_system_prompt=_STATIC_SONNET_PREFIX,
            dynamic_user_content="Score filing 1",
            response_format=drifted,
            expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        )

    # Unsupported model for 24h retention fails closed
    with pytest.raises(PrefixStabilityError, match="24h"):
        build_openai_cached_request(
            model="gpt-4o-mini",
            static_system_prompt=_STATIC_SONNET_PREFIX,
            dynamic_user_content="Score filing 1",
            response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
            retention="24h",
        )

    req_a1 = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt=_STATIC_SONNET_PREFIX + " rubric_A",
        dynamic_user_content="Filing A1",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        retention="24h",
    )
    req_a2 = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt=_STATIC_SONNET_PREFIX + " rubric_A",
        dynamic_user_content="Filing A2",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        retention="24h",
    )
    req_b1 = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt=_STATIC_SONNET_PREFIX + " rubric_B",
        dynamic_user_content="Filing B1",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        retention="24h",
    )
    assert req_a1.prompt_cache_key == req_a2.prompt_cache_key
    assert req_a1.prompt_cache_key != req_b1.prompt_cache_key
    assert req_a1.payload["prompt_cache_retention"] == "24h"
    assert req_a1.payload["prompt_cache_key"] == req_a1.prompt_cache_key

    # OpenAI batch groups identical prefix hashes consecutively
    jsonl, ordered = build_openai_batch_jsonl([("a2", req_a2), ("b1", req_b1), ("a1", req_a1)])
    parsed_lines = [json.loads(ln) for ln in jsonl.strip().splitlines()]
    assert len(parsed_lines) == 3 and len(ordered) == 3
    ids = [row["custom_id"] for row in parsed_lines]
    assert ids in (["a1", "a2", "b1"], ["b1", "a1", "a2"])

    # Offline mock HTTP transport for OpenAI direct & batch
    calls: list[tuple[str, str, Mapping[str, str]]] = []

    def mock_oai_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        del body, timeout
        calls.append((method, url, dict(headers)))
        return HttpResponse(
            status=200,
            body=json.dumps({"id": "batch_oai_01", "status": "validating"}).encode(),
            headers={"content-type": "application/json"},
        )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        send_openai_cached_request(req_a1, http_transport=mock_oai_transport)

    monkeypatch.setenv("OPENAI_API_KEY", "test-oai-ephemeral-key")
    resp = send_openai_cached_request(req_a1, http_transport=mock_oai_transport)
    assert resp["id"] == "batch_oai_01"
    assert calls[-1][1] == "https://api.openai.com/v1/chat/completions"
    assert calls[-1][2]["X-Session-Id"] == req_a1.sticky_session_id

    batch_resp = submit_openai_batch(
        input_file_id="file-abc123",
        base_url="http://localhost:20128",
        http_transport=mock_oai_transport,
    )
    assert batch_resp["status"] == "validating"
    assert calls[-1][1] == "http://localhost:20128/v1/batches"


def test_telemetry_95pct_batch_savings_drift_alert_and_daily_budget_cap() -> None:
    # Anthropic batched 100% cache read -> exact 0.05x (95% input savings)
    t_batch = compute_prompt_cache_telemetry(
        {
            "input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 10000,
            "output_tokens": 500,
        },
        provider="anthropic",
        model="claude-sonnet-4-5-20250929",
        is_batch=True,
        cache_ttl="1h",
    )
    assert t_batch.cache_read_ratio == Decimal("1")
    assert t_batch.effective_input_cost_multiplier == Decimal("0.05")
    assert t_batch.input_savings_pct == Decimal("95.00")
    assert t_batch.prefix_drift_alert is False
    # 10,000 * 0.10 * 0.50 * $3/1M = $0.00150; 500 * 0.50 * $15/1M = $0.00375
    assert t_batch.estimated_input_cost_usd == Decimal("0.0015")
    assert t_batch.estimated_output_cost_usd == Decimal("0.00375")
    assert t_batch.estimated_total_cost_usd == Decimal("0.00525")

    # Anthropic steady-state cache_read_ratio < 0.80 triggers prefix_drift_alert
    t_drift = compute_prompt_cache_telemetry(
        {
            "input_tokens": 3000,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 7000,
            "output_tokens": 200,
        },
        provider="anthropic",
        model="claude-sonnet-4-5-20250929",
        is_batch=False,
        cache_ttl="1h",
    )
    assert t_drift.cache_read_ratio == Decimal("0.7")
    assert t_drift.prefix_drift_alert is True

    # Warmup run does not trigger prefix_drift_alert
    t_warmup = compute_prompt_cache_telemetry(
        {
            "input_tokens": 100,
            "cache_creation_input_tokens": 9900,
            "cache_read_input_tokens": 0,
            "output_tokens": 200,
        },
        provider="anthropic",
        model="claude-sonnet-4-5-20250929",
        is_batch=True,
        cache_ttl="1h",
        is_warmup=True,
    )
    assert t_warmup.prefix_drift_alert is False
    # 1h cache write = 2.0x * 0.50 batch = 1.00x; uncached = 1.0x * 0.50 = 0.50x
    assert t_warmup.effective_input_cost_multiplier == Decimal("0.995")

    # OpenAI usage parsing (both prompt_tokens_details and Responses API input_tokens_details)
    t_oai = compute_prompt_cache_telemetry(
        {
            "prompt_tokens": 10000,
            "prompt_tokens_details": {"cached_tokens": 9000},
            "completion_tokens": 400,
        },
        provider="openai",
        model="gpt-5-mini",
        is_batch=True,
        cache_ttl="24h",
    )
    assert t_oai.cache_read_ratio == Decimal("0.9")
    assert t_oai.prefix_drift_alert is False
    # (1000*1 + 9000*0.10)*0.50 / 10000 = 950 / 10000 = 0.095
    assert t_oai.effective_input_cost_multiplier == Decimal("0.095")

    # Invalid OpenAI usage where cached_tokens > prompt_tokens fails closed
    with pytest.raises(ValueError, match="cannot exceed"):
        compute_prompt_cache_telemetry(
            {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 200}},
            provider="openai",
            model="gpt-5-mini",
            cache_ttl="24h",
        )

    # Daily budget USD spend cap guard (post-flight & pre-flight)
    with pytest.raises(DailyBudgetExceededError):
        compute_prompt_cache_telemetry(
            {
                "input_tokens": 100000,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 10000,
            },
            provider="anthropic",
            model="claude-opus-4-5-20251101",
            cache_ttl="1h",
            daily_budget_usd=Decimal("1.00"),
            prior_daily_spend_usd=Decimal("0.50"),
        )

    http_called = False

    def fail_if_called(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        nonlocal http_called
        del method, url, headers, body, timeout
        http_called = True
        return HttpResponse(status=200, body=b"{}", headers={})

    bundle = build_cached_prefix_blocks(
        model="claude-opus-4-5-20251101",
        system_blocks=[_STATIC_SONNET_PREFIX],
        dynamic_messages=[{"role": "user", "content": "hi"}],
    )
    with pytest.raises(DailyBudgetExceededError):
        send_anthropic_message(
            bundle,
            max_tokens=4096,
            api_key="test-key",
            daily_budget_usd=Decimal("0.01"),
            prior_daily_spend_usd=Decimal("0.005"),
            http_transport=fail_if_called,
        )
    assert http_called is False


def test_pit_holdout_seal_exhaustive_and_anonymization() -> None:
    # FIT boundary <= 2026-10-01 passes
    assert assert_pit_holdout_seal("2026-10-01") == FIT_END_DATE
    assert enforce_catalyst_pit_holdout_seal(date(2026, 9, 15)) == date(2026, 9, 15)

    # EVERY SINGLE DATE in sealed holdout 2026-10-02..2026-10-15 MUST fail closed unconditionally
    cur = SEALED_HOLDOUT_START_DATE
    checked = 0
    while cur <= SEALED_HOLDOUT_END_DATE:
        for allow_post in (False, True):
            with pytest.raises(SealedHoldoutViolationError):
                assert_pit_holdout_seal(cur.isoformat(), allow_postwall_live=allow_post)
            with pytest.raises(SealedHoldoutViolationError):
                enforce_catalyst_pit_holdout_seal(cur, allow_postwall_live=allow_post)
        cur += timedelta(days=1)
        checked += 1
    assert checked == 14

    # Post-wall date > 2026-10-15 fails in FIT mode, allowed only when allow_postwall_live=True
    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal("2026-10-16", allow_postwall_live=False)
    assert assert_pit_holdout_seal("2026-10-16", allow_postwall_live=True) == date(2026, 10, 16)

    # Invalid / unparseable dates fail closed
    bad_dates: tuple[Any, ...] = (
        "",
        "not-a-date",
        "2026/10/01",
        "2026-02-30",
        "10-01-2026",
        None,
        True,
        20261001,
    )
    for bad_date in bad_dates:
        with pytest.raises(SealedHoldoutViolationError):
            assert_pit_holdout_seal(bad_date)

    # Deterministic ticker, company, CIK, and date anonymization
    anon_text, alias = anonymize_pit_text(
        "On September 15, 2026 (2026-09-15), NVIDIA Corporation ($NVDA, CIK 0001045810) reported "
        "Q3 2026 revenue up 94% YoY; NVDA raised FY2026 guidance.",
        ticker="NVDA",
        company_name="NVIDIA Corporation",
        cik="0001045810",
        filing_date=date(2026, 9, 15),
    )
    assert alias == derive_issuer_alias("NVDA")
    assert "NVDA" not in anon_text
    assert "NVIDIA" not in anon_text
    assert "1045810" not in anon_text
    assert "2026-09-15" not in anon_text
    assert "September 15, 2026" not in anon_text
    assert "2026" not in anon_text
    assert alias in anon_text


def test_all_three_sota_workloads_offline_ready() -> None:
    # Workload 1: SEC 8-K / 10-Q / S-3 Dilution & Catalyst Batch Scorer
    filings = [
        SecFilingDigest(
            filing_id="NVDA_2026-09-15_8K",
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            cik="0001045810",
            form_type="8-K",
            filing_date="2026-09-15",
            items=("2.02", "1.01"),
            excerpt_text=(
                "NVIDIA Corporation ($NVDA) filed 8-K on 2026-09-15 raising full-year "
                "guidance by 18%."
            ),
        ),
        SecFilingDigest(
            filing_id="BIOT_2026-09-20_S3",
            ticker="BIOT",
            company_name="Biotech Labs Inc",
            form_type="S-3",
            filing_date="2026-09-20",
            items=(),
            excerpt_text=(
                "Biotech Labs Inc (BIOT) filed $250M S-3 ATM shelf offering on September 20, 2026."
            ),
        ),
    ]
    w1 = build_sec_dilution_catalyst_workload(filings)
    assert w1.pit_mode == "FIT_ANONYMIZED"
    assert len(w1.anthropic_batch_requests) == 2
    assert len(w1.openai_batch_requests) == 2
    assert w1.openai_schema_sha256 == OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256
    # Verify zero raw ticker/date leakage inside LLM message text (even from filing_id)
    for req in w1.anthropic_batch_requests:
        user_text = req["params"]["messages"][-1]["content"][0]["text"]
        assert "NVDA" not in user_text
        assert "BIOT" not in user_text
        assert "2026-09-15" not in user_text
        assert "2026-09-20" not in user_text
        assert req["params"]["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    for oai_req in w1.openai_batch_requests:
        assert oai_req["body"]["prompt_cache_retention"] == "24h"
        assert oai_req["body"]["prompt_cache_key"] == w1.openai_prompt_cache_key
        user_text = oai_req["body"]["messages"][-1]["content"]
        assert "NVDA" not in user_text and "BIOT" not in user_text

    # Sealed holdout filing in Workload 1 MUST fail closed
    with pytest.raises(SealedHoldoutViolationError):
        build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id="holdout_trap",
                    ticker="NVDA",
                    form_type="8-K",
                    filing_date="2026-10-08",
                    excerpt_text="Holdout filing must be rejected.",
                )
            ]
        )

    # Workload 2: Cross-Family Cached Eval & DSPy+GEPA Prompt Compiler
    w2 = build_cross_family_eval_dspy_workload(
        [
            CrossFamilyEvalItem(
                item_id="eval_dspy_01",
                eval_framework="dspy_gepa",
                candidate_payload="Keep 1000 RPM scarcity and immutable risk.py.",
                reference_metrics="mean_bps=18.5 dsr=0.97 pbo=0.14",
            ),
            CrossFamilyEvalItem(
                item_id="eval_inspect_02",
                eval_framework="inspect_ai",
                candidate_payload="Verified 7/7 safety invariants.",
                reference_metrics="inspect_accuracy=1.0",
            ),
        ],
        adr_invariants_appendix="ADR-0018 prompt caching active; ADR-0041 1,000 RPM scarcity.",
    )
    assert w2.sticky_session_id.startswith("tier0-eval-dspy-")
    assert len(w2.anthropic_batch_requests) == 2
    assert len(w2.openai_batch_requests) == 2
    assert w2.openai_schema_sha256 == OPENAI_EVAL_GRADER_SCHEMA_SHA256

    # Workload 3: Multi-Breakpoint Full-Corpus ADR / Upstream-Release / EOD Post-Mortem Deep Audit
    w3 = build_multi_breakpoint_corpus_audit_workload(
        adr_corpus_text=(
            "ADR-0018: Multi-Model Harness & Banked Prompt Cache. ADR-0041: 1,000 RPM Scarcity."
        ),
        session_dossier_text=(
            "EOD Post-Mortem: paper_only=True, live_execution_enabled=False, profit_factor=1.42."
        ),
        audit_questions=[
            ("angle_safety", "Verify zero hot-path LLM contamination and immutable risk.py."),
            (
                "angle_economics",
                "Verify 1h/24h prompt cache economics and daily USD budget guards.",
            ),
        ],
    )
    assert w3.breakpoint_count == 2
    assert len(w3.anthropic_batch_requests) == 2
    assert len(w3.openai_batch_requests) == 2
    assert w3.openai_schema_sha256 == OPENAI_CORPUS_AUDIT_SCHEMA_SHA256
    for req in w3.anthropic_batch_requests:
        params = req["params"]
        # Breakpoint 1 in system (1h), Breakpoint 2 in static_messages assistant anchor (1h),
        # dynamic question in tail user message with zero cache_control & alternating roles!
        assert params["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        roles = [m["role"] for m in params["messages"]]
        assert roles == ["user", "assistant", "user"]
        assert params["messages"][1]["content"][-1]["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }
        assert "cache_control" not in params["messages"][2]["content"][0]


def test_eval_wiring_dspy_and_catalyst_research_and_hot_path_isolation() -> None:
    # 1. DSPy OmniRoute LM wiring: backwards-compatible + sticky X-Session-Id + cached prefix
    lm_default = build_omniroute_dspy_lm()
    assert isinstance(lm_default, dspy.LM)
    assert get_dspy_lm_cache_metadata(lm_default)["has_cached_prefix"] is False

    lm_cached_1 = build_omniroute_dspy_lm(
        cached_system_prefix=_STATIC_SONNET_PREFIX,
        enforce_min_cache_tokens=True,
    )
    lm_cached_2 = build_omniroute_dspy_lm(
        cached_system_prefix=_STATIC_SONNET_PREFIX,
        enforce_min_cache_tokens=True,
    )
    meta_1 = get_dspy_lm_cache_metadata(lm_cached_1)
    meta_2 = get_dspy_lm_cache_metadata(lm_cached_2)
    assert meta_1["has_cached_prefix"] is True
    assert meta_1["prefix_sha256"] == meta_2["prefix_sha256"]
    assert meta_1["sticky_session_id"] == meta_2["sticky_session_id"]
    extra_headers = lm_cached_1.kwargs.get("extra_headers")
    assert isinstance(extra_headers, dict)
    assert extra_headers["X-Session-Id"] == meta_1["sticky_session_id"]
    assert meta_1["cached_system_blocks"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }

    # Volatile timestamp in DSPy cached_system_prefix fails closed
    with pytest.raises(PrefixStabilityError):
        build_omniroute_dspy_lm(cached_system_prefix="Static charter 2026-10-01T12:00:00Z")

    # Non-loopback api_base with cached_system_prefix fails closed
    with pytest.raises(EndpointAllowlistError):
        build_omniroute_dspy_lm(
            api_base="https://evil.example.com/v1",
            cached_system_prefix=_STATIC_SONNET_PREFIX,
        )

    # 2. Catalyst research eval wiring: rubric batch + structured output verifier
    bundle = build_cached_sec_catalyst_rubric_batch(
        [
            {
                "filing_id": "cat_sec_01",
                "ticker": "ACME",
                "form_type": "424B5",
                "filing_date": "2026-09-10",
                "excerpt_text": (
                    "ACME filed 424B5 prospectus supplement for $100M discounted follow-on "
                    "offering."
                ),
            }
        ]
    )
    alias = bundle.anonymized_issuer_map["cat_sec_01"]["issuer_alias"]
    verified = verify_openai_sec_catalyst_structured_output(
        json.dumps(
            {
                "issuer_alias": alias,
                "filing_form": "424B5",
                "catalyst_direction": "BEARISH",
                "dilution_risk_level": "SEVERE",
                "dilution_veto_triggered": True,
                "materiality_score": 92.0,
                "confidence": 0.94,
                "evidence_quotes": [
                    "424B5 prospectus supplement for $100M discounted follow-on offering"
                ],
                "rationale": "Active 424B5 follow-on offering triggers 30-day LONG dilution veto.",
            }
        ),
        expected_issuer_alias=alias,
        forbidden_raw_ticker="ACME",
        forbidden_raw_date="2026-09-10",
    )
    assert verified["verified"] is True
    assert verified["schema_sha256"] == OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256

    # Raw ticker leak in structured output fails closed
    with pytest.raises(SealedHoldoutViolationError, match="raw ticker"):
        verify_openai_sec_catalyst_structured_output(
            {
                "issuer_alias": alias,
                "filing_form": "424B5",
                "catalyst_direction": "BEARISH",
                "dilution_risk_level": "SEVERE",
                "dilution_veto_triggered": True,
                "materiality_score": 92.0,
                "confidence": 0.94,
                "evidence_quotes": ["ACME leaked ticker"],
                "rationale": "Should fail closed on raw ticker leak.",
            },
            expected_issuer_alias=alias,
            forbidden_raw_ticker="ACME",
        )

    # Extra property fails closed (strict additionalProperties=False)
    with pytest.raises(ValueError, match="extra="):
        verify_openai_sec_catalyst_structured_output(
            {
                "issuer_alias": alias,
                "filing_form": "424B5",
                "catalyst_direction": "BEARISH",
                "dilution_risk_level": "SEVERE",
                "dilution_veto_triggered": True,
                "materiality_score": 92.0,
                "confidence": 0.94,
                "evidence_quotes": [],
                "rationale": "Extra key test.",
                "unexpected": 1,
            }
        )

    # 3. Execution hot-path isolation & immutable risk.py SHA-256 verification
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256
    for rel in ("src/tier0_sota/engine.py", "src/tier0_sota/risk.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias_node in node.names:
                    assert "prompt_cache_bank" not in alias_node.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "prompt_cache_bank" not in node.module
