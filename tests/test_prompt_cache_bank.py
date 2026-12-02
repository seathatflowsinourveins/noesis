"""100% offline test suite for Item #291 Track B banked prompt-cache & batch engine."""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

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
    MIN_CACHEABLE_TOKENS_OPUS_HAIKU_45,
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
    ModelPricing,
    PrefixStabilityError,
    SealedHoldoutViolationError,
    SecFilingDigest,
    anonymize_pit_text,
    assert_pit_holdout_seal,
    build_anthropic_batch_requests,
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
    min_cacheable_tokens_for_model,
    resolve_model_pricing,
    send_anthropic_message,
    send_openai_cached_request,
    submit_anthropic_message_batch,
    submit_openai_batch,
    supports_openai_24h_retention,
    supports_openai_retention,
    urllib_http_transport,
    validate_provider_endpoint_url,
    verify_immutable_response_format,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_STATIC_SONNET_PREFIX = "tier0 invariant static rubric token " * 150  # > 1024 and < 2048 tokens
_STATIC_HAIKU_PREFIX = (
    "tier0 invariant static haiku rubric token " * 300
)  # > 2048 and < 4096 tokens
_STATIC_OPUS_HAIKU45_PREFIX = (
    "tier0 invariant static opus45 haiku45 rubric token " * 450
)  # > 4096 tokens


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

    # Minimum cacheable token thresholds: 1024 Sonnet 4.5, 2048 Haiku 3.5, 4096 Opus/Haiku 4.5
    with pytest.raises(PrefixStabilityError, match=str(MIN_CACHEABLE_TOKENS_SONNET_OPUS)):
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            system_blocks=["too short prefix"],
        )
    with pytest.raises(PrefixStabilityError, match=str(MIN_CACHEABLE_TOKENS_HAIKU)):
        build_cached_prefix_blocks(
            model="claude-3-5-haiku-20241022",
            system_blocks=[_STATIC_SONNET_PREFIX],  # >1024 but <2048
        )
    with pytest.raises(PrefixStabilityError, match=str(MIN_CACHEABLE_TOKENS_OPUS_HAIKU_45)):
        build_cached_prefix_blocks(
            model="claude-haiku-4-5-20251001",
            system_blocks=[_STATIC_HAIKU_PREFIX],  # >2048 but <4096
        )
    haiku_ok = build_cached_prefix_blocks(
        model="claude-haiku-4-5-20251001",
        system_blocks=[_STATIC_OPUS_HAIKU45_PREFIX],
    )
    assert haiku_ok.estimated_prefix_tokens >= MIN_CACHEABLE_TOKENS_OPUS_HAIKU_45

    # Max 4 cache breakpoints: 4 accepted, 5 rejected
    four_bp = build_cached_prefix_blocks(
        model="claude-opus-4-5-20251101",
        tools=[{"name": "tool_a", "description": "desc"}],
        cache_tools=True,
        system_blocks=[
            {"type": "text", "text": _STATIC_OPUS_HAIKU45_PREFIX, "cache_breakpoint": True},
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
                {"type": "text", "text": _STATIC_OPUS_HAIKU45_PREFIX, "cache_breakpoint": True},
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
    assert (
        validate_provider_endpoint_url(
            "http://127.0.0.1:8080/v1", provider="omniroute"
        ).is_omniroute_loopback
        is True
    )
    assert (
        validate_provider_endpoint_url(
            "http://localhost:8080", provider="anthropic"
        ).is_omniroute_loopback
        is True
    )
    assert (
        validate_provider_endpoint_url(
            "http://127.0.0.1:8080/v1", provider="openai"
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
        ("http://127.0.0.1:9999", "omniroute"),  # unapproved loopback port
        ("https://127.0.0.1:20128", "omniroute"),  # wrong loopback scheme
        ("https://127.0.0.1:8080", "omniroute"),  # wrong loopback scheme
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
        system_blocks=[_STATIC_OPUS_HAIKU45_PREFIX],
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
                observation_date="2026-10-01",
            ),
            CrossFamilyEvalItem(
                item_id="eval_inspect_02",
                eval_framework="inspect_ai",
                candidate_payload="Verified 7/7 safety invariants.",
                reference_metrics="inspect_accuracy=1.0",
                observation_date="2026-10-01",
            ),
        ],
        adr_invariants_appendix="ADR-0018 prompt caching active; ADR-0041 1,000 RPM scarcity.",
    )
    assert w2.sticky_session_id.startswith("tier0-eval-dspy-")
    assert len(w2.anthropic_batch_requests) == 2
    assert len(w2.openai_batch_requests) == 2
    assert w2.openai_schema_sha256 == OPENAI_EVAL_GRADER_SCHEMA_SHA256

    # Workload 3: Multi-Breakpoint Full-Corpus ADR / Upstream-Release / EOD Post-Mortem Deep Audit
    # Default Opus 4.5 enforces 4,096 minimum cacheable tokens across the cached prefix.
    w3 = build_multi_breakpoint_corpus_audit_workload(
        adr_corpus_text=(
            "ADR-0018: Multi-Model Harness & Banked Prompt Cache. ADR-0041: 1,000 RPM Scarcity. "
            + _STATIC_OPUS_HAIKU45_PREFIX
        ),
        session_dossier_text=(
            "EOD Post-Mortem: paper_only=True, live_execution_enabled=False, profit_factor=1.42."
        ),
        dossier_observation_date="2026-10-01",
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
    assert meta_1["sticky_headers"] == {"X-Session-Id": meta_1["sticky_session_id"]}
    assert "extra_headers" not in lm_cached_1.kwargs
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


# ---------------------------------------------------------------------------
# Round 2 Regression Tests Closing All 2 P0 + 14 P1 + 1 P2 Findings
# ---------------------------------------------------------------------------


def test_p0_1_strict_no_redirect_and_no_env_proxy_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1: Strict urllib opener disables ambient proxies and rejects ALL 3xx redirects
    BEFORE constructing any follow-up request."""
    import email.message
    import io
    import urllib.request
    import urllib.response

    from evals.prompt_cache_bank import _build_strict_no_redirect_opener

    # Ambient proxy env vars MUST NOT install any ProxyHandler on the strict opener
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    opener = _build_strict_no_redirect_opener()
    handlers = cast(list[Any], getattr(opener, "handlers", []))
    assert not any(isinstance(h, urllib.request.ProxyHandler) for h in handlers)

    # Every 3xx redirect code MUST fail closed on the first hop with zero follow-up requests
    for code in (300, 301, 302, 303, 307, 308):
        open_calls: list[str] = []

        def _fake_http_open(
            self: Any,
            req: urllib.request.Request,
            _code: int = code,
            _calls: list[str] = open_calls,
        ) -> Any:
            del self
            _calls.append(req.full_url)
            hdrs = email.message.Message()
            hdrs["Location"] = "https://evil.example.com/steal?secret=leak"
            resp = urllib.response.addinfourl(io.BytesIO(b""), hdrs, req.full_url, code=_code)
            cast(Any, resp).msg = "Redirect"
            return resp

        monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", _fake_http_open)
        with pytest.raises(EndpointAllowlistError, match="ERR_REDIRECT_FORBIDDEN") as exc_info:
            urllib_http_transport(
                "POST",
                "http://127.0.0.1:20128/v1/messages",
                {"authorization": "Bearer SYNTHETIC_SECRET_TOKEN_P01"},
                b"{}",
                5.0,
            )
        assert len(open_calls) == 1
        assert "SYNTHETIC_SECRET_TOKEN_P01" not in str(exc_info.value)
        assert "evil.example.com" not in str(exc_info.value)


def test_p0_2_holdout_evidence_sealed_before_anonymization_and_opaque_ids() -> None:
    """P0-2: Seal source evidence & nested provenance before anonymization/caching, emit
    opaque external IDs, and reject holdout/post-FIT observations across all 3 presets."""
    # 1. Workload 1: nested items dict with Oct 8 observation -> SealedHoldoutViolationError
    with pytest.raises(SealedHoldoutViolationError):
        build_cached_sec_catalyst_rubric_batch(
            [
                {
                    "filing_id": "NVDA_2026-10-01_8K",
                    "ticker": "NVDA",
                    "form_type": "8-K",
                    "filing_date": "2026-10-01",
                    "excerpt_text": "Clean pre-wall 8-K revenue update.",
                    "items": [{"item": "2.02", "observed": "2026-10-08", "ret": "+14%"}],
                }
            ]
        )

    # 2. Workload 1: Oct 8 date inside excerpt_text with future outcome MUST fail BEFORE redaction
    with pytest.raises(SealedHoldoutViolationError):
        build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id="NVDA_2026-10-01_8K",
                    ticker="NVDA",
                    form_type="8-K",
                    filing_date="2026-10-01",
                    excerpt_text=(
                        "Filed Oct 1; by October 8, 2026 stock closed up 19% after earnings."
                    ),
                )
            ]
        )
    with pytest.raises(SealedHoldoutViolationError):
        anonymize_pit_text(
            "Future outcome observed on 2026-10-08: closed +22%.",
            ticker="NVDA",
            filing_date=date(2026, 10, 1),
        )

    # 3. Workload 1: raw filing_id MUST NEVER appear in either provider batch envelope
    clean_w1 = build_sec_dilution_catalyst_workload(
        [
            SecFilingDigest(
                filing_id="NVDA_2026-09-15_8K",
                ticker="NVDA",
                company_name="NVIDIA Corporation",
                form_type="8-K",
                filing_date="2026-09-15",
                items=("Item 2.02",),
                excerpt_text="NVIDIA Corporation ($NVDA) raised guidance on 2026-09-15.",
            )
        ]
    )
    assert "NVDA_2026-09-15_8K" not in clean_w1.anthropic_batch_jsonl
    assert "NVDA_2026-09-15_8K" not in clean_w1.openai_batch_jsonl
    assert "NVDA" not in clean_w1.anthropic_batch_jsonl
    assert "NVDA" not in clean_w1.openai_batch_jsonl
    assert clean_w1.anthropic_batch_requests[0]["custom_id"].startswith("DOC_")
    assert clean_w1.openai_batch_requests[0]["custom_id"].startswith("DOC_")
    assert (
        clean_w1.anonymized_issuer_map["NVDA_2026-09-15_8K"]["external_custom_id"]
        == clean_w1.anthropic_batch_requests[0]["custom_id"]
    )

    # 4. Workload 2: DSPy reference_metrics with Oct 8 or Oct 16 rejected
    for bad_date in ("2026-10-08", "2026-10-16", "October 8, 2026"):
        with pytest.raises(SealedHoldoutViolationError):
            build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="eval_leak_01",
                        eval_framework="dspy_gepa",
                        candidate_payload="Keep immutable risk.py.",
                        reference_metrics=f"session={bad_date} mean_bps=12.4",
                        observation_date="2026-10-01",
                    )
                ]
            )
    # Clean Workload 2 passes with verified observation_date and system-generated trusted policy
    ok_w2 = build_cross_family_eval_dspy_workload(
        [
            CrossFamilyEvalItem(
                item_id="eval_ok_01",
                eval_framework="dspy_gepa",
                candidate_payload="Keep immutable risk.py and 1,000 RPM scarcity.",
                reference_metrics="mean_bps=12.4 dsr=0.97",
                observation_date="2026-10-01",
            )
        ],
        adr_invariants_appendix="ADR-0018 prompt cache stability and FIT discipline.",
    )
    assert len(ok_w2.anthropic_batch_requests) == 1
    assert "TRUSTED PIT/HOLDOUT POLICY DECLARATION" in ok_w2.static_rubric_text

    # 5. Workload 3: EOD session dossier with Oct 8 or Oct 16 observation rejected
    for bad_date in ("2026-10-08", "2026-10-16"):
        with pytest.raises(SealedHoldoutViolationError):
            build_multi_breakpoint_corpus_audit_workload(
                adr_corpus_text="ADR-0018 corpus summary. " + _STATIC_OPUS_HAIKU45_PREFIX,
                session_dossier_text=f"EOD summary for {bad_date}: profit_factor=1.5",
                dossier_observation_date="2026-10-01",
                audit_questions=[("q1", "Check invariants.")],
            )


def test_p1_1_pit_timezone_aware_instants_and_strict_bool() -> None:
    """P1-1: Compare aware instants to 2026-10-01 20:00:00 America/New_York, reject naive
    datetimes, handle timezone conversions accurately, and require strict bool flags."""
    ny = ZoneInfo("America/New_York")
    # Exact inclusive FIT cutoff: 2026-10-01 20:00:00 ET == 2026-10-02 00:00:00Z
    assert assert_pit_holdout_seal("2026-10-01T20:00:00-04:00") == date(2026, 10, 1)
    assert assert_pit_holdout_seal("2026-10-02T00:00:00Z") == date(2026, 10, 1)
    assert assert_pit_holdout_seal(datetime(2026, 10, 1, 20, 0, 0, tzinfo=ny)) == date(2026, 10, 1)
    assert assert_pit_holdout_seal(datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC)) == date(2026, 10, 1)

    # 1 second past cutoff -> sealed holdout in BOTH modes
    for allow_post in (False, True):
        with pytest.raises(SealedHoldoutViolationError):
            assert_pit_holdout_seal("2026-10-01T20:00:01-04:00", allow_postwall_live=allow_post)
        with pytest.raises(SealedHoldoutViolationError):
            assert_pit_holdout_seal("2026-10-02T00:00:01Z", allow_postwall_live=allow_post)

    # Naive / ambiguous datetimes MUST fail closed
    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal("2026-10-01T21:00:00")
    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal(datetime(2026, 10, 1, 12, 0, 0))

    # Oct 16 00:15 +09:00 is still Oct 15 11:15 ET (inside sealed holdout!) -> MUST FAIL
    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal("2026-10-16T00:15:00+09:00", allow_postwall_live=True)

    # Oct 16 00:00:00 ET == Oct 16 04:00:00Z -> post-wall live only
    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal("2026-10-16T00:00:00-04:00", allow_postwall_live=False)
    assert assert_pit_holdout_seal("2026-10-16T00:00:00-04:00", allow_postwall_live=True) == date(
        2026, 10, 16
    )
    assert assert_pit_holdout_seal("2026-10-16T04:00:00Z", allow_postwall_live=True) == date(
        2026, 10, 16
    )

    # Non-boolean allow_postwall_live (e.g. string "false", int 1) MUST fail closed
    for bad_flag in ("false", "true", 1, 0, None):
        with pytest.raises(SealedHoldoutViolationError, match="strict bool"):
            assert_pit_holdout_seal("2026-10-16", allow_postwall_live=cast(Any, bad_flag))


def test_p1_2_sanitized_endpoint_errors_and_full_url_transport_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: Rejected endpoints emit fixed reason codes + sanitized authority with zero secret
    echo; raw urllib_http_transport validates the full URL and sanitizes exception chains."""
    import urllib.error

    from evals.prompt_cache_bank import _build_strict_no_redirect_opener

    secret_cases = [
        ("https://SECRET_USER:SECRET_PASS@api.anthropic.com", "anthropic", "ERR_USERINFO"),
        ("https://api.openai.com/v1/chat?api_key=SECRET_QUERY", "openai", "ERR_QUERY"),
        ("https://api.openai.com/v1/chat#SECRET_FRAGMENT", "openai", "ERR_QUERY"),
        ("https://SECRET_USER:SECRET_PASS@api.openai.com:notaport", "openai", "ERR_USERINFO"),
        ("https://api.openai.com/\nSECRET_CONTROL", "openai", "ERR_CONTROL_CHARS"),
    ]
    for bad_url, prov, expected_code in secret_cases:
        with pytest.raises(EndpointAllowlistError, match=expected_code) as exc_info:
            validate_provider_endpoint_url(bad_url, provider=cast(Any, prov))
        msg = str(exc_info.value)
        for marker in (
            "SECRET_USER",
            "SECRET_PASS",
            "SECRET_QUERY",
            "SECRET_FRAGMENT",
            "SECRET_CONTROL",
        ):
            assert marker not in msg
        assert exc_info.value.__cause__ is None

    # Raw urllib_http_transport MUST reject query and fragment BEFORE opening
    opened = False

    def _fail_opener() -> Any:
        nonlocal opened
        opened = True
        return _build_strict_no_redirect_opener()

    monkeypatch.setattr("evals.prompt_cache_bank._build_strict_no_redirect_opener", _fail_opener)
    for bad_target in (
        "https://api.openai.com/v1/chat/completions?api_key=SECRET_Q",
        "https://api.anthropic.com/v1/messages#SECRET_F",
    ):
        with pytest.raises(EndpointAllowlistError, match="ERR_QUERY_OR_FRAGMENT") as exc_info:
            urllib_http_transport("POST", bad_target, {}, b"{}", 5.0)
        assert "SECRET_" not in str(exc_info.value)
    assert opened is False

    # Transport exceptions MUST be sanitized with zero raw cause chain
    class _FailingOpener:
        def open(self, req: Any, timeout: float = 5.0) -> Any:
            del req, timeout
            raise urllib.error.URLError("Bearer SECRET_LEAKED_CREDENTIAL")

    monkeypatch.setattr(
        "evals.prompt_cache_bank._build_strict_no_redirect_opener", lambda: _FailingOpener()
    )
    with pytest.raises(RuntimeError, match="HTTP transport error") as rt_exc:
        urllib_http_transport("POST", "https://api.openai.com/v1/chat/completions", {}, b"{}", 5.0)
    assert "SECRET_LEAKED_CREDENTIAL" not in str(rt_exc.value)
    assert rt_exc.value.__cause__ is None


def test_p1_3_anthropic_ttl_ordering_default_5m_max_4_and_nonempty_messages() -> None:
    """P1-3: Enforce Anthropic TTL ordering (never 5m before 1h), default omitted TTL to 5m,
    reserve top-level cache_control (no 4 explicit + 1 auto = 5), and reject 0-message rows."""
    # Omitted ttl on explicit marker MUST default to "5m" (NOT "1h")
    default_5m_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[
            {"type": "text", "text": _STATIC_SONNET_PREFIX, "cache_control": {"type": "ephemeral"}}
        ],
        dynamic_messages=[{"role": "user", "content": "hi"}],
    )
    assert default_5m_bundle.system[-1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}

    # Valid order: 1h before 5m -> PASSES
    valid_mixed = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[
            {
                "type": "text",
                "text": _STATIC_SONNET_PREFIX,
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ],
        static_messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "5m static layer",
                        "cache_control": {"type": "ephemeral", "ttl": "5m"},
                    }
                ],
            }
        ],
        dynamic_messages=[{"role": "user", "content": "tail"}],
    )
    assert valid_mixed.breakpoint_count == 2

    # Invalid order: 5m before 1h (including explicit omitted-ttl 5m before 1h) -> FAILS
    with pytest.raises(PrefixStabilityError, match="TTL ordering"):
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            system_blocks=[
                {
                    "type": "text",
                    "text": _STATIC_SONNET_PREFIX,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            static_messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "1h after 5m",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                }
            ],
        )

    # Top-level cache_control in extra_params is reserved (blocks 4 explicit + 1 auto = 5)
    four_bp = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        tools=[{"name": "t1", "description": "tool"}],
        cache_tools=True,
        system_blocks=[
            {"type": "text", "text": _STATIC_SONNET_PREFIX, "cache_breakpoint": True},
            {"type": "text", "text": "layer 2", "cache_breakpoint": True},
        ],
        static_messages=[{"role": "user", "content": "dossier", "cache_breakpoint": True}],
        dynamic_messages=[{"role": "user", "content": "tail"}],
    )
    with pytest.raises(PrefixStabilityError, match="cache_control"):
        four_bp.to_anthropic_params(extra_params={"cache_control": {"type": "ephemeral"}})

    # System-only bundle (0 messages) MUST be rejected on submission/batch row build
    sys_only = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[_STATIC_SONNET_PREFIX],
    )
    with pytest.raises(PrefixStabilityError, match="at least one message"):
        sys_only.to_anthropic_params()
    with pytest.raises(PrefixStabilityError, match="at least one message"):
        build_anthropic_batch_requests(
            [AnthropicBatchItem(custom_id="empty_msgs", prefix_bundle=sys_only, max_tokens=256)]
        )


def test_p1_4_deep_frozen_anthropic_prefix_and_duplicate_tool_rejection() -> None:
    """P1-4: Returned Anthropic prefix structures are deeply frozen and duplicate tool names
    fail closed."""
    src_system = [{"type": "text", "text": _STATIC_SONNET_PREFIX}]
    bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        tools=[{"name": "alpha", "description": "A", "input_schema": {"k": "v"}}],
        system_blocks=src_system,
        static_messages=[{"role": "user", "content": "static context"}],
        dynamic_messages=[{"role": "user", "content": "query"}],
        cache_tools=True,
    )
    # Post-build mutation of returned nested dicts MUST raise TypeError
    with pytest.raises(TypeError):
        cast(Any, bundle.system[0])["text"] = "TAMPERED"
    with pytest.raises(TypeError):
        cast(Any, bundle.tools[0])["description"] = "TAMPERED"
    with pytest.raises(TypeError):
        bundle.static_messages[0]["content"][0]["text"] = "TAMPERED"

    # Mutating caller input list/dict after build does NOT alter bundle
    src_system[0]["text"] = "MUTATED_AFTER_BUILD"
    assert bundle.system[0]["text"] == _STATIC_SONNET_PREFIX

    # Duplicate tool names with different definitions MUST fail closed
    with pytest.raises(PrefixStabilityError, match="Duplicate tool name"):
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            tools=[
                {"name": "dup_tool", "description": "def A"},
                {"name": "dup_tool", "description": "def B"},
            ],
            system_blocks=[_STATIC_SONNET_PREFIX],
        )


def test_p1_5_volatile_iso8601_all_precisions_and_offsets() -> None:
    """P1-5: Reject volatile ISO-8601 timestamps across ALL precisions (incl. minute-only)
    and offsets before cache breakpoints in both Anthropic and OpenAI prefixes."""
    volatile_samples = (
        "2026-09-01T09:24Z",
        "2026-09-01 09:24",
        "2026-09-01T09:24+05:30",
        "2026-09-01T09:24-0400",
        "2026-09-01T09:24:15.123456+00:00",
        "20260901T0924Z",
    )
    for ts in volatile_samples:
        with pytest.raises(PrefixStabilityError, match="ISO-8601"):
            build_cached_prefix_blocks(
                model="claude-sonnet-4-5-20250929",
                system_blocks=[f"{_STATIC_SONNET_PREFIX} stamp={ts}"],
            )
        with pytest.raises(PrefixStabilityError, match="ISO-8601"):
            build_openai_cached_request(
                model="gpt-5-mini",
                static_system_prompt=f"{_STATIC_SONNET_PREFIX} stamp={ts}",
                dynamic_user_content="hello",
                response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
                expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
            )


def test_p1_6_openai_responses_api_batch_payload() -> None:
    """P1-6: `/v1/responses` batch rows emit true OpenAI Responses API fields (`input`,
    `max_output_tokens`, `text.format`) and ZERO Chat Completions fields."""
    req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt=_STATIC_SONNET_PREFIX,
        dynamic_user_content="Verify filing.",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        max_completion_tokens=768,
    )
    jsonl, rows = build_openai_batch_jsonl([("resp_1", req)], endpoint="/v1/responses")
    parsed = json.loads(jsonl.strip())
    assert len(rows) == 1
    assert parsed["url"] == "/v1/responses"
    body = parsed["body"]
    assert "input" in body and isinstance(body["input"], list) and len(body["input"]) == 2
    assert body["max_output_tokens"] == 768
    assert body["text"]["format"]["type"] == "json_schema"
    assert body["text"]["format"]["name"] == "tier0_sec_dilution_catalyst_verifier_v1"
    assert body["text"]["format"]["strict"] is True
    assert "schema" in body["text"]["format"]
    assert body["prompt_cache_key"] == req.prompt_cache_key
    assert body["prompt_cache_retention"] == "24h"
    # Chat Completions keys MUST NOT be present on /v1/responses
    for forbidden_key in ("messages", "max_completion_tokens", "max_tokens", "response_format"):
        assert forbidden_key not in body


def test_p1_7_openai_model_capabilities_retention_and_temperature_gating() -> None:
    """P1-7: Gate OpenAI temperature and retention strictly by pinned model capabilities;
    reject invented model IDs and unsupported sampling/retention combinations."""
    # Original GPT-5 reasoning family omits temperature by default and rejects temperature=0.0
    req_gpt5 = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt=_STATIC_SONNET_PREFIX,
        dynamic_user_content="Check filing.",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
    )
    assert "temperature" not in req_gpt5.payload

    with pytest.raises(PrefixStabilityError, match="temperature"):
        build_openai_cached_request(
            model="gpt-5",
            static_system_prompt=_STATIC_SONNET_PREFIX,
            dynamic_user_content="Check filing.",
            response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
            temperature=0.0,
        )

    # Non-reasoning gpt-4.1 allows temperature=0.0 and both retention modes
    req_41 = build_openai_cached_request(
        model="gpt-4.1",
        static_system_prompt=_STATIC_SONNET_PREFIX,
        dynamic_user_content="Check filing.",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        retention="in_memory",
        temperature=0.0,
    )
    assert req_41.payload["temperature"] == 0.0
    assert req_41.payload["prompt_cache_retention"] == "in_memory"

    # OpenAI SDK 3.61.0: gpt-5.5 supports 24h ONLY (rejects in_memory)
    assert supports_openai_retention("gpt-5.5", "24h") is True
    assert supports_openai_retention("gpt-5.5", "in_memory") is False
    with pytest.raises(PrefixStabilityError, match="in_memory"):
        build_openai_cached_request(
            model="gpt-5.5",
            static_system_prompt=_STATIC_SONNET_PREFIX,
            dynamic_user_content="Check filing.",
            response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
            retention="in_memory",
        )

    # Invented wildcard model suffix MUST fail closed
    assert supports_openai_24h_retention("gpt-5-invented-99") is False
    with pytest.raises(PrefixStabilityError, match="Unsupported or unverified OpenAI model"):
        build_openai_cached_request(
            model="gpt-5-invented-99",
            static_system_prompt=_STATIC_SONNET_PREFIX,
            dynamic_user_content="Check filing.",
            response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        )


def test_p1_8_finite_non_negative_decimal_enforcement() -> None:
    """P1-8: Reject NaN, Infinity, -Infinity, negative Decimals, and non-Decimals on all
    prices, multipliers, priors, and daily USD budgets."""
    bad_decimals: tuple[Any, ...] = (
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("-0.01"),
        1.5,
        True,
    )
    for bad in bad_decimals:
        with pytest.raises(ValueError):
            ModelPricing(
                input_usd_per_1m=bad,
                output_usd_per_1m=Decimal("1"),
                cache_read_multiplier=Decimal("0.1"),
            )
        with pytest.raises(ValueError):
            compute_prompt_cache_telemetry(
                {"input_tokens": 100, "output_tokens": 10},
                provider="anthropic",
                model="claude-sonnet-4-5-20250929",
                cache_ttl="1h",
                prior_daily_spend_usd=bad,
            )
        with pytest.raises(ValueError):
            compute_prompt_cache_telemetry(
                {"input_tokens": 100, "output_tokens": 10},
                provider="anthropic",
                model="claude-sonnet-4-5-20250929",
                cache_ttl="1h",
                daily_budget_usd=bad,
            )


def test_p1_9_missing_usage_unmeasured_vs_explicit_zero() -> None:
    """P1-9: Distinguish missing provider usage (marked UNMEASURED with None costs/ratios
    and drift alert) from explicit zero usage (measured $0, no div-by-zero)."""
    for prov, model, ttl in (
        ("anthropic", "claude-sonnet-4-5-20250929", "1h"),
        ("openai", "gpt-5-mini", "24h"),
    ):
        for missing_usage in ({}, None):
            unm = compute_prompt_cache_telemetry(
                missing_usage,
                provider=cast(Any, prov),
                model=model,
                cache_ttl=cast(Any, ttl),
            )
            assert unm.usage_measured is False
            assert unm.usage_status == "UNMEASURED"
            assert unm.estimated_total_cost_usd is None
            assert unm.cache_read_ratio is None
            assert unm.total_input_tokens is None
            assert unm.cumulative_daily_spend_usd is None
            assert unm.prefix_drift_alert is True
            d = unm.to_dict()
            assert d["usage_measured"] is False
            assert d["usage_status"] == "UNMEASURED"
            assert d["estimated_total_cost_usd"] is None

    # Explicit zero usage IS measured as $0 with zero drift alert
    z_anth = compute_prompt_cache_telemetry(
        {"input_tokens": 0, "output_tokens": 0},
        provider="anthropic",
        model="claude-sonnet-4-5-20250929",
        cache_ttl="1h",
    )
    assert z_anth.usage_measured is True
    assert z_anth.usage_status == "MEASURED"
    assert z_anth.estimated_total_cost_usd == Decimal("0")
    assert z_anth.cache_read_ratio == Decimal("0")
    assert z_anth.prefix_drift_alert is False

    z_oai = compute_prompt_cache_telemetry(
        {"prompt_tokens": 0, "completion_tokens": 0},
        provider="openai",
        model="gpt-5-mini",
        cache_ttl="24h",
    )
    assert z_oai.usage_measured is True
    assert z_oai.estimated_total_cost_usd == Decimal("0")
    assert z_oai.prefix_drift_alert is False


def test_p1_10_litellm_exact_model_pricing_and_unknown_fail_closed() -> None:
    """P1-10: Pin exact model-specific LiteLLM 1.111.1 pricing rates and fail closed on
    unknown models (never fall back to fabricated defaults)."""
    p_gpt5_mini = resolve_model_pricing("openai", "gpt-5-mini")
    assert p_gpt5_mini.input_usd_per_1m == Decimal("0.25")
    assert p_gpt5_mini.output_usd_per_1m == Decimal("2.00")
    assert p_gpt5_mini.cache_read_multiplier == Decimal("0.10")

    p_opus45 = resolve_model_pricing("anthropic", "claude-opus-4-5-20251101")
    assert p_opus45.input_usd_per_1m == Decimal("5.00")
    assert p_opus45.output_usd_per_1m == Decimal("25.00")
    assert p_opus45.cache_read_multiplier == Decimal("0.10")

    p_gpt4o = resolve_model_pricing("openai", "gpt-4o")
    assert p_gpt4o.input_usd_per_1m == Decimal("2.50")
    assert p_gpt4o.output_usd_per_1m == Decimal("10.00")
    assert p_gpt4o.cache_read_multiplier == Decimal("0.50")

    # Unknown models MUST fail closed (no silent fallback)
    with pytest.raises(ValueError, match="Unknown model pricing"):
        resolve_model_pricing("anthropic", "claude-unknown-99")
    with pytest.raises(ValueError, match="Unknown model pricing"):
        resolve_model_pricing("openai", "gpt-99-unverified")


def test_p1_11_anthropic_mixed_ttl_cache_creation_pricing() -> None:
    """P1-11: Price Anthropic `usage.cache_creation` per-TTL counters separately and
    reconcile their sum against `cache_creation_input_tokens`."""
    tel = compute_prompt_cache_telemetry(
        {
            "input_tokens": 0,
            "cache_creation_input_tokens": 100,
            "cache_creation": {
                "ephemeral_1h_input_tokens": 40,
                "ephemeral_5m_input_tokens": 60,
            },
            "cache_read_input_tokens": 0,
            "output_tokens": 0,
        },
        provider="anthropic",
        model="claude-sonnet-4-5-20250929",
        is_batch=False,
        cache_ttl="1h",
        is_warmup=True,
    )
    # 40 * 2.00 + 60 * 1.25 = 80 + 75 = 155 -> 155 / 100 = 1.55x
    assert tel.effective_input_cost_multiplier == Decimal("1.55")
    assert tel.cache_creation_1h_input_tokens == 40
    assert tel.cache_creation_5m_input_tokens == 60
    assert tel.estimated_input_cost_usd == Decimal("0.000465")

    # Mismatched breakdown sum MUST fail closed
    with pytest.raises(ValueError, match="does not match"):
        compute_prompt_cache_telemetry(
            {
                "input_tokens": 0,
                "cache_creation_input_tokens": 99,
                "cache_creation": {
                    "ephemeral_1h_input_tokens": 40,
                    "ephemeral_5m_input_tokens": 60,
                },
                "output_tokens": 0,
            },
            provider="anthropic",
            model="claude-sonnet-4-5-20250929",
            cache_ttl="1h",
        )


def test_p1_12_preflight_budget_cold_write_and_no_openai_double_count() -> None:
    """P1-12: Preflight reserves Anthropic 1h cold-write multiplier (2.0x) and counts OpenAI
    static prefix + dynamic tail strictly once (no double-counting)."""
    called = 0

    def _mock_transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        nonlocal called
        del method, url, headers, body, timeout
        called += 1
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    # Anthropic: 1,000-token 1h prefix on Sonnet ($3/1M base -> $0.006 1h write)
    # + 1 output ($0.000015) exceeds $0.005 cap -> MUST reject BEFORE transport is invoked!
    anth_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=["static prefix"],
        static_messages=[{"role": "user", "content": "static"}],
        ttl="1h",
        enforce_min_tokens=False,
        token_counter=lambda _: 1000,
    )
    with pytest.raises(DailyBudgetExceededError):
        send_anthropic_message(
            anth_bundle,
            max_tokens=1,
            api_key="test-key",
            daily_budget_usd=Decimal("0.005"),
            http_transport=_mock_transport,
        )
    assert called == 0

    # Same 1,000-token 1h prefix in batch (0.5x discount -> $0.0030075 <= $0.005) -> PASSES
    submit_anthropic_message_batch(
        [AnthropicBatchItem(custom_id="b1", prefix_bundle=anth_bundle, max_tokens=1)],
        api_key="test-key",
        daily_budget_usd=Decimal("0.005"),
        http_transport=_mock_transport,
    )
    assert called == 1

    # OpenAI: gpt-4.1 ($2/1M in, $8/1M out): 1,758 static + 100 dynamic = 1,858 input ($0.003716)
    # + 15 output ($0.000120) = $0.003836 <= $0.005594 cap (double-counting would exceed cap!).
    def _oai_counter(text: str) -> int:
        return 100 if text == "dynamic query" else 1758

    oai_req = build_openai_cached_request(
        model="gpt-4.1",
        static_system_prompt=_STATIC_SONNET_PREFIX,
        dynamic_user_content="dynamic query",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        max_completion_tokens=15,
        token_counter=_oai_counter,
    )
    res = send_openai_cached_request(
        oai_req,
        api_key="test-key",
        daily_budget_usd=Decimal("0.005594"),
        http_transport=_mock_transport,
    )
    assert res["id"] == "ok"
    assert called == 2


def test_p1_13_dspy_35_native_request_prefix_injection_and_capture() -> None:
    """P1-13: Configured DSPy static system prefix + provider-appropriate CacheConfig actually
    enter DSPy 3.5.0 native inference requests while preserving caller system instructions and
    binding sticky X-Session-Id without LiteLLM compatibility fallback."""
    from dspy.adapters import Prompt
    from dspy.clients.requests import build_request
    from dspy.lm15 import Message

    # 1. OpenAI/loopback model with cached_system_prefix
    lm_oai = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini",
        cached_system_prefix=_STATIC_SONNET_PREFIX,
        enforce_min_cache_tokens=True,
    )
    meta_oai = get_dspy_lm_cache_metadata(lm_oai)
    req_plain = build_request(lm_oai, "Evaluate optuna trial #7.")
    assert req_plain.system == _STATIC_SONNET_PREFIX
    assert req_plain.config.cache is not None
    assert req_plain.config.cache.prefix == "stable"
    assert req_plain.config.cache.retention == "long"
    assert req_plain.config.cache.key is not None
    assert meta_oai["sticky_headers"] == {"X-Session-Id": meta_oai["sticky_session_id"]}
    assert "extra_headers" not in lm_oai.kwargs

    # Caller system instructions MUST be preserved after the cached prefix
    req_with_sys = build_request(
        lm_oai,
        Prompt(system="Caller signature instructions.", messages=(Message.user("Analyze."),)),
    )
    assert req_with_sys.system == f"{_STATIC_SONNET_PREFIX}\n\nCaller signature instructions."

    # 2. Anthropic model with 1h TTL -> CacheConfig(retention="long", key=None)
    lm_anth = build_omniroute_dspy_lm(
        model="anthropic/claude-sonnet-4-5-20250929",
        cached_system_prefix=_STATIC_SONNET_PREFIX,
        cache_ttl="1h",
        enforce_min_cache_tokens=True,
    )
    req_anth = build_request(lm_anth, "Grade candidate.")
    assert req_anth.system == _STATIC_SONNET_PREFIX
    assert req_anth.config.cache is not None
    assert req_anth.config.cache.retention == "long"
    assert req_anth.config.cache.key is None
    assert "extra_headers" not in lm_anth.kwargs


def test_p1_14_per_model_min_cacheable_token_floors_and_breakpoint_slicing() -> None:
    """P1-14: Enforce 4,096 floor for Opus 4.5 & Haiku 4.5, 1,024 for Sonnet 4.5, and
    evaluate token counts strictly through the actual breakpoint."""
    assert min_cacheable_tokens_for_model("claude-opus-4-5-20251101") == 4096
    assert min_cacheable_tokens_for_model("claude-haiku-4-5-20251001") == 4096
    assert min_cacheable_tokens_for_model("claude-sonnet-4-5-20250929") == 1024

    # Opus 4.5 rejects 1,500 tokens, admits 4,096 tokens
    with pytest.raises(PrefixStabilityError, match="4096"):
        build_cached_prefix_blocks(
            model="claude-opus-4-5-20251101",
            system_blocks=["opus prefix"],
            token_counter=lambda _: 1500,
        )
    opus_ok = build_cached_prefix_blocks(
        model="claude-opus-4-5-20251101",
        system_blocks=["opus prefix"],
        token_counter=lambda _: 4096,
    )
    assert opus_ok.estimated_prefix_tokens == 4096

    # Haiku 4.5 rejects 2,500 tokens, admits 4,096 tokens
    with pytest.raises(PrefixStabilityError, match="4096"):
        build_cached_prefix_blocks(
            model="claude-haiku-4-5-20251001",
            system_blocks=["haiku prefix"],
            token_counter=lambda _: 2500,
        )
    haiku_ok = build_cached_prefix_blocks(
        model="claude-haiku-4-5-20251001",
        system_blocks=["haiku prefix"],
        token_counter=lambda _: 4096,
    )
    assert haiku_ok.estimated_prefix_tokens == 4096

    # Uncached block AFTER the actual breakpoint MUST NOT count toward minimum cacheable floor
    with pytest.raises(PrefixStabilityError, match="1024"):
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            system_blocks=[
                {"type": "text", "text": "tiny cached block", "cache_breakpoint": True},
                {"type": "text", "text": _STATIC_OPUS_HAIKU45_PREFIX},
            ],
        )


def test_p2_1_malformed_sec_mapping_strict_validation() -> None:
    """P2-1: Reject malformed SEC mappings (None/blank ticker, non-list/int items, etc.)."""
    base_row: dict[str, Any] = {
        "filing_id": "sec_valid_01",
        "ticker": "ACME",
        "form_type": "8-K",
        "filing_date": "2026-09-10",
        "excerpt_text": "Clean pre-wall 8-K disclosure.",
    }
    bad_mutations: list[tuple[dict[str, Any], type[Exception]]] = [
        ({**base_row, "ticker": None}, ValueError),
        ({**base_row, "ticker": "   "}, ValueError),
        ({**base_row, "filing_id": None}, ValueError),
        ({**base_row, "excerpt_text": 12345}, ValueError),
        ({**base_row, "items": 123}, TypeError),
        ({**base_row, "items": "2.02"}, TypeError),
        ({**base_row, "items": [123]}, ValueError),
        ({**base_row, "items": [""]}, ValueError),
        ({**base_row, "company_name": 42}, ValueError),
        ({**base_row, "cik": "  "}, ValueError),
    ]
    for mutated, expected_exc in bad_mutations:
        with pytest.raises(expected_exc):
            build_cached_sec_catalyst_rubric_batch([mutated])


# ===========================================================================
# Round 3 Final Closure Regression Tests (1 P0 + 5 P1 + 2 P2 + Bifrost :8080)
# ===========================================================================


def test_r3_p0_holdout_underscores_prose_obs_dates_and_framework_allowlist() -> None:
    """R3 P0: Reject underscore/compact holdout IDs, reject holdout range prose in caller inputs
    (no prose erasure), require verified observation dates per evidence record, and allowlist
    eval_framework."""
    from evals.prompt_cache_bank import TRUSTED_PIT_POLICY_DECLARATION

    # 1. Underscore & compact date-bearing holdout identifiers MUST fail across all 3 presets
    for leak_token in (
        "EOD_2026-10-08_FINAL realized return +17%",
        "EOD_2026_10_08_FINAL realized return +17%",
        "report_20261008_v2 realized return +17%",
        "EOD_Oct_8_2026 realized return +17%",
    ):
        with pytest.raises(SealedHoldoutViolationError):
            build_sec_dilution_catalyst_workload(
                [
                    SecFilingDigest(
                        filing_id="sec_clean_01",
                        ticker="ACME",
                        form_type="8-K",
                        filing_date="2026-10-01",
                        excerpt_text=leak_token,
                    )
                ]
            )
        with pytest.raises(SealedHoldoutViolationError):
            build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="eval_clean_01",
                        eval_framework="dspy_gepa",
                        candidate_payload="Keep immutable risk.py.",
                        reference_metrics=leak_token,
                        observation_date="2026-10-01",
                    )
                ]
            )
        with pytest.raises(SealedHoldoutViolationError):
            build_multi_breakpoint_corpus_audit_workload(
                adr_corpus_text=_STATIC_OPUS_HAIKU45_PREFIX,
                session_dossier_text=leak_token,
                dossier_observation_date="2026-10-01",
                audit_questions=[("q_clean", "Audit invariants.")],
            )

    # Date-bearing filing_id / item_id with holdout date MUST also fail
    with pytest.raises(SealedHoldoutViolationError):
        build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id="EOD_2026-10-08_FINAL",
                    ticker="ACME",
                    form_type="8-K",
                    filing_date="2026-10-01",
                    excerpt_text="Clean excerpt text.",
                )
            ]
        )

    # 2. Non-policy prose containing holdout range MUST fail across rubric/appendix/ADR corpus
    holdout_prose = "Realized holdout return over 2026-10-02..2026-10-15 was +14%."
    spoofed_policy = "Policy: holdout 2026-10-02..2026-10-15 realized +14%."
    for prose in (holdout_prose, spoofed_policy):
        with pytest.raises(SealedHoldoutViolationError):
            build_sec_dilution_catalyst_workload(
                [
                    SecFilingDigest(
                        filing_id="sec_clean_02",
                        ticker="ACME",
                        form_type="8-K",
                        filing_date="2026-10-01",
                        excerpt_text="Clean pre-wall disclosure.",
                    )
                ],
                rubric_override=f"{_STATIC_SONNET_PREFIX}\n{prose}",
            )
        with pytest.raises(SealedHoldoutViolationError):
            build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="eval_clean_02",
                        eval_framework="dspy_gepa",
                        candidate_payload="Keep immutable risk.py.",
                        reference_metrics="mean_bps=12.4",
                        observation_date="2026-10-01",
                    )
                ],
                adr_invariants_appendix=prose,
            )
        with pytest.raises(SealedHoldoutViolationError):
            build_multi_breakpoint_corpus_audit_workload(
                adr_corpus_text=f"{_STATIC_OPUS_HAIKU45_PREFIX}\n{prose}",
                session_dossier_text="Clean EOD dossier.",
                dossier_observation_date="2026-10-01",
                audit_questions=[("q1", "Verify invariants.")],
            )

    # 3. Missing or holdout observation_date MUST fail closed on Workloads 2 and 3
    with pytest.raises(SealedHoldoutViolationError, match="observation_date"):
        build_cross_family_eval_dspy_workload(
            [
                CrossFamilyEvalItem(
                    item_id="eval_no_date",
                    eval_framework="dspy_gepa",
                    candidate_payload="Keep immutable risk.py.",
                    reference_metrics="mean_bps=12.4",
                )
            ]
        )
    with pytest.raises(SealedHoldoutViolationError):
        build_cross_family_eval_dspy_workload(
            [
                CrossFamilyEvalItem(
                    item_id="eval_bad_date",
                    eval_framework="dspy_gepa",
                    candidate_payload="Keep immutable risk.py.",
                    reference_metrics="mean_bps=12.4",
                    observation_date="2026-10-08",
                )
            ]
        )
    with pytest.raises(SealedHoldoutViolationError, match="dossier_observation_date"):
        build_multi_breakpoint_corpus_audit_workload(
            adr_corpus_text=_STATIC_OPUS_HAIKU45_PREFIX,
            session_dossier_text="Clean EOD dossier.",
            audit_questions=[("q1", "Verify invariants.")],
        )

    # 4. Unallowlisted eval_framework MUST fail closed (and holdout-bearing raises sealed error)
    with pytest.raises(ValueError, match="eval_framework"):
        build_cross_family_eval_dspy_workload(
            [
                CrossFamilyEvalItem(
                    item_id="eval_bad_fw",
                    eval_framework=cast(Any, "arbitrary_runner"),
                    candidate_payload="Keep immutable risk.py.",
                    reference_metrics="mean_bps=12.4",
                    observation_date="2026-10-01",
                )
            ]
        )
    with pytest.raises(SealedHoldoutViolationError):
        build_cross_family_eval_dspy_workload(
            [
                CrossFamilyEvalItem(
                    item_id="eval_leak_fw",
                    eval_framework=cast(Any, "runner_2026-10-08"),
                    candidate_payload="Keep immutable risk.py.",
                    reference_metrics="mean_bps=12.4",
                    observation_date="2026-10-01",
                )
            ]
        )

    # Trusted system policy header is cleanly separated from observed evidence
    assert "TRUSTED PIT/HOLDOUT POLICY DECLARATION" in TRUSTED_PIT_POLICY_DECLARATION


def test_r3_p1_1_dspy_35_unmodified_loopback_http_both_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 P1-1: Unmodified DSPy 3.5.0 execution over a real private loopback HTTP responder
    succeeds for BOTH openai/gpt-5-mini and anthropic/claude-sonnet-4-5-20250929 with sticky
    X-Session-Id header and cached static system prefix arriving intact on the wire."""
    import http.server
    import threading

    import evals.prompt_cache_bank as pcb

    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class _LoopbackHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            if self.path.endswith("/messages"):
                resp_payload: dict[str, Any] = {
                    "id": "msg_r3_1",
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model", "claude-sonnet-4-5-20250929"),
                    "content": [{"type": "text", "text": "anthropic-loopback-ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 16, "output_tokens": 4},
                }
            else:
                resp_payload = {
                    "id": "resp_r3_1",
                    "object": "response",
                    "status": "completed",
                    "model": body.get("model", "gpt-5-mini"),
                    "output": [
                        {
                            "id": "msg_r3_oai_1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "openai-loopback-ok"}],
                        }
                    ],
                    "usage": {"input_tokens": 16, "output_tokens": 4, "total_tokens": 20},
                }
            raw = json.dumps(resp_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = http.server.HTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Allowlist ONLY this ephemeral local test port; DSPy execution itself is 100% unmodified.
        monkeypatch.setattr(
            pcb,
            "_ALLOWED_OMNIROUTE_TARGETS",
            pcb._ALLOWED_OMNIROUTE_TARGETS | {("http", "127.0.0.1", port)},
        )
        api_base = f"http://127.0.0.1:{port}/v1"

        lm_oai = build_omniroute_dspy_lm(
            model="openai/gpt-5-mini",
            api_base=api_base,
            api_key="test-ephemeral-key",
            cached_system_prefix="Policy",
            session_id="unit-session",
        )
        out_oai = lm_oai("Review.", cache=False)
        assert out_oai == ["openai-loopback-ok"]

        lm_anth = build_omniroute_dspy_lm(
            model="anthropic/claude-sonnet-4-5-20250929",
            api_base=api_base,
            api_key="test-ephemeral-key",
            cached_system_prefix="Policy",
            session_id="unit-session",
            cache_ttl="1h",
        )
        out_anth = lm_anth("Review.", cache=False)
        assert out_anth == ["anthropic-loopback-ok"]
    finally:
        server.shutdown()
        server.server_close()

    assert len(captured) == 2
    oai_path, oai_headers, oai_body = captured[0]
    assert oai_path == "/v1/responses"
    assert oai_headers.get("x-session-id") == "unit-session"
    assert oai_body.get("prompt_cache_retention") == "24h"
    assert str(oai_body.get("prompt_cache_key", "")).startswith("tier0-oai-")
    assert "Policy" in json.dumps(oai_body)

    anth_path, anth_headers, anth_body = captured[1]
    assert anth_path == "/v1/messages"
    assert anth_headers.get("x-session-id") == "unit-session"
    assert anth_body["system"][0]["text"] == "Policy"
    assert anth_body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_r3_p1_2_budget_upper_bound_and_full_input_token_counter() -> None:
    """R3 P1-2: Default budget preflight uses strict UTF-8 byte upper bound so adversarial tails
    like `'1+2-' * 1500` (6,000 tokens) cannot bypass daily caps, and explicit caller counters
    carry through to the complete Anthropic input including dynamic tail."""
    called = 0

    def _mock_transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        nonlocal called
        del method, url, headers, body, timeout
        called += 1
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    # Exact Codex R2 reproducer: gpt-5-mini ($0.25/1M in), tail = "1+2-" * 1500
    # (6,000 tokens = $0.0015). Cap = $0.001 MUST reject BEFORE transport is invoked!
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Policy",
        dynamic_user_content="1+2-" * 1500,
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        max_completion_tokens=1,
        enforce_min_tokens=False,
    )
    with pytest.raises(DailyBudgetExceededError):
        send_openai_cached_request(
            oai_req,
            api_key="test-key",
            daily_budget_usd=Decimal("0.001"),
            http_transport=_mock_transport,
        )
    assert called == 0

    # Anthropic path: supplied token_counter MUST also govern dynamic_messages tail
    anth_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=["static"],
        dynamic_messages=[{"role": "user", "content": "tail"}],
        ttl="1h",
        enforce_min_tokens=False,
        token_counter=lambda payload: 2000 if "tail" in payload else 100,
    )
    assert anth_bundle.estimated_dynamic_tokens == 2000
    # 100 * 2.0 * $3/1M ($0.0006) + 2000 * $3/1M ($0.006) = $0.0066 > $0.002 cap
    with pytest.raises(DailyBudgetExceededError):
        send_anthropic_message(
            anth_bundle,
            max_tokens=1,
            api_key="test-key",
            daily_budget_usd=Decimal("0.002"),
            http_transport=_mock_transport,
        )
    assert called == 0


def test_r3_p1_3_long_context_above_272k_pricing_preflight_and_telemetry() -> None:
    """R3 P1-3: Apply LiteLLM 1.111.1 >272k long-context pricing ($10/$45 on gpt-5.5, $5/$22.50
    on gpt-5.4, including cache and batch tiers) in BOTH preflight AND telemetry, and fail closed
    above max_input_tokens."""
    # Telemetry: gpt-5.5 with 300,000 uncached input + 100 output -> $3.0045 (NOT $1.5030!)
    tel_55 = compute_prompt_cache_telemetry(
        {"prompt_tokens": 300_000, "completion_tokens": 100},
        provider="openai",
        model="gpt-5.5",
        is_batch=False,
        cache_ttl="24h",
        is_warmup=True,
    )
    assert tel_55.estimated_input_cost_usd == Decimal("3.0000")
    assert tel_55.estimated_output_cost_usd == Decimal("0.0045")
    assert tel_55.estimated_total_cost_usd == Decimal("3.0045")

    # Batch tier above 272k (0.50x) -> $1.50225
    tel_55_batch = compute_prompt_cache_telemetry(
        {"prompt_tokens": 300_000, "completion_tokens": 100},
        provider="openai",
        model="gpt-5.5",
        is_batch=True,
        cache_ttl="24h",
        is_warmup=True,
    )
    assert tel_55_batch.estimated_total_cost_usd == Decimal("1.50225")

    # Cached read tier above 272k on gpt-5.5:
    # 250k cached @ $1/1M ($0.25) + 50k uncached @ $10/1M ($0.50) = $0.75
    tel_55_cached = compute_prompt_cache_telemetry(
        {
            "prompt_tokens": 300_000,
            "prompt_tokens_details": {"cached_tokens": 250_000},
            "completion_tokens": 0,
        },
        provider="openai",
        model="gpt-5.5",
        is_batch=False,
        cache_ttl="24h",
    )
    assert tel_55_cached.estimated_input_cost_usd == Decimal("0.75")

    # gpt-5.4 above 272k: $5/1M in + $22.50/1M out -> 300k*$5/1M + 100*$22.50/1M = $1.50225
    tel_54 = compute_prompt_cache_telemetry(
        {"prompt_tokens": 300_000, "completion_tokens": 100},
        provider="openai",
        model="gpt-5.4",
        is_batch=False,
        cache_ttl="24h",
        is_warmup=True,
    )
    assert tel_54.estimated_total_cost_usd == Decimal("1.50225")

    # Preflight: matching gpt-5.5 300,000-token request under $2 cap MUST fail closed (0 HTTP calls)
    called = 0

    def _mock_transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        nonlocal called
        del method, url, headers, body, timeout
        called += 1
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    req_55_long = build_openai_cached_request(
        model="gpt-5.5",
        static_system_prompt="Policy",
        dynamic_user_content="Query",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        max_completion_tokens=100,
        enforce_min_tokens=False,
        token_counter=lambda text: 299_000 if "Policy" in text else 1_000,
    )
    with pytest.raises(DailyBudgetExceededError):
        send_openai_cached_request(
            req_55_long,
            api_key="test-key",
            daily_budget_usd=Decimal("2.00"),
            http_transport=_mock_transport,
        )
    assert called == 0

    # Context lengths exceeding max_input_tokens MUST fail closed
    with pytest.raises(ValueError, match="max_input_tokens"):
        compute_prompt_cache_telemetry(
            {"prompt_tokens": 1_100_000, "completion_tokens": 10},
            provider="openai",
            model="gpt-5.5",
            cache_ttl="24h",
        )
    with pytest.raises(ValueError, match="max_input_tokens"):
        compute_prompt_cache_telemetry(
            {"prompt_tokens": 300_000, "completion_tokens": 10},
            provider="openai",
            model="gpt-5-mini",
            cache_ttl="24h",
        )


def test_r3_p1_4_gpt55_pro_excluded_and_all_admitted_models_aligned() -> None:
    """R3 P1-4: gpt-5.5-pro / gpt-5.5-pro-2026-04-23 are excluded from mandatory-schema builders,
    and every admitted OpenAI capability model has an exact pinned pricing entry."""
    from evals.prompt_cache_bank import DEFAULT_OPENAI_PRICING_BY_MODEL, OPENAI_MODEL_CAPABILITIES

    for pro_id in ("gpt-5.5-pro", "gpt-5.5-pro-2026-04-23"):
        assert pro_id not in OPENAI_MODEL_CAPABILITIES
        assert supports_openai_24h_retention(pro_id) is False
        with pytest.raises(PrefixStabilityError, match="Unsupported or unverified OpenAI model"):
            build_openai_cached_request(
                model=pro_id,
                static_system_prompt=_STATIC_SONNET_PREFIX,
                dynamic_user_content="Check filing.",
                response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
                expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
            )
        with pytest.raises(ValueError, match="Unknown model pricing"):
            resolve_model_pricing("openai", pro_id)

    # Every admitted capability model MUST have an exact pinned pricing profile
    assert set(OPENAI_MODEL_CAPABILITIES.keys()) == set(DEFAULT_OPENAI_PRICING_BY_MODEL.keys())


def test_r3_p1_5_sanitized_exception_chain_cause_and_context_both_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 P1-5: Sanitized URL parser, port parser, allowlist, and transport errors MUST be raised
    outside every except scope so BOTH __cause__ and __context__ are None."""
    import urllib.error
    import urllib.parse

    # 1. urlparse raising diagnostic containing synthetic marker -> __cause__ AND __context__ None
    def _exploding_urlparse(url: str) -> Any:
        del url
        raise ValueError("SYNTHETIC_URLPARSE_SECRET_MARKER")

    monkeypatch.setattr(urllib.parse, "urlparse", _exploding_urlparse)
    with pytest.raises(EndpointAllowlistError, match="ERR_MALFORMED_URL") as parse_exc:
        validate_provider_endpoint_url("https://api.openai.com", provider="openai")
    assert "SYNTHETIC_URLPARSE_SECRET_MARKER" not in str(parse_exc.value)
    assert parse_exc.value.__cause__ is None
    assert parse_exc.value.__context__ is None

    with pytest.raises(EndpointAllowlistError, match="ERR_MALFORMED_URL") as raw_parse_exc:
        urllib_http_transport("POST", "https://api.openai.com/v1/chat/completions", {}, b"{}", 5.0)
    assert "SYNTHETIC_URLPARSE_SECRET_MARKER" not in str(raw_parse_exc.value)
    assert raw_parse_exc.value.__cause__ is None
    assert raw_parse_exc.value.__context__ is None
    monkeypatch.undo()

    # 2. Invalid port -> __cause__ AND __context__ None
    with pytest.raises(EndpointAllowlistError, match="ERR_INVALID_PORT") as port_exc:
        validate_provider_endpoint_url("https://api.openai.com:notaport", provider="openai")
    assert port_exc.value.__cause__ is None
    assert port_exc.value.__context__ is None

    # 3. Raw urllib_http_transport opener failure -> __cause__ AND __context__ None
    class _SecretFailingOpener:
        def open(self, req: Any, timeout: float = 5.0) -> Any:
            del req, timeout
            raise urllib.error.URLError("Bearer SYNTHETIC_OPENER_SECRET_MARKER")

    monkeypatch.setattr(
        "evals.prompt_cache_bank._build_strict_no_redirect_opener",
        lambda: _SecretFailingOpener(),
    )
    with pytest.raises(RuntimeError, match="HTTP transport error") as rt_exc:
        urllib_http_transport("POST", "https://api.openai.com/v1/chat/completions", {}, b"{}", 5.0)
    assert "SYNTHETIC_OPENER_SECRET_MARKER" not in str(rt_exc.value)
    assert rt_exc.value.__cause__ is None
    assert rt_exc.value.__context__ is None


def test_r3_p2_1_explicit_null_sec_items_rejected() -> None:
    """R3 P2-1: Explicit items=None in SEC mapping fails closed while absent items passes."""
    base_row: dict[str, Any] = {
        "filing_id": "sec_null_items_01",
        "ticker": "ACME",
        "form_type": "8-K",
        "filing_date": "2026-09-10",
        "excerpt_text": "Clean pre-wall 8-K disclosure.",
    }
    # Absent 'items' key is valid
    ok_bundle = build_cached_sec_catalyst_rubric_batch([base_row])
    assert len(ok_bundle.openai_batch_requests) == 1

    # Explicit 'items': None MUST fail closed
    with pytest.raises(TypeError, match="items"):
        build_cached_sec_catalyst_rubric_batch([{**base_row, "items": None}])


def test_r3_p2_2_dspy_structured_textpart_tuple_preserved() -> None:
    """R3 P2-2: Structured Prompt(system=(TextPart(...),)) preserves native TextPart tuple without
    flattening to Python repr syntax."""
    from dspy.adapters import Prompt
    from dspy.clients.requests import build_request
    from dspy.lm15 import Message, TextPart

    lm = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini",
        cached_system_prefix="Policy",
        session_id="unit-session",
    )
    prompt = Prompt(
        system=(TextPart(text="Caller rubric."),),
        messages=(Message.user("Review."),),
    )
    req = build_request(lm, prompt)
    assert isinstance(req.system, tuple)
    assert len(req.system) == 2
    assert isinstance(req.system[0], TextPart) and req.system[0].text == "Policy"
    assert isinstance(req.system[1], TextPart) and req.system[1].text == "Caller rubric."
    assert "TextPart(" not in "".join(p.text for p in req.system if isinstance(p, TextPart))

    # Idempotent if already prefixed
    req_idem = build_request(
        lm,
        Prompt(system=req.system, messages=(Message.user("Review."),)),
    )
    assert req_idem.system == req.system


def test_r3_bifrost_8080_loopback_gateway_alignment() -> None:
    """R3 Gateway Alignment: Optional loopback Bifrost :8080 is accepted alongside :20128 and
    direct vendor endpoints while preserving all existing exported symbol names."""
    from evals.prompt_cache_bank import DEFAULT_BIFROST_BASE, DEFAULT_OMNIROUTE_BASE

    assert DEFAULT_BIFROST_BASE == "http://127.0.0.1:8080"
    assert DEFAULT_OMNIROUTE_BASE == "http://127.0.0.1:20128"
    for url in (
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8080/v1",
        "http://localhost:8080",
        "http://localhost:8080/v1",
    ):
        for prov in ("omniroute", "anthropic", "openai"):
            ep = validate_provider_endpoint_url(url, provider=cast(Any, prov))
            assert ep.port == 8080
            assert ep.is_omniroute_loopback is True

    # DSPy LM accepts Bifrost :8080 loopback gateway natively
    lm_bifrost = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini",
        api_base="http://127.0.0.1:8080/v1",
        cached_system_prefix="Policy",
        session_id="bifrost-session",
    )
    meta = get_dspy_lm_cache_metadata(lm_bifrost)
    assert meta["sticky_session_id"] == "bifrost-session"
    assert meta["has_cached_prefix"] is True
