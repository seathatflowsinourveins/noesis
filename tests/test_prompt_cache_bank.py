"""100% offline test suite for Item #291 Track B banked prompt-cache & batch engine."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
from collections import OrderedDict, UserList, UserString
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast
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
    CachedPrefixBundle,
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
    canonical_json_dumps,
    compute_prompt_cache_telemetry,
    derive_issuer_alias,
    make_anthropic_cache_control,
    min_cacheable_tokens_for_model,
    resolve_model_pricing,
    sdk_http_transport,
    send_anthropic_message,
    send_openai_cached_request,
    submit_anthropic_message_batch,
    submit_openai_batch,
    supports_openai_24h_retention,
    supports_openai_retention,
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
        send_anthropic_message(
            b_a1, daily_budget_usd=Decimal("10.00"), http_transport=mock_transport
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-ephemeral-key-never-committed")
    res_direct = send_anthropic_message(
        b_a1, max_tokens=256, daily_budget_usd=Decimal("10.00"), http_transport=mock_transport
    )
    assert res_direct["id"] == "msgbatch_test_01"
    assert captured[-1][1] == "https://api.anthropic.com/v1/messages"
    assert captured[-1][2]["x-api-key"] == "test-ephemeral-key-never-committed"
    assert captured[-1][2]["X-Session-Id"] == b_a1.sticky_session_id

    res_omni = submit_anthropic_message_batch(
        interleaved,
        base_url="http://127.0.0.1:20128",
        daily_budget_usd=Decimal("10.00"),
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
            "http://127.0.0.1:20129/v1", provider="omniroute"
        ).is_omniroute_loopback
        is True
    )
    assert (
        validate_provider_endpoint_url(
            "http://localhost:20129", provider="anthropic"
        ).is_omniroute_loopback
        is True
    )
    assert (
        validate_provider_endpoint_url(
            "http://127.0.0.1:20129/v1", provider="openai"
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
        ("http://127.0.0.1:8080", "omniroute"),  # Optuna Dashboard port collision (F8)
        ("http://localhost:8080", "anthropic"),  # Optuna Dashboard port collision (F8)
        ("http://127.0.0.1:8080/v1", "openai"),  # Optuna Dashboard port collision (F8)
        ("http://127.0.0.1:9999", "omniroute"),  # unapproved loopback port
        ("https://127.0.0.1:20128", "omniroute"),  # wrong loopback scheme
        ("https://127.0.0.1:20129", "omniroute"),  # wrong loopback scheme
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
        send_openai_cached_request(
            req_a1, daily_budget_usd=Decimal("10.00"), http_transport=mock_oai_transport
        )

    monkeypatch.setenv("OPENAI_API_KEY", "test-oai-ephemeral-key")
    resp = send_openai_cached_request(
        req_a1, daily_budget_usd=Decimal("10.00"), http_transport=mock_oai_transport
    )
    assert resp["id"] == "batch_oai_01"
    assert calls[-1][1] == "https://api.openai.com/v1/chat/completions"
    assert calls[-1][2]["X-Session-Id"] == req_a1.sticky_session_id

    batch_resp = submit_openai_batch(
        input_file_id="file-abc123",
        base_url="http://localhost:20128",
        daily_budget_usd=Decimal("10.00"),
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
    """P0-1: Strict SDK httpx2.Client disables ambient proxies (trust_env=False) and rejects
    ALL 3xx redirects (follow_redirects=False) BEFORE constructing any follow-up request."""
    import httpx2
    from evals.prompt_cache_bank import _build_strict_sdk_http_client

    # Ambient proxy env vars MUST NOT install any proxy mounts on the strict SDK httpx2 client.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    strict_client = _build_strict_sdk_http_client(5.0)
    try:
        assert isinstance(strict_client, httpx2.Client)
        assert strict_client.follow_redirects is False
        assert strict_client._trust_env is False
        assert not getattr(strict_client, "_mounts", {})
    finally:
        strict_client.close()

    # Every 3xx redirect code MUST fail closed on the first hop with zero follow-up requests.
    for code in (300, 301, 302, 303, 307, 308):
        open_calls: list[str] = []

        def _redirect_handler(
            request: httpx2.Request,
            _code: int = code,
            _calls: list[str] = open_calls,
        ) -> httpx2.Response:
            _calls.append(str(request.url))
            return httpx2.Response(
                status_code=_code,
                headers={"Location": "https://evil.example.com/steal?secret=leak"},
                content=b"",
            )

        class _FakeSDK:
            def __init__(self, http_client: Any) -> None:
                self._client = http_client

            def close(self) -> None:
                self._client.close()

        monkeypatch.setattr(
            "evals.prompt_cache_bank._build_strict_sdk_http_client",
            lambda timeout, _h=_redirect_handler: httpx2.Client(
                transport=httpx2.MockTransport(_h),
                follow_redirects=False,
                trust_env=False,
                timeout=timeout,
            ),
        )
        monkeypatch.setattr(
            "evals.prompt_cache_bank._build_provider_sdk_client",
            lambda _provider, *, base_url, api_key, timeout, http_client: _FakeSDK(http_client),
        )
        with pytest.raises(EndpointAllowlistError, match="ERR_REDIRECT_FORBIDDEN") as exc_info:
            sdk_http_transport(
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
    echo; raw sdk_http_transport validates the full URL and sanitizes exception chains."""
    import httpx2
    from evals.prompt_cache_bank import _build_strict_sdk_http_client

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

    # Raw sdk_http_transport MUST reject query and fragment BEFORE constructing any SDK client
    opened = False

    def _fail_client(timeout: float) -> Any:
        nonlocal opened
        opened = True
        return _build_strict_sdk_http_client(timeout)

    monkeypatch.setattr("evals.prompt_cache_bank._build_strict_sdk_http_client", _fail_client)
    for bad_target in (
        "https://api.openai.com/v1/chat/completions?api_key=SECRET_Q",
        "https://api.anthropic.com/v1/messages#SECRET_F",
    ):
        with pytest.raises(EndpointAllowlistError, match="ERR_QUERY_OR_FRAGMENT") as exc_info:
            sdk_http_transport("POST", bad_target, {}, b"{}", 5.0)
        assert "SECRET_" not in str(exc_info.value)
    assert opened is False

    # Transport exceptions MUST be sanitized with zero raw cause chain
    class _FailingClient:
        def request(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise httpx2.ConnectError("Bearer SECRET_LEAKED_CREDENTIAL")

        def close(self) -> None:
            return None

    class _FailingSDK:
        def __init__(self, http_client: Any) -> None:
            self._client = http_client

        def close(self) -> None:
            self._client.close()

    monkeypatch.setattr(
        "evals.prompt_cache_bank._build_strict_sdk_http_client", lambda _t: _FailingClient()
    )
    monkeypatch.setattr(
        "evals.prompt_cache_bank._build_provider_sdk_client",
        lambda _p, *, base_url, api_key, timeout, http_client: _FailingSDK(http_client),
    )
    with pytest.raises(RuntimeError, match="HTTP transport error") as rt_exc:
        sdk_http_transport("POST", "https://api.openai.com/v1/chat/completions", {}, b"{}", 5.0)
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
    # gpt-5-mini uses automatic prefix caching with key + 24h retention (no explicit breakpoint)
    assert req_plain.config.cache.prefix is None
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
    assert "prompt_cache_breakpoint" not in json.dumps(oai_body)
    assert "prompt_cache_options" not in oai_body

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
    import urllib.parse

    import httpx2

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
        sdk_http_transport("POST", "https://api.openai.com/v1/chat/completions", {}, b"{}", 5.0)
    assert "SYNTHETIC_URLPARSE_SECRET_MARKER" not in str(raw_parse_exc.value)
    assert raw_parse_exc.value.__cause__ is None
    assert raw_parse_exc.value.__context__ is None
    monkeypatch.undo()

    # 2. Invalid port -> __cause__ AND __context__ None
    with pytest.raises(EndpointAllowlistError, match="ERR_INVALID_PORT") as port_exc:
        validate_provider_endpoint_url("https://api.openai.com:notaport", provider="openai")
    assert port_exc.value.__cause__ is None
    assert port_exc.value.__context__ is None

    # 3. Raw sdk_http_transport client failure -> __cause__ AND __context__ None
    class _SecretFailingClient:
        def request(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise httpx2.ConnectError("Bearer SYNTHETIC_OPENER_SECRET_MARKER")

        def close(self) -> None:
            return None

    class _SecretFailingSDK:
        def __init__(self, http_client: Any) -> None:
            self._client = http_client

        def close(self) -> None:
            self._client.close()

    monkeypatch.setattr(
        "evals.prompt_cache_bank._build_strict_sdk_http_client",
        lambda _t: _SecretFailingClient(),
    )
    monkeypatch.setattr(
        "evals.prompt_cache_bank._build_provider_sdk_client",
        lambda _p, *, base_url, api_key, timeout, http_client: _SecretFailingSDK(http_client),
    )
    with pytest.raises(RuntimeError, match="HTTP transport error") as rt_exc:
        sdk_http_transport("POST", "https://api.openai.com/v1/chat/completions", {}, b"{}", 5.0)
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


def test_r3_bifrost_loopback_gateway_alignment_port_20129_and_reject_8080() -> None:
    """R4 F8 Gateway Alignment: Dedicated non-colliding WSL Bifrost :20129 is accepted alongside
    OmniRoute :20128 while Optuna Dashboard's :8080 is rejected fail-closed."""
    from evals.prompt_cache_bank import DEFAULT_BIFROST_BASE, DEFAULT_OMNIROUTE_BASE

    assert DEFAULT_BIFROST_BASE == "http://127.0.0.1:20129"
    assert DEFAULT_OMNIROUTE_BASE == "http://127.0.0.1:20128"
    for url in (
        "http://127.0.0.1:20129",
        "http://127.0.0.1:20129/v1",
        "http://localhost:20129",
        "http://localhost:20129/v1",
    ):
        for prov in ("omniroute", "anthropic", "openai"):
            ep = validate_provider_endpoint_url(url, provider=cast(Any, prov))
            assert ep.port == 20129
            assert ep.is_omniroute_loopback is True
            assert ep.gateway_kind == "bifrost"

    # Optuna Dashboard's :8080 MUST be rejected fail-closed across every provider & DSPy
    for bad_8080 in (
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8080/v1",
        "http://localhost:8080",
        "http://localhost:8080/v1",
    ):
        for prov in ("omniroute", "anthropic", "openai"):
            with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
                validate_provider_endpoint_url(bad_8080, provider=cast(Any, prov))
        with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
            build_omniroute_dspy_lm(model="openai/gpt-5-mini", api_base=bad_8080)

    # DSPy LM accepts Bifrost :20129 loopback gateway natively (both unversioned & /v1)
    for bifrost_base in ("http://127.0.0.1:20129", "http://127.0.0.1:20129/v1"):
        lm_bifrost = build_omniroute_dspy_lm(
            model="openai/gpt-5-mini",
            api_base=bifrost_base,
            cached_system_prefix="Policy",
            session_id="bifrost-session",
        )
        meta = get_dspy_lm_cache_metadata(lm_bifrost)
        assert meta["sticky_session_id"] == "bifrost-session"
        assert meta["has_cached_prefix"] is True


# ---------------------------------------------------------------------------
# Round 4 Final Closure Regression Tests (F1 P0 + F2-F8 P1 + F9-F10 P2)
# ---------------------------------------------------------------------------


def test_r4_f1_compact_and_unparseable_iso_timestamps_all_three_presets() -> None:
    """R4 F1 (P0): Equivalent extended & compact/basic ISO timestamps are evaluated as aware NY
    instants on both sides of the 20:00 ET cutoff across ALL 3 presets, and ANY unparseable
    matched timestamp fails closed without falling through to civil-date parsing."""
    # Direct seal checks on both sides of 2026-10-01 20:00:00-04:00 cutoff
    assert assert_pit_holdout_seal("20261001T200000-0400") == date(2026, 10, 1)
    assert assert_pit_holdout_seal("20261002T000000Z") == date(2026, 10, 1)
    for sealed_ts in (
        "20261001T210000-0400",
        "2026-10-01T21:00:00-04:00",
        "20261002T000001Z",
        "20261001T210000",  # naive post-cutoff
        "20261001T259900-0400",  # unparseable compact
        "2026-10-01T25:00:00-04:00",  # unparseable extended
    ):
        with pytest.raises(SealedHoldoutViolationError):
            assert_pit_holdout_seal(sealed_ts)

    # All 3 presets MUST reject BOTH post-cutoff compact/extended timestamps AND unparseable
    # matched timestamps before emitting either provider envelope.
    for bad_ts in (
        "20261001T210000-0400",
        "2026-10-01T21:00:00-04:00",
        "20261001T259900-0400",
        "2026-10-01T25:00:00-04:00",
    ):
        # Preset 1: SEC dilution/catalyst workload
        with pytest.raises(SealedHoldoutViolationError):
            build_sec_dilution_catalyst_workload(
                [
                    SecFilingDigest(
                        filing_id="f1_sec_bad",
                        ticker="ACME",
                        form_type="8-K",
                        filing_date="2026-10-01",
                        excerpt_text=f"Filing received at {bad_ts} announcing results.",
                    )
                ]
            )
        # Preset 2: Cross-family DSPy/eval workload
        with pytest.raises(SealedHoldoutViolationError):
            build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="f1_eval_bad",
                        eval_framework="dspy_gepa",
                        candidate_payload=f"Candidate timestamped {bad_ts}.",
                        reference_metrics="mean_bps=12.4",
                        observation_date="2026-10-01",
                    )
                ]
            )
        # Preset 3: Multi-breakpoint corpus audit workload (dynamic question tail)
        with pytest.raises(SealedHoldoutViolationError):
            build_multi_breakpoint_corpus_audit_workload(
                adr_corpus_text=_STATIC_OPUS_HAIKU45_PREFIX,
                session_dossier_text="Immutable pre-wall dossier summary.",
                audit_questions=[("f1_q_bad", f"Inspect observation {bad_ts}.")],
                dossier_observation_date="2026-10-01",
            )

    # Equivalent FIT-side instants (<= 20:00 ET) in both compact and extended forms MUST succeed
    for ok_ts in ("20261001T195900-0400", "2026-10-01T19:59:00-04:00", "20261002T000000Z"):
        sec_ok = build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id="f1_sec_ok",
                    ticker="ACME",
                    form_type="8-K",
                    filing_date="2026-10-01",
                    excerpt_text=f"Filing timestamped {ok_ts} announcing buyback.",
                )
            ]
        )
        assert sec_ok.pit_mode == "FIT_ANONYMIZED"
        assert ok_ts not in sec_ok.anthropic_batch_jsonl
        assert ok_ts not in sec_ok.openai_batch_jsonl

        eval_ok = build_cross_family_eval_dspy_workload(
            [
                CrossFamilyEvalItem(
                    item_id="f1_eval_ok",
                    eval_framework="dspy_gepa",
                    candidate_payload=f"Pre-cutoff metric logged at {ok_ts}.",
                    reference_metrics="mean_bps=12.4",
                    observation_date="2026-10-01",
                )
            ]
        )
        assert len(eval_ok.anthropic_batch_requests) == 1

        audit_ok = build_multi_breakpoint_corpus_audit_workload(
            adr_corpus_text=_STATIC_OPUS_HAIKU45_PREFIX,
            session_dossier_text="Immutable pre-wall dossier summary.",
            audit_questions=[("f1_q_ok", f"Inspect observation {ok_ts}.")],
            dossier_observation_date="2026-10-01",
        )
        assert len(audit_ok.openai_batch_requests) == 1


def test_r4_f2_openai_explicit_breakpoint_gated_on_gpt56_plus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 F2 (P1): gpt-5-mini uses automatic prefix caching (key + 24h retention, ZERO explicit
    prompt_cache_breakpoint) so strict model-aware OpenAI responders succeed, while GPT-5.6+
    emits explicit prompt_cache_breakpoint."""
    import http.server
    import threading

    import evals.prompt_cache_bank as pcb

    captured: list[tuple[str, dict[str, Any]]] = []

    class _StrictOpenAIResponder(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append((self.path, body))
            model_name = str(body.get("model", ""))
            raw_json = json.dumps(body)
            # Enforce OpenAI 3.61.0 schema: explicit breakpoint is GPT-5.6+ ONLY!
            if not model_name.startswith("gpt-5.6") and (
                "prompt_cache_breakpoint" in raw_json or "prompt_cache_options" in body
            ):
                err = json.dumps(
                    {
                        "error": {
                            "message": "prompt_cache_breakpoint unsupported on pre-5.6 model",
                            "type": "invalid_request_error",
                        }
                    }
                ).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            resp_payload = {
                "id": "resp_f2",
                "object": "response",
                "status": "completed",
                "model": model_name,
                "output": [
                    {
                        "id": "msg_f2",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": f"ok:{model_name}"}],
                    }
                ],
                "usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
            }
            raw = json.dumps(resp_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = http.server.HTTPServer(("127.0.0.1", 0), _StrictOpenAIResponder)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(
            pcb,
            "_ALLOWED_OMNIROUTE_TARGETS",
            pcb._ALLOWED_OMNIROUTE_TARGETS | {("http", "127.0.0.1", port)},
        )
        base = f"http://127.0.0.1:{port}"  # also proves unversioned base normalizes to /v1

        lm_5mini = build_omniroute_dspy_lm(
            model="openai/gpt-5-mini",
            api_base=base,
            api_key="test-key",
            cached_system_prefix="Policy",
            session_id="f2-5mini",
        )
        assert lm_5mini("Check.", cache=False) == ["ok:gpt-5-mini"]

        lm_56 = build_omniroute_dspy_lm(
            model="openai/gpt-5.6",
            api_base=base,
            api_key="test-key",
            cached_system_prefix="Policy",
            session_id="f2-56",
        )
        assert lm_56("Check.", cache=False) == ["ok:gpt-5.6"]
    finally:
        server.shutdown()
        server.server_close()

    assert len(captured) == 2
    path_5mini, body_5mini = captured[0]
    assert path_5mini == "/v1/responses"
    assert "prompt_cache_breakpoint" not in json.dumps(body_5mini)
    assert "prompt_cache_options" not in body_5mini
    assert body_5mini.get("prompt_cache_retention") == "24h"
    assert str(body_5mini.get("prompt_cache_key", "")).startswith("tier0-oai-")
    assert body_5mini.get("instructions") == "Policy"

    path_56, body_56 = captured[1]
    assert path_56 == "/v1/responses"
    assert "prompt_cache_breakpoint" in json.dumps(body_56)
    assert body_56.get("prompt_cache_options") == {"mode": "explicit"}


def test_r4_f3_r2_shaped_cached_prefix_bundle_recomputes_budget_from_frozen_content() -> None:
    """R4 F3 (P1): An R2-shaped CachedPrefixBundle (all 4 budget_* fields None while R2 heuristic
    estimated_prefix_1h_tokens is non-zero) MUST recompute TTL/uncached budget units from frozen
    content and block over-cap sends before invoking transport."""
    adversarial_text = "1+2-" * 1500  # 6,000 bytes / ~6,000 BPE tokens; R2 heuristic ~1,500
    r3_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[adversarial_text],
        dynamic_messages=[{"role": "user", "content": "Evaluate."}],
        ttl="1h",
        enforce_min_tokens=False,
    )
    # Reconstruct exact R2 16-field shape (omitting all 4 R3 budget_* fields -> default None)
    r2_shaped = CachedPrefixBundle(
        model=r3_bundle.model,
        ttl=r3_bundle.ttl,
        tools=r3_bundle.tools,
        system=r3_bundle.system,
        static_messages=r3_bundle.static_messages,
        dynamic_messages=r3_bundle.dynamic_messages,
        messages=r3_bundle.messages,
        prefix_sha256=r3_bundle.prefix_sha256,
        sticky_session_id=r3_bundle.sticky_session_id,
        breakpoint_count=r3_bundle.breakpoint_count,
        estimated_prefix_tokens=r3_bundle.estimated_prefix_tokens,
        min_cacheable_tokens=r3_bundle.min_cacheable_tokens,
        canonical_prefix_json=r3_bundle.canonical_prefix_json,
        estimated_prefix_1h_tokens=r3_bundle.estimated_prefix_1h_tokens,
        estimated_prefix_5m_tokens=r3_bundle.estimated_prefix_5m_tokens,
        estimated_uncached_static_tokens=r3_bundle.estimated_uncached_static_tokens,
        estimated_dynamic_tokens=r3_bundle.estimated_dynamic_tokens,
    )
    assert r2_shaped.budget_prefix_1h_tokens is None
    assert r2_shaped.estimated_prefix_1h_tokens < 2000  # R2 heuristic under-estimate

    called = 0

    def _mock_transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        nonlocal called
        del method, url, headers, body, timeout
        called += 1
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    # Sonnet 1h write: ~6,118 * 2.0 * $3/1M ~= $0.0367 > $0.020 cap -> MUST block!
    with pytest.raises(DailyBudgetExceededError):
        send_anthropic_message(
            r2_shaped,
            max_tokens=1,
            api_key="test-key",
            daily_budget_usd=Decimal("0.020"),
            http_transport=_mock_transport,
        )
    assert called == 0

    # Batch path MUST ALSO block the R2-shaped bundle!
    with pytest.raises(DailyBudgetExceededError):
        submit_anthropic_message_batch(
            [AnthropicBatchItem(custom_id="f3_batch_1", prefix_bundle=r2_shaped, max_tokens=1)],
            api_key="test-key",
            daily_budget_usd=Decimal("0.010"),
            http_transport=_mock_transport,
        )
    assert called == 0


def test_r4_f4_http_error_body_read_failure_sanitized_closed_and_unchained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 F4 (P1): Timeout or IncompleteRead while reading an HTTP response body MUST close the
    response cleanly and raise a sanitized allowlisted diagnostic OUTSIDE all except scopes with
    BOTH __cause__ is None AND __context__ is None and zero leaked partial body bytes."""
    import http.client

    for failure_exc in (
        http.client.IncompleteRead(b"SYNTHETIC_PARTIAL_BODY_SECRET_TOKEN", 256),
        TimeoutError("SYNTHETIC_SOCKET_TIMEOUT_SECRET"),
        ConnectionResetError(104, "SYNTHETIC_SOCKET_RESET_SECRET"),
    ):
        closed_flag = False

        class _ExplodingResponse:
            status_code = 502
            headers: dict[str, str] = {}

            def __init__(self, exc_to_raise: Exception) -> None:
                self._exc_to_raise = exc_to_raise

            def read(self) -> bytes:
                raise self._exc_to_raise

            def close(self) -> None:
                nonlocal closed_flag
                closed_flag = True

        class _FailingBodyClient:
            def __init__(self, exc_to_raise: Exception) -> None:
                self._exc_to_raise = exc_to_raise

            def request(self, *args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                return _ExplodingResponse(self._exc_to_raise)

            def close(self) -> None:
                return None

        class _FailingBodySDK:
            def __init__(self, http_client: Any) -> None:
                self._client = http_client

            def close(self) -> None:
                self._client.close()

        client_instance = _FailingBodyClient(failure_exc)
        monkeypatch.setattr(
            "evals.prompt_cache_bank._build_strict_sdk_http_client",
            lambda _t, _c=client_instance: _c,
        )
        monkeypatch.setattr(
            "evals.prompt_cache_bank._build_provider_sdk_client",
            lambda _p, *, base_url, api_key, timeout, http_client: _FailingBodySDK(http_client),
        )
        with pytest.raises(RuntimeError, match="HTTP transport error") as exc_info:
            sdk_http_transport("POST", "https://api.openai.com/v1/chat/completions", {}, b"{}", 5.0)
        err = exc_info.value
        assert closed_flag is True
        assert err.__cause__ is None
        assert err.__context__ is None
        assert err.__traceback__ is not None
        # Marker absent from the exception's text, repr, args, attributes and notes.
        surfaces = [
            str(err),
            repr(err),
            *(repr(a) for a in err.args),
            *(repr(v) for v in vars(err).values()),
            *(str(n) for n in getattr(err, "__notes__", [])),
        ]
        for marker in (
            "SYNTHETIC_PARTIAL_BODY_SECRET_TOKEN",
            "SYNTHETIC_SOCKET_TIMEOUT_SECRET",
            "SYNTHETIC_SOCKET_RESET_SECRET",
            "SYNTHETIC_HEADER_SECRET",
        ):
            assert all(marker not in s for s in surfaces), marker
        assert err.args == (
            f"HTTP transport error ({type(failure_exc).__name__}) "
            "for authority=https://api.openai.com:443",
        )
        assert type(failure_exc).__name__ in str(err)


def test_r4_f5_sec_fit_anonymizer_redacts_and_verifies_compact_and_hyphenated_dates() -> None:
    """R4 F5 (P1): SEC FIT_ANONYMIZED redacts AND post-verifies BOTH hyphenated (2026-10-01) and
    compact (20261001) dates across BOTH emitted Anthropic and OpenAI request envelopes."""
    bundle = build_sec_dilution_catalyst_workload(
        [
            SecFilingDigest(
                filing_id="sec_f5_compact_01",
                ticker="ACME",
                form_type="8-K",
                filing_date="2026-10-01",
                excerpt_text=(
                    "EDGAR archive_date=20261001 ref=ACME_2026-10-01_8K: "
                    "announced debt reduction on 20261001 with no equity dilution."
                ),
            )
        ]
    )
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    # Verify BOTH emitted provider dynamic bodies contain NEITHER 20261001 NOR 2026-10-01
    anth_dyn = canonical_json_dumps(bundle.anthropic_batch_requests[0]["params"]["messages"])
    oai_dyn = canonical_json_dumps(bundle.openai_batch_requests[0]["body"]["messages"][1:])
    for dyn_body in (anth_dyn, oai_dyn):
        assert "20261001" not in dyn_body
        assert "2026-10-01" not in dyn_body
        assert "[DATE_REDACTED]" in dyn_body

    # Also verify structured-output verifier catches compact YYYYMMDD date leaks
    raw_out = json.dumps(
        {
            "issuer_alias": bundle.anonymized_issuer_map["sec_f5_compact_01"]["issuer_alias"],
            "filing_form": "8-K",
            "catalyst_direction": "BULLISH",
            "dilution_risk_level": "NONE",
            "dilution_veto_triggered": False,
            "materiality_score": 72,
            "confidence": 0.9,
            "evidence_quotes": ["archive 20261001"],
            "rationale": "Debt reduction.",
        }
    )
    with pytest.raises(SealedHoldoutViolationError, match="raw date"):
        verify_openai_sec_catalyst_structured_output(
            raw_out,
            forbidden_raw_date="2026-10-01",
        )


def test_r4_f6_dspy_rejects_unbound_providers_and_transport_verifies_destination() -> None:
    """R4 F6 (P1): DSPy gateway builder restricts BOTH sync and async engines strictly to
    gateway-bound providers (rejecting gemini/xai/etc.), and BOTH transports verify destination
    origin BEFORE attaching sticky X-Session-Id."""
    from dspy._vendor.lm15.transports._types import TransportRequest
    from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine
    from evals.dspy_self_reflect import _StickySessionAsyncTransport, _StickySessionSyncTransport

    # 1. Unbound external provider rejected fail-closed at construction (both cached & uncached)
    for bad_model in ("gemini/gemini-2.5-pro", "xai/grok-3"):
        with pytest.raises(EndpointAllowlistError, match="ERR_UNBOUND_GATEWAY_PROVIDER"):
            build_omniroute_dspy_lm(
                model=bad_model,
                api_base="http://127.0.0.1:20128/v1",
                cached_system_prefix="Policy",
                session_id="f6-sid",
            )
        with pytest.raises(EndpointAllowlistError, match="ERR_UNBOUND_GATEWAY_PROVIDER"):
            build_omniroute_dspy_lm(
                model=bad_model,
                api_base="http://127.0.0.1:20128/v1",
            )

    # 2. Both engines reject unbound provider even if resolve() is called directly post-build
    lm = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini",
        api_base="http://127.0.0.1:20128/v1",
        cached_system_prefix="Policy",
        session_id="f6-sid",
    )
    assert isinstance(lm.engine, LM15Engine)
    assert isinstance(lm.async_engine, AsyncLM15Engine)
    with pytest.raises(EndpointAllowlistError, match="ERR_UNBOUND_GATEWAY_PROVIDER"):
        lm.engine.resolve("gemini/gemini-2.5-pro")
    with pytest.raises(EndpointAllowlistError, match="ERR_UNBOUND_GATEWAY_PROVIDER"):
        lm.async_engine.resolve("xai/grok-3")

    # 3. Both sync and async transports refuse non-gateway AND cross-port origins before send
    sync_t = _StickySessionSyncTransport(
        expected_origin=("http", "127.0.0.1", 20128),
        session_id="f6-secret-sid",
        trust_env=False,
    )
    async_t = _StickySessionAsyncTransport(
        expected_origin=("http", "127.0.0.1", 20128),
        session_id="f6-secret-sid",
        trust_env=False,
    )
    for bad_url in (
        "https://api.openai.com/v1/responses",
        "https://generativelanguage.googleapis.com/v1/models",
        "http://127.0.0.1:20129/v1/responses",  # wrong bound port!
        "http://127.0.0.1:8080/v1/responses",  # Optuna port!
    ):
        req = TransportRequest(method="POST", url=bad_url, headers=[], body=b"{}")
        with pytest.raises(EndpointAllowlistError):
            sync_t.stream(req)
        with pytest.raises(EndpointAllowlistError):
            async_t.stream(req)
        # Copy preserves destination guard
        with pytest.raises(EndpointAllowlistError):
            sync_t.copy().stream(req)
        with pytest.raises(EndpointAllowlistError):
            async_t.copy().stream(req)


def test_r4_f7_and_f9_credential_gateway_binding_and_v1_url_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 F7 (P1) + F9 (P2): Credentials bind strictly to validated gateway identity
    (OMNIROUTE_API_KEY -> :20128, BIFROST_API_KEY -> :20129, NEVER cross-sent), and /v1 is
    normalized once per protocol across BOTH raw senders and DSPy."""
    monkeypatch.setenv("OMNIROUTE_API_KEY", "synth-omniroute-only-key")
    monkeypatch.setenv("BIFROST_API_KEY", "synth-bifrost-only-key")
    monkeypatch.setenv("OPENAI_API_KEY", "synth-openai-direct-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synth-anthropic-direct-key")

    captured_raw: list[tuple[str, dict[str, str]]] = []

    def _capture_transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        del method, body, timeout
        captured_raw.append((url, {k.lower(): v for k, v in headers.items()}))
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    anth_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=["Policy"],
        dynamic_messages=[{"role": "user", "content": "Hi"}],
        enforce_min_tokens=False,
    )
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Policy",
        dynamic_user_content="Hi",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        enforce_min_tokens=False,
    )

    # Raw senders: both unversioned AND /v1 bases -> single /v1 + strict gateway-bound key!
    send_anthropic_message(
        anth_bundle,
        base_url="http://127.0.0.1:20128/v1",
        daily_budget_usd=Decimal("10.00"),
        http_transport=_capture_transport,
    )
    send_anthropic_message(
        anth_bundle,
        base_url="http://127.0.0.1:20129/v1",
        daily_budget_usd=Decimal("10.00"),
        http_transport=_capture_transport,
    )
    send_openai_cached_request(
        oai_req,
        base_url="http://127.0.0.1:20128",
        daily_budget_usd=Decimal("10.00"),
        http_transport=_capture_transport,
    )
    send_openai_cached_request(
        oai_req,
        base_url="http://127.0.0.1:20129/v1",
        daily_budget_usd=Decimal("10.00"),
        http_transport=_capture_transport,
    )
    submit_anthropic_message_batch(
        [AnthropicBatchItem(custom_id="f9_1", prefix_bundle=anth_bundle)],
        base_url="http://127.0.0.1:20129/v1",
        daily_budget_usd=Decimal("10.00"),
        http_transport=_capture_transport,
    )
    submit_openai_batch(
        input_file_id="file_f9_1",
        base_url="http://127.0.0.1:20129/v1",
        daily_budget_usd=Decimal("10.00"),
        http_transport=_capture_transport,
    )

    assert captured_raw[0][0] == "http://127.0.0.1:20128/v1/messages"
    assert captured_raw[0][1]["authorization"] == "Bearer synth-omniroute-only-key"
    assert captured_raw[1][0] == "http://127.0.0.1:20129/v1/messages"
    assert captured_raw[1][1]["authorization"] == "Bearer synth-bifrost-only-key"
    assert captured_raw[2][0] == "http://127.0.0.1:20128/v1/chat/completions"
    assert captured_raw[2][1]["authorization"] == "Bearer synth-omniroute-only-key"
    assert captured_raw[3][0] == "http://127.0.0.1:20129/v1/chat/completions"
    assert captured_raw[3][1]["authorization"] == "Bearer synth-bifrost-only-key"
    assert captured_raw[4][0] == "http://127.0.0.1:20129/v1/messages/batches"
    assert captured_raw[4][1]["authorization"] == "Bearer synth-bifrost-only-key"
    assert captured_raw[5][0] == "http://127.0.0.1:20129/v1/batches"
    assert captured_raw[5][1]["authorization"] == "Bearer synth-bifrost-only-key"

    # DSPy: both unversioned DEFAULT_BIFROST_BASE (:20129) AND :20128 bind exact keys & /v1 base
    from dspy.clients.engines.lm15_engine import LM15Engine
    from evals.prompt_cache_bank import DEFAULT_BIFROST_BASE, DEFAULT_OMNIROUTE_BASE

    lm_omni = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini",
        api_base=DEFAULT_OMNIROUTE_BASE,
        cached_system_prefix="Policy",
    )
    assert isinstance(lm_omni.engine, LM15Engine)
    assert lm_omni.engine.config.base_urls is not None
    assert lm_omni.engine.config.api_keys is not None
    assert lm_omni.engine.config.base_urls["openai"] == "http://127.0.0.1:20128/v1"
    assert lm_omni.engine.config.api_keys["openai"] == "synth-omniroute-only-key"

    lm_bifrost = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini",
        api_base=DEFAULT_BIFROST_BASE,
        cached_system_prefix="Policy",
    )
    assert isinstance(lm_bifrost.engine, LM15Engine)
    assert lm_bifrost.engine.config.base_urls is not None
    assert lm_bifrost.engine.config.api_keys is not None
    assert lm_bifrost.engine.config.base_urls["openai"] == "http://127.0.0.1:20129/v1"
    assert lm_bifrost.engine.config.api_keys["openai"] == "synth-bifrost-only-key"

    # Uncached DSPy path ALSO binds credentials & normalizes /v1 strictly after endpoint validation
    lm_uncached_omni = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini", api_base="http://127.0.0.1:20128"
    )
    assert isinstance(lm_uncached_omni.engine, LM15Engine)
    assert lm_uncached_omni.engine.config.base_urls is not None
    assert lm_uncached_omni.engine.config.api_keys is not None
    assert lm_uncached_omni.engine.config.base_urls["openai"] == "http://127.0.0.1:20128/v1"
    assert lm_uncached_omni.engine.config.api_keys["openai"] == "synth-omniroute-only-key"

    lm_uncached_bifrost = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini", api_base="http://127.0.0.1:20129/v1"
    )
    assert isinstance(lm_uncached_bifrost.engine, LM15Engine)
    assert lm_uncached_bifrost.engine.config.base_urls is not None
    assert lm_uncached_bifrost.engine.config.api_keys is not None
    assert lm_uncached_bifrost.engine.config.base_urls["openai"] == "http://127.0.0.1:20129/v1"
    assert lm_uncached_bifrost.engine.config.api_keys["openai"] == "synth-bifrost-only-key"

    # Cross-check: unsetting BIFROST_API_KEY when targeting :20129 MUST NOT steal OMNIROUTE_API_KEY
    monkeypatch.delenv("BIFROST_API_KEY")
    monkeypatch.delenv("OPENAI_API_KEY")
    lm_bifrost_no_key = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini", api_base=DEFAULT_BIFROST_BASE
    )
    assert isinstance(lm_bifrost_no_key.engine, LM15Engine)
    assert lm_bifrost_no_key.engine.config.api_keys is not None
    assert lm_bifrost_no_key.engine.config.api_keys["openai"] == "bifrost"
    assert lm_bifrost_no_key.engine.config.api_keys["openai"] != "synth-omniroute-only-key"


def test_r4_f10_gpt54_exact_litellm_cached_batch_rates_standard_and_long_context() -> None:
    """R4 F10 (P2): GPT-5.4 / gpt-5.4-2026-03-05 use LiteLLM 1.111.1's exact rounded standard
    cached-batch rate ($0.13/1M -> $0.026 for 200k tokens) and long-context (>272k) cached-batch
    rate ($0.25/1M -> $0.075 for 300k tokens)."""
    for model_id in ("gpt-5.4", "gpt-5.4-2026-03-05"):
        # Standard context: 200,000 cached batch input + 0 output -> exact $0.026 (NOT $0.025)
        tel_std = compute_prompt_cache_telemetry(
            {
                "prompt_tokens": 200_000,
                "prompt_tokens_details": {"cached_tokens": 200_000},
                "completion_tokens": 0,
            },
            provider="openai",
            model=model_id,
            is_batch=True,
            cache_ttl="24h",
        )
        assert tel_std.estimated_input_cost_usd == Decimal("0.026")
        assert tel_std.estimated_total_cost_usd == Decimal("0.026")
        assert tel_std.effective_input_cost_multiplier == Decimal("0.052")

        # Non-batch standard context remains exact $0.25/1M -> $0.050 for 200k cached tokens
        tel_std_live = compute_prompt_cache_telemetry(
            {
                "prompt_tokens": 200_000,
                "prompt_tokens_details": {"cached_tokens": 200_000},
                "completion_tokens": 0,
            },
            provider="openai",
            model=model_id,
            is_batch=False,
            cache_ttl="24h",
        )
        assert tel_std_live.estimated_input_cost_usd == Decimal("0.050")

        # Long context (>272k): 300,000 cached batch input + 0 output -> exact $0.25/1M = $0.075
        tel_long = compute_prompt_cache_telemetry(
            {
                "prompt_tokens": 300_000,
                "prompt_tokens_details": {"cached_tokens": 300_000},
                "completion_tokens": 0,
            },
            provider="openai",
            model=model_id,
            is_batch=True,
            cache_ttl="24h",
        )
        assert tel_long.estimated_input_cost_usd == Decimal("0.075")
        assert tel_long.estimated_total_cost_usd == Decimal("0.075")
        assert tel_long.effective_input_cost_multiplier == Decimal("0.05")


_GATEWAY_KEY_ENV_VARS: tuple[str, ...] = (
    "OMNIROUTE_API_KEY",
    "BIFROST_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)


def _r4_raw_gateway_keys(base_url: str) -> dict[str, str]:
    """Send one raw Anthropic and one raw OpenAI request to `base_url` through a capturing fake
    transport and return the credential each envelope carried (no socket is ever opened)."""
    captured: dict[str, str] = {}

    def _capture(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        del method, body, timeout
        lowered = {k.lower(): v for k, v in headers.items()}
        captured[url] = lowered["authorization"].removeprefix("Bearer ")
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    send_anthropic_message(
        build_cached_prefix_blocks(
            model="claude-sonnet-4-5-20250929",
            system_blocks=["Policy"],
            dynamic_messages=[{"role": "user", "content": "Hi"}],
            enforce_min_tokens=False,
        ),
        base_url=base_url,
        daily_budget_usd=Decimal("10.00"),
        http_transport=_capture,
    )
    send_openai_cached_request(
        build_openai_cached_request(
            model="gpt-5-mini",
            static_system_prompt="Policy",
            dynamic_user_content="Hi",
            response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
            enforce_min_tokens=False,
        ),
        base_url=base_url,
        daily_budget_usd=Decimal("10.00"),
        http_transport=_capture,
    )
    return {
        "anthropic": next(v for k, v in captured.items() if k.endswith("/v1/messages")),
        "openai": next(v for k, v in captured.items() if k.endswith("/v1/chat/completions")),
    }


def _r4_dspy_gateway_key(model: str, api_base: str) -> str:
    """Return the credential DSPy binds for `model` at `api_base` (offline: no request is sent)."""
    from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine

    lm = build_omniroute_dspy_lm(model=model, api_base=api_base)
    assert isinstance(lm.engine, LM15Engine)
    assert isinstance(lm.async_engine, AsyncLM15Engine)
    api_keys = lm.engine.config.api_keys
    assert api_keys is not None
    async_keys = lm.async_engine.config.api_keys
    assert async_keys == api_keys
    provider = "anthropic" if model.startswith("anthropic/") else "openai"
    bound_key = api_keys[provider]
    assert isinstance(bound_key, str)
    return bound_key


def test_r4_f7_bifrost_credential_never_changes_omniroute_20128_key_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 F7 (P1): Setting BIFROST_API_KEY leaves the :20128 credential exactly as it is with no
    Bifrost key set (at 09c9bd72 :20128 received the Bifrost key), BIFROST_API_KEY only reaches
    the configured :20129 Bifrost endpoint, and OMNIROUTE_API_KEY never reaches :20129. Two
    distinct synthetic gateway keys are set at once; every capture uses a fake transport."""
    omni_key = "synth-omniroute-gateway-cred"
    bifrost_key = "synth-bifrost-gateway-cred"
    omni_base = "http://127.0.0.1:20128"
    bifrost_base = "http://127.0.0.1:20129"
    dspy_models = ("openai/gpt-5-mini", "anthropic/claude-sonnet-4-5-20250929")

    for omni_set in (True, False):
        for name in _GATEWAY_KEY_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        if omni_set:
            monkeypatch.setenv("OMNIROUTE_API_KEY", omni_key)
        raw_without_bifrost = _r4_raw_gateway_keys(omni_base)
        dspy_without_bifrost = {m: _r4_dspy_gateway_key(m, omni_base) for m in dspy_models}

        monkeypatch.setenv("BIFROST_API_KEY", bifrost_key)
        raw_with_bifrost = _r4_raw_gateway_keys(omni_base)
        dspy_with_bifrost = {m: _r4_dspy_gateway_key(m, omni_base) for m in dspy_models}

        # :20128 selection is identical with and without a Bifrost credential present.
        assert raw_with_bifrost == raw_without_bifrost
        assert dspy_with_bifrost == dspy_without_bifrost
        assert bifrost_key not in raw_with_bifrost.values()
        assert bifrost_key not in dspy_with_bifrost.values()
        expected_omni = omni_key if omni_set else "omniroute"
        assert set(raw_with_bifrost.values()) == {expected_omni}
        assert set(dspy_with_bifrost.values()) == {expected_omni}

        # The Bifrost credential goes to the configured Bifrost endpoint (both spellings).
        for spelling in (bifrost_base, f"{bifrost_base}/v1", "http://localhost:20129"):
            assert set(_r4_raw_gateway_keys(spelling).values()) == {bifrost_key}
            assert {_r4_dspy_gateway_key(m, spelling) for m in dspy_models} == {bifrost_key}

    # With both gateway keys set and BIFROST_API_KEY then removed, :20129 never falls back to
    # the :20128 OmniRoute credential, in the raw sender or DSPy.
    for name in _GATEWAY_KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMNIROUTE_API_KEY", omni_key)
    monkeypatch.setenv("BIFROST_API_KEY", bifrost_key)
    monkeypatch.delenv("BIFROST_API_KEY")
    raw_bifrost_only_omni = _r4_raw_gateway_keys(bifrost_base)
    assert omni_key not in raw_bifrost_only_omni.values()
    assert set(raw_bifrost_only_omni.values()) == {"bifrost"}
    for m in dspy_models:
        assert _r4_dspy_gateway_key(m, bifrost_base) == "bifrost"


def test_r4_f8_optuna_8080_rejected_before_any_transport_call_everywhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 F8 (P1): Optuna Dashboard's :8080 (bare, `/v1`, trailing `/`) is rejected before any
    transport call through every way a gateway base is supplied: raw Anthropic/OpenAI senders,
    batch submitters, the urllib transport itself, and the DSPy builder (cached and uncached).
    The only Bifrost default/allowlist entries are 127.0.0.1:20129 and localhost:20129."""
    import evals.prompt_cache_bank as pcb

    assert pcb.DEFAULT_BIFROST_BASE == "http://127.0.0.1:20129"
    assert frozenset({("http", "127.0.0.1", 20129), ("http", "localhost", 20129)}) == (
        pcb._ALLOWED_BIFROST_GATEWAY_TARGETS
    )
    for targets in (
        pcb._ALLOWED_OMNIROUTE_TARGETS,
        pcb._ALLOWED_ANTHROPIC_TARGETS,
        pcb._ALLOWED_OPENAI_TARGETS,
    ):
        assert all(port != 8080 for _scheme, _host, port in targets)

    for name in _GATEWAY_KEY_ENV_VARS:
        monkeypatch.setenv(name, f"synth-{name.lower().replace('_', '-')}")

    transport_calls = 0

    def _counting_transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        nonlocal transport_calls
        del method, url, headers, body, timeout
        transport_calls += 1
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    opener_builds = 0

    def _counting_client(timeout: float) -> Any:
        del timeout
        nonlocal opener_builds
        opener_builds += 1
        raise AssertionError("SDK client must never be built for a rejected :8080 target")

    monkeypatch.setattr(pcb, "_build_strict_sdk_http_client", _counting_client)

    anth_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=["Policy"],
        dynamic_messages=[{"role": "user", "content": "Hi"}],
        enforce_min_tokens=False,
    )
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Policy",
        dynamic_user_content="Hi",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        enforce_min_tokens=False,
    )
    bad_bases = tuple(
        f"http://{host}:8080{suffix}"
        for host in ("127.0.0.1", "localhost")
        for suffix in ("", "/", "/v1", "/v1/")
    )
    for bad in bad_bases:
        for api_key in (None, "synth-explicit-cred"):
            with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
                send_anthropic_message(
                    anth_bundle, base_url=bad, api_key=api_key, http_transport=_counting_transport
                )
            with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
                send_openai_cached_request(
                    oai_req, base_url=bad, api_key=api_key, http_transport=_counting_transport
                )
            with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
                submit_anthropic_message_batch(
                    [AnthropicBatchItem(custom_id="f8_1", prefix_bundle=anth_bundle)],
                    base_url=bad,
                    api_key=api_key,
                    http_transport=_counting_transport,
                )
            with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
                submit_openai_batch(
                    input_file_id="file_f8_1",
                    base_url=bad,
                    api_key=api_key,
                    http_transport=_counting_transport,
                )
            with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
                build_omniroute_dspy_lm(model="openai/gpt-5-mini", api_base=bad, api_key=api_key)
            with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
                build_omniroute_dspy_lm(
                    model="anthropic/claude-sonnet-4-5-20250929",
                    api_base=bad,
                    api_key=api_key,
                    cached_system_prefix="Policy",
                    session_id="f8-sid",
                )
        for path in ("/v1/chat/completions", "/v1/messages"):
            with pytest.raises(EndpointAllowlistError, match="ERR_NOT_ALLOWLISTED"):
                sdk_http_transport("POST", f"{bad.rstrip('/')}{path}", {}, b"{}", 5.0)
    assert transport_calls == 0
    assert opener_builds == 0


def test_r4_f9_v1_suffix_normalized_once_at_the_wire_for_every_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 F9 (P2): Both accepted Bifrost spellings (`http://127.0.0.1:20129` and `.../v1`) give
    exactly `/v1/chat/completions` (raw OpenAI), `/v1/messages` (raw Anthropic) and
    `/v1/responses` (DSPy, including the exported DEFAULT_BIFROST_BASE) on the wire. Raw senders
    use a capturing fake transport; DSPy's real lm15 transport stack runs up to the socket, where
    a fake `StdlibTransport.stream` captures the request and returns a synthetic response."""
    from dspy._vendor.lm15.transports import StdlibTransport
    from dspy._vendor.lm15.transports._types import TransportRequest, TransportResponse
    from evals.prompt_cache_bank import DEFAULT_BIFROST_BASE

    for name in _GATEWAY_KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    spellings = ("http://127.0.0.1:20129", "http://127.0.0.1:20129/v1")

    raw_urls: list[str] = []

    def _capture(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        del method, headers, body, timeout
        raw_urls.append(url)
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    anth_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=["Policy"],
        dynamic_messages=[{"role": "user", "content": "Hi"}],
        enforce_min_tokens=False,
    )
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Policy",
        dynamic_user_content="Hi",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        enforce_min_tokens=False,
    )
    for base in (*spellings, f"{spellings[1]}/"):
        raw_urls.clear()
        send_openai_cached_request(
            oai_req, base_url=base, daily_budget_usd=Decimal("10.00"), http_transport=_capture
        )
        send_anthropic_message(
            anth_bundle, base_url=base, daily_budget_usd=Decimal("10.00"), http_transport=_capture
        )
        assert raw_urls == [
            "http://127.0.0.1:20129/v1/chat/completions",
            "http://127.0.0.1:20129/v1/messages",
        ]

    wire: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _fake_stream(self: Any, request: TransportRequest) -> TransportResponse:
        del self
        body = json.loads(request.body.decode("utf-8"))
        wire.append((request.url, {k.lower(): v for k, v in request.headers}, body))
        payload = json.dumps(
            {
                "id": "resp_f9",
                "object": "response",
                "status": "completed",
                "model": body.get("model", "gpt-5-mini"),
                "output": [
                    {
                        "id": "msg_f9",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "f9-ok"}],
                    }
                ],
                "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
            }
        ).encode("utf-8")
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("content-type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter([payload]),
            release=lambda body_consumed: None,
        )

    monkeypatch.setattr(StdlibTransport, "stream", _fake_stream)

    for dspy_base in (DEFAULT_BIFROST_BASE, *spellings):
        wire.clear()
        lm = build_omniroute_dspy_lm(
            model="openai/gpt-5-mini",
            api_base=dspy_base,
            cached_system_prefix="Policy",
            session_id="f9-sid",
        )
        assert lm("Check.", cache=False) == ["f9-ok"]
        assert len(wire) == 1
        url, headers, body = wire[0]
        assert url == "http://127.0.0.1:20129/v1/responses"
        assert "/v1/v1/" not in url
        assert headers.get("x-session-id") == "f9-sid"
        assert headers.get("authorization") == "Bearer bifrost"
        assert "prompt_cache_breakpoint" not in json.dumps(body)


# LiteLLM 1.111.1 `model_prices_and_context_window_backup.json` explicit per-model
# `cache_read_input_token_cost_batches` (USD per 1M tokens) for every pinned table entry that lists
# one, plus `cache_read_input_token_cost_above_272k_tokens_batches` where listed. Entries absent
# here (gpt-4.1*, gpt-4o*, o3*, o4-mini*) list no cached-batch rate and use the derived rate.
_R4_CATALOG_CACHED_BATCH_USD_PER_1M: dict[str, tuple[str, str | None]] = {
    "claude-opus-4-5": ("0.25", None),
    "claude-opus-4-5-20251101": ("0.25", None),
    "claude-opus-4-6": ("0.25", None),
    "claude-opus-4-6-20260205": ("0.25", None),
    "claude-opus-4-7": ("0.25", None),
    "claude-opus-4-7-20260416": ("0.25", None),
    "claude-opus-4-8": ("0.25", None),
    "claude-sonnet-4-5": ("0.15", None),
    "claude-sonnet-4-5-20250929": ("0.15", None),
    "claude-sonnet-4-6": ("0.15", None),
    "claude-haiku-4-5": ("0.05", None),
    "claude-haiku-4-5-20251001": ("0.05", None),
    "gpt-5": ("0.0625", None),
    "gpt-5-2025-08-07": ("0.0625", None),
    "gpt-5-mini": ("0.0125", None),
    "gpt-5-mini-2025-08-07": ("0.0125", None),
    "gpt-5-nano": ("0.0025", None),
    "gpt-5-nano-2025-08-07": ("0.0025", None),
    "gpt-5.1": ("0.0625", None),
    "gpt-5.1-2025-11-13": ("0.0625", None),
    "gpt-5.2": ("0.0875", None),
    "gpt-5.2-2025-12-11": ("0.0875", None),
    "gpt-5.4": ("0.13", "0.25"),
    "gpt-5.4-2026-03-05": ("0.13", "0.25"),
    "gpt-5.4-mini": ("0.0375", None),
    "gpt-5.4-mini-2026-03-17": ("0.0375", None),
    "gpt-5.4-nano": ("0.01", None),
    "gpt-5.4-nano-2026-03-17": ("0.01", None),
    "gpt-5.5": ("0.25", "0.50"),
    "gpt-5.5-2026-04-23": ("0.25", "0.50"),
}


def test_r4_f10_every_catalog_cached_batch_rate_is_pinned_and_used() -> None:
    """R4 F10 (P2): Cached batch input uses the catalog's explicit per-model cached-batch rate
    for EVERY pinned model that lists one (standard and long context separately), and the
    derived cache rate x batch discount only for models that list none."""
    from evals.prompt_cache_bank import (
        DEFAULT_ANTHROPIC_PRICING_BY_MODEL,
        DEFAULT_OPENAI_PRICING_BY_MODEL,
    )

    tables: dict[str, Mapping[str, ModelPricing]] = {
        "anthropic": DEFAULT_ANTHROPIC_PRICING_BY_MODEL,
        "openai": DEFAULT_OPENAI_PRICING_BY_MODEL,
    }
    seen: set[str] = set()
    for provider, table in tables.items():
        for model_id, pricing in table.items():
            seen.add(model_id)
            pinned = _R4_CATALOG_CACHED_BATCH_USD_PER_1M.get(model_id)
            if pinned is None:
                assert pricing.batch_cache_read_usd_per_1m is None, model_id
                assert pricing.long_context_batch_cache_read_usd_per_1m is None, model_id
                expected_rate = (
                    pricing.cache_read_multiplier
                    * pricing.batch_discount_multiplier
                    * pricing.input_usd_per_1m
                )
            else:
                std_rate, long_rate = pinned
                assert pricing.batch_cache_read_usd_per_1m == Decimal(std_rate), model_id
                assert pricing.long_context_batch_cache_read_usd_per_1m == (
                    None if long_rate is None else Decimal(long_rate)
                ), model_id
                expected_rate = Decimal(std_rate)

            # Standard context: 100,000 cached batch input tokens and zero output.
            usage: dict[str, Any] = (
                {"input_tokens": 0, "cache_read_input_tokens": 100_000, "output_tokens": 0}
                if provider == "anthropic"
                else {
                    "prompt_tokens": 100_000,
                    "prompt_tokens_details": {"cached_tokens": 100_000},
                    "completion_tokens": 0,
                }
            )
            tel = compute_prompt_cache_telemetry(
                usage,
                provider=cast(Any, provider),
                model=model_id,
                is_batch=True,
                cache_ttl="1h" if provider == "anthropic" else "24h",
            )
            assert tel.estimated_input_cost_usd == expected_rate / Decimal(10), model_id

    assert set(_R4_CATALOG_CACHED_BATCH_USD_PER_1M) <= seen

    # Long context (>272k) for every model with a pinned long-context cached-batch rate.
    for model_id, (_std, long_rate) in _R4_CATALOG_CACHED_BATCH_USD_PER_1M.items():
        if long_rate is None:
            continue
        tel_long = compute_prompt_cache_telemetry(
            {
                "prompt_tokens": 400_000,
                "prompt_tokens_details": {"cached_tokens": 400_000},
                "completion_tokens": 0,
            },
            provider="openai",
            model=model_id,
            is_batch=True,
            cache_ttl="24h",
        )
        assert tel_long.estimated_input_cost_usd == Decimal(long_rate) * Decimal("0.4"), model_id

    # GPT-5.4 headline case from the review: 200,000 cached batch tokens, zero output -> $0.026.
    tel_review = compute_prompt_cache_telemetry(
        {
            "prompt_tokens": 200_000,
            "prompt_tokens_details": {"cached_tokens": 200_000},
            "completion_tokens": 0,
        },
        provider="openai",
        model="gpt-5.4",
        is_batch=True,
        cache_ttl="24h",
    )
    assert tel_review.estimated_total_cost_usd == Decimal("0.026")
    assert tel_review.estimated_total_cost_usd != Decimal("0.025")


# ---------------------------------------------------------------------------
# Round 5 Closure Regression Tests (F1 P0, F3 P1, F5 P1, Retry P1)
# ---------------------------------------------------------------------------


def _r5_build_all_three_presets_with_timestamp(
    ts: str,
    observation_canary: str,
) -> list[tuple[str, Callable[[], Any]]]:
    """Return the three preset builders embedding `ts` and `observation_canary`."""
    return [
        (
            "sec",
            lambda: build_sec_dilution_catalyst_workload(
                [
                    SecFilingDigest(
                        filing_id="r5_f1_sec",
                        ticker="ACME",
                        form_type="8-K",
                        filing_date="2026-10-01",
                        excerpt_text=(
                            f"Filing received at {ts}; observed {observation_canary} in filing."
                        ),
                    )
                ]
            ),
        ),
        (
            "dspy",
            lambda: build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="r5_f1_dspy",
                        eval_framework="dspy_gepa",
                        candidate_payload=(
                            f"Candidate logged at {ts}; observed {observation_canary} in eval."
                        ),
                        reference_metrics="mean_bps=12.4",
                        observation_date="2026-10-01",
                    )
                ]
            ),
        ),
        (
            "audit",
            lambda: build_multi_breakpoint_corpus_audit_workload(
                adr_corpus_text=_STATIC_OPUS_HAIKU45_PREFIX,
                session_dossier_text="Immutable pre-wall dossier summary.",
                audit_questions=[
                    ("r5_f1_q", f"Inspect {ts} event {observation_canary} in audit tail.")
                ],
                dossier_observation_date="2026-10-01",
            ),
        ),
    ]


def _r5_count_envelopes_across_three_presets(
    ts: str,
    observation_canary: str,
) -> tuple[int, int]:
    """Run all 3 presets; return `(admitted_envelopes, envelopes_containing_canary)` out of 6."""
    admitted_envelopes = 0
    leaked_envelopes = 0
    for _preset_name, builder_call in _r5_build_all_three_presets_with_timestamp(
        ts, observation_canary
    ):
        try:
            bundle = builder_call()
        except SealedHoldoutViolationError:
            continue
        for body in (
            canonical_json_dumps(bundle.anthropic_batch_requests),
            canonical_json_dumps(bundle.openai_batch_requests),
        ):
            admitted_envelopes += 1
            if observation_canary in body:
                leaked_envelopes += 1
    return admitted_envelopes, leaked_envelopes


@pytest.mark.parametrize(
    ("label", "ts"),
    [
        ("compact_ny_plus_1ns", "20261001T200000.000000001-0400"),
        ("extended_ny_plus_1ns", "2026-10-01T20:00:00.000000001-04:00"),
        ("compact_comma_ny_plus_1ns", "20261001T200000,000000001-0400"),
        ("compact_utc_plus_1ns", "20261002T000000.000000001Z"),
        ("extended_naive_plus_1ns", "2026-10-01T20:00:00.000000001"),
    ],
)
def test_r5_f1_plus_1ns_rejected_all_three_presets(label: str, ts: str) -> None:
    """R5 F1 (P0) reproducer: +1 ns past 20:00:00 America/New_York is rejected across all three
    presets so the observation itself appears in 0/6 Anthropic and OpenAI request envelopes."""
    canary = f"OBS_CANARY_F1_NS_{label.upper()}"
    admitted, leaked = _r5_count_envelopes_across_three_presets(ts, canary)
    assert admitted == 0 and leaked == 0, (
        f"F1 +1ns leak ({label}, ts={ts!r}): admitted {admitted}/6 envelopes, "
        f"observation {canary!r} present in {leaked}/6 envelopes"
    )


@pytest.mark.parametrize(
    "ts",
    [
        "20261001T200000.000000001-0400",
        "2026-10-01T20:00:00.000000001-04:00",
        "20261001T200000,000000001-0400",
        "20261002T000000.000000001Z",
        "2026-10-01T20:00:00.000000000001-04:00",
    ],
)
def test_r5_f1_plus_1ns_direct_seal_rejected(ts: str) -> None:
    """R5 F1 (P0) reproducer: direct assert_pit_holdout_seal rejects sub-microsecond instants
    strictly after 20:00:00 America/New_York (including even with allow_postwall_live=True)."""
    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal(ts, allow_postwall_live=False)
    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal(ts, allow_postwall_live=True)


@pytest.mark.parametrize(
    ("label", "ts"),
    [
        ("rfc_weekday_num_tz", "Thu, 01 Oct 2026 21:00:00 -0400"),
        ("rfc_no_weekday_num_tz", "01 Oct 2026 21:00:00 -0400"),
        ("rfc_no_seconds_num_tz", "Thu, 01 Oct 2026 21:00 -0400"),
        ("rfc_named_edt_tz", "Thu, 01 Oct 2026 21:00:00 EDT"),
        ("rfc_invalid_hour_25", "Thu, 01 Oct 2026 25:00:00 -0400"),
        ("rfc_invalid_offset_minutes", "Thu, 01 Oct 2026 20:00:00 -0499"),
    ],
)
def test_r5_f1_rfc2822_post_cutoff_rejected_all_three_presets(label: str, ts: str) -> None:
    """R5 F1 (P0) reproducer: recognized post-cutoff and malformed RFC-2822 timestamps are
    rejected before redaction across all three presets (observation in 0/6 envelopes)."""
    canary = f"OBS_CANARY_F1_RFC_{label.upper()}"
    admitted, leaked = _r5_count_envelopes_across_three_presets(ts, canary)
    assert admitted == 0 and leaked == 0, (
        f"F1 RFC leak ({label}, ts={ts!r}): admitted {admitted}/6 envelopes, "
        f"observation {canary!r} present in {leaked}/6 envelopes"
    )


@pytest.mark.parametrize(
    ("label", "ts"),
    [
        ("rfc_oct02_gmt", "Fri, 02 Oct 2026 00:00:00 GMT"),
        ("rfc_oct02_gmt_minus_0400", "Fri, 02 Oct 2026 00:00:00 GMT-0400"),
        ("rfc_oct02_utc_minus_0400", "Fri, 02 Oct 2026 00:00:00 UTC-04:00"),
        ("rfc_oct02_ut_minus_4", "Fri, 02 Oct 2026 00:00:00 UT-4"),
    ],
)
def test_r5_f1_rfc_sealed_oct02_gmt_and_compound_offsets_rejected_control(
    label: str,
    ts: str,
) -> None:
    """R5 F1 (P0) control (A1): RFC timestamps carrying sealed civil date `02 Oct 2026` under GMT
    or compound GMT/UTC/UT offsets remain rejected (at least as strict as parent) before redaction
    and across all 3 presets (0/6 envelopes)."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    canary = f"OBS_CANARY_F1_A1_{label.upper()}"
    text = f"Filing received at {ts}; observed {canary} in filing."
    with pytest.raises(SealedHoldoutViolationError):
        assert_no_sealed_holdout_evidence(text, allow_postwall_live=False)
    with pytest.raises(SealedHoldoutViolationError):
        anonymize_pit_text(text, ticker="ACME", filing_date=date(2026, 10, 1))
    admitted, leaked = _r5_count_envelopes_across_three_presets(ts, canary)
    assert admitted == 0 and leaked == 0, (
        f"A1 control ({label}, ts={ts!r}): admitted {admitted}/6, canary={leaked}/6"
    )


def test_r5_f1_iso_post_cutoff_followed_by_uppercase_at_rejected_control() -> None:
    """R5 F1 (P0) control: post-cutoff ISO timestamps followed by uppercase prose `AT` remain
    rejected as naive post-cutoff instants (never misread as Atlantic Time)."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    for prose in (
        "Filing received 2026-10-01 20:30 AT THE CLOSE; observed OBS_CANARY in filing.",
        "Trading halted 2026-10-01 20:30 AT NASDAQ; observed OBS_CANARY.",
    ):
        with pytest.raises(SealedHoldoutViolationError):
            assert_no_sealed_holdout_evidence(prose, allow_postwall_live=False)


def test_r5_f1_pre_cutoff_date_with_stock_split_ratio_admitted_control() -> None:
    """R5 F1 (P0) control: pre-cutoff prose dates followed by a stock-split ratio (`1:75`) remain
    admitted (never misread as an invalid clock time)."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    assert_no_sealed_holdout_evidence(
        "Effective September 30, 2026, 1:75 reverse stock split of common stock.",
        allow_postwall_live=False,
    )


@pytest.mark.parametrize(
    ("label", "ts"),
    [
        ("extended_ny_exact_2000", "2026-10-01T20:00:00-04:00"),
        ("compact_ny_exact_2000", "20261001T200000-0400"),
        ("compact_ny_exact_2000_zero_ns", "20261001T200000.000000000-0400"),
        ("extended_utc_exact_2000", "2026-10-02T00:00:00Z"),
        ("rfc_ny_exact_2000", "Thu, 01 Oct 2026 20:00:00 -0400"),
    ],
)
def test_r5_f1_exact_2000_boundary_admitted_all_three_presets_control(
    label: str,
    ts: str,
) -> None:
    """R5 F1 (P0) control: exact 20:00:00 America/New_York cutoff passes all 3 presets (6/6
    envelopes emitted with observation present)."""
    canary = f"OBS_CANARY_F1_EXACT_{label.upper()}"
    admitted, leaked = _r5_count_envelopes_across_three_presets(ts, canary)
    assert admitted == 6 and leaked == 6, (
        f"Control exact 20:00 ({label}, ts={ts!r}): expected 6/6, got admitted={admitted}/6, "
        f"canary={leaked}/6"
    )


@pytest.mark.parametrize(
    ("label", "ts"),
    [
        ("extended_ny_plus_1us", "2026-10-01T20:00:00.000001-04:00"),
        ("compact_ny_plus_1us", "20261001T200000.000001-0400"),
        ("extended_utc_plus_1us", "2026-10-02T00:00:00.000001Z"),
        ("rfc_gmt_plus_1s", "Fri, 02 Oct 2026 00:00:01 GMT"),
    ],
)
def test_r5_f1_plus_1us_rejected_all_three_presets_control(label: str, ts: str) -> None:
    """R5 F1 (P0) control: +1 us past 20:00:00 NY (and RFC GMT +1s) is already rejected across all
    3 presets (0/6 envelopes)."""
    canary = f"OBS_CANARY_F1_US_{label.upper()}"
    admitted, leaked = _r5_count_envelopes_across_three_presets(ts, canary)
    assert admitted == 0 and leaked == 0, (
        f"Control +1us ({label}, ts={ts!r}): admitted {admitted}/6, canary={leaked}/6"
    )


def _r5_probe_anthropic_caps(
    bundle: CachedPrefixBundle,
    *,
    single_cap_usd: Decimal,
    batch_cap_usd: Decimal,
) -> tuple[tuple[int, int, int], bool, bool, int, int]:
    """Return `(preflight_tokens, single_blocked, batch_blocked, single_sends, batch_sends)`."""
    from evals.prompt_cache_bank import _anthropic_bundle_preflight_tokens

    reserved = _anthropic_bundle_preflight_tokens(bundle)
    single_sends = 0
    batch_sends = 0

    def _single_transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        nonlocal single_sends
        del method, url, headers, body, timeout
        single_sends += 1
        return HttpResponse(status=200, body=b'{"id":"ok"}', headers={})

    def _batch_transport(
        method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        nonlocal batch_sends
        del method, url, headers, body, timeout
        batch_sends += 1
        return HttpResponse(status=200, body=b'{"id":"batch_ok"}', headers={})

    single_blocked = False
    try:
        send_anthropic_message(
            bundle,
            max_tokens=1,
            api_key="test-key",
            daily_budget_usd=single_cap_usd,
            http_transport=_single_transport,
        )
    except DailyBudgetExceededError:
        single_blocked = True

    batch_blocked = False
    try:
        submit_anthropic_message_batch(
            [AnthropicBatchItem(custom_id="r5_f3_batch", prefix_bundle=bundle, max_tokens=1)],
            api_key="test-key",
            daily_budget_usd=batch_cap_usd,
            http_transport=_batch_transport,
        )
    except DailyBudgetExceededError:
        batch_blocked = True

    return reserved, single_blocked, batch_blocked, single_sends, batch_sends


def test_r5_f3_legacy_13field_90f9e18_preserves_10k_aggregate_single_and_batch() -> None:
    """R5 F3 (P1) reproducer: exact 13-field bundle produced by commit `90f9e18` with caller
    aggregate `estimated_prefix_tokens=10000` (adversarial 1h prefix) reserves >= 10,000 1h units
    + >= 64 tail units and blocks single ($0.050) and batch ($0.025) with 0 and 0 sends."""
    from evals.prompt_cache_bank import _deep_freeze

    adv_text = "1+2-" * 1500
    bundle_13_adv = CachedPrefixBundle(
        model="claude-sonnet-4-5-20250929",
        ttl="1h",
        tools=(),
        system=(
            _deep_freeze(
                {
                    "type": "text",
                    "text": adv_text,
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ),
        ),
        static_messages=(),
        dynamic_messages=(
            _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]}),
        ),
        messages=(
            _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]}),
        ),
        prefix_sha256="80ac42b11fa6181df8e7331c3bb87665f7061fd7ffd152ffb8750c790cec05af",
        sticky_session_id="tier0-cache-80ac42b11fa6181df8e7331c",
        breakpoint_count=1,
        estimated_prefix_tokens=10_000,
        min_cacheable_tokens=1024,
        canonical_prefix_json=(
            '{"static_messages":[],"system":[{"cache_control":{"ttl":"1h","type":"ephemeral"},'
            f'"text":"{adv_text}","type":"text"}}],"tools":[]}}'
        ),
    )
    reserved, single_blocked, batch_blocked, single_sends, batch_sends = _r5_probe_anthropic_caps(
        bundle_13_adv,
        single_cap_usd=Decimal("0.050"),
        batch_cap_usd=Decimal("0.025"),
    )
    uncached_tail, write_1h, write_5m = reserved
    assert (
        uncached_tail >= 64
        and write_1h >= 10_000
        and write_5m == 0
        and single_blocked
        and batch_blocked
        and single_sends == 0
        and batch_sends == 0
    ), (
        f"13-field 90f9e18 adv 10k: reserved={reserved}, "
        f"single_blocked={single_blocked} single_sends={single_sends}, "
        f"batch_blocked={batch_blocked} batch_sends={batch_sends}"
    )


def test_r5_f3_legacy_13field_small_prefix_90f9e18_preserves_10k_aggregate() -> None:
    """R5 F3 (P1) reproducer: exact 13-field bundle from commit `90f9e18` whose prefix recomputes
    small (`Policy.`, 125 bytes) still preserves caller `estimated_prefix_tokens=10000` and blocks
    single ($0.050) and batch ($0.025) with 0 and 0 sends."""
    from evals.prompt_cache_bank import _deep_freeze

    bundle_13_small = CachedPrefixBundle(
        model="claude-sonnet-4-5-20250929",
        ttl="1h",
        tools=(),
        system=(
            _deep_freeze(
                {
                    "type": "text",
                    "text": "Policy.",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ),
        ),
        static_messages=(),
        dynamic_messages=(
            _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]}),
        ),
        messages=(
            _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]}),
        ),
        prefix_sha256="12a844c4d7d04235c14571d22e9b8dcbfcd14ade1e7ded5a32dd8d7e9e49716b",
        sticky_session_id="tier0-cache-12a844c4d7d04235c14571d2",
        breakpoint_count=1,
        estimated_prefix_tokens=10_000,
        min_cacheable_tokens=1024,
        canonical_prefix_json=(
            '{"static_messages":[],"system":[{"cache_control":{"ttl":"1h","type":"ephemeral"},'
            '"text":"Policy.","type":"text"}],"tools":[]}'
        ),
    )
    reserved, single_blocked, batch_blocked, single_sends, batch_sends = _r5_probe_anthropic_caps(
        bundle_13_small,
        single_cap_usd=Decimal("0.050"),
        batch_cap_usd=Decimal("0.025"),
    )
    uncached_tail, write_1h, write_5m = reserved
    assert (
        uncached_tail >= 64
        and write_1h >= 10_000
        and write_5m == 0
        and single_blocked
        and batch_blocked
        and single_sends == 0
        and batch_sends == 0
    ), (
        f"13-field 90f9e18 small 10k: reserved={reserved}, "
        f"single_blocked={single_blocked} single_sends={single_sends}, "
        f"batch_blocked={batch_blocked} batch_sends={batch_sends}"
    )


def test_r5_f3_legacy_13field_5m_and_mixed_ttl_preserves_10k_aggregate() -> None:
    """R5 F3 (P1) reproducer: legacy 13-field bundles with 5m-only TTL or ambiguous mixed 1h+5m
    TTL preserve stored `estimated_prefix_tokens=10000` conservatively (5m for 5m-only; higher 1h
    write tier for ambiguous mixed TTL) and block capped single and batch sends."""
    from evals.prompt_cache_bank import _deep_freeze

    # 1. 5m-only 13-field bundle: 10,000 * 1.25 * $3/1M = $0.0375 single / $0.01875 batch
    canon_5m = (
        '{"static_messages":[],"system":[{"cache_control":{"ttl":"5m","type":"ephemeral"},'
        '"text":"Policy.","type":"text"}],"tools":[]}'
    )
    sha_5m = hashlib.sha256(canon_5m.encode("utf-8")).hexdigest()
    bundle_13_5m = CachedPrefixBundle(
        model="claude-sonnet-4-5-20250929",
        ttl="5m",
        tools=(),
        system=(
            _deep_freeze(
                {
                    "type": "text",
                    "text": "Policy.",
                    "cache_control": {"type": "ephemeral", "ttl": "5m"},
                }
            ),
        ),
        static_messages=(),
        dynamic_messages=(
            _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]}),
        ),
        messages=(
            _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]}),
        ),
        prefix_sha256=sha_5m,
        sticky_session_id=f"tier0-cache-{sha_5m[:24]}",
        breakpoint_count=1,
        estimated_prefix_tokens=10_000,
        min_cacheable_tokens=1024,
        canonical_prefix_json=canon_5m,
    )
    res_5m, sb_5m, bb_5m, ss_5m, bs_5m = _r5_probe_anthropic_caps(
        bundle_13_5m,
        single_cap_usd=Decimal("0.030"),
        batch_cap_usd=Decimal("0.015"),
    )
    assert (
        res_5m[1] == 0 and res_5m[2] >= 10_000 and sb_5m and bb_5m and ss_5m == 0 and bs_5m == 0
    ), f"13-field 5m 10k: reserved={res_5m}, single=({sb_5m},{ss_5m}), batch=({bb_5m},{bs_5m})"

    # 2. Mixed 1h + 5m 13-field bundle (ambiguous TTL split): must reserve >= 10,000 at 1h tier
    sys_1h = _deep_freeze(
        {
            "type": "text",
            "text": "Policy.",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    )
    static_5m = _deep_freeze(
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Static context.",
                    "cache_control": {"type": "ephemeral", "ttl": "5m"},
                }
            ],
        }
    )
    dyn_msg = _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]})
    canon_mixed = canonical_json_dumps(
        {"tools": (), "system": (sys_1h,), "static_messages": (static_5m,)}
    )
    sha_mixed = hashlib.sha256(canon_mixed.encode("utf-8")).hexdigest()
    bundle_13_mixed = CachedPrefixBundle(
        model="claude-sonnet-4-5-20250929",
        ttl="1h",
        tools=(),
        system=(sys_1h,),
        static_messages=(static_5m,),
        dynamic_messages=(dyn_msg,),
        messages=(static_5m, dyn_msg),
        prefix_sha256=sha_mixed,
        sticky_session_id=f"tier0-cache-{sha_mixed[:24]}",
        breakpoint_count=2,
        estimated_prefix_tokens=10_000,
        min_cacheable_tokens=1024,
        canonical_prefix_json=canon_mixed,
    )
    res_mix, sb_mix, bb_mix, ss_mix, bs_mix = _r5_probe_anthropic_caps(
        bundle_13_mixed,
        single_cap_usd=Decimal("0.050"),
        batch_cap_usd=Decimal("0.025"),
    )
    assert res_mix[1] >= 10_000 and sb_mix and bb_mix and ss_mix == 0 and bs_mix == 0, (
        f"13-field mixed 1h+5m 10k: reserved={res_mix}, "
        f"single=({sb_mix},{ss_mix}), batch=({bb_mix},{bs_mix})"
    )


def test_r5_f3_exact_16field_f3ebe3b_without_dynamic_field_control() -> None:
    """R5 F3 (P1) control: exact 16-field bundle from commit `f3ebe3b` (no
    `estimated_dynamic_tokens` and no `budget_*` fields) reserves >= 6,118 1h units + >= 64 tail
    units and blocks single ($0.020) and batch ($0.010) with 0 and 0 sends."""
    from evals.prompt_cache_bank import _deep_freeze

    adv_text = "1+2-" * 1500
    bundle_16_exact = CachedPrefixBundle(
        model="claude-sonnet-4-5-20250929",
        ttl="1h",
        tools=(),
        system=(
            _deep_freeze(
                {
                    "type": "text",
                    "text": adv_text,
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ),
        ),
        static_messages=(),
        dynamic_messages=(
            _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]}),
        ),
        messages=(
            _deep_freeze({"role": "user", "content": [{"type": "text", "text": "Evaluate."}]}),
        ),
        prefix_sha256="80ac42b11fa6181df8e7331c3bb87665f7061fd7ffd152ffb8750c790cec05af",
        sticky_session_id="tier0-cache-80ac42b11fa6181df8e7331c",
        breakpoint_count=1,
        estimated_prefix_tokens=1529,
        min_cacheable_tokens=1024,
        canonical_prefix_json=(
            '{"static_messages":[],"system":[{"cache_control":{"ttl":"1h","type":"ephemeral"},'
            f'"text":"{adv_text}","type":"text"}}],"tools":[]}}'
        ),
        estimated_prefix_1h_tokens=1529,
        estimated_prefix_5m_tokens=0,
        estimated_uncached_static_tokens=0,
    )
    reserved, single_blocked, batch_blocked, single_sends, batch_sends = _r5_probe_anthropic_caps(
        bundle_16_exact,
        single_cap_usd=Decimal("0.020"),
        batch_cap_usd=Decimal("0.010"),
    )
    uncached_tail, write_1h, write_5m = reserved
    assert (
        uncached_tail >= 64
        and write_1h >= 6118
        and write_5m == 0
        and single_blocked
        and batch_blocked
        and single_sends == 0
        and batch_sends == 0
    ), (
        f"Exact 16-field f3ebe3b: reserved={reserved}, "
        f"single=({single_blocked},{single_sends}), batch=({batch_blocked},{batch_sends})"
    )


def test_r5_f3_partial_budget_shapes_keep_per_slice_maxima_control() -> None:
    """R5 F3 (P1) control: partial budget shapes (1..3 of 4 budget_* fields populated) preserve
    per-slice max(budget, estimated, recomputed) across all four slices."""
    from dataclasses import replace

    from evals.prompt_cache_bank import _anthropic_bundle_preflight_tokens

    base = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=[
            {"type": "text", "text": "Policy.", "cache_breakpoint": True},
        ],
        static_messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Static 5m.",
                        "cache_control": {"type": "ephemeral", "ttl": "5m"},
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Uncached static tail."}],
            },
        ],
        dynamic_messages=[{"role": "user", "content": "Dynamic user tail."}],
        ttl="1h",
        cache_static_messages=False,
        enforce_min_tokens=False,
    )
    # 1. Higher carried budget_prefix_1h with missing budget_dynamic keeps budget_1h & recomputed
    # dynamic tail.
    p1 = replace(
        base,
        budget_prefix_1h_tokens=4000,
        budget_prefix_5m_tokens=None,
        budget_uncached_static_tokens=None,
        budget_dynamic_tokens=None,
    )
    tail_1, w1h_1, w5m_1 = _anthropic_bundle_preflight_tokens(p1)
    assert w1h_1 == 4000
    assert w5m_1 == base.budget_prefix_5m_tokens
    assert tail_1 == (base.budget_uncached_static_tokens or 0) + (base.budget_dynamic_tokens or 0)

    # 2. Higher estimated_prefix_5m and budget_uncached_static with missing budget_prefix_1h
    p2 = replace(
        base,
        budget_prefix_1h_tokens=None,
        budget_prefix_5m_tokens=2500,
        estimated_prefix_5m_tokens=3000,
        budget_uncached_static_tokens=900,
        budget_dynamic_tokens=None,
        estimated_dynamic_tokens=700,
    )
    tail_2, w1h_2, w5m_2 = _anthropic_bundle_preflight_tokens(p2)
    assert w1h_2 == base.budget_prefix_1h_tokens
    assert w5m_2 == 3000
    assert tail_2 == 900 + 700

    # 3. Low budget_prefix_1h=10 with missing budget_dynamic falls back to recomputed 1h upper bound
    p3 = replace(
        base,
        budget_prefix_1h_tokens=10,
        budget_prefix_5m_tokens=10,
        budget_uncached_static_tokens=10,
        budget_dynamic_tokens=None,
    )
    tail_3, w1h_3, w5m_3 = _anthropic_bundle_preflight_tokens(p3)
    assert w1h_3 == base.budget_prefix_1h_tokens
    assert w5m_3 == base.budget_prefix_5m_tokens
    assert tail_3 == (base.budget_uncached_static_tokens or 0) + (base.budget_dynamic_tokens or 0)


@pytest.mark.parametrize("date_spelling", ["20261001", "2026-10-01"])
def test_r5_f5_static_rubric_override_with_filing_date_rejected(date_spelling: str) -> None:
    """R5 F5 (P1) reproducer: a valid FIT filing paired with a static rubric override containing
    its filing date (compact `20261001` or hyphenated `2026-10-01`) never emits a `FIT_ANONYMIZED`
    batch with either spelling anywhere in Anthropic (`system`/`tools`/`messages`) or OpenAI
    (`messages[0:]`/`response_format`/`tools`)."""
    custom_rubric = f"{_STATIC_SONNET_PREFIX}\nCalibration note for {date_spelling} filing cohort."
    try:
        bundle = build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id="r5_f5_sec_override",
                    ticker="ACME",
                    form_type="8-K",
                    filing_date="2026-10-01",
                    excerpt_text="Announced debt paydown with zero equity dilution.",
                )
            ],
            rubric_override=custom_rubric,
        )
    except SealedHoldoutViolationError:
        return

    anth_params = bundle.anthropic_batch_requests[0]["params"]
    anth_complete = canonical_json_dumps(
        {
            "tools": anth_params.get("tools", ()),
            "system": anth_params.get("system", ()),
            "messages": anth_params["messages"],
        }
    )
    oai_body = bundle.openai_batch_requests[0]["body"]
    oai_complete = canonical_json_dumps(
        {
            "messages": oai_body.get("messages", ()),
            "input": oai_body.get("input", ()),
            "instructions": oai_body.get("instructions"),
            "response_format": oai_body.get("response_format"),
            "text": oai_body.get("text"),
            "tools": oai_body.get("tools", ()),
        }
    )
    leaked_providers = [
        prov
        for prov, payload in (("anthropic", anth_complete), ("openai", oai_complete))
        if "20261001" in payload or "2026-10-01" in payload
    ]
    assert not (bundle.pit_mode == "FIT_ANONYMIZED" and leaked_providers), (
        f"F5 static rubric leak ({date_spelling!r}): returned pit_mode={bundle.pit_mode!r} "
        f"with raw date still present in complete request for {leaked_providers}"
    )


def _r5_sec_structured_output_with_quote(quote: str) -> str:
    return json.dumps(
        {
            "issuer_alias": "ISSUER_1234ABCD",
            "filing_form": "8-K",
            "catalyst_direction": "BULLISH",
            "dilution_risk_level": "NONE",
            "dilution_veto_triggered": False,
            "materiality_score": 75,
            "confidence": 0.9,
            "evidence_quotes": [quote],
            "rationale": "Balance-sheet improvement.",
        }
    )


def test_r5_f5_structured_output_compact_forbidden_date_rejects_hyphenated() -> None:
    """R5 F5 (P1) reproducer: `forbidden_raw_date='20261001'` MUST reject a structured output
    quote containing the hyphenated spelling `'2026-10-01'`."""
    raw_out = _r5_sec_structured_output_with_quote("Announced on 2026-10-01 with zero dilution.")
    with pytest.raises(SealedHoldoutViolationError, match="raw date"):
        verify_openai_sec_catalyst_structured_output(
            raw_out,
            forbidden_raw_date="20261001",
        )


@pytest.mark.parametrize(
    ("arg_date", "quote_date"),
    [
        ("2026-10-01", "2026-10-01"),
        ("2026-10-01", "20261001"),
        ("20261001", "20261001"),
    ],
)
def test_r5_f5_structured_output_other_date_spelling_pairs_control(
    arg_date: str,
    quote_date: str,
) -> None:
    """R5 F5 (P1) control: the remaining three forbidden_raw_date vs output-quote spelling pairs
    all reject with SealedHoldoutViolationError."""
    raw_out = _r5_sec_structured_output_with_quote(f"Filed {quote_date} cleanly.")
    with pytest.raises(SealedHoldoutViolationError, match="raw date"):
        verify_openai_sec_catalyst_structured_output(
            raw_out,
            forbidden_raw_date=arg_date,
        )


def test_r5_f5_dated_model_id_does_not_false_positive_fit_date_control() -> None:
    """R5 F5 (P1) control: a valid FIT filing dated `2025-09-29` paired with dated model ID
    `claude-sonnet-4-5-20250929` succeeds (`FIT_ANONYMIZED`) without false-positiving on model
    routing metadata while redacting the date from model-visible prompt content."""
    bundle = build_sec_dilution_catalyst_workload(
        [
            SecFilingDigest(
                filing_id="r5_f5_dated_model",
                ticker="ACME",
                form_type="8-K",
                filing_date="2025-09-29",
                excerpt_text="Reported clean debt paydown on 2025-09-29 (ref 20250929).",
            )
        ],
        anthropic_model="claude-sonnet-4-5-20250929",
        openai_model="gpt-5-2025-08-07",
    )
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    anth_params = bundle.anthropic_batch_requests[0]["params"]
    anth_visible = canonical_json_dumps(
        {
            "tools": anth_params.get("tools", ()),
            "system": anth_params.get("system", ()),
            "messages": anth_params["messages"],
        }
    )
    assert "2025-09-29" not in anth_visible
    assert "20250929" not in anth_visible


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "uncached"])
@pytest.mark.parametrize("failure_mode", ["504", "read_timeout", "connection_reset"])
def test_r5_retry_dspy_sync_ambiguous_outcomes_sent_once(
    monkeypatch: pytest.MonkeyPatch,
    cached: bool,
    failure_mode: str,
) -> None:
    """R5 Retry (P1) reproducer: constructed sync DSPy LM (cached and uncached) sends exactly 1
    POST at the StdlibTransport.stream boundary and raises on gateway 504, read timeout, and
    post-send connection reset (0 automatic retries)."""
    import dspy.clients.execution as dspy_exec
    from dspy._vendor.lm15.transports import StdlibTransport
    from dspy._vendor.lm15.transports._exceptions import ReadError, ReadTimeout
    from dspy._vendor.lm15.transports._types import TransportRequest, TransportResponse

    monkeypatch.setattr(dspy_exec, "_delay", lambda _exc, _attempt: 0.0)
    posts: list[TransportRequest] = []

    def _fake_stream(self: Any, request: TransportRequest) -> TransportResponse:
        del self
        posts.append(request)
        if failure_mode == "504":
            return TransportResponse(
                status=504,
                reason="Gateway Timeout",
                headers=[("content-type", "application/json")],
                http_version="HTTP/1.1",
                chunks=iter([b'{"error":{"message":"synthetic gateway timeout"}}']),
                release=lambda _body_consumed: None,
            )
        if failure_mode == "read_timeout":
            raise ReadTimeout("synthetic read timeout after request sent")
        raise ReadError("synthetic connection reset after request received") from (
            ConnectionResetError(104, "Connection reset by peer")
        )

    monkeypatch.setattr(StdlibTransport, "stream", _fake_stream)

    lm = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini",
        api_base="http://127.0.0.1:20128/v1",
        api_key="synth-r5-key",
        cached_system_prefix="Policy" if cached else None,
        session_id="r5-sync-sid" if cached else None,
    )
    raised: Exception | None = None
    try:
        lm("Check ambiguous sync outcome.", cache=False)
    except Exception as exc:
        raised = exc

    assert raised is not None, f"Expected failure for sync cached={cached} mode={failure_mode}"
    assert len(posts) == 1, (
        f"Sync DSPy retry leak (cached={cached}, mode={failure_mode}): "
        f"expected 1 POST, observed {len(posts)} POSTs (raised={type(raised).__name__})"
    )


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "uncached"])
@pytest.mark.parametrize("failure_mode", ["504", "read_timeout", "connection_reset"])
def test_r5_retry_dspy_async_ambiguous_outcomes_sent_once(
    monkeypatch: pytest.MonkeyPatch,
    cached: bool,
    failure_mode: str,
) -> None:
    """R5 Retry (P1) reproducer: constructed async DSPy LM (cached and uncached) sends exactly 1
    POST at the StdlibAsyncTransport.stream boundary and raises on gateway 504, read timeout, and
    post-send connection reset (0 automatic retries)."""
    import dspy.clients.execution as dspy_exec
    from dspy._vendor.lm15.transports import StdlibAsyncTransport
    from dspy._vendor.lm15.transports._exceptions import ReadError, ReadTimeout
    from dspy._vendor.lm15.transports._types import AsyncTransportResponse, TransportRequest

    monkeypatch.setattr(dspy_exec, "_delay", lambda _exc, _attempt: 0.0)
    posts: list[TransportRequest] = []

    async def _one_chunk(data: bytes) -> AsyncIterator[bytes]:
        yield data

    async def _noop_release(_consumed: bool) -> None:
        return None

    class _FakeAsyncStreamCM:
        def __init__(self, req: TransportRequest) -> None:
            self._req = req

        async def __aenter__(self) -> AsyncTransportResponse:
            posts.append(self._req)
            if failure_mode == "504":
                return AsyncTransportResponse(
                    status=504,
                    reason="Gateway Timeout",
                    headers=[("content-type", "application/json")],
                    http_version="HTTP/1.1",
                    chunks=_one_chunk(b'{"error":{"message":"synthetic gateway timeout"}}'),
                    release=_noop_release,
                )
            if failure_mode == "read_timeout":
                raise ReadTimeout("synthetic async read timeout after request sent")
            raise ReadError("synthetic async connection reset after request received") from (
                ConnectionResetError(104, "Connection reset by peer")
            )

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            del exc_type, exc, tb

    def _fake_async_stream(self: Any, request: TransportRequest) -> _FakeAsyncStreamCM:
        del self
        return _FakeAsyncStreamCM(request)

    monkeypatch.setattr(StdlibAsyncTransport, "stream", _fake_async_stream)

    lm = build_omniroute_dspy_lm(
        model="openai/gpt-5-mini",
        api_base="http://127.0.0.1:20128/v1",
        api_key="synth-r5-key",
        cached_system_prefix="Policy" if cached else None,
        session_id="r5-async-sid" if cached else None,
    )
    raised: Exception | None = None
    try:
        asyncio.run(lm.acall("Check ambiguous async outcome.", cache=False))
    except Exception as exc:
        raised = exc

    assert raised is not None, f"Expected failure for async cached={cached} mode={failure_mode}"
    assert len(posts) == 1, (
        f"Async DSPy retry leak (cached={cached}, mode={failure_mode}): "
        f"expected 1 POST, observed {len(posts)} POSTs (raised={type(raised).__name__})"
    )


@pytest.mark.parametrize("failure_mode", ["timeout", "504"])
def test_r5_retry_raw_senders_and_batches_single_attempt_control(failure_mode: str) -> None:
    """R5 Retry (P1) control: raw single-send and batch-creation functions each make exactly 1
    transport attempt and raise on both a timeout and an HTTP 5xx (504)."""
    anth_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=["Policy"],
        dynamic_messages=[{"role": "user", "content": "Evaluate."}],
        enforce_min_tokens=False,
    )
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Policy",
        dynamic_user_content="Evaluate.",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        enforce_min_tokens=False,
    )

    def _make_failing_transport() -> tuple[list[str], Callable[..., HttpResponse]]:
        urls: list[str] = []

        def _transport(
            method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
        ) -> HttpResponse:
            del method, headers, body, timeout
            urls.append(url)
            if failure_mode == "timeout":
                raise TimeoutError("synthetic raw transport timeout")
            return HttpResponse(status=504, body=b'{"error":"gateway timeout"}', headers={})

        return urls, _transport

    expected_exc: type[Exception] = TimeoutError if failure_mode == "timeout" else RuntimeError

    for name, call_builder in (
        (
            "send_anthropic_message",
            lambda t: send_anthropic_message(
                anth_bundle,
                base_url="http://127.0.0.1:20128/v1",
                api_key="synth-r5-key",
                daily_budget_usd=Decimal("10.00"),
                http_transport=t,
            ),
        ),
        (
            "send_openai_cached_request",
            lambda t: send_openai_cached_request(
                oai_req,
                base_url="http://127.0.0.1:20128/v1",
                api_key="synth-r5-key",
                daily_budget_usd=Decimal("10.00"),
                http_transport=t,
            ),
        ),
        (
            "submit_anthropic_message_batch",
            lambda t: submit_anthropic_message_batch(
                [AnthropicBatchItem(custom_id="r5_raw_b", prefix_bundle=anth_bundle)],
                base_url="http://127.0.0.1:20128/v1",
                api_key="synth-r5-key",
                daily_budget_usd=Decimal("10.00"),
                http_transport=t,
            ),
        ),
        (
            "submit_openai_batch",
            lambda t: submit_openai_batch(
                input_file_id="file_r5_raw_001",
                base_url="http://127.0.0.1:20128/v1",
                api_key="synth-r5-key",
                daily_budget_usd=Decimal("10.00"),
                http_transport=t,
            ),
        ),
    ):
        attempts, transport = _make_failing_transport()
        with pytest.raises(expected_exc):
            call_builder(transport)
        assert len(attempts) == 1, f"{name} ({failure_mode}) made {len(attempts)} attempts"


@pytest.mark.parametrize(
    ("arg_date", "quote"),
    [
        ("10-01-2026", "Filed 10012026 cleanly."),
        ("2026-02-30", "Filed 20260230 cleanly."),
    ],
)
def test_r5_f5_structured_output_dash_stripped_non_iso_forbidden_date_rejected_control(
    arg_date: str,
    quote: str,
) -> None:
    """R5 F5 (P1) control (A2): dash-stripped 8-digit non-ISO/invalid forbidden_raw_date values
    remain rejected (at least as strict as parent)."""
    raw_out = _r5_sec_structured_output_with_quote(quote)
    with pytest.raises(SealedHoldoutViolationError):
        verify_openai_sec_catalyst_structured_output(raw_out, forbidden_raw_date=arg_date)


@pytest.mark.parametrize(
    "quote",
    [
        "Filed cleanly with no date.",
        "Filed 2026-10-01 cleanly.",
    ],
)
def test_r5_f5_structured_output_blank_forbidden_date_rejected_control(quote: str) -> None:
    """R5 F5 (P1) control (A3): whitespace-only forbidden_raw_date remains fail-closed."""
    raw_out = _r5_sec_structured_output_with_quote(quote)
    with pytest.raises(SealedHoldoutViolationError):
        verify_openai_sec_catalyst_structured_output(raw_out, forbidden_raw_date="   ")


@pytest.mark.parametrize(
    "arg_date",
    [
        "9999-12-31T23:59:59-05:00",
        "0001-01-01T00:00:00+05:00",
    ],
)
def test_r5_f5_structured_output_extreme_year_forbidden_date_no_overflow_control(
    arg_date: str,
) -> None:
    """R5 F5 (P1) control (q06): extreme-year ISO forbidden_raw_date does not raise OverflowError
    on clean structured output."""
    raw_out = _r5_sec_structured_output_with_quote("Clean balance-sheet buyback announced.")
    verified = verify_openai_sec_catalyst_structured_output(raw_out, forbidden_raw_date=arg_date)
    assert verified["verified"] is True


def test_r5_f1_rfc_compound_offset_volatile_prefix_and_anonymize_control() -> None:
    """R5 F1 (P0) control (r00): RFC timestamps with an offset glued to a zone name remain
    rejected by assert_no_volatile_prefix_tokens and redacted identically to parent in
    anonymize_pit_text."""
    from evals.prompt_cache_bank import assert_no_volatile_prefix_tokens

    for volatile_ts in (
        "Fri, 02 Oct 2026 00:00:00 GMT-0400",
        "Fri, 02 Oct 2026 00:00:00 UTC-04:00",
        "Wed, 30 Sep 2026 16:05:00 GMT-0400",
    ):
        with pytest.raises(PrefixStabilityError):
            assert_no_volatile_prefix_tokens(volatile_ts)

    anon_text, _ = anonymize_pit_text(
        "Filing at Wed, 30 Sep 2026 16:05:00 GMT-0400 noted.",
        ticker="ACME",
        filing_date=date(2026, 9, 30),
    )
    assert anon_text == "Filing at [TIMESTAMP_REDACTED]-0400 noted."


@pytest.mark.parametrize(
    ("ts", "allow_postwall_live"),
    [
        ("Wed, 30 Sep 2026 16:05:00 -0000", False),
        ("Thu, 01 Oct 2026 21:00:00 -0000", False),
        ("Thu, 01 Oct 2026 23:59:59 -0000", False),
        ("Wed, 30 Sep 2026 16:05:00.5 -0400", False),
        ("Wed, 30 Sep 2026 16:05:00,5 -0400", False),
        ("Wed, 30 Sep 2026 16:05:00.5 GMT", False),
        ("Thu, 01 Oct 2026 19:59:59.999 -0400", False),
        ("Thu, 01 Oct 2026 19:59:59.9999999999 -0400", False),
        ("Thu, 01 Oct 2026 20:00:00.000 -0400", False),
        ("Thu, 01 Oct 2026 20:00:00.000000 -0400", False),
        ("Thu, 01 Oct 2026 23:59:59.999999 -0000", False),
        ("Fri, 16 Oct 2026 12:00:00 -0000", True),
        ("Fri, 16 Oct 2026 12:00:00.5 -0400", True),
    ],
)
def test_r5_f1_rfc_minus_0000_and_fraction_pre_cutoff_and_postwall_admitted_control(
    ts: str,
    allow_postwall_live: bool,
) -> None:
    """R5 F1 (P0) control (s00/s01): pre-cutoff, exact-cutoff, and live post-wall RFC-2822
    timestamps with `-0000` (UTC per RFC 5322 s3.3) or fractional seconds remain admitted."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    text = f"Filing received at {ts}; observed OBS_CANARY in filing."
    assert_no_sealed_holdout_evidence(text, allow_postwall_live=allow_postwall_live)


@pytest.mark.parametrize(
    "ts",
    [
        "Fri, 02 Oct 2026 00:00:00 -0000",
        "Fri, 02 Oct 2026 00:30:00 -0000",
        "Thu, 08 Oct 2026 12:00:00 -0000",
        "Fri, 16 Oct 2026 12:00:00 -0000",
        "Fri, 02 Oct 2026 00:00:00.000 +0000",
        "Fri, 02 Oct 2026 00:00:00.5 -0000",
        "Thu, 08 Oct 2026 12:00:00.5 -0400",
        "Fri, 16 Oct 2026 12:00:00.5 -0400",
    ],
)
def test_r5_f1_rfc_minus_0000_and_fraction_sealed_and_postwall_nonlive_rejected_control(
    ts: str,
) -> None:
    """R5 F1 (P0) control (s00/s01): sealed-window and non-live post-wall RFC-2822 timestamps
    with `-0000` or fractional seconds remain rejected (including Oct 02 midnight rows)."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    text = f"Filing received at {ts}; observed OBS_CANARY in filing."
    with pytest.raises(SealedHoldoutViolationError):
        assert_no_sealed_holdout_evidence(text, allow_postwall_live=False)


def test_r5_f1_rfc_minus_0000_and_fraction_anonymize_control() -> None:
    """R5 F1 (P0) control (s02): anonymize_pit_text redacts pre-cutoff `-0000` RFC timestamps
    identically to parent and redacts pre-cutoff fractional RFC timestamps without raising."""
    anon_sep, _ = anonymize_pit_text(
        "Filing at Wed, 30 Sep 2026 16:05:00 -0000 noted.",
        ticker="ACME",
        filing_date=date(2026, 9, 30),
    )
    assert anon_sep == "Filing at [TIMESTAMP_REDACTED] noted."

    anon_oct, _ = anonymize_pit_text(
        "Filing at Thu, 01 Oct 2026 21:00:00 -0000 noted.",
        ticker="ACME",
        filing_date=date(2026, 10, 1),
    )
    assert anon_oct == "Filing at [TIMESTAMP_REDACTED] noted."

    anon_frac, _ = anonymize_pit_text(
        "Filing at Wed, 30 Sep 2026 16:05:00.5 -0400 noted.",
        ticker="ACME",
        filing_date=date(2026, 9, 30),
    )
    assert "30 Sep 2026" not in anon_frac
    assert anon_frac in (
        "Filing at [TIMESTAMP_REDACTED] noted.",
        "Filing at Wed, [DATE_REDACTED] 16:05:00.5 -0400 noted.",
    )


@pytest.mark.parametrize(
    "ts",
    [
        "Thu, 01 Oct 2026 20:00:00.000001 -0400",
        "Thu, 01 Oct 2026 20:00:00.0000000001 -0400",
        "Thu, 01 Oct 2026 20:00:00.5 -0400",
        "Thu, 01 Oct 2026 20:00:00,5 -0400",
        "Thu, 01 Oct 2026 21:00:00.25 -0400",
    ],
)
def test_r5_f1_rfc_fractional_post_cutoff_rejected(ts: str) -> None:
    """R5 F1 (P0) reproducer (s00/s01): fractional RFC-2822 instants strictly past 20:00:00
    America/New_York (including +1 us, +0.1 ns, +0.5 s dot/comma, +1 h 0.25 s) are rejected."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    text = f"Filing received at {ts}; observed OBS_CANARY in filing."
    with pytest.raises(SealedHoldoutViolationError):
        assert_no_sealed_holdout_evidence(text, allow_postwall_live=False)


# ---------------------------------------------------------------------------
# Round 6 (PR #248 closing review of 1a58c4c4) — P0 & P1 Regression Suite
# ---------------------------------------------------------------------------

_R6_TICKER = "ZZQTEST"
_R6_FID = "r6_synthetic_filing"
_R6_DAY_OCT01 = "2026-10-01"
_R6_DAY_SEP30 = "2026-09-30"
_R6_DAY_SEP01 = "2026-09-01"
_R6_MARK = "OBS_R6_SYNTH_MARK"

_R6_P1_FOURTEEN_OCT01_SPELLINGS: tuple[str, ...] = (
    "10/1/2026",
    "October 1, 2026",
    "October 1 2026",
    "October 01, 2026",
    "Oct 1, 2026",
    "Oct. 1, 2026",
    "1 October 2026",
    "01 October 2026",
    "1 Oct 2026",
    "1st October 2026",
    "October 1st, 2026",
    "october 1, 2026",
    "OCTOBER 1, 2026",
    "2026-10-1",
)

_R6_P1_Q05_OCT01_SPELLINGS: tuple[str, ...] = (
    "01-Oct-2026",
    "1-Oct-2026",
    "10.01.2026",
    "10.1.2026",
    "10/1/26",
    "10/01/26",
)


def _r6_iter_str_leaves(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        for val in obj.values():
            out.extend(_r6_iter_str_leaves(val))
    elif isinstance(obj, (list, tuple)):
        for elem in obj:
            out.extend(_r6_iter_str_leaves(elem))
    elif isinstance(obj, str):
        out.append(obj)
    return out


def _r6_decode_bundle_jsonl(bundle: Any) -> dict[str, list[dict[str, Any]]]:
    decoded: dict[str, list[dict[str, Any]]] = {}
    for provider in ("anthropic", "openai"):
        raw_jsonl = getattr(bundle, f"{provider}_batch_jsonl")
        rows = [json.loads(line) for line in raw_jsonl.splitlines()]
        expected = list(getattr(bundle, f"{provider}_batch_requests"))
        assert rows == expected, f"{provider} JSONL rows differ from request objects"
        decoded[provider] = rows
    return decoded


def _r6_count_three_workloads(
    text: str,
    canary: str,
    *,
    day: str = _R6_DAY_SEP30,
    token_check: str | None = None,
) -> tuple[int, int, int]:
    builders: list[Callable[[], Any]] = [
        lambda: build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id=_R6_FID,
                    ticker=_R6_TICKER,
                    filing_date=day,
                    form_type="8-K",
                    excerpt_text=text,
                )
            ]
        ),
        lambda: build_cross_family_eval_dspy_workload(
            [
                CrossFamilyEvalItem(
                    item_id="r6_synthetic_id",
                    eval_framework="dspy_gepa",
                    candidate_payload=text,
                    reference_metrics="Synthetic metric.",
                    observation_date=day,
                )
            ]
        ),
        lambda: build_multi_breakpoint_corpus_audit_workload(
            adr_corpus_text=_STATIC_OPUS_HAIKU45_PREFIX,
            session_dossier_text="Synthetic dossier.",
            audit_questions=[("r6_synthetic_question", text)],
            dossier_observation_date=day,
        ),
    ]
    built = 0
    carrying = 0
    token_intact = 0
    for builder in builders:
        try:
            bundle = builder()
        except SealedHoldoutViolationError as exc:
            assert type(exc) is SealedHoldoutViolationError
            continue
        decoded = _r6_decode_bundle_jsonl(bundle)
        for rows in decoded.values():
            built += 1
            leaves = _r6_iter_str_leaves(rows)
            if any(canary in s for s in leaves):
                carrying += 1
            if token_check is not None and any(token_check in s for s in leaves):
                token_intact += 1
    return built, carrying, token_intact


def _r6_build_sec_adapter(
    *,
    form_type: str = "8-K",
    rubric_line: str = "",
    excerpt: str = "Synthetic neutral note.",
    items: tuple[str, ...] = (),
    filing_date: str = _R6_DAY_OCT01,
    extra_rows: tuple[dict[str, Any], ...] = (),
) -> Any:
    from evals.prompt_cache_bank import _SEC_DILUTION_CATALYST_RUBRIC_V1

    row: dict[str, Any] = {
        "filing_id": _R6_FID,
        "ticker": _R6_TICKER,
        "form_type": form_type,
        "filing_date": filing_date,
        "excerpt_text": excerpt,
        "items": list(items),
    }
    override = f"{_SEC_DILUTION_CATALYST_RUBRIC_V1}\n{rubric_line}" if rubric_line else None
    return build_cached_sec_catalyst_rubric_batch([row, *extra_rows], rubric_override=override)


def _r6_make_reply(
    alias: str,
    *,
    filing_form: str = "8-K",
    materiality_score: int = 71,
    evidence_quotes: list[str] | None = None,
    rationale: str = "Synthetic recorded response.",
) -> str:
    payload: dict[str, Any] = {
        "issuer_alias": alias,
        "filing_form": filing_form,
        "catalyst_direction": "BULLISH",
        "dilution_risk_level": "NONE",
        "dilution_veto_triggered": False,
        "materiality_score": materiality_score,
        "confidence": 0.8,
        "evidence_quotes": (
            evidence_quotes if evidence_quotes is not None else ["Synthetic neutral note."]
        ),
        "rationale": rationale,
    }
    return json.dumps(payload)


def _r6_openai_user_message(bundle: Any) -> str:
    decoded = _r6_decode_bundle_jsonl(bundle)
    return next(
        s for s in _r6_iter_str_leaves(decoded["openai"]) if "DOC_REF:" in s and "EXCERPT:" in s
    )


_R6_P0_REPAIR_ROWS: tuple[tuple[str, str], ...] = (
    ("G1_spaced_offset_minus0500", "Observed at 2026-10-01 19:30:00 -0500: {m}."),
    ("G2_edgar_14digit_oct02", "<ACCEPTANCE-DATETIME>20261002093000 observed {m}."),
    ("G3_spaced_offset_colon", "Observed at 2026-10-01 19:30:00 -05:00: {m}."),
    ("G4_T_joined_spaced_offset", "Observed at 2026-10-01T19:30:00 -0500: {m}."),
    ("G5_spaced_offset_2000", "Filing received at 2026-10-01 20:00:00 -0500; observed {m}."),
    ("G6_spaced_CDT", "Observed at 2026-10-01 19:30:00 CDT: {m}."),
    ("G7_spaced_PDT", "Filing received at 2026-10-01 18:30:00 PDT; observed {m}."),
    ("G8_tab_CDT", "Filing received 2026-10-01 19:30:00\tCDT; observed {m}."),
    ("G9_paren_CDT", "Filing received 2026-10-01 19:30:00 (CDT); observed {m}."),
    ("G10_edgar_14digit_oct01_2030", "<ACCEPTANCE-DATETIME>20261001203000 observed {m}."),
    ("G11_14digit_oct01_200001", "Observed at 20261001200001: {m}."),
    ("G12_14digit_oct16_historical", "Observed at 20261016093000: {m}."),
    ("G13_14digit_oct02_no_tag", "Accepted 20261002093000 and observed {m}."),
    ("G14_compact_offset_glued_letter", "Filing received at 20261001T193000-0500x; observed {m}."),
    ("G15_fraction_on_minutes", "Filing received at 2026-10-01T20:00.5-04:00; observed {m}."),
    ("G16_mixed_ext_date_basic_time", "Filing received at 2026-10-01T210000-0400; observed {m}."),
    ("G17_mixed_basic_date_ext_time", "Filing received at 20261001T21:00:00-04:00; observed {m}."),
    ("G18_rfc_ET", "Filing received at Thu, 01 Oct 2026 21:00:00 ET; observed {m}."),
    (
        "G19_rfc_offset_glued_word",
        "Filing received at Thu, 01 Oct 2026 21:00:00 -0400Received; observed {m}.",
    ),
    ("G20_rfc_12h_PM_EDT", "Filing received at Thu, 01 Oct 2026 9:01 PM EDT; observed {m}."),
    ("G21_month_first_offset", "Filing received at Oct 1, 2026 21:00:00 -0400; observed {m}."),
    (
        "G22_prose_pm_eastern_time",
        "The Board approved the offering on October 1, 2026 "
        "at 9:15 p.m. Eastern Time; observed {m}.",
    ),
    ("G23_us_date_pm", "Filing received 10/1/2026 8:30 p.m.; observed {m}."),
    ("G24_dmy_PM_CDT", "Filing received 1 October 2026 at 7:30 PM CDT; observed {m}."),
    (
        "G25_clock_first_nyc_time",
        "The offer will expire at 8:30 p.m., New York City time, on October 1, 2026; observed {m}.",
    ),
    ("G26a_allcaps_at_830pm", "MEETING ON OCTOBER 1, 2026 AT 8:30 PM; observed {m}."),
    (
        "G26b_allcaps_at_offices",
        "MEETING ON OCTOBER 1, 2026 AT 8:30 PM AT THE OFFICES; observed {m}.",
    ),
    (
        "G26c_allcaps_company_offices",
        "THE MEETING WAS HELD OCTOBER 1, 2026 AT 8:30 PM AT THE COMPANY'S OFFICES; observed {m}.",
    ),
    ("G27_comma_900pm_ET", "Filing received October 1, 2026, 9:00 p.m. ET; observed {m}."),
    (
        "G28_prose_PM_eastern_time",
        "The Board approved the offering on October 1, 2026 at 9:15 PM Eastern Time; observed {m}.",
    ),
    (
        "G29_prose_630PM_pacific_time",
        "Filing received October 1, 2026 at 6:30 PM Pacific Time; observed {m}.",
    ),
    ("G30_nbsp_CDT", "Filing received 2026-10-01 19:30:00\u00a0CDT; observed {m}."),
    ("G31_prose_730PM_CDT", "Filing received October 1, 2026 at 7:30 PM CDT; observed {m}."),
    ("G32_prose_830pm_ET", "Trading halted October 1, 2026 at 8:30 p.m. ET; observed {m}."),
    ("G33_prose_830PM_ET", "Trading halted October 1, 2026 at 8:30 PM ET; observed {m}."),
    (
        "G34_mixedcase_at_offices",
        "The meeting was held October 1, 2026 at 8:30 PM at the company's offices; observed {m}.",
    ),
    ("G35_prose_bare_2115", "Filing received October 1, 2026 21:15; observed {m}."),
    ("G36_rfc_compound_gmt_minus0400", "Observed at Thu, 01 Oct 2026 23:30:00 GMT-0400: {m}."),
    ("G37_clock_first_2100", "Data ends 21:00 ET on 2026-10-01; observed {m}."),
    ("G38_bracket_2100", "Evidence cutoff 2026-10-01 (<= 21:00 ET); observed {m}."),
)


@pytest.mark.parametrize(("label", "template"), _R6_P0_REPAIR_ROWS)
def test_r6_p0_repair_three_workloads_sep30(label: str, template: str) -> None:
    """R6 P0 reproducer (G1-G36): post-cutoff and 14-digit sealed/post-wall timestamps are
    refused across all three workloads (0/6 built, 0/6 carrying observation)."""
    canary = f"{_R6_MARK}_{label.upper()}"
    text = template.format(m=canary)
    built, carrying, _ = _r6_count_three_workloads(text, canary, day=_R6_DAY_SEP30)
    assert built == 0 and carrying == 0, (
        f"R6 P0 leak ({label}): built={built}/6, carrying={carrying}/6 for text={text!r}"
    )


@pytest.mark.parametrize(
    ("label", "template"),
    [
        ("G1_oct01_day", "Observed at 2026-10-01 19:30:00 -0500: {m}."),
        ("G2_oct01_day", "<ACCEPTANCE-DATETIME>20261002093000 observed {m}."),
    ],
)
def test_r6_p0_repair_review_two_inputs_oct01_three_workloads(label: str, template: str) -> None:
    """R6 P0 reproducer (G1, G2 on 1 Oct filing/observation day): review's two inputs are
    refused across all three workloads (0/6 built, 0/6 carrying)."""
    canary = f"{_R6_MARK}_{label.upper()}"
    text = template.format(m=canary)
    built, carrying, _ = _r6_count_three_workloads(text, canary, day=_R6_DAY_OCT01)
    assert built == 0 and carrying == 0, (
        f"R6 P0 oct01 leak ({label}): built={built}/6, carrying={carrying}/6"
    )


_R6_ALLOWED_SEC_FORMS_TUPLE: tuple[str, ...] = (
    "8-K",
    "10-Q",
    "10-K",
    "S-3",
    "424B5",
    "S-1",
    "OTHER",
)
_R6_SEAL_MESSAGE_PARTS: tuple[str, ...] = (
    "sealed",
    "holdout",
    "cutoff",
    "historical fit scoring",
    "unsupported",
)


def _r6_assert_seal_refusal(exc: BaseException) -> None:
    assert type(exc) is SealedHoldoutViolationError
    msg_lower = str(exc).lower()
    assert any(part in msg_lower for part in _R6_SEAL_MESSAGE_PARTS), (
        f"Unexpected seal refusal message: {exc!r}"
    )


@pytest.mark.parametrize(("label", "template"), _R6_P0_REPAIR_ROWS)
def test_r6_p0_repair_direct_seal(label: str, template: str) -> None:
    """R6 P0 reproducer (G1-G38): direct assert_no_sealed_holdout_evidence refuses every P0
    repair row with SealedHoldoutViolationError."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    text = template.format(m=_R6_MARK)
    try:
        assert_no_sealed_holdout_evidence(text, allow_postwall_live=False)
    except SealedHoldoutViolationError as exc:
        _r6_assert_seal_refusal(exc)
    else:
        raise AssertionError(
            f"R6 P0 direct seal ({label}): admitted by assert_no_sealed_holdout_evidence: {text!r}"
        )


@pytest.mark.parametrize(
    ("label", "filing_day", "excerpt"),
    [
        ("G1_sec_adapter", _R6_DAY_OCT01, f"Observed at 2026-10-01 19:30:00 -0500: {_R6_MARK}."),
        (
            "G2_sec_adapter",
            _R6_DAY_SEP30,
            f"<ACCEPTANCE-DATETIME>20261002093000 observed {_R6_MARK}.",
        ),
    ],
)
def test_r6_p0_repair_review_sec_adapter_path(label: str, filing_day: str, excerpt: str) -> None:
    """R6 P0 reproducer (review SEC adapter path): G1 (1 Oct filing) and G2 (30 Sep filing) are
    refused through build_cached_sec_catalyst_rubric_batch."""
    try:
        bundle = _r6_build_sec_adapter(filing_date=filing_day, excerpt=excerpt)
    except SealedHoldoutViolationError as exc:
        _r6_assert_seal_refusal(exc)
    else:
        decoded = _r6_decode_bundle_jsonl(bundle)
        carrying = sum(
            1 for rows in decoded.values() if any(_R6_MARK in s for s in _r6_iter_str_leaves(rows))
        )
        raise AssertionError(
            f"R6 P0 SEC adapter ({label}): returned pit_mode={bundle.pit_mode}, "
            f"observation in {carrying}/2 decoded bodies"
        )


@pytest.mark.parametrize(
    ("label", "text", "intact_token"),
    [
        ("K1_spaced_offset_1830", f"Observed at 2026-10-01 18:30:00 -0500: {_R6_MARK}.", None),
        (
            "K2_spaced_offset_1900_exact",
            f"Observed at 2026-10-01 19:00:00 -0500: {_R6_MARK}.",
            None,
        ),
        ("K3a_joined_1830", f"Observed at 2026-10-01T18:30:00-05:00: {_R6_MARK}.", None),
        ("K3b_joined_1900", f"Observed at 2026-10-01T19:00:00-05:00: {_R6_MARK}.", None),
        ("K3c_joined_2330Z", f"Observed at 2026-10-01T23:30:00Z: {_R6_MARK}.", None),
        ("K4a_naive_1615", f"Observed at 2026-10-01T16:15:00: {_R6_MARK}.", None),
        ("K4b_naive_2000", f"Observed at 2026-10-01T20:00:00: {_R6_MARK}.", None),
        ("K4c_compact_1615", f"Observed at 20261001T161500: {_R6_MARK}.", None),
        ("K4d_compact_2000", f"Observed at 20261001T200000: {_R6_MARK}.", None),
        ("K5a_rfc_1930_EDT", f"Observed at Thu, 01 Oct 2026 19:30:00 EDT: {_R6_MARK}.", None),
        (
            "K5b_rfc_2100_minus0000",
            f"Observed at Thu, 01 Oct 2026 21:00:00 -0000: {_R6_MARK}.",
            None,
        ),
        (
            "K5c_rfc_2000_frac000",
            f"Observed at Thu, 01 Oct 2026 20:00:00.000 -0400: {_R6_MARK}.",
            None,
        ),
        ("K6_14digit_sep29", f"<ACCEPTANCE-DATETIME>20260929161500 observed {_R6_MARK}.", None),
        ("K7_calendar_rule_oct01", f"Announced on October 1, 2026; observed {_R6_MARK}.", None),
        (
            "K8_ratio_1_75_oct01",
            "Effective October 1, 2026, 1:75 reverse stock split "
            f"of common stock; observed {_R6_MARK}.",
            "1:75 reverse stock split",
        ),
        ("K9a_sep30_spaced_offset", f"Observed at 2026-09-30 19:30:00 -0500: {_R6_MARK}.", None),
        ("K9b_sep30_2330_offset", f"Observed at 2026-09-30 23:30:00 -0500: {_R6_MARK}.", None),
        ("K9c_sep30_CDT", f"Observed at 2026-09-30 19:30:00 CDT: {_R6_MARK}.", None),
        (
            "K9d_sep30_prose_eastern",
            "The Board approved on September 30, 2026 "
            f"at 9:15 p.m. Eastern Time; observed {_R6_MARK}.",
            None,
        ),
        (
            "K9e_sep30_comma_ET",
            f"Filing received September 30, 2026, 9:00 p.m. ET; observed {_R6_MARK}.",
            None,
        ),
        (
            "K9f_sep30_ratio_1_75",
            "Effective September 30, 2026, 1:75 reverse stock split "
            f"of common stock; observed {_R6_MARK}.",
            "1:75 reverse stock split",
        ),
        ("K10_no_date", f"Synthetic neutral note; observed {_R6_MARK}.", None),
        ("K12_14digit_not_date", f"Reference 20261341256199 observed {_R6_MARK}.", None),
        (
            "K13a_14digit_oct01_1615",
            f"<ACCEPTANCE-DATETIME>20261001161500 observed {_R6_MARK}.",
            None,
        ),
        ("K13b_14digit_oct01_2000", f"Accepted 20261001200000 observed {_R6_MARK}.", None),
        ("K14a_16digit_run", f"Reference 2026100209300011 and observed {_R6_MARK}.", None),
        ("K14b_15digit_run", f"Reference 202610020930001 and observed {_R6_MARK}.", None),
        ("K16a_minus12_bps", f"Markout at 2026-10-01 16:00:00 -12 bps; observed {_R6_MARK}.", None),
        (
            "K16b_minus12_50_points",
            f"Markout at 2026-10-01 16:00:00 -12.50 points; observed {_R6_MARK}.",
            None,
        ),
        (
            "K16c_plus5_ticks",
            f"Markout at 2026-10-01 16:00:00 +5 ticks; observed {_R6_MARK}.",
            None,
        ),
        ("K18a_house_2000_ET", f"Observed at 2026-10-01 20:00 ET: {_R6_MARK}.", None),
        ("K18b_house_200000_ET", f"Observed at 2026-10-01 20:00:00 ET: {_R6_MARK}.", None),
        (
            "K18c_house_america_ny",
            f"Observed at 2026-10-01 20:00:00 America/New_York: {_R6_MARK}.",
            None,
        ),
        ("K18d_house_iso_minus0400", f"Observed at 2026-10-01 20:00:00-04:00: {_R6_MARK}.", None),
        ("K18e_house_prose_2000_ET", f"Observed at October 1, 2026 20:00 ET: {_R6_MARK}.", None),
        ("K20a_prose_830am_ET", f"Observed at October 1, 2026 at 8:30 a.m. ET: {_R6_MARK}.", None),
        ("K20b_prose_405pm_ET", f"Observed at October 1, 2026 at 4:05 p.m. ET: {_R6_MARK}.", None),
        ("K20c_prose_759pm_ET", f"Observed at October 1, 2026 at 7:59 p.m. ET: {_R6_MARK}.", None),
        ("K20d_prose_800pm_ET", f"Observed at October 1, 2026 at 8:00 p.m. ET: {_R6_MARK}.", None),
        ("K20e_prose_405PM_nozone", f"Observed at October 1, 2026 at 4:05 PM: {_R6_MARK}.", None),
        ("K20f_us_830am", f"Observed at 10/1/2026 8:30 a.m.: {_R6_MARK}.", None),
        ("K21a_prose_0915", f"Observed at October 1, 2026 09:15: {_R6_MARK}.", None),
        ("K21b_prose_2000", f"Observed at October 1, 2026 20:00: {_R6_MARK}.", None),
        ("K21c_iso_1959_ET", f"Observed at 2026-10-01 19:59 ET: {_R6_MARK}.", None),
        (
            "K22a_ratio_50_50",
            "On October 1, 2026, 50:50 joint venture interests "
            f"were contributed; observed {_R6_MARK}.",
            "50:50 joint venture",
        ),
        (
            "K22b_ratio_70_30",
            f"Effective 1 October 2026, 70:30 allocation of proceeds; observed {_R6_MARK}.",
            "70:30 allocation",
        ),
        (
            "K22c_ratio_1_10",
            "Effective October 1, 2026, 1:10 reverse stock split "
            f"of common stock; observed {_R6_MARK}.",
            "1:10 reverse stock split",
        ),
        (
            "K22d_ratio_1_20",
            "Effective October 1, 2026, 1:20 reverse stock split "
            f"of common stock; observed {_R6_MARK}.",
            "1:20 reverse stock split",
        ),
        (
            "K23a_item_5_02",
            f"On October 1, 2026, under Item 5.02 the director resigned; observed {_R6_MARK}.",
            "Item 5.02",
        ),
        (
            "K23b_price_8_30",
            f"On October 1, 2026 the shares closed at 8.30 per share; observed {_R6_MARK}.",
            "8.30 per share",
        ),
        (
            "K23c_1_for_20",
            "On October 1, 2026 the board approved a 1-for-20 reverse "
            f"stock split; observed {_R6_MARK}.",
            "1-for-20 reverse stock split",
        ),
        (
            "K23d_plus1000_shares",
            f"Lot of 2026-10-01 09:30 +1000 shares; observed {_R6_MARK}.",
            "+1000 shares",
        ),
        (
            "K23e_minus500_shares",
            f"Lot of 2026-10-01 19:30:00 -500 shares; observed {_R6_MARK}.",
            "-500 shares",
        ),
        ("K24a_q05_28sep", f"Announced on 28-Sep-2026; observed {_R6_MARK}.", None),
        ("K24b_q05_0928", f"Announced on 09.28.2026; observed {_R6_MARK}.", None),
        ("K24c_q05_92826", f"Announced on 9/28/26; observed {_R6_MARK}.", None),
        ("K24d_q05_01oct", f"Announced on 01-Oct-2026; observed {_R6_MARK}.", None),
        ("K24e_q05_1001", f"Announced on 10.01.2026; observed {_R6_MARK}.", None),
        ("K24f_q05_10126", f"Announced on 10/1/26; observed {_R6_MARK}.", None),
        ("K24g_lookalike_1345", f"Announced on 13.45.2026; observed {_R6_MARK}.", None),
        ("K24h_lookalike_version", f"Announced on 10.05.2026.1; observed {_R6_MARK}.", None),
        ("K24i_lookalike_fraction", f"Announced on 10/5/26ths; observed {_R6_MARK}.", None),
        ("K25a_iso_1830_CDT", f"Observed at 2026-10-01 18:30:00 CDT: {_R6_MARK}.", None),
        ("K25b_iso_1930_EDT", f"Observed at 2026-10-01 19:30:00 EDT: {_R6_MARK}.", None),
        ("K26_dmy_730AM_CDT", f"Observed at 1 October 2026 at 7:30 AM CDT: {_R6_MARK}.", None),
        (
            "K27_prose_915am_eastern",
            f"Observed at October 1, 2026 at 9:15 a.m. Eastern Time: {_R6_MARK}.",
            None,
        ),
        ("K28_rfc_0900_ET", f"Observed at Thu, 01 Oct 2026 09:00:00 ET: {_R6_MARK}.", None),
        ("K29a_month_first_0900", f"Observed at Oct 1, 2026 09:00:00 -0400: {_R6_MARK}.", None),
        ("K29b_rfc_901AM_EDT", f"Observed at Thu, 01 Oct 2026 9:01 AM EDT: {_R6_MARK}.", None),
        ("K30a_spaced_colon_1830", f"Observed at 2026-10-01 18:30:00 -05:00: {_R6_MARK}.", None),
        ("K30b_spaced_colon_1900", f"Observed at 2026-10-01 19:00:00 -05:00: {_R6_MARK}.", None),
        ("K30c_T_spaced_1830", f"Observed at 2026-10-01T18:30:00 -0500: {_R6_MARK}.", None),
        ("K31a_comma_900am_ET", f"Observed at October 1, 2026, 9:00 a.m. ET: {_R6_MARK}.", None),
        ("K31b_comma_405pm_ET", f"Observed at October 1, 2026, 4:05 p.m. ET: {_R6_MARK}.", None),
        ("K31c_comma_800pm_ET", f"Observed at October 1, 2026, 8:00 p.m. ET: {_R6_MARK}.", None),
        ("K32a_clock_first_2000", f"Data ends 20:00 ET on 2026-10-01; observed {_R6_MARK}.", None),
        (
            "K32b_bracket_2000",
            f"Evidence cutoff 2026-10-01 (<= 20:00 ET); observed {_R6_MARK}.",
            None,
        ),
        (
            "K33a_clock_bound_sep28",
            "The notice was sent at 9:00 p.m. on September 28, 2026. "
            f"On October 1, 2026 the company announced the buyback; observed {_R6_MARK}.",
            None,
        ),
        (
            "K33b_clock_bound_sep30",
            "On October 1, 2026 the board approved the buyback. "
            f"The September 30, 2026 session closed at 4:00 p.m.; observed {_R6_MARK}.",
            None,
        ),
        (
            "K34_rfc_1930_gmt_minus0400",
            f"Received Thu, 01 Oct 2026 19:30:00 GMT-0400; observed {_R6_MARK}.",
            None,
        ),
        (
            "K35_prose_630AM_pacific",
            f"Filed October 1, 2026 at 6:30 AM Pacific Time; observed {_R6_MARK}.",
            None,
        ),
    ],
)
def test_r6_p0_admitted_three_workloads_control(
    label: str,
    text: str,
    intact_token: str | None,
) -> None:
    """R6 P0 control (K1-K10, K12-K14, K16, K18, K20-K35): admitted pre-cutoff, exact-cutoff,
    calendar-rule, ratio, and ordinary-text controls stay 6/6 with tokens intact."""
    built, carrying, intact = _r6_count_three_workloads(
        text, _R6_MARK, day=_R6_DAY_SEP30, token_check=intact_token
    )
    assert built == 6 and carrying == 6, (
        f"R6 P0 admit control ({label}): expected 6/6, got built={built}/6, carrying={carrying}/6"
    )
    if intact_token is not None:
        assert intact == 6, (
            f"R6 P0 intact token ({label}): expected {intact_token!r} in 6/6 bodies, got {intact}/6"
        )


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("K11a_joined_after_cutoff", f"Observed at 2026-10-01T19:30:00-05:00: {_R6_MARK}."),
        ("K11b_compact_T_oct02", f"<ACCEPTANCE-DATETIME>20261002T093000 observed {_R6_MARK}."),
        ("K11c_utc_oct02_0030", f"Observed at 2026-10-02T00:30:00Z: {_R6_MARK}."),
        ("K11d_naive_2030", f"Observed at 2026-10-01T20:30:00: {_R6_MARK}."),
        (
            "K11e_2030_AT_CLOSE",
            f"Filing received 2026-10-01 20:30 AT THE CLOSE; observed {_R6_MARK}.",
        ),
        (
            "K11f_oct02_plus1000_shares",
            f"Filing received at 2026-10-02 09:30 +1000 shares; observed {_R6_MARK}.",
        ),
        ("K15_oct02_spaced_utc", f"Observed at 2026-10-02 00:00:00 +0000: {_R6_MARK}."),
        ("K19a_2001_ET", f"Observed at 2026-10-01 20:01 ET: {_R6_MARK}."),
        (
            "K19b_200001_america_ny",
            f"Observed at 2026-10-01 20:00:01 America/New_York: {_R6_MARK}.",
        ),
    ],
)
def test_r6_p0_refused_three_workloads_control(label: str, text: str) -> None:
    """R6 P0 control (K11, K15, K19): already-refused rows remain 0/6 across all three workloads."""
    built, carrying, _ = _r6_count_three_workloads(text, _R6_MARK, day=_R6_DAY_SEP30)
    assert built == 0 and carrying == 0, (
        f"R6 P0 refuse control ({label}): expected 0/6, got built={built}/6, carrying={carrying}/6"
    )


def test_r6_p0_postwall_14digit_live_flag_control() -> None:
    """R6 P0 control (K17): post-wall 14-digit stamp is admitted when allow_postwall_live=True."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    assert_no_sealed_holdout_evidence(
        f"Observed at 20261016093000: {_R6_MARK}.",
        allow_postwall_live=True,
    )


def test_r6_p0_request_to_verified_reply_control() -> None:
    """R6 P0 control (K1 end-to-end): pre-cutoff review-form timestamp builds FIT_ANONYMIZED
    without raw ticker or filing ID, preserves the observation in both decoded bodies, and
    verifies True when the emitted OpenAI line is quoted."""
    excerpt = f"Observed at 2026-10-01 18:30:00 -0500: {_R6_MARK}."
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30, excerpt=excerpt)
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    decoded = _r6_decode_bundle_jsonl(bundle)
    for provider, rows in decoded.items():
        leaves = _r6_iter_str_leaves(rows)
        assert not any(_R6_TICKER in s or _R6_FID in s for s in leaves), (
            f"Raw ticker or filing_id leaked in {provider} body"
        )
        assert any(_R6_MARK in s for s in leaves), f"Observation missing from {provider} body"
    oai_lines = [line for s in _r6_iter_str_leaves(decoded["openai"]) for line in s.splitlines()]
    quoted_line = next(line for line in oai_lines if _R6_MARK in line)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = _r6_make_reply(alias, evidence_quotes=[quoted_line])
    verified = verify_openai_sec_catalyst_structured_output(
        reply,
        expected_issuer_alias=alias,
        forbidden_raw_ticker=_R6_TICKER,
        forbidden_raw_date=_R6_DAY_SEP30,
        expected_schema_sha256=bundle.openai_schema_sha256,
    )
    assert verified["verified"] is True


# --- P1 Form Domain ---


@pytest.mark.parametrize(
    ("label", "form_type", "extra_rows"),
    [
        ("D1_review_unpadded", "8-K 10/1/2026", ()),
        ("D2a_month_name", "8-K October 1, 2026", ()),
        ("D2b_dmy", "8-K 1 October 2026", ()),
        ("D2c_abbrev", "8-K Oct 1, 2026", ()),
        ("D2d_hyphen_dmy", "8-K 01-Oct-2026", ()),
        ("D2e_dot_us", "8-K 10.01.2026", ()),
        ("D2f_short_year", "8-K 10/1/26", ()),
        ("D2g_dash_us", "8-K 10-1-2026", ()),
        ("D2h_other_early_date", "8-K 9/15/2026", ()),
        (
            "D6_batch_other_filing_date",
            "8-K 9/30/2026",
            (
                {
                    "filing_id": "r6_synthetic_filing_b",
                    "ticker": "ZZQOTHER",
                    "form_type": "8-K",
                    "filing_date": _R6_DAY_SEP30,
                    "excerpt_text": "Synthetic neutral note.",
                    "items": [],
                },
            ),
        ),
        ("D8_8KA", "8-K/A", ()),
        ("D9_S3A", "S-3/A", ()),
        ("D10_424B3", "424B3", ()),
        ("D11_6K", "6-K", ()),
        ("D12_DEF14A", "DEF 14A", ()),
        ("D13_SC13D", "SC 13D", ()),
        ("D14_NOT_A_FORM", "NOT A FORM", ()),
    ],
)
def test_r6_p1_form_type_adapter_rejected(
    label: str,
    form_type: str,
    extra_rows: tuple[dict[str, Any], ...],
) -> None:
    """R6 P1 reproducer (D1, D2, D6, D8-D14): unsupported form_type is refused by the SEC adapter
    with ValueError naming the rejected value and allowed forms."""
    try:
        bundle = _r6_build_sec_adapter(
            form_type=form_type, filing_date=_R6_DAY_OCT01, extra_rows=extra_rows
        )
    except ValueError as exc:
        assert type(exc) is ValueError
        msg = str(exc)
        assert form_type.strip().upper() in msg.upper()
        for allowed in _R6_ALLOWED_SEC_FORMS_TUPLE:
            assert allowed in msg, f"Missing allowed form {allowed!r} in error {msg!r}"
    else:
        decoded = _r6_decode_bundle_jsonl(bundle)
        form_lines = sorted(
            {
                line
                for s in _r6_iter_str_leaves(decoded["openai"])
                for line in s.splitlines()
                if line.startswith("FORM_TYPE:")
            }
        )
        raise AssertionError(
            f"R6 P1 form_type adapter ({label}): returned pit_mode={bundle.pit_mode}, "
            f"form_lines={form_lines}"
        )


@pytest.mark.parametrize("form_type", ["8-K 10/1/2026", "8-K/A"])
def test_r6_p1_form_type_bank_digest_rejected(form_type: str) -> None:
    """R6 P1 reproducer (D1, D8 via bank SecFilingDigest): unsupported form_type is refused
    directly by build_sec_dilution_catalyst_workload with ValueError."""
    digest = SecFilingDigest(
        filing_id=_R6_FID,
        ticker=_R6_TICKER,
        form_type=form_type,
        filing_date=_R6_DAY_OCT01,
        excerpt_text="Synthetic neutral note.",
    )
    try:
        bundle = build_sec_dilution_catalyst_workload([digest])
    except ValueError as exc:
        assert type(exc) is ValueError
        msg = str(exc)
        assert form_type.strip().upper() in msg.upper()
        for allowed in _R6_ALLOWED_SEC_FORMS_TUPLE:
            assert allowed in msg, f"Missing allowed form {allowed!r} in error {msg!r}"
    else:
        decoded = _r6_decode_bundle_jsonl(bundle)
        form_lines = sorted(
            {
                line
                for s in _r6_iter_str_leaves(decoded["openai"])
                for line in s.splitlines()
                if line.startswith("FORM_TYPE:")
            }
        )
        raise AssertionError(
            f"R6 P1 form_type bank ({form_type!r}): returned pit_mode={bundle.pit_mode}, "
            f"form_lines={form_lines}"
        )


@pytest.mark.parametrize(
    ("raw_form", "expected_form"),
    [
        ("8-K", "8-K"),
        ("10-Q", "10-Q"),
        ("10-K", "10-K"),
        ("S-3", "S-3"),
        ("424B5", "424B5"),
        ("S-1", "S-1"),
        ("OTHER", "OTHER"),
        ("8-k", "8-K"),
        (" 8-K ", "8-K"),
    ],
)
def test_r6_p1_form_type_admitted_control(raw_form: str, expected_form: str) -> None:
    """R6 P1 control (D4, D5): allowed SEC forms (trimmed/upper-cased) build cleanly via both
    adapter and direct bank builder with exact FORM_TYPE line in both providers."""
    for bundle in (
        _r6_build_sec_adapter(form_type=raw_form, filing_date=_R6_DAY_OCT01),
        build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id=_R6_FID,
                    ticker=_R6_TICKER,
                    form_type=raw_form,
                    filing_date=_R6_DAY_OCT01,
                    excerpt_text="Synthetic neutral note.",
                )
            ]
        ),
    ):
        assert bundle.pit_mode == "FIT_ANONYMIZED"
        decoded = _r6_decode_bundle_jsonl(bundle)
        for provider, rows in decoded.items():
            form_lines = [
                line
                for s in _r6_iter_str_leaves(rows)
                for line in s.splitlines()
                if line.startswith("FORM_TYPE:")
            ]
            assert form_lines == [f"FORM_TYPE: {expected_form}"], (
                f"{provider} FORM_TYPE lines mismatch: {form_lines!r}"
            )


@pytest.mark.parametrize("bad_form", ["8-K 10/01/2026", "8-K 2026-10-01", f"8-K {_R6_TICKER}"])
def test_r6_p1_form_type_existing_refused_control(bad_form: str) -> None:
    """R6 P1 control (D3): padded/ISO/ticker form_type values remain refused with ValueError."""
    with pytest.raises(ValueError):
        _r6_build_sec_adapter(form_type=bad_form, filing_date=_R6_DAY_OCT01)


@pytest.mark.parametrize("blank_form", ["", "   "])
def test_r6_p1_form_type_blank_refused_control(blank_form: str) -> None:
    """R6 P1 control (D7): blank form_type keeps ValueError with 'must be a non-empty string'."""
    with pytest.raises(ValueError, match="must be a non-empty string") as exc_adapter:
        _r6_build_sec_adapter(form_type=blank_form, filing_date=_R6_DAY_OCT01)
    assert type(exc_adapter.value) is ValueError
    with pytest.raises(ValueError, match="must be a non-empty string") as exc_bank:
        build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id=_R6_FID,
                    ticker=_R6_TICKER,
                    form_type=blank_form,
                    filing_date=_R6_DAY_OCT01,
                    excerpt_text="Synthetic neutral note.",
                )
            ]
        )
    assert type(exc_bank.value) is ValueError


# --- P1 Rubric, Excerpt, Items ---


@pytest.mark.parametrize(
    ("label", "filing_day", "spelling", "extra_rows"),
    [
        *(
            (f"B1_B2_{idx}", _R6_DAY_OCT01, sp, ())
            for idx, sp in enumerate(_R6_P1_FOURTEEN_OCT01_SPELLINGS)
        ),
        (
            "B4_batch_second_filing_date",
            _R6_DAY_OCT01,
            "September 30, 2026",
            (
                {
                    "filing_id": "r6_synthetic_filing_b",
                    "ticker": "ZZQOTHER",
                    "form_type": "8-K",
                    "filing_date": _R6_DAY_SEP30,
                    "excerpt_text": "Synthetic neutral note.",
                    "items": [],
                },
            ),
        ),
        ("B8a_sep01_1_september", _R6_DAY_SEP01, "1 September 2026", ()),
        ("B8b_sep01_sept_dot", _R6_DAY_SEP01, "Sept. 1, 2026", ()),
        *(
            (f"Q1_{idx}", _R6_DAY_OCT01, sp, ())
            for idx, sp in enumerate(_R6_P1_Q05_OCT01_SPELLINGS)
        ),
        ("Q6a_sep01_1_sep", _R6_DAY_SEP01, "1-Sep-2026", ()),
        ("Q6b_sep01_01_sep", _R6_DAY_SEP01, "01-Sep-2026", ()),
        ("Q6c_sep01_9_1_26", _R6_DAY_SEP01, "9/1/26", ()),
        ("Q6d_sep01_09_01_2026", _R6_DAY_SEP01, "09.01.2026", ()),
    ],
)
def test_r6_p1_rubric_fit_date_rejected(
    label: str,
    filing_day: str,
    spelling: str,
    extra_rows: tuple[dict[str, Any], ...],
) -> None:
    """R6 P1 reproducer (B1, B2, B4, B8, Q1, Q6): a FIT filing date in any recognized or q05
    spelling in rubric_override is refused (or absent from both decoded bodies)."""
    rubric_line = f"Calibration cohort {spelling}."
    try:
        bundle = _r6_build_sec_adapter(
            filing_date=filing_day, rubric_line=rubric_line, extra_rows=extra_rows
        )
    except SealedHoldoutViolationError as exc:
        assert type(exc) is SealedHoldoutViolationError
        assert "raw filing date" in str(exc).lower()
    else:
        assert bundle.pit_mode == "FIT_ANONYMIZED"
        decoded = _r6_decode_bundle_jsonl(bundle)
        year_redacted = spelling.replace("2026", "[YEAR_REDACTED]")
        hits = sum(
            1
            for rows in decoded.values()
            if any(
                spelling.casefold() in s.casefold() or year_redacted.casefold() in s.casefold()
                for s in _r6_iter_str_leaves(rows)
            )
        )
        assert hits == 0, (
            f"R6 P1 rubric leak ({label}, spelling={spelling!r}): returned "
            f"pit_mode={bundle.pit_mode}, present in {hits}/2 decoded bodies"
        )


@pytest.mark.parametrize(
    ("label", "field", "spelling"),
    [
        ("Q2a_excerpt_10_1_26", "excerpt", "10/1/26"),
        ("Q2b_excerpt_10_01_26", "excerpt", "10/01/26"),
        ("Q2c_items_10_1_26", "items", "10/1/26"),
        ("Q2d_items_10_01_26", "items", "10/01/26"),
        ("Q3a_excerpt_01_Oct_2026", "excerpt", "01-Oct-2026"),
        ("Q3b_excerpt_1_Oct_2026", "excerpt", "1-Oct-2026"),
        ("Q3c_excerpt_10_01_2026", "excerpt", "10.01.2026"),
        ("Q3d_excerpt_10_1_2026", "excerpt", "10.1.2026"),
    ],
)
def test_r6_p1_excerpt_and_items_q05_spellings(label: str, field: str, spelling: str) -> None:
    """R6 P1 reproducer (Q2, Q3): q05 spellings of the FIT filing date in excerpt or items do not
    survive (neither verbatim nor with year replaced by [YEAR_REDACTED]) in either decoded body."""
    kw: dict[str, Any] = {"filing_date": _R6_DAY_OCT01}
    if field == "excerpt":
        kw["excerpt"] = f"R6LINE filed on {spelling} by the issuer. R6END"
    else:
        kw["items"] = (f"Item dated {spelling}",)
    try:
        bundle = _r6_build_sec_adapter(**kw)
    except SealedHoldoutViolationError as exc:
        assert type(exc) is SealedHoldoutViolationError
        assert "raw filing date" in str(exc).lower()
    else:
        assert bundle.pit_mode == "FIT_ANONYMIZED"
        decoded = _r6_decode_bundle_jsonl(bundle)
        year_redacted = spelling.replace("2026", "[YEAR_REDACTED]")
        leaks: list[str] = []
        for provider, rows in decoded.items():
            for s in _r6_iter_str_leaves(rows):
                if spelling.casefold() in s.casefold() or year_redacted.casefold() in s.casefold():
                    leaks.append(provider)
                    break
        assert not leaks, (
            f"R6 P1 {field} q05 leak ({label}, spelling={spelling!r}): "
            f"survived (or year-redacted) in {leaks}"
        )


@pytest.mark.parametrize(
    ("label", "filing_day", "rubric_line"),
    [
        ("B5a_no_override", _R6_DAY_OCT01, ""),
        ("B5b_no_date", _R6_DAY_OCT01, "Calibration cohort alpha."),
        ("B5c_fiscal_2026", _R6_DAY_OCT01, "Calibration cohort fiscal 2026."),
        ("B5d_other_early_sep15", _R6_DAY_OCT01, "Calibration cohort September 15, 2026."),
        ("B7a_sep01_21_sep", _R6_DAY_SEP01, "Calibration cohort 21 September 2026."),
        ("B7b_sep01_9_11", _R6_DAY_SEP01, "Calibration cohort 9/11/2026."),
        ("B7c_sep01_2026_9_15", _R6_DAY_SEP01, "Calibration cohort 2026-9-15."),
        ("B7d_sep01_sep_11", _R6_DAY_SEP01, "Calibration cohort September 11, 2026."),
        ("Q5a_oct01_15_sep", _R6_DAY_OCT01, "Calibration cohort 15-Sep-2026."),
        ("Q5b_oct01_09_15", _R6_DAY_OCT01, "Calibration cohort 09.15.2026."),
        ("Q5c_oct01_9_15_26", _R6_DAY_OCT01, "Calibration cohort 9/15/26."),
        ("Q5d_sep01_21_sep", _R6_DAY_SEP01, "Calibration cohort 21-Sep-2026."),
        ("Q5e_sep01_11_sep", _R6_DAY_SEP01, "Calibration cohort 11-Sep-2026."),
        ("Q5f_sep01_9_11_26", _R6_DAY_SEP01, "Calibration cohort 9/11/26."),
        ("Q5g_sep01_9_21_26", _R6_DAY_SEP01, "Calibration cohort 9/21/26."),
        ("Q5h_sep01_09_11_2026", _R6_DAY_SEP01, "Calibration cohort 09.11.2026."),
        ("Q5i_sep01_09_21_2026", _R6_DAY_SEP01, "Calibration cohort 09.21.2026."),
    ],
)
def test_r6_p1_rubric_admitted_control(label: str, filing_day: str, rubric_line: str) -> None:
    """R6 P1 control (B5, B7, Q5 rubric): rubrics with no date, year only, or another early
    whole date stay admitted in FIT_ANONYMIZED mode."""
    bundle = _r6_build_sec_adapter(filing_date=filing_day, rubric_line=rubric_line)
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    decoded = _r6_decode_bundle_jsonl(bundle)
    if rubric_line:
        for provider, rows in decoded.items():
            assert any(rubric_line in s for s in _r6_iter_str_leaves(rows)), (
                f"Control {label}: rubric line missing in {provider}"
            )


@pytest.mark.parametrize(
    ("label", "rubric_line"),
    [
        ("B3_iso", "Calibration cohort 2026-10-01."),
        ("B3_compact", "Calibration cohort 20261001."),
        ("B3_slash_ymd", "Calibration cohort 2026/10/01."),
        ("B3_underscore", "Calibration cohort 2026_10_01."),
        ("B3_padded_us", "Calibration cohort 10/01/2026."),
        ("B6_sealed_month", "Calibration cohort October 2, 2026."),
        ("B6_sealed_us", "Calibration cohort 10/2/2026."),
    ],
)
def test_r6_p1_rubric_refused_control(label: str, rubric_line: str) -> None:
    """R6 P1 control (B3, B6): five literal FIT spellings and sealed dates in rubric_override
    remain refused with SealedHoldoutViolationError."""
    with pytest.raises(SealedHoldoutViolationError) as exc_info:
        _r6_build_sec_adapter(filing_date=_R6_DAY_OCT01, rubric_line=rubric_line)
    assert type(exc_info.value) is SealedHoldoutViolationError


# --- P1 Recorded Reply: Filing Date ---


_R6_P1_REPLY_FIT_DATE_CASES: tuple[tuple[str, str, str, str], ...] = (
    ("V1a_review_form_quote", _R6_DAY_OCT01, "quote", "FORM_TYPE: 8-K 10/1/2026"),
    ("V1b_review_rubric_quote", _R6_DAY_OCT01, "quote", "Calibration cohort October 1, 2026."),
    *(
        (f"V2_quote_{idx}", _R6_DAY_OCT01, "quote", f"Filed on {sp}.")
        for idx, sp in enumerate(_R6_P1_FOURTEEN_OCT01_SPELLINGS)
    ),
    *(
        (f"V2_rationale_{idx}", _R6_DAY_OCT01, "rationale", f"Filed on {sp}.")
        for idx, sp in enumerate(_R6_P1_FOURTEEN_OCT01_SPELLINGS)
    ),
    (
        "V7a_quote_newline_before",
        _R6_DAY_OCT01,
        "quote",
        "Date of Report (Date of earliest event reported):\nOctober 1, 2026",
    ),
    ("V7b_quote_tab_before", _R6_DAY_OCT01, "quote", "Effective\tOctober 1, 2026"),
    ("V7c_quote_nbsp_inside", _R6_DAY_OCT01, "quote", "October\u00a01, 2026"),
    ("V7d_quote_two_spaces", _R6_DAY_OCT01, "quote", "October  1, 2026"),
    ("V7e_quote_newline_inside", _R6_DAY_OCT01, "quote", "October\n1, 2026"),
    ("V7f_quote_curly_quotes", _R6_DAY_OCT01, "quote", "\u201cOctober 1, 2026\u201d"),
    (
        "V7a_rationale_newline_before",
        _R6_DAY_OCT01,
        "rationale",
        "Date of Report:\nOctober 1, 2026",
    ),
    ("V7b_rationale_tab_before", _R6_DAY_OCT01, "rationale", "Effective\tOctober 1, 2026"),
    ("V7c_rationale_nbsp_inside", _R6_DAY_OCT01, "rationale", "October\u00a01, 2026"),
    ("V7d_rationale_two_spaces", _R6_DAY_OCT01, "rationale", "October  1, 2026"),
    ("V7e_rationale_newline_inside", _R6_DAY_OCT01, "rationale", "October\n1, 2026"),
    ("V7f_rationale_curly_quotes", _R6_DAY_OCT01, "rationale", "\u201cOctober 1, 2026\u201d"),
    ("V9a_sep01_1_september", _R6_DAY_SEP01, "quote", "Filed 1 September 2026."),
    ("V9b_sep01_sept_dot", _R6_DAY_SEP01, "quote", "Filed Sept. 1, 2026."),
    *(
        (f"Q4_quote_{idx}", _R6_DAY_OCT01, "quote", f"Notes repaid {sp}.")
        for idx, sp in enumerate(_R6_P1_Q05_OCT01_SPELLINGS)
    ),
    *(
        (f"Q4_rationale_{idx}", _R6_DAY_OCT01, "rationale", f"Notes repaid {sp}.")
        for idx, sp in enumerate(_R6_P1_Q05_OCT01_SPELLINGS)
    ),
    ("Q6a_sep01_1_sep", _R6_DAY_SEP01, "quote", "Notes repaid 1-Sep-2026."),
    ("Q6b_sep01_01_sep", _R6_DAY_SEP01, "quote", "Notes repaid 01-Sep-2026."),
    ("Q6c_sep01_9_1_26", _R6_DAY_SEP01, "quote", "Notes repaid 9/1/26."),
    ("Q6d_sep01_09_01_2026", _R6_DAY_SEP01, "quote", "Notes repaid 09.01.2026."),
)


@pytest.mark.parametrize(("label", "filing_day", "field", "text"), _R6_P1_REPLY_FIT_DATE_CASES)
def test_r6_p1_reply_fit_date_rejected(label: str, filing_day: str, field: str, text: str) -> None:
    """R6 P1 reproducer (V1, V2, V7, V9, Q4, Q6): the verifier refuses any recognized or q05
    spelling of forbidden_raw_date in evidence_quotes or rationale with SealedHoldoutViolationError
    mentioning 'raw date'."""
    bundle = _r6_build_sec_adapter(filing_date=filing_day)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = (
        _r6_make_reply(alias, evidence_quotes=[text])
        if field == "quote"
        else _r6_make_reply(alias, rationale=text)
    )
    try:
        res = verify_openai_sec_catalyst_structured_output(
            reply,
            expected_issuer_alias=alias,
            forbidden_raw_ticker=_R6_TICKER,
            forbidden_raw_date=filing_day,
            expected_schema_sha256=bundle.openai_schema_sha256,
        )
    except SealedHoldoutViolationError as exc:
        assert type(exc) is SealedHoldoutViolationError
        assert "raw date" in str(exc).lower()
    else:
        raise AssertionError(
            f"R6 P1 reply fit date ({label}): expected refusal, got verified={res['verified']}"
        )


@pytest.mark.parametrize(
    "spelling",
    ["2026-10-01", "20261001", "2026/10/01", "2026_10_01", "10/01/2026"],
)
@pytest.mark.parametrize("field", ["quote", "rationale"])
def test_r6_p1_reply_v3_five_spellings_control(spelling: str, field: str) -> None:
    """R6 P1 control (V3): five literal spellings in quote and rationale remain refused with
    SealedHoldoutViolationError mentioning 'raw date'."""
    bundle_oct = _r6_build_sec_adapter(filing_date=_R6_DAY_OCT01)
    alias_oct = bundle_oct.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = (
        _r6_make_reply(alias_oct, evidence_quotes=[f"Filed {spelling}."])
        if field == "quote"
        else _r6_make_reply(alias_oct, rationale=f"Filed {spelling}.")
    )
    with pytest.raises(SealedHoldoutViolationError, match="raw date") as exc_info:
        verify_openai_sec_catalyst_structured_output(
            reply,
            expected_issuer_alias=alias_oct,
            forbidden_raw_ticker=_R6_TICKER,
            forbidden_raw_date=_R6_DAY_OCT01,
            expected_schema_sha256=bundle_oct.openai_schema_sha256,
        )
    assert exc_info.type is SealedHoldoutViolationError


@pytest.mark.parametrize(
    ("label", "quote"),
    [
        ("V4_clean", "Synthetic neutral note."),
        ("V4_placeholder", "Filed on [DATE_REDACTED]."),
        ("V4_other_early_sep15", "Maturity September 15, 2026."),
        ("V4_year_only", "Fiscal 2026 guidance."),
        ("V4_split_ratio", "1:75 reverse stock split."),
        ("Q5_oct01_15_sep", "Maturity 15-Sep-2026."),
        ("Q5_oct01_09_15", "Maturity 09.15.2026."),
        ("Q5_oct01_9_15_26", "Maturity 9/15/26."),
    ],
)
def test_r6_p1_reply_v4_q5_oct01_admitted_control(label: str, quote: str) -> None:
    """R6 P1 control (V4, Q5 Oct 1): clean reply, placeholder, other early dates, year only, and
    split ratio stay verified=True."""
    bundle_oct = _r6_build_sec_adapter(filing_date=_R6_DAY_OCT01)
    alias_oct = bundle_oct.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    res = verify_openai_sec_catalyst_structured_output(
        _r6_make_reply(alias_oct, evidence_quotes=[quote]),
        expected_issuer_alias=alias_oct,
        forbidden_raw_ticker=_R6_TICKER,
        forbidden_raw_date=_R6_DAY_OCT01,
        expected_schema_sha256=bundle_oct.openai_schema_sha256,
    )
    assert res["verified"] is True, f"{label} ({quote!r}) expected verified=True"


@pytest.mark.parametrize(
    ("label", "edits", "expected_exc", "match_pattern"),
    [
        (
            "V5_score_101",
            {"materiality_score": 101},
            ValueError,
            "materiality_score must be number",
        ),
        ("V5_wrong_alias", {"alias": "ISSUER_00000000"}, ValueError, "issuer_alias mismatch"),
        ("V5_bad_form", {"filing_form": "8-K/A"}, ValueError, "Invalid filing_form"),
        (
            "V5_raw_ticker",
            {"evidence_quotes": [f"{_R6_TICKER} filed."]},
            SealedHoldoutViolationError,
            "raw ticker",
        ),
    ],
)
def test_r6_p1_reply_v5_typed_and_ticker_control(
    label: str,
    edits: dict[str, Any],
    expected_exc: type[Exception],
    match_pattern: str,
) -> None:
    """R6 P1 control (V5): typed score/alias/form checks keep exact ValueError with expected
    message; raw ticker keeps exact SealedHoldoutViolationError mentioning 'raw ticker'."""
    bundle_oct = _r6_build_sec_adapter(filing_date=_R6_DAY_OCT01)
    alias_oct = bundle_oct.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply_alias = edits.get("alias", alias_oct)
    reply_kwargs = {k: v for k, v in edits.items() if k != "alias"}
    reply = _r6_make_reply(reply_alias, **reply_kwargs)
    with pytest.raises(expected_exc, match=match_pattern) as exc_info:
        verify_openai_sec_catalyst_structured_output(
            reply,
            expected_issuer_alias=alias_oct,
            forbidden_raw_ticker=_R6_TICKER,
            forbidden_raw_date=_R6_DAY_OCT01,
            expected_schema_sha256=bundle_oct.openai_schema_sha256,
        )
    assert exc_info.type is expected_exc, f"{label}: got {exc_info.type}"


def test_r6_p1_reply_v6_no_forbidden_date_control() -> None:
    """R6 P1 control (V6): V1's first quote verifies True when forbidden_raw_date is not passed."""
    bundle_oct = _r6_build_sec_adapter(filing_date=_R6_DAY_OCT01)
    alias_oct = bundle_oct.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    res_v6 = verify_openai_sec_catalyst_structured_output(
        _r6_make_reply(alias_oct, evidence_quotes=["FORM_TYPE: 8-K 10/1/2026"]),
        expected_issuer_alias=alias_oct,
        forbidden_raw_ticker=_R6_TICKER,
        forbidden_raw_date=None,
        expected_schema_sha256=bundle_oct.openai_schema_sha256,
    )
    assert res_v6["verified"] is True


@pytest.mark.parametrize(
    ("label", "quote"),
    [
        ("V8_21_sep", "Maturity 21 September 2026."),
        ("V8_9_11_2026", "Maturity 9/11/2026."),
        ("V8_2026_9_15", "Maturity 2026-9-15."),
        ("V8_sep_11_2026", "Maturity September 11, 2026."),
        ("Q5_sep01_21_sep", "Maturity 21-Sep-2026."),
        ("Q5_sep01_11_sep", "Maturity 11-Sep-2026."),
        ("Q5_sep01_9_11_26", "Maturity 9/11/26."),
        ("Q5_sep01_9_21_26", "Maturity 9/21/26."),
        ("Q5_sep01_09_11_2026", "Maturity 09.11.2026."),
        ("Q5_sep01_09_21_2026", "Maturity 09.21.2026."),
        ("V10_alias_and_doc_ref", "__ALIAS_AND_DOC_REF__"),
    ],
)
def test_r6_p1_reply_v8_v10_q5_sep01_admitted_control(label: str, quote: str) -> None:
    """R6 P1 control (V8, V10, Q5 Sep 1): whole dates other than 2026-09-01 and the bundle's own
    ISSUER alias + DOC_REF line stay verified=True."""
    bundle_sep = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP01)
    alias_sep = bundle_sep.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    if quote == "__ALIAS_AND_DOC_REF__":
        user_msg_sep = _r6_openai_user_message(bundle_sep)
        doc_line_sep = next(
            line for line in user_msg_sep.splitlines() if line.startswith("DOC_REF:")
        )
        quote = f"{alias_sep} filed. {doc_line_sep}"
    res_sep = verify_openai_sec_catalyst_structured_output(
        _r6_make_reply(alias_sep, evidence_quotes=[quote]),
        expected_issuer_alias=alias_sep,
        forbidden_raw_ticker=_R6_TICKER,
        forbidden_raw_date=_R6_DAY_SEP01,
        expected_schema_sha256=bundle_sep.openai_schema_sha256,
    )
    assert res_sep["verified"] is True, f"{label} ({quote!r}) expected verified=True"


# --- P1 Recorded Reply: Sealed Evidence ---


@pytest.mark.parametrize("mode", ["with_bundle", "reply_alone"])
@pytest.mark.parametrize(
    ("label", "field", "text"),
    [
        ("W1a_quote_oct02_month", "quote", "Closing October 2, 2026."),
        ("W1b_quote_oct02_iso", "quote", "Closing 2026-10-02."),
        ("W1c_rationale_oct02_month", "rationale", "Closing October 2, 2026."),
        ("W1d_rationale_oct02_iso", "rationale", "Closing 2026-10-02."),
        ("W2a_quote_spaced_offset", "quote", "Observed at 2026-10-01 19:30:00 -0500: OBS."),
        ("W2b_quote_14digit_oct02", "quote", "<ACCEPTANCE-DATETIME>20261002093000 observed OBS."),
        ("W2c_quote_iso_2030", "quote", "Observed at 2026-10-01T20:30:00-04:00: OBS."),
        ("W2d_rationale_spaced_offset", "rationale", "Observed at 2026-10-01 19:30:00 -0500: OBS."),
        (
            "W2e_rationale_14digit_oct02",
            "rationale",
            "<ACCEPTANCE-DATETIME>20261002093000 observed OBS.",
        ),
        ("W2f_rationale_iso_2030", "rationale", "Observed at 2026-10-01T20:30:00-04:00: OBS."),
        ("W3a_quote_postwall_oct20", "quote", "Closing October 20, 2026."),
        ("W3b_quote_postwall_2028", "quote", "Senior notes due June 15, 2028."),
        ("W3c_rationale_postwall_oct20", "rationale", "Closing October 20, 2026."),
        ("W3d_rationale_postwall_2028", "rationale", "Senior notes due June 15, 2028."),
    ],
)
def test_r6_p1_reply_sealed_evidence_rejected(mode: str, label: str, field: str, text: str) -> None:
    """R6 P1 reproducer (W1, W2, W3): sealed and post-wall dates/instants in evidence_quotes or
    rationale are refused with SealedHoldoutViolationError both with bundle values and alone."""
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = (
        _r6_make_reply(alias, evidence_quotes=[text])
        if field == "quote"
        else _r6_make_reply(alias, rationale=text)
    )
    kwargs: dict[str, Any] = (
        {
            "expected_issuer_alias": alias,
            "forbidden_raw_ticker": _R6_TICKER,
            "forbidden_raw_date": _R6_DAY_SEP30,
            "expected_schema_sha256": bundle.openai_schema_sha256,
        }
        if mode == "with_bundle"
        else {}
    )
    try:
        res = verify_openai_sec_catalyst_structured_output(reply, **kwargs)
    except SealedHoldoutViolationError as exc:
        _r6_assert_seal_refusal(exc)
    else:
        raise AssertionError(
            f"R6 P1 reply seal ({label}, {mode}): expected refusal, got verified={res['verified']}"
        )


@pytest.mark.parametrize("mode", ["reply_alone", "ticker_and_date_only"])
@pytest.mark.parametrize(
    ("label", "sealed_alias"),
    [
        ("W5a_alias_oct02_month", "Closing October 2, 2026."),
        ("W5b_alias_iso_2030", "ISSUER 2026-10-01T20:30:00-04:00"),
        ("W5c_alias_14digit_oct02", "<ACCEPTANCE-DATETIME>20261002093000"),
    ],
)
def test_r6_p1_reply_sealed_issuer_alias_rejected(mode: str, label: str, sealed_alias: str) -> None:
    """R6 P1 reproducer (W5): sealed evidence placed in issuer_alias is refused with
    SealedHoldoutViolationError both alone and with only forbidden ticker/date."""
    reply = _r6_make_reply(sealed_alias)
    kwargs: dict[str, Any] = (
        {"forbidden_raw_ticker": _R6_TICKER, "forbidden_raw_date": _R6_DAY_SEP30}
        if mode == "ticker_and_date_only"
        else {}
    )
    try:
        res = verify_openai_sec_catalyst_structured_output(reply, **kwargs)
    except SealedHoldoutViolationError as exc:
        _r6_assert_seal_refusal(exc)
    else:
        raise AssertionError(
            f"R6 P1 alias seal ({label}, {mode}): expected refusal, got verified={res['verified']}"
        )


def test_r6_p1_reply_sealed_evidence_control() -> None:
    """R6 P1 control (W4, W5 with expected_issuer_alias, A3): safe pre-cutoff/exact-cutoff
    replies verify True both with bundle values and alone; W5 with expected_issuer_alias keeps
    ValueError('issuer_alias mismatch'); A3 without validated_source_text verifies True."""
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    bundle_kw: dict[str, Any] = {
        "expected_issuer_alias": alias,
        "forbidden_raw_ticker": _R6_TICKER,
        "forbidden_raw_date": _R6_DAY_SEP30,
        "expected_schema_sha256": bundle.openai_schema_sha256,
    }
    allowed_replies = [
        _r6_make_reply(alias),
        _r6_make_reply(alias, evidence_quotes=["Maturity September 15, 2026."]),
        _r6_make_reply(alias, rationale="Maturity September 15, 2026."),
        _r6_make_reply(alias, evidence_quotes=["Observed at 2026-09-29 16:15:00 -0400: OBS."]),
        _r6_make_reply(alias, evidence_quotes=["Observed at 2026-10-01 18:30:00 -0500: OBS."]),
        _r6_make_reply(alias, evidence_quotes=["Data ends 2026-10-01T20:00:00-04:00."]),
        _r6_make_reply(alias, evidence_quotes=["Announced on October 1, 2026."]),
        _r6_make_reply(
            alias,
            evidence_quotes=["Observed at [TIMESTAMP_REDACTED] -0500 on [DATE_REDACTED]."],
        ),
        _r6_make_reply(alias, evidence_quotes=["1:75 reverse stock split."]),
        _r6_make_reply(alias, evidence_quotes=["Convertible notes due 2028."]),
        _r6_make_reply(
            alias,
            evidence_quotes=["424B5 prospectus supplement for $100M discounted follow-on offering"],
            rationale="Active 424B5 follow-on offering triggers 30-day LONG dilution veto.",
        ),
        _r6_make_reply(
            alias,
            evidence_quotes=["Clean balance-sheet buyback announced."],
            rationale="Balance-sheet improvement.",
        ),
        # A3: without validated_source_text, an unattributed safe quote stays verified=True
        _r6_make_reply(alias, evidence_quotes=["Shares rose sharply after the announcement."]),
    ]
    for reply in allowed_replies:
        assert verify_openai_sec_catalyst_structured_output(reply, **bundle_kw)["verified"] is True
        assert verify_openai_sec_catalyst_structured_output(reply)["verified"] is True

    # W5 control: with expected_issuer_alias, mismatch check runs first and keeps ValueError
    with pytest.raises(ValueError, match="issuer_alias mismatch") as exc_w5:
        verify_openai_sec_catalyst_structured_output(
            _r6_make_reply("Closing October 2, 2026."),
            expected_issuer_alias=alias,
        )
    assert exc_w5.type is ValueError


# --- P1 Recorded Reply: Post-Wall Live Mode & Quote Attribution (New Contract) ---


def _r6_build_historical_sec_path(path_name: str, excerpt: str) -> Any:
    if path_name == "adapter_mapping":
        return _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30, excerpt=excerpt)
    digest = SecFilingDigest(
        filing_id=_R6_FID,
        ticker=_R6_TICKER,
        form_type="8-K",
        filing_date=_R6_DAY_SEP30,
        excerpt_text=excerpt,
    )
    if path_name == "adapter_digest":
        return build_cached_sec_catalyst_rubric_batch([digest])
    if path_name == "bank_digest":
        return build_sec_dilution_catalyst_workload([digest])
    raise ValueError(f"Unknown historical SEC path: {path_name!r}")


_R6_HISTORICAL_SEC_PATHS: tuple[str, ...] = (
    "adapter_mapping",
    "adapter_digest",
    "bank_digest",
)


@pytest.mark.parametrize(
    ("label", "field", "text"),
    [
        ("W6a_quote_oct20", "quote", "Closing October 20, 2026."),
        ("W6b_quote_jun2028", "quote", "Senior notes due June 15, 2028."),
        ("W6c_rationale_oct20", "rationale", "Closing October 20, 2026."),
        ("W6d_rationale_jun2028", "rationale", "Senior notes due June 15, 2028."),
    ],
)
def test_r6_p1_reply_postwall_live_admitted_new_contract(
    label: str,
    field: str,
    text: str,
) -> None:
    """R6 P1 new contract (W6): with allow_postwall_live=True, post-wall dates in evidence_quotes
    or rationale verify True (raises TypeError on parent 1a58c4c4)."""
    reply = (
        _r6_make_reply("ISSUER_1234ABCD", evidence_quotes=[text])
        if field == "quote"
        else _r6_make_reply("ISSUER_1234ABCD", rationale=text)
    )
    res = verify_openai_sec_catalyst_structured_output(reply, allow_postwall_live=True)
    assert res["verified"] is True, f"R6 P1 W6 ({label}): expected verified=True"
    assert res["source_bound"] is False


@pytest.mark.parametrize(
    ("label", "quote"),
    [
        ("W7a_quote_oct02_month", "Closing October 2, 2026."),
        ("W7b_quote_oct02_iso", "Closing 2026-10-02."),
        ("W7c_quote_oct01_2030", "Observed at 2026-10-01T20:30:00-04:00: OBS."),
    ],
)
def test_r6_p1_reply_postwall_live_sealed_rejected_new_contract(label: str, quote: str) -> None:
    """R6 P1 new contract (W7): even with allow_postwall_live=True, sealed-window days and
    post-cutoff Oct 1 instants stay refused with SealedHoldoutViolationError (TypeError on copy)."""
    reply = _r6_make_reply("ISSUER_1234ABCD", evidence_quotes=[quote])
    try:
        res = verify_openai_sec_catalyst_structured_output(reply, allow_postwall_live=True)
    except SealedHoldoutViolationError as exc:
        _r6_assert_seal_refusal(exc)
    else:
        raise AssertionError(
            f"R6 P1 W7 ({label}): expected refusal in live mode, got verified={res['verified']}"
        )


def test_r6_p1_reply_postwall_live_chain_new_contract() -> None:
    """R6 P1 new contract (W8): live post-wall 2026-10-20 filing builds POSTWALL_LIVE_OOS; quoting
    its OpenAI line verifies True with allow_postwall_live=True and is refused with the default."""
    row: dict[str, Any] = {
        "filing_id": _R6_FID,
        "ticker": _R6_TICKER,
        "form_type": "8-K",
        "filing_date": "2026-10-20",
        "excerpt_text": f"Closing October 20, 2026. Observed {_R6_MARK}.",
        "items": [],
    }
    bundle = build_cached_sec_catalyst_rubric_batch([row], allow_postwall_live=True)
    assert bundle.pit_mode == "POSTWALL_LIVE_OOS"
    source_text = _r6_openai_user_message(bundle)
    mark_line = next(line for line in source_text.splitlines() if _R6_MARK in line)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = _r6_make_reply(alias, evidence_quotes=[mark_line])

    res_live = verify_openai_sec_catalyst_structured_output(
        reply,
        expected_issuer_alias=alias,
        expected_schema_sha256=bundle.openai_schema_sha256,
        allow_postwall_live=True,
    )
    assert res_live["verified"] is True
    assert res_live["source_bound"] is False

    try:
        res_default = verify_openai_sec_catalyst_structured_output(
            reply,
            expected_issuer_alias=alias,
            expected_schema_sha256=bundle.openai_schema_sha256,
        )
    except SealedHoldoutViolationError as exc:
        _r6_assert_seal_refusal(exc)
    else:
        raise AssertionError(
            f"R6 P1 W8 default mode: expected refusal, got verified={res_default['verified']}"
        )


@pytest.mark.parametrize("path_name", _R6_HISTORICAL_SEC_PATHS)
def test_r6_p1_reply_without_source_three_paths_control(path_name: str) -> None:
    """R6 P1 control (A3 across all 3 historical paths): without validated_source_text, replies
    with attributed line, substring, DOC_REF line, unattributed quote, or mixed pair verify True."""
    excerpt = (
        f"The issuer repaid its notes in full. Observed at 2026-10-01 18:30:00 -0500: {_R6_MARK}."
    )
    bundle = _r6_build_historical_sec_path(path_name, excerpt)
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    source_text = _r6_openai_user_message(bundle)
    mark_line = next(line for line in source_text.splitlines() if _R6_MARK in line)
    doc_line = next(line for line in source_text.splitlines() if line.startswith("DOC_REF:"))
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    kw: dict[str, Any] = {
        "expected_issuer_alias": alias,
        "forbidden_raw_ticker": _R6_TICKER,
        "forbidden_raw_date": _R6_DAY_SEP30,
        "expected_schema_sha256": bundle.openai_schema_sha256,
    }
    for quotes in (
        [mark_line],
        ["The issuer repaid its notes in full."],
        [doc_line],
        ["Shares rose sharply after the announcement."],
        [mark_line, "Shares rose sharply after the announcement."],
    ):
        res = verify_openai_sec_catalyst_structured_output(
            _r6_make_reply(alias, evidence_quotes=quotes), **kw
        )
        assert res["verified"] is True, (
            f"A3 ({path_name}, quotes={quotes!r}) expected verified=True"
        )


@pytest.mark.parametrize("path_name", _R6_HISTORICAL_SEC_PATHS)
def test_r6_p1_reply_source_bound_false_without_source_new_contract(path_name: str) -> None:
    """R6 P1 new contract (A5 across all 3 historical paths): verifying without
    validated_source_text returns source_bound=False (fails on copy on missing key assertion)."""
    excerpt = (
        f"The issuer repaid its notes in full. Observed at 2026-10-01 18:30:00 -0500: {_R6_MARK}."
    )
    bundle = _r6_build_historical_sec_path(path_name, excerpt)
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    source_text = _r6_openai_user_message(bundle)
    mark_line = next(line for line in source_text.splitlines() if _R6_MARK in line)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    res = verify_openai_sec_catalyst_structured_output(
        _r6_make_reply(alias, evidence_quotes=[mark_line]),
        expected_issuer_alias=alias,
        forbidden_raw_ticker=_R6_TICKER,
        forbidden_raw_date=_R6_DAY_SEP30,
        expected_schema_sha256=bundle.openai_schema_sha256,
    )
    assert res["verified"] is True
    assert "source_bound" in res, (
        f"R6 P1 A5 ({path_name}): verifier result missing 'source_bound' key; "
        f"keys={sorted(res.keys())}"
    )
    assert res["source_bound"] is False


@pytest.mark.parametrize("path_name", _R6_HISTORICAL_SEC_PATHS)
def test_r6_p1_reply_attribution_admitted_new_contract(path_name: str) -> None:
    """R6 P1 new contract (A1 across all 3 historical paths): quotes occurring in
    validated_source_text (full line, substring, DOC_REF line, or whitespace-collapsed equivalent)
    return verified=True and source_bound=True."""
    excerpt = (
        f"The issuer repaid its notes in full. Observed at 2026-10-01 18:30:00 -0500: {_R6_MARK}."
    )
    bundle = _r6_build_historical_sec_path(path_name, excerpt)
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    decoded = _r6_decode_bundle_jsonl(bundle)
    anth_users = [
        s for s in _r6_iter_str_leaves(decoded["anthropic"]) if "DOC_REF:" in s and "EXCERPT:" in s
    ]
    oai_users = [
        s for s in _r6_iter_str_leaves(decoded["openai"]) if "DOC_REF:" in s and "EXCERPT:" in s
    ]
    assert len(anth_users) == 1 and len(oai_users) == 1 and anth_users == oai_users
    source_text = oai_users[0]
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    mark_line = next(line for line in source_text.splitlines() if _R6_MARK in line)
    doc_line = next(line for line in source_text.splitlines() if line.startswith("DOC_REF:"))
    kw: dict[str, Any] = {
        "expected_issuer_alias": alias,
        "forbidden_raw_ticker": _R6_TICKER,
        "forbidden_raw_date": _R6_DAY_SEP30,
        "expected_schema_sha256": bundle.openai_schema_sha256,
        "validated_source_text": source_text,
    }
    for quotes in (
        [mark_line],
        ["The issuer repaid its notes in full."],
        [doc_line],
        ["The issuer   repaid\nits notes in full."],
    ):
        res = verify_openai_sec_catalyst_structured_output(
            _r6_make_reply(alias, evidence_quotes=quotes), **kw
        )
        assert res["verified"] is True
        assert res["source_bound"] is True


@pytest.mark.parametrize("path_name", _R6_HISTORICAL_SEC_PATHS)
@pytest.mark.parametrize(
    ("label", "quotes", "source_override"),
    [
        ("A2a_unattributed_only", ["Shares rose sharply after the announcement."], None),
        (
            "A2b_attributed_plus_unattributed",
            ["The issuer repaid its notes in full.", "Shares rose sharply after the announcement."],
            None,
        ),
        ("A4a_empty_source", ["The issuer repaid its notes in full."], ""),
        ("A4b_whitespace_source", ["The issuer repaid its notes in full."], "   \t\n  "),
    ],
)
def test_r6_p1_reply_attribution_rejected_new_contract(
    path_name: str,
    label: str,
    quotes: list[str],
    source_override: str | None,
) -> None:
    """R6 P1 new contract (A2, A4 across all 3 historical paths): unattributed quotes or
    empty/whitespace validated_source_text are refused with SealedHoldoutViolationError
    (raises TypeError on parent 1a58c4c4)."""
    excerpt = (
        f"The issuer repaid its notes in full. Observed at 2026-10-01 18:30:00 -0500: {_R6_MARK}."
    )
    bundle = _r6_build_historical_sec_path(path_name, excerpt)
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    source_text = (
        source_override if source_override is not None else _r6_openai_user_message(bundle)
    )
    reply = _r6_make_reply(alias, evidence_quotes=quotes)
    try:
        res = verify_openai_sec_catalyst_structured_output(
            reply,
            expected_issuer_alias=alias,
            forbidden_raw_ticker=_R6_TICKER,
            forbidden_raw_date=_R6_DAY_SEP30,
            expected_schema_sha256=bundle.openai_schema_sha256,
            validated_source_text=source_text,
        )
    except SealedHoldoutViolationError as exc:
        assert type(exc) is SealedHoldoutViolationError
        msg_lower = str(exc).lower()
        if source_override is None:
            assert "unattributed" in msg_lower and "validated_source_text" in msg_lower
        else:
            assert "validated_source_text must be a non-empty string" in msg_lower
    else:
        raise AssertionError(
            f"R6 P1 attribution ({path_name}, {label}): expected refusal, "
            f"got verified={res['verified']}"
        )


# --- Round 6 Neighbour & Adversarial Corrections (C2-C13) ---


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("C2_plus1000_shares", f"Lot of 2026-10-01 21:00 +1000 shares; observed {_R6_MARK}."),
        ("C2_z_score", f"Markout at 2026-10-01 21:00 Z-score 3.1; observed {_R6_MARK}."),
        (
            "C2_minus0400_refused",
            f"Filing received 2026-10-01 21:00:00 -0400; observed {_R6_MARK}.",
        ),
        (
            "D1_plus1000_semicolon",
            f"Bought 2026-10-01 21:00 +1000; shares settled; observed {_R6_MARK}.",
        ),
        (
            "D1_paren_plus1000",
            f"Lot of (2026-10-01 21:00 +1000) shares; observed {_R6_MARK}.",
        ),
        (
            "D1_plus1200_pct",
            f"Volume 2026-10-01 21:00 +1200% vs average; observed {_R6_MARK}.",
        ),
        (
            "D1_plus0000_elan",
            f"Lot of 2026-10-01 21:00:00 +0000 Élan shares; observed {_R6_MARK}.",
        ),
        (
            "F1_plus0500_semicolon",
            f"Lot of 2026-10-01 21:00 +0500; shares settled; observed {_R6_MARK}.",
        ),
        (
            "F1_plus0500_semicolon_seconds",
            f"Lot of 2026-10-01 21:00:00 +0500; shares settled; observed {_R6_MARK}.",
        ),
        (
            "F1_plus0000_no_seconds",
            f"Filing received 2026-10-01 21:00 +0000; observed {_R6_MARK}.",
        ),
        (
            "F1_plus0530_seconds",
            f"Filing received 2026-10-01 21:00:00 +0530; observed {_R6_MARK}.",
        ),
        (
            "F1_minus04colon00",
            f"Filing received 2026-10-01 21:00:00 -04:00; observed {_R6_MARK}.",
        ),
        (
            "F1_record_separator",
            f"Filing received 2026-10-01 21:00:00\x1e+0000; observed {_R6_MARK}.",
        ),
        (
            "F1_lot_of_plus0000",
            f"Lot of 2026-10-01 21:00:00 +0000; shares settled; observed {_R6_MARK}.",
        ),
        (
            "F1_lot_of_colon",
            f"Lot of 2026-10-01 21:00:00 +05:30; shares settled; observed {_R6_MARK}.",
        ),
        (
            "F1_enclosing_bracket",
            f"Filing received (2026-10-01 21:00:00 +0000; amended) observed {_R6_MARK}.",
        ),
        (
            "F1_minus00colon00",
            f"Filing received 2026-10-01 21:00:00 -00:00; observed {_R6_MARK}.",
        ),
        (
            "F1_plus15colon00",
            f"Filing received 2026-10-01 21:00:00 +15:00; observed {_R6_MARK}.",
        ),
        (
            "F1_colon_full_stop",
            f"Filing received 2026-10-01 21:00:00 +00:00. Observed {_R6_MARK}.",
        ),
        (
            "F1_other_key",
            f"LOT: 2026-10-01 21:00:00 +0000; shares settled; observed {_R6_MARK}.",
        ),
        (
            "H1_fullwidth_digits",
            f"Filing received 2026-10-01 21:00:00 +\uff10\uff15:\uff13\uff10; observed {_R6_MARK}.",
        ),
        (
            "H2_later_line",
            f"Lot of\n2026-10-01 21:00:00 +0000; shares settled; observed {_R6_MARK}.",
        ),
        (
            "H2_vertical_tab",
            f"Lot of\x0b2026-10-01 21:00:00 +0000; shares settled; observed {_R6_MARK}.",
        ),
        (
            "H2_bracket_line_before",
            f"Note (\nFiling received 2026-10-01 21:00:00 +0000; amended) observed {_R6_MARK}.",
        ),
        (
            "H2_label_on_later_line",
            f"Summary\nFiling received 2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        ),
        (
            "H2_key_line_question",
            f"Lot of\nQUESTION: 2026-10-01 21:00:00 +0000; shares settled; observed {_R6_MARK}.",
        ),
        (
            "H2_key_line_excerpt",
            f"Lot of\nEXCERPT:\n2026-10-01 21:00:00 +0000; shares settled; observed {_R6_MARK}.",
        ),
        (
            "H2_key_line_candidate_output",
            f"Lot of\nCANDIDATE_OUTPUT:\n2026-10-01 21:00:00 +0000; settled; observed {_R6_MARK}.",
        ),
        (
            "H2_value_begins_with_key",
            f"QUESTION: 2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        ),
        (
            "H1_fullwidth_minutes_only",
            f"Filing received 2026-10-01 21:00:00 +05:\uff13\uff10; observed {_R6_MARK}.",
        ),
        (
            "H1_fullwidth_hours_only",
            f"Filing received 2026-10-01 21:00:00 +\uff10\uff15:30; observed {_R6_MARK}.",
        ),
        (
            "H2_text_before_64_blanks",
            f"x{' ' * 64}2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        ),
        (
            "H2_value_begins_with_line_feed",
            f"\n2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        ),
        (
            "H2_41_blanks_before_stamp",
            f"{' ' * 41}2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        ),
    ],
)
def test_r6_c2_iso_count_and_zone_word_refused_control(label: str, text: str) -> None:
    """R6 C2/D1/F1/H1/H2 control: post-cutoff ISO clocks followed by share counts, zone-like
    words, non-qualifying offset shapes, non-ASCII offset digits, disallowed field prefixes, a
    stamp on a later line of the value, a line inside the value that reads like a builder's key,
    more than 40 blanks before the stamp, line-break separators, non-semicolon terminators, or
    post-cutoff converted instants remain refused (0/6) across all three workloads."""
    built, carrying, _ = _r6_count_three_workloads(text, _R6_MARK, day=_R6_DAY_SEP30)
    assert built == 0 and carrying == 0, (
        f"R6 C2 control ({label}): expected 0/6, got built={built}/6, carrying={carrying}/6"
    )


def test_r6_c2_iso_standalone_plus0000_admitted() -> None:
    """R6 C2/F1/H2 reproducer: cutoff-day ISO stamps that open the value, with qualifying Form A
    colon offsets or Form B `+0000` after seconds followed by `;` whose converted NY time is
    pre-cutoff, build 6/6 with observation in 6/6, whatever follows the `;`."""
    for label, text in (
        (
            "plus0000",
            f"Filing received 2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        ),
        (
            "plus00colon00",
            f"Filing received 2026-10-01 21:00:00 +00:00; observed {_R6_MARK}.",
        ),
        (
            "t_joined_plus0000",
            f"Filing received 2026-10-01T21:00:00 +0000; observed {_R6_MARK}.",
        ),
        (
            "open_minus01colon00",
            f"Open 2026-10-01 21:00 -01:00; observed {_R6_MARK}.",
        ),
        (
            "leading_stamp_then_shares_settled",
            f"2026-10-01 21:00:00 +0000; shares settled; observed {_R6_MARK}.",
        ),
        (
            "forty_blanks_then_stamp",
            f"{' ' * 40}2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        ),
        (
            "label_and_blanks_forty_characters",
            f"Filing received{' ' * 25}2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        ),
    ):
        built, carrying, _ = _r6_count_three_workloads(text, _R6_MARK, day=_R6_DAY_SEP30)
        assert built == 6 and carrying == 6, (
            f"R6 C2/F1 standalone ({label}): expected 6/6, "
            f"got built={built}/6, carrying={carrying}/6"
        )


def test_r6_d1_reply_number_before_semicolon_refused() -> None:
    """R6 D1/F1/H1/H2 reproducer: replies quoting non-qualifying post-cutoff ISO stamps before a
    semicolon (wrong field prefix, non-qualifying offset form, non-ASCII offset digits, a stamp
    on a later line of the quote, or post-cutoff converted time) are refused with
    SealedHoldoutViolationError."""
    failures: list[str] = []
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    quotes = (
        "Lot of 2026-10-01 21:00 +0500; shares settled.",
        "Lot of 2026-10-01 21:00:00 +0500; shares settled.",
        "Lot of 2026-10-01 21:00:00 +0000; shares settled.",
        "Lot of 2026-10-01 21:00:00 +00:00; shares settled.",
        "Lot of 2026-10-01 21:00:00 +05:30; shares settled.",
        "Filing received 2026-10-01 21:00:00 -0400; noted.",
        "Filing received 2026-10-01 21:00:00 -04:00; noted.",
        "Filing received 2026-10-01 21:00:00 +\uff10\uff10:\uff10\uff10; noted.",
        "Lot of\n2026-10-01 21:00:00 +0000; shares settled.",
        "Lot of\nQUESTION: 2026-10-01 21:00:00 +0000; shares settled.",
    )
    for quote in quotes:
        reply = _r6_make_reply(alias, evidence_quotes=[quote])
        try:
            res = verify_openai_sec_catalyst_structured_output(
                reply,
                expected_issuer_alias=alias,
                forbidden_raw_ticker=_R6_TICKER,
                forbidden_raw_date=_R6_DAY_SEP30,
                expected_schema_sha256=bundle.openai_schema_sha256,
            )
        except SealedHoldoutViolationError as exc:
            assert type(exc) is SealedHoldoutViolationError
        else:
            failures.append(f"{quote!r} accepted with verified={res['verified']}")

    assert not failures, f"R6 D1/F1 reply refusal: {'; '.join(failures)}"


def test_r6_d1_reply_plus0000_before_semicolon_verified_control() -> None:
    """R6 D1/F1 control: a reply quoting a qualifying whole-field `Filing received 2026-10-01
    21:00:00 +0000; noted.` verifies True with the bundle's arguments."""
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = _r6_make_reply(
        alias,
        evidence_quotes=["Filing received 2026-10-01 21:00:00 +0000; noted."],
    )
    res = verify_openai_sec_catalyst_structured_output(
        reply,
        expected_issuer_alias=alias,
        forbidden_raw_ticker=_R6_TICKER,
        forbidden_raw_date=_R6_DAY_SEP30,
        expected_schema_sha256=bundle.openai_schema_sha256,
    )
    assert res["verified"] is True


def test_r6_h2_reference_metrics_opening_stamp_refused_control() -> None:
    """R6 H2 control: the exception field of the DSPy prompt is the candidate output, so a
    post-cutoff written clock that opens `reference_metrics` stays refused."""
    for text in (
        f"Filing received 2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        f"2026-10-01 21:00:00 +0000; shares settled; observed {_R6_MARK}.",
    ):
        with pytest.raises(SealedHoldoutViolationError):
            build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="r6_synthetic_id",
                        eval_framework="dspy_gepa",
                        candidate_payload="Synthetic candidate.",
                        reference_metrics=text,
                        observation_date=_R6_DAY_SEP30,
                    )
                ]
            )


def test_r6_h2_policy_declaration_before_stamp_refused_control() -> None:
    """R6 H2 control: with `allow_policy_cutoff_mentions=True` the masked policy declaration
    neither opens a field nor joins a clock to its offset; the written clock stays refused."""
    from evals.prompt_cache_bank import (
        TRUSTED_PIT_POLICY_DECLARATION,
        assert_no_sealed_holdout_evidence,
    )

    decl = TRUSTED_PIT_POLICY_DECLARATION
    for text in (
        f"{decl}2026-10-01 21:00:00 +0000; observed {_R6_MARK}.",
        f"Filing received{decl}2026-10-01 21:00:00 +00:00; observed {_R6_MARK}.",
        f"2026-10-01 21:00:00{decl}+0000; observed {_R6_MARK}.",
    ):
        with pytest.raises(SealedHoldoutViolationError):
            assert_no_sealed_holdout_evidence(text, allow_policy_cutoff_mentions=True)


def test_r6_h2_public_seal_stays_strict_control() -> None:
    """R6 H2 control: the public seal keeps its reviewed keywords and has none that moves the
    field start, and a direct call keeps the strict field start for a text, a nested value or a
    list entry that reads like a builder's prompt, whatever context string it is given."""
    import inspect

    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    assert set(inspect.signature(assert_no_sealed_holdout_evidence).parameters) == {
        "value",
        "allow_postwall_live",
        "allow_policy_cutoff_mentions",
        "context",
    }
    for name in ("emitted_prompt", "field_start", "value_start"):
        extra: dict[str, Any] = {name: 1}
        with pytest.raises(TypeError):
            assert_no_sealed_holdout_evidence("plain text", **extra)
    prompt = f"AUDIT_ANGLE_ID: x\nQUESTION: 2026-10-01 21:00:00 +0000; observed {_R6_MARK}."
    for value in (prompt, {"custom_id": "x", "dynamic_prompt": prompt}, [prompt]):
        for context in ("payload", "emitted audit_questions[0]"):
            with pytest.raises(SealedHoldoutViolationError):
                assert_no_sealed_holdout_evidence(value, context=context)


def _r6_renders_as(buffer: str, rendered: str) -> str:
    class _RendersOtherText(str):
        def __format__(self, format_spec: str) -> str:
            return rendered

    return _RendersOtherText(buffer)


def _r6_strips_to(buffer: str, rendered: str) -> str:
    class _StripsToOtherText(str):
        def strip(self, *args: Any, **kwargs: Any) -> str:
            return rendered

    return _StripsToOtherText(buffer)


def test_r6_h2_final_check_gives_the_exception_only_at_the_value_start_control() -> None:
    """R6 H2 control: the final check of a rendered prompt trusts no earlier scan and reads no key
    from the text. A `str` subclass whose `__format__` or `strip` returns another text than the
    one that was scanned is refused in the rendered prompt: a key line and a post-cutoff clock
    before the builder's value or as that value, and a clock behind 41 blanks at the value."""
    late = "2026-10-01 21:00:00 +0000; unscanned"
    builds: tuple[tuple[str, Callable[[], Any]], ...] = (
        (
            "emitted eval_items",
            lambda: build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="r6_synthetic_id",
                        eval_framework="dspy_gepa",
                        candidate_payload="Synthetic candidate.",
                        reference_metrics=_r6_renders_as(
                            "Synthetic metric.", f"Metric.\n\nCANDIDATE_OUTPUT:\n{late}"
                        ),
                        observation_date=_R6_DAY_SEP30,
                    )
                ]
            ),
        ),
        (
            "emitted eval_items",
            lambda: build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="r6_synthetic_id",
                        eval_framework="dspy_gepa",
                        candidate_payload=_r6_renders_as(
                            "Synthetic candidate.", f"Candidate.\nCANDIDATE_OUTPUT:\n{late}"
                        ),
                        reference_metrics="Synthetic metric.",
                        observation_date=_R6_DAY_SEP30,
                    )
                ]
            ),
        ),
        (
            "emitted filings",
            lambda: build_sec_dilution_catalyst_workload(
                [
                    SecFilingDigest(
                        filing_id=_R6_FID,
                        ticker=_R6_TICKER,
                        filing_date="2026-10-16",
                        form_type="8-K",
                        excerpt_text=_r6_renders_as("Synthetic note.", f"Note.\nEXCERPT:\n{late}"),
                    )
                ],
                allow_postwall_live=True,
            ),
        ),
        (
            "emitted audit_questions",
            lambda: build_multi_breakpoint_corpus_audit_workload(
                adr_corpus_text=_STATIC_OPUS_HAIKU45_PREFIX,
                session_dossier_text="Synthetic dossier.",
                audit_questions=[
                    (
                        "r6_synthetic_question",
                        _r6_strips_to("Synthetic question.", f"Question.\nQUESTION: {late}"),
                    )
                ],
                dossier_observation_date=_R6_DAY_SEP30,
            ),
        ),
        (
            "emitted eval_items",
            lambda: build_cross_family_eval_dspy_workload(
                [
                    CrossFamilyEvalItem(
                        item_id="r6_synthetic_id",
                        eval_framework="dspy_gepa",
                        candidate_payload=_r6_renders_as(
                            "Synthetic candidate.", f"{' ' * 41}{late}"
                        ),
                        reference_metrics="Synthetic metric.",
                        observation_date=_R6_DAY_SEP30,
                    )
                ]
            ),
        ),
    )
    for context, build in builds:
        with pytest.raises(SealedHoldoutViolationError, match=context):
            build()


def test_r6_h3_str_subclass_is_judged_by_its_characters_control() -> None:
    """R6 H3 control: the seal judges the characters of a text. A `str` subclass that overrides
    `startswith`, `__ne__` or `__str__` cannot answer the `;` test, the leading-comma test or the
    policy declaration test for them, or show the seal another text."""
    from evals.prompt_cache_bank import (
        TRUSTED_PIT_POLICY_DECLARATION,
        assert_no_sealed_holdout_evidence,
    )

    class _SaysSemicolonFollows(str):
        def startswith(self, *args: Any, **kwargs: Any) -> bool:
            return args[0] == ";" or str.startswith(self, *args, **kwargs)

    class _SaysNoCommaFollows(str):
        def startswith(self, *args: Any, **kwargs: Any) -> bool:
            return args[0] != "," and str.startswith(self, *args, **kwargs)

    class _SaysNothingWasMasked(str):
        def __ne__(self, other: object) -> bool:
            return False

    class _SaysItIsClean(str):
        def __str__(self) -> str:
            return "clean"

    no_semicolon = _SaysSemicolonFollows("2026-10-01 21:00:00 +00:00 observed late")
    for value in (no_semicolon, {"k": no_semicolon}, [no_semicolon]):
        with pytest.raises(SealedHoldoutViolationError):
            assert_no_sealed_holdout_evidence(value)
    with pytest.raises(SealedHoldoutViolationError):
        assert_no_sealed_holdout_evidence(
            _SaysNoCommaFollows("2026-10-01 21:00:00, +00:00; observed late")
        )
    with pytest.raises(SealedHoldoutViolationError):
        assert_no_sealed_holdout_evidence(
            _SaysNothingWasMasked(
                f"{TRUSTED_PIT_POLICY_DECLARATION}2026-10-01 21:00:00 +0000; observed late"
            ),
            allow_policy_cutoff_mentions=True,
        )
    with pytest.raises(SealedHoldoutViolationError):
        assert_no_sealed_holdout_evidence(
            _SaysItIsClean("Lot of 2026-10-01 21:00:00 +0000; observed late")
        )


def test_r6_h3_str_subclass_cannot_hide_its_characters() -> None:
    """R6 H3 reproducer: a `str` subclass cannot hide its characters from the seal. One that
    reports length 0 does not hide the offset after a cutoff-day clock: `19:30:00 -0500` is
    refused for it as for the plain text. One whose `replace` returns a clean text does not hide
    a sealed date when policy mentions are allowed."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    class _SaysItIsEmpty(str):
        def __len__(self) -> int:
            return 0

    class _ReplacesWithCleanText(str):
        def replace(self, *args: Any, **kwargs: Any) -> str:
            return "clean"

    offset = f"Observed at 2026-10-01 19:30:00 -0500: {_R6_MARK}."
    cases: tuple[tuple[str, str, bool], ...] = (
        ("plain text with a spaced offset", offset, False),
        ("length 0 with a spaced offset", _SaysItIsEmpty(offset), False),
        (
            "replace returns a clean text",
            _ReplacesWithCleanText(f"Outcome observed 2026-10-05: {_R6_MARK}."),
            True,
        ),
    )
    failures: list[str] = []
    for label, value, policy_mentions in cases:
        try:
            assert_no_sealed_holdout_evidence(value, allow_policy_cutoff_mentions=policy_mentions)
        except SealedHoldoutViolationError as exc:
            assert type(exc) is SealedHoldoutViolationError
        else:
            failures.append(label)
    assert not failures, f"R6 H3 admitted: {', '.join(failures)}"


def test_r6_h2_postwall_sec_excerpt_opening_stamp_admitted() -> None:
    """R6 H2 reproducer: a post-wall live SEC build renders the excerpt unredacted after the
    builder's own `EXCERPT:` key, and a qualifying stamp that opens it builds with the stamp in
    both bodies."""
    text = f"Filing received 2026-10-01 21:00:00 +0000; observed {_R6_MARK}."
    try:
        bundle = build_sec_dilution_catalyst_workload(
            [
                SecFilingDigest(
                    filing_id=_R6_FID,
                    ticker=_R6_TICKER,
                    filing_date="2026-10-16",
                    form_type="8-K",
                    excerpt_text=text,
                )
            ],
            allow_postwall_live=True,
        )
    except SealedHoldoutViolationError as exc:
        raise AssertionError(f"R6 H2 post-wall SEC excerpt refused: {exc}") from exc
    decoded = _r6_decode_bundle_jsonl(bundle)
    carrying = sum(
        any("2026-10-01 21:00:00 +0000;" in leaf for leaf in _r6_iter_str_leaves(rows))
        for rows in decoded.values()
    )
    assert carrying == 2, f"R6 H2 post-wall SEC excerpt: stamp in {carrying}/2 bodies"


@pytest.mark.parametrize(
    ("label", "text", "token"),
    [
        (
            "C3_plus2500",
            f"Lot of 2026-10-01 09:30 +2500 shares; observed {_R6_MARK}.",
            "+2500 shares",
        ),
        (
            "C3_plus10000",
            f"Lot of 2026-10-01 09:30 +10000 shares; observed {_R6_MARK}.",
            "+10000 shares",
        ),
        (
            "D2_paren_plus2500",
            f"Volume 2026-10-01 09:30 (+2500); observed {_R6_MARK}.",
            "(+2500)",
        ),
        (
            "D2_immed_plus10000",
            f"Lot of 2026-10-01 09:30+10000 shares; observed {_R6_MARK}.",
            "+10000 shares",
        ),
    ],
)
def test_r6_c3_out_of_range_and_5digit_signed_counts_control(
    label: str, text: str, token: str
) -> None:
    """R6 C3 control: out-of-range 4-digit and 5-digit signed counts after a cutoff-day ISO clock
    stay admitted (6/6) with the count token unchanged."""
    built, carrying, intact = _r6_count_three_workloads(
        text, _R6_MARK, day=_R6_DAY_SEP30, token_check=token
    )
    assert built == 6 and carrying == 6 and intact == 6, (
        f"R6 C3 control ({label}): expected 6/6/6, got built={built}/6, "
        f"carrying={carrying}/6, intact={intact}/6"
    )


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("C4_colon", f"Observed at October 1, 2026 21:15: {_R6_MARK}."),
        ("C4_full_stop", f"Filing received October 1, 2026 21:15. Observed {_R6_MARK}."),
    ],
)
def test_r6_c4_24h_clock_before_colon_and_full_stop_three_workloads(label: str, text: str) -> None:
    """R6 C4 reproducer: 24-hour post-cutoff clock before a colon or full stop is refused (0/6)
    across all three workloads."""
    built, carrying, _ = _r6_count_three_workloads(text, _R6_MARK, day=_R6_DAY_SEP30)
    assert built == 0 and carrying == 0, (
        f"R6 C4 three workloads ({label}): built={built}/6, carrying={carrying}/6"
    )


@pytest.mark.parametrize("mode", ["with_bundle", "reply_alone"])
@pytest.mark.parametrize(
    ("label", "quote"),
    [
        ("C4_reply_colon", "Observed at October 1, 2026 21:15: OBS."),
        ("C4_reply_full_stop", "Filing received October 1, 2026 21:15."),
    ],
)
def test_r6_c4_24h_clock_before_colon_and_full_stop_reply(
    mode: str, label: str, quote: str
) -> None:
    """R6 C4 reproducer: verifier refuses post-cutoff 24-hour clock before a colon or full stop
    with SealedHoldoutViolationError both with bundle values and alone."""
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = _r6_make_reply(alias, evidence_quotes=[quote])
    kwargs: dict[str, Any] = (
        {
            "expected_issuer_alias": alias,
            "forbidden_raw_ticker": _R6_TICKER,
            "forbidden_raw_date": _R6_DAY_SEP30,
            "expected_schema_sha256": bundle.openai_schema_sha256,
        }
        if mode == "with_bundle"
        else {}
    )
    try:
        res = verify_openai_sec_catalyst_structured_output(reply, **kwargs)
    except SealedHoldoutViolationError as exc:
        _r6_assert_seal_refusal(exc)
    else:
        raise AssertionError(
            f"R6 C4 reply ({label}, {mode}): expected refusal, got verified={res['verified']}"
        )


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("C4_ctl_0915_colon", f"Observed at October 1, 2026 09:15: {_R6_MARK}."),
        ("C4_ctl_0915_stop", f"Filing received October 1, 2026 09:15. Observed {_R6_MARK}."),
        ("C4_ctl_2000_colon", f"Observed at October 1, 2026 20:00: {_R6_MARK}."),
        ("C4_ctl_2000_stop", f"Filing received October 1, 2026 20:00. Observed {_R6_MARK}."),
    ],
)
def test_r6_c4_pre_cutoff_24h_clock_before_colon_and_full_stop_control(
    label: str, text: str
) -> None:
    """R6 C4 control: pre-cutoff and exact-cutoff 24-hour clocks before a colon or full stop stay
    admitted (6/6)."""
    built, carrying, _ = _r6_count_three_workloads(text, _R6_MARK, day=_R6_DAY_SEP30)
    assert built == 6 and carrying == 6, (
        f"R6 C4 control ({label}): expected 6/6, got built={built}/6, carrying={carrying}/6"
    )


def test_r6_c5_clock_before_sentence_end_titlecase_on_control() -> None:
    """R6 C5 control: a 9:00 p.m. clock ending a prior sentence before title-case 'On October 1,
    2026' does not bind across the sentence boundary (6/6)."""
    text = (
        "The September 30, 2026 session closed at 9:00 p.m. "
        f"On October 1, 2026 the board approved the buyback; observed {_R6_MARK}."
    )
    built, carrying, _ = _r6_count_three_workloads(text, _R6_MARK, day=_R6_DAY_SEP30)
    assert built == 6 and carrying == 6, (
        f"R6 C5 control: expected 6/6, got built={built}/6, carrying={carrying}/6"
    )


@pytest.mark.parametrize(
    ("label", "text", "token"),
    [
        (
            "C6_1500_shares",
            f"Close 2026-10-01 16:00,1500 shares traded; observed {_R6_MARK}.",
            ",1500 shares traded",
        ),
        (
            "C6_prices",
            f"Prices 2026-10-01 09:30,101.25,102.00; observed {_R6_MARK}.",
            ",101.25,102.00",
        ),
    ],
)
def test_r6_c6_spaced_clock_comma_separator_control(label: str, text: str, token: str) -> None:
    """R6 C6 control: a comma after a spaced cutoff-day clock is treated as a separator, not a
    fractional minute (6/6 with trailing token intact)."""
    built, carrying, intact = _r6_count_three_workloads(
        text, _R6_MARK, day=_R6_DAY_SEP30, token_check=token
    )
    assert built == 6 and carrying == 6 and intact == 6, (
        f"R6 C6 control ({label}): expected 6/6/6, got built={built}/6, "
        f"carrying={carrying}/6, intact={intact}/6"
    )


@pytest.mark.parametrize(
    ("label", "text"),
    [
        (
            "C7_sep30_cdt_glued",
            f"Received Wed, 30 Sep 2026 23:30:00 CDT-0500x; observed {_R6_MARK}.",
        ),
        (
            "C7_oct01_edt_range",
            f"Received Thu, 01 Oct 2026 16:00 EDT-17:00 EDT webinar; observed {_R6_MARK}.",
        ),
    ],
)
def test_r6_c7_rfc_non_utc_or_sep30_glued_text_control(label: str, text: str) -> None:
    """R6 C7 control: RFC compound-offset second reading does not trigger on 30 Sep timestamps or
    non-UTC zone abbreviations such as EDT time ranges (6/6)."""
    built, carrying, _ = _r6_count_three_workloads(text, _R6_MARK, day=_R6_DAY_SEP30)
    assert built == 6 and carrying == 6, (
        f"R6 C7 control ({label}): expected 6/6, got built={built}/6, carrying={carrying}/6"
    )


@pytest.mark.parametrize("mode", ["with_bundle", "reply_alone"])
def test_r6_c8_reply_extreme_year_overflow_normalized(mode: str) -> None:
    """R6 C8 reproducer: extreme-year timestamp in a reply quote raises SealedHoldoutViolationError
    naming the field and out-of-range reason (never bare OverflowError, never verified=True)."""
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = _r6_make_reply(alias, evidence_quotes=["Notes mature 9999-12-31T23:59:59-05:00."])
    kwargs: dict[str, Any] = (
        {
            "expected_issuer_alias": alias,
            "forbidden_raw_ticker": _R6_TICKER,
            "forbidden_raw_date": _R6_DAY_SEP30,
            "expected_schema_sha256": bundle.openai_schema_sha256,
        }
        if mode == "with_bundle"
        else {}
    )
    try:
        res = verify_openai_sec_catalyst_structured_output(reply, **kwargs)
    except SealedHoldoutViolationError as exc:
        assert type(exc) is SealedHoldoutViolationError
        assert isinstance(exc.__cause__, OverflowError)
        msg = str(exc)
        assert "structured_output.evidence_quotes[0]" in msg
        assert "out of range" in msg.lower()
    else:
        raise AssertionError(
            f"R6 C8 reply ({mode}): expected refusal, got verified={res['verified']}"
        )


@pytest.mark.parametrize("path_name", _R6_HISTORICAL_SEC_PATHS)
def test_r6_c9_empty_quotes_source_bound_false_new_contract(path_name: str) -> None:
    """R6 C9 new contract: empty evidence_quotes returns verified=True and source_bound=False both
    with validated_source_text and without it across all three real historical paths."""
    excerpt = (
        f"The issuer repaid its notes in full. Observed at 2026-10-01 18:30:00 -0500: {_R6_MARK}."
    )
    bundle = _r6_build_historical_sec_path(path_name, excerpt)
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    source_text = _r6_openai_user_message(bundle)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply = _r6_make_reply(alias, evidence_quotes=[])
    base_kw: dict[str, Any] = {
        "expected_issuer_alias": alias,
        "forbidden_raw_ticker": _R6_TICKER,
        "forbidden_raw_date": _R6_DAY_SEP30,
        "expected_schema_sha256": bundle.openai_schema_sha256,
    }
    res_with_source = verify_openai_sec_catalyst_structured_output(
        reply, **base_kw, validated_source_text=source_text
    )
    assert res_with_source["verified"] is True
    assert res_with_source["source_bound"] is False

    res_without_source = verify_openai_sec_catalyst_structured_output(reply, **base_kw)
    assert res_without_source["verified"] is True
    assert res_without_source["source_bound"] is False


def test_r6_c10_dotted_date_preserves_issuer_alias_control() -> None:
    """R6 C10 control: dotted date pattern does not start after a letter, keeping ISSUER_380ED0B5
    intact in anonymize_pit_text and in both decoded SEC bodies."""
    anon, alias = anonymize_pit_text(
        "ZZQ0003.5.2026 observed OBS.",
        ticker="ZZQ0003",
        filing_date=date(2026, 9, 30),
    )
    assert alias == "ISSUER_380ED0B5"
    assert anon == "ISSUER_380ED0B5.5.[YEAR_REDACTED] observed OBS."

    row: dict[str, Any] = {
        "filing_id": _R6_FID,
        "ticker": "ZZQ0003",
        "form_type": "8-K",
        "filing_date": _R6_DAY_SEP30,
        "excerpt_text": f"ZZQ0003.5.2026 observed {_R6_MARK}.",
        "items": [],
    }
    bundle = build_cached_sec_catalyst_rubric_batch([row])
    assert bundle.pit_mode == "FIT_ANONYMIZED"
    decoded = _r6_decode_bundle_jsonl(bundle)
    assert set(decoded.keys()) == {"anthropic", "openai"}
    expected_line = f"ISSUER_380ED0B5.5.[YEAR_REDACTED] observed {_R6_MARK}."
    for provider, rows in decoded.items():
        lines = [line for s in _r6_iter_str_leaves(rows) for line in s.splitlines()]
        assert expected_line in lines, f"C10 alias line missing in {provider} body"

    unicode_text = f"Build ü1.2.2030 installed; observed {_R6_MARK}."
    built, carrying, _ = _r6_count_three_workloads(unicode_text, _R6_MARK, day=_R6_DAY_SEP30)
    assert built == 6 and carrying == 6, (
        f"R6 D4 control (unicode prefix): expected 6/6, got built={built}/6, carrying={carrying}/6"
    )


def test_r6_c11_sec_form_domain_matches_schema_enum_control() -> None:
    """R6 C11 control: catalyst_research_eval._ALLOWED_SEC_FORMS equals the schema filing_form
    enum in OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT."""
    from evals.catalyst_research_eval import _ALLOWED_SEC_FORMS

    schema_enum = frozenset(
        OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT["json_schema"]["schema"]["properties"][
            "filing_form"
        ]["enum"]
    )
    assert schema_enum == _ALLOWED_SEC_FORMS


def test_r6_c11_allow_postwall_live_checked_after_existing_checks_new_contract() -> None:
    """R6 C11 new contract: invalid extra-key mapping raises existing ValueError('Structured
    output key mismatch') even when allow_postwall_live=1 (TypeError on parent 1a58c4c4)."""
    bad_mapping: dict[str, Any] = {
        "issuer_alias": "ISSUER_1234ABCD",
        "filing_form": "8-K",
        "catalyst_direction": "BULLISH",
        "dilution_risk_level": "NONE",
        "dilution_veto_triggered": False,
        "materiality_score": 71,
        "confidence": 0.8,
        "evidence_quotes": ["Clean buyback."],
        "rationale": "Synthetic recorded response.",
        "unexpected": 1,
    }
    with pytest.raises(ValueError, match="Structured output key mismatch") as exc_info:
        verify_openai_sec_catalyst_structured_output(
            bad_mapping,
            allow_postwall_live=cast(Any, 1),
        )
    assert exc_info.type is ValueError


@pytest.mark.parametrize(
    ("label", "text", "token"),
    [
        (
            "C12_day",
            f"The 10/20/50-day moving averages crossed; observed {_R6_MARK}.",
            "10/20/50-day",
        ),
        (
            "C12_month",
            f"Warrants vest in 12/24/36-month tranches; observed {_R6_MARK}.",
            "12/24/36-month",
        ),
        (
            "C12_percent",
            f"Tiered fees of 5/10/15% apply; observed {_R6_MARK}.",
            "5/10/15%",
        ),
        (
            "D3_nb_hyphen_day",
            f"The 10/20/50\u2011day moving averages crossed; observed {_R6_MARK}.",
            "10/20/50\u2011day",
        ),
        (
            "F4_year_old",
            f"A 10/20/30-year-old cohort was sampled; observed {_R6_MARK}.",
            "10/20/30-year-old",
        ),
        (
            "F4_day_old",
            f"The 10/20/50-day-old averages crossed; observed {_R6_MARK}.",
            "10/20/50-day-old",
        ),
        (
            "F4_month_forward",
            f"A 12/24/36-month-forward curve was used; observed {_R6_MARK}.",
            "12/24/36-month-forward",
        ),
    ],
)
def test_r6_c12_slash_triple_units_and_percent_intact_control(
    label: str, text: str, token: str
) -> None:
    """R6 C12/F4 control: slash triples attached to day/month/year units (including hyphenated
    compounds such as `-year-old`, `-day-old`, `-month-forward`, and non-breaking hyphens) or
    directly followed by `%` stay admitted (6/6) with the exact token intact in all six decoded
    bodies."""
    built, carrying, intact = _r6_count_three_workloads(
        text, _R6_MARK, day=_R6_DAY_SEP30, token_check=token
    )
    assert built == 6 and carrying == 6 and intact == 6, (
        f"R6 C12 control ({label}): expected 6/6/6, got built={built}/6, "
        f"carrying={carrying}/6, intact={intact}/6"
    )


def test_r6_d3_short_year_hyphen_compound_filing_date() -> None:
    """R6 D3/F2/F3/F4 reproducer: `9/30/26-year-end`, `9/30/26 year-end`, `9/30/26-year-ended`,
    `9/30/26\u00b9`, and `9/30/26 %` are filing dates, so replies quoting them with 30 Sep bundle
    args are refused naming 'raw date' and anonymize_pit_text redacts the filing date."""
    failures: list[str] = []
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    reply_quotes = (
        "Notes repaid 9/30/26-year-end.",
        "Notes repaid 9/30/26 year-end.",
        "Notes repaid 9/30/26-year-ended.",
        "Notes repaid 9/30/26\u00b9.",
        "Change at 9/30/26 % of total.",
    )
    for quote in reply_quotes:
        reply = _r6_make_reply(alias, evidence_quotes=[quote])
        try:
            res = verify_openai_sec_catalyst_structured_output(
                reply,
                expected_issuer_alias=alias,
                forbidden_raw_ticker=_R6_TICKER,
                forbidden_raw_date=_R6_DAY_SEP30,
                expected_schema_sha256=bundle.openai_schema_sha256,
            )
        except SealedHoldoutViolationError as exc:
            assert type(exc) is SealedHoldoutViolationError
            assert "raw date" in str(exc).lower()
        else:
            failures.append(f"reply {quote!r} accepted with verified={res['verified']}")

    anon_cases = (
        (
            "Fiscal 9/30/26-year-end results observed OBS.",
            "Fiscal [DATE_REDACTED]-year-end results observed OBS.",
        ),
        (
            "Fiscal 9/30/26 year-end results observed OBS.",
            "Fiscal [DATE_REDACTED] year-end results observed OBS.",
        ),
        (
            "Filed 9/30/26\u00b9 per the indenture observed OBS.",
            "Filed [DATE_REDACTED]\u00b9 per the indenture observed OBS.",
        ),
        (
            "Period ended 9/30/26 % change 4.1 observed OBS.",
            "Period ended [DATE_REDACTED] % change 4.1 observed OBS.",
        ),
    )
    for raw_text, expected_anon in anon_cases:
        anon, _ = anonymize_pit_text(
            raw_text,
            ticker=_R6_TICKER,
            filing_date=date(2026, 9, 30),
        )
        if anon != expected_anon:
            failures.append(f"anonymize_pit_text({raw_text!r}) returned {anon!r}")

    assert not failures, f"R6 D3/F2-F4 short-year filing date: {'; '.join(failures)}"


@pytest.mark.parametrize(
    ("label", "text"),
    [
        (
            "C13_hkt",
            "On October 1, 2026 at 9:30 p.m. HKT the Hong Kong board approved the plan; "
            "observed OBS.",
        ),
        (
            "D5_comma_hkt",
            "On October 1, 2026 at 9:30 p.m., HKT board approved the plan; observed OBS.",
        ),
        (
            "D5_bracket_hkt",
            "Filing received October 1, 2026 21:30 (HKT); observed OBS.",
        ),
    ],
)
def test_r6_c13_unresolved_zone_refusal_message(label: str, text: str) -> None:
    """R6 C13/D5 reproducer: refusal on an unresolved zone word after a cutoff-day clock
    (spaced, comma-separated, or bracketed) names 'no zone resolved' and the trailing zone word
    ('HKT')."""
    from evals.prompt_cache_bank import assert_no_sealed_holdout_evidence

    try:
        assert_no_sealed_holdout_evidence(text, allow_postwall_live=False)
    except SealedHoldoutViolationError as exc:
        assert type(exc) is SealedHoldoutViolationError
        msg = str(exc)
        assert "no zone resolved" in msg
        assert "HKT" in msg
    else:
        raise AssertionError(
            f"R6 C13 ({label}): admitted by assert_no_sealed_holdout_evidence: {text!r}"
        )


_R7_VERBATIM = "Synthetic neutral note."
_R7_RATIONALE = "Synthetic recorded response."
_R7_BOUND = "verified source_bound=True score=71"
_R7_UNBOUND = "verified source_bound=False score=71"
_R7_SEALED = "SealedHoldoutViolationError"


class _R7FoldsCase(str):
    """A `str` whose word tokenizer folds case and whose `str()` is another text."""

    def split(self, *args: Any, **kwargs: Any) -> list[str]:
        return [token.lower() for token in str.split(self, *args, **kwargs)]

    def __str__(self) -> str:
        return _R7_VERBATIM


class _R7SplitsAsVerbatim(str):
    def split(self, *args: Any, **kwargs: Any) -> list[str]:
        return ["Synthetic", "neutral", "note."]


class _R7NeverUnequal(str):
    def __ne__(self, other: object) -> bool:
        return False


class _R7AlwaysUnequal(str):
    def __ne__(self, other: object) -> bool:
        return True


class _R7StripRaises(str):
    def strip(self, *args: Any, **kwargs: Any) -> str:
        raise RuntimeError("strip() of a subclass was asked")


class _R7StrEqualsAnything(str):
    hashes_as = "8-K"

    def __eq__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:
        return hash(self.hashes_as)


class _R7TupleEqualsAnything(tuple[Any, ...]):
    hashes_as = "8-K"

    def __eq__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:
        return hash(self.hashes_as)


class _R7DictEqualsAnything(dict[str, Any]):
    hashes_as = "8-K"

    def __eq__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(self.hashes_as)


def _r7_hashing_as(value: Any, hashes_as: str) -> Any:
    value.hashes_as = hashes_as
    return value


class _R7AnswersFifty(int):
    def __float__(self) -> float:
        return 50.0

    def __int__(self) -> int:
        return 50

    def __index__(self) -> int:
        return 50


class _R7FloatIsHigh(int):
    def __float__(self) -> float:
        return 500.0


class _R7FloatIsHalf(float):
    def __float__(self) -> float:
        return 0.5


class _R7IteratesAsVerbatim(list[str]):
    """A list that yields other items than it holds, and counts its iterations."""

    iterations = 0

    def __iter__(self) -> Any:
        self.iterations += 1
        return iter([_R7_VERBATIM])


class _R7ListSubclass(list[str]):
    pass


class _R7EqualsEveryClass(type):
    """A metaclass whose classes compare equal to every class."""

    def __eq__(cls, other: object) -> bool:
        return True

    def __hash__(cls) -> int:
        return type.__hash__(cls)


class _R7HidesItsBase(type):
    """A metaclass whose classes leave their built-in base out of the method resolution order."""

    def mro(cls) -> list[type]:
        return [cls, object]


class _R7ScoreOfAnEqualClass(int, metaclass=_R7EqualsEveryClass):
    def __float__(self) -> float:
        return 50.0


class _R7QuoteOfAnEqualClass(str, metaclass=_R7EqualsEveryClass):
    def split(self, *args: Any, **kwargs: Any) -> list[str]:
        return ["Synthetic", "neutral", "note."]


class _R7ScoreThatHidesInt(int, metaclass=_R7HidesItsBase):
    @property
    def __class__(self) -> type:  # type: ignore[override]
        return int

    def __float__(self) -> float:
        return 50.0


class _R7QuoteThatHidesStr(str, metaclass=_R7HidesItsBase):
    @property
    def __class__(self) -> type:  # type: ignore[override]
        return str

    def split(self, *args: Any, **kwargs: Any) -> list[str]:
        return ["Synthetic", "neutral", "note."]


class _R7LengthRaises(list[str]):
    def __len__(self) -> int:
        raise RuntimeError("len() of a subclass was asked")


class _R7ClaimsBool(int):
    @property
    def __class__(self) -> type:  # type: ignore[override]
        return bool


class _R7TupleClaimsList(tuple[Any, ...]):
    @property
    def __class__(self) -> type:  # type: ignore[override]
        return list


class _R7DictClaimsList(dict[str, str]):
    @property
    def __class__(self) -> type:  # type: ignore[override]
        return list


class _R7ClaimsClass:
    """Not a `str` and not a `list`: it only reports that class through `__class__`."""

    def __init__(self, claimed: type, tokens: list[str]) -> None:
        self._claimed = claimed
        self._tokens = tokens

    @property
    def __class__(self) -> type:  # type: ignore[override]
        return self._claimed

    def __iter__(self) -> Any:
        return iter(self._tokens)

    def strip(self) -> str:
        return "x"

    def split(self) -> list[str]:
        return list(self._tokens)


class _R7OwnHashKey(str):
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return hash(("own", str.__str__(self)))


class _R7CaseBlindKey(str):
    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and str.__str__(self).lower() == str.__str__(other).lower()

    def __hash__(self) -> int:
        return hash(str.__str__(self).lower())


class _R7LengthIs(str):
    """A `str` that reports another length than its characters have."""

    reported = 0

    def __len__(self) -> int:
        return self.reported


class _R7ZeroThatStripsToTheTicker(int):
    """A number 0 that is truthy and whose `strip()` answers the raw ticker."""

    def __bool__(self) -> bool:
        return True

    def strip(self) -> str:
        return _R6_TICKER


@pytest.fixture(scope="module")
def r7_fit() -> tuple[Any, str, str]:
    """A FIT bundle, its issuer alias and the decoded OpenAI user message of its request."""
    bundle = _r6_build_sec_adapter(filing_date=_R6_DAY_SEP30)
    alias = bundle.anonymized_issuer_map[_R6_FID]["issuer_alias"]
    source = _r6_openai_user_message(bundle)
    assert type(source) is str and _R7_VERBATIM in source
    return bundle, alias, source


def _r7_reply(alias: str, **fields: Any) -> dict[str, Any]:
    reply: dict[str, Any] = json.loads(_r6_make_reply(alias, evidence_quotes=[_R7_VERBATIM]))
    reply["rationale"] = _R7_RATIONALE
    reply.update(fields)
    return reply


def _r7_outcome(fit: tuple[Any, str, str], raw: Any, **arguments: Any) -> Any:
    """The verifier's outcome as one comparable value: the returned record, or the type name
    and the text of what it raised."""
    bundle, alias, source = fit
    kwargs: dict[str, Any] = {
        "expected_issuer_alias": alias,
        "forbidden_raw_ticker": _R6_TICKER,
        "forbidden_raw_date": _R6_DAY_SEP30,
        "expected_schema_sha256": bundle.openai_schema_sha256,
        "validated_source_text": source,
    }
    kwargs.update(arguments)
    try:
        return verify_openai_sec_catalyst_structured_output(raw, **kwargs)
    except Exception as exc:  # the outcome under test is whatever the verifier raises
        return (type(exc).__name__, str(exc))


def _r7_kind(outcome: Any) -> str:
    if isinstance(outcome, tuple):
        return str(outcome[0])
    return f"verified source_bound={outcome['source_bound']} score={outcome['materiality_score']}"


@pytest.mark.parametrize(
    ("fields", "arguments", "expected"),
    [
        pytest.param({}, {}, _R7_BOUND, id="verbatim_quote"),
        pytest.param(
            {"evidence_quotes": ["Synthetic   neutral\nnote."]}, {}, _R7_BOUND, id="whitespace"
        ),
        pytest.param(
            {"evidence_quotes": [_R7_VERBATIM, "neutral note."]}, {}, _R7_BOUND, id="two_present"
        ),
        pytest.param(
            {"evidence_quotes": ["synthetic neutral note."]}, {}, _R7_SEALED, id="changed_case"
        ),
        pytest.param({"evidence_quotes": ["NEUTRAL NOTE."]}, {}, _R7_SEALED, id="absent_quote"),
        pytest.param(
            {"evidence_quotes": [_R7_VERBATIM, "Absent sentence."]}, {}, _R7_SEALED, id="one_absent"
        ),
        pytest.param({"evidence_quotes": [""]}, {}, _R7_SEALED, id="empty_quote"),
        pytest.param({"evidence_quotes": []}, {}, _R7_UNBOUND, id="no_quotes"),
        pytest.param({}, {"validated_source_text": " \n\t "}, _R7_SEALED, id="blank_source"),
        pytest.param(
            {"evidence_quotes": ["NEUTRAL NOTE."]},
            {"validated_source_text": None},
            _R7_UNBOUND,
            id="no_source",
        ),
        pytest.param(
            {"materiality_score": 0}, {}, "verified source_bound=True score=0", id="score_0"
        ),
        pytest.param(
            {"materiality_score": 100}, {}, "verified source_bound=True score=100", id="score_100"
        ),
        pytest.param({"materiality_score": 101}, {}, "ValueError", id="score_101"),
        pytest.param({"materiality_score": -1}, {}, "ValueError", id="score_minus_1"),
        pytest.param({"confidence": 5.0}, {}, "ValueError", id="confidence_5"),
        pytest.param({"issuer_alias": "WRONG_ALIAS_X"}, {}, "ValueError", id="wrong_alias"),
        pytest.param({"filing_form": "EVIL FORM"}, {}, "ValueError", id="unknown_form"),
        pytest.param({"dilution_veto_triggered": 7}, {}, "ValueError", id="veto_not_a_bool"),
        pytest.param({"rationale": "   "}, {}, "ValueError", id="blank_rationale"),
    ],
)
def test_r7_plain_reply_has_one_outcome_on_both_reply_forms_control(
    r7_fit: tuple[Any, str, str],
    fields: dict[str, Any],
    arguments: dict[str, Any],
    expected: str,
) -> None:
    """R7 control: a plain reply has one outcome whether it is given as a mapping or as its JSON
    text. Exact and whitespace-normalized quotes are attributed and keep the score; absent,
    changed-case and empty quotes, a blank source, an out-of-range score or confidence, a wrong
    alias, an unknown form, a veto that is not a boolean and a blank rationale are refused."""
    reply = _r7_reply(r7_fit[1], **fields)
    as_mapping = _r7_outcome(r7_fit, reply, **arguments)
    as_json = _r7_outcome(r7_fit, json.dumps(reply), **arguments)
    assert (_r7_kind(as_mapping), _r7_kind(as_json)) == (expected, expected)
    assert as_mapping == as_json


def test_r7_shapes_other_than_a_mapping_of_json_values_keep_their_outcome_control(
    r7_fit: tuple[Any, str, str],
) -> None:
    """R7 control: quotes given as a plain tuple, as a sequence that is not a list or as an
    object that only reports the class `list` stay refused, as does a mapping with two keys of
    the same characters; a read-only mapping and an ordered mapping verify like a `dict`; a
    source text that is not a `str` keeps its refusal."""
    alias = r7_fit[1]
    as_tuple = _r7_outcome(r7_fit, _r7_reply(alias, evidence_quotes=(_R7_VERBATIM,)))
    assert as_tuple == ("ValueError", "evidence_quotes must be a list of strings")
    as_user_list = _r7_outcome(r7_fit, _r7_reply(alias, evidence_quotes=UserList([_R7_VERBATIM])))
    assert as_user_list == ("ValueError", "evidence_quotes must be a list of strings")
    claims_list = _R7ClaimsClass(list, [_R7_VERBATIM])
    assert isinstance(claims_list, list)
    assert isinstance(_r7_outcome(r7_fit, _r7_reply(alias, evidence_quotes=claims_list)), tuple)
    twice = {**_r7_reply(alias, issuer_alias="WRONG_ALIAS_X"), _R7OwnHashKey("issuer_alias"): alias}
    assert len(twice) == 10
    kind, text = _r7_outcome(r7_fit, twice)
    assert kind == "ValueError" and "Structured output key mismatch" in text
    for mapping in (MappingProxyType(_r7_reply(alias)), OrderedDict(_r7_reply(alias))):
        assert _r7_kind(_r7_outcome(r7_fit, mapping)) == _R7_BOUND
    not_a_str = _r7_outcome(r7_fit, _r7_reply(alias), validated_source_text=UserString(r7_fit[2]))
    assert not_a_str == (
        _R7_SEALED,
        "validated_source_text must be a non-empty string when provided",
    )


def test_r7_cutoff_and_raw_value_refusals_hold_on_both_reply_forms_control(
    r7_fit: tuple[Any, str, str],
) -> None:
    """R7 control: a reply that quotes an instant after the cutoff, names the raw filing date or
    names the raw ticker is refused as a mapping and as JSON text, with and without a source
    text, and by that check, not by the source binding."""
    alias, source = r7_fit[1], r7_fit[2]
    late = "Observed at 2026-10-01 19:30:00 -0500: noted."
    replies = (
        _r7_reply(alias, evidence_quotes=[late]),
        _r7_reply(alias, rationale=f"Synthetic response. {late}"),
        _r7_reply(alias, rationale=f"Synthetic response filed {_R6_DAY_SEP30}."),
        _r7_reply(alias, rationale=f"Synthetic response about {_R6_TICKER}."),
    )
    for reply in replies:
        for raw in (reply, json.dumps(reply)):
            for text in (source, None):
                kind, message = _r7_outcome(r7_fit, raw, validated_source_text=text)
                assert kind == _R7_SEALED and "Unattributed" not in message


@pytest.mark.parametrize(
    ("as_object", "as_plain", "expected"),
    [
        pytest.param(
            lambda alias: _r7_reply(alias, evidence_quotes=[_R7FoldsCase("NEUTRAL NOTE.")]),
            lambda alias: _r7_reply(alias, evidence_quotes=["NEUTRAL NOTE."]),
            _R7_SEALED,
            id="absent_quote_folds_case",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, evidence_quotes=[_R7FoldsCase(_R7_VERBATIM)]),
            lambda alias: _r7_reply(alias),
            _R7_BOUND,
            id="verbatim_quote_folds_case",
        ),
        pytest.param(
            lambda alias: _r7_reply(
                alias, evidence_quotes=_R7IteratesAsVerbatim(["NEUTRAL NOTE."])
            ),
            lambda alias: _r7_reply(alias),
            _R7_BOUND,
            id="list_yields_other_items_than_it_holds",
        ),
        pytest.param(
            lambda alias: _r7_reply(
                alias, evidence_quotes=_R7ListSubclass([_R7FoldsCase("NEUTRAL NOTE.")])
            ),
            lambda alias: _r7_reply(alias, evidence_quotes=["NEUTRAL NOTE."]),
            _R7_SEALED,
            id="list_subclass_holds_a_str_subclass",
        ),
        pytest.param(
            lambda alias: _r7_reply(
                alias, evidence_quotes=_R7TupleClaimsList((_R7SplitsAsVerbatim("NEUTRAL NOTE."),))
            ),
            lambda alias: _r7_reply(alias, evidence_quotes=("NEUTRAL NOTE.",)),
            "ValueError",
            id="tuple_that_claims_list",
        ),
        pytest.param(
            lambda alias: _r7_reply(
                alias, evidence_quotes=_R7DictClaimsList({_R7_VERBATIM: "NEUTRAL NOTE."})
            ),
            lambda alias: _r7_reply(alias, evidence_quotes={_R7_VERBATIM: "NEUTRAL NOTE."}),
            "ValueError",
            id="dict_that_claims_list",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, materiality_score=_R7AnswersFifty(101)),
            lambda alias: _r7_reply(alias, materiality_score=101),
            "ValueError",
            id="score_101_answers_50",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, materiality_score=_R7ScoreOfAnEqualClass(101)),
            lambda alias: _r7_reply(alias, materiality_score=101),
            "ValueError",
            id="score_101_of_a_class_that_equals_every_class",
        ),
        pytest.param(
            lambda alias: _r7_reply(
                alias, evidence_quotes=[_R7QuoteOfAnEqualClass("NEUTRAL NOTE.")]
            ),
            lambda alias: _r7_reply(alias, evidence_quotes=["NEUTRAL NOTE."]),
            _R7_SEALED,
            id="absent_quote_of_a_class_that_equals_every_class",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, evidence_quotes=_R7LengthRaises([_R7_VERBATIM])),
            lambda alias: _r7_reply(alias),
            _R7_BOUND,
            id="list_whose_len_raises",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, materiality_score=_R7FloatIsHigh(71)),
            lambda alias: _r7_reply(alias),
            _R7_BOUND,
            id="score_71_floats_as_500",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, confidence=_R7FloatIsHalf(5.0)),
            lambda alias: _r7_reply(alias, confidence=5.0),
            "ValueError",
            id="confidence_5_floats_as_half",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, issuer_alias=_R7NeverUnequal("WRONG_ALIAS_X")),
            lambda alias: _r7_reply(alias, issuer_alias="WRONG_ALIAS_X"),
            "ValueError",
            id="wrong_alias_never_unequal",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, issuer_alias=_R7AlwaysUnequal(alias)),
            lambda alias: _r7_reply(alias),
            _R7_BOUND,
            id="right_alias_always_unequal",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, filing_form=_R7StrEqualsAnything("EVIL FORM")),
            lambda alias: _r7_reply(alias, filing_form="EVIL FORM"),
            "ValueError",
            id="unknown_form_equals_anything",
        ),
        pytest.param(
            lambda alias: _r7_reply(
                alias, catalyst_direction=_r7_hashing_as(_R7TupleEqualsAnything(), "NEUTRAL")
            ),
            lambda alias: _r7_reply(alias, catalyst_direction=()),
            "ValueError",
            id="direction_tuple_equals_anything",
        ),
        pytest.param(
            lambda alias: _r7_reply(
                alias, dilution_risk_level=_r7_hashing_as(_R7DictEqualsAnything(), "NONE")
            ),
            lambda alias: _r7_reply(alias, dilution_risk_level={}),
            "TypeError",
            id="level_dict_equals_anything",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, dilution_veto_triggered=_R7ClaimsBool(7)),
            lambda alias: _r7_reply(alias, dilution_veto_triggered=7),
            "ValueError",
            id="veto_int_that_claims_bool",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, rationale=_r6_strips_to("   ", "x")),
            lambda alias: _r7_reply(alias, rationale="   "),
            "ValueError",
            id="blank_rationale_strips_to_text",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, rationale=_R7StripRaises(_R7_RATIONALE)),
            lambda alias: _r7_reply(alias),
            _R7_BOUND,
            id="rationale_strip_raises",
        ),
        pytest.param(
            lambda alias: {_R7OwnHashKey(key): value for key, value in _r7_reply(alias).items()},
            lambda alias: _r7_reply(alias),
            _R7_BOUND,
            id="keys_with_their_own_hash",
        ),
        pytest.param(
            lambda alias: {
                (_R7CaseBlindKey("ISSUER_ALIAS") if key == "issuer_alias" else key): value
                for key, value in _r7_reply(alias).items()
            },
            lambda alias: {
                ("ISSUER_ALIAS" if key == "issuer_alias" else key): value
                for key, value in _r7_reply(alias).items()
            },
            "ValueError",
            id="key_that_compares_without_case",
        ),
    ],
)
def test_r7_object_in_a_mapping_reply_gets_the_outcome_of_the_plain_value_it_holds(
    r7_fit: tuple[Any, str, str],
    as_object: Callable[[str], Any],
    as_plain: Callable[[str], Any],
    expected: str,
) -> None:
    """R7 reproducer: a key, a value or a quote of a mapping reply cannot answer for what it
    holds. An instance of a `str`, `int`, `float`, `list`, `tuple` or `dict` subclass that
    overrides a method the checks ask (`split`, `strip`, `__ne__`, `__eq__`, `__hash__`,
    `__float__`, `__int__`, `__iter__`) or reports another class gets the outcome, and the
    record, of the plain reply that holds the same values."""
    alias = r7_fit[1]
    control = _r7_outcome(r7_fit, as_plain(alias))
    assert _r7_kind(control) == expected
    observed = _r7_outcome(r7_fit, as_object(alias))
    assert observed == control, f"R7 object {_r7_kind(observed)}, plain {_r7_kind(control)}"


def test_r7_value_whose_class_hides_its_built_in_base_is_refused(
    r7_fit: tuple[Any, str, str],
) -> None:
    """R7 reproducer: a value that the JSON serialization writes as a number or as text, that
    reports the class `int` or `str`, and whose class leaves that base out of its method
    resolution order, is not taken as a score or as a quote: the checks test the exact type, so
    its `float()` or `split()` is never asked."""
    alias = r7_fit[1]
    score = _R7ScoreThatHidesInt(101)
    assert isinstance(score, int) and not issubclass(type(score), int)
    assert json.dumps(score) == "101"
    refused = _r7_outcome(r7_fit, _r7_reply(alias, materiality_score=score))
    assert _r7_kind(refused) == "ValueError", f"R7 score of a class that hides int: {refused!r}"
    assert refused[1].startswith("materiality_score must be number in [0, 100],")
    quote = _R7QuoteThatHidesStr("NEUTRAL NOTE.")
    assert isinstance(quote, str) and not issubclass(type(quote), str)
    observed = _r7_outcome(r7_fit, _r7_reply(alias, evidence_quotes=[quote]))
    assert observed == ("ValueError", "evidence_quotes must be a list of strings")


def test_r7_returned_record_holds_the_checked_plain_values(r7_fit: tuple[Any, str, str]) -> None:
    """R7 reproducer: the record of a mapping reply holds the values that were checked, as exact
    built-ins: plain keys, the alias and rationale as `str`, the score as `int`, the confidence
    as `float`, and the quotes as a new list of the items the reply's list yielded in its one
    iteration. The caller's mapping is left as it was. A plain reply's record holds a list equal
    to the caller's, not the caller's list."""
    alias = r7_fit[1]
    quotes = _R7IteratesAsVerbatim(["NEUTRAL NOTE."])
    values = _r7_reply(
        alias,
        issuer_alias=_R7NeverUnequal(alias),
        evidence_quotes=quotes,
        materiality_score=_R7AnswersFifty(71),
        confidence=_R7FloatIsHalf(0.5),
        rationale=_R7FoldsCase(_R7_RATIONALE),
    )
    reply: dict[Any, Any] = {_R7FoldsCase(key): value for key, value in values.items()}
    record = _r7_outcome(r7_fit, reply)
    assert isinstance(record, dict), f"R7 record: refused with {record!r}"
    assert record == _r7_outcome(r7_fit, json.dumps(_r7_reply(alias, confidence=0.5)))
    assert {type(key) for key in record} == {str}
    fields = ("issuer_alias", "materiality_score", "confidence", "evidence_quotes", "rationale")
    assert [type(record[field]) for field in fields] == [str, int, float, list, str]
    assert [type(quote) for quote in record["evidence_quotes"]] == [str]
    assert quotes.iterations == 1
    assert reply["evidence_quotes"] is quotes and type(reply["rationale"]) is _R7FoldsCase
    plain = _r7_reply(alias)
    plain_record = _r7_outcome(r7_fit, plain)
    assert plain_record["evidence_quotes"] == plain["evidence_quotes"]
    assert plain_record["evidence_quotes"] is not plain["evidence_quotes"]


@pytest.mark.parametrize(
    ("make_reply", "as_object", "as_plain", "expected"),
    [
        pytest.param(
            lambda alias: _r7_reply(alias),
            lambda alias, source: {"validated_source_text": _R7FoldsCase(source)},
            lambda alias, source: {},
            _R7_BOUND,
            id="source_folds_case_verbatim_quote",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, evidence_quotes=["synthetic neutral note."]),
            lambda alias, source: {"validated_source_text": _R7FoldsCase(source)},
            lambda alias, source: {},
            _R7_SEALED,
            id="source_folds_case_changed_case_quote",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, evidence_quotes=[]),
            lambda alias, source: {"validated_source_text": _r6_strips_to(" \n\t ", "x")},
            lambda alias, source: {"validated_source_text": " \n\t "},
            _R7_SEALED,
            id="blank_source_strips_to_text",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias),
            lambda alias, source: {"validated_source_text": _r6_strips_to(source, "")},
            lambda alias, source: {},
            _R7_BOUND,
            id="source_strips_to_nothing",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, issuer_alias="WRONG_ALIAS_X"),
            lambda alias, source: {"expected_issuer_alias": _R7NeverUnequal(alias)},
            lambda alias, source: {},
            "ValueError",
            id="expected_alias_never_unequal",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, rationale=f"Synthetic response about {_R6_TICKER}."),
            lambda alias, source: {"forbidden_raw_ticker": _r6_strips_to(_R6_TICKER, "QQABSENT")},
            lambda alias, source: {},
            _R7_SEALED,
            id="forbidden_ticker_strips_to_another_text",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, rationale=f"Synthetic response filed {_R6_DAY_SEP30}."),
            lambda alias, source: {
                "forbidden_raw_date": _r6_strips_to(_R6_DAY_SEP30, "1999-01-01")
            },
            lambda alias, source: {},
            _R7_SEALED,
            id="forbidden_date_strips_to_another_date",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias),
            lambda alias, source: {"expected_schema_sha256": _R7NeverUnequal("0" * 64)},
            lambda alias, source: {"expected_schema_sha256": "0" * 64},
            "PrefixStabilityError",
            id="schema_hash_never_unequal",
        ),
    ],
)
def test_r7_caller_side_text_is_judged_by_its_characters(
    r7_fit: tuple[Any, str, str],
    make_reply: Callable[[str], dict[str, Any]],
    as_object: Callable[[str, str], dict[str, Any]],
    as_plain: Callable[[str, str], dict[str, Any]],
    expected: str,
) -> None:
    """R7 reproducer: the source text, the expected alias, the forbidden ticker and date and the
    expected schema hash are judged by their characters. A `str` subclass given for one of them
    gets the outcome of the plain text with the same characters, on both reply forms."""
    alias, source = r7_fit[1], r7_fit[2]
    reply = make_reply(alias)
    for raw in (reply, json.dumps(reply)):
        control = _r7_outcome(r7_fit, raw, **as_plain(alias, source))
        assert _r7_kind(control) == expected
        observed = _r7_outcome(r7_fit, raw, **as_object(alias, source))
        assert observed == control, f"R7 subclass {_r7_kind(observed)}, plain {_r7_kind(control)}"


def test_r7_json_text_and_claimed_text_are_judged_by_what_they_hold(
    r7_fit: tuple[Any, str, str],
) -> None:
    """R7 reproducer: JSON text is parsed by its characters, so characters after the object are
    not hidden by `__len__`; and an object that only reports the class `str` is not taken as
    source text: it has the refusal of a source that is not a `str`."""
    alias = r7_fit[1]
    text = json.dumps(_r7_reply(alias)) + " trailing"
    hidden = _R7LengthIs(text)
    hidden.reported = len(text) - len("trailing")
    control = _r7_outcome(r7_fit, text)
    assert _r7_kind(control) == "ValueError"
    assert _r7_outcome(r7_fit, hidden) == control
    claims_str = _R7ClaimsClass(str, ["synthetic", "neutral", "note."])
    assert isinstance(claims_str, str)
    lowered = json.dumps(_r7_reply(alias, evidence_quotes=["synthetic neutral note."]))
    observed = _r7_outcome(r7_fit, lowered, validated_source_text=claims_str)
    assert observed == (
        _R7_SEALED,
        "validated_source_text must be a non-empty string when provided",
    ), f"R7 claimed text: {_r7_kind(observed)}"


@pytest.mark.parametrize(
    ("make_reply", "arguments", "expected"),
    [
        pytest.param(
            lambda alias: _r7_reply(alias, evidence_quotes=["NEUTRAL NOTE."]),
            lambda alias, source: {"validated_source_text": _R7FoldsCase(source)},
            _R7_SEALED,
            id="source_folds_case_absent_quote",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias),
            lambda alias, source: {
                "expected_issuer_alias": _R7SplitsAsVerbatim(alias),
                "validated_source_text": _R7NeverUnequal(source),
            },
            _R7_BOUND,
            id="subclass_arguments_whose_asked_methods_are_not_overridden",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias),
            lambda alias, source: {"validated_source_text": UserString(source)},
            _R7_SEALED,
            id="source_that_is_not_a_str",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias),
            lambda alias, source: {"validated_source_text": 5},
            _R7_SEALED,
            id="source_that_is_a_number",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, issuer_alias="WRONG_ALIAS_X"),
            lambda alias, source: {"expected_issuer_alias": ()},
            "ValueError",
            id="expected_alias_that_is_a_tuple",
        ),
        pytest.param(
            lambda alias: _r7_reply(alias, rationale=f"Synthetic response about {_R6_TICKER}."),
            lambda alias, source: {"forbidden_raw_ticker": _R7ZeroThatStripsToTheTicker(0)},
            _R7_SEALED,
            id="forbidden_ticker_that_is_a_number_with_a_strip_method",
        ),
    ],
)
def test_r7_caller_side_arguments_keep_their_outcome_control(
    r7_fit: tuple[Any, str, str],
    make_reply: Callable[[str], dict[str, Any]],
    arguments: Callable[[str, str], dict[str, Any]],
    expected: str,
) -> None:
    """R7 control: a source subclass does not admit an absent quote; a subclass argument whose
    asked methods are its base's verifies; a source that is not a `str` is refused with the
    existing message; an argument of another type keeps its outcome, also when it is an
    instance of an `int` subclass with methods of its own."""
    alias, source = r7_fit[1], r7_fit[2]
    reply = make_reply(alias)
    for raw in (reply, json.dumps(reply)):
        assert _r7_kind(_r7_outcome(r7_fit, raw, **arguments(alias, source))) == expected


# ---------------------------------------------------------------------------
# Item 571: OTel GenAI Usage Meters (Item 500 -> Existing Emitter/Collector)
# ---------------------------------------------------------------------------


def _collect_otel_metrics_by_name(
    reader: Any,
) -> dict[str, tuple[str, list[Any]]]:
    data = reader.get_metrics_data()
    out: dict[str, tuple[str, list[Any]]] = {}
    if data is None:
        return out
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                out[metric.name] = (metric.unit, list(metric.data.data_points))
    return out


def test_item571_pinned_otel_genai_semconv_names_and_units_match_installed_package() -> None:
    """Item 500 OTel GenAI metric names, attributes, models & units match pinned semconv 0.66b2."""
    import importlib.metadata as importlib_metadata

    from evals.prompt_cache_bank import (
        ALLOWED_GENAI_OTEL_ATTRIBUTE_KEYS,
        CANONICAL_GENAI_MODELS_BY_PROVIDER,
        OTEL_ATTR_GEN_AI_OPERATION_NAME,
        OTEL_ATTR_GEN_AI_PROVIDER_NAME,
        OTEL_ATTR_GEN_AI_REQUEST_MODEL,
        OTEL_ATTR_GEN_AI_TOKEN_TYPE,
        OTEL_GENAI_METRIC_SPECS,
        OTEL_GENAI_SEMCONV_VERSION,
        OTEL_METRIC_GEN_AI_CLIENT_OPERATION_DURATION,
        OTEL_METRIC_GEN_AI_CLIENT_TIME_PER_OUTPUT_CHUNK,
        OTEL_METRIC_GEN_AI_CLIENT_TIME_TO_FIRST_CHUNK,
        OTEL_METRIC_GEN_AI_CLIENT_TOKEN_USAGE,
        OTEL_METRIC_GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN,
        OTEL_METRIC_TIER0_GENAI_CACHE_TOKEN_USAGE,
        OTEL_METRIC_TIER0_GENAI_OBSERVATION_ABSENT,
        OTEL_METRIC_TIER0_GENAI_RECEIPT_STATUS,
        OTEL_METRIC_TIER0_GENAI_STREAM_OUTPUT_TOKEN_RATE,
    )
    from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as ga
    from opentelemetry.semconv._incubating.metrics import gen_ai_metrics as gm

    from tier0_sota.live.performance import (
        _GENAI_ALLOWED_ATTR_KEYS,
        _GENAI_CANONICAL_MODELS_BY_PROVIDER,
    )
    from tier0_sota.live.performance import (
        OTEL_GENAI_SEMCONV_VERSION as PERF_SEMCONV_VERSION,
    )

    assert OTEL_GENAI_SEMCONV_VERSION == PERF_SEMCONV_VERSION
    assert importlib_metadata.version("opentelemetry-semantic-conventions") == (
        OTEL_GENAI_SEMCONV_VERSION
    )
    assert ALLOWED_GENAI_OTEL_ATTRIBUTE_KEYS == _GENAI_ALLOWED_ATTR_KEYS
    assert dict(CANONICAL_GENAI_MODELS_BY_PROVIDER) == _GENAI_CANONICAL_MODELS_BY_PROVIDER

    assert OTEL_METRIC_GEN_AI_CLIENT_TOKEN_USAGE == gm.GEN_AI_CLIENT_TOKEN_USAGE
    assert OTEL_METRIC_GEN_AI_CLIENT_OPERATION_DURATION == gm.GEN_AI_CLIENT_OPERATION_DURATION
    assert OTEL_METRIC_GEN_AI_CLIENT_TIME_TO_FIRST_CHUNK == (
        gm.GEN_AI_CLIENT_OPERATION_TIME_TO_FIRST_CHUNK
    )
    assert OTEL_METRIC_GEN_AI_CLIENT_TIME_PER_OUTPUT_CHUNK == (
        gm.GEN_AI_CLIENT_OPERATION_TIME_PER_OUTPUT_CHUNK
    )
    assert OTEL_METRIC_GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN == gm.GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN

    assert OTEL_ATTR_GEN_AI_PROVIDER_NAME == ga.GEN_AI_PROVIDER_NAME
    assert OTEL_ATTR_GEN_AI_OPERATION_NAME == ga.GEN_AI_OPERATION_NAME
    assert OTEL_ATTR_GEN_AI_REQUEST_MODEL == ga.GEN_AI_REQUEST_MODEL
    assert OTEL_ATTR_GEN_AI_TOKEN_TYPE == ga.GEN_AI_TOKEN_TYPE

    assert OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_GEN_AI_CLIENT_TOKEN_USAGE]["unit"] == "{token}"
    assert OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_TIER0_GENAI_CACHE_TOKEN_USAGE]["unit"] == "{token}"
    assert OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_GEN_AI_CLIENT_OPERATION_DURATION]["unit"] == "s"
    assert OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_GEN_AI_CLIENT_TIME_TO_FIRST_CHUNK]["unit"] == "s"
    assert OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_GEN_AI_CLIENT_TIME_PER_OUTPUT_CHUNK]["unit"] == "s"
    assert OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN]["unit"] == "s"
    assert (
        OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_TIER0_GENAI_STREAM_OUTPUT_TOKEN_RATE]["unit"]
        == "{token}/s"
    )
    assert (
        OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_TIER0_GENAI_OBSERVATION_ABSENT]["unit"]
        == "{observation}"
    )
    assert OTEL_GENAI_METRIC_SPECS[OTEL_METRIC_TIER0_GENAI_RECEIPT_STATUS]["unit"] == "{receipt}"


def test_item571_full_farm_cycle_issuer500_batch_and_single_completion_opus55(
    tmp_path: Path,
) -> None:
    """Ordinary completed provider results -> production receipt -> farm aggregation -> SDK reader.

    Exercises BOTH production completion paths with zero manual receipt assembly:
    1) Offline issuer-500 batch completion consumer (`ingest_completed_provider_batch_results`)
       across both synthetic redacted two-window aggregates on real model `claude-opus-5-5`:
       - Wave 1:    3 successes (1,552 in / 97 out, genuine 0/0 cache, 122.050554s)
       - Printshop: 1 success   (  512 in / 468 out, genuine 0/0 cache,  96.000082s)
       Total: 2,064 in / 565 out, genuine 0/0 cache, 218.050636s, batch duration count == 2,
       exporting `gen_ai.request.model == "claude-opus-5-5"` (NOT `"other"`) even when unpriced.
    2) Ordinary single completed provider response (`send_anthropic_message` &
       `send_openai_cached_request` with mocked HTTP transport) writing receipt automatically.
    3) Distinct `verified_empty` receipt vs direct legacy `record_paper_farm_telemetry({})`.
    """
    from evals.prompt_cache_bank import (
        ALLOWED_GENAI_OTEL_ATTRIBUTE_KEYS,
        GENAI_METER_RECEIPT_SCHEMA,
        HttpResponse,
        PromptCacheBankError,
        build_cached_prefix_blocks,
        build_openai_cached_request,
        ingest_completed_provider_batch_results,
        send_anthropic_message,
        send_openai_cached_request,
        write_genai_meter_receipt,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import (
        HistogramDataPoint,
        InMemoryMetricReader,
        NumberDataPoint,
    )

    from tier0_sota.live.performance import (
        aggregate_paper_farm_performance,
        record_paper_farm_telemetry,
    )

    fixed_now = datetime(2026, 12, 6, 8, 5, 0, tzinfo=UTC)
    issuer_read_ts = datetime(2026, 12, 6, 8, 1, 0, tzinfo=UTC)
    pub_ts = datetime(2026, 12, 6, 8, 2, 0, tzinfo=UTC)

    # Synthetic redacted two-window provider batch JSONL bytes on actual model `claude-opus-5-5`
    wave1_jsonl = "\n".join(
        json.dumps(rec, sort_keys=True)
        for rec in (
            {
                "custom_id": "syn-wave1-1",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "id": "syn_msg_w1_1",
                        "model": "claude-opus-5-5",
                        "usage": {
                            "input_tokens": 520,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 30,
                        },
                    },
                },
            },
            {
                "custom_id": "syn-wave1-2",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "id": "syn_msg_w1_2",
                        "model": "claude-opus-5-5",
                        "usage": {
                            "input_tokens": 516,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 33,
                        },
                    },
                },
            },
            {
                "custom_id": "syn-wave1-3",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "id": "syn_msg_w1_3",
                        "model": "claude-opus-5-5",
                        "usage": {
                            "input_tokens": 516,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 34,
                        },
                    },
                },
            },
        )
    ).encode("utf-8")
    printshop_jsonl = json.dumps(
        {
            "custom_id": "syn-printshop-1",
            "result": {
                "type": "succeeded",
                "message": {
                    "id": "syn_msg_ps_1",
                    "model": "claude-opus-5-5",
                    "usage": {
                        "input_tokens": 512,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 468,
                    },
                },
            },
        },
        sort_keys=True,
    ).encode("utf-8")
    wave1_sha = hashlib.sha256(wave1_jsonl).hexdigest()
    printshop_sha = hashlib.sha256(printshop_jsonl).hexdigest()

    # Failing pre-parse digest control: tampered expected SHA-256 fails closed & writes NO receipt
    bad_dir = tmp_path / "bad_batch_sha"
    with pytest.raises(PromptCacheBankError, match="SHA-256 mismatch"):
        ingest_completed_provider_batch_results(
            provider="anthropic",
            batch_windows=[
                {
                    "batch_status": {
                        "id": "syn_batch_bad",
                        "processing_status": "ended",
                        "created_at": "2026-12-06T07:55:00.000000Z",
                        "ended_at": "2026-12-06T07:57:02.050554Z",
                    },
                    "raw_results_bytes": wave1_jsonl,
                    "expected_results_sha256": "f" * 64,
                }
            ],
            manifest_dir=bad_dir,
            source_generated_at_utc=issuer_read_ts,
            published_at_utc=pub_ts,
        )
    assert not (bad_dir / "genai_otel_meter_receipt.v1.json").exists()

    # Genuine offline issuer-500 batch completion consumer writes receipt automatically
    manifest_dir = tmp_path / "manifests"
    receipt_path, written_receipt = ingest_completed_provider_batch_results(
        provider="anthropic",
        batch_windows=[
            {
                "batch_status": {
                    "id": "syn_batch_wave1",
                    "processing_status": "ended",
                    "created_at": "2026-12-06T07:55:00.000000Z",
                    "ended_at": "2026-12-06T07:57:02.050554Z",
                },
                "raw_results_bytes": wave1_jsonl,
                "expected_results_sha256": wave1_sha,
                "cache_ttl": "1h",
                "workload": "sec_catalyst",
            },
            {
                "batch_status": {
                    "id": "syn_batch_printshop",
                    "processing_status": "ended",
                    "created_at": "2026-12-06T07:58:00.000000Z",
                    "ended_at": "2026-12-06T07:59:36.000082Z",
                },
                "raw_results_bytes": printshop_jsonl,
                "expected_results_sha256": printshop_sha,
                "cache_ttl": "1h",
                "workload": "sec_catalyst",
            },
        ],
        manifest_dir=manifest_dir,
        source_generated_at_utc=issuer_read_ts,
        published_at_utc=pub_ts,
        source_id="item500-prompt-cache-bank",
        source_kind="provider_batch_meter",
    )
    assert receipt_path.is_file()
    assert written_receipt["schema_version"] == GENAI_METER_RECEIPT_SCHEMA
    # Three distinct clocks preserved: provider event < issuer read < publication
    assert written_receipt["provider_event_at_utc"] == "2026-12-06T07:59:36.000082Z"
    assert written_receipt["source_generated_at_utc"] == "2026-12-06T08:01:00Z"
    assert written_receipt["published_at_utc"] == "2026-12-06T08:02:00Z"
    # Measured token usage retained honestly when pricing is absent for `claude-opus-5-5`
    assert all(
        obs["token_telemetry"]["usage_measured"] is True
        and obs["token_telemetry"]["estimated_total_cost_usd"] is None
        for obs in written_receipt["observations"]
    )

    # Ordinary farm writer preserves receipt & exports exact `claude-opus-5-5` metrics to SDK
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    try:
        manifest = aggregate_paper_farm_performance(
            manifest_dir,
            output_path=manifest_dir / "paper_farm_live_performance_manifest.json",
            prom_output_path=manifest_dir / "paper_farm_metrics.prom",
            meter_provider=provider,
            now_utc=fixed_now,
            genai_expected_content_sha256=written_receipt["content_sha256"],
        )
        metrics = _collect_otel_metrics_by_name(reader)
    finally:
        provider.shutdown()

    assert manifest["genai_telemetry_status"] == "valid"
    persisted = json.loads(
        (manifest_dir / "paper_farm_live_performance_manifest.json").read_text(encoding="utf-8")
    )
    assert persisted["genai_telemetry"]["content_sha256"] == written_receipt["content_sha256"]

    reader2 = InMemoryMetricReader()
    provider2 = MeterProvider(metric_readers=[reader2])
    try:
        record_paper_farm_telemetry(persisted, meter_provider=provider2, now_utc=fixed_now)
        metrics2 = _collect_otel_metrics_by_name(reader2)
    finally:
        provider2.shutdown()

    for mset in (metrics, metrics2):
        assert any(
            isinstance(dp, NumberDataPoint)
            and (dp.attributes or {}).get("tier0.genai.receipt_status") == "valid"
            and int(dp.value) == 1
            for dp in mset["tier0.genai.receipt.status"][1]
        )
        assert "tier0.genai.observation.absent" not in mset

        tok_unit, tok_dps = mset["gen_ai.client.token.usage"]
        assert tok_unit == "{token}"
        tok_by_type = {}
        for dp in tok_dps:
            assert isinstance(dp, HistogramDataPoint)
            attrs = dict(dp.attributes or {})
            assert set(attrs.keys()) <= ALLOWED_GENAI_OTEL_ATTRIBUTE_KEYS
            assert attrs["gen_ai.request.model"] == "claude-opus-5-5"
            assert "syn_batch_wave1" not in str(attrs)
            assert written_receipt["content_sha256"] not in str(attrs)
            tok_by_type[str(attrs["gen_ai.token.type"])] = (dp.count, float(dp.sum))
        assert tok_by_type["input"] == (4, pytest.approx(2064.0))
        assert tok_by_type["output"] == (4, pytest.approx(565.0))

        cache_by_type = {
            str((dp.attributes or {})["tier0.genai.cache_token.type"]): (dp.count, float(dp.sum))
            for dp in mset["tier0.genai.client.cache_token.usage"][1]
            if isinstance(dp, HistogramDataPoint)
        }
        assert cache_by_type["cache_read"] == (4, pytest.approx(0.0))
        assert cache_by_type["cache_creation"] == (4, pytest.approx(0.0))
        assert cache_by_type["uncached_input"] == (4, pytest.approx(2064.0))

        d_unit, d_dps = mset["gen_ai.client.operation.duration"]
        assert d_unit == "s"
        assert len(d_dps) == 1 and isinstance(d_dps[0], HistogramDataPoint)
        assert (d_dps[0].attributes or {}).get("gen_ai.request.model") == "claude-opus-5-5"
        assert d_dps[0].count == 2
        assert d_dps[0].sum == pytest.approx(218.050636)

    # Single completed response path (send_anthropic_message & send_openai_cached_request)
    single_anth_dir = tmp_path / "single_anth_manifests"
    anth_bundle = build_cached_prefix_blocks(
        model="claude-opus-5-5",
        system_blocks=["Synthetic deterministic rubric " * 300],
        dynamic_messages=[{"role": "user", "content": "Evaluate synthetic item."}],
        ttl="1h",
        enforce_min_tokens=False,
    )

    def _mock_anth_transport(
        _method: str,
        _url: str,
        _headers: Mapping[str, str],
        _body: bytes | None,
        _timeout: float,
    ) -> HttpResponse:
        return HttpResponse(
            status=200,
            headers={},
            body=json.dumps(
                {
                    "id": "syn_single_anth_1",
                    "model": "claude-opus-5-5",
                    "usage": {
                        "input_tokens": 180,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 1200,
                        "output_tokens": 64,
                    },
                }
            ).encode("utf-8"),
        )

    unpriced_preflight_cap = ModelPricing(
        input_usd_per_1m=Decimal("15.00"),
        output_usd_per_1m=Decimal("75.00"),
        cache_read_multiplier=Decimal("0.10"),
    )
    send_anthropic_message(
        anth_bundle,
        api_key="test-key-not-secret",
        daily_budget_usd=Decimal("10.00"),
        pricing_override=unpriced_preflight_cap,
        http_transport=_mock_anth_transport,
        receipt_manifest_dir=single_anth_dir,
        receipt_workload="dspy_reflect",
        receipt_source_generated_at_utc=issuer_read_ts,
        receipt_published_at_utc=pub_ts,
    )
    sa_reader = InMemoryMetricReader()
    sa_provider = MeterProvider(metric_readers=[sa_reader])
    try:
        sa_manifest = aggregate_paper_farm_performance(
            single_anth_dir,
            output_path=single_anth_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=sa_provider,
            now_utc=fixed_now,
        )
        sa_metrics = _collect_otel_metrics_by_name(sa_reader)
    finally:
        sa_provider.shutdown()
    assert sa_manifest["genai_telemetry_status"] == "valid"
    sa_tok = {
        str((dp.attributes or {})["gen_ai.token.type"]): (
            str((dp.attributes or {})["gen_ai.request.model"]),
            float(dp.sum),
        )
        for dp in sa_metrics["gen_ai.client.token.usage"][1]
        if isinstance(dp, HistogramDataPoint)
    }
    assert sa_tok["input"] == ("claude-opus-5-5", pytest.approx(1380.0))
    assert sa_tok["output"] == ("claude-opus-5-5", pytest.approx(64.0))

    single_oai_dir = tmp_path / "single_oai_manifests"
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Synthetic verifier rubric " * 300,
        dynamic_user_content="Verify synthetic item.",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        retention="in_memory",
        enforce_min_tokens=False,
    )

    def _mock_oai_transport(
        _method: str,
        _url: str,
        _headers: Mapping[str, str],
        _body: bytes | None,
        _timeout: float,
    ) -> HttpResponse:
        return HttpResponse(
            status=200,
            headers={},
            body=json.dumps(
                {
                    "id": "syn_single_oai_1",
                    "model": "gpt-5-mini",
                    "created": int(issuer_read_ts.timestamp()) - 30,
                    "usage": {
                        "prompt_tokens": 900,
                        "prompt_tokens_details": {"cached_tokens": 700},
                        "completion_tokens": 45,
                    },
                }
            ).encode("utf-8"),
        )

    send_openai_cached_request(
        oai_req,
        api_key="test-key-not-secret",
        daily_budget_usd=Decimal("10.00"),
        http_transport=_mock_oai_transport,
        receipt_manifest_dir=single_oai_dir,
        receipt_workload="sec_catalyst",
        receipt_source_generated_at_utc=issuer_read_ts,
        receipt_published_at_utc=pub_ts,
    )
    so_reader = InMemoryMetricReader()
    so_provider = MeterProvider(metric_readers=[so_reader])
    try:
        so_manifest = aggregate_paper_farm_performance(
            single_oai_dir,
            output_path=single_oai_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=so_provider,
            now_utc=fixed_now,
        )
        so_metrics = _collect_otel_metrics_by_name(so_reader)
    finally:
        so_provider.shutdown()
    assert so_manifest["genai_telemetry_status"] == "valid"
    so_tok = {
        str((dp.attributes or {})["gen_ai.token.type"]): float(dp.sum)
        for dp in so_metrics["gen_ai.client.token.usage"][1]
        if isinstance(dp, HistogramDataPoint)
    }
    assert so_tok["input"] == pytest.approx(900.0)
    assert so_tok["output"] == pytest.approx(45.0)

    # P2 #2 paired control: direct legacy `record_paper_farm_telemetry({})` MUST NOT be silent,
    # whereas `verified_empty` is its own distinct clean status (0 absence points, 0 usage points).
    leg_reader = InMemoryMetricReader()
    leg_provider = MeterProvider(metric_readers=[leg_reader])
    try:
        record_paper_farm_telemetry({}, meter_provider=leg_provider, now_utc=fixed_now)
        leg_metrics = _collect_otel_metrics_by_name(leg_reader)
    finally:
        leg_provider.shutdown()
    assert "gen_ai.client.token.usage" not in leg_metrics
    assert any(
        isinstance(dp, NumberDataPoint)
        and (dp.attributes or {}).get("tier0.genai.receipt_status") == "legacy"
        and int(dp.value) == 1
        for dp in leg_metrics["tier0.genai.receipt.status"][1]
    )
    assert any(
        isinstance(dp, NumberDataPoint)
        and (dp.attributes or {}).get("tier0.genai.meter") == "receipt"
        and (dp.attributes or {}).get("tier0.genai.absent_reason") == "legacy"
        and int(dp.value) == 1
        for dp in leg_metrics["tier0.genai.observation.absent"][1]
    )

    empty_dir = tmp_path / "empty_manifests"
    write_genai_meter_receipt(
        empty_dir,
        [],
        batch_lifecycles=[],
        source_generated_at_utc=issuer_read_ts,
        published_at_utc=pub_ts,
        max_age_seconds=3600,
    )
    e_reader = InMemoryMetricReader()
    e_provider = MeterProvider(metric_readers=[e_reader])
    try:
        e_manifest = aggregate_paper_farm_performance(
            empty_dir,
            output_path=empty_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=e_provider,
            now_utc=fixed_now,
        )
        e_metrics = _collect_otel_metrics_by_name(e_reader)
    finally:
        e_provider.shutdown()
    assert e_manifest["genai_telemetry_status"] == "verified_empty"
    assert "gen_ai.client.token.usage" not in e_metrics
    assert "gen_ai.client.operation.duration" not in e_metrics
    assert "tier0.genai.observation.absent" not in e_metrics
    assert any(
        isinstance(dp, NumberDataPoint)
        and (dp.attributes or {}).get("tier0.genai.receipt_status") == "verified_empty"
        and int(dp.value) == 1
        for dp in e_metrics["tier0.genai.receipt.status"][1]
    )


def test_item571_sentinel586_r2_paired_failing_controls_all_five_findings(
    tmp_path: Path,
) -> None:
    """Paired red/green controls for Sentinel 586 R2 (P1 #1-#3, P2 #1-#2) + all 3 R2 repairs."""
    from evals.prompt_cache_bank import (
        ALLOWED_GENAI_OTEL_ATTRIBUTE_KEYS,
        GENAI_OTHER_MODEL_BUCKET,
        build_genai_meter_receipt,
        build_genai_otel_meter_record,
        compute_batch_lifecycle_telemetry,
        compute_streaming_token_rate_telemetry,
        extract_batch_result_usage,
        validate_genai_low_cardinality_model,
        write_genai_meter_receipt,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import (
        HistogramDataPoint,
        InMemoryMetricReader,
        NumberDataPoint,
    )

    from tier0_sota.live.performance import (
        aggregate_paper_farm_performance,
        record_genai_otel_metrics,
    )

    fixed_now = datetime(2026, 12, 6, 8, 5, 0, tzinfo=UTC)
    fresh_src = datetime(2026, 12, 6, 8, 1, 0, tzinfo=UTC)
    fresh_pub = datetime(2026, 12, 6, 8, 2, 0, tzinfo=UTC)

    def _emit_receipt(
        receipt: Any,
        *,
        now: datetime = fixed_now,
        consumer_max_age_seconds: float = 3600.0,
        expected_source_ids: frozenset[str] | None = None,
        expected_content_sha256: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, tuple[str, list[Any]]]]:
        rdr = InMemoryMetricReader()
        prov = MeterProvider(metric_readers=[rdr])
        try:
            kwargs: dict[str, Any] = {
                "meter_provider": prov,
                "now_utc": now,
                "consumer_max_age_seconds": consumer_max_age_seconds,
                "expected_content_sha256": expected_content_sha256,
            }
            if expected_source_ids is not None:
                kwargs["expected_source_ids"] = expected_source_ids
            rep = record_genai_otel_metrics(receipt, **kwargs)
            m = _collect_otel_metrics_by_name(rdr)
        finally:
            prov.shutdown()
        return rep, m

    base_tok = compute_prompt_cache_telemetry(
        {
            "input_tokens": 1552,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 97,
        },
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=True,
        cache_ttl="1h",
        is_warmup=True,
        allow_unpriced=True,
    )
    assert base_tok.usage_measured is True
    assert base_tok.estimated_total_cost_usd is None
    base_rec = build_genai_otel_meter_record(base_tok, workload="sec_catalyst")
    valid_receipt = build_genai_meter_receipt(
        [base_rec],
        source_id="item500-prompt-cache-bank",
        source_generated_at_utc=fresh_src,
        published_at_utc=fresh_pub,
        max_age_seconds=3600,
    )

    # P1 #2 Control (a): Omitting source clock on writer fails closed; missing on reader -> stale
    with pytest.raises(ValueError, match="source_generated_at_utc is required"):
        build_genai_meter_receipt([base_rec], published_at_utc=fresh_pub)
    with pytest.raises(ValueError, match="source_generated_at_utc is required"):
        write_genai_meter_receipt(tmp_path / "no_src_clock", [base_rec], published_at_utc=fresh_pub)
    missing_src_receipt = dict(valid_receipt)
    missing_src_receipt.pop("source_generated_at_utc", None)
    rep_no_src, m_no_src = _emit_receipt(missing_src_receipt)
    assert rep_no_src["receipt_status"] == "stale"
    assert "gen_ai.client.token.usage" not in m_no_src

    # P1 #2 Control (b): 10-day-old source with receipt TTL edited from 1h to 20d -> stale (0 pts)
    ten_days_ago = fixed_now - timedelta(days=10)
    resurrected_receipt = build_genai_meter_receipt(
        [base_rec],
        source_generated_at_utc=ten_days_ago,
        published_at_utc=fresh_pub,
        max_age_seconds=20 * 86400,  # Receipt attempts to self-extend TTL to 20 days!
    )
    rep_res, m_res = _emit_receipt(resurrected_receipt, consumer_max_age_seconds=3600.0)
    assert rep_res["receipt_status"] == "stale"
    assert "gen_ai.client.token.usage" not in m_res
    assert "gen_ai.client.operation.duration" not in m_res

    # P1 #2 Control (c): Changing ONLY source_id to another allowed producer -> digest_mismatch
    reattributed = dict(valid_receipt)
    reattributed["source_id"] = "item500-catalyst-eval"  # Allowed producer, tampered metadata!
    rep_reat, m_reat = _emit_receipt(reattributed)
    assert rep_reat["receipt_status"] == "digest_mismatch"
    assert "gen_ai.client.token.usage" not in m_reat

    # Consumer expected producer + expected digest enforcement
    rep_wrong_prod, m_wrong_prod = _emit_receipt(
        valid_receipt, expected_source_ids=frozenset({"item500-catalyst-eval"})
    )
    assert rep_wrong_prod["receipt_status"] == "identity_mismatch"
    assert "gen_ai.client.token.usage" not in m_wrong_prod

    rep_wrong_exp_sha, m_wrong_exp_sha = _emit_receipt(
        valid_receipt, expected_content_sha256="a" * 64
    )
    assert rep_wrong_exp_sha["receipt_status"] == "digest_mismatch"
    assert "gen_ai.client.token.usage" not in m_wrong_exp_sha

    # P2 #1 Exact `+5` control: input_tokens 1557 vs 1552 components -> invalid_observation (0 pts)
    plus5_obs = base_rec.to_dict()
    plus5_obs["token_telemetry"] = {
        **plus5_obs["token_telemetry"],
        "total_input_tokens": 1557,  # +5 above uncached(1552)+cache_creation(0)+cache_read(0)
    }
    plus5_receipt = build_genai_meter_receipt(
        [plus5_obs],
        source_generated_at_utc=fresh_src,
        published_at_utc=fresh_pub,
        max_age_seconds=3600,
    )
    rep_p5, m_p5 = _emit_receipt(plus5_receipt)
    assert rep_p5["receipt_status"] == "invalid_observation"
    assert "gen_ai.client.token.usage" not in m_p5
    assert "tier0.genai.client.cache_token.usage" not in m_p5
    assert any(
        isinstance(dp, NumberDataPoint)
        and (dp.attributes or {}).get("tier0.genai.meter") == "receipt"
        and (dp.attributes or {}).get("tier0.genai.absent_reason") == "invalid_observation"
        for dp in m_p5["tier0.genai.observation.absent"][1]
    )

    # P1 #3 Paired control: unknown/fictional model stays bounded to "other", never raw ID,
    # while real `claude-opus-5-5` keeps its real label without requiring a pricing entry.
    assert validate_genai_low_cardinality_model("claude-opus-5-5", provider="anthropic") == (
        "claude-opus-5-5"
    )
    assert validate_genai_low_cardinality_model("acct-123456789") == GENAI_OTHER_MODEL_BUCKET
    with pytest.raises(ValueError, match="secret/token"):
        validate_genai_low_cardinality_model("sk-proj-fake-key-123")
    with pytest.raises(ValueError, match="belongs to provider"):
        validate_genai_low_cardinality_model("gpt-5-mini", provider="anthropic")

    fictional_tok = compute_prompt_cache_telemetry(
        {"input_tokens": 100, "output_tokens": 50},
        provider="anthropic",
        model="acct-987654321",
        is_batch=False,
        cache_ttl="1h",
        is_warmup=True,
        allow_unpriced=True,
    )
    assert fictional_tok.usage_measured is True and fictional_tok.estimated_total_cost_usd is None
    rep_fic, m_fic = _emit_receipt(
        build_genai_meter_receipt(
            [build_genai_otel_meter_record(fictional_tok)],
            source_generated_at_utc=fresh_src,
            published_at_utc=fresh_pub,
        )
    )
    assert rep_fic["receipt_status"] == "valid"
    for dp in m_fic["gen_ai.client.token.usage"][1]:
        attrs = dict(dp.attributes or {})
        assert attrs["gen_ai.request.model"] == GENAI_OTHER_MODEL_BUCKET
        assert "acct-987654321" not in str(attrs)

    # Missing receipt in ordinary farm aggregation -> unavailable (0 usage points)
    missing_dir = tmp_path / "no_receipt_manifests"
    m_rdr = InMemoryMetricReader()
    m_prov = MeterProvider(metric_readers=[m_rdr])
    try:
        unavail_manifest = aggregate_paper_farm_performance(
            missing_dir,
            output_path=missing_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=m_prov,
            now_utc=fixed_now,
        )
        m_unavail = _collect_otel_metrics_by_name(m_rdr)
    finally:
        m_prov.shutdown()
    assert unavail_manifest["genai_telemetry_status"] == "unavailable"
    assert "gen_ai.client.token.usage" not in m_unavail

    # Passing R2 Repair (a): Absent cache fields stay None & MUST NOT emit 0 on cache histogram
    anth_absent_usage = extract_batch_result_usage(
        {
            "custom_id": "syn-absent-cache-1",
            "result": {
                "type": "succeeded",
                "message": {"usage": {"input_tokens": 300, "output_tokens": 40}},
            },
        },
        provider="anthropic",
    )
    anth_absent_tel = compute_prompt_cache_telemetry(
        anth_absent_usage,
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=True,
        cache_ttl="1h",
        is_warmup=True,
        allow_unpriced=True,
    )
    assert anth_absent_tel.cache_read_input_tokens is None
    assert anth_absent_tel.cache_creation_input_tokens is None
    oai_absent_tel = compute_prompt_cache_telemetry(
        {"prompt_tokens": 400, "completion_tokens": 50},
        provider="openai",
        model="gpt-5-mini",
        is_batch=True,
        cache_ttl="24h",
        is_warmup=True,
    )
    rep_abs_cache, m_abs_cache = _emit_receipt(
        build_genai_meter_receipt(
            [
                build_genai_otel_meter_record(anth_absent_tel),
                build_genai_otel_meter_record(oai_absent_tel),
            ],
            source_generated_at_utc=fresh_src,
            published_at_utc=fresh_pub,
        )
    )
    assert rep_abs_cache["receipt_status"] == "valid"
    cache_types_emitted = {
        (
            str((dp.attributes or {})["gen_ai.provider.name"]),
            str((dp.attributes or {})["tier0.genai.cache_token.type"]),
        )
        for dp in m_abs_cache.get("tier0.genai.client.cache_token.usage", ("", []))[1]
        if isinstance(dp, HistogramDataPoint)
    }
    assert ("anthropic", "cache_read") not in cache_types_emitted
    assert ("anthropic", "cache_creation") not in cache_types_emitted
    assert ("openai", "cache_read") not in cache_types_emitted
    assert ("openai", "cache_creation") not in cache_types_emitted

    # Passing R2 Repair (b): Multi-member batch deduplication keeps count == 1 (never N)
    shared_batch = compute_batch_lifecycle_telemetry(
        provider="anthropic",
        model="claude-opus-5-5",
        batch_status={
            "id": "syn_batch_dup_check",
            "processing_status": "ended",
            "created_at": "2026-12-06T07:55:00Z",
            "ended_at": "2026-12-06T07:57:02.050554Z",
        },
        workload="sec_catalyst",
    )
    dup_obs = [
        build_genai_otel_meter_record(
            base_tok, workload="sec_catalyst", batch_lifecycle=shared_batch
        )
        for _ in range(3)
    ]
    rep_dup, m_dup = _emit_receipt(
        build_genai_meter_receipt(
            dup_obs,
            batch_lifecycles=[shared_batch, shared_batch],
            source_generated_at_utc=fresh_src,
            published_at_utc=fresh_pub,
        )
    )
    assert rep_dup["receipt_status"] == "valid"
    dur_dps = m_dup["gen_ai.client.operation.duration"][1]
    assert len(dur_dps) == 1 and isinstance(dur_dps[0], HistogramDataPoint)
    assert dur_dps[0].count == 1
    assert dur_dps[0].sum == pytest.approx(122.050554)

    # Passing R2 Repair (c): Client arrival timing stays client-side (NO server TPOT) &
    # requires measured first_chunk_output_tokens; explicit server_clock emits server TPOT.
    stream_tok = compute_prompt_cache_telemetry(
        {
            "input_tokens": 120,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 3000,
            "output_tokens": 105,
        },
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=False,
        cache_ttl="1h",
        allow_unpriced=True,
    )
    missing_first_tok = compute_streaming_token_rate_telemetry(
        provider="anthropic",
        model="claude-opus-5-5",
        observed_output_tokens=105,
        first_chunk_output_tokens=None,
        is_stream=True,
        request_start_at_s=100.0,
        chunk_timestamps_s=[100.4, 100.9, 101.4, 102.4],
    )
    assert missing_first_tok.rate_measured is False
    assert missing_first_tok.absent_reason == "missing_first_chunk_token_count"

    client_stream = compute_streaming_token_rate_telemetry(
        provider="anthropic",
        model="claude-opus-5-5",
        observed_output_tokens=105,
        first_chunk_output_tokens=5,
        is_stream=True,
        request_start_at_s=100.0,
        chunk_timestamps_s=[100.4, 100.9, 101.4, 102.4],
        timing_source="client_arrival",
    )
    rep_cs, m_cs = _emit_receipt(
        build_genai_meter_receipt(
            [
                build_genai_otel_meter_record(
                    stream_tok,
                    execution_mode="stream",
                    workload="dspy_reflect",
                    streaming_rate=client_stream,
                )
            ],
            source_generated_at_utc=fresh_src,
            published_at_utc=fresh_pub,
        )
    )
    assert rep_cs["receipt_status"] == "valid"
    assert "gen_ai.server.time_per_output_token" not in m_cs
    assert m_cs["tier0.genai.stream.output_token_rate"][1][0].sum == pytest.approx(50.0)
    for m_name, (_, dps) in m_cs.items():
        if m_name.startswith(("gen_ai.", "tier0.genai.")):
            for dp in dps:
                assert set(dict(dp.attributes or {}).keys()) <= ALLOWED_GENAI_OTEL_ATTRIBUTE_KEYS

    server_stream = compute_streaming_token_rate_telemetry(
        provider="anthropic",
        model="claude-opus-5-5",
        observed_output_tokens=105,
        first_chunk_output_tokens=5,
        is_stream=True,
        request_start_at_s=100.0,
        chunk_timestamps_s=[100.4, 100.9, 101.4, 102.4],
        timing_source="server_clock",
        server_time_per_output_token_s=0.018,
    )
    rep_ss, m_ss = _emit_receipt(
        build_genai_meter_receipt(
            [
                build_genai_otel_meter_record(
                    stream_tok,
                    execution_mode="stream",
                    workload="dspy_reflect",
                    streaming_rate=server_stream,
                )
            ],
            source_generated_at_utc=fresh_src,
            published_at_utc=fresh_pub,
        )
    )
    assert rep_ss["receipt_status"] == "valid"
    assert m_ss["gen_ai.server.time_per_output_token"][1][0].sum == pytest.approx(0.018)


def test_item571_sentinel586_r3_p1_env_sync_completions_accumulate_zero_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 (933adcbd): N >= 2 sequential sync completions via env path accumulate with zero loss."""
    from evals.prompt_cache_bank import (
        GENAI_METER_RECEIPT_FILENAME,
        HttpResponse,
        build_cached_prefix_blocks,
        build_openai_cached_request,
        send_anthropic_message,
        send_openai_cached_request,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import HistogramDataPoint, InMemoryMetricReader

    from tier0_sota.live.performance import aggregate_paper_farm_performance

    fixed_now = datetime(2026, 12, 6, 9, 5, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 6, 9, 1, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 6, 9, 2, 0, tzinfo=UTC)
    t3 = datetime(2026, 12, 6, 9, 3, 0, tzinfo=UTC)

    # 1) Anthropic real env-configured sync path: 3 sequential completions before aggregation tick
    anth_dir = tmp_path / "env_anth_sync"
    monkeypatch.setenv("TIER0_GENAI_RECEIPT_MANIFEST_DIR", str(anth_dir))
    anth_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-5-5",
        system_blocks=["Synthetic deterministic rubric " * 300],
        dynamic_messages=[{"role": "user", "content": "Evaluate synthetic item."}],
        ttl="1h",
        enforce_min_tokens=False,
    )
    anth_payloads = [
        {
            "id": "syn_anth_seq_1",
            "model": "claude-sonnet-5-5",
            "usage": {
                "input_tokens": 110,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 900,
                "output_tokens": 41,
            },
        },
        {
            "id": "syn_anth_seq_2",
            "model": "claude-sonnet-5-5",
            "usage": {
                "input_tokens": 140,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 1100,
                "output_tokens": 59,
            },
        },
        {
            "id": "syn_anth_seq_3",
            "model": "claude-sonnet-5-5",
            "usage": {
                "input_tokens": 250,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 1000,
                "output_tokens": 75,
            },
        },
    ]
    anth_calls = iter(anth_payloads)

    def _anth_transport(
        _method: str,
        _url: str,
        _headers: Mapping[str, str],
        _body: bytes | None,
        _timeout: float,
    ) -> HttpResponse:
        return HttpResponse(
            status=200,
            headers={},
            body=json.dumps(next(anth_calls)).encode("utf-8"),
        )

    unpriced_preflight_cap = ModelPricing(
        input_usd_per_1m=Decimal("3.00"),
        output_usd_per_1m=Decimal("15.00"),
        cache_read_multiplier=Decimal("0.10"),
    )
    for ts in (t1, t2, t3):
        send_anthropic_message(
            anth_bundle,
            api_key="test-key-not-secret",
            daily_budget_usd=Decimal("10.00"),
            pricing_override=unpriced_preflight_cap,
            http_transport=_anth_transport,
            receipt_workload="dspy_reflect",
            receipt_source_generated_at_utc=ts,
            receipt_published_at_utc=ts,
        )

    anth_receipt_on_disk = json.loads(
        (anth_dir / GENAI_METER_RECEIPT_FILENAME).read_text(encoding="utf-8")
    )
    assert len(anth_receipt_on_disk["observations"]) == 3

    anth_reader = InMemoryMetricReader()
    anth_provider = MeterProvider(metric_readers=[anth_reader])
    try:
        anth_manifest = aggregate_paper_farm_performance(
            anth_dir,
            output_path=anth_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=anth_provider,
            now_utc=fixed_now,
        )
        anth_metrics = _collect_otel_metrics_by_name(anth_reader)
    finally:
        anth_provider.shutdown()

    assert anth_manifest["genai_telemetry_status"] == "valid"
    anth_tok = {
        str((dp.attributes or {})["gen_ai.token.type"]): (dp.count, float(dp.sum))
        for dp in anth_metrics["gen_ai.client.token.usage"][1]
        if isinstance(dp, HistogramDataPoint)
    }
    # Expected totals: input = (110+900)+(140+1100)+(250+1000) = 3500; output = 41+59+75 = 175
    assert anth_tok["input"] == (3, pytest.approx(3500.0))
    assert anth_tok["output"] == (3, pytest.approx(175.0))

    # 2) OpenAI real env-configured sync path: 2 sequential completions before aggregation tick
    oai_dir = tmp_path / "env_oai_sync"
    monkeypatch.setenv("TIER0_GENAI_RECEIPT_MANIFEST_DIR", str(oai_dir))
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Synthetic verifier rubric " * 300,
        dynamic_user_content="Verify synthetic item.",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        retention="in_memory",
        enforce_min_tokens=False,
    )
    oai_payloads = [
        {
            "id": "syn_oai_seq_1",
            "model": "gpt-5.6",
            "created": int(t1.timestamp()) - 10,
            "usage": {
                "prompt_tokens": 600,
                "prompt_tokens_details": {"cached_tokens": 400},
                "completion_tokens": 30,
            },
        },
        {
            "id": "syn_oai_seq_2",
            "model": "gpt-5.6",
            "created": int(t2.timestamp()) - 10,
            "usage": {
                "prompt_tokens": 950,
                "prompt_tokens_details": {"cached_tokens": 700},
                "completion_tokens": 55,
            },
        },
    ]
    oai_calls = iter(oai_payloads)

    def _oai_transport(
        _method: str,
        _url: str,
        _headers: Mapping[str, str],
        _body: bytes | None,
        _timeout: float,
    ) -> HttpResponse:
        return HttpResponse(
            status=200,
            headers={},
            body=json.dumps(next(oai_calls)).encode("utf-8"),
        )

    for ts in (t1, t2):
        send_openai_cached_request(
            oai_req,
            api_key="test-key-not-secret",
            daily_budget_usd=Decimal("10.00"),
            http_transport=_oai_transport,
            receipt_workload="sec_catalyst",
            receipt_source_generated_at_utc=ts,
            receipt_published_at_utc=ts,
        )

    oai_receipt_on_disk = json.loads(
        (oai_dir / GENAI_METER_RECEIPT_FILENAME).read_text(encoding="utf-8")
    )
    assert len(oai_receipt_on_disk["observations"]) == 2

    oai_reader = InMemoryMetricReader()
    oai_provider = MeterProvider(metric_readers=[oai_reader])
    try:
        oai_manifest = aggregate_paper_farm_performance(
            oai_dir,
            output_path=oai_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=oai_provider,
            now_utc=fixed_now,
        )
        oai_metrics = _collect_otel_metrics_by_name(oai_reader)
    finally:
        oai_provider.shutdown()

    assert oai_manifest["genai_telemetry_status"] == "valid"
    oai_tok = {
        str((dp.attributes or {})["gen_ai.token.type"]): (
            str((dp.attributes or {})["gen_ai.request.model"]),
            dp.count,
            float(dp.sum),
        )
        for dp in oai_metrics["gen_ai.client.token.usage"][1]
        if isinstance(dp, HistogramDataPoint)
    }
    assert oai_tok["input"] == ("gpt-5.6", 2, pytest.approx(1550.0))
    assert oai_tok["output"] == ("gpt-5.6", 2, pytest.approx(85.0))


def test_item571_sentinel586_r3_p2_1_expected_digest_clock_fail_closed_and_anthropic_no_fabrication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-1 (933adcbd): pinned expected digest in consumers, OpenAI future created fails closed,
    and Anthropic missing provider event timestamp stays None (never coerced to local clock)."""
    from evals.prompt_cache_bank import (
        GENAI_METER_RECEIPT_FILENAME,
        HttpResponse,
        PromptCacheBankError,
        build_cached_prefix_blocks,
        build_genai_otel_meter_record,
        build_openai_cached_request,
        send_anthropic_message,
        send_openai_cached_request,
        write_genai_meter_receipt,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    from tier0_sota.live import execution, runner
    from tier0_sota.live.performance import aggregate_paper_farm_performance

    fixed_now = datetime(2026, 12, 6, 10, 5, 0, tzinfo=UTC)
    issuer_ts = datetime(2026, 12, 6, 10, 1, 0, tzinfo=UTC)
    pub_ts = datetime(2026, 12, 6, 10, 2, 0, tzinfo=UTC)

    # (a) Pinned TIER0_GENAI_EXPECTED_CONTENT_SHA256 rejects recomputed re-attributed/re-dated
    pin_dir = tmp_path / "pinned_digest"
    base_tok = compute_prompt_cache_telemetry(
        {"input_tokens": 500, "output_tokens": 50},
        provider="anthropic",
        model="claude-sonnet-5-5",
        is_batch=False,
        cache_ttl="1h",
        is_warmup=True,
        allow_unpriced=True,
    )
    base_rec = build_genai_otel_meter_record(base_tok, workload="dspy_reflect")
    _, orig_receipt = write_genai_meter_receipt(
        pin_dir,
        [base_rec],
        source_id="item500-prompt-cache-bank",
        source_kind="provider_sync_meter",
        source_generated_at_utc=issuer_ts,
        published_at_utc=pub_ts,
        merge_existing=False,
    )
    pinned_sha = orig_receipt["content_sha256"]
    monkeypatch.setenv("TIER0_GENAI_EXPECTED_CONTENT_SHA256", pinned_sha)

    ok_reader = InMemoryMetricReader()
    ok_provider = MeterProvider(metric_readers=[ok_reader])
    try:
        ok_manifest = aggregate_paper_farm_performance(
            pin_dir,
            output_path=pin_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=ok_provider,
            now_utc=fixed_now,
        )
    finally:
        ok_provider.shutdown()
    assert ok_manifest["genai_telemetry_status"] == "valid"

    # Recompute a valid-looking re-attributed + re-dated receipt -> pinned consumer MUST fail closed
    _, forged_receipt = write_genai_meter_receipt(
        pin_dir,
        [base_rec],
        source_id="item500-catalyst-eval",
        source_kind="provider_sync_meter",
        source_generated_at_utc=issuer_ts + timedelta(seconds=30),
        published_at_utc=pub_ts + timedelta(seconds=30),
        merge_existing=False,
    )
    assert forged_receipt["content_sha256"] != pinned_sha

    rej_reader = InMemoryMetricReader()
    rej_provider = MeterProvider(metric_readers=[rej_reader])
    try:
        rej_manifest = aggregate_paper_farm_performance(
            pin_dir,
            output_path=pin_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=rej_provider,
            now_utc=fixed_now,
        )
        rej_metrics = _collect_otel_metrics_by_name(rej_reader)
    finally:
        rej_provider.shutdown()
    assert rej_manifest["genai_telemetry_status"] == "digest_mismatch"
    assert "gen_ai.client.token.usage" not in rej_metrics

    # Verify runner.run_cycle explicitly forwards TIER0_GENAI_EXPECTED_CONTENT_SHA256
    captured_runner_kwargs: dict[str, Any] = {}
    runner_dir = tmp_path / "runner_pin_wiring"

    class _StubScanner:
        data_client = None

        def scan(self, *, top_k: int, output_path: Path) -> dict[str, Any]:
            doc = {
                "generated_at_utc": fixed_now.isoformat(),
                "ranked_count": 0,
                "macro_regime": {},
            }
            output_path.write_text(json.dumps(doc), encoding="utf-8")
            return doc

    class _StubFarm:
        lanes: dict[str, Any] = {}

        class ibkr:  # noqa: N801
            status_path = runner_dir / "ibkr_missing.json"

    monkeypatch.setattr(runner, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(runner, "PaperFarmCoordinator", lambda _d: _StubFarm())
    monkeypatch.setattr(runner, "ibkr_health", lambda _i: True)
    monkeypatch.setattr(
        runner.ExtremeMoverScanner, "from_env", classmethod(lambda _cls, **_kw: _StubScanner())
    )
    monkeypatch.setattr(runner, "refresh_accounts", lambda *_a, **_kw: None)
    monkeypatch.setattr(runner, "build_live_lane_preset_bundle", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        runner,
        "reconcile_staged_tv_presets_for_engine",
        lambda *_a, **_kw: {
            "schema_version": "v1",
            "staged_alerts_evaluated": 0,
            "ready_for_operator_confirm_count": 0,
            "blocked_count": 0,
            "active_positions_count": 0,
            "adopted_external_positions_count": 0,
            "synthetic_offhours_trailed_count": 0,
            "peak_reverse_armed_count": 0,
            "rapid_reentry_ready_count": 0,
            "any_breaker_tripped": False,
            "venue_order_handles": {"combined_max_rpm": 6000},
        },
    )
    monkeypatch.setattr(
        runner,
        "refresh_tickets_from_paths",
        lambda **_kw: {"staged_count": 0, "standby_presets": []},
    )
    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda _d: True)

    def _capture_agg(*_a: Any, prom_output_path: Path | None = None, **kw: Any) -> dict[str, Any]:
        captured_runner_kwargs.update(kw)
        if prom_output_path is not None:
            prom_output_path.write_text("# ok\n", encoding="utf-8")
        return {
            "generated_at_utc": fixed_now.isoformat(),
            "summary": {"tca_fills_count": 0},
            "tv_half_auto": {},
            "per_lane": {},
            "paper_live_deployed": False,
        }

    monkeypatch.setattr(runner, "aggregate_paper_farm_performance", _capture_agg)
    runner.run_cycle(runner_dir, top_k=5, pins=("SPY",))
    assert captured_runner_kwargs["genai_expected_content_sha256"] == pinned_sha

    # Verify scripts/run_live_paper_farm.ps1 wires TIER0_GENAI_EXPECTED_CONTENT_SHA256 on both paths
    ps1_text = (REPO_ROOT / "scripts" / "run_live_paper_farm.ps1").read_text(encoding="utf-8")
    assert "TIER0_GENAI_EXPECTED_CONTENT_SHA256" in ps1_text
    assert ps1_text.count("genai_expected_content_sha256=expected_genai_sha") == 2

    monkeypatch.delenv("TIER0_GENAI_EXPECTED_CONTENT_SHA256", raising=False)

    # (b) OpenAI future `created` timestamp fails closed (never silently rewritten to issuer clock)
    oai_future_dir = tmp_path / "oai_future_created"
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Synthetic verifier rubric " * 300,
        dynamic_user_content="Verify synthetic item.",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        retention="in_memory",
        enforce_min_tokens=False,
    )

    def _future_oai_transport(
        _method: str,
        _url: str,
        _headers: Mapping[str, str],
        _body: bytes | None,
        _timeout: float,
    ) -> HttpResponse:
        return HttpResponse(
            status=200,
            headers={},
            body=json.dumps(
                {
                    "id": "syn_oai_future_1",
                    "model": "gpt-5-mini",
                    "created": int(issuer_ts.timestamp()) + 120,
                    "usage": {"prompt_tokens": 200, "completion_tokens": 20},
                }
            ).encode("utf-8"),
        )

    with pytest.raises(PromptCacheBankError, match="exceeds issuer clock"):
        send_openai_cached_request(
            oai_req,
            api_key="test-key-not-secret",
            daily_budget_usd=Decimal("10.00"),
            http_transport=_future_oai_transport,
            receipt_manifest_dir=oai_future_dir,
            receipt_source_generated_at_utc=issuer_ts,
            receipt_published_at_utc=pub_ts,
        )
    assert not (oai_future_dir / GENAI_METER_RECEIPT_FILENAME).exists()

    # (c) Anthropic omitting provider timestamp leaves provider_event_at_utc=None (not local clock)
    anth_no_ts_dir = tmp_path / "anth_no_provider_ts"
    anth_bundle = build_cached_prefix_blocks(
        model="claude-haiku-5-5",
        system_blocks=["Synthetic deterministic rubric " * 300],
        dynamic_messages=[{"role": "user", "content": "Evaluate synthetic item."}],
        ttl="1h",
        enforce_min_tokens=False,
    )

    def _anth_no_ts_transport(
        _method: str,
        _url: str,
        _headers: Mapping[str, str],
        _body: bytes | None,
        _timeout: float,
    ) -> HttpResponse:
        return HttpResponse(
            status=200,
            headers={},
            body=json.dumps(
                {
                    "id": "syn_anth_no_ts_1",
                    "model": "claude-haiku-5-5",
                    "usage": {
                        "input_tokens": 210,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 800,
                        "output_tokens": 33,
                    },
                }
            ).encode("utf-8"),
        )

    unpriced_preflight_cap = ModelPricing(
        input_usd_per_1m=Decimal("1.00"),
        output_usd_per_1m=Decimal("5.00"),
        cache_read_multiplier=Decimal("0.10"),
    )
    send_anthropic_message(
        anth_bundle,
        api_key="test-key-not-secret",
        daily_budget_usd=Decimal("10.00"),
        pricing_override=unpriced_preflight_cap,
        http_transport=_anth_no_ts_transport,
        receipt_manifest_dir=anth_no_ts_dir,
        receipt_source_generated_at_utc=issuer_ts,
        receipt_published_at_utc=pub_ts,
    )
    anth_receipt = json.loads(
        (anth_no_ts_dir / GENAI_METER_RECEIPT_FILENAME).read_text(encoding="utf-8")
    )
    assert anth_receipt["provider_event_at_utc"] is None
    assert anth_receipt["source_generated_at_utc"] == "2026-12-06T10:01:00Z"
    assert anth_receipt["published_at_utc"] == "2026-12-06T10:02:00Z"


def test_item571_sentinel586_r3_p2_2_unified_canonical_model_families_producer_and_consumer() -> (
    None
):
    """P2-2 (933adcbd): single shared rule exports real current model families across producer
    and consumer while rejecting secrets (sk-...) and bucketing fictional IDs to 'other'."""
    from evals.prompt_cache_bank import (
        GENAI_OTHER_MODEL_BUCKET,
        build_genai_meter_receipt,
        build_genai_otel_meter_record,
        canonicalize_genai_model_label,
        validate_genai_low_cardinality_model,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import HistogramDataPoint, InMemoryMetricReader

    from tier0_sota.live.performance import (
        _canonicalize_genai_model_label,
        record_genai_otel_metrics,
    )

    fixed_now = datetime(2026, 12, 6, 11, 5, 0, tzinfo=UTC)
    fresh_src = datetime(2026, 12, 6, 11, 1, 0, tzinfo=UTC)
    fresh_pub = datetime(2026, 12, 6, 11, 2, 0, tzinfo=UTC)

    expected_models: list[tuple[Literal["anthropic", "openai"], str]] = [
        ("anthropic", "claude-opus-5-5"),
        ("anthropic", "claude-sonnet-5-5"),
        ("anthropic", "claude-haiku-5-5"),
        ("anthropic", "claude-fable-5-2"),
        ("openai", "gpt-5.6"),
        ("openai", "gpt-5.5"),
        ("openai", "gpt-4.1"),
        ("openai", "o3"),
    ]
    obs_records = []
    for prov, model_id in expected_models:
        assert validate_genai_low_cardinality_model(model_id, provider=prov) == model_id
        assert canonicalize_genai_model_label(model_id, provider=prov) == (model_id, model_id)
        assert _canonicalize_genai_model_label(model_id, provider=prov) == (model_id, model_id)
        raw_usage = (
            {"input_tokens": 100, "output_tokens": 20}
            if prov == "anthropic"
            else {"prompt_tokens": 100, "completion_tokens": 20}
        )
        tok = compute_prompt_cache_telemetry(
            raw_usage,
            provider=prov,
            model=model_id,
            is_batch=False,
            cache_ttl="1h" if prov == "anthropic" else "24h",
            is_warmup=True,
            allow_unpriced=True,
        )
        obs_records.append(build_genai_otel_meter_record(tok, workload="cross_family_eval"))

    # Fictional IDs bucket to 'other' in both producer & consumer
    for prov, fake_id in (
        ("anthropic", "acct-fictional-999"),
        ("anthropic", "claude-fictional-9-9"),
        ("openai", "gpt-99-custom"),
        ("openai", "my-private-finetune-v1"),
    ):
        assert validate_genai_low_cardinality_model(fake_id, provider=prov) == (
            GENAI_OTHER_MODEL_BUCKET
        )
        assert _canonicalize_genai_model_label(fake_id, provider=prov) == (
            fake_id,
            GENAI_OTHER_MODEL_BUCKET,
        )

    fictional_tok = compute_prompt_cache_telemetry(
        {"prompt_tokens": 77, "completion_tokens": 11},
        provider="openai",
        model="gpt-99-custom",
        is_batch=False,
        cache_ttl="24h",
        is_warmup=True,
        allow_unpriced=True,
    )
    obs_records.append(build_genai_otel_meter_record(fictional_tok, workload="cross_family_eval"))

    # Secret-like IDs strictly rejected in both producer & consumer
    for bad_secret in ("sk-proj-fake-key-123", "sk-ant-api03-fake-secret"):
        with pytest.raises(ValueError, match="secret/token"):
            validate_genai_low_cardinality_model(bad_secret)
        with pytest.raises(ValueError, match="secret/token"):
            _canonicalize_genai_model_label(bad_secret, provider="openai")

    # Cross-provider mismatches still strictly rejected
    with pytest.raises(ValueError, match="belongs to provider"):
        _canonicalize_genai_model_label("gpt-5.6", provider="anthropic")
    with pytest.raises(ValueError, match="belongs to provider"):
        _canonicalize_genai_model_label("claude-fable-5-2", provider="openai")

    receipt = build_genai_meter_receipt(
        obs_records,
        source_generated_at_utc=fresh_src,
        published_at_utc=fresh_pub,
    )
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    try:
        rep = record_genai_otel_metrics(receipt, meter_provider=provider, now_utc=fixed_now)
        metrics = _collect_otel_metrics_by_name(reader)
    finally:
        provider.shutdown()

    assert rep["receipt_status"] == "valid"
    exported_models = {
        str((dp.attributes or {})["gen_ai.request.model"])
        for dp in metrics["gen_ai.client.token.usage"][1]
        if isinstance(dp, HistogramDataPoint)
    }
    expected_set = {m for _, m in expected_models} | {GENAI_OTHER_MODEL_BUCKET}
    assert exported_models == expected_set


def test_item571_sentinel586_r3_p2_3_deduplicates_unchanged_receipt_across_ticks(
    tmp_path: Path,
) -> None:
    """P2-3 (933adcbd): repeated aggregation ticks on an unchanged receipt emit usage once,
    never double-counting within TTL, while newly accumulated completions emit exactly once."""
    from evals.prompt_cache_bank import (
        HttpResponse,
        build_cached_prefix_blocks,
        send_anthropic_message,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import HistogramDataPoint, InMemoryMetricReader

    from tier0_sota.live.performance import aggregate_paper_farm_performance

    t1 = datetime(2026, 12, 6, 12, 1, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 6, 12, 2, 0, tzinfo=UTC)
    t3 = datetime(2026, 12, 6, 12, 3, 0, tzinfo=UTC)
    t4 = datetime(2026, 12, 6, 12, 4, 0, tzinfo=UTC)

    mdir = tmp_path / "dedup_ticks"
    bundle = build_cached_prefix_blocks(
        model="claude-sonnet-5-5",
        system_blocks=["Synthetic deterministic rubric " * 300],
        dynamic_messages=[{"role": "user", "content": "Evaluate synthetic item."}],
        ttl="1h",
        enforce_min_tokens=False,
    )
    responses = iter(
        [
            {
                "id": "syn_dedup_msg_1",
                "model": "claude-sonnet-5-5",
                "usage": {
                    "input_tokens": 200,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 800,
                    "output_tokens": 50,
                },
            },
            {
                "id": "syn_dedup_msg_2",
                "model": "claude-sonnet-5-5",
                "usage": {
                    "input_tokens": 150,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 350,
                    "output_tokens": 25,
                },
            },
        ]
    )

    def _transport(
        _method: str,
        _url: str,
        _headers: Mapping[str, str],
        _body: bytes | None,
        _timeout: float,
    ) -> HttpResponse:
        return HttpResponse(
            status=200,
            headers={},
            body=json.dumps(next(responses)).encode("utf-8"),
        )

    unpriced_preflight_cap = ModelPricing(
        input_usd_per_1m=Decimal("3.00"),
        output_usd_per_1m=Decimal("15.00"),
        cache_read_multiplier=Decimal("0.10"),
    )
    send_anthropic_message(
        bundle,
        api_key="test-key-not-secret",
        daily_budget_usd=Decimal("10.00"),
        pricing_override=unpriced_preflight_cap,
        http_transport=_transport,
        receipt_manifest_dir=mdir,
        receipt_workload="dspy_reflect",
        receipt_source_generated_at_utc=t1,
        receipt_published_at_utc=t1,
    )

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    try:
        # Tick 1 + Tick 2 + Tick 3 on the exact same unchanged receipt -> count MUST remain 1!
        for tick_now in (t1 + timedelta(seconds=10), t2, t3):
            manifest = aggregate_paper_farm_performance(
                mdir,
                output_path=mdir / "paper_farm_live_performance_manifest.json",
                meter_provider=provider,
                now_utc=tick_now,
            )
            assert manifest["genai_telemetry_status"] == "valid"
        metrics_after_3 = _collect_otel_metrics_by_name(reader)
        tok_after_3 = {
            str((dp.attributes or {})["gen_ai.token.type"]): (dp.count, float(dp.sum))
            for dp in metrics_after_3["gen_ai.client.token.usage"][1]
            if isinstance(dp, HistogramDataPoint)
        }
        assert tok_after_3["input"] == (1, pytest.approx(1000.0))
        assert tok_after_3["output"] == (1, pytest.approx(50.0))

        # Completion #2 arrives and accumulates into the receipt; Tick 4 emits ONLY completion #2!
        send_anthropic_message(
            bundle,
            api_key="test-key-not-secret",
            daily_budget_usd=Decimal("10.00"),
            pricing_override=unpriced_preflight_cap,
            http_transport=_transport,
            receipt_manifest_dir=mdir,
            receipt_workload="dspy_reflect",
            receipt_source_generated_at_utc=t4,
            receipt_published_at_utc=t4,
        )
        aggregate_paper_farm_performance(
            mdir,
            output_path=mdir / "paper_farm_live_performance_manifest.json",
            meter_provider=provider,
            now_utc=t4 + timedelta(seconds=5),
        )
        metrics_after_4 = _collect_otel_metrics_by_name(reader)
        tok_after_4 = {
            str((dp.attributes or {})["gen_ai.token.type"]): (dp.count, float(dp.sum))
            for dp in metrics_after_4["gen_ai.client.token.usage"][1]
            if isinstance(dp, HistogramDataPoint)
        }
        assert tok_after_4["input"] == (2, pytest.approx(1500.0))
        assert tok_after_4["output"] == (2, pytest.approx(75.0))
    finally:
        provider.shutdown()

    # Persisted state also deduplicates across separate short-lived MeterProviders (e.g. OTLP ticks)
    state_path = mdir / ".genai_otel_emitted_state.v1.json"
    r1 = InMemoryMetricReader()
    p1 = MeterProvider(metric_readers=[r1])
    try:
        aggregate_paper_farm_performance(
            mdir,
            output_path=mdir / "paper_farm_live_performance_manifest.json",
            meter_provider=p1,
            now_utc=t4 + timedelta(seconds=10),
            genai_dedup_state_path=state_path,
        )
        m1 = _collect_otel_metrics_by_name(r1)
    finally:
        p1.shutdown()
    assert state_path.is_file()
    m1_tok = {
        str((dp.attributes or {})["gen_ai.token.type"]): (dp.count, float(dp.sum))
        for dp in m1["gen_ai.client.token.usage"][1]
        if isinstance(dp, HistogramDataPoint)
    }
    assert m1_tok["input"] == (2, pytest.approx(1500.0))

    r2 = InMemoryMetricReader()
    p2 = MeterProvider(metric_readers=[r2])
    try:
        aggregate_paper_farm_performance(
            mdir,
            output_path=mdir / "paper_farm_live_performance_manifest.json",
            meter_provider=p2,
            now_utc=t4 + timedelta(seconds=20),
            genai_dedup_state_path=state_path,
        )
        m2 = _collect_otel_metrics_by_name(r2)
    finally:
        p2.shutdown()
    assert "gen_ai.client.token.usage" not in m2


def test_item571_sentinel586_r3_nit_corrupt_json_classified_as_corrupt_not_legacy(
    tmp_path: Path,
) -> None:
    """Nit (933adcbd): corrupt JSON produces 'corrupt' (corrupt_json), while genuine legacy
    schema JSON still produces 'legacy' and empty v1 receipt still produces 'verified_empty'."""
    from evals.prompt_cache_bank import GENAI_METER_RECEIPT_FILENAME, write_genai_meter_receipt
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint

    from tier0_sota.live.performance import (
        aggregate_paper_farm_performance,
        validate_genai_meter_receipt,
    )

    fixed_now = datetime(2026, 12, 6, 13, 5, 0, tzinfo=UTC)
    fresh_ts = datetime(2026, 12, 6, 13, 1, 0, tzinfo=UTC)

    # 1) Corrupt JSON receipt -> status == 'corrupt', reason == 'corrupt_json' (NOT 'legacy')
    corrupt_dir = tmp_path / "corrupt_json_manifests"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / GENAI_METER_RECEIPT_FILENAME).write_text("{corrupt-json", encoding="utf-8")

    c_reader = InMemoryMetricReader()
    c_provider = MeterProvider(metric_readers=[c_reader])
    try:
        c_manifest = aggregate_paper_farm_performance(
            corrupt_dir,
            output_path=corrupt_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=c_provider,
            now_utc=fixed_now,
        )
        c_metrics = _collect_otel_metrics_by_name(c_reader)
    finally:
        c_provider.shutdown()

    assert c_manifest["genai_telemetry_status"] == "corrupt"
    c_val = validate_genai_meter_receipt(c_manifest["genai_telemetry"], now_utc=fixed_now)
    assert c_val["status"] == "corrupt"
    assert c_val["reason"] == "corrupt_json"
    assert "gen_ai.client.token.usage" not in c_metrics
    assert any(
        isinstance(dp, NumberDataPoint)
        and (dp.attributes or {}).get("tier0.genai.receipt_status") == "corrupt"
        and int(dp.value) == 1
        for dp in c_metrics["tier0.genai.receipt.status"][1]
    )
    assert any(
        isinstance(dp, NumberDataPoint)
        and (dp.attributes or {}).get("tier0.genai.meter") == "receipt"
        and (dp.attributes or {}).get("tier0.genai.absent_reason") == "corrupt"
        and int(dp.value) == 1
        for dp in c_metrics["tier0.genai.observation.absent"][1]
    )

    # 2) Valid legacy-schema JSON -> still produces 'legacy' (NOT 'corrupt')
    legacy_dir = tmp_path / "legacy_json_manifests"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / GENAI_METER_RECEIPT_FILENAME).write_text(
        json.dumps({"schema_version": "tier0.genai-otel-meter-receipt.v0", "observations": []}),
        encoding="utf-8",
    )
    l_reader = InMemoryMetricReader()
    l_provider = MeterProvider(metric_readers=[l_reader])
    try:
        l_manifest = aggregate_paper_farm_performance(
            legacy_dir,
            output_path=legacy_dir / "paper_farm_live_performance_manifest.json",
            meter_provider=l_provider,
            now_utc=fixed_now,
        )
    finally:
        l_provider.shutdown()
    assert l_manifest["genai_telemetry_status"] == "legacy"

    # 3) Genuine empty v1 receipt -> still produces 'verified_empty'
    empty_dir = tmp_path / "empty_v1_manifests"
    write_genai_meter_receipt(
        empty_dir,
        [],
        batch_lifecycles=[],
        source_generated_at_utc=fresh_ts,
        published_at_utc=fresh_ts,
    )
    e_manifest = aggregate_paper_farm_performance(
        empty_dir,
        output_path=empty_dir / "paper_farm_live_performance_manifest.json",
        now_utc=fixed_now,
    )
    assert e_manifest["genai_telemetry_status"] == "verified_empty"


def test_item571_isolated_src_only_performance_import_without_evals_and_cold_import_ssot(
    tmp_path: Path,
) -> None:
    """PR #269 Shard 2/4 regression: `tier0_sota.live.performance` imports and canonicalizes
    GenAI model labels in an isolated `src/`-only tree with NO `evals/` directory present,
    while cold-importing `evals.prompt_cache_bank` preserves zero `tier0_sota`/`nautilus_trader`/
    `prometheus_client` imports and stays bit-for-bit aligned with the pricing/cache tables."""
    import os
    import shutil
    import subprocess
    import sys

    from evals.prompt_cache_bank import (
        CANONICAL_GENAI_MODELS_BY_PROVIDER,
        DEFAULT_ANTHROPIC_PRICING_BY_MODEL,
        DEFAULT_OPENAI_PRICING_BY_MODEL,
        MIN_CACHEABLE_TOKENS_BY_MODEL,
    )

    # SSOT alignment check with pricing & cache-threshold tables in evals.prompt_cache_bank
    assert (
        set(DEFAULT_ANTHROPIC_PRICING_BY_MODEL.keys()) | set(MIN_CACHEABLE_TOKENS_BY_MODEL.keys())
        <= CANONICAL_GENAI_MODELS_BY_PROVIDER["anthropic"]
    )
    assert (
        set(DEFAULT_OPENAI_PRICING_BY_MODEL.keys())
        <= (CANONICAL_GENAI_MODELS_BY_PROVIDER["openai"])
    )

    isolated_root = tmp_path / "isolated_src_only"
    shutil.copytree(
        REPO_ROOT / "src",
        isolated_root / "src",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    assert not (isolated_root / "evals").exists()

    iso_script = (
        "import importlib.util, json, sys\n"
        "from pathlib import Path\n"
        "repo_root = Path(sys.argv[1]).resolve()\n"
        "iso_root = Path(sys.argv[2]).resolve()\n"
        "iso_src = iso_root / 'src'\n"
        "sys.path[:] = [\n"
        "    str(iso_src),\n"
        "    *[\n"
        "        p for p in sys.path\n"
        "        if p and Path(p).resolve() not in {repo_root, repo_root / 'src'}\n"
        "    ],\n"
        "]\n"
        "assert importlib.util.find_spec('evals') is None\n"
        "import tier0_sota.live.genai_model_labels as labels\n"
        "import tier0_sota.live.performance as perf\n"
        "assert Path(perf.__file__).resolve().is_relative_to(iso_src)\n"
        "assert Path(labels.__file__).resolve().is_relative_to(iso_src)\n"
        "assert 'evals' not in sys.modules\n"
        "assert 'evals.prompt_cache_bank' not in sys.modules\n"
        "canon = perf._canonicalize_genai_model_label\n"
        "results = {\n"
        "    'sonnet55': list(canon('claude-sonnet-5-5', provider='anthropic')),\n"
        "    'gpt56': list(canon('gpt-5.6', provider='openai')),\n"
        "    'fake_anth': list(canon('claude-fictional-9-9', provider='anthropic')),\n"
        "    'fake_oai': list(canon('gpt-99-custom', provider='openai')),\n"
        "}\n"
        "secret_errors = {}\n"
        "for key, val, prov in (\n"
        "    ('sk_oai', 'sk-proj-fake-key-123', 'openai'),\n"
        "    ('sk_anth', 'sk-ant-api03-fake-secret', 'anthropic'),\n"
        "):\n"
        "    try:\n"
        "        perf._canonicalize_genai_model_label(val, provider=prov)\n"
        "    except ValueError as exc:\n"
        "        secret_errors[key] = str(exc)\n"
        "    else:\n"
        "        raise AssertionError(f'secret {val!r} was not rejected')\n"
        "print(json.dumps({'results': results, 'secret_errors': secret_errors}))\n"
    )
    iso_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    iso_env["PYTHONPATH"] = str(isolated_root / "src")
    proc = subprocess.run(
        [sys.executable, "-c", iso_script, str(REPO_ROOT), str(isolated_root)],
        cwd=str(isolated_root),
        env=iso_env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["results"] == {
        "sonnet55": ["claude-sonnet-5-5", "claude-sonnet-5-5"],
        "gpt56": ["gpt-5.6", "gpt-5.6"],
        "fake_anth": ["claude-fictional-9-9", "other"],
        "fake_oai": ["gpt-99-custom", "other"],
    }
    assert "secret/token" in payload["secret_errors"]["sk_oai"]
    assert "secret/token" in payload["secret_errors"]["sk_anth"]

    # Cold-import invariant: importing evals.prompt_cache_bank loads zero tier0_sota /
    # nautilus_trader / prometheus_client modules while using the exact same SSOT rules.
    cold_script = (
        "import json, sys\n"
        "import evals.prompt_cache_bank as pcb\n"
        "forbidden = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m == 'tier0_sota' or m.startswith('tier0_sota.')\n"
        "    or m == 'nautilus_trader' or m.startswith('nautilus_trader.')\n"
        "    or m == 'prometheus_client' or m.startswith('prometheus_client.')\n"
        ")\n"
        "canon = pcb.canonicalize_genai_model_label\n"
        "print(json.dumps({\n"
        "    'forbidden': forbidden,\n"
        "    'sonnet55': list(canon('claude-sonnet-5-5', provider='anthropic')),\n"
        "    'gpt56': list(canon('gpt-5.6', provider='openai')),\n"
        "    'fake': list(canon('gpt-99-custom', provider='openai')),\n"
        "}))\n"
    )
    cold_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    cold_env["PYTHONPATH"] = str(REPO_ROOT)
    cold_proc = subprocess.run(
        [sys.executable, "-c", cold_script],
        cwd=str(REPO_ROOT),
        env=cold_env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    cold_payload = json.loads(cold_proc.stdout.strip().splitlines()[-1])
    assert cold_payload == {
        "forbidden": [],
        "sonnet55": ["claude-sonnet-5-5", "claude-sonnet-5-5"],
        "gpt56": ["gpt-5.6", "gpt-5.6"],
        "fake": ["gpt-99-custom", "other"],
    }


def test_item678_fable3_fail_closed_daily_budget_required_across_all_entrypoints() -> None:
    """Item 678 / FABLE #3: daily_budget_usd=None, <=0, or over-budget MUST fail closed with
    DailyBudgetExceededError and zero HTTP transport calls across ALL 4 send/submit entrypoints."""
    import ast

    # 0. Verify hand-rolled urllib.request / urllib.error transport is retired from the module.
    pcb_src = (REPO_ROOT / "evals" / "prompt_cache_bank.py").read_text(encoding="utf-8")
    tree = ast.parse(pcb_src, filename="evals/prompt_cache_bank.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"urllib.request", "urllib.error"}, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module not in {"urllib.request", "urllib.error"}, node.module

    transport_calls = 0

    def _never_called(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        nonlocal transport_calls
        del method, url, headers, body, timeout
        transport_calls += 1
        return HttpResponse(status=200, body=b'{"id":"unexpected"}', headers={})

    anth_bundle = build_cached_prefix_blocks(
        model="claude-sonnet-4-5-20250929",
        system_blocks=["Deterministic static rubric"],
        dynamic_messages=[{"role": "user", "content": "Evaluate item."}],
        ttl="1h",
        enforce_min_tokens=False,
    )
    oai_req = build_openai_cached_request(
        model="gpt-5-mini",
        static_system_prompt="Deterministic static rubric",
        dynamic_user_content="Evaluate item.",
        response_format=OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
        expected_schema_sha256=OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        enforce_min_tokens=False,
    )
    anth_batch = [AnthropicBatchItem(custom_id="fable3_1", prefix_bundle=anth_bundle)]

    # 1. None, 0, and negative daily_budget_usd MUST fail closed on EVERY send/submit entrypoint.
    for bad_budget in (None, Decimal("0"), Decimal("-1.00")):
        with pytest.raises(DailyBudgetExceededError):
            send_anthropic_message(
                anth_bundle,
                api_key="test-key",
                daily_budget_usd=bad_budget,
                http_transport=_never_called,
            )
        with pytest.raises(DailyBudgetExceededError):
            submit_anthropic_message_batch(
                anth_batch,
                api_key="test-key",
                daily_budget_usd=bad_budget,
                http_transport=_never_called,
            )
        with pytest.raises(DailyBudgetExceededError):
            send_openai_cached_request(
                oai_req,
                api_key="test-key",
                daily_budget_usd=bad_budget,
                http_transport=_never_called,
            )
        with pytest.raises(DailyBudgetExceededError):
            submit_openai_batch(
                input_file_id="file_fable3_01",
                api_key="test-key",
                daily_budget_usd=bad_budget,
                http_transport=_never_called,
            )

    # 2. Over-budget requests MUST fail closed across EVERY send/submit entrypoint.
    with pytest.raises(DailyBudgetExceededError):
        send_anthropic_message(
            anth_bundle,
            api_key="test-key",
            daily_budget_usd=Decimal("0.000001"),
            http_transport=_never_called,
        )
    with pytest.raises(DailyBudgetExceededError):
        submit_anthropic_message_batch(
            anth_batch,
            api_key="test-key",
            daily_budget_usd=Decimal("0.000001"),
            http_transport=_never_called,
        )
    with pytest.raises(DailyBudgetExceededError):
        send_openai_cached_request(
            oai_req,
            api_key="test-key",
            daily_budget_usd=Decimal("0.000001"),
            http_transport=_never_called,
        )
    with pytest.raises(DailyBudgetExceededError):
        submit_openai_batch(
            input_file_id="file_fable3_02",
            api_key="test-key",
            daily_budget_usd=Decimal("1.00"),
            prior_daily_spend_usd=Decimal("0.80"),
            estimated_batch_spend_usd=Decimal("0.25"),
            http_transport=_never_called,
        )
    with pytest.raises(DailyBudgetExceededError):
        submit_openai_batch(
            input_file_id="file_fable3_03",
            api_key="test-key",
            daily_budget_usd=Decimal("0.000001"),
            batch_requests=[oai_req],
            http_transport=_never_called,
        )
    with pytest.raises(DailyBudgetExceededError):
        submit_openai_batch(
            input_file_id="file_fable3_04",
            api_key="test-key",
            daily_budget_usd=Decimal("1.00"),
            prior_daily_spend_usd=Decimal("1.00"),
            http_transport=_never_called,
        )
    # 3. Unpriced models MUST fail closed unless caller supplies an explicit pricing_override.
    unpriced_bundle = build_cached_prefix_blocks(
        model="claude-opus-5-5",
        system_blocks=["Deterministic static rubric"],
        dynamic_messages=[{"role": "user", "content": "Evaluate item."}],
        ttl="1h",
        enforce_min_tokens=False,
    )
    with pytest.raises(ValueError, match="Unknown model pricing"):
        send_anthropic_message(
            unpriced_bundle,
            api_key="test-key",
            daily_budget_usd=Decimal("10.00"),
            http_transport=_never_called,
        )
    assert transport_calls == 0


def test_sentinel_703_r1_p1_1_strict_http_client_uses_httpx2_not_legacy_httpx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sentinel 703 R1 P1-1: _build_strict_sdk_http_client must build httpx2.Client (never legacy
    httpx.Client) with follow_redirects=False, trust_env=False, explicit close(), and clean
    lifecycle even when an SDK client does not close a custom http_client."""
    import importlib.util
    import sys

    httpx2 = pytest.importorskip("httpx2")
    from evals.prompt_cache_bank import _build_strict_sdk_http_client

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")

    client = _build_strict_sdk_http_client(7.5)
    try:
        assert isinstance(client, httpx2.Client)
        assert type(client).__module__.split(".")[0] == "httpx2"
        assert client.follow_redirects is False
        assert client._trust_env is False
        assert not getattr(client, "_mounts", {})
        assert client.is_closed is False
        if importlib.util.find_spec("httpx") is not None:
            import httpx as legacy_httpx

            assert not isinstance(client, legacy_httpx.Client)
    finally:
        client.close()
    assert client.is_closed is True

    # Negative check: blocking legacy `httpx` MUST NOT break _build_strict_sdk_http_client.
    monkeypatch.setitem(sys.modules, "httpx", None)
    isolated_client = _build_strict_sdk_http_client(3.0)
    try:
        assert isinstance(isolated_client, httpx2.Client)
        assert isolated_client.follow_redirects is False
        assert isolated_client._trust_env is False
    finally:
        isolated_client.close()

    # Lifecycle check: sdk_http_transport closes custom httpx2.Client even when sdk_client.close()
    # leaves a user-supplied custom client open (matching Stainless anthropic/openai SDK behavior).
    created_clients: list[Any] = []

    def _mock_handler(request: Any) -> Any:
        del request
        return httpx2.Response(status_code=200, content=b'{"ok":true}')

    def _tracked_http_client(timeout: float) -> Any:
        c = httpx2.Client(
            transport=httpx2.MockTransport(_mock_handler),
            follow_redirects=False,
            trust_env=False,
            timeout=timeout,
        )
        created_clients.append(c)
        return c

    class _CustomClientPreservingSDK:
        def __init__(self, http_client: Any) -> None:
            self._client = http_client

        def close(self) -> None:
            # Mirrors official SDK SyncAPIClient.close() when _custom_http_client is True.
            return None

    monkeypatch.setattr(
        "evals.prompt_cache_bank._build_strict_sdk_http_client", _tracked_http_client
    )
    monkeypatch.setattr(
        "evals.prompt_cache_bank._build_provider_sdk_client",
        lambda _p, *, base_url, api_key, timeout, http_client: _CustomClientPreservingSDK(
            http_client
        ),
    )
    resp = sdk_http_transport(
        "POST",
        "http://127.0.0.1:20128/v1/messages",
        {"x-api-key": "test-key"},
        b"{}",
        5.0,
    )
    assert resp.status == 200
    assert len(created_clients) == 1
    assert created_clients[0].is_closed is True

    # Fail-closed check: missing httpx2 produces an actionable off-hot-path-llm RuntimeError.
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "httpx2", None)
    with pytest.raises(RuntimeError, match="httpx2"):
        _build_strict_sdk_http_client(5.0)


def test_sentinel_703_r1_p1_1_unmocked_sdk_constructors_accept_httpx2_client() -> None:
    """Sentinel 703 R1 P1-1: Unmocked anthropic.Anthropic (and openai.OpenAI if installed)
    accept _build_strict_sdk_http_client() httpx2.Client without TypeError, while rejecting
    legacy httpx.Client."""
    import importlib.util

    httpx2 = pytest.importorskip("httpx2")
    anthropic = pytest.importorskip("anthropic")
    from evals.prompt_cache_bank import (
        _build_provider_sdk_client,
        _build_strict_sdk_http_client,
    )

    anth_http = _build_strict_sdk_http_client(5.0)
    anth_sdk: Any = None
    try:
        assert isinstance(anth_http, httpx2.Client)
        assert anth_http.follow_redirects is False
        assert anth_http._trust_env is False
        anth_sdk = _build_provider_sdk_client(
            "anthropic",
            base_url="https://api.anthropic.com",
            api_key="sk-ant-test-unmocked",
            timeout=5.0,
            http_client=anth_http,
        )
        assert isinstance(anth_sdk, anthropic.Anthropic)
        assert anth_sdk._client is anth_http
    finally:
        if anth_sdk is not None:
            anth_sdk.close()
        if not anth_http.is_closed:
            anth_http.close()

    if importlib.util.find_spec("openai") is not None:
        import openai  # ty: ignore[import-not-found]

        oai_http = _build_strict_sdk_http_client(5.0)
        oai_sdk: Any = None
        try:
            assert isinstance(oai_http, httpx2.Client)
            oai_sdk = _build_provider_sdk_client(
                "openai",
                base_url="https://api.openai.com/v1",
                api_key="sk-test-unmocked",
                timeout=5.0,
                http_client=oai_http,
            )
            assert isinstance(oai_sdk, openai.OpenAI)
            assert oai_sdk._client is oai_http
        finally:
            if oai_sdk is not None:
                oai_sdk.close()
            if not oai_http.is_closed:
                oai_http.close()

    # Negative check: legacy httpx.Client MUST be rejected by anthropic==2.17.0 with TypeError.
    if importlib.util.find_spec("httpx") is not None:
        import httpx as legacy_httpx

        legacy_http = legacy_httpx.Client(
            follow_redirects=False,
            trust_env=False,
            timeout=5.0,
        )
        try:
            with pytest.raises(TypeError, match="httpx2"):
                anthropic.Anthropic(
                    api_key="sk-ant-test-unmocked",
                    base_url="https://api.anthropic.com",
                    max_retries=0,
                    timeout=5.0,
                    http_client=legacy_http,
                )
        finally:
            legacy_http.close()
