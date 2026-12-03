"""100% offline test suite for Item #291 Track B banked prompt-cache & batch engine."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Callable, Mapping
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
    """R4 F4 (P1): Timeout or IncompleteRead while reading an HTTPError body MUST close the
    response cleanly and raise a sanitized allowlisted diagnostic OUTSIDE all except scopes with
    BOTH __cause__ is None AND __context__ is None and zero leaked partial body bytes."""
    import http.client
    import urllib.error

    for failure_exc in (
        http.client.IncompleteRead(b"SYNTHETIC_PARTIAL_BODY_SECRET_TOKEN", 256),
        TimeoutError("SYNTHETIC_SOCKET_TIMEOUT_SECRET"),
        ConnectionResetError(104, "SYNTHETIC_SOCKET_RESET_SECRET"),
    ):
        closed_flag = False

        class _ExplodingErrorFP:
            def __init__(self, exc_to_raise: Exception) -> None:
                self._exc_to_raise = exc_to_raise

            def read(self) -> bytes:
                raise self._exc_to_raise

            def close(self) -> None:
                nonlocal closed_flag
                closed_flag = True

        class _FailingBodyHTTPErrorOpener:
            def __init__(self, exc_to_raise: Exception) -> None:
                self._exc_to_raise = exc_to_raise

            def open(self, req: Any, timeout: float = 5.0) -> Any:
                del req, timeout
                fp = _ExplodingErrorFP(self._exc_to_raise)
                raise urllib.error.HTTPError(
                    url="https://api.openai.com/v1/chat/completions",
                    code=502,
                    msg="Bad Gateway SYNTHETIC_HEADER_SECRET",
                    hdrs=http.client.HTTPMessage(),
                    fp=cast(Any, fp),
                )

        opener_instance = _FailingBodyHTTPErrorOpener(failure_exc)
        monkeypatch.setattr(
            "evals.prompt_cache_bank._build_strict_no_redirect_opener",
            lambda _opener=opener_instance: _opener,
        )
        with pytest.raises(RuntimeError, match="HTTP transport error") as exc_info:
            urllib_http_transport(
                "POST", "https://api.openai.com/v1/chat/completions", {}, b"{}", 5.0
            )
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
        anth_bundle, base_url="http://127.0.0.1:20128/v1", http_transport=_capture_transport
    )
    send_anthropic_message(
        anth_bundle, base_url="http://127.0.0.1:20129/v1", http_transport=_capture_transport
    )
    send_openai_cached_request(
        oai_req, base_url="http://127.0.0.1:20128", http_transport=_capture_transport
    )
    send_openai_cached_request(
        oai_req, base_url="http://127.0.0.1:20129/v1", http_transport=_capture_transport
    )
    submit_anthropic_message_batch(
        [AnthropicBatchItem(custom_id="f9_1", prefix_bundle=anth_bundle)],
        base_url="http://127.0.0.1:20129/v1",
        http_transport=_capture_transport,
    )
    submit_openai_batch(
        input_file_id="file_f9_1",
        base_url="http://127.0.0.1:20129/v1",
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

    def _counting_opener() -> Any:
        nonlocal opener_builds
        opener_builds += 1
        raise AssertionError("urllib opener must never be built for a rejected :8080 target")

    monkeypatch.setattr(pcb, "_build_strict_no_redirect_opener", _counting_opener)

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
                urllib_http_transport("POST", f"{bad.rstrip('/')}{path}", {}, b"{}", 5.0)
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
        send_openai_cached_request(oai_req, base_url=base, http_transport=_capture)
        send_anthropic_message(anth_bundle, base_url=base, http_transport=_capture)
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
                http_transport=t,
            ),
        ),
        (
            "send_openai_cached_request",
            lambda t: send_openai_cached_request(
                oai_req,
                base_url="http://127.0.0.1:20128/v1",
                api_key="synth-r5-key",
                http_transport=t,
            ),
        ),
        (
            "submit_anthropic_message_batch",
            lambda t: submit_anthropic_message_batch(
                [AnthropicBatchItem(custom_id="r5_raw_b", prefix_bundle=anth_bundle)],
                base_url="http://127.0.0.1:20128/v1",
                api_key="synth-r5-key",
                http_transport=t,
            ),
        ),
        (
            "submit_openai_batch",
            lambda t: submit_openai_batch(
                input_file_id="file_r5_raw_001",
                base_url="http://127.0.0.1:20128/v1",
                api_key="synth-r5-key",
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
