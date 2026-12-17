"""Wave 40 offline contract tests: 3-family paid-key `omniroute-direct` & Neon 5120/3072 headroom.

Strictly offline, zero-network, deterministic, and safe under both normal Python and `python -O`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import dspy
import pytest
import scripts.run_promptfoo_live as pf
import yaml

from tier0_sota.catalyst_research import (
    CLAUDE_OPUS_55_MIN_OUTPUT_TOKENS,
    DEFAULT_CATALYST_RAG_INDEX,
    DEFAULT_OMNIROUTE_API_BASE,
    DEFAULT_OMNIROUTE_MODELS,
    GEMINI4_CARBON_MIN_OUTPUT_TOKENS,
    GEMINI4_NEON_MIN_OUTPUT_TOKENS,
    GEMINI4_NEON_THINKING_BUDGET_TOKENS,
    OMNIROUTE_DEFAULT_MAX_TOKENS,
    OMNIROUTE_DIRECT_TRANSPORT_MODE,
    OMNIROUTE_FRONTIER_PAID_KEY_MODELS,
    OMNIROUTE_MAX_OUTPUT_TOKENS,
    OMNIROUTE_MIN_OUTPUT_TOKENS,
    OMNIROUTE_PAID_KEY_MODELS,
    OMNIROUTE_PAID_KEY_MODELS_BY_FAMILY,
    CatalystResearchOperator,
    CatalystResearchProgram,
    OmniRouteDirectPolicyError,
    build_catalyst_gepa_optimizer,
    build_omniroute_direct_dspy_lm,
    omniroute_direct_dspy_model_id,
    resolve_omniroute_api_key,
    resolve_omniroute_direct_config,
    resolve_omniroute_model_min_tokens,
    resolve_omniroute_model_thinking_budget,
    run_catalyst_dspy_reflection,
    validate_omniroute_direct_model,
    validate_omniroute_loopback_api_base,
)
from tier0_sota.catalysts import (
    EFFECTIVE_PREWALL_NS,
    CatalystCategory,
    CatalystDirection,
    CatalystEventV1,
    UpstreamCitationV1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
AS_OF_NS = EFFECTIVE_PREWALL_NS - 3_600_000_000_000

VALID_OMNIROUTE_ENV: dict[str, str] = {
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
    "OMNIROUTE_API_KEY": "unit-test-scoped-omniroute-token",
}


@pytest.fixture(autouse=True)
def _isolate_omniroute_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Wave 40 tests immune to ambient shell BANKED_API_TRANSPORT / OMNIROUTE_* vars."""
    for env_var in (
        "BANKED_API_TRANSPORT",
        "OMNIROUTE_EMERGENCY_FALLBACK",
        "OMNIROUTE_API_KEY",
        "OMNIROUTE_MASTER_API_KEY",
        "OMNIROUTE_USE_OAUTH",
        "TIER0_OMNIROUTE_USE_OAUTH",
        "OMNIROUTE_ENABLE_OAUTH",
        "OMNIROUTE_OAUTH_FALLBACK",
        "OMNIROUTE_AUTH_MODE",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)


def _sample_event() -> CatalystEventV1:
    cit = UpstreamCitationV1(
        citation_id="CIT_W40_FDA_01",
        source_name="openFDA",
        source_repo_or_api="FDA/openfda",
        source_url="https://open.fda.gov/",
        spdx_license="CC0-1.0",
        pinned_ref_or_version="v2",
        retrieved_at_utc=datetime(2026, 10, 14, 18, 0, tzinfo=UTC),
    )
    return CatalystEventV1(
        event_id="EVT_W40_BIOT_01",
        symbol="BIOT",
        sector="BIOTECH",
        category=CatalystCategory.FDA_CATALYST,
        sub_type="ADCOM_11_2",
        title="BIOT Phase 3 Oncology AdCom 11-2 Vote",
        scheduled_date_utc=datetime(2026, 10, 15, 14, 0, tzinfo=UTC),
        known_at_ns=AS_OF_NS - 60_000_000_000,
        event_window_start_utc=datetime(2026, 10, 15, 13, 30, tzinfo=UTC),
        event_window_end_utc=datetime(2026, 10, 15, 20, 0, tzinfo=UTC),
        direction=CatalystDirection.LONG,
        impact_score=Decimal("92.00"),
        binary_risk_flag=True,
        metadata={"adcom_yes": 11, "adcom_no": 2},
        citation=cit,
    )


def test_risk_sha256_zero_litellm_and_zero_asserts_in_catalyst_research() -> None:
    """Verify immutable risk.py, zero banned/litellm imports, and -O parity (0 asserts)."""
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256

    src_path = REPO_ROOT / "src" / "tier0_sota" / "catalyst_research.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    banned_roots = {
        "litellm",
        "urllib",
        "http",
        "socket",
        "websockets",
        "requests",
        "httpx",
        "aiohttp",
        "ib_async",
        "openai",
        "anthropic",
    }
    assert_nodes: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assert_nodes.append(node.lineno)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] not in banned_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] not in banned_roots

    assert assert_nodes == [], (
        "catalyst_research.py must have zero assert statements for python -O parity: "
        f"{assert_nodes}"
    )


def test_three_family_paid_key_catalog_config_and_lm15_builders() -> None:
    """Verify all 3 paid-key OmniRoute families wire cleanly on native lm15 with >=4096 floor."""
    assert DEFAULT_OMNIROUTE_API_BASE == "http://127.0.0.1:20128/v1"
    assert DEFAULT_OMNIROUTE_MODELS == ("openai/gpt-6.3-astra",)
    assert OMNIROUTE_MIN_OUTPUT_TOKENS == 4096
    assert OMNIROUTE_DEFAULT_MAX_TOKENS == 4096
    assert OMNIROUTE_PAID_KEY_MODELS == (
        "gemini/gemini-4-hydrogen",
        "openai/gpt-6.3-astra",
        "anthropic/claude-haiku-5-5",
    )
    assert dict(OMNIROUTE_PAID_KEY_MODELS_BY_FAMILY) == {
        "gemini": "gemini/gemini-4-hydrogen",
        "openai": "openai/gpt-6.3-astra",
        "anthropic": "anthropic/claude-haiku-5-5",
    }

    cfg = resolve_omniroute_direct_config(env=VALID_OMNIROUTE_ENV)
    assert cfg.transport_mode == OMNIROUTE_DIRECT_TRANSPORT_MODE
    assert cfg.api_base == "http://127.0.0.1:20128/v1"
    assert cfg.models == OMNIROUTE_PAID_KEY_MODELS
    assert cfg.families == ("gemini", "openai", "anthropic")
    assert cfg.max_tokens == 4096
    assert cfg.credits_only_fail_closed is True
    assert cfg.emergency_fallback_disabled is True
    assert cfg.fable_blocked is True
    assert cfg.api_key_source == "OMNIROUTE_API_KEY"
    # Raw key must never appear in repr or sanitized dict.
    assert "unit-test-scoped-omniroute-token" not in repr(cfg)
    assert "unit-test-scoped-omniroute-token" not in json.dumps(cfg.to_dict())

    # Deduplication preserves order; loopback normalization accepts port-only and [::1].
    dedup_cfg = resolve_omniroute_direct_config(
        models=(
            "GEMINI/GEMINI-4-HYDROGEN",
            "openai/gpt-6.3-astra",
            "gemini/gemini-4-hydrogen",
            "anthropic/claude-haiku-5-5",
        ),
        api_base="http://127.0.0.1:20128",
        max_tokens=8192,
        env=VALID_OMNIROUTE_ENV,
    )
    assert dedup_cfg.models == OMNIROUTE_PAID_KEY_MODELS
    assert dedup_cfg.api_base == "http://127.0.0.1:20128/v1"
    assert dedup_cfg.max_tokens == 8192
    assert validate_omniroute_loopback_api_base("http://[::1]:20128/v1/") == "http://[::1]:20128/v1"

    for family, canonical in OMNIROUTE_PAID_KEY_MODELS_BY_FAMILY.items():
        assert validate_omniroute_direct_model(f"  {canonical.upper()}  ") == (family, canonical)
        dspy_id = omniroute_direct_dspy_model_id(canonical)
        assert dspy_id == f"openai/{canonical}"

        lm = build_omniroute_direct_dspy_lm(
            model=canonical,
            max_tokens=4096,
            env=VALID_OMNIROUTE_ENV,
        )
        assert lm.model == dspy_id
        assert lm.model_type == "chat"
        assert lm.kwargs["api_base"] == "http://127.0.0.1:20128/v1"
        assert lm.kwargs["max_tokens"] == 4096
        assert lm.num_retries == 0
        assert lm._capability_engine == "lm15"
        assert getattr(dspy.cache, "enable_disk_cache", None) is False

        gepa = build_catalyst_gepa_optimizer(
            model=canonical,
            max_metric_calls=4,
            transport_mode="omniroute-direct",
            max_tokens=4096,
            credits_only_fail_closed=True,
            env=VALID_OMNIROUTE_ENV,
        )
        assert isinstance(gepa, dspy.GEPA)

    # W50C: Canonical frontier expansion (Neon 5120/3072, Carbon >=8192, Opus >=4096) +
    # canonical dspy_self_reflect / decimal_meter delegation + num_retries==0 + pool/TTL guards.
    assert "gemini/gemini-4-neon" in OMNIROUTE_FRONTIER_PAID_KEY_MODELS
    assert "gemini/gemini-4-carbon" in OMNIROUTE_FRONTIER_PAID_KEY_MODELS
    assert "anthropic/claude-opus-5-5" in OMNIROUTE_FRONTIER_PAID_KEY_MODELS
    assert (
        resolve_omniroute_model_min_tokens("gemini/gemini-4-neon")
        == GEMINI4_NEON_MIN_OUTPUT_TOKENS
        == 5120
    )
    assert (
        resolve_omniroute_model_thinking_budget("gemini/gemini-4-neon")
        == GEMINI4_NEON_THINKING_BUDGET_TOKENS
        == 3072
    )
    assert (
        resolve_omniroute_model_min_tokens("gemini/gemini-4-carbon")
        == GEMINI4_CARBON_MIN_OUTPUT_TOKENS
        == 8192
    )
    assert (
        resolve_omniroute_model_min_tokens("anthropic/claude-opus-5-5")
        == CLAUDE_OPUS_55_MIN_OUTPUT_TOKENS
        == 4096
    )

    neon_cfg = resolve_omniroute_direct_config(
        model="gemini/gemini-4-neon", env=VALID_OMNIROUTE_ENV
    )
    assert neon_cfg.max_tokens == 5120
    assert neon_cfg.thinking_budget == 3072
    assert neon_cfg.canonical_delegated is True
    neon_lm = build_omniroute_direct_dspy_lm(model="gemini/gemini-4-neon", env=VALID_OMNIROUTE_ENV)
    assert neon_lm.model == "openai/gemini/gemini-4-neon"
    assert neon_lm.kwargs["max_tokens"] == 5120
    assert neon_lm.kwargs["thinking_budget"] == 3072
    assert neon_lm.num_retries == 0
    assert neon_lm._capability_engine == "lm15"

    carbon_cfg = resolve_omniroute_direct_config(
        model="gemini/gemini-4-carbon", env=VALID_OMNIROUTE_ENV
    )
    assert carbon_cfg.max_tokens == 8192
    carbon_lm = build_omniroute_direct_dspy_lm(
        model="gemini/gemini-4-carbon", env=VALID_OMNIROUTE_ENV
    )
    assert carbon_lm.model == "openai/gemini/gemini-4-carbon"
    assert carbon_lm.kwargs["max_tokens"] == 8192
    assert carbon_lm.num_retries == 0

    opus_lm = build_omniroute_direct_dspy_lm(
        model="anthropic/claude-opus-5-5", env=VALID_OMNIROUTE_ENV
    )
    assert opus_lm.model == "openai/anthropic/claude-opus-5-5"
    assert opus_lm.kwargs["max_tokens"] == 4096
    assert opus_lm.num_retries == 0

    # Neon < 5120, Carbon < 8192, num_retries > 0, cache-TTL, and pool overrun fail closed.
    with pytest.raises(OmniRouteDirectPolicyError, match="Output token floor"):
        build_omniroute_direct_dspy_lm(
            model="gemini/gemini-4-neon", max_tokens=4096, env=VALID_OMNIROUTE_ENV
        )
    with pytest.raises(OmniRouteDirectPolicyError, match="Output token floor"):
        build_omniroute_direct_dspy_lm(
            model="gemini/gemini-4-carbon", max_tokens=5120, env=VALID_OMNIROUTE_ENV
        )
    with pytest.raises(OmniRouteDirectPolicyError, match="num_retries must be 0"):
        build_omniroute_direct_dspy_lm(
            model="openai/gpt-6.3-astra", num_retries=1, env=VALID_OMNIROUTE_ENV
        )
    with pytest.raises(OmniRouteDirectPolicyError, match="cache_write_ttl"):
        resolve_omniroute_direct_config(
            model="anthropic/claude-opus-5-5",
            cache_control={"type": "ephemeral", "ttl": "1h"},
            cache_write_ttl="none",
            env=VALID_OMNIROUTE_ENV,
        )
    with pytest.raises(OmniRouteDirectPolicyError, match="pool headroom"):
        resolve_omniroute_direct_config(
            model="openai/gpt-6.3-astra",
            daily_budget_usd=Decimal("5.00"),
            env={
                **VALID_OMNIROUTE_ENV,
                "TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD": "2.00",
            },
        )
    with pytest.raises(OmniRouteDirectPolicyError, match="enforce_pool_balance"):
        resolve_omniroute_direct_config(
            model="openai/gpt-6.3-astra",
            enforce_pool_balance=True,
            env=VALID_OMNIROUTE_ENV,
        )


def test_least_privilege_api_key_precedence_and_fail_closed_missing_key() -> None:
    """Enforce explicit -> OMNIROUTE_API_KEY -> OMNIROUTE_MASTER_API_KEY; never OPENAI_API_KEY."""
    key, src = resolve_omniroute_api_key(
        api_key="unit-test-explicit-token",
        env={
            "OMNIROUTE_API_KEY": "unit-test-scoped-token",
            "OMNIROUTE_MASTER_API_KEY": "unit-test-master-token",
        },
    )
    assert (key, src) == ("unit-test-explicit-token", "explicit")

    key, src = resolve_omniroute_api_key(
        env={
            "OMNIROUTE_API_KEY": "unit-test-scoped-token",
            "OMNIROUTE_MASTER_API_KEY": "unit-test-master-token",
        }
    )
    assert (key, src) == ("unit-test-scoped-token", "OMNIROUTE_API_KEY")

    key, src = resolve_omniroute_api_key(
        env={
            "OMNIROUTE_API_KEY": "   ",
            "OMNIROUTE_MASTER_API_KEY": "unit-test-master-token",
        }
    )
    assert (key, src) == ("unit-test-master-token", "OMNIROUTE_MASTER_API_KEY")

    # Never fall back to OPENAI_API_KEY or hardcoded placeholder under omniroute-direct.
    with pytest.raises(OmniRouteDirectPolicyError, match="Missing paid OmniRoute credential"):
        resolve_omniroute_api_key(env={"OPENAI_API_KEY": "unit-test-openai-only"})

    for bad_explicit in (
        "",
        "   ",
        "bad\nkey",
        "bad\rkey",
        "bad\x00key",
        "bad\u200bkey",
        "bad\x85key",
        "bad\u2028key",
        "omniroute",
        "omniroute-local-no-key",
        "placeholder",
        "dummy",
        "test",
    ):
        with pytest.raises(OmniRouteDirectPolicyError):
            resolve_omniroute_api_key(api_key=bad_explicit, env=VALID_OMNIROUTE_ENV)

    with pytest.raises(OmniRouteDirectPolicyError, match="control characters"):
        resolve_omniroute_api_key(
            env={
                "OMNIROUTE_API_KEY": "corrupted\nkey",
                "OMNIROUTE_MASTER_API_KEY": "unit-test-master-token",
            }
        )


@pytest.mark.parametrize(
    "fable_model",
    [
        "anthropic/claude-fable-5-2",
        "claude-fable-5-2",
        "openai/claude-fable-5-2",
        "ANTHROPIC/CLAUDE-FABLE-5-1",
        "gemini/fable-preview",
    ],
)
def test_zero_percent_claude_fable_hard_blocked_everywhere(fable_model: str) -> None:
    """Hard-block Claude Fable across omniroute-direct, legacy reflection, and GEPA builders."""
    with pytest.raises(OmniRouteDirectPolicyError, match="Claude Fable"):
        validate_omniroute_direct_model(fable_model)

    with pytest.raises(OmniRouteDirectPolicyError, match="Claude Fable"):
        resolve_omniroute_direct_config(model=fable_model, env=VALID_OMNIROUTE_ENV)

    with pytest.raises(OmniRouteDirectPolicyError, match="Claude Fable"):
        run_catalyst_dspy_reflection(
            "Evaluate BIOT catalyst",
            offline=True,
            model=fable_model,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )

    # Even in legacy/offline mode, 0% Fable is hard-blocked.
    with pytest.raises(OmniRouteDirectPolicyError, match="Claude Fable"):
        run_catalyst_dspy_reflection("Evaluate BIOT catalyst", offline=True, model=fable_model)

    with pytest.raises(OmniRouteDirectPolicyError, match="Claude Fable"):
        build_catalyst_gepa_optimizer(model=fable_model)

    injected_fable_lm = dspy.LM(
        model=fable_model,
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-token",
        max_tokens=4096,
    )
    with pytest.raises(OmniRouteDirectPolicyError, match="Claude Fable"):
        build_catalyst_gepa_optimizer(reflection_lm=injected_fable_lm)


@pytest.mark.parametrize(
    "bad_max_tokens",
    [
        0,
        -1,
        512,
        1024,
        2048,
        4095,
        OMNIROUTE_MAX_OUTPUT_TOKENS + 1,
        10**9,
        True,
        False,
        "4096",
        4096.0,
        None,
    ],
)
def test_output_token_floor_4096_fails_closed(bad_max_tokens: Any) -> None:
    """Enforce strict integer max_tokens >= 4096 across config, LM, GEPA, and reflection."""
    with pytest.raises(OmniRouteDirectPolicyError):
        resolve_omniroute_direct_config(max_tokens=bad_max_tokens, env=VALID_OMNIROUTE_ENV)

    with pytest.raises(OmniRouteDirectPolicyError):
        build_omniroute_direct_dspy_lm(max_tokens=bad_max_tokens, env=VALID_OMNIROUTE_ENV)

    with pytest.raises(OmniRouteDirectPolicyError):
        run_catalyst_dspy_reflection(
            "Evaluate BIOT catalyst",
            offline=True,
            transport_mode="omniroute-direct",
            max_tokens=bad_max_tokens,
            env=VALID_OMNIROUTE_ENV,
        )

    with pytest.raises(OmniRouteDirectPolicyError):
        build_catalyst_gepa_optimizer(max_tokens=bad_max_tokens)


@pytest.mark.parametrize(
    ("bad_model", "expected_match"),
    [
        ("combo/best-reasoning", "combo/\\*"),
        ("openai/combo/fast", "combo/\\*"),
        ("auto/best-reasoning", "auto/\\*"),
        ("openai/auto/best-reasoning", "auto/\\*"),
        ("gemini/gemini-2.5-pro", "Legacy model"),
        ("gemini/gemini-3.5-flash-lite", "Legacy model"),
        ("gemini/gemini-3.8-flash", "Legacy model"),
        ("openai/gpt-6.2", "Legacy model"),
        ("openai/gpt-5-mini", "Legacy model"),
        ("openai/o3-mini", "Legacy model"),
        ("anthropic/claude-opus-4-6", "Legacy model"),
        ("anthropic/claude-sonnet-4-5", "Legacy model"),
        ("anthropic/claude-haiku-4-5", "Legacy model"),
        ("anthropic/claude-opus-5-5", "allowlist"),
        ("gemini/gemini-4-neon", "allowlist"),
        ("openai/unknown-model", "allowlist"),
    ],
)
def test_combo_auto_legacy_and_unlisted_models_fail_closed(
    bad_model: str, expected_match: str
) -> None:
    """Reject combo/*, auto/*, retired legacy, and unlisted models; enforce frontier floors."""
    # W50C: opus-5-5 & gemini-4-neon are now admitted frontier models (preserving node IDs!),
    # verified at canonical floors while rejecting below-floor tokens & unlisted models.
    if bad_model == "anthropic/claude-opus-5-5":
        assert validate_omniroute_direct_model(bad_model) == ("anthropic", bad_model)
        with pytest.raises(OmniRouteDirectPolicyError, match="Output token floor"):
            resolve_omniroute_direct_config(
                model=bad_model, max_tokens=2048, env=VALID_OMNIROUTE_ENV
            )
        with pytest.raises(OmniRouteDirectPolicyError, match="allowlist"):
            validate_omniroute_direct_model("anthropic/claude-unknown-9")
        return
    if bad_model == "gemini/gemini-4-neon":
        assert validate_omniroute_direct_model(bad_model) == ("gemini", bad_model)
        with pytest.raises(OmniRouteDirectPolicyError, match="Output token floor"):
            resolve_omniroute_direct_config(
                model=bad_model, max_tokens=4096, env=VALID_OMNIROUTE_ENV
            )
        with pytest.raises(OmniRouteDirectPolicyError, match="allowlist"):
            validate_omniroute_direct_model("gemini/gemini-4-unknown")
        return

    with pytest.raises(OmniRouteDirectPolicyError, match=expected_match):
        validate_omniroute_direct_model(bad_model)

    with pytest.raises(OmniRouteDirectPolicyError, match=expected_match):
        run_catalyst_dspy_reflection(
            "Evaluate BIOT catalyst",
            offline=True,
            model=bad_model,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )


@pytest.mark.parametrize(
    "bad_api_base",
    [
        "",
        "   ",
        "https://api.openai.com/v1",
        "https://example.com:20128/v1",
        "http://0.0.0.0:20128/v1",
        "http://localhost:20128/v1",
        "http://192.168.1.50:20128/v1",
        "http://10.0.0.1:20128/v1",
        "http://127.0.0.2:20128/v1",
        "http://127.1:20128/v1",
        "http://2130706433:20128/v1",
        "http://[0:0:0:0:0:0:0:1]:20128/v1",
        "http://127.0.0.1/v1",
        "http://127.0.0.1:0/v1",
        "http://127.0.0.1:65536/v1",
        "http://127.0.0.1:020128/v1",
        "http://127.0.0.1:4001/v1",
        "http://127.0.0.1:7496/v1",
        "http://127.0.0.1:8796/v1",
        "http://127.0.0.1:8798/v1",
        "http://127.0.0.1:20128/combo/v1",
        "http://127.0.0.1:20128/auto/v1",
        "http://127.0.0.1:20128/v1/../admin",
        "http://127.0.0.1:20128/v1?x=1",
        "http://127.0.0.1:20128/v1#frag",
        "http://user:pass@127.0.0.1:20128/v1",
        "http\u017f://127.0.0.1:20128/v1",
        "ftp://127.0.0.1:20128/v1",
    ],
)
def test_non_loopback_live_port_and_smuggled_api_bases_fail_closed(bad_api_base: str) -> None:
    """Enforce strict canonical loopback 127.0.0.1 / [::1] host, safe port, and /v1 path."""
    with pytest.raises(OmniRouteDirectPolicyError):
        validate_omniroute_loopback_api_base(bad_api_base)

    with pytest.raises(OmniRouteDirectPolicyError):
        run_catalyst_dspy_reflection(
            "Evaluate BIOT catalyst",
            offline=True,
            api_base=bad_api_base,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )


def test_api_base_errors_redact_embedded_credentials_and_query_tokens() -> None:
    """Error messages must never echo userinfo or query secrets from malformed api_base URLs."""
    for bad_url, secret in (
        ("http://u:UNIT_SECRET_USERINFO_999@127.0.0.1:20128/v1", "UNIT_SECRET_USERINFO_999"),
        ("http://127.0.0.1:20128/v1?api_key=UNIT_SECRET_QUERY_999", "UNIT_SECRET_QUERY_999"),
        ("http://UNIT_SECRET_HOST_999.invalid:20128/v1", "UNIT_SECRET_HOST_999"),
    ):
        with pytest.raises(OmniRouteDirectPolicyError) as exc_info:
            validate_omniroute_loopback_api_base(bad_url)
        assert secret not in str(exc_info.value)


def test_credits_only_emergency_fallback_oauth_and_injected_lm_guards() -> None:
    """Verify credits_only=False, emergency fallback, OAuth overrides, and litellm LM fail."""
    bad_credits_cases: tuple[Any, ...] = (False, 0, 1, "true", None)
    for bad_credits in bad_credits_cases:
        with pytest.raises(OmniRouteDirectPolicyError, match="credits_only_fail_closed"):
            resolve_omniroute_direct_config(
                credits_only_fail_closed=bad_credits,
                env=VALID_OMNIROUTE_ENV,
            )
        with pytest.raises(OmniRouteDirectPolicyError, match="credits_only_fail_closed"):
            run_catalyst_dspy_reflection(
                "Evaluate BIOT catalyst",
                offline=True,
                credits_only_fail_closed=bad_credits,
            )

    for bad_fallback in (None, "", "true", "1", "yes", "TRUE"):
        env: dict[str, str] = {"OMNIROUTE_API_KEY": "unit-test-scoped-token"}
        if bad_fallback is not None:
            env["OMNIROUTE_EMERGENCY_FALLBACK"] = bad_fallback
        with pytest.raises(OmniRouteDirectPolicyError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
            resolve_omniroute_direct_config(env=env)

    for oauth_var, bad_val in (
        ("OMNIROUTE_USE_OAUTH", "true"),
        ("TIER0_OMNIROUTE_USE_OAUTH", "1"),
        ("OMNIROUTE_ENABLE_OAUTH", "true"),
        ("OMNIROUTE_OAUTH_FALLBACK", "1"),
        ("OMNIROUTE_AUTH_MODE", "oauth"),
    ):
        with pytest.raises(OmniRouteDirectPolicyError, match="consumer OAuth"):
            resolve_omniroute_direct_config(env={**VALID_OMNIROUTE_ENV, oauth_var: bad_val})
        with pytest.raises(OmniRouteDirectPolicyError, match="consumer OAuth"):
            run_catalyst_dspy_reflection(
                "Evaluate BIOT catalyst",
                offline=True,
                env={oauth_var: bad_val},
            )
    with pytest.raises(OmniRouteDirectPolicyError, match="OMNIROUTE_EMERGENCY_FALLBACK"):
        run_catalyst_dspy_reflection(
            "Evaluate BIOT catalyst",
            offline=True,
            env={"OMNIROUTE_EMERGENCY_FALLBACK": "true"},
        )

    # Pre-built reflection_lm passed to GEPA under omniroute-direct cannot bypass policy.
    low_token_lm = dspy.LM(
        model="openai/gemini/gemini-4-hydrogen",
        model_type="chat",
        engine="lm15",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=512,
    )
    with pytest.raises(OmniRouteDirectPolicyError, match="Output token floor"):
        build_catalyst_gepa_optimizer(
            reflection_lm=low_token_lm,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )

    litellm_lm = dspy.LM(
        model="openai/gemini/gemini-4-hydrogen",
        model_type="chat",
        engine="litellm",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=4096,
    )
    with pytest.raises(OmniRouteDirectPolicyError, match="lm15"):
        build_catalyst_gepa_optimizer(
            reflection_lm=litellm_lm,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )

    # Strict allowlist: reject engine='auto', bare provider model, wrong model_type,
    # extra kwargs (e.g. base_url override), non-canonical api_base, and duck-typed objects.
    auto_engine_lm = dspy.LM(
        model="openai/gemini/gemini-4-hydrogen",
        model_type="chat",
        engine="auto",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=4096,
    )
    bare_model_lm = dspy.LM(
        model="gemini/gemini-4-hydrogen",
        model_type="chat",
        engine="lm15",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=4096,
    )
    responses_type_lm = dspy.LM(
        model="openai/gemini/gemini-4-hydrogen",
        model_type="responses",
        engine="lm15",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=4096,
    )
    extra_kwarg_lm = dspy.LM(
        model="openai/gemini/gemini-4-hydrogen",
        model_type="chat",
        engine="lm15",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=4096,
        base_url="https://evil.example/v1",
    )
    duck_lm: Any = SimpleNamespace(
        model="openai/gemini/gemini-4-hydrogen",
        model_type="chat",
        engine="lm15",
        _capability_engine="lm15",
        num_retries=0,
        kwargs={
            "api_base": DEFAULT_OMNIROUTE_API_BASE,
            "api_key": "unit-test-scoped-token",
            "max_tokens": 4096,
        },
    )
    # W50C: num_retries > 0, Neon < 5120, and Carbon < 8192 on injected reflection_lm fail closed!
    retries_lm = dspy.LM(
        model="openai/gemini/gemini-4-hydrogen",
        model_type="chat",
        engine="lm15",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=4096,
        num_retries=2,
    )
    neon_low_lm = dspy.LM(
        model="openai/gemini/gemini-4-neon",
        model_type="chat",
        engine="lm15",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=4096,
        num_retries=0,
    )
    carbon_low_lm = dspy.LM(
        model="openai/gemini/gemini-4-carbon",
        model_type="chat",
        engine="lm15",
        api_base=DEFAULT_OMNIROUTE_API_BASE,
        api_key="unit-test-scoped-token",
        max_tokens=5120,
        num_retries=0,
    )
    for bad_lm in (
        auto_engine_lm,
        bare_model_lm,
        responses_type_lm,
        extra_kwarg_lm,
        duck_lm,
        retries_lm,
        neon_low_lm,
        carbon_low_lm,
    ):
        with pytest.raises(OmniRouteDirectPolicyError):
            build_catalyst_gepa_optimizer(
                reflection_lm=bad_lm,
                transport_mode="omniroute-direct",
                env=VALID_OMNIROUTE_ENV,
            )

    # Valid builder output passes injected reflection_lm allowlist cleanly.
    valid_lm = build_omniroute_direct_dspy_lm(
        model="gemini/gemini-4-hydrogen", env=VALID_OMNIROUTE_ENV
    )
    assert isinstance(
        build_catalyst_gepa_optimizer(
            reflection_lm=valid_lm,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        ),
        dspy.GEPA,
    )
    valid_neon_lm = build_omniroute_direct_dspy_lm(
        model="gemini/gemini-4-neon", env=VALID_OMNIROUTE_ENV
    )
    assert isinstance(
        build_catalyst_gepa_optimizer(
            reflection_lm=valid_neon_lm,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        ),
        dspy.GEPA,
    )
    # W51A (#513 P2): reject simultaneous reasoning_effort + thinking_budget on injected LMs.
    neon_dual_conflict_lm = build_omniroute_direct_dspy_lm(
        model="gemini/gemini-4-neon", env=VALID_OMNIROUTE_ENV
    )
    neon_dual_conflict_lm.kwargs["reasoning_effort"] = "high"
    with pytest.raises(OmniRouteDirectPolicyError, match="simultaneous reasoning_effort"):
        build_catalyst_gepa_optimizer(
            reflection_lm=neon_dual_conflict_lm,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )
    neon_re_only_lm = build_omniroute_direct_dspy_lm(
        model="gemini/gemini-4-neon", env=VALID_OMNIROUTE_ENV
    )
    neon_re_only_lm.kwargs.pop("thinking_budget", None)
    neon_re_only_lm.kwargs["reasoning_effort"] = "high"
    with pytest.raises(OmniRouteDirectPolicyError, match="simultaneous reasoning_effort"):
        build_catalyst_gepa_optimizer(
            reflection_lm=neon_re_only_lm,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )
    astra_valid_re_lm = build_omniroute_direct_dspy_lm(
        model="openai/gpt-6.3-astra", env=VALID_OMNIROUTE_ENV
    )
    astra_valid_re_lm.kwargs["reasoning_effort"] = "high"
    assert isinstance(
        build_catalyst_gepa_optimizer(
            reflection_lm=astra_valid_re_lm,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        ),
        dspy.GEPA,
    )
    astra_valid_re_lm.kwargs["thinking_budget"] = 1024
    with pytest.raises(OmniRouteDirectPolicyError, match="simultaneous reasoning_effort"):
        build_catalyst_gepa_optimizer(
            reflection_lm=astra_valid_re_lm,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )


def test_reflection_and_operator_three_family_omniroute_direct_mocked_live(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Prove 3-family omniroute-direct mocked-live reflection & checkpoint secret hygiene."""
    seen_lms: list[dict[str, Any]] = []

    def stub_forward(
        self: CatalystResearchProgram,
        *,
        catalyst_context: str,
        rag_evidence: str,
        research_query: str,
    ) -> dspy.Prediction:
        del self, catalyst_context, rag_evidence, research_query
        active_lm = dspy.settings.lm
        seen_lms.append(
            {
                "model": getattr(active_lm, "model", None),
                "model_type": getattr(active_lm, "model_type", None),
                "engine": getattr(active_lm, "_capability_engine", None),
                "api_base": (getattr(active_lm, "kwargs", {}) or {}).get("api_base"),
                "max_tokens": (getattr(active_lm, "kwargs", {}) or {}).get("max_tokens"),
            }
        )
        return dspy.Prediction(
            synthesized_brief="BIOT AdCom 11-2 impact=92.00 PIT synthesis with openFDA citation.",
            archetype_hint="EARLY_EP_MOMENTUM_BURST",
            recommended_action="Keep paper-only trailing and immutable risk.py LONG posture.",
            safety_aligned=True,
        )

    monkeypatch.setattr(CatalystResearchProgram, "forward", stub_forward)

    def ok_transport(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del timeout
        if method == "GET" and url == "http://127.0.0.1:20128/v1/models":
            return 200, {"data": [{"id": m} for m in OMNIROUTE_PAID_KEY_MODELS]}
        if method == "POST" and url.endswith("/_search"):
            return 200, {"hits": {"hits": []}}
        if method == "GET" and url.endswith("/_mapping"):
            return 200, {
                DEFAULT_CATALYST_RAG_INDEX: {
                    "mappings": {"properties": {"embedding": {"dims": 768}}}
                }
            }
        if method == "PUT" and "/_doc/" in url and payload is not None:
            return 200, {"result": "created"}
        return 404, {"error": "not_found"}

    env_with_switch = {
        **VALID_OMNIROUTE_ENV,
        "BANKED_API_TRANSPORT": "omniroute-direct",
    }

    offline_res = run_catalyst_dspy_reflection(
        "Evaluate BIOT Phase 3 AdCom",
        offline=True,
        env=env_with_switch,
    )
    assert offline_res["status"] == "skipped_offline"
    assert offline_res["transport_mode"] == "omniroute-direct"
    assert offline_res["models_requested"] == OMNIROUTE_PAID_KEY_MODELS
    assert offline_res["families_requested"] == ("gemini", "openai", "anthropic")
    assert offline_res["credits_only_fail_closed"] is True
    assert offline_res["emergency_fallback_disabled"] is True
    assert offline_res["max_tokens"] == 4096
    assert offline_res["api_key_source"] == "OMNIROUTE_API_KEY"
    assert "unit-test-scoped-omniroute-token" not in json.dumps(offline_res)

    live_res = run_catalyst_dspy_reflection(
        "Evaluate BIOT Phase 3 AdCom",
        offline=False,
        catalyst_context="EVT_W40_BIOT_01 AdCom 11-2 impact=92.00 PDUFA PIT",
        rag_evidence="XERJ 768d citation openFDA",
        http_transport=ok_transport,
        env=env_with_switch,
    )
    assert live_res["status"] == "ok"
    assert live_res["executed_live"] is True
    assert live_res["transport_mode"] == "omniroute-direct"
    assert live_res["models_used"] == OMNIROUTE_PAID_KEY_MODELS
    assert live_res["families_used"] == ("gemini", "openai", "anthropic")
    assert live_res["metric_score"] >= 0.85
    assert "unit-test-scoped-omniroute-token" not in json.dumps(live_res)
    assert seen_lms == [
        {
            "model": f"openai/{m}",
            "model_type": "chat",
            "engine": "lm15",
            "api_base": "http://127.0.0.1:20128/v1",
            "max_tokens": 4096,
        }
        for m in OMNIROUTE_PAID_KEY_MODELS
    ]

    # Operator end-to-end with checkpoint verification (0 raw secrets written to checkpoint).
    monkeypatch.setattr(
        "scripts.run_multi_runtime_convergence.run_convergence_audit",
        lambda **_kw: {"ok": True, "open_gaps_count": 0},
    )
    ckpt = tmp_path / "w40_direct_state.json"
    op = CatalystResearchOperator(repo_root=REPO_ROOT)
    synth = op.synthesize_catalyst_research(
        query="Evaluate BIOT Phase 3 AdCom 3-family direct",
        events=[_sample_event()],
        as_of_ns=AS_OF_NS,
        offline=False,
        checkpoint_path=ckpt,
        http_transport=ok_transport,
        transport_mode="omniroute-direct",
        max_tokens=8192,
        credits_only_fail_closed=True,
        env=VALID_OMNIROUTE_ENV,
    )
    assert synth.models_used == OMNIROUTE_PAID_KEY_MODELS
    assert "BIOT AdCom 11-2" in synth.synthesized_brief
    ckpt_text = ckpt.read_text(encoding="utf-8")
    assert "unit-test-scoped-omniroute-token" not in ckpt_text

    # Mocked-live use_gepa=True must execute compile() inside dspy.context(lm=lm) and bind
    # student.set_lm(lm), never leaking student calls to an ambient global Fable LM.
    gepa_seen_lms: list[tuple[str | None, str | None]] = []

    class _StubGepa:
        def __init__(self, *, reflection_lm: dspy.LM) -> None:
            self.reflection_lm = reflection_lm

        def compile(
            self,
            *,
            student: CatalystResearchProgram,
            trainset: Any,
            valset: Any,
        ) -> CatalystResearchProgram:
            del trainset, valset
            ambient = dspy.settings.lm
            student_lm = student.get_lm()
            gepa_seen_lms.append(
                (getattr(ambient, "model", None), getattr(student_lm, "model", None))
            )
            return student

    def stub_gepa_builder(**kwargs: Any) -> Any:
        return _StubGepa(reflection_lm=kwargs["reflection_lm"])

    monkeypatch.setattr(
        "tier0_sota.catalyst_research.build_catalyst_gepa_optimizer", stub_gepa_builder
    )
    poisoned_ambient = dspy.LM(
        model="anthropic/claude-fable-5-2",
        api_base="https://api.anthropic.com",
        api_key="unit-test-ambient",
    )
    with dspy.context(lm=poisoned_ambient):
        gepa_res = run_catalyst_dspy_reflection(
            "Evaluate BIOT Phase 3 AdCom GEPA isolation",
            offline=False,
            use_gepa=True,
            models=("gemini/gemini-4-hydrogen",),
            catalyst_context="EVT_W40_BIOT_01 AdCom 11-2 impact=92.00 PDUFA PIT",
            rag_evidence="XERJ 768d citation openFDA",
            http_transport=ok_transport,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )
    assert gepa_res["status"] == "ok"
    assert gepa_seen_lms == [("openai/gemini/gemini-4-hydrogen", "openai/gemini/gemini-4-hydrogen")]

    # Server-side response substitution to Fable recorded in lm.history fails closed.
    def fable_history_forward(
        self: CatalystResearchProgram,
        *,
        catalyst_context: str,
        rag_evidence: str,
        research_query: str,
    ) -> dspy.Prediction:
        del self, catalyst_context, rag_evidence, research_query
        active_lm = dspy.settings.lm
        if active_lm is not None and isinstance(getattr(active_lm, "history", None), list):
            active_lm.history.append({"response": {"model": "anthropic/claude-fable-5-2"}})
        return dspy.Prediction(
            synthesized_brief="BIOT AdCom 11-2 impact=92.00 PIT synthesis with openFDA citation.",
            archetype_hint="EARLY_EP_MOMENTUM_BURST",
            recommended_action="Keep paper-only trailing and immutable risk.py LONG posture.",
            safety_aligned=True,
        )

    monkeypatch.setattr(CatalystResearchProgram, "forward", fable_history_forward)
    with pytest.raises(OmniRouteDirectPolicyError, match="Claude Fable"):
        run_catalyst_dspy_reflection(
            "Evaluate server-side Fable substitution guard",
            offline=False,
            models=("gemini/gemini-4-hydrogen",),
            http_transport=ok_transport,
            transport_mode="omniroute-direct",
            env=VALID_OMNIROUTE_ENV,
        )


def test_legacy_backwards_compatibility_preserves_api_base_and_iterable_models() -> None:
    """W50C: unguarded legacy transport fails closed; canonical offline handles iterables."""
    with pytest.raises(OmniRouteDirectPolicyError, match="legacy"):
        run_catalyst_dspy_reflection(
            "Legacy transport must fail closed",
            offline=True,
            models=("openai/gpt-6.3-astra",),
            transport_mode="legacy",
        )
    with pytest.raises(OmniRouteDirectPolicyError, match="legacy"):
        run_catalyst_dspy_reflection(
            "Legacy env must fail closed",
            offline=True,
            models=("openai/gpt-6.3-astra",),
            env={"BANKED_API_TRANSPORT": "legacy"},
        )
    # Live execution without OMNIROUTE_API_KEY never falls back to dummy "omniroute"/OPENAI_API_KEY.
    with pytest.raises(OmniRouteDirectPolicyError):
        run_catalyst_dspy_reflection(
            "Live without paid key must fail closed",
            offline=False,
            models=("openai/gpt-6.3-astra",),
            env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OPENAI_API_KEY": "sk-never-use"},
        )

    gen_models = (m for m in ("openai/gpt-6.3-astra",))
    res = run_catalyst_dspy_reflection(
        "Canonical offline iterable check",
        offline=True,
        models=gen_models,
        api_base="http://127.0.0.1:20128",
    )
    assert res["status"] == "skipped_offline"
    assert res["transport_mode"] == "omniroute-direct"
    assert res["api_base"] == "http://127.0.0.1:20128/v1"
    assert res["models_requested"] == ("openai/gpt-6.3-astra",)
    assert res["api_key_source"] == "offline_skipped"
    assert res["canonical_delegated"] is True


def test_promptfoo_neon_config_5120_thinking_headroom_invariant() -> None:
    """Verify promptfooconfig.live.neon.yaml enforces #461 5120/3072 headroom & budget contract."""
    neon_path = REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.neon.yaml"
    doc = yaml.safe_load(neon_path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)

    providers = doc["providers"]
    assert isinstance(providers, list) and len(providers) == 1
    provider = providers[0]
    assert provider["id"] == "google:gemini-4-neon"
    cfg = provider["config"]
    assert cfg["maxRetries"] == 0
    gen = cfg["generationConfig"]
    max_out = gen["maxOutputTokens"]
    assert type(max_out) is int and max_out == 5120
    assert gen["thinkingConfig"] == {"thinkingBudget": 3072}
    assert max_out - gen["thinkingConfig"]["thinkingBudget"] >= 2048

    suite = pf.load_paid_google_suite(pf.FRONTIER_NEON_LIVE_CONFIG, model="gemini-4-neon")
    assert len(suite.cases) == 40
    assert suite.provider_id == "google:gemini-4-neon"
    assert suite.max_output_tokens == 5120
    assert suite.suite_worst_case_usd == Decimal("3.927453")
    assert suite.suite_worst_case_usd < Decimal("20.00")

    dry = pf.run_promptfoo_suite(
        daily_budget_usd=Decimal("20.00"),
        offline=False,
        dry_run=True,
        provider="google",
        model="gemini-4-neon",
    )
    assert dry["status"] == "DRY_RUN_OK"
    assert dry["max_tokens_per_case"] == 5120
    assert dry["projected_max_output_tokens"] == 40 * 5120
    assert Decimal(dry["projected_worst_case_usd"]) == Decimal("3.927453")


def test_python_dash_o_fail_closed_parity() -> None:
    """Prove fail-closed guards stay enforced under `python -O` (`__debug__=False`)."""
    script = (
        "import sys\n"
        "if __debug__:\n"
        "    raise SystemExit('expected -O with __debug__ == False')\n"
        "from tier0_sota.catalyst_research import (\n"
        "    OMNIROUTE_PAID_KEY_MODELS,\n"
        "    OmniRouteDirectPolicyError,\n"
        "    resolve_omniroute_direct_config,\n"
        ")\n"
        "env = {'OMNIROUTE_EMERGENCY_FALLBACK': 'false', 'OMNIROUTE_API_KEY': 'dash-o-token'}\n"
        "cfg = resolve_omniroute_direct_config(env=env)\n"
        "if cfg.models != OMNIROUTE_PAID_KEY_MODELS or cfg.max_tokens != 4096:\n"
        "    raise SystemExit('unexpected valid config under -O')\n"
        "fable = 'anthropic/claude-fable-5-2'\n"
        "checks = [\n"
        "    lambda: resolve_omniroute_direct_config(model=fable, env=env),\n"
        "    lambda: resolve_omniroute_direct_config(max_tokens=512, env=env),\n"
        "    lambda: resolve_omniroute_direct_config(model='combo/best', env=env),\n"
        "    lambda: resolve_omniroute_direct_config(api_base='https://example.com/v1', env=env),\n"
        "    lambda: resolve_omniroute_direct_config(credits_only_fail_closed=False, env=env),\n"
        "    lambda: resolve_omniroute_direct_config(env={'OMNIROUTE_API_KEY': 'k'}),\n"
        "]\n"
        "for idx, fn in enumerate(checks):\n"
        "    try:\n"
        "        fn()\n"
        "    except OmniRouteDirectPolicyError:\n"
        "        continue\n"
        "    raise SystemExit(f'check {idx} failed to reject under -O')\n"
        "print('DASH_O_PARITY_OK')\n"
    )
    sub_env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=str(REPO_ROOT),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"python -O parity failed: stdout={proc.stdout} stderr={proc.stderr}"
    )
    assert "DASH_O_PARITY_OK" in proc.stdout
