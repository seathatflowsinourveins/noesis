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
import time_machine
import yaml

from tier0_sota.catalyst_research import (
    CLAUDE_OPUS_55_MIN_OUTPUT_TOKENS,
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
    CatalystResearchProgram,
    OmniRouteDirectPolicyError,
    build_catalyst_gepa_optimizer,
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


def test_three_family_catalog_validates_plans_without_paid_lm_builders() -> None:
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
    # evals.dspy_self_reflect has the final say on these IDs, so it must admit every one.
    for listed in OMNIROUTE_FRONTIER_PAID_KEY_MODELS:
        cfg = resolve_omniroute_direct_config(model=listed, env=VALID_OMNIROUTE_ENV)
        assert cfg.models == (listed,)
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

    carbon_cfg = resolve_omniroute_direct_config(
        model="gemini/gemini-4-carbon", env=VALID_OMNIROUTE_ENV
    )
    assert carbon_cfg.max_tokens == 8192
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
    with pytest.raises(OmniRouteDirectPolicyError, match="funded"):
        run_catalyst_dspy_reflection(
            "test", offline=False, model="openai/gpt-6.3-astra", env=VALID_OMNIROUTE_ENV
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

    with pytest.raises(OmniRouteDirectPolicyError):
        build_catalyst_gepa_optimizer(reflection_lm=SimpleNamespace(model=fable_model))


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

    for lm in (
        dspy.LM(model="openai/gpt-6.3-astra", num_retries=0),
        SimpleNamespace(model="gemini/gemini-4-neon"),
    ):
        with pytest.raises(OmniRouteDirectPolicyError, match="DummyLM"):
            build_catalyst_gepa_optimizer(reflection_lm=lm)


def test_catalyst_refuses_live_reflection_and_reports_offline_evidence_for_three_families(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def forbidden(*a: Any, **kw: Any) -> None:
        pytest.fail("Unfunded provider activity")

    monkeypatch.setattr(CatalystResearchProgram, "forward", forbidden)
    for model in OMNIROUTE_PAID_KEY_MODELS:
        with pytest.raises(OmniRouteDirectPolicyError, match="funded"):
            run_catalyst_dspy_reflection(
                "test",
                offline=False,
                model=model,
                env=VALID_OMNIROUTE_ENV,
                http_transport=forbidden,
            )
        skipped = run_catalyst_dspy_reflection(
            "test", offline=True, model=model, env=VALID_OMNIROUTE_ENV
        )
        assert not skipped["models_used"] and not skipped["executed_live"]
        assert skipped["status"] == "skipped_offline"
        assert skipped["metric_score"] is skipped["safety_aligned"] is None
        assert skipped["synthesized_brief"] is None
        assert skipped["enable_disk_cache"] is False
        assert skipped["credits_only_fail_closed"] and skipped["fable_blocked"]
        assert skipped["api_key_source"] == "OMNIROUTE_API_KEY"
        assert not skipped["families_used"]


def test_legacy_transport_refused_and_offline_iterable_models_keep_api_base() -> None:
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


@time_machine.travel("2026-12-11T20:00:00+00:00", tick=False)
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
