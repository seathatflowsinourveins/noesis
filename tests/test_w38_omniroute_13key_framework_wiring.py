"""Wave 38 offline deterministic tests for 13-key OmniRoute (`omniroute-direct`) wiring.

Verifies zero-litellm loopback `http://127.0.0.1:20128/v1` admission across all 3 live-proven
paid provider families (Google Gemini-4, OpenAI GPT-6.3-Astra, Anthropic Claude 5.5 — 0% Fable),
fail-closed rejection of `combo/*`, `auto/*`, non-loopback hosts, forbidden live broker ports,
legacy models, `claude-fable-5-2`, `< 4096` output caps on Gemini-4 / Anthropic frontier calls,
and identical enforcement under both `python` and `python -O`.
"""

from __future__ import annotations

import ast
import http.client
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import pytest
from dspy.clients.engines.lm15_engine import LM15Engine
from evals import dspy_self_reflect as dsr
from evals import tier0_inspect_eval as inspect_eval
from evals.decimal_meter import DailyBudgetExceededError
from evals.prompt_cache_bank import EndpointAllowlistError

REPO_ROOT = Path(__file__).resolve().parents[1]

_OMNI_ENV: dict[str, str] = {
    "BANKED_API_TRANSPORT": "omniroute-direct",
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
    "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128/v1",
}


# ---------------------------------------------------------------------------
# 1. DSPy 3.5.0 native lm15 (`evals/dspy_self_reflect.py`) omniroute-direct
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("input_model", "expected_provider", "expected_wire_model", "expected_dspy_model"),
    [
        (
            "gemini/gemini-4-hydrogen",
            "google",
            "gemini/gemini-4-hydrogen",
            "openai/gemini/gemini-4-hydrogen",
        ),
        (
            "google/gemini-4-hydrogen",
            "google",
            "gemini/gemini-4-hydrogen",
            "openai/gemini/gemini-4-hydrogen",
        ),
        (
            "gemini/gemini-4-neon",
            "google",
            "gemini/gemini-4-neon",
            "openai/gemini/gemini-4-neon",
        ),
        (
            "gemini/gemini-4-carbon",
            "google",
            "gemini/gemini-4-carbon",
            "openai/gemini/gemini-4-carbon",
        ),
        (
            "openai/gpt-6.3-astra",
            "openai",
            "openai/gpt-6.3-astra",
            "openai/openai/gpt-6.3-astra",
        ),
        (
            "anthropic/claude-opus-5-5",
            "anthropic",
            "anthropic/claude-opus-5-5",
            "openai/anthropic/claude-opus-5-5",
        ),
        (
            "anthropic/claude-sonnet-5-5",
            "anthropic",
            "anthropic/claude-sonnet-5-5",
            "openai/anthropic/claude-sonnet-5-5",
        ),
        (
            "anthropic/claude-haiku-5-5",
            "anthropic",
            "anthropic/claude-haiku-5-5",
            "openai/anthropic/claude-haiku-5-5",
        ),
    ],
)
def test_dspy_omniroute_direct_admits_all_3_live_paid_families_zero_litellm(
    input_model: str,
    expected_provider: str,
    expected_wire_model: str,
    expected_dspy_model: str,
) -> None:
    env = {**_OMNI_ENV, "OMNIROUTE_MASTER_API_KEY": "test-omni-placeholder-key"}
    plan = dsr.resolve_dspy_transport_plan(
        model=input_model,
        transport="omniroute-direct",
        max_tokens=4096,
        env=env,
    )
    assert plan["transport_mode"] == "omniroute-direct"
    assert plan["provider"] == expected_provider
    assert plan["wire_model"] == expected_wire_model
    assert plan["dspy_model"] == expected_dspy_model
    assert plan["model_type"] == "chat"
    assert plan["engine"] == "lm15"
    assert plan["api_base"] == "http://127.0.0.1:20128/v1"
    assert plan["api_key_source"] == "OMNIROUTE_MASTER_API_KEY"
    assert plan["max_tokens"] == 4096
    assert plan["credits_only_fail_closed"] is True
    assert plan["emergency_fallback_disabled"] is True
    assert plan["api_key_only"] is True
    assert plan["combo_routing_permitted"] is False
    assert plan["interactive_oauth_admitted"] is False
    assert plan["fable_permitted"] is False
    # Raw key value must never appear in the structured plan dict.
    assert "test-omni-placeholder-key" not in repr(plan)

    lm = dsr.build_omniroute_dspy_lm(model=input_model, max_tokens=4096, env=env)
    assert lm.model == expected_dspy_model
    assert lm.model_type == "chat"
    assert lm.kwargs["api_base"] == "http://127.0.0.1:20128/v1"
    assert lm.kwargs["max_tokens"] == 4096
    assert lm.kwargs.get("temperature") is None
    assert "engine" not in lm.kwargs
    assert "model_type" not in lm.kwargs
    assert "litellm" not in sys.modules

    # Prove upstream DSPy 3.5.0 native lm15 resolves to OpenAIChatLM with exact OmniRoute wire slug.
    resolved = str(LM15Engine(model_type="chat").resolve(lm.model))
    assert "provider 'openai-chat'" in resolved
    assert f"wire model '{expected_wire_model}'" in resolved


def test_dspy_omniroute_key_precedence_and_no_ambient_openai_key_leak() -> None:
    # Scoped OMNIROUTE_API_KEY takes least-privilege precedence over OMNIROUTE_MASTER_API_KEY.
    scoped_env = {
        **_OMNI_ENV,
        "OMNIROUTE_API_KEY": "scoped-omni-key",
        "OMNIROUTE_MASTER_API_KEY": "master-omni-key",
        "OPENAI_API_KEY": "real-direct-openai-key",
    }
    plan = dsr.resolve_dspy_transport_plan(
        model="gemini/gemini-4-hydrogen",
        transport="omniroute-direct",
        env=scoped_env,
    )
    assert plan["api_key_source"] == "OMNIROUTE_API_KEY"
    lm_scoped = dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-hydrogen", env=scoped_env)
    assert lm_scoped.kwargs["api_key"] == "scoped-omni-key"

    # When no OMNIROUTE_* key is configured, an explicit non-secret sentinel is passed so lm15
    # NEVER falls back to ambient OPENAI_API_KEY and sends a real provider key to 127.0.0.1.
    no_omni_key_env = {**_OMNI_ENV, "OPENAI_API_KEY": "real-direct-openai-key"}
    lm_unauth = dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-hydrogen", env=no_omni_key_env)
    assert lm_unauth.kwargs["api_key"] == "omniroute-loopback-no-key"
    assert lm_unauth.kwargs["api_key"] != "real-direct-openai-key"


def test_dspy_omniroute_normalizes_root_url_and_defaults_4096_floor() -> None:
    env = {"OMNIROUTE_EMERGENCY_FALLBACK": "false"}
    lm = dsr.build_direct_dspy_lm(
        model="gemini/gemini-4-hydrogen",
        api_base="http://127.0.0.1:20128",
        transport="omniroute-direct",
        env=env,
    )
    assert lm.kwargs["api_base"] == "http://127.0.0.1:20128/v1"
    assert lm.kwargs["max_tokens"] == 4096

    lm_multi = dsr.build_omniroute_dspy_lm(
        model="gemini/gemini-4-neon",
        max_tokens=8192,
        env=env,
    )
    assert lm_multi.kwargs["max_tokens"] == 8192

    # Explicit transport=None follows BANKED_API_TRANSPORT from env; default stays direct.
    lm_env = dsr.build_direct_dspy_lm(
        model="gemini/gemini-4-hydrogen",
        transport=None,
        env=_OMNI_ENV,
    )
    assert lm_env.kwargs["api_base"] == "http://127.0.0.1:20128/v1"
    cfg_env = inspect_eval.build_optional_live_api_solver(
        allow_live_api=True,
        provider="google",
        model="gemini/gemini-4-hydrogen",
        transport=None,
        env=_OMNI_ENV,
    )
    assert cfg_env["transport"] == "omniroute-direct"
    assert cfg_env["model_base_url"] == "http://127.0.0.1:20128/v1"


def test_dspy_direct_google_unblocked_and_enforces_key_and_endpoint_isolation() -> None:
    lm = dsr.build_direct_dspy_lm(model="gemini/gemini-4-hydrogen", env={})
    assert lm.model == "gemini/gemini-4-hydrogen"
    assert lm.kwargs["api_base"] == "https://generativelanguage.googleapis.com/v1beta"
    assert lm.kwargs["max_tokens"] == 4096
    assert lm.kwargs.get("temperature") is None

    with pytest.raises(EndpointAllowlistError):
        dsr.build_direct_dspy_lm(
            model="gemini/gemini-4-hydrogen",
            api_base="http://127.0.0.1:20128/v1",
            env={},
        )
    with pytest.raises(EndpointAllowlistError, match="ERR_BAD_PATH"):
        dsr.build_direct_dspy_lm(
            model="gemini/gemini-4-hydrogen",
            api_base="https://generativelanguage.googleapis.com/v1",
            env={},
        )

    for forbidden_var in (
        "GOOGLE_API_KEY",
        "PALM_API_KEY",
        "VERTEX_API_KEY",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        with pytest.raises(PermissionError, match=forbidden_var):
            dsr.build_direct_dspy_lm(
                model="gemini/gemini-4-hydrogen",
                env={forbidden_var: "forbidden-override"},
            )


@pytest.mark.parametrize(
    ("bad_model", "exc_type"),
    [
        ("combo/best-reasoning", PermissionError),
        ("openai/combo/best", PermissionError),
        ("google:combo/fast", PermissionError),
        ("auto/best", PermissionError),
        ("openai/auto/best-reasoning", PermissionError),
        ("openai/auto/best-coding", PermissionError),
        ("aihorde/anything", PermissionError),
        ("dva/free-model", PermissionError),
        ("cfp/free-model", PermissionError),
        ("ddgw/free-model", PermissionError),
        ("anthropic/claude-fable-5-2", PermissionError),
        ("anthropic/claude-fable-5-2-high", PermissionError),
        ("claude-fable-5-2", PermissionError),
        ("anthropic/claude-fable5-2", PermissionError),
        ("anthropic/claude-fable_5_2", PermissionError),
        ("openai/claude.fable", PermissionError),
        ("gemini/gemini-3.5-flash-lite", ValueError),
        ("gemini/gemini-3.8-flash", ValueError),
        ("gemini/gemini-3-pro-image-preview", ValueError),
        ("openai/gpt-6.2-sol", ValueError),
        ("openai/gpt-5-mini", ValueError),
        ("openai/gpt-5.4", ValueError),
        ("openai/gpt-4o", ValueError),
        ("openai/o3-mini", ValueError),
        ("anthropic/claude-3-5-haiku-latest", ValueError),
        ("anthropic/claude-sonnet-4-6", ValueError),
        ("anthropic/claude-opus-4-8", ValueError),
        ("openai/gemini-4-hydrogen", ValueError),
        ("anthropic/gpt-6.3-astra", ValueError),
        ("gemini/claude-opus-5-5", ValueError),
        ("sk-secret-like-model", ValueError),
        ("openai/sk-secret-key-leak", ValueError),
        ("gemini/AIzaFakeGoogleApiKey123", ValueError),
    ],
)
def test_dspy_omniroute_rejects_forbidden_virtual_fable_and_legacy_models(
    bad_model: str,
    exc_type: type[Exception],
) -> None:
    with pytest.raises(exc_type):
        dsr.build_omniroute_dspy_lm(model=bad_model, max_tokens=4096, env=_OMNI_ENV)


@pytest.mark.parametrize("bad_tokens", [0, -1, 512, 1024, 1300, 4095, 65_537, True])
def test_dspy_rejects_sub_4096_max_output_tokens_on_gemini4_and_omniroute_anthropic(
    bad_tokens: Any,
) -> None:
    with pytest.raises(ValueError):
        dsr.build_omniroute_dspy_lm(
            model="gemini/gemini-4-hydrogen",
            max_tokens=bad_tokens,
            env=_OMNI_ENV,
        )
    with pytest.raises(ValueError):
        dsr.build_direct_dspy_lm(
            model="gemini/gemini-4-neon",
            max_tokens=bad_tokens,
            env={},
        )
    if bad_tokens != 65_537:
        with pytest.raises(ValueError):
            dsr.build_omniroute_dspy_lm(
                model="anthropic/claude-opus-5-5",
                max_tokens=bad_tokens,
                env=_OMNI_ENV,
            )


def test_dspy_omniroute_rejects_fallback_oauth_nonloopback_live_ports_and_card_fallback() -> None:
    # Missing or non-false OMNIROUTE_EMERGENCY_FALLBACK fails closed.
    for bad_env in (
        {},
        {"OMNIROUTE_EMERGENCY_FALLBACK": "true"},
        {"OMNIROUTE_EMERGENCY_FALLBACK": "1"},
    ):
        with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
            dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-hydrogen", env=bad_env)

    # Consumer OAuth override env vars fail closed.
    for oauth_env in (
        {"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_USE_OAUTH": "true"},
        {"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_OAUTH_FALLBACK": "1"},
        {"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_AUTH_MODE": "oauth"},
    ):
        with pytest.raises(PermissionError, match="OAuth"):
            dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-hydrogen", env=oauth_env)

    # Disabling credits_only_fail_closed fails closed ($0 card fallback).
    with pytest.raises(PermissionError, match="credits_only_fail_closed"):
        dsr.build_omniroute_dspy_lm(
            model="gemini/gemini-4-hydrogen",
            credits_only_fail_closed=False,
            env=_OMNI_ENV,
        )

    # Non-loopback URLs, loopback aliases, and live broker ports fail closed.
    for bad_url in (
        "http://192.168.1.50:20128/v1",
        "https://omni.example.com:20128/v1",
        "http://localhost:20128/v1",
        "http://[::1]:20128/v1",
        "http://127.0.0.2:20128/v1",
        "http://0.0.0.0:20128/v1",
        "http://127.0.0.1:4001/v1",
        "http://127.0.0.1:7496/v1",
        "http://127.0.0.1:8796/v1",
        "http://127.0.0.1:8798/v1",
        "http://127.0.0.1:20128/combo",
    ):
        with pytest.raises(PermissionError):
            dsr.build_omniroute_dspy_lm(
                model="gemini/gemini-4-hydrogen",
                api_base=bad_url,
                env={"OMNIROUTE_EMERGENCY_FALLBACK": "false"},
            )

    for malformed_url in (
        "http://127.0.0.1:20128/v2",
        "http://user:pass@127.0.0.1:20128/v1",
        "http://127.0.0.1:20128/v1?x=1",
        "http://127.0.0.1/v1",
    ):
        with pytest.raises(ValueError):
            dsr.build_omniroute_dspy_lm(
                model="gemini/gemini-4-hydrogen",
                api_base=malformed_url,
                env={"OMNIROUTE_EMERGENCY_FALLBACK": "false"},
            )

    # Direct mode also hard-blocks Fable (all variants) and unsupported transport modes.
    for fable_model in (
        "anthropic/claude-fable-5-2",
        "anthropic/claude-fable5-2",
        "anthropic/claude-fable_5_2",
        "openai/claude.fable",
    ):
        with pytest.raises(PermissionError, match="0% Fable"):
            dsr.build_direct_dspy_lm(model=fable_model, env={})
    with pytest.raises(ValueError, match="BANKED_API_TRANSPORT"):
        dsr.build_direct_dspy_lm(model="anthropic/claude-opus-5-5", transport="proxy", env={})


@pytest.mark.parametrize(
    ("provider", "model", "prompt_tok", "comp_tok", "expected_usd"),
    [
        # Wave 37 live empirical proof: Hydrogen $1.50/$7.50 per 1M -> $0.0347205
        ("google", "gemini/gemini-4-hydrogen", 3092, 4011, Decimal("0.0347205")),
        # Gemini-4 Neon $3.00/$15.00 per 1M -> (1000*3 + 500*15)/1e6 = $0.0105
        ("google", "gemini/gemini-4-neon", 1000, 500, Decimal("0.0105")),
        # Gemini-4 Carbon $4.00/$20.00 per 1M -> (1000*4 + 500*20)/1e6 = $0.014
        ("google", "gemini/gemini-4-carbon", 1000, 500, Decimal("0.014")),
        # OpenAI GPT-6.3-Astra $8.00/$40.00 per 1M: PR #429 bounds omitted cache_write_tokens
        # at the 2.50x 12h write rate -> (1000*8*2.50 + 500*40)/1e6 = $0.0400
        ("openai", "openai/gpt-6.3-astra", 1000, 500, Decimal("0.0400")),
        # Anthropic Opus 5.5 $4.00/$20.00 per 1M -> (1000*4 + 500*20)/1e6 = $0.014
        ("anthropic", "anthropic/claude-opus-5-5", 1000, 500, Decimal("0.014")),
        # Anthropic Sonnet 5.5 $2.00/$10.00 per 1M -> (1000*2 + 500*10)/1e6 = $0.007
        ("anthropic", "anthropic/claude-sonnet-5-5", 1000, 500, Decimal("0.007")),
        # Wave 37 live empirical proof: Haiku 5.5 $0.10/$0.50 per 1M -> $0.0014675
        ("anthropic", "anthropic/claude-haiku-5-5", 3765, 2182, Decimal("0.0014675")),
    ],
)
def test_dspy_spend_cap_callback_meters_all_7_allowlisted_frontier_models_exact_decimal(
    provider: Literal["anthropic", "google", "openai"],
    model: str,
    prompt_tok: int,
    comp_tok: int,
    expected_usd: Decimal,
) -> None:
    cb = dsr.DailyBudgetSpendCapCallback(
        provider=provider,
        model=model,
        daily_budget_usd=expected_usd + Decimal("0.001"),
    )
    cost = cb.meter_entry(
        {
            "uuid": f"w38-{model}-1",
            "usage": {"prompt_tokens": prompt_tok, "completion_tokens": comp_tok},
        }
    )
    assert cost == expected_usd
    with pytest.raises(DailyBudgetExceededError):
        cb.meter_entry(
            {
                "uuid": f"w38-{model}-2",
                "usage": {"prompt_tokens": prompt_tok, "completion_tokens": comp_tok},
            }
        )


def test_dspy_spend_cap_callback_meters_astra_explicit_zero_cache_writes_exact_decimal() -> None:
    # With explicit cache_write_tokens=0, PR #429 bills Astra at exact 1.00x base rate:
    # (1000*8 + 500*40)/1e6 = $0.028
    expected_usd = Decimal("0.028")
    cb = dsr.DailyBudgetSpendCapCallback(
        provider="openai",
        model="openai/gpt-6.3-astra",
        daily_budget_usd=expected_usd + Decimal("0.001"),
    )
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    }
    cost = cb.meter_entry({"uuid": "w38-astra-explicit-zero-1", "usage": usage})
    assert cost == expected_usd
    with pytest.raises(DailyBudgetExceededError):
        cb.meter_entry({"uuid": "w38-astra-explicit-zero-2", "usage": usage})


def test_dspy_endpoint_reachable_supports_loopback_omniroute_and_never_probes_broker_ports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, str, dict[str, str]]] = []

    class _FakeResp:
        def __init__(self, status: int) -> None:
            self.status = status

        def read(self) -> bytes:
            return b"{}"

    class _FakeConn:
        def __init__(self, host: str, timeout: float = 2.0) -> None:
            self.host = host
            self.timeout = timeout

        def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
            assert method == "GET"
            captured.append((self.host, path, dict(headers or {})))

        def getresponse(self) -> _FakeResp:
            return _FakeResp(200)

        def close(self) -> None:
            return None

    monkeypatch.setattr(http.client, "HTTPConnection", _FakeConn)
    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeConn)

    # Loopback OmniRoute probe is admitted ONLY in omniroute-direct mode.
    assert (
        dsr._endpoint_reachable(
            "http://127.0.0.1:20128/v1",
            env={"OMNIROUTE_MASTER_API_KEY": "omni-probe-token"},
            transport_mode="omniroute-direct",
        )
        is True
    )
    assert captured[-1][0] == "127.0.0.1:20128"
    assert captured[-1][1] == "/v1/models"
    assert captured[-1][2]["Authorization"] == "Bearer omni-probe-token"

    assert (
        dsr._endpoint_reachable(
            "https://generativelanguage.googleapis.com",
            env={"GEMINI_API_KEY": "google-probe-token"},
        )
        is True
    )
    assert captured[-1][0] == "generativelanguage.googleapis.com"
    assert captured[-1][1] == "/v1beta/models"
    assert captured[-1][2]["x-goog-api-key"] == "google-probe-token"

    # P1-1: Direct mode MUST NEVER open HTTPConnection or send OmniRoute bearer to 127.0.0.1,
    # and forbidden broker ports (4001/7496/8796/8798) MUST NEVER open a socket in ANY mode.
    count_before = len(captured)
    probe_env = {"OMNIROUTE_MASTER_API_KEY": "must-never-leak-to-broker"}
    assert dsr._endpoint_reachable("http://127.0.0.1:20128/v1", env=probe_env) is False
    assert dsr._endpoint_reachable("http://127.0.0.1:4001/v1", env=probe_env) is False
    assert (
        dsr._endpoint_reachable(
            "http://127.0.0.1:7496/v1", env=probe_env, transport_mode="omniroute-direct"
        )
        is False
    )
    assert dsr._endpoint_reachable("http://192.168.1.99:20128/v1", env=probe_env) is False
    assert dsr._endpoint_reachable("https://evil.example.com/v1", env=probe_env) is False
    assert len(captured) == count_before

    # Direct reflection/GEPA fail closed on live broker ports BEFORE any reachability probe.
    for broker_port in (4001, 7496, 8796, 8798):
        with pytest.raises(EndpointAllowlistError, match="FORBIDDEN_LIVE_PORT"):
            dsr.run_live_dspy_reflection(
                {"optuna": {}},
                api_base=f"http://127.0.0.1:{broker_port}/v1",
                offline=False,
                env=probe_env,
            )
    assert len(captured) == count_before


def test_dspy_reflection_and_gepa_offline_omniroute_receipts_and_preflight_guards() -> None:
    refl = dsr.run_live_dspy_reflection(
        {"optuna": {}, "paper_farm": {}, "inspect": {}},
        model="gemini/gemini-4-hydrogen",
        transport="omniroute-direct",
        offline=True,
        env=_OMNI_ENV,
    )
    assert refl["status"] == "skipped_offline"
    assert refl["transport_mode"] == "omniroute-direct"
    assert refl["api_base"] == "http://127.0.0.1:20128/v1"
    assert refl["max_tokens"] == 4096
    assert refl["credits_only_fail_closed"] is True
    assert refl["fable_permitted"] is False

    gepa = dsr.compile_gepa_reflection_program(
        model="openai/gpt-6.3-astra",
        transport="omniroute-direct",
        offline=True,
        env=_OMNI_ENV,
    )
    assert gepa["status"] == "skipped_offline"
    assert gepa["transport_mode"] == "omniroute-direct"
    assert gepa["api_base"] == "http://127.0.0.1:20128/v1"
    assert gepa["max_tokens"] == 4096

    # Preflight guards still fail closed even when offline=True.
    with pytest.raises(PermissionError, match="0% Fable"):
        dsr.run_live_dspy_reflection(
            {"optuna": {}},
            model="anthropic/claude-fable-5-2",
            offline=True,
            env={},
        )
    with pytest.raises(ValueError, match="4096"):
        dsr.compile_gepa_reflection_program(
            model="gemini/gemini-4-neon",
            transport="omniroute-direct",
            max_tokens=512,
            offline=True,
            env=_OMNI_ENV,
        )


# ---------------------------------------------------------------------------
# 2. Inspect AI (`evals/tier0_inspect_eval.py`) Google + omniroute-direct
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "model", "expected_wire", "expected_inspect_model"),
    [
        (
            "google",
            "gemini/gemini-4-hydrogen",
            "gemini/gemini-4-hydrogen",
            "openai-api/omniroute/gemini/gemini-4-hydrogen",
        ),
        (
            "google",
            "gemini-4-neon",
            "gemini/gemini-4-neon",
            "openai-api/omniroute/gemini/gemini-4-neon",
        ),
        (
            "openai",
            "openai/gpt-6.3-astra",
            "openai/gpt-6.3-astra",
            "openai-api/omniroute/openai/gpt-6.3-astra",
        ),
        (
            "anthropic",
            "anthropic/claude-opus-5-5",
            "anthropic/claude-opus-5-5",
            "openai-api/omniroute/anthropic/claude-opus-5-5",
        ),
        (
            "anthropic",
            "claude-haiku-5-5",
            "anthropic/claude-haiku-5-5",
            "openai-api/omniroute/anthropic/claude-haiku-5-5",
        ),
    ],
)
def test_inspect_ai_omniroute_direct_admits_all_3_paid_families(
    provider: Literal["anthropic", "google", "openai"],
    model: str,
    expected_wire: str,
    expected_inspect_model: str,
) -> None:
    assert set(inspect_eval.ALLOWED_LIVE_API_PROVIDERS) == {"anthropic", "google", "openai"}
    cfg = inspect_eval.build_omniroute_live_api_solver(
        provider=provider,
        model=model,
        max_tokens=4096,
        env=_OMNI_ENV,
    )
    assert cfg["mode"] == "live_banked_api"
    assert cfg["transport"] == "omniroute-direct"
    assert cfg["base_url"] == "http://127.0.0.1:20128/v1"
    assert cfg["model_base_url"] == "http://127.0.0.1:20128/v1"
    assert cfg["model_args"] == {"api_key_var": "OMNIROUTE_API_KEY", "max_retries": 0}
    assert cfg["provider"] == provider
    assert cfg["wire_model"] == expected_wire
    assert cfg["model"] == expected_inspect_model
    assert cfg["max_tokens"] == 4096
    assert cfg["credits_only_fail_closed"] is True
    assert cfg["emergency_fallback_disabled"] is True
    assert cfg["api_key_only"] is True
    assert cfg["combo_routing_permitted"] is False
    assert cfg["interactive_oauth_admitted"] is False
    assert cfg["fable_permitted"] is False
    assert cfg["mlflow_tracking_uri"] == "http://127.0.0.1:15000"
    assert isinstance(cfg["solver"], list) and len(cfg["solver"]) == 2

    eval_kwargs = inspect_eval.resolve_inspect_eval_kwargs(cfg)
    assert eval_kwargs["model"] == expected_inspect_model
    assert eval_kwargs["model_base_url"] == "http://127.0.0.1:20128/v1"
    assert eval_kwargs["model_args"] == {"api_key_var": "OMNIROUTE_API_KEY", "max_retries": 0}


def test_inspect_ai_omniroute_binds_key_env_var_and_rejects_base_url_env_drift() -> None:
    # Master key fallback binds api_key_var='OMNIROUTE_MASTER_API_KEY' so Inspect agrees with DSPy.
    master_env = {**_OMNI_ENV, "OMNIROUTE_MASTER_API_KEY": "master-token-placeholder"}
    cfg_master = inspect_eval.build_omniroute_live_api_solver(
        provider="google", model="gemini/gemini-4-hydrogen", env=master_env
    )
    assert cfg_master["api_key_env_var"] == "OMNIROUTE_MASTER_API_KEY"
    assert cfg_master["model_args"] == {
        "api_key_var": "OMNIROUTE_MASTER_API_KEY",
        "max_retries": 0,
    }

    # Scoped OMNIROUTE_API_KEY takes least-privilege precedence over OMNIROUTE_MASTER_API_KEY.
    scoped_env = {**master_env, "OMNIROUTE_API_KEY": "scoped-token-placeholder"}
    cfg_scoped = inspect_eval.build_omniroute_live_api_solver(
        provider="google", model="gemini/gemini-4-hydrogen", env=scoped_env
    )
    assert cfg_scoped["api_key_env_var"] == "OMNIROUTE_API_KEY"
    assert cfg_scoped["model_args"] == {"api_key_var": "OMNIROUTE_API_KEY", "max_retries": 0}

    # Conflicting OMNIROUTE_BASE_URL in environment vs explicit omniroute_base_url fails closed.
    drift_env = {
        "OMNIROUTE_EMERGENCY_FALLBACK": "false",
        "OMNIROUTE_BASE_URL": "http://127.0.0.1:20999/v1",
    }
    with pytest.raises(PermissionError, match="conflicts with explicit omniroute_base_url"):
        inspect_eval.build_omniroute_live_api_solver(
            provider="google",
            model="gemini/gemini-4-hydrogen",
            omniroute_base_url="http://127.0.0.1:20128/v1",
            env=drift_env,
        )


def test_inspect_ai_direct_google_unblocked_and_fail_closed_guards() -> None:
    cfg = inspect_eval.build_optional_live_api_solver(
        allow_live_api=True,
        provider="google",
        model="gemini-4-hydrogen",
        env={},
    )
    assert cfg["mode"] == "live_banked_api"
    assert cfg["transport"] == "direct"
    assert cfg["model"] == "google/gemini-4-hydrogen"
    assert cfg["max_tokens"] == 4096
    assert cfg["credits_only_fail_closed"] is True
    assert cfg["fable_permitted"] is False

    # Forbidden Google key env vars fail closed in direct mode.
    with pytest.raises(PermissionError, match="GOOGLE_API_KEY"):
        inspect_eval.build_optional_live_api_solver(
            allow_live_api=True,
            provider="google",
            model="gemini-4-hydrogen",
            env={"GOOGLE_API_KEY": "forbidden"},
        )

    # Cannot pass omniroute_base_url under direct transport.
    with pytest.raises(PermissionError, match="omniroute_base_url"):
        inspect_eval.build_optional_live_api_solver(
            allow_live_api=True,
            provider="google",
            model="gemini-4-hydrogen",
            omniroute_base_url="http://127.0.0.1:20128/v1",
            env={},
        )


@pytest.mark.parametrize(
    ("provider", "bad_model", "exc_type"),
    [
        ("google", "combo/best", PermissionError),
        ("openai", "openai/auto/best-reasoning", PermissionError),
        ("anthropic", "claude-fable-5-2", PermissionError),
        ("anthropic", "anthropic/claude-fable-5-2-high", PermissionError),
        ("anthropic", "claude-fable5-2", PermissionError),
        ("google", "gemini-3.5-flash-lite", ValueError),
        ("google", "gemini-3.8-flash", ValueError),
        ("openai", "gpt-6.2-sol", ValueError),
        ("openai", "gpt-5-mini", ValueError),
        ("anthropic", "claude-sonnet-4-6", ValueError),
        ("anthropic", "claude-3-5-haiku-latest", ValueError),
        ("openai", "gemini/gemini-4-hydrogen", ValueError),
        ("openai", "openai/sk-secret-key", ValueError),
        ("google", "gemini/AIzaFakeGoogleKey", ValueError),
    ],
)
def test_inspect_ai_omniroute_rejects_forbidden_virtual_fable_and_legacy_models(
    provider: Literal["anthropic", "google", "openai"],
    bad_model: str,
    exc_type: type[Exception],
) -> None:
    with pytest.raises(exc_type):
        inspect_eval.build_omniroute_live_api_solver(
            provider=provider,
            model=bad_model,
            max_tokens=4096,
            env=_OMNI_ENV,
        )


def test_inspect_ai_rejects_sub_4096_nonloopback_fallback_and_card_fallback() -> None:
    for bad_tokens in (512, 1024, 4095):
        with pytest.raises(ValueError, match="4096"):
            inspect_eval.build_omniroute_live_api_solver(
                provider="google",
                model="gemini/gemini-4-neon",
                max_tokens=bad_tokens,
                env=_OMNI_ENV,
            )
        with pytest.raises(ValueError, match="4096"):
            inspect_eval.build_optional_live_api_solver(
                allow_live_api=True,
                provider="google",
                model="gemini-4-hydrogen",
                max_tokens=bad_tokens,
                env={},
            )
        with pytest.raises(ValueError, match="4096"):
            inspect_eval.build_omniroute_live_api_solver(
                provider="anthropic",
                model="anthropic/claude-opus-5-5",
                max_tokens=bad_tokens,
                env=_OMNI_ENV,
            )

    with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
        inspect_eval.build_omniroute_live_api_solver(
            provider="google",
            model="gemini/gemini-4-hydrogen",
            env={},
        )
    with pytest.raises(PermissionError, match="credits_only_fail_closed"):
        inspect_eval.build_omniroute_live_api_solver(
            provider="google",
            model="gemini/gemini-4-hydrogen",
            credits_only_fail_closed=False,
            env=_OMNI_ENV,
        )
    for bad_url in (
        "http://10.0.0.10:20128/v1",
        "https://remote.example.com:20128/v1",
        "http://127.0.0.1:4001/v1",
        "http://127.0.0.1:7496/v1",
    ):
        with pytest.raises(PermissionError):
            inspect_eval.build_omniroute_live_api_solver(
                provider="google",
                model="gemini/gemini-4-hydrogen",
                omniroute_base_url=bad_url,
                env={"OMNIROUTE_EMERGENCY_FALLBACK": "false"},
            )


# ---------------------------------------------------------------------------
# 3. Zero-litellm AST contract & `python -O` optimization-resilience proof
# ---------------------------------------------------------------------------


def test_zero_litellm_imports_in_wired_framework_modules() -> None:
    for rel in ("evals/dspy_self_reflect.py", "evals/tier0_inspect_eval.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("litellm")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("litellm")


def test_all_fail_closed_guards_hold_under_python_dash_o() -> None:
    """Prove zero reliance on `assert`: every security/cost guard still raises under `python -O`."""
    probe_code = """
import sys
if __debug__:
    raise SystemExit("Expected python -O (__debug__ must be False)")

from evals import dspy_self_reflect as dsr
from evals import tier0_inspect_eval as inspect_eval

omni_env = {
    "BANKED_API_TRANSPORT": "omniroute-direct",
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
    "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128/v1",
}

def must_raise(exc_type, fn):
    try:
        fn()
    except exc_type:
        return
    raise SystemExit(f"Guard failed to raise {exc_type.__name__} under python -O")

# Positive admissions across all 3 families
for m in (
    "gemini/gemini-4-hydrogen",
    "gemini/gemini-4-neon",
    "openai/gpt-6.3-astra",
    "anthropic/claude-opus-5-5",
    "anthropic/claude-haiku-5-5",
):
    lm = dsr.build_omniroute_dspy_lm(model=m, max_tokens=4096, env=omni_env)
    if lm.kwargs["api_base"] != "http://127.0.0.1:20128/v1" or lm.kwargs["max_tokens"] != 4096:
        raise SystemExit(f"Unexpected DSPy config for {m}")

cfg = inspect_eval.build_omniroute_live_api_solver(
    provider="google", model="gemini/gemini-4-hydrogen", max_tokens=4096, env=omni_env
)
if cfg["base_url"] != "http://127.0.0.1:20128/v1" or cfg["max_tokens"] != 4096:
    raise SystemExit("Unexpected Inspect AI config")

# Negative fail-closed rejections under python -O
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(model="combo/best", env=omni_env),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(model="openai/auto/best-reasoning", env=omni_env),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(model="anthropic/claude-fable-5-2", env=omni_env),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(
        model="gemini/gemini-4-hydrogen",
        api_base="http://192.168.1.5:20128/v1",
        env=omni_env,
    ),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(
        model="gemini/gemini-4-hydrogen",
        credits_only_fail_closed=False,
        env=omni_env,
    ),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(model="gemini/gemini-4-hydrogen", env={}),
)
must_raise(
    ValueError,
    lambda: dsr.build_omniroute_dspy_lm(model="gemini/gemini-3.5-flash-lite", env=omni_env),
)
must_raise(
    ValueError,
    lambda: dsr.build_omniroute_dspy_lm(model="openai/gpt-6.2-sol", env=omni_env),
)
must_raise(
    ValueError,
    lambda: dsr.build_omniroute_dspy_lm(
        model="gemini/gemini-4-hydrogen", max_tokens=512, env=omni_env
    ),
)

must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(
        model="gemini/gemini-4-hydrogen",
        api_base="http://127.0.0.1:4001/v1",
        env=omni_env,
    ),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(
        model="gemini/gemini-4-hydrogen",
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_USE_OAUTH": "true"},
    ),
)
must_raise(
    PermissionError,
    lambda: dsr.build_direct_dspy_lm(
        model="gemini/gemini-4-hydrogen",
        env={"GOOGLE_API_KEY": "forbidden"},
    ),
)
must_raise(
    PermissionError,
    lambda: dsr.build_omniroute_dspy_lm(model="anthropic/claude-fable5-2", env=omni_env),
)
must_raise(
    PermissionError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="anthropic", model="claude-fable-5-2", env=omni_env
    ),
)
must_raise(
    PermissionError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="google",
        model="gemini/gemini-4-hydrogen",
        omniroute_base_url="http://127.0.0.1:7496/v1",
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false"},
    ),
)
must_raise(
    PermissionError,
    lambda: inspect_eval.build_optional_live_api_solver(
        allow_live_api=True,
        provider="google",
        model="gemini-4-hydrogen",
        env={"GOOGLE_API_KEY": "forbidden"},
    ),
)
must_raise(
    PermissionError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="google",
        model="gemini/gemini-4-hydrogen",
        omniroute_base_url="http://127.0.0.1:20128/v1",
        env={
            "OMNIROUTE_EMERGENCY_FALLBACK": "false",
            "OMNIROUTE_BASE_URL": "http://127.0.0.1:20999/v1",
        },
    ),
)
must_raise(
    PermissionError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="openai", model="openai/auto/best-coding", env=omni_env
    ),
)
must_raise(
    PermissionError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="google",
        model="gemini/gemini-4-hydrogen",
        omniroute_base_url="http://10.0.0.1:20128/v1",
        env=omni_env,
    ),
)
must_raise(
    ValueError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="google", model="gemini/gemini-4-neon", max_tokens=512, env=omni_env
    ),
)
must_raise(
    ValueError,
    lambda: inspect_eval.build_omniroute_live_api_solver(
        provider="openai", model="gpt-5-mini", env=omni_env
    ),
)
print("PYTHON_DASH_O_OK")
"""
    clean_env = {"PATH": "", "PYTHONPATH": str(REPO_ROOT / "src") + ":" + str(REPO_ROOT)}
    proc = subprocess.run(
        [sys.executable, "-O", "-c", probe_code],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "PYTHON_DASH_O_OK" in proc.stdout
