"""Focused contract tests for banked API key scaffolding and 3-lane auth isolation."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import tomllib

from evals.decimal_meter import FORBIDDEN_GOOGLE_KEY_ENV_VARS, GOOGLE_API_KEY_ENV

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def test_llm_harness_manifest_allows_google_and_enforces_three_lane_split() -> None:
    llm = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    auth = llm["auth_and_routing_policy"]

    assert auth["api_key_providers_allowed"] == ["anthropic", "openai", "google"]
    assert auth["claude_code_interactive_auth"]["zero_global_api_key_override"] is True
    assert auth["anthropic_banked_keys_policy"]["never_override_interactive_cli"] is True

    router = auth["local_automation_router"]
    assert router["name"] == "omniroute"
    assert router["base_url"] == "http://127.0.0.1:20128"
    assert router["banked_api_keys_admitted"] is True
    assert router["interactive_oauth_admitted"] is False
    assert router["native_login_preserved"] is True
    assert router["oauth_off_gateway_required"] is True
    assert router["api_key_only"] is True
    assert router["combo_routing_permitted"] is False
    assert router["emergency_fallback_env"] == "OMNIROUTE_EMERGENCY_FALLBACK=false"
    assert router["transport_switch_modes"] == ["direct", "omniroute-direct"]

    split = auth["three_lane_auth_split"]
    lane1 = split["lane_1_interactive_first_party_oauth"]
    assert lane1["auth_mode"] == "native-first-party-oauth"
    assert lane1["native_login_preserved"] is True
    assert lane1["zero_global_api_key_override"] is True
    assert lane1["never_override_interactive_cli"] is True
    assert lane1["oauth_off_gateway"] is True

    lane2 = split["lane_2_programmatic_off_hot_path_sota_frameworks"]
    assert lane2["fnox_profile"] == "banked_api"
    expected_exec_cmd = "fnox exec --profile banked_api --no-defaults -- <cmd>"
    assert lane2["secret_injection"] == expected_exec_cmd
    assert lane2["allowed_providers"] == ["anthropic", "openai", "google"]
    assert lane2["direct_official_sdks_only"] == ["anthropic", "openai", "google-genai"]
    assert lane2["transport_modes"] == ["direct", "omniroute-direct"]
    assert lane2["omniroute_loopback_base_url"] == "http://127.0.0.1:20128"
    assert lane2["omniroute_api_key_only"] is True
    assert lane2["omniroute_combo_routing_permitted"] is False
    assert lane2["google_key_env"] == GOOGLE_API_KEY_ENV
    assert tuple(lane2["forbidden_google_key_envs"]) == FORBIDDEN_GOOGLE_KEY_ENV_VARS
    assert "funding.sqlite3" in lane2["funded_sqlite_ledger"]
    assert lane2["pool_monthly_cap_env"] == "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD"
    assert lane2["legacy_pool_monthly_cap_usd"] == "25.00"
    assert lane2["frontier_pool_monthly_cap_usd"] == "200.00"
    assert lane2["pool_soft_rotation_alert_ratio"] == "0.80"
    assert lane2["runaway_daily_breaker_usd"] == "20.00"
    assert lane2["frontier_google_models"] == [
        "gemini-4-neon",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    assert lane2["default_systemd_google_model"] == "gemini-4-neon"
    assert lane2["transport_env"] == "BANKED_API_TRANSPORT"
    assert lane2["default_transport_mode"] == "direct"
    assert lane2["github_actions_environment"] == "sota-evals"
    assert lane2["runbook"] == "docs/API_BANK_RUNBOOK.md"

    lane3 = split["lane_3_zero_llm_trading_hot_path"]
    assert lane3["llm_calls_permitted"] is False
    assert lane3["immutable_risk_kernel"] == "src/tier0_sota/risk.py"
    assert lane3["live_execution_enabled_default"] is False


def test_fnox_api_bank_profile_zero_plaintext_and_zero_global_shadowing() -> None:
    fnox_raw = (REPO_ROOT / "fnox.toml").read_text(encoding="utf-8")
    assert "AGE-SECRET-KEY-" not in fnox_raw
    assert not re.search(
        r"\b(?:sk-(?:ant|proj)-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35})\b", fnox_raw
    ), "Plaintext LLM provider API key must never be committed in fnox.toml"

    fnox_doc = tomllib.loads(fnox_raw)
    profiles = fnox_doc.get("profiles", {})
    assert "banked_api" in profiles, "fnox.toml must declare [profiles.banked_api]"
    assert "api-bank" not in profiles, (
        "Deprecated hyphenated [profiles.api-bank] must not drift from [profiles.banked_api]"
    )

    # Banked provider keys must remain undeclared in tracked fnox.toml so user-level
    # ~/.config/fnox/config.toml ciphertexts are never shadowed.
    banked_api_secrets = profiles["banked_api"].get("secrets", {})
    top_secrets = fnox_doc.get("secrets", {})
    for key_name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        assert key_name not in banked_api_secrets, (
            f"{key_name} must not be declared in tracked [profiles.banked_api.secrets]"
        )
        assert key_name not in top_secrets, f"{key_name} must not be in top-level [secrets]"

    # Confirm tracked fnox profile matches production WSL2 systemd units.
    for unit_name in (
        "tier0-sota-promptfoo-regression.service",
        "tier0-sota-pydantic-dbos-edgar.service",
    ):
        unit_text = (REPO_ROOT / "docker" / "systemd" / unit_name).read_text(encoding="utf-8")
        assert "fnox exec -P banked_api --no-defaults" in unit_text, (
            f"{unit_name} must stay aligned with canonical banked_api fnox profile"
        )


def test_api_bank_runbook_and_immutable_risk_kernel() -> None:
    runbook_path = REPO_ROOT / "docs" / "API_BANK_RUNBOOK.md"
    assert runbook_path.is_file(), "Missing docs/API_BANK_RUNBOOK.md"
    runbook = runbook_path.read_text(encoding="utf-8")
    for required_token in (
        "fnox set --global --profile banked_api ANTHROPIC_API_KEY --provider age",
        "fnox set --global --profile banked_api OPENAI_API_KEY --provider age",
        "fnox set --global --profile banked_api GEMINI_API_KEY --provider age",
        "fnox exec --profile banked_api --no-defaults --",
        "WSL-G01",
        "$HOME/.gemini/config/plugins/agy-sota-practice/skills/cross-session-handoff/scripts/dispatch_route.py",
        "funded init",
        "funded reserve",
        "funded reconcile",
        "gh secret set --env sota-evals",
        "zero_global_api_key_override",
        "banked_api_keys_admitted: true",
        "interactive_oauth_admitted: false",
        "native_login_preserved: true",
        "omniroute-direct",
        "OMNIROUTE_EMERGENCY_FALLBACK=false",
        "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD",
        "200.00",
        "80%",
        "20.00",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "BANKED_API_TRANSPORT",
    ):
        assert required_token in runbook, f"API_BANK_RUNBOOK.md missing {required_token!r}"
    assert "api-bank" not in runbook
    assert ".gemini/antigravity/plugins/" not in runbook

    zensical_raw = (REPO_ROOT / "zensical.toml").read_text(encoding="utf-8")
    assert "API_BANK_RUNBOOK.md" in zensical_raw

    actual_risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert actual_risk_sha == EXPECTED_RISK_SHA256

    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert len(agents_md.splitlines()) <= 45
    assert len(agents_md) <= 1600
