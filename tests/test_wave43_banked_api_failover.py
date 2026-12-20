"""Wave 43F unit & adversarial contract tests for `evals/banked_api_failover.py`.

Strictly offline (zero network calls, $0.00 live spend, zero real credentials), deterministic,
and safe under both normal `pytest` and `python -O -m pytest`.
"""

from __future__ import annotations

import ast
import hashlib
import pathlib
from decimal import Decimal

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def test_zero_asserts_in_failover_module_and_risk_sha_immutable() -> None:
    from evals import banked_api_failover

    assert not hasattr(banked_api_failover, "execute_with_3tier_failover")

    module_path = REPO_ROOT / "evals" / "banked_api_failover.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    if asserts:
        raise AssertionError(f"evals/banked_api_failover.py must have 0 asserts: {asserts}")
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    if risk_sha != EXPECTED_RISK_SHA256:
        raise AssertionError(f"risk.py SHA mismatch: {risk_sha}")


def test_w44b_neon_budget3072_and_anthropic_4096_and_flash38_retired(
    tmp_path: pathlib.Path,
) -> None:
    """W44B: neon budget3072 (5120/3072), anthropic 4096, flash38 retired, tight headroom fail."""
    import scripts.run_promptfoo_live as pf
    import yaml

    assert not (
        REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.flash38.yaml"
    ).exists()

    anth_doc = yaml.safe_load(pf.DEFAULT_ANTHROPIC_LIVE_CONFIG.read_text(encoding="utf-8"))
    assert anth_doc["providers"][0]["config"]["max_tokens"] == 4096

    suite = pf.load_paid_google_suite(
        pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG,
        model="gemini-4-neon",
    )
    assert len(suite.cases) == 40
    assert suite.provider_id == "google:gemini-4-neon"
    assert suite.max_output_tokens == 5120

    # Tight thinkingBudget leaving < 2048 visible tokens on gemini-4-neon MUST fail closed.
    bad_cfg = tmp_path / "tight_neon.yaml"
    cases_dst = tmp_path / "cases.json"
    cases_dst.write_text(
        (REPO_ROOT / "evals" / "promptfoo_live" / "cases.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    bad_doc = yaml.safe_load(pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG.read_text(encoding="utf-8"))
    bad_doc["providers"][0]["config"]["generationConfig"]["maxOutputTokens"] = 4096
    bad_doc["providers"][0]["config"]["generationConfig"]["thinkingConfig"] = {
        "thinkingBudget": 3072
    }
    bad_cfg.write_text(yaml.safe_dump(bad_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="visible tokens"):
        pf.load_paid_google_suite(bad_cfg, model="gemini-4-neon")

    # R1 P0 #3 regression: combining mutually exclusive thinkingLevel + thinkingBudget MUST fail.
    both_cfg = tmp_path / "both_thinking.yaml"
    both_doc = yaml.safe_load(pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG.read_text(encoding="utf-8"))
    both_doc["providers"][0]["config"]["generationConfig"]["thinkingConfig"] = {
        "thinkingLevel": "LOW",
        "thinkingBudget": 3072,
    }
    both_cfg.write_text(yaml.safe_dump(both_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot combine both"):
        pf.load_paid_google_suite(both_cfg, model="gemini-4-neon")


def test_w44b_promptfoo_omniroute_direct_env_and_auto_fable_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """W44B: opt-in explicit-slug omniroute-direct env injection, fail-closed keys & model guard."""
    import scripts.run_promptfoo_live as pf

    anth_env = pf.build_promptfoo_subprocess_env(
        provider="anthropic",
        api_key="dummy",
        parent_env={},
        omniroute_base_url="http://127.0.0.1:20128/v1",
    )
    # R1 P0 #2 regression: trailing /v1 stripped on ANTHROPIC_BASE_URL to prevent /v1/v1/messages.
    assert anth_env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:20128"
    assert anth_env["OMNIROUTE_EMERGENCY_FALLBACK"] == "false"

    # R1 P0 #2 regression: parent_env OMNIROUTE_EMERGENCY_FALLBACK=true or OAuth fail closed.
    with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
        pf.build_promptfoo_subprocess_env(
            provider="anthropic",
            api_key="dummy",
            parent_env={"OMNIROUTE_EMERGENCY_FALLBACK": "true"},
            omniroute_base_url="http://127.0.0.1:20128",
        )
    with pytest.raises(PermissionError, match="OMNIROUTE_USE_OAUTH"):
        pf.build_promptfoo_subprocess_env(
            provider="anthropic",
            api_key="dummy",
            parent_env={"OMNIROUTE_USE_OAUTH": "true"},
            omniroute_base_url="http://127.0.0.1:20128",
        )

    oai_env = pf.build_promptfoo_subprocess_env(
        provider="openai",
        api_key="dummy",
        parent_env={},
        omniroute_base_url="http://127.0.0.1:20128",
    )
    assert oai_env["OPENAI_BASE_URL"] == "http://127.0.0.1:20128/v1"

    with pytest.raises(PermissionError, match="restricted to anthropic/openai"):
        pf.build_promptfoo_subprocess_env(
            provider="google",
            api_key="dummy",
            parent_env={},
            omniroute_base_url="http://127.0.0.1:20128",
        )

    # R1 P1 #4 regression: colon/slash/whitespace/legacy/prefixed-combo slugs fail closed.
    monkeypatch.setenv("BANKED_API_TRANSPORT", "omniroute-direct")
    monkeypatch.setenv("OMNIROUTE_EMERGENCY_FALLBACK", "false")
    for forbidden_model in (
        "auto/best-reasoning",
        "sota-workhorse-auto",
        "anthropic/sota-workhorse-auto",
        "combo:sota-workhorse-auto",
        "anthropic:messages:gpt-6.2-astra",
        "claude-fable-5-2",
        "gemini-3.8-flash",
        "gpt-6.2-astra",
        "   ",
    ):
        with pytest.raises(PermissionError):
            pf.run_promptfoo_suite(
                daily_budget_usd=Decimal("5.00"),
                offline=False,
                dry_run=True,
                provider="anthropic",
                model=forbidden_model,
            )

    # R1 P0 #1 regression: omniroute-direct refuses direct ANTHROPIC_API_KEY fallback when
    # OMNIROUTE_API_KEY / OMNIROUTE_MASTER_API_KEY are unset.
    monkeypatch.delenv("OMNIROUTE_API_KEY", raising=False)
    monkeypatch.delenv("OMNIROUTE_MASTER_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    monkeypatch.setenv("TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD", "50.00")
    with pytest.raises(PermissionError, match="OMNIROUTE_API_KEY or OMNIROUTE_MASTER_API_KEY"):
        pf.run_promptfoo_suite(
            daily_budget_usd=Decimal("10.00"),
            offline=False,
            dry_run=False,
            provider="anthropic",
            model="claude-opus-5-5",
            allow_omniroute_direct=True,
            output_json_path=tmp_path / "out.json",
        )


def test_w44b_catalyst_research_eval_zero_auto_slugs() -> None:
    """W44B: catalyst_research_eval.py uses explicit frontier model slugs, zero auto/*."""
    src = (REPO_ROOT / "evals" / "catalyst_research_eval.py").read_text(encoding="utf-8")
    assert "auto/best-reasoning" not in src


def test_w45c_edgar_neon_5120_thinking_budget_and_promptfoo_live_configs_hardened() -> None:
    """W45C: EDGAR rejects Neon 1024/tight budget, emits XOR thinking_budget=3072 at 5120."""
    import evals.edgar_catalyst_workflow as wf
    import scripts.run_promptfoo_live as pf

    # 1. EDGAR systemd unit carries starvation-proof 5120/3072.
    unit_text = (
        REPO_ROOT / "docker" / "systemd" / "tier0-sota-pydantic-dbos-edgar.service"
    ).read_text(encoding="utf-8")
    assert "max_output_tokens=5120, thinking_budget=3072" in unit_text

    # 2. EDGAR fails closed on gemini-4-neon at starvation-prone 1024 or tight 3072/4096.
    with pytest.raises(ValueError, match="4096"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="google",
                model="gemini-4-neon",
                max_output_tokens=1024,
            )
        )
    with pytest.raises(ValueError, match="2048"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="google",
                model="gemini-4-neon",
                max_output_tokens=4096,
                thinking_budget=3072,
            )
        )

    # 3. EDGAR gemini-4-neon at 5120 emits strictly XOR thinking_budget=3072 (no thinking_level);
    # 4096 without explicit thinking_budget emits XOR thinking_level=LOW (no starvation failure).
    settings = wf.build_submit_model_settings(
        wf.WorkflowRunConfig(
            daily_budget_usd=Decimal("20.00"),
            provider="google",
            model="gemini-4-neon",
            max_output_tokens=5120,
            thinking_budget=3072,
        )
    )
    assert settings["max_tokens"] == 5120
    assert settings["google_thinking_config"] == {
        "thinking_budget": 3072,
        "include_thoughts": False,
    }
    assert "thinking_level" not in settings["google_thinking_config"]

    settings_4096 = wf.build_submit_model_settings(
        wf.WorkflowRunConfig(
            daily_budget_usd=Decimal("20.00"),
            provider="google",
            model="gemini-4-neon",
            max_output_tokens=4096,
        )
    )
    assert settings_4096["max_tokens"] == 4096
    assert settings_4096["google_thinking_config"] == {
        "thinking_level": "LOW",
        "include_thoughts": False,
    }
    assert "thinking_budget" not in settings_4096["google_thinking_config"]

    # Non-Google providers fail closed when Google-only thinking_budget is passed.
    with pytest.raises(ValueError, match="provider='google'"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="anthropic",
                model="claude-opus-5-5",
                max_output_tokens=4096,
                thinking_budget=3072,
            )
        )

    # 4. Both live Promptfoo Google suites carry 5120 / thinkingBudget=3072.
    live_h = pf.load_paid_google_suite(pf.DEFAULT_LIVE_CONFIG, model="gemini-4-hydrogen")
    live_n = pf.load_paid_google_suite(pf.FRONTIER_NEON_LIVE_CONFIG, model="gemini-4-neon")
    assert live_h.max_output_tokens == 5120
    assert live_n.max_output_tokens == 5120


def test_w4_sentinel_standalone_carbon_pr_review_requires_8192_floor() -> None:
    """Standalone PR review on gemini-4-carbon enforces >= 8192 token floor (fail-closed)."""
    from evals.pr_review_eval_v2 import validate_reviewer_model_policy

    for tokens in (4096, 8191):
        with pytest.raises(ValueError, match="8192"):
            validate_reviewer_model_policy(
                "gemini-4-carbon",
                total_input_tokens=1000,
                max_output_tokens=tokens,
                effort_or_thinking="high",
            )
    for standalone, tokens in ((True, 8192), (False, 4096)):
        profile = validate_reviewer_model_policy(
            "gemini-4-carbon",
            total_input_tokens=1000,
            max_output_tokens=tokens,
            effort_or_thinking="high",
            standalone_pr_review=standalone,
        )
        assert profile.input_usd_per_1m == Decimal(4)
