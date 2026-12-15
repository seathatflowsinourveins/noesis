"""Wave 16 contract tests: REVIEW.md, cross-CLI parity, 3-family CI, & AGY Mac parity."""

from __future__ import annotations

import hashlib
import json
import pathlib
import tomllib
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
import yaml
from scripts import run_multi_runtime_convergence as conv_mod
from scripts import sync_manifest as sync_mod

from tier0_sota.live.ibkr_submitter import resolve_ibkr_session_order_contract
from tier0_sota.live.paper_farm import evaluate_pretrade_ssr_short_entry, is_row_ssr_active
from tier0_sota.live.scanner import next_xnys_trading_day

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_wave16_canonical_review_md_contract() -> None:
    """Repo-root REVIEW.md encodes all fail-closed safety, SSR, IBKR, & Owner Rule #4 pins."""
    review_path = REPO_ROOT / "REVIEW.md"
    assert review_path.is_file(), "Missing canonical repo-root REVIEW.md"
    text = review_path.read_text(encoding="utf-8")

    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    required_clauses = (
        risk_sha,
        'LIVE_EXECUTION_ENABLED="false"',
        "4001",
        "7496",
        "8798",
        "8796",
        "MAC_BROKER_PORTS=0",
        "Reg SHO Rule 201",
        "T -> T+1",
        "Rule 612",
        "SMART",
        "outsideRth=True",
        "Sim == Paper == Live",
        "<= 2026-10-15",
        "ADR-0041",
        "1,000 RPM",
        "30/30",
        "ast-grep",
        "0` custom repository runtime hooks",
        "excludeTools",
        "guardian_approval = true",
        "google-github-actions/run-gemini-cli",
        "zizmor --strict-collection --offline --persona=pedantic",
        "gitleaks",
        "Gemini 4 Neon",
        "GPT-6.3-Astra",
        "<= 50%",
        "claude --bare",
        "#403",
        "#408",
    )
    for clause in required_clauses:
        assert clause in text, f"REVIEW.md missing required invariant clause: {clause!r}"

    arch = json.loads((REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text(encoding="utf-8"))
    l9_artifacts = arch["layers"]["L9"]["repo_artifacts"]
    assert "REVIEW.md" in l9_artifacts


def test_wave16_cross_cli_declarative_parity_zero_hooks_and_fail_closed() -> None:
    """Codex disabled_tools, guardian_approval, & Gemini excludeTools mirror 16/16 with 0 hooks."""
    codex_cfg = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text(encoding="utf-8"))
    gemini_cfg = json.loads((REPO_ROOT / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))

    # Strict 0-custom-hooks invariant across all three runtime configs.
    assert "hooks" not in claude_cfg
    assert "hooks" not in gemini_cfg
    assert "hooks" not in codex_cfg
    assert "hooks" not in codex_cfg.get("features", {})

    # Codex native declarative safety feature explicitly enabled.
    assert codex_cfg["features"]["guardian_approval"] is True
    assert codex_cfg["service_tier"] == "default"
    assert codex_cfg["features"]["fast_mode"] is False
    assert codex_cfg["features"]["ultrafast_mode"] is False
    assert codex_cfg["sandbox_mode"] == "workspace-write"

    # Exact 16/16 blocked write/off-node MCP tool parity between Codex and Gemini CLI 0.72.0.
    codex_servers = codex_cfg["mcp_servers"]
    gemini_servers = gemini_cfg["mcpServers"]
    assert (
        set(codex_servers)
        == set(gemini_servers)
        == {
            "codebase-memory",
            "xerj",
            "nautilus-engine",
            "edgartools",
        }
    )
    total_mirrored = 0
    for srv_name in ("codebase-memory", "xerj", "nautilus-engine"):
        codex_blocked = set(codex_servers[srv_name]["disabled_tools"])
        gemini_blocked = set(gemini_servers[srv_name]["excludeTools"])
        assert codex_blocked == gemini_blocked, f"Tool exclusion drift on {srv_name}"
        total_mirrored += len(gemini_blocked)
    assert total_mirrored == 16
    assert "stage_semi_auto_order_preset" in gemini_servers["nautilus-engine"]["excludeTools"]

    # Negative controls: sync_manifest validators fail closed on custom hooks or missing exclusions.
    sync_mod._verify_gemini_project_config(gemini_cfg)
    with pytest.raises(ValueError, match="hooks"):
        sync_mod._verify_gemini_project_config(gemini_cfg | {"hooks": {"PreToolUse": []}})
    broken_gemini = json.loads(json.dumps(gemini_cfg))
    broken_gemini["mcpServers"]["nautilus-engine"]["excludeTools"] = []
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_gemini_project_config(broken_gemini)

    broken_codex = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text(encoding="utf-8"))
    broken_codex["features"]["guardian_approval"] = False
    with pytest.raises(ValueError, match="guardian_approval"):
        sync_mod._verify_codex_project_config(broken_codex)


def test_wave16_three_family_ci_workflow_contract() -> None:
    """multi-model-sota.yml exposes Claude, Codex, and SHA-pinned Google Gemini CLI safely."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "multi-model-sota.yml"
    raw = wf_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    doc["on"] = doc.pop(True, doc.get("on"))

    assert set(doc["jobs"]) == {
        "claude-omniroute-or-anthropic-banked",
        "codex-omniroute-or-openai",
        "gemini-omniroute-or-google",
    }
    gemini_job = doc["jobs"]["gemini-omniroute-or-google"]
    assert gemini_job["permissions"] == {"contents": "read"}
    assert gemini_job["environment"] == "sota-automation"

    # Harden-runner + checkout + run-gemini-cli must all be 40-char SHA pinned.
    uses_refs = [str(s["uses"]) for s in gemini_job["steps"] if "uses" in s]
    assert any(u.startswith("step-security/harden-runner@") for u in uses_refs)
    assert any(u.startswith("actions/checkout@") for u in uses_refs)
    gemini_refs = [u for u in uses_refs if u.startswith("google-github-actions/run-gemini-cli@")]
    assert len(gemini_refs) == 2
    for ref in uses_refs:
        sha = ref.rsplit("@", 1)[-1]
        assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha), ref


def test_wave16_review_md_historical_catch_checklist_live_guards() -> None:
    """Deterministic regression proof backing the #403 and #408 catches documented in REVIEW.md."""
    # #403 catch: zero execute bits in .claude/skills/ + risk.py & alpaca-live denied in settings.
    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    deny_rules = set(claude_cfg.get("permissions", {}).get("deny", []))
    assert "Edit(src/tier0_sota/risk.py)" in deny_rules
    assert "Write(src/tier0_sota/risk.py)" in deny_rules
    skills_dir = REPO_ROOT / ".claude" / "skills"
    assert not (skills_dir / "__init__.py").exists()
    for py_file in skills_dir.rglob("*.py"):
        assert (py_file.stat().st_mode & 0o111) == 0, f"Executable skill script: {py_file}"

    # #408 catches: non-session XNYS single-step, Rule 612 $0.9999->$1.00 & off-grid reject,
    # malformed SSR expiry fail-closed, and IBKR post-Dec-6 SMART OVERNIGHT routing.
    assert next_xnys_trading_day(date(2026, 12, 6)) == date(2026, 12, 7)
    assert (
        evaluate_pretrade_ssr_short_entry(
            symbol="SUB1",
            side="SHORT",
            ssr_active=True,
            order_price=Decimal("1.00"),
            best_bid=Decimal("0.9999"),
        ).allowed
        is True
    )
    assert (
        evaluate_pretrade_ssr_short_entry(
            symbol="SUB1",
            side="SHORT",
            ssr_active=True,
            order_price=Decimal("1.011"),
            best_bid=Decimal("1.00"),
        ).allowed
        is False
    )
    assert is_row_ssr_active(
        {"ssr_active_until_date": "2026-12-01bad"},
        symbol="NVDA",
        now_utc=datetime(2026, 12, 7, 15, 0, tzinfo=UTC),
    )
    ovn = resolve_ibkr_session_order_contract(
        "OVERNIGHT", now_utc=datetime(2026, 12, 7, 2, 5, tzinfo=UTC)
    )
    assert ovn.admitted is True and ovn.venue == "SMART" and ovn.outside_rth is True


def test_wave16_probe_agy_cli_parity_direct_neon_and_negative_controls(
    tmp_path: pathlib.Path,
) -> None:
    """Direct Mac 'Gemini 4 Neon (XHigh)' clears AGY parity while unsafe settings still fail."""
    repo_dir = tmp_path / "repo"
    (repo_dir / ".agents").mkdir(parents=True)
    (repo_dir / ".agents" / "skills.json").write_text(
        json.dumps({"entries": [{"path": ".claude/skills"}]}), encoding="utf-8"
    )
    fake_agy = {
        "installed": True,
        "path": "/usr/local/bin/agy",
        "version": "1.5.30",
        "returncode": 0,
    }

    home_good = tmp_path / "mac_good"
    (home_good / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_good / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps({"model": "Gemini 4 Neon (XHigh)", "enableTerminalSandbox": True}),
        encoding="utf-8",
    )
    good = conv_mod.probe_agy_cli_parity(home_dir=home_good, repo_root=repo_dir, agy_probe=fake_agy)
    assert good["parity_ok"] is True
    assert good["direct_neon_mode"] is True
    assert good["drift"] is None

    home_unsandboxed = tmp_path / "mac_unsandboxed"
    (home_unsandboxed / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_unsandboxed / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps({"model": "Gemini 4 Neon (XHigh)", "enableTerminalSandbox": False}),
        encoding="utf-8",
    )
    bad_sbx = conv_mod.probe_agy_cli_parity(
        home_dir=home_unsandboxed, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert bad_sbx["parity_ok"] is False
    assert "agy_cli_sandbox_disabled" in str(bad_sbx["drift"])
