"""Wave 16 contract tests: REVIEW.md, cross-CLI parity, 3-family CI, & AGY Mac parity."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tomllib
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
import yaml
from scripts import build_sota_tracking_manifest as sota_mod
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
        "<= 2026-10-01",
        'STRICT_FIT_CUTOFF_ISO = "2026-10-01"',
        "2026-10-02..2026-10-15",
        "WALL_TRADE_DATE",
        "ADR-0041",
        "1,000 RPM",
        "LIVE_ORDER_LIMIT_OF_RECORD = 200",
        "CONSERVATIVE_200",
        "30/30",
        "ast-grep",
        "0` custom repository runtime hooks",
        ".claude/skills/__init__.py",
        "excludeTools",
        "guardian_approval = true",
        "google-github-actions/run-gemini-cli",
        "sota-evals",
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

    bad_type_gemini = json.loads(json.dumps(gemini_cfg))
    bad_type_gemini["mcpServers"]["nautilus-engine"]["excludeTools"] = {
        "stage_semi_auto_order_preset": True
    }
    with pytest.raises(ValueError, match=r"list\[str\]"):
        sync_mod._verify_gemini_project_config(bad_type_gemini)

    broken_codex = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text(encoding="utf-8"))
    broken_codex["features"]["guardian_approval"] = False
    with pytest.raises(ValueError, match="guardian_approval"):
        sync_mod._verify_codex_project_config(broken_codex)


def test_wave16_three_family_ci_workflow_contract() -> None:
    """multi-model-sota.yml isolates GEMINI_API_KEY in sota-evals and locks Gemini CLI read-only."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "multi-model-sota.yml"
    raw = wf_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    doc["on"] = doc.pop(True, doc.get("on"))

    assert set(doc["jobs"]) == {
        "claude-omniroute-or-anthropic-banked",
        "codex-omniroute-or-openai",
        "gemini-omniroute",
        "gemini-google-banked",
    }
    gemini_omni = doc["jobs"]["gemini-omniroute"]
    gemini_banked = doc["jobs"]["gemini-google-banked"]
    assert gemini_omni["environment"] == "sota-automation"
    assert gemini_omni["permissions"] == {"contents": "read"}
    assert "GEMINI_API_KEY" not in json.dumps(gemini_omni)
    assert gemini_banked["environment"] == "sota-evals"
    assert gemini_banked["permissions"] == {"contents": "read"}
    assert gemini_banked["if"] == "inputs.provider == 'google-gemini'"

    model_desc = str(doc["on"]["workflow_dispatch"]["inputs"]["model"]["description"])
    assert "Gemini gemini-4-neon" in model_desc
    assert "gemini-2.5-pro" not in model_desc

    # Verify both Gemini jobs pin all external actions, enforce .env/symlink guards + isolated
    # python3 -I trust before run-gemini-cli, and lock tools strictly read-only.
    required_trust_guards = (
        "python3 -I -c",
        "[ -e .env ]",
        "[ -L .env ]",
        "[ -L .gemini ]",
        "[ -e .gemini/.env ]",
        "[ -L .gemini/.env ]",
    )
    for g_job in (gemini_omni, gemini_banked):
        uses_refs = [str(s["uses"]) for s in g_job["steps"] if "uses" in s]
        assert any(u.startswith("step-security/harden-runner@") for u in uses_refs)
        assert any(u.startswith("actions/checkout@") for u in uses_refs)
        gemini_steps = [
            s
            for s in g_job["steps"]
            if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
        ]
        assert len(gemini_steps) == 1
        for ref in uses_refs:
            sha = ref.rsplit("@", 1)[-1]
            assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha), ref
        trust_steps = [
            str(s.get("run", ""))
            for s in g_job["steps"]
            if "trustedFolders.json" in str(s.get("run", ""))
        ]
        assert len(trust_steps) == 1
        for guard_tok in required_trust_guards:
            assert guard_tok in trust_steps[0], f"Missing trust guard: {guard_tok}"
        parsed_settings = json.loads(gemini_steps[0]["with"]["settings"])
        assert parsed_settings["advanced"]["ignoreLocalEnv"] is True
        assert parsed_settings["security"]["auth"]["selectedType"] == "gemini-api-key"
        assert parsed_settings["tools"]["core"] == [
            "read_file",
            "list_directory",
            "glob",
            "grep_search",
        ]
        assert {"run_shell_command", "write_file", "replace", "web_fetch"} <= set(
            parsed_settings["tools"]["exclude"]
        )
        assert parsed_settings["mcpServers"] == {}

    # Verify default frontier model alignment (no deprecated gemini-2.5-pro) & POSIX-ERE regex.
    banked_auth_run = next(
        str(s["run"]) for s in gemini_banked["steps"] if s.get("id") == "auth-check"
    )
    assert "MODEL_INPUT:-gemini-4-neon" in banked_auth_run
    assert "gemini-2.5-pro" not in banked_auth_run
    assert "^[A-Za-z0-9][A-Za-z0-9._:/-]*$" in banked_auth_run

    # Execute the actual is_remote_https_omniroute validator from gemini-omniroute auth-check.
    omni_auth_run = next(str(s["run"]) for s in gemini_omni["steps"] if s.get("id") == "auth-check")
    assert "^[A-Za-z0-9][A-Za-z0-9._:/-]*$" in omni_auth_run
    assert "python3 -I -c" in omni_auth_run
    fn_start = omni_auth_run.index("is_remote_https_omniroute()")
    fn_end = omni_auth_run.index("\n}\n", fn_start) + 3
    validator_fn = omni_auth_run[fn_start:fn_end]
    rejected_urls = (
        "http://omniroute.example.com/v1",
        "https://127.0.0.1:20128/v1",
        "https://127.1/v1",
        "https://2130706433/v1",
        "https://0x7f000001/v1",
        "https://0177.0.0.1/v1",
        "https://0/v1",
        "https://LOCALHOST:20128/v1",
        "https://sub.localhost/v1",
        "https://[0:0:0:0:0:0:0:1]:20128/v1",
        "https://[::ffff:127.0.0.1]/v1",
        "https://10.0.0.5/v1",
        "https://10.1/v1",
        "https://192.168.1.10/v1",
        "https://169.254.169.254/latest",
        "https://[fc00::1]/v1",
        "https:///missing-host",
        "https://user:pass@omniroute.example.com/v1",
        "https://user@omniroute.example.com/v1",
        "https://[::1/v1",
        "https://[bad::ipv6]/v1",
        "https://[example.com]/v1",
        "https://omniroute.example.com:badport/v1",
        "https://omniroute.example.com/v1 trailing",
    )
    bash_bin = shutil.which("bash") or "/bin/bash"
    for bad_url in rejected_urls:
        res = subprocess.run(
            [bash_bin, "-euo", "pipefail", "-c", f"{validator_fn}\nis_remote_https_omniroute"],
            env={**os.environ, "OMNIROUTE_API_KEY": "test-key", "OMNIROUTE_BASE_URL": bad_url},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0, f"Expected rejection for {bad_url}"
        assert "Traceback" not in res.stderr, f"Unhandled traceback for {bad_url}: {res.stderr}"
    for good_url in (
        "https://omniroute.example.com/v1",
        "https://8.8.8.8/v1",
        "https://[2606:4700:4700::1111]/v1",
    ):
        res = subprocess.run(
            [bash_bin, "-euo", "pipefail", "-c", f"{validator_fn}\nis_remote_https_omniroute"],
            env={**os.environ, "OMNIROUTE_API_KEY": "test-key", "OMNIROUTE_BASE_URL": good_url},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Expected admission for {good_url}: {res.stderr}"

    # Verify POSIX-ERE model regex admits canonical slugs and rejects metacharacters.
    for valid_model in ("gemini-4-neon", "gemini-3.8-flash", "gpt-6.3-astra"):
        r = subprocess.run(
            [
                bash_bin,
                "-euo",
                "pipefail",
                "-c",
                '[[ "$M" =~ ^[A-Za-z0-9][A-Za-z0-9._:/-]*$ ]]',
            ],
            env={**os.environ, "M": valid_model},
            check=False,
        )
        assert r.returncode == 0, f"Expected valid model admission: {valid_model}"
    for bad_model in ("-leading-dash", "a0-]]", "bad;cmd"):
        r = subprocess.run(
            [
                bash_bin,
                "-euo",
                "pipefail",
                "-c",
                '[[ "$M" =~ ^[A-Za-z0-9][A-Za-z0-9._:/-]*$ ]]',
            ],
            env={**os.environ, "M": bad_model},
            check=False,
        )
        assert r.returncode != 0, f"Expected invalid model rejection: {bad_model}"

    # Verify living ADRs and API_BANK_RUNBOOK reconcile the sota-automation vs sota-evals split.
    for doc_rel in (
        "docs/adr/ADR-0012.md",
        "docs/adr/ADR-0018.md",
        "docs/API_BANK_RUNBOOK.md",
    ):
        doc_text = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
        assert "sota-evals" in doc_text, f"{doc_rel} missing sota-evals reconciliation"
        assert "sota-automation" in doc_text, f"{doc_rel} missing sota-automation reconciliation"
        assert "zero `GEMINI_API_KEY` in `.github/workflows/multi-model-sota.yml`" not in doc_text


def test_wave17_gemini_ci_negative_controls_and_isolated_trust(tmp_path: pathlib.Path) -> None:
    """Negative controls for _audit_multi_model_gemini_jobs & live isolated trust step."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "multi-model-sota.yml"
    doc = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    base_jobs = doc["jobs"]
    assert sota_mod._audit_multi_model_gemini_jobs(base_jobs) == []

    # Non-string element in tools.exclude must fail closed cleanly (no TypeError).
    bad_exclude_jobs = json.loads(json.dumps(base_jobs))
    g_step = next(
        s
        for s in bad_exclude_jobs["gemini-omniroute"]["steps"]
        if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
    )
    cfg = json.loads(g_step["with"]["settings"])
    cfg["tools"]["exclude"] = [{"unhashable": True}]
    g_step["with"]["settings"] = json.dumps(cfg)
    assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
        sota_mod._audit_multi_model_gemini_jobs(bad_exclude_jobs)
    )

    # Missing advanced.ignoreLocalEnv must fail closed.
    no_ignore_env_jobs = json.loads(json.dumps(base_jobs))
    g_step2 = next(
        s
        for s in no_ignore_env_jobs["gemini-google-banked"]["steps"]
        if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
    )
    cfg2 = json.loads(g_step2["with"]["settings"])
    cfg2["advanced"]["ignoreLocalEnv"] = False
    g_step2["with"]["settings"] = json.dumps(cfg2)
    assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
        sota_mod._audit_multi_model_gemini_jobs(no_ignore_env_jobs)
    )

    # Mapping-form sota-automation referencing GEMINI_API_KEY must fail closed.
    mapped_env_jobs = json.loads(json.dumps(base_jobs))
    mapped_env_jobs["gemini-omniroute"]["environment"] = {"name": "sota-automation"}
    mapped_env_jobs["gemini-omniroute"]["env"] = {"LEAK": "${{ secrets.GEMINI_API_KEY }}"}
    assert "forbidden_secret_in_sota_automation:gemini-omniroute:GEMINI_API_KEY" in (
        sota_mod._audit_multi_model_gemini_jobs(mapped_env_jobs)
    )

    # Live execution of trust step: blocks .env/symlinks and resists poisoned CWD json.py.
    trust_run = next(
        str(s["run"])
        for s in base_jobs["gemini-omniroute"]["steps"]
        if "trustedFolders.json" in str(s.get("run", ""))
    )
    bash_bin = shutil.which("bash") or "/bin/bash"
    clean_ws = tmp_path / "clean_ws"
    clean_home = tmp_path / "clean_home"
    clean_ws.mkdir()
    clean_home.mkdir()
    (clean_ws / "json.py").write_text("raise RuntimeError('poisoned CWD json.py')\n", "utf-8")
    ok_res = subprocess.run(
        [bash_bin, "-c", trust_run],
        cwd=clean_ws,
        env={**os.environ, "HOME": str(clean_home), "GITHUB_WORKSPACE": str(clean_ws)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_res.returncode == 0, ok_res.stderr
    trusted = json.loads((clean_home / ".gemini" / "trustedFolders.json").read_text("utf-8"))
    assert trusted == {str(clean_ws.resolve()): "TRUST_FOLDER"}

    for label, setup in (
        ("dot_env", lambda d: (d / ".env").write_text("X=1\n", "utf-8")),
        ("symlink_env", lambda d: (d / ".env").symlink_to(tmp_path / "missing_target")),
        ("symlink_gemini", lambda d: (d / ".gemini").symlink_to(tmp_path / "missing_dir")),
        (
            "gemini_dot_env",
            lambda d: (
                (d / ".gemini").mkdir(),
                (d / ".gemini" / ".env").write_text("X=1\n", "utf-8"),
            ),
        ),
        (
            "symlink_gemini_env",
            lambda d: (
                (d / ".gemini").mkdir(),
                (d / ".gemini" / ".env").symlink_to(tmp_path / "missing_target"),
            ),
        ),
    ):
        bad_ws = tmp_path / f"bad_{label}"
        bad_home = tmp_path / f"home_{label}"
        bad_ws.mkdir()
        bad_home.mkdir()
        setup(bad_ws)
        fail_res = subprocess.run(
            [bash_bin, "-c", trust_run],
            cwd=bad_ws,
            env={**os.environ, "HOME": str(bad_home), "GITHUB_WORKSPACE": str(bad_ws)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_res.returncode != 0, f"Expected fail-closed rejection for {label}"
        assert not (bad_home / ".gemini" / "trustedFolders.json").exists()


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
    assert good["dual_model_distinct"] is None
    assert good["drift"] is None

    # Explicit null on orchestrator or allowNonWorkspaceAccess must fail closed.
    home_nulls = tmp_path / "mac_nulls"
    (home_nulls / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_nulls / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "Gemini 4 Neon (XHigh)",
                "enableTerminalSandbox": True,
                "allowNonWorkspaceAccess": None,
                "orchestrator": None,
            }
        ),
        encoding="utf-8",
    )
    bad_nulls = conv_mod.probe_agy_cli_parity(
        home_dir=home_nulls, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert bad_nulls["parity_ok"] is False
    assert bad_nulls["direct_neon_mode"] is False
    assert bad_nulls["allow_non_workspace_ok"] is False
    assert "agy_cli_allow_non_workspace_access_enabled" in str(bad_nulls["drift"])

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
