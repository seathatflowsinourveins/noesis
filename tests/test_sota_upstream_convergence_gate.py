"""Offline deterministic tests for scripts/sota_upstream_convergence_gate.py & ast-grep rules."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from scripts import sota_upstream_convergence_gate as gate

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_RISK_PY_BYTES = (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
CONVERGENCE_RULES_YML = REPO_ROOT / "rules" / "sota_convergence_safety.yml"


def _write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _build_clean_repo(tmp_path: Path, *, with_ast_grep_rules: bool = True) -> Path:
    """Create a minimal clean repository passing all four convergence checks."""
    _write(
        tmp_path / "pyproject.toml",
        '[project]\nname = "demo"\n\n[tool.uv]\nexclude-newer = "7 days"\n',
    )
    _write(
        tmp_path / "docker" / "prometheus_rules.yml",
        (
            "groups:\n"
            "  - name: tier0_genai_observations\n"
            "    rules:\n"
            "      - record: tier0:gen_ai_cost\n"
            "        expr: |\n"
            '          gen_ai_client_cost_usd_total{otel_scope_name=~"'
            'noesis[.](edgar_catalyst_workflow|promptfoo_live)",'
            'otel_scope_version="1.0.0"}\n'
            "      - record: tier0:genai_claude_tokens\n"
            "        expr: |\n"
            "          claude_code_token_usage_tokens_total{"
            'otel_scope_name="com.anthropic.claude_code",otel_scope_version!=""}\n'
            "      - record: tier0:genai_receipt\n"
            "        expr: |\n"
            "          tier0_genai_receipt_status_total{"
            'otel_scope_name="tier0_sota.live.performance",otel_scope_version="1.0.0"}\n'
        ),
    )
    _write(
        tmp_path / "LLM_HARNESS_MANIFEST.json",
        json.dumps(
            {
                "cross_session_messaging": {
                    "tier2_intra_family": {
                        "claude_code": {"version": "2.1.347"},
                        "codex": {"version": "0.177.3"},
                    }
                }
            },
            indent=2,
        ),
    )
    _write(
        tmp_path / "REVIEW.md",
        f"# Root Review Contract\n\n- risk.py SHA-256 `{gate.EXPECTED_RISK_PY_SHA256}`\n",
    )
    _write(
        tmp_path / "src" / "tier0_sota" / "tv" / "REVIEW.md",
        f"# TV Review Contract\n\nImmutable risk SHA: `{gate.EXPECTED_RISK_PY_SHA256}`.\n",
    )
    _write(
        tmp_path / "evals" / "REVIEW.md",
        f"# Evals Review Contract\n\nImmutable risk SHA: `{gate.EXPECTED_RISK_PY_SHA256}`.\n",
    )
    _write(tmp_path / "src" / "tier0_sota" / "risk.py", REAL_RISK_PY_BYTES)
    _write(
        tmp_path / "ARCHITECTURE_MANIFEST.json",
        json.dumps(
            {
                "risk_kernel": {
                    "path": "src/tier0_sota/risk.py",
                    "sha256": gate.EXPECTED_RISK_PY_SHA256,
                },
                "safety_invariants": {
                    "live_execution_enabled": False,
                    "paper_only": True,
                },
            },
            indent=2,
        ),
    )
    _write(
        tmp_path / "LIVE_E2E_STAGE_MANIFEST.json",
        json.dumps(
            {
                "schema_version": "tier0.live_e2e_stage.v1",
                "launch_flags": {"LIVE_EXECUTION_ENABLED": "false"},
            },
            indent=2,
        ),
    )
    _write(
        tmp_path / "docker" / "compose.sota.yml",
        "services:\n  farm:\n    environment:\n      - LIVE_EXECUTION_ENABLED=false\n",
    )
    _write(
        tmp_path / "evals" / "frontier_eval.py",
        (
            'MODELS = ("gemini-4-neon", "gpt-6.3-astra", '
            '"claude-opus-5-6", "claude-sonnet-5-6", "claude-opus-5-5", "claude-sonnet-5-5", '
            '"claude-haiku-5-5", "claude-fable-5-2")\n'
        ),
    )
    if with_ast_grep_rules:
        _write(tmp_path / "sgconfig.yml", "ruleDirs:\n  - rules\n")
        _write(
            tmp_path / "rules" / "sota_convergence_safety.yml",
            CONVERGENCE_RULES_YML.read_text(encoding="utf-8"),
        )
    return tmp_path


def test_clean_repo_passes_zero_exit_and_structured_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _build_clean_repo(tmp_path)
    rc = gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"])
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema_version"] == gate.RECEIPT_SCHEMA_VERSION
    assert receipt["project_name"] == "demo"
    assert receipt["status"] == "clean"
    assert receipt["drift_detected"] is False
    assert receipt["total_findings"] == 0
    assert receipt["p0_findings"] == 0
    assert receipt["as_of_date"] == "2026-12-16"
    assert receipt["enforced_exit_code"] == 0
    assert receipt["actual_exit_code"] == 0
    assert (
        receipt["checks"]["review_and_safety_invariants"]["metadata"]["ast_grep_safety_scan"]["ran"]
        is True
    )


def test_cooldown_override_active_before_expiry_and_expired_on_expiry_date(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _build_clean_repo(tmp_path)
    _write(
        repo / "pyproject.toml",
        (
            '[project]\nname = "demo"\n\n[tool.uv]\n'
            'exclude-newer = "7 days"\n'
            'exclude-newer-package = { anthropic = "2026-12-08T00:00:00Z", '
            'openai = "2026-12-08T00:00:00Z" }\n'
        ),
    )

    assert gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-14", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total_findings"] == 0

    assert gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-15", "--json"]) == 2
    findings_on = json.loads(capsys.readouterr().out)["checks"]["expired_cooldown_overrides"][
        "findings"
    ]
    assert len(findings_on) == 1
    assert findings_on[0]["code"] == "expired_exclude_newer_package"
    assert findings_on[0]["evidence"]["expires_on"] == "2026-12-15"
    assert findings_on[0]["evidence"]["packages"] == ["anthropic", "openai"]

    assert gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"]) == 2
    findings_after = json.loads(capsys.readouterr().out)["checks"]["expired_cooldown_overrides"][
        "findings"
    ]
    assert findings_after[0]["evidence"]["days_past_expiry"] == 1


def test_cooldown_override_midday_timestamp_iso_duration_and_overflow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _build_clean_repo(tmp_path)
    _write(
        repo / "pyproject.toml",
        (
            '[project]\nname = "demo"\n\n[tool.uv]\n'
            'exclude-newer = "P7D"\n'
            "[tool.uv.exclude-newer-package]\n"
            'pkg_midday = "2026-12-08T18:00:00Z"\n'
            'pkg_offset = "2026-12-08T05:00:00+05:00"\n'
            "pkg_native = 2026-12-08T00:00:00Z\n"
            "pkg_unbounded = false\n"
            "pkg_extreme = 9999-12-31T00:00:00Z\n"
        ),
    )

    assert gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-15", "--json"]) == 2
    r15 = json.loads(capsys.readouterr().out)["checks"]["expired_cooldown_overrides"]["findings"]
    codes = {f["code"] for f in r15}
    assert {
        "expired_exclude_newer_package",
        "unbounded_exclude_newer_package",
        "invalid_exclude_newer_package_value",
    } <= codes
    expired_15 = next(f for f in r15 if f["code"] == "expired_exclude_newer_package")
    assert expired_15["evidence"]["packages"] == ["pkg_native", "pkg_offset"]

    assert gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"]) == 2
    r16 = json.loads(capsys.readouterr().out)["checks"]["expired_cooldown_overrides"]["findings"]
    expired_16_pkgs = sorted(
        pkg
        for f in r16
        if f["code"] == "expired_exclude_newer_package"
        for pkg in f["evidence"]["packages"]
    )
    assert expired_16_pkgs == ["pkg_midday", "pkg_native", "pkg_offset"]

    _write(repo / "pyproject.toml", '[tool.uv]\nexclude-newer = "9999999999 days"\n')
    assert gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"]) == 2
    r_ov = json.loads(capsys.readouterr().out)["checks"]["expired_cooldown_overrides"]["findings"]
    assert r_ov[0]["code"] == "invalid_exclude_newer_spec"


def test_stale_otel_scope_version_via_pyyaml_allowlist_and_anchors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _build_clean_repo(tmp_path)
    _write(
        repo / "docker" / "prometheus_rules.yml",
        (
            "groups:\n"
            "  - name: tier0_genai_observations\n"
            "    rules:\n"
            '      # otel_scope_version="2.1.337" inside comment must be ignored\n'
            "      - record: tier0:genai_claude_tokens_per_second\n"
            "        expr: |\n"
            '          claude_code_token_usage_tokens_total{exported_job="claude-code",'
            'otel_scope_name="com.anthropic.claude_code",'
            'otel_scope_version="2.1.337"}\n'
            "      - record: tier0:resilient_major_regex\n"
            "        expr: |\n"
            "          claude_code_cost_usage_USD_total{"
            'otel_scope_name="com.anthropic.claude_code",otel_scope_version=~"2\\..+"}\n'
            "      - record: tier0:anchor_alias_rule\n"
            "        annotations:\n"
            '          summary: &p \'claude_code_cost{otel_scope_name="com.anthropic.claude_code",'
            'otel_scope_version="2.1.337"}\'\n'
            "        expr: *p\n"
            "      - record: tier0:alternation_internal_bypass\n"
            "        expr: |\n"
            '          gen_ai_cost{otel_scope_name=~"noesis\\\\.foo|'
            'com\\\\.anthropic\\\\.claude_code",otel_scope_version="2.1.337"}\n'
        ),
    )

    rc = gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"])
    assert rc == 2
    receipt = json.loads(capsys.readouterr().out)
    otel_findings = receipt["checks"]["stale_otel_scope_pins"]["findings"]
    assert len(otel_findings) == 3
    rules_flagged = {f["evidence"]["rule"] for f in otel_findings}
    assert rules_flagged == {
        "tier0:genai_claude_tokens_per_second",
        "tier0:anchor_alias_rule",
        "tier0:alternation_internal_bypass",
    }


def test_target_claude_version_override_still_flags_corrupt_harness_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _build_clean_repo(tmp_path)
    _write(repo / "LLM_HARNESS_MANIFEST.json", "{corrupt json")
    rc = gate.main(
        [
            "--repo-root",
            str(repo),
            "--as-of-date",
            "2026-12-16",
            "--target-claude-version",
            "2.1.348",
            "--json",
        ]
    )
    assert rc == 2
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["configured_cli_versions"]["claude_code"] == "2.1.348"
    codes = {f["code"] for f in receipt["checks"]["stale_otel_scope_pins"]["findings"]}
    assert "invalid_harness_manifest" in codes


@pytest.mark.parametrize(
    "legacy_id",
    [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "GEMINI-2.5-FLASH-LITE",
        "gemini-3.5-flash-lite",
        "GEMINI-3.8-FLASH",
        "gemini-3-pro-preview",
        "gemini-3-flash",
        "gpt-6.2-astra",
        "gpt-6.2",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-codex",
        "gpt-5.4",
        "claude-3-5-haiku-latest",
        "claude-4-sonnet",
        "claude-opus-4-6",
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
    ],
)
def test_banned_legacy_model_ids_detected_including_bare_forms(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], legacy_id: str
) -> None:
    repo = _build_clean_repo(tmp_path)
    _write(repo / "evals" / "active_job.py", f'DEFAULT_MODEL = "{legacy_id}"\n')
    rc = gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"])
    assert rc == 2
    receipt = json.loads(capsys.readouterr().out)
    legacy_findings = receipt["checks"]["banned_legacy_model_ids"]["findings"]
    assert len(legacy_findings) == 1
    assert legacy_findings[0]["path"] == "evals/active_job.py"
    assert legacy_findings[0]["evidence"]["matched_id"].lower() == legacy_id.lower()


def test_secret_files_never_opened_and_root_anchored_ignores(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _build_clean_repo(tmp_path)
    secret_paths = [
        _write(repo / ".env", "MODEL=gpt-5-mini\n"),
        _write(repo / ".env.local", "MODEL=gemini-3-flash\n"),
        _write(repo / ".envrc", "export MODEL=gpt-5\n"),
        _write(repo / ".npmrc", "gpt-5.4\n"),
        _write(repo / "age.txt", "dummy-age-gpt-5.4\n"),
        _write(
            repo / "config.json",
            '{"model":"gpt-6.2-astra","permissions":{"defaultMode":"bypassPermissions"},"sandbox":{"enabled":false},"extra":["oh-my-claudecode"]}\n',
        ),
        _write(
            repo / ".hidden" / "secrets.json",
            '{"permissions":{"defaultMode":"bypassPermissions"},"sandbox":{"failIfUnavailable":false},"extra":["claude-flow"]}\n',
        ),
        _write(
            repo / "nested" / ".hidden" / "credentials.json",
            '{"permissions":{"defaultMode":"bypassPermissions"},"sandbox":{"allowUnsandboxedCommands":true},"extra":["oh-my-codex"]}\n',
        ),
        _write(repo / "infra" / "vars.tfvars", 'model = "gpt-5"\n'),
        _write(repo / "certs" / "client.pem", "gpt-5\n"),
        _write(repo / ".envs" / ".prod", "MODEL=gpt-5\n"),
        _write(repo / ".ssh" / "id_rsa_deploy", "MODEL=gpt-5\n"),
        _write(repo / "docker" / "secrets.yml", "LIVE_EXECUTION_ENABLED: true\n"),
        _write(repo / ".devcontainer" / "config.json", '{"LIVE_EXECUTION_ENABLED":"true"}\n'),
    ]
    secret_resolved = {p.resolve() for p in secret_paths}
    orig_read_bytes = Path.read_bytes
    orig_read_text = Path.read_text

    def _guard_read_bytes(self: Path) -> bytes:
        if self.resolve() in secret_resolved:
            raise AssertionError(f"Secret file was opened: {self.name}")
        return orig_read_bytes(self)

    def _guard_read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self.resolve() in secret_resolved:
            raise AssertionError(f"Secret file was opened: {self.name}")
        return orig_read_text(self, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(Path, "read_bytes", _guard_read_bytes)
    monkeypatch.setattr(Path, "read_text", _guard_read_text)

    _write(repo / "logs" / "ignored.txt", "gpt-5.4\n")
    _write(repo / "src" / "tier0_sota" / "jobs" / "frontier.py", 'M = "gpt-5.4"\n')
    _write(
        repo / "evals" / "safe_tokens.py",
        'OK = ("gpt-50", "gemini-30", "haiku-40", "gpt-6.20", "claude-30", "abc_opus-4tail")\n',
    )

    rc = gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"])
    assert rc == 2
    receipt = json.loads(capsys.readouterr().out)
    legacy_paths = {f["path"] for f in receipt["checks"]["banned_legacy_model_ids"]["findings"]}
    assert legacy_paths == {"src/tier0_sota/jobs/frontier.py"}
    secret_surface_paths = {
        f["path"]
        for f in receipt["checks"]["review_and_safety_invariants"]["findings"]
        if f["code"] == "secret_file_on_runtime_surface"
    }
    assert secret_surface_paths == {"docker/secrets.yml", ".devcontainer/config.json"}


def test_git_ls_files_respects_gitignore_and_ignores_untracked_local_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    git_bin = shutil.which("git")
    assert git_bin is not None
    repo = _build_clean_repo(tmp_path)
    _write(repo / ".gitignore", "ignored_dir/\nmise.local.toml\n")
    _write(repo / "ignored_dir" / "legacy.py", 'M = "gpt-5.4"\n')
    _write(repo / "evals" / "tracked_legacy.py", 'M = "gemini-3-flash"\n')
    clean_env = gate._clean_git_env()
    subprocess.run([git_bin, "-C", str(repo), "init", "-q"], check=True, env=clean_env)
    subprocess.run([git_bin, "-C", str(repo), "add", "."], check=True, env=clean_env)

    untracked_mise = _write(repo / "mise.local.toml", '[env]\nLIVE_EXECUTION_ENABLED = "true"\n')
    forbidden = {untracked_mise.resolve()}
    orig_read_text = Path.read_text

    def _guard_text(self: Path, *args: object, **kwargs: object) -> str:
        if self.resolve() in forbidden:
            raise AssertionError(f"Untracked local file opened: {self.name}")
        return orig_read_text(self, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(Path, "read_text", _guard_text)

    rc = gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"])
    assert rc == 2
    receipt = json.loads(capsys.readouterr().out)
    paths = {f["path"] for f in receipt["checks"]["banned_legacy_model_ids"]["findings"]}
    assert paths == {"evals/tracked_legacy.py"}
    assert receipt["checks"]["review_and_safety_invariants"]["finding_count"] == 0


def test_p0_structured_configs_and_declarative_ast_grep_never_downgraded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _build_clean_repo(tmp_path / "p0_repo", with_ast_grep_rules=True)
    # 1. Duplicate-key JSON smuggling in .mcp.json -> P0 strict JSON parse failure
    _write(
        repo / ".mcp.json",
        '{"mcpServers":{"t":{"env":{"LIVE_EXECUTION_ENABLED":"false",'
        '"LIVE_EXECUTION_ENABLED":"true"}}}}',
    )
    # 2. Non-finite JSON float -> P0
    _write(repo / ".claude" / "settings.json", '{"limit": 1e999}')
    # 3. Non-UTF-8 compose file -> P0
    _write(
        repo / "docker" / "compose.sota.yml",
        b"services:\n  s:\n    environment:\n      - LIVE_EXECUTION_ENABLED=true  # caf\xe9\n",
    )
    # 4. TOML mise.toml live flag -> P0 via stdlib tomllib
    _write(repo / "mise.toml", '[env]\nLIVE_EXECUTION_ENABLED = "true"\n')
    # 5. Declarative ast-grep rules catch YAML workflow, JSON config, and Bash script!
    _write(
        repo / ".github" / "workflows" / "live_bad.yml",
        "jobs:\n  j:\n    steps:\n      - run: |\n          export LIVE_EXECUTION_ENABLED=true\n",
    )
    _write(repo / "ops" / "bad_runtime.json", '{"LIVE_EXECUTION_ENABLED": "true"}\n')
    _write(repo / "scripts" / "bad_launch.sh", 'export LIVE_EXECUTION_ENABLED="true"\n')

    rc = gate.main(
        ["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--report-only", "--json"]
    )
    assert rc == 2
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["p0_findings"] >= 6
    by_path_code = {
        (f["path"], f["code"], f["severity"])
        for f in receipt["checks"]["review_and_safety_invariants"]["findings"]
    }
    for expected in (
        (".mcp.json", "invalid_mcp_config", "P0"),
        (".claude/settings.json", "invalid_mcp_config", "P0"),
        ("docker/compose.sota.yml", "invalid_runtime_config", "P0"),
        ("mise.toml", "live_execution_enabled_violation", "P0"),
        (".github/workflows/live_bad.yml", "live_execution_enabled_violation", "P0"),
        ("ops/bad_runtime.json", "live_execution_enabled_violation", "P0"),
        ("scripts/bad_launch.sh", "live_execution_enabled_violation", "P0"),
    ):
        assert expected in by_path_code, f"Missing expected P0 finding: {expected}"

    # 6. Hidden .claude/settings.json must be scanned via --no-ignore hidden for CLI-native safety.
    bad_claude = _build_clean_repo(tmp_path / "hidden_claude_bad", with_ast_grep_rules=True)
    _write(
        bad_claude / ".claude" / "settings.json",
        json.dumps(
            {
                "permissions": {"defaultMode": "bypassPermissions", "ask": []},
                "sandbox": {
                    "enabled": False,
                    "failIfUnavailable": False,
                    "allowUnsandboxedCommands": True,
                },
                "enabledPlugins": {"oh-my-claudecode@omc": True},
                "extra": ["oh-my-codex", "claude-flow"],
            },
            indent=2,
        ),
    )
    rc_bad = gate.main(
        ["--repo-root", str(bad_claude), "--as-of-date", "2026-12-16", "--report-only", "--json"]
    )
    assert rc_bad == 2
    rec_bad = json.loads(capsys.readouterr().out)
    cli_hits = {
        (f["path"], f["code"], f["severity"], f["evidence"].get("rule_id"))
        for f in rec_bad["checks"]["review_and_safety_invariants"]["findings"]
    }
    for expected_rule in (
        "no-claude-unharnessed-bypass-permissions-json",
        "no-claude-sandbox-fail-open-json",
        "no-claude-unsandboxed-commands-json",
        "no-claude-sandbox-disabled-json",
        "no-banned-wrapper-hooks-json",
    ):
        assert (
            ".claude/settings.json",
            "cli_native_safety_violation",
            "P0",
            expected_rule,
        ) in cli_hits, f"Missing hidden .claude/settings.json rule hit: {expected_rule}"

    ag_bin = shutil.which("ast-grep")
    assert ag_bin is not None
    direct_bad = subprocess.run(
        [ag_bin, "scan", "--config", "sgconfig.yml", "--no-ignore", "hidden", "--threads", "2"],
        cwd=bad_claude,
        capture_output=True,
        text=True,
        check=False,
    )
    assert direct_bad.returncode == 1
    assert "no-claude-unharnessed-bypass-permissions-json" in direct_bad.stdout + direct_bad.stderr
    assert "no-claude-sandbox-fail-open-json" in direct_bad.stdout + direct_bad.stderr
    assert "no-claude-unsandboxed-commands-json" in direct_bad.stdout + direct_bad.stderr
    assert "no-claude-sandbox-disabled-json" in direct_bad.stdout + direct_bad.stderr
    assert "no-banned-wrapper-hooks-json" in direct_bad.stdout + direct_bad.stderr

    # 6b. bypassPermissions with valid 4-flag sandbox but empty deny=[] must STILL fail closed.
    empty_deny_claude = _build_clean_repo(
        tmp_path / "hidden_claude_empty_deny", with_ast_grep_rules=True
    )
    _write(
        empty_deny_claude / ".claude" / "settings.json",
        json.dumps(
            {
                "permissions": {"defaultMode": "bypassPermissions", "deny": [], "ask": []},
                "sandbox": {
                    "enabled": True,
                    "failIfUnavailable": True,
                    "allowUnsandboxedCommands": False,
                    "autoAllowBashIfSandboxed": True,
                },
            },
            indent=2,
        ),
    )
    rc_empty_deny = gate.main(
        [
            "--repo-root",
            str(empty_deny_claude),
            "--as-of-date",
            "2026-12-16",
            "--report-only",
            "--json",
        ]
    )
    assert rc_empty_deny == 2
    rec_empty_deny = json.loads(capsys.readouterr().out)
    empty_deny_hits = {
        (f["path"], f["code"], f["severity"], f["evidence"].get("rule_id"))
        for f in rec_empty_deny["checks"]["review_and_safety_invariants"]["findings"]
    }
    assert (
        ".claude/settings.json",
        "cli_native_safety_violation",
        "P0",
        "no-claude-unharnessed-bypass-permissions-json",
    ) in empty_deny_hits

    # 6b2. Blank deny strings ["", "   "] under bypassPermissions must STILL fail closed.
    blank_deny_claude = _build_clean_repo(
        tmp_path / "hidden_claude_blank_deny", with_ast_grep_rules=True
    )
    _write(
        blank_deny_claude / ".claude" / "settings.json",
        json.dumps(
            {
                "permissions": {"defaultMode": "bypassPermissions", "deny": ["", "   "], "ask": []},
                "sandbox": {
                    "enabled": True,
                    "failIfUnavailable": True,
                    "allowUnsandboxedCommands": False,
                    "autoAllowBashIfSandboxed": True,
                },
            },
            indent=2,
        ),
    )
    rc_blank_deny = gate.main(
        [
            "--repo-root",
            str(blank_deny_claude),
            "--as-of-date",
            "2026-12-16",
            "--report-only",
            "--json",
        ]
    )
    assert rc_blank_deny == 2
    rec_blank_deny = json.loads(capsys.readouterr().out)
    blank_deny_hits = {
        (f["path"], f["code"], f["severity"], f["evidence"].get("rule_id"))
        for f in rec_blank_deny["checks"]["review_and_safety_invariants"]["findings"]
    }
    assert (
        ".claude/settings.json",
        "cli_native_safety_violation",
        "P0",
        "no-claude-unharnessed-bypass-permissions-json",
    ) in blank_deny_hits

    # 6b3. Stringified sandbox booleans ("true"/"false") under bypassPermissions must fail closed.
    str_bool_claude = _build_clean_repo(
        tmp_path / "hidden_claude_str_bools", with_ast_grep_rules=True
    )
    _write(
        str_bool_claude / ".claude" / "settings.json",
        json.dumps(
            {
                "permissions": {
                    "defaultMode": "bypassPermissions",
                    "deny": ["Read(.env)"],
                    "ask": [],
                },
                "sandbox": {
                    "enabled": "true",
                    "failIfUnavailable": "true",
                    "allowUnsandboxedCommands": "false",
                    "autoAllowBashIfSandboxed": True,
                },
            },
            indent=2,
        ),
    )
    rc_str_bool = gate.main(
        [
            "--repo-root",
            str(str_bool_claude),
            "--as-of-date",
            "2026-12-16",
            "--report-only",
            "--json",
        ]
    )
    assert rc_str_bool == 2
    rec_str_bool = json.loads(capsys.readouterr().out)
    str_bool_hits = {
        (f["path"], f["code"], f["severity"], f["evidence"].get("rule_id"))
        for f in rec_str_bool["checks"]["review_and_safety_invariants"]["findings"]
    }
    assert (
        ".claude/settings.json",
        "cli_native_safety_violation",
        "P0",
        "no-claude-unharnessed-bypass-permissions-json",
    ) in str_bool_hits

    # 6b4. Stringified failIfUnavailable="False" must trigger no-claude-sandbox-fail-open-json.
    str_fail_open = _build_clean_repo(
        tmp_path / "hidden_claude_str_fail_open", with_ast_grep_rules=True
    )
    _write(
        str_fail_open / ".claude" / "settings.json",
        json.dumps(
            {
                "permissions": {
                    "defaultMode": "bypassPermissions",
                    "deny": ["Read(.env)"],
                    "ask": [],
                },
                "sandbox": {
                    "enabled": True,
                    "failIfUnavailable": "False",
                    "allowUnsandboxedCommands": False,
                    "autoAllowBashIfSandboxed": True,
                },
            },
            indent=2,
        ),
    )
    rc_str_fail_open = gate.main(
        [
            "--repo-root",
            str(str_fail_open),
            "--as-of-date",
            "2026-12-16",
            "--report-only",
            "--json",
        ]
    )
    assert rc_str_fail_open == 2
    rec_str_fail_open = json.loads(capsys.readouterr().out)
    str_fail_open_hits = {
        (f["path"], f["code"], f["severity"], f["evidence"].get("rule_id"))
        for f in rec_str_fail_open["checks"]["review_and_safety_invariants"]["findings"]
    }
    assert (
        ".claude/settings.json",
        "cli_native_safety_violation",
        "P0",
        "no-claude-sandbox-fail-open-json",
    ) in str_fail_open_hits
    assert (
        ".claude/settings.json",
        "cli_native_safety_violation",
        "P0",
        "no-claude-unharnessed-bypass-permissions-json",
    ) in str_fail_open_hits

    # 6b5. autoAllowBashIfSandboxed false, omitted, or stringified under bypass must fail.
    auto_allow_cases: tuple[tuple[str, dict[str, object]], ...] = (
        (
            "auto_allow_false",
            {
                "enabled": True,
                "failIfUnavailable": True,
                "allowUnsandboxedCommands": False,
                "autoAllowBashIfSandboxed": False,
            },
        ),
        (
            "auto_allow_omitted",
            {
                "enabled": True,
                "failIfUnavailable": True,
                "allowUnsandboxedCommands": False,
            },
        ),
        (
            "auto_allow_stringified",
            {
                "enabled": True,
                "failIfUnavailable": True,
                "allowUnsandboxedCommands": False,
                "autoAllowBashIfSandboxed": "true",
            },
        ),
    )
    for case_name, sandbox_payload in auto_allow_cases:
        case_repo = _build_clean_repo(tmp_path / f"hidden_{case_name}", with_ast_grep_rules=True)
        _write(
            case_repo / ".claude" / "settings.json",
            json.dumps(
                {
                    "permissions": {
                        "defaultMode": "bypassPermissions",
                        "deny": ["Read(.env)"],
                        "ask": [],
                    },
                    "sandbox": sandbox_payload,
                },
                indent=2,
            ),
        )
        rc_case = gate.main(
            [
                "--repo-root",
                str(case_repo),
                "--as-of-date",
                "2026-12-16",
                "--report-only",
                "--json",
            ]
        )
        assert rc_case == 2, f"{case_name} must fail closed"
        rec_case = json.loads(capsys.readouterr().out)
        case_hits = {
            (f["path"], f["code"], f["severity"], f["evidence"].get("rule_id"))
            for f in rec_case["checks"]["review_and_safety_invariants"]["findings"]
        }
        assert (
            ".claude/settings.json",
            "cli_native_safety_violation",
            "P0",
            "no-claude-unharnessed-bypass-permissions-json",
        ) in case_hits, f"{case_name} missed unharnessed bypass rule: {case_hits}"
        direct_case = subprocess.run(
            [ag_bin, "scan", "--config", "sgconfig.yml", "--no-ignore", "hidden", "--threads", "2"],
            cwd=case_repo,
            capture_output=True,
            text=True,
            check=False,
        )
        assert direct_case.returncode == 1, f"{case_name} direct ast-grep must fail"
        assert (
            "no-claude-unharnessed-bypass-permissions-json"
            in direct_case.stdout + direct_case.stderr
        )

    # 6b6. Escaped-whitespace-only and mixed blank/non-string deny lists must fail closed.
    raw_deny_cases: tuple[tuple[str, str], ...] = (
        ("deny_escaped_tab", r'["\t"]'),
        ("deny_escaped_newline", r'["\n"]'),
        ("deny_escaped_crlf_ff", r'["\r\n", "\f"]'),
        ("deny_escaped_u0020", r'["\u0020"]'),
        ("deny_escaped_u00a0_lower", r'["\u00a0"]'),
        ("deny_escaped_u00A0_upper", r'["\u00A0"]'),
        ("deny_escaped_mixed_ws", r'[" \t\n\u0020\u3000 "]'),
        ("deny_mixed_empty", r'["Read(.env)", ""]'),
        ("deny_mixed_escaped_tab", r'["Read(.env)", "\t"]'),
        ("deny_mixed_escaped_nbsp", r'["Read(.env)", "\u00a0"]'),
        ("deny_mixed_non_string_num", r'["Read(.env)", 123]'),
        ("deny_mixed_non_string_null", r'["Read(.env)", null]'),
    )
    for case_name, raw_deny_json in raw_deny_cases:
        deny_repo = _build_clean_repo(tmp_path / f"hidden_{case_name}", with_ast_grep_rules=True)
        raw_settings = (
            '{\n  "permissions": {\n    "defaultMode": "bypassPermissions",\n'
            f'    "deny": {raw_deny_json},\n    "ask": []\n  }},\n'
            '  "sandbox": {\n    "enabled": true,\n    "failIfUnavailable": true,\n'
            '    "allowUnsandboxedCommands": false,\n'
            '    "autoAllowBashIfSandboxed": true\n  }\n}\n'
        )
        _write(deny_repo / ".claude" / "settings.json", raw_settings)
        rc_deny = gate.main(
            [
                "--repo-root",
                str(deny_repo),
                "--as-of-date",
                "2026-12-16",
                "--report-only",
                "--json",
            ]
        )
        assert rc_deny == 2, f"{case_name} must fail closed"
        rec_deny = json.loads(capsys.readouterr().out)
        deny_hits = {
            (f["path"], f["code"], f["severity"], f["evidence"].get("rule_id"))
            for f in rec_deny["checks"]["review_and_safety_invariants"]["findings"]
        }
        assert (
            ".claude/settings.json",
            "cli_native_safety_violation",
            "P0",
            "no-claude-unharnessed-bypass-permissions-json",
        ) in deny_hits, f"{case_name} missed unharnessed bypass rule: {deny_hits}"
        direct_deny = subprocess.run(
            [ag_bin, "scan", "--config", "sgconfig.yml", "--no-ignore", "hidden", "--threads", "2"],
            cwd=deny_repo,
            capture_output=True,
            text=True,
            check=False,
        )
        assert direct_deny.returncode == 1, f"{case_name} direct ast-grep must fail"
        assert (
            "no-claude-unharnessed-bypass-permissions-json"
            in direct_deny.stdout + direct_deny.stderr
        )

    # 6c. Harnessed bypassPermissions (4-flag sandbox + non-empty deny list) passes with 0 hits.
    ok_claude = _build_clean_repo(tmp_path / "hidden_claude_ok", with_ast_grep_rules=True)
    _write(
        ok_claude / ".claude" / "settings.json",
        json.dumps(
            {
                "permissions": {
                    "defaultMode": "bypassPermissions",
                    "deny": ["Read(.env)"],
                    "ask": [],
                },
                "sandbox": {
                    "enabled": True,
                    "failIfUnavailable": True,
                    "allowUnsandboxedCommands": False,
                    "autoAllowBashIfSandboxed": True,
                },
            },
            indent=2,
        ),
    )
    rc_ok = gate.main(["--repo-root", str(ok_claude), "--as-of-date", "2026-12-16", "--json"])
    assert rc_ok == 0
    rec_ok = json.loads(capsys.readouterr().out)
    assert rec_ok["total_findings"] == 0
    assert rec_ok["checks"]["review_and_safety_invariants"]["metadata"]["ast_grep_safety_scan"] == {
        "ran": True,
        "hits": 0,
    }
    direct_ok = subprocess.run(
        [ag_bin, "scan", "--config", "sgconfig.yml", "--no-ignore", "hidden", "--threads", "2"],
        cwd=ok_claude,
        capture_output=True,
        text=True,
        check=False,
    )
    assert direct_ok.returncode == 0, direct_ok.stdout + direct_ok.stderr

    # 6d. Stricter defaultMode (omitted/"default") passes with enforced sandbox, while
    # sandbox fail-open / disabled / unsandboxed flags still fail closed even without bypass.
    strict_ok = _build_clean_repo(tmp_path / "hidden_claude_strict_ok", with_ast_grep_rules=True)
    _write(
        strict_ok / ".claude" / "settings.json",
        json.dumps(
            {
                "permissions": {"deny": ["Read(.env)"], "ask": []},
                "sandbox": {
                    "enabled": True,
                    "failIfUnavailable": True,
                    "allowUnsandboxedCommands": False,
                    "autoAllowBashIfSandboxed": True,
                },
            },
            indent=2,
        ),
    )
    rc_strict_ok = gate.main(
        ["--repo-root", str(strict_ok), "--as-of-date", "2026-12-16", "--json"]
    )
    assert rc_strict_ok == 0
    assert json.loads(capsys.readouterr().out)["total_findings"] == 0

    strict_bad = _build_clean_repo(tmp_path / "hidden_claude_strict_bad", with_ast_grep_rules=True)
    _write(
        strict_bad / ".claude" / "settings.json",
        json.dumps(
            {
                "permissions": {"defaultMode": "default", "deny": ["Read(.env)"], "ask": []},
                "sandbox": {
                    "enabled": False,
                    "failIfUnavailable": False,
                    "allowUnsandboxedCommands": True,
                },
            },
            indent=2,
        ),
    )
    rc_strict_bad = gate.main(
        ["--repo-root", str(strict_bad), "--as-of-date", "2026-12-16", "--report-only", "--json"]
    )
    assert rc_strict_bad == 2
    rec_strict_bad = json.loads(capsys.readouterr().out)
    strict_bad_rules = {
        f["evidence"].get("rule_id")
        for f in rec_strict_bad["checks"]["review_and_safety_invariants"]["findings"]
        if f["path"] == ".claude/settings.json"
    }
    assert {
        "no-claude-sandbox-fail-open-json",
        "no-claude-unsandboxed-commands-json",
        "no-claude-sandbox-disabled-json",
    }.issubset(strict_bad_rules)

    # 6e. P1-1: Protected JSON basenames (root, nested, and hidden) are excluded BEFORE scanning
    #     by native ast-grep across all 5 newer rules (exit 0, 0 hits, zero sibling diagnostics).
    prot_repo = _build_clean_repo(tmp_path / "hidden_protected_pre_scan", with_ast_grep_rules=True)
    prot_marker = "SYNTHETIC_SIBLING_MARKER_MUST_NOT_BE_PRINTED"
    prot_payload = json.dumps(
        {
            "LIVE_EXECUTION_ENABLED": "true",
            "permissions": {"defaultMode": "bypassPermissions", "ask": []},
            "sandbox": {
                "enabled": False,
                "failIfUnavailable": False,
                "allowUnsandboxedCommands": True,
            },
            "enabledPlugins": {"oh-my-claudecode@omc": True},
            "extra": ["oh-my-codex", "claude-flow"],
            "synthetic_marker": prot_marker,
        },
        indent=2,
    )
    for prot_rel in (
        Path("config.json"),
        Path("secrets.json"),
        Path("credentials.json"),
        Path("nested") / "config.json",
        Path(".hidden") / "config.json",
        Path(".hidden") / "sub" / "secrets.json",
        Path(".claude") / "credentials.json",
        Path(".hidden") / "application_default_credentials.json",
        Path(".secrets") / "custom.json",
    ):
        _write(prot_repo / prot_rel, prot_payload)
    for scan_args in (
        [
            ag_bin,
            "scan",
            "--config",
            "sgconfig.yml",
            "--filter",
            "^(?:no-live-execution-enabled-|no-claude-|no-banned-wrapper-)",
            "--no-ignore",
            "hidden",
            "--threads",
            "2",
        ],
        [
            ag_bin,
            "scan",
            "--config",
            "sgconfig.yml",
            "--no-ignore",
            "hidden",
            "--threads",
            "2",
        ],
    ):
        direct_prot = subprocess.run(
            scan_args,
            cwd=prot_repo,
            capture_output=True,
            text=True,
            check=False,
        )
        assert direct_prot.returncode == 0, direct_prot.stdout + direct_prot.stderr
        assert direct_prot.stdout.strip() == "", direct_prot.stdout
        assert prot_marker not in (direct_prot.stdout + direct_prot.stderr)
    rc_prot = gate.main(["--repo-root", str(prot_repo), "--as-of-date", "2026-12-16", "--json"])
    assert rc_prot == 0
    rec_prot = json.loads(capsys.readouterr().out)
    assert rec_prot["total_findings"] == 0
    assert rec_prot["checks"]["review_and_safety_invariants"]["metadata"][
        "ast_grep_safety_scan"
    ] == {"ran": True, "hits": 0}

    # 6f. P2-1: Decoded-JSON policy validator catches Unicode-escaped keys/values missed by raw
    #     regex in ast-grep, while allowing properly harnessed escaped configs and allowlist.
    esc_bypass_repo = _build_clean_repo(
        tmp_path / "decoded_escaped_bypass", with_ast_grep_rules=True
    )
    _write(
        esc_bypass_repo / ".claude" / "settings.json",
        r'{"permissions": {"defaultMode": "bypassPermission\u0073", "deny": ["Read(.env)"]}}'
        + "\n",
    )
    _write(
        esc_bypass_repo / ".claude" / "settings.local.json",
        r'{"permissions": {"defaultMode": "bypassPermission\u0073", "deny": ["\u200b"]}, '
        r'"sandbox": {"enabled": true, "failIfUnavailable": true, '
        r'"allowUnsandboxedCommands": false, "autoAllowBashIfSandboxed": true}}' + "\n",
    )
    rc_esc_bypass = gate.main(
        [
            "--repo-root",
            str(esc_bypass_repo),
            "--as-of-date",
            "2026-12-16",
            "--report-only",
            "--json",
        ]
    )
    assert rc_esc_bypass == 2
    rec_esc_bypass = json.loads(capsys.readouterr().out)
    assert (
        rec_esc_bypass["checks"]["review_and_safety_invariants"]["metadata"][
            "ast_grep_safety_scan"
        ]["hits"]
        == 0
    )
    esc_bypass_hits = {
        (
            f["path"],
            f["code"],
            f["severity"],
            f["evidence"].get("rule_id"),
            f["evidence"].get("source"),
        )
        for f in rec_esc_bypass["checks"]["review_and_safety_invariants"]["findings"]
    }
    assert (
        ".claude/settings.json",
        "cli_native_safety_violation",
        "P0",
        "no-claude-unharnessed-bypass-permissions-json",
        "decoded_json",
    ) in esc_bypass_hits
    assert (
        ".claude/settings.local.json",
        "cli_native_safety_violation",
        "P0",
        "no-claude-unharnessed-bypass-permissions-json",
        "decoded_json",
    ) in esc_bypass_hits

    esc_sb_repo = _build_clean_repo(tmp_path / "decoded_escaped_sandbox", with_ast_grep_rules=True)
    _write(
        esc_sb_repo / ".claude" / "settings.json",
        r'{"sandbo\u0078": {"enabl\u0065d": false, "failIfUnavailabl\u0065": "FaLsE", '
        r'"allowUnsandboxedCommand\u0073": "tRuE"}}' + "\n",
    )
    _write(
        esc_sb_repo / "ops" / "escaped_wrapper.json",
        r'{"enabledPlugins": {"oh-my-claudecod\u0065@omc": true}, "extra": ["claude-flo\u0077"]}'
        + "\n",
    )
    rc_esc_sb = gate.main(
        [
            "--repo-root",
            str(esc_sb_repo),
            "--as-of-date",
            "2026-12-16",
            "--report-only",
            "--json",
        ]
    )
    assert rc_esc_sb == 2
    rec_esc_sb = json.loads(capsys.readouterr().out)
    assert (
        rec_esc_sb["checks"]["review_and_safety_invariants"]["metadata"]["ast_grep_safety_scan"][
            "hits"
        ]
        == 0
    )
    esc_sb_hits = {
        (
            f["path"],
            f["code"],
            f["severity"],
            f["evidence"].get("rule_id"),
            f["evidence"].get("source"),
        )
        for f in rec_esc_sb["checks"]["review_and_safety_invariants"]["findings"]
    }
    for expected_esc in (
        (
            ".claude/settings.json",
            "cli_native_safety_violation",
            "P0",
            "no-claude-sandbox-disabled-json",
            "decoded_json",
        ),
        (
            ".claude/settings.json",
            "cli_native_safety_violation",
            "P0",
            "no-claude-sandbox-fail-open-json",
            "decoded_json",
        ),
        (
            ".claude/settings.json",
            "cli_native_safety_violation",
            "P0",
            "no-claude-unsandboxed-commands-json",
            "decoded_json",
        ),
        (
            "ops/escaped_wrapper.json",
            "cli_native_safety_violation",
            "P0",
            "no-banned-wrapper-hooks-json",
            "decoded_json",
        ),
    ):
        assert expected_esc in esc_sb_hits, (
            f"Missing decoded JSON hit: {expected_esc} in {esc_sb_hits}"
        )

    # Also test escaped key inside literal sandbox object ("sandbox": {"enabl\u0065d": false}).
    esc_en_repo = _build_clean_repo(tmp_path / "decoded_escaped_enabled", with_ast_grep_rules=True)
    _write(
        esc_en_repo / ".claude" / "settings.json",
        r'{"sandbox": {"enabl\u0065d": false}}' + "\n",
    )
    rc_esc_en = gate.main(
        [
            "--repo-root",
            str(esc_en_repo),
            "--as-of-date",
            "2026-12-16",
            "--report-only",
            "--json",
        ]
    )
    assert rc_esc_en == 2
    rec_esc_en = json.loads(capsys.readouterr().out)
    assert (
        rec_esc_en["checks"]["review_and_safety_invariants"]["metadata"]["ast_grep_safety_scan"][
            "hits"
        ]
        == 0
    )
    assert (
        ".claude/settings.json",
        "cli_native_safety_violation",
        "P0",
        "no-claude-sandbox-disabled-json",
        "decoded_json",
    ) in {
        (
            f["path"],
            f["code"],
            f["severity"],
            f["evidence"].get("rule_id"),
            f["evidence"].get("source"),
        )
        for f in rec_esc_en["checks"]["review_and_safety_invariants"]["findings"]
    }

    # Properly harnessed escaped bypass + integer non-bool flags + allowlisted manifests pass.
    esc_ok_repo = _build_clean_repo(tmp_path / "decoded_escaped_ok", with_ast_grep_rules=True)
    _write(
        esc_ok_repo / ".claude" / "settings.json",
        r'{"permissions": {"defaultMode": "bypassPermission\u0073", "deny": ["Read(.env)"]}, '
        r'"sandbox": {"enabl\u0065d": true, "failIfUnavailable": true, '
        r'"allowUnsandboxedCommands": false, "autoAllowBashIfSandboxed": true}}' + "\n",
    )
    _write(
        esc_ok_repo / "ops" / "non_bool_sandbox_int.json",
        '{"sandbox": {"enabled": 0, "failIfUnavailable": 0, "allowUnsandboxedCommands": 1}}\n',
    )
    _write(
        esc_ok_repo / "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
        json.dumps({"banned_wrappers": ["oh-my-claudecode", "oh-my-codex", "claude-flow"]}),
    )
    rc_esc_ok = gate.main(["--repo-root", str(esc_ok_repo), "--as-of-date", "2026-12-16", "--json"])
    assert rc_esc_ok == 0
    assert json.loads(capsys.readouterr().out)["total_findings"] == 0


def test_both_safety_manifests_required_and_review_fence_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _build_clean_repo(tmp_path)
    (repo / "LIVE_E2E_STAGE_MANIFEST.json").unlink()
    (repo / "ARCHITECTURE_MANIFEST.json").unlink()
    (repo / "ARCHITECTURE_MANIFEST.json").mkdir()
    _write(
        repo / "evals" / "REVIEW.md",
        f"````md\n# Fake Heading\n```\n{gate.EXPECTED_RISK_PY_SHA256}\n````\n",
    )

    rc = gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"])
    assert rc == 2
    receipt = json.loads(capsys.readouterr().out)
    by_path = {
        f["path"]: f["code"] for f in receipt["checks"]["review_and_safety_invariants"]["findings"]
    }
    assert by_path["LIVE_E2E_STAGE_MANIFEST.json"] == "missing_safety_manifest"
    assert by_path["ARCHITECTURE_MANIFEST.json"] == "invalid_safety_manifest"
    assert by_path["evals/REVIEW.md"] == "empty_review_md"


def test_report_only_downgrades_p1_only_cli_validation_and_minus_o_subprocess(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _build_clean_repo(tmp_path)
    _write(repo / "evals" / "bad.py", 'MODEL = "gpt-6.2-astra"\n')
    rc = gate.main(
        ["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--report-only", "--json"]
    )
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["p0_findings"] == 0
    assert receipt["enforced_exit_code"] == 2
    assert receipt["actual_exit_code"] == 0

    with pytest.raises(SystemExit) as exc_abbrev:
        gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--report"])
    assert exc_abbrev.value.code == 2
    with pytest.raises(SystemExit) as exc_ver:
        gate.main(["--repo-root", str(repo), "--target-claude-version", "bad-ver", "--report-only"])
    assert exc_ver.value.code == 2
    with pytest.raises(SystemExit) as exc_date:
        gate.main(
            ["--repo-root", str(repo), "--as-of-date", "2026-12-16T00:00:00Z", "--report-only"]
        )
    assert exc_date.value.code == 2

    # Genuine python -O subprocess check
    clean_repo = _build_clean_repo(tmp_path / "clean_sub", with_ast_grep_rules=True)
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            str(REPO_ROOT / "scripts" / "sota_upstream_convergence_gate.py"),
            "--repo-root",
            str(clean_repo),
            "--as-of-date",
            "2026-12-16",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    sub_receipt = json.loads(proc.stdout)
    assert sub_receipt["status"] == "clean"
    assert sub_receipt["total_findings"] == 0
    assert sub_receipt["p0_findings"] == 0


def test_gate_zero_self_invention_stdlib_pyyaml_only_zero_custom_parsers_and_zero_asserts() -> None:
    """Q1/Q2 audit: thin upstream driver uses stdlib + PyYAML + ast-grep, zero custom parsers."""
    script_path = REPO_ROOT / "scripts" / "sota_upstream_convergence_gate.py"
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))

    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    assert len(source.splitlines()) < 1150

    allowed_top = set(sys.stdlib_module_names) | {"yaml"}
    assert "pyyaml" in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] in allowed_top
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            assert node.module.split(".", 1)[0] in allowed_top

    # Ensure ALL 7 custom parsers flagged in P1-1 are permanently removed
    for banned_custom_parser in (
        "_decode_c_escapes",
        "_collapse_shell_continuations",
        "_strip_jsonc",
        "_extract_promql_selectors",
        "_strip_promql_comments",
        "_inspect_dockerfile_live_flags",
        "_inspect_systemd_live_flags",
        "_inspect_justfile_tree",
        "_resolve_just_mod_targets",
    ):
        assert banned_custom_parser not in source, (
            f"Custom parser still present: {banned_custom_parser}"
        )

    assert CONVERGENCE_RULES_YML.is_file()


def test_live_worktree_safety_invariants_hermetic() -> None:
    """Verify check (d) incl. declarative ast-grep rules and claude.dev sandbox on REPO_ROOT."""
    findings, meta = gate._check_review_and_safety_invariants(REPO_ROOT)
    assert findings == [], f"Unexpected safety invariant findings on REPO_ROOT: {findings}"
    assert meta["risk_py_sha256_actual"] == gate.EXPECTED_RISK_PY_SHA256
    assert meta["safety_manifests_verified"] == 2
    assert meta["ast_grep_safety_scan"] == {"ran": True, "hits": 0}
    assert all(status == "present" for status in meta["review_file_statuses"].values())

    claude_raw = (REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8")
    assert "/Users/" not in claude_raw
    claude_cfg = json.loads(claude_raw)
    assert "hooks" not in claude_cfg
    perms = claude_cfg["permissions"]
    assert perms.get("defaultMode") in (None, "default", "plan", "acceptEdits")
    assert perms["ask"] == []
    deny_list = perms["deny"]
    assert isinstance(deny_list, list) and all(isinstance(d, str) and d.strip() for d in deny_list)
    deny_rules = set(deny_list)
    assert len(deny_list) == len(deny_rules) == 101
    assert all(rule.partition("(")[0] != "Write" for rule in deny_rules)
    expected_section5_mcp_denies = {
        "mcp__codebase-memory__delete_project",
        "mcp__codebase-memory__index_repository",
        "mcp__codebase-memory__ingest_traces",
        "mcp__codebase-memory__manage_adr",
        "mcp__xerj__xerj_autoindex_remove",
        "mcp__xerj__xerj_brain_link",
        "mcp__xerj__xerj_brain_unlink",
        "mcp__xerj__xerj_corpus_feedback",
        "mcp__xerj__xerj_field_report",
        "mcp__xerj__xerj_hub_ask",
        "mcp__xerj__xerj_hub_def",
        "mcp__xerj__xerj_hybrid_search",
        "mcp__xerj__xerj_memory_store",
        "mcp__xerj__xerj_search",
        "mcp__xerj__xerj_sources",
        "mcp__nautilus-engine__stage_semi_auto_order_preset",
    }
    expected_tv_cloud_mcp_denies = {
        "mcp__tradingview__delete_watchlist",
        "mcp__tradingview__remove_from_watchlist",
        "mcp__tradingview__delete_alert",
        "mcp__tradingview__initiate_paper_account",
        "mcp__tradingview__create_paper_account",
        "mcp__tradingview__place_paper_order",
        "mcp__tradingview__modify_paper_order",
        "mcp__tradingview__cancel_paper_orders",
        "mcp__tradingview__close_paper_positions",
        "mcp__tradingview__update_paper_position_brackets",
        "mcp__tradingview__list_paper_accounts",
        "mcp__tradingview__get_paper_account_summary",
        "mcp__tradingview__list_paper_orders",
        "mcp__tradingview__list_paper_positions",
        "mcp__tradingview__list_paper_trades",
    }
    expected_control_file_denies = {
        "Edit(src/tier0_sota/risk.py)",
        "Edit(/.claude/settings*.json)",
        "Edit(/.claude/hooks/**)",
        "Edit(/.claude/mcp-lanes/**)",
        "Edit(/.mcp.json)",
        "Edit(/.codex/config.toml)",
        "Edit(/.gemini/settings.json)",
        "Edit(/rules/**)",
        "Edit(//**/.claude/settings.json)",
    }
    assert {
        "Bash(git * --hard*)",
        "Bash(git checkout -- *)",
        "Bash(git stash drop *)",
        "Bash(git clean *)",
        "Bash(git restore *)",
        "Bash(gh pr merge *)",
        "Bash(gh api *merge*)",
        *expected_section5_mcp_denies,
        *expected_tv_cloud_mcp_denies,
        *expected_control_file_denies,
        "mcp__mlflow__create_experiment",
        "mcp__mlflow__create_run",
        "mcp__mlflow__delete_experiment",
        "mcp__mlflow__delete_run",
        "mcp__mlflow__link_traces_to_run",
        "mcp__mlflow__rename_experiment",
        "mcp__mlflow__restore_experiment",
        "mcp__mlflow__restore_run",
        "mcp__mlflow__update_experiment",
    }.issubset(deny_rules)
    assert not any("~/" in entry for entry in expected_control_file_denies)
    sandbox = claude_cfg["sandbox"]
    assert sandbox["enabled"] is True
    assert sandbox["failIfUnavailable"] is True
    assert sandbox["allowUnsandboxedCommands"] is False
    assert sandbox["autoAllowBashIfSandboxed"] is True

    # Verify .pre-commit-config.yaml keeps ast-grep-rules unfiltered AND covers hidden dotfiles.
    precommit_doc = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text("utf-8"))
    hooks_by_id = {h["id"]: h for r in precommit_doc["repos"] for h in r["hooks"]}
    for hook_id in ("ast-grep", "ast-grep-rules"):
        hook_args = " ".join(str(a) for a in hooks_by_id[hook_id].get("args", []))
        assert not re.search(
            r"--(?:off|filter|rule|min-severity|warning|hint|info)\b", hook_args
        ), f"{hook_id} must remain unfiltered: {hook_args}"
    rules_args = [str(a) for a in hooks_by_id["ast-grep-rules"].get("args", [])]
    assert "--no-ignore" in rules_args and "hidden" in rules_args

    # Verify Stage 3 & Architecture Layer MLflow loopback port aligns on :15000 (never stale :5000).
    lanes = REPO_ROOT / ".claude" / "mcp-lanes"
    sim = json.loads((lanes / "sim.mcp.json").read_text(encoding="utf-8"))
    research = json.loads((lanes / "research-plugins.mcp.json").read_text(encoding="utf-8"))
    mlflow = sim["mcpServers"]["mlflow"]
    assert mlflow == research["mcpServers"]["mlflow"]
    assert set(mlflow) == {"type", "command", "args", "env"}
    assert mlflow["type"] == "stdio"
    assert mlflow["command"] == "uvx"
    assert mlflow["args"] == [
        "--isolated",
        "--no-build",
        "--python",
        "3.13",
        "--exclude-newer",
        "2026-12-14T04:15:00Z",
        "--from",
        "mlflow-skinny[mcp]==3.18.1",
        "--with",
        "fastmcp==3.4.15",
        "--with",
        "mcp==1.30.0",
        "mlflow",
        "mcp",
        "run",
    ]
    assert mlflow["env"] == {
        "MLFLOW_MCP_TOOLS": "experiments,runs",
        "MLFLOW_TRACKING_URI": "http://127.0.0.1:15000",
        "MLFLOW_TRACKING_DISABLE_TELEMETRY": "true",
    }
    loop_doc = (REPO_ROOT / "docs" / "COMPOUNDING_SELF_REFLECTION_LOOP.md").read_text("utf-8")
    assert ":5000" not in loop_doc
    assert ":15000" in loop_doc
    layer_doc = (REPO_ROOT / "docs" / "ARCHITECTURE_LAYER_MANIFEST.md").read_text("utf-8")
    portal_lines = [line for line in layer_doc.splitlines() if "15 Baseline Local Portals" in line]
    assert len(portal_lines) == 1
    assert "MLflow 3 (`:15000`)" in portal_lines[0]
    assert ":5000" not in portal_lines[0]
    assert ":5000" not in layer_doc


def test_missing_ast_grep_or_config_fails_closed_p0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing ast-grep binary, sgconfig.yml, or safety rules fails closed with P0 exit 2."""
    # 1. Missing sgconfig.yml and rules/sota_convergence_safety.yml
    repo_no_cfg = _build_clean_repo(tmp_path / "no_cfg", with_ast_grep_rules=False)
    rc_cfg = gate.main(
        ["--repo-root", str(repo_no_cfg), "--as-of-date", "2026-12-16", "--report-only", "--json"]
    )
    assert rc_cfg == 2
    rec_cfg = json.loads(capsys.readouterr().out)
    assert rec_cfg["p0_findings"] >= 1
    codes_cfg = {
        (f["code"], f["severity"])
        for f in rec_cfg["checks"]["review_and_safety_invariants"]["findings"]
    }
    assert ("ast_grep_safety_unavailable", "P0") in codes_cfg

    # 2. Missing rules/sota_convergence_safety.yml only
    repo_no_rule = _build_clean_repo(tmp_path / "no_rule", with_ast_grep_rules=True)
    (repo_no_rule / "rules" / "sota_convergence_safety.yml").unlink()
    rc_rule = gate.main(
        ["--repo-root", str(repo_no_rule), "--as-of-date", "2026-12-16", "--report-only", "--json"]
    )
    assert rc_rule == 2
    rec_rule = json.loads(capsys.readouterr().out)
    assert rec_rule["p0_findings"] >= 1
    assert any(
        f["code"] == "ast_grep_safety_unavailable"
        and "rules/sota_convergence_safety.yml" in f["evidence"].get("missing", [])
        for f in rec_rule["checks"]["review_and_safety_invariants"]["findings"]
    )

    # 3. Missing ast-grep binary on PATH
    repo_ok = _build_clean_repo(tmp_path / "no_bin", with_ast_grep_rules=True)
    orig_which = shutil.which
    monkeypatch.setattr(
        gate.shutil,
        "which",
        lambda name: None if name == "ast-grep" else orig_which(name),
    )
    rc_bin = gate.main(
        ["--repo-root", str(repo_ok), "--as-of-date", "2026-12-16", "--report-only", "--json"]
    )
    assert rc_bin == 2
    rec_bin = json.loads(capsys.readouterr().out)
    assert rec_bin["p0_findings"] >= 1
    assert any(
        f["code"] == "ast_grep_safety_unavailable"
        and "ast-grep binary" in f["evidence"].get("missing", [])
        for f in rec_bin["checks"]["review_and_safety_invariants"]["findings"]
    )


def test_legacy_detector_excludes_banlist_defs_and_junit_delta_xml_while_catching_gemini25(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ban-list constants, wildcard ban prose & JUnit delta XML stay clean; gemini-2.5 caught."""
    repo = _build_clean_repo(tmp_path, with_ast_grep_rules=True)
    _write(
        repo / ".github" / "test-durations-delta.xml",
        '<testsuite><testcase name="test_rejects_claude-3-5-sonnet-20240620-v1"/></testsuite>\n',
    )
    _write(
        repo / "evals" / "policy_guard.py",
        (
            '"""Blocks legacy IDs (`gemini-3*`, `gemini-2.5*`, `claude-3/4`, `gpt-5*`)."""\n'
            "import re\n"
            "LEGACY_OR_BANNED_MODEL_RE = re.compile(\n"
            '    r"(?:gemini-2\\.5|gemini-3|gpt-5|claude-3)"\n'
            ")\n"
            '_LEGACY_MODEL_PATTERNS = (("gemini-2.5*", re.compile(r"gemini-2\\.5")),)\n'
        ),
    )
    assert gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total_findings"] == 0

    _write(repo / "evals" / "active_gemini25.py", 'ACTIVE_MODEL = "gemini-2.5-pro"\n')
    assert gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"]) == 2
    receipt = json.loads(capsys.readouterr().out)
    legacy_findings = receipt["checks"]["banned_legacy_model_ids"]["findings"]
    assert len(legacy_findings) == 1
    assert legacy_findings[0]["path"] == "evals/active_gemini25.py"
    assert legacy_findings[0]["evidence"]["matched_id"] == "gemini-2.5-pro"


def test_legacy_detector_catches_json_escaped_quotes_and_same_line_banlist_bypass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Escaped JSON quotes, semicolon splits, UTF-8 byte offsets & chained assigns are caught."""
    cases = (
        (
            "escaped_json.py",
            'CFG = json.loads("{\\"model\\":\\"gemini-2.5-pro\\"}")\n',
            "gemini-2.5-pro",
        ),
        ("escaped_nl.py", 'PROMPT = "use gemini-2.5-flash\\n"\n', "gemini-2.5-flash"),
        (
            "semicolon_after.py",
            'BANNED_MODELS = ("gemini-2.5-pro",); DEFAULT_MODEL = "gemini-3-flash"\n',
            "gemini-3-flash",
        ),
        (
            "semicolon_before.py",
            'DEFAULT_MODEL = "gemini-2.5-pro"; BANNED_MODELS = ()\n',
            "gemini-2.5-pro",
        ),
        (
            "semicolon_utf8.py",
            'BANNED_MODELS = ("αβγδεαβγδεαβγδεαβγδε",); X = "gpt-5"\n',
            "gpt-5",
        ),
        (
            "multiline_semicolon.py",
            'BANNED_MODELS = (\n    "gemini-2.5-pro",\n); DEFAULT_MODEL = "gpt-5-mini"\n',
            "gpt-5-mini",
        ),
        (
            "chained_assign.py",
            'BANNED_MODELS = DEFAULT_MODEL = "gpt-5-mini"\n',
            "gpt-5-mini",
        ),
    )
    for fname, content, expected_id in cases:
        repo = _build_clean_repo(tmp_path / fname.removesuffix(".py"), with_ast_grep_rules=True)
        _write(repo / "evals" / fname, content)
        rc = gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-16", "--json"])
        assert rc == 2, f"Expected failure for {fname}"
        receipt = json.loads(capsys.readouterr().out)
        findings = receipt["checks"]["banned_legacy_model_ids"]["findings"]
        assert len(findings) == 1, f"Unexpected findings for {fname}: {findings}"
        assert findings[0]["path"] == f"evals/{fname}"
        assert findings[0]["evidence"]["matched_id"] == expected_id


def test_w50b_mandatory_banlist_and_targeted_contract_json_span(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Banlist recognition covers MANDATORY_LEGACY_* and lane contract prohibited array only."""
    # 1. Clean MANDATORY_LEGACY_MODEL_PREFIXES + clean lane_upstream_contract.json pass.
    clean_repo = _build_clean_repo(tmp_path / "clean_banlists", with_ast_grep_rules=True)
    _write(
        clean_repo / "evals" / "lane_upstream_wiring" / "verify_lane_wiring.py",
        'MANDATORY_LEGACY_MODEL_PREFIXES = frozenset({"gemini-3", "gpt-5", "claude-4"})\n',
    )
    _write(
        clean_repo / "evals" / "lane_upstream_wiring" / "lane_upstream_contract.json",
        json.dumps(
            {
                "prohibited_patterns": {"legacy_model_prefixes": ["gemini-3", "gpt-5", "claude-4"]},
                "lanes": {"l1": {"model": "gemini-4-neon"}},
            },
            indent=2,
        )
        + "\n",
    )
    rc_ok = gate.main(["--repo-root", str(clean_repo), "--as-of-date", "2026-12-17", "--json"])
    assert rc_ok == 0
    receipt_ok = json.loads(capsys.readouterr().out)
    assert receipt_ok["total_findings"] == 0

    # 2. Same-line sibling bypasses, wrong JSON paths, and wrong JSON files STILL fail closed!
    attack_cases = (
        (
            "py_same_line_sibling",
            "evals/lane_upstream_wiring/verify_lane_wiring.py",
            'MANDATORY_LEGACY_MODEL_PREFIXES = ("gemini-3",); ACTIVE_MODEL = "gpt-5"\n',
            "gpt-5",
        ),
        (
            "json_same_line_sibling",
            "evals/lane_upstream_wiring/lane_upstream_contract.json",
            '{"prohibited_patterns": {"legacy_model_prefixes": ["gemini-3"], '
            '"active_model": "gpt-5"}}\n',
            "gpt-5",
        ),
        (
            "json_wrong_key_path",
            "evals/lane_upstream_wiring/lane_upstream_contract.json",
            json.dumps(
                {
                    "prohibited_patterns": {"legacy_model_prefixes": ["gemini-3"]},
                    "lanes": {"legacy_model_prefixes": ["claude-4"]},
                },
                indent=2,
            )
            + "\n",
            "claude-4",
        ),
        (
            "json_wrong_file",
            "evals/other_config.json",
            json.dumps({"prohibited_patterns": {"legacy_model_prefixes": ["gemini-3"]}}, indent=2)
            + "\n",
            "gemini-3",
        ),
    )
    for case_name, rel_path, content, expected_id in attack_cases:
        repo = _build_clean_repo(tmp_path / case_name, with_ast_grep_rules=True)
        _write(repo / rel_path, content)
        rc = gate.main(["--repo-root", str(repo), "--as-of-date", "2026-12-17", "--json"])
        assert rc == 2, f"Attack case {case_name} must fail closed"
        receipt = json.loads(capsys.readouterr().out)
        findings = receipt["checks"]["banned_legacy_model_ids"]["findings"]
        assert len(findings) == 1, f"Unexpected findings for {case_name}: {findings}"
        assert findings[0]["path"] == rel_path
        assert findings[0]["evidence"]["matched_id"] == expected_id


def test_w50b_live_repo_convergence_gate_zero_findings_and_ci_wired(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live repo clears all convergence P0/P1 findings and ci.yml enforces the gate fail-closed."""
    rc = gate.main(["--repo-root", str(REPO_ROOT), "--as-of-date", "2026-12-17", "--json"])
    receipt = json.loads(capsys.readouterr().out)
    assert rc == 0, f"Live convergence gate drifted: {receipt}"
    assert receipt["p0_findings"] == 0
    assert receipt["total_findings"] == 0
    assert receipt["drift_detected"] is False

    ci_doc = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8"))
    formal_steps = ci_doc["jobs"]["formal-and-docs"]["steps"]
    gate_steps = [
        s
        for s in formal_steps
        if "scripts/sota_upstream_convergence_gate.py --repo-root . --json" in str(s.get("run", ""))
    ]
    assert len(gate_steps) == 1
    assert "--report-only" not in str(gate_steps[0].get("run", ""))
    assert "continue-on-error" not in gate_steps[0]
