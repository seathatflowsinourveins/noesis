"""Tests for Pydantic v2 SOTA tracking manifest, justfile recipes, and GitHub automation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from scripts import build_sota_tracking_manifest as track_mod
from scripts import run_multi_runtime_convergence as conv_mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_strict_cli_isolated(
    argv: list[str],
    *,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    """Invoke ``build_sota_tracking_manifest.main`` in-process isolated from host TCP sockets."""
    monkeypatch.setattr(conv_mod, "inspect_passive_live_ports", lambda *_args, **_kwargs: [])
    capsys.readouterr()
    rc = track_mod.main(argv)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _extract_just_unix_recipe(just_text: str, name: str) -> str:
    lines = just_text.splitlines()
    for idx, line in enumerate(lines[:-1]):
        if line.strip() == "[unix]" and re.match(
            rf"^{re.escape(name)}(?: [^:]*)?:", lines[idx + 1]
        ):
            body: list[str] = []
            for nxt in lines[idx + 2 :]:
                if nxt and not nxt.startswith("    "):
                    break
                body.append(nxt)
            return textwrap.dedent("\n".join(body))
    raise AssertionError(f"missing [unix] recipe {name!r} in justfile")


def _assert_no_retired_claude(harness: dict[str, Any], model_policy: dict[str, Any]) -> None:
    # Exempt only the AGY compatibility value and its single mention in the routing note.
    harness = deepcopy(harness)
    usage = (
        harness.get("sota_model_and_framework_policy", {})
        .get("multi_model_workhorse_routing", {})
        .get("targeted_selective_usage", {})
    )
    if usage.get("agy_hosted_compat_model") == "claude-opus-5-5":
        del usage["agy_hosted_compat_model"]
    note = usage.get("headroom_policy")
    if isinstance(note, str):
        usage["headroom_policy"] = note.replace(
            "(plus claude-opus-5-5 for AGY-hosted compatibility)", "", 1
        )

    retired = re.compile(r"claude-(opus|sonnet)-5-5")
    tables = json.dumps([harness, model_policy], indent=1).splitlines()
    violations = [row for row in tables if retired.search(row)]
    assert not violations, violations


def test_claude_retirement_rejects_agy_prefixed_fallback() -> None:
    payload = {"fallback_model": "agy/claude-opus-5-5"}
    with pytest.raises(AssertionError, match="claude-opus-5-5"):
        _assert_no_retired_claude({}, payload)


def test_sota_tracking_manifest_offline_strict_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline tracking manifest passes strict policy & convergence gates and renders Markdown."""
    monkeypatch.setattr(conv_mod, "inspect_passive_live_ports", lambda *_args, **_kwargs: [])
    out_json = tmp_path / "sota_tracking.json"
    summary_md = tmp_path / "sota_scorecard.md"

    payload = track_mod.build_sota_tracking_manifest(
        repo_root=REPO_ROOT,
        offline=True,
        output_path=out_json,
        tab_manifest_path=None,
    )
    assert payload["schema_version"] == track_mod.SCHEMA_VERSION
    assert payload["ok"] is True, (
        f"Unexpected policy violations: {payload['sota_policy_violations']}"
    )
    assert payload["sota_policy_violations"] == []
    assert payload["risk_kernel_ok"] is True
    assert payload["live_execution_enabled"] is False
    assert len(payload["tracked_repo_manifests"]) == len(track_mod.CANONICAL_REPO_MANIFESTS)
    assert all(
        rec["present"] and rec["valid_json"] and rec["sha256"]
        for rec in payload["tracked_repo_manifests"]
    )
    assert payload["sota_model_policy"]["codex"]["service_tier"] == "default"
    assert payload["sota_model_policy"]["claude_code"]["framework"] == "claude-code"
    assert payload["sota_model_policy"]["claude_code"]["framework_version"] == "2.1.354"
    # Both tables name the Claude Code default, so hold them to each other.
    harness = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    claude_default = harness["sota_model_and_framework_policy"]["runtime_defaults"]["claude_code"]
    claude_policy = payload["sota_model_policy"]["claude_code"]
    assert claude_policy["canonical_model"] == claude_default["model"] == "claude-opus-5-6"
    assert f"claude-code@{claude_policy['framework_version']}" == claude_default["framework"]
    _assert_no_retired_claude(harness, payload["sota_model_policy"])
    assert payload["sota_model_policy"]["codex"]["framework"] == "codex"
    assert payload["sota_model_policy"]["codex"]["framework_version"] == "0.177.3"
    assert set(payload["sota_model_policy"]) == {
        "claude_code",
        "codex",
        "antigravity",
        "gemini_cli",
        "opencode",
        "omp",
        "pi",
        "orca",
    }
    assert payload["convergence_audit"]["ok"] is True
    assert payload["orca_fleet"] == {"skipped": True}
    assert out_json.is_file()

    cli_json = tmp_path / "cli_tracking.json"
    rc, cli_out, cli_err = _run_strict_cli_isolated(
        [
            "--offline",
            "--strict",
            "--json",
            "--output",
            str(cli_json),
            "--summary-md",
            str(summary_md),
        ],
        monkeypatch=monkeypatch,
        capsys=capsys,
    )
    assert rc == 0, cli_err or cli_out
    cli_doc = json.loads(cli_out)
    assert cli_doc["ok"] is True
    assert cli_json.is_file()
    md_text = summary_md.read_text(encoding="utf-8")
    assert "Tier-0 SOTA Multi-Runtime & GitHub Automation Scorecard" in md_text
    assert "`gpt-6.3-astra`" in md_text
    assert "`claude-opus-5-6`" in md_text


def test_sota_tracking_manifest_secret_redaction_firewall() -> None:
    """Secret-redaction firewall blocks private keys, tokens, Orca pair URIs, and emails."""
    track_mod.assert_no_secret_leaks('{"ok": true, "model": "gpt-6.3-astra"}')
    samples = (
        "AGE-" + "SECRET-KEY-1" + "ABCDEFGHJKLMNPQRSTUVWXYZ",
        "sk-" + "ant-api03-" + "a" * 24,
        "ghp_" + "a" * 36,
        "github_" + "pat_" + "a" * 32,
        "orca://pair?" + "token=secret123",
        '{"authToken": "' + "deadbeef" + '"}',
        "PK" + "1234567890" + "ABCDEFGH",
        "owner.real@example.com",
    )
    for sample in samples:
        with pytest.raises(ValueError, match="Secret-redaction guard"):
            track_mod.assert_no_secret_leaks(sample)


def test_sota_tracking_manifest_fails_closed_on_policy_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Downgrading Codex model or mutating risk.py fails strict tracking manifest check."""
    monkeypatch.setattr(conv_mod, "inspect_passive_live_ports", lambda *_args, **_kwargs: [])
    for rel_file in (
        *track_mod.CANONICAL_REPO_MANIFESTS,
        "AGENTS.md",
        "CLAUDE.md",
        ".mcp.json",
        "opencode.json",
        "upstream-map.toml",
        "justfile",
        "src/tier0_sota/risk.py",
        ".claude/settings.json",
        ".claude/mcp-lanes/research-plugins.mcp.json",
        ".codex/config.toml",
        ".gemini/settings.json",
        ".pi/mcp.json",
        ".github/rulesets/protect-main.json",
    ):
        dst = tmp_path / rel_file
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel_file, dst)
    for rel_dir in (".claude/agents", ".codex/agents", ".omp/agents", ".github/workflows"):
        shutil.copytree(REPO_ROOT / rel_dir, tmp_path / rel_dir)

    codex_cfg = tmp_path / ".codex" / "config.toml"
    codex_cfg.write_text(
        codex_cfg.read_text(encoding="utf-8").replace(
            'model = "gpt-6.3-astra"', 'model = "legacy"'
        ),
        encoding="utf-8",
    )
    risk_file = tmp_path / "src" / "tier0_sota" / "risk.py"
    risk_file.write_text("# tampered\n", encoding="utf-8")
    arch_file = tmp_path / "ARCHITECTURE_MANIFEST.json"
    arch_doc = json.loads(arch_file.read_text(encoding="utf-8"))
    arch_doc["live_execution_enabled"] = True
    arch_file.write_text(json.dumps(arch_doc), encoding="utf-8")
    ruleset_file = tmp_path / ".github" / "rulesets" / "protect-main.json"
    ruleset_doc = json.loads(ruleset_file.read_text(encoding="utf-8"))
    ruleset_doc["enforcement"] = "disabled"
    ruleset_file.write_text(json.dumps(ruleset_doc), encoding="utf-8")

    payload = track_mod.build_sota_tracking_manifest(
        repo_root=tmp_path,
        offline=True,
        output_path=None,
        tab_manifest_path=None,
    )
    assert payload["ok"] is False
    assert payload["risk_kernel_ok"] is False
    assert payload["live_execution_enabled"] is True
    assert payload["github_automation"]["protect_main_ruleset_active_ok"] is False
    violations = payload["sota_policy_violations"]
    assert any(v.startswith("risk_kernel_sha256_mismatch:") for v in violations)
    assert any(v.startswith("codex_model_not_sota:") for v in violations)
    assert "live_execution_enabled_true:ARCHITECTURE_MANIFEST.json" in violations
    assert "protect_main_ruleset_not_active_or_strict" in violations

    rc, cli_out, cli_err = _run_strict_cli_isolated(
        [
            "--repo-root",
            str(tmp_path),
            "--offline",
            "--strict",
            "--output",
            "",
        ],
        monkeypatch=monkeypatch,
        capsys=capsys,
    )
    assert rc == 1, cli_err or cli_out


def test_multi_model_sota_workflow_sota_defaults_and_security() -> None:
    """Reviews run through Orca. CI must stay free of the paid dispatcher."""
    assert not (REPO_ROOT / ".github/workflows/multi-model-sota.yml").exists()


def test_compounding_sota_audit_workflow_pr_trigger_and_scorecard() -> None:
    """compounding-sota-audit.yml runs on PR/push/schedule and uploads both JSON artifacts."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "compounding-sota-audit.yml"
    doc = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    doc["on"] = doc.pop(True, doc.get("on"))
    assert {"push", "pull_request", "schedule", "workflow_dispatch"} <= set(doc["on"])
    for ev in ("push", "pull_request"):
        for req_path in ("src/tier0_sota/risk.py", "uv.lock", "sgconfig.yml", "rules/**"):
            assert req_path in doc["on"][ev]["paths"]
    assert doc["permissions"] == {}
    job = doc["jobs"]["compounding-sota-audit"]
    assert job["permissions"] == {"contents": "read"}
    runs = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "scripts/build_sota_tracking_manifest.py --offline --strict" in runs
    assert "strict_rc=0" in runs
    assert "GITHUB_STEP_SUMMARY" in runs
    uploads = [
        s["with"]["name"]
        for s in job["steps"]
        if str(s.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert {"compounding-sota-audit-report", "sota-tracking-manifest"} == set(uploads)


@pytest.mark.skipif(sys.platform != "linux", reason="WSL recipes use Linux tools")
def test_premarket_wsl_fails_closed(tmp_path: Path, subtests: pytest.Subtests) -> None:
    just = shutil.which("just")
    if just is None:
        pytest.skip("just unavailable")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scripts = {
        "bash": """
            if [[ "$*" != *"/dev/tcp/"* ]]; then exec /bin/bash "$@"; fi
            case "$2" in
              "exec 3<>/dev/tcp/::1/20128") [[ -z ${OUTSIDE:-} ]] || exit 0 ;;
              "exec 3<>/dev/tcp/127.0.0.1/20128") [[ -z ${GATEWAY_DOWN:-} ]] || exit 0 ;;
              *) exit 2 ;;
            esac
            echo "Connection refused" >&2
            exit 1
        """,
        "ss": """
            if [[ "$*" == *"sport = :20128"* ]]; then
                [[ -z ${GATEWAY_DOWN:-} ]] || echo "LISTEN 0 1 127.0.0.1:20128 0.0.0.0:*"
                exit 0
            fi
            for port in 4001 7496 8798 8796 9223; do
              [[ $2 == *"sport = :$port or dport = :$port"* ]]
            done
            echo "${SOCKET:-}"; exit "${SS_RC:-0}"
        """,
        "git": 'echo "${GIT_STATUS:-}"',
        "systemctl": """
            [[ "$1 $2" == "--user show" ]]
            echo LoadState=loaded
            echo ActiveState=inactive
            if [[ -n ${GATEWAY_DOWN:-} && ${!#} == tier0-sota-promptfoo-regression.timer ]]; then
                echo UnitFileState=enabled
            else
                echo UnitFileState=disabled
            fi
        """,
        "python": 'echo "paper adapter smoke $0"; exit "${PAPER_RC:-0}"',
        "curl": """
            url=${!#}
            case "$url" in
              *:20128/api/health)
                [[ -z ${GATEWAY_DOWN:-} ]] || exit 7
                echo '{"status":"ok"}'; exit ;;
              *:4213/) if [[ -n ${PORTAL_DOWN:-} ]]; then echo 503; exit; fi ;;
              */widgets.json)
                echo '{"a":1,"b":1,"c":1,"d":1,"e":1,"f":1,"g":1,"h":1,"i":1,"j":1}'; exit ;;
            esac
            while (( $# > 1 )); do
              case "$1" in
                -D) echo "${SERVER_HEADER-sErVeR: Caddy}" > "$2"; shift ;;
                -o) printf 'otelcol_test 1\\nnoesis\\n{"success":true}' > "$2"; shift ;;
              esac
              shift
            done
            echo "${HTTP_STATUS:-200}"
        """,
    }
    for name, script in scripts.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/bash\nset -eu\n{script}\n", encoding="utf-8")
        path.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TIER0_PROD_REPO": str(REPO_ROOT),
        "TIER0_DATA_ROOT": str(tmp_path),
        "UV_PROJECT_ENVIRONMENT": str(tmp_path),
    }
    env.pop("TIER0_RECEIPT_MAX_AGE_SECS", None)
    receipt = {
        "schema_version": "tier0.lossless-coverage.v1",
        "complete": True,
        "all_shares_protected": True,
        "unprotected_shares_count": 0,
        "live_execution_enabled": False,
        "orders_unreadable_accounts": [],
    }

    def write_receipt(lane: str, **fields: object) -> Path:
        prefix = tmp_path if lane == "PAPER" else tmp_path / "live"
        directory = prefix / "manifests"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "lossless_coverage_manifest.json"
        doc = {**receipt, "environment": lane, "generated_at_utc": datetime.now(UTC).isoformat()}
        path.write_text(json.dumps({**doc, **fields}), encoding="utf-8")
        return path

    def run(**overrides: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [just, "premarket-wsl"],
            cwd=REPO_ROOT,
            env={**env, **overrides},
            capture_output=True,
            text=True,
            check=False,
        )

    write_receipt("LIVE")
    for case in ("gateway", "gateway_unprotected", "portal", "paper", "outside"):
        with subtests.test(case=case):
            unprotected = case == "gateway_unprotected"
            write_receipt(
                "PAPER",
                all_shares_protected=not unprotected,
                unprotected_shares_count=3 if unprotected else 0,
            )
            failed = run(
                GATEWAY_DOWN="1" if case.startswith("gateway") else "",
                PORTAL_DOWN="1" if case == "portal" else "",
                PAPER_RC="1" if case == "paper" else "0",
                OUTSIDE="1" if case == "outside" else "",
            )
            output = failed.stdout + failed.stderr
            assert failed.returncode != 0, output
            assert "paper adapter smoke" in output and "LIVE unprotected_shares_count=0" in output
            count = 3 if unprotected else 0
            assert f"PAPER unprotected_shares_count={count}" in output
            if case.startswith("gateway"):
                assert "FAIL OmniRoute" in output and "20128" in output
            if case == "portal":
                assert "healthy_portals=14/15 duckdb-ui" in output
                assert "off, no enabled job needs it" in output
            if case == "paper":
                assert "FAIL paper_farm_preflight" in output
            if case == "outside":
                assert "answers on :20128 but no WSL listener" in output

    write_receipt("PAPER")
    ok = run()
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert all(f"{lane} unprotected_shares_count=0" in ok.stdout for lane in ("PAPER", "LIVE"))
    assert f"paper adapter smoke {bin_dir}/python" in ok.stdout

    audited = tmp_path / "audited"
    audited.mkdir()
    (audited / "src").symlink_to(REPO_ROOT / "src", target_is_directory=True)
    (audited / "ARCHITECTURE_MANIFEST.json").symlink_to(REPO_ROOT / "ARCHITECTURE_MANIFEST.json")
    home = tmp_path / "home"
    # Keep tool managers in their installed XDG locations while isolating the shared venv.
    fallback_env = {
        "HOME": str(home),
        "XDG_DATA_HOME": os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share")),
        "XDG_STATE_HOME": os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local/state")),
        "XDG_CONFIG_HOME": os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")),
        "UV_PROJECT_ENVIRONMENT": str(tmp_path / "absent-worktree-venv"),
        "TIER0_PROD_REPO": str(audited),
    }
    audited_py = audited / ".venv/bin/python"
    shared_py = home / "noesis/.venv/bin/python"
    for interpreter in (audited_py, shared_py):
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(bin_dir / "python")
    for interpreter in (audited_py, shared_py):
        fallback = run(**fallback_env)
        assert fallback.returncode == 0, fallback.stdout + fallback.stderr
        assert f"paper adapter smoke {interpreter}" in fallback.stdout
        interpreter.unlink()
    missing = run(**fallback_env)
    assert missing.returncode == 1 and "no executable Python" in missing.stderr
    assert "paper_farm_preflight not run" in missing.stderr
    assert "LIVE unprotected_shares_count=0" in missing.stdout

    for override, reason in (
        ({"SOCKET": "LISTEN 0 1 [::]:9223 [::]:*"}, "forbidden WSL TCP"),
        ({"SOCKET": "ESTAB 0 0 127.0.0.1:50000 127.0.0.1:4001"}, "forbidden WSL TCP"),
        ({"SS_RC": "1"}, "socket inspection"),
        ({"GIT_STATUS": "?? new"}, "dirty production"),
        ({"HTTP_STATUS": "503"}, "healthy_portals=0/15"),
        ({"SERVER_HEADER": "Date: Tue"}, "healthy_portals=14/15 tearsheets(200:server=)"),
    ):
        failed = run(**override)
        assert failed.returncode != 0 and reason in failed.stdout + failed.stderr
        assert "LIVE unprotected_shares_count=0" in failed.stdout
        if "SOCKET" in override or "SS_RC" in override or "GIT_STATUS" in override:
            assert "paper_farm_preflight not run" in failed.stderr
            assert "paper adapter smoke" not in failed.stdout

    now = datetime.now(UTC)
    stale = (now - timedelta(hours=1)).isoformat()
    for invalid in (
        {"unprotected_shares_count": 1},
        {"complete": False},
        {"environment": "PAPER"},
        {"generated_at_utc": None},
        {"generated_at_utc": stale},
        {"generated_at_utc": (now + timedelta(minutes=5)).isoformat()},
        {"generated_at_utc": "garbage"},
        {"generated_at_utc": now.replace(tzinfo=None).isoformat()},
        {"orders_unreadable_accounts": ["PA1"]},
    ):
        write_receipt("PAPER")
        write_receipt("LIVE", **invalid)
        failed = run()
        assert failed.returncode != 0 and "unsafe LIVE" in failed.stderr
    write_receipt("PAPER", generated_at_utc=stale)
    write_receipt("LIVE")
    assert "unsafe PAPER" in run().stderr
    assert run(TIER0_RECEIPT_MAX_AGE_SECS="7200").returncode == 0
    write_receipt("PAPER")
    write_receipt("LIVE").unlink()
    assert run().returncode != 0

    # Record the heavy gate argv and CPU limits without invoking any real gate.
    calls = tmp_path / "calls"
    for tool in ("just", "zensical", "gitleaks", "zizmor"):
        stub = bin_dir / tool
        stub.write_text(
            "#!/bin/bash\nset -eu\n[[ $(nproc) == 1 && $TIER0_AST_THREADS == 1 ]]\n"
            "if [[ ${0##*/} == zensical ]]; then [[ $PWD == /tmp/* && -d docs ]]; fi\n"
            'echo "${0##*/} $*" >> "$CALLS"\n',
            encoding="utf-8",
        )
        stub.chmod(0o755)

    def eod() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [just, "eod-audit-wsl"],
            cwd=REPO_ROOT,
            env={**env, "CALLS": str(calls)},
            capture_output=True,
            text=True,
            check=False,
        )

    for invalid in (
        {"live_execution_enabled": True},
        {"unprotected_shares_count": 1},
        {"generated_at_utc": stale},
    ):
        write_receipt("LIVE", **invalid)
        failed = eod()
        assert failed.returncode != 0 and "unsafe LIVE" in failed.stderr
        assert not calls.exists()
    write_receipt("LIVE")
    result = eod()
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls.read_text(encoding="utf-8").splitlines() == [
        "just lint typecheck ast manifest-check z3",
        "just spec --serial",
        "zensical build --strict",
        "gitleaks git --redact --config .gitleaks.toml --log-opts=-m --since=24.hours.ago HEAD .",
        "zizmor --offline --persona=pedantic .github/workflows",
    ]


def test_open_orca_wsl_recipe_fails_closed(tmp_path: Path) -> None:
    """open-orca-wsl passes shellcheck and fails closed on unsafe profiles; omx-exec is retired."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    open_orca_body = _extract_just_unix_recipe(just_text, "open-orca-wsl")

    assert "sota-tracking-manifest *args:" in just_text
    assert "scripts/build_sota_tracking_manifest.py" in just_text
    assert "\nomx-exec " not in just_text

    if os.name == "nt":
        return

    bash_exe = shutil.which("bash")
    assert bash_exe is not None
    open_script = tmp_path / "open_orca_wsl.sh"
    open_script.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + open_orca_body + "\n", encoding="utf-8"
    )

    syn = subprocess.run(
        [bash_exe, "-n", str(open_script)], capture_output=True, text=True, check=False
    )
    assert syn.returncode == 0, syn.stderr
    sc = shutil.which("shellcheck")
    if sc is not None:
        sc_proc = subprocess.run(
            [sc, str(open_script)], capture_output=True, text=True, check=False
        )
        assert sc_proc.returncode == 0, sc_proc.stdout + sc_proc.stderr

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub_orca_ide = bin_dir / "orca-ide"
    stub_orca_ide.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    stub_orca_ide.chmod(0o755)
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    env = {"HOME": str(fake_home), "PATH": f"{bin_dir}:{os.environ['PATH']}"}

    # Retired WSLg GUI fails closed by default (both normal and --dry-run) for all profiles.
    for extra_args in ([], ["--dry-run"]):
        retired = subprocess.run(
            [bash_exe, str(open_script), *extra_args],
            env={**env, "ORCA_WSL_GUI_BIN": str(stub_orca_ide), "DISPLAY": ":0"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert retired.returncode == 1
        assert "retired and masked" in retired.stderr
        assert "127.0.0.1:16768" in retired.stderr
        assert "ORCA_ALLOW_RETIRED_WSLG_GUI=1" in retired.stderr

    # Explicit break-glass dry-run succeeds with stub orca-ide binary and isolated profile.
    break_glass = {**env, "ORCA_ALLOW_RETIRED_WSLG_GUI": "1"}
    dry_ok = subprocess.run(
        [bash_exe, str(open_script), "--dry-run"],
        env={**break_glass, "ORCA_WSL_GUI_BIN": str(stub_orca_ide)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_ok.returncode == 0, dry_ok.stderr
    assert "OPEN_ORCA_WSL_DRY_RUN_OK=1" in dry_ok.stdout

    # Under explicit break-glass, regular launch delegates the isolated profile to the desktop.
    stub_orca_ide.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$ORCA_USER_DATA_PATH" "$@"\nexit 7\n',
        encoding="utf-8",
    )
    gui = subprocess.run(  # noqa: S603
        [bash_exe, str(open_script)],
        env={**break_glass, "ORCA_WSL_GUI_BIN": str(stub_orca_ide), "DISPLAY": ":0"},
        capture_output=True,
        text=True,
        check=False,
    )
    profile = str(fake_home / ".config/orca-wsl-gui")
    assert gui.returncode == 7
    assert gui.stdout.splitlines() == [profile, f"--user-data-dir={profile}"]

    scaled = subprocess.run(
        [bash_exe, str(open_script), "--scale", "1.75"],
        env={**break_glass, "ORCA_WSL_GUI_BIN": str(stub_orca_ide), "DISPLAY": ":0"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert scaled.returncode == 7
    assert scaled.stdout.splitlines() == [
        profile,
        "--ozone-platform=x11",
        "--force-device-scale-factor=1.75",
        f"--user-data-dir={profile}",
    ]
    for boundary in ("0.5", "4.0"):
        preview = subprocess.run(
            [bash_exe, str(open_script), "--dry-run", "--scale", boundary],
            env={**break_glass, "ORCA_WSL_GUI_BIN": str(stub_orca_ide)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert (
            preview.returncode == 0 and f"--force-device-scale-factor={boundary}" in preview.stdout
        )
    wayland_env = {
        **break_glass,
        "ORCA_WSL_GUI_BIN": str(stub_orca_ide),
        "WAYLAND_DISPLAY": "wayland-0",
    }
    for args, expected in (([], 7), (["--scale", "1.75"], 1)):
        launch = subprocess.run(
            [bash_exe, str(open_script), *args], env=wayland_env, capture_output=True, text=True
        )
        assert launch.returncode == expected
        if args:
            assert "DISPLAY" in launch.stderr
    for args in (
        [],
        ["0.00"],
        ["-1"],
        ["NaN"],
        ["999"],
        ["0.0001"],
        ["1 --other"],
        ["1", "--scale", "2"],
    ):
        invalid = subprocess.run(
            [bash_exe, str(open_script), "--dry-run", "--scale", *args],
            env=break_glass,
            capture_output=True,
            text=True,
            check=False,
        )
        assert invalid.returncode == 2 and "--scale" in invalid.stderr

    # Sharing ~/.config/orca fails closed even with break-glass set.
    bad_prof = subprocess.run(
        [bash_exe, str(open_script), "--dry-run"],
        env={
            **break_glass,
            "ORCA_WSL_GUI_BIN": str(stub_orca_ide),
            "ORCA_WSL_GUI_PROFILE": str(fake_home / ".config" / "orca"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_prof.returncode != 0
    assert "refusing shared headless orca-serve profile" in bad_prof.stderr

    # GNOME /usr/bin/orca fails closed under break-glass.
    bad_bin = subprocess.run(
        [bash_exe, str(open_script), "--dry-run"],
        env={**break_glass, "ORCA_WSL_GUI_BIN": "/usr/bin/orca"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_bin.returncode != 0
    assert "refusing Linux GNOME screen reader" in bad_bin.stderr

    # Missing/non-executable GUI binary fails closed even in --dry-run under break-glass.
    missing_bin = subprocess.run(
        [bash_exe, str(open_script), "--dry-run"],
        env={**break_glass, "ORCA_WSL_GUI_BIN": str(tmp_path / "does-not-exist")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_bin.returncode != 0
    assert "GUI binary is missing or not executable" in missing_bin.stderr


def test_convergence_systemd_unit_allowlisted_and_refreshes_tracking_manifest() -> None:
    """Convergence stays tracked and strict. All unit deployment goes to Release Ops."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    prod_sync_body = _extract_just_unix_recipe(just_text, "prod-sync")
    assert "docker/systemd/*)" in prod_sync_body
    assert "systemctl enable" not in prod_sync_body
    assert "systemctl daemon-reload" not in prod_sync_body
    assert (REPO_ROOT / "docker/systemd/tier0-multi-runtime-convergence.timer").is_file()

    svc_text = (
        REPO_ROOT / "docker" / "systemd" / "tier0-multi-runtime-convergence.service"
    ).read_text(encoding="utf-8")
    assert "scripts/run_multi_runtime_convergence.py" in svc_text
    assert "scripts/build_sota_tracking_manifest.py --strict" in svc_text


def test_workflow_unpinned_actions_allows_same_repo_refs_and_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only existing same-repo reusable workflows pass; actions, @sha & traversal fail closed."""
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    action_dir = tmp_path / ".github" / "actions" / "foo"
    action_dir.mkdir(parents=True)
    (action_dir / "action.yml").write_text("name: helper\nruns:\n  using: composite\n", "utf-8")
    (tmp_path / "outside.yml").write_text("name: outside\n", "utf-8")

    pinned_sha = "3d3c42e5aac5ba805825da76410c181273ba90b1"
    shard_wf = wf_dir / "_pytest-shard.yml"
    shard_wf.write_text(
        textwrap.dedent(
            f"""\
            name: Reusable Shard
            on:
              workflow_call:
            permissions: {{}}
            jobs:
              shard:
                runs-on: ubuntu-latest
                permissions:
                  contents: read
                steps:
                  - uses: actions/checkout@{pinned_sha}
            """
        ),
        encoding="utf-8",
    )

    # 1. Valid same-repo reusable workflow refs (both ./ and $/) pass ONLY at job level;
    #    non-workflow_call callees, step-level calls, actions, @sha & traversal fail closed.
    security_wf = wf_dir / "security.yml"
    security_wf.write_text(
        textwrap.dedent(
            f"""\
            name: Security
            on:
              push:
                branches: [main]
              pull_request:
            permissions: {{}}
            jobs:
              scan:
                runs-on: ubuntu-latest
                steps:
                  - uses: actions/checkout@{pinned_sha}
            """
        ),
        encoding="utf-8",
    )
    assert track_mod._is_valid_same_repo_uses(
        "./.github/workflows/_pytest-shard.yml", tmp_path, call_site="job"
    )
    assert track_mod._is_valid_same_repo_uses(
        "$/.github/workflows/_pytest-shard.yml", tmp_path, call_site="job"
    )
    for bad_ref in (
        "actions/checkout@v4",
        "./.github/actions/foo",
        "$/.github/actions/foo",
        "./../outside.yml",
        "$/../outside.yml",
        "./.github/workflows/../actions/foo",
        "$/.github/workflows/../actions/foo",
        "./.github/workflows/missing.yml",
        "$/.github/workflows/missing.yml",
        "./.github/workflows/security.yml",
        "$/.github/workflows/security.yml",
        "seathatflowsinourveins/noesis/.github/workflows/security.yml",
        "./.github/workflows/_pytest-shard.yml@main",
        "$/.github/workflows/_pytest-shard.yml@main",
        f"./.github/workflows/_pytest-shard.yml@{pinned_sha}",
        f"$/.github/workflows/_pytest-shard.yml@{pinned_sha}",
        "./outside.yml",
        "$/outside.yml",
    ):
        assert not track_mod._is_valid_same_repo_uses(bad_ref, tmp_path, call_site="job"), bad_ref

    for step_ref in (
        "./.github/workflows/_pytest-shard.yml",
        "$/.github/workflows/_pytest-shard.yml",
        "seathatflowsinourveins/noesis/.github/workflows/_pytest-shard.yml",
        f"./.github/workflows/_pytest-shard.yml@{pinned_sha}",
        f"$/.github/workflows/_pytest-shard.yml@{pinned_sha}",
    ):
        assert not track_mod._is_valid_same_repo_uses(step_ref, tmp_path, call_site="step"), (
            step_ref
        )

    # Callee trigger variants (YAML 1.2 exact `on` key + strict GitHub event schema).
    assert yaml.safe_load("on: 1") == {True: 1}
    assert track_mod._load_yaml12("on: 1") == {"on": 1}

    for fname, body, expected_ok in (
        ("callee-str.yml", "name: S\non: workflow_call\npermissions: {}\njobs: {}\n", True),
        (
            "callee-str-dbl.yml",
            'name: SD\n"on": workflow_call\npermissions: {}\njobs: {}\n',
            True,
        ),
        (
            "callee-str-sgl.yml",
            "name: SS\n'on': workflow_call\npermissions: {}\njobs: {}\n",
            True,
        ),
        (
            "callee-list.yml",
            "name: L\non: [push, workflow_call]\npermissions: {}\njobs: {}\n",
            True,
        ),
        (
            "callee-dict.yml",
            "name: D\non:\n  workflow_call:\npermissions: {}\njobs: {}\n",
            True,
        ),
        (
            "callee-dict-empty.yml",
            "name: DE\non:\n  workflow_call: {}\npermissions: {}\njobs: {}\n",
            True,
        ),
        (
            "callee-dict-schedule.yml",
            "name: DS\non:\n  schedule:\n    - cron: '0 0 * * *'\n  workflow_call:\n"
            "permissions: {}\njobs: {}\n",
            True,
        ),
        ("callee-push.yml", "name: P\non: [push]\npermissions: {}\njobs: {}\n", False),
        (
            "callee-pr.yml",
            "name: PR\non:\n  pull_request: {}\npermissions: {}\njobs: {}\n",
            False,
        ),
        ("callee-null.yml", "name: N\non: null\npermissions: {}\njobs: {}\n", False),
        (
            "callee-quoted-null.yml",
            'name: Q\n"on": null\ntrue: workflow_call\npermissions: {}\njobs: {}\n',
            False,
        ),
        (
            "callee-true-key.yml",
            "name: TK\ntrue:\n  workflow_call:\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-yes-key.yml",
            "name: YK\nyes:\n  workflow_call:\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-upper-on.yml",
            "name: UO\nON:\n  workflow_call:\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-one-key.yml",
            "name: OK\n1:\n  workflow_call:\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-bool-tag-on.yml",
            'name: BT\n!!bool "on":\n  workflow_call:\npermissions: {}\njobs: {}\n',
            False,
        ),
        (
            "callee-list-int.yml",
            "name: LI\non: [workflow_call, 123]\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-list-bool.yml",
            "name: LB\non: [workflow_call, true]\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-list-null.yml",
            "name: LN\non: [workflow_call, null]\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-list-empty-str.yml",
            'name: LE\non: [workflow_call, ""]\npermissions: {}\njobs: {}\n',
            False,
        ),
        (
            "callee-dict-call-list.yml",
            "name: DCL\non:\n  workflow_call: []\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-dict-call-bool.yml",
            "name: DCB\non:\n  workflow_call: true\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-dict-call-str.yml",
            'name: DCS\non:\n  workflow_call: "bad"\npermissions: {}\njobs: {}\n',
            False,
        ),
        (
            "callee-dict-true-key.yml",
            "name: DTK\non:\n  true: {}\n  workflow_call:\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-dup-on.yml",
            "name: DUP\non: [push]\non: workflow_call\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-merge-top.yml",
            "name: MT\n<<: {on: workflow_call}\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-merge-nested.yml",
            "name: MN\non:\n  <<: {workflow_call: null}\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-anchor-alias.yml",
            "name: AA\non:\n  workflow_call:\n    inputs:\n      a: &inp\n"
            "        type: string\n      b: *inp\npermissions: {}\njobs: {}\n",
            True,
        ),
        (
            "callee-typo-list.yml",
            "name: TL\non: [workflow_call, workflow_dispach]\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-typo-map.yml",
            "name: TM\non:\n  workflow_dispach: {}\n  workflow_call: {}\n"
            "permissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-sched-empty.yml",
            "name: SE\non:\n  schedule: [{}]\n  workflow_call: {}\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-wc-inputs-int.yml",
            "name: WI\non:\n  workflow_call:\n    inputs: 123\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-wc-outputs-int.yml",
            "name: WO\non:\n  workflow_call:\n    outputs: 123\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-wc-secrets-int.yml",
            "name: WS\non:\n  workflow_call:\n    secrets: 123\npermissions: {}\njobs: {}\n",
            False,
        ),
        (
            "callee-wc-unknown.yml",
            "name: WU\non:\n  workflow_call:\n    unknown: {}\npermissions: {}\njobs: {}\n",
            False,
        ),
        ("callee-bad-yaml.yml", "name: B\non: [unclosed\n", False),
    ):
        (wf_dir / fname).write_text(body, encoding="utf-8")
        assert (
            track_mod._is_valid_same_repo_uses(
                f"./.github/workflows/{fname}", tmp_path, call_site="job"
            )
            is expected_ok
        ), fname
        assert not track_mod._is_valid_same_repo_uses(
            f"./.github/workflows/{fname}", tmp_path, call_site="step"
        ), fname
        (wf_dir / fname).unlink()

    # 2. End-to-end audit on valid callers passes with 0 workflow_unpinned_actions violations.
    caller_wf = wf_dir / "caller.yml"
    caller_wf.write_text(
        textwrap.dedent(
            """\
            name: Caller
            on: [pull_request]
            permissions: {}
            jobs:
              a:
                uses: ./.github/workflows/_pytest-shard.yml
              b:
                uses: $/.github/workflows/_pytest-shard.yml
            """
        ),
        encoding="utf-8",
    )
    _gh, violations = track_mod._audit_github_automation(tmp_path, offline=True)
    unpinned_viols = [v for v in violations if v.startswith("workflow_unpinned_actions:")]
    assert unpinned_viols == [], unpinned_viols

    # 3. Unpinned externals, local actions, non-workflow_call callees, step-level reusable
    #    workflow calls, missing workflows, traversal, and @40-hex local refs (job & step)
    #    must NEVER fall through to external SHA approval and MUST all fail closed.
    bad_caller = wf_dir / "bad-caller.yml"
    bad_caller.write_text(
        textwrap.dedent(
            f"""\
            name: Bad Caller
            on: [pull_request]
            permissions: {{}}
            jobs:
              ext:
                runs-on: ubuntu-latest
                steps:
                  - uses: actions/checkout@v4
                  - uses: ./.github/actions/foo
                  - uses: ./.github/workflows/_pytest-shard.yml
                  - uses: $/.github/workflows/_pytest-shard.yml
                  - uses: seathatflowsinourveins/noesis/.github/workflows/_pytest-shard.yml
                  - uses: ./.github/workflows/_pytest-shard.yml@{pinned_sha}
                  - uses: $/.github/workflows/_pytest-shard.yml@{pinned_sha}
              non_reusable_rel:
                uses: ./.github/workflows/security.yml
              non_reusable_self:
                uses: $/.github/workflows/security.yml
              non_reusable_slug:
                uses: seathatflowsinourveins/noesis/.github/workflows/security.yml
              missing:
                uses: ./.github/workflows/missing.yml
              trav:
                uses: ./../outside.yml
              sha_local:
                uses: ./.github/workflows/_pytest-shard.yml@{pinned_sha}
            """
        ),
        encoding="utf-8",
    )
    _gh2, violations2 = track_mod._audit_github_automation(tmp_path, offline=True)
    expected_bad_refs = (
        "actions/checkout@v4",
        "./.github/actions/foo",
        "./.github/workflows/_pytest-shard.yml",
        "$/.github/workflows/_pytest-shard.yml",
        "seathatflowsinourveins/noesis/.github/workflows/_pytest-shard.yml",
        f"./.github/workflows/_pytest-shard.yml@{pinned_sha}",
        f"$/.github/workflows/_pytest-shard.yml@{pinned_sha}",
        "./.github/workflows/security.yml",
        "$/.github/workflows/security.yml",
        "seathatflowsinourveins/noesis/.github/workflows/security.yml",
        "./.github/workflows/missing.yml",
        "./../outside.yml",
    )
    assert any(
        v.startswith("workflow_unpinned_actions:bad-caller.yml:")
        and all(ref in v for ref in expected_bad_refs)
        for v in violations2
    ), violations2

    # 4. Unpinned external action inside _pytest-shard.yml itself is still caught.
    bad_caller.unlink()
    shard_orig = shard_wf.read_text(encoding="utf-8")
    shard_wf.write_text(
        shard_orig.replace(f"actions/checkout@{pinned_sha}", "actions/checkout@v4"),
        encoding="utf-8",
    )
    _gh3, violations3 = track_mod._audit_github_automation(tmp_path, offline=True)
    assert any(
        v.startswith("workflow_unpinned_actions:_pytest-shard.yml:") and "actions/checkout@v4" in v
        for v in violations3
    ), violations3

    # 5. Redirected/non-regular workflows, symlinked ancestors & redirected callees fail closed.
    shard_wf.write_text(shard_orig, encoding="utf-8")
    outside_callee = tmp_path / "outside-reusable.yml"
    outside_callee.write_text(shard_orig, encoding="utf-8")
    (wf_dir / "nonregular-dir.yml").mkdir()
    try:
        (wf_dir / "_symlink-outside-callee.yml").symlink_to(outside_callee)
        (wf_dir / "_symlink-inrepo-callee.yml").symlink_to(shard_wf)
        (wf_dir / "multi-model-sota.yml").symlink_to(outside_callee)
    except OSError as exc:
        if os.name == "nt":
            pytest.skip(f"symlinks unavailable: {exc}")
        raise

    for link_ref in (
        "./.github/workflows/_symlink-outside-callee.yml",
        "./.github/workflows/_symlink-inrepo-callee.yml",
    ):
        assert not track_mod._is_valid_same_repo_uses(link_ref, tmp_path, call_site="job")

    (wf_dir / "symlink-caller.yml").write_text(
        "name: Symlink Caller\non: [pull_request]\npermissions: {}\njobs:\n"
        "  a:\n    uses: ./.github/workflows/_symlink-outside-callee.yml\n"
        "  b:\n    uses: ./.github/workflows/_symlink-inrepo-callee.yml\n",
        encoding="utf-8",
    )
    _gh4, violations4 = track_mod._audit_github_automation(tmp_path, offline=True)
    for expected in (
        "redirected_workflow_path:nonregular-dir.yml",
        "redirected_workflow_path:_symlink-outside-callee.yml",
        "redirected_workflow_path:_symlink-inrepo-callee.yml",
        "redirected_workflow_path:multi-model-sota.yml",
        "retired_workflow:multi-model-sota.yml",
    ):
        assert expected in violations4, violations4
    assert any(
        v.startswith("workflow_unpinned_actions:symlink-caller.yml:")
        and "./.github/workflows/_symlink-outside-callee.yml" in v
        and "./.github/workflows/_symlink-inrepo-callee.yml" in v
        for v in violations4
    ), violations4

    outside_gh = tmp_path / "outside_gh"
    (outside_gh / "workflows").mkdir(parents=True)
    (outside_gh / "rulesets").mkdir(parents=True)
    (outside_gh / "workflows" / "_pytest-shard.yml").write_text(shard_orig, encoding="utf-8")
    shutil.copy2(
        REPO_ROOT / ".github" / "rulesets" / "protect-main.json",
        outside_gh / "rulesets" / "protect-main.json",
    )
    outside_gh_resolved = outside_gh.resolve()
    orig_read_text = Path.read_text

    def _forbid_outside_gh_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.resolve().is_relative_to(outside_gh_resolved):
            raise AssertionError(f"Redirected .github ancestor path was read: {self}")
        return orig_read_text(self, *args, **kwargs)

    for name, parent_rel, link_target in (
        ("anc_wf", Path(".github/workflows"), outside_gh / "workflows"),
        ("anc_gh", Path(".github"), outside_gh),
    ):
        anc_repo = tmp_path / name
        (anc_repo / parent_rel).parent.mkdir(parents=True, exist_ok=True)
        (anc_repo / parent_rel).symlink_to(link_target, target_is_directory=True)
        with monkeypatch.context() as mp:
            mp.setattr(Path, "read_text", _forbid_outside_gh_read)
            assert not track_mod._is_valid_same_repo_uses(
                "./.github/workflows/_pytest-shard.yml", anc_repo, call_site="job"
            )
            _gh_a, viols_a = track_mod._audit_github_automation(anc_repo, offline=True)
        assert "redirected_github_workflows_dir" in viols_a, viols_a
        if name == "anc_gh":
            assert "redirected_protect_main_ruleset_path" in viols_a, viols_a
            assert _gh_a["protect_main_ruleset_present"] is False
            assert _gh_a["protect_main_ruleset_active_ok"] is False


def test_strict_cli_rejects_non_workflow_call_job_and_step_reusable_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline --strict CLI exits non-zero for job->security.yml and step->_pytest-shard.yml."""

    def _clone_repo(dest: Path) -> bool:
        dest.mkdir(parents=True, exist_ok=True)
        try:
            for entry in REPO_ROOT.iterdir():
                if entry.name == ".github":
                    continue
                (dest / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
            gh_dir = dest / ".github"
            gh_dir.mkdir()
            for entry in (REPO_ROOT / ".github").iterdir():
                if entry.name in {"workflows", "rulesets"}:
                    shutil.copytree(entry, gh_dir / entry.name)
                else:
                    (gh_dir / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
            return True
        except OSError:
            shutil.rmtree(dest)
            for rel_file in (
                *track_mod.CANONICAL_REPO_MANIFESTS,
                "AGENTS.md",
                "CLAUDE.md",
                ".mcp.json",
                "opencode.json",
                "upstream-map.toml",
                "justfile",
                "orca.yaml",
                "src/tier0_sota/risk.py",
                ".claude/settings.json",
                ".claude/mcp-lanes/research-plugins.mcp.json",
                ".codex/config.toml",
                ".gemini/settings.json",
                ".pi/mcp.json",
                ".github/rulesets/protect-main.json",
            ):
                dst = dest / rel_file
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / rel_file, dst)
            for rel_dir in (".claude/agents", ".codex/agents", ".omp/agents", ".github/workflows"):
                shutil.copytree(REPO_ROOT / rel_dir, dest / rel_dir)
            return False

    fixtures: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        (
            "job-non-reusable",
            textwrap.dedent(
                """\
                name: Bad Job Call
                on: [pull_request]
                permissions: {}
                jobs:
                  bad_rel:
                    uses: ./.github/workflows/security.yml
                  bad_self:
                    uses: $/.github/workflows/security.yml
                  bad_slug:
                    uses: seathatflowsinourveins/noesis/.github/workflows/security.yml
                """
            ),
            (
                "./.github/workflows/security.yml",
                "$/.github/workflows/security.yml",
                "seathatflowsinourveins/noesis/.github/workflows/security.yml",
            ),
        ),
        (
            "step-reusable",
            textwrap.dedent(
                """\
                name: Bad Step Call
                on: [pull_request]
                permissions: {}
                jobs:
                  bad_steps:
                    runs-on: ubuntu-latest
                    steps:
                      - uses: ./.github/workflows/_pytest-shard.yml
                      - uses: $/.github/workflows/_pytest-shard.yml
                      - uses: seathatflowsinourveins/noesis/.github/workflows/_pytest-shard.yml
                """
            ),
            (
                "./.github/workflows/_pytest-shard.yml",
                "$/.github/workflows/_pytest-shard.yml",
                "seathatflowsinourveins/noesis/.github/workflows/_pytest-shard.yml",
            ),
        ),
    )

    for case_name, bad_wf_yaml, expected_refs in fixtures:
        repo_copy = tmp_path / case_name
        full_baseline = _clone_repo(repo_copy)
        cli_args = [
            "--repo-root",
            str(repo_copy),
            "--offline",
            "--strict",
            "--json",
            "--output",
            "",
        ]
        if full_baseline:
            base_rc, base_out, base_err = _run_strict_cli_isolated(
                cli_args, monkeypatch=monkeypatch, capsys=capsys
            )
            assert base_rc == 0, (case_name, base_out, base_err)
            base_doc = json.loads(base_out)
            assert base_doc["ok"] is True
            assert base_doc["sota_policy_violations"] == []

        (repo_copy / ".github" / "workflows" / "bad-fixture.yml").write_text(
            bad_wf_yaml, encoding="utf-8"
        )
        rc, out, err = _run_strict_cli_isolated(cli_args, monkeypatch=monkeypatch, capsys=capsys)
        assert rc == 1, (case_name, out, err)
        doc = json.loads(out)
        assert doc["ok"] is False
        viols = doc["sota_policy_violations"]
        if full_baseline:
            assert len(viols) == 1, (case_name, viols)
        assert any(
            v.startswith("workflow_unpinned_actions:bad-fixture.yml:")
            and all(ref in v for ref in expected_refs)
            for v in viols
        ), (case_name, viols)

    # Offline --strict CLI passes regular compounding-sota-audit.yml and rejects a symlink
    # to a byte-identical outside file before reading it.
    redir_repo = tmp_path / "redirected-compounding-audit"
    redir_full = _clone_repo(redir_repo)
    redir_cli_args = [
        "--repo-root",
        str(redir_repo),
        "--offline",
        "--strict",
        "--json",
        "--output",
        "",
    ]
    if redir_full:
        reg_rc, reg_out, reg_err = _run_strict_cli_isolated(
            redir_cli_args, monkeypatch=monkeypatch, capsys=capsys
        )
        assert reg_rc == 0, reg_out + reg_err
        assert json.loads(reg_out)["ok"] is True

    wf_target = redir_repo / ".github" / "workflows" / "compounding-sota-audit.yml"
    outside_copy = tmp_path / "outside-compounding-sota-audit.yml"
    outside_copy.write_bytes(wf_target.read_bytes())
    wf_target.unlink()
    try:
        wf_target.symlink_to(outside_copy)
    except OSError as exc:
        if os.name == "nt":
            pytest.skip(f"symlinks unavailable: {exc}")
        raise

    outside_resolved = outside_copy.resolve()
    orig_read_text = Path.read_text

    def _forbid_outside_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.resolve() == outside_resolved:
            raise AssertionError(f"Redirected workflow target was read: {self}")
        return orig_read_text(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", _forbid_outside_read)
        redir_rc, redir_out, redir_err = _run_strict_cli_isolated(
            redir_cli_args, monkeypatch=mp, capsys=capsys
        )
    assert redir_rc == 1, redir_out + redir_err
    redir_doc = json.loads(redir_out)
    assert redir_doc["ok"] is False
    redir_viols = redir_doc["sota_policy_violations"]
    assert "redirected_workflow_path:compounding-sota-audit.yml" in redir_viols, redir_viols

    # F3: Permissions-only compounding-sota-audit.yml fails strict CLI structure check.
    trunc_repo = tmp_path / "truncated-compounding-audit"
    _clone_repo(trunc_repo)
    (trunc_repo / ".github" / "workflows" / "compounding-sota-audit.yml").write_text(
        "permissions: {}\n", encoding="utf-8"
    )
    trunc_rc, trunc_out, trunc_err = _run_strict_cli_isolated(
        ["--repo-root", str(trunc_repo), "--offline", "--strict", "--json", "--output", ""],
        monkeypatch=monkeypatch,
        capsys=capsys,
    )
    assert trunc_rc == 1, trunc_out + trunc_err
    trunc_doc = json.loads(trunc_out)
    assert trunc_doc["ok"] is False
    trunc_viols = trunc_doc["sota_policy_violations"]
    assert "invalid_workflow_structure:compounding-sota-audit.yml" in trunc_viols, trunc_viols

    # F1: Invalid regular snapshot fails closed, and redirected/non-regular protect-main.json
    #     (external leaf, repo-relative leaf, non-regular dir, rulesets parent, .github ancestor)
    #     fails strict CLI, standalone convergence (empty proc paths), and the shared snapshot
    #     check with zero reads of any redirected target.
    bad_reg_repo = tmp_path / "rs-invalid-regular"
    _clone_repo(bad_reg_repo)
    (bad_reg_repo / ".github" / "rulesets" / "protect-main.json").write_text("{}\n", "utf-8")
    bad_reg_rc, bad_reg_out, bad_reg_err = _run_strict_cli_isolated(
        ["--repo-root", str(bad_reg_repo), "--offline", "--strict", "--json", "--output", ""],
        monkeypatch=monkeypatch,
        capsys=capsys,
    )
    assert bad_reg_rc == 1, bad_reg_out + bad_reg_err
    bad_reg_doc = json.loads(bad_reg_out)
    assert bad_reg_doc["ok"] is False
    assert bad_reg_doc["github_automation"]["protect_main_ruleset_present"] is True
    assert bad_reg_doc["github_automation"]["protect_main_ruleset_active_ok"] is False
    bad_reg_conv = conv_mod.run_repo_parity_audit(bad_reg_repo, proc_net_paths=())
    assert bad_reg_conv["ok"] is False
    assert bad_reg_conv["checks"]["github_governance_and_cli_lifecycle"]["ruleset_ok"] is False

    for rs_case in ("ext_leaf", "repo_rel_leaf", "nonregular_dir", "rulesets_dir", "gh_ancestor"):
        rs_repo = tmp_path / f"rs-{rs_case}"
        _clone_repo(rs_repo)
        rs_file = rs_repo / ".github" / "rulesets" / "protect-main.json"
        rs_bytes = rs_file.read_bytes()
        forbidden_roots: list[Path] = []
        try:
            if rs_case == "ext_leaf":
                ext_target = tmp_path / f"outside-{rs_case}.json"
                ext_target.write_bytes(rs_bytes)
                rs_file.unlink()
                rs_file.symlink_to(ext_target)
                forbidden_roots.append(ext_target.resolve())
            elif rs_case == "repo_rel_leaf":
                rel_copy = rs_repo / "policy-copy.json"
                rel_copy.write_bytes(rs_bytes)
                rs_file.unlink()
                rs_file.symlink_to(Path("../../policy-copy.json"))
                forbidden_roots.append(rel_copy.resolve())
            elif rs_case == "nonregular_dir":
                rs_file.unlink()
                rs_file.mkdir()
                forbidden_roots.append(rs_file.resolve())
            elif rs_case == "rulesets_dir":
                ext_dir = tmp_path / f"outside-rulesets-{rs_case}"
                shutil.move(str(rs_repo / ".github" / "rulesets"), str(ext_dir))
                (rs_repo / ".github" / "rulesets").symlink_to(ext_dir, target_is_directory=True)
                forbidden_roots.append(ext_dir.resolve())
            else:
                ext_gh = tmp_path / f"outside-gh-{rs_case}"
                shutil.move(str(rs_repo / ".github"), str(ext_gh))
                (rs_repo / ".github").symlink_to(ext_gh, target_is_directory=True)
                forbidden_roots.append(ext_gh.resolve())
        except OSError as exc:
            if os.name == "nt":
                pytest.skip(f"symlinks unavailable: {exc}")
            raise

        def _forbid_rs_read(
            self: Path,
            *args: Any,
            _roots: list[Path] = forbidden_roots,
            _case: str = rs_case,
            **kwargs: Any,
        ) -> str:
            res = self.resolve()
            if any(res == r or res.is_relative_to(r) for r in _roots):
                raise AssertionError(f"Redirected ruleset target was read ({_case}): {self}")
            return orig_read_text(self, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "read_text", _forbid_rs_read)
            rs_rc, rs_out, rs_err = _run_strict_cli_isolated(
                ["--repo-root", str(rs_repo), "--offline", "--strict", "--json", "--output", ""],
                monkeypatch=mp,
                capsys=capsys,
            )
            conv_rs = conv_mod.run_repo_parity_audit(rs_repo, proc_net_paths=())
            snap_p, snap_e = conv_mod.resolve_unredirected_ruleset_snapshot(rs_repo)
        assert rs_rc == 1, (rs_case, rs_out + rs_err)
        rs_doc = json.loads(rs_out)
        assert rs_doc["ok"] is False, rs_case
        assert rs_doc["github_automation"]["protect_main_ruleset_present"] is False, rs_case
        assert rs_doc["github_automation"]["protect_main_ruleset_active_ok"] is False, rs_case
        assert "redirected_protect_main_ruleset_path" in rs_doc["sota_policy_violations"], (
            rs_case,
            rs_doc["sota_policy_violations"],
        )
        assert conv_rs["ok"] is False, rs_case
        conv_gov = conv_rs["checks"]["github_governance_and_cli_lifecycle"]
        assert conv_gov["ruleset_ok"] is False, rs_case
        assert "redirected_protect_main_ruleset_path" in conv_gov["ruleset_errors"], (
            rs_case,
            conv_gov["ruleset_errors"],
        )
        assert snap_p is None and snap_e == "redirected_protect_main_ruleset_path", (
            rs_case,
            snap_p,
            snap_e,
        )


def test_strict_cli_enforces_yaml12_on_key_and_workflow_call_event_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline --strict CLI rejects true:/merge/malformed on: callees and accepts valid ones."""
    repo_copy = tmp_path / "repo"
    repo_copy.mkdir(parents=True, exist_ok=True)
    full_baseline = True
    try:
        for entry in REPO_ROOT.iterdir():
            if entry.name == ".github":
                continue
            (repo_copy / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        gh_dir = repo_copy / ".github"
        gh_dir.mkdir()
        for entry in (REPO_ROOT / ".github").iterdir():
            if entry.name in {"workflows", "rulesets"}:
                shutil.copytree(entry, gh_dir / entry.name)
            else:
                (gh_dir / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    except OSError:
        full_baseline = False
        shutil.rmtree(repo_copy)
        for rel_file in (
            *track_mod.CANONICAL_REPO_MANIFESTS,
            "AGENTS.md",
            "CLAUDE.md",
            ".mcp.json",
            "opencode.json",
            "upstream-map.toml",
            "justfile",
            "orca.yaml",
            "src/tier0_sota/risk.py",
            ".claude/settings.json",
            ".claude/mcp-lanes/research-plugins.mcp.json",
            ".codex/config.toml",
            ".gemini/settings.json",
            ".pi/mcp.json",
            ".github/rulesets/protect-main.json",
        ):
            dst = repo_copy / rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / rel_file, dst)
        for rel_dir in (".claude/agents", ".codex/agents", ".omp/agents", ".github/workflows"):
            shutil.copytree(REPO_ROOT / rel_dir, repo_copy / rel_dir)

    wf_dir = repo_copy / ".github" / "workflows"
    caller_path = wf_dir / "caller-fixture.yml"
    callee_path = wf_dir / "callee-fixture.yml"
    caller_path.write_text(
        textwrap.dedent(
            """\
            name: Caller Fixture
            on: [pull_request]
            permissions: {}
            jobs:
              call_rel:
                uses: ./.github/workflows/callee-fixture.yml
              call_self:
                uses: $/.github/workflows/callee-fixture.yml
            """
        ),
        encoding="utf-8",
    )

    cli_args = [
        "--repo-root",
        str(repo_copy),
        "--offline",
        "--strict",
        "--json",
        "--output",
        "",
    ]

    expected_refs = (
        "./.github/workflows/callee-fixture.yml",
        "$/.github/workflows/callee-fixture.yml",
    )

    # Invalid YAML 1.1 merge-key callees fail both callee YAML load and caller uses validation.
    invalid_yaml_callees: tuple[tuple[str, str], ...] = (
        ("merge-top-level", "name: C\n<<: {on: workflow_call}\npermissions: {}\njobs: {}\n"),
        (
            "merge-nested-on",
            "name: C\non:\n  <<: {workflow_call: null}\npermissions: {}\njobs: {}\n",
        ),
        (
            "merge-explicit-tag",
            "name: C\n!!merge <<: {on: workflow_call}\npermissions: {}\njobs: {}\n",
        ),
    )
    for case_name, callee_yaml in invalid_yaml_callees:
        callee_path.write_text(callee_yaml, encoding="utf-8")
        rc, out, err = _run_strict_cli_isolated(cli_args, monkeypatch=monkeypatch, capsys=capsys)
        assert rc == 1, (case_name, out, err)
        doc = json.loads(out)
        assert doc["ok"] is False, case_name
        viols = doc["sota_policy_violations"]
        if full_baseline:
            assert len(viols) == 2, (case_name, viols)
        assert any(v.startswith("invalid_workflow_yaml:callee-fixture.yml:") for v in viols), (
            case_name,
            viols,
        )
        assert any(
            v.startswith("workflow_unpinned_actions:caller-fixture.yml:")
            and all(ref in v for ref in expected_refs)
            for v in viols
        ), (case_name, viols)

    # Parseable YAML callees with invalid trigger keys, typos, or malformed schedule/workflow_call.
    invalid_callees: tuple[tuple[str, str], ...] = (
        ("literal-true-key", "name: C\ntrue:\n  workflow_call:\npermissions: {}\njobs: {}\n"),
        ("literal-yes-key", "name: C\nyes:\n  workflow_call:\npermissions: {}\njobs: {}\n"),
        ("literal-upper-on", "name: C\nON:\n  workflow_call:\npermissions: {}\njobs: {}\n"),
        ("literal-int-one", "name: C\n1:\n  workflow_call:\npermissions: {}\njobs: {}\n"),
        ("list-with-int", "name: C\non: [workflow_call, 123]\npermissions: {}\njobs: {}\n"),
        ("list-with-bool", "name: C\non: [workflow_call, true]\npermissions: {}\njobs: {}\n"),
        ("list-with-null", "name: C\non: [workflow_call, null]\npermissions: {}\njobs: {}\n"),
        ("list-with-empty", 'name: C\non: [workflow_call, ""]\npermissions: {}\njobs: {}\n'),
        (
            "list-typo-event",
            "name: C\non: [workflow_call, workflow_dispach]\npermissions: {}\njobs: {}\n",
        ),
        ("list-schedule", "name: C\non: [schedule, workflow_call]\npermissions: {}\njobs: {}\n"),
        ("dict-call-list", "name: C\non:\n  workflow_call: []\npermissions: {}\njobs: {}\n"),
        ("dict-call-bool", "name: C\non:\n  workflow_call: true\npermissions: {}\njobs: {}\n"),
        ("dict-call-str", 'name: C\non:\n  workflow_call: "bad"\npermissions: {}\njobs: {}\n'),
        (
            "dict-bool-key",
            "name: C\non:\n  true: {}\n  workflow_call:\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-typo-event",
            "name: C\non:\n  workflow_dispach: {}\n  workflow_call: {}\n"
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-empty-entry",
            "name: C\non:\n  schedule: [{}]\n  workflow_call: {}\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-empty-cron",
            'name: C\non:\n  schedule:\n    - cron: ""\n  workflow_call: {}\n'
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-int-cron",
            "name: C\non:\n  schedule:\n    - cron: 123\n  workflow_call: {}\n"
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-bad-key",
            'name: C\non:\n  schedule:\n    - foo: "* * * * *"\n  workflow_call: {}\n'
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-extra-key",
            'name: C\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n      foo: "bar"\n'
            "  workflow_call: {}\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-tz-int",
            'name: C\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n      timezone: 123\n'
            "  workflow_call: {}\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-tz-empty",
            'name: C\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n      timezone: ""\n'
            "  workflow_call: {}\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-tz-only",
            'name: C\non:\n  schedule:\n    - timezone: "America/New_York"\n'
            "  workflow_call: {}\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-inputs-int",
            "name: C\non:\n  workflow_call:\n    inputs: 123\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-input-missing-type",
            "name: C\non:\n  workflow_call:\n    inputs:\n      label:\n"
            "        required: false\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-input-null-spec",
            "name: C\non:\n  workflow_call:\n    inputs:\n      label:\n"
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-input-empty-spec",
            "name: C\non:\n  workflow_call:\n    inputs:\n      label: {}\n"
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-input-bad-type-choice",
            "name: C\non:\n  workflow_call:\n    inputs:\n      label:\n"
            "        required: false\n        type: choice\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-outputs-int",
            "name: C\non:\n  workflow_call:\n    outputs: 123\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-secrets-int",
            "name: C\non:\n  workflow_call:\n    secrets: 123\npermissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-unknown-key",
            "name: C\non:\n  workflow_call:\n    unknown: {}\npermissions: {}\njobs: {}\n",
        ),
    )
    for case_name, callee_yaml in invalid_callees:
        callee_path.write_text(callee_yaml, encoding="utf-8")
        rc, out, err = _run_strict_cli_isolated(cli_args, monkeypatch=monkeypatch, capsys=capsys)
        assert rc == 1, (case_name, out, err)
        doc = json.loads(out)
        assert doc["ok"] is False, case_name
        viols = doc["sota_policy_violations"]
        if full_baseline:
            assert len(viols) == 1, (case_name, viols)
        assert any(
            v.startswith("workflow_unpinned_actions:caller-fixture.yml:")
            and all(ref in v for ref in expected_refs)
            for v in viols
        ), (case_name, viols)

    valid_callees: tuple[tuple[str, str], ...] = (
        ("plain-on-str", "name: C\non: workflow_call\npermissions: {}\njobs: {}\n"),
        ("double-quoted-on-str", 'name: C\n"on": workflow_call\npermissions: {}\njobs: {}\n'),
        ("single-quoted-on-str", "name: C\n'on': workflow_call\npermissions: {}\njobs: {}\n"),
        ("list-valid", "name: C\non: [push, workflow_call]\npermissions: {}\njobs: {}\n"),
        ("dict-null", "name: C\non:\n  workflow_call:\npermissions: {}\njobs: {}\n"),
        ("dict-empty", "name: C\non:\n  workflow_call: {}\npermissions: {}\njobs: {}\n"),
        (
            "dict-schedule-and-call",
            "name: C\non:\n  schedule:\n    - cron: '0 0 * * *'\n  workflow_call:\n"
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-schedule-with-timezone",
            "name: C\non:\n  schedule:\n    - cron: '0 9 * * 1-5'\n"
            "      timezone: 'America/New_York'\n  workflow_call:\n"
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-wc-input-typed-control",
            "name: C\non:\n  workflow_call:\n    inputs:\n      label:\n"
            "        required: false\n        type: string\n"
            "permissions: {}\njobs: {}\n",
        ),
        (
            "dict-anchor-alias-and-full-call",
            "name: C\non:\n  workflow_call:\n    inputs:\n      a: &inp\n"
            "        description: Shared\n        required: true\n        type: string\n"
            "        default: ok\n      b: *inp\n    outputs:\n      res:\n"
            "        description: Out\n        value: ${{ jobs.x.outputs.y }}\n"
            "    secrets:\n      TOK:\n        required: false\n"
            "permissions: {}\njobs: {}\n",
        ),
    )
    if full_baseline:
        for case_name, callee_yaml in valid_callees:
            callee_path.write_text(callee_yaml, encoding="utf-8")
            rc, out, err = _run_strict_cli_isolated(
                cli_args, monkeypatch=monkeypatch, capsys=capsys
            )
            assert rc == 0, (case_name, out, err)
            doc = json.loads(out)
            assert doc["ok"] is True, (case_name, doc["sota_policy_violations"])
            assert doc["sota_policy_violations"] == [], (case_name, doc["sota_policy_violations"])


def test_strict_cli_fails_closed_when_forbidden_live_ports_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Production convergence audit stays 100% fail-closed when forbidden live ports are active."""
    fake_tcp = tmp_path / "proc_net_tcp"
    fake_tcp.write_text(
        "\n".join(
            [
                "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt",
                "   0: 0100007F:0FA1 00000000:0000 0A 00000000:00000000 00:00000000 00000000",
                "   1: 0100007F:1D48 00000000:0000 0A 00000000:00000000 00:00000000 00000000",
                "   2: 0100007F:225C 00000000:0000 0A 00000000:00000000 00:00000000 00000000",
                "   3: 0100007F:225E 00000000:0000 0A 00000000:00000000 00:00000000 00000000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert conv_mod.inspect_passive_live_ports((fake_tcp,)) == [4001, 7496, 8796, 8798]

    orig_run_conv = track_mod.run_convergence_audit

    def _run_conv_with_fake_tcp(
        *,
        repo_root: Path = REPO_ROOT,
        offline: bool = False,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        return orig_run_conv(
            repo_root=repo_root,
            offline=offline,
            output_path=output_path,
            proc_net_paths=(fake_tcp,),
        )

    monkeypatch.setattr(track_mod, "run_convergence_audit", _run_conv_with_fake_tcp)
    capsys.readouterr()
    rc = track_mod.main(["--offline", "--strict", "--json", "--output", ""])
    captured = capsys.readouterr()
    assert rc == 1, captured.out + captured.err
    doc = json.loads(captured.out)
    assert doc["ok"] is False
    assert (
        "convergence_audit_failed:['forbidden_live_ports_active:[4001, 7496, 8796, 8798]']"
        in doc["sota_policy_violations"]
    )


def test_live_strict_tab_manifest_receipt_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live --strict --tab-manifest passes valid fresh receipts and fails closed on invalid ones."""
    orig_run_conv = track_mod.run_convergence_audit
    orig_which = track_mod.shutil.which

    def _isolated_run_conv(
        *,
        repo_root: Path = REPO_ROOT,
        offline: bool = False,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        del offline
        return orig_run_conv(repo_root=repo_root, offline=True, output_path=output_path)

    def _isolated_which(cmd: str) -> str | None:
        if cmd == "gh":
            return None
        return orig_which(cmd)

    def _missing_orca() -> str:
        raise FileNotFoundError("isolated test: no live orca daemon")

    monkeypatch.setattr(track_mod, "run_convergence_audit", _isolated_run_conv)
    monkeypatch.setattr(track_mod.shutil, "which", _isolated_which)
    monkeypatch.setattr(track_mod, "_resolve_orca_executable", _missing_orca)

    worktree_dir = tmp_path / "valid_wt"
    worktree_dir.mkdir()
    other_worktree_dir = tmp_path / "other_wt"
    other_worktree_dir.mkdir()

    now = datetime.now(UTC)
    fresh_ts = now.isoformat()
    stale_ts = (now - timedelta(hours=240)).isoformat()
    future_ts = (now + timedelta(minutes=10)).isoformat()
    head_sha = track_mod._resolve_git_head_sha(REPO_ROOT)
    assert track_mod._FULL_SHA_RE.fullmatch(head_sha) is not None
    other_sha = ("1" if head_sha[0] != "1" else "2") + head_sha[1:]
    empty_sha256 = hashlib.sha256(b"").hexdigest()

    def _write_json_artifact(path: Path, doc: dict[str, Any], *, age_hours: float = 0.0) -> str:
        raw = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
        path.write_bytes(raw)
        if age_hours != 0.0:
            ts = (now - timedelta(hours=age_hours)).timestamp()
            os.utime(path, (ts, ts))
        return hashlib.sha256(raw).hexdigest()

    # Valid passing JSON artifact bound inside worktree.
    artifact_file = worktree_dir / "valid_artifact.json"
    valid_art_sha = _write_json_artifact(
        artifact_file,
        {
            "ok": True,
            "status": "completed",
            "exit_code": 0,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
    )

    # Valid passing JSON artifact outside worktree, bound via matching embedded worktree & tab_id.
    external_bound_art = tmp_path / "external_bound_artifact.json"
    external_bound_sha = _write_json_artifact(
        external_bound_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
    )

    # Genuine valid empty (0-byte) output artifact inside worktree.
    empty_in_wt_file = worktree_dir / "valid_empty.out"
    empty_in_wt_file.write_bytes(b"")

    # Empty (0-byte) output artifact outside worktree.
    empty_outside_wt_file = tmp_path / "outside_empty.out"
    empty_outside_wt_file.write_bytes(b"")

    def _make_tab(**overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "id": "tab-589",
            "title": "Item 589 Track 4A",
            "terminal_handle": "term-589",
            "worktree": str(worktree_dir),
            "pr": 280,
            "framework": "codex",
            "model": "gpt-6.3-astra",
            "sandbox": "workspace-write",
            "effort": "xhigh",
            "bound_skills": ["verification-before-completion"],
            "output_artifact": str(artifact_file),
            "output_artifact_sha256": valid_art_sha,
            "output_artifact_generated_at_utc": fresh_ts,
            "output_artifact_commit_sha": head_sha,
            "output_artifact_ok": True,
            "output_artifact_allow_empty": False,
            "status": "completed",
        }
        base.update(overrides)
        return base

    # Positive control 1: Fresh containing receipt + matching fresh passing JSON output
    # (tested both inside worktree and outside worktree with matching embedded identity).
    for pos_name, tab_overrides in (
        ("valid_in_worktree", {}),
        (
            "valid_external_embedded_identity",
            {
                "output_artifact": str(external_bound_art),
                "output_artifact_sha256": external_bound_sha,
            },
        ),
    ):
        valid_path = tmp_path / f"{pos_name}_tabs.json"
        valid_path.write_text(
            json.dumps({"generated_at_utc": fresh_ts, "tabs": [_make_tab(**tab_overrides)]}) + "\n",
            encoding="utf-8",
        )
        rc, out, err = _run_strict_cli_isolated(
            ["--strict", "--json", "--no-output", "--tab-manifest", str(valid_path)],
            monkeypatch=monkeypatch,
            capsys=capsys,
        )
        assert rc == 0, (pos_name, out + err)
        valid_doc = json.loads(out)
        assert valid_doc["mode"] == "live", pos_name
        assert valid_doc["ok"] is True, (pos_name, valid_doc["sota_policy_violations"])
        assert valid_doc["sota_policy_violations"] == [], pos_name
        assert valid_doc["orca_fleet"]["tab_manifest_present"] is True, pos_name
        assert valid_doc["orca_fleet"]["tab_manifest_ok"] is True, pos_name
        assert valid_doc["orca_fleet"]["tab_errors"] == [], pos_name
        assert valid_doc["orca_fleet"]["tabs_count"] == 1, pos_name

    # Positive control 2: Fresh containing receipt + genuine valid empty (0-byte) output
    # with attested SHA-256, allow_empty=True, ok=True, fresh timestamp/mtime, matching commit,
    # and path bound inside the tab's worktree.
    valid_empty_path = tmp_path / "valid_empty_output_tabs.json"
    valid_empty_path.write_text(
        json.dumps(
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(empty_in_wt_file),
                        output_artifact_sha256=empty_sha256,
                        output_artifact_allow_empty=True,
                        output_artifact_ok=True,
                    )
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    emp_rc, emp_out, emp_err = _run_strict_cli_isolated(
        ["--strict", "--json", "--no-output", "--tab-manifest", str(valid_empty_path)],
        monkeypatch=monkeypatch,
        capsys=capsys,
    )
    assert emp_rc == 0, emp_out + emp_err
    emp_doc = json.loads(emp_out)
    assert emp_doc["mode"] == "live"
    assert emp_doc["ok"] is True, emp_doc["sota_policy_violations"]
    assert emp_doc["orca_fleet"]["tab_manifest_ok"] is True
    assert emp_doc["orca_fleet"]["tab_errors"] == []
    assert emp_doc["orca_fleet"]["tabs_count"] == 1

    # Positive control 3: Offline --strict stays deterministic and green even when containing
    # file is absent OR malformed.
    absent_path = tmp_path / "does_not_exist_tabs.json"
    md_path = tmp_path / "legacy_markdown.md"
    md_path.write_text("# Orca Tab Manifest\n\n## Active Tabs\n- tab-1\n", encoding="utf-8")
    for off_name, off_tab_path in (("absent", absent_path), ("malformed", md_path)):
        off_rc, off_out, off_err = _run_strict_cli_isolated(
            [
                "--offline",
                "--strict",
                "--json",
                "--no-output",
                "--tab-manifest",
                str(off_tab_path),
            ],
            monkeypatch=monkeypatch,
            capsys=capsys,
        )
        assert off_rc == 0, (off_name, off_out + off_err)
        off_doc = json.loads(off_out)
        assert off_doc["mode"] == "offline", off_name
        assert off_doc["ok"] is True, off_name
        assert off_doc["orca_fleet"] == {"skipped": True}, off_name

    # Build negative-control artifacts.
    old_mtime_art = worktree_dir / "old_mtime_passing.json"
    old_mtime_sha = _write_json_artifact(
        old_mtime_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
        age_hours=240.0,
    )

    old_json_ts_art = worktree_dir / "old_json_ts_passing.json"
    old_json_ts_sha = _write_json_artifact(
        old_json_ts_art,
        {
            "ok": True,
            "generated_at_utc": stale_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
    )

    future_json_ts_art = worktree_dir / "future_json_ts_passing.json"
    future_json_ts_sha = _write_json_artifact(
        future_json_ts_art,
        {
            "ok": True,
            "generated_at_utc": future_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
    )

    failing_ok_art = worktree_dir / "fresh_failing_ok_false.json"
    failing_ok_sha = _write_json_artifact(
        failing_ok_art,
        {
            "ok": False,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
    )

    failing_status_art = worktree_dir / "fresh_failing_status.json"
    failing_status_sha = _write_json_artifact(
        failing_status_art,
        {
            "status": "failed",
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
    )

    failing_exit_art = worktree_dir / "fresh_failing_exit_code.json"
    failing_exit_sha = _write_json_artifact(
        failing_exit_art,
        {
            "ok": True,
            "exit_code": 2,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
    )

    other_rev_art = worktree_dir / "fresh_other_revision.json"
    other_rev_sha = _write_json_artifact(
        other_rev_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": other_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-589",
        },
    )

    other_wt_unbound_art = other_worktree_dir / "other_wt_artifact.json"
    other_wt_unbound_sha = _write_json_artifact(
        other_wt_unbound_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
        },
    )

    other_wt_conflict_art = worktree_dir / "conflict_wt_artifact.json"
    other_wt_conflict_sha = _write_json_artifact(
        other_wt_conflict_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(other_worktree_dir),
            "tab_id": "tab-589",
        },
    )

    other_tab_conflict_art = worktree_dir / "conflict_tab_artifact.json"
    other_tab_conflict_sha = _write_json_artifact(
        other_tab_conflict_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(worktree_dir),
            "tab_id": "tab-OTHER",
        },
    )

    # Negative controls (all exit 1, ok=False, tab_manifest_ok=False, non-empty errors/violations).
    zero_byte_manifest = tmp_path / "zero_byte_tabs.json"
    zero_byte_manifest.write_bytes(b"")

    invalid_fixtures: list[tuple[str, Path, bool, tuple[str, ...]]] = [
        ("absent_file", absent_path, False, ("tab_manifest_missing:",)),
        ("zero_byte_containing_file", zero_byte_manifest, True, ("tab_manifest_empty_file:",)),
        ("legacy_markdown", md_path, True, ("tab_manifest_json_error:",)),
    ]

    json_cases: list[tuple[str, Any, tuple[str, ...]]] = [
        (
            "missing_tabs_list",
            {"generated_at_utc": fresh_ts},
            ("tab_manifest_missing_tabs_list",),
        ),
        (
            "empty_tabs_missing_ts",
            {"tabs": []},
            ("tab_manifest_missing_generated_at_utc", "tab_manifest_empty_tabs"),
        ),
        (
            "empty_tabs_fresh_ts",
            {"generated_at_utc": fresh_ts, "tabs": []},
            ("tab_manifest_empty_tabs",),
        ),
        (
            "stale_containing_receipt_fresh_output",
            {"generated_at_utc": "2000-01-01T00:00:00Z", "tabs": [_make_tab()]},
            ("tab_manifest_stale_generated_at_utc:2000-01-01T00:00:00Z",),
        ),
        (
            "future_generated_at_utc",
            {"generated_at_utc": future_ts, "tabs": [_make_tab()]},
            ("tab_manifest_future_generated_at_utc:",),
        ),
        (
            "naive_generated_at_utc",
            {
                "generated_at_utc": now.replace(tzinfo=None).isoformat(),
                "tabs": [_make_tab()],
            },
            ("tab_manifest_naive_generated_at_utc:",),
        ),
        (
            "nonexistent_worktree",
            {"generated_at_utc": fresh_ts, "tabs": [_make_tab(worktree="/unrelated")]},
            ("tab[0]:worktree_missing:/unrelated",),
        ),
        (
            "nonexistent_output_artifact",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [_make_tab(output_artifact="does-not-exist")],
            },
            ("tab[0]:output_artifact_missing:does-not-exist",),
        ),
        (
            "invalid_status",
            {"generated_at_utc": fresh_ts, "tabs": [_make_tab(status="unknown")]},
            ("tab[0]:invalid_status:unknown",),
        ),
        (
            "tab_status_failed",
            {"generated_at_utc": fresh_ts, "tabs": [_make_tab(status="failed")]},
            ("tab[0]:tab_status_failed",),
        ),
        (
            "fresh_receipt_old_mtime_output",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(old_mtime_art),
                        output_artifact_sha256=old_mtime_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_stale_mtime:",),
        ),
        (
            "fresh_receipt_old_attested_ts_output",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [_make_tab(output_artifact_generated_at_utc=stale_ts)],
            },
            ("tab[0]:output_artifact_stale_generated_at_utc:",),
        ),
        (
            "fresh_receipt_old_embedded_json_ts_output",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(old_json_ts_art),
                        output_artifact_sha256=old_json_ts_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_json_stale_generated_at_utc:",),
        ),
        (
            "fresh_receipt_future_embedded_json_ts_output",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(future_json_ts_art),
                        output_artifact_sha256=future_json_ts_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_json_future_generated_at_utc:",),
        ),
        (
            "fresh_receipt_failing_json_ok_false",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(failing_ok_art),
                        output_artifact_sha256=failing_ok_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_json_ok_false",),
        ),
        (
            "fresh_receipt_failing_json_status",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(failing_status_art),
                        output_artifact_sha256=failing_status_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_json_status_failed:failed",),
        ),
        (
            "fresh_receipt_failing_json_exit_code",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(failing_exit_art),
                        output_artifact_sha256=failing_exit_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_json_nonzero_exit_code:2",),
        ),
        (
            "fresh_receipt_attested_ok_false",
            {"generated_at_utc": fresh_ts, "tabs": [_make_tab(output_artifact_ok=False)]},
            ("tab[0]:output_artifact_ok_false",),
        ),
        (
            "fresh_receipt_other_revision_tab_sha",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [_make_tab(output_artifact_commit_sha=other_sha)],
            },
            ("tab[0]:output_artifact_commit_sha_mismatch:",),
        ),
        (
            "fresh_receipt_other_revision_embedded_json",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(other_rev_art),
                        output_artifact_sha256=other_rev_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_json_revision_mismatch:",),
        ),
        (
            "fresh_receipt_other_worktree_unbound_output",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(other_wt_unbound_art),
                        output_artifact_sha256=other_wt_unbound_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_unbound_identity:",),
        ),
        (
            "fresh_receipt_conflicting_embedded_worktree",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(other_wt_conflict_art),
                        output_artifact_sha256=other_wt_conflict_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_worktree_mismatch:",),
        ),
        (
            "fresh_receipt_conflicting_embedded_tab_id",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(other_tab_conflict_art),
                        output_artifact_sha256=other_tab_conflict_sha,
                    )
                ],
            },
            ("tab[0]:output_artifact_tab_id_mismatch:",),
        ),
        (
            "fresh_receipt_reused_artifact_across_tabs",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(id="tab-589"),
                    _make_tab(id="tab-590"),
                ],
            },
            ("tab[1]:output_artifact_reused_across_tabs:",),
        ),
        (
            "fresh_receipt_unbound_zero_byte_output",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(empty_in_wt_file),
                        output_artifact_sha256=None,
                        output_artifact_allow_empty=False,
                    )
                ],
            },
            ("tab[0]:output_artifact_missing_sha256", "tab[0]:output_artifact_empty_not_allowed:"),
        ),
        (
            "fresh_receipt_zero_byte_disallowed_even_with_digest",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(empty_in_wt_file),
                        output_artifact_sha256=empty_sha256,
                        output_artifact_allow_empty=False,
                    )
                ],
            },
            ("tab[0]:output_artifact_empty_not_allowed:",),
        ),
        (
            "fresh_receipt_zero_byte_outside_worktree",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [
                    _make_tab(
                        output_artifact=str(empty_outside_wt_file),
                        output_artifact_sha256=empty_sha256,
                        output_artifact_allow_empty=True,
                        output_artifact_ok=True,
                    )
                ],
            },
            ("tab[0]:output_artifact_empty_outside_worktree:",),
        ),
        (
            "fresh_receipt_sha256_mismatch",
            {
                "generated_at_utc": fresh_ts,
                "tabs": [_make_tab(output_artifact_sha256="0" * 64)],
            },
            ("tab[0]:output_artifact_sha256_mismatch:",),
        ),
        (
            "combined_stale_mismatched_receipt",
            {
                "generated_at_utc": "2000-01-01T00:00:00Z",
                "tabs": [
                    _make_tab(
                        worktree="/unrelated",
                        output_artifact="does-not-exist",
                        status="unknown",
                    )
                ],
            },
            (
                "tab_manifest_stale_generated_at_utc:2000-01-01T00:00:00Z",
                "tab[0]:invalid_status:unknown",
                "tab[0]:worktree_missing:/unrelated",
                "tab[0]:output_artifact_missing:does-not-exist",
            ),
        ),
    ]
    for case_name, payload, expected_tokens in json_cases:
        fixture_path = tmp_path / f"{case_name}.json"
        fixture_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        invalid_fixtures.append((case_name, fixture_path, True, expected_tokens))

    for case_name, fixture_path, expected_present, expected_tokens in invalid_fixtures:
        bad_rc, bad_out, bad_err = _run_strict_cli_isolated(
            ["--strict", "--json", "--no-output", "--tab-manifest", str(fixture_path)],
            monkeypatch=monkeypatch,
            capsys=capsys,
        )
        assert bad_rc == 1, (case_name, bad_out, bad_err)
        bad_doc = json.loads(bad_out)
        assert bad_doc["mode"] == "live", case_name
        assert bad_doc["ok"] is False, (case_name, bad_doc)
        fleet = bad_doc["orca_fleet"]
        assert fleet["tab_manifest_present"] is expected_present, (case_name, fleet)
        assert fleet["tab_manifest_ok"] is False, (case_name, fleet)
        tab_errors = fleet["tab_errors"]
        violations = bad_doc["sota_policy_violations"]
        assert tab_errors, (case_name, fleet)
        assert violations, (case_name, bad_doc)
        for token in expected_tokens:
            assert any(token in item for item in tab_errors), (case_name, token, tab_errors)
            assert any(
                item.startswith("orca_tab_manifest_error:") and token in item for item in violations
            ), (case_name, token, violations)


def test_live_strict_tab_manifest_complete_producer_identity_and_git_worktree_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Strict tab manifest requires complete producer identity (AND) and git worktree HEAD match."""
    orig_run_conv = track_mod.run_convergence_audit
    orig_which = track_mod.shutil.which

    def _isolated_run_conv(
        *,
        repo_root: Path = REPO_ROOT,
        offline: bool = False,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        del offline
        return orig_run_conv(repo_root=repo_root, offline=True, output_path=output_path)

    def _isolated_which(cmd: str) -> str | None:
        if cmd == "gh":
            return None
        return orig_which(cmd)

    def _missing_orca() -> str:
        raise FileNotFoundError("isolated test: no live orca daemon")

    monkeypatch.setattr(track_mod, "run_convergence_audit", _isolated_run_conv)
    monkeypatch.setattr(track_mod.shutil, "which", _isolated_which)
    monkeypatch.setattr(track_mod, "_resolve_orca_executable", _missing_orca)

    git_bin = orig_which("git")
    assert git_bin is not None
    clean_env = track_mod._clean_git_env()

    head_sha = track_mod._resolve_git_head_sha(REPO_ROOT)
    assert track_mod._FULL_SHA_RE.fullmatch(head_sha) is not None
    raw_common_dir = subprocess.check_output(
        [git_bin, "-C", str(REPO_ROOT), "rev-parse", "--git-common-dir"],
        env=clean_env,
        text=True,
    ).strip()
    common_dir = Path(raw_common_dir)
    if not common_dir.is_absolute():
        common_dir = (REPO_ROOT / common_dir).resolve()

    # Disposable real `git init` producing worktree whose HEAD matches evaluated REPO_ROOT HEAD.
    git_matching_wt = tmp_path / "git_matching_wt"
    subprocess.run(
        [git_bin, "init", "--quiet", str(git_matching_wt)],
        env=clean_env,
        check=True,
    )
    alt_file = git_matching_wt / ".git" / "objects" / "info" / "alternates"
    alt_file.parent.mkdir(parents=True, exist_ok=True)
    alt_file.write_text(f"{(common_dir / 'objects').as_posix()}\n", encoding="utf-8")
    subprocess.run(
        [git_bin, "-C", str(git_matching_wt), "update-ref", "--no-deref", "HEAD", head_sha],
        env=clean_env,
        check=True,
    )
    assert track_mod._is_git_worktree(git_matching_wt) is True
    assert track_mod._resolve_git_head_sha(git_matching_wt) == head_sha

    # Disposable real `git init` producing worktree checked out at a distinct commit A != HEAD.
    git_mismatched_wt = tmp_path / "git_mismatched_wt"
    subprocess.run(
        [git_bin, "init", "--quiet", str(git_mismatched_wt)],
        env=clean_env,
        check=True,
    )
    subprocess.run(
        [
            git_bin,
            "-C",
            str(git_mismatched_wt),
            "-c",
            "user.name=Tier0Test",
            "-c",
            "user.email=tier0-test-local",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "disposable commit A",
        ],
        env=clean_env,
        check=True,
    )
    commit_a = track_mod._resolve_git_head_sha(git_mismatched_wt)
    assert track_mod._FULL_SHA_RE.fullmatch(commit_a) is not None
    assert commit_a != head_sha

    # Disposable real `git init` producing worktree with unborn HEAD (no commits).
    git_unborn_wt = tmp_path / "git_unborn_wt"
    subprocess.run(
        [git_bin, "init", "--quiet", str(git_unborn_wt)],
        env=clean_env,
        check=True,
    )

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()

    fresh_ts = datetime.now(UTC).isoformat()
    empty_sha256 = hashlib.sha256(b"").hexdigest()

    def _write_json_art(path: Path, doc: Any) -> str:
        raw = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def _make_tab(
        *,
        worktree: Path,
        artifact: Path,
        sha256: str,
        allow_empty: bool = False,
        tab_id: str = "tab-609",
    ) -> dict[str, Any]:
        return {
            "id": tab_id,
            "title": "Item 589 Sentinel 609 Producer Binding",
            "terminal_handle": "term-609",
            "worktree": str(worktree),
            "pr": 280,
            "framework": "codex",
            "model": "gpt-6.3-astra",
            "sandbox": "workspace-write",
            "effort": "xhigh",
            "bound_skills": ["verification-before-completion"],
            "output_artifact": str(artifact),
            "output_artifact_sha256": sha256,
            "output_artifact_generated_at_utc": fresh_ts,
            "output_artifact_commit_sha": head_sha,
            "output_artifact_ok": True,
            "output_artifact_allow_empty": allow_empty,
            "status": "completed",
        }

    # Positive controls: complete producer-bound nonempty JSON (inside & outside real git worktree
    # matching HEAD) and genuine independently attested empty output inside matching git worktree.
    complete_in_git_art = git_matching_wt / "complete_bound.json"
    complete_in_git_sha = _write_json_art(
        complete_in_git_art,
        {
            "ok": True,
            "status": "completed",
            "exit_code": 0,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(git_matching_wt),
            "tab_id": "tab-609",
        },
    )
    complete_outside_git_art = outside_dir / "complete_external_bound.json"
    complete_outside_git_sha = _write_json_art(
        complete_outside_git_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(git_matching_wt),
            "tab_id": "tab-609",
        },
    )
    valid_empty_in_git = git_matching_wt / "valid_empty_git.out"
    valid_empty_in_git.write_bytes(b"")

    for pos_name, tab_entry in (
        (
            "complete_in_matching_git_worktree",
            _make_tab(
                worktree=git_matching_wt,
                artifact=complete_in_git_art,
                sha256=complete_in_git_sha,
            ),
        ),
        (
            "complete_outside_matching_git_worktree",
            _make_tab(
                worktree=git_matching_wt,
                artifact=complete_outside_git_art,
                sha256=complete_outside_git_sha,
            ),
        ),
        (
            "attested_empty_in_matching_git_worktree",
            _make_tab(
                worktree=git_matching_wt,
                artifact=valid_empty_in_git,
                sha256=empty_sha256,
                allow_empty=True,
            ),
        ),
    ):
        pos_manifest = tmp_path / f"pos_{pos_name}.json"
        pos_manifest.write_text(
            json.dumps({"generated_at_utc": fresh_ts, "tabs": [tab_entry]}, indent=2) + "\n",
            encoding="utf-8",
        )
        rc, out, err = _run_strict_cli_isolated(
            ["--strict", "--json", "--no-output", "--tab-manifest", str(pos_manifest)],
            monkeypatch=monkeypatch,
            capsys=capsys,
        )
        assert rc == 0, (pos_name, out + err)
        pos_doc = json.loads(out)
        assert pos_doc["mode"] == "live", pos_name
        assert pos_doc["ok"] is True, (pos_name, pos_doc["sota_policy_violations"])
        assert pos_doc["sota_policy_violations"] == [], pos_name
        assert pos_doc["orca_fleet"]["tab_manifest_ok"] is True, pos_name
        assert pos_doc["orca_fleet"]["tab_errors"] == [], pos_name
        assert pos_doc["orca_fleet"]["tabs_count"] == 1, pos_name

    # Negative controls covering Sentinel 609/e14653 partial-identity bypasses,
    # non-JSON nonempty artifacts, and producing git worktree HEAD mismatches.
    outside_tab_id_only = outside_dir / "outside_tab_id_only.json"
    outside_tab_id_only_sha = _write_json_art(
        outside_tab_id_only,
        {"ok": True, "generated_at_utc": fresh_ts, "tab_id": "tab-609"},
    )
    outside_tab_id_and_rev = outside_dir / "outside_tab_id_and_rev.json"
    outside_tab_id_and_rev_sha = _write_json_art(
        outside_tab_id_and_rev,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "tab_id": "tab-609",
            "git_head_sha": head_sha,
        },
    )
    outside_worktree_only = outside_dir / "outside_worktree_only.json"
    outside_worktree_only_sha = _write_json_art(
        outside_worktree_only,
        {"ok": True, "generated_at_utc": fresh_ts, "worktree": str(git_matching_wt)},
    )
    outside_worktree_and_rev = outside_dir / "outside_worktree_and_rev.json"
    outside_worktree_and_rev_sha = _write_json_art(
        outside_worktree_and_rev,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "worktree": str(git_matching_wt),
            "git_head_sha": head_sha,
        },
    )
    inside_missing_tab_id = git_matching_wt / "inside_missing_tab_id.json"
    inside_missing_tab_id_sha = _write_json_art(
        inside_missing_tab_id,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "worktree": str(git_matching_wt),
            "git_head_sha": head_sha,
        },
    )
    inside_missing_revision = git_matching_wt / "inside_missing_revision.json"
    inside_missing_revision_sha = _write_json_art(
        inside_missing_revision,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "worktree": str(git_matching_wt),
            "tab_id": "tab-609",
        },
    )
    inside_missing_worktree = git_matching_wt / "inside_missing_worktree.json"
    inside_missing_worktree_sha = _write_json_art(
        inside_missing_worktree,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "tab_id": "tab-609",
            "git_head_sha": head_sha,
        },
    )
    inside_no_identity = git_matching_wt / "inside_no_identity.json"
    inside_no_identity_sha = _write_json_art(
        inside_no_identity,
        {"ok": True, "generated_at_utc": fresh_ts},
    )

    mismatched_wt_art = git_mismatched_wt / "mismatched_wt_art.json"
    mismatched_wt_art_sha = _write_json_art(
        mismatched_wt_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(git_mismatched_wt),
            "tab_id": "tab-609",
        },
    )
    mismatched_wt_empty = git_mismatched_wt / "mismatched_wt_empty.out"
    mismatched_wt_empty.write_bytes(b"")

    unborn_wt_art = git_unborn_wt / "unborn_wt_art.json"
    unborn_wt_art_sha = _write_json_art(
        unborn_wt_art,
        {
            "ok": True,
            "generated_at_utc": fresh_ts,
            "git_head_sha": head_sha,
            "worktree": str(git_unborn_wt),
            "tab_id": "tab-609",
        },
    )

    unstructured_txt = git_matching_wt / "unstructured_nonempty.txt"
    unstructured_bytes = b"PASS: plain text without producer JSON receipt\n"
    unstructured_txt.write_bytes(unstructured_bytes)
    unstructured_txt_sha = hashlib.sha256(unstructured_bytes).hexdigest()

    json_array_art = git_matching_wt / "array_non_mapping.json"
    json_array_sha = _write_json_art(json_array_art, ["ok", "not-a-mapping"])

    negative_cases: list[tuple[str, dict[str, Any], tuple[str, ...]]] = [
        (
            "partial_outside_tab_id_only",
            _make_tab(
                worktree=git_matching_wt,
                artifact=outside_tab_id_only,
                sha256=outside_tab_id_only_sha,
            ),
            (
                "tab[0]:output_artifact_json_missing_worktree",
                "tab[0]:output_artifact_json_missing_revision",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "partial_outside_tab_id_and_rev_no_worktree",
            _make_tab(
                worktree=git_matching_wt,
                artifact=outside_tab_id_and_rev,
                sha256=outside_tab_id_and_rev_sha,
            ),
            (
                "tab[0]:output_artifact_json_missing_worktree",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "partial_outside_worktree_only",
            _make_tab(
                worktree=git_matching_wt,
                artifact=outside_worktree_only,
                sha256=outside_worktree_only_sha,
            ),
            (
                "tab[0]:output_artifact_json_missing_tab_id",
                "tab[0]:output_artifact_json_missing_revision",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "partial_outside_worktree_and_rev_no_tab_id",
            _make_tab(
                worktree=git_matching_wt,
                artifact=outside_worktree_and_rev,
                sha256=outside_worktree_and_rev_sha,
            ),
            (
                "tab[0]:output_artifact_json_missing_tab_id",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "partial_inside_missing_tab_id",
            _make_tab(
                worktree=git_matching_wt,
                artifact=inside_missing_tab_id,
                sha256=inside_missing_tab_id_sha,
            ),
            (
                "tab[0]:output_artifact_json_missing_tab_id",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "partial_inside_missing_revision",
            _make_tab(
                worktree=git_matching_wt,
                artifact=inside_missing_revision,
                sha256=inside_missing_revision_sha,
            ),
            (
                "tab[0]:output_artifact_json_missing_revision",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "partial_inside_missing_worktree",
            _make_tab(
                worktree=git_matching_wt,
                artifact=inside_missing_worktree,
                sha256=inside_missing_worktree_sha,
            ),
            (
                "tab[0]:output_artifact_json_missing_worktree",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "partial_inside_no_identity_fields",
            _make_tab(
                worktree=git_matching_wt,
                artifact=inside_no_identity,
                sha256=inside_no_identity_sha,
            ),
            (
                "tab[0]:output_artifact_json_missing_worktree",
                "tab[0]:output_artifact_json_missing_tab_id",
                "tab[0]:output_artifact_json_missing_revision",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "git_worktree_head_mismatch_nonempty",
            _make_tab(
                worktree=git_mismatched_wt,
                artifact=mismatched_wt_art,
                sha256=mismatched_wt_art_sha,
            ),
            (
                f"tab[0]:output_artifact_worktree_head_mismatch:worktree_head={commit_a}:receipt={head_sha}",
            ),
        ),
        (
            "git_worktree_head_mismatch_empty",
            _make_tab(
                worktree=git_mismatched_wt,
                artifact=mismatched_wt_empty,
                sha256=empty_sha256,
                allow_empty=True,
            ),
            (
                f"tab[0]:output_artifact_worktree_head_mismatch:worktree_head={commit_a}:receipt={head_sha}",
            ),
        ),
        (
            "git_worktree_unborn_head",
            _make_tab(
                worktree=git_unborn_wt,
                artifact=unborn_wt_art,
                sha256=unborn_wt_art_sha,
            ),
            ("tab[0]:output_artifact_worktree_head_unavailable:unknown",),
        ),
        (
            "nonempty_unstructured_plain_text_inside_worktree",
            _make_tab(
                worktree=git_matching_wt,
                artifact=unstructured_txt,
                sha256=unstructured_txt_sha,
            ),
            (
                "tab[0]:output_artifact_invalid_json:",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
        (
            "nonempty_json_array_inside_worktree",
            _make_tab(
                worktree=git_matching_wt,
                artifact=json_array_art,
                sha256=json_array_sha,
            ),
            (
                "tab[0]:output_artifact_json_not_mapping",
                "tab[0]:output_artifact_unbound_identity:",
            ),
        ),
    ]

    for case_name, tab_entry, expected_tokens in negative_cases:
        neg_manifest = tmp_path / f"neg_{case_name}.json"
        neg_manifest.write_text(
            json.dumps({"generated_at_utc": fresh_ts, "tabs": [tab_entry]}, indent=2) + "\n",
            encoding="utf-8",
        )
        rc, out, err = _run_strict_cli_isolated(
            ["--strict", "--json", "--no-output", "--tab-manifest", str(neg_manifest)],
            monkeypatch=monkeypatch,
            capsys=capsys,
        )
        assert rc == 1, (case_name, out, err)
        neg_doc = json.loads(out)
        assert neg_doc["mode"] == "live", case_name
        assert neg_doc["ok"] is False, (case_name, neg_doc)
        fleet = neg_doc["orca_fleet"]
        assert fleet["tab_manifest_present"] is True, (case_name, fleet)
        assert fleet["tab_manifest_ok"] is False, (case_name, fleet)
        tab_errors = fleet["tab_errors"]
        violations = neg_doc["sota_policy_violations"]
        assert tab_errors, (case_name, fleet)
        assert violations, (case_name, neg_doc)
        for token in expected_tokens:
            assert any(token in item for item in tab_errors), (case_name, token, tab_errors)
            assert any(
                item.startswith("orca_tab_manifest_error:") and token in item for item in violations
            ), (case_name, token, violations)
