"""Wave 16 contract tests: REVIEW.md, cross-CLI parity, 3-family CI, & AGY Mac parity."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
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


def _parse_operative_markdown_sections(markdown_text: str) -> dict[str, str]:
    """Strip HTML comments and fenced code blocks, then map heading titles to operative prose."""
    without_comments = re.sub(r"<!--.*?-->", "", markdown_text, flags=re.DOTALL)
    sections: dict[str, list[str]] = {"": []}
    current_heading = ""
    active_fence_char: str | None = None
    active_fence_len = 0

    for raw_line in without_comments.splitlines():
        stripped = raw_line.lstrip()
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)
            if active_fence_char is None:
                active_fence_char = marker[0]
                active_fence_len = len(marker)
            elif marker[0] == active_fence_char and len(marker) >= active_fence_len:
                active_fence_char = None
                active_fence_len = 0
            continue
        if active_fence_char is not None:
            continue
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", raw_line.strip())
        if heading_match:
            current_heading = heading_match.group(2).strip()
            sections.setdefault(current_heading, []).append(current_heading)
            continue
        sections.setdefault(current_heading, []).append(raw_line)
    return {heading: "\n".join(lines) for heading, lines in sections.items()}


def _assert_review_md_sections(markdown_text: str, risk_sha: str) -> None:
    """Validate REVIEW.md clauses strictly inside operative prose of their expected sections."""
    sections = _parse_operative_markdown_sections(markdown_text)

    def _find_section(substr: str) -> str:
        matches = [body for heading, body in sections.items() if substr in heading]
        assert matches, f"Missing operative Markdown section matching {substr!r}"
        return "\n".join(matches)

    full_operative = "\n".join(sections.values())
    assert "Fable/Max" not in full_operative, "Overbroad Fable/Max cap must stay absent"
    assert "guardian_approval = true" not in full_operative, (
        "Misleading guardian_approval no-op claim must stay absent"
    )

    section_requirements: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "Review State Separation & Hosted Base-Branch Semantics",
            (
                "(a) Guide Presence",
                "(b) Proven Per-Runtime Application",
                "(c) Independent Final-Commit Verdict",
                "(d) GitHub Submission",
                "base/default branch",
                "exact final head SHA",
            ),
        ),
        (
            "Severity & Merge Policy",
            (
                "--squash --delete-branch",
                ".github/rulesets/protect-main.json",
                "required_approving_review_count: 0",
            ),
        ),
        (
            "1. Immutable Risk Kernel",
            (
                risk_sha,
                'LIVE_EXECUTION_ENABLED="false"',
                "4001",
                "7496",
                "8798",
                "8796",
                "MAC_BROKER_PORTS=0",
            ),
        ),
        (
            "2. SEC Reg SHO Rule 201 SSR",
            ("Reg SHO Rule 201", "T -> T+1", "Rule 612"),
        ),
        (
            "3. IBKR Post-Dec-6",
            ("SMART", "outsideRth=True"),
        ),
        (
            "4. Causality, Pre-Wall PIT",
            (
                "Sim == Paper == Live",
                "<= 2026-10-01",
                'STRICT_FIT_CUTOFF_ISO = "2026-10-01"',
                "2026-10-02..2026-10-15",
                "WALL_TRADE_DATE",
                "ADR-0041",
                "1,000 RPM",
                "LIVE_ORDER_LIMIT_OF_RECORD = 200",
                "CONSERVATIVE_200",
            ),
        ),
        (
            "5. Zero Self-Invention",
            (
                "30/30",
                "ast-grep",
                "0` custom repository runtime hooks",
                "TradingView Display-Only Boundary",
                "order-ineligible",
                "stage_semi_auto_order_preset",
                "semi_auto_confirmed=False",
                "--read-only",
                ".claude/mcp-lanes/tv.mcp.json",
                ".claude/skills/__init__.py",
                "excludeTools",
            ),
        ),
        (
            "6. Supply-Chain, 3-Family GitHub Actions CI",
            (
                "google-github-actions/run-gemini-cli",
                "sota-evals",
                "0.72.0",
                "REVIEW.md",
                "zizmor --strict-collection --offline --persona=pedantic",
                "gitleaks",
            ),
        ),
        (
            "7. Owner Rule #4 Dual-Workhorse Routing",
            (
                "Gemini 4 Neon",
                "GPT-6.3-Astra",
                "Fable alone",
                "no Fable is permitted in Sentinel",
                "<= 50%",
                "claude --bare",
            ),
        ),
        (
            "Historical Catch Checklist",
            ("#403", "#408"),
        ),
    )
    for heading_key, required_clauses in section_requirements:
        body = _find_section(heading_key)
        for clause in required_clauses:
            assert clause in body, (
                f"REVIEW.md section {heading_key!r} missing operative clause: {clause!r}"
            )


def test_wave16_canonical_review_md_contract() -> None:
    """Repo-root REVIEW.md encodes operative fail-closed invariants and rejects inert text."""
    review_path = REPO_ROOT / "REVIEW.md"
    assert review_path.is_file(), "Missing canonical repo-root REVIEW.md"
    text = review_path.read_text(encoding="utf-8")

    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    _assert_review_md_sections(text, risk_sha)

    # Negative controls: HTML-commented, fenced-only, and wrong-section text MUST be rejected.
    with pytest.raises(AssertionError):
        _assert_review_md_sections(
            f"# Code Review Contract\n\nNOTHING BELOW IS A RULE.\n<!--\n{text}\n-->\n",
            risk_sha,
        )
    with pytest.raises(AssertionError):
        _assert_review_md_sections(
            f"# Code Review Contract\n\n```markdown\n{text}\n```\n",
            risk_sha,
        )
    with pytest.raises(AssertionError):
        _assert_review_md_sections(
            "## Unrelated Notes\nFable alone <= 50% no Fable is permitted in Sentinel\n",
            risk_sha,
        )

    arch = json.loads((REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text(encoding="utf-8"))
    l9_artifacts = arch["layers"]["L9"]["repo_artifacts"]
    assert "REVIEW.md" in l9_artifacts

    llm_doc = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    selective = llm_doc["sota_model_and_framework_policy"]["multi_model_workhorse_routing"][
        "targeted_selective_usage"
    ]
    assert selective["fable_weekly_utilization_cap_pct"] == 50
    assert selective["fable_in_sentinel_allowed"] is False
    assert "claude_fable_max_utilization_pct" not in selective
    assert "Fable/Max" not in selective["headroom_policy"]
    assert "Fable only" in selective["headroom_policy"]
    assert "no Fable in Sentinel" in selective["headroom_policy"]


def test_wave16_cross_cli_declarative_parity_zero_hooks_and_fail_closed() -> None:
    """All 7 project MCP surfaces close the real registry stager with 0 hooks and no no-op gates."""
    root_mcp = json.loads((REPO_ROOT / ".mcp.json").read_text(encoding="utf-8"))
    codex_cfg = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text(encoding="utf-8"))
    gemini_cfg = json.loads((REPO_ROOT / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    opencode_cfg = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    pi_cfg = json.loads((REPO_ROOT / ".pi" / "mcp.json").read_text(encoding="utf-8"))
    tv_lane_cfg = json.loads(
        (REPO_ROOT / ".claude" / "mcp-lanes" / "tv.mcp.json").read_text(encoding="utf-8")
    )

    # Strict 0-custom-hooks invariant across runtime configs.
    assert "hooks" not in claude_cfg
    assert "hooks" not in gemini_cfg
    assert "hooks" not in codex_cfg
    assert "hooks" not in codex_cfg.get("features", {})

    # Codex normal-speed & sandbox defaults preserved without misleading guardian_approval
    # no-op enforcement or forced approvals_reviewer override.
    assert codex_cfg["service_tier"] == "default"
    assert codex_cfg["features"]["fast_mode"] is False
    assert codex_cfg["features"]["ultrafast_mode"] is False
    assert codex_cfg["sandbox_mode"] == "workspace-write"
    assert "guardian_approval" not in codex_cfg["features"]
    assert "approvals_reviewer" not in codex_cfg

    # Registry-derived nautilus-engine read-only vs non-read-only tools (zero tool invocations).
    read_only_tools, non_readonly_tools = sync_mod._discover_nautilus_registry_tools(REPO_ROOT)
    assert len(read_only_tools) == 11
    assert non_readonly_tools == ("stage_semi_auto_order_preset",)

    # All 7 project surfaces launch nautilus-engine with --read-only (retaining 11 read tools).
    for label, entry, is_oc in (
        (".mcp.json", root_mcp["mcpServers"]["nautilus-engine"], False),
        (".claude/settings.json", claude_cfg["mcpServers"]["nautilus-engine"], False),
        (".codex/config.toml", codex_cfg["mcp_servers"]["nautilus-engine"], False),
        (".gemini/settings.json", gemini_cfg["mcpServers"]["nautilus-engine"], False),
        ("opencode.json", opencode_cfg["mcp"]["servers"]["nautilus-engine"], True),
        (".pi/mcp.json", pi_cfg["mcpServers"]["nautilus-engine"], False),
        (".claude/mcp-lanes/tv.mcp.json", tv_lane_cfg["mcpServers"]["nautilus-engine"], False),
    ):
        _cmd, args, _env = sync_mod._normalize_mcp_server_entry(entry, is_opencode=is_oc)
        assert "--read-only" in args, f"{label} missing --read-only on nautilus-engine"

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
    assert set(non_readonly_tools) <= set(gemini_servers["nautilus-engine"]["excludeTools"])
    assert not (set(read_only_tools) & set(gemini_servers["nautilus-engine"]["excludeTools"]))

    # Narrowly scoped native denies on Claude & OpenCode retain all 11 read tools.
    sync_mod._verify_nautilus_stager_surface_parity(
        REPO_ROOT, root_mcp, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
    )
    claude_deny = set(claude_cfg["permissions"]["deny"])
    assert "mcp__nautilus-engine__stage_semi_auto_order_preset" in claude_deny
    assert not any(f"mcp__nautilus-engine__{t}" in claude_deny for t in read_only_tools)

    # Negative controls: sync_manifest validators fail closed on hooks or dropped stager blocks.
    sync_mod._verify_codex_project_config(codex_cfg, required_nautilus_disabled=non_readonly_tools)
    sync_mod._verify_gemini_project_config(
        gemini_cfg, required_nautilus_disabled=non_readonly_tools
    )
    with pytest.raises(ValueError, match="hooks"):
        sync_mod._verify_gemini_project_config(gemini_cfg | {"hooks": {"PreToolUse": []}})
    broken_gemini = copy.deepcopy(gemini_cfg)
    broken_gemini["mcpServers"]["nautilus-engine"]["excludeTools"] = []
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_gemini_project_config(
            broken_gemini, required_nautilus_disabled=non_readonly_tools
        )

    bad_type_gemini = copy.deepcopy(gemini_cfg)
    bad_type_gemini["mcpServers"]["nautilus-engine"]["excludeTools"] = {
        "stage_semi_auto_order_preset": True
    }
    with pytest.raises(ValueError, match=r"list\[str\]"):
        sync_mod._verify_gemini_project_config(bad_type_gemini)

    broken_codex = copy.deepcopy(codex_cfg)
    broken_codex["mcp_servers"]["nautilus-engine"]["disabled_tools"] = []
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_codex_project_config(
            broken_codex, required_nautilus_disabled=non_readonly_tools
        )

    broken_root = copy.deepcopy(root_mcp)
    broken_root["mcpServers"]["nautilus-engine"]["args"] = [
        "run",
        "--no-sync",
        "python",
        "scripts/nautilus_mcp_server.py",
    ]
    with pytest.raises(ValueError, match="--read-only"):
        sync_mod._verify_nautilus_stager_surface_parity(
            REPO_ROOT, broken_root, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
        )

    broken_claude = copy.deepcopy(claude_cfg)
    broken_claude["permissions"]["deny"] = [
        r
        for r in broken_claude["permissions"]["deny"]
        if r != "mcp__nautilus-engine__stage_semi_auto_order_preset"
    ]
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_nautilus_stager_surface_parity(
            REPO_ROOT, root_mcp, broken_claude, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
        )

    broken_oc = copy.deepcopy(opencode_cfg)
    broken_oc["permissions"] = [
        p
        for p in broken_oc["permissions"]
        if p.get("action") != "nautilus-engine_stage_semi_auto_order_preset"
    ]
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_nautilus_stager_surface_parity(
            REPO_ROOT, root_mcp, claude_cfg, codex_cfg, gemini_cfg, broken_oc, pi_cfg
        )


def _extract_shell_fn(run_text: str, fn_name: str) -> str:
    fn_start = run_text.index(f"{fn_name}()")
    fn_end = run_text.index("\n}\n", fn_start) + 3
    return run_text[fn_start:fn_end]


def _isolated_shell_path() -> str:
    py_dir = str(pathlib.Path(sys.executable).parent)
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and "mise/shims" not in p]
    return os.pathsep.join([py_dir, *parts])


def _run_auth_check(
    bash_bin: str,
    run_text: str,
    tmp_path: pathlib.Path,
    tag: str,
    extra_env: dict[str, str],
) -> tuple[int, dict[str, str], str, str]:
    out_file = tmp_path / f"{tag}.out"
    sum_file = tmp_path / f"{tag}.summary"
    out_file.write_text("", encoding="utf-8")
    sum_file.write_text("", encoding="utf-8")
    env = {
        "PATH": _isolated_shell_path(),
        "GITHUB_OUTPUT": str(out_file),
        "GITHUB_STEP_SUMMARY": str(sum_file),
        "MODEL_INPUT": "",
        "EFFORT_INPUT": "xhigh",
        "ANTHROPIC_API_KEY": "",
        "OPENAI_API_KEY": "",
        "GEMINI_API_KEY": "",
        "OMNIROUTE_API_KEY": "",
        "OMNIROUTE_BASE_URL": "",
        **extra_env,
    }
    res = subprocess.run(
        [bash_bin, "-euo", "pipefail", "-c", run_text],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    outputs: dict[str, str] = {}
    for line in out_file.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            outputs[k] = v
    return res.returncode, outputs, res.stdout + res.stderr, sum_file.read_text(encoding="utf-8")


def _find_node24_binary() -> str | None:
    mise = shutil.which("mise")
    if mise is not None:
        proc = subprocess.run(
            [mise, "where", "node@24.23.0"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            candidate = pathlib.Path(proc.stdout.strip()) / "bin" / "node"
            if candidate.is_file():
                return str(candidate)
    node = shutil.which("node")
    if node is not None:
        ver = subprocess.run([node, "-v"], capture_output=True, text=True, check=False)
        if ver.returncode == 0 and ver.stdout.strip().startswith("v24."):
            return node
    return None


def test_wave16_three_family_ci_workflow_contract(tmp_path: pathlib.Path) -> None:
    """multi-model-sota.yml enforces 3-family HTTPS/ERE/explicit routes & Node 24 parity."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "multi-model-sota.yml"
    raw = wf_path.read_text(encoding="utf-8")
    assert "gemini-2.5-pro" not in raw
    doc = yaml.safe_load(raw)
    doc["on"] = doc.pop(True, doc.get("on"))

    assert set(doc["jobs"]) == {
        "claude-omniroute-or-anthropic-banked",
        "codex-omniroute-or-openai",
        "gemini-omniroute",
        "gemini-google-banked",
    }
    claude_job = doc["jobs"]["claude-omniroute-or-anthropic-banked"]
    codex_job = doc["jobs"]["codex-omniroute-or-openai"]
    gemini_omni = doc["jobs"]["gemini-omniroute"]
    gemini_banked = doc["jobs"]["gemini-google-banked"]
    assert gemini_omni["environment"] == "sota-automation"
    assert gemini_omni["permissions"] == {"contents": "read"}
    assert (
        gemini_omni["if"] == "inputs.provider == 'all-available' || inputs.provider == 'omniroute'"
    )
    assert "GEMINI_API_KEY" not in json.dumps(gemini_omni)
    assert gemini_banked["environment"] == "sota-evals"
    assert gemini_banked["permissions"] == {"contents": "read"}
    assert gemini_banked["if"] == "inputs.provider == 'google-gemini'"

    model_desc = str(doc["on"]["workflow_dispatch"]["inputs"]["model"]["description"])
    assert "Gemini gemini-4-neon" in model_desc
    effort_desc = str(doc["on"]["workflow_dispatch"]["inputs"]["effort"]["description"])
    assert "run-gemini-cli" in effort_desc and "does not accept an effort input" in effort_desc

    # Verify both Gemini jobs pin all external actions, enforce .env/symlink guards + isolated
    # python3 -I trust after checkout and before run-gemini-cli, lock tools read-only, load
    # REVIEW.md, and verify output receipts.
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
        assert gemini_steps[0]["id"] == "run-gemini"
        assert gemini_steps[0]["with"]["gemini_cli_version"] == "0.72.0"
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
        assert parsed_settings["context"]["fileName"] == ["AGENTS.md", "GEMINI.md", "REVIEW.md"]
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

    # Execute actual is_remote_https_omniroute from ALL 3 OmniRoute families across all 18
    # Node 24 normalization regressions, standard rejections, and valid public HTTPS controls.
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
        "https://[::ffff:7f00:1]/v1",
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
        # 18 documented Node 24 WHATWG URL normalization bypass regressions (B21 §3):
        "https://127\u30020\u30020\u30021/v1",
        "https://127\uff0e0\uff0e0\uff0e1/v1",
        "https://127\uff610\uff610\uff611/v1",
        "https://localhost\u3002/v1",
        "https://\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54/v1",
        "https://\uff11\uff12\uff17.\uff10.\uff10.\uff11/v1",
        "https://\u2460\u2461\u2466.0.0.1/v1",
        "https://169\u3002254\u3002169\u3002254/latest",
        "https://10\uff0e0\uff0e0\uff0e5/v1",
        "https://127.0.0.1\xad/v1",
        "https://127.0.0.1\u200b/v1",
        "https://127%2e0.0.1/v1",
        "https://%31%32%37.0.0.1/v1",
        "https://localhost%2e/v1",
        "https://localhost%2E/v1",
        "https://127.0.0.1%2e/v1",
        "https://127.0.0.1\\allowed.example/v1",
        "https://localhost\\.allowed.example/v1",
    )
    accepted_urls = (
        "https://omniroute.example.com/v1",
        "https://8.8.8.8/v1",
        "https://[2606:4700:4700::1111]/v1",
        "https://api.omniroute.example.org:8443/v1",
        "HTTPS://OmniRoute.Example.COM/v1",
    )
    bash_bin = shutil.which("bash") or "/bin/bash"
    for job_name, job_doc in (
        ("claude-omniroute-or-anthropic-banked", claude_job),
        ("codex-omniroute-or-openai", codex_job),
        ("gemini-omniroute", gemini_omni),
    ):
        auth_run = next(str(s["run"]) for s in job_doc["steps"] if s.get("id") == "auth-check")
        assert "^[A-Za-z0-9][A-Za-z0-9._:/-]*$" in auth_run
        assert "python3 -I -c" in auth_run
        validator_fn = _extract_shell_fn(auth_run, "is_remote_https_omniroute")
        # Run all rejected & accepted URLs in one bash loop per family (zero cold-start spam).
        check_script = (
            f"{validator_fn}\n"
            'if [ "$EXPECT" = "reject" ]; then\n'
            '  if is_remote_https_omniroute; then echo "UNEXPECTED_ACCEPT"; exit 1; fi\n'
            "else\n"
            '  is_remote_https_omniroute || { echo "UNEXPECTED_REJECT"; exit 1; }\n'
            "fi\n"
        )
        for bad_url in rejected_urls:
            res = subprocess.run(
                [bash_bin, "-euo", "pipefail", "-c", check_script],
                env={
                    **os.environ,
                    "PATH": _isolated_shell_path(),
                    "EXPECT": "reject",
                    "OMNIROUTE_API_KEY": "test-key",
                    "OMNIROUTE_BASE_URL": bad_url,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"{job_name} admitted {bad_url!r}: {res.stdout}{res.stderr}"
            assert "Traceback" not in res.stderr
        for good_url in accepted_urls:
            res = subprocess.run(
                [bash_bin, "-euo", "pipefail", "-c", check_script],
                env={
                    **os.environ,
                    "PATH": _isolated_shell_path(),
                    "EXPECT": "accept",
                    "OMNIROUTE_API_KEY": "test-key",
                    "OMNIROUTE_BASE_URL": good_url,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, (
                f"{job_name} rejected {good_url!r}: {res.stdout}{res.stderr}"
            )

    # Cross-check Node 24 WHATWG URL destination agreement offline when Node 24 is installed.
    node24 = _find_node24_binary()
    if node24 is not None:
        node_script = (
            "const { URL } = require('node:url');\n"
            "const net = require('node:net');\n"
            "const bl = new net.BlockList();\n"
            "bl.addSubnet('0.0.0.0', 8, 'ipv4');\n"
            "bl.addSubnet('10.0.0.0', 8, 'ipv4');\n"
            "bl.addSubnet('100.64.0.0', 10, 'ipv4');\n"
            "bl.addSubnet('127.0.0.0', 8, 'ipv4');\n"
            "bl.addSubnet('169.254.0.0', 16, 'ipv4');\n"
            "bl.addSubnet('172.16.0.0', 12, 'ipv4');\n"
            "bl.addSubnet('192.168.0.0', 16, 'ipv4');\n"
            "bl.addSubnet('::1', 128, 'ipv6');\n"
            "bl.addSubnet('fc00::', 7, 'ipv6');\n"
            "bl.addSubnet('fe80::', 10, 'ipv6');\n"
            "const urls = JSON.parse(process.argv[1]);\n"
            "const out = urls.map((raw) => {\n"
            "  const u = new URL(raw);\n"
            "  const h = u.hostname.replace(/^\\[|\\]$/g, '').toLowerCase().replace(/\\.$/, '');\n"
            "  const ipKind = net.isIP(h);\n"
            "  const blocked = (u.protocol !== 'https:' || h === 'localhost' "
            "|| h.endsWith('.localhost') || "
            "(ipKind === 4 && bl.check(h, 'ipv4')) || (ipKind === 6 && bl.check(h, 'ipv6')));\n"
            "  return { raw, protocol: u.protocol, hostname: h, blocked };\n"
            "});\n"
            "console.log(JSON.stringify(out));\n"
        )
        n_res = subprocess.run(
            [node24, "-e", node_script, json.dumps(list(accepted_urls))],
            capture_output=True,
            text=True,
            check=True,
        )
        for row in json.loads(n_res.stdout):
            assert row["protocol"] == "https:" and row["blocked"] is False, row

    # Exercise FULL auth-check step selection across all 4 jobs:
    # genuine overrides, invalid overrides, explicit fail-closed, and optional all-available.
    claude_auth = next(str(s["run"]) for s in claude_job["steps"] if s.get("id") == "auth-check")
    codex_auth = next(str(s["run"]) for s in codex_job["steps"] if s.get("id") == "auth-check")
    g_omni_auth = next(str(s["run"]) for s in gemini_omni["steps"] if s.get("id") == "auth-check")
    g_dir_auth = next(str(s["run"]) for s in gemini_banked["steps"] if s.get("id") == "auth-check")
    assert "MODEL_INPUT:-gemini-4-neon" in g_dir_auth

    for tag, run_src, prov, valid_models, ok_env in (
        (
            "claude",
            claude_auth,
            "anthropic-banked-sota",
            ("claude-opus-5-5", "opus"),
            {"ANTHROPIC_API_KEY": "synthetic"},
        ),
        (
            "codex",
            codex_auth,
            "openai-codex",
            ("gpt-6.3-astra", "openai/gpt-6.3-astra"),
            {"OPENAI_API_KEY": "synthetic"},
        ),
        (
            "gemini_omni",
            g_omni_auth,
            "omniroute",
            ("gemini-4-neon", "gemini-3.8-flash"),
            {
                "OMNIROUTE_API_KEY": "synthetic",
                "OMNIROUTE_BASE_URL": "https://omniroute.example.com/v1",
            },
        ),
        (
            "gemini_direct",
            g_dir_auth,
            "google-gemini",
            ("gemini-4-neon", "gemini-3.8-flash"),
            {"GEMINI_API_KEY": "synthetic"},
        ),
    ):
        for m in valid_models:
            rc, outs, log, _ = _run_auth_check(
                bash_bin,
                run_src,
                tmp_path,
                f"{tag}_ok_{m.replace('/', '_')}",
                {"PROVIDER_CHOICE": prov, "MODEL_INPUT": m, **ok_env},
            )
            assert rc == 0 and outs.get("has_key") == "true", f"{tag}/{m}: rc={rc} {log}"
        for bad_m in ("-leading-dash", "a-]", "a0-]]", "bad;cmd"):
            rc, _, _, _ = _run_auth_check(
                bash_bin,
                run_src,
                tmp_path,
                f"{tag}_badm",
                {"PROVIDER_CHOICE": prov, "MODEL_INPUT": bad_m, **ok_env},
            )
            assert rc == 2, f"{tag} failed to reject invalid model {bad_m!r}: rc={rc}"

    # Explicit requests with missing/invalid route MUST fail closed (rc=1) with NO fallback.
    rc, _, _, _ = _run_auth_check(
        bash_bin,
        claude_auth,
        tmp_path,
        "claude_exp_omni_no_fb",
        {
            "PROVIDER_CHOICE": "omniroute",
            "ANTHROPIC_API_KEY": "synthetic",
            "OMNIROUTE_API_KEY": "synthetic",
            "OMNIROUTE_BASE_URL": "https://127.0.0.1:20128/v1",
        },
    )
    assert rc == 1
    rc, _, _, _ = _run_auth_check(
        bash_bin,
        claude_auth,
        tmp_path,
        "claude_exp_banked_missing",
        {"PROVIDER_CHOICE": "anthropic-banked-sota"},
    )
    assert rc == 1
    rc, _, _, _ = _run_auth_check(
        bash_bin,
        codex_auth,
        tmp_path,
        "codex_exp_omni_no_fb",
        {
            "PROVIDER_CHOICE": "omniroute",
            "OPENAI_API_KEY": "synthetic",
            "OMNIROUTE_API_KEY": "synthetic",
            "OMNIROUTE_BASE_URL": "http://omniroute.example.com/v1",
        },
    )
    assert rc == 1
    rc, _, _, _ = _run_auth_check(
        bash_bin,
        codex_auth,
        tmp_path,
        "codex_exp_direct_missing",
        {"PROVIDER_CHOICE": "openai-codex"},
    )
    assert rc == 1
    rc, _, _, _ = _run_auth_check(
        bash_bin,
        g_omni_auth,
        tmp_path,
        "gemini_exp_omni_missing",
        {"PROVIDER_CHOICE": "omniroute"},
    )
    assert rc == 1
    rc, _, _, _ = _run_auth_check(
        bash_bin,
        g_omni_auth,
        tmp_path,
        "gemini_exp_omni_loopback",
        {
            "PROVIDER_CHOICE": "omniroute",
            "OMNIROUTE_API_KEY": "synthetic",
            "OMNIROUTE_BASE_URL": "https://127.0.0.1:20128/v1",
        },
    )
    assert rc == 1
    rc, _, _, _ = _run_auth_check(
        bash_bin,
        g_dir_auth,
        tmp_path,
        "gemini_exp_direct_missing",
        {"PROVIDER_CHOICE": "google-gemini"},
    )
    assert rc == 1

    # Optional all-available skips cleanly (rc=0, has_key=false) and allows direct fallback.
    for tag, run_src in (("c", claude_auth), ("x", codex_auth), ("g", g_omni_auth)):
        rc, outs, log, _ = _run_auth_check(
            bash_bin,
            run_src,
            tmp_path,
            f"all_avail_skip_{tag}",
            {"PROVIDER_CHOICE": "all-available"},
        )
        assert rc == 0 and outs.get("has_key") == "false", f"{tag}: {log}"
    rc, outs, _, _ = _run_auth_check(
        bash_bin,
        claude_auth,
        tmp_path,
        "all_avail_claude_fb",
        {"PROVIDER_CHOICE": "all-available", "ANTHROPIC_API_KEY": "synthetic"},
    )
    assert rc == 0 and outs.get("has_key") == "true" and outs.get("use_omniroute") == "false"
    rc, outs, _, _ = _run_auth_check(
        bash_bin,
        codex_auth,
        tmp_path,
        "all_avail_codex_fb",
        {"PROVIDER_CHOICE": "all-available", "OPENAI_API_KEY": "synthetic"},
    )
    assert rc == 0 and outs.get("has_key") == "true" and outs.get("use_omniroute") == "false"

    # Verify living ADRs and API_BANK_RUNBOOK reconcile environments and workflow count.
    actual_wf_count = len(list((REPO_ROOT / ".github" / "workflows").glob("*.yml")))
    adr12_text = (REPO_ROOT / "docs" / "adr" / "ADR-0012.md").read_text(encoding="utf-8")
    assert f"{actual_wf_count} SHA-pinned workflows" in adr12_text
    assert (
        f"`{actual_wf_count}/{actual_wf_count}` SHA-pinned GitHub Actions workflows" in adr12_text
    )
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
    """Negative controls for _audit_multi_model_gemini_jobs, isolated trust, and output receipts."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "multi-model-sota.yml"
    doc = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    base_jobs = doc["jobs"]
    assert sota_mod._audit_multi_model_gemini_jobs(base_jobs) == []

    # M4a: job with NO environment referencing GEMINI_API_KEY must fail closed.
    no_env_leak = copy.deepcopy(base_jobs)
    no_env_leak["unenv-leak"] = {
        "runs-on": "ubuntu-latest",
        "steps": [{"run": "echo ok", "env": {"LEAK": "${{ secrets.GEMINI_API_KEY }}"}}],
    }
    assert "forbidden_secret_outside_gemini_banked:unenv-leak:GEMINI_API_KEY" in (
        sota_mod._audit_multi_model_gemini_jobs(no_env_leak)
    )

    # M4b / M5: gemini-omniroute if: always() must fail closed.
    omni_always = copy.deepcopy(base_jobs)
    omni_always["gemini-omniroute"]["if"] = "always()"
    assert "multi_model_workflow_missing_gemini_omniroute_job" in (
        sota_mod._audit_multi_model_gemini_jobs(omni_always)
    )

    # Mapping-form sota-automation referencing GEMINI_API_KEY must fail closed.
    mapped_env_jobs = copy.deepcopy(base_jobs)
    mapped_env_jobs["gemini-omniroute"]["environment"] = {"name": "sota-automation"}
    mapped_env_jobs["gemini-omniroute"]["env"] = {"LEAK": "${{ secrets.GEMINI_API_KEY }}"}
    assert "forbidden_secret_in_sota_automation:gemini-omniroute:GEMINI_API_KEY" in (
        sota_mod._audit_multi_model_gemini_jobs(mapped_env_jobs)
    )

    # Weakening Claude or Codex HTTPS validator / ERE must fail closed in the auditor.
    for sibling in ("claude-omniroute-or-anthropic-banked", "codex-omniroute-or-openai"):
        weak_sib = copy.deepcopy(base_jobs)
        for s in weak_sib[sibling]["steps"]:
            if s.get("id") == "auth-check":
                s["run"] = str(s["run"]).replace('!= "https"', 'not in ("http", "https")')
        assert f"multi_model_workflow_weak_omniroute_validator:{sibling}" in (
            sota_mod._audit_multi_model_gemini_jobs(weak_sib)
        )

    # Full guard mutations on BOTH Gemini job paths (B1, B2, B2b, B2c, B2d, B3a, B3b, B4b, B4c,
    # B4d, B5, C1, C2, C3, unguarded working-directory, verify-output mutations).
    for job_key in ("gemini-omniroute", "gemini-google-banked"):
        # Non-string element in tools.exclude must fail closed cleanly (no TypeError).
        mut = copy.deepcopy(base_jobs)
        gs = next(
            s
            for s in mut[job_key]["steps"]
            if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
        )
        cfg = json.loads(gs["with"]["settings"])
        cfg["tools"]["exclude"] = [{"unhashable": True}]
        gs["with"]["settings"] = json.dumps(cfg)
        assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
            sota_mod._audit_multi_model_gemini_jobs(mut)
        )

        # B4d: ignoreLocalEnv=False
        mut = copy.deepcopy(base_jobs)
        gs = next(
            s
            for s in mut[job_key]["steps"]
            if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
        )
        cfg = json.loads(gs["with"]["settings"])
        cfg["advanced"]["ignoreLocalEnv"] = False
        gs["with"]["settings"] = json.dumps(cfg)
        assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
            sota_mod._audit_multi_model_gemini_jobs(mut)
        )

        # C3: REVIEW.md omitted from context.fileName
        mut = copy.deepcopy(base_jobs)
        gs = next(
            s
            for s in mut[job_key]["steps"]
            if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
        )
        cfg = json.loads(gs["with"]["settings"])
        cfg["context"]["fileName"] = ["AGENTS.md", "GEMINI.md"]
        gs["with"]["settings"] = json.dumps(cfg)
        assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
            sota_mod._audit_multi_model_gemini_jobs(mut)
        )

        # B3a & B3b: gemini_cli_version removed or floating "latest"
        for bad_ver in (None, "latest"):
            mut = copy.deepcopy(base_jobs)
            gs = next(
                s
                for s in mut[job_key]["steps"]
                if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
            )
            if bad_ver is None:
                gs["with"].pop("gemini_cli_version", None)
            else:
                gs["with"]["gemini_cli_version"] = bad_ver
            assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
                sota_mod._audit_multi_model_gemini_jobs(mut)
            )

        # B4b & B4c: floating tag or unofficial action
        for bad_uses in (
            "google-github-actions/run-gemini-cli@v0",
            "evil-org/run-gemini-cli@f77273f4c914e4bf38440cf36a0369cb64a37489",
        ):
            mut = copy.deepcopy(base_jobs)
            gs = next(
                s
                for s in mut[job_key]["steps"]
                if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
            )
            gs["uses"] = bad_uses
            assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
                sota_mod._audit_multi_model_gemini_jobs(mut)
            )

        # B2 & B2b: trust step if: false or unsatisfiable condition
        for bad_if in ("false", "steps.auth-check.outputs.has_key == 'never'"):
            mut = copy.deepcopy(base_jobs)
            ts = next(
                s for s in mut[job_key]["steps"] if "trustedFolders.json" in str(s.get("run", ""))
            )
            ts["if"] = bad_if
            assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
                sota_mod._audit_multi_model_gemini_jobs(mut)
            )

        # B2c: continue-on-error: true on trust or verify step
        for target_pred in (
            lambda st: "trustedFolders.json" in str(st.get("run", "")),
            lambda st: st.get("id") == "verify-output",
        ):
            mut = copy.deepcopy(base_jobs)
            target = next(s for s in mut[job_key]["steps"] if target_pred(s))
            target["continue-on-error"] = True
            assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
                sota_mod._audit_multi_model_gemini_jobs(mut)
            )

        # B2d: guard tokens kept only inside shell comments
        mut = copy.deepcopy(base_jobs)
        ts = next(
            s for s in mut[job_key]["steps"] if "trustedFolders.json" in str(s.get("run", ""))
        )
        ts["run"] = "\n".join(
            f"# {ln}" if ".env" in ln or ".gemini ]" in ln else ln
            for ln in str(ts["run"]).splitlines()
        )
        assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
            sota_mod._audit_multi_model_gemini_jobs(mut)
        )

        # B5: actions/checkout moved after trust step
        mut = copy.deepcopy(base_jobs)
        steps = mut[job_key]["steps"]
        ci = next(
            i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("actions/checkout@")
        )
        ti = next(i for i, s in enumerate(steps) if "trustedFolders.json" in str(s.get("run", "")))
        steps[ci], steps[ti] = steps[ti], steps[ci]
        assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
            sota_mod._audit_multi_model_gemini_jobs(mut)
        )

        # B1: trust step moved after run-gemini-cli
        mut = copy.deepcopy(base_jobs)
        steps = mut[job_key]["steps"]
        ti = next(i for i, s in enumerate(steps) if "trustedFolders.json" in str(s.get("run", "")))
        gi = next(
            i
            for i, s in enumerate(steps)
            if str(s.get("uses", "")).startswith("google-github-actions/run-gemini-cli@")
        )
        steps[ti], steps[gi] = steps[gi], steps[ti]
        assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
            sota_mod._audit_multi_model_gemini_jobs(mut)
        )

        # Unguarded working-directory override on trust step
        mut = copy.deepcopy(base_jobs)
        ts = next(
            s for s in mut[job_key]["steps"] if "trustedFolders.json" in str(s.get("run", ""))
        )
        ts["working-directory"] = "../outside-workspace"
        assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
            sota_mod._audit_multi_model_gemini_jobs(mut)
        )

    # C2 & M4b on gemini-omniroute: removing python3 -I or admitting http:// in validator
    for mut_fn in (
        lambda r: r.replace("python3 -I -c", "python3 -c"),
        lambda r: r.replace('!= "https"', 'not in ("http", "https")'),
    ):
        mut = copy.deepcopy(base_jobs)
        a_step = next(s for s in mut["gemini-omniroute"]["steps"] if s.get("id") == "auth-check")
        a_step["run"] = mut_fn(str(a_step["run"]))
        assert "multi_model_workflow_missing_pinned_readonly_gemini_action" in (
            sota_mod._audit_multi_model_gemini_jobs(mut)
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
        env={
            **os.environ,
            "PATH": _isolated_shell_path(),
            "HOME": str(clean_home),
            "GITHUB_WORKSPACE": str(clean_ws),
        },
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
            env={
                **os.environ,
                "PATH": _isolated_shell_path(),
                "HOME": str(bad_home),
                "GITHUB_WORKSPACE": str(bad_ws),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_res.returncode != 0, f"Expected fail-closed rejection for {label}"
        assert not (bad_home / ".gemini" / "trustedFolders.json").exists()

    # Live execution of the normal workflow consumer (verify-output step) on BOTH Gemini jobs
    # against an isolated synthetic git repo: proves rejection of absent/blank/stale/mismatched/
    # error-only/legacy receipts AND verified success binding run/commit/job/attempt/digest.
    git_ws = tmp_path / "synth_git_ws"
    git_ws.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Synthetic Tester",
        "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
        "GIT_COMMITTER_NAME": "Synthetic Tester",
        "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
    }
    git_bin = shutil.which("git") or "/usr/bin/git"
    subprocess.run([git_bin, "-C", str(git_ws), "init", "-q"], env=git_env, check=True)
    (git_ws / "README.md").write_text("synthetic\n", encoding="utf-8")
    (git_ws / "json.py").write_text("raise RuntimeError('poisoned CWD json.py')\n", "utf-8")
    subprocess.run([git_bin, "-C", str(git_ws), "add", "README.md"], env=git_env, check=True)
    subprocess.run(
        [git_bin, "-C", str(git_ws), "commit", "-q", "-m", "synthetic base"],
        env=git_env,
        check=True,
    )
    head_sha = subprocess.run(
        [git_bin, "-C", str(git_ws), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    now_epoch = str(int(time.time()))
    valid_summary = (
        "Reviewed synthetic workspace contract: zero P0/P1 invariants violated and risk intact."
    )

    for job_key in ("gemini-omniroute", "gemini-google-banked"):
        verify_run = next(
            str(s["run"]) for s in base_jobs[job_key]["steps"] if s.get("id") == "verify-output"
        )
        receipt_file = tmp_path / f"{job_key}.receipt.json"
        summary_file = tmp_path / f"{job_key}.step_summary.md"
        base_env = {
            "PATH": _isolated_shell_path(),
            "GITHUB_WORKSPACE": str(git_ws),
            "GITHUB_STEP_SUMMARY": str(summary_file),
            "RECEIPT_PATH": str(receipt_file),
            "GEMINI_SUMMARY": valid_summary,
            "GEMINI_ERROR": "",
            "GEMINI_STEP_OUTCOME": "success",
            "EXPECTED_RUN_ID": "99887766",
            "EXPECTED_RUN_ATTEMPT": "2",
            "EXPECTED_JOB": job_key,
            "EXPECTED_SHA": head_sha,
            "EXPECTED_MODEL": "gemini-4-neon",
            "STARTED_AT_EPOCH": now_epoch,
        }

        # Failing controls (including stale pre-existing legacy receipt on disk!)
        failing_cases = (
            ("absent_summary", {"GEMINI_SUMMARY": ""}),
            ("blank_summary", {"GEMINI_SUMMARY": "   \n\t  "}),
            ("trivial_junk", {"GEMINI_SUMMARY": "ok"}),
            ("placeholder_json", {"GEMINI_SUMMARY": "{}"}),
            ("error_only_summary", {"GEMINI_SUMMARY": "Error: 429 quota exceeded on upstream API"}),
            ("error_only_json", {"GEMINI_SUMMARY": '{"error": "401 unauthorized api key"}'}),
            ("non_empty_error_output", {"GEMINI_ERROR": "CLI exited with warning/error"}),
            ("non_success_outcome", {"GEMINI_STEP_OUTCOME": "failure"}),
            ("stale_timestamp", {"STARTED_AT_EPOCH": str(int(time.time()) - 7200)}),
            ("future_timestamp", {"STARTED_AT_EPOCH": str(int(time.time()) + 600)}),
            ("mismatched_sha", {"EXPECTED_SHA": "0" * 40}),
            ("bad_run_id", {"EXPECTED_RUN_ID": "not-a-run"}),
        )
        for case_name, overrides in failing_cases:
            receipt_file.write_text('{"status":"stale_legacy"}\n', encoding="utf-8")
            summary_file.write_text("", encoding="utf-8")
            r = subprocess.run(
                [bash_bin, "-euo", "pipefail", "-c", verify_run],
                cwd=git_ws,
                env={**base_env, **overrides},
                capture_output=True,
                text=True,
                check=False,
            )
            assert r.returncode != 0, f"{job_key}/{case_name} unexpectedly succeeded"
            assert not receipt_file.exists(), f"{job_key}/{case_name} left stale receipt behind"

        # True success control
        summary_file.write_text("", encoding="utf-8")
        ok = subprocess.run(
            [bash_bin, "-euo", "pipefail", "-c", verify_run],
            cwd=git_ws,
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok.returncode == 0, f"{job_key} valid verification failed: {ok.stderr}"
        receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
        expected_digest = hashlib.sha256(valid_summary.encode("utf-8")).hexdigest()
        assert receipt["status"] == "verified"
        assert receipt["run_id"] == "99887766"
        assert receipt["run_attempt"] == 2
        assert receipt["job"] == job_key
        assert receipt["commit_sha"] == head_sha
        assert receipt["output_sha256"] == expected_digest
        assert receipt["output_chars"] == len(valid_summary)
        step_summary = summary_file.read_text(encoding="utf-8")
        assert expected_digest[:16] in step_summary
        assert valid_summary not in step_summary  # Never leak raw provider markdown/payloads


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
