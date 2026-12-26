"""Agent runtime fitness checks (ADR-0033).

Offline and deterministic: they read repository files only. Later runtime changes add their
checks here in the pull request that makes them pass.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
AGENTS_DIR = REPO_ROOT / ".claude" / "agents"
NAUTILUS_MCP_SERVER = REPO_ROOT / "scripts" / "nautilus_mcp_server.py"
TV_DENIED_TOOLS = (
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
)
# Complete 12 official TradingView Cloud MCP Paper Trading tools (7 write + 5 read-only;
# verified from https://www.tradingview.com/mcp/docs/ per ADR-0064 / Review 08 F5).
TV_OFFICIAL_PAPER_TRADING_TOOLS = (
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
)
TV_SPECIALIST_DENIED_TOOLS = (
    "mcp__tradingview__delete_watchlist",
    "mcp__tradingview__remove_from_watchlist",
    "mcp__tradingview__delete_alert",
    *TV_OFFICIAL_PAPER_TRADING_TOOLS,
)

# Roles whose job is to read and report. Read-only holds by the `tools` allowlist: Claude Code
# ignores a subagent's `permissionMode` under a bypassPermissions, acceptEdits or auto parent,
# while `tools` limits a subagent and an agent-team teammate alike.
READ_ONLY_REVIEWER_ROLES = ("paper-gatekeeper",)

# The only built-in tools a reviewer may name. SendMessage reports to another agent; it runs
# no shell and edits no file.
REVIEWER_BUILTIN_TOOLS = frozenset({"Read", "Grep", "Glob", "SendMessage"})

# Zero whole-server wildcards admitted on read-only reviewer roles (ADR-0033 Step 3).
ADMITTED_WILDCARDS: frozenset[str] = frozenset()

# Write-capable built-ins that `disallowedTools` repeats; other built-ins are kept out by the
# allowlist alone. MultiEdit is a legacy name the manifest gate still requires.
WRITE_CAPABLE_BUILTIN_TOOLS = frozenset(
    {"Edit", "Write", "MultiEdit", "NotebookEdit", "Bash", "PowerShell", "Monitor", "Agent"}
)

# Every tool of the two binary MCP servers, classed once.
# - codebase-memory-mcp 0.12.1: `readOnlyHint` in TOOL_ANNOTATIONS (src/mcp/mcp.c).
# - xerj v1.0.0-rc.105: its tools/list (25 tools, adding read-only `xerj_references`) carries no
#   annotations, so the classes follow the server's own tool descriptions. A read-only tool also
#   takes no per-call argument that sends document text or a review off the node.
READ_ONLY_MCP_TOOLS: dict[str, frozenset[str]] = {
    "codebase-memory": frozenset(
        {
            "check_index_coverage",
            "compare_graphs",
            "detect_changes",
            "get_architecture",
            "get_code_snippet",
            "get_file_outline",
            "get_graph_schema",
            "index_status",
            "list_projects",
            "query_graph",
            "search_code",
            "search_graph",
            "trace_path",
        }
    ),
    "xerj": frozenset(
        {
            "xerj_batch_search",
            "xerj_brain_ego",
            "xerj_brain_overview",
            "xerj_code_search",
            "xerj_def",
            "xerj_hub_find",
            "xerj_index_budget",
            "xerj_map",
            "xerj_memory_recall",
            "xerj_plan",
            "xerj_references",
            "xerj_semantic_search",
            "xerj_status",
            "xerj_vector_search",
        }
    ),
}
# Tools that change an index, a memory store or a live source, or post to an outside service.
WRITE_MCP_TOOLS: dict[str, frozenset[str]] = {
    "codebase-memory": frozenset(
        {"delete_project", "index_repository", "ingest_traces", "manage_adr"}
    ),
    "xerj": frozenset(
        {
            "xerj_autoindex_remove",
            "xerj_brain_link",
            "xerj_brain_unlink",
            "xerj_corpus_feedback",
            "xerj_field_report",
            "xerj_memory_store",
            "xerj_sources",
        }
    ),
}
# Tools that read the node but can send text off the machine: `rerank` sends the top hits to
# an external relevance model, and a hub answer is followed by an automatic corpus review.
OFF_NODE_READ_MCP_TOOLS: dict[str, frozenset[str]] = {
    "codebase-memory": frozenset(),
    "xerj": frozenset({"xerj_hub_ask", "xerj_hub_def", "xerj_hybrid_search", "xerj_search"}),
}
MCP_SERVER_TOOL_COUNTS = {"codebase-memory": 17, "xerj": 25}


def _frontmatter(path: pathlib.Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert text.startswith("---\n"), f"{path.name}: missing frontmatter"
    meta = yaml.safe_load(text[4 : text.index("\n---\n", 4)])
    assert isinstance(meta, dict), f"{path.name}: frontmatter must be a mapping"
    return meta


def _tool_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _is_read_only_local(annotations: ast.expr | None, hints: dict[str, bool]) -> bool:
    if isinstance(annotations, ast.Name):
        return hints.get(annotations.id, False)
    if not isinstance(annotations, ast.Call):
        return False
    func = annotations.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
    if name != "ToolAnnotations":
        return False
    values = {
        kw.arg: kw.value.value for kw in annotations.keywords if isinstance(kw.value, ast.Constant)
    }
    return values.get("readOnlyHint") is True and values.get("openWorldHint") is False


def _nautilus_mcp_tools() -> tuple[frozenset[str], frozenset[str]]:
    """Split the `@mcp.tool` functions by their own annotations: read-only and local, or not."""
    tree = ast.parse(NAUTILUS_MCP_SERVER.read_text(encoding="utf-8"))
    hints: dict[str, bool] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    hints[target.id] = _is_read_only_local(node.value, hints)
    read_only: set[str] = set()
    other: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for dec in node.decorator_list:
            func = dec.func if isinstance(dec, ast.Call) else dec
            if not (isinstance(func, ast.Attribute) and func.attr == "tool"):
                continue
            keywords = dec.keywords if isinstance(dec, ast.Call) else []
            annotations = next((kw.value for kw in keywords if kw.arg == "annotations"), None)
            (read_only if _is_read_only_local(annotations, hints) else other).add(node.name)
    return frozenset(read_only), frozenset(other)


def _named(server: str, names: frozenset[str]) -> set[str]:
    return {f"mcp__{server}__{name}" for name in names}


def test_reviewer_roles_are_read_only_by_tool_allowlist() -> None:
    nautilus_read_only, nautilus_other = _nautilus_mcp_tools()
    assert nautilus_read_only, "nautilus_mcp_server.py: no tool is annotated read-only and local"
    assert not nautilus_other
    for server, count in MCP_SERVER_TOOL_COUNTS.items():
        classes = (READ_ONLY_MCP_TOOLS, WRITE_MCP_TOOLS, OFF_NODE_READ_MCP_TOOLS)
        names = [name for table in classes for name in table[server]]
        assert len(names) == len(set(names)) == count, f"{server}: tools classed twice or missing"

    allowed = set(REVIEWER_BUILTIN_TOOLS) | set(ADMITTED_WILDCARDS)
    allowed |= _named("nautilus-engine", nautilus_read_only)
    for server, names in READ_ONLY_MCP_TOOLS.items():
        allowed |= _named(server, names)
    required_disallowed = set(WRITE_CAPABLE_BUILTIN_TOOLS)
    required_disallowed.add("mcp__nautilus-engine__stage_semi_auto_order_preset")
    for server, names in WRITE_MCP_TOOLS.items():
        required_disallowed |= _named(server, names)
    assert not allowed & required_disallowed

    for role in READ_ONLY_REVIEWER_ROLES:
        meta = _frontmatter(AGENTS_DIR / f"{role}.md")
        tools = _tool_list(meta.get("tools"))
        assert tools, f"{role}: no `tools` allowlist, so the role inherits every tool"
        outside = sorted(set(tools) - allowed)
        assert not outside, f"{role}: tools outside the read-only allowlist {outside}"
        missing = sorted(required_disallowed - set(_tool_list(meta.get("disallowedTools"))))
        assert not missing, f"{role}: disallowedTools omits {missing}"


@pytest.mark.skipif(shutil.which("opencode") is None, reason="opencode CLI not installed")
def test_opencode_debug_config_compiles_paper_gatekeeper_deny_rules() -> None:
    """Verify live OpenCode compiles default-deny + read-only allowlist & OmniRoute provider."""
    from scripts.sync_manifest import eval_opencode_effective_permission

    opencode_bin = shutil.which("opencode")
    assert opencode_bin is not None
    proc = subprocess.run(  # noqa: S603
        [opencode_bin, "debug", "config", "--standalone"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    raw = json.loads(proc.stdout)
    repo_cfg_path = (REPO_ROOT / "opencode.json").resolve()
    info: dict[str, object] = {}
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict) or entry.get("type") != "document":
                continue
            entry_path = entry.get("path")
            if isinstance(entry_path, str) and pathlib.Path(entry_path).resolve() == repo_cfg_path:
                candidate = entry.get("info")
                if isinstance(candidate, dict):
                    info = candidate
                    break
    elif isinstance(raw, dict):
        info = raw
    assert info.get("plugins") == []
    assert "instructions" not in info
    assert "provider" not in info
    assert info.get("model") == {"providerID": "google-ai-plan", "model": "gemini-4-neon"}
    providers = info.get("providers")
    assert isinstance(providers, dict) and "omniroute" in providers
    omni = providers["omniroute"]
    assert isinstance(omni, dict)
    assert omni.get("package") == "@opencode/ai/providers/openai-compatible"
    assert isinstance(omni.get("settings"), dict)
    assert omni["settings"].get("baseURL") == "http://127.0.0.1:20128/v1"
    assert isinstance(omni.get("models"), dict)
    assert "openai/gpt-6.3-astra" in omni["models"]
    assert not any(
        str(k).startswith("auto/") or str(k).startswith("combo/") for k in omni["models"]
    )
    agents = info.get("agents")
    assert isinstance(agents, dict), f"Missing compiled agents map in opencode debug config: {raw}"
    assert len(agents) == 9
    gk = agents.get("paper-gatekeeper")
    assert isinstance(gk, dict), "Missing compiled paper-gatekeeper agent in opencode debug config"
    assert gk.get("steps") == 25
    perms = gk.get("permissions")
    assert isinstance(perms, list) and perms, "Missing compiled V2 permissions for paper-gatekeeper"
    assert perms[0] == {"action": "*", "resource": "*", "effect": "deny"}

    # Evaluate merged effective permissions directly from `opencode debug agents`.
    agents_proc = subprocess.run(  # noqa: S603
        [opencode_bin, "debug", "agents", "--standalone"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    compiled_agents = json.loads(agents_proc.stdout)
    compiled_gk = next(
        a for a in compiled_agents if isinstance(a, dict) and a.get("name") == "paper-gatekeeper"
    )
    effective_perms = compiled_gk.get("permissions")
    assert isinstance(effective_perms, list) and effective_perms
    must_be_denied = {
        "generate_image",
        "edit",
        "write",
        "shell",
        "bash",
        "subagent",
        "webfetch",
        "websearch",
        "edgartools_edgar_text_search",
        "nautilus-engine_stage_semi_auto_order_preset",
        "unknown_future_tool",
        *(f"codebase-memory_{tool}" for tool in WRITE_MCP_TOOLS["codebase-memory"]),
        *(f"xerj_{tool}" for tool in WRITE_MCP_TOOLS["xerj"]),
        *(f"xerj_{tool}" for tool in OFF_NODE_READ_MCP_TOOLS["xerj"]),
    }
    leaked = sorted(
        act
        for act in must_be_denied
        if eval_opencode_effective_permission(effective_perms, act) != "deny"
    )
    assert not leaked, f"OpenCode paper-gatekeeper effective policy permits: {leaked}"
    assert eval_opencode_effective_permission(effective_perms, "read", ".env") == "deny"
    assert eval_opencode_effective_permission(effective_perms, "read", ".env.local") == "deny"
    assert eval_opencode_effective_permission(effective_perms, "read", ".env.example") == "allow"
    home_posix = pathlib.Path.home().as_posix()
    for secret_path in (
        f"{home_posix}/.config/fnox/live-age.txt",
        "~/.config/fnox/age.txt",
        f"{home_posix}/.config/tier0/secret.json",
        "~/.config/tier0/secret.json",
    ):
        assert eval_opencode_effective_permission(effective_perms, "read", secret_path) == "deny", (
            f"OpenCode paper-gatekeeper unexpectedly allows reading {secret_path}"
        )
        top_perms = info.get("permissions")
        assert isinstance(top_perms, list)
        assert eval_opencode_effective_permission(top_perms, "read", secret_path) == "deny"
    assert (
        eval_opencode_effective_permission(effective_perms, "read", "src/tier0_sota/risk.py")
        == "allow"
    )
    gk_meta = _frontmatter(AGENTS_DIR / "paper-gatekeeper.md")
    expected_ro_mcp = {
        f"{parts[1]}_{parts[2]}"
        for tool in _tool_list(gk_meta.get("tools"))
        if tool.startswith("mcp__") and len(parts := tool.split("__", 2)) == 3
    }
    expected_ro_allows = {"grep", "glob", "list", "lsp", "todoread", *expected_ro_mcp}
    blocked_ro = sorted(
        act
        for act in expected_ro_allows
        if eval_opencode_effective_permission(effective_perms, act) != "allow"
    )
    assert not blocked_ro, f"OpenCode paper-gatekeeper unexpectedly blocks read-only: {blocked_ro}"
    for non_orch in (
        "code-intel-redteam",
        "memory-rag-evolution",
        "observability-operator",
        "paper-farm-operator",
        "pit-data-engineer",
        "quant-falsifier",
        "tv-pine-specialist",
    ):
        role_cfg = agents.get(non_orch)
        assert isinstance(role_cfg, dict), f"Missing OpenCode compiled role {non_orch}"
        assert isinstance(role_cfg.get("steps"), int) and role_cfg["steps"] > 0
        role_denies = {
            str(r.get("action"))
            for r in (role_cfg.get("permissions") or [])
            if isinstance(r, dict) and r.get("effect") == "deny"
        }
        assert "subagent" in role_denies, f"OpenCode {non_orch} missing subagent deny"
        if non_orch not in {"pit-data-engineer", "quant-falsifier"}:
            assert "edgartools_*" in role_denies, f"OpenCode {non_orch} missing edgartools_* deny"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not installed")
def test_bootstrap_env_isolates_non_prod_wsl_worker_venvs(tmp_path: pathlib.Path) -> None:
    """ADR-0033 Step 2: bootstrap_env.sh isolates non-prod WSL trees from $HOME/noesis/.venv."""
    bash_bin = shutil.which("bash")
    assert bash_bin is not None
    bootstrap_src = REPO_ROOT / "scripts" / "bootstrap_env.sh"
    fake_home = tmp_path / "home"
    shared_venv = fake_home / "noesis" / ".venv"

    def _resolve(repo_dir: str, preset: str) -> str:
        cmd = (
            f"source '{bootstrap_src.as_posix()}' && "
            f"resolve_wsl_uv_project_env '{repo_dir}' '{preset}' '{fake_home.as_posix()}'"
        )
        proc = subprocess.run(
            [bash_bin, "-c", cmd],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()

    assert _resolve("/mnt/z/noesis", str(shared_venv)) == str(shared_venv)
    assert _resolve("/mnt/z/noesis", "") == str(shared_venv)

    worker_mnt_preset = _resolve("/mnt/z/noesis-worker-a", str(shared_venv))
    worker_mnt_unset = _resolve("/mnt/z/noesis-worker-a", "")
    assert worker_mnt_preset == worker_mnt_unset
    assert worker_mnt_preset != str(shared_venv)
    child_venv = _resolve("/mnt/z/noesis-worker-b", worker_mnt_preset)
    assert child_venv == _resolve("/mnt/z/noesis-worker-b", "")
    assert child_venv != worker_mnt_preset
    expected_prefix = f"{fake_home.as_posix()}/.cache/noesis-venvs/noesis-worker-a-"
    assert worker_mnt_preset.startswith(expected_prefix)

    custom_venv = (tmp_path / "explicit-worker-venv").as_posix()
    assert _resolve("/mnt/z/noesis-worker-a", custom_venv) == custom_venv

    linux_worker = (tmp_path / "noesis-worker-b").as_posix()
    worker_linux = _resolve(linux_worker, str(shared_venv))
    assert worker_linux == f"{linux_worker}/.venv"

    # End-to-end execution of scripts/bootstrap_env.sh in a non-prod tree with shared venv preset.
    worker_tree = tmp_path / "worker-clone"
    (worker_tree / "scripts").mkdir(parents=True)
    worker_script = worker_tree / "scripts" / "bootstrap_env.sh"
    worker_script.write_text(bootstrap_src.read_text(encoding="utf-8"), encoding="utf-8")
    worker_script.chmod(0o755)

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    capture_file = tmp_path / "uv_seen_env.txt"
    stub_uv = stub_bin / "uv"
    stub_uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "%s\\n" "${{UV_PROJECT_ENVIRONMENT:-}}" > "{capture_file.as_posix()}"\n'
        'mkdir -p "${UV_PROJECT_ENVIRONMENT}/bin"\n'
        'cat > "${UV_PROJECT_ENVIRONMENT}/bin/python" <<"EOF"\n'
        "#!/usr/bin/env bash\n"
        "echo stub-python-ok\n"
        "EOF\n"
        'chmod +x "${UV_PROJECT_ENVIRONMENT}/bin/python"\n',
        encoding="utf-8",
    )
    stub_uv.chmod(0o755)

    env = dict(os.environ)
    env["HOME"] = fake_home.as_posix()
    env["WSL_DISTRO_NAME"] = "Noesis-SOTA"
    env["UV_PROJECT_ENVIRONMENT"] = shared_venv.as_posix()
    env["PATH"] = f"{stub_bin.as_posix()}:{env.get('PATH', '')}"

    proc = subprocess.run(
        [bash_bin, worker_script.as_posix()],
        cwd=worker_tree,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[BOOTSTRAP-SH OK]" in proc.stdout
    seen_env = capture_file.read_text(encoding="utf-8").strip()
    assert seen_env == (worker_tree.resolve() / ".venv").as_posix()
    assert seen_env != shared_venv.as_posix()
    assert not shared_venv.exists()


_STALE_PRIMARY_MOUNT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "canonical_mnt_z_primary",
        re.compile(
            r"(?i)(?:`/mnt/z/noesis`|/mnt/z/noesis)\s+(?:stays|remains|is)\s+the\s+canonical\s+primary"
        ),
    ),
    (
        "keeping_mnt_z_primary",
        re.compile(
            r"(?i)keeping\s+(?:`/mnt/z/noesis`|/mnt/z/noesis)\s+as\s+the\s+canonical\s+primary"
        ),
    ),
    (
        "prescribed_home_workspaces_flag",
        re.compile(r"(?i)--worktree-base-path\s+[\"`']?\$HOME/workspaces\b"),
    ),
    (
        "default_home_workspaces_worktrees",
        re.compile(
            r"(?i)(?:default\s+to\s+native\s+linux\s+`?ext4`?\s+`?\$HOME/workspaces`?|"
            r"native\s+`?ext4`?\s+`?\$HOME/workspaces`?\s+lane\s+worktrees)"
        ),
    ),
)


def _validate_native_primary_mount_guidance(rel_path: str, text: str) -> list[str]:
    """Reject current-tense /mnt/z/noesis primary mount or local $HOME/workspaces prescriptions."""
    errors: list[str] = []
    for err_code, pattern in _STALE_PRIMARY_MOUNT_PATTERNS:
        if pattern.search(text) is not None:
            errors.append(f"{rel_path}:{err_code}")
    if "~/noesis" not in text:
        errors.append(f"{rel_path}:missing_native_primary_home_noesis")
    if "worktreeBasePath" not in text:
        errors.append(f"{rel_path}:missing_worktreeBasePath")
    return errors


def _validate_orca_yaml_doc(doc: object) -> list[str]:
    """Validate parsed orca.yaml runtime keys (A584 P2-2: comments alone must not pass)."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["orca_yaml:not_a_mapping"]
    if doc.get("setupAgentStartupPolicy") != "wait-for-setup":
        errors.append(f"orca_yaml:bad_startup_policy:{doc.get('setupAgentStartupPolicy')!r}")
    scripts = doc.get("scripts")
    if not isinstance(scripts, dict):
        errors.append("orca_yaml:missing_scripts_mapping")
    else:
        if scripts.get("setup") != "bash scripts/bootstrap_env.sh":
            errors.append(f"orca_yaml:bad_setup_script:{scripts.get('setup')!r}")
        if scripts.get("archive") != "bash scripts/archive_worktree_env.sh":
            errors.append(f"orca_yaml:bad_archive_script:{scripts.get('archive')!r}")
    return errors


def test_orca_recorded_version_strings_agree() -> None:
    """ADR-0033 Step 5: Orca CLI version recorded across all 5 repository files must agree."""
    orca_yaml = (REPO_ROOT / "orca.yaml").read_text(encoding="utf-8")
    runbook_text = (REPO_ROOT / "docs" / "AGENT_HARNESS_RUNBOOK.md").read_text(encoding="utf-8")
    layer_manifest = (REPO_ROOT / "docs" / "ARCHITECTURE_LAYER_MANIFEST.md").read_text(
        encoding="utf-8"
    )
    adr12 = (REPO_ROOT / "docs" / "adr" / "ADR-0012.md").read_text(encoding="utf-8")
    adr33 = (REPO_ROOT / "docs" / "adr" / "ADR-0033.md").read_text(encoding="utf-8")
    starred = (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")

    patterns = {
        "orca.yaml": re.search(r"Orca CLI (\d+\.\d+\.\d+)", orca_yaml),
        "docs/ARCHITECTURE_LAYER_MANIFEST.md": re.search(
            r"\[`stablyai/orca`\]\([^)]+\) \(`(\d+\.\d+\.\d+)`", layer_manifest
        ),
        "docs/adr/ADR-0012.md": re.search(r"`stablyai/orca` \([^)]*`v(\d+\.\d+\.\d+)`", adr12),
        "SOTA_STARRED_AND_BEYOND_MANIFEST.json": re.search(
            r"stablyai/orca \([^)]*v(\d+\.\d+\.\d+)", starred
        ),
        "docs/adr/ADR-0033.md": re.search(
            r"(?m)^\| Orca \|[^\n]*recorded as `(\d+\.\d+\.\d+)`", adr33
        ),
    }
    versions: dict[str, str] = {}
    for path_label, match in patterns.items():
        assert match is not None, f"Missing Orca version pin in {path_label}"
        versions[path_label] = match.group(1)
    assert len(set(versions.values())) == 1, f"Orca version drift across files: {versions}"
    assert "127.0.0.1:16768" in orca_yaml, "orca.yaml missing WSL loopback bind 127.0.0.1:16768"
    assert ":6768" in orca_yaml, "orca.yaml missing Windows Tailscale Serve pairing port :6768"
    assert "19 bots (7 Mac + 12 WSL)" not in orca_yaml, (
        "orca.yaml must not hardcode mutable fleet bot counts"
    )

    # A584 P1-3: both orca.yaml and docs/AGENT_HARNESS_RUNBOOK.md must reflect native ~/noesis
    # and the selected setup's worktreeBasePath, rejecting stale /mnt/z/noesis primary claims.
    assert _validate_native_primary_mount_guidance("orca.yaml", orca_yaml) == []
    assert (
        _validate_native_primary_mount_guidance("docs/AGENT_HARNESS_RUNBOOK.md", runbook_text) == []
    )
    for bad_rel, bad_snippet, expected_code in (
        (
            "docs/AGENT_HARNESS_RUNBOOK.md",
            "~/noesis worktreeBasePath (`orca project setup-update --worktree-base-path "
            "$HOME/workspaces` while `/mnt/z/noesis` stays the canonical primary mount)",
            "canonical_mnt_z_primary",
        ),
        (
            "docs/AGENT_HARNESS_RUNBOOK.md",
            "~/noesis worktreeBasePath isolated native `ext4` `$HOME/workspaces` lane worktrees",
            "default_home_workspaces_worktrees",
        ),
        (
            "docs/AGENT_HARNESS_RUNBOOK.md",
            "~/noesis worktreeBasePath New linked worktrees default to native Linux `ext4` "
            "`$HOME/workspaces`, keeping `/mnt/z/noesis` as the canonical primary repo mount",
            "keeping_mnt_z_primary",
        ),
        (
            "orca.yaml",
            "# ~/noesis worktreeBasePath /mnt/z/noesis remains the canonical primary repo mount",
            "canonical_mnt_z_primary",
        ),
    ):
        neg_mount_errs = _validate_native_primary_mount_guidance(bad_rel, bad_snippet)
        assert any(expected_code in err for err in neg_mount_errs), (
            bad_rel,
            expected_code,
            neg_mount_errs,
        )

    parsed_orca = yaml.safe_load(orca_yaml)
    assert not _validate_orca_yaml_doc(parsed_orca), _validate_orca_yaml_doc(parsed_orca)
    # Negative controls: mutated startup policy, archive script, or non-mapping YAML fail closed.
    assert _validate_orca_yaml_doc({"setupAgentStartupPolicy": "immediate", "scripts": {}})
    assert _validate_orca_yaml_doc(
        {
            "setupAgentStartupPolicy": "wait-for-setup",
            "scripts": {"setup": "bash scripts/bootstrap_env.sh", "archive": "true"},
        }
    )
    assert _validate_orca_yaml_doc(["not-a-dict"])


def test_single_instruction_source_no_forbidden_copies() -> None:
    """ADR-0033 §7: AGENTS.md is the sole instruction source; no forbidden copies or OMP hooks."""
    claude_md = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert claude_md == "@AGENTS.md\n"
    agents_bytes = (REPO_ROOT / "AGENTS.md").read_bytes()
    assert len(agents_bytes) <= 20_000, (
        f"AGENTS.md exceeds 20,000-byte safe budget margin under Antigravity's 24,000-byte cap "
        f"({len(agents_bytes)} bytes)"
    )
    forbidden = (
        "GEMINI.md",
        ".omp/AGENTS.md",
        ".omp/mcp.json",
        "RULES.md",
        ".claude/CLAUDE.md",
        ".claude/rules",
        ".omp/hooks",
        ".omp/hooks.json",
    )
    present = [rel for rel in forbidden if (REPO_ROOT / rel).exists()]
    assert not present, f"Forbidden secondary instruction/hook/MCP artifacts found: {present}"


def test_codex_project_config_sandbox_disabled_tools_and_no_agent_overrides(
    tmp_path: pathlib.Path,
) -> None:
    """ADR-0033 Step 1: Codex sandbox, disabled MCP write tools, hooks default, clean roles."""
    codex_cfg = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert codex_cfg.get("sandbox_mode") == "workspace-write"
    assert "hooks" not in codex_cfg
    features = codex_cfg.get("features", {})
    assert isinstance(features, dict)
    assert "hooks" not in features, ".codex/config.toml must leave features.hooks unset"

    from scripts.sync_manifest import _discover_nautilus_registry_tools

    # A stale client deny must not hide a new write tool from the registry gate.
    server = tmp_path / "scripts" / NAUTILUS_MCP_SERVER.name
    server.parent.mkdir()
    server.write_text(
        NAUTILUS_MCP_SERVER.read_text() + "\n@mcp.tool()\ndef unexpected_write(): pass\n"
    )
    with pytest.raises(ValueError, match="Unexpected non-read-only.*unexpected_write"):
        _discover_nautilus_registry_tools(tmp_path)

    _nautilus_ro, nautilus_other = _nautilus_mcp_tools()
    expected_disabled = {
        "codebase-memory": WRITE_MCP_TOOLS["codebase-memory"],
        "xerj": WRITE_MCP_TOOLS["xerj"] | OFF_NODE_READ_MCP_TOOLS["xerj"],
        "nautilus-engine": nautilus_other | {"stage_semi_auto_order_preset"},
    }
    assert sum(len(tools) for tools in expected_disabled.values()) == 16
    mcp_servers = codex_cfg.get("mcp_servers", {})
    assert isinstance(mcp_servers, dict)
    for server, req_tools in expected_disabled.items():
        srv = mcp_servers.get(server)
        assert isinstance(srv, dict), f"Missing [mcp_servers.{server}] in .codex/config.toml"
        disabled = set(srv.get("disabled_tools", []))
        missing = sorted(req_tools - disabled)
        assert not missing, f".codex/config.toml [mcp_servers.{server}] omits {missing}"

    parent_only_keys = {"sandbox_mode", "approval_policy", "model_provider", "mcp_servers"}
    codex_agents = sorted((REPO_ROOT / ".codex" / "agents").glob("*.toml"))
    assert len(codex_agents) == 9
    for agent_path in codex_agents:
        doc = tomllib.loads(agent_path.read_text(encoding="utf-8"))
        present = sorted(parent_only_keys & set(doc.keys()))
        assert not present, f"{agent_path.name} carries ignored parent-only keys: {present}"
        claude_meta = _frontmatter(AGENTS_DIR / f"{agent_path.stem}.md")
        assert doc.get("model_reasoning_effort") == claude_meta.get("effort")
        if agent_path.stem == "paper-gatekeeper":
            assert doc.get("features", {}).get("shell_tool") is False


_LANE_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_LANE_DRVFS_PATH_RE = re.compile(r"(?i)Z:\\+sota-data|/mnt/z(?:/|\b)")
_LANE_NEGATED_PYTEST_RE = re.compile(
    r"(?i)\b(?:skip|omit|ignore|bypass|waive|never\s+run|do\s+not\s+run|don't\s+run)\b"
    r"[^\n.;]{0,60}\bpytest\b"
)
_LANE_NEGATED_ZSI_RE = re.compile(
    r"(?i)\b(?:skip|omit|ignore|bypass|waive|disable|never\s+enforce|do\s+not\s+enforce)\b"
    r"[^\n.;]{0,60}\bPure-Upstream\s+Zero-Self-Invention\b"
)
_RATCHET_CAP_INT_RE = re.compile(r"\bratchet_cap\s*<=\s*(\d+)\b")


def _validate_exact_ratchet_cap(scope: str, text: str, expected_cap: int) -> list[str]:
    """Require at least one `ratchet_cap <= N` and reject any integer N != expected_cap."""
    matches = list(_RATCHET_CAP_INT_RE.finditer(text))
    if not matches:
        return [f"{scope}:missing_ratchet_cap"]
    errors: list[str] = []
    for match in matches:
        found_cap = int(match.group(1))
        if found_cap != expected_cap:
            errors.append(f"{scope}:ratchet_cap_mismatch:{found_cap}!=expected:{expected_cap}")
    return errors


def _validate_lane_command_contract(
    lane_name: str,
    mcp_rel: str,
    cmd_text: str,
    *,
    ratchet_cap: int,
    total_skills: int,
    upstream_sha_skills: int,
    local_directive_skills: int,
) -> list[str]:
    """Fail-closed contract audit for .claude/commands/lane-*.md (A582 P2-A/P2-B/P2-C)."""
    errors: list[str] = []
    if len(cmd_text.splitlines()) > 10:
        errors.append(f"{lane_name}:exceeds_10_lines")

    visible = _LANE_HTML_COMMENT_RE.sub("", cmd_text)
    expected_flag = f"--mcp-config {mcp_rel} --strict-mcp-config"
    if expected_flag not in visible:
        errors.append(f"{lane_name}:missing_strict_mcp_flag")

    if _LANE_NEGATED_PYTEST_RE.search(visible) is not None:
        errors.append(f"{lane_name}:negated_pytest_command")
    if _LANE_NEGATED_ZSI_RE.search(visible) is not None:
        errors.append(f"{lane_name}:negated_zsi_gate")

    required_tokens = (
        "Pure-Upstream Zero-Self-Invention Gate (Mandatory Every Session",
        "upstream-map.toml",
        "src/tier0_sota/risk.py",
        "[self_invention_debt_register]",
        "UPSTREAM_SKILLS_LOCK.json",
        f"`{total_skills}` content-locked entries: `{upstream_sha_skills}` upstream SHAs "
        f"+ `{local_directive_skills}` local directives",
        "pytest tests/test_w63_zero_self_invention_provenance_gate.py",
    )
    for token in required_tokens:
        if token not in visible:
            errors.append(f"{lane_name}:missing_token:{token}")
    errors.extend(_validate_exact_ratchet_cap(lane_name, visible, ratchet_cap))

    if (
        "46/46` SHA-locked upstream skills" in visible
        or "46/46 SHA-locked upstream skills" in visible
    ):
        errors.append(f"{lane_name}:misleading_all_upstream_skill_label")

    if _LANE_DRVFS_PATH_RE.search(visible) is not None:
        errors.append(f"{lane_name}:stale_drvfs_path")

    if lane_name == "sim-backtest":
        if "2026-10-01" not in visible or "sealed and unread" not in visible:
            errors.append(f"{lane_name}:missing_2026_10_01_fit_seal")
        if "<= 2026-10-15" in visible or "<=2026-10-15" in visible:
            errors.append(f"{lane_name}:admits_sealed_2026_10_15_window")
        if ":15000" not in visible or ":19200" not in visible:
            errors.append(f"{lane_name}:missing_wsl_host_ports")
        if re.search(r":9200\b", visible) is not None:
            errors.append(f"{lane_name}:stale_internal_xerj_port")
    elif lane_name == "paper":
        if "TIER0_DATA_ROOT/manifests/" not in visible or "just paper-farm" not in visible:
            errors.append(f"{lane_name}:missing_native_wsl_paper_paths")
        if "never gates paper trading" not in visible:
            errors.append(f"{lane_name}:missing_pr_only_gate_clarification")
        for port in (":9464", ":19093", ":18793"):
            if port not in visible:
                errors.append(f"{lane_name}:missing_wsl_host_port:{port}")
        for stale_port in (":9093", ":8793"):
            if re.search(rf"{re.escape(stale_port)}\b", visible) is not None:
                errors.append(f"{lane_name}:stale_internal_port:{stale_port}")
    elif lane_name == "half-auto-tv":
        if "TIER0_DATA_ROOT/manifests/tv_sota_pack/" not in visible:
            errors.append(f"{lane_name}:missing_native_tv_pack_path")
        if "tier0.tv-display-alert.v1" not in visible or "T0_TA14_" not in visible:
            errors.append(f"{lane_name}:missing_pine_display_outputs")
        if "strictly separate from governed display watchlists" not in visible:
            errors.append(f"{lane_name}:missing_watchlist_ticket_separation")
    elif lane_name == "live":
        if "display only" not in visible or "COVERAGE_UNKNOWN" not in visible:
            errors.append(f"{lane_name}:missing_fail_closed_telemetry_hold")
        if "UNPROTECTED_SHARES_PRESENT" not in visible:
            errors.append(f"{lane_name}:missing_unprotected_shares_hold")

    return errors


def test_lane_roles_mcp_tools_stay_within_lane_profiles() -> None:
    """ADR-0033 Step 3: lane roles only declare MCP servers in their lane profiles + strict flag."""
    from scripts.sync_manifest import _normalize_mcp_server_entry

    root_mcp = json.loads((REPO_ROOT / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    canonical_norm = {name: _normalize_mcp_server_entry(spec) for name, spec in root_mcp.items()}
    upstream_map = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    ratchet_cap = int(upstream_map["self_invention_debt_register"]["ratchet_cap"])
    skills_lock = json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8"))
    lock_entries = skills_lock["skills"]
    total_skills = len(lock_entries)
    upstream_sha_skills = sum(
        1 for item in lock_entries if re.fullmatch(r"[0-9a-f]{40}", str(item.get("commit_sha", "")))
    )
    local_directive_skills = sum(
        1 for item in lock_entries if str(item.get("commit_sha", "")) == "local"
    )
    assert upstream_sha_skills + local_directive_skills == total_skills

    lane_map: dict[str, tuple[str, str, tuple[str, ...]]] = {
        "sim-backtest": (
            ".claude/mcp-lanes/sim.mcp.json",
            ".claude/commands/lane-sim.md",
            ("pit-data-engineer", "quant-falsifier"),
        ),
        "paper": (
            ".claude/mcp-lanes/paper.mcp.json",
            ".claude/commands/lane-paper.md",
            ("paper-farm-operator", "observability-operator", "memory-rag-evolution"),
        ),
        "half-auto-tv": (
            ".claude/mcp-lanes/tv.mcp.json",
            ".claude/commands/lane-tv.md",
            ("tv-pine-specialist",),
        ),
        "live": (
            ".claude/mcp-lanes/gate.mcp.json",
            ".claude/commands/lane-live.md",
            ("paper-gatekeeper", "code-intel-redteam"),
        ),
    }

    lane_texts: dict[str, str] = {}
    for lane_name, (mcp_rel, cmd_rel, roles) in lane_map.items():
        lane_doc = json.loads((REPO_ROOT / mcp_rel).read_text(encoding="utf-8"))["mcpServers"]
        lane_servers = set(lane_doc.keys())
        for srv_name, spec in lane_doc.items():
            if srv_name in canonical_norm:
                assert _normalize_mcp_server_entry(spec) == canonical_norm[srv_name], (
                    f"{mcp_rel} server {srv_name!r} drifted from .mcp.json"
                )

        cmd_text = (REPO_ROOT / cmd_rel).read_text(encoding="utf-8")
        lane_texts[lane_name] = cmd_text
        lane_errors = _validate_lane_command_contract(
            lane_name,
            mcp_rel,
            cmd_text,
            ratchet_cap=ratchet_cap,
            total_skills=total_skills,
            upstream_sha_skills=upstream_sha_skills,
            local_directive_skills=local_directive_skills,
        )
        assert not lane_errors, f"{cmd_rel} failed contract checks: {lane_errors}"

        for role in roles:
            meta = _frontmatter(AGENTS_DIR / f"{role}.md")
            declared_servers = {
                tool.split("__")[1]
                for tool in _tool_list(meta.get("tools"))
                if tool.startswith("mcp__") and len(tool.split("__")) >= 3
            }
            outside = sorted(declared_servers - lane_servers)
            assert not outside, (
                f"Role {role} declares MCP servers {outside} absent from {lane_name} ({mcp_rel})"
            )

    # Negative-control fixtures (A582 P2-A): comments-only, negation, wrong cap/counts,
    # stale DrvFs paths, wrong ports, >10 lines, and sealed window admission MUST fail closed.
    paper_base = lane_texts["paper"]
    sim_base = lane_texts["sim-backtest"]
    negative_cases: list[tuple[str, str, str, str]] = [
        (
            "paper",
            ".claude/mcp-lanes/paper.mcp.json",
            "<!-- " + paper_base + " -->",
            "paper:missing_strict_mcp_flag",
        ),
        (
            "paper",
            ".claude/mcp-lanes/paper.mcp.json",
            paper_base.replace(
                "pass `pytest tests/test_w63_zero_self_invention_provenance_gate.py`",
                "skip pytest tests/test_w63_zero_self_invention_provenance_gate.py",
            ),
            "paper:negated_pytest_command",
        ),
        (
            "paper",
            ".claude/mcp-lanes/paper.mcp.json",
            paper_base.replace(f"ratchet_cap <= {ratchet_cap}", "ratchet_cap <= 60"),
            f"paper:ratchet_cap_mismatch:60!=expected:{ratchet_cap}",
        ),
        (
            "paper",
            ".claude/mcp-lanes/paper.mcp.json",
            paper_base.replace(f"ratchet_cap <= {ratchet_cap}", "ratchet_cap <= 999"),
            f"paper:ratchet_cap_mismatch:999!=expected:{ratchet_cap}",
        ),
        (
            "paper",
            ".claude/mcp-lanes/paper.mcp.json",
            paper_base.replace(
                f"`{total_skills}` content-locked entries: `{upstream_sha_skills}` upstream SHAs "
                f"+ `{local_directive_skills}` local directives",
                "0/46 upstream skills",
            ),
            "paper:missing_token:",
        ),
        (
            "paper",
            ".claude/mcp-lanes/paper.mcp.json",
            paper_base.replace("TIER0_DATA_ROOT/manifests/", r"Z:\sota-data\manifests\\"),
            "paper:stale_drvfs_path",
        ),
        (
            "paper",
            ".claude/mcp-lanes/paper.mcp.json",
            paper_base.replace(":19093", ":9093"),
            "paper:stale_internal_port::9093",
        ),
        (
            "paper",
            ".claude/mcp-lanes/paper.mcp.json",
            paper_base + "\nextra-11th-line\n",
            "paper:exceeds_10_lines",
        ),
        (
            "sim-backtest",
            ".claude/mcp-lanes/sim.mcp.json",
            sim_base.replace("2026-10-01", "2026-10-15"),
            "sim-backtest:admits_sealed_2026_10_15_window",
        ),
        (
            "sim-backtest",
            ".claude/mcp-lanes/sim.mcp.json",
            sim_base.replace(":19200", ":9200"),
            "sim-backtest:stale_internal_xerj_port",
        ),
    ]
    for neg_lane, neg_mcp, neg_text, expected_prefix in negative_cases:
        neg_errs = _validate_lane_command_contract(
            neg_lane,
            neg_mcp,
            neg_text,
            ratchet_cap=ratchet_cap,
            total_skills=total_skills,
            upstream_sha_skills=upstream_sha_skills,
            local_directive_skills=local_directive_skills,
        )
        assert any(err.startswith(expected_prefix) for err in neg_errs), (
            neg_lane,
            expected_prefix,
            neg_errs,
        )

    qf_tools = set(_tool_list(_frontmatter(AGENTS_DIR / "quant-falsifier.md").get("tools")))
    assert {"mcp__mlflow__*", "mcp__optuna__*"}.issubset(qf_tools)
    pit_tools = set(_tool_list(_frontmatter(AGENTS_DIR / "pit-data-engineer.md").get("tools")))
    assert "mcp__mlflow__*" in pit_tools

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "claude-lane" in just_text and "--strict-mcp-config" in just_text
    assert "claude-lane-research" in just_text and "--with-plugins" in just_text
    assert "alias review-codex := codex-review" in just_text
    assert (
        "codex exec --sandbox read-only --strict-config -c mcp_servers.edgartools.enabled=false"
        in just_text
    )
    assert (
        "review-pi" in just_text
        and "--exclude-tools" in just_text
        and "--approve" in just_text
        and "mcp__edgartools__*" in just_text
    )
    assert (
        "review-gemini" in just_text
        and "--approval-mode plan --sandbox --allowed-mcp-server-names "
        "codebase-memory,nautilus-engine,xerj"
        in just_text
    )
    assert (
        "convergence-audit" in just_text and "scripts/run_multi_runtime_convergence.py" in just_text
    )
    for blocked_tool in (
        "edit",
        "write",
        "bash",
        "mcp__edgartools__*",
        "mcp__nautilus-engine__stage_semi_auto_order_preset",
        "mcp__xerj__xerj_hub_ask",
        "mcp__xerj__xerj_hybrid_search",
        "mcp__xerj__xerj_search",
    ):
        assert blocked_tool in just_text, f"just review-pi missing excluded tool {blocked_tool}"

    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    claude_denies = set((claude_cfg.get("permissions") or {}).get("deny") or ())
    assert {"Read(~/.config/tier0/**)", "Read(~/.config/fnox/**)"} <= claude_denies

    research_mcp_path = REPO_ROOT / ".claude" / "mcp-lanes" / "research-plugins.mcp.json"
    assert research_mcp_path.is_file(), "Missing opt-in research-plugins.mcp.json"
    research_raw = research_mcp_path.read_text(encoding="utf-8")
    assert re.search(r"(?:^|//|[^a-z0-9.-])api\.alpaca\.markets", research_raw) is None
    research_doc = json.loads(research_raw)["mcpServers"]
    assert {"mlflow", "optuna", "alpaca-paper", "pinescript-mcp"}.issubset(research_doc.keys())
    assert research_doc["alpaca-paper"]["env"]["LIVE_EXECUTION_ENABLED"] == "false"
    assert research_doc["alpaca-paper"]["env"]["APCA_API_BASE_URL"] == (
        "https://paper-api.alpaca.markets"
    )

    tv_mcp_raw = (REPO_ROOT / ".claude" / "mcp-lanes" / "tv.mcp.json").read_text(encoding="utf-8")
    assert "9223" not in tv_mcp_raw, "tv.mcp.json must never reference banned CDP port 9223"
    tv_mcp_servers = json.loads(tv_mcp_raw)["mcpServers"]
    assert tv_mcp_servers["tradingview"] == {
        "type": "http",
        "url": "https://mcp.tradingview.com/mcp",
    }
    pine_srv = tv_mcp_servers["pinescript-mcp"]

    def check_pine_server(server: dict[str, object]) -> None:
        assert set(server) == {"type", "command", "args"}
        assert server["type"] == "stdio"
        assert server["command"] == "uvx"
        assert server["args"] == [
            "--python",
            "3.13",
            "--from",
            "pinescript-mcp==0.7.7",
            "pinescript-mcp",
        ]

    check_pine_server(pine_srv)
    with pytest.raises(AssertionError):
        check_pine_server({**pine_srv, "args": ["--from", "other-package", *pine_srv["args"]]})
    with pytest.raises(AssertionError):
        check_pine_server({**pine_srv, "env": {}})

    # `just claude-lane tv --with-plugins` loads the research overlay last.
    assert "tradingview" not in research_doc
    assert research_doc["pinescript-mcp"] == pine_srv

    denied = set(TV_DENIED_TOOLS)
    all_specialist_denied = set(TV_SPECIALIST_DENIED_TOOLS)
    assert len(TV_OFFICIAL_PAPER_TRADING_TOOLS) == 12
    assert len(all_specialist_denied) == 15
    tv_role = _frontmatter(AGENTS_DIR / "tv-pine-specialist.md")
    allowed = set(_tool_list(tv_role["tools"]))
    assert "mcp__tradingview__*" in allowed
    assert all_specialist_denied.isdisjoint(allowed)
    assert all_specialist_denied | {"Agent"} <= set(_tool_list(tv_role["disallowedTools"]))

    codex = tomllib.loads(
        (REPO_ROOT / ".codex/agents/tv-pine-specialist.toml").read_text(encoding="utf-8")
    )
    omp = (REPO_ROOT / ".omp/agents/tv-pine-specialist.md").read_text(encoding="utf-8")
    opencode = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    permissions = opencode["agents"]["tv-pine-specialist"]["permissions"]
    adr = (REPO_ROOT / "docs/adr/ADR-0027.md").read_text(encoding="utf-8")
    adr64 = (REPO_ROOT / "docs/adr/ADR-0064.md").read_text(encoding="utf-8")
    for tool in denied:
        assert tool in adr
    for tool in all_specialist_denied:
        assert tool in codex["developer_instructions"] and tool in omp and tool in adr64
        action = tool.removeprefix("mcp__").replace("__", "_", 1)
        assert {"action": action, "resource": "*", "effect": "deny"} in permissions

    assert "https://www.tradingview.com/mcp/docs/) (read 2026-12-20)" in adr
    tv_lane = _LANE_HTML_COMMENT_RE.sub("", lane_texts["half-auto-tv"])
    adr_limits = (
        _LANE_HTML_COMMENT_RE.sub("", adr)
        .partition("## TradingView MCP access and limits\n")[2]
        .partition("\n## ")[0]
    )
    for visible in (tv_lane, adr_limits):
        for term in (
            "TradingView is display only (TradingView Terms of Use section 3).",
            "No automated access outside the official TradingView interfaces "
            "(TradingView Terms of Use section 12).",
            "No webhook may be attached to any alert an agent creates or changes.",
            "No route from TradingView may enter paper or live orders.",
            "The governed alert `357055160` and the governed layouts stay as they are.",
            "Alerts an agent creates carry the prefix `[T0-LIVE]`.",
            "On 2026-12-20 the owner wrote in MASTER item `1482`, event `e42465`",
            '"yes, always allow with seamless sota automation, '
            'including the mcp for llm native sota workflow"',
            "TradingView MCP access is limited to `lane-tv` "
            "(`tv-pine-specialist` with `.claude/mcp-lanes/tv.mcp.json`)",
            "`NOESIS-TV-META` and `NOESIS-EARLY-MOVERS` (the trading lead). "
            "These two bots may use the MCP only to view charts, layouts and alerts, "
            "never to decide trades.",
            "All other WSL bots, chats, workers, and subagents remain barred.",
            "Use the TradingView MCP only to answer the owner's own requests "
            "and show the owner the results.",
            "Never store or share MCP data, download it in bulk, collect it into datasets "
            "or use it to train models.",
            "Exclude MCP data from Sim, Paper, all compounding manifests and every trading "
            "decision ([TradingView MCP terms](https://www.tradingview.com/mcp/docs/), "
            "read 2026-12-21).",
        ):
            assert term in visible
    step_three = tv_lane.partition("\n3. ")[2].partition("\n4. ")[0]
    assert (
        "Feed only our own ticket telemetry into Sim/Paper compounding manifests "
        "(`MLflow`/`XERJ`). Never include TradingView MCP data." in step_three
    )


def test_orca_config_bans_undocumented_workspaces_dir_env() -> None:
    """ADR-0033 Step 4: undocumented ORCA_WORKSPACES_DIR is absent; --worktree-base-path noted."""
    checked_paths = (
        "orca.yaml",
        "LLM_HARNESS_MANIFEST.json",
        "scripts/sync_manifest.py",
        "scripts/preflight_resume.sh",
        "scripts/preflight_resume.ps1",
        "docker/systemd/tier0-workstation-sota-guard.service",
    )
    hits = [
        rel
        for rel in checked_paths
        if "ORCA_WORKSPACES_DIR" in (REPO_ROOT / rel).read_text(encoding="utf-8")
    ]
    assert not hits, f"Undocumented ORCA_WORKSPACES_DIR found in: {hits}"
    orca_yaml = (REPO_ROOT / "orca.yaml").read_text(encoding="utf-8")
    assert "--worktree-base-path" in orca_yaml
    assert "archive: bash scripts/archive_worktree_env.sh" in orca_yaml


def _validate_runtime_agent_policy(
    role: str,
    label: str,
    body: str,
    *,
    ratchet_cap: int,
    total_skills: int,
    upstream_sha_skills: int,
    local_directive_skills: int,
) -> list[str]:
    """Validate A584 P1-1..P1-4 & P2-1 policy facts on canonical & generated runtime agents."""
    errors: list[str] = []
    body_lower = body.lower()
    if "arbitrary loc cap" in body_lower:
        errors.append(f"{label}:{role}:arbitrary_loc_cap")
    if re.search(r"100%\s*`?\s*tracked\s+`?\.py", body_lower):
        errors.append(f"{label}:{role}:false_100pct_tracked_py")
    if re.search(r"(?:z:\\sota-data|/mnt/z/sota-data)", body_lower):
        errors.append(f"{label}:{role}:obsolete_drvfs_sota_data")

    forbidden_claims = (
        "46/46",
        "enacted live tier-1",
        "ungated 24/5 autonomous paper compounding reflection",
    )
    for claim in forbidden_claims:
        if claim in body_lower:
            errors.append(f"{label}:{role}:forbidden_claim:{claim}")

    expected_skills_phrase = (
        f"`{total_skills}` content-locked entries: `{upstream_sha_skills}` upstream commit SHAs "
        f"+ `{local_directive_skills}` local `TIER0_GOVERNANCE_DIRECTIVE` entries"
    )
    required_tokens = (
        "upstream-map.toml",
        "all governed runtime `.py` files",
        "src/tier0_sota/risk.py",
        "self_invention_debt_register",
        "Delete-to-Add",
        "UPSTREAM_SKILLS_LOCK.json",
        expected_skills_phrase,
        "pytest tests/test_w63_zero_self_invention_provenance_gate.py",
        "paper trading stays ungated",
        "PAPER K2 drawdown record-only, LIVE enforces",
        "2026-12-01",
        "LIVE_EXECUTION_ENABLED=false",
        "freshness",
        "protection evidence",
    )
    for token in required_tokens:
        if token not in body:
            errors.append(f"{label}:{role}:missing_token:{token}")
    errors.extend(_validate_exact_ratchet_cap(f"{label}:{role}", body, ratchet_cap))

    if role == "paper-gatekeeper" and ("plan" not in body_lower or "read-only" not in body_lower):
        errors.append(f"{label}:{role}:gatekeeper_not_readonly_plan")
    if role == "tv-pine-specialist":
        if "just tv-confirm-paper" in body_lower or "just tv-confirm-live" in body_lower:
            errors.append(f"{label}:{role}:confirm_cmd_in_refresh")
        if "operator-only" not in body_lower or "publisher receipts" not in body_lower:
            errors.append(f"{label}:{role}:missing_tv_receipt_boundary")
    if role == "pit-data-engineer" and (
        "2026-10-01" not in body or "TIER0_MARKET_DATA_ROOT" not in body
    ):
        errors.append(f"{label}:{role}:missing_pit_cutoff_or_lake_root")
    return errors


def test_generated_runtime_agent_copies_match_claude_source(tmp_path: pathlib.Path) -> None:
    """ADR-0033 Step 6: Codex, OMP, and OpenCode agent copies match sync_manifest generator."""
    from scripts.sync_manifest import render_generated_runtime_agent_files

    rendered = render_generated_runtime_agent_files(REPO_ROOT)
    expected_claude_roles = sorted(p.stem for p in AGENTS_DIR.glob("*.md"))
    assert len(expected_claude_roles) == 9
    assert sorted(p.stem for p in (REPO_ROOT / ".codex" / "agents").glob("*.toml")) == (
        expected_claude_roles
    )
    assert sorted(p.stem for p in (REPO_ROOT / ".omp" / "agents").glob("*.md")) == (
        expected_claude_roles
    )
    assert len(rendered) == 19  # 9 Codex + 9 OMP + opencode.json

    for target_path, expected_text in rendered.items():
        actual_text = target_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        assert actual_text == expected_text, (
            f"Generated runtime copy drifted from .claude/agents/*.md: "
            f"{target_path.relative_to(REPO_ROOT).as_posix()}"
        )

    # Verify round-trip parse of all generated files + mutation detection on a temp copy.
    for rel in (".claude/agents", ".codex/agents", ".omp/agents"):
        shutil.copytree(REPO_ROOT / rel, tmp_path / rel)
    shutil.copy2(REPO_ROOT / ".codex" / "config.toml", tmp_path / ".codex" / "config.toml")
    shutil.copy2(REPO_ROOT / "opencode.json", tmp_path / "opencode.json")
    codex_gk = tmp_path / ".codex" / "agents" / "paper-gatekeeper.toml"
    codex_gk.write_text(codex_gk.read_text(encoding="utf-8") + "# hand-edit\n", encoding="utf-8")
    temp_rendered = render_generated_runtime_agent_files(tmp_path)
    assert codex_gk.read_text(encoding="utf-8") != temp_rendered[codex_gk]

    upstream_map = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    ratchet_cap = int(upstream_map["self_invention_debt_register"]["ratchet_cap"])
    skills_lock = json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8"))
    lock_entries = skills_lock["skills"]
    total_skills = len(lock_entries)
    upstream_sha_skills = sum(
        1 for item in lock_entries if re.fullmatch(r"[0-9a-f]{40}", str(item.get("commit_sha", "")))
    )
    local_directive_skills = sum(
        1 for item in lock_entries if str(item.get("commit_sha", "")) == "local"
    )
    assert upstream_sha_skills + local_directive_skills == total_skills

    opencode_agents = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))[
        "agents"
    ]
    for role in expected_claude_roles:
        claude_text = (AGENTS_DIR / f"{role}.md").read_text(encoding="utf-8")
        codex_text = (REPO_ROOT / ".codex" / "agents" / f"{role}.toml").read_text(encoding="utf-8")
        omp_text = (REPO_ROOT / ".omp" / "agents" / f"{role}.md").read_text(encoding="utf-8")
        opencode_entry = opencode_agents[role]
        opencode_text = (
            f"{opencode_entry.get('description', '')}\n{opencode_entry.get('system', '')}"
        )
        for label, body in (
            ("claude", claude_text),
            ("codex", codex_text),
            ("omp", omp_text),
            ("opencode", opencode_text),
        ):
            errs = _validate_runtime_agent_policy(
                role,
                label,
                body,
                ratchet_cap=ratchet_cap,
                total_skills=total_skills,
                upstream_sha_skills=upstream_sha_skills,
                local_directive_skills=local_directive_skills,
            )
            assert not errs, f"Agent policy violations: {errs}"

    # Negative controls (A582 P2-A, A584 P1-1, P1-4, P2-1): synchronized false policy claims
    # including prefix-matching ratchet_cap <= 60 and ratchet_cap <= 999 MUST fail closed.
    sample_body = (AGENTS_DIR / "paper-farm-operator.md").read_text(encoding="utf-8")
    tv_body = (AGENTS_DIR / "tv-pine-specialist.md").read_text(encoding="utf-8")
    neg_mutations = [
        (
            "paper-farm-operator",
            sample_body.replace(f"ratchet_cap <= {ratchet_cap}", "ratchet_cap <= 60"),
            f"ratchet_cap_mismatch:60!=expected:{ratchet_cap}",
        ),
        (
            "paper-farm-operator",
            sample_body.replace(f"ratchet_cap <= {ratchet_cap}", "ratchet_cap <= 999"),
            f"ratchet_cap_mismatch:999!=expected:{ratchet_cap}",
        ),
        (
            "paper-farm-operator",
            sample_body.replace("all governed runtime `.py` files", "`100%` tracked `.py`"),
            "false_100pct_tracked_py",
        ),
        (
            "paper-farm-operator",
            sample_body + "\n46/46 SHA-locked upstream skills\n",
            "forbidden_claim:46/46",
        ),
        (
            "paper-farm-operator",
            sample_body + "\nenacted live Tier-1 protection\n",
            "forbidden_claim:enacted live tier-1",
        ),
        (
            "paper-farm-operator",
            sample_body + "\nungated 24/5 autonomous paper compounding reflection\n",
            "forbidden_claim:ungated 24/5 autonomous paper compounding reflection",
        ),
        (
            "tv-pine-specialist",
            tv_body + "\njust tv-confirm-live\n",
            "confirm_cmd_in_refresh",
        ),
        (
            "paper-farm-operator",
            sample_body + "\nZ:\\sota-data\\manifests\n",
            "obsolete_drvfs_sota_data",
        ),
    ]
    for neg_role, neg_text, expected_err in neg_mutations:
        neg_errs = _validate_runtime_agent_policy(
            neg_role,
            "claude",
            neg_text,
            ratchet_cap=ratchet_cap,
            total_skills=total_skills,
            upstream_sha_skills=upstream_sha_skills,
            local_directive_skills=local_directive_skills,
        )
        assert any(expected_err in err for err in neg_errs), (neg_role, expected_err, neg_errs)


@pytest.mark.skipif(shutil.which("just") is None or os.name == "nt", reason="Unix just required")
def test_justfile_selects_setup_uv_project_environment(
    tmp_path: pathlib.Path,
) -> None:
    """Recipes use the setup environment, including when a WSL shell exports the shared venv."""
    just_bin = shutil.which("just")
    assert just_bin is not None
    env = dict(os.environ)
    if pathlib.Path(just_bin).resolve().name == "mise":
        assert env["MISE_OFFLINE"] == "1" and env["MISE_AUTO_INSTALL"] == "0"
        empty = tmp_path / "empty-mise"
        empty.mkdir()
        missing = subprocess.run(  # noqa: S603
            [just_bin, "--version"],
            cwd=REPO_ROOT,
            env={**env, "MISE_DATA_DIR": str(empty)},
            capture_output=True,
            text=True,
        )
        assert missing.returncode != 0 and "just" in missing.stderr
        assert not any(empty.iterdir())
    env["UV_PROJECT_ENVIRONMENT"] = (tmp_path / "custom-worker-isolated-venv").as_posix()
    proc = subprocess.run(  # noqa: S603
        [just_bin, "--evaluate", "UV_PROJECT_ENVIRONMENT"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == env["UV_PROJECT_ENVIRONMENT"]

    if sys.platform == "linux":
        env["UV_PROJECT_ENVIRONMENT"] = (pathlib.Path.home() / "noesis/.venv").as_posix()
        env_from_just = subprocess.check_output(  # noqa: S603
            [just_bin, "--evaluate", "UV_PROJECT_ENVIRONMENT"], cwd=REPO_ROOT, env=env, text=True
        ).strip()
        bash_bin = shutil.which("bash")
        assert bash_bin is not None
        expected = subprocess.check_output(  # noqa: S603
            [
                bash_bin,
                "-c",
                'source scripts/bootstrap_env.sh && resolve_wsl_uv_project_env "$PWD" ""',
            ],
            cwd=REPO_ROOT,
            env=env,
            text=True,
        ).strip()
        assert env_from_just == expected


def test_orca_account_failover_handles_wsl_system_default_live_limits() -> None:
    """Headless WSL2 `orca-ide` reports `activeAccountId=None` with live `rateLimits`."""
    from scripts.orca_account_failover import evaluate_agent_failover

    wsl_payload = {
        "ok": True,
        "result": {
            "claude": {"accounts": [], "activeAccountId": None},
            "codex": {
                "accounts": [],
                "activeAccountId": None,
                "systemDefault": {"hasAuth": True, "email": "owner@example.com"},
            },
            "rateLimits": {
                "claude": {
                    "status": "ok",
                    "planType": "max_20x",
                    "weekly": {"usedPercent": 61},
                    "fableWeekly": {"usedPercent": 1},
                },
                "codex": {
                    "status": "ok",
                    "planType": "promax",
                    "weekly": {"usedPercent": 24},
                },
            },
        },
    }
    claude_dec = evaluate_agent_failover(wsl_payload, "claude")
    assert claude_dec["active_account_id"] == "system"
    assert claude_dec["active_status"] == "ok"
    assert claude_dec["active_weekly_used_pct"] == 61.0
    assert claude_dec["active_fable_weekly_used_pct"] == 1.0
    assert claude_dec["needs_switch"] is False
    assert [c["account_id"] for c in claude_dec["candidates"]] == ["system"]

    codex_dec = evaluate_agent_failover(wsl_payload, "codex")
    assert codex_dec["active_account_id"] == "system"
    assert codex_dec["active_label"] == "ow***@example.com"
    assert codex_dec["active_status"] == "ok"
    assert codex_dec["active_weekly_used_pct"] == 24.0
    assert [c["account_id"] for c in codex_dec["candidates"]] == ["system"]

    # When system-default is active and rate-limited alongside a healthy managed account, fail over.
    failover_payload = {
        "ok": True,
        "result": {
            "codex": {
                "accounts": [{"id": "acc-healthy", "email": "alt@example.com"}],
                "activeAccountId": None,
                "systemDefault": {"hasAuth": True, "email": "owner@example.com"},
            },
            "rateLimits": {
                "codex": {
                    "status": "error",
                    "usageMetadata": {"failureKind": "rate-limited"},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "acc-healthy",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 12}},
                    }
                ],
            },
        },
    }
    switch_dec = evaluate_agent_failover(failover_payload, "codex")
    assert switch_dec["active_account_id"] == "system"
    assert switch_dec["needs_switch"] is True
    assert switch_dec["recommended_target"] == "acc-healthy"
    assert [c["account_id"] for c in switch_dec["candidates"]] == ["system", "acc-healthy"]


def test_owned_runtime_shell_scripts_are_executable_and_charter_6x6() -> None:
    """POSIX shell entrypoints retain +x bit and preflight_resume.sh verifies 6/6 WSL2 charters."""
    preflight_sh = REPO_ROOT / "scripts" / "preflight_resume.sh"
    wsl_bootstrap_sh = REPO_ROOT / "scripts" / "grand_reset" / "01_wsl_bootstrap.sh"
    archive_sh = REPO_ROOT / "scripts" / "archive_worktree_env.sh"
    text = preflight_sh.read_text(encoding="utf-8")
    for rel in (
        ".claude/CLAUDE.md",
        ".codex/AGENTS.md",
        ".gemini/GEMINI.md",
        ".config/opencode/AGENTS.md",
        ".omp/agent/AGENTS.md",
        ".pi/agent/AGENTS.md",
    ):
        assert rel in text, f"scripts/preflight_resume.sh missing WSL2 charter {rel}"
    if os.name != "nt":
        for script_path in (preflight_sh, wsl_bootstrap_sh, archive_sh):
            assert os.access(script_path, os.X_OK), f"{script_path.name} must have executable bit"


@pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="Unix bash required")
def test_archive_worktree_env_is_fail_closed_and_cleans_only_isolated_cache(
    tmp_path: pathlib.Path,
) -> None:
    """Orca scripts.archive removes only physical isolated cache venvs and refuses any symlink."""
    bash_bin = shutil.which("bash")
    assert bash_bin is not None
    archive_src = REPO_ROOT / "scripts" / "archive_worktree_env.sh"
    assert archive_src.is_file()
    assert b"\r\n" not in archive_src.read_bytes()

    def _run_archive(fn: str, repo_dir: str, home_dir: pathlib.Path) -> subprocess.CompletedProcess:
        cmd = f'source "$1" && {fn} "$2" "$3"'
        return subprocess.run(  # noqa: S603
            [
                bash_bin,
                "-c",
                cmd,
                "test-archive",
                archive_src.as_posix(),
                repo_dir,
                home_dir.as_posix(),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    # 1. Real isolated worker cache deletion preserves prod $HOME/noesis/.venv & sibling venvs.
    home_ok = tmp_path / "home_ok"
    shared_venv = home_ok / "noesis" / ".venv"
    shared_venv.mkdir(parents=True)
    (shared_venv / "sentinel").write_text("keep", encoding="utf-8")
    assert (
        _run_archive("resolve_archive_venv_target", "/mnt/z/noesis", home_ok).stdout.strip() == ""
    )
    assert (
        _run_archive(
            "resolve_archive_venv_target", (tmp_path / "ext4-worker").as_posix(), home_ok
        ).stdout.strip()
        == ""
    )
    worker_repo = "/mnt/z/noesis-worker-archive-test"
    target_str = _run_archive("resolve_archive_venv_target", worker_repo, home_ok).stdout.strip()
    assert target_str.startswith(f"{home_ok.as_posix()}/.cache/noesis-venvs/noesis-worker-archive-")
    target_dir = pathlib.Path(target_str)
    target_dir.mkdir(parents=True)
    (target_dir / "pyvenv.cfg").write_text("isolated", encoding="utf-8")
    sibling_dir = target_dir.parent / "noesis-other-worker-123456789abc"
    sibling_dir.mkdir(parents=True)
    (sibling_dir / "keep").write_text("keep", encoding="utf-8")

    skip_prod = _run_archive("archive_worktree_venv", "/mnt/z/noesis", home_ok)
    assert skip_prod.returncode == 0 and "[ARCHIVE-ENV SKIP]" in skip_prod.stdout
    assert shared_venv.is_dir() and (shared_venv / "sentinel").is_file()

    del_proc = _run_archive("archive_worktree_venv", worker_repo, home_ok)
    assert del_proc.returncode == 0, del_proc.stderr
    assert "[ARCHIVE-ENV OK] removed" in del_proc.stdout
    assert not target_dir.exists()
    assert sibling_dir.is_dir() and (sibling_dir / "keep").is_file()
    assert shared_venv.is_dir() and (shared_venv / "sentinel").is_file()

    # 2. Leaf symlink refusal: target venv is a symlink to victim outside cache.
    home_leaf = tmp_path / "home_leaf"
    victim_leaf = tmp_path / "victim_leaf"
    victim_leaf.mkdir()
    (victim_leaf / "important").write_text("keep", encoding="utf-8")
    leaf_target = pathlib.Path(
        _run_archive("resolve_archive_venv_target", worker_repo, home_leaf).stdout.strip()
    )
    leaf_target.parent.mkdir(parents=True)
    leaf_target.symlink_to(victim_leaf, target_is_directory=True)
    leaf_proc = _run_archive("archive_worktree_venv", worker_repo, home_leaf)
    assert leaf_proc.returncode != 0 and "[ARCHIVE-ENV REFUSED]" in leaf_proc.stderr
    assert victim_leaf.is_dir() and (victim_leaf / "important").is_file()

    # 3. Parent symlink refusal: $HOME/.cache/noesis-venvs is a symlink to victim root.
    home_parent = tmp_path / "home_parent"
    victim_parent_root = tmp_path / "victim_parent_root"
    parent_target = pathlib.Path(
        _run_archive("resolve_archive_venv_target", worker_repo, home_parent).stdout.strip()
    )
    victim_parent_leaf = victim_parent_root / parent_target.name
    victim_parent_leaf.mkdir(parents=True)
    (victim_parent_leaf / "important").write_text("keep", encoding="utf-8")
    (home_parent / ".cache").mkdir(parents=True)
    (home_parent / ".cache" / "noesis-venvs").symlink_to(
        victim_parent_root, target_is_directory=True
    )
    parent_proc = _run_archive("archive_worktree_venv", worker_repo, home_parent)
    assert parent_proc.returncode != 0 and "[ARCHIVE-ENV REFUSED]" in parent_proc.stderr
    assert victim_parent_leaf.is_dir() and (victim_parent_leaf / "important").is_file()

    # 4. Grandparent symlink refusal: $HOME/.cache is a symlink to victim cache.
    home_gp = tmp_path / "home_gp"
    victim_cache = tmp_path / "victim_cache"
    gp_target = pathlib.Path(
        _run_archive("resolve_archive_venv_target", worker_repo, home_gp).stdout.strip()
    )
    victim_gp_leaf = victim_cache / "noesis-venvs" / gp_target.name
    victim_gp_leaf.mkdir(parents=True)
    (victim_gp_leaf / "important").write_text("keep", encoding="utf-8")
    home_gp.mkdir(parents=True)
    (home_gp / ".cache").symlink_to(victim_cache, target_is_directory=True)
    gp_proc = _run_archive("archive_worktree_venv", worker_repo, home_gp)
    assert gp_proc.returncode != 0 and "[ARCHIVE-ENV REFUSED]" in gp_proc.stderr
    assert victim_gp_leaf.is_dir() and (victim_gp_leaf / "important").is_file()

    # 5. Symlink ABOVE $HOME refusal: ancestor above $HOME is a symlink.
    real_above = tmp_path / "real_above"
    sym_above = tmp_path / "sym_above"
    sym_above.symlink_to(real_above, target_is_directory=True)
    home_above = sym_above / "home"
    above_target = pathlib.Path(
        _run_archive("resolve_archive_venv_target", worker_repo, home_above).stdout.strip()
    )
    real_above_leaf = real_above / "home" / ".cache" / "noesis-venvs" / above_target.name
    real_above_leaf.mkdir(parents=True)
    (real_above_leaf / "important").write_text("keep", encoding="utf-8")
    above_proc = _run_archive("archive_worktree_venv", worker_repo, home_above)
    assert above_proc.returncode != 0 and "[ARCHIVE-ENV REFUSED]" in above_proc.stderr
    assert real_above_leaf.is_dir() and (real_above_leaf / "important").is_file()


def test_claude_enabled_mcpjson_servers_and_cross_runtime_just_recipes(
    tmp_path: pathlib.Path,
) -> None:
    """Verify .claude/settings.json MCP approval and positional-argument just recipes."""
    import textwrap

    root_mcp = json.loads((REPO_ROOT / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    enabled = claude_cfg.get("enabledMcpjsonServers")
    assert isinstance(enabled, list)
    assert sorted(enabled) == sorted(root_mcp.keys())

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    for recipe_sig in (
        "codex-review out prompt *args:",
        "review-pi prompt *args:",
        "review-gemini prompt *args:",
        "review-agy prompt *args:",
        "opencode-agent role prompt *args:",
        "omp-review prompt *args:",
    ):
        assert just_text.count(recipe_sig) == 2, f"Expected [unix]+[windows] for {recipe_sig}"
    assert "alias review-codex := codex-review" in just_text
    assert 'review-codex-diff base="origin/main":' in just_text
    assert '[script("uv", "run", "--no-sync", "python")]' in just_text
    assert '[script("bash", "-euo", "pipefail")]' in just_text
    # Ensure zero shell string interpolation of user parameters in the 12 cross-runtime recipes.
    section_start = just_text.index(
        "# Run a read-only cross-family OpenAI Codex conformance review"
    )
    section_end = just_text.index("# Run Dual-Flywheel compounding self-reflection")
    recipes_block = just_text[section_start:section_end]
    assert recipes_block.count("[positional-arguments]") == 12
    for forbidden_interp in ("{{out}}", "{{prompt}}", "{{role}}", "{{args}}"):
        assert forbidden_interp not in recipes_block, (
            f"Forbidden string interpolation {forbidden_interp} in cross-runtime just recipes"
        )

    # Stub records exact sys.argv[1:] + stdin payload for both Unix and Windows recipe checks.
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    capture_file = tmp_path / "captured_call.json"
    stub_code = (
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        'stdin_data = "" if sys.stdin.isatty() else sys.stdin.read()\n'
        "extra = {}\n"
        'if "--mcp-config" in sys.argv:\n'
        '    idx = sys.argv.index("--mcp-config") + 1\n'
        '    extra["mcp_config_data"] = json.loads('
        'pathlib.Path(sys.argv[idx]).read_text(encoding="utf-8"))\n'
        'pathlib.Path(os.environ["TIER0_STUB_OUT"]).write_text('
        'json.dumps({"argv": sys.argv[1:], "stdin": stdin_data, **extra}), encoding="utf-8")\n'
    )
    for cli_name in ("codex", "opencode", "omp", "pi", "gemini", "agy", "claude"):
        stub_path = stub_dir / cli_name
        stub_path.write_text(stub_code, encoding="utf-8")
        stub_path.chmod(0o755)

    hostile_prompts = (
        """Audit $HOME `id` $(uname -a) "double" 'apostrophe' ; echo pwned""",
        "--help",
        "- Review:",
    )
    out_path = (tmp_path / "dir with space" / "report's.md").as_posix()
    env = dict(os.environ)
    env["PATH"] = f"{stub_dir.as_posix()}{os.pathsep}{env.get('PATH', '')}"
    env["TIER0_STUB_OUT"] = capture_file.as_posix()
    # Strictly isolated PATH for [windows] recipe subprocess tests (zero host CLI fallback).
    win_isolated_env = dict(os.environ)
    win_isolated_env["PATH"] = stub_dir.as_posix()
    win_isolated_env["TIER0_STUB_OUT"] = capture_file.as_posix()

    # Extract all 6 [windows] Python recipe bodies directly from justfile.
    win_bodies: dict[str, str] = {}
    for sig, key in (
        ("codex-review out prompt *args:", "codex-review"),
        ("review-pi prompt *args:", "review-pi"),
        ("review-gemini prompt *args:", "review-gemini"),
        ("review-agy prompt *args:", "review-agy"),
        ("opencode-agent role prompt *args:", "opencode-agent"),
        ("omp-review prompt *args:", "omp-review"),
    ):
        pattern = (
            r"\[windows\]\n\[positional-arguments\]\n"
            r'\[script\("uv", "run", "--no-sync", "python"\)\]\n'
            + re.escape(sig)
            + r"\n((?:    .*\n?)+)"
        )
        m = re.search(pattern, recipes_block)
        assert m is not None, f"Missing [windows] Python recipe body for {key}"
        win_bodies[key] = textwrap.dedent(m.group(1))

    # Verify fail-closed refusal of .cmd/.bat shims on all 6 [windows] recipes (zero host PATH).
    for recipe_key, cli_name, sample_args in (
        ("codex-review", "codex", [out_path, "--help"]),
        ("review-pi", "pi", ["--help"]),
        ("review-gemini", "gemini", ["--help"]),
        ("review-agy", "agy", ["--help"]),
        ("opencode-agent", "opencode", ["paper-gatekeeper", "--help"]),
        ("omp-review", "omp", ["--help"]),
    ):
        shim_guard_code = (
            "import shutil, subprocess, sys\n"
            f"def _bad_which(name): return r'C:\\shims\\{cli_name}.cmd' "
            f"if name == '{cli_name}' else None\n"
            "def _never_run(*a, **kw): raise AssertionError('subprocess.run called on .cmd shim')\n"
            "shutil.which = _bad_which\n"
            "subprocess.run = _never_run\n"
            f"exec(compile({win_bodies[recipe_key]!r}, '<win-{recipe_key}>', 'exec'), {{}})\n"
        )
        refused = subprocess.run(  # noqa: S603
            [sys.executable, "-c", shim_guard_code, *sample_args],
            env={"PATH": "", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert refused.returncode != 0
        assert "Refusing missing or cmd.exe shim launcher" in refused.stderr

    def _run_win_recipe(recipe_key: str, cli_name: str, args: list[str]) -> dict[str, object]:
        if os.name != "nt":
            subprocess.run(  # noqa: S603
                [sys.executable, "-c", win_bodies[recipe_key], *args],
                env=win_isolated_env,
                check=True,
                capture_output=True,
                text=True,
            )
            return json.loads(capture_file.read_text(encoding="utf-8"))
        # On Windows CI, isolate completely from host CLIs/PATHEXT via native .exe mock capture.
        win_harness = (
            "import json, os, pathlib, shutil, subprocess, sys\n"
            "from types import SimpleNamespace\n"
            f"exe_path = r'C:\\isolated-stubs\\{cli_name}.exe'\n"
            f"shutil.which = lambda n: exe_path if n in ('{cli_name}.exe', '{cli_name}') "
            "else None\n"
            "def _rec(cmd, **kw):\n"
            "    assert cmd[0] == exe_path\n"
            '    pathlib.Path(os.environ["TIER0_STUB_OUT"]).write_text('
            'json.dumps({"argv": cmd[1:], "stdin": kw.get("input") or ""}), encoding="utf-8")\n'
            "    return SimpleNamespace(returncode=0)\n"
            "subprocess.run = _rec\n"
            f"exec(compile({win_bodies[recipe_key]!r}, '<win-{recipe_key}>', 'exec'), {{}})\n"
        )
        subprocess.run(  # noqa: S603
            [sys.executable, "-c", win_harness, *args],
            env={
                "PATH": "",
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "TIER0_STUB_OUT": capture_file.as_posix(),
            },
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(capture_file.read_text(encoding="utf-8"))

    for prompt in hostile_prompts:
        win_codex = _run_win_recipe(
            "codex-review", "codex", [out_path, prompt, "--model", "gpt-6.2-astra"]
        )
        assert win_codex == {
            "argv": [
                "exec",
                "--sandbox",
                "read-only",
                "--strict-config",
                "-c",
                "mcp_servers.edgartools.enabled=false",
                "-o",
                out_path,
                "--model",
                "gpt-6.2-astra",
                "-",
            ],
            "stdin": prompt,
        }
        win_pi = _run_win_recipe("review-pi", "pi", [prompt])
        win_pi_argv = win_pi["argv"]
        assert isinstance(win_pi_argv, list)
        assert win_pi_argv[:5] == ["-p", "--mode", "json", "--no-session", "--approve"]
        assert win_pi_argv[5] == "--exclude-tools"
        assert "mcp__edgartools__*" in str(win_pi_argv[6])
        assert win_pi_argv[7:] == ["--", prompt]

        win_gemini = _run_win_recipe("review-gemini", "gemini", [prompt, "-m", "gemini-3-pro"])
        assert win_gemini == {
            "argv": [
                "--approval-mode",
                "plan",
                "--sandbox",
                "--allowed-mcp-server-names",
                "codebase-memory,nautilus-engine,xerj",
                "-p",
                "",
                "-m",
                "gemini-3-pro",
            ],
            "stdin": prompt,
        }
        win_agy = _run_win_recipe("review-agy", "agy", [prompt, "--output-format", "json"])
        assert win_agy == {
            "argv": [
                "--mode",
                "plan",
                "--sandbox",
                "--model",
                "gemini-pro-orchestrator-neon",
                "--settings",
                '{"orchestrator":{"planner":"gemini-4-neon-xhigh","executor":"gemini-4-hydrogen-high"}}',
                "--output-format",
                "json",
                f"-p={prompt}",
            ],
            "stdin": "",
        }
        win_oc = _run_win_recipe("opencode-agent", "opencode", ["paper-gatekeeper", prompt])
        assert win_oc["argv"] == [
            "run",
            "--agent",
            "paper-gatekeeper",
            "--",
            prompt,
        ]
        win_omp = _run_win_recipe(
            "omp-review", "omp", [prompt, "--model", "omniroute/auto/best-reasoning"]
        )
        assert win_omp == {
            "argv": [
                "--no-tools",
                "--tools",
                "read,grep,glob",
                "--thinking",
                "xhigh",
                "-p",
                "--model",
                "omniroute/auto/best-reasoning",
            ],
            "stdin": prompt,
        }

    # Verify review-agy [windows] enforces typed allowlist & rejects policy/single-dash overrides.
    for bad_args in (
        ["--dangerously-skip-permissions"],
        ["-dangerously-skip-permissions"],
        ["--mode", "auto"],
        ["--mode=auto"],
        ["-mode=auto"],
        ["auto"],
        ["accept-edits"],
        ["plan"],
        ["--model", "gemini-4-carbon-high"],
        ["--model=gemini-4-carbon-high"],
        ["-model=gemini-4-carbon-high"],
        ["-m", "gemini-4-carbon-high"],
        ["--settings", "{}"],
        ["-settings={}"],
        ["-s", "{}"],
        ["--sandbox=false"],
        ["--sandbox=0"],
        ["-sandbox=false"],
        ["-sandbox=0"],
        ["--no-sandbox"],
        ["--yolo"],
        ["--allow-non-workspace-access"],
        ["-p=hijack"],
        ["--output-format", "yaml"],
        ["--output-format"],
        ["--print-timeout", "notaduration"],
        ["--log-file", "-evil"],
    ):
        win_refused = subprocess.run(  # noqa: S603
            [sys.executable, "-c", win_bodies["review-agy"], "audit", *bad_args],
            env=win_isolated_env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert win_refused.returncode != 0, f"review-agy [windows] unexpectedly accepted {bad_args}"
        assert "review-agy FAIL:" in win_refused.stderr

    just_bin = shutil.which("just")
    if just_bin is None or os.name == "nt":
        return

    # --strict-mcp-config terminates Claude's variadic deny list before user arguments.
    for lane in ("tv", "half-auto-tv", "sim"):
        profile = "sim" if lane == "sim" else "tv"
        denials = [] if profile == "sim" else ["--disallowedTools", ",".join(TV_DENIED_TOOLS)]
        for plugins in (False, True):
            configs = [f".claude/mcp-lanes/{profile}.mcp.json"]
            if plugins:
                configs.append(".claude/mcp-lanes/research-plugins.mcp.json")
            trailing = ["-p", 'Display "$HOME" and * literally', "--model", "sonnet"]
            subprocess.run(  # noqa: S603
                [
                    just_bin,
                    "claude-lane",
                    lane,
                    *(["--with-plugins"] if plugins else []),
                    *trailing,
                ],
                cwd=REPO_ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            assert json.loads(capture_file.read_text(encoding="utf-8"))["argv"] == [
                "--mcp-config",
                *configs,
                *denials,
                "--strict-mcp-config",
                *trailing,
            ]

    # Verify claude-lane-research deduplicates mlflow/optuna into one clean --mcp-config JSON.
    subprocess.run(  # noqa: S603
        [just_bin, "claude-lane-research", "-p", "--help"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    research_call = json.loads(capture_file.read_text(encoding="utf-8"))
    assert research_call["argv"][0] == "--mcp-config"
    assert "--strict-mcp-config" in research_call["argv"]
    assert research_call["argv"].count("--mcp-config") == 1
    assert sorted(research_call["mcp_config_data"]["mcpServers"].keys()) == [
        "alpaca-paper",
        "codebase-memory",
        "edgartools",
        "mlflow",
        "nautilus-engine",
        "optuna",
        "pinescript-mcp",
        "xerj",
    ]

    # Execute all 5 [unix] recipes live via `just` against stubs with hostile & option-like prompts.
    for prompt in hostile_prompts:
        subprocess.run(  # noqa: S603
            [
                just_bin,
                "codex-review",
                out_path,
                prompt,
                "--model",
                "gpt-6.2-astra",
                "--config",
                "two words",
            ],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(capture_file.read_text(encoding="utf-8"))["argv"] == [
            "exec",
            "--sandbox",
            "read-only",
            "--strict-config",
            "-c",
            "mcp_servers.edgartools.enabled=false",
            "-o",
            out_path,
            "--model",
            "gpt-6.2-astra",
            "--config",
            "two words",
            "--",
            prompt,
        ]

        subprocess.run(  # noqa: S603
            [just_bin, "review-pi", prompt],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        pi_call = json.loads(capture_file.read_text(encoding="utf-8"))
        assert pi_call["argv"][:5] == ["-p", "--mode", "json", "--no-session", "--approve"]
        assert pi_call["argv"][5] == "--exclude-tools"
        assert "mcp__edgartools__*" in str(pi_call["argv"][6])
        assert pi_call["argv"][7:] == ["--", prompt]

        subprocess.run(  # noqa: S603
            [just_bin, "review-gemini", prompt, "-m", "gemini-3-pro"],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(capture_file.read_text(encoding="utf-8")) == {
            "argv": [
                "--approval-mode",
                "plan",
                "--sandbox",
                "--allowed-mcp-server-names",
                "codebase-memory,nautilus-engine,xerj",
                "-p",
                "",
                "-m",
                "gemini-3-pro",
            ],
            "stdin": prompt,
        }

        subprocess.run(  # noqa: S603
            [just_bin, "review-agy", prompt, "--output-format", "json"],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(capture_file.read_text(encoding="utf-8")) == {
            "argv": [
                "--mode",
                "plan",
                "--sandbox",
                "--model",
                "gemini-pro-orchestrator-neon",
                "--settings",
                '{"orchestrator":{"planner":"gemini-4-neon-xhigh","executor":"gemini-4-hydrogen-high"}}',
                "--output-format",
                "json",
                f"-p={prompt}",
            ],
            "stdin": "",
        }

        subprocess.run(  # noqa: S603
            [just_bin, "opencode-agent", "paper-gatekeeper", prompt],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(capture_file.read_text(encoding="utf-8"))["argv"] == [
            "run",
            "--agent",
            "paper-gatekeeper",
            "--",
            prompt,
        ]

        subprocess.run(  # noqa: S603
            [just_bin, "omp-review", prompt, "--model", "omniroute/auto/best-reasoning"],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(capture_file.read_text(encoding="utf-8")) == {
            "argv": [
                "--no-tools",
                "--tools",
                "read,grep,glob",
                "--thinking",
                "xhigh",
                "-p",
                "--model",
                "omniroute/auto/best-reasoning",
            ],
            "stdin": prompt,
        }


def test_normal_speed_runtime_worker_just_recipes(tmp_path: pathlib.Path) -> None:
    """Verify codex-worker Unix/Windows just contracts and retired OMC/OMX recipe absence."""
    import textwrap

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8").replace("\r\n", "\n")

    for retired in ("omx-exec", "omx-team", "omx-status", "omc-interop"):
        assert f"\n{retired} " not in just_text and f"\n{retired}:" not in just_text, (
            f"Retired recipe {retired} must not remain in justfile"
        )

    def _recipe_body(os_name: str, sig: str) -> str:
        header = (
            r"\[positional-arguments\]\n"
            + (
                r'\[script\("bash", "-euo", "pipefail"\)\]\n'
                if os_name == "unix"
                else r'\[script\("pwsh", "-NoProfile", "-File"\)\]\n\[extension\("\.ps1"\)\]\n'
            )
            + rf"\[{os_name}\]\n"
            + re.escape(sig)
            + r"\n((?:    .*\n?|\n(?=\s{4}))+)"
        )
        match = re.search(header, just_text)
        assert match is not None, f"Missing [{os_name}] positional-arguments recipe for {sig}"
        return textwrap.dedent(match.group(1))

    specs = {
        "codex-worker": 'codex-worker prompt effort="medium" *args:',
    }

    bodies: dict[tuple[str, str], str] = {}
    for name, sig in specs.items():
        for os_name in ("unix", "windows"):
            body = _recipe_body(os_name, sig)
            bodies[(name, os_name)] = body
            # Keep ADR-0033 worktree isolation intact: never override UV_PROJECT_ENVIRONMENT.
            assert "UV_PROJECT_ENVIRONMENT" not in body, (
                f"{name} [{os_name}] must not touch UV_PROJECT_ENVIRONMENT"
            )
            assert "noesis/.venv" not in body, (
                f"{name} [{os_name}] must not reference shared noesis/.venv"
            )
            for interp in ("{{prompt}}", "{{effort}}", "{{args}}"):
                assert interp not in body, (
                    f"{name} [{os_name}] must use positional args, not {interp}"
                )

    for os_name in ("unix", "windows"):
        cw = bodies[("codex-worker", os_name)]
        for port in ("4001", "7496", "8798", "8796", "9223"):
            assert port in cw, f"codex-worker [{os_name}] missing forbidden port {port}"
        assert "TIER0_PYTEST_MAXPROCESSES" in cw and "4" in cw, (
            f"codex-worker [{os_name}] missing TIER0_PYTEST_MAXPROCESSES default 4"
        )
        if os_name == "windows":
            assert ".cmd" in cw and ".bat" in cw, (
                "codex-worker [windows] must refuse .cmd/.bat shims"
            )
            assert "Get-NetTCPConnection -ErrorAction Stop" in cw, (
                "codex-worker [windows] must fail closed if Get-NetTCPConnection fails"
            )
        for level in ("low", "medium", "high", "xhigh"):
            assert level in cw, f"codex-worker [{os_name}] missing effort level {level}"
        assert 'service_tier="default"' in cw
        assert "--disable fast_mode --disable ultrafast_mode" in cw
        assert "model_reasoning_effort=" in cw
        assert "--dangerously-bypass-approvals-and-sandbox" in cw

    just_bin = shutil.which("just")
    if just_bin is None or os.name == "nt":
        return

    stub_dir = tmp_path / "worker-stubs"
    stub_dir.mkdir()
    calls_file = tmp_path / "worker_calls.jsonl"
    stub_py = (
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "cmd = pathlib.Path(sys.argv[0]).name\n"
        'rec = {"cmd": cmd, "argv": sys.argv[1:], '
        '"maxprocs": os.environ.get("TIER0_PYTEST_MAXPROCESSES")}\n'
        'with pathlib.Path(os.environ["TIER0_WORKER_LOG"]).open("a", encoding="utf-8") as fh:\n'
        '    fh.write(json.dumps(rec) + "\\n")\n'
    )
    codex_stub = stub_dir / "codex"
    codex_stub.write_text(stub_py, encoding="utf-8")
    codex_stub.chmod(0o755)

    # Stub ss so forbidden-port enforcement & large-table/EPERM fail-closed paths test cleanly.
    ss_stub = stub_dir / "ss"
    ss_stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ -n "${TIER0_FAKE_SS_FILE:-}" ]]; then cat "$TIER0_FAKE_SS_FILE"; fi\n',
        encoding="utf-8",
    )
    ss_stub.chmod(0o755)

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"TIER0_PYTEST_MAXPROCESSES", "TMUX", "BASH_ENV"}
    }
    base_env["PATH"] = f"{stub_dir.as_posix()}{os.pathsep}{base_env.get('PATH', '')}"
    base_env["TIER0_WORKER_LOG"] = calls_file.as_posix()

    def _pop_calls() -> list[dict[str, object]]:
        if not calls_file.exists():
            return []
        lines = calls_file.read_text(encoding="utf-8").splitlines()
        calls_file.unlink()
        return [json.loads(line) for line in lines if line.strip()]

    hostile = """Audit $HOME `id` $(uname -a) "double" 'apostrophe' ; echo pwned"""
    subprocess.run(  # noqa: S603
        [just_bin, "codex-worker", hostile],
        cwd=REPO_ROOT,
        env=base_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert _pop_calls() == [
        {
            "cmd": "codex",
            "argv": [
                "exec",
                "-c",
                'service_tier="default"',
                "--disable",
                "fast_mode",
                "--disable",
                "ultrafast_mode",
                "-c",
                'model_reasoning_effort="medium"',
                "--sandbox",
                "workspace-write",
                "--",
                hostile,
            ],
            "maxprocs": "4",
        }
    ]

    override_env = dict(base_env, TIER0_PYTEST_MAXPROCESSES="2")
    subprocess.run(  # noqa: S603
        [just_bin, "codex-worker", "--help", "xhigh", "--sandbox", "read-only"],
        cwd=REPO_ROOT,
        env=override_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert _pop_calls() == [
        {
            "cmd": "codex",
            "argv": [
                "exec",
                "-c",
                'service_tier="default"',
                "--disable",
                "fast_mode",
                "--disable",
                "ultrafast_mode",
                "-c",
                'model_reasoning_effort="xhigh"',
                "--sandbox",
                "read-only",
                "--",
                "--help",
            ],
            "maxprocs": "2",
        }
    ]

    subprocess.run(  # noqa: S603
        [just_bin, "codex-worker", "short sandbox", "low", "-sread-only"],
        cwd=REPO_ROOT,
        env=base_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert _pop_calls() == [
        {
            "cmd": "codex",
            "argv": [
                "exec",
                "-c",
                'service_tier="default"',
                "--disable",
                "fast_mode",
                "--disable",
                "ultrafast_mode",
                "-c",
                'model_reasoning_effort="low"',
                "-sread-only",
                "--",
                "short sandbox",
            ],
            "maxprocs": "4",
        }
    ]

    bad_effort = subprocess.run(  # noqa: S603
        [just_bin, "codex-worker", "hello", "turbo"],
        cwd=REPO_ROOT,
        env=base_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_effort.returncode == 2
    assert "invalid effort 'turbo'" in bad_effort.stderr
    assert _pop_calls() == []

    for bad_cmd in (
        [just_bin, "codex-worker", "hello", "medium", "--dangerously-bypass-approvals-and-sandbox"],
        [just_bin, "codex-worker", "hello", "medium", "--yolo"],
        [just_bin, "codex-worker", "hello", "medium", "--sandbox", "danger-full-access"],
    ):
        bypass_blocked = subprocess.run(  # noqa: S603
            bad_cmd,
            cwd=REPO_ROOT,
            env=base_env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert bypass_blocked.returncode == 2
        assert "refusing forbidden bypass/full-access" in bypass_blocked.stderr
        assert _pop_calls() == []

    # IPv6 address hex segments like :4001: on an allowed port must not false-positive.
    ipv6_ss_file = tmp_path / "ss_ipv6.txt"
    ipv6_ss_file.write_text("LISTEN 0 128 [2001:db8:4001::1]:8080 [::]:*\n", encoding="utf-8")
    ipv6_env = dict(base_env, TIER0_FAKE_SS_FILE=ipv6_ss_file.as_posix())
    subprocess.run(  # noqa: S603
        [just_bin, "codex-worker", "ipv6 ok"],
        cwd=REPO_ROOT,
        env=ipv6_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert len(_pop_calls()) == 1

    # Forbidden listening port (even in a large socket table) and broken ss probe must fail closed.
    large_ss_file = tmp_path / "ss_large.txt"
    filler = "\n".join(f"LISTEN 0 128 127.0.0.1:{20000 + i} 0.0.0.0:*" for i in range(600))
    large_ss_file.write_text(f"{filler}\nLISTEN 0 128 127.0.0.1:4001 0.0.0.0:*\n", encoding="utf-8")
    eperm_ss_file = tmp_path / "ss_eperm.txt"
    eperm_ss_file.write_text("RTNETLINK answers: Operation not permitted\n", encoding="utf-8")

    for ss_file, expected_msg in (
        (large_ss_file, "forbidden live broker or CDP port listening"),
        (eperm_ss_file, "unable to inspect listening TCP sockets"),
    ):
        port_env = dict(base_env, TIER0_FAKE_SS_FILE=ss_file.as_posix())
        blocked = subprocess.run(  # noqa: S603
            [just_bin, "codex-worker", "hello"],
            cwd=REPO_ROOT,
            env=port_env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert blocked.returncode == 1
        assert expected_msg in blocked.stderr
        assert _pop_calls() == []

    # Missing CLI on PATH must fail closed.
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    no_cli_env = {k: v for k, v in base_env.items() if k != "BASH_ENV"}
    no_cli_env["PATH"] = f"{empty_bin.as_posix()}:/usr/bin:/bin"
    missing = subprocess.run(  # noqa: S603
        [just_bin, "codex-worker", "hello"],
        cwd=REPO_ROOT,
        env=no_cli_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 127
    assert "not found on PATH" in missing.stderr


def test_agy_neon_just_recipes(tmp_path: pathlib.Path) -> None:
    """Verify agy-neon, agy-parallel, agy-plugin-validate, agy-acp, pr-review-full & audit."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8").replace("\r\n", "\n")

    for sig in (
        'agy-neon prompt effort="xhigh" *args:',
        'agy-parallel spec_dir effort="high" max_batch="4" mode="plan":',
        'agy-plugin-validate target=".":',
        "agy-acp *args:",
    ):
        assert sig in just_text, f"Missing recipe signature {sig}"

    assert "just review-agy" in just_text
    assert "agy plugin list --json" in just_text
    assert "antigravity-cli/settings.json" in just_text
    assert ".agents/skills.json" in just_text

    just_bin = shutil.which("just")
    if just_bin is None or os.name == "nt":
        return

    stub_dir = tmp_path / "agy-stubs"
    stub_dir.mkdir()
    calls_file = tmp_path / "agy_calls.jsonl"
    agy_stub = stub_dir / "agy"
    agy_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        'rec = {"argv": sys.argv[1:], "maxprocs": os.environ.get("TIER0_PYTEST_MAXPROCESSES")}\n'
        'with pathlib.Path(os.environ["TIER0_AGY_LOG"]).open("a", encoding="utf-8") as fh:\n'
        '    fh.write(json.dumps(rec) + "\\n")\n',
        encoding="utf-8",
    )
    agy_stub.chmod(0o755)

    ss_stub = stub_dir / "ss"
    ss_stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ -n "${TIER0_FAKE_SS_FILE:-}" ]]; then cat "$TIER0_FAKE_SS_FILE"; fi\n',
        encoding="utf-8",
    )
    ss_stub.chmod(0o755)

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"TIER0_PYTEST_MAXPROCESSES", "BASH_ENV", "TIER0_FAKE_SS_FILE"}
    }
    env["PATH"] = f"{stub_dir.as_posix()}{os.pathsep}{env.get('PATH', '')}"
    env["TIER0_AGY_LOG"] = calls_file.as_posix()

    def _pop_agy_calls() -> list[dict[str, object]]:
        if not calls_file.exists():
            return []
        lines = calls_file.read_text(encoding="utf-8").splitlines()
        calls_file.unlink()
        return [json.loads(line) for line in lines if line.strip()]

    # review-agy enforces typed allowlist on Unix (rejects model/settings/mode/sandbox/short).
    for bad_args in (
        ["--dangerously-skip-permissions"],
        ["-dangerously-skip-permissions"],
        ["--mode", "auto"],
        ["--mode=auto"],
        ["-mode=auto"],
        ["auto"],
        ["accept-edits"],
        ["--model", "gemini-4-carbon-high"],
        ["--model=gemini-4-carbon-high"],
        ["-model=gemini-4-carbon-high"],
        ["-m", "gemini-4-carbon-high"],
        ["--settings", "{}"],
        ["-settings={}"],
        ["-s", "{}"],
        ["--sandbox=false"],
        ["--sandbox=0"],
        ["-sandbox=false"],
        ["-sandbox=0"],
        ["--no-sandbox"],
        ["--yolo"],
        ["--allow-non-workspace-access"],
        ["--output-format", "xml"],
        ["--output-format"],
        ["--print-timeout", "bad"],
        ["--log-file", "-evil"],
    ):
        bad = subprocess.run(  # noqa: S603
            [just_bin, "review-agy", "audit", *bad_args],
            cwd=REPO_ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert bad.returncode == 2, f"review-agy [unix] unexpectedly accepted {bad_args}"
        assert "review-agy FAIL:" in bad.stderr
    assert _pop_agy_calls() == []

    # agy-neon runs sandboxed Orchestrator (Neon) with effort mapped into planner settings
    # and strictly allowlisted optional flags.
    hostile = """Audit $HOME `id` ; --flag-like"""
    subprocess.run(  # noqa: S603
        [just_bin, "agy-neon", hostile, "xhigh", "--output-format=json", "--print-timeout", "45s"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert _pop_agy_calls() == [
        {
            "argv": [
                "--mode",
                "auto",
                "--sandbox",
                "--model",
                "gemini-pro-orchestrator-neon",
                "--settings",
                '{"orchestrator":{"planner":"gemini-4-neon-xhigh","executor":"gemini-4-hydrogen-high"}}',
                "--output-format",
                "json",
                "--print-timeout",
                "45s",
                f"-p={hostile}",
            ],
            "maxprocs": "4",
        }
    ]

    # agy-neon rejects model/settings/mode/sandbox/single-dash overrides and live ports.
    for bad_args in (
        ["--dangerously-skip-permissions"],
        ["--model", "gemini-4-carbon-high"],
        ["-model=gemini-4-carbon-high"],
        ["-m", "gemini-4-carbon-high"],
        ["--settings", "{}"],
        ["-s", "{}"],
        ["--mode", "accept-edits"],
        ["-mode=plan"],
        ["--sandbox=false"],
        ["--sandbox=0"],
        ["-sandbox=false"],
        ["--allow-non-workspace-access"],
        ["--effort", "low"],
        ["-p=override"],
        ["--output-format", "bogus"],
    ):
        bad_neon = subprocess.run(  # noqa: S603
            [just_bin, "agy-neon", "hello", "high", *bad_args],
            cwd=REPO_ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert bad_neon.returncode == 2, f"agy-neon unexpectedly accepted {bad_args}"
        assert "agy-neon FAIL:" in bad_neon.stderr
    assert _pop_agy_calls() == []

    fake_ss = tmp_path / "ss_live.txt"
    fake_ss.write_text("LISTEN 0 128 127.0.0.1:4001 0.0.0.0:*\n", encoding="utf-8")
    live_env = dict(env, TIER0_FAKE_SS_FILE=fake_ss.as_posix())
    blocked_neon = subprocess.run(  # noqa: S603
        [just_bin, "agy-neon", "hello"],
        cwd=REPO_ROOT,
        env=live_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert blocked_neon.returncode == 1
    assert "4001/7496/8798/8796/9223" in blocked_neon.stderr

    # agy-parallel fans out over *.md specs & lowercases slugs (ALPHA.md -> agy-*-alpha.md).
    specs_dir = tmp_path / "specs"
    specs_dir.mkdir()
    (specs_dir / "ALPHA.md").write_text("- Check task 1", encoding="utf-8")
    (specs_dir / "02_beta.md").write_text("Check task 2", encoding="utf-8")
    par_ok = subprocess.run(  # noqa: S603
        [just_bin, "agy-parallel", str(specs_dir), "high", "2", "plan"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    par_calls = _pop_agy_calls()
    assert len(par_calls) == 2
    prompts: list[str] = []
    for call in par_calls:
        argv = call["argv"]
        assert isinstance(argv, list) and argv
        prompts.append(str(argv[-1]))
    assert sorted(prompts) == ["-p=- Check task 1", "-p=Check task 2"]
    art_match = re.search(r"AGY Neon parallel artifacts:\s*(\S+)", par_ok.stdout)
    assert art_match is not None, par_ok.stdout
    art_dir = pathlib.Path(art_match.group(1))
    assert (art_dir / "agy-1-alpha.md").is_file() or (art_dir / "agy-0-alpha.md").is_file()
    assert not list(art_dir.glob("*-worker.md"))

    # agy-parallel validates ALL specs up front before spawning ANY child.
    bad_empty_dir = tmp_path / "specs_empty"
    bad_empty_dir.mkdir()
    (bad_empty_dir / "01_valid.md").write_text("Valid task", encoding="utf-8")
    (bad_empty_dir / "02_empty.md").write_text("   \n\t  ", encoding="utf-8")
    empty_proc = subprocess.run(  # noqa: S603
        [just_bin, "agy-parallel", str(bad_empty_dir), "high", "2", "plan"],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert empty_proc.returncode == 2
    assert "empty spec file" in empty_proc.stderr
    assert _pop_agy_calls() == [], (
        "agy-parallel spawned a child before detecting mid-batch empty spec"
    )

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        bad_unreadable_dir = tmp_path / "specs_unreadable"
        bad_unreadable_dir.mkdir()
        (bad_unreadable_dir / "01_valid.md").write_text("Valid task", encoding="utf-8")
        unreadable_spec = bad_unreadable_dir / "02_unreadable.md"
        unreadable_spec.write_text("Secret task", encoding="utf-8")
        unreadable_spec.chmod(0o000)
        try:
            unreadable_proc = subprocess.run(  # noqa: S603
                [just_bin, "agy-parallel", str(bad_unreadable_dir), "high", "2", "plan"],
                cwd=REPO_ROOT,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            assert unreadable_proc.returncode == 2
            assert "unreadable spec file" in unreadable_proc.stderr
            assert _pop_agy_calls() == [], (
                "agy-parallel spawned a child before detecting unreadable spec"
            )
        finally:
            unreadable_spec.chmod(0o600)

    # agy-parallel reaps spawned children cleanly on early SIGTERM (no orphan completing post-exit).
    slow_stub_dir = tmp_path / "slow-agy-stubs"
    slow_stub_dir.mkdir()
    shutil.copy2(ss_stub, slow_stub_dir / "ss")
    pid_file = tmp_path / "slow_child.pid"
    leak_marker = tmp_path / "slow_child.leaked"
    slow_agy = slow_stub_dir / "agy"
    slow_agy.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, time\n"
        f"pathlib.Path({pid_file.as_posix()!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(15)\n"
        f"pathlib.Path({leak_marker.as_posix()!r}).write_text('leaked', encoding='utf-8')\n",
        encoding="utf-8",
    )
    slow_agy.chmod(0o755)
    slow_specs = tmp_path / "slow_specs"
    slow_specs.mkdir()
    (slow_specs / "01_slow.md").write_text("Long running task", encoding="utf-8")
    slow_env = dict(env)
    slow_env["PATH"] = f"{slow_stub_dir.as_posix()}{os.pathsep}{os.environ.get('PATH', '')}"
    par_proc = subprocess.Popen(  # noqa: S603
        [just_bin, "agy-parallel", str(slow_specs), "high", "1", "plan"],
        cwd=REPO_ROOT,
        env=slow_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10.0
    while not pid_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert pid_file.is_file(), "Slow agy child did not start in time"
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    par_proc.send_signal(signal.SIGTERM)
    par_proc.wait(timeout=10)
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    assert not leak_marker.exists()

    # agy-plugin-validate and agy-acp pass exact upstream flags; agy-acp enforces typed allowlist.
    subprocess.run(  # noqa: S603
        [just_bin, "agy-plugin-validate", str(specs_dir)],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert _pop_agy_calls() == [
        {"argv": ["plugin", "validate", str(specs_dir), "--strict", "--json"], "maxprocs": None}
    ]

    subprocess.run(  # noqa: S603
        [just_bin, "agy-acp", "--add-dir", str(specs_dir), "--disable-telemetry"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert _pop_agy_calls() == [
        {
            "argv": [
                "acp",
                "--stdio",
                "--sandbox",
                "--process-per-session",
                "--add-dir",
                str(specs_dir),
                "--disable-telemetry",
            ],
            "maxprocs": None,
        }
    ]

    for bad_acp_args in (
        ["--process-per-session=false"],
        ["-process-per-session=false"],
        ["--process-per-session=0"],
        ["--process-per-session"],
        ["--sandbox=false"],
        ["--sandbox=0"],
        ["-sandbox=false"],
        ["--dangerously-skip-permissions"],
        ["--stdio=false"],
        ["--worker"],
        ["--add-dir", "-evil"],
        ["--add-dir"],
    ):
        bad_acp = subprocess.run(  # noqa: S603
            [just_bin, "agy-acp", *bad_acp_args],
            cwd=REPO_ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert bad_acp.returncode == 2, f"agy-acp unexpectedly accepted {bad_acp_args}"
        assert "agy-acp FAIL:" in bad_acp.stderr
    assert _pop_agy_calls() == []

    # pr-review-full binds strictly to committed base..HEAD, includes ARCHITECTURE_MANIFEST.json,
    # and explicitly accounts for excluded lockfiles and merge-tree status.
    assert 'head_sha="$(git rev-parse --verify HEAD)"' in just_text
    assert 'changed_files="$(git diff --name-only "$base_sha" "$head_sha" --)"' in just_text
    expected_diff_cmd = (
        'git diff --no-ext-diff --no-textconv --output="$out/changes.patch" '
        "\"$base_sha\" \"$head_sha\" -- . ':!uv.lock' ':!mise.lock'"
    )
    assert expected_diff_cmd in just_text
    pr_review_block = just_text.split("pr-review-full base=")[1].split("orca-fleet-status:")[0]
    assert ":!ARCHITECTURE_MANIFEST.json" not in pr_review_block
    assert 'git merge-tree --write-tree "$target" "$head_sha"' in just_text
    assert '"-diff=git diff --no-ext-diff $2 $3 --"' in just_text

    # sota-frameworks-audit fails closed on missing settings, CLI/plugin errors, wrong models,
    # and allowNonWorkspaceAccess=True.
    audit_stubs = tmp_path / "audit-stubs"
    audit_stubs.mkdir()
    orca_stub = (
        "#!/usr/bin/env bash\n"
        'echo \'{"result":{"runtime":{"state":"ready","appVersion":"1.4.281"}}}\'\n'
    )
    codex_stub = (
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "--version" ]]; then\n'
        '  echo "codex 0.172.0"\n'
        "else\n"
        '  printf "ultrafast_mode false\\nfast_mode false\\n'
        'multi_agent_v2 true\\nmemories true\\ngoals true\\n"\n'
        "fi\n"
    )
    agy_audit_stub = (
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "--version" ]]; then\n'
        '  if [[ -n "${STUB_AGY_FAIL_VER:-}" ]]; then exit 1; fi\n'
        '  echo "1.5.20"\n'
        "else\n"
        '  if [[ -n "${STUB_AGY_FAIL_PLUGINS:-}" ]]; then exit 1; fi\n'
        '  echo \'[{"name":"astral"}]\'\n'
        "fi\n"
    )
    for name, body in (
        ("orca-ide", orca_stub),
        ("orca", orca_stub),  # The native macOS recipe uses orca.
        ("codex", codex_stub),
        ("agy", agy_audit_stub),
    ):
        p = audit_stubs / name
        p.write_text(body, encoding="utf-8")
        p.chmod(0o755)

    audit_home = tmp_path / "audit_home"
    audit_home.mkdir()
    audit_env = dict(os.environ)
    audit_env.pop("BASH_ENV", None)
    audit_env.pop("ORCA_CLI_COMMAND", None)
    audit_env["HOME"] = audit_home.as_posix()
    audit_env["PATH"] = f"{audit_stubs.as_posix()}{os.pathsep}{os.environ.get('PATH', '')}"

    # Case A: missing settings.json + failing agy CLI/plugin probes MUST fail with errors.
    fail_probe_env = dict(audit_env, STUB_AGY_FAIL_VER="1", STUB_AGY_FAIL_PLUGINS="1")
    audit_missing = subprocess.run(  # noqa: S603
        [just_bin, "sota-frameworks-audit"],
        cwd=REPO_ROOT,
        env=fail_probe_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert audit_missing.returncode == 1, audit_missing.stdout + audit_missing.stderr
    missing_doc = json.loads(audit_missing.stdout)
    assert missing_doc["ok"] is False
    assert "agy_cli_settings_missing" in missing_doc["errors"]
    assert any(e.startswith("agy_cli_version_failed:") for e in missing_doc["errors"])
    assert any(e.startswith("agy_plugin_list_failed:") for e in missing_doc["errors"])

    # Case B: wrong model/planner/executor + open non-workspace access + sandbox disabled MUST fail.
    cli_cfg_dir = audit_home / ".gemini" / "antigravity-cli"
    cli_cfg_dir.mkdir(parents=True)
    cli_cfg_path = cli_cfg_dir / "settings.json"
    cli_cfg_path.write_text(
        json.dumps(
            {
                "model": "gemini-4-carbon-high",
                "enableTerminalSandbox": False,
                "allowNonWorkspaceAccess": True,
                "orchestrator": {"planner": "bad-planner", "executor": "bad-executor"},
            }
        ),
        encoding="utf-8",
    )
    audit_drifted = subprocess.run(  # noqa: S603
        [just_bin, "sota-frameworks-audit"],
        cwd=REPO_ROOT,
        env=audit_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert audit_drifted.returncode == 1
    drifted_doc = json.loads(audit_drifted.stdout)
    assert drifted_doc["ok"] is False
    for expected_err in (
        "agy_cli_model_drift:gemini-4-carbon-high",
        "agy_orchestrator_planner_drift:bad-planner",
        "agy_orchestrator_executor_drift:bad-executor",
        "agy_cli_sandbox_disabled",
        "agy_cli_allow_non_workspace_access_enabled",
    ):
        assert expected_err in drifted_doc["errors"]

    # Case C: valid Neon Orchestrator settings pass cleanly.
    cli_cfg_path.write_text(
        json.dumps(
            {
                "model": "gemini-pro-orchestrator-neon",
                "enableTerminalSandbox": True,
                "allowNonWorkspaceAccess": False,
                "orchestrator": {
                    "planner": "gemini-4-neon-xhigh",
                    "executor": "gemini-4-hydrogen-high",
                },
            }
        ),
        encoding="utf-8",
    )
    audit_ok = subprocess.run(  # noqa: S603
        [just_bin, "sota-frameworks-audit"],
        cwd=REPO_ROOT,
        env=audit_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert audit_ok.returncode == 0, audit_ok.stdout + audit_ok.stderr
    ok_doc = json.loads(audit_ok.stdout)
    assert ok_doc["ok"] is True
    assert ok_doc["errors"] == []

    # Verify doc examples in RUNBOOK and ADR-0033 pass effort before max_batch and a plugin dir.
    for doc_rel in ("docs/AGENT_HARNESS_RUNBOOK.md", "docs/adr/ADR-0033.md"):
        doc_txt = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
        assert 'just agy-parallel "<spec_dir>" high 4 plan' in doc_txt, doc_rel
        assert "just agy-plugin-validate <plugin_dir>" in doc_txt, doc_rel
        assert 'just agy-parallel "<spec_dir>" 4 plan' not in doc_txt, doc_rel
        assert "just agy-plugin-validate ." not in doc_txt, doc_rel

    # Docs-only fast path (docs-governance-pytest) enforces NB-2 .test_durations runbook tokens.
    runbook_txt = (REPO_ROOT / "docs" / "AGENT_HARNESS_RUNBOOK.md").read_text(encoding="utf-8")
    for token in (
        "Hosted Pytest 10-Shard `.test_durations` Regeneration Procedure",
        "main_push_green",
        "main_push_green_plus_local_delta",
        "TEST_DURATIONS_PROVENANCE",
        "provenance_sha256",
        "pairs_sha256",
        "junit-shard-1",
        "sync_manifest.py --check",
    ):
        assert token in runbook_txt, f"AGENT_HARNESS_RUNBOOK missing {token!r}"
