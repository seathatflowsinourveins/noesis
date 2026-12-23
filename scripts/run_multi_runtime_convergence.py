#!/usr/bin/env python3
"""Tracked multi-runtime convergence & parity audit runner (ADR-0033 R5).

Retires the untracked 86.9 KB off-repo Bash convergence scripts by running
deterministic cross-runtime parity, drift, read-only command surface, and
OmniRoute router liveness reporting inside Git/CI/ruff/ty/pytest.

All checks are strictly read-only and fail-closed on:
- Forbidden live broker ports (`4001`, `7496`, `8798`, `8796`) via passive `/proc/net/tcp*`.
- Immutable `src/tier0_sota/risk.py` SHA-256 mismatch.
- `AGENTS.md` byte budget (`<= 20,000 B` safe margin under Antigravity's `24,000 B` cap).
- `6/6` exact stdio MCP parity (`.mcp.json`, `.claude/settings.json`, `.codex/config.toml`,
  `.gemini/settings.json`, `opencode.json`, `.pi/mcp.json`) & banned `.omp/mcp.json`.
- Generated runtime agent copy drift (19/19 files from `.claude/agents/*.md`), Codex 16
  `disabled_tools`, OpenCode V2 19 `paper-gatekeeper` deny rules + OmniRoute model alignment.
- Read-only CLI surface checks (`orca-ide`, `codex exec --sandbox read-only`,
  `claude --permission-mode plan --mcp-config .claude/mcp-lanes/gate.mcp.json --strict-mcp-config`,
  `pi --exclude-tools`).

Loopback OmniRoute `:20128/api/health` is informational and measures liveness only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import tomllib
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.orca_account_failover import (  # noqa: E402
    _fetch_loopback_response,
    _reject_non_finite_json,
    _resolve_orca_executable,
    _validate_loopback_base_url,
)
from scripts.sync_manifest import (  # noqa: E402
    EXPECTED_RISK_SHA256,
    _parse_orca_yaml,
    _verify_codex_project_config,
    _verify_mcp_config_parity,
    _verify_runtime_worker_parity,
    codex_normal_speed_default,
    render_generated_runtime_agent_files,
)

SCHEMA_VERSION = "tier0.multi-runtime-convergence.v1"
DEFAULT_OMNIROUTE_BASE_URL = "http://127.0.0.1:20128"
AGENTS_MD_MAX_BYTES = 20_000
AGY_HARD_BYTE_CAP = 24_000
FORBIDDEN_LIVE_PORTS: tuple[int, ...] = (4001, 7496, 8798, 8796)
DEFAULT_PROC_NET_PATHS: tuple[Path, ...] = (Path("/proc/net/tcp"), Path("/proc/net/tcp6"))
_DEFAULT_DATA_ROOT = Path(
    os.environ.get("TIER0_DATA_ROOT", "").strip()
    or (r"Z:\sota-data" if os.name == "nt" else str(Path.home() / "sota-data"))
)
DEFAULT_OUTPUT_PATH = _DEFAULT_DATA_ROOT / "manifests" / "multi_runtime_convergence_status.json"
FORBIDDEN_SECONDARY_ARTIFACTS: tuple[str, ...] = (
    "GEMINI.md",
    ".omp/AGENTS.md",
    ".omp/mcp.json",
    "RULES.md",
    ".claude/CLAUDE.md",
    ".claude/rules",
    ".omp/hooks",
    ".omp/hooks.json",
    ".codex/hooks.json",
)
READ_ONLY_COMMAND_PROFILES: dict[str, tuple[str, ...]] = {
    "codex_review": (
        "codex",
        "exec",
        "--sandbox",
        "read-only",
        "--strict-config",
        "-c",
        "mcp_servers.edgartools.enabled=false",
    ),
    "claude_gate_plan": (
        "claude",
        "--permission-mode",
        "plan",
        "--mcp-config",
        ".claude/mcp-lanes/gate.mcp.json",
        "--strict-mcp-config",
    ),
    "pi_review": ("pi", "-p", "--mode", "json", "--no-session", "--approve", "--exclude-tools"),
    "gemini_review": (
        "gemini",
        "--approval-mode",
        "plan",
        "--sandbox",
        "--allowed-mcp-server-names",
        "codebase-memory,nautilus-engine,xerj",
    ),
    "agy_review": (
        "agy",
        "--mode",
        "plan",
        "--sandbox",
        "--model",
        "gemini-pro-orchestrator-neon",
        "--settings",
        '{"orchestrator":{"planner":"gemini-4-neon-xhigh","executor":"gemini-4-hydrogen-high"}}',
        "--output-format",
        "text",
    ),
    "orca_status": ("orca-ide", "status", "--json"),
}
REQUIRED_PROTECT_MAIN_CONTEXTS: tuple[str, ...] = (
    "Quality, AST, Formal Risk & Manifest Gate",
    "Lockfile No-Downgrade & Compose Config Proof",
    "Secret Scan (gitleaks)",
    "Filesystem Vulnerability Scan (Trivy)",
    "Workflow Security Audit (zizmor)",
)
REQUIRED_LIFECYCLE_RECIPES: tuple[str, ...] = (
    "pr-governance-audit",
    "pr-ship",
    "stack-sync",
    "stack-restack",
    "stack-submit",
    "pr-review-full",
    "orca-fleet-status",
    "review-agy",
    "agy-neon",
    "agy-parallel",
    "agy-plugin-validate",
    "agy-acp",
    "sota-frameworks-audit",
)
REQUIRED_CORE_SKILLS: tuple[str, ...] = (
    "orca-cli",
    "orchestration",
    "tier0-upstream-convergence",
    "tier0-code-intel-and-gates",
    "tier0-quant-falsification",
    "verification-before-completion",
)
LIFECYCLE_SECURITY_CLIS: tuple[str, ...] = (
    "gh",
    "git-spice",
    "orca",
    "reviewdog",
    "prek",
    "zizmor",
    "trivy",
    "gitleaks",
    "syft",
    "just",
    "mise",
)


def _count_skill_dirs(root: Path) -> int:
    """Count skill subdirectories containing `SKILL.md` without reading file contents."""
    return len(list(root.glob("*/SKILL.md"))) if root.is_dir() else 0


def _probe_user_scope_harnesses(
    home_dir: Path | None = None, repo_root: Path = REPO_ROOT
) -> dict[str, Any]:
    """Check user-scope enhanced harnesses, skill counts & official Orca hooks (no secrets)."""
    home = home_dir or Path.home()
    return {
        "repo_skills_count": _count_skill_dirs(repo_root / ".claude" / "skills"),
        "user_claude_skills_count": _count_skill_dirs(home / ".claude" / "skills"),
        "user_codex_skills_count": _count_skill_dirs(home / ".codex" / "skills"),
        "official_hook_artifacts_present": {
            "orca_agent_hooks_dir": (home / ".orca" / "agent-hooks").is_dir(),
            "opencode_orca_plugin": (
                home / ".config" / "opencode" / "plugins" / "orca-opencode-status.js"
            ).is_file(),
            "pi_orca_extension": (
                home / ".pi" / "agent" / "extensions" / "orca-agent-status.ts"
            ).is_file(),
            "agy_hooks_json": (home / ".gemini" / "config" / "hooks.json").is_file(),
            "agy_cli_settings_json": (
                home / ".gemini" / "antigravity-cli" / "settings.json"
            ).is_file(),
            "agy_skills_json": (home / ".gemini" / "config" / "skills.json").is_file(),
            "agy_mcp_config_json": (home / ".gemini" / "config" / "mcp_config.json").is_file(),
        },
    }


def inspect_passive_live_ports(
    proc_net_paths: Sequence[Path] = DEFAULT_PROC_NET_PATHS,
) -> list[int]:
    """Passively inspect `/proc/net/tcp*` for forbidden live ports without opening sockets."""
    detected: set[int] = set()
    forbidden_set = set(FORBIDDEN_LIVE_PORTS)
    for proc_path in proc_net_paths:
        if not proc_path.is_file():
            continue
        try:
            lines = proc_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 4:
                continue
            for endpoint in (parts[1], parts[2]):
                if ":" not in endpoint:
                    continue
                _, hex_port = endpoint.rsplit(":", 1)
                try:
                    port = int(hex_port, 16)
                except ValueError:
                    continue
                if port in forbidden_set:
                    detected.add(port)
    return sorted(detected)


def _probe_cli_version(binary_name: str) -> dict[str, Any]:
    """Safely check whether a runtime CLI exists on PATH and read its `--version`."""
    resolved = shutil.which(binary_name)
    if resolved is None:
        return {"binary": binary_name, "installed": False, "path": None, "version": None}
    try:
        proc = subprocess.run(  # noqa: S603
            [resolved, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        raw_out = (proc.stdout or proc.stderr or "").strip().splitlines()
        version = raw_out[0].strip() if raw_out else ""
        return {
            "binary": binary_name,
            "installed": True,
            "path": resolved,
            "version": version or None,
            "returncode": proc.returncode,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "binary": binary_name,
            "installed": True,
            "path": resolved,
            "version": None,
            "error": str(exc),
        }


def orca_status(data: object) -> dict[str, Any]:
    """Project Orca status without inferring runtime readiness from a successful RPC."""
    envelope = _as_mapping(data)
    rpc_ok = envelope.get("ok") is True
    result = _as_mapping(envelope.get("result")) if rpc_ok else {}
    runtime = _as_mapping(result.get("runtime"))
    graph = _as_mapping(result.get("graph"))
    app = _as_mapping(result.get("app"))
    reachable = runtime.get("reachable") is True
    error = None
    if not rpc_ok:
        error = "not_ok"
    elif not reachable:
        error = "runtime_unreachable"
    elif runtime.get("state") != "ready":
        error = "runtime_not_ready"
    elif graph.get("state") != "ready":
        error = "graph_not_ready"
    return {
        "rpc_ok": rpc_ok,
        "reachable": reachable,
        "state": runtime.get("state"),
        "graph_state": graph.get("state"),
        "healthy": error is None,
        "error": error,
        "appVersion": runtime.get("appVersion"),
        "desktopWindowStatus": app.get("desktopWindowStatus"),
        "runtimeId": runtime.get("runtimeId"),
        "capabilities": runtime.get("capabilities"),
    }


def _probe_orca_runtime() -> dict[str, Any]:
    """Probe Orca CLI status safely via `_resolve_orca_executable` (refusing GNOME orca)."""
    try:
        orca_bin = _resolve_orca_executable()
    except FileNotFoundError as exc:
        return {"installed": False, "healthy": False, "error": str(exc)}
    try:
        proc = subprocess.run(  # noqa: S603
            [orca_bin, "status", "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=8,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"installed": True, "path": orca_bin, "healthy": False, "error": str(exc)}
    if proc.returncode != 0:
        return {
            "installed": True,
            "path": orca_bin,
            "healthy": False,
            "error": f"exit={proc.returncode}",
        }
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"installed": True, "path": orca_bin, "healthy": False, "error": "invalid_json"}
    return {
        "installed": True,
        "path": orca_bin,
        **orca_status(data),
    }


def probe_xerj_version_parity(
    repo_root: Path = REPO_ROOT,
    *,
    xerj_probe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare host `xerj` binary version against pinned `ARG XERJ_VERSION` in Dockerfile.xerj."""
    dockerfile = repo_root / "docker" / "Dockerfile.xerj"
    pinned_version: str | None = None
    if dockerfile.is_file():
        m = re.search(r"(?m)^ARG\s+XERJ_VERSION=(\S+)", dockerfile.read_text(encoding="utf-8"))
        if m is not None:
            pinned_version = m.group(1).strip()

    probe = dict(xerj_probe) if xerj_probe is not None else _probe_cli_version("xerj")
    raw_ver = str(probe.get("version") or "").strip()
    ver_match = re.search(r"(\d+\.\d+\.\d+(?:-[A-Za-z0-9.]+)?)", raw_ver)
    host_version = ver_match.group(1) if ver_match else None
    installed = bool(probe.get("installed"))
    parity_ok = bool(installed and pinned_version and host_version == pinned_version)
    drift: str | None = None
    if not installed:
        drift = "xerj_host_binary_missing"
    elif pinned_version and host_version != pinned_version:
        drift = f"xerj_host_version_drift:{host_version}!={pinned_version}"
    return {
        "installed": installed,
        "path": probe.get("path"),
        "host_version": host_version,
        "pinned_version": pinned_version,
        "parity_ok": parity_ok,
        "drift": drift,
    }


def probe_pi_project_trust(
    repo_root: Path = REPO_ROOT,
    *,
    pi_bin: str | None = None,
    pi_agent_mcp_path: Path | None = None,
) -> dict[str, Any]:
    """Check whether `pi` trusts repo `.pi/mcp.json` and avoids hardcoded prod CWD/venv."""
    resolved = pi_bin if pi_bin is not None else shutil.which("pi")
    installed = resolved is not None
    project_trusted: bool | None = None
    list_output = ""
    if resolved is not None:
        try:
            proc = subprocess.run(  # noqa: S603
                [resolved, "mcp", "list"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
                timeout=8,
            )
            list_output = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            lower_out = list_output.lower()
            if "not trusted" in lower_out or "untrusted" in lower_out:
                project_trusted = False
            elif proc.returncode == 0 and any(
                srv in lower_out for srv in ("nautilus-engine", "codebase-memory", "xerj")
            ):
                project_trusted = True
        except (OSError, subprocess.SubprocessError) as exc:
            list_output = str(exc)

    global_mcp = pi_agent_mcp_path or (Path.home() / ".pi" / "agent" / "mcp.json")
    has_prod_cwd = False
    has_prod_uv_env = False
    if global_mcp.is_file():
        try:
            gdoc = json.loads(global_mcp.read_text(encoding="utf-8"))
            for spec in (gdoc.get("mcpServers") or {}).values():
                if not isinstance(spec, Mapping):
                    continue
                cwd_val = str(spec.get("cwd") or "")
                env_map = spec.get("env") if isinstance(spec.get("env"), Mapping) else {}
                # Legacy Disk-Z spellings of the repository (now a cold archive) pinned as cwd.
                if "/mnt/z/noesis" in cwd_val or "Z:\\noesis" in cwd_val:
                    has_prod_cwd = True
                if (
                    str(env_map.get("UV_PROJECT_ENVIRONMENT") or "")
                    .replace("\\", "/")
                    .endswith("/noesis/.venv")
                ):
                    has_prod_uv_env = True
        except (OSError, json.JSONDecodeError):
            pass

    hardcoded_prod_fields: list[str] = []
    if has_prod_cwd:
        hardcoded_prod_fields.append("cwd")
    if has_prod_uv_env:
        hardcoded_prod_fields.append("UV_PROJECT_ENVIRONMENT")

    global_worktree_safe = not (has_prod_cwd or has_prod_uv_env)
    drift_reasons: list[str] = []
    if installed and project_trusted is False:
        drift_reasons.append("pi_project_untrusted")
    if not global_worktree_safe:
        drift_reasons.append("pi_global_mcp_hardcodes_prod")
    return {
        "installed": installed,
        "path": resolved,
        "project_trusted": project_trusted,
        "global_worktree_safe": global_worktree_safe,
        "hardcoded_prod_fields": hardcoded_prod_fields,
        "parity_ok": (project_trusted is not False) and global_worktree_safe,
        "drift": ";".join(drift_reasons) if drift_reasons else None,
    }


def _contains_hardcoded_prod_path(raw: str) -> bool:
    norm = raw.replace("\\", "/")
    # The first two are the legacy Disk-Z spellings of the repository (now a cold archive).
    return (
        "/mnt/z/noesis" in norm
        or "Z:/noesis" in norm
        or norm.endswith("/noesis/.venv")
        or "/noesis/.venv/" in norm
    )


def probe_omp_mcp_portability(
    omp_agent_mcp_path: Path | None = None,
) -> dict[str, Any]:
    """Check whether `~/.omp/agent/mcp.json` avoids hardcoded prod repo/venv paths."""
    global_mcp = omp_agent_mcp_path or (Path.home() / ".omp" / "agent" / "mcp.json")
    if not global_mcp.is_file():
        return {
            "config_present": False,
            "global_worktree_safe": True,
            "hardcoded_prod_fields": [],
            "parity_ok": True,
            "drift": None,
        }

    hardcoded_prod_fields: list[str] = []
    try:
        gdoc = json.loads(global_mcp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        gdoc = {}

    for spec in (gdoc.get("mcpServers") or {}).values():
        if not isinstance(spec, Mapping):
            continue
        if _contains_hardcoded_prod_path(str(spec.get("command") or "")):
            hardcoded_prod_fields.append("command")
        raw_args = spec.get("args")
        if (
            isinstance(raw_args, Sequence)
            and not isinstance(raw_args, str)
            and any(_contains_hardcoded_prod_path(str(arg)) for arg in raw_args)
        ):
            hardcoded_prod_fields.append("args")
        if _contains_hardcoded_prod_path(str(spec.get("cwd") or "")):
            hardcoded_prod_fields.append("cwd")
        env_map = spec.get("env") if isinstance(spec.get("env"), Mapping) else {}
        for env_key in ("PYTHONPATH", "UV_PROJECT_ENVIRONMENT"):
            if _contains_hardcoded_prod_path(str(env_map.get(env_key) or "")):
                hardcoded_prod_fields.append(env_key)

    unique_fields = sorted(set(hardcoded_prod_fields))
    global_worktree_safe = len(unique_fields) == 0
    return {
        "config_present": True,
        "path": str(global_mcp),
        "global_worktree_safe": global_worktree_safe,
        "hardcoded_prod_fields": unique_fields,
        "parity_ok": global_worktree_safe,
        "drift": "omp_global_mcp_hardcodes_prod" if unique_fields else None,
    }


_NEON_ORCHESTRATOR_MODEL_ALIASES: frozenset[str] = frozenset(
    {"gemini-pro-orchestrator-neon", "Orchestrator (Neon)"}
)
_NEON_DIRECT_MODEL_ALIASES: frozenset[str] = frozenset(
    {
        "gemini-4-neon-high",
        "gemini-4-neon-xhigh",
        "Gemini 4 Neon (High)",
        "Gemini 4 Neon (XHigh)",
    }
)
_NEON_PLANNER_MODELS: frozenset[str] = frozenset(
    {
        "gemini-4-neon-low",
        "gemini-4-neon-medium",
        "gemini-4-neon-high",
        "gemini-4-neon-xhigh",
        "Gemini 4 Neon (Low)",
        "Gemini 4 Neon (Medium)",
        "Gemini 4 Neon (High)",
        "Gemini 4 Neon (XHigh)",
    }
)
_NEON_EXECUTOR_MODELS: frozenset[str] = frozenset(
    {
        "gemini-4-hydrogen-low",
        "gemini-4-hydrogen-medium",
        "gemini-4-hydrogen-high",
        "gemini-4-hydrogen-xhigh",
        "Gemini 4 Hydrogen (Low)",
        "Gemini 4 Hydrogen (Medium)",
        "Gemini 4 Hydrogen (High)",
        "Gemini 4 Hydrogen (XHigh)",
    }
)


def _extract_orchestrator_role_model(raw_role: Any) -> str:
    """Extract normalized model name from AGY CLI `orchestrator.{planner,executor}`."""
    if isinstance(raw_role, str):
        return raw_role.strip()
    if isinstance(raw_role, Mapping):
        return str(raw_role.get("model") or "").strip()
    return ""


def probe_agy_cli_parity(
    home_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
    *,
    agy_probe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect non-secret AGY CLI Neon Orchestrator settings, skills, hooks & CLI version.

    Never reads `~/.gemini/config/config.json` or any credential/OAuth store.
    """
    home = home_dir or Path.home()
    cli_probe = dict(agy_probe) if agy_probe is not None else _probe_cli_version("agy")
    settings_path = home / ".gemini" / "antigravity-cli" / "settings.json"
    skills_json_path = home / ".gemini" / "config" / "skills.json"
    hooks_json_path = home / ".gemini" / "config" / "hooks.json"
    repo_skills_path = repo_root / ".agents" / "skills.json"

    installed = bool(cli_probe.get("installed"))
    cli_rc = cli_probe.get("returncode")
    cli_error = cli_probe.get("error")
    cli_version = str(cli_probe.get("version") or "").strip()
    cli_healthy = bool(installed and not cli_error and cli_rc in (None, 0) and bool(cli_version))

    settings_present = settings_path.is_file()
    settings_valid = False
    model = ""
    agent_mode = ""
    enable_terminal_sandbox: bool | None = None
    allow_non_workspace_access: bool | None = None
    allow_non_workspace_ok = False
    direct_neon_mode = False
    planner_model = ""
    executor_model = ""
    drift_reasons: list[str] = []

    if not installed:
        drift_reasons.append("agy_cli_not_installed")
    elif not cli_healthy:
        drift_reasons.append(
            f"agy_cli_probe_failed:rc={cli_rc},error={cli_error or 'missing_version'}"
        )

    if not settings_present:
        drift_reasons.append("agy_cli_settings_missing")
    else:
        try:
            raw_doc = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_doc = None
        if not isinstance(raw_doc, Mapping):
            drift_reasons.append("agy_cli_settings_invalid_json")
        else:
            settings_valid = True
            model = str(raw_doc.get("model") or "").strip()
            agent_mode = str(raw_doc.get("agentMode") or "").strip()
            raw_sandbox = raw_doc.get("enableTerminalSandbox")
            enable_terminal_sandbox = raw_sandbox if isinstance(raw_sandbox, bool) else None
            raw_allow_non_ws = raw_doc.get("allowNonWorkspaceAccess")
            if "allowNonWorkspaceAccess" not in raw_doc:
                allow_non_workspace_access = False
            elif isinstance(raw_allow_non_ws, bool):
                allow_non_workspace_access = raw_allow_non_ws
            else:
                # Explicit null or non-boolean value fails closed.
                allow_non_workspace_access = None
            allow_non_workspace_ok = allow_non_workspace_access is False
            has_orchestrator_block = "orchestrator" in raw_doc
            orch = _as_mapping(raw_doc.get("orchestrator"))
            planner_model = _extract_orchestrator_role_model(orch.get("planner"))
            executor_model = _extract_orchestrator_role_model(orch.get("executor"))

            is_direct_neon = model in _NEON_DIRECT_MODEL_ALIASES
            is_orchestrator_neon = model in _NEON_ORCHESTRATOR_MODEL_ALIASES
            direct_neon_mode = is_direct_neon and not has_orchestrator_block
            if not (is_orchestrator_neon or is_direct_neon):
                drift_reasons.append(f"agy_cli_model_drift:{model or 'unset'}")
            if not direct_neon_mode:
                dual_model_ok = bool(
                    planner_model
                    and executor_model
                    and planner_model.lower() != executor_model.lower()
                )
                if not dual_model_ok:
                    drift_reasons.append("agy_orchestrator_planner_executor_not_distinct")
                if planner_model not in _NEON_PLANNER_MODELS:
                    drift_reasons.append(
                        f"agy_orchestrator_planner_drift:{planner_model or 'unset'}"
                    )
                if executor_model not in _NEON_EXECUTOR_MODELS:
                    drift_reasons.append(
                        f"agy_orchestrator_executor_drift:{executor_model or 'unset'}"
                    )
            if enable_terminal_sandbox is not True:
                drift_reasons.append("agy_cli_sandbox_disabled")
            if not allow_non_workspace_ok:
                drift_reasons.append("agy_cli_allow_non_workspace_access_enabled")
            if agent_mode not in ("", "auto", "plan", "accept-edits"):
                drift_reasons.append(f"agy_cli_agent_mode_invalid:{agent_mode}")

    user_skills_present = skills_json_path.is_file()
    user_hooks_present = hooks_json_path.is_file()
    repo_skills_ok = False
    if repo_skills_path.is_file():
        try:
            rdoc = json.loads(repo_skills_path.read_text(encoding="utf-8"))
            entries = rdoc.get("entries") if isinstance(rdoc, Mapping) else None
            repo_skills_ok = isinstance(entries, list) and any(
                isinstance(e, Mapping) and e.get("path") == ".claude/skills" for e in entries
            )
        except (OSError, json.JSONDecodeError):
            repo_skills_ok = False
    if not repo_skills_ok:
        drift_reasons.append("agy_repo_skills_json_missing_or_invalid")

    neon_model_ok = model in _NEON_ORCHESTRATOR_MODEL_ALIASES or model in _NEON_DIRECT_MODEL_ALIASES
    planner_model_ok = True if direct_neon_mode else (planner_model in _NEON_PLANNER_MODELS)
    executor_model_ok = True if direct_neon_mode else (executor_model in _NEON_EXECUTOR_MODELS)
    dual_model_distinct: bool | None = (
        None
        if direct_neon_mode
        else bool(
            planner_model and executor_model and planner_model.lower() != executor_model.lower()
        )
    )
    parity_ok = len(drift_reasons) == 0
    return {
        "installed": installed,
        "cli_healthy": cli_healthy,
        "version": cli_version or None,
        "settings_present": settings_present,
        "settings_valid": settings_valid,
        "model": model or None,
        "direct_neon_mode": direct_neon_mode,
        "neon_model_ok": neon_model_ok,
        "planner_model": planner_model or None,
        "planner_model_ok": planner_model_ok,
        "executor_model": executor_model or None,
        "executor_model_ok": executor_model_ok,
        "dual_model_distinct": dual_model_distinct,
        "sandbox_enabled": enable_terminal_sandbox is True,
        "allow_non_workspace_access": allow_non_workspace_access,
        "allow_non_workspace_ok": allow_non_workspace_ok,
        "agent_mode": agent_mode or "default",
        "user_skills_json_present": user_skills_present,
        "user_hooks_json_present": user_hooks_present,
        "repo_agents_skills_ok": repo_skills_ok,
        "parity_ok": parity_ok,
        "drift": ";".join(drift_reasons) if drift_reasons else None,
    }


def resolve_unredirected_ruleset_snapshot(repo_root: Path) -> tuple[Path | None, str | None]:
    """Return ``(path, None)`` iff ``.github/rulesets/protect-main.json`` is unredirected."""
    github_dir = repo_root / ".github"
    rulesets_dir = github_dir / "rulesets"
    ruleset_path = rulesets_dir / "protect-main.json"
    if github_dir.is_symlink() or rulesets_dir.is_symlink():
        return None, "redirected_protect_main_ruleset_path"
    try:
        st = ruleset_path.lstat()
    except FileNotFoundError:
        return None, "missing_protect_main_ruleset_snapshot"
    except OSError:
        return None, "redirected_protect_main_ruleset_path"
    if not stat.S_ISREG(st.st_mode):
        return None, "redirected_protect_main_ruleset_path"
    return ruleset_path, None


def run_repo_parity_audit(
    repo_root: Path = REPO_ROOT,
    *,
    proc_net_paths: Sequence[Path] = DEFAULT_PROC_NET_PATHS,
) -> dict[str, Any]:
    """Run deterministic offline multi-runtime SSOT, MCP, egress & drift checks."""
    checks: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    # 1. Passive forbidden live-port check
    active_live_ports = inspect_passive_live_ports(proc_net_paths)
    live_ports_ok = len(active_live_ports) == 0
    checks["live_ports_zero"] = {"ok": live_ports_ok, "active_live_ports": active_live_ports}
    if not live_ports_ok:
        errors.append(f"forbidden_live_ports_active:{active_live_ports}")

    # 2. Immutable risk.py SHA-256
    risk_path = repo_root / "src" / "tier0_sota" / "risk.py"
    risk_sha = hashlib.sha256(risk_path.read_bytes()).hexdigest() if risk_path.is_file() else ""
    risk_ok = risk_sha == EXPECTED_RISK_SHA256
    checks["risk_kernel_sha256"] = {
        "ok": risk_ok,
        "sha256": risk_sha,
        "expected": EXPECTED_RISK_SHA256,
    }
    if not risk_ok:
        errors.append(f"risk_sha256_mismatch:{risk_sha}")

    # 3. Single instruction source, AGENTS.md byte budget & banned copies
    agents_path = repo_root / "AGENTS.md"
    claude_md_path = repo_root / "CLAUDE.md"
    agents_bytes = len(agents_path.read_bytes()) if agents_path.is_file() else -1
    claude_md_ok = (
        claude_md_path.is_file()
        and claude_md_path.read_text(encoding="utf-8").replace("\r\n", "\n") == "@AGENTS.md\n"
    )
    forbidden_present = [rel for rel in FORBIDDEN_SECONDARY_ARTIFACTS if (repo_root / rel).exists()]
    ssot_ok = (
        0 < agents_bytes <= AGENTS_MD_MAX_BYTES and claude_md_ok and len(forbidden_present) == 0
    )
    checks["ssot_and_byte_budget"] = {
        "ok": ssot_ok,
        "agents_md_bytes": agents_bytes,
        "max_bytes": AGENTS_MD_MAX_BYTES,
        "agy_hard_cap_bytes": AGY_HARD_BYTE_CAP,
        "headroom_below_agy_cap_bytes": (
            AGY_HARD_BYTE_CAP - agents_bytes if agents_bytes > 0 else 0
        ),
        "claude_md_pointer_ok": claude_md_ok,
        "forbidden_artifacts_present": forbidden_present,
    }
    if not ssot_ok:
        errors.append(
            f"ssot_or_budget_failed:bytes={agents_bytes},claude_md={claude_md_ok},"
            f"forbidden={forbidden_present}"
        )

    # 4. 6/6 exact stdio MCP parity (.mcp.json, Claude, Codex, Gemini, OpenCode, Pi)
    try:
        root_mcp = json.loads((repo_root / ".mcp.json").read_text(encoding="utf-8"))
        claude_cfg = json.loads(
            (repo_root / ".claude" / "settings.json").read_text(encoding="utf-8")
        )
        codex_cfg = tomllib.loads(
            (repo_root / ".codex" / "config.toml").read_text(encoding="utf-8")
        )
        gemini_cfg = json.loads(
            (repo_root / ".gemini" / "settings.json").read_text(encoding="utf-8")
        )
        opencode_cfg = json.loads((repo_root / "opencode.json").read_text(encoding="utf-8"))
        pi_cfg = json.loads((repo_root / ".pi" / "mcp.json").read_text(encoding="utf-8"))
        parity = _verify_mcp_config_parity(
            root_mcp, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
        )
        checks["mcp_parity_6x6"] = {
            "ok": len(parity) == 6,
            "parity_count": f"{len(parity)}/{len(parity)}",
            "configs": sorted(parity.keys()),
        }
    except Exception as exc:  # noqa: BLE001
        codex_cfg = {}
        opencode_cfg = {}
        checks["mcp_parity_6x6"] = {"ok": False, "error": str(exc)}
        errors.append(f"mcp_parity_failed:{exc}")

    # 5. Codex 16 disabled_tools + OpenCode V2 default-deny GK + 4-runtime 9/9 worker parity
    try:
        _verify_codex_project_config(codex_cfg)
        canonical_roles = sorted(p.stem for p in (repo_root / ".claude" / "agents").glob("*.md"))
        worker_parity = _verify_runtime_worker_parity(
            repo_root,
            canonical_roles,
            opencode_cfg,
            codex_cfg=codex_cfg,
        )
        claude_denies = set((claude_cfg.get("permissions") or {}).get("deny") or ())
        claude_denies_ok = bool(
            {"Read(~/.config/fnox/**)", "Read(~/.config/tier0/**)"} <= claude_denies
        )
        if not claude_denies_ok:
            raise ValueError(
                ".claude/settings.json permissions.deny must include Read(~/.config/fnox/**) "
                "and Read(~/.config/tier0/**)"
            )
        checks["worker_and_egress_parity"] = {
            "ok": True,
            "roles_count": len(canonical_roles),
            "claude_fnox_tier0_denies_ok": claude_denies_ok,
            "enforcement": worker_parity["paper_gatekeeper_enforcement"],
        }
    except Exception as exc:  # noqa: BLE001
        checks["worker_and_egress_parity"] = {"ok": False, "error": str(exc)}
        errors.append(f"worker_parity_failed:{exc}")

    # 6. Generated runtime agent copy byte-exact drift check (19 files)
    try:
        rendered = render_generated_runtime_agent_files(repo_root)
        drifted: list[str] = []
        for target_path, expected_text in rendered.items():
            if not target_path.is_file():
                drifted.append(target_path.relative_to(repo_root).as_posix())
                continue
            actual_text = target_path.read_text(encoding="utf-8").replace("\r\n", "\n")
            if actual_text != expected_text:
                drifted.append(target_path.relative_to(repo_root).as_posix())
        gen_ok = len(drifted) == 0
        checks["generated_runtime_copies"] = {
            "ok": gen_ok,
            "checked_files": len(rendered),
            "drifted_files": drifted,
        }
        if not gen_ok:
            errors.append(f"generated_agent_drift:{drifted}")
    except Exception as exc:  # noqa: BLE001
        checks["generated_runtime_copies"] = {"ok": False, "error": str(exc)}
        errors.append(f"generated_agent_error:{exc}")

    # 7. Research opt-in MCP profile & read-only review recipes (Codex, Pi, Gemini, AGY, Claude)
    research_mcp_path = repo_root / ".claude" / "mcp-lanes" / "research-plugins.mcp.json"
    agy_skills_path = repo_root / ".agents" / "skills.json"
    agy_skills_config_ok = False
    if agy_skills_path.is_file():
        try:
            agy_skills_doc = json.loads(agy_skills_path.read_text(encoding="utf-8"))
            agy_entries = (
                agy_skills_doc.get("entries") if isinstance(agy_skills_doc, Mapping) else None
            )
            agy_skills_config_ok = isinstance(agy_entries, list) and any(
                isinstance(entry, Mapping) and entry.get("path") == ".claude/skills"
                for entry in agy_entries
            )
        except (OSError, json.JSONDecodeError):
            agy_skills_config_ok = False
    justfile_path = repo_root / "justfile"
    just_txt = justfile_path.read_text(encoding="utf-8") if justfile_path.is_file() else ""
    codex_surface_ok = (
        "codex-review" in just_txt and "mcp_servers.edgartools.enabled=false" in just_txt
    )
    pi_surface_ok = (
        "review-pi" in just_txt and "mcp__edgartools__*" in just_txt and "--approve" in just_txt
    )
    gemini_surface_ok = (
        "review-gemini" in just_txt
        and "--approval-mode plan" in just_txt
        and "--allowed-mcp-server-names" in just_txt
    )
    agy_surface_ok = (
        "review-agy" in just_txt
        and "--mode plan --sandbox" in just_txt
        and "gemini-pro-orchestrator-neon" in just_txt
    )
    surface_ok = (
        research_mcp_path.is_file()
        and agy_skills_config_ok
        and codex_surface_ok
        and pi_surface_ok
        and gemini_surface_ok
        and agy_surface_ok
        and "claude-lane-research" in just_txt
    )
    checks["cross_runtime_surfaces"] = {
        "ok": surface_ok,
        "research_plugins_mcp_present": research_mcp_path.is_file(),
        "agy_skills_config_ok": agy_skills_config_ok,
        "codex_review_surface_ok": codex_surface_ok,
        "pi_review_surface_ok": pi_surface_ok,
        "gemini_review_surface_ok": gemini_surface_ok,
        "agy_review_surface_ok": agy_surface_ok,
        "read_only_command_profiles": {
            key: list(cmd) for key, cmd in READ_ONLY_COMMAND_PROFILES.items()
        },
    }
    if not surface_ok:
        errors.append("cross_runtime_surfaces_incomplete")

    # 8. GitHub protect-main ruleset, PR/Orca/git-spice lifecycle recipes & orca.yaml contract
    ruleset_path, ruleset_err = resolve_unredirected_ruleset_snapshot(repo_root)
    ruleset_ok = False
    ruleset_errors: list[str] = []
    if ruleset_path is not None:
        try:
            rdoc = json.loads(ruleset_path.read_text(encoding="utf-8"))
            if not isinstance(rdoc, Mapping):
                raise ValueError("protect-main ruleset must be a JSON object")
            raw_rules = rdoc.get("rules")
            if not isinstance(raw_rules, list) or not all(
                isinstance(r, Mapping) for r in raw_rules
            ):
                ruleset_errors.append("ruleset_invalid_rules_array")
                raw_rules = []
            rules_by_type = {str(r.get("type")): (r.get("parameters") or {}) for r in raw_rules}
            req_checks_raw = rules_by_type.get("required_status_checks")
            req_checks = req_checks_raw if isinstance(req_checks_raw, Mapping) else {}
            ctx_list = sorted(
                str(c.get("context"))
                for c in (req_checks.get("required_status_checks") or ())
                if isinstance(c, Mapping)
            )
            cond_ref = _as_mapping(_as_mapping(rdoc.get("conditions")).get("ref_name"))
            include_refs = cond_ref.get("include")
            if rdoc.get("target") != "branch":
                ruleset_errors.append("ruleset_target_not_branch")
            if include_refs != ["refs/heads/main"]:
                ruleset_errors.append(f"ruleset_ref_include_mismatch:{include_refs!r}")
            if "pull_request" not in rules_by_type:
                ruleset_errors.append("ruleset_missing_pull_request_rule")
            if rdoc.get("enforcement") != "active":
                ruleset_errors.append("ruleset_not_active")
            if rdoc.get("bypass_actors") != []:
                ruleset_errors.append("ruleset_bypass_actors_nonempty")
            if req_checks.get("strict_required_status_checks_policy") is not True:
                ruleset_errors.append("ruleset_not_strict")
            if ctx_list != sorted(REQUIRED_PROTECT_MAIN_CONTEXTS):
                ruleset_errors.append(f"ruleset_contexts_mismatch:{ctx_list}")
            ruleset_ok = len(ruleset_errors) == 0
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            ruleset_errors.append(f"ruleset_parse_error:{exc}")
    else:
        ruleset_errors.append(
            "missing_protect_main_ruleset"
            if ruleset_err == "missing_protect_main_ruleset_snapshot"
            else (ruleset_err or "missing_protect_main_ruleset")
        )

    missing_recipes = [
        name
        for name in REQUIRED_LIFECYCLE_RECIPES
        if not re.search(
            rf"(?m)^{re.escape(name)}(?!\s*:=)(?::|\s+[^\n]*:(?:\s*(?:#.*)?)?$)",
            just_txt,
        )
    ]
    recipes_ok = len(missing_recipes) == 0

    try:
        _parse_orca_yaml(repo_root)
    except (ValueError, OSError) as exc:
        orca_yaml_ok = False
        errors.append(f"orca_worktree_setup_invalid:{exc}")
    else:
        orca_yaml_ok = True

    normal_speed_ok = codex_normal_speed_default(codex_cfg)
    missing_core_skills = [
        skill
        for skill in REQUIRED_CORE_SKILLS
        if not (repo_root / ".claude" / "skills" / skill / "SKILL.md").is_file()
    ]
    core_skills_ok = len(missing_core_skills) == 0

    gov_lifecycle_ok = (
        ruleset_ok and recipes_ok and orca_yaml_ok and normal_speed_ok and core_skills_ok
    )
    checks["github_governance_and_cli_lifecycle"] = {
        "ok": gov_lifecycle_ok,
        "ruleset_ok": ruleset_ok,
        "ruleset_errors": ruleset_errors,
        "recipes_ok": recipes_ok,
        "missing_recipes": missing_recipes,
        "orca_yaml_ok": orca_yaml_ok,
        "codex_normal_speed_ok": normal_speed_ok,
        "core_skills_ok": core_skills_ok,
        "missing_core_skills": missing_core_skills,
    }
    if not gov_lifecycle_ok:
        errors.append(
            f"github_governance_or_cli_lifecycle_failed:"
            f"ruleset={ruleset_errors},missing_recipes={missing_recipes},orca_yaml={orca_yaml_ok},"
            f"codex_normal_speed={normal_speed_ok},missing_core_skills={missing_core_skills}"
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "checks": checks,
    }


def probe_omniroute_health(base_url: str | None = None) -> dict[str, Any]:
    """OmniRoute v3.8.54 src/app/api/health/route.ts defines unauthenticated liveness."""
    if base_url is None:
        base_url = os.environ.get("OMNIROUTE_BASE_URL", "").strip() or DEFAULT_OMNIROUTE_BASE_URL
    origin, error = _validate_loopback_base_url(base_url)
    if origin is None:
        return {"base_url": "<refused>", "error": error, "reachable": None, "healthy": False}

    # Share transport limits with failover, never its Bifrost catalog or provider policy.
    started = time.monotonic()
    status, body, failure = _fetch_loopback_response(
        f"{origin}/api/health", normalized_origin=origin, timeout_s=3.0, started=started
    )
    if failure is not None:
        error = failure["error"]
    elif status != 200:
        error = "unexpected_http_status"
    else:
        try:
            payload = json.loads(body.decode("utf-8"), parse_constant=_reject_non_finite_json)
        except (ValueError, RecursionError):
            error = "invalid_health_json"
        else:
            if not isinstance(payload, dict) or payload.get("status") != "ok":
                error = "health_status_not_ok"
    return {
        "base_url": origin,
        "availability_scope": "router_liveness",
        "http_status": status or None,
        "reachable": failure["reachable"] if failure else True,
        "healthy": error is None,
        "latency_ms": round((time.monotonic() - started) * 1000, 2),
        "error": error,
    }


def _valid_invocation_id(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{32}", value)) and value != "0" * 32
    )


def invocation_id() -> str:
    """Use the unit cycle ID. Standalone invocations get independent UUIDs."""
    value = os.environ.get("INVOCATION_ID", "")
    if _valid_invocation_id(value):
        return value
    return uuid.uuid4().hex


def run_convergence_audit(
    *,
    repo_root: Path = REPO_ROOT,
    offline: bool = False,
    omniroute_base_url: str | None = None,
    output_path: Path | None = None,
    proc_net_paths: Sequence[Path] = DEFAULT_PROC_NET_PATHS,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full multi-runtime convergence audit and optionally write atomic JSON manifest."""
    repo_audit = run_repo_parity_audit(repo_root, proc_net_paths=proc_net_paths)
    repo_ok = bool(repo_audit["ok"])
    host_probes: dict[str, Any]
    host_ok: bool | None
    host_errors: list[str]
    if offline:
        host_probes = {
            "mode": "offline",
            "orca": {"skipped": True},
            "omniroute": {"skipped": True},
            "xerj_parity": {"skipped": True},
            "pi_project_trust": {"skipped": True},
            "omp_mcp_portability": {"skipped": True},
            "agy_cli_parity": {"skipped": True},
            "runtimes": {},
            "lifecycle_clis": {},
            "user_scope_harnesses": {"skipped": True},
            "drift_items": [],
        }
        host_ok = None
        host_errors = []
    else:
        xerj_parity = probe_xerj_version_parity(repo_root)
        pi_trust = probe_pi_project_trust(repo_root)
        omp_mcp = probe_omp_mcp_portability()
        agy_cli_parity = probe_agy_cli_parity(home_dir=home_dir, repo_root=repo_root)
        drift_items: list[str] = []
        if xerj_parity.get("drift"):
            drift_items.append(str(xerj_parity["drift"]))
        if pi_trust.get("drift"):
            drift_items.append(str(pi_trust["drift"]))
        if omp_mcp.get("drift"):
            drift_items.append(str(omp_mcp["drift"]))
        if agy_cli_parity.get("drift"):
            drift_items.append(str(agy_cli_parity["drift"]))
        host_probes = {
            "mode": "live",
            "orca": _probe_orca_runtime(),
            "omniroute": probe_omniroute_health(omniroute_base_url),
            "xerj_parity": xerj_parity,
            "pi_project_trust": pi_trust,
            "omp_mcp_portability": omp_mcp,
            "agy_cli_parity": agy_cli_parity,
            "runtimes": {
                name: _probe_cli_version(name)
                for name in ("claude", "codex", "pi", "omp", "opencode", "gemini", "agy", "xerj")
            },
            "lifecycle_clis": {name: _probe_cli_version(name) for name in LIFECYCLE_SECURITY_CLIS},
            "user_scope_harnesses": _probe_user_scope_harnesses(repo_root=repo_root),
            "drift_items": drift_items,
        }
        host_errors = [f"host_drift:{item}" for item in drift_items]
        host_ok = len(host_errors) == 0

    repo_errors = list(repo_audit["errors"])
    combined_errors = [*repo_errors, *host_errors]
    overall_ok = repo_ok if offline else (repo_ok and bool(host_ok))
    report: dict[str, Any] = {
        "invocation_id": invocation_id(),
        "verdict": "PASS" if overall_ok else "FAIL",
        "exit_code": int(not overall_ok),
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "repo_root": str(repo_root),
        "offline": offline,
        "repo_ok": repo_ok,
        "host_ok": host_ok,
        "ok": overall_ok,
        "open_gaps_count": len(combined_errors),
        "repo_errors": repo_errors,
        "host_errors": host_errors,
        "errors": combined_errors,
        "checks": repo_audit["checks"],
        "host_probes": host_probes,
    }
    if output_path is not None:
        _atomic_write_json(output_path, report)
    return report


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


_STDOUT_CHECK_NAMES: tuple[str, ...] = (
    "live_ports_zero",
    "risk_kernel_sha256",
    "ssot_and_byte_budget",
    "mcp_parity_6x6",
    "worker_and_egress_parity",
    "generated_runtime_copies",
    "cross_runtime_surfaces",
    "github_governance_and_cli_lifecycle",
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _summary_source(report: Mapping[str, Any]) -> tuple[str, str | None]:
    """Only expose the audit's admitted ID and canonical UTC timestamp together."""
    run_id, stamp = report.get("invocation_id"), report.get("generated_at_utc")
    if _valid_invocation_id(run_id) and isinstance(stamp, str):
        try:
            parsed = datetime.fromisoformat(stamp)
        except ValueError:
            return "unbound", None
        if parsed.tzinfo == UTC and parsed.isoformat() == stamp:
            return run_id, stamp
    return "unbound", None


def _router_summary(
    omni: Mapping[str, Any], *, offline: bool
) -> dict[str, str | int | bool | None]:
    """Allowlist destination and observation, including pre-liveness catalog records."""
    target, scope, result = "none", "none", "skipped"
    reachable = None
    http_status = transport_error = None
    if not offline and not omni.get("skipped"):
        origin, _ = _validate_loopback_base_url(omni.get("base_url"))
        if origin is None:
            target = result = "refused"
        else:
            parsed = urlsplit(origin)
            host = {"127.0.0.1": "ipv4_loopback", "::1": "ipv6_loopback", "localhost": "localhost"}
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            target = f"{parsed.scheme}_{host[parsed.hostname or '']}:{port}"
            reachable = omni.get("reachable") is True
            status = omni.get("http_status")
            if isinstance(status, int) and 100 <= status <= 599:
                http_status = status
            error = omni.get("error")
            if error in (
                "request_timeout",
                "connection_failed",
                "body_timeout",
                "body_read_failed",
                "incomplete_read",
            ):
                transport_error = error
            healthy = omni.get("healthy") is True
            if omni.get("availability_scope") == "router_liveness":
                scope = "router_liveness"
                result = "ok" if healthy else "unhealthy"
            elif omni.get("availability_scope") == "catalog_only":
                scope = "catalog_only"
                result = "eligible" if healthy else "ineligible"
                if omni.get("error"):
                    result = "error"
            else:
                result = "unknown"
            if not reachable:
                result = "unreachable"
    return {
        "omniroute_target": target,
        "omniroute_scope": scope,
        "omniroute_result": result,
        "omniroute_reachable": reachable,
        "omniroute_http_status": http_status,
        "omniroute_transport_error": transport_error,
    }


def _build_cli_json_summary(report: Mapping[str, Any], *, offline: bool) -> dict[str, Any]:
    """Build a strictly non-sensitive scalar/boolean CLI stdout summary from `report`."""
    raw_checks = _as_mapping(report.get("checks"))
    checks_summary: dict[str, dict[str, bool]] = {}
    for name in _STDOUT_CHECK_NAMES:
        entry = raw_checks.get(name)
        if isinstance(entry, Mapping):
            checks_summary[name] = {"ok": bool(entry.get("ok"))}
    raw_hosts = _as_mapping(report.get("host_probes"))
    omni = _as_mapping(raw_hosts.get("omniroute"))
    xerj = _as_mapping(raw_hosts.get("xerj_parity"))
    pi_trust = _as_mapping(raw_hosts.get("pi_project_trust"))
    omp_mcp = _as_mapping(raw_hosts.get("omp_mcp_portability"))
    agy_parity = _as_mapping(raw_hosts.get("agy_cli_parity"))
    drift_items = raw_hosts.get("drift_items")
    drift_count = (
        len(drift_items)
        if isinstance(drift_items, Sequence) and not isinstance(drift_items, str)
        else 0
    )
    errors_list = report.get("errors")
    errors_count = (
        len(errors_list)
        if isinstance(errors_list, Sequence) and not isinstance(errors_list, str)
        else 0
    )
    run_id, stamp = _summary_source(report)
    return {
        "schema_version": SCHEMA_VERSION,
        "invocation_id": run_id,
        "generated_at_utc": stamp,
        "offline": bool(offline),
        "repo_ok": bool(report.get("repo_ok", report.get("ok"))),
        "host_ok": None if offline else bool(report.get("host_ok")),
        "ok": bool(report.get("ok")),
        "open_gaps_count": errors_count,
        "checks": checks_summary,
        "host_probes": {
            "mode": "offline" if offline else "live",
            "drift_count": drift_count,
            **_router_summary(omni, offline=offline),
            "xerj_parity_ok": bool(xerj.get("parity_ok")) if not offline else None,
            "pi_parity_ok": bool(pi_trust.get("parity_ok")) if not offline else None,
            "omp_parity_ok": bool(omp_mcp.get("parity_ok")) if not offline else None,
            "agy_parity_ok": bool(agy_parity.get("parity_ok")) if not offline else None,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for tracked multi-runtime convergence verification."""
    parser = argparse.ArgumentParser(
        description="Deterministic multi-runtime parity, egress, drift & OmniRoute audit."
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO_ROOT),
        help="Repository root to verify (default: current repository)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live CLI/Orca/OmniRoute host probes (deterministic repo-only audit)",
    )
    parser.add_argument(
        "--omniroute-url",
        help=(
            "Loopback OmniRoute liveness base URL (GET /api/health, HTTP 200 and status ok). "
            f"Defaults to OMNIROUTE_BASE_URL or {DEFAULT_OMNIROUTE_BASE_URL}"
        ),
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="JSON manifest output path (pass empty string to skip writing)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a redacted JSON summary to stdout",
    )
    parser.add_argument(
        "--drain-preflight",
        default="",
        help="Run read-only Git open-handle drain preflight on the given repo/worktree path",
    )
    parser.add_argument(
        "--drain-proc-root",
        default="/proc",
        help="Procfs root for --drain-preflight (default: /proc)",
    )
    parser.add_argument(
        "--verify-narrow-mise-trust",
        default="",
        help="Verify that an existing canonical path satisfies narrow mise trust guardrails (RO)",
    )
    parser.add_argument(
        "--verify-operational-data-root",
        default="",
        help="Verify that an active operational data root resolves to native ext4 (never 9p/drvfs)",
    )
    parser.add_argument(
        "--prepare-r4-mirror-rsync",
        nargs=2,
        metavar=("SRC", "DST"),
        default=None,
        help="Validate and emit read-only Item 495 R4 ext4->9p rsync argv (never executes)",
    )
    parser.add_argument(
        "--mirror-public",
        action="store_true",
        help="Use additive public R4 rsync flags (without --delete) for --prepare-r4-mirror-rsync",
    )
    parser.add_argument(
        "--mountinfo-path",
        default="",
        help="Override /proc/self/mountinfo path for offline filesystem validation",
    )
    args = parser.parse_args(argv)

    eff_mountinfo = Path(
        args.mountinfo_path
        or os.environ.get("TIER0_MOUNTINFO_PATH", "").strip()
        or "/proc/self/mountinfo"
    )

    if args.drain_preflight:
        from tier0_sota.live.workflow_manifest import inspect_git_open_handles_readonly

        drain_report = inspect_git_open_handles_readonly(
            args.drain_preflight, proc_root=Path(args.drain_proc_root)
        )
        print(json.dumps(drain_report, indent=2, sort_keys=True))
        return 0 if drain_report["drain_safe"] else 1

    if args.verify_narrow_mise_trust:
        from tier0_sota.live.workflow_manifest import (
            validate_narrow_mise_trust_path,
            verify_risk_kernel_sha256,
        )

        risk_sha = verify_risk_kernel_sha256()
        ok, reason = validate_narrow_mise_trust_path(
            args.verify_narrow_mise_trust,
            require_exists=True,
        )
        print(
            json.dumps(
                {
                    "ok": ok,
                    "reason": reason,
                    "target": args.verify_narrow_mise_trust,
                    "require_exists": True,
                    "risk_kernel_sha256": risk_sha,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if ok else 1

    if args.verify_operational_data_root:
        from tier0_sota.live.workflow_manifest import (
            validate_operational_data_root_filesystem,
            verify_risk_kernel_sha256,
        )

        risk_sha = verify_risk_kernel_sha256()
        fs_report = validate_operational_data_root_filesystem(
            args.verify_operational_data_root,
            mountinfo_path=eff_mountinfo,
        )
        fs_report["risk_kernel_sha256"] = risk_sha
        print(json.dumps(fs_report, indent=2, sort_keys=True))
        return 0 if fs_report["ok"] else 1

    if args.prepare_r4_mirror_rsync is not None:
        from tier0_sota.live.workflow_manifest import (
            build_ext4_to_9p_rsync_args,
            validate_ext4_to_9p_rsync_flags,
            verify_risk_kernel_sha256,
        )

        risk_sha = verify_risk_kernel_sha256()
        src_arg, dst_arg = args.prepare_r4_mirror_rsync
        mirrored = not args.mirror_public
        try:
            argv_out = build_ext4_to_9p_rsync_args(
                src_arg,
                dst_arg,
                mirrored=mirrored,
                verify_filesystems=True,
                mountinfo_path=eff_mountinfo,
            )
            flags_ok, flag_errors = validate_ext4_to_9p_rsync_flags(
                argv_out[1 : argv_out.index("--")],
                mirrored=mirrored,
            )
            payload = {
                "ok": flags_ok,
                "read_only": True,
                "executed": False,
                "mirrored": mirrored,
                "argv": argv_out,
                "flag_errors": flag_errors,
                "risk_kernel_sha256": risk_sha,
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0 if flags_ok else 1
        except ValueError as exc:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "read_only": True,
                        "executed": False,
                        "error": str(exc),
                        "risk_kernel_sha256": risk_sha,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 1

    out_path = Path(args.output) if args.output else None
    report = run_convergence_audit(
        repo_root=Path(args.repo_root),
        offline=args.offline,
        omniroute_base_url=args.omniroute_url,
        output_path=out_path,
    )

    summary = _build_cli_json_summary(report, offline=args.offline)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        status_tag = "OK" if report["ok"] else "FAIL"
        agents_bytes = report["checks"]["ssot_and_byte_budget"]["agents_md_bytes"]
        mcp_count = report["checks"]["mcp_parity_6x6"].get("parity_count", "0/6")
        hosts = summary["host_probes"]
        print(
            f"MULTI_RUNTIME_CONVERGENCE_{status_tag}=1 "
            f"open_gaps={report['open_gaps_count']} "
            f"host_drift={hosts['drift_count']} "
            f"agents_md_bytes={agents_bytes}/{AGENTS_MD_MAX_BYTES} "
            f"mcp_parity={mcp_count} "
            f"invocation_id={summary['invocation_id']} "
            f"generated_at_utc={summary['generated_at_utc']} "
            f"omniroute=(target={hosts['omniroute_target']} "
            f"scope={hosts['omniroute_scope']} result={hosts['omniroute_result']}) "
            f"omniroute_http_status={hosts['omniroute_http_status']} "
            f"omniroute_transport_error={hosts['omniroute_transport_error']}"
        )
        if report["errors"]:
            for err in report["errors"]:
                print(f"  - {err}", file=sys.stderr)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
