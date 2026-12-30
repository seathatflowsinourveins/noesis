#!/usr/bin/env python3
"""Programmatic SSOT synchronizer for ARCHITECTURE_MANIFEST.json (--write / --check)."""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import difflib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, NamedTuple
from urllib.parse import unquote, urlsplit

import yaml
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "ARCHITECTURE_MANIFEST.json"
LLM_HARNESS_MANIFEST_PATH = REPO_ROOT / "LLM_HARNESS_MANIFEST.json"
PHILOSOPHY_MANIFEST_PATH = REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json"
UPSTREAM_MAP_PATH = REPO_ROOT / "upstream-map.toml"
SKILLS_LOCK_PATH = REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json"
RISK_REL_PATH = "src/tier0_sota/risk.py"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

HOSTED_PORTALS: list[dict[str, str]] = [
    {"name": "xerj", "url": "http://127.0.0.1:19200/"},
    {"name": "zensical", "url": "http://127.0.0.1:18010/"},
    {"name": "mlflow", "url": "http://127.0.0.1:15000/"},
    {"name": "dagster", "url": "http://127.0.0.1:13000/"},
    {"name": "optuna-dashboard", "url": "http://127.0.0.1:18080/"},
    {"name": "inspect-view", "url": "http://127.0.0.1:17575/"},
    {"name": "prometheus", "url": "http://127.0.0.1:19090/"},
    {"name": "grafana", "url": "http://127.0.0.1:13001/"},
    {"name": "otel-telemetry", "url": "http://127.0.0.1:9464/metrics"},
    {"name": "tearsheets", "url": "http://127.0.0.1:18793/"},
    {"name": "finos-workspace", "url": "http://127.0.0.1:11420/"},
    {"name": "finos-api", "url": "http://127.0.0.1:8000/health"},
    {"name": "openbb-backend", "url": "http://127.0.0.1:16900/"},
]

COMPANION_PORTALS: list[dict[str, str]] = [
    {"name": "duckdb-ui", "url": "http://127.0.0.1:4213/"},
    {"name": "otel-health", "url": "http://127.0.0.1:13133/"},
]

EXTENDED_PORTALS: list[dict[str, str]] = [
    {"name": "alertmanager", "url": "http://127.0.0.1:19093/-/healthy", "profile": "alerting"},
    {
        "name": "allure-test-reports",
        "url": "http://127.0.0.1:18793/test-reports/allure/",
        "served_by": "tearsheets",
    },
    {
        "name": "omniroute",
        "url": "http://127.0.0.1:20128/api/health",
        "role": "local-automation-router",
    },
]

LAYER_ARTIFACT_CANDIDATES: dict[str, list[str]] = {
    "L0": [
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "mise.toml",
        "mise.lock",
        "justfile",
        "fnox.toml",
        "scripts/bootstrap_env.ps1",
        "scripts/bootstrap_env.sh",
        "scripts/archive_worktree_env.sh",
        "scripts/preflight_resume.ps1",
        "scripts/preflight_resume.sh",
        "scripts/grand_reset/00_clean_disk_z_and_agy_reset.ps1",
        "scripts/grand_reset/01_disk_z_and_wsl_setup.ps1",
        "scripts/grand_reset/01_wsl_bootstrap.sh",
        "scripts/grand_reset/clean_legacy_hooks.sh",
        "scripts/remote/setup_noesis_wsl_remote_host.sh",
        "scripts/remote/setup_noesis_windows_tailscale_serve.ps1",
        "scripts/remote/noesis_remote_doctor.sh",
    ],
    "L1": [
        "src/tier0_sota/catalysts.py",
        "src/tier0_sota/catalyst_feeds.py",
        "src/tier0_sota/discovery.py",
        "src/tier0_sota/live/paper_farm.py",
        "src/tier0_sota/live/performance.py",
    ],
    "L2": [
        "src/tier0_sota/discovery.py",
        "scripts/build_persymbol_mtf_playback_manifest.py",
    ],
    "L3": [
        "src/tier0_sota/engine.py",
        "src/tier0_sota/risk.py",
        "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine",
    ],
    "L4": [
        "src/tier0_sota/conviction.py",
        "src/tier0_sota/live/scanner.py",
        "src/tier0_sota/live/paper_farm.py",
        "src/tier0_sota/live/workflow_manifest.py",
        "scripts/generate_1000rpm_lossless_manifest.py",
        "scripts/run_live_paper_farm.ps1",
        "scripts/grand_reset/03_hosted_stack_tv_paper.ps1",
        "src/tier0_sota/tv/bridge.py",
        "src/tier0_sota/tv/tickets.py",
        "src/tier0_sota/tv/schema_v1.json",
        "scripts/tv_console.ps1",
        "scripts/tv_console.sh",
    ],
    "L5": ["src/tier0_sota/research.py"],
    "L6": [
        "src/tier0_sota/definitions.py",
        "src/tier0_sota/research.py",
        "src/tier0_sota/live/performance.py",
        "zensical.toml",
        "docs/index.md",
        "docs/AGENT_HARNESS_RUNBOOK.md",
        "docs/adr/CATALOG.md",
        "docs/CLEAN_ECOSYSTEM_MANIFEST.md",
        "docs/COMPOUNDING_SELF_REFLECTION_LOOP.md",
        "docs/ARCHITECTURE_LAYER_MANIFEST.md",
        "docs/GRAND_RESET_DISK_Z_WSL_RUNBOOK.md",
        "docs/POST_RESTART_RESUME_PLAYBOOK.md",
        "docs/TV_AUTOMATION_PLAYBOOK.md",
        "docs/catalyst_schedule.md",
        "docker/compose.sota.yml",
        "docker/otel-collector-config.yaml",
        "docker/prometheus.yml",
        "docker/prometheus_rules.yml",
        "docker/alertmanager.yml",
        "docker/dagster.yaml",
        "docker/workspace.yaml",
        "docker/grafana/dashboards/tier0-workstation-telemetry.json",
        "docker/grafana/dashboards/tier0-order-presets-momentum.json",
        "docker/grafana/dashboards/tier0_catalyst_intelligence.json",
    ],
    "L7": [
        ".github/workflows/ci.yml",
        ".github/workflows/security.yml",
        ".github/workflows/docs.yml",
        ".github/workflows/release.yml",
        ".github/workflows/compounding-sota-audit.yml",
        ".github/workflows/dependabot-auto-merge.yml",
        ".github/workflows/dependency-review.yml",
        ".github/workflows/pr-auto-update.yml",
        ".github/dependabot.yml",
        ".github/CODEOWNERS",
        ".github/pull_request_template.md",
        "justfile",
        "sgconfig.yml",
        "rules/zero_self_invention.yml",
        ".gitleaks.toml",
        ".pre-commit-config.yaml",
        "evals/formal_risk_z3.py",
        "evals/symbolic_risk_crosshair.py",
        "scripts/sync_manifest.py",
        "scripts/check.ps1",
        "scripts/check.sh",
        "scripts/grand_reset/verify_grand_reset.ps1",
        "tests/test_core_engine.py",
        "tests/test_live_automation.py",
        "tests/test_tv_automation.py",
        "tests/test_mcp_server.py",
        "tests/test_architecture_manifest.py",
        "tests/test_grand_reset_kit.py",
        "tests/test_formal_and_evals.py",
        "tests/test_starred_frontier_landscape.py",
        "tests/test_stage4_drills.py",
        "tests/test_conviction_leverage.py",
        "tests/test_conviction_wave_d_bridge.py",
        "tests/test_margin_pyramid_convergence.py",
        "tests/test_mtf_volume_auto_leverage.py",
        "tests/test_adr0040_real_order_e2e.py",
        "tests/test_catalyst_contracts.py",
        "tests/test_catalyst_schedule.py",
        "tests/test_catalyst_multi_model_rag.py",
        "tests/test_catalyst_auto_leverage_coordination.py",
        "tests/test_catalyst_dashboard_contracts.py",
        "scripts/run_compounding_reflection.py",
        "scripts/run_stage4_drills.py",
        "scripts/run_adr0040_real_order_e2e.py",
    ],
    "L8": [
        "evals/__init__.py",
        "evals/dspy_self_reflect.py",
        "evals/tier0_inspect_eval.py",
        "evals/catalyst_research_eval.py",
        "src/tier0_sota/catalyst_research.py",
        "pyproject.toml",
        "upstream-map.toml",
        "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
    ],
    "L9": [
        "src/tier0_sota/catalyst_research.py",
        "AGENTS.md",
        "CLAUDE.md",
        "REVIEW.md",
        "LLM_HARNESS_MANIFEST.json",
        "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
        "orca.yaml",
        "UPSTREAM_SKILLS_LOCK.json",
        ".mcp.json",
        ".claude/settings.json",
        ".claude/agents/code-intel-redteam.md",
        ".claude/agents/memory-rag-evolution.md",
        ".claude/agents/observability-operator.md",
        ".claude/agents/paper-farm-operator.md",
        ".claude/agents/paper-gatekeeper.md",
        ".claude/agents/pit-data-engineer.md",
        ".claude/agents/quant-falsifier.md",
        ".claude/agents/tier0-grand-central.md",
        ".claude/agents/tv-pine-specialist.md",
        ".claude/commands/grand-reset-verify.md",
        ".claude/commands/lane-sim.md",
        ".claude/commands/lane-paper.md",
        ".claude/commands/lane-tv.md",
        ".claude/commands/lane-live.md",
        ".claude/mcp-lanes/sim.mcp.json",
        ".claude/mcp-lanes/paper.mcp.json",
        ".claude/mcp-lanes/tv.mcp.json",
        ".claude/mcp-lanes/gate.mcp.json",
        ".claude/mcp-lanes/research-plugins.mcp.json",
        ".codex/config.toml",
        ".gemini/settings.json",
        ".pi/mcp.json",
        "opencode.json",
        ".opencode/commands/verify-tier0.md",
        "scripts/nautilus_mcp_server.py",
        "scripts/orca_account_failover.py",
        "scripts/run_multi_runtime_convergence.py",
        "scripts/build_sota_tracking_manifest.py",
        "docker/systemd/tier0-multi-runtime-convergence.service",
        "docker/systemd/tier0-multi-runtime-convergence.timer",
        "scripts/grand_reset/02_runtimes_agy_orca_setup.ps1",
        ".agents/skills.json",
    ],
    "L10": [
        "src/tier0_sota/live/performance.py",
        "src/tier0_sota/tv/bridge.py",
        "docker/compose.sota.yml",
    ],
}

ENTRYPOINT_CANDIDATES: dict[str, str] = {
    "justfile": "justfile",
    "mise_toml": "mise.toml",
    "fnox_toml": "fnox.toml",
    "sync_manifest": "scripts/sync_manifest.py",
    "philosophy_manifest": "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
    "llm_harness_manifest": "LLM_HARNESS_MANIFEST.json",
    "bootstrap_ps1": "scripts/bootstrap_env.ps1",
    "bootstrap_sh": "scripts/bootstrap_env.sh",
    "archive_worktree_env_sh": "scripts/archive_worktree_env.sh",
    "check_ps1": "scripts/check.ps1",
    "check_sh": "scripts/check.sh",
    "ci_workflow": ".github/workflows/ci.yml",
    "security_workflow": ".github/workflows/security.yml",
    "docs_workflow": ".github/workflows/docs.yml",
    "release_workflow": ".github/workflows/release.yml",
    "ecosystem_setup": "scripts/setup_clean_ecosystem.ps1",
    "lane_launcher": "scripts/launch_clean_lanes.ps1",
    "paper_farm": "scripts/run_live_paper_farm.ps1",
    "tv_console": "scripts/tv_console.ps1",
    "tv_console_sh": "scripts/tv_console.sh",
    "mcp_server": "scripts/nautilus_mcp_server.py",
    "generate_1000rpm_lossless_manifest": "scripts/generate_1000rpm_lossless_manifest.py",
    "orca_account_failover": "scripts/orca_account_failover.py",
    "multi_runtime_convergence": "scripts/run_multi_runtime_convergence.py",
    "sota_tracking_manifest": "scripts/build_sota_tracking_manifest.py",
    "compounding_sota_audit_workflow": ".github/workflows/compounding-sota-audit.yml",
    "pr_auto_update_workflow": ".github/workflows/pr-auto-update.yml",
    "formal_risk_z3": "evals/formal_risk_z3.py",
    "symbolic_risk_crosshair": "evals/symbolic_risk_crosshair.py",
    "stage4_drills": "scripts/run_stage4_drills.py",
    "adr0040_real_order_e2e": "scripts/run_adr0040_real_order_e2e.py",
    "build_persymbol_mtf_playback_manifest": "scripts/build_persymbol_mtf_playback_manifest.py",
    "inspect_safety_eval": "evals/tier0_inspect_eval.py",
    "grand_reset_00": "scripts/grand_reset/00_clean_disk_z_and_agy_reset.ps1",
    "grand_reset_01": "scripts/grand_reset/01_disk_z_and_wsl_setup.ps1",
    "grand_reset_01_wsl": "scripts/grand_reset/01_wsl_bootstrap.sh",
    "grand_reset_clean_legacy_hooks": "scripts/grand_reset/clean_legacy_hooks.sh",
    "grand_reset_02": "scripts/grand_reset/02_runtimes_agy_orca_setup.ps1",
    "grand_reset_03": "scripts/grand_reset/03_hosted_stack_tv_paper.ps1",
    "grand_reset_verify": "scripts/grand_reset/verify_grand_reset.ps1",
    "remote_wsl_setup": "scripts/remote/setup_noesis_wsl_remote_host.sh",
    "remote_windows_tailscale_serve": "scripts/remote/setup_noesis_windows_tailscale_serve.ps1",
    "remote_doctor": "scripts/remote/noesis_remote_doctor.sh",
    "preflight_resume_ps1": "scripts/preflight_resume.ps1",
    "preflight_resume_sh": "scripts/preflight_resume.sh",
    "post_restart_resume_playbook": "docs/POST_RESTART_RESUME_PLAYBOOK.md",
    "compounding_reflection": "scripts/run_compounding_reflection.py",
    "compounding_reflection_doc": "docs/COMPOUNDING_SELF_REFLECTION_LOOP.md",
    "dspy_self_reflect": "evals/dspy_self_reflect.py",
    "catalyst_research_eval": "evals/catalyst_research_eval.py",
}

_UPSTREAM_QUALITY_EVAL_REPOS = frozenset(
    {
        "cloudflare/security-audit-skill",
        "NVIDIA/SkillEvaluator",
        "obra/superpowers",
    }
)


_PRUNED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        ".omc",
        ".omx",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".hypothesis",
        ".cache",
        "site",
        "test-results",
    }
)

REQUIRED_MADR_SECTIONS: tuple[str, ...] = (
    "## Context and Problem Statement",
    "## Decision Drivers",
    "## Considered Options",
    "## Decision Outcome",
    "### Confirmation",
    "## Consequences",
    "## Pros and Cons of the Options",
    "## More Information",
)

_ALLOWED_LANES = frozenset({"sim-backtest", "paper", "half-auto-tv", "live"})
_LAYER_ID_RE = re.compile(r"^L(?:[0-9]|1[0-5])$")
_ADR_ID_RE = re.compile(r"^ADR-\d{4}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ADR_BANNED_IMPORT_RE = re.compile(
    r"(?m)^\s*(?:import|from)\s+(?:yfinance|backtrader|vectorbt|talib|mlfinlab)\b"
)
_ADR_LIVE_ENABLE_RE = re.compile(r"live_execution_enabled\s*[:=]\s*(?:true|True|1)\b")
_ADR_LINK_RE = re.compile(r"\[(ADR-\d{4})\]\(\1\.md\)")
_HISTORICAL_LINE_RE = re.compile(
    r"(?i)\b(?:supersed(?:ed|es|ing)|historical|replaced|former(?:ly)?|prior|retir(?:ed|ing)|"
    r"topology|example|legacy|was\s+superseded)\b|\(Superseded\)"
)
_CLI_PATH_TOKEN_RE = re.compile(
    r"(?:scripts|evals|tests|rules|docker|docs|\.github)/[A-Za-z0-9_./-]+"
)


def _to_kebab(field_name: str) -> str:
    return field_name.replace("_", "-")


_GITHUB_HOSTS = frozenset(
    {
        "github.com",
        "www.github.com",
        "ssh.github.com",
        "codeload.github.com",
        "api.github.com",
        "raw.githubusercontent.com",
    }
)
_PYPI_PROJECT_HOSTS = frozenset({"pypi.org", "www.pypi.org", "pypi.python.org", "test.pypi.org"})
# A remote's host is `localhost` or has a dot. That keeps `name@file:/path` and `name@https://...`
# out: they are direct references, not SSH remotes.
_SCP_REMOTE_RE = re.compile(r"^[a-z0-9._-]+@(?:localhost|[a-z0-9.-]+\.[a-z0-9-]+):(?!//)")
_DIRECT_REF_RE = re.compile(r"^([a-z0-9][a-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*@\s*(\S+)")
_TRAILING_NOTE_RE = re.compile(r"\s+\([^)]*\)\s*$")
_DIST_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


def _brackets_balanced(item: str) -> bool:
    """Check that every `]` closes an earlier `[` and that no `[` stays open."""
    depth = 0
    for char in item:
        depth += (char == "[") - (char == "]")
        if depth < 0:
            return False
    return depth == 0


def _parse_requirement(raw: str, *, strip_note: bool = False) -> Requirement | None:
    """Parse a PEP 508 requirement, or return None if the text is not one.

    `strip_note` reads an upstream entry. It skips an SSH remote, because `git@host:path` would
    parse as `name@url`. Text that does not parse as written is retried without its trailing
    ` (note)` and Markdown emphasis. The order matters: a parenthesized marker looks like a note.
    """
    text = raw.strip()
    if strip_note and _SCP_REMOTE_RE.match(text.lower()):
        return None
    try:
        return Requirement(text)
    except InvalidRequirement:
        if not strip_note:
            return None
    cleaned = _TRAILING_NOTE_RE.sub("", text).strip("*_`")
    return None if _SCP_REMOTE_RE.match(cleaned.lower()) else _parse_requirement(cleaned)


def _upstream_ref(raw: str) -> str:
    """Drop quotes, emphasis and trailing notes: `Owner/Repo==1 (note)` becomes `owner/repo==1`."""
    parts = raw.strip().lower().split(None, 1)
    return parts[0].strip("()[]`\"'*_") if parts else ""


def _match_direct_ref(raw: str) -> tuple[str, str] | None:
    """Split a direct reference (`name[extra] @ url`) into its PEP 503 name and its target."""
    req = _parse_requirement(raw.lower(), strip_note=True)
    if req is not None and req.url:
        return canonicalize_name(req.name), req.url
    # PEP 508 rejects a quoted entry and `name @ url; marker`, but the firewall still reads them.
    text = _TRAILING_NOTE_RE.sub("", raw.strip().lower()).strip("()[]`\"'*_")
    match = None if _SCP_REMOTE_RE.match(text) else _DIRECT_REF_RE.match(text)
    if match is None:
        return None
    target = match.group(2).split(";", 1)[0].strip("()[]`\"'*_")
    if "/" in target or target.startswith("git+") or _SCP_REMOTE_RE.match(target):
        return canonicalize_name(match.group(1)), target
    return None


def _expand_upstream_refs(raw: str) -> tuple[str, ...]:
    """Return each reference to check: both halves of a direct reference, else the single ref."""
    if pair := _match_direct_ref(raw):
        return pair
    req = _parse_requirement(raw, strip_note=True)
    if req is not None:
        name = canonicalize_name(req.name)
        return (name, req.url) if req.url else (name,)
    ref = _upstream_ref(raw)
    return (ref,) if ref else ()


def _decode_percent(value: str) -> str:
    """Undo percent-encoding, including text that was encoded up to three times."""
    for _ in range(3):
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded
    return value


def _decode_segments(path: str) -> list[str]:
    """Split a path into lower-case segments, undoing percent-encoding, `.` and `..`."""
    segments: list[str] = []
    for raw in path.split("/"):
        for segment in _decode_percent(raw).lower().split("/"):
            if segment == "..":
                segments = segments[:-1]
            elif segment not in {"", "."}:
                segments.append(segment)
    return segments


def _split_repo_ref(ref: str) -> tuple[str, str]:
    """Split a repo reference into host and path. A bare `owner/repo` is on GitHub.

    A malformed URL raises `ValueError`, so the validator rejects what it cannot read.
    """
    ref = ref.removeprefix("git+")
    bare = re.split(r"[?#]", ref, maxsplit=1)[0]  # A query may hold a URL of its own.
    if "://" in bare:
        parsed = urlsplit(ref)
        return _decode_percent(parsed.hostname or "").lower().rstrip("."), parsed.path.strip("/")
    if _SCP_REMOTE_RE.match(ref):
        user_at_host, path = bare.split(":", 1)
        return _decode_percent(user_at_host.split("@", 1)[1]).lower().rstrip("."), path.strip("/")
    if "/" in ref:
        path = bare.strip("/")
        first, _, rest = path.partition("/")
        host = _decode_percent(first.split(":", 1)[0]).lower().rstrip(".")
        if "." in host or ":" in first or host == "localhost":
            return host, rest
        return "github.com", path
    return "", ""


def _github_owner_repo(host: str, segments: list[str]) -> tuple[str, str] | None:
    """Return the owner and repo in a GitHub path, or None if it does not name a GitHub repo."""
    if host not in _GITHUB_HOSTS:
        return None
    if host == "api.github.com":
        if segments[:1] != ["repos"]:
            return None
        segments = segments[1:]
    return (segments[0], segments[1]) if len(segments) >= 2 else None


def _is_qualified_repo_ref(raw: str) -> bool:
    """Tell a repo reference (`Owner/Repo`, a URL or an SSH remote) from a bare package name.

    A direct reference is neither. `_expand_upstream_refs` splits it into its two halves.
    """
    if _match_direct_ref(raw):
        return False
    ref = _upstream_ref(raw)
    return (
        "/" in ref
        or ref.startswith(("git+", "http://", "https://", "ssh://"))
        or _SCP_REMOTE_RE.match(ref) is not None
    )


def _normalize_pkg_token(raw: str) -> str:
    """Reduce `Name[extra]==1.2 (note)`, `name @ url` or a repo reference to its PEP 503 name."""
    if pair := _match_direct_ref(raw):
        return canonicalize_name(pair[0])
    req = _parse_requirement(raw, strip_note=True)
    if req is not None:
        return canonicalize_name(req.name)
    if _is_qualified_repo_ref(raw):
        host, path = _split_repo_ref(_upstream_ref(raw))
        segments = _decode_segments(path)
        if owner_repo := _github_owner_repo(host, segments):
            repo_part = owner_repo[1]
        else:
            repo_part = segments[-1] if segments else ""
        name = re.split(r"[^a-z0-9._-]", repo_part, maxsplit=1)[0].removesuffix(".git")
    else:
        name = re.split(r"[<>=!~\[;@?#\s]", _upstream_ref(raw), maxsplit=1)[0]
    return canonicalize_name(name)


def _normalize_repo_slug(raw: str) -> str:
    """Reduce a GitHub URL, SSH remote or `Owner/Repo==1.2` to `owner/repo`, or "" if neither.

    A direct reference (`name @ url`) is reduced by its target.
    """
    if pair := _match_direct_ref(raw):
        return _normalize_repo_slug(pair[1])
    req = _parse_requirement(raw, strip_note=True)
    if req is not None and req.url:
        return _normalize_repo_slug(req.url)
    host, path = _split_repo_ref(_upstream_ref(raw))
    owner_repo = _github_owner_repo(host, _decode_segments(path))
    if owner_repo is None:
        return ""
    owner, repo_part = owner_repo
    repo = re.split(r"[^a-z0-9._-]", repo_part, maxsplit=1)[0].removesuffix(".git")
    return f"{owner}/{repo}" if owner and repo else ""


def _package_index_pkg(raw: str) -> str:
    """Return the PEP 503 name in a PyPI link (`pypi.org/project/Name/1.2`), or "" if none."""
    host, path = _split_repo_ref(_upstream_ref(raw))
    segments = _decode_segments(path)
    if (
        host in _PYPI_PROJECT_HOSTS
        and len(segments) >= 2
        and segments[0] in {"project", "simple", "pypi"}
    ):
        return re.sub(r"[-_.]+", "-", re.split(r"[^a-z0-9._-]", segments[1], maxsplit=1)[0])
    return ""


class AdrFitnessChecks(BaseModel):
    """Executable architectural fitness-function bindings declared in ADR frontmatter."""

    model_config = ConfigDict(extra="forbid", alias_generator=_to_kebab, populate_by_name=True)

    pytest: list[str] = Field(default_factory=list)
    ast_grep: list[str] = Field(default_factory=list)
    commands: list[str] = Field(default_factory=list)
    evals: list[str] = Field(default_factory=list)

    def total_count(self) -> int:
        return len(self.pytest) + len(self.ast_grep) + len(self.commands) + len(self.evals)


class AdrFrontmatter(BaseModel):
    """Canonical tier0.adr.v1 MADR 4.0 kebab-case YAML frontmatter contract."""

    model_config = ConfigDict(extra="forbid", alias_generator=_to_kebab, populate_by_name=True)

    schema_version: Literal["tier0.adr.v1"]
    id: str = Field(pattern=r"^ADR-\d{4}$")
    title: str = Field(min_length=3)
    status: Literal["proposed", "accepted", "deprecated", "rejected", "superseded"]
    date: dt.date
    last_verified: dt.date
    evidence_grade: Literal["E1", "E2", "E3", "E4"]
    decision_makers: list[str] = Field(min_length=1)
    consulted: list[str] = Field(default_factory=list)
    informed: list[str] = Field(default_factory=list)
    sole_source_of_truth: Literal["sota-upstream-convergence-per-core-trading-philosophy"]
    layers: list[str] = Field(min_length=1)
    lanes: list[str] = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    upstreams: list[str] = Field(default_factory=list)
    supersedes: list[str] = Field(default_factory=list)
    superseded_by: list[str] = Field(default_factory=list)
    related: list[str] = Field(default_factory=list)
    code_anchors: list[str] = Field(default_factory=list)
    fitness_checks: AdrFitnessChecks = Field(default_factory=AdrFitnessChecks)
    review_triggers: list[str] = Field(min_length=1)

    @field_validator("date", "last_verified", mode="before")
    @classmethod
    def _validate_iso_date(cls, value: Any) -> dt.date:
        if isinstance(value, dt.datetime):
            raise ValueError("Expected ISO YYYY-MM-DD date, not datetime")
        if isinstance(value, dt.date):
            return value
        if isinstance(value, str) and _ISO_DATE_RE.match(value.strip()):
            return dt.date.fromisoformat(value.strip())
        raise ValueError(f"Expected ISO YYYY-MM-DD date, got {value!r}")

    @field_validator("layers")
    @classmethod
    def _validate_layers(cls, items: list[str]) -> list[str]:
        invalid = [item for item in items if not _LAYER_ID_RE.match(item)]
        if invalid:
            raise ValueError(f"Invalid layer ID(s) outside L0..L15: {invalid}")
        return items

    @field_validator("lanes")
    @classmethod
    def _validate_lanes(cls, items: list[str]) -> list[str]:
        invalid = [item for item in items if item not in _ALLOWED_LANES]
        if invalid:
            raise ValueError(f"Invalid compounding lane(s): {invalid}")
        return items

    @field_validator("supersedes", "superseded_by", "related")
    @classmethod
    def _validate_adr_refs(cls, items: list[str]) -> list[str]:
        invalid = [item for item in items if not _ADR_ID_RE.match(item)]
        if invalid:
            raise ValueError(f"Invalid ADR reference ID(s): {invalid}")
        return items


def extract_adr_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    """Extract and parse leading YAML frontmatter (`---`) and body from an ADR Markdown file."""
    raw = path.read_text(encoding="utf-8")
    normalized = raw.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        raise ValueError(f"{path.name}: missing leading MADR 4.0 YAML frontmatter (`---`)")
    end_idx = normalized.find("\n---\n", 4)
    if end_idx == -1:
        if normalized.endswith("\n---"):
            end_idx = len(normalized) - 4
        else:
            raise ValueError(f"{path.name}: unterminated YAML frontmatter block")
    yaml_text = normalized[4:end_idx]
    body = normalized[end_idx + 5 :] if normalized[end_idx : end_idx + 5] == "\n---\n" else ""
    parsed = yaml.safe_load(yaml_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"{path.name}: YAML frontmatter must be a mapping")
    return parsed, body


class _BlockedUpstreams(NamedTuple):
    """Blocked repo slugs and package names, kept apart because the two can share a name."""

    slugs: set[str]
    packages: set[str]
    banned: frozenset[str] = frozenset()

    def blocks(self, upstream: str) -> bool:
        """Match repo refs by slug and PyPI links by name; banned names also match repo tails."""
        for ref in _expand_upstream_refs(upstream):
            name = _normalize_pkg_token(ref)
            if _is_qualified_repo_ref(ref):
                if (
                    _normalize_repo_slug(ref) in self.slugs
                    or name in self.banned
                    or ((index_pkg := _package_index_pkg(ref)) and index_pkg in self.packages)
                ):
                    return True
            elif name in self.packages:
                return True
        return False


def _validate_quality_firewall_entries(entries: Any, *, source: str) -> dict[str, frozenset[str]]:
    """Validate quality firewall entries (unique owner/repo slugs, bare distribution names)."""
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{source} needs a non-empty quality_maintenance_firewall")
    policy: dict[str, frozenset[str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Firewall entries must name their repo as `owner/repo`: {entry!r}")
        repo = entry.get("repo")
        slug = _normalize_repo_slug(repo) if isinstance(repo, str) else ""
        if not slug:
            raise ValueError(f"Firewall entries must name their repo as `owner/repo`: {entry!r}")
        if slug in policy:
            raise ValueError(f"Quality firewall entry {slug!r} is listed twice in {source}")
        names = entry.get("distributions")
        if not isinstance(names, list) or not all(
            isinstance(n, str) and _DIST_NAME_RE.fullmatch(n) for n in names
        ):
            raise ValueError(f"Quality firewall entry {repo!r} must list its `distributions`")
        policy[slug] = frozenset(canonicalize_name(n) for n in names)
    return policy


def _build_firewall_tokens(upstream_cfg: dict[str, Any]) -> _BlockedUpstreams:
    """Collect the firewalled repos and the packages blocked with them.

    A quality-firewall entry blocks only the packages in its `distributions`. The repo name is
    never used as a package name: `minio/minio` is archived, but PyPI `minio` is `minio/minio-py`.
    """
    rules = upstream_cfg.get("rules", {})
    blocked = _BlockedUpstreams(slugs=set(), packages=set())
    for entry in rules.get("spdx_license_firewall", []):
        blocked.slugs.add(_normalize_repo_slug(entry["repo"]))
        blocked.packages.add(_normalize_pkg_token(entry["repo"]))
    qfw_entries = rules.get("quality_maintenance_firewall")
    if qfw_entries is not None:
        qfw_policy = _validate_quality_firewall_entries(qfw_entries, source="rules")
        blocked.slugs.update(qfw_policy)
        blocked.packages.update(*qfw_policy.values())
    if "" in blocked.slugs:  # An empty slug would match every URL that is not on GitHub.
        raise ValueError("Firewall entries must name their repo as `owner/repo`")
    return blocked


def _build_forbidden_upstream_tokens(upstream_cfg: dict[str, Any]) -> _BlockedUpstreams:
    """Add the banned packages and libraries to the firewalled repos and packages."""
    rules = upstream_cfg.get("rules", {})
    firewall = _build_firewall_tokens(upstream_cfg)
    banned = {
        _normalize_pkg_token(str(item))
        for key in ("banned_packages", "banned_libraries")
        for item in rules.get(key, [])
    }
    return _BlockedUpstreams(
        slugs=firewall.slugs,
        packages=firewall.packages | banned,
        banned=frozenset(banned),
    )


def _parse_just_recipes(repo_root: Path) -> set[str]:
    just_text = (repo_root / "justfile").read_text(encoding="utf-8").replace("\r\n", "\n")
    recipes: set[str] = set()
    for match in re.finditer(r"(?m)^([a-zA-Z0-9_-]+)(?:\s+[^:#\n]+)?:\s*(?!=)", just_text):
        name = match.group(1)
        if name not in {"set", "export", "alias", "import", "mod"}:
            recipes.add(name)
    return recipes


def _parse_ast_grep_rule_ids(repo_root: Path) -> set[str]:
    rules_text = (repo_root / "rules" / "zero_self_invention.yml").read_text(encoding="utf-8")
    return set(re.findall(r"(?m)^id:\s*(\S+)", rules_text))


def _parse_python_ast(
    path: Path,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> ast.Module:
    if ast_cache is not None and path in ast_cache:
        return ast_cache[path]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if ast_cache is not None:
        ast_cache[path] = tree
    return tree


def _resolve_python_symbol(
    path: Path,
    symbol_spec: str,
    *,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> bool:
    tree = _parse_python_ast(path, ast_cache)
    parts = [p for p in symbol_spec.split("::") if p]
    if not parts:
        return True
    if len(parts) == 1:
        target = parts[0]
        return any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == target
            for node in tree.body
        )
    if len(parts) == 2:
        cls_name, method_name = parts
        return any(
            isinstance(node, ast.ClassDef)
            and node.name == cls_name
            and any(
                isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == method_name
                for sub in node.body
            )
            for node in tree.body
        )
    return False


def _resolve_eval_target(
    path: Path,
    target_spec: str,
    *,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> bool:
    if _resolve_python_symbol(path, target_spec, ast_cache=ast_cache):
        return True
    tree = _parse_python_ast(path, ast_cache)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == target_spec:
            return True
    return False


def _load_adrs_with_sha(
    repo_root: Path = REPO_ROOT,
    *,
    upstream_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, tuple[AdrFrontmatter, str]], dict[str, str]]:
    cfg = (
        upstream_cfg
        if upstream_cfg is not None
        else tomllib.loads((repo_root / "upstream-map.toml").read_text(encoding="utf-8"))
    )
    forbidden = _build_forbidden_upstream_tokens(cfg)

    adr_dir = repo_root / "docs" / "adr"
    adr_paths = sorted(adr_dir.glob("ADR-*.md"))
    if len(adr_paths) < 24:
        raise ValueError(f"Expected >= 24 living ADRs under docs/adr/, found {len(adr_paths)}")

    adrs: dict[str, tuple[AdrFrontmatter, str]] = {}
    file_shas: dict[str, str] = {}
    for adr_path in adr_paths:
        normalized = adr_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if not normalized.startswith("---\n"):
            raise ValueError(f"{adr_path.name}: missing leading MADR 4.0 YAML frontmatter (`---`)")
        end_idx = normalized.find("\n---\n", 4)
        if end_idx == -1:
            if normalized.endswith("\n---"):
                end_idx = len(normalized) - 4
            else:
                raise ValueError(f"{adr_path.name}: unterminated YAML frontmatter block")
        yaml_text = normalized[4:end_idx]
        body = normalized[end_idx + 5 :] if normalized[end_idx : end_idx + 5] == "\n---\n" else ""
        raw_meta = yaml.safe_load(yaml_text)
        if not isinstance(raw_meta, dict):
            raise ValueError(f"{adr_path.name}: YAML frontmatter must be a mapping")

        fm = AdrFrontmatter.model_validate(raw_meta)
        if fm.id != adr_path.stem:
            raise ValueError(f"{adr_path.name}: frontmatter id {fm.id!r} != {adr_path.stem!r}")

        if not re.search(rf"(?m)^#\s+{re.escape(fm.id)}:", body):
            raise ValueError(f"{adr_path.name}: missing H1 heading `# {fm.id}: ...`")
        for heading in REQUIRED_MADR_SECTIONS:
            if not re.search(rf"(?m)^{re.escape(heading)}\s*$", body):
                raise ValueError(f"{adr_path.name}: missing required MADR 4.0 heading {heading!r}")

        if _ADR_BANNED_IMPORT_RE.search(body):
            raise ValueError(f"{adr_path.name}: endorses banned library import in body")
        if _ADR_LIVE_ENABLE_RE.search(body):
            raise ValueError(f"{adr_path.name}: enables live execution in body")

        for up in fm.upstreams:
            if forbidden.blocks(up):
                # Banned or firewalled; tests/e2e_catalyst matches this exact wording.
                raise ValueError(
                    f"{adr_path.name}: non-OSI or banned upstream {up!r} declared in `upstreams`"
                )

        adrs[fm.id] = (fm, body)
        file_shas[fm.id] = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return adrs, file_shas


def validate_adr_frontmatter_and_sections(
    repo_root: Path = REPO_ROOT,
) -> dict[str, tuple[AdrFrontmatter, str]]:
    """Validate MADR 4.0 kebab-case frontmatter, headings & zero banned or firewalled upstreams."""
    adrs, _ = _load_adrs_with_sha(repo_root)
    return adrs


def validate_adr_supersession_dag_and_related(
    adrs: dict[str, tuple[AdrFrontmatter, str]],
) -> list[list[str]]:
    """Verify bidirectional supersedes <-> superseded-by links, DAG acyclicity, and citations."""
    adr_ids = set(adrs.keys())
    edges: list[list[str]] = []

    for aid, (fm, _body) in sorted(adrs.items()):
        if fm.status == "superseded":
            if not fm.superseded_by:
                raise ValueError(f"{aid}: status=superseded requires non-empty `superseded-by`")
        elif fm.superseded_by:
            raise ValueError(f"{aid}: status={fm.status} must have empty `superseded-by`")

        for target in fm.superseded_by:
            if target not in adr_ids:
                raise ValueError(f"{aid}: `superseded-by` target {target} does not exist")
            if target == aid:
                raise ValueError(f"{aid}: self-supersession is forbidden")
            target_fm = adrs[target][0]
            if aid not in target_fm.supersedes:
                raise ValueError(
                    f"{aid}: `superseded-by` lists {target}, but {target} `supersedes` omits {aid}"
                )
            edges.append([target, aid])

        for old_id in fm.supersedes:
            if old_id not in adr_ids:
                raise ValueError(f"{aid}: `supersedes` target {old_id} does not exist")
            if old_id == aid:
                raise ValueError(f"{aid}: self-supersession is forbidden")
            old_fm = adrs[old_id][0]
            if old_fm.status != "superseded":
                raise ValueError(
                    f"{aid}: `supersedes` lists {old_id}, but {old_id} status is {old_fm.status!r}"
                )
            if aid not in old_fm.superseded_by:
                raise ValueError(
                    f"{aid}: `supersedes` lists {old_id}, but {old_id} `superseded-by` omits {aid}"
                )

        for rel_id in fm.related:
            if rel_id not in adr_ids:
                raise ValueError(f"{aid}: `related` target {rel_id} does not exist")
            if rel_id == aid:
                raise ValueError(f"{aid}: `related` must not self-reference {aid}")

    # Strict DAG check on supersedes edges (0=unvisited, 1=visiting, 2=visited)
    state: dict[str, int] = {aid: 0 for aid in adr_ids}

    def _dfs(node: str) -> None:
        state[node] = 1
        for nxt in adrs[node][0].supersedes:
            if state[nxt] == 1:
                raise ValueError(f"Supersession cycle detected involving {node} -> {nxt}")
            if state[nxt] == 0:
                _dfs(nxt)
        state[node] = 2

    for aid in sorted(adr_ids):
        if state[aid] == 0:
            _dfs(aid)

    # Zero active (accepted) ADRs citing a superseded ADR as current authority
    superseded_ids = {aid for aid, (fm, _) in adrs.items() if fm.status == "superseded"}
    for aid, (fm, body) in sorted(adrs.items()):
        if fm.status != "accepted":
            continue
        allowed_sup = set(fm.supersedes)
        for lineno, line in enumerate(body.splitlines(), 1):
            for match in _ADR_LINK_RE.finditer(line):
                cited = match.group(1)
                if (
                    cited in superseded_ids
                    and cited not in allowed_sup
                    and not _HISTORICAL_LINE_RE.search(line)
                ):
                    raise ValueError(
                        f"{aid}.md:{lineno}: accepted ADR cites superseded {cited} "
                        "without historical/supersession qualification"
                    )

    return sorted(edges)


def validate_adr_anchors_and_fitness_bindings(
    repo_root: Path,
    adrs: dict[str, tuple[AdrFrontmatter, str]],
    *,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> dict[str, Any]:
    """Verify every accepted/proposed ADR's code-anchors and executable fitness-checks resolve."""
    ast_rule_ids = _parse_ast_grep_rule_ids(repo_root)
    just_recipes = _parse_just_recipes(repo_root)
    cache: dict[Path, ast.Module] = ast_cache if ast_cache is not None else {}
    exists_cache: dict[str, bool] = {}

    def _path_exists(rel_path: str) -> bool:
        if rel_path not in exists_cache:
            exists_cache[rel_path] = (repo_root / rel_path).exists()
        return exists_cache[rel_path]

    accepted_count = 0
    fitness_bound = 0

    for aid, (fm, _body) in sorted(adrs.items()):
        if fm.status == "accepted":
            accepted_count += 1
            if not fm.code_anchors:
                raise ValueError(f"{aid}: accepted ADR requires >= 1 `code-anchors` entry")
            if fm.fitness_checks.total_count() < 1:
                raise ValueError(f"{aid}: accepted ADR requires >= 1 `fitness-checks` entry")
            fitness_bound += 1

        if fm.status not in {"accepted", "proposed"}:
            continue

        for rel in fm.code_anchors:
            if not _path_exists(rel):
                raise ValueError(f"{aid}: missing code-anchor path `{rel}`")

        for py_ref in fm.fitness_checks.pytest:
            rel_file, _, sym = py_ref.partition("::")
            target_path = repo_root / rel_file
            if target_path not in cache and not target_path.is_file():
                raise ValueError(f"{aid}: pytest fitness binding missing file `{rel_file}`")
            if sym and not _resolve_python_symbol(target_path, sym, ast_cache=cache):
                raise ValueError(f"{aid}: pytest fitness symbol `{py_ref}` not found in AST")

        for rule_id in fm.fitness_checks.ast_grep:
            if rule_id not in ast_rule_ids:
                raise ValueError(
                    f"{aid}: ast-grep rule `{rule_id}` not found in rules/zero_self_invention.yml"
                )

        for cmd in fm.fitness_checks.commands:
            tokens = cmd.strip().split()
            if not tokens:
                raise ValueError(f"{aid}: empty command entry in fitness-checks.commands")
            if tokens[0] == "just":
                if len(tokens) < 2 or tokens[1] not in just_recipes:
                    raise ValueError(f"{aid}: command `{cmd}` references unknown justfile recipe")
            else:
                for pmatch in _CLI_PATH_TOKEN_RE.finditer(cmd):
                    ref_p = pmatch.group(0).rstrip(".,;:")
                    if not _path_exists(ref_p):
                        raise ValueError(
                            f"{aid}: command `{cmd}` references non-existent path `{ref_p}`"
                        )

        for eval_ref in fm.fitness_checks.evals:
            rel_file, _, target = eval_ref.partition("::")
            target_path = repo_root / rel_file
            if target_path not in cache and not target_path.is_file():
                raise ValueError(f"{aid}: eval fitness binding missing file `{rel_file}`")
            if target and not _resolve_eval_target(target_path, target, ast_cache=cache):
                raise ValueError(f"{aid}: eval target `{eval_ref}` not found in {rel_file}")

    return {
        "accepted_count": accepted_count,
        "fitness_bound_accepted": fitness_bound,
        "fitness_bound_accepted_ratio": f"{fitness_bound}/{accepted_count}",
    }


def _collect_zensical_adr_nav(nav_items: list[Any]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for item in nav_items:
        if isinstance(item, dict):
            for label, value in item.items():
                if isinstance(value, str) and value.startswith("adr/ADR-"):
                    found.append((str(label), value))
                elif isinstance(value, list):
                    found.extend(_collect_zensical_adr_nav(value))
    return found


def validate_adr_catalog_and_zensical_sync(
    repo_root: Path,
    adrs: dict[str, tuple[AdrFrontmatter, str]],
) -> dict[str, Any]:
    """Verify exact 3-way parity across docs/adr/ADR-*.md, CATALOG.md, and zensical.toml nav."""
    catalog_path = repo_root / "docs" / "adr" / "CATALOG.md"
    catalog_text = catalog_path.read_text(encoding="utf-8")
    if (
        "<!-- BEGIN:ADR_CATALOG -->" not in catalog_text
        or "<!-- END:ADR_CATALOG -->" not in catalog_text
    ):
        raise ValueError(
            "docs/adr/CATALOG.md missing `<!-- BEGIN:ADR_CATALOG -->` / `<!-- END:ADR_CATALOG -->`"
        )

    row_re = re.compile(
        r"(?m)^\|\s*\[(ADR-\d{4})\]\(\1\.md\)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|"
    )
    catalog_rows: dict[str, tuple[str, str]] = {}
    for match in row_re.finditer(catalog_text):
        aid = match.group(1)
        if aid in catalog_rows:
            raise ValueError(f"Duplicate ADR row {aid} in docs/adr/CATALOG.md")
        catalog_rows[aid] = (match.group(2).strip(), match.group(3).strip())

    disk_ids = set(adrs.keys())
    cat_ids = set(catalog_rows.keys())
    if cat_ids != disk_ids:
        raise ValueError(
            f"CATALOG.md parity mismatch: missing={sorted(disk_ids - cat_ids)} "
            f"extra={sorted(cat_ids - disk_ids)}"
        )

    for aid, (fm, _body) in sorted(adrs.items()):
        _title_col, status_col = catalog_rows[aid]
        st_lo = status_col.lower()
        if fm.status == "superseded":
            if "superseded by" not in st_lo:
                raise ValueError(
                    f"CATALOG.md {aid}: expected 'Superseded by ...', got {status_col!r}"
                )
            for target in fm.superseded_by:
                if target not in status_col:
                    raise ValueError(
                        f"CATALOG.md {aid}: status {status_col!r} omits superseding target {target}"
                    )
        else:
            if not st_lo.startswith(fm.status):
                raise ValueError(
                    f"CATALOG.md {aid}: expected status {fm.status!r}, got {status_col!r}"
                )

    z_cfg = tomllib.loads((repo_root / "zensical.toml").read_text(encoding="utf-8"))
    nav_adrs = _collect_zensical_adr_nav(list(z_cfg["project"]["nav"]))
    expected_nav_targets = [f"adr/{aid}.md" for aid in sorted(adrs.keys())]
    actual_nav_targets = [target for _, target in nav_adrs]
    if actual_nav_targets != expected_nav_targets:
        raise ValueError(
            "zensical.toml nav parity mismatch: "
            f"missing={sorted(set(expected_nav_targets) - set(actual_nav_targets))} "
            f"extra={sorted(set(actual_nav_targets) - set(expected_nav_targets))}"
        )

    for label, target in nav_adrs:
        aid = Path(target).stem
        st = adrs[aid][0].status
        if st == "superseded" and "(Superseded)" not in label:
            raise ValueError(f"zensical.toml nav for {aid} must include '(Superseded)'")
        if st == "proposed" and "(Proposed)" not in label:
            raise ValueError(f"zensical.toml nav for {aid} must include '(Proposed)'")
        if st == "accepted" and ("(Superseded)" in label or "(Proposed)" in label):
            raise ValueError(f"zensical.toml nav for accepted {aid} has stale status badge")

    return {
        "catalog_and_zensical_in_sync": True,
        "catalog_count": len(catalog_rows),
        "zensical_nav_count": len(nav_adrs),
    }


def parse_and_validate_adrs(
    repo_root: Path = REPO_ROOT,
    *,
    upstream_cfg: dict[str, Any] | None = None,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> dict[str, Any]:
    """Run all 5 ADR governance validators and build deterministic `adr_graph` metadata."""
    adrs, file_shas = _load_adrs_with_sha(repo_root, upstream_cfg=upstream_cfg)
    supersession_edges = validate_adr_supersession_dag_and_related(adrs)
    fitness_summary = validate_adr_anchors_and_fitness_bindings(
        repo_root, adrs, ast_cache=ast_cache
    )
    sync_summary = validate_adr_catalog_and_zensical_sync(repo_root, adrs)

    counts_by_status: dict[str, int] = {}
    layer_coverage: dict[str, list[str]] = {}
    corpus_digest = hashlib.sha256()

    for aid, (fm, _body) in sorted(adrs.items()):
        counts_by_status[fm.status] = counts_by_status.get(fm.status, 0) + 1
        for layer in fm.layers:
            layer_coverage.setdefault(layer, []).append(aid)
        file_sha = file_shas[aid]
        corpus_digest.update(f"{aid}.md\0{file_sha}\n".encode())

    return {
        "schema_version": "tier0.adr-graph.v1",
        "total_adrs": len(adrs),
        "counts_by_status": dict(sorted(counts_by_status.items())),
        "supersession_edges": supersession_edges,
        "layer_coverage": {k: sorted(v) for k, v in sorted(layer_coverage.items())},
        "fitness_bound_accepted_ratio": fitness_summary["fitness_bound_accepted_ratio"],
        "catalog_and_zensical_in_sync": sync_summary["catalog_and_zensical_in_sync"],
        "corpus_sha256": corpus_digest.hexdigest(),
    }


_CLI_MCP_PORTAL_PACKAGE_ANCHORS: dict[str, str] = {
    "ast-grep-cli": "sgconfig.yml",
    "dagster-webserver": "docker/compose.sota.yml",
    "deptry": "justfile",
    "edgartools": ".mcp.json",
    "optuna-dashboard": "docker/compose.sota.yml",
    "pyarrow": "src/tier0_sota/discovery.py",
    "pytest": "justfile",
    "pytest-split": ".github/workflows/_pytest-shard.yml",
    "pytest-xdist": "justfile",
    "ruff": "justfile",
    "ty": "justfile",
    "zensical": "zensical.toml",
}

_DIST_TO_IMPORT_OVERRIDES: dict[str, str] = {
    "alpaca-py": "alpaca",
    "exchange-calendars": "exchange_calendars",
    "inspect-ai": "inspect_ai",
    "ml4t-diagnostic": "ml4t",
    "ml4t-engineer": "ml4t",
    "nautilus-trader": "nautilus_trader",
    "opentelemetry-api": "opentelemetry",
    "opentelemetry-exporter-otlp": "opentelemetry",
    "opentelemetry-sdk": "opentelemetry",
    "prometheus-client": "prometheus_client",
    "pyyaml": "yaml",
    "z3-solver": "z3",
}


def _scan_python_files(base_dir: Path) -> list[Path]:
    found: list[Path] = []
    stack: list[Path] = [base_dir]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name != "__pycache__":
                            stack.append(Path(entry.path))
                    elif entry.name.endswith(".py") and entry.is_file(follow_symlinks=True):
                        found.append(Path(entry.path))
        except OSError:
            continue
    found.sort()
    return found


def _collect_ast_imported_modules(
    repo_root: Path,
    *,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> set[str]:
    """Collect every top-level Python module imported across src, scripts, evals, and tests."""
    imported: set[str] = set()
    for base_name in ("src", "scripts", "evals", "tests"):
        base_dir = repo_root / base_name
        if not base_dir.is_dir():
            continue
        for py_path in _scan_python_files(base_dir):
            tree = _parse_python_ast(py_path, ast_cache)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name.split(".", 1)[0])
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    imported.add(node.module.split(".", 1)[0])
    return imported


def audit_zero_paper_winners(
    repo_root: Path,
    pyproject: dict[str, Any],
    *,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> dict[str, Any]:
    """Verify every default-installed Python winner is AST-imported or CLI/MCP/portal anchored."""
    imported_modules = _collect_ast_imported_modules(repo_root, ast_cache=ast_cache)
    pkg_map = {
        str(canonicalize_name(k)): str(v)
        for k, v in pyproject.get("tool", {})
        .get("deptry", {})
        .get("package_module_name_map", {})
        .items()
    }

    default_specs: list[str] = list(pyproject.get("project", {}).get("dependencies", []))
    dep_groups = pyproject.get("dependency-groups", {})
    default_groups = list(pyproject.get("tool", {}).get("uv", {}).get("default-groups", []))
    for grp in default_groups:
        grp_deps = dep_groups.get(grp, [])
        if isinstance(grp_deps, list):
            default_specs.extend(d for d in grp_deps if isinstance(d, str))

    checked_set: set[str] = set()
    for spec in default_specs:
        if not spec.strip():
            continue
        req = _parse_requirement(spec)
        if req is None:
            raise ValueError(f"Invalid default dependency requirement in pyproject.toml: {spec!r}")
        checked_set.add(canonicalize_name(req.name))
    checked = sorted(checked_set)

    imported_winners: list[str] = []
    cli_mcp_portal_mapped: list[str] = []
    unwired_packages: list[str] = []

    for pkg in checked:
        if pkg in _CLI_MCP_PORTAL_PACKAGE_ANCHORS:
            anchor = _CLI_MCP_PORTAL_PACKAGE_ANCHORS[pkg]
            if (repo_root / anchor).exists():
                cli_mcp_portal_mapped.append(pkg)
            else:
                unwired_packages.append(pkg)
            continue
        mod = _DIST_TO_IMPORT_OVERRIDES.get(pkg) or pkg_map.get(pkg) or pkg.replace("-", "_")
        if mod in imported_modules:
            imported_winners.append(pkg)
        else:
            unwired_packages.append(pkg)

    return {
        "ok": len(unwired_packages) == 0,
        "checked_default_packages": len(checked),
        "imported_packages_count": len(imported_winners),
        "cli_mcp_portal_mapped": cli_mcp_portal_mapped,
        "unwired_packages": unwired_packages,
    }


def _split_alias(alias: Any) -> list[str]:
    """Split an `alias` string or list at its top-level commas, or return [] if it is malformed.

    An item that is one requirement stays whole: the comma in `name>=1,<2` separates two version
    bounds. Any other part that uses requirement syntax must parse on its own.
    """
    items = [alias] if isinstance(alias, str) else alias
    if not isinstance(items, list):
        return []
    tokens: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip() or not _brackets_balanced(item):
            return []
        req = _parse_requirement(item)
        if req is not None and (req.url is None or "," not in req.url):
            tokens.append(item.strip())
            continue
        parts, depth = [""], 0
        for char in item:
            depth += (char == "[") - (char == "]")
            if char == "," and depth == 0:
                parts.append("")
            else:
                parts[-1] += char
        for part in map(str.strip, parts):
            uses_requirement_syntax = re.search(r"[@\[\]<>=!~;]", part)
            if not part or (uses_requirement_syntax and _parse_requirement(part) is None):
                return []
            tokens.append(part)
    return tokens


def _require_str_list(value: Any, *, label: str) -> list[str]:
    """Return `value` if it is a list of non-empty strings, else raise."""
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"{label} must be a list of non-empty strings")
    return value


_FRONTIER_UNADMITTED_STATUSES = frozenset(
    {
        "earned_trigger_watch",
        "reference_only_watch",
        "reference_only_defer",
        "not_applicable_no_owned_rust",
    }
)
_FRONTIER_RETIRED_STATUSES = frozenset({"retired_superseded"})


def _validate_frontier_status_partition(layer_key: str, layer_doc: dict[str, Any]) -> None:
    """Ensure every frontier candidate's status agrees with watch/admitted indexes."""
    cands = layer_doc.get("candidates")
    if not isinstance(cands, list) or not all(isinstance(c, dict) for c in cands):
        raise ValueError(f"SOTA_STARRED frontier {layer_key} candidates must be a list of objects")
    unadmitted = _require_str_list(
        layer_doc.get("unadmitted_watch_candidates", []),
        label=f"SOTA_STARRED frontier {layer_key} unadmitted_watch_candidates",
    )
    admitted = _require_str_list(
        layer_doc.get("graduated_or_admitted_entries", []),
        label=f"SOTA_STARRED frontier {layer_key} graduated_or_admitted_entries",
    )
    if len(unadmitted) != len(set(unadmitted)):
        raise ValueError(
            f"SOTA_STARRED frontier {layer_key} duplicates in unadmitted_watch_candidates"
        )
    if len(admitted) != len(set(admitted)):
        raise ValueError(
            f"SOTA_STARRED frontier {layer_key} duplicates in graduated_or_admitted_entries"
        )
    if overlap := sorted(set(unadmitted) & set(admitted)):
        raise ValueError(f"SOTA_STARRED frontier {layer_key} candidate in both indexes: {overlap}")
    expected_unadmitted: set[str] = set()
    expected_admitted: set[str] = set()
    seen_slugs: set[str] = set()
    for cand in cands:
        slug = cand.get("slug")
        if not isinstance(slug, str) or not slug.strip():
            raise ValueError(f"SOTA_STARRED frontier {layer_key} candidate missing valid slug")
        if slug in seen_slugs:
            raise ValueError(f"SOTA_STARRED frontier {layer_key} duplicate candidate slug {slug!r}")
        seen_slugs.add(slug)
        status = cand.get("status")
        if not isinstance(status, str) or not status.strip():
            raise ValueError(f"SOTA_STARRED frontier {slug!r} missing valid status")
        if status in _FRONTIER_UNADMITTED_STATUSES:
            expected_unadmitted.add(slug)
        elif status == "graduated" or status.startswith("admitted_"):
            expected_admitted.add(slug)
        elif status not in _FRONTIER_RETIRED_STATUSES:
            raise ValueError(f"SOTA_STARRED frontier {slug!r} has unknown status {status!r}")
    if set(unadmitted) != expected_unadmitted:
        raise ValueError(
            f"SOTA_STARRED frontier {layer_key} unadmitted_watch_candidates mismatch: "
            f"got={sorted(set(unadmitted) ^ expected_unadmitted)}"
        )
    if set(admitted) != expected_admitted:
        raise ValueError(
            f"SOTA_STARRED frontier {layer_key} graduated_or_admitted_entries mismatch: "
            f"got={sorted(set(admitted) ^ expected_admitted)}"
        )


# Stale pins that predate the 2026-12-30 quality directive, and the layer each may stay in.
_GRANDFATHERED_STALE_PIN_LAYERS: dict[str, str] = {
    "nkaz001/hftbacktest": "L3",
    "mortada/fredapi": "L1",
    "jerry-git/pytest-split": "L7",
    "wecoai/aideml": "L8",
    "skillevaluator": "L8",
}
# The exact winner entry each pin may keep, by file and layer. Any other spelling is rejected.
_APPROVED_STALE_PIN_RAW_WINNERS: dict[tuple[str, str], dict[str, str]] = {
    ("upstream-map.toml", "L1"): {"mortada/fredapi": "fredapi"},
    ("upstream-map.toml", "L3"): {"nkaz001/hftbacktest": "hftbacktest"},
    ("upstream-map.toml", "L7"): {"jerry-git/pytest-split": "pytest-split"},
    ("upstream-map.toml", "L8"): {
        "wecoai/aideml": "aideml",
        "skillevaluator": "skillevaluator",
    },
    ("SOTA_STARRED active", "L1"): {"mortada/fredapi": "mortada/fredapi"},
    ("SOTA_STARRED active", "L3"): {
        "nkaz001/hftbacktest": "nkaz001/hftbacktest (v2.4.4, watch maintenance freshness)"
    },
    ("SOTA_STARRED active", "L8"): {
        "wecoai/aideml": "WecoAI/aideml",
        "skillevaluator": "NVIDIA/SkillEvaluator",
    },
}


def _validate_stale_pin_scope(upstream_doc: dict[str, Any], starred: dict[str, Any]) -> None:
    """Allow each grandfathered stale pin only as its approved winner entry, listed once.

    `stale_pin_retirement_watch` must name every grandfathered pin exactly once, in both files.
    """
    watch = upstream_doc["rules"]["stale_pin_retirement_watch"]
    if watch != starred["stale_pin_retirement_watch"]:
        raise ValueError(
            "stale_pin_retirement_watch drift between upstream-map.toml and SOTA_STARRED"
        )
    if not isinstance(watch, list) or not all(
        isinstance(entry, dict) and isinstance(entry.get("repo"), str) and entry["repo"].strip()
        for entry in watch
    ):
        raise ValueError(
            "stale_pin_retirement_watch must be a list of objects with a non-empty `repo` string"
        )
    identities: list[str] = []
    for entry in watch:
        repo = entry["repo"]
        identity = _normalize_repo_slug(repo) or _normalize_pkg_token(repo)
        known = (identity, entry.get("layer")) in _GRANDFATHERED_STALE_PIN_LAYERS.items()
        if not known or entry.get("admission_basis") != "grandfathered_pre_directive_pin":
            raise ValueError(f"stale_pin_retirement_watch entry {repo!r} is not grandfathered")
        identities.append(identity)
    if sorted(identities) != sorted(_GRANDFATHERED_STALE_PIN_LAYERS):
        raise ValueError(
            "stale_pin_retirement_watch must list each grandfathered pin exactly once, "
            f"got {sorted(identities)}"
        )

    pins = {
        key: _BlockedUpstreams(
            slugs={key} if "/" in key else set(),
            packages={_normalize_pkg_token(key.rsplit("/", 1)[-1])},
            banned=frozenset({_normalize_pkg_token(key.rsplit("/", 1)[-1])}),
        )
        for key in _GRANDFATHERED_STALE_PIN_LAYERS
    }

    def check(refs: list[str], where: str, approved: dict[str, str]) -> None:
        seen: set[str] = set()
        for ref in refs:
            for key, pin in pins.items():
                if not pin.blocks(ref):
                    continue
                if ref != approved.get(key):
                    raise ValueError(
                        f"Grandfathered stale pin {ref!r} cannot be newly admitted in {where}"
                    )
                if key in seen:
                    raise ValueError(
                        f"Grandfathered stale pin {ref!r} appears more than once in {where}"
                    )
                seen.add(key)

    for source, layers in (
        ("upstream-map.toml", upstream_doc["layers"]),
        ("SOTA_STARRED active", starred["active_winners_by_layer"]),
    ):
        for layer, doc in layers.items():
            approved = _APPROVED_STALE_PIN_RAW_WINNERS.get((source, layer), {})
            winners = _require_str_list(doc.get("winners", []), label=f"{source} {layer} winners")
            watches = _require_str_list(doc.get("watches", []), label=f"{source} {layer} watches")
            check(winners, f"{source} {layer} winners", approved)
            check(watches, f"{source} {layer} watches", {})
    for layer, doc in starred["earned_trigger_frontier_l11_to_l15"].items():
        where = f"SOTA_STARRED frontier {layer}"
        refs: list[str] = []
        for index in ("unadmitted_watch_candidates", "graduated_or_admitted_entries"):
            refs += _require_str_list(doc.get(index, []), label=f"{where} {index}")
        for cand in doc.get("candidates", []):
            # The candidate and status checks reject a malformed `slug` or `pypi`; skip it here.
            refs += [cand[key] for key in ("slug", "pypi") if isinstance(cand.get(key), str)]
            dists = cand.get("distributions", [])
            refs += _require_str_list(dists, label=f"{where} distributions")
            refs += _split_alias(cand.get("alias"))
        check(refs, where, {})


def validate_clean_sota_harness(
    repo_root: Path = REPO_ROOT,
    *,
    upstream: dict[str, Any] | None = None,
    uv_lock_text: str | None = None,
    risk_sha: str | None = None,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> dict[str, Any]:
    """Enforce zero-overlap single winners, the quality/maintenance firewall & 100% src mapping."""
    upstream_doc = (
        upstream
        if upstream is not None
        else tomllib.loads((repo_root / "upstream-map.toml").read_text(encoding="utf-8"))
    )
    starred = json.loads(
        (repo_root / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    lock_raw = (
        uv_lock_text
        if uv_lock_text is not None
        else (repo_root / "uv.lock").read_text(encoding="utf-8")
    )
    lock_doc = tomllib.loads(lock_raw)

    resolved_risk_sha = (
        risk_sha
        if risk_sha is not None
        else hashlib.sha256((repo_root / RISK_REL_PATH).read_bytes()).hexdigest()
    )
    if resolved_risk_sha != EXPECTED_RISK_SHA256:
        raise ValueError(f"risk.py SHA-256 mismatch: {resolved_risk_sha} != {EXPECTED_RISK_SHA256}")

    # Check pyproject declares no pre-commit and no banned or firewalled package
    project = pyproject.get("project", {})
    declared_lists = (
        project.get("dependencies", []),
        *project.get("optional-dependencies", {}).values(),
        *pyproject.get("dependency-groups", {}).values(),
        pyproject.get("build-system", {}).get("requires", []),
    )
    all_declared_specs: list[str] = [
        spec
        for specs in declared_lists
        if isinstance(specs, list)
        for spec in specs
        if isinstance(spec, str)  # A dependency group may also hold `include-group` tables.
    ]
    declared_pkg_names = {_normalize_pkg_token(spec) for spec in all_declared_specs}
    if "pre-commit" in declared_pkg_names:
        raise ValueError(
            "Overlap violation: `pre-commit` declared in pyproject.toml alongside prek"
        )
    forbidden = _build_forbidden_upstream_tokens(upstream_doc)
    if forbidden_declared := sorted({s for s in all_declared_specs if forbidden.blocks(s)}):
        raise ValueError(
            f"Banned or firewalled packages declared in pyproject.toml: {forbidden_declared}"
        )

    banned_in_lock: set[str] = set()
    for pkg in lock_doc.get("package", []):
        if not isinstance(pkg, dict):
            continue
        name = _normalize_pkg_token(str(pkg.get("name", "")))
        if name in forbidden.packages:
            banned_in_lock.add(name)
        source = pkg.get("source")
        if isinstance(source, dict):
            for key in ("git", "url"):
                ref = source.get(key)
                if not isinstance(ref, str):
                    continue
                if (slug := _normalize_repo_slug(ref)) in forbidden.slugs:
                    banned_in_lock.add(f"{name} ({key}:{slug})")
    if banned_in_lock:
        raise ValueError(
            f"Banned or firewalled packages present in uv.lock: {sorted(banned_in_lock)}"
        )

    # Verify required L0..L10 layers exist with non-empty winners, then check ALL [layers.*] tables
    layers_table = upstream_doc.get("layers")
    if not isinstance(layers_table, dict):
        raise ValueError("upstream-map.toml missing [layers] table")
    for idx in range(11):
        req_layer = f"L{idx}"
        layer_val = layers_table.get(req_layer)
        if not isinstance(layer_val, dict):
            raise ValueError(f"upstream-map.toml missing required layer table [layers.{req_layer}]")
        req_winners = layer_val.get("winners")
        if not isinstance(req_winners, list) or not req_winners:
            raise ValueError(
                f"upstream-map.toml [layers.{req_layer}] must declare a non-empty winners list"
            )

    winner_to_layers: dict[str, list[str]] = {}
    intra_layer_duplicate_winners: list[str] = []
    all_winners: set[str] = set()
    all_rejected: set[str] = set()
    for layer_name, layer in sorted(layers_table.items()):
        if not isinstance(layer, dict):
            raise ValueError(f"upstream-map.toml [layers.{layer_name}] must be a table")
        seen_in_layer: set[str] = set()
        layer_winners = _require_str_list(
            layer.get("winners", []), label=f"upstream-map.toml [layers.{layer_name}].winners"
        )
        for w in layer_winners:
            norm_w = _normalize_pkg_token(w)
            if forbidden.blocks(w):
                raise ValueError(f"Layer {layer_name} winner {w!r} is banned or firewalled")
            if norm_w in seen_in_layer:
                intra_layer_duplicate_winners.append(f"{norm_w}:{layer_name}")
            else:
                seen_in_layer.add(norm_w)
            all_winners.add(norm_w)
            layers_for_w = winner_to_layers.setdefault(norm_w, [])
            if layer_name not in layers_for_w:
                layers_for_w.append(layer_name)
        layer_watches = _require_str_list(
            layer.get("watches", []), label=f"upstream-map.toml [layers.{layer_name}].watches"
        )
        for w in layer_watches:
            if forbidden.blocks(w):
                raise ValueError(f"Layer {layer_name} watch {w!r} is firewalled")
        layer_rejected = _require_str_list(
            layer.get("rejected_overlaps", []),
            label=f"upstream-map.toml [layers.{layer_name}].rejected_overlaps",
        )
        all_rejected.update(_normalize_pkg_token(r) for r in layer_rejected)

    intra_layer_duplicate_winners = sorted(set(intra_layer_duplicate_winners))
    if intra_layer_duplicate_winners:
        raise ValueError(
            f"Intra-layer duplicate winners in upstream-map.toml: {intra_layer_duplicate_winners}"
        )

    cross_layer_duplicate_winners = sorted(
        f"{token}:{','.join(layers)}"
        for token, layers in winner_to_layers.items()
        if len(layers) > 1
    )
    if cross_layer_duplicate_winners:
        raise ValueError(
            f"Cross-layer duplicate winners in upstream-map.toml: {cross_layer_duplicate_winners}"
        )

    winner_rejected_overlap = sorted(all_winners & all_rejected)
    if winner_rejected_overlap:
        raise ValueError(f"Winners overlap with rejected_overlaps: {winner_rejected_overlap}")

    # Verify firewall parity & absence from active/frontier lists in SOTA_STARRED manifest
    up_fw = {entry["repo"] for entry in upstream_doc["rules"]["spdx_license_firewall"]}
    st_fw = {entry["repo"] for entry in starred["spdx_license_firewall"]}
    if up_fw != st_fw:
        raise ValueError(
            f"SPDX firewall drift between upstream-map.toml and SOTA_STARRED: "
            f"only_up={sorted(up_fw - st_fw)} only_starred={sorted(st_fw - up_fw)}"
        )
    _validate_quality_firewall_entries(
        upstream_doc["rules"].get("quality_maintenance_firewall"), source="upstream-map.toml"
    )
    _validate_quality_firewall_entries(
        starred.get("quality_maintenance_firewall"), source="SOTA_STARRED"
    )
    # Entries match field for field; SOTA_STARRED says `spdx` for `license` and may cite sources.
    up_qfw = {e["repo"]: e for e in upstream_doc["rules"]["quality_maintenance_firewall"]}
    st_qfw = {
        e["repo"]: {
            "license" if k == "spdx" else k: v for k, v in e.items() if k != "verification_sources"
        }
        for e in starred["quality_maintenance_firewall"]
    }
    if up_qfw != st_qfw:
        drifted = sorted(r for r in {*up_qfw, *st_qfw} if up_qfw.get(r) != st_qfw.get(r))
        raise ValueError(
            f"Quality firewall drift between upstream-map.toml and SOTA_STARRED: {drifted}"
        )

    for layer_key, layer_doc in starred["active_winners_by_layer"].items():
        winners = _require_str_list(
            layer_doc.get("winners", []), label=f"SOTA_STARRED active {layer_key} winners"
        )
        watches = _require_str_list(
            layer_doc.get("watches", []), label=f"SOTA_STARRED active {layer_key} watches"
        )
        for w in (*winners, *watches):
            # `pre-commit` may also be a banned package, so its more specific error comes first.
            if _normalize_pkg_token(w) == "pre-commit":
                raise ValueError(f"SOTA_STARRED active {layer_key} includes overlapping pre-commit")
            if forbidden.blocks(w):
                raise ValueError(f"SOTA_STARRED active {layer_key} includes firewalled {w!r}")
    frontier_layers = starred["earned_trigger_frontier_l11_to_l15"]
    for layer_key, layer_doc in frontier_layers.items():
        cands = layer_doc.get("candidates")
        if not isinstance(cands, list) or not all(isinstance(c, dict) for c in cands):
            raise ValueError(
                f"SOTA_STARRED frontier {layer_key} candidates must be a list of objects"
            )
        unadmitted = _require_str_list(
            layer_doc.get("unadmitted_watch_candidates", []),
            label=f"SOTA_STARRED frontier {layer_key} unadmitted_watch_candidates",
        )
        admitted = _require_str_list(
            layer_doc.get("graduated_or_admitted_entries", []),
            label=f"SOTA_STARRED frontier {layer_key} graduated_or_admitted_entries",
        )
        # The status partition check below rejects a slug that is missing or not a string.
        slugs = [cand["slug"] for cand in cands if isinstance(cand.get("slug"), str)]
        for slug in (*slugs, *unadmitted, *admitted):
            if forbidden.blocks(slug):
                raise ValueError(f"SOTA_STARRED frontier {layer_key} includes firewalled {slug!r}")
        for cand in cands:
            dists = cand.get("distributions", [])
            if not isinstance(dists, list) or not all(
                isinstance(d, str) and _DIST_NAME_RE.fullmatch(d) for d in dists
            ):
                raise ValueError(
                    f"SOTA_STARRED frontier {cand.get('slug')!r} has invalid `distributions`"
                )
            names = {dist: canonicalize_name(dist) for dist in dists}
            # Only a missing key means there is no `pypi` or `alias`. An explicit null is an error.
            if "pypi" in cand:
                pypi = cand["pypi"]
                trimmed = isinstance(pypi, str) and pypi == pypi.strip()
                req = _parse_requirement(pypi) if trimmed else None
                if req is None:
                    raise ValueError(
                        f"SOTA_STARRED frontier {cand.get('slug')!r} has invalid `pypi`"
                    )
                names[pypi] = canonicalize_name(req.name)
            for raw, name in names.items():
                if forbidden.blocks(raw) or name in forbidden.packages:
                    raise ValueError(
                        f"SOTA_STARRED frontier {layer_key} includes firewalled {raw!r}"
                    )
            if "alias" in cand:
                tokens = _split_alias(cand["alias"])
                if not tokens:
                    raise ValueError(
                        f"SOTA_STARRED frontier {cand.get('slug')!r} has invalid `alias`"
                    )
                for token in tokens:
                    if forbidden.blocks(token):
                        raise ValueError(
                            f"SOTA_STARRED frontier {layer_key} includes firewalled {token!r}"
                        )
    _validate_stale_pin_scope(upstream_doc, starred)
    # Runs last so that a blocked entry is reported as firewalled or stale, not as a mismatch.
    for layer_key, layer_doc in frontier_layers.items():
        _validate_frontier_status_partition(layer_key, layer_doc)

    # Verify 100% of src/tier0_sota/**/*.py is mapped in upstream-map.toml [files.*]
    mapped_files = set(upstream_doc.get("files", {}).keys())
    src_py_files = sorted(
        p.relative_to(repo_root).as_posix()
        for p in _scan_python_files(repo_root / "src" / "tier0_sota")
    )
    unmapped_src = [rel for rel in src_py_files if rel not in mapped_files]
    if unmapped_src:
        raise ValueError(
            f"Unmapped src/tier0_sota Python files in upstream-map.toml: {unmapped_src}"
        )

    paper_winners_audit = audit_zero_paper_winners(repo_root, pyproject, ast_cache=ast_cache)
    if not paper_winners_audit["ok"]:
        raise ValueError(
            "Zero-paper-winners violation — default-group packages with 0 Python imports and "
            f"no active CLI/MCP/portal anchor: {paper_winners_audit['unwired_packages']}"
        )

    return {
        "ok": True,
        "zero_banned_in_uv_lock": True,
        "zero_winner_overlap_with_rejected": True,
        "intra_layer_duplicate_winners": intra_layer_duplicate_winners,
        "cross_layer_duplicate_winners": cross_layer_duplicate_winners,
        "zero_pre_commit_overlap": True,
        "spdx_firewall_count": len(up_fw),
        "quality_firewall_count": len(up_qfw),
        "src_files_mapped_ratio": f"{len(src_py_files) - len(unmapped_src)}/{len(src_py_files)}",
        "zero_paper_winners_audit": paper_winners_audit,
    }


def _run_git(repo_root: Path, *args: str) -> str | None:
    git_exe = shutil.which("git")
    if git_exe is None or not (repo_root / ".git").exists():
        return None
    proc = subprocess.run(  # noqa: S603
        [git_exe, "-c", f"safe.directory={repo_root.resolve().as_posix()}", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _detect_branch(repo_root: Path) -> str:
    """Return the repository's default branch, never the checkout's current branch.

    The generated manifests record the branch they describe (``origin/HEAD``), so a
    checkout on a feature branch or a detached CI merge ref produces the same bytes. The full
    ref is read instead of ``--short``, which turns ambiguous (``remotes/origin/main``) when a
    local branch or tag is named ``origin/main``.
    """
    out = _run_git(repo_root, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD")
    if out:
        branch = out.strip().removeprefix("refs/remotes/origin/")
        if branch:
            return branch
    return "main"


def _collect_repository_files(repo_root: Path) -> list[str]:
    out = _run_git(repo_root, "ls-files", "--cached", "--others", "--exclude-standard")
    if out is not None:
        raw_paths = [line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()]
    else:
        raw_paths = []
        for root_dir, dirnames, filenames in os.walk(repo_root):
            rel_root = Path(root_dir).relative_to(repo_root)
            dirnames[:] = [
                d
                for d in dirnames
                if d not in _PRUNED_DIRS and not (rel_root == Path(".claude") and d == "skills")
            ]
            for fname in filenames:
                rel = (rel_root / fname).as_posix()
                if not rel.endswith(".pyc"):
                    raw_paths.append(rel)

    files = {
        rel
        for rel in raw_paths
        if not rel.startswith((".claude/skills/", ".omc/", ".omx/")) and (repo_root / rel).is_file()
    }
    files.add("ARCHITECTURE_MANIFEST.json")
    files.add("LLM_HARNESS_MANIFEST.json")
    return sorted(files)


def _check_zero_hooks(repo_root: Path) -> bool:
    if (repo_root / ".codex" / "hooks.json").exists():
        return False
    omp_dir = repo_root / ".omp"
    if omp_dir.is_dir() and any(omp_dir.glob("hooks*")):
        return False
    for rel in (".claude/settings.json", ".gemini/settings.json"):
        p = repo_root / rel
        if p.is_file() and "hooks" in json.loads(p.read_text(encoding="utf-8")):
            return False
    codex_cfg = repo_root / ".codex" / "config.toml"
    if codex_cfg.is_file():
        parsed = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
        features = parsed.get("features")
        if bool(parsed.get("hooks")) or (
            isinstance(features, dict) and bool(features.get("hooks"))
        ):
            return False
    opencode_cfg = repo_root / "opencode.json"
    if opencode_cfg.is_file():
        parsed_oc = json.loads(opencode_cfg.read_text(encoding="utf-8"))
        if isinstance(parsed_oc, dict) and (
            "hooks" in parsed_oc or parsed_oc.get("plugin") or parsed_oc.get("plugins")
        ):
            return False
    return True


def _compute_skill_digests(skill_dir: Path) -> tuple[str, str | None]:
    """Compute (dir_sha256, skill_md_sha256) in a single scandir pass over `skill_dir`."""
    files: list[tuple[str, Path]] = []
    stack: list[tuple[str, Path]] = [("", skill_dir)]
    while stack:
        rel_prefix, cur_dir = stack.pop()
        with os.scandir(cur_dir) as it:
            for entry in it:
                rel_posix = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
                if entry.is_dir(follow_symlinks=False):
                    stack.append((rel_posix, Path(entry.path)))
                elif entry.is_file(follow_symlinks=True):
                    files.append((rel_posix, Path(entry.path)))
    files.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    skill_md_sha: str | None = None
    for rel_posix, file_path in files:
        file_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if rel_posix == "SKILL.md":
            skill_md_sha = file_sha
        digest.update(f"{rel_posix}\0{file_sha}\n".encode())
    return digest.hexdigest(), skill_md_sha


def compute_skill_dir_sha256(skill_dir: Path) -> str:
    """Compute deterministic SHA-256 over all files in `skill_dir` sorted by POSIX path."""
    dir_sha, _ = _compute_skill_digests(skill_dir)
    return dir_sha


def compute_skills_lock_sha256(skills: list[dict[str, Any]]) -> str:
    """Compute deterministic top-level SHA-256 over the serialized skills array."""
    canonical = json.dumps(skills, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


SKILL_DESCRIPTION_MAX_CHARS = 1024
QUARANTINED_NON_EXEC_SKILL_REPOS = frozenset(
    {
        "https://github.com/tradermonty/claude-trading-skills",
    }
)
_QUARANTINED_SCRIPT_SUFFIXES = frozenset(
    {".py", ".sh", ".bash", ".zsh", ".js", ".mjs", ".cjs", ".rb", ".pl", ".ps1"}
)
_ALLOWED_SKILL_ORIGINS = frozenset(
    {
        "UPSTREAM_VERBATIM",
        "UPSTREAM_LOCAL_ADAPTATION",
        "ORCA_BUILTIN",
        "TIER0_GOVERNANCE_DIRECTIVE",
    }
)
_ALLOWED_LOCAL_ADAPTATION_FIELDS = frozenset({"description", "name"})
_SKILL_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n(.*)", re.S)
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _parse_skill_frontmatter_and_body(skill_md: Path, name: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and exact markdown body of a SKILL.md file."""
    raw = skill_md.read_text(encoding="utf-8")
    match = _SKILL_FRONTMATTER_RE.match(raw)
    if match is None:
        raise ValueError(f"Missing YAML frontmatter in SKILL.md for {name}")
    try:
        frontmatter = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML frontmatter in SKILL.md for {name}: {exc}") from exc
    if not isinstance(frontmatter, dict):
        raise ValueError(f"Frontmatter must be a YAML mapping for {name}")
    return frontmatter, match.group(2)


def _validate_local_adaptation(
    entry: dict[str, Any],
    *,
    name: str,
    actual_skill_sha: str,
    description_len: int,
    body: str,
) -> None:
    """Validate truthful local-adaptation metadata without falsifying upstream provenance."""
    origin = entry.get("origin")
    adaptation = entry.get("local_adaptation")
    if origin != "UPSTREAM_LOCAL_ADAPTATION":
        if adaptation is not None:
            raise ValueError(
                "local_adaptation metadata is only permitted for "
                f"UPSTREAM_LOCAL_ADAPTATION ({name})"
            )
        return

    upstream_repo = entry.get("upstream_repo")
    commit_sha = entry.get("commit_sha")
    source_rel_path = entry.get("source_rel_path")
    if (
        not isinstance(upstream_repo, str)
        or not upstream_repo.startswith(("https://", "http://"))
        or not isinstance(commit_sha, str)
        or not _HEX_COMMIT_SHA_RE.match(commit_sha)
        or not isinstance(source_rel_path, str)
        or not source_rel_path.strip()
    ):
        raise ValueError(f"UPSTREAM_LOCAL_ADAPTATION requires pinned upstream provenance ({name})")

    if not isinstance(adaptation, dict):
        raise ValueError(f"UPSTREAM_LOCAL_ADAPTATION requires local_adaptation object ({name})")
    if adaptation.get("kind") != "frontmatter_only":
        raise ValueError(f"Unsupported local_adaptation.kind {adaptation.get('kind')!r} for {name}")
    if adaptation.get("body_preserved") is not True:
        raise ValueError(f"local_adaptation.body_preserved must be true for {name}")

    adapted_fields = adaptation.get("adapted_fields")
    if (
        not isinstance(adapted_fields, list)
        or not adapted_fields
        or not all(isinstance(f, str) for f in adapted_fields)
        or len(set(adapted_fields)) != len(adapted_fields)
        or not set(adapted_fields).issubset(_ALLOWED_LOCAL_ADAPTATION_FIELDS)
    ):
        raise ValueError(f"Invalid local_adaptation.adapted_fields for {name}: {adapted_fields!r}")

    reason = adaptation.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"local_adaptation.reason must be a non-empty string for {name}")

    upstream_skill_sha = adaptation.get("upstream_skill_sha256")
    if not isinstance(upstream_skill_sha, str) or not _HEX_SHA256_RE.match(upstream_skill_sha):
        raise ValueError(f"Invalid local_adaptation.upstream_skill_sha256 for {name}")
    if upstream_skill_sha == actual_skill_sha:
        raise ValueError(
            f"local_adaptation.upstream_skill_sha256 must differ from adapted skill_sha256 ({name})"
        )

    upstream_body_sha = adaptation.get("upstream_body_sha256")
    if not isinstance(upstream_body_sha, str) or not _HEX_SHA256_RE.match(upstream_body_sha):
        raise ValueError(f"Invalid local_adaptation.upstream_body_sha256 for {name}")
    actual_body_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if actual_body_sha != upstream_body_sha:
        raise ValueError(
            f"local_adaptation body drift for {name}: {actual_body_sha} != {upstream_body_sha}"
        )

    if "description" in adapted_fields:
        local_desc_chars = adaptation.get("local_description_chars")
        upstream_desc_chars = adaptation.get("upstream_description_chars")
        if (
            isinstance(local_desc_chars, bool)
            or not isinstance(local_desc_chars, int)
            or local_desc_chars != description_len
            or local_desc_chars > SKILL_DESCRIPTION_MAX_CHARS
        ):
            raise ValueError(
                f"local_adaptation.local_description_chars mismatch for {name}: "
                f"{local_desc_chars!r} != {description_len}"
            )
        if (
            isinstance(upstream_desc_chars, bool)
            or not isinstance(upstream_desc_chars, int)
            or upstream_desc_chars <= 0
        ):
            raise ValueError(
                f"local_adaptation.upstream_description_chars must be a positive int for {name}"
            )


def verify_skills_lock(repo_root: Path, skills_lock: dict[str, Any]) -> None:
    """Verify digests, frontmatter bounds, local-adaptation provenance, and lock_sha256."""
    skills = skills_lock.get("skills")
    if not isinstance(skills, list) or len(skills) != int(skills_lock.get("skills_count", -1)):
        raise ValueError("UPSTREAM_SKILLS_LOCK.json skills list length mismatch")
    skills_dir = repo_root / ".claude" / "skills"
    if (skills_dir / "__init__.py").exists():
        raise ValueError(
            "Quarantine violation (D2A-03 / Issue #778): "
            ".claude/skills must never contain __init__.py"
        )

    def _verify_one(entry: dict[str, Any]) -> None:
        name = str(entry["skill"])
        origin = entry.get("origin")
        if origin not in _ALLOWED_SKILL_ORIGINS:
            raise ValueError(f"Unsupported origin {origin!r} for locked skill: {name}")
        skill_dir = skills_dir / name
        if not skill_dir.is_dir():
            raise ValueError(f"Missing SKILL.md for locked skill: {name}")
        if entry.get("upstream_repo") in QUARANTINED_NON_EXEC_SKILL_REPOS:
            for item in skill_dir.rglob("*"):
                if item.is_file() and item.suffix.lower() in _QUARANTINED_SCRIPT_SUFFIXES:
                    mode = stat.S_IMODE(item.stat().st_mode)
                    if mode & 0o111:
                        rel_item = item.relative_to(repo_root).as_posix()
                        raise ValueError(
                            "Quarantine violation (D2A-03 / Issue #778): "
                            f"vendored skill script {rel_item} has execute bits set "
                            f"({oct(mode)})"
                        )
        actual_dir_sha, actual_skill_sha = _compute_skill_digests(skill_dir)
        if actual_skill_sha is None:
            raise ValueError(f"Missing SKILL.md for locked skill: {name}")
        if entry.get("skill_sha256") != actual_skill_sha:
            raise ValueError(f"skill_sha256 mismatch for {name}")
        if entry.get("dir_sha256") != actual_dir_sha:
            raise ValueError(f"dir_sha256 mismatch for {name}")

        frontmatter, body = _parse_skill_frontmatter_and_body(skill_dir / "SKILL.md", name)
        if frontmatter.get("name") != name:
            raise ValueError(
                f"SKILL.md frontmatter name mismatch for {name}: {frontmatter.get('name')!r}"
            )
        description = frontmatter.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"Missing non-empty SKILL.md description for {name}")
        if len(description) > SKILL_DESCRIPTION_MAX_CHARS:
            raise ValueError(
                f"SKILL.md description for {name} exceeds {SKILL_DESCRIPTION_MAX_CHARS} chars "
                f"({len(description)})"
            )
        _validate_local_adaptation(
            entry,
            name=name,
            actual_skill_sha=actual_skill_sha,
            description_len=len(description),
            body=body,
        )

    workers = min(8, max(1, len(skills)))
    if workers == 1:
        for entry in skills:
            _verify_one(entry)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_verify_one, entry) for entry in skills]
            for fut in futures:
                fut.result()

    expected_lock_sha = compute_skills_lock_sha256(skills)
    if skills_lock.get("lock_sha256") != expected_lock_sha:
        raise ValueError(
            f"lock_sha256 mismatch: {skills_lock.get('lock_sha256')} != {expected_lock_sha}"
        )


def build_manifest(
    repo_root: Path = REPO_ROOT,
    *,
    _shared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive ARCHITECTURE_MANIFEST.json deterministically from repository SSOT inputs."""
    shared = _shared if _shared is not None else {}
    upstream = shared.setdefault(
        "upstream", tomllib.loads((repo_root / "upstream-map.toml").read_text(encoding="utf-8"))
    )
    skills_lock = shared.setdefault(
        "skills_lock",
        json.loads((repo_root / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8")),
    )
    verify_skills_lock(repo_root, skills_lock)
    mcp_root = shared.setdefault(
        "mcp_root", json.loads((repo_root / ".mcp.json").read_text(encoding="utf-8"))
    )
    uv_lock_text = (repo_root / "uv.lock").read_text(encoding="utf-8")
    phil_doc = shared.setdefault(
        "phil_doc", json.loads(PHILOSOPHY_MANIFEST_PATH.read_text(encoding="utf-8"))
    )

    risk_path = repo_root / RISK_REL_PATH
    risk_sha = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    if risk_sha != EXPECTED_RISK_SHA256:
        raise ValueError(f"risk.py SHA-256 mismatch: {risk_sha} != {EXPECTED_RISK_SHA256}")

    ast_cache: dict[Path, ast.Module] = {}
    clean_sota_harness = validate_clean_sota_harness(
        repo_root,
        upstream=upstream,
        uv_lock_text=uv_lock_text,
        risk_sha=risk_sha,
        ast_cache=ast_cache,
    )
    adr_graph = parse_and_validate_adrs(repo_root, upstream_cfg=upstream, ast_cache=ast_cache)

    branch = shared.setdefault("branch", _detect_branch(repo_root))
    zero_hooks = shared.setdefault("zero_hooks", _check_zero_hooks(repo_root))
    py_ver_path = repo_root / ".python-version"
    python_version = (
        py_ver_path.read_text(encoding="utf-8").strip() if py_ver_path.is_file() else "3.13"
    )

    repo_files = _collect_repository_files(repo_root)
    repo_files_set = set(repo_files)

    layers: dict[str, dict[str, Any]] = {}
    for idx in range(11):
        key = f"L{idx}"
        up_layer = upstream["layers"][key]
        entry: dict[str, Any] = {
            "name": up_layer["name"],
            "winners": list(up_layer["winners"]),
        }
        if "watches" in up_layer:
            entry["watches"] = list(up_layer["watches"])
        entry["rejected_overlaps"] = list(up_layer["rejected_overlaps"])
        artifacts = [rel for rel in LAYER_ARTIFACT_CANDIDATES[key] if rel in repo_files_set]
        if key == "L6":
            living_adrs = sorted(
                rel
                for rel in repo_files_set
                if rel.startswith("docs/adr/ADR-") and rel.endswith(".md")
            )
            artifacts = list(dict.fromkeys([*artifacts, *living_adrs]))
        entry["repo_artifacts"] = artifacts
        layers[key] = entry

    mcp_lanes = {
        p.name.removesuffix(".mcp.json"): p.relative_to(repo_root).as_posix()
        for p in sorted((repo_root / ".claude" / "mcp-lanes").glob("*.mcp.json"))
    }
    entrypoints = {
        name: rel for name, rel in ENTRYPOINT_CANDIDATES.items() if rel in repo_files_set
    }

    return {
        "schema_version": "tier0.architecture-layer-manifest.v1",
        "repo_name": "noesis",
        "branch": branch,
        "python_version": python_version,
        "standalone_repo": True,
        "git_metadata": {
            "branch": branch,
            "is_git_repo": (repo_root / ".git").exists(),
            "vendored_skills_count": int(skills_lock["skills_count"]),
        },
        "risk_kernel": {
            "path": RISK_REL_PATH,
            "sha256": risk_sha,
        },
        "skills_lock": {
            "path": "UPSTREAM_SKILLS_LOCK.json",
            "skills_dir": ".claude/skills",
            "schema": skills_lock["schema"],
            "skills_count": int(skills_lock["skills_count"]),
        },
        "sota_starred_beyond_manifest": "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
        "source_of_truth_hierarchy": phil_doc["source_of_truth_hierarchy"],
        "spdx_license_firewall": [
            {"repo": e["repo"], "license": e["license"]}
            for e in upstream["rules"]["spdx_license_firewall"]
        ],
        "quality_maintenance_firewall": [
            {key: e[key] for key in ("repo", "distributions", "license", "category")}
            | {key: e[key] for key in ("repo_license_detected",) if key in e}
            for e in upstream["rules"]["quality_maintenance_firewall"]
        ],
        "safety_invariants": {
            "live_execution_enabled": False,
            "paper_only": True,
            "zero_self_invented_hooks": zero_hooks,
            "zero_yfinance_in_uv_lock": "yfinance" not in uv_lock_text.lower(),
            "zero_arbitrary_loc_caps": True,
            "prewall_pit_cutoff": "2026-10-15",
            "forbidden_live_ports": list(upstream["rules"]["forbidden_live_ports"]),
            "forbidden_live_hosts": list(upstream["rules"]["forbidden_live_hosts"]),
            "allowed_paper_venues": list(upstream["rules"]["allowed_paper_venues"]),
        },
        "mcp_parity": {
            "servers": sorted(mcp_root["mcpServers"].keys()),
            "transport": "stdio",
            "server_launch_modes": {
                "codebase-memory": "direct-binary",
                "edgartools": "uv-run-no-sync",
                "nautilus-engine": "uv-run-no-sync",
                "xerj": "direct-binary",
            },
            "config_files": [
                ".mcp.json",
                ".claude/settings.json",
                ".codex/config.toml",
                ".gemini/settings.json",
                "opencode.json",
                ".pi/mcp.json",
            ],
            "mcp_lanes": mcp_lanes,
        },
        "hosted_portals": [*HOSTED_PORTALS, *COMPANION_PORTALS],
        "adr_graph": adr_graph,
        "clean_sota_harness": clean_sota_harness,
        "layers": layers,
        "entrypoints": entrypoints,
        "repository_files": repo_files,
        "workstation_topology": {
            "active_repo": "~/noesis",
            "shared_manifests_root": "Z:\\sota-data\\manifests",
            "prewall_lake_root": "Z:\\sota-data\\prewall-lake",
            "workspaces_root": "Z:\\workspaces",
        },
    }


def _classify_skill_upstream_source(entry: dict[str, Any]) -> str:
    origin = str(entry.get("origin", "")).strip()
    if origin == "TIER0_GOVERNANCE_DIRECTIVE":
        return "tier0-upstream-directives"
    raw_repo = str(entry.get("upstream_repo") or entry.get("upstream") or "").strip()
    slug = raw_repo.removeprefix("https://github.com/").removeprefix("http://github.com/")
    slug = slug.rstrip("/")
    if slug in _UPSTREAM_QUALITY_EVAL_REPOS:
        return "upstream-quality-evals"
    return slug or "vendored"


def _parse_agent_skills(repo_root: Path) -> dict[str, list[str]]:
    agent_skills: dict[str, list[str]] = {}
    for path in sorted((repo_root / ".claude" / "agents").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = re.search(r"(?m)^skills:\s*\[([^\]]*)\]", text)
        parsed = (
            [item.strip() for item in match.group(1).split(",") if item.strip()] if match else []
        )
        agent_skills[path.stem] = parsed
    return agent_skills


def _parse_lane_curated_skills(repo_root: Path, cmd_rel_path: str) -> list[str]:
    text = (repo_root / cmd_rel_path).read_text(encoding="utf-8")
    match = re.search(r"(?m)^5\.\s+Curated skills\s*\(\d+\):\s*(.+?)\s*\(agents?:", text)
    if match is None:
        raise ValueError(f"Missing curated skills line in {cmd_rel_path}")
    return re.findall(r"`([a-z0-9-]+)`", match.group(1))


def _parse_orca_yaml(repo_root: Path) -> dict[str, str]:
    orca_path = repo_root / "orca.yaml"
    if not orca_path.is_file():
        raise ValueError("Missing orca.yaml")
    try:
        config = yaml.safe_load(orca_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid orca.yaml: {exc}") from exc
    if not isinstance(config, dict) or config.get("setupAgentStartupPolicy") != "wait-for-setup":
        raise ValueError("orca.yaml must wait for setup before starting the agent")
    scripts = config.get("scripts")
    if not isinstance(scripts, dict) or scripts.get("setup") != "bash scripts/bootstrap_env.sh":
        raise ValueError("orca.yaml scripts.setup must run the worktree bootstrap")
    if scripts.get("archive") != "bash scripts/archive_worktree_env.sh":
        raise ValueError("orca.yaml scripts.archive must run the worktree archive script")
    return {
        "setup_agent_startup_policy": config["setupAgentStartupPolicy"],
        "setup_script": scripts["setup"],
        "archive_script": scripts["archive"],
    }


# Parity only compares configs with each other, so pin the value: an MCP client must neither
# start a local engine nor send feedback. Errors omit the actual args, which can carry `--auth`.
_XERJ_MCP_ARGS = ("mcp", "--no-autostart", "--disable-feedback")


def _load_lane_mcp_servers(repo_root: Path, lane_rel_path: str) -> list[str]:
    lane_doc = json.loads((repo_root / lane_rel_path).read_text(encoding="utf-8"))
    mcp_servers = lane_doc["mcpServers"]
    xerj_spec = mcp_servers.get("xerj")
    if isinstance(xerj_spec, dict):
        xerj_env = xerj_spec.get("env")
        if isinstance(xerj_env, dict) and "XERJ_URL" in xerj_env:
            raise ValueError(
                f"{lane_rel_path} xerj entry must remain host-neutral (omit hardcoded XERJ_URL)"
            )
        if tuple(xerj_spec.get("args") or ()) != _XERJ_MCP_ARGS:
            raise ValueError(
                f"{lane_rel_path} xerj entry must launch with args {list(_XERJ_MCP_ARGS)}"
            )
    return sorted(mcp_servers.keys())


def _normalize_mcp_server_entry(
    spec: dict[str, Any], *, is_opencode: bool = False
) -> tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Normalize a single stdio MCP server entry to (command, args, sorted_env)."""
    if not isinstance(spec, dict):
        raise ValueError(f"MCP server entry must be a mapping: type={type(spec).__name__}")
    spec_keys = f"keys={sorted(spec.keys())}"
    if spec.get("enabled") is False or spec.get("disabled") is True:
        raise ValueError(
            f"MCP server entry must not be disabled (enabled=false/disabled=true): {spec_keys}"
        )
    transport = spec.get("type")
    if transport not in (None, "stdio", "local"):
        raise ValueError(
            f"MCP server entry must use stdio/local transport: {spec_keys} type={transport!r}"
        )
    if is_opencode:
        cmd_list = spec.get("command")
        if not isinstance(cmd_list, list) or not cmd_list:
            raise ValueError(f"OpenCode MCP entry must have non-empty command list: {spec_keys}")
        cmd = str(cmd_list[0])
        args = tuple(str(x) for x in cmd_list[1:])
        raw_env = spec.get("environment") or {}
    else:
        cmd = str(spec.get("command") or "")
        args = tuple(str(x) for x in (spec.get("args") or ()))
        raw_env = spec.get("env") or {}
    if not cmd:
        raise ValueError(f"MCP server entry missing command: {spec_keys}")
    if not isinstance(raw_env, dict):
        raise ValueError(
            f"MCP server entry env must be a mapping: {spec_keys} env_type={type(raw_env).__name__}"
        )
    env_items = tuple(sorted((str(k), str(v)) for k, v in raw_env.items()))
    return (cmd, args, env_items)


_CLAUDE_GATEKEEPER_REQUIRED_DISALLOWED = frozenset(
    {
        "Write",
        "Edit",
        "MultiEdit",
        "NotebookEdit",
        "Bash",
        "Agent",
        "mcp__nautilus-engine__stage_semi_auto_order_preset",
        "mcp__xerj__xerj_memory_store",
    }
)
_OMP_GATEKEEPER_PURE_INSPECTION_TOOLS = frozenset({"read", "find", "grep", "glob", "ast_grep"})
_CODEX_FORBIDDEN_AGENT_KEYS = frozenset(
    {"sandbox_mode", "approval_policy", "model_provider", "mcp_servers"}
)
_CODEX_REQUIRED_DISABLED_TOOLS: dict[str, tuple[str, ...]] = {
    "codebase-memory": ("delete_project", "index_repository", "ingest_traces", "manage_adr"),
    "xerj": (
        "xerj_autoindex_remove",
        "xerj_brain_link",
        "xerj_brain_unlink",
        "xerj_corpus_feedback",
        "xerj_field_report",
        "xerj_hub_ask",
        "xerj_hub_def",
        "xerj_hybrid_search",
        "xerj_memory_store",
        "xerj_search",
        "xerj_sources",
    ),
    "nautilus-engine": ("stage_semi_auto_order_preset",),
}
_ALLOWED_CLAUDE_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_OPENCODE_DEFAULT_MODEL: dict[str, str] = {
    "providerID": "google-ai-plan",
    "model": "gemini-4-neon",
}
_OPENCODE_DEFAULT_PROVIDERS: dict[str, Any] = {
    "omniroute": {
        "name": "OmniRoute Local Router (API-Key-Only Direct Models)",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {
            "encoding": "none",
            "baseURL": "http://127.0.0.1:20128/v1",
        },
        "models": {
            "openai/gpt-6.3-astra": {
                "name": "OmniRoute Direct GPT-6.3 Astra (API Key)",
                "limit": {"context": 200000, "output": 64000},
            },
            "anthropic/claude-opus-5-6": {
                "name": "OmniRoute Direct Claude Opus 5.6 (API Key)",
                "limit": {"context": 200000, "output": 64000},
            },
            "anthropic/claude-sonnet-5-6": {
                "name": "OmniRoute Direct Claude Sonnet 5.6 (API Key)",
                "limit": {"context": 200000, "output": 64000},
            },
            "anthropic/claude-opus-5-5": {
                "name": "OmniRoute Direct Claude Opus 5.5 (API Key)",
                "limit": {"context": 200000, "output": 64000},
            },
            "gemini/gemini-4-neon": {
                "name": "OmniRoute Direct Gemini 4 Neon (API Key)",
                "limit": {"context": 200000, "output": 64000},
            },
        },
    }
}
_OPENCODE_GATEKEEPER_READ_ONLY_BUILTINS: tuple[str, ...] = (
    "read",
    "grep",
    "glob",
    "list",
    "lsp",
    "todoread",
)
_OPENCODE_GATEKEEPER_MUST_BE_DENIED_ACTIONS: tuple[str, ...] = (
    "generate_image",
    "edit",
    "write",
    "shell",
    "bash",
    "subagent",
    "nautilus-engine_stage_semi_auto_order_preset",
    "codebase-memory_delete_project",
    "codebase-memory_index_repository",
    "codebase-memory_ingest_traces",
    "codebase-memory_manage_adr",
    "xerj_xerj_autoindex_remove",
    "xerj_xerj_brain_link",
    "xerj_xerj_brain_unlink",
    "xerj_xerj_corpus_feedback",
    "xerj_xerj_field_report",
    "xerj_xerj_hub_ask",
    "xerj_xerj_hub_def",
    "xerj_xerj_hybrid_search",
    "xerj_xerj_memory_store",
    "xerj_xerj_search",
    "xerj_xerj_sources",
    "edgartools_edgar_text_search",
    "webfetch",
    "websearch",
    "unknown_future_tool",
)


def _parse_markdown_frontmatter_and_body(path: Path) -> tuple[dict[str, Any], str]:
    """Parse leading YAML frontmatter and markdown body from an agent definition."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = re.match(r"\A---\n(.*?)\n---(?:\n(.*)|\Z)", text, re.DOTALL)
    if match is None:
        raise ValueError(f"Missing YAML frontmatter delimiters in {path}")
    parsed = yaml.safe_load(match.group(1))
    if not isinstance(parsed, dict):
        raise ValueError(f"YAML frontmatter must be a mapping in {path}")
    return parsed, (match.group(2) or "").strip()


def _parse_markdown_frontmatter(path: Path) -> dict[str, Any]:
    """Parse YAML frontmatter strictly between leading `---` delimiters."""
    fm, _body = _parse_markdown_frontmatter_and_body(path)
    return fm


def _parse_tool_list(raw: Any) -> list[str]:
    """Normalize YAML list or comma-separated tool declaration to a list of tool names."""
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    return []


def _toml_multiline_basic(value: str) -> str:
    """Serialize a multiline TOML basic string safely for tomllib round-trip."""
    escaped = value.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return f'"""\n{escaped}\n"""'


def _load_canonical_claude_agents(
    repo_root: Path,
) -> list[tuple[str, dict[str, Any], str, bool, bool]]:
    """Load sorted canonical `.claude/agents/*.md` specs with role flags."""
    claude_dir = repo_root / ".claude" / "agents"
    specs: list[tuple[str, dict[str, Any], str, bool, bool]] = []
    for path in sorted(claude_dir.glob("*.md")):
        role = path.stem
        fm, body = _parse_markdown_frontmatter_and_body(path)
        if fm.get("name") != role:
            raise ValueError(f"Claude agent name mismatch in {path.name}: {fm.get('name')!r}")
        if not str(fm.get("description") or "").strip():
            raise ValueError(f"Claude agent missing description in {path.name}")
        effort = str(fm.get("effort") or "").strip()
        if effort not in _ALLOWED_CLAUDE_EFFORTS:
            raise ValueError(
                f"Claude agent invalid/missing effort in {path.name}: {fm.get('effort')!r} "
                f"(expected one of {sorted(_ALLOWED_CLAUDE_EFFORTS)})"
            )
        max_turns = fm.get("maxTurns")
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns <= 0:
            raise ValueError(f"Claude agent invalid/missing maxTurns in {path.name}: {max_turns!r}")
        if not body:
            raise ValueError(f"Claude agent missing markdown body in {path.name}")
        tools = set(_parse_tool_list(fm.get("tools")))
        is_orchestrator = "Agent" in tools
        is_read_only = fm.get("permissionMode") == "plan" and not (
            tools & {"Edit", "Write", "Bash"}
        )
        specs.append((role, fm, body, is_orchestrator, is_read_only))
    return specs


def _render_codex_agent_toml(
    role: str,
    fm: dict[str, Any],
    body: str,
    *,
    model: str,
    reasoning_effort: str,
    is_read_only: bool,
) -> str:
    """Deterministically render `.codex/agents/<role>.toml` with zero parent-only keys."""
    desc = str(fm["description"]).strip()
    instructions = f"Follow canonical AGENTS.md.\n{body}"
    lines = [
        f"# Generated from .claude/agents/{role}.md by scripts/sync_manifest.py --write. "
        "Do not edit by hand.",
        f"name = {json.dumps(role)}",
        f"description = {json.dumps(desc)}",
        f"model = {json.dumps(model)}",
        f"model_reasoning_effort = {json.dumps(reasoning_effort)}",
        f"developer_instructions = {_toml_multiline_basic(instructions)}",
    ]
    if is_read_only:
        lines.extend(["", "[features]", "shell_tool = false"])
    return "\n".join(lines) + "\n"


def _render_omp_agent_markdown(
    role: str,
    fm: dict[str, Any],
    body: str,
    *,
    is_orchestrator: bool,
    is_read_only: bool,
    other_roles: list[str],
) -> str:
    """Deterministically render `.omp/agents/<role>.md` from canonical Claude role."""
    desc = str(fm["description"]).strip()
    thinking = str(fm["effort"]).strip()
    if is_read_only:
        tools = ["read", "find", "grep", "glob", "ast_grep"]
    elif is_orchestrator:
        tools = ["read", "find", "grep", "glob", "ast_grep", "edit", "write", "bash", "task"]
    else:
        tools = ["read", "find", "grep", "glob", "ast_grep", "edit", "write", "bash"]
    lines = [
        "---",
        f"name: {role}",
        f"description: {json.dumps(desc)}",
        "tools:",
        *[f"  - {tool}" for tool in tools],
    ]
    if is_orchestrator:
        lines.append("spawns:")
        lines.extend(f"  - {child}" for child in other_roles)
    lines.extend(
        [
            f"thinkingLevel: {thinking}",
            "---",
            "",
            f"<!-- Generated from .claude/agents/{role}.md by scripts/sync_manifest.py --write. "
            "Do not edit by hand. -->",
            "",
            "Follow canonical `AGENTS.md`.",
            "",
            body,
        ]
    )
    return "\n".join(lines) + "\n"


def eval_opencode_effective_permission(
    rules: list[dict[str, Any]],
    action: str,
    resource: str = "src/tier0_sota/risk.py",
) -> str:
    """Evaluate OpenCode V2 last-match-wins permission ruleset (global baseline is allow)."""
    effect = "allow"
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        r_action = str(rule.get("action") or "")
        r_resource = str(rule.get("resource") or "*")
        r_effect = str(rule.get("effect") or "")
        if not r_action or not r_effect:
            continue
        if fnmatch.fnmatchcase(action, r_action) and fnmatch.fnmatchcase(resource, r_resource):
            effect = r_effect
    return effect


def _expected_opencode_agent_deny_actions(
    fm: dict[str, Any], *, is_read_only: bool
) -> tuple[str, ...]:
    """Derive deterministic OpenCode V2 deny actions for non-read-only roles."""
    if is_read_only:
        return ("*",)
    disallowed = set(_parse_tool_list(fm.get("disallowedTools")))
    declared_servers = {
        tool.split("__")[1]
        for tool in _parse_tool_list(fm.get("tools"))
        if tool.startswith("mcp__") and len(tool.split("__")) >= 3
    }
    deny_actions: list[str] = []
    if "Agent" in disallowed:
        deny_actions.append("subagent")
    if "edgartools" not in declared_servers:
        deny_actions.append("edgartools_*")
    deny_actions.extend(
        tool.removeprefix("mcp__").replace("__", "_", 1)
        for tool in sorted(disallowed)
        if tool.startswith("mcp__")
    )
    return tuple(deny_actions)


def _expected_opencode_agent_permissions(
    fm: dict[str, Any], *, is_read_only: bool
) -> list[dict[str, str]]:
    """Derive deterministic OpenCode V2 permissions (default-deny + allowlist for reviewers)."""
    if not is_read_only:
        return [
            {"action": action, "resource": "*", "effect": "deny"}
            for action in _expected_opencode_agent_deny_actions(fm, is_read_only=False)
        ]

    # Fail-closed default-deny first, then explicit zero-wildcard inspection allowances.
    perms: list[dict[str, str]] = [
        {"action": "*", "resource": "*", "effect": "deny"},
        {"action": "read", "resource": "*", "effect": "allow"},
        {"action": "read", "resource": "*.env", "effect": "deny"},
        {"action": "read", "resource": "*.env.*", "effect": "deny"},
        {"action": "read", "resource": "*.env.example", "effect": "allow"},
        {"action": "read", "resource": "**/.config/fnox/**", "effect": "deny"},
        {"action": "read", "resource": "**/.config/tier0/**", "effect": "deny"},
    ]
    for builtin in _OPENCODE_GATEKEEPER_READ_ONLY_BUILTINS:
        if builtin != "read":
            perms.append({"action": builtin, "resource": "*", "effect": "allow"})
    for tool in _parse_tool_list(fm.get("tools")):
        if not tool.startswith("mcp__"):
            continue
        parts = tool.split("__", 2)
        if len(parts) != 3 or "*" in parts[1] or "*" in parts[2]:
            raise ValueError(
                f"Read-only OpenCode agent forbids wildcard/malformed MCP tool: {tool}"
            )
        perms.append({"action": f"{parts[1]}_{parts[2]}", "resource": "*", "effect": "allow"})
    return perms


def build_opencode_agents_v2(repo_root: Path) -> dict[str, Any]:
    """Deterministically build OpenCode V2 `agents` map from canonical `.claude/agents/*.md`."""
    specs = _load_canonical_claude_agents(repo_root)
    agents: dict[str, Any] = {}
    for role, fm, body, is_orchestrator, is_read_only in specs:
        entry: dict[str, Any] = {
            "description": str(fm["description"]).strip(),
            "mode": "primary" if is_orchestrator else "subagent",
            "steps": int(fm["maxTurns"]),
            "system": f"Follow canonical AGENTS.md.\n{body}",
        }
        perms = _expected_opencode_agent_permissions(fm, is_read_only=is_read_only)
        if perms:
            entry["permissions"] = perms
        agents[role] = entry
    return agents


def render_generated_runtime_agent_files(repo_root: Path) -> dict[Path, str]:
    """Render all generated per-runtime agent copies and V2 `opencode.json` from Claude source."""
    specs = _load_canonical_claude_agents(repo_root)
    all_roles = [role for role, *_ in specs]
    codex_cfg_path = repo_root / ".codex" / "config.toml"
    codex_cfg = (
        tomllib.loads(codex_cfg_path.read_text(encoding="utf-8"))
        if codex_cfg_path.is_file()
        else {}
    )
    codex_model = str(codex_cfg.get("model") or "gpt-6.3-astra")

    rendered: dict[Path, str] = {}
    for role, fm, body, is_orchestrator, is_read_only in specs:
        other_roles = [r for r in all_roles if r != role]
        role_effort = str(fm["effort"]).strip()
        # Codex and OMP do not register lane servers here. Preserve explicit exclusions
        # in the role instructions without adding parent-only MCP configuration.
        denied_mcp = [
            tool for tool in _parse_tool_list(fm.get("disallowedTools")) if tool.startswith("mcp__")
        ]
        if denied_mcp and not is_read_only:
            body += "\n- Never call " + ", ".join(f"`{tool}`" for tool in denied_mcp) + "."
        rendered[repo_root / ".codex" / "agents" / f"{role}.toml"] = _render_codex_agent_toml(
            role,
            fm,
            body,
            model=codex_model,
            reasoning_effort=role_effort,
            is_read_only=is_read_only,
        )
        rendered[repo_root / ".omp" / "agents" / f"{role}.md"] = _render_omp_agent_markdown(
            role,
            fm,
            body,
            is_orchestrator=is_orchestrator,
            is_read_only=is_read_only,
            other_roles=other_roles,
        )

    opencode_path = repo_root / "opencode.json"
    opencode_doc = json.loads(opencode_path.read_text(encoding="utf-8"))
    opencode_doc.pop("agent", None)
    opencode_doc.pop("plugin", None)
    opencode_doc.pop("instructions", None)
    opencode_doc.pop("provider", None)
    opencode_doc["model"] = dict(_OPENCODE_DEFAULT_MODEL)
    opencode_doc["providers"] = json.loads(json.dumps(_OPENCODE_DEFAULT_PROVIDERS))
    opencode_doc["agents"] = build_opencode_agents_v2(repo_root)
    rendered[opencode_path] = render_manifest_json(opencode_doc)
    return rendered


def _extract_opencode_mcp_servers(opencode_cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract V2 `mcp.servers` mapping from `opencode.json`, rejecting V1 flat maps."""
    mcp_obj = opencode_cfg.get("mcp")
    if not isinstance(mcp_obj, dict):
        raise ValueError("opencode.json missing V2 `mcp.servers` mapping")
    servers = mcp_obj.get("servers")
    if not isinstance(servers, dict):
        raise ValueError("opencode.json must use OpenCode V2 `mcp.servers` mapping")
    return servers


def _verify_mcp_config_parity(
    root_mcp: dict[str, Any],
    claude_cfg: dict[str, Any],
    codex_cfg: dict[str, Any],
    gemini_cfg: dict[str, Any],
    opencode_cfg: dict[str, Any],
    pi_cfg: dict[str, Any],
) -> dict[str, list[str]]:
    """Verify exact (command, args, env) parity across all 6 runtime MCP configs."""
    canonical_raw = root_mcp.get("mcpServers") or {}
    canonical = {name: _normalize_mcp_server_entry(spec) for name, spec in canonical_raw.items()}
    xerj_entry = canonical.get("xerj")
    if xerj_entry is not None and any(k == "XERJ_URL" for k, _ in xerj_entry[2]):
        raise ValueError(
            "Shared .mcp.json xerj entry must remain host-neutral (omit hardcoded XERJ_URL so "
            "macOS resolves :9200 and WSL2 supplies :19200 via host env/systemd)"
        )
    if xerj_entry is not None and xerj_entry[1] != _XERJ_MCP_ARGS:
        raise ValueError(
            f"Shared .mcp.json xerj entry must launch with args {list(_XERJ_MCP_ARGS)}"
        )
    claude_env = claude_cfg.get("env")
    if isinstance(claude_env, dict) and "XERJ_URL" in claude_env:
        raise ValueError(
            ".claude/settings.json top-level env must remain host-neutral (omit hardcoded XERJ_URL)"
        )
    raw_by_config: list[tuple[str, dict[str, Any], bool]] = [
        (".mcp.json", canonical_raw, False),
        (".claude/settings.json", claude_cfg.get("mcpServers") or {}, False),
        (".codex/config.toml", codex_cfg.get("mcp_servers") or {}, False),
        (".gemini/settings.json", gemini_cfg.get("mcpServers") or {}, False),
        ("opencode.json", _extract_opencode_mcp_servers(opencode_cfg), True),
        (".pi/mcp.json", pi_cfg.get("mcpServers") or {}, False),
    ]
    parity_names: dict[str, list[str]] = {}
    for cfg_name, servers_map, is_opencode in raw_by_config:
        normalized = {
            name: _normalize_mcp_server_entry(spec, is_opencode=is_opencode)
            for name, spec in servers_map.items()
        }
        if normalized != canonical:
            diffs: list[str] = []
            for srv_name in sorted(set(canonical) | set(normalized)):
                actual_entry = normalized.get(srv_name)
                expected_entry = canonical.get(srv_name)
                if actual_entry == expected_entry:
                    continue
                if actual_entry is None:
                    diffs.append(f"{srv_name}: missing_server")
                elif expected_entry is None:
                    diffs.append(f"{srv_name}: unexpected_server")
                else:
                    changed_fields: list[str] = []
                    if actual_entry[0] != expected_entry[0]:
                        changed_fields.append("command")
                    if actual_entry[1] != expected_entry[1]:
                        changed_fields.append("args")
                    if actual_entry[2] != expected_entry[2]:
                        actual_keys = sorted(k for k, _ in actual_entry[2])
                        expected_keys = sorted(k for k, _ in expected_entry[2])
                        changed_fields.append(f"env(keys={actual_keys} vs {expected_keys})")
                    diffs.append(f"{srv_name}: fields=[{', '.join(changed_fields)}]")
            raise ValueError(
                f"MCP config parity mismatch in {cfg_name} vs .mcp.json: {'; '.join(diffs)}"
            )
        parity_names[cfg_name] = sorted(servers_map.keys())
    return parity_names


def codex_normal_speed_default(config: Mapping[str, Any]) -> bool:
    """Both speed controls are independent and enabled by default upstream."""
    features = config.get("features")
    return (
        config.get("service_tier") == "default"
        and isinstance(features, Mapping)
        and features.get("fast_mode") is False
        and features.get("ultrafast_mode") is False
    )


def _is_nautilus_readonly_local_annotation(
    node: ast.expr | None,
    hints: Mapping[str, bool],
) -> bool:
    if isinstance(node, ast.Name):
        return bool(hints.get(node.id, False))
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
    if name != "ToolAnnotations":
        return False
    values = {kw.arg: kw.value.value for kw in node.keywords if isinstance(kw.value, ast.Constant)}
    return values.get("readOnlyHint") is True and values.get("openWorldHint") is False


def _discover_nautilus_registry_tools(repo_root: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Inspect scripts/nautilus_mcp_server.py AST (zero tool calls) for read-only vs write tools."""
    server_path = repo_root / "scripts" / "nautilus_mcp_server.py"
    tree = ast.parse(server_path.read_text(encoding="utf-8"))
    hints: dict[str, bool] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    hints[target.id] = _is_nautilus_readonly_local_annotation(node.value, hints)
    read_only: list[str] = []
    non_readonly: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for dec in node.decorator_list:
            func = dec.func if isinstance(dec, ast.Call) else dec
            if not (isinstance(func, ast.Attribute) and func.attr == "tool"):
                continue
            keywords = dec.keywords if isinstance(dec, ast.Call) else []
            annotations = next((kw.value for kw in keywords if kw.arg == "annotations"), None)
            if _is_nautilus_readonly_local_annotation(annotations, hints):
                read_only.append(node.name)
            else:
                non_readonly.append(node.name)
    if not read_only:
        raise ValueError("scripts/nautilus_mcp_server.py exposes no read-only local MCP tools")
    if non_readonly:
        raise ValueError(f"Unexpected non-read-only nautilus-engine tools: {non_readonly}")
    return tuple(sorted(set(read_only))), tuple(sorted(set(non_readonly)))


def _verify_nautilus_stager_surface_parity(
    repo_root: Path,
    root_mcp: dict[str, Any],
    claude_cfg: dict[str, Any],
    codex_cfg: dict[str, Any],
    gemini_cfg: dict[str, Any],
    opencode_cfg: dict[str, Any],
    pi_cfg: dict[str, Any],
) -> None:
    """Verify non-read-only nautilus-engine tools are closed across all 7 project surfaces."""
    read_only_tools, non_readonly_tools = _discover_nautilus_registry_tools(repo_root)
    # Keep the historical stager denied even for clients running older releases.
    non_ro_set = set(non_readonly_tools).union(_CODEX_REQUIRED_DISABLED_TOOLS["nautilus-engine"])
    ro_set = set(read_only_tools)

    lane_surfaces: list[tuple[str, dict[str, Any], bool]] = []
    for lane_rel in (
        ".claude/mcp-lanes/sim.mcp.json",
        ".claude/mcp-lanes/paper.mcp.json",
        ".claude/mcp-lanes/tv.mcp.json",
        ".claude/mcp-lanes/gate.mcp.json",
    ):
        lane_path = repo_root / lane_rel
        if not lane_path.is_file():
            raise ValueError(f"Missing {lane_rel} for scoped lane MCP parity")
        lane_cfg = json.loads(lane_path.read_text(encoding="utf-8"))
        lane_surfaces.append((lane_rel, lane_cfg.get("mcpServers") or {}, False))

    surfaces: list[tuple[str, dict[str, Any], bool]] = [
        (".mcp.json", root_mcp.get("mcpServers") or {}, False),
        (".claude/settings.json", claude_cfg.get("mcpServers") or {}, False),
        (".codex/config.toml", codex_cfg.get("mcp_servers") or {}, False),
        (".gemini/settings.json", gemini_cfg.get("mcpServers") or {}, False),
        ("opencode.json", _extract_opencode_mcp_servers(opencode_cfg), True),
        (".pi/mcp.json", pi_cfg.get("mcpServers") or {}, False),
        *lane_surfaces,
    ]
    for cfg_name, servers_map, is_opencode in surfaces:
        naut = servers_map.get("nautilus-engine")
        if not isinstance(naut, dict):
            raise ValueError(f"{cfg_name} missing nautilus-engine MCP server entry")
        _cmd, args, _env = _normalize_mcp_server_entry(naut, is_opencode=is_opencode)
        if "--read-only" not in args:
            raise ValueError(
                f"{cfg_name} nautilus-engine entry must launch with --read-only "
                f"to omit non-read-only registry tools {sorted(non_ro_set)}"
            )

    claude_deny = set(
        str(rule) for rule in (claude_cfg.get("permissions") or {}).get("deny", []) if rule
    )
    missing_claude_deny = sorted(
        f"mcp__nautilus-engine__{tool}"
        for tool in non_ro_set
        if f"mcp__nautilus-engine__{tool}" not in claude_deny
    )
    if missing_claude_deny:
        raise ValueError(
            f".claude/settings.json permissions.deny omits nautilus stager tool(s): "
            f"{missing_claude_deny}"
        )
    blocked_claude_ro = sorted(
        f"mcp__nautilus-engine__{tool}"
        for tool in ro_set
        if f"mcp__nautilus-engine__{tool}" in claude_deny
    )
    if blocked_claude_ro:
        raise ValueError(
            f".claude/settings.json permissions.deny blocks read-only nautilus tool(s): "
            f"{blocked_claude_ro}"
        )

    top_perms = opencode_cfg.get("permissions")
    if not isinstance(top_perms, list):
        raise ValueError("opencode.json missing top-level permissions array")
    leaked_oc = sorted(
        f"nautilus-engine_{tool}"
        for tool in non_ro_set
        if eval_opencode_effective_permission(top_perms, f"nautilus-engine_{tool}") != "deny"
    )
    if leaked_oc:
        raise ValueError(
            f"opencode.json top-level permissions must deny nautilus stager tool(s): {leaked_oc}"
        )
    blocked_oc_ro = sorted(
        f"nautilus-engine_{tool}"
        for tool in ro_set
        if eval_opencode_effective_permission(top_perms, f"nautilus-engine_{tool}") != "allow"
    )
    if blocked_oc_ro:
        raise ValueError(
            f"opencode.json top-level permissions block read-only nautilus tool(s): {blocked_oc_ro}"
        )


def _verify_codex_project_config(
    codex_cfg: dict[str, Any],
    *,
    required_nautilus_disabled: tuple[str, ...] | None = None,
) -> None:
    """Verify ADR-0033 Step 1: sandbox_mode, standard tier, omitted hooks, MCP disabled_tools."""
    if codex_cfg.get("sandbox_mode") != "workspace-write":
        raise ValueError(
            ".codex/config.toml must set top-level sandbox_mode='workspace-write' "
            f"(got {codex_cfg.get('sandbox_mode')!r})"
        )
    if not codex_normal_speed_default(codex_cfg):
        raise ValueError(
            ".codex/config.toml must use service_tier='default' with fast_mode=false "
            "and ultrafast_mode=false (ADR-0033)"
        )
    features = codex_cfg.get("features")
    if isinstance(features, dict) and "hooks" in features:
        raise ValueError(
            ".codex/config.toml must omit [features].hooks so upstream default preserves Orca hooks"
        )
    mcp_servers = codex_cfg.get("mcp_servers")
    if not isinstance(mcp_servers, dict):
        raise ValueError(".codex/config.toml missing [mcp_servers] tables")
    required_map = dict(_CODEX_REQUIRED_DISABLED_TOOLS)
    if required_nautilus_disabled is not None:
        required_map["nautilus-engine"] = tuple(
            sorted(set(required_map["nautilus-engine"]).union(required_nautilus_disabled))
        )
    for server_name, required_tools in required_map.items():
        srv = mcp_servers.get(server_name)
        raw_disabled = srv.get("disabled_tools") if isinstance(srv, dict) else None
        if not isinstance(raw_disabled, list) or not all(isinstance(t, str) for t in raw_disabled):
            raise ValueError(
                f".codex/config.toml [mcp_servers.{server_name}].disabled_tools must be a list[str]"
            )
        disabled = set(raw_disabled)
        missing = sorted(set(required_tools) - disabled)
        if missing:
            raise ValueError(
                f".codex/config.toml [mcp_servers.{server_name}].disabled_tools omits {missing}"
            )
    xerj_srv = mcp_servers.get("xerj")
    xerj_env_vars = (
        list(xerj_srv.get("env_vars", []))
        if isinstance(xerj_srv, dict) and isinstance(xerj_srv.get("env_vars"), list)
        else []
    )
    if "XERJ_URL" not in xerj_env_vars:
        raise ValueError(
            '.codex/config.toml [mcp_servers.xerj] must declare env_vars = ["XERJ_URL"] '
            "for host-neutral Mac (:9200) / WSL2 (:19200) Xerj resolution"
        )


def _verify_gemini_project_config(
    gemini_cfg: dict[str, Any],
    *,
    required_nautilus_disabled: tuple[str, ...] | None = None,
) -> None:
    """Verify .gemini/settings.json zero-hooks & 16-tool excludeTools parity with Codex."""
    if "hooks" in gemini_cfg:
        raise ValueError(
            ".gemini/settings.json must omit custom 'hooks' (zero_self_invented_hooks invariant)"
        )
    mcp_servers = gemini_cfg.get("mcpServers")
    if not isinstance(mcp_servers, dict):
        raise ValueError(".gemini/settings.json missing mcpServers mapping")
    required_map = dict(_CODEX_REQUIRED_DISABLED_TOOLS)
    if required_nautilus_disabled is not None:
        required_map["nautilus-engine"] = tuple(
            sorted(set(required_map["nautilus-engine"]).union(required_nautilus_disabled))
        )
    for server_name, required_tools in required_map.items():
        srv = mcp_servers.get(server_name)
        raw_excluded = srv.get("excludeTools") if isinstance(srv, dict) else None
        if not isinstance(raw_excluded, list) or not all(isinstance(t, str) for t in raw_excluded):
            raise ValueError(
                f".gemini/settings.json mcpServers.{server_name}.excludeTools must be a list[str]"
            )
        excluded = set(raw_excluded)
        missing = sorted(set(required_tools) - excluded)
        if missing:
            raise ValueError(
                f".gemini/settings.json mcpServers.{server_name}.excludeTools omits {missing}"
            )


def _verify_runtime_worker_parity(
    repo_root: Path,
    canonical_roles: list[str],
    opencode_cfg: dict[str, Any],
    *,
    forbidden_live_hosts: list[str] | None = None,
    codex_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify 9/9 worker role parity and paper-gatekeeper read-only posture across 4 runtimes."""
    expected_set = set(canonical_roles)
    if len(canonical_roles) != 9 or "paper-gatekeeper" not in expected_set:
        raise ValueError(
            f"Expected 9 canonical agent roles incl. paper-gatekeeper: {canonical_roles}"
        )

    if forbidden_live_hosts is None:
        upstream_doc = tomllib.loads((repo_root / "upstream-map.toml").read_text(encoding="utf-8"))
        live_hosts = [str(h) for h in upstream_doc.get("rules", {}).get("forbidden_live_hosts", [])]
    else:
        live_hosts = [str(h) for h in forbidden_live_hosts]

    # 1. Claude Code (.claude/agents/*.md) — strict YAML frontmatter allowlist + disallowedTools
    claude_dir = repo_root / ".claude" / "agents"
    claude_specs = _load_canonical_claude_agents(repo_root)
    claude_roles = [role for role, *_ in claude_specs]
    if claude_roles != canonical_roles:
        raise ValueError(f"Claude agent role drift: {claude_roles} != {canonical_roles}")
    canonical_by_role = {
        role: (fm, is_orchestrator, is_read_only)
        for role, fm, _body, is_orchestrator, is_read_only in claude_specs
    }
    claude_gk_fm = _parse_markdown_frontmatter(claude_dir / "paper-gatekeeper.md")
    claude_disallowed = set(_parse_tool_list(claude_gk_fm.get("disallowedTools")))
    claude_allowed = set(_parse_tool_list(claude_gk_fm.get("tools")))
    missing_disallowed = sorted(_CLAUDE_GATEKEEPER_REQUIRED_DISALLOWED - claude_disallowed)
    leaked_allowed = sorted(_CLAUDE_GATEKEEPER_REQUIRED_DISALLOWED & claude_allowed)
    if claude_gk_fm.get("permissionMode") != "plan" or missing_disallowed or leaked_allowed:
        raise ValueError(
            "Claude paper-gatekeeper.md frontmatter read-only violation: "
            f"permissionMode={claude_gk_fm.get('permissionMode')!r} "
            f"missing_disallowed={missing_disallowed} leaked_allowed={leaked_allowed}"
        )

    # 2. Codex (.codex/agents/*.toml) & Gemini (.gemini/settings.json) declarative parity
    nautilus_server_path = repo_root / "scripts" / "nautilus_mcp_server.py"
    required_nautilus_disabled: tuple[str, ...] | None = (
        _discover_nautilus_registry_tools(repo_root)[1] if nautilus_server_path.is_file() else None
    )
    if codex_cfg is not None:
        _verify_codex_project_config(
            codex_cfg, required_nautilus_disabled=required_nautilus_disabled
        )
    else:
        codex_cfg_path = repo_root / ".codex" / "config.toml"
        if codex_cfg_path.is_file():
            _verify_codex_project_config(
                tomllib.loads(codex_cfg_path.read_text(encoding="utf-8")),
                required_nautilus_disabled=required_nautilus_disabled,
            )
    gemini_cfg_path = repo_root / ".gemini" / "settings.json"
    if gemini_cfg_path.is_file():
        _verify_gemini_project_config(
            json.loads(gemini_cfg_path.read_text(encoding="utf-8")),
            required_nautilus_disabled=required_nautilus_disabled,
        )
    codex_dir = repo_root / ".codex" / "agents"
    if not codex_dir.is_dir():
        raise ValueError("Missing .codex/agents directory for Codex worker parity")
    codex_files = sorted(codex_dir.glob("*.toml"))
    codex_roles = sorted(p.stem for p in codex_files)
    if codex_roles != canonical_roles:
        raise ValueError(f"Codex agent role drift: {codex_roles} != {canonical_roles}")
    codex_gk_shell_disabled = False
    for path in codex_files:
        raw_text = path.read_text(encoding="utf-8")
        doc = tomllib.loads(raw_text)
        if doc.get("name") != path.stem:
            raise ValueError(f"Codex agent name mismatch in {path.name}: {doc.get('name')!r}")
        expected_effort = str(canonical_by_role[path.stem][0]["effort"]).strip()
        if doc.get("model_reasoning_effort") != expected_effort:
            raise ValueError(
                f"Codex agent {path.name} effort drift: "
                f"{doc.get('model_reasoning_effort')!r} != {expected_effort!r}"
            )
        forbidden_present = sorted(_CODEX_FORBIDDEN_AGENT_KEYS & set(doc.keys()))
        if forbidden_present:
            raise ValueError(
                f"Forbidden parent-only keys in Codex agent {path.name}: {forbidden_present}"
            )
        features = doc.get("features")
        if bool(doc.get("hooks")) or (isinstance(features, dict) and bool(features.get("hooks"))):
            raise ValueError(f"Forbidden hooks section in Codex agent {path.name}")
        for host in live_hosts:
            if host and host in raw_text:
                raise ValueError(f"Forbidden live endpoint reference in Codex agent {path.name}")
        if path.stem == "paper-gatekeeper":
            codex_gk_shell_disabled = (
                isinstance(features, dict) and features.get("shell_tool") is False
            )
    if not codex_gk_shell_disabled:
        raise ValueError("Codex paper-gatekeeper.toml must set [features] shell_tool = false")

    # 3. OpenCode (opencode.json -> V2 "agents", "providers", "plugins", "permissions")
    if (
        "agent" in opencode_cfg
        or "plugin" in opencode_cfg
        or "instructions" in opencode_cfg
        or "provider" in opencode_cfg
    ):
        raise ValueError(
            "opencode.json must use native V2 schema (agents, providers, plugins, mcp.servers; "
            "no legacy agent/plugin/instructions/provider keys)"
        )
    if opencode_cfg.get("model") != _OPENCODE_DEFAULT_MODEL:
        raise ValueError(
            f"opencode.json model drifted from canonical default: "
            f"{opencode_cfg.get('model')!r} != {_OPENCODE_DEFAULT_MODEL!r}"
        )
    if opencode_cfg.get("providers") != _OPENCODE_DEFAULT_PROVIDERS:
        raise ValueError(
            "opencode.json must define native V2 loopback providers.omniroute matching "
            "_OPENCODE_DEFAULT_PROVIDERS"
        )
    oc_agents = opencode_cfg.get("agents")
    if not isinstance(oc_agents, dict):
        raise ValueError("opencode.json missing canonical V2 'agents' object")
    oc_roles = sorted(str(k) for k in oc_agents)
    if oc_roles != canonical_roles:
        raise ValueError(f"OpenCode agent role drift: {oc_roles} != {canonical_roles}")
    for role_name, (role_fm, _is_orch, is_ro) in canonical_by_role.items():
        oc_role = oc_agents.get(role_name)
        if not isinstance(oc_role, dict):
            raise ValueError(f"OpenCode agent {role_name} must be an object")
        expected_steps = int(role_fm["maxTurns"])
        if oc_role.get("steps") != expected_steps:
            actual_steps = oc_role.get("steps")
            raise ValueError(
                f"OpenCode agent {role_name} steps drift: {actual_steps!r} != {expected_steps}"
            )
        expected_perms = _expected_opencode_agent_permissions(role_fm, is_read_only=is_ro)
        role_perms = oc_role.get("permissions")
        if expected_perms:
            if not isinstance(role_perms, list):
                raise ValueError(
                    f"OpenCode {role_name} must declare V2 permissions "
                    f"({len(expected_perms)} rules expected)"
                )
            if is_ro:
                if role_perms != expected_perms:
                    raise ValueError(
                        f"OpenCode read-only {role_name} permissions drifted from default-deny "
                        "allowlist generated from .claude/agents/"
                    )
                if not role_perms or role_perms[0] != {
                    "action": "*",
                    "resource": "*",
                    "effect": "deny",
                }:
                    raise ValueError(
                        f"OpenCode read-only {role_name} must start with default-deny (* -> deny)"
                    )
                wildcard_allows = [
                    str(rule.get("action") or "")
                    for rule in role_perms
                    if isinstance(rule, dict)
                    and rule.get("effect") == "allow"
                    and "*" in str(rule.get("action") or "")
                ]
                if wildcard_allows:
                    raise ValueError(
                        f"OpenCode read-only {role_name} forbids wildcard allow actions: "
                        f"{wildcard_allows}"
                    )
                leaked = [
                    action
                    for action in _OPENCODE_GATEKEEPER_MUST_BE_DENIED_ACTIONS
                    if eval_opencode_effective_permission(role_perms, action) != "deny"
                ]
                if leaked:
                    raise ValueError(
                        f"OpenCode read-only {role_name} permits restricted actions: {leaked}"
                    )
                if eval_opencode_effective_permission(role_perms, "read", ".env") != "deny":
                    raise ValueError(f"OpenCode read-only {role_name} must deny reading .env")
                home_posix = Path.home().as_posix()
                for restricted_target in (
                    f"{home_posix}/.config/fnox/live-age.txt",
                    "~/.config/fnox/age.txt",
                    f"{home_posix}/.config/tier0/vault.json",
                    "~/.config/tier0/vault.json",
                ):
                    if (
                        eval_opencode_effective_permission(role_perms, "read", restricted_target)
                        != "deny"
                    ):
                        raise ValueError(
                            f"OpenCode read-only {role_name} must deny restricted fnox/tier0 path"
                        )
                top_perms = opencode_cfg.get("permissions")
                if not isinstance(top_perms, list) or any(
                    eval_opencode_effective_permission(top_perms, "read", restricted_target)
                    != "deny"
                    for restricted_target in (
                        f"{home_posix}/.config/fnox/live-age.txt",
                        f"{home_posix}/.config/tier0/vault.json",
                    )
                ):
                    raise ValueError(
                        "opencode.json top-level permissions must deny **/.config/fnox/** "
                        "and **/.config/tier0/**"
                    )
                if (
                    eval_opencode_effective_permission(role_perms, "read", "src/tier0_sota/risk.py")
                    != "allow"
                ):
                    raise ValueError(f"OpenCode read-only {role_name} must allow repo file reads")
            else:
                expected_role_denies = _expected_opencode_agent_deny_actions(
                    role_fm, is_read_only=False
                )
                role_denied = {
                    str(rule.get("action") or "")
                    for rule in role_perms
                    if isinstance(rule, dict) and str(rule.get("effect") or "") == "deny"
                }
                missing_role_denies = sorted(set(expected_role_denies) - role_denied)
                if missing_role_denies:
                    raise ValueError(
                        f"OpenCode {role_name} missing required V2 deny rules: "
                        f"{missing_role_denies}"
                    )

    # 4. OMP / oh-my-pi (.omp/agents/*.md) — pure inspection read-only built-in allowlist
    omp_dir = repo_root / ".omp" / "agents"
    if not omp_dir.is_dir():
        raise ValueError("Missing .omp/agents directory for OMP worker parity")
    omp_files = sorted(omp_dir.glob("*.md"))
    omp_roles = sorted(p.stem for p in omp_files)
    if omp_roles != canonical_roles:
        raise ValueError(f"OMP agent role drift: {omp_roles} != {canonical_roles}")
    omp_gk_tools: list[str] = []
    for path in omp_files:
        raw_text = path.read_text(encoding="utf-8")
        fm = _parse_markdown_frontmatter(path)
        if fm.get("name") != path.stem:
            raise ValueError(f"OMP agent name mismatch in {path.name}: {fm.get('name')!r}")
        if not str(fm.get("description") or "").strip():
            raise ValueError(f"OMP agent missing description in {path.name}")
        expected_thinking = str(canonical_by_role[path.stem][0]["effort"]).strip()
        if fm.get("thinkingLevel") != expected_thinking:
            raise ValueError(
                f"OMP agent {path.name} thinkingLevel drift: "
                f"{fm.get('thinkingLevel')!r} != {expected_thinking!r}"
            )
        if bool(fm.get("hooks")):
            raise ValueError(f"Forbidden hooks key in OMP agent {path.name}")
        for host in live_hosts:
            if host and host in raw_text:
                raise ValueError(f"Forbidden live endpoint reference in OMP agent {path.name}")
        spawns = fm.get("spawns")
        if path.stem != "tier0-grand-central" and spawns:
            raise ValueError(f"Non-orchestrator OMP agent {path.name} must not declare spawns")
        if path.stem == "paper-gatekeeper":
            omp_gk_tools = _parse_tool_list(fm.get("tools"))
            non_ro_tools = sorted(set(omp_gk_tools) - _OMP_GATEKEEPER_PURE_INSPECTION_TOOLS)
            if not omp_gk_tools or non_ro_tools:
                raise ValueError(
                    "OMP paper-gatekeeper.md tools must be a non-empty pure inspection subset of "
                    f"READ_ONLY_TOOL_NAMES: tools={omp_gk_tools} non_ro={non_ro_tools}"
                )

    total = len(canonical_roles)
    return {
        "canonical_roles": canonical_roles,
        "claude_agents": f"{len(claude_roles)}/{total}",
        "codex_agents": f"{len(codex_roles)}/{total}",
        "opencode_agents": f"{len(oc_roles)}/{total}",
        "omp_agents": f"{len(omp_roles)}/{total}",
        "generated_from_claude_source": True,
        "paper_gatekeeper_read_only_enforced": True,
        "paper_gatekeeper_enforcement": {
            "claude": (
                "explicit read-only tools allowlist (0 wildcards) + 20 disallowedTools + "
                "permissionMode=plan + effort=xhigh + maxTurns=25"
            ),
            "codex": (
                "session --sandbox read-only --strict-config "
                "-c mcp_servers.edgartools.enabled=false + agent [features] shell_tool=false + "
                "model_reasoning_effort=xhigh + project .codex/config.toml disabled_tools "
                "(16 MCP write/off-node tools)"
            ),
            "opencode": (
                "V2 agents.paper-gatekeeper.permissions default-deny (* -> deny) + explicit "
                "zero-wildcard read-only inspection allowlist (6 built-ins with .env, "
                "**/.config/fnox/**, and **/.config/tier0/** denied + 32 local read-only MCP "
                "tools; blocks generate_image, edit, shell, subagent, webfetch, websearch, "
                "edgartools_*, write/off-node MCP & unknown tools) + steps=25"
            ),
            "omp": (
                f"isReadOnlyAgent=true (tools={','.join(omp_gk_tools)} subset of "
                "READ_ONLY_TOOL_NAMES, thinkingLevel=xhigh; use `just omp-review` "
                "`--no-tools --tools read,grep,glob` for zero-MCP read-only reviews)"
            ),
            "pi": (
                "just review-pi: pi -p --mode json --no-session --approve --exclude-tools "
                "blocking edit, write, bash, mcp__edgartools__*, and 16 MCP write/off-node tools"
            ),
            "gemini": (
                "just review-gemini: gemini --approval-mode plan --sandbox "
                "--allowed-mcp-server-names codebase-memory,nautilus-engine,xerj"
            ),
            "antigravity": (
                "just review-agy: agy --mode plan --sandbox --model gemini-pro-orchestrator-neon "
                '--settings \'{"orchestrator":{"planner":"gemini-4-neon-xhigh",'
                '"executor":"gemini-4-hydrogen-high"}}\' '
                '--output-format text -p="<prompt>"'
            ),
        },
    }


def build_llm_harness_manifest(
    repo_root: Path = REPO_ROOT,
    *,
    _shared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive LLM_HARNESS_MANIFEST.json deterministically from live repo harness configs."""
    shared = _shared if _shared is not None else {}
    skills_lock = shared.setdefault(
        "skills_lock",
        json.loads((repo_root / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8")),
    )
    root_mcp = shared.setdefault(
        "mcp_root", json.loads((repo_root / ".mcp.json").read_text(encoding="utf-8"))
    )
    claude_cfg = json.loads((repo_root / ".claude" / "settings.json").read_text(encoding="utf-8"))
    gemini_cfg = json.loads((repo_root / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    opencode_cfg = json.loads((repo_root / "opencode.json").read_text(encoding="utf-8"))
    pi_cfg = json.loads((repo_root / ".pi" / "mcp.json").read_text(encoding="utf-8"))
    if (repo_root / ".omp" / "mcp.json").exists():
        raise ValueError("Duplicate .omp/mcp.json must stay absent (6/6 MCP parity per ADR-0033)")
    codex_cfg = tomllib.loads((repo_root / ".codex" / "config.toml").read_text(encoding="utf-8"))
    phil_doc = shared.setdefault(
        "phil_doc", json.loads(PHILOSOPHY_MANIFEST_PATH.read_text(encoding="utf-8"))
    )
    claude_md_text = (repo_root / "CLAUDE.md").read_text(encoding="utf-8").strip()
    upstream_cfg = shared.setdefault(
        "upstream", tomllib.loads((repo_root / "upstream-map.toml").read_text(encoding="utf-8"))
    )
    orca_cfg = _parse_orca_yaml(repo_root)
    zero_hooks = shared.setdefault("zero_hooks", _check_zero_hooks(repo_root))
    branch = shared.setdefault("branch", _detect_branch(repo_root))

    agent_skills = _parse_agent_skills(repo_root)
    agent_roles = sorted(agent_skills.keys())
    governance_spine_skills = list(agent_skills.get("tier0-grand-central", []))

    lane_specs: dict[str, dict[str, Any]] = {
        "sim-backtest": {
            "command": ".claude/commands/lane-sim.md",
            "mcp_lane": ".claude/mcp-lanes/sim.mcp.json",
            "mcp_servers": _load_lane_mcp_servers(repo_root, ".claude/mcp-lanes/sim.mcp.json"),
            "agent_roles": ["pit-data-engineer", "quant-falsifier"],
            "curated_skills": _parse_lane_curated_skills(repo_root, ".claude/commands/lane-sim.md"),
            "upstream_gates": [
                "just test tests/test_core_engine.py",
                "just z3",
                "just mcp-smoke",
                "just ast",
            ],
            "primary_scripts": [
                "scripts/launch_clean_lanes.ps1",
                "scripts/nautilus_mcp_server.py",
                "scripts/run_compounding_reflection.py",
                "scripts/run_sim_backtest_tearsheet_suite.py",
                "scripts/generate_ml4t_and_shap_tearsheets.py",
                "scripts/build_persymbol_e2e_manifest.py",
                "scripts/build_persymbol_mtf_playback_manifest.py",
                "evals/formal_risk_z3.py",
            ],
            "manifest_artifacts": [
                "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
                "ARCHITECTURE_MANIFEST.json",
                "Z:\\sota-data\\manifests",
            ],
        },
        "paper": {
            "command": ".claude/commands/lane-paper.md",
            "mcp_lane": ".claude/mcp-lanes/paper.mcp.json",
            "mcp_servers": _load_lane_mcp_servers(repo_root, ".claude/mcp-lanes/paper.mcp.json"),
            "agent_roles": [
                "paper-farm-operator",
                "observability-operator",
                "memory-rag-evolution",
            ],
            "curated_skills": _parse_lane_curated_skills(
                repo_root, ".claude/commands/lane-paper.md"
            ),
            "upstream_gates": [
                "just test tests/test_live_automation.py",
                "pwsh -NoProfile -File scripts/run_live_paper_farm.ps1 -Mode preflight",
                "just preflight",
                "pwsh -NoProfile -File scripts/grand_reset/verify_grand_reset.ps1",
            ],
            "primary_scripts": [
                "justfile (just paper-farm)",
                "src/tier0_sota/live/tca_parity.py",
                "scripts/generate_1000rpm_lossless_manifest.py",
                "scripts/run_live_paper_farm.ps1",
                "scripts/launch_clean_lanes.ps1",
                "scripts/setup_clean_ecosystem.ps1",
            ],
            "manifest_artifacts": [
                "Z:\\sota-data\\manifests\\1000rpm_lossless_workflow_manifest.json",
                "Z:\\sota-data\\manifests\\paper_farm_live_performance_manifest.json",
                "Z:\\sota-data\\manifests\\finos_paper_farm_performance.json",
                "Z:\\sota-data\\manifests\\live_whole_market_movers_manifest.json",
                "Z:\\sota-data\\manifests\\live_lane_order_preset_bundle.json",
                "Z:\\sota-data\\manifests\\paper_farm_execution_status.json",
                "Z:\\sota-data\\manifests\\paper_lane_{pa1,pa2,pa3}.duckdb",
            ],
        },
        "half-auto-tv": {
            "command": ".claude/commands/lane-tv.md",
            "mcp_lane": ".claude/mcp-lanes/tv.mcp.json",
            "mcp_servers": _load_lane_mcp_servers(repo_root, ".claude/mcp-lanes/tv.mcp.json"),
            "agent_roles": ["tv-pine-specialist"],
            "curated_skills": _parse_lane_curated_skills(repo_root, ".claude/commands/lane-tv.md"),
            "upstream_gates": [
                "just tv-e2e",
                "just test tests/test_tv_automation.py",
                "just mcp-smoke",
                "just ast",
            ],
            "primary_scripts": [
                "scripts/tv_console.ps1",
                "scripts/tv_console.sh",
                "scripts/nautilus_mcp_server.py",
            ],
            "paper_confirm_entrypoint": "just tv-confirm-paper",
            "paper_confirm_api": (
                "src/tier0_sota/live/execution.py::submit_confirmed_tv_preset_paper"
            ),
            "live_confirm_entrypoint": "just tv-confirm-live",
            "live_confirm_api": (
                "src/tier0_sota/live/execution.py::submit_confirmed_tv_preset_live"
            ),
            "live_confirm_venue": "ALPACA_LIVE_PRO_LINE_1000",
            "paper_only": True,
            "live_execution_enabled": False,
            "paper_farm_combined_rpm": 6000,
            "paper_farm_exit_reserve_rpm": 600,
            "stage5_sandbox_spec_venue": "ALPACA_LIVE_PRO_LINE_1000",
            "stage5_sandbox_spec_rpm": 1000,
            "stage5_sandbox_spec_status": "ADR_0029_TIERS_1_2_STANDING_TIER3_GATED",
            "manifest_artifacts": [
                "Z:\\sota-data\\manifests\\tv_sota_pack\\live_half_auto_tickets.json",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\LIVE_HALF_AUTO_ORDER_TICKETS.md",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\tv_order_presets.json",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\TV_ORDER_PRESET_CARDS.md",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\tier0_sota_tv_movers_first_live.txt",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\finos_tv_cockpit.json",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\tv_compounding_manifest.json",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\staged_scan_presets.json",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\staged_tv_presets.json",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\tv_half_auto_audit.duckdb",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\tv_staged_presets.parquet",
                "Z:\\sota-data\\manifests\\tv_sota_pack\\tier0_pure_upstream_sota_24x5.pine",
                "Z:\\sota-data\\manifests\\staged_tv_presets.json",
            ],
        },
        "live": {
            "command": ".claude/commands/lane-live.md",
            "mcp_lane": ".claude/mcp-lanes/gate.mcp.json",
            "mcp_servers": _load_lane_mcp_servers(repo_root, ".claude/mcp-lanes/gate.mcp.json"),
            "agent_roles": ["paper-gatekeeper", "code-intel-redteam"],
            "curated_skills": _parse_lane_curated_skills(
                repo_root, ".claude/commands/lane-live.md"
            ),
            "upstream_gates": [
                "just check",
                "just adr-check",
                "just fnox-check",
                "just docs-build",
                "just live-self-check",
                "just live-telemetry",
                "just live-tier3",
                "prek run --all-files",
                "zizmor --offline --persona=pedantic .",
                "pwsh -NoProfile -File scripts/grand_reset/verify_grand_reset.ps1",
            ],
            "primary_scripts": [
                "scripts/live_release.sh",
                "src/tier0_sota/live/runner.py",
                "src/tier0_sota/live/merit.py",
                "scripts/generate_1000rpm_lossless_manifest.py",
                "evals/formal_risk_z3.py",
                "evals/tier0_inspect_eval.py",
                "scripts/sync_manifest.py",
                "scripts/grand_reset/verify_grand_reset.ps1",
            ],
            "adr_0029_tiers": {
                "venue_profile": "ALPACA_LIVE_PRO_LINE_1000",
                "fnox_profile": "live",
                "live_execution_enabled_default": False,
                "tier1_unattended": [
                    "just live-telemetry",
                    "just live-self-check",
                    "just live-up",
                    "just live-down",
                ],
                "tier2_operator_confirmed": ["just tv-confirm-live"],
                "tier3_merit_gated": ["just live-tier3", "src/tier0_sota/live/merit.py"],
                "hard_refused_venues": ["IBKR_LIVE_3000", "ALPACA_LIVE_ELITE_SMART_ROUTER"],
                "forbidden_live_ports": [4001, 7496, 8798, 8796],
            },
            "manifest_artifacts": [
                "ARCHITECTURE_MANIFEST.json",
                "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
                "LLM_HARNESS_MANIFEST.json",
                "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
                "Z:\\sota-data\\manifests\\live_account_tier1_telemetry_manifest.json",
                "Z:\\sota-data\\manifests\\1000rpm_lossless_workflow_manifest.json",
                "Z:\\sota-data\\live\\manifests\\lossless_coverage_manifest.json",
                "Z:\\sota-data\\live\\manifests\\live_promotion_state.json",
            ],
        },
    }

    skills_entries = skills_lock.get("skills", [])
    locked_skills = {str(item["skill"]) for item in skills_entries}
    skills_by_source: dict[str, int] = {}
    for item in skills_entries:
        src = _classify_skill_upstream_source(item)
        skills_by_source[src] = skills_by_source.get(src, 0) + 1

    lane_covered: set[str] = set(governance_spine_skills)
    for lane in lane_specs.values():
        lane_covered.update(lane["curated_skills"])
    unknown_lane_skills = sorted(lane_covered - locked_skills)
    missing_lane_skills = sorted(locked_skills - lane_covered)
    if unknown_lane_skills or missing_lane_skills:
        raise ValueError(
            "Lane skill curation mismatch: "
            f"unknown={unknown_lane_skills} missing={missing_lane_skills}"
        )

    agent_covered: set[str] = set()
    for role_skills in agent_skills.values():
        agent_covered.update(role_skills)
    unknown_agent_skills = sorted(agent_covered - locked_skills)
    missing_agent_skills = sorted(locked_skills - agent_covered)
    if unknown_agent_skills or missing_agent_skills:
        raise ValueError(
            "Agent skill curation mismatch: "
            f"unknown={unknown_agent_skills} missing={missing_agent_skills}"
        )

    all_portals = [*HOSTED_PORTALS, *COMPANION_PORTALS]
    mcp_configs = _verify_mcp_config_parity(
        root_mcp, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
    )
    _verify_nautilus_stager_surface_parity(
        repo_root, root_mcp, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
    )
    runtime_worker_parity = _verify_runtime_worker_parity(
        repo_root,
        agent_roles,
        opencode_cfg,
        forbidden_live_hosts=list(upstream_cfg.get("rules", {}).get("forbidden_live_hosts", [])),
        codex_cfg=codex_cfg,
    )

    return {
        "schema_version": "tier0.llm-harness-manifest.v1",
        "repo_name": "noesis",
        "future_flagship_name": "noesis",
        "branch": branch,
        "ssot_entrypoints": {
            "canonical_agents_md": "AGENTS.md",
            "claude_md_pointer": claude_md_text,
            "gemini_context_file_names": list(gemini_cfg.get("context", {}).get("fileName", [])),
            "opencode_agents_md_discovery": "native",
            "agy_skills_config": ".agents/skills.json",
            "agy_non_authoritative_companion_rule": ".agents/rules/project-charter.md",
            "orca_config": "orca.yaml",
            "philosophy_manifest": "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
            "architecture_manifest": "ARCHITECTURE_MANIFEST.json",
            "sota_starred_manifest": "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
        },
        "supported_runtimes": [
            "Codex",
            "Claude Code",
            "Gemini CLI",
            "OpenCode",
            "Antigravity",
            "Orca",
            "oh-my-pi",
            "pi",
        ],
        "source_of_truth_hierarchy": phil_doc["source_of_truth_hierarchy"],
        "meta_convergence_practice": upstream_cfg.get("meta_convergence_practice", {}),
        "zero_self_invented_hooks": zero_hooks,
        "orca_practice": {
            "config_file": "orca.yaml",
            "workspaces_dir": "Z:\\workspaces",
            "wsl_workspaces_dir": "~/workspaces",
            "wsl_legacy_workspaces_dir": "/mnt/z/workspaces",
            "wsl_ext4_vhdx_path": "Z:\\WSL\\Noesis-SOTA\\ext4.vhdx",
            "wsl_orca_serve_endpoint": "127.0.0.1:16768",
            "wsl_orca_serve_profile": "~/.config/orca",
            "windows_orca_desktop_port": 6770,
            "windows_orca_desktop_paired_to": "127.0.0.1:16768",
            "wsl_orca_gui_profile": "~/.config/orca-wsl-gui",
            "wsl_orca_gui_retired": True,
            "wsl_orca_gui_network_pairings": 0,
            "wsl_orca_remote_pairing_command": (
                'ORCA_USER_DATA_PATH="$HOME/.config/orca" orca-ide pair '
                "--address <TAILSCALE_HOST>:6768"
            ),
            "wsl_orca_phone_relay_command": (
                'ORCA_USER_DATA_PATH="$HOME/.config/orca" orca-ide pair --mobile --relay'
            ),
            "browser_capability": "browser.headless.v1",
            "agent_permission_default": "full-access",
            "worktree_base_path_command": (
                "orca project setup-update --setup <setup-id> --worktree-base-path $HOME/workspaces"
            ),
            "setup_agent_startup_policy": orca_cfg["setup_agent_startup_policy"],
            "setup_script": orca_cfg["setup_script"],
            "setup_script_path": "scripts/bootstrap_env.sh",
            "archive_script": orca_cfg["archive_script"],
            "archive_script_path": "scripts/archive_worktree_env.sh",
            "official_upstream_orca_hooks_only": True,
            "zero_self_invented_hooks": zero_hooks,
            "hooks_policy": (
                "Preserve official user-scope upstream native hooks/plugins in $HOME "
                "(Orca ~/.orca/agent-hooks/*, OpenCode V2 orca-opencode-status.js, "
                "Pi orca-agent-status.ts, AGY ~/.gemini/config/hooks.json) while keeping "
                "superpowers disabled and zero custom repo runtime hooks."
            ),
            "governance_spine_agent": "tier0-grand-central",
            "governance_spine_skills": governance_spine_skills,
            "cli_verification_commands": [
                "orca status --json",
                "orca vm env doctor --json",
                "orca skills list",
                "orca agent installed --json",
                "orca agent hooks status --json",
            ],
        },
        "agent_roles": agent_roles,
        "agent_skills": agent_skills,
        "runtime_worker_parity": runtime_worker_parity,
        "upstream_native_hooks": {
            "zero_custom_repo_hooks": zero_hooks,
            "superpowers_disabled": True,
            "clean_legacy_hooks_script": "scripts/grand_reset/clean_legacy_hooks.sh",
            "orca": {
                "version": "1.4.288",
                "hook_root": "~/.orca/agent-hooks",
                "claude_hooks_count": 16,
                "codex_hooks_count": 9,
                "antigravity_hooks_path": "~/.gemini/config/hooks.json",
                "antigravity_hooks_count": 5,
                "opencode_plugin_path": "~/.config/opencode/plugins/orca-opencode-status.js",
                "pi_extension_path": "~/.pi/agent/extensions/orca-agent-status.ts",
            },
            "omp": {
                "version": "19.6.0",
                "upstream_package": "can1357/oh-my-pi",
                "distinct_from_banned_overlays": [
                    "oh-my-claudecode",
                    "oh-my-codex",
                    "oh-my-opencode",
                ],
                "repo_hooks_banned": [".omp/hooks*"],
            },
            "opencode": {
                "version": "2.5.1",
                "schema": "v2",
                "repo_plugins": [],
                "standalone_cli_inspected": "oh-my-opencode@5.1.86 / omo-ai@5.1.86",
            },
            "pi": {
                "version": "1.9.0",
                "extension": "~/.pi/agent/extensions/orca-agent-status.ts",
            },
            "antigravity": {
                "cli_version": "1.5.30",
                "hooks_config": "~/.gemini/config/hooks.json",
                "cli_settings_path": "~/.gemini/antigravity-cli/settings.json",
                "default_model": "gemini-pro-orchestrator-neon",
                "orchestrator_planner": "gemini-4-neon (xhigh)",
                "orchestrator_executor": "gemini-4-hydrogen (high)",
                "mcp_config_path": "~/.gemini/config/mcp_config.json",
                "skills_config_path": "~/.gemini/config/skills.json",
                "zero_copy_skills_config": ".agents/skills.json",
            },
        },
        "cross_session_messaging": {
            "tier1_cross_runtime": {
                "runtime": "orca",
                "version": "1.4.288",
                "endpoint": "127.0.0.1:16768",
                "cli": "orca orchestration",
                "primitives": [
                    "run-create",
                    "task-create",
                    "worker-start",
                    "send",
                    "ask",
                    "reply",
                    "inbox",
                    "gate-create",
                ],
                "federation_capabilities": [
                    "orchestration.federation.v1",
                    "orchestration.federation-control-mail.v1",
                    "orchestration.federation-lifecycle-settlement.v1",
                    "orchestration.federation-structured-read.v1",
                    "orchestration.federation-fleet-snapshot.v1",
                    "orchestration.federation-release-archive.v1",
                ],
                "terminal_send_reserved_for_shells": True,
            },
            "tier2_intra_family": {
                "claude_code": {
                    "version": "2.1.354",
                    "agent_teams_env": "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1",
                    "subagent_model": claude_cfg["env"]["CLAUDE_CODE_SUBAGENT_MODEL"],
                    "messaging_socket_env": "CLAUDE_CODE_MESSAGING_SOCKET",
                    "teams_dir": "~/.claude/teams",
                },
                "codex": {
                    "version": "0.177.3",
                    "feature": "multi_agent_v2",
                },
                "antigravity": {
                    "mechanism": "/swarm",
                    "conversations_rpc": "ConversationService/ListConversations",
                    "default_model": "gemini-pro-orchestrator-neon",
                    "acp_command": "agy acp --stdio --sandbox --process-per-session",
                    "workflow_tool": "run_workflow",
                },
                "oh_my_pi": {
                    "version": "19.6.0",
                    "primitives": ["task", "wait", "--from-claude", "--from-codex"],
                },
                "opencode": {
                    "version": "2.5.1",
                    "cli": "opencode run --agent",
                },
            },
            "tier3_shared_spine": {
                "xerj_url": "http://127.0.0.1:19200/",
                "codebase_memory_mcp": "6/6",
                "mlflow_url": "http://127.0.0.1:15000/",
                "disk_z_manifests_dir": "Z:\\sota-data\\manifests",
                "github_prs": "gh pr list",
            },
        },
        "lead_lanes_topology": {
            "control_plane": {
                "governance_spine_role": "tier0-grand-central",
                "agy_swarm_coordinator": "Antigravity /swarm",
                "orca_orchestration": "127.0.0.1:16768",
                "claude_main_lead": "~/noesis (main)",
            },
            "worktree_base_path": "~/workspaces",
            "lanes": {
                "sim-backtest": {
                    "command": ".claude/commands/lane-sim.md",
                    "mcp_profile": ".claude/mcp-lanes/sim.mcp.json",
                    "agent_roles": ["pit-data-engineer", "quant-falsifier"],
                },
                "paper": {
                    "command": ".claude/commands/lane-paper.md",
                    "mcp_profile": ".claude/mcp-lanes/paper.mcp.json",
                    "agent_roles": [
                        "paper-farm-operator",
                        "observability-operator",
                        "memory-rag-evolution",
                    ],
                },
                "half-auto-tv": {
                    "command": ".claude/commands/lane-tv.md",
                    "mcp_profile": ".claude/mcp-lanes/tv.mcp.json",
                    "agent_roles": ["tv-pine-specialist"],
                },
                "live": {
                    "command": ".claude/commands/lane-live.md",
                    "mcp_profile": ".claude/mcp-lanes/gate.mcp.json",
                    "agent_roles": ["paper-gatekeeper", "code-intel-redteam"],
                },
            },
        },
        "compounding_lanes": lane_specs,
        "mcp_servers": {
            "transport": "stdio",
            "server_launch_modes": {
                "codebase-memory": "direct-binary",
                "edgartools": "uv-run-no-sync",
                "nautilus-engine": "uv-run-no-sync",
                "xerj": "direct-binary",
            },
            "canonical_servers": root_mcp["mcpServers"],
            "parity_configs": mcp_configs,
            "parity_fields_verified": ["command", "args", "env"],
            "parity_count": f"{len(mcp_configs)}/{len(mcp_configs)}",
        },
        "skills_summary": {
            "lock_file": "UPSTREAM_SKILLS_LOCK.json",
            "skills_dir": ".claude/skills",
            "skills_count": int(skills_lock["skills_count"]),
            "lane_coverage": f"{len(lane_covered)}/{len(locked_skills)}",
            "agent_coverage": f"{len(agent_covered)}/{len(locked_skills)}",
            "unmapped_skills": missing_lane_skills,
            "by_upstream_source": dict(sorted(skills_by_source.items())),
        },
        "auth_and_routing_policy": {
            "api_key_providers_allowed": ["anthropic", "openai", "google"],
            "local_automation_router": {
                "name": "omniroute",
                "base_url": "http://127.0.0.1:20128",
                "health_endpoint": "http://127.0.0.1:20128/api/health",
                "oauth_auto_fallback": False,
                "banked_api_keys_admitted": True,
                "interactive_oauth_admitted": False,
                "native_login_preserved": True,
                "oauth_off_gateway_required": True,
                "api_key_only": True,
                "combo_routing_permitted": False,
                "emergency_fallback_env": "OMNIROUTE_EMERGENCY_FALLBACK=false",
                "transport_switch_modes": ["direct", "omniroute-direct"],
                "sota_routing_verdict": (
                    "Admitted for Lane-2 banked_api workloads over loopback "
                    "http://127.0.0.1:20128 (binding=omniroute-direct, API-key-only, "
                    "OMNIROUTE_EMERGENCY_FALLBACK=false, zero combo routing) with seamless "
                    "direct <-> omniroute-direct switching. Lane-1 interactive consumer OAuth "
                    "remains 100% native login (interactive_oauth_admitted=false, fail-closed "
                    "exit=3)."
                ),
                "windows_autostart": (
                    "omniroute autostart enable --no-tray (Startup OmniRoute.vbs) + Keep-Up"
                ),
            },
            "claude_code_interactive_auth": {
                "mode": "native-oauth-only",
                "available_models_restricted": False,
                "supported_models": [
                    "claude-opus-5-6",
                    "claude-sonnet-5-6",
                    "claude-opus-5-5",
                    "opus",
                    "sonnet",
                    "haiku",
                    "opusplan",
                ],
                "zero_global_api_key_override": True,
            },
            "orca_multi_account_failover": {
                "helper_script": "scripts/orca_account_failover.py",
                "just_commands": ["just account-status", "just account-switch"],
                "uses_official_cli_only": ["orca account list --json", "orca account select"],
                "switch_on_rate_limit_or_exhaustion": True,
            },
            "anthropic_banked_keys_policy": {
                "usage_tier": "high-quality-sota-tasks-only",
                "vault_schema": "sota-anthropic-keybank.v1",
                "ci_dispatch_provider": "anthropic-banked-sota",
                "never_override_interactive_cli": True,
            },
            "three_lane_auth_split": {
                "lane_1_interactive_first_party_oauth": {
                    "scope": (
                        "Interactive human & agent CLI sessions (Antigravity, Claude Code, "
                        "Codex, Gemini CLI, OpenCode, Pi)"
                    ),
                    "auth_mode": "native-first-party-oauth",
                    "native_login_preserved": True,
                    "zero_global_api_key_override": True,
                    "never_override_interactive_cli": True,
                    "oauth_off_gateway": True,
                },
                "lane_2_programmatic_off_hot_path_sota_frameworks": {
                    "scope": (
                        "Programmatic off-hot-path SOTA frameworks (Promptfoo, Inspect AI, "
                        "DSPy/GEPA, Pydantic AI, DBOS, evals/edgar_catalyst_workflow.py)"
                    ),
                    "secret_injection": "fnox exec --profile banked_api --no-defaults -- <cmd>",
                    "fnox_profile": "banked_api",
                    "allowed_providers": ["anthropic", "openai", "google"],
                    "direct_official_sdks_only": ["anthropic", "openai", "google-genai"],
                    "transport_modes": ["direct", "omniroute-direct"],
                    "seamless_switch_contract": (
                        "Explicit per-invocation switch between direct official SDK endpoints "
                        "and loopback OmniRoute (http://127.0.0.1:20128, binding=omniroute-direct, "
                        "API-key-only, OMNIROUTE_EMERGENCY_FALLBACK=false, zero combo routing)"
                    ),
                    "omniroute_loopback_base_url": "http://127.0.0.1:20128",
                    "omniroute_api_key_only": True,
                    "omniroute_combo_routing_permitted": False,
                    "google_key_env": "GEMINI_API_KEY",
                    "forbidden_google_key_envs": [
                        "GOOGLE_API_KEY",
                        "PALM_API_KEY",
                        "VERTEX_API_KEY",
                        "GOOGLE_GENAI_USE_VERTEXAI",
                    ],
                    "funded_sqlite_ledger": (
                        "single WSL2 funding.sqlite3 via "
                        "dispatch_route.py funded init|reserve|reconcile"
                    ),
                    "monthly_pool_ledger": (
                        "evals.banked_api_pool_ledger (configurable UTC monthly cap via "
                        "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD; legacy default $25.00, "
                        "frontier multi-pool $200.00, 80% non-blocking soft rotation alert)"
                    ),
                    "pool_monthly_cap_env": "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD",
                    "legacy_pool_monthly_cap_usd": "25.00",
                    "frontier_pool_monthly_cap_usd": "200.00",
                    "pool_soft_rotation_alert_ratio": "0.80",
                    "runaway_daily_breaker_usd": "20.00",
                    "frontier_google_models": [
                        "gemini-4-neon",
                        "gemini-4-hydrogen",
                        "gemini-4-carbon",
                    ],
                    "default_systemd_google_model": "gemini-4-neon",
                    "transport_env": "BANKED_API_TRANSPORT",
                    "default_transport_mode": "direct",
                    "runbook": "docs/API_BANK_RUNBOOK.md",
                },
                "lane_3_zero_llm_trading_hot_path": {
                    "scope": (
                        "Deterministic market-data scanner, NautilusTrader engine, "
                        "Paper Farm, and immutable risk kernel"
                    ),
                    "llm_calls_permitted": False,
                    "immutable_risk_kernel": "src/tier0_sota/risk.py",
                    "live_execution_enabled_default": False,
                },
            },
        },
        "sota_model_and_framework_policy": {
            "enforcement_principle": (
                "Always route to canonical SOTA frontier models with upstream SOTA "
                "frameworks (zero legacy downgrades, zero bypass flags, zero custom hooks)."
            ),
            "tracking_manifest_script": "scripts/build_sota_tracking_manifest.py",
            "tracking_manifest_schema": "tier0.sota-multi-runtime-tracking.v1",
            "github_automation_workflows": [
                ".github/workflows/compounding-sota-audit.yml",
            ],
            "runtime_defaults": {
                "claude_code": {
                    "model": "claude-opus-5-6",
                    "fallback_model": "claude-sonnet-5-6",
                    "effort": "xhigh",
                    "framework": "claude-code@2.1.354",
                },
                "codex": {
                    "model": str(codex_cfg.get("model") or "gpt-6.3-astra"),
                    "effort": "xhigh",
                    "service_tier": codex_cfg["service_tier"],
                    "speed_opt_in": "per invocation",
                    "framework": "codex@0.177.3",
                },
                "opencode": {
                    "model": "google-ai-plan/gemini-4-neon",
                    "schema": "v2",
                    "version": "2.5.1",
                },
                "omp": {
                    "version": "19.6.0",
                    "effort": "xhigh",
                    "upstream_package": "can1357/oh-my-pi",
                    "overlay_distinction": (
                        "Standalone MIT coding CLI (can1357/oh-my-pi); distinct from banned "
                        "third-party hook overlays oh-my-claudecode, oh-my-codex, oh-my-opencode."
                    ),
                },
                "pi": {
                    "version": "1.9.0",
                },
                "gemini_cli": {
                    "version": "0.72.0",
                },
                "antigravity": {
                    "cli_version": "1.5.30",
                    "desktop_version": "2.40.1",
                    "default_model": "gemini-pro-orchestrator-neon",
                    "orchestrator_planner": "gemini-4-neon (xhigh)",
                    "orchestrator_executor": "gemini-4-hydrogen (high)",
                },
                "orca": {
                    "version": "1.4.308",
                    "wsl_serve_profile": "~/.config/orca",
                    "wsl_gui_retired": True,
                },
            },
            "multi_model_workhorse_routing": {
                "owner_rule": "Owner Rule #4 Multi-Model Workhorse & Watermark Policy (2026-12-14)",
                "primary_dual_workhorses": [
                    {
                        "runtime": "antigravity",
                        "family": "google",
                        "model": "gemini-4-neon",
                        "effort": "xhigh",
                        "usage_posture": "aggressive_primary",
                    },
                    {
                        "runtime": "codex",
                        "family": "openai",
                        "framework": "codex@0.177.3",
                        "model": "gpt-6.3-astra",
                        "effort": "xhigh",
                        "usage_posture": (
                            "aggressive_execution_and_opposite_family_adversarial_verification"
                        ),
                    },
                ],
                "targeted_selective_usage": {
                    "runtime": "claude_code",
                    "family": "anthropic",
                    "model": "claude-opus-5-6",
                    "fallback_model": "claude-sonnet-5-6",
                    "agy_hosted_compat_model": "claude-opus-5-5",
                    "auth_mode": "native-oauth-only",
                    "native_plugins": ["code-review", "pr-review-toolkit"],
                    "usage_posture": "selective_targeted_only",
                    "fable_model": "claude-fable-5-2",
                    "fable_weekly_utilization_cap_pct": 50,
                    "fable_in_sentinel_allowed": False,
                    "headroom_policy": (
                        "Apply the owner's <= 50% weekly utilization cap to claude-fable-5-2 "
                        "(Fable only; no Fable in Sentinel). claude-opus-5-6 and "
                        "claude-sonnet-5-6 (plus claude-opus-5-5 for AGY-hosted compatibility) "
                        "are exempt from Fable's <= 50% cap and do not alter "
                        "orca_account_failover.py DEFAULT_THRESHOLD_PCT=82.0 mechanical fallback."
                    ),
                },
            },
        },
        "live_hosted_portals": all_portals,
        "live_hosted_portals_count": len(all_portals),
        "extended_portals": EXTENDED_PORTALS,
        "extended_portals_count": len(EXTENDED_PORTALS),
        "total_live_portals_count": len(all_portals) + len(EXTENDED_PORTALS),
        "upstream_verification_commands": {
            "full_local_check": "just check",
            "adr_check": "just adr-check",
            "strict_docs_build": "just docs-build",
            "security_suite": "just security",
            "fnox_check": "just fnox-check",
            "orca_doctor": "just orca-doctor",
            "orca_fleet_status": "just orca-fleet-status",
            "pr_governance_audit": "just pr-governance-audit",
            "sota_frameworks_audit": "just sota-frameworks-audit",
            "sota_tracking_manifest": "just sota-tracking-manifest",
            "agy_plugin_validate": "just agy-plugin-validate",
            "pr_review_full": "just pr-review-full",
            "symbolic_crosshair": "just crosshair",
            "allure_test_report": "just test-report",
            "mutation_audit_risk": "just mutate-risk",
            "compounding_reflection": "just reflect",
            "pre_commit_hooks": "prek run --all-files",
            "manifest_sync_check": "uv run --no-sync python scripts/sync_manifest.py --check",
            "workflow_audit": "zizmor --offline --persona=pedantic .",
            "supply_chain_scan": (
                "trivy fs --scanners vuln,secret,misconfig --severity HIGH,CRITICAL "
                "--exit-code 1 --skip-dirs "
                ".venv,.git,site,.claude/skills,.cache,.ruff_cache,.pytest_cache,.hypothesis ."
            ),
            "secret_scan": (
                "gitleaks detect --no-git --source . --config .gitleaks.toml --no-banner"
            ),
            "windows_ci_gate": "pwsh -NoProfile -File scripts/check.ps1",
            "wsl2_ci_gate": "bash scripts/check.sh",
            "grand_reset_verify": (
                "pwsh -NoProfile -File scripts/grand_reset/verify_grand_reset.ps1"
            ),
        },
    }


def render_manifest_json(manifest: dict[str, Any]) -> str:
    """Serialize manifest deterministically with trailing LF."""
    return json.dumps(manifest, indent=2) + "\n"


def _sync_single_manifest(path: Path, expected_text: str, *, write: bool) -> bool:
    rel_label = (
        path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.name
    )
    if write:
        # A sync must not touch already byte-identical (possibly read-only) runtime copies.
        if not path.is_file() or path.read_bytes() != expected_text.encode("utf-8"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected_text, encoding="utf-8", newline="\n")
        print(f"SYNC_MANIFEST_WRITE_OK=1 path={rel_label}")
        return True
    if not path.is_file():
        print(f"SYNC_MANIFEST_DRIFT: missing {rel_label}", file=sys.stderr)
        return False
    actual_text = path.read_text(encoding="utf-8")
    if actual_text != expected_text:
        diff = "".join(
            difflib.unified_diff(
                actual_text.splitlines(keepends=True),
                expected_text.splitlines(keepends=True),
                fromfile=f"{rel_label} (actual)",
                tofile=f"{rel_label} (expected)",
            )
        )
        print(diff, file=sys.stderr)
        print(
            f"SYNC_MANIFEST_DRIFT ({rel_label}): "
            "run `uv run python scripts/sync_manifest.py --write`",
            file=sys.stderr,
        )
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting --write and --check modes for SSOT manifests & agent copies."""
    parser = argparse.ArgumentParser(
        description=(
            "Programmatic SSOT sync for generated runtime agent copies, ARCHITECTURE & "
            "LLM_HARNESS manifests"
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--write", action="store_true", help="Regenerate runtime agent copies & SSOT manifests"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify generated runtime agent copies & SSOT manifests",
    )
    args = parser.parse_args(argv)

    all_ok = True
    generated_agents = render_generated_runtime_agent_files(REPO_ROOT)
    for target_path, expected_text in generated_agents.items():
        if not _sync_single_manifest(target_path, expected_text, write=args.write):
            all_ok = False

    shared: dict[str, Any] = {}
    targets = [
        (MANIFEST_PATH, render_manifest_json(build_manifest(REPO_ROOT, _shared=shared))),
        (
            LLM_HARNESS_MANIFEST_PATH,
            render_manifest_json(build_llm_harness_manifest(REPO_ROOT, _shared=shared)),
        ),
    ]
    for target_path, expected_text in targets:
        if not _sync_single_manifest(target_path, expected_text, write=args.write):
            all_ok = False
    if not all_ok:
        return 1
    if args.check:
        print("SYNC_MANIFEST_CHECK_OK=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
