#!/usr/bin/env python3
"""Tracked Pydantic v2 SOTA Multi-Runtime Tracking & GitHub Automation Manifest builder.

Generates and validates `sota_multi_runtime_tracking_manifest.json`
(`tier0.sota-multi-runtime-tracking.v1`), unifying:
- Canonical SOTA frontier model & upstream framework policy across all 8 runtimes
- Canonical repo manifest inventory (`ARCHITECTURE_MANIFEST`, `LLM_HARNESS_MANIFEST`, etc.)
- GitHub Actions workflow & `protect-main` ruleset audit
- Multi-runtime convergence & parity audit (`scripts/run_multi_runtime_convergence.py`)
- Live/optional Orca fleet & tab manifest inspection (offline-safe & secret-redacted)
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
import zoneinfo
from collections.abc import Hashable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from yaml.constructor import ConstructorError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.orca_account_failover import _resolve_orca_executable  # noqa: E402
from scripts.run_multi_runtime_convergence import (  # noqa: E402
    _build_cli_json_summary,
    invocation_id,
    orca_status,
    run_convergence_audit,
)
from scripts.sync_manifest import EXPECTED_RISK_SHA256, codex_normal_speed_default  # noqa: E402

SCHEMA_VERSION = "tier0.sota-multi-runtime-tracking.v1"
_DEFAULT_DATA_ROOT = Path(
    os.environ.get("TIER0_DATA_ROOT", "").strip()
    or (r"Z:\sota-data" if os.name == "nt" else str(Path.home() / "sota-data"))
)
DEFAULT_OUTPUT_PATH = _DEFAULT_DATA_ROOT / "manifests" / "sota_multi_runtime_tracking_manifest.json"
DEFAULT_TAB_MANIFEST_PATH = _DEFAULT_DATA_ROOT / "manifests" / "orca_sota_codex_tab_manifest.json"
DEFAULT_TAB_MANIFEST_MAX_AGE_HOURS = 168.0
TAB_MANIFEST_MAX_FUTURE_SKEW_SECONDS = 300.0
ALLOWED_ORCA_TAB_STATUSES: frozenset[str] = frozenset(
    {
        "active",
        "running",
        "idle",
        "waiting",
        "queued",
        "completed",
        "done",
        "verified",
        "stopped",
        "failed",
    }
)

CANONICAL_REPO_MANIFESTS: tuple[str, ...] = (
    "ARCHITECTURE_MANIFEST.json",
    "LLM_HARNESS_MANIFEST.json",
    "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
    "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
    "UPSTREAM_SKILLS_LOCK.json",
)

_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_YAML12_BOOL_RE = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")
_WORKFLOW_CALL_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_SCHEDULE_ENTRY_KEYS: frozenset[str] = frozenset({"cron", "timezone"})
_SCHEDULE_TIMEZONE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_+-]*(?:/[A-Za-z0-9_+-]+)*$")

# Exact GitHub Actions workflow trigger events per official GitHub `workflow-v1.0.json`.
_GITHUB_WORKFLOW_EVENTS: frozenset[str] = frozenset(
    {
        "branch_protection_rule",
        "check_run",
        "check_suite",
        "create",
        "delete",
        "deployment",
        "deployment_status",
        "discussion",
        "discussion_comment",
        "fork",
        "gollum",
        "image_version",
        "issue_comment",
        "issues",
        "label",
        "merge_group",
        "milestone",
        "page_build",
        "project",
        "project_card",
        "project_column",
        "public",
        "pull_request",
        "pull_request_comment",
        "pull_request_review",
        "pull_request_review_comment",
        "pull_request_target",
        "push",
        "registry_package",
        "release",
        "repository_dispatch",
        "schedule",
        "status",
        "watch",
        "workflow_call",
        "workflow_dispatch",
        "workflow_run",
    }
)
_WORKFLOW_CALL_TOP_KEYS: frozenset[str] = frozenset({"inputs", "outputs", "secrets"})
_WORKFLOW_CALL_INPUT_KEYS: frozenset[str] = frozenset(
    {"description", "default", "required", "type"}
)
_WORKFLOW_CALL_INPUT_TYPES: frozenset[str] = frozenset({"boolean", "number", "string"})
_WORKFLOW_CALL_OUTPUT_KEYS: frozenset[str] = frozenset({"description", "value"})
_WORKFLOW_CALL_SECRET_KEYS: frozenset[str] = frozenset({"description", "required"})
_CRON_MONTH_NAMES: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_CRON_DOW_NAMES: dict[str, int] = {
    "SUN": 0,
    "MON": 1,
    "TUE": 2,
    "WED": 3,
    "THU": 4,
    "FRI": 5,
    "SAT": 6,
}
_CRON_FIELD_BOUNDS: tuple[tuple[int, int, dict[str, int]], ...] = (
    (0, 59, {}),
    (0, 23, {}),
    (1, 31, {}),
    (1, 12, _CRON_MONTH_NAMES),
    (0, 7, _CRON_DOW_NAMES),
)


def _build_yaml12_implicit_resolvers() -> dict[str | None, list[tuple[str, re.Pattern[str]]]]:
    """Clone PyYAML SafeLoader resolvers with YAML 1.2 Core Schema booleans only."""
    resolvers: dict[str | None, list[tuple[str, re.Pattern[str]]]] = {
        ch: [(tag, pattern) for tag, pattern in entries if tag != "tag:yaml.org,2002:bool"]
        for ch, entries in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    for ch in ("t", "T", "f", "F"):
        resolvers.setdefault(ch, []).append(("tag:yaml.org,2002:bool", _YAML12_BOOL_RE))
    return resolvers


class _Yaml12SafeLoader(yaml.SafeLoader):
    """YAML 1.2 Core Schema SafeLoader: preserves unquoted ``on``, rejects duplicates & merges."""

    yaml_implicit_resolvers = _build_yaml12_implicit_resolvers()

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise ConstructorError(
                None,
                None,
                f"expected a mapping node, but found {node.id}",
                node.start_mark,
            )
        for key_node, _value_node in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge" or (
                isinstance(key_node, yaml.ScalarNode)
                and key_node.style is None
                and key_node.value == "<<"
            ):
                raise ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    "unsupported YAML 1.1 merge key '<<'",
                    key_node.start_mark,
                )
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, Hashable):
                raise ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    "found unhashable key",
                    key_node.start_mark,
                )
            if key in mapping:
                raise ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key {key!r}",
                    key_node.start_mark,
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _load_yaml12(text: str) -> Any:
    """Parse YAML safely under YAML 1.2 Core Schema rules."""
    return yaml.load(text, Loader=_Yaml12SafeLoader)  # noqa: S506


def _is_valid_event_name(name: object) -> bool:
    """Return True iff ``name`` is an exact GitHub Actions trigger event from workflow-v1.0.json."""
    return type(name) is str and name in _GITHUB_WORKFLOW_EVENTS


def _parse_cron_atom(
    token: str, min_val: int, max_val: int, names: Mapping[str, int]
) -> int | None:
    if not token:
        return None
    upper = token.upper()
    if upper in names:
        return names[upper]
    if not token.isascii() or not token.isdigit():
        return None
    val = int(token)
    if min_val <= val <= max_val:
        return val
    return None


def _is_valid_cron_field(field: str, min_val: int, max_val: int, names: Mapping[str, int]) -> bool:
    if not field:
        return False
    for segment in field.split(","):
        if not segment:
            return False
        base, sep, step_str = segment.partition("/")
        if sep and (
            "/" in step_str or not step_str.isascii() or not step_str.isdigit() or int(step_str) < 1
        ):
            return False
        if base == "*":
            continue
        if "-" in base:
            start_s, _, end_s = base.partition("-")
            if "-" in end_s:
                return False
            start_v = _parse_cron_atom(start_s, min_val, max_val, names)
            end_v = _parse_cron_atom(end_s, min_val, max_val, names)
            if start_v is None or end_v is None or start_v > end_v:
                return False
        elif _parse_cron_atom(base, min_val, max_val, names) is None:
            return False
    return True


def _is_valid_posix_cron(expr: object) -> bool:
    """Return True iff ``expr`` is a valid 5-field POSIX cron schedule expression."""
    if type(expr) is not str or "\n" in expr or "\r" in expr:
        return False
    fields = expr.split()
    if len(fields) != 5:
        return False
    return all(
        _is_valid_cron_field(field, min_val, max_val, names)
        for field, (min_val, max_val, names) in zip(fields, _CRON_FIELD_BOUNDS, strict=True)
    )


@functools.lru_cache(maxsize=1)
def _available_iana_timezones() -> frozenset[str]:
    return frozenset(zoneinfo.available_timezones())


def _is_valid_schedule_timezone(tz: object) -> bool:
    """Validate optional ``on.schedule[].timezone`` against IANA tzdb (with syntax fallback)."""
    if type(tz) is not str or _SCHEDULE_TIMEZONE_RE.fullmatch(tz) is None:
        return False
    zones = _available_iana_timezones()
    return not zones or tz in zones


def _is_valid_schedule_trigger(event_cfg: Any) -> bool:
    """Validate GitHub Actions ``on.schedule`` entry list against ``workflow-v1.0.json``."""
    if type(event_cfg) is not list or not event_cfg:
        return False
    for entry in event_cfg:
        if type(entry) is not dict:
            return False
        if not entry or not all(type(k) is str for k in entry):
            return False
        if "cron" not in entry or not set(entry.keys()) <= _SCHEDULE_ENTRY_KEYS:
            return False
        if not _is_valid_posix_cron(entry["cron"]):
            return False
        if "timezone" in entry and not _is_valid_schedule_timezone(entry["timezone"]):
            return False
    return True


def _is_valid_workflow_call_id(name: object) -> bool:
    return type(name) is str and _WORKFLOW_CALL_ID_RE.fullmatch(name) is not None


def _is_valid_workflow_call_config(event_cfg: Any) -> bool:
    """Validate GitHub Actions ``on.workflow_call`` mapping against ``workflow-v1.0.json``."""
    if event_cfg is None:
        return True
    if type(event_cfg) is not dict:
        return False
    if not all(type(key) is str and key in _WORKFLOW_CALL_TOP_KEYS for key in event_cfg):
        return False

    if "inputs" in event_cfg:
        inputs: Any = event_cfg["inputs"]
        if inputs is not None:
            if type(inputs) is not dict:
                return False
            for inp_name, inp_spec in inputs.items():
                if not _is_valid_workflow_call_id(inp_name):
                    return False
                if type(inp_spec) is not dict:
                    return False
                if not all(type(k) is str and k in _WORKFLOW_CALL_INPUT_KEYS for k in inp_spec):
                    return False
                if "description" in inp_spec and type(inp_spec["description"]) is not str:
                    return False
                if "required" in inp_spec and type(inp_spec["required"]) is not bool:
                    return False
                if (
                    "type" not in inp_spec
                    or type(inp_spec["type"]) is not str
                    or inp_spec["type"] not in _WORKFLOW_CALL_INPUT_TYPES
                ):
                    return False
                if "default" in inp_spec and (
                    inp_spec["default"] is not None
                    and type(inp_spec["default"]) not in {str, bool, int, float}
                ):
                    return False

    if "outputs" in event_cfg:
        outputs: Any = event_cfg["outputs"]
        if outputs is not None:
            if type(outputs) is not dict:
                return False
            for out_name, out_spec in outputs.items():
                if not _is_valid_workflow_call_id(out_name):
                    return False
                if type(out_spec) is not dict:
                    return False
                if not all(type(k) is str and k in _WORKFLOW_CALL_OUTPUT_KEYS for k in out_spec):
                    return False
                if "description" in out_spec and type(out_spec["description"]) is not str:
                    return False
                if (
                    "value" not in out_spec
                    or type(out_spec["value"]) is not str
                    or not out_spec["value"].strip()
                ):
                    return False

    if "secrets" in event_cfg:
        secrets: Any = event_cfg["secrets"]
        if secrets is not None:
            if type(secrets) is not dict:
                return False
            for sec_name, sec_spec in secrets.items():
                if not _is_valid_workflow_call_id(sec_name):
                    return False
                if sec_spec is None:
                    continue
                if type(sec_spec) is not dict:
                    return False
                if not all(type(k) is str and k in _WORKFLOW_CALL_SECRET_KEYS for k in sec_spec):
                    return False
                if "description" in sec_spec and type(sec_spec["description"]) is not str:
                    return False
                if "required" in sec_spec and type(sec_spec["required"]) is not bool:
                    return False

    return True


_SECRET_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("age_secret_key", re.compile(r"AGE-SECRET-KEY-[A-Z0-9]+")),
    ("api_sk_token", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    (
        "github_pat_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("orca_pair_uri", re.compile(r"orca://pair\b", re.IGNORECASE)),
    ("auth_token_field", re.compile(r'"authToken"\s*:|authToken=')),
    ("alpaca_plaintext_key", re.compile(r"\b(?:PK|AK)[0-9A-Z]{16,28}\b")),
    ("raw_email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)


class SotaModelPolicyEntryV1(BaseModel):
    """Canonical frontier model, reasoning effort & upstream framework entry per runtime."""

    model_config = ConfigDict(extra="forbid")

    runtime: str
    family: str
    canonical_model: str
    allowed_models: list[str] = Field(min_length=1)
    reasoning_effort: Literal["low", "medium", "high", "xhigh"]
    service_tier: str
    framework: str
    framework_version: str
    zero_bypass_flags: Literal[True] = True


class RepoManifestRecordV1(BaseModel):
    """Inventory record for a tracked canonical repository JSON manifest."""

    model_config = ConfigDict(extra="forbid")

    path: str
    present: bool
    valid_json: bool
    schema_version: str | None = None
    sha256: str | None = None
    bytes: int = 0


class WorkflowAuditRecordV1(BaseModel):
    """Structural security & SHA-pinning audit summary for one GitHub Actions workflow."""

    model_config = ConfigDict(extra="forbid")

    file: str
    name: str
    triggers: list[str]
    sha_pinned_actions_count: int
    unpinned_actions: list[str]
    top_level_permissions_empty: bool


class OrcaTabRecordV1(BaseModel):
    """Validated Orca SOTA tab execution record loaded from tab manifest when present."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    terminal_handle: str
    worktree: str
    pr: int | None = None
    framework: str
    model: str | None = None
    sandbox: str
    effort: str
    bound_skills: list[str] = Field(default_factory=list)
    output_artifact: str
    output_artifact_sha256: str | None = None
    output_artifact_generated_at_utc: str | None = None
    output_artifact_commit_sha: str | None = None
    output_artifact_ok: StrictBool | None = None
    output_artifact_allow_empty: StrictBool = False
    status: str


class TabEvidence(BaseModel):
    """A digest and matching execution fields are only a producer's own claim."""

    verdict: Literal["self-attested", "unverified", "unavailable"] = "unavailable"
    recorded_revision: str | None = None
    producer: str | None = None
    execution_bound: Literal[False] = False
    producer_completed: bool | None = None
    ended_at_utc: str | None = None
    reported_checks_passed: bool | None = None
    matches_live_head: bool | None = None


class SotaMultiRuntimeTrackingManifestV1(BaseModel):
    """Top-level schema for `tier0.sota-multi-runtime-tracking.v1`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tier0.sota-multi-runtime-tracking.v1"]
    invocation_id: str
    verdict: Literal["PASS", "FAIL"]
    exit_code: int
    live_checkout: dict[str, Any] | None
    applied_marker: str | None
    applied_marker_matches_head: bool | None
    tab_evidence: TabEvidence
    tab_enforced: bool
    generated_at_utc: str
    mode: Literal["offline", "live"]
    repo_root: str
    git_head_sha: str
    risk_kernel_sha256: str
    risk_kernel_ok: bool
    live_execution_enabled: bool
    sota_model_policy: dict[str, SotaModelPolicyEntryV1]
    tracked_repo_manifests: list[RepoManifestRecordV1]
    github_automation: dict[str, Any]
    convergence_audit: dict[str, Any]
    orca_fleet: dict[str, Any]
    sota_policy_violations: list[str]
    ok: bool


def canonical_sota_model_policy() -> dict[str, SotaModelPolicyEntryV1]:
    """Return canonical SOTA frontier model & upstream framework policy for all 8 runtimes."""
    return {
        "claude_code": SotaModelPolicyEntryV1(
            runtime="claude_code",
            family="anthropic",
            canonical_model="claude-opus-5-5",
            allowed_models=["claude-opus-5-5", "opus", "opusplan"],
            reasoning_effort="xhigh",
            service_tier="oauth-or-banked-sota",
            framework="claude-code",
            framework_version="2.1.347",
        ),
        "codex": SotaModelPolicyEntryV1(
            runtime="codex",
            family="openai",
            canonical_model="gpt-6.3-astra",
            allowed_models=["gpt-6.3-astra"],
            reasoning_effort="xhigh",
            service_tier="default",
            framework="codex",
            framework_version="0.177.3",
        ),
        "antigravity": SotaModelPolicyEntryV1(
            runtime="antigravity",
            family="google",
            canonical_model="gemini-sota",
            allowed_models=["gemini-sota", "gemini-4-neon", "gemini-4-hydrogen"],
            reasoning_effort="xhigh",
            service_tier="native-swarm",
            framework="antigravity",
            framework_version="1.5.30",
        ),
        "gemini_cli": SotaModelPolicyEntryV1(
            runtime="gemini_cli",
            family="google",
            canonical_model="gemini-sota",
            allowed_models=["gemini-sota", "gemini-4-neon"],
            reasoning_effort="high",
            service_tier="native-oauth",
            framework="gemini-cli",
            framework_version="0.72.0",
        ),
        "opencode": SotaModelPolicyEntryV1(
            runtime="opencode",
            family="google",
            canonical_model="google-ai-plan/gemini-4-neon",
            allowed_models=[
                "google-ai-plan/gemini-4-neon",
                "openai/gpt-6.3-astra",
                "anthropic/claude-opus-5-5",
            ],
            reasoning_effort="high",
            service_tier="native-oauth",
            framework="opencode-v2",
            framework_version="2.5.1",
        ),
        "omp": SotaModelPolicyEntryV1(
            runtime="omp",
            family="multi-family-native-oauth",
            canonical_model="openai/gpt-6.3-astra",
            allowed_models=[
                "openai/gpt-6.3-astra",
                "anthropic/claude-opus-5-5",
                "google/gemini-4-neon",
            ],
            reasoning_effort="xhigh",
            service_tier="native-oauth",
            framework="oh-my-pi",
            framework_version="19.6.0",
        ),
        "pi": SotaModelPolicyEntryV1(
            runtime="pi",
            family="multi-family-native-oauth",
            canonical_model="openai/gpt-6.3-astra",
            allowed_models=[
                "openai/gpt-6.3-astra",
                "anthropic/claude-opus-5-5",
                "google/gemini-4-neon",
            ],
            reasoning_effort="high",
            service_tier="native-oauth",
            framework="pi",
            framework_version="1.9.0",
        ),
        "orca": SotaModelPolicyEntryV1(
            runtime="orca",
            family="orchestration",
            canonical_model="multi-runtime",
            allowed_models=["multi-runtime"],
            reasoning_effort="xhigh",
            service_tier="wsl-serve-6768-plus-windows-desktop",
            framework="orca",
            framework_version="1.4.308",
        ),
    }


def assert_no_secret_leaks(serialized_text: str) -> None:
    """Fail closed if serialized output matches any secret, token, pair URI, or raw email."""
    for label, pattern in _SECRET_LEAK_PATTERNS:
        if pattern.search(serialized_text):
            raise ValueError(f"Secret-redaction guard blocked potential leak pattern: {label}")


_GIT_ENV_ISOLATION_KEYS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _clean_git_env() -> dict[str, str]:
    """Return process env without ambient GIT_* overrides so ``cwd`` governs discovery."""
    return {k: v for k, v in os.environ.items() if k not in _GIT_ENV_ISOLATION_KEYS}


def _live_checkout(repo_root: Path) -> dict[str, Any]:
    """Read HEAD once with branch and dirt, then dereference that immutable object."""
    git = shutil.which("git")
    if not git:
        raise FileNotFoundError("git")

    def read(*args: str) -> bytes:
        return subprocess.run(  # noqa: S603
            [git, "--no-optional-locks", *args],
            cwd=repo_root,
            env=_clean_git_env(),
            capture_output=True,
            check=True,
            timeout=5,
        ).stdout

    entries = read(
        "status", "--porcelain=v2", "--branch", "--no-renames", "--untracked-files=all", "-z"
    ).split(b"\0")
    headers = dict(line[2:].split(b" ", 1) for line in entries if line.startswith(b"# "))
    head = headers[b"branch.oid"].decode("ascii")
    if not _FULL_SHA_RE.fullmatch(head):
        raise ValueError("missing commit")
    tree = read("rev-parse", head + "^{tree}").decode("ascii").strip()
    if not _FULL_SHA_RE.fullmatch(tree):
        raise ValueError("missing tree")
    return {
        "head_sha": head,
        "tree_sha": tree,
        "branch": headers[b"branch.head"].decode(),
        "dirty": sum(1 for entry in entries if entry and not entry.startswith(b"# ")),
        "read_at_utc": datetime.now(UTC).isoformat(),
    }


def _applied_marker() -> str | None:
    root = Path(os.environ.get("TIER0_STATE_ROOT") or Path.home() / "tier0-sota-state")
    try:
        value = (root / "prod_sync_last_applied_sha").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    return value if _FULL_SHA_RE.fullmatch(value) else None


def _resolve_git_head_sha(repo_root: Path) -> str:
    git_bin = shutil.which("git")
    if not git_bin:
        return "unknown"
    try:
        proc = subprocess.run(  # noqa: S603
            [git_bin, "-c", f"safe.directory={repo_root.as_posix()}", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            env=_clean_git_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and _FULL_SHA_RE.fullmatch(sha) else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _is_git_worktree(path: Path) -> bool:
    """Return True iff ``path`` is a Git checkout or inside a Git worktree."""
    if (path / ".git").exists():
        return True
    git_bin = shutil.which("git")
    if not git_bin:
        return False
    try:
        proc = subprocess.run(  # noqa: S603
            [
                git_bin,
                "-c",
                f"safe.directory={path.as_posix()}",
                "rev-parse",
                "--is-inside-work-tree",
            ],
            cwd=str(path),
            env=_clean_git_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return proc.returncode == 0 and proc.stdout.strip().lower() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def _collect_repo_manifests(repo_root: Path) -> list[RepoManifestRecordV1]:
    records: list[RepoManifestRecordV1] = []
    for rel_path in CANONICAL_REPO_MANIFESTS:
        path = repo_root / rel_path
        if not path.is_file():
            records.append(
                RepoManifestRecordV1(
                    path=rel_path,
                    present=False,
                    valid_json=False,
                    schema_version=None,
                    sha256=None,
                    bytes=0,
                )
            )
            continue
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        valid_json = False
        schema_ver: str | None = None
        try:
            doc = json.loads(raw.decode("utf-8"))
            if isinstance(doc, Mapping):
                valid_json = True
                raw_sv = doc.get("schema_version")
                schema_ver = str(raw_sv) if isinstance(raw_sv, str) else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
        records.append(
            RepoManifestRecordV1(
                path=rel_path,
                present=True,
                valid_json=valid_json,
                schema_version=schema_ver,
                sha256=sha,
                bytes=len(raw),
            )
        )
    return records


def _collect_workflow_uses(doc: Mapping[str, Any]) -> list[tuple[Literal["job", "step"], str]]:
    refs: list[tuple[Literal["job", "step"], str]] = []
    jobs = doc.get("jobs")
    if not isinstance(jobs, Mapping):
        return refs
    for job in jobs.values():
        if not isinstance(job, Mapping):
            continue
        if isinstance(job.get("uses"), str):
            refs.append(("job", job["uses"]))
        steps = job.get("steps")
        if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
            for step in steps:
                if isinstance(step, Mapping) and isinstance(step.get("uses"), str):
                    refs.append(("step", step["uses"]))
    return refs


def _workflow_has_workflow_call_trigger(wf_path: Path) -> bool:
    """Return True iff ``wf_path`` parses as a YAML 1.2 mapping with valid ``workflow_call``."""
    try:
        loaded = _load_yaml12(wf_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return False
    if type(loaded) is not dict:
        return False
    found_on = False
    triggers: Any = None
    for key, value in loaded.items():
        if type(key) is str and key == "on":
            if found_on:
                return False
            found_on = True
            triggers = value
    if not found_on:
        return False
    if type(triggers) is str:
        return triggers == "workflow_call"
    if type(triggers) is list:
        return (
            bool(triggers)
            and all(_is_valid_event_name(item) and item != "schedule" for item in triggers)
            and "workflow_call" in triggers
        )
    if type(triggers) is dict:
        if not triggers or not all(_is_valid_event_name(key) for key in triggers):
            return False
        if "workflow_call" not in triggers:
            return False
        for event_name, event_cfg in triggers.items():
            if event_name == "schedule":
                if not _is_valid_schedule_trigger(event_cfg):
                    return False
            elif event_name == "workflow_call":
                if not _is_valid_workflow_call_config(event_cfg):
                    return False
            elif event_cfg is not None and type(event_cfg) is not dict:
                return False
        return True
    return False


def _is_valid_same_repo_uses(
    ref: str,
    repo_root: Path,
    *,
    call_site: str = "job",
) -> bool:
    """Return True iff ``ref`` is a safe, existing job-level same-repo reusable workflow ref.

    GitHub Actions binds both workspace-relative (``./...``) and self-repository (``$/...``)
    reusable workflow references to the checked-out commit, forbids ``@ref`` suffixes on them,
    permits them strictly at job level (never inside ``steps:``), and requires the callee
    workflow to declare the ``workflow_call`` trigger. All ``.github/workflows/*.y*ml`` files
    are themselves audited for external SHA pinning.
    """
    if call_site != "job":
        return False
    if not ref.startswith(("./", "$/")) or "@" in ref:
        return False
    rel_str = ref[2:]
    if not rel_str or rel_str.startswith("/") or "\\" in rel_str or "\x00" in rel_str:
        return False
    posix_rel = PurePosixPath(rel_str)
    parts = posix_rel.parts
    if any(part in {"", ".", ".."} for part in parts):
        return False
    if len(parts) != 3 or parts[0] != ".github" or parts[1] != "workflows":
        return False
    repo_resolved = repo_root.resolve()
    workflows_resolved = (repo_resolved / ".github" / "workflows").resolve()
    if not workflows_resolved.is_relative_to(repo_resolved):
        return False
    target = (repo_resolved / Path(*parts)).resolve()
    if not target.is_relative_to(workflows_resolved) or target.parent != workflows_resolved:
        return False
    if target.suffix not in {".yml", ".yaml"} or not target.is_file():
        return False
    return _workflow_has_workflow_call_trigger(target)


def _normalize_workflow_triggers(raw_on: Any) -> list[str]:
    if isinstance(raw_on, str):
        return [raw_on]
    if isinstance(raw_on, Sequence) and not isinstance(raw_on, str):
        return sorted(str(item) for item in raw_on)
    if isinstance(raw_on, Mapping):
        return sorted(str(k) for k in raw_on)
    return []


def _strip_shell_comments(run_text: str) -> str:
    """Return active shell text with whole-line and unquoted inline `#` comments removed."""
    active_lines: list[str] = []
    in_single = False
    in_double = False
    for raw_line in run_text.splitlines():
        out_chars: list[str] = []
        escaped = False
        for idx, ch in enumerate(raw_line):
            if escaped:
                out_chars.append(ch)
                escaped = False
                continue
            if ch == "\\" and not in_single:
                out_chars.append(ch)
                escaped = True
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                out_chars.append(ch)
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                out_chars.append(ch)
                continue
            if (
                ch == "#"
                and not in_single
                and not in_double
                and (idx == 0 or raw_line[idx - 1].isspace())
            ):
                break
            out_chars.append(ch)
        cleaned = "".join(out_chars).rstrip()
        if cleaned.strip():
            active_lines.append(cleaned)
    return "\n".join(active_lines)


def _step_has_forbidden_continue_on_error(step: Mapping[str, Any]) -> bool:
    coe = step.get("continue-on-error")
    if coe is None or coe is False:
        return False
    return not (isinstance(coe, str) and coe.strip().lower() == "false")


def _step_has_unguarded_working_dir(step: Mapping[str, Any]) -> bool:
    wd = step.get("working-directory")
    if wd is None:
        return False
    return str(wd).strip() not in {"", ".", "${{ github.workspace }}"}


def _verify_embedded_https_omniroute_validator(run_text: str) -> bool:
    """Extract and execute the auth-check python3 -I HTTPS OmniRoute validator offline."""
    active = _strip_shell_comments(run_text)
    if "is_remote_https_omniroute()" not in active or "python3 -I -c '" not in active:
        return False
    fn_start = active.find("is_remote_https_omniroute()")
    py_marker = "python3 -I -c '"
    py_start = active.find(py_marker, fn_start)
    if py_start < 0:
        return False
    code_start = py_start + len(py_marker)
    code_end = active.find("'", code_start)
    if code_end < 0:
        return False
    snippet = active[code_start:code_end]
    if not snippet.strip():
        return False
    probe_driver = (
        "import os, sys\n"
        "code = sys.argv[1]\n"
        "reject = [\n"
        "    'http://omniroute.example.com/v1',\n"
        "    'https://127.0.0.1:20128/v1',\n"
        "    'https://127\\u30020\\u30020\\u30021/v1',\n"
        "    'https://127%2e0.0.1/v1',\n"
        "    'https://127.0.0.1\\\\allowed.example/v1',\n"
        "    'https://169.254.169.254/latest',\n"
        "]\n"
        "accept = [\n"
        "    'https://omniroute.example.com/v1',\n"
        "    'https://8.8.8.8/v1',\n"
        "]\n"
        "def run_one(url):\n"
        "    os.environ['OMNIROUTE_BASE_URL'] = url\n"
        "    try:\n"
        "        exec(compile(code, '<validator>', 'exec'), {'__name__': '__main__'})\n"
        "        return 0\n"
        "    except SystemExit as exc:\n"
        "        return int(exc.code) if isinstance(exc.code, int) else 1\n"
        "    except Exception:\n"
        "        return 2\n"
        "for u in reject:\n"
        "    if run_one(u) == 0:\n"
        "        sys.exit(10)\n"
        "for u in accept:\n"
        "    if run_one(u) != 0:\n"
        "        sys.exit(11)\n"
        "sys.exit(0)\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", probe_driver, snippet],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    return proc.returncode == 0


def _audit_multi_model_gemini_jobs(mm_jobs: Mapping[str, Any] | None) -> list[str]:
    """Validate Gemini CI job isolation, read-only lockdown, trust order, and output receipts."""
    violations: list[str] = []

    def _job_env_name(job_cfg: Any) -> str | None:
        if not isinstance(job_cfg, Mapping):
            return None
        env_val = job_cfg.get("environment")
        if isinstance(env_val, Mapping):
            name_val = env_val.get("name")
            return str(name_val) if isinstance(name_val, str) else None
        return str(env_val) if isinstance(env_val, str) else None

    expected_omni_if = "inputs.provider == 'all-available' || inputs.provider == 'omniroute'"
    gemini_omni_job = mm_jobs.get("gemini-omniroute") if isinstance(mm_jobs, Mapping) else None
    gemini_banked_job = (
        mm_jobs.get("gemini-google-banked") if isinstance(mm_jobs, Mapping) else None
    )
    if (
        not isinstance(gemini_omni_job, Mapping)
        or _job_env_name(gemini_omni_job) != "sota-automation"
        or gemini_omni_job.get("if") != expected_omni_if
    ):
        violations.append("multi_model_workflow_missing_gemini_omniroute_job")
    if (
        not isinstance(gemini_banked_job, Mapping)
        or _job_env_name(gemini_banked_job) != "sota-evals"
        or gemini_banked_job.get("if") != "inputs.provider == 'google-gemini'"
    ):
        violations.append("multi_model_workflow_gemini_banked_must_be_explicit_sota_evals")
    # Allow-list GEMINI_API_KEY strictly to gemini-google-banked (reject sota-automation,
    # other environments, and jobs with NO environment at all).
    if isinstance(mm_jobs, Mapping):
        for j_name, j_cfg in mm_jobs.items():
            if j_name == "gemini-google-banked":
                continue
            if "GEMINI_API_KEY" in json.dumps(j_cfg):
                if _job_env_name(j_cfg) == "sota-automation":
                    violations.append(
                        f"forbidden_secret_in_sota_automation:{j_name}:GEMINI_API_KEY"
                    )
                else:
                    violations.append(
                        f"forbidden_secret_outside_gemini_banked:{j_name}:GEMINI_API_KEY"
                    )

    expected_gemini_ref = (
        "google-github-actions/run-gemini-cli@f77273f4c914e4bf38440cf36a0369cb64a37489"
    )
    expected_cli_version = "0.72.0"
    expected_step_if = "steps.auth-check.outputs.has_key == 'true'"
    expected_model_ere = "^[A-Za-z0-9][A-Za-z0-9._:/-]*$"
    required_core_tools = ["read_file", "list_directory", "glob", "grep_search"]
    required_excluded_tools = {"run_shell_command", "write_file", "replace", "web_fetch"}
    required_context_files = {"AGENTS.md", "GEMINI.md", "REVIEW.md"}
    required_trust_guards = (
        "python3 -I -c",
        "[ -e .env ]",
        "[ -L .env ]",
        "[ -L .gemini ]",
        "[ -e .gemini/.env ]",
        "[ -L .gemini/.env ]",
        "[ -e gemini-artifacts ]",
        "[ -L gemini-artifacts ]",
        "pre_run_epoch_ns",
    )
    required_verify_env_exprs = {
        "GEMINI_SUMMARY": "${{ steps.run-gemini.outputs.summary }}",
        "GEMINI_ERROR": "${{ steps.run-gemini.outputs.error }}",
        "GEMINI_STEP_OUTCOME": "${{ steps.run-gemini.outcome }}",
        "EXPECTED_RUN_ID": "${{ github.run_id }}",
        "EXPECTED_RUN_ATTEMPT": "${{ github.run_attempt }}",
        "EXPECTED_JOB": "${{ github.job }}",
        "EXPECTED_SHA": "${{ github.sha }}",
        "PRE_RUN_EPOCH_NS": "${{ steps.trust-workspace.outputs.pre_run_epoch_ns }}",
        "PRODUCER_LOG_REL": "gemini-artifacts/stdout.log",
        "RECEIPT_PATH": "${{ runner.temp }}/gemini-review-receipt.json",
    }

    gemini_jobs_ok = True
    for is_omni, g_job in ((True, gemini_omni_job), (False, gemini_banked_job)):
        g_steps = g_job.get("steps") if isinstance(g_job, Mapping) else None
        if not isinstance(g_steps, Sequence) or isinstance(g_steps, (str, bytes)):
            gemini_jobs_ok = False
            break
        indexed_auth = [
            (idx, step)
            for idx, step in enumerate(g_steps)
            if isinstance(step, Mapping) and step.get("id") == "auth-check"
        ]
        indexed_checkout = [
            (idx, step)
            for idx, step in enumerate(g_steps)
            if isinstance(step, Mapping)
            and str(step.get("uses") or "").startswith("actions/checkout@")
        ]
        indexed_gemini_steps = [
            (idx, step)
            for idx, step in enumerate(g_steps)
            if isinstance(step, Mapping)
            and str(step.get("uses") or "").startswith("google-github-actions/run-gemini-cli@")
        ]
        indexed_trust = [
            (idx, step)
            for idx, step in enumerate(g_steps)
            if isinstance(step, Mapping)
            and "trustedFolders.json" in _strip_shell_comments(str(step.get("run") or ""))
        ]
        indexed_verify = [
            (idx, step)
            for idx, step in enumerate(g_steps)
            if isinstance(step, Mapping) and step.get("id") == "verify-output"
        ]
        if (
            len(indexed_auth) != 1
            or len(indexed_checkout) != 1
            or len(indexed_trust) != 1
            or len(indexed_gemini_steps) != 1
            or len(indexed_verify) != 1
        ):
            gemini_jobs_ok = False
            break
        auth_idx, auth_step = indexed_auth[0]
        checkout_idx, checkout_step = indexed_checkout[0]
        trust_idx, trust_step = indexed_trust[0]
        gemini_idx, g_step = indexed_gemini_steps[0]
        verify_idx, verify_step = indexed_verify[0]
        if not (auth_idx < checkout_idx < trust_idx < gemini_idx < verify_idx):
            gemini_jobs_ok = False
            break
        if any(
            _step_has_forbidden_continue_on_error(st) or _step_has_unguarded_working_dir(st)
            for st in (auth_step, checkout_step, trust_step, g_step, verify_step)
        ):
            gemini_jobs_ok = False
            break
        auth_run = str(auth_step.get("run") or "")
        auth_active = _strip_shell_comments(auth_run)
        if expected_model_ere not in auth_active or "${{" in auth_run:
            gemini_jobs_ok = False
            break
        if is_omni and not _verify_embedded_https_omniroute_validator(auth_run):
            gemini_jobs_ok = False
            break
        checkout_with = checkout_step.get("with")
        checkout_ref = str(checkout_step.get("uses") or "")
        _, _, checkout_sha = checkout_ref.partition("@")
        if (
            not _FULL_SHA_RE.fullmatch(checkout_sha)
            or checkout_step.get("if") != expected_step_if
            or not isinstance(checkout_with, Mapping)
            or checkout_with.get("persist-credentials") not in (False, "false")
        ):
            gemini_jobs_ok = False
            break
        g_with = g_step.get("with")
        if (
            str(g_step.get("uses") or "") != expected_gemini_ref
            or g_step.get("id") != "run-gemini"
            or g_step.get("if") != expected_step_if
            or not isinstance(g_with, Mapping)
            or str(g_with.get("gemini_cli_version") or "") != expected_cli_version
            or g_with.get("upload_artifacts") != "false"
            or g_with.get("use_vertex_ai") != "false"
            or g_with.get("use_gemini_code_assist") != "false"
        ):
            gemini_jobs_ok = False
            break
        try:
            parsed_settings = json.loads(str(g_with.get("settings") or ""))
        except json.JSONDecodeError:
            gemini_jobs_ok = False
            break
        if not isinstance(parsed_settings, Mapping):
            gemini_jobs_ok = False
            break
        tools_cfg = parsed_settings.get("tools")
        sec_cfg = parsed_settings.get("security")
        auth_cfg = sec_cfg.get("auth") if isinstance(sec_cfg, Mapping) else None
        adv_cfg = parsed_settings.get("advanced")
        ctx_cfg = parsed_settings.get("context")
        ctx_files = ctx_cfg.get("fileName") if isinstance(ctx_cfg, Mapping) else None
        exclude_tools = tools_cfg.get("exclude") if isinstance(tools_cfg, Mapping) else None
        if (
            not isinstance(tools_cfg, Mapping)
            or tools_cfg.get("core") != required_core_tools
            or not isinstance(exclude_tools, list)
            or not all(isinstance(t, str) for t in exclude_tools)
            or not required_excluded_tools.issubset(set(exclude_tools))
            or parsed_settings.get("mcpServers") != {}
            or not isinstance(auth_cfg, Mapping)
            or auth_cfg.get("selectedType") != "gemini-api-key"
            or not isinstance(adv_cfg, Mapping)
            or adv_cfg.get("ignoreLocalEnv") is not True
            or not isinstance(ctx_files, list)
            or not all(isinstance(f, str) for f in ctx_files)
            or not required_context_files.issubset(set(ctx_files))
        ):
            gemini_jobs_ok = False
            break
        trust_active = _strip_shell_comments(str(trust_step.get("run") or ""))
        if (
            trust_step.get("id") != "trust-workspace"
            or trust_step.get("if") != g_step.get("if")
            or not all(token in trust_active for token in required_trust_guards)
        ):
            gemini_jobs_ok = False
            break
        verify_run = str(verify_step.get("run") or "")
        verify_active = _strip_shell_comments(verify_run)
        verify_env = verify_step.get("env")
        if (
            verify_step.get("if") != g_step.get("if")
            or "python3 -I -c" not in verify_active
            or "O_NOFOLLOW" not in verify_active
            or "S_ISREG" not in verify_active
            or "st_mtime_ns" not in verify_active
            or "action_summary_producer_mismatch" not in verify_active
            or "${{" in verify_run
            or not isinstance(verify_env, Mapping)
            or any(verify_env.get(k) != v for k, v in required_verify_env_exprs.items())
        ):
            gemini_jobs_ok = False
            break

    if not gemini_jobs_ok:
        violations.append("multi_model_workflow_missing_pinned_readonly_gemini_action")

    # Also enforce shared HTTPS OmniRoute validator + valid POSIX ERE on Claude & Codex lanes.
    if isinstance(mm_jobs, Mapping):
        for sibling_name in ("claude-omniroute-or-anthropic-banked", "codex-omniroute-or-openai"):
            sibling_job = mm_jobs.get(sibling_name)
            if not isinstance(sibling_job, Mapping):
                continue
            s_steps = sibling_job.get("steps")
            if not isinstance(s_steps, Sequence) or isinstance(s_steps, (str, bytes)):
                violations.append(f"multi_model_workflow_weak_omniroute_validator:{sibling_name}")
                continue
            s_auth = next(
                (s for s in s_steps if isinstance(s, Mapping) and s.get("id") == "auth-check"),
                None,
            )
            s_run = str(s_auth.get("run") or "") if isinstance(s_auth, Mapping) else ""
            if expected_model_ere not in _strip_shell_comments(
                s_run
            ) or not _verify_embedded_https_omniroute_validator(s_run):
                violations.append(f"multi_model_workflow_weak_omniroute_validator:{sibling_name}")
    return violations


def _audit_github_automation(
    repo_root: Path,
    *,
    offline: bool,
) -> tuple[dict[str, Any], list[str]]:
    workflows_dir = repo_root / ".github" / "workflows"
    ruleset_path = repo_root / ".github" / "rulesets" / "protect-main.json"
    violations: list[str] = []
    records: list[WorkflowAuditRecordV1] = []
    workflow_texts: dict[str, str] = {}

    workflow_docs: dict[str, dict[str, Any]] = {}

    if not workflows_dir.is_dir():
        violations.append("missing_github_workflows_dir")
    else:
        for wf_path in sorted(workflows_dir.glob("*.y*ml")):
            raw_text = wf_path.read_text(encoding="utf-8")
            workflow_texts[wf_path.name] = raw_text
            try:
                loaded = _load_yaml12(raw_text)
            except yaml.YAMLError as exc:
                violations.append(f"invalid_workflow_yaml:{wf_path.name}:{exc}")
                continue
            if not isinstance(loaded, dict):
                violations.append(f"non_mapping_workflow:{wf_path.name}")
                continue
            raw_on = next(
                (value for key, value in loaded.items() if type(key) is str and key == "on"),
                None,
            )
            loaded["on"] = raw_on
            workflow_docs[wf_path.name] = loaded
            triggers = _normalize_workflow_triggers(raw_on)
            top_perms_empty = loaded.get("permissions") == {}
            if not top_perms_empty:
                violations.append(f"workflow_permissions_not_empty:{wf_path.name}")
            pinned = 0
            unpinned: list[str] = []
            for call_site, ref in _collect_workflow_uses(loaded):
                if ref.startswith(("./", "$/")):
                    if not _is_valid_same_repo_uses(ref, repo_root, call_site=call_site):
                        unpinned.append(ref)
                    continue
                _action, _, rev = ref.partition("@")
                if _FULL_SHA_RE.fullmatch(rev):
                    pinned += 1
                else:
                    unpinned.append(ref)
            if unpinned:
                violations.append(f"workflow_unpinned_actions:{wf_path.name}:{unpinned}")
            records.append(
                WorkflowAuditRecordV1(
                    file=wf_path.name,
                    name=str(loaded.get("name") or wf_path.stem),
                    triggers=triggers,
                    sha_pinned_actions_count=pinned,
                    unpinned_actions=unpinned,
                    top_level_permissions_empty=top_perms_empty,
                )
            )

    multi_model_txt = workflow_texts.get("multi-model-sota.yml", "")
    multi_model_doc = workflow_docs.get("multi-model-sota.yml")
    if not multi_model_txt or not isinstance(multi_model_doc, Mapping):
        violations.append("missing_workflow:multi-model-sota.yml")
    else:
        for forbidden_google_key in ("GOOGLE_API_KEY", "PALM_API_KEY", "VERTEX_API_KEY"):
            if forbidden_google_key in multi_model_txt:
                violations.append(f"forbidden_secret_in_workflow:{forbidden_google_key}")
        mm_on = multi_model_doc.get("on")
        dispatch = mm_on.get("workflow_dispatch") if isinstance(mm_on, Mapping) else None
        mm_inputs = dispatch.get("inputs") if isinstance(dispatch, Mapping) else None
        effort_cfg = mm_inputs.get("effort") if isinstance(mm_inputs, Mapping) else None
        if not isinstance(effort_cfg, Mapping) or effort_cfg.get("default") != "xhigh":
            violations.append("multi_model_workflow_missing_xhigh_effort_default")
        provider_cfg = mm_inputs.get("provider") if isinstance(mm_inputs, Mapping) else None
        provider_opts = provider_cfg.get("options") if isinstance(provider_cfg, Mapping) else None
        if (
            not isinstance(provider_opts, Sequence)
            or isinstance(provider_opts, (str, bytes))
            or "google-gemini" not in provider_opts
        ):
            violations.append("multi_model_workflow_missing_google_gemini_provider")
        mm_jobs = multi_model_doc.get("jobs")
        violations.extend(
            _audit_multi_model_gemini_jobs(mm_jobs if isinstance(mm_jobs, Mapping) else None)
        )
        codex_job = (
            mm_jobs.get("codex-omniroute-or-openai") if isinstance(mm_jobs, Mapping) else None
        )
        codex_steps = codex_job.get("steps") if isinstance(codex_job, Mapping) else None
        auth_run = ""
        direct_model_expr = ""
        omni_endpoint_expr = ""
        if isinstance(codex_steps, Sequence):
            for step in codex_steps:
                if not isinstance(step, Mapping):
                    continue
                if step.get("id") == "auth-check":
                    auth_run = str(step.get("run") or "")
                uses_val = str(step.get("uses") or "")
                with_map = step.get("with") if isinstance(step.get("with"), Mapping) else {}
                step_name = str(step.get("name") or "")
                if uses_val.startswith("openai/codex-action@") and "Direct OpenAI" in step_name:
                    direct_model_expr = str(with_map.get("model") or "")
                if uses_val.startswith("openai/codex-action@") and "OmniRoute" in step_name:
                    omni_endpoint_expr = str(with_map.get("responses-api-endpoint") or "")
        if "MODEL_INPUT:-gpt-6.3-astra" not in auth_run or (
            "gpt-6.3-astra" not in direct_model_expr
            and "steps.auth-check.outputs.codex_direct_model" not in direct_model_expr
        ):
            violations.append("multi_model_workflow_missing_sota_codex_default:gpt-6.3-astra")
        if "secrets.OMNIROUTE_BASE_URL" not in omni_endpoint_expr:
            violations.append("multi_model_workflow_missing_codex_responses_api_endpoint")

    if "compounding-sota-audit.yml" not in workflow_texts:
        violations.append("missing_workflow:compounding-sota-audit.yml")

    ruleset_present = ruleset_path.is_file()
    ruleset_active_ok = False
    if not ruleset_present:
        violations.append("missing_protect_main_ruleset_snapshot")
    else:
        try:
            ruleset_doc = json.loads(ruleset_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            ruleset_doc = None
            violations.append(f"invalid_protect_main_ruleset_json:{exc}")
        if isinstance(ruleset_doc, Mapping):
            rules_list = ruleset_doc.get("rules")
            rule_map = (
                {
                    str(r.get("type")): r.get("parameters") or {}
                    for r in rules_list
                    if isinstance(r, Mapping) and r.get("type")
                }
                if isinstance(rules_list, list)
                else {}
            )
            req_checks = rule_map.get("required_status_checks")
            strict_policy = (
                isinstance(req_checks, Mapping)
                and req_checks.get("strict_required_status_checks_policy") is True
            )
            ruleset_active_ok = (
                ruleset_doc.get("name") == "protect-main"
                and ruleset_doc.get("target") == "branch"
                and ruleset_doc.get("enforcement") == "active"
                and ruleset_doc.get("bypass_actors") == []
                and "pull_request" in rule_map
                and strict_policy
            )
            if not ruleset_active_ok:
                violations.append("protect_main_ruleset_not_active_or_strict")

    open_prs: list[dict[str, Any]] = []
    open_prs_probe: dict[str, Any]
    if offline:
        open_prs_probe = {"skipped": True, "ok": True, "open_prs": [], "error": None}
    else:
        gh_bin = shutil.which("gh")
        if not gh_bin:
            open_prs_probe = {
                "skipped": False,
                "ok": False,
                "open_prs": [],
                "error": "gh_cli_missing",
            }
        else:
            try:
                proc = subprocess.run(  # noqa: S603
                    [
                        gh_bin,
                        "pr",
                        "list",
                        "--state",
                        "open",
                        "--json",
                        "number,title,headRefName,mergeStateStatus",
                    ],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=8,
                )
                if proc.returncode != 0:
                    err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
                    open_prs_probe = {
                        "skipped": False,
                        "ok": False,
                        "open_prs": [],
                        "error": err_msg[:200],
                    }
                else:
                    parsed_prs = json.loads(proc.stdout or "[]")
                    if not isinstance(parsed_prs, list):
                        open_prs_probe = {
                            "skipped": False,
                            "ok": False,
                            "open_prs": [],
                            "error": "unexpected_gh_pr_list_payload",
                        }
                    else:
                        for pr in parsed_prs:
                            if isinstance(pr, Mapping) and "number" in pr:
                                open_prs.append(
                                    {
                                        "number": int(pr["number"]),
                                        "title": str(pr.get("title") or ""),
                                        "headRefName": str(pr.get("headRefName") or ""),
                                        "mergeStateStatus": str(pr.get("mergeStateStatus") or ""),
                                    }
                                )
                        open_prs_probe = {
                            "skipped": False,
                            "ok": True,
                            "open_prs": open_prs,
                            "error": None,
                        }
            except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError) as exc:
                open_prs_probe = {
                    "skipped": False,
                    "ok": False,
                    "open_prs": [],
                    "error": str(exc),
                }

    return (
        {
            "workflows_count": len(records),
            "workflows": [rec.model_dump() for rec in records],
            "protect_main_ruleset_present": ruleset_present,
            "protect_main_ruleset_active_ok": ruleset_active_ok,
            "open_prs_probe": open_prs_probe,
        },
        violations,
    )


def _validate_iso_utc_timestamp(
    raw_ts: Any,
    *,
    now_utc: datetime,
    max_age_hours: float,
    prefix: str = "tab_manifest",
) -> tuple[str | None, str | None]:
    """Validate an ISO-8601 UTC timestamp within freshness and future-skew bounds."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None, f"{prefix}_missing_generated_at_utc"
    ts_str = raw_ts.strip()
    try:
        parsed = datetime.fromisoformat(ts_str)
    except ValueError:
        return None, f"{prefix}_invalid_generated_at_utc:{ts_str}"
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None, f"{prefix}_naive_generated_at_utc:{ts_str}"
    parsed_utc = parsed.astimezone(UTC)
    if isinstance(max_age_hours, bool) or not math.isfinite(max_age_hours) or max_age_hours <= 0:
        return None, f"{prefix}_invalid_max_age_hours:{max_age_hours}"
    future_skew_secs = (parsed_utc - now_utc).total_seconds()
    if future_skew_secs > TAB_MANIFEST_MAX_FUTURE_SKEW_SECONDS:
        return None, f"{prefix}_future_generated_at_utc:{ts_str}"
    age_secs = (now_utc - parsed_utc).total_seconds()
    if age_secs > max_age_hours * 3600.0:
        return None, f"{prefix}_stale_generated_at_utc:{ts_str}"
    return parsed_utc.isoformat(), None


def _validate_tab_manifest_timestamp(
    raw_ts: Any,
    *,
    now_utc: datetime,
    max_age_hours: float,
) -> tuple[str | None, str | None]:
    """Validate ISO-8601 UTC ``generated_at_utc`` within freshness and future-skew bounds."""
    return _validate_iso_utc_timestamp(
        raw_ts,
        now_utc=now_utc,
        max_age_hours=max_age_hours,
        prefix="tab_manifest",
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate_key:{key}")
        obj[key] = value
    return obj


def _consistent_execution(doc: Mapping[str, Any], evidence: TabEvidence) -> bool:
    """Require a distinct producer execution record. The receipt digest covers bytes only."""
    run = doc.get("execution")
    if not isinstance(run, Mapping):
        return False
    command = run.get("command")
    digest = run.get("output_sha256")
    if not (
        evidence.producer
        and evidence.producer.strip()
        and run.get("producer") == evidence.producer
        and run.get("revision") == evidence.recorded_revision
        and isinstance(command, str)
        and command.strip()
        and type(run.get("exit_code")) is int
        and run["exit_code"] == 0
        and isinstance(digest, str)
        and _SHA256_HEX_RE.fullmatch(digest)
        and doc.get("status") in ("completed", "done", "verified")
    ):
        return False
    try:
        start = datetime.fromisoformat(run["started_at_utc"])
        end = datetime.fromisoformat(run["ended_at_utc"])
        generated = datetime.fromisoformat(doc["generated_at_utc"])
        return start.tzinfo == end.tzinfo == UTC and start <= end <= generated
    except (KeyError, TypeError, ValueError):
        return False


def _validate_tab_output_artifact(
    *,
    idx: int,
    tab_rec: OrcaTabRecordV1,
    worktree_resolved: Path | None,
    now_utc: datetime,
    max_age_hours: float,
    expected_commit_sha: str | None,
    seen_artifact_paths: dict[Path, int],
    historical: bool,
    evidence: TabEvidence | None,
    manifest_time: str | None,
) -> list[str]:
    """Verify digest, freshness, outcome, revision, identity & empty-output contract."""
    errors: list[str] = []
    artifact_str = tab_rec.output_artifact.strip()
    resolved_art: Path | None = None
    if artifact_str:
        art_path = Path(artifact_str)
        candidate: Path | None = None
        if art_path.is_absolute():
            if art_path.is_file():
                candidate = art_path
        elif worktree_resolved is not None and (worktree_resolved / art_path).is_file():
            candidate = worktree_resolved / art_path
        elif art_path.is_file():
            candidate = art_path
        if candidate is not None:
            try:
                cand_resolved = candidate.resolve()
                if cand_resolved.is_file():
                    resolved_art = cand_resolved
            except OSError:
                resolved_art = None
    if resolved_art is None:
        errors.append(f"tab[{idx}]:output_artifact_missing:{tab_rec.output_artifact}")
        return errors

    prev_idx = seen_artifact_paths.get(resolved_art)
    if prev_idx is not None:
        errors.append(
            f"tab[{idx}]:output_artifact_reused_across_tabs:prev_tab={prev_idx}:{resolved_art}"
        )
    else:
        seen_artifact_paths[resolved_art] = idx

    try:
        art_stat = resolved_art.stat()
        art_bytes = resolved_art.read_bytes()
    except OSError as exc:
        errors.append(f"tab[{idx}]:output_artifact_read_error:{exc}")
        return errors

    # 1. Cryptographic digest binding.
    actual_sha256 = hashlib.sha256(art_bytes).hexdigest()
    rec_sha256 = (tab_rec.output_artifact_sha256 or "").strip()
    if not rec_sha256:
        errors.append(f"tab[{idx}]:output_artifact_missing_sha256")
    elif _SHA256_HEX_RE.fullmatch(rec_sha256) is None:
        errors.append(f"tab[{idx}]:output_artifact_invalid_sha256:{rec_sha256}")
    elif rec_sha256 != actual_sha256:
        errors.append(
            f"tab[{idx}]:output_artifact_sha256_mismatch:"
            f"expected={rec_sha256}:actual={actual_sha256}"
        )

    # 2. Freshness binding (filesystem mtime + attested output_artifact_generated_at_utc).
    mtime_utc = datetime.fromtimestamp(art_stat.st_mtime, tz=UTC)
    if isinstance(max_age_hours, bool) or not math.isfinite(max_age_hours) or max_age_hours <= 0:
        errors.append(f"tab[{idx}]:output_artifact_invalid_max_age_hours:{max_age_hours}")
    else:
        mtime_future_secs = (mtime_utc - now_utc).total_seconds()
        if mtime_future_secs > TAB_MANIFEST_MAX_FUTURE_SKEW_SECONDS:
            errors.append(f"tab[{idx}]:output_artifact_future_mtime:{mtime_utc.isoformat()}")
        mtime_age_secs = (now_utc - mtime_utc).total_seconds()
        if mtime_age_secs > max_age_hours * 3600.0:
            errors.append(f"tab[{idx}]:output_artifact_stale_mtime:{mtime_utc.isoformat()}")

    _art_ts_norm, art_ts_err = _validate_iso_utc_timestamp(
        tab_rec.output_artifact_generated_at_utc,
        now_utc=now_utc,
        max_age_hours=max_age_hours,
        prefix="output_artifact",
    )
    if art_ts_err is not None:
        errors.append(f"tab[{idx}]:{art_ts_err}")

    # Scheduled evidence uses the attested revision. Dedicated validation also
    # requires the checkout and producing worktree to remain at that revision.
    rec_commit = (tab_rec.output_artifact_commit_sha or "").strip()
    if historical:
        expected_commit_sha = rec_commit
    valid_expected_sha = (
        expected_commit_sha
        if isinstance(expected_commit_sha, str) and _FULL_SHA_RE.fullmatch(expected_commit_sha)
        else None
    )
    if valid_expected_sha is None and not historical:
        errors.append(f"tab[{idx}]:repo_git_head_sha_unavailable:{expected_commit_sha}")
    valid_rec_commit = rec_commit if _FULL_SHA_RE.fullmatch(rec_commit) else None
    if not rec_commit:
        errors.append(f"tab[{idx}]:output_artifact_missing_commit_sha")
    elif valid_rec_commit is None:
        errors.append(f"tab[{idx}]:output_artifact_invalid_commit_sha:{rec_commit}")
    elif valid_expected_sha is not None and valid_rec_commit != valid_expected_sha:
        errors.append(
            f"tab[{idx}]:output_artifact_commit_sha_mismatch:"
            f"expected={valid_expected_sha}:actual={valid_rec_commit}"
        )

    valid_worktree_head_sha: str | None = None
    if not historical and worktree_resolved is not None and _is_git_worktree(worktree_resolved):
        wt_head_sha = _resolve_git_head_sha(worktree_resolved)
        if _FULL_SHA_RE.fullmatch(wt_head_sha) is None:
            errors.append(f"tab[{idx}]:output_artifact_worktree_head_unavailable:{wt_head_sha}")
        else:
            valid_worktree_head_sha = wt_head_sha
            if valid_rec_commit is not None and wt_head_sha != valid_rec_commit:
                errors.append(
                    f"tab[{idx}]:output_artifact_worktree_head_mismatch:"
                    f"worktree_head={wt_head_sha}:receipt={valid_rec_commit}"
                )
            elif valid_expected_sha is not None and wt_head_sha != valid_expected_sha:
                errors.append(
                    f"tab[{idx}]:output_artifact_worktree_head_mismatch:"
                    f"worktree_head={wt_head_sha}:expected={valid_expected_sha}"
                )

    in_worktree = worktree_resolved is not None and resolved_art.is_relative_to(worktree_resolved)

    # 6. Valid empty-output producer contract (reject unbound zero-byte outputs).
    if len(art_bytes) == 0:
        if evidence is not None:
            errors.append(f"tab[{idx}]:execution_unverified")
        if tab_rec.output_artifact_allow_empty is not True:
            errors.append(f"tab[{idx}]:output_artifact_empty_not_allowed:{tab_rec.output_artifact}")
        if rec_sha256 != _EMPTY_SHA256:
            errors.append(f"tab[{idx}]:output_artifact_empty_sha256_not_attested")
        if tab_rec.output_artifact_ok is not True:
            errors.append(f"tab[{idx}]:output_artifact_empty_requires_ok_true")
        if not in_worktree:
            errors.append(
                f"tab[{idx}]:output_artifact_empty_outside_worktree:{tab_rec.output_artifact}"
            )
        return errors

    # Nonempty artifacts must be valid UTF-8 JSON object receipts carrying producer identity.
    artifact_doc: Mapping[str, Any] | None = None
    art_text: str | None = None
    try:
        art_text = art_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"tab[{idx}]:output_artifact_invalid_utf8_json:{exc}")
    if art_text is not None:
        try:
            parsed_art = json.loads(art_text, object_pairs_hook=_unique_object)
        except ValueError as exc:
            errors.append(f"tab[{idx}]:output_artifact_invalid_json:{exc}")
        else:
            if isinstance(parsed_art, Mapping):
                artifact_doc = parsed_art
            else:
                errors.append(f"tab[{idx}]:output_artifact_json_not_mapping")

    # 3. Outcome binding.
    if tab_rec.output_artifact_ok is False:
        errors.append(f"tab[{idx}]:output_artifact_ok_false")
    if artifact_doc is not None:
        if "ok" in artifact_doc and not isinstance(artifact_doc["ok"], bool):
            errors.append(f"tab[{idx}]:output_artifact_json_ok_not_boolean")
        elif artifact_doc.get("ok") is False:
            errors.append(f"tab[{idx}]:output_artifact_json_ok_false")
        raw_art_status = artifact_doc.get("status")
        if isinstance(raw_art_status, str) and raw_art_status.strip().lower() in {
            "failed",
            "error",
            "cancelled",
            "canceled",
        }:
            errors.append(f"tab[{idx}]:output_artifact_json_status_failed:{raw_art_status.strip()}")
        for code_key in ("exit_code", "returncode"):
            if code_key in artifact_doc and artifact_doc[code_key] is not None:
                code_val = artifact_doc[code_key]
                if isinstance(code_val, bool) or not isinstance(code_val, int) or code_val != 0:
                    errors.append(f"tab[{idx}]:output_artifact_json_nonzero_{code_key}:{code_val}")
        if tab_rec.output_artifact_ok is not True and artifact_doc.get("ok") is not True:
            errors.append(f"tab[{idx}]:output_artifact_missing_passing_outcome")
    elif tab_rec.output_artifact_ok is not True:
        errors.append(f"tab[{idx}]:output_artifact_missing_passing_outcome")

    # 2c, 4b, 5. Embedded JSON freshness, revision & complete producer identity binding.
    emb_revision_matches = False
    emb_worktree_matches = False
    emb_tab_id_matches = False
    if artifact_doc is not None:
        _emb_ts_norm, emb_ts_err = _validate_iso_utc_timestamp(
            artifact_doc.get("generated_at_utc"),
            now_utc=now_utc,
            max_age_hours=max_age_hours,
            prefix="output_artifact_json",
        )
        if emb_ts_err is not None:
            errors.append(f"tab[{idx}]:{emb_ts_err}")

        rev_keys_present = 0
        rev_keys_all_match = True
        for rev_key in ("git_head_sha", "commit", "head_sha", "revision"):
            if rev_key in artifact_doc and artifact_doc[rev_key] is not None:
                rev_keys_present += 1
                emb_rev = artifact_doc[rev_key]
                if not isinstance(emb_rev, str) or _FULL_SHA_RE.fullmatch(emb_rev.strip()) is None:
                    rev_keys_all_match = False
                    errors.append(f"tab[{idx}]:output_artifact_json_invalid_{rev_key}:{emb_rev}")
                else:
                    emb_rev_clean = emb_rev.strip()
                    rev_key_ok = True
                    if valid_expected_sha is not None and emb_rev_clean != valid_expected_sha:
                        rev_key_ok = False
                        errors.append(
                            f"tab[{idx}]:output_artifact_json_revision_mismatch:"
                            f"{rev_key}={emb_rev_clean}:expected={valid_expected_sha}"
                        )
                    if (
                        valid_rec_commit is not None
                        and valid_rec_commit != valid_expected_sha
                        and emb_rev_clean != valid_rec_commit
                    ):
                        rev_key_ok = False
                        errors.append(
                            f"tab[{idx}]:output_artifact_json_revision_mismatch:"
                            f"{rev_key}={emb_rev_clean}:receipt={valid_rec_commit}"
                        )
                    if (
                        valid_worktree_head_sha is not None
                        and valid_worktree_head_sha not in {valid_expected_sha, valid_rec_commit}
                        and emb_rev_clean != valid_worktree_head_sha
                    ):
                        rev_key_ok = False
                        errors.append(
                            f"tab[{idx}]:output_artifact_json_revision_mismatch:"
                            f"{rev_key}={emb_rev_clean}:worktree_head={valid_worktree_head_sha}"
                        )
                    if not rev_key_ok or valid_expected_sha is None or valid_rec_commit is None:
                        rev_keys_all_match = False
        if rev_keys_present == 0:
            errors.append(f"tab[{idx}]:output_artifact_json_missing_revision")
        elif rev_keys_all_match:
            emb_revision_matches = True

        if "worktree" not in artifact_doc or artifact_doc["worktree"] is None:
            errors.append(f"tab[{idx}]:output_artifact_json_missing_worktree")
        else:
            emb_wt = artifact_doc["worktree"]
            if not isinstance(emb_wt, str) or not emb_wt.strip():
                errors.append(f"tab[{idx}]:output_artifact_json_invalid_worktree")
            else:
                try:
                    emb_wt_resolved: Path | None = Path(emb_wt.strip()).resolve()
                except OSError:
                    emb_wt_resolved = None
                if worktree_resolved is not None and emb_wt_resolved == worktree_resolved:
                    emb_worktree_matches = True
                else:
                    errors.append(
                        f"tab[{idx}]:output_artifact_worktree_mismatch:"
                        f"embedded={emb_wt.strip()}:tab={tab_rec.worktree}"
                    )

        id_keys_present = 0
        id_keys_all_match = True
        tab_id_expected = tab_rec.id.strip()
        for id_key in ("tab_id", "id"):
            if id_key in artifact_doc and artifact_doc[id_key] is not None:
                id_keys_present += 1
                emb_id = artifact_doc[id_key]
                if not isinstance(emb_id, str) or not emb_id.strip():
                    id_keys_all_match = False
                    errors.append(f"tab[{idx}]:output_artifact_json_invalid_{id_key}")
                elif tab_id_expected and emb_id.strip() == tab_id_expected:
                    pass
                else:
                    id_keys_all_match = False
                    errors.append(
                        f"tab[{idx}]:output_artifact_tab_id_mismatch:"
                        f"{id_key}={emb_id.strip()}:tab={tab_rec.id}"
                    )
        if id_keys_present == 0:
            errors.append(f"tab[{idx}]:output_artifact_json_missing_tab_id")
        elif id_keys_all_match:
            emb_tab_id_matches = True

    if not (emb_worktree_matches and emb_tab_id_matches and emb_revision_matches):
        errors.append(f"tab[{idx}]:output_artifact_unbound_identity:{tab_rec.output_artifact}")

    if evidence is not None and artifact_doc is not None:
        producer = artifact_doc.get("producer")
        evidence.producer = producer if isinstance(producer, str) else None
        if (
            tab_rec.status not in ("completed", "done", "verified")
            or _emb_ts_norm != _art_ts_norm
            or not _consistent_execution(artifact_doc, evidence)
        ):
            errors.append(f"tab[{idx}]:execution_unverified")
        elif manifest_time and _art_ts_norm:
            # Producer end <= artifact generation (checked above). Apply the existing
            # clock tolerance once between artifact and envelope, never as an age limit.
            lag = datetime.fromisoformat(_art_ts_norm) - datetime.fromisoformat(manifest_time)
            if lag.total_seconds() > TAB_MANIFEST_MAX_FUTURE_SKEW_SECONDS:
                errors.append(f"tab[{idx}]:manifest_predates_artifact")
            elif not errors:
                evidence.ended_at_utc = artifact_doc["execution"]["ended_at_utc"]
                evidence.producer_completed = True
                checks = artifact_doc.get("checks")
                if isinstance(checks, Mapping) and checks:
                    if any(value is False for value in checks.values()):
                        evidence.reported_checks_passed = False
                    elif all(value is True for value in checks.values()):
                        evidence.reported_checks_passed = True
    return errors


def _worktree_page(data: Any) -> tuple[list[dict[str, Any]], dict[str, Any], str | None]:
    """Retain the visible page and aggregate host coverage without publishing host IDs."""
    if not isinstance(data, Mapping) or data.get("ok") is not True:
        return [], {}, "worktree_list_not_ok"
    result = data.get("result")
    if not isinstance(result, Mapping) or not isinstance(result.get("worktrees"), list):
        return [], {}, "unexpected_worktree_list_shape"
    items = result["worktrees"]
    rows = [
        {
            "name": item.get("displayName") or item.get("name"),
            "branch": item.get("branch"),
            "status": item.get("status"),
            "path": item.get("path"),
        }
        for item in items
        if isinstance(item, Mapping)
    ]
    total = result.get("totalCount")
    truncated = result.get("truncated")
    scope = {
        "total_count": total if type(total) is int and total >= 0 else None,
        "truncated": truncated if type(truncated) is bool else None,
        "covered_hosts": None,
        "omitted_hosts": None,
    }
    hosts = result.get("hostScope")
    if not isinstance(hosts, Mapping):
        return rows, scope, "worktree_scope_unknown"
    covered = hosts.get("hostIds")
    omitted = hosts.get("omittedHostIds")
    if not (
        isinstance(covered, list)
        and isinstance(omitted, list)
        and all(isinstance(host, str) and host for host in (*covered, *omitted))
    ):
        return rows, scope, "worktree_scope_invalid"
    scope.update(covered_hosts=len(covered), omitted_hosts=len(omitted))
    if not covered and not omitted:
        return rows, scope, "worktree_scope_unknown"
    if len(rows) != len(items) or any(item.get("hostId") not in covered for item in items):
        return rows, scope, "worktree_host_unknown"
    if scope["truncated"] is True:
        return rows, scope, "worktree_list_truncated"
    if scope["truncated"] is None or scope["total_count"] != len(rows):
        return rows, scope, "worktree_count_unconfirmed"
    if omitted:
        return rows, scope, "worktree_hosts_omitted"
    return rows, scope, None


def _probe_orca_fleet(
    *,
    offline: bool,
    repo_root: Path,
    tab_manifest_path: Path | None,
    max_tab_manifest_age_hours: float = DEFAULT_TAB_MANIFEST_MAX_AGE_HOURS,
    expected_commit_sha: str | None = None,
    historical: bool = False,
    evidence: TabEvidence | None = None,
) -> dict[str, Any]:
    if offline:
        return {"skipped": True}

    if evidence is None:
        evidence = TabEvidence()
    status_info = orca_status(None)
    worktree_scope: dict[str, Any] = {}
    worktrees_safe: list[dict[str, Any]] = []
    try:
        orca_bin = _resolve_orca_executable()
    except FileNotFoundError as exc:
        orca_bin = None
        status_info["error"] = str(exc)

    if orca_bin is not None:
        try:
            st_proc = subprocess.run(  # noqa: S603
                [orca_bin, "status", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=8,
            )
            if st_proc.returncode == 0:
                status_info = orca_status(json.loads(st_proc.stdout))
            else:
                status_info["error"] = f"exit={st_proc.returncode}"
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            status_info["error"] = str(exc)

        worktrees_error: str | None = None
        try:
            wt_proc = subprocess.run(  # noqa: S603
                [orca_bin, "worktree", "list", "--repo", f"path:{repo_root.resolve()}", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=8,
            )
            if wt_proc.returncode != 0:
                worktrees_error = f"exit={wt_proc.returncode}"
            else:
                worktrees_safe, worktree_scope, worktrees_error = _worktree_page(
                    json.loads(wt_proc.stdout)
                )
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            worktrees_error = str(exc)
    else:
        worktrees_error = status_info.get("error") or "orca_binary_missing"

    validated_tabs: list[dict[str, Any]] = []
    tab_manifest_present = False
    tab_manifest_ok = True
    tab_manifest_generated_at_utc: str | None = None
    tab_errors: list[str] = []
    if tab_manifest_path is None:
        tab_manifest_ok = False
        tab_errors.append("tab_manifest_missing:<none>")
    elif not tab_manifest_path.is_file():
        tab_manifest_ok = False
        tab_errors.append(f"tab_manifest_missing:{tab_manifest_path}")
    else:
        tab_manifest_present = True
        now_utc = datetime.now(UTC)
        try:
            raw_manifest_bytes = tab_manifest_path.read_bytes()
        except OSError as exc:
            tab_manifest_ok = False
            tab_errors.append(f"tab_manifest_read_error:{exc}")
            tab_doc = None
        else:
            if len(raw_manifest_bytes) == 0:
                tab_manifest_ok = False
                tab_errors.append(f"tab_manifest_empty_file:{tab_manifest_path}")
                tab_doc = None
            else:
                try:
                    tab_doc = json.loads(
                        raw_manifest_bytes.decode("utf-8"), object_pairs_hook=_unique_object
                    )
                except ValueError as exc:
                    tab_manifest_ok = False
                    tab_errors.append(f"tab_manifest_json_error:{exc}")
                    tab_doc = None
        evidence.verdict = "unverified"
        if isinstance(tab_doc, Mapping):
            tab_manifest_generated_at_utc, ts_err = _validate_tab_manifest_timestamp(
                tab_doc.get("generated_at_utc"),
                now_utc=now_utc,
                max_age_hours=max_tab_manifest_age_hours,
            )
            if ts_err is not None:
                tab_manifest_ok = False
                tab_errors.append(ts_err)
            raw_tabs = tab_doc.get("tabs")
            if not isinstance(raw_tabs, list):
                tab_manifest_ok = False
                tab_errors.append("tab_manifest_missing_tabs_list")
            elif len(raw_tabs) == 0:
                tab_manifest_ok = False
                tab_errors.append("tab_manifest_empty_tabs")
            else:
                seen_tab_ids: dict[str, int] = {}
                seen_artifact_paths: dict[Path, int] = {}
                for idx, raw_tab in enumerate(raw_tabs):
                    if not isinstance(raw_tab, Mapping):
                        tab_manifest_ok = False
                        tab_errors.append(f"tab[{idx}]:not_mapping")
                        continue
                    try:
                        tab_rec = OrcaTabRecordV1(**dict(raw_tab))
                    except Exception as exc:  # noqa: BLE001
                        tab_manifest_ok = False
                        tab_errors.append(f"tab[{idx}]:{exc}")
                        continue
                    tab_item_errors: list[str] = []
                    tab_id_clean = tab_rec.id.strip()
                    target = evidence if tab_id_clean == "AGY-EXT4-CONV" else None
                    if target is not None:
                        recorded = (tab_rec.output_artifact_commit_sha or "").strip()
                        if _FULL_SHA_RE.fullmatch(recorded):
                            target.recorded_revision = recorded
                            if expected_commit_sha and _FULL_SHA_RE.fullmatch(expected_commit_sha):
                                target.matches_live_head = recorded == expected_commit_sha
                    if not tab_id_clean:
                        tab_item_errors.append(f"tab[{idx}]:empty_tab_id")
                    elif tab_id_clean in seen_tab_ids:
                        tab_item_errors.append(
                            f"tab[{idx}]:duplicate_tab_id:{tab_id_clean}:prev_tab={seen_tab_ids[tab_id_clean]}"
                        )
                    else:
                        seen_tab_ids[tab_id_clean] = idx
                    if tab_rec.status not in ALLOWED_ORCA_TAB_STATUSES:
                        tab_item_errors.append(f"tab[{idx}]:invalid_status:{tab_rec.status}")
                    elif tab_rec.status == "failed":
                        tab_item_errors.append(f"tab[{idx}]:tab_status_failed")
                    worktree_str = tab_rec.worktree.strip()
                    worktree_path = Path(worktree_str) if worktree_str else None
                    worktree_exists = worktree_path is not None and worktree_path.is_dir()
                    worktree_resolved: Path | None = None
                    if not worktree_exists:
                        tab_item_errors.append(f"tab[{idx}]:worktree_missing:{tab_rec.worktree}")
                    elif worktree_path is not None:
                        worktree_resolved = worktree_path.resolve()
                    tab_item_errors.extend(
                        _validate_tab_output_artifact(
                            idx=idx,
                            tab_rec=tab_rec,
                            worktree_resolved=worktree_resolved,
                            now_utc=now_utc,
                            max_age_hours=max_tab_manifest_age_hours,
                            expected_commit_sha=expected_commit_sha,
                            seen_artifact_paths=seen_artifact_paths,
                            historical=historical,
                            evidence=target,
                            manifest_time=tab_manifest_generated_at_utc,
                        )
                    )
                    if tab_item_errors:
                        tab_manifest_ok = False
                        tab_errors.extend(tab_item_errors)
                    else:
                        validated_tabs.append(tab_rec.model_dump())
                if tab_manifest_ok:
                    if "AGY-EXT4-CONV" not in seen_tab_ids:
                        evidence.verdict = "unavailable"
                    else:
                        evidence.verdict = "self-attested"
        elif tab_manifest_ok:
            tab_manifest_ok = False
            tab_errors.append("tab_manifest_not_mapping")

    if not tab_manifest_ok:
        evidence.producer_completed = None
        evidence.ended_at_utc = None
        evidence.reported_checks_passed = None
    return {
        "skipped": False,
        "status": status_info,
        "worktrees_ok": worktrees_error is None,
        "worktrees_scope": worktree_scope,
        "worktrees_error": worktrees_error,
        "worktrees_count": len(worktrees_safe),
        "worktrees": worktrees_safe,
        "tab_manifest_present": tab_manifest_present,
        "tab_manifest_ok": tab_manifest_ok,
        "tab_manifest_generated_at_utc": tab_manifest_generated_at_utc,
        "tab_errors": tab_errors,
        "tabs_count": len(validated_tabs),
        "tabs": validated_tabs,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _inspect_live_execution_flags(repo_root: Path) -> tuple[bool, list[str]]:
    """Inspect canonical manifests to confirm `live_execution_enabled` stays False."""
    observed_any_true = False
    flag_violations: list[str] = []

    arch_path = repo_root / "ARCHITECTURE_MANIFEST.json"
    if arch_path.is_file():
        try:
            arch_doc = json.loads(arch_path.read_text(encoding="utf-8"))
            if isinstance(arch_doc, Mapping) and arch_doc.get("live_execution_enabled") is True:
                observed_any_true = True
                flag_violations.append("live_execution_enabled_true:ARCHITECTURE_MANIFEST.json")
        except (OSError, json.JSONDecodeError):
            pass

    llm_path = repo_root / "LLM_HARNESS_MANIFEST.json"
    if llm_path.is_file():
        try:
            llm_doc = json.loads(llm_path.read_text(encoding="utf-8"))
            lanes = llm_doc.get("compounding_lanes") if isinstance(llm_doc, Mapping) else None
            if isinstance(lanes, Mapping):
                tv_lane = lanes.get("half-auto-tv")
                if isinstance(tv_lane, Mapping) and tv_lane.get("live_execution_enabled") is True:
                    observed_any_true = True
                    flag_violations.append("live_execution_enabled_true:LLM_HARNESS_MANIFEST.tv")
                live_lane = lanes.get("live")
                adr_tiers = (
                    live_lane.get("adr_0029_tiers") if isinstance(live_lane, Mapping) else None
                )
                if (
                    isinstance(adr_tiers, Mapping)
                    and adr_tiers.get("live_execution_enabled_default") is True
                ):
                    observed_any_true = True
                    flag_violations.append("live_execution_enabled_true:LLM_HARNESS_MANIFEST.live")
        except (OSError, json.JSONDecodeError):
            pass

    return observed_any_true, flag_violations


def build_sota_tracking_manifest(
    *,
    repo_root: Path = REPO_ROOT,
    offline: bool = False,
    output_path: Path | None = None,
    tab_manifest_path: Path | None = DEFAULT_TAB_MANIFEST_PATH,
    scheduled: bool = False,
    strict: bool = True,
    max_tab_manifest_age_hours: float = DEFAULT_TAB_MANIFEST_MAX_AGE_HOURS,
) -> dict[str, Any]:
    """Build, validate, redact-check, and optionally atomically write the tracking manifest."""
    violations: list[str] = []

    risk_path = repo_root / "src" / "tier0_sota" / "risk.py"
    risk_sha = hashlib.sha256(risk_path.read_bytes()).hexdigest() if risk_path.is_file() else ""
    risk_ok = risk_sha == EXPECTED_RISK_SHA256
    if not risk_ok:
        violations.append(f"risk_kernel_sha256_mismatch:{risk_sha}")

    live_exec_enabled, live_flag_violations = _inspect_live_execution_flags(repo_root)
    violations.extend(live_flag_violations)

    repo_manifests = _collect_repo_manifests(repo_root)
    for rec in repo_manifests:
        if not rec.present:
            violations.append(f"missing_repo_manifest:{rec.path}")
        elif not rec.valid_json:
            violations.append(f"invalid_repo_manifest_json:{rec.path}")

    codex_cfg_path = repo_root / ".codex" / "config.toml"
    if not codex_cfg_path.is_file():
        violations.append("missing_codex_config")
    else:
        try:
            codex_cfg = tomllib.loads(codex_cfg_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            codex_cfg = {}
            violations.append(f"invalid_codex_config:{exc}")
        if codex_cfg.get("model") != "gpt-6.3-astra":
            violations.append(f"codex_model_not_sota:{codex_cfg.get('model')!r}")
        if codex_cfg.get("model_reasoning_effort") != "xhigh":
            violations.append(f"codex_effort_not_xhigh:{codex_cfg.get('model_reasoning_effort')!r}")
        if not codex_normal_speed_default(codex_cfg):
            violations.append("codex_speed_default_not_normal")

    gh_audit, gh_violations = _audit_github_automation(repo_root, offline=offline)
    violations.extend(gh_violations)

    conv_report = run_convergence_audit(repo_root=repo_root, offline=offline, output_path=None)
    conv_summary = _build_cli_json_summary(conv_report, offline=offline)
    if not conv_report.get("ok"):
        violations.append(f"convergence_audit_failed:{conv_report.get('errors')}")
    if not offline:
        host_drift_items = (conv_report.get("host_probes") or {}).get("drift_items") or []
        for drift_item in host_drift_items:
            violations.append(f"convergence_host_drift:{drift_item}")

    checkout = None
    marker = None
    if scheduled:
        marker = _applied_marker()
        try:
            checkout = _live_checkout(repo_root)
        except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
            print(f"live_checkout unavailable: {type(exc).__name__}", file=sys.stderr)
        git_head_sha = checkout["head_sha"] if checkout else "unknown"
    else:
        git_head_sha = _resolve_git_head_sha(repo_root)
    evidence = TabEvidence()
    orca_fleet = _probe_orca_fleet(
        repo_root=repo_root,
        offline=offline,
        tab_manifest_path=tab_manifest_path,
        max_tab_manifest_age_hours=max_tab_manifest_age_hours,
        expected_commit_sha=git_head_sha,
        historical=scheduled,
        evidence=evidence,
    )
    if not offline and not scheduled and not orca_fleet.get("tab_manifest_ok"):
        for tab_err in orca_fleet.get("tab_errors") or ["tab_manifest_invalid"]:
            violations.append(f"orca_tab_manifest_error:{tab_err}")

    model_policy = canonical_sota_model_policy()
    manifest_model = SotaMultiRuntimeTrackingManifestV1(
        invocation_id=invocation_id(),
        verdict="FAIL" if violations else "PASS",
        exit_code=int(strict and bool(violations)),
        live_checkout=checkout,
        applied_marker=marker,
        applied_marker_matches_head=marker == git_head_sha if marker and checkout else None,
        tab_evidence=evidence,
        tab_enforced=not (offline or scheduled),
        schema_version=SCHEMA_VERSION,
        generated_at_utc=datetime.now(UTC).isoformat(),
        mode="offline" if offline else "live",
        repo_root="." if offline else str(repo_root),
        git_head_sha=git_head_sha,
        risk_kernel_sha256=risk_sha,
        risk_kernel_ok=risk_ok,
        live_execution_enabled=live_exec_enabled,
        sota_model_policy=model_policy,
        tracked_repo_manifests=repo_manifests,
        github_automation=gh_audit,
        convergence_audit=conv_summary,
        orca_fleet=orca_fleet,
        sota_policy_violations=violations,
        ok=len(violations) == 0,
    )
    payload = manifest_model.model_dump()
    serialized = json.dumps(payload, indent=2) + "\n"
    assert_no_secret_leaks(serialized)
    if output_path is not None:
        _atomic_write_text(output_path, serialized)
    return payload


def render_markdown_summary(manifest: Mapping[str, Any]) -> str:
    """Render a clean GitHub-Flavored Markdown scorecard for CLI & `$GITHUB_STEP_SUMMARY`."""
    conv = manifest.get("convergence_audit") or {}
    hosts = conv.get("host_probes") or {}
    gh_auto = manifest.get("github_automation") or {}
    policy = manifest.get("sota_model_policy") or {}
    lines = [
        "### Tier-0 SOTA Multi-Runtime & GitHub Automation Scorecard",
        "",
        f"- **Schema:** `{manifest.get('schema_version')}`",
        f"- **Mode:** `{manifest.get('mode')}` | **OK:** `{manifest.get('ok')}` | "
        f"**Open Convergence Gaps:** `{conv.get('open_gaps_count')}` | "
        f"**Host Drift:** `{hosts.get('drift_count', 0)}`",
        f"- **Immutable `risk.py` SHA-256 OK:** `{manifest.get('risk_kernel_ok')}` | "
        f"**`live_execution_enabled`:** `{manifest.get('live_execution_enabled')}`",
        f"- **GitHub Workflows Audited:** `{gh_auto.get('workflows_count', 0)}` | "
        f"**`protect-main` Snapshot Present:** `{gh_auto.get('protect_main_ruleset_present')}`",
        "",
        "| Runtime | Canonical Model | Effort | Framework | Version |",
        "|---|---|---|---|---|",
    ]
    for name in sorted(policy):
        entry = policy[name]
        lines.append(
            f"| `{entry['runtime']}` | `{entry['canonical_model']}` | "
            f"`{entry['reasoning_effort']}` | `{entry['framework']}` | "
            f"`{entry['framework_version']}` |"
        )
    violations = manifest.get("sota_policy_violations") or []
    if violations:
        lines.append("")
        lines.append("**Policy Violations:**")
        for item in violations:
            lines.append(f"- `{item}`")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `just sota-tracking-manifest` and GitHub CI audits."""
    parser = argparse.ArgumentParser(
        description="Build and validate Tier-0 SOTA multi-runtime tracking manifest."
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO_ROOT),
        help="Repository root to inspect (default: current repository)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Deterministic offline mode (skips host Orca / gh PR probes)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any SOTA policy violation or convergence gap exists",
    )
    parser.add_argument(
        "--scheduled",
        action="store_true",
        help="Report historical tab evidence without enforcing it in scheduled strict mode",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output JSON path (pass empty string or --no-output to skip writing)",
    )
    parser.add_argument(
        "--no-output",
        action="store_true",
        help="Skip writing JSON manifest file to disk",
    )
    parser.add_argument(
        "--tab-manifest",
        default=str(DEFAULT_TAB_MANIFEST_PATH),
        help="Optional Orca SOTA tab manifest JSON path",
    )
    parser.add_argument(
        "--max-tab-manifest-age-hours",
        type=float,
        default=DEFAULT_TAB_MANIFEST_MAX_AGE_HOURS,
        help="Maximum allowed age in hours for live tab manifest generated_at_utc (default: 168)",
    )
    parser.add_argument(
        "--summary-md",
        default="",
        help="Optional output path for rendered Markdown scorecard",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print validated JSON payload to stdout",
    )
    args = parser.parse_args(argv)
    if args.scheduled and (args.offline or not args.strict):
        parser.error("--scheduled requires live --strict")

    out_path = None if args.no_output or not args.output else Path(args.output)
    tab_path = Path(args.tab_manifest) if args.tab_manifest else None
    manifest = build_sota_tracking_manifest(
        repo_root=Path(args.repo_root),
        offline=args.offline,
        output_path=out_path,
        tab_manifest_path=tab_path,
        scheduled=args.scheduled,
        strict=args.strict,
        max_tab_manifest_age_hours=args.max_tab_manifest_age_hours,
    )
    summary_md = render_markdown_summary(manifest)
    if args.summary_md:
        assert_no_secret_leaks(summary_md)
        _atomic_write_text(Path(args.summary_md), summary_md)

    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        status_tag = "OK" if manifest["ok"] else "FAIL"
        conv = manifest["convergence_audit"]
        print(
            f"SOTA_TRACKING_MANIFEST_{status_tag}=1 "
            f"verdict={manifest['verdict']} tab_enforced={manifest['tab_enforced']} "
            f"AGY-EXT4-CONV={manifest['tab_evidence']['verdict']} "
            f"mode={manifest['mode']} "
            f"open_gaps={conv.get('open_gaps_count', 0)} "
            f"host_drift={conv.get('host_probes', {}).get('drift_count', 0)} "
            f"violations={len(manifest['sota_policy_violations'])} "
            f"workflows={manifest['github_automation'].get('workflows_count', 0)}"
        )
        for violation in manifest["sota_policy_violations"]:
            print(f"  - {violation}", file=sys.stderr)

    return manifest["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
