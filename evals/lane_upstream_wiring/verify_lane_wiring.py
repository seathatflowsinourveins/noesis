"""Declarative lane-to-upstream SOTA contract verifier and PR path resolver.

Validates ``evals/lane_upstream_wiring/lane_upstream_contract.json`` for:
1. Schema integrity, duplicate-key rejection, strict int bounds, positive pinned-version
   format, and valid HTTPS upstream repository URLs.
2. Zero prohibited legacy models, banned wrappers, or excluded packages (scanning keys and
   values recursively, with non-overridable Python floor sets).
3. Complete parity against ``upstream-map.toml`` (including all ``rules.banned_packages``,
   ``rules.banned_libraries``, active ``L0..L10`` layers, winner membership, and ``[files.*]``),
   ``pyproject.toml``, ``uv.lock``, ``mise.lock``, ``ops/openbb-odp/uv.lock``,
   ``.github/workflows/t4-promptfoo.yml``, ``LLM_HARNESS_MANIFEST.json``,
   ``SOTA_STARRED_AND_BEYOND_MANIFEST.json``, and ``src/tier0_sota/terminal/manifest.py``.
4. Immutable ``src/tier0_sota/risk.py`` Rule-612 SHA-256 verification and full coverage of
   critical repo trees via ``git ls-files`` (with directory walk fallback).
5. Deterministic PR changed-file resolution (``--files ...``) with canonical path validation,
   cross-lane banked-API execution firewalling, and injectable ``--now`` cooldown evaluation.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import yaml

CONTRACT_SCHEMA = "tier0.lane-upstream-contract.v1"
DEFAULT_CONTRACT_PATH = Path(__file__).with_name("lane_upstream_contract.json")
IMMUTABLE_RISK_RELPATH = "src/tier0_sota/risk.py"
IMMUTABLE_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

ALLOWED_LANE_KINDS: frozenset[str] = frozenset(
    {"harness", "eval", "trading", "cockpit", "governance"}
)
ACTIVE_CROSS_REPO_ALIGNMENT_REPOS: frozenset[str] = frozenset(
    {"noesis", "mac_sota_ecosystem", "agy_sota_convergence"}
)
RETIRED_DOT_GITHUB_ORG_REPO: str = "native-agent-stack/.github"
RETIRED_DOT_GITHUB_STATUSES: frozenset[str] = frozenset(
    {"retired_legacy_org_pending_archive", "archived"}
)
REQUIRED_LANE_KINDS: Mapping[str, str] = {
    "harness_agentic_loop": "harness",
    "eval_and_durable_agent": "eval",
    "trading_execution_and_risk": "trading",
    "trading_research_backtest_falsification": "trading",
    "tradingview_and_cockpit": "cockpit",
    "cross_repo_org_governance": "governance",
}
MIN_REQUIRED_UPSTREAM_ENTRIES: int = 65
MANDATORY_CORE_UPSTREAM_PACKAGES: frozenset[str] = frozenset(
    {
        "alpaca-py",
        "ast-grep-cli",
        "dbos",
        "dspy",
        "duckdb",
        "edgartools",
        "gitleaks",
        "hftbacktest",
        "inspect-ai",
        "lightweight-charts",
        "marimo",
        "mlflow",
        "nautilus-trader",
        "optuna",
        "orca",
        "polars",
        "prek",
        "promptfoo",
        "pydantic",
        "pydantic-ai-slim",
        "ruff",
        "skfolio",
        "ty",
        "uv",
        "z3-solver",
    }
)
ALLOWED_BANKED_WORKLOADS: frozenset[str] = frozenset(
    {
        "sec_catalyst",
        "cross_family_eval",
        "corpus_audit",
        "dspy_reflect",
        "edgar_catalyst",
        "promptfoo_regression",
        "unspecified",
    }
)
ALLOWED_PARITY_SOURCES: frozenset[str] = frozenset(
    {
        "uv_lock",
        "mise_lock",
        "openbb_odp_lock",
        "workflow_promptfoo",
        "harness_manifest",
        "sota_manifest",
        "terminal_manifest",
        "architecture_manifest",
    }
)
PINNED_VERSION_RX = re.compile(
    r"^v?\d+\.\d+(?:\.\d+){0,2}(?:(?:a|b|rc)\d+|-(?:rc|alpha|beta)\.\d+)?$"
)
REQUIRED_GLOBAL_CHECK_NAMES: tuple[str, ...] = (
    "Quality, AST, Formal Risk & Manifest Gate",
    "Lockfile No-Downgrade & Compose Config Proof",
    "Secret Scan (gitleaks)",
    "Filesystem Vulnerability Scan (Trivy)",
    "Workflow Security Audit (zizmor)",
)
MANDATORY_CRITICAL_PATH_PREFIXES: frozenset[str] = frozenset(
    {
        "src/tier0_sota/",
        "evals/",
        "pine/",
        "policy/",
        ".github/",
        ".github/workflows/",
        "scripts/",
        "ops/",
        "docker/",
    }
)
MANDATORY_BANNED_WRAPPER_TOKENS: frozenset[str] = frozenset(
    {
        "OMC",
        "OMX",
        "OMO",
        "oh-my-claudecode",
        "oh-my-codex",
        "oh-my-opencode",
        "OpenClaw",
        "BMAD-METHOD",
    }
)
MANDATORY_BANNED_PACKAGE_NAMES: frozenset[str] = frozenset(
    {
        "yfinance",
        "backtrader",
        "vectorbt",
        "pybroker",
        "freqtrade",
        "zipline-reloaded",
        "mlfinlab",
        "ta-lib",
        "deepeval",
        "pyportfolioopt",
        "riskfolio-lib",
        "quantstats",
        "wandb",
        "bandit",
        "mkdocs",
        "black",
        "isort",
        "flake8",
        "mypy",
        "pyright",
        "osv-scanner",
        "pre-commit",
        "tvdatafeed",
        "streamlit",
        "gradio",
    }
)
_BANNED_LEGACY_MODEL_PREFIXES: frozenset[str] = frozenset(
    {
        "gemini-2.",
        "gemini-3",
        "gpt-4",
        "gpt4o",
        "gpt-5",
        "claude-3",
        "claude-4",
        "opus-4",
        "sonnet-4",
        "haiku-4",
        "o1",
        "o1-",
        "o3",
        "o3-",
        "o4-",
    }
)
MANDATORY_LEGACY_MODEL_PREFIXES: frozenset[str] = _BANNED_LEGACY_MODEL_PREFIXES
MANDATORY_LEGACY_MODEL_REGEXES: frozenset[str] = frozenset(
    {
        r"gpt-6\.[0-2](?![0-9])",
        r"claude-(?:opus|sonnet|haiku)-[34](?![0-9])",
    }
)
UPSTREAM_MAP_LAYER_WINNERS_EXEMPT: frozenset[str] = frozenset(
    {
        "claude-code",
        "codex",
        "agy",
        "gemini-cli",
        "pydantic-ai-slim",
        "dbos",
        "promptfoo",
        "opentelemetry-semantic-conventions",
        "pinescript-mcp",
        "marimo",
    }
)
UPSTREAM_MAP_WINNER_ALIASES: Mapping[str, str] = {
    "ast-grep-cli": "ast-grep",
    "openbb-core": "openbb",
    "openbb-platform-api": "openbb",
}


class ContractValidationError(ValueError):
    """Raised fail-closed when a lane contract, parity source, or path violates SOTA rules."""


@dataclass(frozen=True, slots=True)
class CooldownHoldSpec:
    """Structured upstream advisory/cooldown hold tracked against explicit UTC clock."""

    target_version: str
    clears_at_utc: str
    advisory: str
    restriction: str


@dataclass(frozen=True, slots=True)
class UpstreamRepoSpec:
    """Single pinned upstream OSI dependency/CLI inside a lane."""

    name: str
    package: str
    pinned_version: str
    upstream_repo_url: str
    upstream_map_layer: str
    parity_source: str
    native_workflow: str
    peer_wave26_version: str | None = None
    cooldown_hold: CooldownHoldSpec | None = None
    manifest_runtime_key: str | None = None
    manifest_field: str | None = None


@dataclass(frozen=True, slots=True)
class LaneContract:
    """Typed declarative upstream governance contract for one repository lane."""

    lane_id: str
    title: str
    kind: str
    upstream_map_layers: tuple[str, ...]
    path_globs: tuple[str, ...]
    upstream_repos: tuple[UpstreamRepoSpec, ...]
    required_native_review_rubric: tuple[str, ...]
    required_ci_gates: tuple[str, ...]
    clean_merge_gate_rules: dict[str, Any]
    allowed_banked_api_pool_workloads: tuple[str, ...]
    cross_repo_alignments: dict[str, list[str]]


@dataclass(frozen=True, slots=True)
class LaneResolutionResult:
    """Deterministic PR path -> lane governance resolution payload."""

    schema: str
    files: tuple[str, ...]
    file_to_lanes: dict[str, list[str]]
    matched_lanes: tuple[str, ...]
    unmapped_files: tuple[str, ...]
    unmapped_critical_files: tuple[str, ...]
    blocked_immutable_files: tuple[str, ...]
    risk_kernel_touched: bool
    clean_merge_eligible: bool
    required_ci_gates: tuple[str, ...]
    required_native_review_rubrics: dict[str, list[str]]
    allowed_banked_api_pool_workloads: tuple[str, ...]
    upstream_repos: dict[str, list[dict[str, Any]]]
    global_clean_merge_gate_rules: dict[str, Any]
    per_lane_merge_gate_rules: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable dict representation."""
        return asdict(self)


def default_repo_root() -> Path:
    """Locate the repository root containing ``evals/lane_upstream_wiring``."""
    return Path(__file__).resolve().parents[2]


def _no_duplicate_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ContractValidationError(f"duplicate JSON object key: {key!r}")
        out[key] = value
    return out


def loads_json_strict(text: str) -> Any:
    """Decode JSON refusing duplicate keys fail-closed."""
    return json.loads(text, object_pairs_hook=_no_duplicate_json_pairs)


def parse_utc_iso(raw_ts: str, *, context: str = "timestamp") -> datetime:
    """Parse strict timezone-aware ISO-8601 UTC timestamp."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise ContractValidationError(f"{context} must be a non-empty ISO-8601 UTC timestamp")
    cleaned = raw_ts.strip()
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ContractValidationError(f"{context} invalid ISO-8601 timestamp {raw_ts!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ContractValidationError(f"{context} must include timezone offset: {raw_ts!r}")
    return parsed.astimezone(UTC)


def normalize_relpath(raw_path: str, *, allow_trailing_slash: bool = False) -> str:
    """Canonicalize a repo-relative POSIX path and refuse absolute, trailing-/, or .. paths."""
    if not isinstance(raw_path, str):
        raise ContractValidationError(f"path must be string, got {type(raw_path).__name__}")
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        raise ContractValidationError(f"invalid repo-relative path: {raw_path!r}")
    if cleaned.endswith("/") and not allow_trailing_slash:
        raise ContractValidationError(f"file path must not end with '/': {raw_path!r}")
    raw_parts = cleaned.split("/")
    if ".." in raw_parts:
        raise ContractValidationError(f"parent traversal forbidden in path: {raw_path!r}")
    posix = PurePosixPath(cleaned)
    parts = [part for part in posix.parts if part not in {"", "."}]
    if not parts:
        raise ContractValidationError(f"empty repo-relative path: {raw_path!r}")
    result = "/".join(parts)
    if cleaned.endswith("/") and allow_trailing_slash and not result.endswith("/"):
        result = f"{result}/"
    return result


@lru_cache(maxsize=256)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    norm = normalize_relpath(pattern)
    parts: list[str] = ["^"]
    idx = 0
    n = len(norm)
    while idx < n:
        if norm.startswith("**/", idx):
            parts.append("(?:.*/)?")
            idx += 3
        elif norm.startswith("/**", idx) and idx + 3 == n:
            parts.append("/.+")
            idx += 3
        elif norm.startswith("**", idx):
            parts.append(".*")
            idx += 2
        elif norm[idx] == "*":
            parts.append("[^/]*")
            idx += 1
        elif norm[idx] == "?":
            parts.append("[^/]")
            idx += 1
        else:
            parts.append(re.escape(norm[idx]))
            idx += 1
    parts.append("$")
    return re.compile("".join(parts))


def glob_match(rel_path: str, pattern: str) -> bool:
    """Return True if canonical POSIX ``rel_path`` matches ``pattern``."""
    return _compile_glob(pattern).fullmatch(normalize_relpath(rel_path)) is not None


def _is_valid_https_url(url: Any) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme == "https" and bool(parsed.netloc) and parsed.path not in {"", "/"}


def _is_pinned_version(version: Any) -> bool:
    if not isinstance(version, str):
        return False
    return PINNED_VERSION_RX.fullmatch(version.strip()) is not None


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _merge_prohibited_with_floors(prohibited: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    wrapper_tokens = prohibited.get("banned_wrapper_tokens")
    pkg_names = prohibited.get("banned_package_names")
    legacy_prefixes = prohibited.get("legacy_model_prefixes")
    legacy_regexes = prohibited.get("legacy_model_regexes")
    if (
        not isinstance(wrapper_tokens, list)
        or not isinstance(pkg_names, list)
        or not isinstance(legacy_prefixes, list)
        or not isinstance(legacy_regexes, list)
    ):
        raise ContractValidationError("prohibited_patterns sections must be lists")

    wrappers = {str(t).strip() for t in wrapper_tokens if isinstance(t, str) and t.strip()} | set(
        MANDATORY_BANNED_WRAPPER_TOKENS
    )
    packages = {str(p).strip() for p in pkg_names if isinstance(p, str) and p.strip()} | set(
        MANDATORY_BANNED_PACKAGE_NAMES
    )
    legacies = {
        str(m).strip().rstrip("*")
        for m in legacy_prefixes
        if isinstance(m, str) and m.strip().rstrip("*")
    } | set(MANDATORY_LEGACY_MODEL_PREFIXES)
    legacy_rxs = {str(r).strip() for r in legacy_regexes if isinstance(r, str) and r.strip()} | set(
        MANDATORY_LEGACY_MODEL_REGEXES
    )

    if len(wrappers) < len(wrapper_tokens) or not set(wrapper_tokens):
        raise ContractValidationError("prohibited_patterns.banned_wrapper_tokens invalid")
    missing_w = {w.lower() for w in MANDATORY_BANNED_WRAPPER_TOKENS} - {
        str(t).strip().lower() for t in wrapper_tokens if isinstance(t, str)
    }
    if missing_w:
        raise ContractValidationError(
            f"contract omits mandatory banned wrapper tokens: {sorted(missing_w)}"
        )
    missing_p = {p.lower() for p in MANDATORY_BANNED_PACKAGE_NAMES} - {
        str(p).strip().lower() for p in pkg_names if isinstance(p, str)
    }
    if missing_p:
        raise ContractValidationError(
            f"contract omits mandatory banned package names: {sorted(missing_p)}"
        )
    missing_m = {m.lower() for m in MANDATORY_LEGACY_MODEL_PREFIXES} - {
        str(m).strip().rstrip("*").lower() for m in legacy_prefixes if isinstance(m, str)
    }
    if missing_m:
        raise ContractValidationError(
            f"contract omits mandatory legacy model prefixes: {sorted(missing_m)}"
        )
    missing_r = set(MANDATORY_LEGACY_MODEL_REGEXES) - {
        str(r).strip() for r in legacy_regexes if isinstance(r, str)
    }
    if missing_r:
        raise ContractValidationError(
            f"contract omits mandatory legacy model regexes: {sorted(missing_r)}"
        )

    return {
        "banned_wrapper_tokens": tuple(sorted(wrappers)),
        "banned_package_names": tuple(sorted(packages)),
        "legacy_model_prefixes": tuple(sorted(legacies)),
        "legacy_model_regexes": tuple(sorted(legacy_rxs)),
    }


def _compile_prohibited_matchers(
    prohibited: Mapping[str, Any],
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    merged = _merge_prohibited_with_floors(prohibited)
    matchers: list[tuple[str, re.Pattern[str]]] = []
    for token in merged["banned_wrapper_tokens"]:
        rx = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", re.IGNORECASE)
        matchers.append((f"banned_wrapper:{token}", rx))
    for pkg in merged["banned_package_names"]:
        pkg_parts = [re.escape(part) for part in re.split(r"[-_.]+", pkg.strip()) if part]
        pkg_body = r"[-_.]+".join(pkg_parts)
        rx = re.compile(rf"(?<![A-Za-z0-9_-]){pkg_body}(?![A-Za-z0-9_-])", re.IGNORECASE)
        matchers.append((f"banned_package:{pkg}", rx))
    for prefix in merged["legacy_model_prefixes"]:
        tail = r"(?![A-Za-z0-9])" if prefix in {"o1", "o3", "o4", "gpt4o"} else ""
        rx = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(prefix)}{tail}", re.IGNORECASE)
        matchers.append((f"legacy_model:{prefix}", rx))
    for pattern in merged["legacy_model_regexes"]:
        try:
            rx = re.compile(rf"(?<![A-Za-z0-9_-])(?:{pattern})", re.IGNORECASE)
        except re.error as exc:
            raise ContractValidationError(
                f"invalid legacy_model_regexes entry {pattern!r}: {exc}"
            ) from exc
        matchers.append((f"legacy_model:{pattern}", rx))
    return tuple(matchers)


def scan_value_for_prohibited_patterns(
    value: Any,
    *,
    prohibited: Mapping[str, Any],
    path_prefix: str = "$",
    skip_prohibited_section: bool = False,
) -> list[str]:
    """Recursively scan JSON-like keys and values for banned/legacy patterns."""
    matchers = _compile_prohibited_matchers(prohibited)
    violations: list[str] = []

    def _scan_text(text: str, loc: str) -> None:
        for label, rx in matchers:
            if rx.search(text):
                violations.append(f"{loc}: matched {label} in {text!r}")

    def _walk(node: Any, loc: str) -> None:
        if isinstance(node, str):
            _scan_text(node, loc)
        elif isinstance(node, Mapping):
            for k, v in node.items():
                key_str = str(k)
                if skip_prohibited_section and loc == "$" and key_str == "prohibited_patterns":
                    continue
                _scan_text(key_str, f"{loc}.<key:{key_str}>")
                _walk(v, f"{loc}.{key_str}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{loc}[{idx}]")

    _walk(value, path_prefix)
    return violations


def _require_nonempty_str(mapping: Mapping[str, Any], key: str, *, context: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ContractValidationError(f"{context}.{key} must be a non-empty string")
    return val.strip()


def _require_zero_int(mapping: Mapping[str, Any], key: str, *, context: str) -> None:
    val = mapping.get(key)
    if type(val) is not int or val != 0:
        raise ContractValidationError(f"{context}.{key} must be exact integer 0, got {val!r}")


def _require_str_list(
    mapping: Mapping[str, Any],
    key: str,
    *,
    context: str,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    raw = mapping.get(key)
    if not isinstance(raw, list) or (not allow_empty and not raw):
        raise ContractValidationError(f"{context}.{key} must be a list (allow_empty={allow_empty})")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ContractValidationError(f"{context}.{key} entries must be non-empty strings")
        out.append(item.strip())
    return tuple(out)


def _parse_cooldown_hold(
    raw_hold: Any, *, pinned_version: str, context: str
) -> CooldownHoldSpec | None:
    if raw_hold is None:
        return None
    if not isinstance(raw_hold, Mapping):
        raise ContractValidationError(f"{context}.cooldown_hold must be an object")
    target = _require_nonempty_str(raw_hold, "target_version", context=f"{context}.cooldown_hold")
    if not _is_pinned_version(target):
        raise ContractValidationError(
            f"{context}.cooldown_hold.target_version {target!r} is not a pinned version"
        )
    if target == pinned_version:
        raise ContractValidationError(
            f"{context}.cooldown_hold.target_version {target!r} equals already-pinned version"
        )
    clears_at = _require_nonempty_str(raw_hold, "clears_at_utc", context=f"{context}.cooldown_hold")
    parse_utc_iso(clears_at, context=f"{context}.cooldown_hold.clears_at_utc")
    advisory = _require_nonempty_str(raw_hold, "advisory", context=f"{context}.cooldown_hold")
    restriction = _require_nonempty_str(raw_hold, "restriction", context=f"{context}.cooldown_hold")
    return CooldownHoldSpec(
        target_version=target,
        clears_at_utc=clears_at,
        advisory=advisory,
        restriction=restriction,
    )


def validate_contract_dict(raw: Mapping[str, Any]) -> dict[str, LaneContract]:
    """Validate raw JSON mapping and parse typed ``LaneContract`` objects fail-closed."""
    if raw.get("schema") != CONTRACT_SCHEMA:
        raise ContractValidationError(
            f"schema must be {CONTRACT_SCHEMA!r}, got {raw.get('schema')!r}"
        )

    risk_cfg = raw.get("immutable_risk_kernel")
    if not isinstance(risk_cfg, Mapping):
        raise ContractValidationError("immutable_risk_kernel must be an object")
    if risk_cfg.get("path") != IMMUTABLE_RISK_RELPATH:
        raise ContractValidationError(
            f"immutable_risk_kernel.path must be {IMMUTABLE_RISK_RELPATH!r}"
        )
    if risk_cfg.get("sha256") != IMMUTABLE_RISK_SHA256:
        raise ContractValidationError(
            f"immutable_risk_kernel.sha256 must match {IMMUTABLE_RISK_SHA256!r}"
        )

    gate_rules = raw.get("global_clean_merge_gate_rules")
    if not isinstance(gate_rules, Mapping):
        raise ContractValidationError("global_clean_merge_gate_rules must be an object")
    for bool_flag in (
        "opposite_family_adversarial_review_required",
        "forbid_admin_bypass",
        "forbid_no_verify",
        "require_squash_delete_branch",
        "forbid_legacy_models",
        "forbid_banned_wrappers",
        "require_immutable_risk_sha256",
    ):
        if gate_rules.get(bool_flag) is not True:
            raise ContractValidationError(f"global_clean_merge_gate_rules.{bool_flag} must be true")
    _require_zero_int(gate_rules, "max_p0_findings", context="global_clean_merge_gate_rules")
    _require_zero_int(gate_rules, "max_p1_findings", context="global_clean_merge_gate_rules")

    req_checks = _require_str_list(
        gate_rules, "required_github_checks", context="global_clean_merge_gate_rules"
    )
    missing_checks = set(REQUIRED_GLOBAL_CHECK_NAMES) - set(req_checks)
    if missing_checks:
        raise ContractValidationError(
            f"global_clean_merge_gate_rules missing required CI checks: {sorted(missing_checks)}"
        )

    seal_lock = gate_rules.get("dot_github_org_seal_lock")
    if not isinstance(seal_lock, Mapping) or seal_lock.get("write_locked") is not True:
        raise ContractValidationError(
            "global_clean_merge_gate_rules.dot_github_org_seal_lock.write_locked must be true"
        )
    if seal_lock.get("org_repo") != RETIRED_DOT_GITHUB_ORG_REPO:
        raise ContractValidationError(
            "global_clean_merge_gate_rules.dot_github_org_seal_lock.org_repo "
            f"must be {RETIRED_DOT_GITHUB_ORG_REPO!r}"
        )
    seal_status = seal_lock.get("status")
    if not isinstance(seal_status, str) or seal_status not in RETIRED_DOT_GITHUB_STATUSES:
        raise ContractValidationError(
            "global_clean_merge_gate_rules.dot_github_org_seal_lock.status must be one of "
            f"{sorted(RETIRED_DOT_GITHUB_STATUSES)}"
        )
    _require_nonempty_str(
        seal_lock, "policy", context="global_clean_merge_gate_rules.dot_github_org_seal_lock"
    )

    critical_prefixes = _require_str_list(raw, "critical_path_prefixes", context="$")
    missing_prefixes = MANDATORY_CRITICAL_PATH_PREFIXES - set(critical_prefixes)
    if missing_prefixes:
        raise ContractValidationError(
            f"critical_path_prefixes omits mandatory critical prefixes: {sorted(missing_prefixes)}"
        )

    prohibited = raw.get("prohibited_patterns")
    if not isinstance(prohibited, Mapping):
        raise ContractValidationError("prohibited_patterns must be an object")
    violations = scan_value_for_prohibited_patterns(
        raw, prohibited=prohibited, skip_prohibited_section=True
    )
    if violations:
        raise ContractValidationError(
            f"contract contains prohibited patterns: {'; '.join(violations)}"
        )

    raw_lanes = raw.get("lanes")
    if not isinstance(raw_lanes, Mapping) or not raw_lanes:
        raise ContractValidationError("lanes must be a non-empty object")

    parsed: dict[str, LaneContract] = {}
    for lane_id, lane_raw in raw_lanes.items():
        if not isinstance(lane_id, str) or not isinstance(lane_raw, Mapping):
            raise ContractValidationError(f"lane entry {lane_id!r} must be an object")
        ctx = f"lanes.{lane_id}"
        title = _require_nonempty_str(lane_raw, "title", context=ctx)
        kind = _require_nonempty_str(lane_raw, "kind", context=ctx)
        if kind not in ALLOWED_LANE_KINDS:
            raise ContractValidationError(
                f"{ctx}.kind {kind!r} not in {sorted(ALLOWED_LANE_KINDS)}"
            )
        expected_kind = REQUIRED_LANE_KINDS.get(lane_id)
        if expected_kind is not None and kind != expected_kind:
            raise ContractValidationError(
                f"{ctx}.kind must be pinned to {expected_kind!r}, got {kind!r}"
            )

        layers = _require_str_list(lane_raw, "upstream_map_layers", context=ctx)
        globs = tuple(
            normalize_relpath(g) for g in _require_str_list(lane_raw, "path_globs", context=ctx)
        )
        rubric = _require_str_list(lane_raw, "required_native_review_rubric", context=ctx)
        ci_gates = _require_str_list(lane_raw, "required_ci_gates", context=ctx)
        if set(REQUIRED_GLOBAL_CHECK_NAMES) - set(ci_gates):
            raise ContractValidationError(
                f"{ctx}.required_ci_gates omits mandatory global CI checks"
            )

        merge_rules = lane_raw.get("clean_merge_gate_rules")
        if not isinstance(merge_rules, Mapping):
            raise ContractValidationError(f"{ctx}.clean_merge_gate_rules must be an object")
        if (
            merge_rules.get("require_opposite_family_review") is not True
            or merge_rules.get("forbid_admin_bypass") is not True
            or merge_rules.get("forbid_no_verify") is not True
        ):
            raise ContractValidationError(
                f"{ctx}.clean_merge_gate_rules violates clean merge minimums"
            )
        _require_zero_int(merge_rules, "max_p0_findings", context=f"{ctx}.clean_merge_gate_rules")
        _require_zero_int(merge_rules, "max_p1_findings", context=f"{ctx}.clean_merge_gate_rules")

        workloads = _require_str_list(
            lane_raw, "allowed_banked_api_pool_workloads", context=ctx, allow_empty=True
        )
        bad_workloads = sorted(set(workloads) - ALLOWED_BANKED_WORKLOADS)
        if bad_workloads:
            raise ContractValidationError(
                f"{ctx}.allowed_banked_api_pool_workloads has unknown entries: {bad_workloads}"
            )
        if kind in {"trading", "cockpit"} and workloads:
            raise ContractValidationError(
                f"{ctx} ({kind}) must not authorize banked-API LLM workloads on execution/UI paths"
            )

        cross_align = lane_raw.get("cross_repo_alignments")
        if not isinstance(cross_align, Mapping) or not cross_align:
            raise ContractValidationError(f"{ctx}.cross_repo_alignments must be a non-empty object")
        normalized_align: dict[str, list[str]] = {}
        for rk, rv in cross_align.items():
            if not isinstance(rk, str) or not isinstance(rv, list) or not rv:
                raise ContractValidationError(f"{ctx}.cross_repo_alignments.{rk} invalid")
            if rk not in ACTIVE_CROSS_REPO_ALIGNMENT_REPOS:
                raise ContractValidationError(
                    f"{ctx}.cross_repo_alignments.{rk} is not an active sovereign repo "
                    f"(allowed: {sorted(ACTIVE_CROSS_REPO_ALIGNMENT_REPOS)}; "
                    f"{RETIRED_DOT_GITHUB_ORG_REPO} is retired)"
                )
            items = [str(item) for item in rv]
            if any(RETIRED_DOT_GITHUB_ORG_REPO in item.lower() for item in items):
                raise ContractValidationError(
                    f"{ctx}.cross_repo_alignments.{rk} must not reference retired "
                    f"{RETIRED_DOT_GITHUB_ORG_REPO}"
                )
            normalized_align[rk] = items

        raw_repos = lane_raw.get("upstream_repos")
        if not isinstance(raw_repos, list) or not raw_repos:
            raise ContractValidationError(f"{ctx}.upstream_repos must be a non-empty list")
        repos: list[UpstreamRepoSpec] = []
        for idx, repo_raw in enumerate(raw_repos):
            rctx = f"{ctx}.upstream_repos[{idx}]"
            if not isinstance(repo_raw, Mapping):
                raise ContractValidationError(f"{rctx} must be an object")
            rname = _require_nonempty_str(repo_raw, "name", context=rctx)
            rpkg = _require_nonempty_str(repo_raw, "package", context=rctx)
            rver = _require_nonempty_str(repo_raw, "pinned_version", context=rctx)
            if not _is_pinned_version(rver):
                raise ContractValidationError(f"{rctx}.pinned_version {rver!r} is unpinned")
            rurl = _require_nonempty_str(repo_raw, "upstream_repo_url", context=rctx)
            if not _is_valid_https_url(rurl):
                raise ContractValidationError(
                    f"{rctx}.upstream_repo_url {rurl!r} must be a valid HTTPS URL"
                )
            if RETIRED_DOT_GITHUB_ORG_REPO in rurl.lower():
                raise ContractValidationError(
                    f"{rctx}.upstream_repo_url must not reference retired "
                    f"{RETIRED_DOT_GITHUB_ORG_REPO}"
                )
            rlayer = _require_nonempty_str(repo_raw, "upstream_map_layer", context=rctx)
            if rlayer not in layers:
                raise ContractValidationError(
                    f"{rctx}.upstream_map_layer {rlayer!r} not declared in "
                    f"{ctx}.upstream_map_layers"
                )
            rparity = _require_nonempty_str(repo_raw, "parity_source", context=rctx)
            if rparity not in ALLOWED_PARITY_SOURCES:
                raise ContractValidationError(f"{rctx}.parity_source {rparity!r} unknown")
            rflow = _require_nonempty_str(repo_raw, "native_workflow", context=rctx)
            if RETIRED_DOT_GITHUB_ORG_REPO in rflow.lower():
                raise ContractValidationError(
                    f"{rctx}.native_workflow must not reference retired "
                    f"{RETIRED_DOT_GITHUB_ORG_REPO}"
                )
            if "cooldown_note" in repo_raw:
                raise ContractValidationError(
                    f"{rctx}.cooldown_note must use structured cooldown_hold"
                )
            cooldown_hold = _parse_cooldown_hold(
                repo_raw.get("cooldown_hold"), pinned_version=rver, context=rctx
            )
            repos.append(
                UpstreamRepoSpec(
                    name=rname,
                    package=rpkg,
                    pinned_version=rver,
                    upstream_repo_url=rurl,
                    upstream_map_layer=rlayer,
                    parity_source=rparity,
                    native_workflow=rflow,
                    peer_wave26_version=repo_raw.get("peer_wave26_version"),
                    cooldown_hold=cooldown_hold,
                    manifest_runtime_key=repo_raw.get("manifest_runtime_key"),
                    manifest_field=repo_raw.get("manifest_field"),
                )
            )

        covered_layers = {repo.upstream_map_layer for repo in repos}
        empty_claimed = sorted(set(layers) - covered_layers)
        if empty_claimed:
            raise ContractValidationError(
                f"{ctx}.upstream_map_layers {empty_claimed} have 0 upstream_repos entries"
            )

        parsed[lane_id] = LaneContract(
            lane_id=lane_id,
            title=title,
            kind=kind,
            upstream_map_layers=layers,
            path_globs=globs,
            upstream_repos=tuple(repos),
            required_native_review_rubric=rubric,
            required_ci_gates=ci_gates,
            clean_merge_gate_rules=dict(merge_rules),
            allowed_banked_api_pool_workloads=workloads,
            cross_repo_alignments=normalized_align,
        )

    missing_lanes = sorted(set(REQUIRED_LANE_KINDS) - set(parsed))
    if missing_lanes:
        raise ContractValidationError(f"contract omits mandatory lanes: {missing_lanes}")

    total_upstreams = sum(len(lane.upstream_repos) for lane in parsed.values())
    if total_upstreams < MIN_REQUIRED_UPSTREAM_ENTRIES:
        raise ContractValidationError(
            f"contract must declare >= {MIN_REQUIRED_UPSTREAM_ENTRIES} upstream_repos entries "
            f"(got {total_upstreams})"
        )
    observed_pkgs = {
        _normalize_pkg_name(u.package) for lane in parsed.values() for u in lane.upstream_repos
    }
    missing_core_pkgs = sorted(
        {_normalize_pkg_name(p) for p in MANDATORY_CORE_UPSTREAM_PACKAGES} - observed_pkgs
    )
    if missing_core_pkgs:
        raise ContractValidationError(
            f"contract omits mandatory core upstream packages: {missing_core_pkgs}"
        )

    return parsed


def load_contract(
    contract_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, LaneContract]]:
    """Load and validate ``lane_upstream_contract.json`` rejecting duplicate keys."""
    target = contract_path or DEFAULT_CONTRACT_PATH
    raw = loads_json_strict(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ContractValidationError("contract JSON root must be an object")
    lanes = validate_contract_dict(raw)
    return raw, lanes


def _read_uv_lock_versions(lock_path: Path) -> dict[str, set[str]]:
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for pkg in data.get("package", []):
        name = pkg.get("name")
        version = pkg.get("version")
        if isinstance(name, str) and isinstance(version, str):
            out.setdefault(_normalize_pkg_name(name), set()).add(version.strip())
    return out


def _read_mise_lock_versions(mise_lock_path: Path) -> dict[str, set[str]]:
    data = tomllib.loads(mise_lock_path.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    tools = data.get("tools", {})
    if isinstance(tools, Mapping):
        for tool_name, entries in tools.items():
            if isinstance(tool_name, str) and isinstance(entries, list):
                versions = {
                    str(item["version"]).strip()
                    for item in entries
                    if isinstance(item, Mapping) and item.get("version")
                }
                if versions:
                    out[tool_name.strip()] = versions
    return out


def _read_pyproject_declared_names(pyproject_path: Path) -> set[str]:
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    declared: set[str] = set()
    req_rx = re.compile(r"^\s*([A-Za-z0-9_.-]+)")

    def _collect(items: Any) -> None:
        if isinstance(items, list):
            for spec in items:
                if isinstance(spec, str):
                    m = req_rx.match(spec)
                    if m:
                        declared.add(_normalize_pkg_name(m.group(1)))

    _collect(data.get("project", {}).get("dependencies"))
    for group_specs in data.get("dependency-groups", {}).values():
        _collect(group_specs)
    return declared


def _collect_critical_repo_files(repo_root: Path, prefixes: Sequence[str]) -> list[str]:
    norm_prefixes = tuple(normalize_relpath(p, allow_trailing_slash=True) for p in prefixes)
    git_dir = repo_root / ".git"
    git_bin = shutil.which("git")
    if git_dir.exists() and git_bin:
        proc = subprocess.run(
            [git_bin, "-C", str(repo_root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            files: list[str] = []
            for raw_entry in proc.stdout.decode("utf-8", errors="strict").split("\0"):
                if not raw_entry:
                    continue
                if any(raw_entry.startswith(pref) for pref in norm_prefixes):
                    files.append(raw_entry)
            return sorted(files)

    fallback: list[str] = []
    for prefix in norm_prefixes:
        rel_dir = prefix.rstrip("/")
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for candidate in sorted(base.rglob("*")):
            if (
                not candidate.is_file()
                or "__pycache__" in candidate.parts
                or candidate.suffix == ".pyc"
            ):
                continue
            fallback.append(candidate.relative_to(repo_root).as_posix())
    return sorted(fallback)


_PROMPTFOO_SHA256_RE_TMPL = r"^ghcr\.io/{pkg}/{pkg}@sha256:[0-9a-f]{{64}}$"
_DOCKER_RUN_FLAGS_WITH_VALUE: frozenset[str] = frozenset(
    {
        "-e",
        "--env",
        "--env-file",
        "-v",
        "--volume",
        "-w",
        "--workdir",
        "-u",
        "--user",
        "--entrypoint",
        "--network",
        "--net",
        "--cap-drop",
        "--cap-add",
        "--security-opt",
        "--tmpfs",
        "--name",
        "--mount",
        "--platform",
        "--pull",
        "-p",
        "--publish",
        "-l",
        "--label",
        "--cpus",
        "-m",
        "--memory",
    }
)
_ENV_VAR_TOKEN_RE = re.compile(r"^\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))$")
_SHELL_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_MUTATING_DICT_METHODS: frozenset[str] = frozenset(
    {"clear", "pop", "popitem", "update", "setdefault", "__setitem__", "__delitem__"}
)


def _strip_shell_comments_preserving_newlines(script: str) -> str:
    """Strip unquoted POSIX `#` comments while strictly preserving `\n` command boundaries."""
    out: list[str] = []
    in_single = False
    in_double = False
    in_comment = False
    escaped = False
    idx = 0
    length = len(script)
    while idx < length:
        ch = script[idx]
        if in_comment:
            if ch == "\n":
                in_comment = False
                out.append("\n")
            idx += 1
            continue
        if in_single:
            out.append(ch)
            if ch == "'":
                in_single = False
            idx += 1
            continue
        if in_double:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            idx += 1
            continue
        # Outside quotes
        if escaped:
            out.append(ch)
            escaped = False
            idx += 1
            continue
        if ch == "\\":
            if idx + 1 < length and script[idx + 1] == "\n":
                # Line continuation outside quotes
                idx += 2
                continue
            if idx + 2 < length and script[idx + 1] == "\r" and script[idx + 2] == "\n":
                idx += 3
                continue
            out.append(ch)
            escaped = True
            idx += 1
            continue
        if ch == "'":
            in_single = True
            out.append(ch)
            idx += 1
            continue
        if ch == '"':
            in_double = True
            out.append(ch)
            idx += 1
            continue
        if ch == "#" and (not out or out[-1] in {" ", "\t", "\r", "\n", ";", "&", "|", "("}):
            in_comment = True
            idx += 1
            continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _tokenize_shell_commands(script: str) -> list[tuple[list[str], str | None, str | None]]:
    """Parse shell script into `(tokens, prev_op, next_op)` preserving quote & newline bounds."""
    stripped = _strip_shell_comments_preserving_newlines(script)
    lex = shlex.shlex(stripped, posix=True, punctuation_chars=";&|\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    raw_items: list[tuple[list[str], str | None]] = []
    current: list[str] = []
    try:
        for tok in lex:
            if tok and set(tok) <= {"\n", ";", "&", "|"}:
                op = tok.strip("\n") or "\n"
                if current:
                    raw_items.append((current, op))
                    current = []
                elif raw_items and op != "\n" and raw_items[-1][1] == "\n":
                    prev_cmd, _ = raw_items[-1]
                    raw_items[-1] = (prev_cmd, op)
            else:
                current.append(tok)
    except ValueError:
        return []
    if current:
        raw_items.append((current, None))

    out: list[tuple[list[str], str | None, str | None]] = []
    prev_op: str | None = None
    for cmd_tokens, next_op in raw_items:
        out.append((cmd_tokens, prev_op, next_op))
        prev_op = next_op
    return out


def _is_enforced_version_test_cmd(
    cmd: Sequence[str],
    *,
    prev_op: str | None,
    next_op: str | None,
    package: str,
    pinned_version: str,
) -> bool:
    """Return True iff `cmd` is an un-neutralized standalone `test`/`[` checking `pkg --version`."""
    # Reject any fallback/pipe/background operator (`|| true`, `|| :`, `|`, `&`) that suppresses
    # non-zero exit codes from the version assertion.
    if next_op in {"||", "|", "&"} or prev_op in {"||", "|"}:
        return False
    return _is_standalone_version_test_cmd(cmd, package=package, pinned_version=pinned_version)


def _is_standalone_version_test_cmd(
    cmd: Sequence[str], *, package: str, pinned_version: str
) -> bool:
    """Return True iff `cmd` is an unquoted standalone `test`/`[` checking `pkg --version`."""
    if not cmd:
        return False
    # Strip any leading VAR=VAL env assignments before command name.
    idx = 0
    while idx < len(cmd) and _SHELL_ASSIGN_RE.fullmatch(cmd[idx]):
        idx += 1
    body = list(cmd[idx:])
    if (len(body) == 4 and body[0] == "test") or (
        len(body) == 5 and body[0] == "[" and body[4] == "]"
    ):
        lhs, op, rhs = body[1], body[2], body[3]
    else:
        return False
    if op not in {"=", "=="}:
        return False
    lhs_rx = re.compile(rf"^\$\(\s*{re.escape(package)}\s+--version\s*\)$")
    return bool(lhs_rx.fullmatch(lhs.strip())) and rhs.strip() == pinned_version


def _parse_docker_run_command(
    cmd: Sequence[str],
) -> tuple[dict[str, str], str, list[str]] | None:
    """Extract `(inline_env, image_token, container_args)` from a `docker run` command."""
    inline_env: dict[str, str] = {}
    idx = 0
    while idx < len(cmd):
        m = _SHELL_ASSIGN_RE.fullmatch(cmd[idx])
        if not m:
            break
        inline_env[m.group(1)] = m.group(2)
        idx += 1
    rest = list(cmd[idx:])
    if len(rest) < 3 or rest[0] != "docker" or rest[1] != "run":
        return None
    pos = 2
    while pos < len(rest):
        tok = rest[pos]
        if tok == "--":
            pos += 1
            if pos < len(rest):
                return inline_env, rest[pos], rest[pos + 1 :]
            return None
        if tok.startswith("-"):
            if "=" not in tok and tok in _DOCKER_RUN_FLAGS_WITH_VALUE:
                pos += 2
            else:
                pos += 1
            continue
        return inline_env, tok, rest[pos + 1 :]
    return None


def _extract_shell_c_subscripts(container_args: Sequence[str]) -> list[str]:
    """Return any `-c` / `-ec` / `-ce` shell scripts embedded in `docker run` container args."""
    subscripts: list[str] = []
    for idx, tok in enumerate(container_args):
        if (
            tok.startswith("-")
            and not tok.startswith("--")
            and "c" in tok[1:]
            and idx + 1 < len(container_args)
        ):
            subscripts.append(container_args[idx + 1])
    return subscripts


def _resolve_shell_var_or_literal(
    tok: str, env_map: Mapping[str, str], tainted_vars: set[str]
) -> str | None:
    """Resolve `$VAR` / `${VAR}` against `env_map`, failing closed if `VAR` was tainted."""
    m = _ENV_VAR_TOKEN_RE.fullmatch(tok)
    if not m:
        return tok
    var_name = m.group(1) or m.group(2)
    if var_name in tainted_vars:
        return None
    return env_map.get(var_name)


def _verify_promptfoo_workflow_yaml(wf_text: str, *, package: str, pinned_version: str) -> bool:
    """Verify active YAML/docker digest pin and quote-aware standalone CLI version assertion."""
    try:
        parsed = yaml.safe_load(wf_text)
    except yaml.YAMLError:
        return False
    if not isinstance(parsed, Mapping):
        return False
    jobs = parsed.get("jobs")
    if not isinstance(jobs, Mapping):
        return False

    workflow_env = parsed.get("env")
    base_env: dict[str, str] = (
        {str(k): str(v).strip() for k, v in workflow_env.items() if isinstance(v, str)}
        if isinstance(workflow_env, Mapping)
        else {}
    )
    digest_rx = re.compile(
        _PROMPTFOO_SHA256_RE_TMPL.format(pkg=re.escape(package)),
    )
    pkg_image_hint_rx = re.compile(rf"ghcr\.io/{re.escape(package)}/{re.escape(package)}(?:[:@]|$)")

    for job in jobs.values():
        if not isinstance(job, Mapping):
            continue
        container_raw = job.get("container")
        job_container_image: str | None = None
        if isinstance(container_raw, str):
            job_container_image = container_raw.strip()
        elif isinstance(container_raw, Mapping) and isinstance(container_raw.get("image"), str):
            job_container_image = str(container_raw["image"]).strip()
        if job_container_image is not None and not digest_rx.fullmatch(job_container_image):
            # Unpinned job-level container `image:` fails closed even if step echoes a digest.
            continue
        job_container_pinned = job_container_image is not None and bool(
            digest_rx.fullmatch(job_container_image)
        )

        job_env_raw = job.get("env")
        job_env = dict(base_env)
        if isinstance(job_env_raw, Mapping):
            for k, v in job_env_raw.items():
                if isinstance(v, str):
                    job_env[str(k)] = v.strip()
        steps = job.get("steps")
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            run_script = step.get("run")
            if not isinstance(run_script, str) or not run_script.strip():
                continue
            step_env = dict(job_env)
            step_env_raw = step.get("env")
            if isinstance(step_env_raw, Mapping):
                for k, v in step_env_raw.items():
                    if isinstance(v, str):
                        step_env[str(k)] = v.strip()

            outer_cmds = _tokenize_shell_commands(run_script)
            if not outer_cmds:
                continue

            # Track shell variable overrides across the step; any override to a non-digest ref
            # taints that variable so echoing a digest before overriding to `:latest` fails closed.
            effective_vars: dict[str, str] = dict(step_env)
            tainted_vars: set[str] = set()
            docker_runs_seen = 0
            verified_docker_run = False
            outer_version_test_ok = False
            step_unpinned_override = False

            for cmd, prev_op, next_op in outer_cmds:
                if not cmd:
                    continue
                # Check standalone/export/local/declare/readonly variable assignments.
                assign_start = 0
                if cmd[0] in {"export", "local", "readonly", "declare", "typeset"}:
                    assign_start = 1
                    while assign_start < len(cmd) and cmd[assign_start].startswith("-"):
                        assign_start += 1
                    for tok in cmd[assign_start:]:
                        am = _SHELL_ASSIGN_RE.fullmatch(tok)
                        if am:
                            vname, vval = am.group(1), am.group(2).strip()
                            effective_vars[vname] = vval
                            if not digest_rx.fullmatch(vval):
                                tainted_vars.add(vname)
                                if pkg_image_hint_rx.search(vval):
                                    step_unpinned_override = True
                    continue
                if cmd[0] == "unset":
                    for vname in cmd[1:]:
                        effective_vars.pop(vname, None)
                        tainted_vars.add(vname)
                    continue
                if all(_SHELL_ASSIGN_RE.fullmatch(t) for t in cmd):
                    for tok in cmd:
                        am = _SHELL_ASSIGN_RE.fullmatch(tok)
                        if am:
                            vname, vval = am.group(1), am.group(2).strip()
                            effective_vars[vname] = vval
                            if not digest_rx.fullmatch(vval):
                                tainted_vars.add(vname)
                                if pkg_image_hint_rx.search(vval):
                                    step_unpinned_override = True
                    continue

                if _is_enforced_version_test_cmd(
                    cmd,
                    prev_op=prev_op,
                    next_op=next_op,
                    package=package,
                    pinned_version=pinned_version,
                ):
                    outer_version_test_ok = True

                docker_parsed = _parse_docker_run_command(cmd)
                if docker_parsed is not None:
                    docker_runs_seen += 1
                    inline_env, img_tok, container_args = docker_parsed
                    cmd_vars = dict(effective_vars)
                    cmd_tainted = set(tainted_vars)
                    for vname, vval in inline_env.items():
                        cleaned_vval = vval.strip()
                        cmd_vars[vname] = cleaned_vval
                        if not digest_rx.fullmatch(cleaned_vval):
                            cmd_tainted.add(vname)
                    resolved_img = _resolve_shell_var_or_literal(img_tok, cmd_vars, cmd_tainted)
                    if resolved_img is None or not digest_rx.fullmatch(resolved_img):
                        step_unpinned_override = True
                        continue
                    for sub_script in _extract_shell_c_subscripts(container_args):
                        inner_cmds = _tokenize_shell_commands(sub_script)
                        if any(
                            _is_enforced_version_test_cmd(
                                ic,
                                prev_op=i_prev,
                                next_op=i_next,
                                package=package,
                                pinned_version=pinned_version,
                            )
                            for ic, i_prev, i_next in inner_cmds
                        ):
                            verified_docker_run = True

            if step_unpinned_override:
                continue
            if docker_runs_seen > 0:
                if verified_docker_run:
                    return True
            elif job_container_pinned and outer_version_test_ok:
                return True
    return False


def _expr_references_name(node: ast.AST, name: str) -> bool:
    """Return True if ANY `ast.Name(id=name)` appears anywhere inside `node`."""
    return any(isinstance(sub, ast.Name) and sub.id == name for sub in ast.walk(node))


def _verify_terminal_manifest_ast_pin(src_text: str, *, package: str, pinned_version: str) -> bool:
    """Verify unique unmutated AST dict binding of ``LOCKED_UPSTREAM_PINS``."""
    try:
        tree = ast.parse(src_text)
    except SyntaxError:
        return False

    top_level_pin_nodes: list[ast.stmt] = []
    for node in tree.body:
        is_top_pin = (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "LOCKED_UPSTREAM_PINS"
        ) or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "LOCKED_UPSTREAM_PINS"
                for target in node.targets
            )
        )
        if is_top_pin:
            top_level_pin_nodes.append(node)

    if len(top_level_pin_nodes) != 1:
        return False
    sole_binding = top_level_pin_nodes[0]

    # Walk the ENTIRE AST to reject ANY post-definition rebind, tuple/list/starred unpacking,
    # nested subscript/attribute write, augmented assign, delete, chained `.get().pop()` /
    # mutating method call, or setattr/delattr/exec/eval touching LOCKED_UPSTREAM_PINS.
    for node in ast.walk(tree):
        if node is sole_binding:
            continue
        if isinstance(node, (ast.Delete, ast.Assign)):
            if any(_expr_references_name(t, "LOCKED_UPSTREAM_PINS") for t in node.targets):
                return False
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            if _expr_references_name(node.target, "LOCKED_UPSTREAM_PINS"):
                return False
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _MUTATING_DICT_METHODS
                and (
                    _expr_references_name(node.func.value, "LOCKED_UPSTREAM_PINS")
                    or any(_expr_references_name(arg, "LOCKED_UPSTREAM_PINS") for arg in node.args)
                )
            ):
                return False
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in {"setattr", "delattr", "exec", "eval"}
                and (
                    node.func.id in {"exec", "eval"}
                    or any(_expr_references_name(arg, "LOCKED_UPSTREAM_PINS") for arg in node.args)
                )
            ):
                return False

    value_node = (
        sole_binding.value if isinstance(sole_binding, (ast.AnnAssign, ast.Assign)) else None
    )
    if value_node is None:
        return False
    try:
        pins = ast.literal_eval(value_node)
    except (ValueError, TypeError):
        return False
    if not isinstance(pins, Mapping):
        return False
    entry = pins.get(package)
    return isinstance(entry, Mapping) and entry.get("version") == pinned_version


def _check_sota_manifest_entry(
    repo: UpstreamRepoSpec, sota_manifest: Mapping[str, Any], *, lane_id: str
) -> str | None:
    if repo.package == "pinescript-mcp":
        expected = f"pinescript-mcp=={repo.pinned_version}"
        observed = sota_manifest.get("tv_ecosystem_convergence_wave11", {}).get(
            "pinescript_mcp_pypi_pin"
        )
        if observed != expected:
            return f"{lane_id}.{repo.name}: expected {expected!r}, got {observed!r}"
        return None
    if repo.package == "marimo":
        l14_candidates = (
            sota_manifest.get("earned_trigger_frontier_l11_to_l15", {})
            .get("L14", {})
            .get("candidates", [])
        )
        matched = any(
            isinstance(c, Mapping)
            and c.get("slug") == "marimo-team/marimo"
            and c.get("version") == repo.pinned_version
            for c in l14_candidates
        )
        if not matched:
            return (
                f"{lane_id}.{repo.name}: marimo {repo.pinned_version!r} missing in L14 candidates"
            )
        return None
    if repo.package == "xerj":
        observed = (
            sota_manifest.get("active_winners_by_layer", {})
            .get("L9", {})
            .get("xerj_pin", {})
            .get("pinned")
        )
        if observed != repo.pinned_version:
            return f"{lane_id}.{repo.name}: expected {repo.pinned_version!r}, got {observed!r}"
        return None
    if repo.package == "finos-workspace-plugins":
        plugins = (
            sota_manifest.get("active_winners_by_layer", {})
            .get("L10", {})
            .get("approved_finos_plugins", [])
        )
        expected_plugin = f"ag-grid@{repo.pinned_version}"
        if expected_plugin not in plugins:
            return f"{lane_id}.{repo.name}: {expected_plugin!r} not in L10 approved_finos_plugins"
        return None
    return f"{lane_id}.{repo.name}: unsupported sota_manifest check target {repo.package!r}"


def _verify_upstream_map_membership(
    repo: UpstreamRepoSpec, upstream_map: Mapping[str, Any], *, lane_id: str
) -> str | None:
    layers = upstream_map.get("layers", {})
    if repo.upstream_map_layer not in layers:
        return f"{lane_id}.{repo.name}: layer {repo.upstream_map_layer!r} not in upstream-map.toml"
    norm_pkg = _normalize_pkg_name(repo.package)
    if norm_pkg in UPSTREAM_MAP_LAYER_WINNERS_EXEMPT:
        return None
    canonical_target = UPSTREAM_MAP_WINNER_ALIASES.get(norm_pkg, norm_pkg)
    layer_info = layers[repo.upstream_map_layer]
    winners = layer_info.get("winners", []) if isinstance(layer_info, Mapping) else []
    norm_winners = {_normalize_pkg_name(str(w).split("/")[-1]) for w in winners} | {
        _normalize_pkg_name(str(w)) for w in winners
    }
    if canonical_target not in norm_winners and _normalize_pkg_name(repo.name) not in norm_winners:
        return (
            f"{lane_id}.{repo.name}: {repo.package!r} not found in upstream-map.toml "
            f"layers.{repo.upstream_map_layer}.winners"
        )
    return None


def verify_contract_parity(
    *,
    contract_raw: Mapping[str, Any] | None = None,
    contract_path: Path | None = None,
    repo_root: Path | None = None,
    now_utc: datetime | None = None,
    strict_cooldowns: bool = False,
) -> dict[str, Any]:
    """Verify 100% contract parity against repo lockfiles, manifests, risk SHA-256, and paths."""
    root = repo_root or default_repo_root()
    eval_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    if contract_raw is None:
        raw, lanes = load_contract(contract_path)
    else:
        raw = contract_raw
        lanes = validate_contract_dict(raw)

    errors: list[str] = []

    # 1. Immutable src/tier0_sota/risk.py SHA-256 verification.
    risk_path = root / IMMUTABLE_RISK_RELPATH
    if not risk_path.is_file():
        errors.append(f"missing immutable risk kernel: {IMMUTABLE_RISK_RELPATH}")
        actual_risk_sha = ""
    else:
        actual_risk_sha = hashlib.sha256(risk_path.read_bytes()).hexdigest()
        expected_sha = str(raw["immutable_risk_kernel"]["sha256"])
        if actual_risk_sha != expected_sha:
            errors.append(
                f"{IMMUTABLE_RISK_RELPATH} SHA-256 mismatch: expected {expected_sha}, "
                f"got {actual_risk_sha}"
            )

    # 2. Load lockfiles & manifests once.
    uv_versions = _read_uv_lock_versions(root / "uv.lock")
    pyproject_declared = _read_pyproject_declared_names(root / "pyproject.toml")
    mise_versions = _read_mise_lock_versions(root / "mise.lock")
    openbb_versions = _read_uv_lock_versions(root / "ops/openbb-odp/uv.lock")
    promptfoo_wf_text = (root / ".github/workflows/t4-promptfoo.yml").read_text(encoding="utf-8")
    harness_manifest = json.loads((root / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    runtime_defaults = harness_manifest.get("sota_model_and_framework_policy", {}).get(
        "runtime_defaults", {}
    )
    upstream_map = tomllib.loads((root / "upstream-map.toml").read_text(encoding="utf-8"))
    sota_manifest = json.loads(
        (root / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    terminal_manifest_text = (root / "src/tier0_sota/terminal/manifest.py").read_text(
        encoding="utf-8"
    )
    arch_manifest_text = (root / "docs/ARCHITECTURE_LAYER_MANIFEST.md").read_text(encoding="utf-8")

    # 3. Verify contract prohibited_patterns covers 100% of upstream-map banned packages/libraries.
    rules_map = upstream_map.get("rules", {})
    um_banned = {
        *(str(x).strip() for x in rules_map.get("banned_packages", [])),
        *(str(x).strip() for x in rules_map.get("banned_libraries", [])),
    }
    contract_banned = {
        str(x).strip() for x in raw.get("prohibited_patterns", {}).get("banned_package_names", [])
    }
    missing_banned = sorted(um_banned - contract_banned)
    if missing_banned:
        errors.append(
            f"contract banned_package_names omits upstream-map.toml entries: {missing_banned}"
        )

    # 4. Verify every lane's upstream_repos against declared parity source, layer, and cooldowns.
    checked_upstreams = 0
    cooldown_holds: list[dict[str, Any]] = []
    ready_promotions: list[str] = []

    for lane_id, lane in lanes.items():
        for repo in lane.upstream_repos:
            checked_upstreams += 1
            norm_pkg = _normalize_pkg_name(repo.package)

            layer_err = _verify_upstream_map_membership(repo, upstream_map, lane_id=lane_id)
            if layer_err:
                errors.append(layer_err)

            if repo.parity_source == "uv_lock":
                if norm_pkg not in uv_versions or repo.pinned_version not in uv_versions[norm_pkg]:
                    errors.append(
                        f"{lane_id}.{repo.name}: {repo.package}=={repo.pinned_version} "
                        f"not in uv.lock ({sorted(uv_versions.get(norm_pkg, set()))})"
                    )
                if norm_pkg not in pyproject_declared and norm_pkg not in {
                    "clarabel",
                    "gepa",
                    "opentelemetry-semantic-conventions",
                    "pytest-split",
                }:
                    errors.append(
                        f"{lane_id}.{repo.name}: {repo.package} missing from pyproject.toml"
                    )
            elif repo.parity_source == "mise_lock":
                if (
                    repo.package not in mise_versions
                    or repo.pinned_version not in mise_versions[repo.package]
                ):
                    errors.append(
                        f"{lane_id}.{repo.name}: {repo.package}=={repo.pinned_version} "
                        f"not in mise.lock"
                    )
            elif repo.parity_source == "openbb_odp_lock":
                if (
                    norm_pkg not in openbb_versions
                    or repo.pinned_version not in openbb_versions[norm_pkg]
                ):
                    errors.append(
                        f"{lane_id}.{repo.name}: {repo.package}=={repo.pinned_version} "
                        f"not in ops/openbb-odp/uv.lock"
                    )
            elif repo.parity_source == "workflow_promptfoo":
                if not _verify_promptfoo_workflow_yaml(
                    promptfoo_wf_text, package=repo.package, pinned_version=repo.pinned_version
                ):
                    errors.append(
                        f"{lane_id}.{repo.name}: active digest + CLI check for {repo.package} "
                        f"{repo.pinned_version} missing in t4-promptfoo.yml"
                    )
            elif repo.parity_source == "harness_manifest":
                rk = repo.manifest_runtime_key or ""
                rf = repo.manifest_field or ""
                observed = str(runtime_defaults.get(rk, {}).get(rf, "")).strip()
                expected_val = (
                    f"{repo.package}@{repo.pinned_version}"
                    if rf == "framework"
                    else repo.pinned_version
                )
                if observed != expected_val:
                    errors.append(
                        f"{lane_id}.{repo.name}: expected {expected_val!r} at "
                        f"LLM_HARNESS_MANIFEST.runtime_defaults.{rk}.{rf}, got {observed!r}"
                    )
            elif repo.parity_source == "sota_manifest":
                sota_err = _check_sota_manifest_entry(repo, sota_manifest, lane_id=lane_id)
                if sota_err:
                    errors.append(sota_err)
            elif repo.parity_source == "terminal_manifest":
                if not _verify_terminal_manifest_ast_pin(
                    terminal_manifest_text,
                    package=repo.package,
                    pinned_version=repo.pinned_version,
                ):
                    errors.append(
                        f"{lane_id}.{repo.name}: active AST pin {repo.package}=="
                        f"{repo.pinned_version} missing in src/tier0_sota/terminal/manifest.py"
                    )
            elif repo.parity_source == "architecture_manifest":
                arch_rx = re.compile(
                    rf"\({re.escape(repo.upstream_repo_url)}\)\s*\(`{re.escape(repo.pinned_version)}`"
                )
                if not arch_rx.search(arch_manifest_text):
                    errors.append(
                        f"{lane_id}.{repo.name}: {repo.upstream_repo_url}@{repo.pinned_version} "
                        f"missing in docs/ARCHITECTURE_LAYER_MANIFEST.md"
                    )
            else:
                errors.append(
                    f"{lane_id}.{repo.name}: unhandled parity_source {repo.parity_source!r}"
                )

            if repo.cooldown_hold is not None:
                clears_dt = parse_utc_iso(
                    repo.cooldown_hold.clears_at_utc,
                    context=f"{lane_id}.{repo.name}.cooldown_hold",
                )
                status = "ready_for_promotion" if eval_now >= clears_dt else "active_hold"
                hold_entry = {
                    "lane": lane_id,
                    "package": repo.package,
                    "pinned_version": repo.pinned_version,
                    "target_version": repo.cooldown_hold.target_version,
                    "clears_at_utc": repo.cooldown_hold.clears_at_utc,
                    "advisory": repo.cooldown_hold.advisory,
                    "status": status,
                }
                cooldown_holds.append(hold_entry)
                if status == "ready_for_promotion":
                    ready_promotions.append(
                        f"{repo.package} {repo.pinned_version}->"
                        f"{repo.cooldown_hold.target_version} "
                        f"(cleared {repo.cooldown_hold.clears_at_utc})"
                    )

    if strict_cooldowns and ready_promotions:
        errors.append(
            f"cooldown holds cleared and pending promotion PR: {', '.join(ready_promotions)}"
        )

    # 5. Verify upstream-map.toml layer coverage (L0..L10) and [files.*] + critical-tree coverage.
    claimed_layers = {layer for lane in lanes.values() for layer in lane.upstream_map_layers}
    active_layers = {
        layer_key
        for layer_key, layer_val in upstream_map.get("layers", {}).items()
        if isinstance(layer_val, Mapping) and layer_val.get("winners")
    }
    missing_layers = sorted(active_layers - claimed_layers)
    if missing_layers:
        errors.append(f"upstream-map.toml active layers unmapped by contract: {missing_layers}")

    upstream_files = list(upstream_map.get("files", {}).keys())
    critical_files = _collect_critical_repo_files(
        root, raw.get("critical_path_prefixes", sorted(MANDATORY_CRITICAL_PATH_PREFIXES))
    )
    resolution = resolve_lanes_for_files(
        sorted(set(upstream_files) | set(critical_files)),
        contract_raw=raw,
        lanes_map=lanes,
        repo_root=root,
    )
    if resolution.unmapped_files:
        errors.append(
            f"unmapped critical/upstream-map files: {list(resolution.unmapped_files[:10])}"
        )

    if errors:
        raise ContractValidationError("; ".join(errors))

    return {
        "schema": CONTRACT_SCHEMA,
        "ok": True,
        "evaluated_at_utc": eval_now.isoformat().replace("+00:00", "Z"),
        "lanes_count": len(lanes),
        "checked_upstreams": checked_upstreams,
        "checked_files": len(resolution.files),
        "risk_kernel_sha256": actual_risk_sha,
        "active_layers_covered": sorted(active_layers),
        "cooldown_holds": cooldown_holds,
        "ready_for_promotion": ready_promotions,
    }


def _load_retired_deleted_lane_map(
    repo_root: Path, valid_lane_ids: Mapping[str, Any]
) -> dict[str, str]:
    """Load verified ``retired_deleted`` runner -> owning lane mappings from upstream-map.toml."""
    map_path = repo_root / "upstream-map.toml"
    if not map_path.is_file():
        return {}
    doc = tomllib.loads(map_path.read_text(encoding="utf-8"))
    reg = doc.get("self_invention_debt_register")
    if not isinstance(reg, Mapping):
        return {}
    retired = reg.get("retired_runners")
    if not isinstance(retired, list):
        return {}
    out: dict[str, str] = {}
    for entry in retired:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("status") != "retired_deleted":
            continue
        rel = entry.get("path")
        lane_id = entry.get("retired_from_lane")
        if (
            isinstance(rel, str)
            and rel.strip()
            and isinstance(lane_id, str)
            and lane_id in valid_lane_ids
        ):
            out[normalize_relpath(rel)] = lane_id
    return out


def resolve_lanes_for_files(
    files: Sequence[str],
    *,
    contract_raw: Mapping[str, Any] | None = None,
    lanes_map: Mapping[str, LaneContract] | None = None,
    contract_path: Path | None = None,
    repo_root: Path | None = None,
) -> LaneResolutionResult:
    """Resolve matching lane governance contracts for a changed-file list."""
    if contract_raw is not None and lanes_map is None:
        raw = contract_raw
        lanes = validate_contract_dict(contract_raw)
    elif contract_raw is None and lanes_map is None:
        raw, lanes = load_contract(contract_path)
    elif contract_raw is None and lanes_map is not None:
        raw, _ = load_contract(contract_path)
        lanes = lanes_map
    else:
        if contract_raw is None or lanes_map is None:
            raise ContractValidationError("contract_raw and lanes_map resolution invariant failed")
        raw = contract_raw
        lanes = lanes_map

    for lid, lane_obj in lanes.items():
        expected_kind = REQUIRED_LANE_KINDS.get(lid)
        if expected_kind is not None and lane_obj.kind != expected_kind:
            raise ContractValidationError(
                f"lanes.{lid}.kind must be pinned to {expected_kind!r}, got {lane_obj.kind!r}"
            )

    critical_prefixes = tuple(
        sorted(
            {str(p) for p in raw.get("critical_path_prefixes", ())}
            | MANDATORY_CRITICAL_PATH_PREFIXES
        )
    )
    critical_prefixes_lower = tuple(p.lower() for p in critical_prefixes)
    prohibited = raw.get("prohibited_patterns", {})

    norm_files = sorted({normalize_relpath(f) for f in files})
    for nf in norm_files:
        path_hits = scan_value_for_prohibited_patterns(
            nf, prohibited=prohibited, path_prefix="files"
        )
        if path_hits:
            raise ContractValidationError("; ".join(path_hits))

    file_to_lanes: dict[str, list[str]] = {}
    matched_lane_ids: list[str] = []
    unmapped_files: list[str] = []
    unmapped_critical_files: list[str] = []

    resolved_root = repo_root if repo_root is not None else default_repo_root()
    retired_deleted_lanes = _load_retired_deleted_lane_map(resolved_root, lanes)

    for rel_path in norm_files:
        hits = [
            lane_id
            for lane_id in sorted(lanes)
            if any(glob_match(rel_path, pat) for pat in lanes[lane_id].path_globs)
        ]
        if not hits:
            retired_lane = retired_deleted_lanes.get(rel_path)
            if retired_lane is not None and not (resolved_root / rel_path).exists():
                hits = [retired_lane]
        file_to_lanes[rel_path] = hits
        if hits:
            for lane_id in hits:
                if lane_id not in matched_lane_ids:
                    matched_lane_ids.append(lane_id)
        else:
            unmapped_files.append(rel_path)
            if any(rel_path.lower().startswith(pref) for pref in critical_prefixes_lower):
                unmapped_critical_files.append(rel_path)

    blocked_immutable = tuple(
        rel_path for rel_path in norm_files if rel_path.lower() == IMMUTABLE_RISK_RELPATH.lower()
    )
    risk_touched = bool(blocked_immutable)

    ci_union: list[str] = []
    rubrics_by_lane: dict[str, list[str]] = {}
    workloads_union: list[str] = []
    upstreams_by_lane: dict[str, list[dict[str, Any]]] = {}
    per_lane_rules: dict[str, dict[str, Any]] = {}

    for lane_id in sorted(matched_lane_ids):
        lane = lanes[lane_id]
        for gate in lane.required_ci_gates:
            if gate not in ci_union:
                ci_union.append(gate)
        rubrics_by_lane[lane_id] = list(lane.required_native_review_rubric)
        for wl in lane.allowed_banked_api_pool_workloads:
            if wl not in workloads_union:
                workloads_union.append(wl)
        upstreams_by_lane[lane_id] = [asdict(u) for u in lane.upstream_repos]
        per_lane_rules[lane_id] = dict(lane.clean_merge_gate_rules)

    disallows_banked_llm = any(
        lanes[lid].kind in {"trading", "cockpit"}
        or REQUIRED_LANE_KINDS.get(lid) in {"trading", "cockpit"}
        for lid in matched_lane_ids
    )
    effective_workloads = () if disallows_banked_llm else tuple(sorted(workloads_union))

    return LaneResolutionResult(
        schema=CONTRACT_SCHEMA,
        files=tuple(norm_files),
        file_to_lanes=file_to_lanes,
        matched_lanes=tuple(sorted(matched_lane_ids)),
        unmapped_files=tuple(unmapped_files),
        unmapped_critical_files=tuple(unmapped_critical_files),
        blocked_immutable_files=blocked_immutable,
        risk_kernel_touched=risk_touched,
        clean_merge_eligible=not risk_touched and not unmapped_critical_files,
        required_ci_gates=tuple(ci_union),
        required_native_review_rubrics=rubrics_by_lane,
        allowed_banked_api_pool_workloads=effective_workloads,
        upstream_repos=upstreams_by_lane,
        global_clean_merge_gate_rules=dict(raw["global_clean_merge_gate_rules"]),
        per_lane_merge_gate_rules=per_lane_rules,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.lane_upstream_wiring.verify_lane_wiring",
        description="Verify lane-upstream SOTA contract parity and resolve PR file governance.",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=DEFAULT_CONTRACT_PATH,
        help="Path to lane_upstream_contract.json.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root(),
        help="Repository root containing pyproject.toml, uv.lock, and upstream-map.toml.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run full parity, prohibited-pattern, coverage, and immutable risk SHA-256 check.",
    )
    parser.add_argument(
        "--now",
        type=str,
        default=None,
        help="Explicit UTC ISO-8601 clock override for cooldown hold evaluation.",
    )
    parser.add_argument(
        "--strict-cooldowns",
        action="store_true",
        help="Exit non-zero if any structured cooldown_hold window has already cleared.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Resolve applicable lane upstream contracts for changed repository file paths.",
    )
    parser.add_argument(
        "--strict-unmapped",
        action="store_true",
        help="Exit non-zero if any passed --files entry is unmapped by every lane.",
    )
    parser.add_argument(
        "--check-payload",
        type=Path,
        default=None,
        help="Validate a candidate JSON payload against contract prohibited patterns.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on clean pass and non-zero fail-closed on violations."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not args.check and not args.files and args.check_payload is None:
        parser.error("at least one of --check, --files, or --check-payload is required")

    output: dict[str, Any] = {}
    try:
        raw, lanes = load_contract(args.contract)
        now_dt = parse_utc_iso(args.now, context="--now") if args.now else None
        if args.check:
            output["parity_check"] = verify_contract_parity(
                contract_raw=raw,
                repo_root=args.repo_root,
                now_utc=now_dt,
                strict_cooldowns=args.strict_cooldowns,
            )
        if args.check_payload is not None:
            candidate = loads_json_strict(args.check_payload.read_text(encoding="utf-8"))
            hits = scan_value_for_prohibited_patterns(
                candidate,
                prohibited=raw.get("prohibited_patterns", {}),
                skip_prohibited_section=False,
            )
            if hits:
                raise ContractValidationError("; ".join(hits))
            output["payload_check"] = {"ok": True, "path": args.check_payload.as_posix()}
        if args.files:
            resolution = resolve_lanes_for_files(
                args.files,
                contract_raw=raw,
                lanes_map=lanes,
                repo_root=args.repo_root,
            )
            payload = resolution.to_dict()
            output["lane_resolution"] = payload
            if not resolution.clean_merge_eligible or (
                args.strict_unmapped and resolution.unmapped_files
            ):
                print(json.dumps(output, indent=2, sort_keys=True), file=sys.stderr)
                return 2
        print(json.dumps(output, indent=2, sort_keys=True))
    except (ContractValidationError, OSError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
