"""Offline deterministic SOTA Upstream & Telemetry Convergence Gate (thin upstream driver).

Uses Python stdlib (``tomllib``, ``json``), pinned ``PyYAML``, and declarative ``ast-grep``
rules (``rules/sota_convergence_safety.yml`` + ``rules/zero_self_invention.yml``) to enforce:
(a) zero expired ``pyproject.toml`` cooldown overrides; (b) zero hardcoded/stale Prometheus
``otel_scope_version`` pins; (c) zero banned legacy model IDs outside ban-list/test/ADR
contexts (never opening secret paths); (d) ``REVIEW.md``, immutable ``risk.py`` SHA-256,
structured safety configs, and ``ast-grep`` safety rules. Exit 0=clean, 2=drift/P0/CLI error.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess  # noqa: S404
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

RECEIPT_SCHEMA_VERSION: str = "tier0.sota-upstream-convergence-gate.v1"
EXPECTED_RISK_PY_SHA256: str = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
RISK_PY_RELPATH: str = "src/tier0_sota/risk.py"
REQUIRED_REVIEW_FILES: tuple[str, ...] = (
    "REVIEW.md",
    "src/tier0_sota/tv/REVIEW.md",
    "evals/REVIEW.md",
)

UNIVERSAL_IGNORED_DIRS: frozenset[str] = frozenset({".git", "__pycache__", "node_modules"})
ROOT_IGNORED_PREFIXES: tuple[str, ...] = (
    ".cache/", ".claude/skills/", ".dvc/", ".hypothesis/", ".mypy_cache/", ".omc/", ".omx/",
    ".pytest_cache/", ".ruff_cache/", ".venv/", "artifacts/", "catboost_info/", "dagster_home/",
    "jobs/", "logs/", "mlartifacts/", "mlruns/", "site/",
)  # fmt: skip

# Secret paths are NEVER opened or read under any circumstances (charter fail-closed hygiene).
SECRET_BASENAMES: frozenset[str] = frozenset({
    ".git-credentials", ".netrc", ".npmrc", ".pypirc", ".vault-token", "age.txt",
    "application_default_credentials.json", "config.json", "credentials", "credentials.json",
    "fnox.local.toml", "id_dsa", "id_ecdsa", "id_ed25519", "id_rsa", "kubeconfig",
    "secrets.json", "secrets.toml", "secrets.yaml", "secrets.yml",
})  # fmt: skip
SECRET_EXTENSIONS: frozenset[str] = frozenset({
    ".age", ".asc", ".env", ".gpg", ".jks", ".key", ".keystore",
    ".ovpn", ".p12", ".p8", ".pem", ".pfx", ".tfvars",
})  # fmt: skip
SECRET_DIR_PARTS: frozenset[str] = frozenset(
    {".aws", ".envs", ".gnupg", ".secrets", ".ssh", "private-vault"}
)

LEGACY_EXEMPT_PREFIXES: tuple[str, ...] = ("tests/", "policy/testdata/", "docs/adr/")
LEGACY_EXEMPT_BASENAMES: frozenset[str] = frozenset({"REVIEW.md", ".test_durations"})
LEGACY_EXEMPT_EXACT_PATHS: frozenset[str] = frozenset({
    ".github/test-durations-delta.xml", "evals/decimal_meter.py",
    "src/tier0_sota/live/genai_model_labels.py", "scripts/sota_upstream_convergence_gate.py",
})  # fmt: skip
BINARY_EXTENSIONS: frozenset[str] = frozenset({
    ".db", ".duckdb", ".gif", ".gz", ".ico", ".jpeg", ".jpg", ".parquet", ".pdf", ".png",
    ".pyc", ".pyo", ".so", ".sqlite", ".sqlite3", ".tar", ".webp", ".whl", ".zip",
})  # fmt: skip
_GIT_SCRUB_VARS: frozenset[str] = frozenset({
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
})  # fmt: skip

_STRICT_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CLI_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+(?:\.[0-9A-Za-z._-]+)?$")
_DURATION_TOKEN_RE = re.compile(
    r"(\d+)\s*(w|wk|wks|week|weeks|d|day|days|h|hr|hrs|hour|hours)\b", re.IGNORECASE
)
_ISO_DURATION_RE = re.compile(r"^\s*P(?:(\d+)W|(?:(\d+)D)?(?:T(?:(\d+)H)?)?)\s*$", re.IGNORECASE)
_MARKDOWN_HEADING_RE = re.compile(r"^#\s+\S")
_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")

# Concise PromQL matcher regexes for otel_scope_version / otel_scope_name drift detection.
_OTEL_VERSION_MATCHER_RE = re.compile(r"""\botel_scope_version\s*(=~|!~|!=|=)\s*"([^"]*)"\s*""")
_OTEL_SCOPE_NAME_RE = re.compile(r"""\botel_scope_name\s*(=~|=)\s*"([^"]+)"\s*""")
_SAFE_VERSION_REGEX_RE = re.compile(
    r"^\^?(?:\.\+|\.\*|\d+(?:\\\.|\[\.\])(?:\.\+|\.\*|(?:\\d\+|\[0-9\]\+)(?:\\\.|\[\.\])"
    r"(?:\\d\+|\[0-9\]\+|\.\+|\.\*)))\$?$"
)
_INTERNAL_SCOPE_REGEX_RE = re.compile(
    r"^\^?(?:noesis|tier0_sota)(?:\\\.|\[\.\])(?:[A-Za-z0-9_.+-]+|\([A-Za-z0-9_.|+-]+\))\$?$"
)

BANNED_LEGACY_MODEL_RE = re.compile(
    r"(?<![a-z0-9_])("
    r"(?:gemini-3|gemini-2\.5|gpt-6\.2|gpt-5|claude-3|claude-4|(?:claude-)?(?:opus|sonnet|haiku)-4)"
    r"(?![a-z0-9])"
    r"(?:[._-][a-z0-9]{1,16}){0,5}"
    r")",
    re.IGNORECASE,
)
_BANLIST_VAR_NAME_RE = re.compile(
    r"^_?(?:MANDATORY_)?(?:BANNED|FORBIDDEN|LEGACY|RETIRED)"
    r"[A-Z0-9_]*(?:_RE|_REGEX|_PATTERNS|_PREFIXES|_IDS|_MODELS)$"
)
_JSON_BANLIST_CONTRACT_PATH: str = "evals/lane_upstream_wiring/lane_upstream_contract.json"
_BAN_PATTERN_SUFFIX_RE = re.compile(r"^(?:\*|/4\b|\(\?:|\(\?|\[|\\[.*+?^$()\[\]{}|bdsSwW])")
_JSON_POLICY_IGNORED_PREFIXES: tuple[str, ...] = (
    *ROOT_IGNORED_PREFIXES, "tests/", "docs/", "rules/", "policy/testdata/",
)  # fmt: skip
_BANNED_WRAPPER_JSON_ALLOWLIST: frozenset[str] = frozenset({
    "LLM_HARNESS_MANIFEST.json",
    "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
    "evals/lane_upstream_wiring/lane_upstream_contract.json",
})  # fmt: skip
_BANNED_WRAPPER_RE = re.compile(r"(?i)\b(?:oh-my-claudecode|oh-my-codex|claude-flow)\b")
_NON_BLANK_DENY_RE = re.compile(r"[^\s\u200b-\u200d\ufeff]")


@dataclass(frozen=True, slots=True)
class Finding:
    """Single deterministic drift or invariant violation."""

    check: str
    code: str
    severity: str
    path: str
    detail: str
    line: int | None = None
    evidence: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "code": self.code,
            "severity": self.severity,
            "path": self.path,
            "line": self.line,
            "detail": self.detail,
            "evidence": dict(self.evidence) if self.evidence is not None else {},
        }


def _add_finding(
    findings: list[Finding],
    check: str,
    code: str,
    severity: str,
    path: str,
    detail: str,
    *,
    line: int | None = None,
    evidence: Mapping[str, Any] | None = None,
) -> None:
    findings.append(Finding(check, code, severity, path, detail, line=line, evidence=evidence))


def _clean_git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _GIT_SCRUB_VARS}


def _is_secret_path(rel_posix: str) -> bool:
    parts = Path(rel_posix).parts
    if any(p.lower() in SECRET_DIR_PARTS for p in parts[:-1]):
        return True
    name = parts[-1].lower() if parts else ""
    if name in SECRET_BASENAMES or name.startswith(".env") or name.startswith("id_rsa"):
        return True
    return Path(name).suffix.lower() in SECRET_EXTENSIONS


def _strict_json_loads(raw_text: str) -> Any:
    """Parse strict JSON rejecting duplicate keys and non-finite floats (NaN/Infinity)."""

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    def _reject_const(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant: {token}")

    def _check_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite JSON float: {token}")
        return val

    return json.loads(
        raw_text,
        object_pairs_hook=_no_dup_pairs,
        parse_constant=_reject_const,
        parse_float=_check_float,
    )


def _parse_strict_date(raw: str, *, field_name: str) -> date:
    if not _STRICT_ISO_DATE_RE.match(raw.strip()):
        raise ValueError(f"{field_name} must be strict YYYY-MM-DD, got {raw!r}")
    return date.fromisoformat(raw.strip())


def _parse_utc_timestamp(raw: Any, *, field_name: str) -> datetime:
    if isinstance(raw, datetime):
        dt = raw
    elif isinstance(raw, date):
        return datetime(raw.year, raw.month, raw.day, tzinfo=UTC)
    elif isinstance(raw, str) and raw.strip():
        s = raw.strip()
        if _STRICT_ISO_DATE_RE.match(s):
            d = date.fromisoformat(s)
            return datetime(d.year, d.month, d.day, tzinfo=UTC)
        if s.endswith(("Z", "z")):
            s = f"{s[:-1]}+00:00"
        dt = datetime.fromisoformat(s)
    else:
        raise ValueError(f"{field_name} must be ISO date/timestamp, got {raw!r}")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware, got {raw!r}")
    return dt.astimezone(UTC)


def _parse_exclude_newer_spec(raw: Any) -> tuple[timedelta | None, datetime | None]:
    """Parse ``[tool.uv].exclude-newer`` duration (``7 days``, ``P7D``) or absolute timestamp."""
    if isinstance(raw, (datetime, date)):
        return (None, _parse_utc_timestamp(raw, field_name="exclude-newer"))
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Unsupported exclude-newer spec: {raw!r}")
    text = raw.strip()
    iso_m = _ISO_DURATION_RE.match(text)
    if iso_m and any(iso_m.groups()):
        weeks = int(iso_m.group(1) or 0)
        days = int(iso_m.group(2) or 0)
        hours = int(iso_m.group(3) or 0)
        return (timedelta(weeks=weeks, days=days, hours=hours), None)
    tokens = _DURATION_TOKEN_RE.findall(text)
    if tokens and _DURATION_TOKEN_RE.sub("", text).strip(" ,") == "":
        total = timedelta(0)
        for qty_s, unit in tokens:
            qty = int(qty_s)
            u = unit.lower()
            if u.startswith("w"):
                total += timedelta(weeks=qty)
            elif u.startswith("d"):
                total += timedelta(days=qty)
            else:
                total += timedelta(hours=qty)
        return (total, None)
    return (None, _parse_utc_timestamp(text, field_name="exclude-newer"))


# ── Check (a): Expired uv exclude-newer-package cooldown overrides ────────────


def _check_expired_cooldown_overrides(
    repo_root: Path,
    as_of_date: date,
) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    pyproject_path = repo_root / "pyproject.toml"
    meta: dict[str, Any] = {"project_name": None, "exclude_newer": None, "override_count": 0}

    def _emit(code: str, detail: str, ev: Mapping[str, Any] | None = None) -> None:
        _add_finding(
            findings,
            "expired_cooldown_overrides",
            code,
            "P1",
            "pyproject.toml",
            detail,
            evidence=ev,
        )

    if not pyproject_path.is_file():
        _emit("missing_pyproject_toml", "Missing pyproject.toml")
        return findings, meta

    try:
        doc = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        _emit("invalid_pyproject_toml", f"Failed to parse pyproject.toml: {type(exc).__name__}")
        return findings, meta

    project = doc.get("project")
    if isinstance(project, Mapping) and isinstance(project.get("name"), str):
        meta["project_name"] = project["name"]

    uv_cfg = doc.get("tool", {}).get("uv", {}) if isinstance(doc.get("tool"), Mapping) else {}
    if not isinstance(uv_cfg, Mapping):
        return findings, meta

    raw_en = uv_cfg.get("exclude-newer")
    meta["exclude_newer"] = str(raw_en) if raw_en is not None else None
    cooldown_td: timedelta | None = None
    global_cutoff: datetime | None = None
    if raw_en is not None:
        try:
            cooldown_td, global_cutoff = _parse_exclude_newer_spec(raw_en)
        except (ValueError, OverflowError) as exc:
            _emit("invalid_exclude_newer_spec", f"Invalid [tool.uv].exclude-newer: {exc}")
            return findings, meta

    overrides = uv_cfg.get("exclude-newer-package")
    if not isinstance(overrides, Mapping) or not overrides:
        return findings, meta
    meta["override_count"] = len(overrides)

    as_of_utc = datetime(as_of_date.year, as_of_date.month, as_of_date.day, tzinfo=UTC)
    expired_by_date: dict[date, list[str]] = {}
    for pkg, raw_val in sorted(overrides.items()):
        if raw_val is False:
            msg = f"Package {pkg!r} disables exclude-newer without an expiry timestamp"
            _emit("unbounded_exclude_newer_package", msg, {"package": pkg})
            continue
        try:
            pkg_dt = _parse_utc_timestamp(raw_val, field_name=f"exclude-newer-package.{pkg}")
            if cooldown_td is not None:
                expires_dt = pkg_dt + cooldown_td
                expires_on = (
                    expires_dt.date()
                    if expires_dt.time() == datetime.min.time()
                    else (expires_dt + timedelta(days=1)).date()
                )
            elif global_cutoff is not None:
                expires_on = global_cutoff.date()
            else:
                continue
        except (ValueError, OverflowError) as exc:
            msg = f"Invalid exclude-newer-package value for {pkg!r}: {exc}"
            _emit("invalid_exclude_newer_package_value", msg, {"package": pkg})
            continue
        if as_of_utc >= datetime(expires_on.year, expires_on.month, expires_on.day, tzinfo=UTC):
            expired_by_date.setdefault(expires_on, []).append(str(pkg))

    for exp_date, pkgs in sorted(expired_by_date.items()):
        days_past = (as_of_date - exp_date).days
        ev = {
            "expires_on": exp_date.isoformat(),
            "days_past_expiry": days_past,
            "packages": sorted(pkgs),
        }
        msg = (
            f"{len(pkgs)} exclude-newer-package override(s) expired on "
            f"{exp_date.isoformat()} ({days_past}d past expiry)"
        )
        _emit("expired_exclude_newer_package", msg, ev)
    return findings, meta


# ── Check (b): Stale otel_scope_version pins in Prometheus rules ──────────────


def _resolve_cli_versions(
    repo_root: Path,
    target_claude_version: str | None,
    findings: list[Finding],
) -> dict[str, str | None]:
    versions: dict[str, str | None] = {"claude_code": None, "codex": None}
    manifest_path = repo_root / "LLM_HARNESS_MANIFEST.json"
    if manifest_path.is_file():
        try:
            doc = _strict_json_loads(manifest_path.read_text(encoding="utf-8"))
            t2 = doc.get("cross_session_messaging", {}).get("tier2_intra_family", {})
            if isinstance(t2, Mapping):
                for tool_key in ("claude_code", "codex"):
                    entry = t2.get(tool_key)
                    if isinstance(entry, Mapping) and isinstance(entry.get("version"), str):
                        versions[tool_key] = entry["version"].strip()
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            msg = f"Failed to parse LLM_HARNESS_MANIFEST.json: {exc}"
            _add_finding(
                findings,
                "stale_otel_scope_pins",
                "invalid_harness_manifest",
                "P1",
                "LLM_HARNESS_MANIFEST.json",
                msg,
            )
    if target_claude_version is not None:
        versions["claude_code"] = target_claude_version
    return versions


def _check_stale_otel_scope_pins(
    repo_root: Path,
    target_claude_version: str | None,
) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    versions = _resolve_cli_versions(repo_root, target_claude_version, findings)
    rules_rel = "docker/prometheus_rules.yml"
    rules_path = repo_root / rules_rel
    meta: dict[str, Any] = {"configured_cli_versions": versions, "rules_scanned": 0}
    if not rules_path.is_file():
        return findings, meta

    try:
        docs = list(yaml.safe_load_all(rules_path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        msg = f"Failed to parse {rules_rel} via PyYAML: {type(exc).__name__}"
        _add_finding(
            findings, "stale_otel_scope_pins", "invalid_prometheus_rules_yaml", "P1", rules_rel, msg
        )
        return findings, meta

    for doc in docs:
        if not isinstance(doc, Mapping):
            continue
        for grp in doc.get("groups") or []:
            if not isinstance(grp, Mapping):
                continue
            for rule in grp.get("rules") or []:
                if not isinstance(rule, Mapping) or not isinstance(rule.get("expr"), str):
                    continue
                meta["rules_scanned"] += 1
                expr = rule["expr"]
                rule_name = str(rule.get("record") or rule.get("alert") or "unnamed")
                scope_pairs = _OTEL_SCOPE_NAME_RE.findall(expr)
                scope_vals = [val for _, val in scope_pairs]
                is_internal = bool(scope_pairs) and all(
                    (
                        val.startswith(("noesis.", "tier0_sota."))
                        if sop == "="
                        else bool(_INTERNAL_SCOPE_REGEX_RE.match(val))
                    )
                    for sop, val in scope_pairs
                )
                for op, ver in _OTEL_VERSION_MATCHER_RE.findall(expr):
                    if op == "!=" and ver == "":
                        continue
                    if op == "=~" and _SAFE_VERSION_REGEX_RE.match(ver):
                        continue
                    if is_internal:
                        continue
                    ev = {
                        "rule": rule_name, "otel_scope_name": scope_vals[0] if scope_vals else None,
                        "operator": op, "pinned_version": ver,
                        "configured_claude_version": versions.get("claude_code"),
                    }  # fmt: skip
                    msg = (
                        f"Rule {rule_name!r} pins otel_scope_version{op}{ver!r} "
                        f'(use !="" or major-version regex instead)'
                    )
                    _add_finding(
                        findings,
                        "stale_otel_scope_pins",
                        "stale_otel_scope_version_pin",
                        "P1",
                        rules_rel,
                        msg,
                        evidence=ev,
                    )
    return findings, meta


# ── Check (c): Banned legacy model IDs ────────────────────────────────────────


def _git_tracked_files(repo_root: Path) -> set[str] | None:
    git_bin = shutil.which("git")
    if git_bin is None or not (repo_root / ".git").exists():
        return None
    proc = subprocess.run(  # noqa: S603
        [git_bin, "-C", str(repo_root), "ls-files", "-z"],
        capture_output=True,
        env=_clean_git_env(),
        check=False,
    )
    if proc.returncode != 0:
        return None
    return {
        raw.decode("utf-8", errors="surrogateescape") for raw in proc.stdout.split(b"\x00") if raw
    }


def _enumerate_repo_files(repo_root: Path) -> list[str]:
    tracked = _git_tracked_files(repo_root)
    if tracked is not None:
        return sorted(tracked)
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        rel_dir = Path(dirpath).relative_to(repo_root).as_posix()
        rel_prefix = "" if rel_dir == "." else f"{rel_dir}/"
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in UNIVERSAL_IGNORED_DIRS
            and d.lower() not in SECRET_DIR_PARTS
            and not any(f"{rel_prefix}{d}/".startswith(p) for p in ROOT_IGNORED_PREFIXES)
        )
        for fname in sorted(filenames):
            found.append(f"{rel_prefix}{fname}")
    return found


_PURE_BANLIST_FUNCS: frozenset[str] = frozenset({"frozenset", "set", "tuple", "list"})
_RE_FLAGS: frozenset[str] = frozenset({
    "A", "ASCII", "DOTALL", "I", "IGNORECASE", "M",
    "MULTILINE", "S", "U", "UNICODE", "VERBOSE", "X",
})  # fmt: skip


def _is_pure_re_flags(e: ast.expr) -> bool:
    if isinstance(e, ast.Constant):
        return isinstance(e.value, int) and not isinstance(e.value, bool)
    if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name):
        return e.value.id == "re" and e.attr in _RE_FLAGS
    if isinstance(e, ast.BinOp) and isinstance(e.op, ast.BitOr):
        return _is_pure_re_flags(e.left) and _is_pure_re_flags(e.right)
    return False


def _is_pure_banlist_literal(e: ast.expr | None) -> bool:
    """Return True iff e is pure literal/regex/container banlist data (no arbitrary calls)."""
    if isinstance(e, ast.Constant):
        return isinstance(e.value, (str, bytes, int, float, bool, type(None)))
    if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_pure_banlist_literal(x) for x in e.elts)
    if isinstance(e, ast.Dict):
        return all(
            k is not None and _is_pure_banlist_literal(k) and _is_pure_banlist_literal(v)
            for k, v in zip(e.keys, e.values, strict=True)
        )
    if isinstance(e, ast.Name):
        return bool(_BANLIST_VAR_NAME_RE.match(e.id))
    if isinstance(e, ast.Call):
        fn = e.func
        if isinstance(fn, ast.Name) and fn.id in _PURE_BANLIST_FUNCS:
            return (
                not e.keywords
                and len(e.args) <= 1
                and all(_is_pure_banlist_literal(a) for a in e.args)
            )
        is_re = (
            isinstance(fn, ast.Attribute)
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "re"
            and fn.attr == "compile"
        )
        if is_re and 1 <= len(e.args) <= 2 and isinstance(e.args[0], ast.Constant):
            pat_ok = isinstance(e.args[0].value, (str, bytes))
            f_ok = len(e.args) == 1 or _is_pure_re_flags(e.args[1])
            kw_ok = all(kw.arg == "flags" and _is_pure_re_flags(kw.value) for kw in e.keywords)
            return pat_ok and f_ok and kw_ok
    return False


def _python_banlist_spans(text: str) -> list[tuple[int, int, int, int]]:
    """Return AST (lineno, col, end_lineno, end_col) UTF-8 spans of pure-data ban-list constants."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    spans: list[tuple[int, int, int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        val = node.value
        if (
            targets
            and val is not None
            and val.end_lineno is not None
            and val.end_col_offset is not None
            and all(isinstance(t, ast.Name) and _BANLIST_VAR_NAME_RE.match(t.id) for t in targets)
            and _is_pure_banlist_literal(val)
        ):
            spans.append((val.lineno, val.col_offset, val.end_lineno, val.end_col_offset))
    return spans


def _json_contract_banlist_spans(rel_posix: str, text: str) -> list[tuple[int, int, int, int]]:
    """Return UTF-8 span of ``prohibited_patterns.legacy_model_prefixes`` via PyYAML SafeLoader."""
    if rel_posix != _JSON_BANLIST_CONTRACT_PATH:
        return []
    try:
        parsed = _strict_json_loads(text)
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    except (ValueError, json.JSONDecodeError, yaml.YAMLError):
        return []
    if not isinstance(parsed, Mapping) or not isinstance(root, yaml.MappingNode):
        return []
    prohibited = parsed.get("prohibited_patterns")
    if not isinstance(prohibited, Mapping):
        return []
    prefixes = prohibited.get("legacy_model_prefixes")
    if not isinstance(prefixes, list) or not all(isinstance(p, str) for p in prefixes):
        return []
    lines = text.splitlines()
    for k1, v1 in root.value:
        if k1.value == "prohibited_patterns" and isinstance(v1, yaml.MappingNode):
            for k2, v2 in v1.value:
                if k2.value == "legacy_model_prefixes" and isinstance(v2, yaml.SequenceNode):
                    sl = v2.start_mark.line + 1
                    sc = len(lines[v2.start_mark.line][: v2.start_mark.column].encode("utf-8"))
                    el = v2.end_mark.line + 1
                    ec = len(lines[v2.end_mark.line][: v2.end_mark.column].encode("utf-8"))
                    return [(sl, sc, el, ec)]
    return []


def _check_banned_legacy_model_ids(repo_root: Path) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    scanned = 0
    for rel_posix in _enumerate_repo_files(repo_root):
        if _is_secret_path(rel_posix):
            continue
        if any(rel_posix.startswith(p) for p in ROOT_IGNORED_PREFIXES):
            continue
        if any(rel_posix.startswith(p) for p in LEGACY_EXEMPT_PREFIXES):
            continue
        if (
            rel_posix in LEGACY_EXEMPT_EXACT_PATHS
            or Path(rel_posix).name in LEGACY_EXEMPT_BASENAMES
        ):
            continue
        if Path(rel_posix).suffix.lower() in BINARY_EXTENSIONS:
            continue
        fpath = repo_root / rel_posix
        if not fpath.is_file():
            continue
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        if rel_posix.endswith(".py"):
            ban_spans = _python_banlist_spans(text)
        elif rel_posix == _JSON_BANLIST_CONTRACT_PATH:
            ban_spans = _json_contract_banlist_spans(rel_posix, text)
        else:
            ban_spans = []
        for line_no, line in enumerate(text.splitlines(), 1):
            for m in BANNED_LEGACY_MODEL_RE.finditer(line):
                if _BAN_PATTERN_SUFFIX_RE.match(line[m.end() :]):
                    continue
                if ban_spans:
                    p0 = (line_no, len(line[: m.start()].encode("utf-8")))
                    p1 = (line_no, len(line[: m.end()].encode("utf-8")))
                    if any((sl, sc) <= p0 and p1 <= (el, ec) for sl, sc, el, ec in ban_spans):
                        continue
                msg = f"Banned legacy model ID {m.group(1)!r} found on active surface"
                _add_finding(
                    findings,
                    "banned_legacy_model_ids",
                    "banned_legacy_model_id",
                    "P1",
                    rel_posix,
                    msg,
                    line=line_no,
                    evidence={"matched_id": m.group(1)},
                )
                break
    return findings, {"files_scanned": scanned}


# ── Check (d): REVIEW.md contract, risk.py SHA-256, structured configs & ast-grep


def _has_substantive_review_markdown(content: str) -> tuple[bool, str | None]:
    has_heading = False
    has_risk_sha = False
    in_fence_char: str | None = None
    in_fence_len = 0
    for line in content.splitlines():
        m = _FENCE_OPEN_RE.match(line)
        if m:
            tok = m.group(1)
            if in_fence_char is None:
                in_fence_char, in_fence_len = tok[0], len(tok)
                continue
            if tok[0] == in_fence_char and len(tok) >= in_fence_len and line.strip() == tok:
                in_fence_char, in_fence_len = None, 0
                continue
        if in_fence_char is not None:
            continue
        if _MARKDOWN_HEADING_RE.match(line):
            has_heading = True
        if EXPECTED_RISK_PY_SHA256 in line:
            has_risk_sha = True
    if not has_heading:
        return (False, "missing non-fenced Markdown H1 heading")
    if not has_risk_sha:
        return (False, "missing immutable risk.py SHA-256 reference")
    return (True, None)


def _is_json_false(val: Any) -> bool:
    return val is False or (isinstance(val, str) and val.lower() == "false")


def _is_json_true(val: Any) -> bool:
    return val is True or (isinstance(val, str) and val.lower() == "true")


def _walk_decoded_json_policy(
    obj: Any,
    rel_posix: str,
    findings: list[Finding],
    *,
    allow_banned_wrappers: bool = False,
    key_path: str = "",
) -> None:
    """Validate decoded JSON objects against Claude sandbox/bypass and banned-wrapper rules."""
    chk, code = "review_and_safety_invariants", "cli_native_safety_violation"

    def _emit(rule_id: str, detail: str, kp: str) -> None:
        ev = {"rule_id": rule_id, "source": "decoded_json", "key_path": kp}
        _add_finding(findings, chk, code, "P0", rel_posix, detail, evidence=ev)

    if isinstance(obj, Mapping):
        perms = obj.get("permissions")
        if isinstance(perms, Mapping) and perms.get("defaultMode") == "bypassPermissions":
            sb = obj.get("sandbox")
            sb_ok = (
                isinstance(sb, Mapping)
                and sb.get("enabled") is True
                and sb.get("failIfUnavailable") is True
                and sb.get("allowUnsandboxedCommands") is False
                and sb.get("autoAllowBashIfSandboxed") is True
            )
            deny = perms.get("deny")
            deny_ok = (
                isinstance(deny, list)
                and bool(deny)
                and all(isinstance(x, str) and bool(_NON_BLANK_DENY_RE.search(x)) for x in deny)
            )
            if not (sb_ok and deny_ok):
                _emit(
                    "no-claude-unharnessed-bypass-permissions-json",
                    "Decoded JSON bypassPermissions requires 4-flag sandbox and non-blank deny",
                    key_path or "<root>",
                )
        sb_obj = obj.get("sandbox")
        if isinstance(sb_obj, Mapping):
            sbp = f"{key_path}.sandbox" if key_path else "sandbox"
            sb_checks = (
                ("enabled", _is_json_false, "no-claude-sandbox-disabled-json", "must not be false"),
                (
                    "failIfUnavailable",
                    _is_json_false,
                    "no-claude-sandbox-fail-open-json",
                    "must remain true",
                ),
                (
                    "allowUnsandboxedCommands",
                    _is_json_true,
                    "no-claude-unsandboxed-commands-json",
                    "must remain false",
                ),
            )
            for field, pred, rule_id, msg in sb_checks:
                if pred(sb_obj.get(field)):
                    _emit(rule_id, f"Decoded JSON {sbp}.{field} {msg}", f"{sbp}.{field}")
        for k, v in obj.items():
            cur = f"{key_path}.{k}" if key_path else str(k)
            if not allow_banned_wrappers and isinstance(k, str):
                m = _BANNED_WRAPPER_RE.search(k)
                if m:
                    _emit(
                        "no-banned-wrapper-hooks-json",
                        f"Banned wrapper {m.group(0)!r} in key {cur}",
                        cur,
                    )
            _walk_decoded_json_policy(
                v, rel_posix, findings, allow_banned_wrappers=allow_banned_wrappers, key_path=cur
            )
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _walk_decoded_json_policy(
                item,
                rel_posix,
                findings,
                allow_banned_wrappers=allow_banned_wrappers,
                key_path=f"{key_path}[{idx}]",
            )
    elif isinstance(obj, str) and not allow_banned_wrappers:
        m = _BANNED_WRAPPER_RE.search(obj)
        if m:
            kp = key_path or "<root>"
            _emit("no-banned-wrapper-hooks-json", f"Banned wrapper {m.group(0)!r} at {kp}", kp)


def _walk_structured_live_flags(
    obj: Any,
    rel_posix: str,
    findings: list[Finding],
    key_path: str = "",
) -> None:
    """Recursively check parsed JSON/YAML/TOML structures for non-false LIVE_EXECUTION_ENABLED."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            cur = f"{key_path}.{ks}" if key_path else ks
            if ks.lower() == "live_execution_enabled":
                if not (v is False or (isinstance(v, str) and v == "false")):
                    msg = f"{cur} must be locked to false, got {v!r}"
                    _add_finding(
                        findings,
                        "review_and_safety_invariants",
                        "live_execution_enabled_violation",
                        "P0",
                        rel_posix,
                        msg,
                        evidence={"key_path": cur},
                    )
            else:
                _walk_structured_live_flags(v, rel_posix, findings, cur)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _walk_structured_live_flags(item, rel_posix, findings, f"{key_path}[{idx}]")
    elif isinstance(obj, str) and "LIVE_EXECUTION_ENABLED=" in obj:
        for tok in obj.split():
            if (
                "LIVE_EXECUTION_ENABLED=" in tok
                and tok.strip("\"'") != "LIVE_EXECUTION_ENABLED=false"
            ):
                msg = f"Non-false LIVE_EXECUTION_ENABLED value in {key_path or rel_posix}"
                _add_finding(
                    findings,
                    "review_and_safety_invariants",
                    "live_execution_enabled_violation",
                    "P0",
                    rel_posix,
                    msg,
                    evidence={"key_path": key_path},
                )


def _run_declarative_ast_grep_safety(
    repo_root: Path,
    findings: list[Finding],
) -> dict[str, Any]:
    """Delegate YAML/JSON/Bash LIVE_EXECUTION_ENABLED AST checks to upstream ``ast-grep``."""
    sg_cfg = repo_root / "sgconfig.yml"
    conv_rules = repo_root / "rules" / "sota_convergence_safety.yml"
    ag_bin = shutil.which("ast-grep")
    missing: list[str] = []
    if ag_bin is None:
        missing.append("ast-grep binary")
    if not sg_cfg.is_file():
        missing.append("sgconfig.yml")
    if not conv_rules.is_file():
        missing.append("rules/sota_convergence_safety.yml")
    chk, rules_rel = "review_and_safety_invariants", "rules/sota_convergence_safety.yml"

    def _err(code: str, detail: str, ev: Mapping[str, Any] | None = None) -> None:
        _add_finding(findings, chk, code, "P0", rules_rel, detail, evidence=ev)

    if missing or ag_bin is None:
        msg = (
            "Fail-closed: declarative ast-grep safety scan unavailable "
            f"(missing {', '.join(missing)})"
        )
        _err("ast_grep_safety_unavailable", msg, {"missing": missing})
        return {"ran": False, "hits": -1, "missing": missing}
    cmd = [
        ag_bin, "scan", "--config", str(sg_cfg), "--filter",
        "^(?:no-live-execution-enabled-|no-claude-|no-banned-wrapper-)",
        "--no-ignore", "hidden", "--threads", "4", "--json=compact", str(repo_root),
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode not in (0, 1) or (proc.returncode == 1 and not proc.stdout.strip()):
        _err(
            "ast_grep_safety_scan_error",
            f"Upstream ast-grep exited {proc.returncode}: {proc.stderr.strip()[:200]}",
        )
        return {"ran": True, "hits": -1}
    try:
        hits = json.loads(proc.stdout or "[]")
    except ValueError as exc:
        _err("ast_grep_safety_scan_error", f"Upstream ast-grep emitted invalid JSON: {exc}")
        return {"ran": True, "hits": -1}
    for hit in hits:
        raw_file = str(hit.get("file", ""))
        candidate = Path(raw_file)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        try:
            rel_p = candidate.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_p = Path(raw_file).as_posix()
        if _is_secret_path(rel_p):
            continue
        rule_id = str(hit.get("ruleId") or "")
        is_live = rule_id.startswith("no-live-execution-enabled-")
        code = "live_execution_enabled_violation" if is_live else "cli_native_safety_violation"
        line_no = int(hit.get("range", {}).get("start", {}).get("line", 0)) + 1
        msg = f"ast-grep rule {rule_id!r}: {hit.get('message', '')}"
        _add_finding(
            findings, chk, code, "P0", rel_p, msg, line=line_no, evidence={"rule_id": rule_id}
        )
    return {"ran": True, "hits": len(hits)}


def _check_review_and_safety_invariants(repo_root: Path) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    review_statuses: dict[str, str] = {}
    chk = "review_and_safety_invariants"

    def _emit(code: str, sev: str, path: str, detail: str) -> None:
        _add_finding(findings, chk, code, sev, path, detail)

    for rel in REQUIRED_REVIEW_FILES:
        rp = repo_root / rel
        if not rp.is_file():
            review_statuses[rel] = "missing"
            _emit("missing_review_md", "P1", rel, f"Missing required folder review contract: {rel}")
            continue
        ok, reason = _has_substantive_review_markdown(
            rp.read_text(encoding="utf-8", errors="replace")
        )
        review_statuses[rel] = "present" if ok else "invalid"
        if not ok:
            _emit("empty_review_md", "P1", rel, f"Invalid REVIEW.md ({rel}): {reason}")

    # Immutable risk.py SHA-256 (P0)
    risk_path = repo_root / RISK_PY_RELPATH
    risk_sha: str | None = None
    if not risk_path.is_file():
        _emit(
            "missing_risk_py",
            "P0",
            RISK_PY_RELPATH,
            "Missing immutable risk kernel src/tier0_sota/risk.py",
        )
    else:
        risk_sha = hashlib.sha256(risk_path.read_bytes()).hexdigest()
        if risk_sha != EXPECTED_RISK_PY_SHA256:
            _emit(
                "risk_py_sha256_mismatch",
                "P0",
                RISK_PY_RELPATH,
                f"risk.py SHA-256 mismatch: expected {EXPECTED_RISK_PY_SHA256}, got {risk_sha}",
            )

    # Required structured safety manifests (P0)
    manifests_verified = 0
    for rel in ("ARCHITECTURE_MANIFEST.json", "LIVE_E2E_STAGE_MANIFEST.json"):
        mp = repo_root / rel
        if not mp.exists():
            _emit("missing_safety_manifest", "P0", rel, f"Missing required safety manifest: {rel}")
            continue
        if not mp.is_file():
            _emit(
                "invalid_safety_manifest",
                "P0",
                rel,
                f"Safety manifest path is not a regular file: {rel}",
            )
            continue
        try:
            doc = _strict_json_loads(mp.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _emit("invalid_safety_manifest", "P0", rel, f"Failed strict JSON parse on {rel}: {exc}")
            continue
        manifests_verified += 1
        _walk_structured_live_flags(doc, rel, findings)
        _walk_decoded_json_policy(doc, rel, findings, allow_banned_wrappers=False)
        if rel == "ARCHITECTURE_MANIFEST.json" and isinstance(doc, Mapping):
            rk = doc.get("risk_kernel")
            if isinstance(rk, Mapping) and rk.get("sha256") != EXPECTED_RISK_PY_SHA256:
                _emit(
                    "manifest_risk_sha_mismatch",
                    "P0",
                    rel,
                    "ARCHITECTURE_MANIFEST.json risk_kernel.sha256 mismatch",
                )

    # Structured runtime config checks (JSON/YAML/TOML via native upstream parsers ONLY)
    for rel in _enumerate_repo_files(repo_root):
        if rel.startswith(("docker/", ".devcontainer/")) and _is_secret_path(rel):
            _emit(
                "secret_file_on_runtime_surface",
                "P0",
                rel,
                f"Secret filename present on runtime surface (not opened): {rel}",
            )
            continue
        if _is_secret_path(rel):
            continue
        fp = repo_root / rel
        if not fp.is_file():
            continue
        if rel in {".mcp.json", ".claude/settings.json"}:
            try:
                doc = _strict_json_loads(fp.read_text(encoding="utf-8"))
                _walk_structured_live_flags(doc, rel, findings)
                _walk_decoded_json_policy(doc, rel, findings, allow_banned_wrappers=False)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                _emit("invalid_mcp_config", "P0", rel, f"Strict JSON parse failure on {rel}: {exc}")
        elif (
            rel.lower().endswith(".json")
            and rel not in {"ARCHITECTURE_MANIFEST.json", "LIVE_E2E_STAGE_MANIFEST.json"}
            and not any(rel.startswith(p) for p in _JSON_POLICY_IGNORED_PREFIXES)
        ):
            try:
                doc = _strict_json_loads(fp.read_text(encoding="utf-8"))
                _walk_decoded_json_policy(
                    doc, rel, findings, allow_banned_wrappers=rel in _BANNED_WRAPPER_JSON_ALLOWLIST
                )
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                if rel != "LLM_HARNESS_MANIFEST.json":
                    _emit(
                        "invalid_runtime_config",
                        "P0",
                        rel,
                        f"Strict JSON parse failure on {rel}: {exc}",
                    )
        elif rel.startswith("docker/compose") and rel.endswith((".yml", ".yaml")):
            try:
                for doc in yaml.safe_load_all(fp.read_text(encoding="utf-8")):
                    _walk_structured_live_flags(doc, rel, findings)
            except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
                _emit(
                    "invalid_runtime_config",
                    "P0",
                    rel,
                    f"PyYAML parse/decode failure on {rel}: {type(exc).__name__}",
                )
        elif rel == "mise.toml":
            try:
                _walk_structured_live_flags(
                    tomllib.loads(fp.read_text(encoding="utf-8")), rel, findings
                )
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
                _emit(
                    "invalid_runtime_config",
                    "P0",
                    rel,
                    f"TOML parse failure on {rel}: {type(exc).__name__}",
                )

    ast_meta = _run_declarative_ast_grep_safety(repo_root, findings)
    return findings, {
        "review_file_statuses": review_statuses,
        "risk_py_sha256_actual": risk_sha,
        "safety_manifests_verified": manifests_verified,
        "ast_grep_safety_scan": ast_meta,
    }


# ── Orchestrator & CLI ────────────────────────────────────────────────────────


def run_convergence_gate(
    repo_root: Path,
    *,
    as_of_date: date,
    target_claude_version: str | None = None,
    report_only: bool = False,
) -> dict[str, Any]:
    resolved_root = repo_root.resolve()
    c_findings, c_meta = _check_expired_cooldown_overrides(resolved_root, as_of_date)
    o_findings, o_meta = _check_stale_otel_scope_pins(resolved_root, target_claude_version)
    l_findings, l_meta = _check_banned_legacy_model_ids(resolved_root)
    s_findings, s_meta = _check_review_and_safety_invariants(resolved_root)

    all_findings = [*c_findings, *o_findings, *l_findings, *s_findings]
    p0_count = sum(1 for f in all_findings if f.severity == "P0")
    enforced_rc = 2 if all_findings else 0
    actual_rc = 2 if p0_count > 0 else (0 if report_only else enforced_rc)

    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "repo_root": str(resolved_root),
        "project_name": c_meta.get("project_name"),
        "as_of_date": as_of_date.isoformat(),
        "report_only": report_only,
        "status": "clean" if not all_findings else "drift_detected",
        "drift_detected": bool(all_findings),
        "total_findings": len(all_findings),
        "p0_findings": p0_count,
        "enforced_exit_code": enforced_rc,
        "actual_exit_code": actual_rc,
        "configured_cli_versions": o_meta["configured_cli_versions"],
        "checks": {
            name: {"finding_count": len(fs), "metadata": m, "findings": [f.to_dict() for f in fs]}
            for name, fs, m in (
                ("expired_cooldown_overrides", c_findings, c_meta),
                ("stale_otel_scope_pins", o_findings, o_meta),
                ("banned_legacy_model_ids", l_findings, l_meta),
                ("review_and_safety_invariants", s_findings, s_meta),
            )
        },
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline SOTA Upstream & Telemetry Convergence Gate (thin upstream driver).",
        allow_abbrev=False,
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--as-of-date", type=str, default=datetime.now(UTC).date().isoformat())
    parser.add_argument("--target-claude-version", type=str, default=None)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--json", dest="as_json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        as_of = _parse_strict_date(args.as_of_date, field_name="--as-of-date")
    except ValueError as exc:
        parser.error(str(exc))
    if args.target_claude_version is not None and not _CLI_VERSION_RE.match(
        args.target_claude_version.strip()
    ):
        parser.error(f"--target-claude-version invalid: {args.target_claude_version!r}")

    receipt = run_convergence_gate(
        args.repo_root,
        as_of_date=as_of,
        target_claude_version=(
            args.target_claude_version.strip() if args.target_claude_version else None
        ),
        report_only=args.report_only,
    )
    if args.as_json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        print(
            f"[{receipt['status'].upper()}] total={receipt['total_findings']} "
            f"p0={receipt['p0_findings']} enforced={receipt['enforced_exit_code']} "
            f"actual={receipt['actual_exit_code']}"
        )
    return int(receipt["actual_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
