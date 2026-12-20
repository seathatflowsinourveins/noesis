"""Wave 63 Permanent Mechanical & Constitutional Zero-Self-Invention Provenance Gate.

Strictly offline, zero-network, deterministic, and fail-closed under both normal
Python execution and `python -O` (never relies on stripped `assert` statements
for gate enforcement).
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import os
import re
import shutil
import subprocess
import tomllib
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest
import yaml
from packaging.requirements import InvalidRequirement, Requirement

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

PROVENANCE_ROOTS: tuple[str, ...] = ("src/", "evals/", "scripts/", "pine/")
RUNTIME_PY_EXTRA_ROOTS: tuple[str, ...] = ("docker/", "ops/")
PROVENANCE_SUFFIXES: tuple[str, ...] = (".py", ".pine", ".sh", ".mjs", ".cjs")
ALLOWED_HOW_NON_RISK: frozenset[str] = frozenset({"install", "integrate", "build-on"})
ALLOWED_HOW_ALL: frozenset[str] = ALLOWED_HOW_NON_RISK | {"own-logic"}
OWN_LOGIC_ONLY_PATH = "src/tier0_sota/risk.py"
ADR_ID_RE = re.compile(r"^ADR-\d{4}$")

DEBT_REGISTER_HARD_CEILING = 6
FROZEN_DEBT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "evals/banked_api_sota/planner.py",
        "evals/jev_decision_engine.py",
        "evals/pr_review_eval_v2/ast_diff_context.py",
        "evals/pr_review_eval_v2/meter_and_grade.py",
        "scripts/orca_account_failover.py",
        "scripts/run_promptfoo_live.py",
    }
)
REQUIRED_DEBT_REPLACEMENT_TARGETS: frozenset[str] = frozenset(
    {
        "alibaba/open-code-review",
        "laude-institute/rev-engine",
        "inspect-ai",
        "promptfoo",
    }
)

# Canonical 9 rejected PR review frameworks from AI-Review-Evidence-2026-12-17.zip
# mapped to their normalized PyPI/distribution package tokens and repo slugs.
FIREWALLED_PR_REVIEW_FRAMEWORKS: dict[str, tuple[str, ...]] = {
    "The-PR-Agent/pr-agent": ("pr-agent", "qodo-merge"),
    "kodustech/kodus-ai": ("kodus-ai", "kodus"),
    "steph-dove/klaussy-agents": ("klaussy-agents", "klaussy", "klaussy-review"),
    "Agent-Field/pr-af": ("pr-af", "agentfield"),
    "seoes/proval": ("proval",),
    "block/review": ("block-review",),
    "the-open-engine/zeroshot": ("zeroshot",),
    "miracodeai/mira": ("mira-reviewer", "mira-ai", "mira"),
    "LegoX/LegoReview": ("legoreview", "lego-review"),
}

# Canonical normalized banned distributions enforced in upstream-map.toml, pyproject.toml, uv.lock.
REQUIRED_BANNED_DISTRIBUTIONS: frozenset[str] = frozenset(
    {
        "abides",
        "alphalens",
        "alphalens-reloaded",
        "backtesting",
        "backtrader",
        "bandit",
        "black",
        "ccxt",
        "clearml",
        "dash",
        "deepeval",
        "fingpt",
        "finrl",
        "flake8",
        "freqtrade",
        "gradio",
        "hummingbot",
        "ib-async",
        "isort",
        "jesse",
        "mkdocs",
        "mkdocs-material",
        "mlfinlab",
        "mypy",
        "neptune",
        "nicegui",
        "osv-scanner",
        "pandas-datareader",
        "pandas-ta",
        "pandas-ta-classic",
        "pre-commit",
        "prefect",
        "py-vollib",
        "pybroker",
        "pynecore",
        "pypfopt",
        "pyportfolioopt",
        "pyright",
        "quantstats",
        "rd-agent",
        "rdagent",
        "riskfolio",
        "riskfolio-lib",
        "sktime",
        "streamlit",
        "ta-lib",
        "talib",
        "tcapy",
        "tradingview-scraper",
        "tradingview-screener",
        "tradingview-ta",
        "tvdatafeed",
        "vectorbt",
        "vollib",
        "wandb",
        "yfinance",
        "zipline",
        "zipline-reloaded",
    }
)

FORBIDDEN_BROKER_AND_CDP_PORTS: frozenset[int] = frozenset({4001, 7496, 8796, 8798, 9223})
FORBIDDEN_LIVE_ALPACA_HOSTS: frozenset[str] = frozenset({"api.alpaca.markets"})
AUTHORIZED_HOST_NETWORK_CADDY_SERVICE: tuple[str, str] = ("docker/compose.sota.yml", "tearsheets")

_NETWORK_URL_SCHEMES: frozenset[str] = frozenset({"http", "https", "ws", "wss", "tcp"})
_NETWORK_URL_RE = re.compile(r"(?:https?|wss?|tcp)://[^\s'\"`,;\]})]+", re.IGNORECASE)
_SHELL_DEFAULT_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*:?-([^{}]*)\}")
_UNRESOLVED_SHELL_VAR_RE = re.compile(r"\$(?:\{[^{}]*\}|[A-Za-z_][A-Za-z0-9_]*)")
_LOOPBACK_BIND_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_IPV4_WILDCARD_HOST = "0.0.0.0"  # noqa: S104 - static policy target rejected as non-loopback
_IPV4_WILDCARD_HOSTS: frozenset[str] = frozenset({_IPV4_WILDCARD_HOST, "*"})
_BIND_FLAGS: frozenset[str] = frozenset(
    {
        "--host",
        "--bind",
        "--addr",
        "--address",
        "--listen",
        "--listen-http",
        "--listen-address",
        "--dev-addr",
        "--web.listen-address",
        "-H",
        "-b",
    }
)
_PORT_FLAGS: frozenset[str] = frozenset(
    {
        "--port",
        "-p",
        "--remote-debugging-port",
        "--cdp-port",
        "--listen-port",
        "--http-port",
        "--api-port",
    }
)
_COLON_PORT_RE = re.compile(r"(?<!:):(\d{2,5})(?=[/,\s]|$|\b)")
_WILDCARD_OR_HOST_PORT_RE = re.compile(
    r"^(0\.0\.0\.0|::|\[::\]|\*|\[::1\]|127\.0\.0\.1|localhost)(?::(\d{1,5}))?$",
    re.IGNORECASE,
)


def _require(condition: bool, message: str) -> None:
    """Fail-closed check that cannot be stripped by `python -O`."""
    if not condition:
        raise AssertionError(message)


def _normalize_pkg_name(raw: str) -> str:
    return re.sub(r"[-_.]+", "-", raw.strip().lower())


def _clean_git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _load_valid_adr_ids(repo_root: Path) -> set[str]:
    """Return strictly accepted ADR IDs under docs/adr/ (rejects proposed/superseded/rejected)."""
    adr_dir = repo_root / "docs" / "adr"
    if not adr_dir.is_dir():
        return set()
    accepted_ids: set[str] = set()
    for path in sorted(adr_dir.glob("ADR-*.md")):
        if not ADR_ID_RE.match(path.stem):
            continue
        raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if not raw.startswith("---\n"):
            continue
        end_idx = raw.find("\n---\n", 4)
        if end_idx < 0:
            continue
        meta = yaml.safe_load(raw[4:end_idx])
        if isinstance(meta, dict) and meta.get("status") == "accepted":
            accepted_ids.add(path.stem)
    return accepted_ids


_BOILERPLATE_INIT_TARGETS: frozenset[str] = frozenset({"__all__", "__version__"})
_STATIC_BUILTIN_GENERIC_NAMES: frozenset[str] = frozenset(
    {"list", "tuple", "dict", "set", "frozenset", "type"}
)
_STATIC_TYPING_GENERIC_NAMES: frozenset[str] = frozenset(
    {"Final", "Literal", "Optional", "Union", "Sequence", "Mapping", "ClassVar", "Annotated"}
)
_STATIC_COLLECTIONS_ABC_GENERIC_NAMES: frozenset[str] = frozenset({"Sequence", "Mapping"})
_STATIC_BUILTIN_LEAF_TYPE_NAMES: frozenset[str] = (
    frozenset({"str", "bytes", "int", "float", "bool", "object"}) | _STATIC_BUILTIN_GENERIC_NAMES
)
_STATIC_TYPING_LEAF_TYPE_NAMES: frozenset[str] = (
    frozenset({"Any", "LiteralString", "Never", "NoReturn"}) | _STATIC_TYPING_GENERIC_NAMES
)


@dataclass
class _AnnotationBindingEnv:
    """Import/rebinding table for validating static-only annotations in boilerplate __init__.py."""

    safe_modules: dict[str, str] = field(default_factory=dict)
    safe_symbols: dict[str, tuple[str, str]] = field(default_factory=dict)
    unsafe_names: set[str] = field(default_factory=set)
    collections_abc_via_collections: bool = False
    typing_star_imported: bool = False
    collections_abc_star_imported: bool = False
    has_unsafe_star_import: bool = False


def _collect_boilerplate_annotation_env(body: list[ast.stmt]) -> _AnnotationBindingEnv:
    """Record module/symbol imports across a module body, failing closed on any unsafe binding."""
    env = _AnnotationBindingEnv()
    for node in body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname if alias.asname else alias.name.split(".", 1)[0]
                if alias.name == "typing":
                    if bound not in env.unsafe_names:
                        env.safe_modules[bound] = "typing"
                        env.safe_symbols.pop(bound, None)
                elif alias.name == "collections.abc":
                    if alias.asname is None:
                        if "collections" not in env.unsafe_names:
                            env.collections_abc_via_collections = True
                    elif bound not in env.unsafe_names:
                        env.safe_modules[bound] = "collections.abc"
                        env.safe_symbols.pop(bound, None)
                elif alias.name == "collections" and alias.asname is None:
                    # Stdlib `import collections` neither exposes `collections.abc` on its own
                    # nor shadows `collections` with a user module.
                    continue
                else:
                    env.unsafe_names.add(bound)
                    env.safe_modules.pop(bound, None)
                    env.safe_symbols.pop(bound, None)
                    if bound == "collections":
                        env.collections_abc_via_collections = False
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == "typing":
                for alias in node.names:
                    if alias.name == "*":
                        env.typing_star_imported = True
                    else:
                        bound = alias.asname or alias.name
                        if bound not in env.unsafe_names:
                            env.safe_symbols[bound] = ("typing", alias.name)
                            env.safe_modules.pop(bound, None)
            elif node.level == 0 and node.module == "collections.abc":
                for alias in node.names:
                    if alias.name == "*":
                        env.collections_abc_star_imported = True
                    else:
                        bound = alias.asname or alias.name
                        if bound not in env.unsafe_names:
                            env.safe_symbols[bound] = ("collections.abc", alias.name)
                            env.safe_modules.pop(bound, None)
            elif node.level == 0 and node.module == "collections":
                for alias in node.names:
                    if alias.name == "*":
                        env.has_unsafe_star_import = True
                    elif alias.name == "abc":
                        bound = alias.asname or "abc"
                        if bound not in env.unsafe_names:
                            env.safe_modules[bound] = "collections.abc"
                            env.safe_symbols.pop(bound, None)
                    else:
                        bound = alias.asname or alias.name
                        env.unsafe_names.add(bound)
                        env.safe_modules.pop(bound, None)
                        env.safe_symbols.pop(bound, None)
            else:
                for alias in node.names:
                    if alias.name == "*":
                        env.has_unsafe_star_import = True
                    else:
                        bound = alias.asname or alias.name
                        env.unsafe_names.add(bound)
                        env.safe_modules.pop(bound, None)
                        env.safe_symbols.pop(bound, None)
                        if bound == "collections":
                            env.collections_abc_via_collections = False
    return env


def _is_static_literal_value(node: ast.expr) -> bool:
    """True iff `node` is an `ast.Constant` or a flat list/tuple of `ast.Constant` only."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(isinstance(elt, ast.Constant) for elt in node.elts)
    return False


def _is_allowed_annotation_name(
    name: str,
    env: _AnnotationBindingEnv,
    *,
    generic_only: bool,
) -> bool:
    """True iff bare `name` resolves cleanly to a whitelisted builtin/typing generic or type."""
    if env.has_unsafe_star_import or name in env.unsafe_names or name in env.safe_modules:
        return False
    if name in env.safe_symbols:
        mod, orig = env.safe_symbols[name]
        if mod == "typing":
            allowed = (
                _STATIC_TYPING_GENERIC_NAMES if generic_only else _STATIC_TYPING_LEAF_TYPE_NAMES
            )
            return orig in allowed
        if mod == "collections.abc":
            return orig in _STATIC_COLLECTIONS_ABC_GENERIC_NAMES
        return False
    if env.typing_star_imported:
        allowed_typing = (
            _STATIC_TYPING_GENERIC_NAMES if generic_only else _STATIC_TYPING_LEAF_TYPE_NAMES
        )
        if name in allowed_typing:
            return True
    if env.collections_abc_star_imported and name in _STATIC_COLLECTIONS_ABC_GENERIC_NAMES:
        return True
    allowed_builtins = (
        _STATIC_BUILTIN_GENERIC_NAMES if generic_only else _STATIC_BUILTIN_LEAF_TYPE_NAMES
    )
    return name in allowed_builtins


def _is_allowed_annotation_attr(
    node: ast.Attribute,
    env: _AnnotationBindingEnv,
    *,
    generic_only: bool,
) -> bool:
    """True iff dotted attribute resolves strictly to `typing.<X>` or `collections.abc.<X>`."""
    if env.has_unsafe_star_import:
        return False
    if isinstance(node.value, ast.Name):
        mod_alias = node.value.id
        if mod_alias in env.unsafe_names:
            return False
        mod_name = env.safe_modules.get(mod_alias)
        if mod_name == "typing":
            allowed = (
                _STATIC_TYPING_GENERIC_NAMES if generic_only else _STATIC_TYPING_LEAF_TYPE_NAMES
            )
            return node.attr in allowed
        if mod_name == "collections.abc":
            return node.attr in _STATIC_COLLECTIONS_ABC_GENERIC_NAMES
        return False
    if (
        isinstance(node.value, ast.Attribute)
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "collections"
        and node.value.attr == "abc"
    ):
        if "collections" in env.unsafe_names or not env.collections_abc_via_collections:
            return False
        return node.attr in _STATIC_COLLECTIONS_ABC_GENERIC_NAMES
    return False


def _is_static_annotation(
    node: ast.expr,
    env: _AnnotationBindingEnv,
    *,
    allow_collection: bool = False,
) -> bool:
    """True iff `node` is a strictly static builtin/typing annotation with no executable AST."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return _is_allowed_annotation_name(node.id, env, generic_only=False)
    if isinstance(node, ast.Attribute):
        return _is_allowed_annotation_attr(node, env, generic_only=False)
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name):
            base_ok = _is_allowed_annotation_name(node.value.id, env, generic_only=True)
        elif isinstance(node.value, ast.Attribute):
            base_ok = _is_allowed_annotation_attr(node.value, env, generic_only=True)
        else:
            base_ok = False
        return base_ok and _is_static_annotation(node.slice, env, allow_collection=True)
    if allow_collection and isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_static_annotation(elt, env, allow_collection=True) for elt in node.elts)
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, ast.BitOr):
            return False
        left_ok = (isinstance(node.left, ast.Constant) and node.left.value is None) or (
            not isinstance(node.left, ast.Constant) and _is_static_annotation(node.left, env)
        )
        right_ok = (isinstance(node.right, ast.Constant) and node.right.value is None) or (
            not isinstance(node.right, ast.Constant) and _is_static_annotation(node.right, env)
        )
        return left_ok and right_ok
    return False


def _is_boilerplate_init_py(path: Path) -> bool:
    """Return True iff __init__.py contains only docstring/import/__all__ boilerplate."""
    if not path.is_file():
        return False
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, OSError, UnicodeDecodeError):
        return False
    annotation_env = _collect_boilerplate_annotation_env(tree.body)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if isinstance(node, ast.Assign):
            targets_ok = all(
                isinstance(t, ast.Name) and t.id in _BOILERPLATE_INIT_TARGETS for t in node.targets
            )
            if targets_ok and _is_static_literal_value(node.value):
                continue
            return False
        if isinstance(node, ast.AnnAssign):
            target_ok = (
                isinstance(node.target, ast.Name) and node.target.id in _BOILERPLATE_INIT_TARGETS
            )
            if (
                target_ok
                and _is_static_annotation(node.annotation, annotation_env)
                and (node.value is None or _is_static_literal_value(node.value))
            ):
                continue
            return False
        return False
    return True


def discover_tracked_provenance_files(repo_root: Path) -> list[str]:
    """List tracked governed files under src/evals/scripts/pine plus runtime .py in docker/ops."""
    git_exe = shutil.which("git")
    _require(git_exe is not None, "git executable is required for provenance discovery")
    if git_exe is None:  # pragma: no cover - unreachable after _require
        raise AssertionError("git executable missing")

    proc = subprocess.run(
        [
            git_exe,
            "-c",
            f"safe.directory={repo_root.resolve().as_posix()}",
            "-C",
            str(repo_root),
            "ls-files",
            "--cached",
            "-z",
            "--",
            *PROVENANCE_ROOTS,
            *RUNTIME_PY_EXTRA_ROOTS,
        ],
        capture_output=True,
        text=False,
        check=False,
        env=_clean_git_env(),
    )
    stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
    _require(
        proc.returncode == 0,
        f"git ls-files failed (rc={proc.returncode}): {stderr_text}",
    )

    governed: list[str] = []
    # Raw NUL-delimited (`-z`) bytes avoid both git C-quoting and Python universal-newline
    # translation (`\r` -> `\n`), keeping non-ASCII and `\r` vs `\n` paths verbatim & distinct.
    for raw_rel in proc.stdout.split(b"\x00"):
        if not raw_rel:
            continue
        rel = raw_rel.decode("utf-8", errors="surrogateescape")
        rel_lower = rel.lower()
        if rel.startswith(PROVENANCE_ROOTS):
            if not rel_lower.endswith(PROVENANCE_SUFFIXES):
                continue
        elif rel.startswith(RUNTIME_PY_EXTRA_ROOTS):
            if not rel_lower.endswith(".py"):
                continue
        else:
            continue
        if Path(rel).name == "__init__.py" and _is_boilerplate_init_py(repo_root / rel):
            continue
        governed.append(rel)
    return sorted(set(governed))


def validate_provenance_coverage(
    tracked_files: list[str],
    upstream_doc: dict[str, Any],
    valid_adr_ids: set[str],
) -> list[str]:
    """Validate 100% file mapping and mandatory `how` / `upstream` / `adr` provenance fields."""
    errors: list[str] = []
    files_sec = upstream_doc.get("files")
    if not isinstance(files_sec, dict):
        return ["missing_files_table"]

    mapped_paths = set(files_sec.keys())
    for rel in tracked_files:
        if rel not in mapped_paths:
            errors.append(f"unmapped_tracked_file:{rel}")

    rules = upstream_doc.get("rules")
    if not isinstance(rules, dict) or rules.get("own_logic_allowlist") != [OWN_LOGIC_ONLY_PATH]:
        errors.append("invalid_own_logic_allowlist")
    if OWN_LOGIC_ONLY_PATH not in files_sec:
        errors.append(f"missing_risk_kernel_entry:{OWN_LOGIC_ONLY_PATH}")

    for rel, meta in sorted(files_sec.items()):
        if not isinstance(meta, dict):
            errors.append(f"invalid_file_entry_table:{rel}")
            continue
        how = meta.get("how")
        if not isinstance(how, str) or how not in ALLOWED_HOW_ALL:
            errors.append(f"invalid_how:{rel}:{how!r}")
        elif how == "own-logic" and rel != OWN_LOGIC_ONLY_PATH:
            errors.append(f"forbidden_own_logic:{rel}")
        elif rel == OWN_LOGIC_ONLY_PATH and how != "own-logic":
            errors.append(f"risk_kernel_must_be_own_logic:{rel}:{how!r}")

        upstream_val = meta.get("upstream")
        if not isinstance(upstream_val, str) or not upstream_val.strip():
            errors.append(f"missing_upstream:{rel}")

        adr_val = meta.get("adr")
        if not isinstance(adr_val, str) or not ADR_ID_RE.match(adr_val.strip()):
            errors.append(f"invalid_or_missing_adr:{rel}:{adr_val!r}")
        elif adr_val.strip() not in valid_adr_ids:
            errors.append(f"unknown_adr_reference:{rel}:{adr_val!r}")

    return errors


def _load_base_debt_register(repo_root: Path) -> dict[str, Any]:
    """Read [self_invention_debt_register] from origin/main or main; fail closed on failure."""
    git_exe = shutil.which("git")
    if git_exe is None:
        raise RuntimeError("base_debt_register_unavailable:git_executable_missing")
    safe_dir = f"safe.directory={repo_root.resolve().as_posix()}"
    env = _clean_git_env()
    failures: list[str] = []
    for ref_spec in ("origin/main:upstream-map.toml", "main:upstream-map.toml"):
        try:
            proc = subprocess.run(
                [git_exe, "-c", safe_dir, "-C", str(repo_root), "show", ref_spec],
                capture_output=True,
                text=True,
                check=False,
                env=env,
            )
        except OSError as exc:
            raise RuntimeError(f"base_debt_register_unavailable:git_exec_error:{exc}") from exc
        if proc.returncode != 0:
            err_detail = proc.stderr.strip() or f"rc={proc.returncode}"
            failures.append(f"{ref_spec}({err_detail})")
            continue
        if not proc.stdout.strip():
            raise RuntimeError(f"base_debt_register_unavailable:{ref_spec}(empty_file)")
        try:
            base_doc = tomllib.loads(proc.stdout)
        except tomllib.TOMLDecodeError as exc:
            raise RuntimeError(
                f"base_debt_register_unavailable:{ref_spec}(invalid_toml:{exc})"
            ) from exc
        reg = base_doc.get("self_invention_debt_register")
        if not isinstance(reg, dict):
            raise RuntimeError(
                f"base_debt_register_unavailable:{ref_spec}(missing_self_invention_debt_register)"
            )
        return reg
    raise RuntimeError(f"base_debt_register_unavailable:{'; '.join(failures)}")


def validate_self_invention_debt_register(
    upstream_doc: dict[str, Any],
    repo_root: Path,
    valid_adr_ids: set[str],
    *,
    base_debt_register: dict[str, Any] | None = None,
    require_base: bool = True,
) -> list[str]:
    """Enforce zero-slack ratchet cap, merge-base monotonicity, and zero new/unmapped runners."""
    errors: list[str] = []
    reg = upstream_doc.get("self_invention_debt_register")
    if not isinstance(reg, dict):
        return ["missing_self_invention_debt_register"]

    ratchet_cap = reg.get("ratchet_cap")
    if isinstance(ratchet_cap, bool) or not isinstance(ratchet_cap, int):
        errors.append(f"invalid_ratchet_cap_type:{ratchet_cap!r}")
        return errors
    if ratchet_cap < 0 or ratchet_cap > DEBT_REGISTER_HARD_CEILING:
        errors.append(f"ratchet_cap_exceeds_ceiling:{ratchet_cap}>{DEBT_REGISTER_HARD_CEILING}")

    if reg.get("policy") != "ratchet_only_delete_to_add":
        errors.append(f"invalid_debt_policy:{reg.get('policy')!r}")

    runners = reg.get("runners")
    if not isinstance(runners, list):
        errors.append("missing_debt_runners_list")
        return errors

    if len(runners) > ratchet_cap:
        errors.append(f"debt_register_exceeds_ratchet_cap:{len(runners)}>{ratchet_cap}")
    if len(runners) != ratchet_cap:
        errors.append(f"debt_register_slack_cap_must_ratchet_down:{len(runners)}!={ratchet_cap}")
    if len(runners) > DEBT_REGISTER_HARD_CEILING:
        errors.append(
            f"debt_register_exceeds_hard_ceiling:{len(runners)}>{DEBT_REGISTER_HARD_CEILING}"
        )

    files_sec = upstream_doc.get("files")
    mapped_files = set(files_sec.keys()) if isinstance(files_sec, dict) else set()

    seen_paths: set[str] = set()
    runner_targets: set[str] = set()
    raw_primary = reg.get("primary_upstream_replacement_targets")
    primary_targets = (
        {str(t).strip() for t in raw_primary if isinstance(t, str) and t.strip()}
        if isinstance(raw_primary, list)
        else set()
    )

    for idx, entry in enumerate(runners):
        if not isinstance(entry, dict):
            errors.append(f"invalid_debt_runner_entry:{idx}")
            continue
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel.strip():
            errors.append(f"missing_debt_runner_path:{idx}")
            continue
        if rel in seen_paths:
            errors.append(f"duplicate_debt_runner:{rel}")
            continue
        seen_paths.add(rel)

        if rel not in mapped_files:
            errors.append(f"debt_runner_unmapped_in_files:{rel}")
        elif isinstance(files_sec, dict):
            file_meta = files_sec.get(rel)
            if (
                not isinstance(file_meta, dict)
                or file_meta.get("disposition") != "frozen_self_invention_debt"
            ):
                errors.append(f"debt_runner_missing_files_disposition:{rel}")
        if rel not in FROZEN_DEBT_ALLOWLIST:
            errors.append(f"debt_register_admitted_new_runner:{rel}")
        if not (repo_root / rel).is_file():
            errors.append(f"debt_runner_missing_on_disk:{rel}")

        adr_val = entry.get("adr")
        if not isinstance(adr_val, str) or adr_val not in valid_adr_ids:
            errors.append(f"debt_runner_invalid_adr:{rel}:{adr_val!r}")
        if entry.get("status") != "frozen_delete_to_add":
            errors.append(f"debt_runner_invalid_status:{rel}:{entry.get('status')!r}")

        targets = entry.get("replacement_targets")
        if (
            not isinstance(targets, list)
            or not targets
            or not all(isinstance(t, str) and t.strip() for t in targets)
        ):
            errors.append(f"debt_runner_missing_replacement_targets:{rel}")
        else:
            runner_targets.update(t.strip() for t in targets)

        plan = entry.get("retirement_plan")
        if not isinstance(plan, str) or not plan.strip():
            errors.append(f"debt_runner_missing_retirement_plan:{rel}")

    if seen_paths != FROZEN_DEBT_ALLOWLIST:
        missing_from_reg = sorted(FROZEN_DEBT_ALLOWLIST - seen_paths)
        if missing_from_reg:
            errors.append(f"debt_allowlist_not_ratcheted_for_retired:{missing_from_reg}")

    if isinstance(files_sec, dict):
        files_debt_paths = {
            rel
            for rel, file_meta in files_sec.items()
            if isinstance(file_meta, dict)
            and file_meta.get("disposition") == "frozen_self_invention_debt"
        }
        unregistered_debt = files_debt_paths - seen_paths
        if unregistered_debt:
            errors.append(f"unregistered_frozen_debt_in_files:{sorted(unregistered_debt)}")

    retired_runners = reg.get("retired_runners")
    seen_retired: set[str] = set()
    if retired_runners is not None:
        if not isinstance(retired_runners, list):
            errors.append("invalid_retired_runners_list")
        else:
            for r_idx, r_entry in enumerate(retired_runners):
                if not isinstance(r_entry, dict):
                    errors.append(f"invalid_retired_runner_entry:{r_idx}")
                    continue
                r_rel = r_entry.get("path")
                if not isinstance(r_rel, str) or not r_rel.strip():
                    errors.append(f"missing_retired_runner_path:{r_idx}")
                    continue
                if r_rel in seen_retired:
                    errors.append(f"duplicate_retired_runner:{r_rel}")
                    continue
                seen_retired.add(r_rel)
                r_adr = r_entry.get("adr")
                if not isinstance(r_adr, str) or r_adr not in valid_adr_ids:
                    errors.append(f"retired_runner_invalid_adr:{r_rel}:{r_adr!r}")
                if r_entry.get("status") != "retired_deleted":
                    errors.append(
                        f"retired_runner_invalid_status:{r_rel}:{r_entry.get('status')!r}"
                    )
                r_loc = r_entry.get("retired_loc")
                if isinstance(r_loc, bool) or not isinstance(r_loc, int) or r_loc <= 0:
                    errors.append(f"retired_runner_invalid_loc:{r_rel}:{r_loc!r}")
                r_lane = r_entry.get("retired_from_lane")
                if not isinstance(r_lane, str) or not r_lane.strip():
                    errors.append(f"retired_runner_missing_lane:{r_rel}")
                if r_rel in seen_paths:
                    errors.append(f"retired_runner_still_in_active_runners:{r_rel}")
                if r_rel in mapped_files:
                    errors.append(f"retired_runner_still_mapped_in_files:{r_rel}")
                if (repo_root / r_rel).exists():
                    errors.append(f"retired_runner_resurrected_on_disk:{r_rel}")

    if base_debt_register is None:
        if require_base:
            errors.append("missing_base_debt_register")
    elif not isinstance(base_debt_register, dict):
        errors.append("invalid_base_debt_register")
    else:
        base_cap = base_debt_register.get("ratchet_cap")
        if isinstance(base_cap, bool) or not isinstance(base_cap, int):
            errors.append(f"invalid_base_debt_ratchet_cap:{base_cap!r}")
        elif ratchet_cap > base_cap:
            errors.append(f"debt_ratchet_cap_regressed_vs_base:{ratchet_cap}>{base_cap}")
        base_paths: set[str] = set()
        base_runners = base_debt_register.get("runners")
        if not isinstance(base_runners, list):
            errors.append("invalid_base_debt_runners")
        else:
            for base_idx, base_entry in enumerate(base_runners):
                if (
                    not isinstance(base_entry, dict)
                    or not isinstance(base_entry.get("path"), str)
                    or not base_entry["path"].strip()
                ):
                    errors.append(f"invalid_base_debt_runner_entry:{base_idx}")
                    continue
                base_paths.add(base_entry["path"])
            reintroduced = sorted(seen_paths - base_paths)
            if reintroduced:
                errors.append(f"debt_runner_reintroduced_vs_base:{reintroduced}")
        base_retired_raw = base_debt_register.get("retired_runners", [])
        if not isinstance(base_retired_raw, list):
            errors.append("invalid_base_debt_retired_runners")
        else:
            base_retired_paths: set[str] = set()
            for br_idx, br_entry in enumerate(base_retired_raw):
                if (
                    not isinstance(br_entry, dict)
                    or not isinstance(br_entry.get("path"), str)
                    or not br_entry["path"].strip()
                ):
                    errors.append(f"invalid_base_debt_retired_runner_entry:{br_idx}")
                    continue
                base_retired_paths.add(br_entry["path"])
            dropped_retired = sorted(base_retired_paths - seen_retired)
            if dropped_retired:
                errors.append(f"retired_runner_history_dropped:{dropped_retired}")
            if isinstance(base_runners, list):
                newly_retired = seen_retired - base_retired_paths
                removed_active = base_paths - seen_paths
                fictitious_retired = sorted(newly_retired - removed_active)
                if fictitious_retired:
                    errors.append(f"retired_runner_not_in_base_active:{fictitious_retired}")
                unrecorded_removed = sorted(removed_active - newly_retired)
                if unrecorded_removed:
                    errors.append(
                        f"removed_active_runner_missing_retirement_record:{unrecorded_removed}"
                    )

    if runners:
        missing_primary = sorted(REQUIRED_DEBT_REPLACEMENT_TARGETS - primary_targets)
        if missing_primary:
            errors.append(f"missing_primary_replacement_targets:{missing_primary}")
        missing_runner_targets = sorted(REQUIRED_DEBT_REPLACEMENT_TARGETS - runner_targets)
        if missing_runner_targets:
            errors.append(f"missing_runner_replacement_targets:{missing_runner_targets}")

    return errors


def _extract_pyproject_dependency_tokens(
    pyproject_doc: dict[str, Any],
) -> tuple[set[str], list[str]]:
    """Extract normalized dependency package names and raw spec/source strings from pyproject."""
    pkg_names: set[str] = set()
    raw_specs: list[str] = []

    def _collect_req_list(items: object) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, str):
                continue
            raw_specs.append(item.lower())
            try:
                req = Requirement(item)
                pkg_names.add(_normalize_pkg_name(req.name))
                if req.url:
                    raw_specs.append(req.url.lower())
            except Exception:
                token = re.split(r"[\s@\[<>=!~;,]", item.strip(), maxsplit=1)[0]
                if token:
                    pkg_names.add(_normalize_pkg_name(token))

    build_system = pyproject_doc.get("build-system")
    if isinstance(build_system, dict):
        _collect_req_list(build_system.get("requires"))
        build_backend = build_system.get("build-backend")
        if isinstance(build_backend, str) and build_backend.strip():
            raw_specs.append(build_backend.lower())
            backend_root = build_backend.split(":", 1)[0].split(".", 1)[0].strip()
            if backend_root:
                pkg_names.add(_normalize_pkg_name(backend_root))

    project = pyproject_doc.get("project", {})
    if isinstance(project, dict):
        _collect_req_list(project.get("dependencies"))
        opt = project.get("optional-dependencies", {})
        if isinstance(opt, dict):
            for group_reqs in opt.values():
                _collect_req_list(group_reqs)

    dep_groups = pyproject_doc.get("dependency-groups", {})
    if isinstance(dep_groups, dict):
        for group_reqs in dep_groups.values():
            _collect_req_list(group_reqs)

    tool_sec = pyproject_doc.get("tool")
    uv_cfg = tool_sec.get("uv") if isinstance(tool_sec, dict) else None
    if isinstance(uv_cfg, dict):
        uv_sources = uv_cfg.get("sources")
        if isinstance(uv_sources, dict):
            for pkg_key, src_spec in uv_sources.items():
                pkg_names.add(_normalize_pkg_name(str(pkg_key)))
                raw_specs.append(str(src_spec).lower())
        for uv_req_key in (
            "dev-dependencies",
            "constraint-dependencies",
            "override-dependencies",
        ):
            _collect_req_list(uv_cfg.get(uv_req_key))

    return pkg_names, raw_specs


def _collect_workflow_run_scripts(node: Any, out: list[str]) -> None:
    """Recursively collect all GitHub Actions `run:` script strings from parsed workflow YAML."""
    if isinstance(node, dict):
        for key, val in node.items():
            if isinstance(key, str) and key.lower() == "run" and isinstance(val, str):
                out.append(val)
            else:
                _collect_workflow_run_scripts(val, out)
    elif isinstance(node, list):
        for item in node:
            _collect_workflow_run_scripts(item, out)


_SHELL_WORD_DELIMITERS: frozenset[str] = frozenset(" \t\r\n;|&()<>`")


def _tokenize_shell_words(script: str) -> list[str]:
    """Tokenize a POSIX shell script into words, stripping `#` comments ONLY outside quotes.

    Preserves quoted `#` inside single quotes (`'...'`, where backslashes are literal),
    ANSI-C quotes (`$'...'`), and double quotes (`"..."`, including backslash escapes and
    nested `$(...)` command substitutions), as well as escaped `\\#`, mid-word `#`, and
    line continuations outside single quotes and comments.
    """
    words: list[str] = []
    current: list[str] = []
    has_word = False
    quote: str | None = None
    cmdsub_stack: list[tuple[str | None, int]] = []

    def _flush() -> None:
        nonlocal has_word
        if has_word:
            if current:
                words.append("".join(current))
                current.clear()
            has_word = False

    i = 0
    n = len(script)
    while i < n:
        ch = script[i]

        if quote == "'":
            if ch == "'":
                quote = None
            else:
                current.append(ch)
            i += 1
            continue

        if quote == "$'":
            if ch == "'":
                quote = None
                i += 1
                continue
            if ch == "\\" and i + 1 < n:
                current.append(script[i + 1])
                i += 2
                continue
            current.append(ch)
            i += 1
            continue

        if quote == '"':
            if ch == '"':
                quote = None
                i += 1
                continue
            if ch == "\\":
                if i + 1 < n and script[i + 1] == "\n":
                    i += 2
                    continue
                if i + 2 < n and script[i + 1] == "\r" and script[i + 2] == "\n":
                    i += 3
                    continue
                if i + 1 < n and script[i + 1] in ('"', "\\", "$", "`"):
                    current.append(script[i + 1])
                    i += 2
                    continue
                current.append(ch)
                i += 1
                continue
            if ch == "$" and i + 1 < n and script[i + 1] == "(":
                _flush()
                cmdsub_stack.append((quote, 1))
                quote = None
                i += 2
                continue
            current.append(ch)
            i += 1
            continue

        if ch == "\\":
            if i + 1 < n and script[i + 1] == "\n":
                i += 2
                continue
            if i + 2 < n and script[i + 1] == "\r" and script[i + 2] == "\n":
                i += 3
                continue
            if i + 1 < n:
                current.append(script[i + 1])
                has_word = True
                i += 2
                continue
            current.append(ch)
            has_word = True
            i += 1
            continue

        if ch == "#" and not has_word:
            i += 1
            while i < n and script[i] != "\n":
                i += 1
            continue

        if ch == "$" and i + 1 < n and script[i + 1] == "'":
            quote = "$'"
            has_word = True
            i += 2
            continue

        if ch == "$" and i + 1 < n and script[i + 1] == "(":
            _flush()
            cmdsub_stack.append((None, 1))
            i += 2
            continue

        if ch == "'":
            quote = "'"
            has_word = True
            i += 1
            continue

        if ch == '"':
            quote = '"'
            has_word = True
            i += 1
            continue

        if cmdsub_stack:
            if ch == "(":
                _flush()
                saved_q, depth = cmdsub_stack[-1]
                cmdsub_stack[-1] = (saved_q, depth + 1)
                i += 1
                continue
            if ch == ")":
                _flush()
                saved_q, depth = cmdsub_stack[-1]
                if depth <= 1:
                    cmdsub_stack.pop()
                    quote = saved_q
                    has_word = True
                else:
                    cmdsub_stack[-1] = (saved_q, depth - 1)
                i += 1
                continue

        if ch in _SHELL_WORD_DELIMITERS:
            _flush()
            i += 1
            continue

        current.append(ch)
        has_word = True
        i += 1

    _flush()
    return words


def _extract_workflow_run_tokens(script: str) -> set[str]:
    """Extract normalized package/CLI tokens referenced inside a workflow `run:` script."""
    tokens: set[str] = set()
    shell_words = _tokenize_shell_words(script)

    def _add_candidate(raw: str) -> None:
        cand = raw.strip()
        if not cand or cand.startswith("-"):
            return
        if cand.startswith("@") and "/" in cand:
            cand = cand.split("/", 1)[1]
        cand = cand.strip(",:")
        if not cand:
            return
        with contextlib.suppress(InvalidRequirement):
            req = Requirement(cand)
            tokens.add(_normalize_pkg_name(req.name))
        head = re.split(r"[@\[<>=!~;,:#]", cand, maxsplit=1)[0].strip()
        if head:
            tokens.add(_normalize_pkg_name(head))
            if "/" in head:
                tail = head.rsplit("/", 1)[-1]
                if tail:
                    tokens.add(_normalize_pkg_name(tail))
                    if "." in tail:
                        tokens.add(_normalize_pkg_name(tail.split(".", 1)[0]))
            elif "." in head:
                tokens.add(_normalize_pkg_name(head.split(".", 1)[0]))

    def _add_word_and_parts(raw: str) -> None:
        _add_candidate(raw)
        if "," in raw:
            for item in raw.split(","):
                _add_candidate(item)

    def _scan_word(word: str) -> None:
        if not word:
            return
        _add_word_and_parts(word)
        if "=" in word:
            _add_word_and_parts(word.split("=", 1)[1])
            _add_word_and_parts(word.rsplit("=", 1)[-1])
        if "#egg=" in word.lower():
            egg_part = re.split(r"#egg=", word, maxsplit=1, flags=re.IGNORECASE)[1]
            _add_word_and_parts(egg_part.split("&", 1)[0])

    for word in shell_words:
        _scan_word(word)
        for subword in re.split(r"[\s;|&()<>`\"']+", word):
            if subword and subword != word:
                _scan_word(subword)
        if any(ch in word for ch in ("'", '"', "\\")):
            for nested_word in _tokenize_shell_words(word):
                if nested_word and nested_word != word:
                    _scan_word(nested_word)
    return tokens


def _extract_uv_lock_tokens(uv_lock_doc: dict[str, Any]) -> tuple[set[str], list[str]]:
    """Extract normalized package names and source URLs from uv.lock."""
    pkg_names: set[str] = set()
    raw_sources: list[str] = []
    packages = uv_lock_doc.get("package", [])
    if isinstance(packages, list):
        for pkg in packages:
            if not isinstance(pkg, dict):
                continue
            name = pkg.get("name")
            if isinstance(name, str) and name.strip():
                pkg_names.add(_normalize_pkg_name(name))
            src = pkg.get("source")
            if isinstance(src, dict):
                for val in src.values():
                    if isinstance(val, str):
                        raw_sources.append(val.lower())
    return pkg_names, raw_sources


def validate_pr_review_ecosystem_firewall(
    upstream_doc: dict[str, Any],
    pyproject_text: str,
    uv_lock_text: str,
    *,
    workflow_texts: dict[str, str] | None = None,
) -> list[str]:
    """Verify all 9 rejected PR review frameworks are firewalled and absent from lockfiles."""
    errors: list[str] = []
    rules = upstream_doc.get("rules")
    if not isinstance(rules, dict):
        return ["missing_rules_table"]

    firewall = rules.get("pr_review_ecosystem_firewall")
    if not isinstance(firewall, list):
        return ["missing_pr_review_ecosystem_firewall"]

    declared_repos: dict[str, dict[str, Any]] = {}
    for entry in firewall:
        if not isinstance(entry, dict):
            errors.append("invalid_firewall_entry")
            continue
        repo = entry.get("repo")
        if isinstance(repo, str) and repo.strip():
            declared_repos[repo] = entry
            if not isinstance(entry.get("license"), str) or not entry["license"].strip():
                errors.append(f"firewall_missing_license:{repo}")
            if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
                errors.append(f"firewall_missing_reason:{repo}")

    missing_fw = sorted(set(FIREWALLED_PR_REVIEW_FRAMEWORKS.keys()) - set(declared_repos.keys()))
    if missing_fw:
        errors.append(f"missing_pr_review_firewall_entries:{missing_fw}")

    pyproject_doc = tomllib.loads(pyproject_text)
    uv_lock_doc = tomllib.loads(uv_lock_text)
    py_pkgs, py_specs = _extract_pyproject_dependency_tokens(pyproject_doc)
    lock_pkgs, lock_sources = _extract_uv_lock_tokens(uv_lock_doc)
    py_text_lower = pyproject_text.lower()
    lock_text_lower = uv_lock_text.lower()

    firewall_targets: dict[str, set[str]] = {
        repo_slug: {_normalize_pkg_name(tok) for tok in pkg_tokens}
        for repo_slug, pkg_tokens in FIREWALLED_PR_REVIEW_FRAMEWORKS.items()
    }
    for repo_slug, entry in declared_repos.items():
        tokens = firewall_targets.setdefault(repo_slug, set())
        raw_pkgs = entry.get("packages")
        if isinstance(raw_pkgs, list):
            for pkg in raw_pkgs:
                if isinstance(pkg, str) and pkg.strip():
                    tokens.add(_normalize_pkg_name(pkg))
        if repo_slug not in FIREWALLED_PR_REVIEW_FRAMEWORKS:
            repo_tail = repo_slug.rsplit("/", 1)[-1].strip()
            if repo_tail:
                tokens.add(_normalize_pkg_name(repo_tail))

    parsed_workflows: dict[str, tuple[str, set[str]]] = {}
    if workflow_texts:
        for wf_name, wf_body in sorted(workflow_texts.items()):
            wf_run_tokens: set[str] = set()
            try:
                wf_docs = list(yaml.safe_load_all(wf_body))
            except yaml.YAMLError:
                errors.append(f"invalid_workflow_yaml:{wf_name}")
                wf_run_tokens.update(_extract_workflow_run_tokens(wf_body))
            else:
                run_scripts: list[str] = []
                for wf_doc in wf_docs:
                    _collect_workflow_run_scripts(wf_doc, run_scripts)
                for script in run_scripts:
                    wf_run_tokens.update(_extract_workflow_run_tokens(script))
            parsed_workflows[wf_name] = (wf_body.lower(), wf_run_tokens)

    for repo_slug, norm_tokens in sorted(firewall_targets.items()):
        slug_lower = repo_slug.lower()
        if (
            slug_lower in py_text_lower
            or any(slug_lower in spec for spec in py_specs)
            or bool(norm_tokens & py_pkgs)
        ):
            errors.append(f"firewalled_pr_review_framework_in_pyproject:{repo_slug}")
        if (
            slug_lower in lock_text_lower
            or any(slug_lower in src for src in lock_sources)
            or bool(norm_tokens & lock_pkgs)
        ):
            errors.append(f"firewalled_pr_review_framework_in_uv_lock:{repo_slug}")
        for wf_name, (wf_body_lower, wf_run_tokens) in sorted(parsed_workflows.items()):
            if slug_lower in wf_body_lower or bool(norm_tokens & wf_run_tokens):
                errors.append(f"firewalled_pr_review_framework_in_workflow:{wf_name}:{repo_slug}")

    return errors


def validate_banned_distribution_firewall(
    upstream_doc: dict[str, Any],
    pyproject_text: str,
    uv_lock_text: str,
) -> list[str]:
    """Verify upstream-map.toml banned-dist parity and zero banned dists in pyproject/uv.lock."""
    errors: list[str] = []
    rules = upstream_doc.get("rules")
    if not isinstance(rules, dict):
        return ["missing_rules_table"]

    raw_pkgs = rules.get("banned_packages")
    raw_libs = rules.get("banned_libraries", [])
    if not isinstance(raw_pkgs, list) or not isinstance(raw_libs, list):
        return ["invalid_banned_distribution_lists"]

    seen_pkgs: set[str] = set()
    dup_pkgs: set[str] = set()
    for item in raw_pkgs:
        if not isinstance(item, str) or not item.strip():
            errors.append(f"invalid_banned_package_entry:{item!r}")
            continue
        norm = _normalize_pkg_name(item)
        if norm in seen_pkgs:
            dup_pkgs.add(norm)
        seen_pkgs.add(norm)
    if dup_pkgs:
        errors.append(f"duplicate_banned_packages:{sorted(dup_pkgs)}")

    declared_banned = set(seen_pkgs)
    for item in raw_libs:
        if isinstance(item, str) and item.strip():
            declared_banned.add(_normalize_pkg_name(item))

    missing = sorted(REQUIRED_BANNED_DISTRIBUTIONS - declared_banned)
    if missing:
        errors.append(f"missing_banned_distributions:{missing}")

    py_pkgs, _ = _extract_pyproject_dependency_tokens(tomllib.loads(pyproject_text))
    lock_pkgs, _ = _extract_uv_lock_tokens(tomllib.loads(uv_lock_text))
    for pkg in sorted(declared_banned & py_pkgs):
        errors.append(f"banned_distribution_in_pyproject:{pkg}")
    for pkg in sorted(declared_banned & lock_pkgs):
        errors.append(f"banned_distribution_in_uv_lock:{pkg}")
    return errors


def _normalize_authority_host(raw_host: str) -> tuple[str | None, str | None]:
    """Normalize a hostname via unquote + NFKC + IDNA ASCII; return (host, error)."""
    cand = unquote(raw_host).strip()
    if not cand:
        return None, None
    if cand.startswith("[") and cand.endswith("]"):
        cand = cand[1:-1]
    cand = unicodedata.normalize("NFKC", cand)
    cand = cand.replace("\u3002", ".").replace("\uff0e", ".").replace("\uff61", ".")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cand):
        return None, "ambiguous_url_authority_whitespace"
    if ":" in cand:
        return cand.lower().rstrip("."), None
    stripped = cand.rstrip(".")
    if not stripped:
        return None, "empty_url_authority_host"
    try:
        ascii_host = stripped.encode("idna").decode("ascii").rstrip(".").lower()
    except UnicodeError:
        return None, "invalid_idna_url_authority"
    return ascii_host, None


def validate_alpaca_url_authority(
    raw_url: str,
    *,
    forbidden_hosts: frozenset[str] = FORBIDDEN_LIVE_ALPACA_HOSTS,
) -> str | None:
    """Strictly parse URL authority and reject live Alpaca hosts or parser-confusion tricks."""
    if not isinstance(raw_url, str):
        return None
    stripped = raw_url.strip()
    if "://" not in stripped:
        return None
    scheme, remainder = stripped.split("://", 1)
    if scheme.lower() not in _NETWORK_URL_SCHEMES:
        return None

    auth_end = len(remainder)
    for sep in ("/", "?", "#"):
        idx = remainder.find(sep)
        if idx != -1 and idx < auth_end:
            auth_end = idx
    raw_authority = remainder[:auth_end]
    if not raw_authority:
        return None

    decoded_authority = unquote(raw_authority)
    for auth_view in (raw_authority, decoded_authority):
        if any(
            ch.isspace() or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
            for ch in auth_view
        ):
            return "ambiguous_url_authority_whitespace"
        if "\\" in auth_view:
            return "ambiguous_url_authority_backslash"
    if decoded_authority.count("@") > 1 or ("@" in decoded_authority and "@" not in raw_authority):
        return "ambiguous_url_authority_multi_at"

    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return "malformed_url_authority"

    norm_forbidden: set[str] = set()
    for fh in forbidden_hosts:
        fh_norm, fh_err = _normalize_authority_host(fh)
        if fh_err is None and fh_norm:
            norm_forbidden.add(fh_norm)

    candidates: list[str] = []
    if parsed.hostname:
        candidates.append(parsed.hostname)
    for segment in raw_authority.split("@"):
        host_part = segment
        if host_part.startswith("["):
            bracket_end = host_part.find("]")
            if bracket_end != -1:
                host_part = host_part[: bracket_end + 1]
        elif ":" in host_part:
            host_part = host_part.rsplit(":", 1)[0]
        if host_part:
            candidates.append(host_part)

    for cand in candidates:
        norm_host, err = _normalize_authority_host(cand)
        if err is not None:
            return err
        if norm_host and norm_host in norm_forbidden:
            return f"forbidden_live_alpaca_host:{norm_host}"
    return None


def _resolve_shell_defaults(text: str) -> str:
    """Resolve ${VAR:-default} and ${VAR-default} expressions iteratively to their defaults."""
    cur = text
    for _ in range(16):
        nxt = _SHELL_DEFAULT_RE.sub(r"\1", cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


class _ComposeSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader subclass supporting Compose !override / !reset tags safely."""


def _construct_compose_tag(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.ScalarNode):
        return loader.construct_scalar(node)
    return None


_ComposeSafeLoader.add_constructor("!override", _construct_compose_tag)
_ComposeSafeLoader.add_constructor("!reset", _construct_compose_tag)


def _iter_yaml_strings(node: Any) -> list[str]:
    out: list[str] = []
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, list):
        for item in node:
            out.extend(_iter_yaml_strings(item))
    elif isinstance(node, dict):
        for val in node.values():
            out.extend(_iter_yaml_strings(val))
    return out


def _expand_port_spec(raw: Any) -> list[int | str]:
    """Expand a port number or range (e.g. '4000-4002'), failing closed on unresolved values."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        return [raw]
    text = _resolve_shell_defaults(str(raw or "")).strip()
    if not text:
        return ["<empty-port>"]
    if _UNRESOLVED_SHELL_VAR_RE.search(text):
        return [f"<unresolved-port:{text}>"]
    if text.isdigit():
        return [int(text)]
    rng = re.fullmatch(r"(\d+)-(\d+)", text)
    if rng:
        lo, hi = int(rng.group(1)), int(rng.group(2))
        if 0 <= lo <= hi and (hi - lo) <= 1024:
            return list(range(lo, hi + 1))
    return [f"<invalid-port:{text}>"]


def _parse_compose_port_entry(entry: Any) -> tuple[str, list[int | str], list[int | str]]:
    """Return (host_ip, published_ports, target_ports) for a Compose ports entry."""
    if isinstance(entry, dict):
        raw_host = entry.get("host_ip")
        host_ip = _resolve_shell_defaults(str(raw_host or "")).strip()
        pub_ports = _expand_port_spec(entry.get("published")) if "published" in entry else []
        tgt_ports = _expand_port_spec(entry.get("target")) if "target" in entry else []
        return host_ip, pub_ports, tgt_ports

    spec = _resolve_shell_defaults(str(entry or "")).strip()
    spec = spec.split("/", 1)[0].strip()
    if spec.startswith("["):
        bracket_end = spec.find("]")
        if bracket_end != -1 and bracket_end + 1 < len(spec) and spec[bracket_end + 1] == ":":
            host_ip = spec[: bracket_end + 1]
            rest = spec[bracket_end + 2 :]
            if ":" in rest:
                pub_raw, tgt_raw = rest.rsplit(":", 1)
                return host_ip, _expand_port_spec(pub_raw), _expand_port_spec(tgt_raw)
            return host_ip, _expand_port_spec(rest), []
    parts = spec.rsplit(":", 2)
    if len(parts) == 3:
        return parts[0].strip(), _expand_port_spec(parts[1]), _expand_port_spec(parts[2])
    if len(parts) == 2:
        return "", _expand_port_spec(parts[0]), _expand_port_spec(parts[1])
    return "", _expand_port_spec(spec), []


def _split_bind_host_port(value: str) -> tuple[str, int | None]:
    """Split a CLI bind target (host, host:port, [ipv6]:port, :port) into (host, port)."""
    val = _resolve_shell_defaults(value).strip()
    if not val:
        return "", None
    if val.startswith("["):
        end = val.find("]")
        if end != -1:
            host = val[: end + 1]
            rest = val[end + 1 :]
            if rest.startswith(":") and rest[1:].isdigit():
                return host, int(rest[1:])
            return host, None
    if val.startswith(":") and val[1:].isdigit():
        return _IPV4_WILDCARD_HOST, int(val[1:])
    if val.count(":") == 1:
        h, p = val.split(":", 1)
        if p.isdigit():
            return h.strip() or _IPV4_WILDCARD_HOST, int(p)
    return val, None


def _flatten_command_tokens(raw_cmd: Any) -> list[str]:
    """Flatten Compose list/str command or systemd ExecStart into tokens (incl. sh -c bodies)."""
    if isinstance(raw_cmd, str):
        base_tokens = _tokenize_shell_words(raw_cmd)
    elif isinstance(raw_cmd, list):
        base_tokens = [str(item) for item in raw_cmd]
    else:
        return []

    expanded: list[str] = []
    shell_names = {"sh", "bash", "dash", "zsh"}
    idx = 0
    while idx < len(base_tokens):
        tok = base_tokens[idx]
        expanded.append(tok)
        is_shell_c = (
            tok.startswith("-")
            and not tok.startswith("--")
            and "c" in tok[1:]
            and all(ch in "abefhklmnuvxco" for ch in tok[1:])
        )
        preceded_by_shell = any(
            Path(base_tokens[j]).name in shell_names for j in range(max(0, idx - 4), idx)
        )
        if is_shell_c and preceded_by_shell and idx + 1 < len(base_tokens):
            expanded.extend(_tokenize_shell_words(base_tokens[idx + 1]))
        idx += 1
    return expanded


def _inspect_command_network_tokens(
    tokens: list[str],
    *,
    scope: str,
    allow_bridge_ipv4_wildcard: bool,
    forbidden_ports: frozenset[int],
) -> list[str]:
    """Inspect CLI tokens for non-loopback bind flags and forbidden broker/CDP ports."""
    errors: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = _resolve_shell_defaults(tokens[idx]).strip()
        flag_name: str | None = None
        flag_val: str | None = None
        if "=" in tok and tok.startswith("-"):
            cand_flag, cand_val = tok.split("=", 1)
            if cand_flag in _BIND_FLAGS or cand_flag in _PORT_FLAGS:
                flag_name, flag_val = cand_flag, cand_val
        elif (tok in _BIND_FLAGS or tok in _PORT_FLAGS or tok == "-h") and idx + 1 < len(tokens):
            next_val = _resolve_shell_defaults(tokens[idx + 1]).strip()
            if tok != "-h" or _WILDCARD_OR_HOST_PORT_RE.match(next_val):
                flag_name, flag_val = tok, next_val
                idx += 1

        if flag_name is not None and flag_val is not None:
            if flag_name in _BIND_FLAGS or flag_name == "-h":
                host, port = _split_bind_host_port(flag_val)
                host_l = host.lower()
                if port is not None and port in forbidden_ports:
                    errors.append(f"forbidden_command_port:{scope}:{flag_name}={flag_val}")
                if host_l in _IPV4_WILDCARD_HOSTS:
                    if not allow_bridge_ipv4_wildcard:
                        errors.append(f"non_loopback_command_bind:{scope}:{flag_name}={flag_val}")
                elif host_l not in _LOOPBACK_BIND_HOSTS:
                    errors.append(f"non_loopback_command_bind:{scope}:{flag_name}={flag_val}")
            elif flag_name in _PORT_FLAGS and (
                (flag_val.isdigit() and int(flag_val) in forbidden_ports)
                or (
                    ":" in flag_val
                    and any(
                        int(m.group(1)) in forbidden_ports
                        for m in _COLON_PORT_RE.finditer(flag_val)
                    )
                )
            ):
                errors.append(f"forbidden_command_port:{scope}:{flag_name}={flag_val}")
            idx += 1
            continue

        direct_match = _WILDCARD_OR_HOST_PORT_RE.match(tok)
        if direct_match:
            host_l = direct_match.group(1).lower()
            port_s = direct_match.group(2)
            if port_s and int(port_s) in forbidden_ports:
                errors.append(f"forbidden_command_port:{scope}:{tok}")
            if host_l in _IPV4_WILDCARD_HOSTS:
                if not allow_bridge_ipv4_wildcard:
                    errors.append(f"non_loopback_command_bind:{scope}:{tok}")
            elif host_l in {"::", "[::]"}:
                errors.append(f"non_loopback_command_bind:{scope}:{tok}")
            idx += 1
            continue

        if tok.isdigit() and int(tok) in forbidden_ports:
            errors.append(f"forbidden_command_port:{scope}:{tok}")
        else:
            for port_match in _COLON_PORT_RE.finditer(tok):
                port_num = int(port_match.group(1))
                if port_num in forbidden_ports:
                    errors.append(f"forbidden_command_port:{scope}:{tok}")
        idx += 1
    return errors


def _verify_caddyfile_loopback_only(
    repo_root: Path,
    svc_cfg: dict[str, Any],
    forbidden_ports: frozenset[int],
) -> list[str]:
    """Verify the authorized tearsheets host-network Caddy service binds strictly 127.0.0.1."""
    errors: list[str] = []
    vols = [str(v) for v in (svc_cfg.get("volumes") or [])]
    if not any("./Caddyfile:/etc/caddy/Caddyfile" in v for v in vols):
        errors.append("tearsheets_missing_caddyfile_mount")
    caddy_path = repo_root / "docker" / "Caddyfile"
    if not caddy_path.is_file():
        return [*errors, "tearsheets_missing_caddyfile"]
    raw_lines = [
        ln.split("#", 1)[0].strip()
        for ln in caddy_path.read_text(encoding="utf-8").splitlines()
        if ln.split("#", 1)[0].strip()
    ]
    depth = 0
    in_site_block = False
    site_header = ""
    site_has_loopback_bind = False
    site_count = 0
    for line in raw_lines:
        if depth == 0:
            if line == "{":
                depth = 1
                in_site_block = False
            elif line.endswith("{"):
                depth = 1
                in_site_block = True
                site_header = line[:-1].strip()
                site_has_loopback_bind = False
                site_count += 1
                for port_m in _COLON_PORT_RE.finditer(site_header):
                    if int(port_m.group(1)) in forbidden_ports:
                        errors.append(f"tearsheets_caddyfile_forbidden_port:{site_header}")
            continue
        if in_site_block and depth == 1 and line.startswith("bind "):
            bind_targets = line.split()[1:]
            if bind_targets == ["127.0.0.1"]:
                site_has_loopback_bind = True
            else:
                errors.append(f"tearsheets_caddyfile_non_loopback_bind:{site_header}:{line}")
        depth += line.count("{") - line.count("}")
        if depth == 0 and in_site_block:
            if not site_has_loopback_bind:
                errors.append(f"tearsheets_caddyfile_missing_bind_loopback:{site_header}")
            in_site_block = False
    if site_count == 0:
        errors.append("tearsheets_caddyfile_no_site_blocks")
    return errors


def validate_compose_network_hardening(
    repo_root: Path,
    *,
    forbidden_ports: frozenset[int] = FORBIDDEN_BROKER_AND_CDP_PORTS,
    forbidden_hosts: frozenset[str] = FORBIDDEN_LIVE_ALPACA_HOSTS,
) -> list[str]:
    """Statically verify all Compose .yml/.yaml files under docker/ and ops/ stay loopback-safe."""
    errors: list[str] = []
    parsed_compose: list[tuple[str, Path, dict[str, Any]]] = []
    for root_name in ("docker", "ops"):
        root_dir = repo_root / root_name
        if not root_dir.is_dir():
            continue
        for path in sorted(root_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".yml", ".yaml"}:
                continue
            rel = path.relative_to(repo_root).as_posix()
            is_named_compose = "compose" in path.name.lower()
            try:
                # _ComposeSafeLoader subclasses yaml.SafeLoader (seq/map/scalar only).
                doc = yaml.load(path.read_text(encoding="utf-8"), Loader=_ComposeSafeLoader) or {}  # noqa: S506
            except yaml.YAMLError as exc:
                if is_named_compose:
                    errors.append(f"invalid_compose_yaml:{rel}:{exc}")
                continue
            if not isinstance(doc, dict):
                continue
            if is_named_compose or isinstance(doc.get("services"), dict):
                parsed_compose.append((rel, path, doc))

    if not parsed_compose:
        return [*errors, "no_compose_files_discovered"]

    host_net_services_by_dir: dict[Path, set[str]] = {}
    for _rel, path, doc in parsed_compose:
        services = doc.get("services")
        if not isinstance(services, dict):
            continue
        for svc_name, svc_cfg in services.items():
            if not isinstance(svc_cfg, dict):
                continue
            nm_raw = svc_cfg.get("network_mode")
            if nm_raw is not None:
                nm_res = _resolve_shell_defaults(str(nm_raw)).strip().lower()
                if nm_res == "host":
                    host_net_services_by_dir.setdefault(path.parent, set()).add(str(svc_name))

    for rel, path, doc in parsed_compose:
        for raw_str in _iter_yaml_strings(doc):
            resolved_str = _resolve_shell_defaults(raw_str)
            for url in _NETWORK_URL_RE.findall(resolved_str):
                url_err = validate_alpaca_url_authority(url, forbidden_hosts=forbidden_hosts)
                if url_err is not None:
                    errors.append(f"compose_forbidden_url:{rel}:{url_err}")

        services = doc.get("services")
        if not isinstance(services, dict):
            continue
        dir_host_svcs = host_net_services_by_dir.get(path.parent, set())
        for svc_name_raw, svc_cfg in sorted(services.items()):
            if not isinstance(svc_cfg, dict):
                continue
            svc_name = str(svc_name_raw)
            scope = f"{rel}:{svc_name}"
            nm_raw = svc_cfg.get("network_mode")
            nm_resolved = _resolve_shell_defaults(str(nm_raw)).strip() if nm_raw is not None else ""
            if nm_raw is not None and _UNRESOLVED_SHELL_VAR_RE.search(nm_resolved):
                errors.append(f"unresolved_compose_network_mode:{scope}:{nm_raw}")
            nm_lower = nm_resolved.lower()
            is_service_host_net = (
                nm_lower.startswith("service:")
                and nm_lower.split(":", 1)[1].strip() in dir_host_svcs
            )
            is_host_net = nm_lower == "host" or svc_name in dir_host_svcs or is_service_host_net
            if nm_lower == "host":
                if (rel, svc_name) == AUTHORIZED_HOST_NETWORK_CADDY_SERVICE:
                    errors.extend(
                        _verify_caddyfile_loopback_only(repo_root, svc_cfg, forbidden_ports)
                    )
                else:
                    errors.append(f"forbidden_compose_network_mode_host:{scope}")
            elif is_service_host_net:
                errors.append(f"forbidden_compose_network_mode_host:{scope}")

            raw_ports = svc_cfg.get("ports")
            if raw_ports is not None and not isinstance(raw_ports, list):
                errors.append(f"invalid_compose_ports_type:{scope}")
            for entry in raw_ports if isinstance(raw_ports, list) else []:
                host_ip, pub_ports, tgt_ports = _parse_compose_port_entry(entry)
                if host_ip != "127.0.0.1":
                    errors.append(f"non_loopback_compose_port_bind:{scope}:{entry!r}")
                for port in (*pub_ports, *tgt_ports):
                    if isinstance(port, str):
                        errors.append(f"unresolved_compose_port:{scope}:{port}")
                    elif port in forbidden_ports:
                        errors.append(f"forbidden_compose_port:{scope}:{port}")

            for exp in svc_cfg.get("expose") or []:
                for port in _expand_port_spec(exp):
                    if isinstance(port, str):
                        errors.append(f"unresolved_compose_expose_port:{scope}:{port}")
                    elif port in forbidden_ports:
                        errors.append(f"forbidden_compose_expose_port:{scope}:{port}")

            for cmd_key in ("entrypoint", "command"):
                if cmd_key in svc_cfg and svc_cfg[cmd_key] is not None:
                    cmd_tokens = _flatten_command_tokens(svc_cfg[cmd_key])
                    errors.extend(
                        _inspect_command_network_tokens(
                            cmd_tokens,
                            scope=f"{scope}:{cmd_key}",
                            allow_bridge_ipv4_wildcard=not is_host_net,
                            forbidden_ports=forbidden_ports,
                        )
                    )

    return errors


def _parse_systemd_directives(text: str) -> list[tuple[str, str, str]]:
    """Parse systemd unit directives preserving duplicate keys and backslash continuations."""
    directives: list[tuple[str, str, str]] = []
    section = ""
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            idx += 1
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip()
            idx += 1
            continue
        if "=" not in raw_line:
            idx += 1
            continue
        key, val_part = raw_line.split("=", 1)
        chunks = [val_part.rstrip()]
        while chunks[-1].endswith("\\") and idx + 1 < len(lines):
            chunks[-1] = chunks[-1][:-1]
            idx += 1
            while idx < len(lines) and lines[idx].lstrip().startswith(("#", ";")):
                idx += 1
            if idx < len(lines):
                chunks.append(lines[idx].strip())
        directives.append((section, key.strip(), " ".join(c for c in chunks if c).strip()))
        idx += 1
    return directives


def validate_systemd_network_hardening(
    repo_root: Path,
    *,
    forbidden_ports: frozenset[int] = FORBIDDEN_BROKER_AND_CDP_PORTS,
    forbidden_hosts: frozenset[str] = FORBIDDEN_LIVE_ALPACA_HOSTS,
) -> list[str]:
    """Inspect ALL ExecStart=/ListenStream=/Environment= lines in ops/systemd & docker/systemd."""
    errors: list[str] = []
    unit_files: list[Path] = []
    for root_rel in ("ops/systemd", "docker/systemd"):
        root_dir = repo_root / root_rel
        if not root_dir.is_dir():
            continue
        for path in sorted(root_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".service", ".socket", ".conf"}:
                unit_files.append(path)

    if not unit_files:
        return ["no_systemd_units_discovered"]

    for unit_path in unit_files:
        rel = unit_path.relative_to(repo_root).as_posix()
        directives = _parse_systemd_directives(unit_path.read_text(encoding="utf-8"))
        exec_idx = 0
        for _section, key, val in directives:
            if key == "ExecStart":
                if not val:
                    continue
                exec_idx += 1
                cmd_str = val.lstrip("-@+!:")
                resolved_cmd = _resolve_shell_defaults(cmd_str)
                for url in _NETWORK_URL_RE.findall(resolved_cmd):
                    url_err = validate_alpaca_url_authority(url, forbidden_hosts=forbidden_hosts)
                    if url_err is not None:
                        errors.append(f"systemd_forbidden_url:{rel}:ExecStart#{exec_idx}:{url_err}")
                tokens = _flatten_command_tokens(resolved_cmd)
                errors.extend(
                    _inspect_command_network_tokens(
                        tokens,
                        scope=f"{rel}:ExecStart#{exec_idx}",
                        allow_bridge_ipv4_wildcard=False,
                        forbidden_ports=forbidden_ports,
                    )
                )
            elif key in {"ListenStream", "ListenDatagram"}:
                if not val:
                    continue
                resolved_listen = _resolve_shell_defaults(val).strip()
                if resolved_listen.startswith(("/", "@")):
                    continue
                if resolved_listen.isdigit():
                    errors.append(f"non_loopback_systemd_listen:{rel}:{key}={resolved_listen}")
                    if int(resolved_listen) in forbidden_ports:
                        errors.append(
                            f"forbidden_systemd_listen_port:{rel}:{key}={resolved_listen}"
                        )
                    continue
                host, port = _split_bind_host_port(resolved_listen)
                if host.lower() not in _LOOPBACK_BIND_HOSTS:
                    errors.append(f"non_loopback_systemd_listen:{rel}:{key}={resolved_listen}")
                if port is not None and port in forbidden_ports:
                    errors.append(f"forbidden_systemd_listen_port:{rel}:{key}={resolved_listen}")
            elif key == "Environment":
                resolved_env = _resolve_shell_defaults(val)
                for url in _NETWORK_URL_RE.findall(resolved_env):
                    url_err = validate_alpaca_url_authority(url, forbidden_hosts=forbidden_hosts)
                    if url_err is not None:
                        errors.append(f"systemd_env_forbidden_url:{rel}:{url_err}")

    return errors


def _assert_w126_firewall_and_network_self_tests(tmp_path: Path) -> None:
    """Negative & positive unit self-tests for banned-dist, Compose, systemd, and URL checks."""
    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    clean_py = '[project]\nname = "demo"\ndependencies = ["pydantic>=2.0"]\n'
    clean_lock = 'version = 1\n\n[[package]]\nname = "pydantic"\nversion = "2.14.4"\n'

    # 1. Banned distribution firewall catches newly added normalized distributions & variants.
    _require(
        validate_banned_distribution_firewall(upstream_doc, clean_py, clean_lock) == [],
        "Clean fixture unexpectedly failed banned distribution firewall",
    )
    for bad_dep, norm_dep in (
        ("ib_async>=1.0", "ib-async"),
        ("PyPfOpt>=1.5", "pypfopt"),
        ("pandas_ta_classic>=0.3", "pandas-ta-classic"),
        ("rd_agent>=0.1", "rd-agent"),
        ("freqtrade>=2026.1", "freqtrade"),
        ("ccxt>=4.0", "ccxt"),
        ("pynecore>=0.1", "pynecore"),
        ("zipline>=1.4", "zipline"),
    ):
        bad_py = f'[project]\nname = "demo"\ndependencies = ["{bad_dep}"]\n'
        errs_py = validate_banned_distribution_firewall(upstream_doc, bad_py, clean_lock)
        _require(f"banned_distribution_in_pyproject:{norm_dep}" in errs_py, str(errs_py))
        bad_lock = f'version = 1\n\n[[package]]\nname = "{norm_dep}"\nversion = "1.0.0"\n'
        errs_lock = validate_banned_distribution_firewall(upstream_doc, clean_py, bad_lock)
        _require(f"banned_distribution_in_uv_lock:{norm_dep}" in errs_lock, str(errs_lock))

    doc_dup = copy.deepcopy(upstream_doc)
    doc_dup["rules"]["banned_packages"].append("IB_Async")
    errs_dup = validate_banned_distribution_firewall(doc_dup, clean_py, clean_lock)
    _require("duplicate_banned_packages:['ib-async']" in errs_dup, str(errs_dup))

    # 2. Strict live Alpaca URL authority parsing (NFKC/IDNA, multi-@, userinfo, whitespace/tab).
    for rejected_url in (
        "https://api.alpaca.markets",
        "https://api.alpaca.markets/v2/orders",
        "https://API.ALPACA.MARKETS.",
        "https://api\uff0ealpaca\uff0emarkets",
        "https://api\u3002alpaca\u3002markets",
        "https://paper-api.alpaca.markets@api.alpaca.markets",
        "https://api.alpaca.markets@paper-api.alpaca.markets",
        "https://a@b@api.alpaca.markets",
        "https://api.\talpaca.markets",
        "https://api. alpaca.markets",
        "https://api%2ealpaca%2emarkets",
        "https://paper-api.alpaca.markets%40api.alpaca.markets",
        "https://api.alpaca.markets\\@paper-api.alpaca.markets",
        "wss://api.alpaca.markets/stream",
    ):
        _require(
            validate_alpaca_url_authority(rejected_url) is not None,
            f"Live/ambiguous Alpaca URL was NOT rejected: {rejected_url!r}",
        )
    for allowed_url in (
        "https://paper-api.alpaca.markets",
        "https://paper-api.alpaca.markets/v2/account",
        "https://data.alpaca.markets",
        "https://data.alpaca.markets/v2/stocks/bars",
        "http://127.0.0.1:15000/health",
    ):
        err = validate_alpaca_url_authority(allowed_url)
        _require(err is None, f"Allowed URL was falsely rejected: {allowed_url!r} -> {err}")

    # 3. Compose .yml/.yaml + override + ${VAR:-default}/${VAR-default} + network_mode:host + CDP.
    compose_root = tmp_path / "compose_checks"
    (compose_root / "docker").mkdir(parents=True)
    (compose_root / "ops").mkdir(parents=True)
    (compose_root / "docker" / "compose.valid.yaml").write_text(
        "services:\n"
        "  ibkr-paper:\n"
        "    image: tier0-sota-ibkr-paper:10.53.1c\n"
        "    ports:\n"
        '      - "127.0.0.1:4002:4004"\n'
        '      - "${BIND_HOST:-127.0.0.1}:${IBKR_TWS_PAPER-7497}:7497"\n'
        "    environment:\n"
        '      APCA_API_BASE_URL: "https://paper-api.alpaca.markets"\n',
        encoding="utf-8",
    )
    valid_compose_errs = validate_compose_network_hardening(compose_root)
    _require(
        valid_compose_errs == [],
        f"Valid loopback paper .yaml Compose config unexpectedly failed: {valid_compose_errs}",
    )

    (compose_root / "ops" / "compose.override.yaml").write_text(
        "services:\n"
        "  hostnet:\n"
        "    network_mode: ${NET_MODE-host}\n"
        '    command: ["uvicorn", "app:app", "--host", "${BIND:-0.0.0.0}", "--port", "8080"]\n'
        "  badports:\n"
        "    ports: !override\n"
        '      - "${BIND_IP:-0.0.0.0}:8080:8080"\n'
        '      - "${BIND_ALT-0.0.0.0}:9223:9223"\n'
        '      - "127.0.0.1:4000-4002:4000-4002"\n'
        '      - "127.0.0.1:7496:7496"\n'
        '    command: ["chromium", "--remote-debugging-port=9223", "--addr", "[::]:8081"]\n'
        "    environment:\n"
        '      ALPACA_URL: "https://api\\uff0ealpaca\\uff0emarkets"\n',
        encoding="utf-8",
    )
    compose_errs = validate_compose_network_hardening(compose_root)
    _require(
        "forbidden_compose_network_mode_host:ops/compose.override.yaml:hostnet" in compose_errs,
        str(compose_errs),
    )
    _require(
        any(
            "non_loopback_command_bind:ops/compose.override.yaml:hostnet:command" in e
            for e in compose_errs
        ),
        str(compose_errs),
    )
    _require(
        any(
            "non_loopback_compose_port_bind:ops/compose.override.yaml:badports" in e
            for e in compose_errs
        ),
        str(compose_errs),
    )
    for bad_port in (4001, 7496, 9223):
        _require(
            f"forbidden_compose_port:ops/compose.override.yaml:badports:{bad_port}" in compose_errs,
            f"Missing forbidden Compose port {bad_port}: {compose_errs}",
        )
    _require(
        "non_loopback_command_bind:ops/compose.override.yaml:badports:command:--addr=[::]:8081"
        in compose_errs,
        str(compose_errs),
    )
    _require(
        "forbidden_command_port:ops/compose.override.yaml:badports:command:--remote-debugging-port=9223"
        in compose_errs,
        str(compose_errs),
    )
    _require(
        "compose_forbidden_url:ops/compose.override.yaml:forbidden_live_alpaca_host:api.alpaca.markets"
        in compose_errs,
        str(compose_errs),
    )

    # Cross-file override of authorized host-networked service + Caddyfile regression fail closed.
    caddy_root = tmp_path / "caddy_override_checks"
    (caddy_root / "docker").mkdir(parents=True)
    (caddy_root / "docker" / "Caddyfile").write_text(
        "http://:18793 {\n  file_server\n}\n", encoding="utf-8"
    )
    (caddy_root / "docker" / "compose.sota.yml").write_text(
        "services:\n"
        "  tearsheets:\n"
        "    network_mode: host\n"
        "    volumes:\n"
        "      - ./Caddyfile:/etc/caddy/Caddyfile:ro\n",
        encoding="utf-8",
    )
    (caddy_root / "docker" / "compose.override.yaml").write_text(
        "services:\n"
        "  tearsheets:\n"
        '    command: ["caddy", "file-server", "--listen", "0.0.0.0:18793"]\n',
        encoding="utf-8",
    )
    caddy_errs = validate_compose_network_hardening(caddy_root)
    _require(
        any("tearsheets_caddyfile_missing_bind_loopback" in e for e in caddy_errs),
        str(caddy_errs),
    )
    _require(
        "non_loopback_command_bind:docker/compose.override.yaml:tearsheets:command:--listen=0.0.0.0:18793"
        in caddy_errs,
        str(caddy_errs),
    )

    # 4. Systemd multi-ExecStart + continuation lines + non-loopback + forbidden live/CDP ports.
    systemd_root = tmp_path / "systemd_checks"
    (systemd_root / "ops" / "systemd").mkdir(parents=True)
    (systemd_root / "docker" / "systemd").mkdir(parents=True)
    (systemd_root / "ops" / "systemd" / "good.service").write_text(
        "[Service]\n"
        "ExecStart=/usr/bin/env bash -lc "
        '\'if ! ss -lntH | grep -qE ":(4001|7496|8798|8796)\\b"; then '
        "exec uvicorn app:app --host 127.0.0.1 --port 6901; fi'\n",
        encoding="utf-8",
    )
    _require(
        validate_systemd_network_hardening(systemd_root) == [],
        "Valid loopback systemd unit with ss preflight guard unexpectedly failed",
    )
    (systemd_root / "docker" / "systemd" / "multi-exec.service").write_text(
        "[Service]\n"
        "Type=oneshot\n"
        "ExecStart=/usr/bin/uvicorn app:app --host 127.0.0.1 --port 6901\n"
        "ExecStart=/usr/bin/uvicorn app:app \\\n"
        "    --host 0.0.0.0 \\\n"
        "    --port 9223\n"
        "ExecStart=/usr/bin/websockify :: 127.0.0.1:4001\n"
        "ExecStart=/usr/bin/socat TCP-LISTEN:4001,fork TCP:127.0.0.1:4002\n"
        "ExecStart=/usr/bin/docker run -p 127.0.0.1:4001:4001 alpine\n",
        encoding="utf-8",
    )
    systemd_errs = validate_systemd_network_hardening(systemd_root)
    _require(
        "non_loopback_command_bind:docker/systemd/multi-exec.service:ExecStart#2:--host=0.0.0.0"
        in systemd_errs,
        str(systemd_errs),
    )
    _require(
        "forbidden_command_port:docker/systemd/multi-exec.service:ExecStart#2:--port=9223"
        in systemd_errs,
        str(systemd_errs),
    )
    _require(
        "non_loopback_command_bind:docker/systemd/multi-exec.service:ExecStart#3:::"
        in systemd_errs,
        str(systemd_errs),
    )
    _require(
        "forbidden_command_port:docker/systemd/multi-exec.service:ExecStart#3:127.0.0.1:4001"
        in systemd_errs,
        str(systemd_errs),
    )
    _require(
        "forbidden_command_port:docker/systemd/multi-exec.service:ExecStart#4:TCP-LISTEN:4001,fork"
        in systemd_errs,
        str(systemd_errs),
    )
    _require(
        "forbidden_command_port:docker/systemd/multi-exec.service:ExecStart#5:-p=127.0.0.1:4001:4001"
        in systemd_errs,
        str(systemd_errs),
    )


def test_w63_live_repo_zero_self_invention_provenance_gate_passes() -> None:
    """Positive gate: 100% of tracked src/evals/scripts/pine files are mapped with valid ADRs."""
    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)
    _require(len(valid_adrs) >= 50, f"Expected >=50 ADRs under docs/adr/, found {len(valid_adrs)}")

    _require(
        PROVENANCE_ROOTS == ("src/", "evals/", "scripts/", "pine/"),
        f"Unexpected PROVENANCE_ROOTS: {PROVENANCE_ROOTS}",
    )
    _require(
        RUNTIME_PY_EXTRA_ROOTS == ("docker/", "ops/"),
        f"Unexpected RUNTIME_PY_EXTRA_ROOTS: {RUNTIME_PY_EXTRA_ROOTS}",
    )
    _require(
        PROVENANCE_SUFFIXES == (".py", ".pine", ".sh", ".mjs", ".cjs"),
        f"Unexpected PROVENANCE_SUFFIXES: {PROVENANCE_SUFFIXES}",
    )
    tracked_files = discover_tracked_provenance_files(REPO_ROOT)
    _require(bool(tracked_files), "No governed code files discovered")
    expected = {
        rel
        for rel in upstream_doc["files"]
        if (
            (rel.startswith(PROVENANCE_ROOTS) and rel.lower().endswith(PROVENANCE_SUFFIXES))
            or (rel.startswith(RUNTIME_PY_EXTRA_ROOTS) and rel.lower().endswith(".py"))
        )
        and (REPO_ROOT / rel).is_file()
        and not (Path(rel).name == "__init__.py" and _is_boilerplate_init_py(REPO_ROOT / rel))
    }
    missing = sorted(expected.difference(tracked_files))
    _require(not missing, f"Discovery missed mapped code files: {missing}")
    _require(
        "docker/marimo/scratchpad.py" in tracked_files and "ops/openbb-odp/app.py" in tracked_files,
        "Expected docker/marimo/scratchpad.py and ops/openbb-odp/app.py in governed runtime .py",
    )

    cov_errors = validate_provenance_coverage(tracked_files, upstream_doc, valid_adrs)
    _require(cov_errors == [], f"Provenance coverage failures: {cov_errors}")

    base_debt_register = _load_base_debt_register(REPO_ROOT)
    _require(
        isinstance(base_debt_register, dict),
        "Base debt register must resolve to a dict under enforcement",
    )
    debt_errors = validate_self_invention_debt_register(
        upstream_doc,
        REPO_ROOT,
        valid_adrs,
        base_debt_register=base_debt_register,
        require_base=True,
    )
    _require(debt_errors == [], f"Debt register failures: {debt_errors}")
    _require(
        f"ratchet-only cap (`<= {DEBT_REGISTER_HARD_CEILING}`"
        in (REPO_ROOT / "REVIEW.md").read_text(encoding="utf-8"),
        "REVIEW.md must report the current debt cap",
    )
    _require(
        upstream_doc["self_invention_debt_register"]["ratchet_cap"] == DEBT_REGISTER_HARD_CEILING,
        f"Expected ratcheted debt cap == {DEBT_REGISTER_HARD_CEILING}",
    )
    _require(
        not (REPO_ROOT / "evals" / "sota_frameworks_power_router.py").exists(),
        "Retired monolith evals/sota_frameworks_power_router.py must remain deleted",
    )
    _require(
        not (REPO_ROOT / "evals" / "tiers_review_policy.py").exists(),
        "Retired runner evals/tiers_review_policy.py must remain deleted",
    )

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    uv_lock_text = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    wf_dir = REPO_ROOT / ".github" / "workflows"
    wf_texts = (
        {p.name: p.read_text(encoding="utf-8") for p in sorted(wf_dir.glob("*.y*ml"))}
        if wf_dir.is_dir()
        else {}
    )
    fw_errors = validate_pr_review_ecosystem_firewall(
        upstream_doc, pyproject_text, uv_lock_text, workflow_texts=wf_texts
    )
    _require(fw_errors == [], f"PR review firewall failures: {fw_errors}")

    banned_dist_errors = validate_banned_distribution_firewall(
        upstream_doc, pyproject_text, uv_lock_text
    )
    _require(
        banned_dist_errors == [],
        f"Banned distribution firewall failures: {banned_dist_errors}",
    )

    rules_sec = upstream_doc.get("rules", {})
    live_ports = FORBIDDEN_BROKER_AND_CDP_PORTS | {
        int(p) for p in rules_sec.get("forbidden_live_ports", [])
    }
    live_hosts = FORBIDDEN_LIVE_ALPACA_HOSTS | {
        str(h) for h in rules_sec.get("forbidden_live_hosts", [])
    }
    compose_errors = validate_compose_network_hardening(
        REPO_ROOT, forbidden_ports=live_ports, forbidden_hosts=live_hosts
    )
    _require(compose_errors == [], f"Compose static network failures: {compose_errors}")

    systemd_errors = validate_systemd_network_hardening(
        REPO_ROOT, forbidden_ports=live_ports, forbidden_hosts=live_hosts
    )
    _require(systemd_errors == [], f"Systemd static network failures: {systemd_errors}")

    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    _require(
        risk_sha == EXPECTED_RISK_SHA256,
        f"risk.py SHA-256 drift: {risk_sha} != {EXPECTED_RISK_SHA256}",
    )


def test_w63_constitutional_agents_md_and_review_md_codify_provenance_law() -> None:
    """AGENTS.md stays <=45L / <=1,600 chars / 0 HTML comments and codifies provenance law."""
    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    agents_lines = agents_text.splitlines()
    _require(len(agents_lines) <= 45, f"AGENTS.md > 45 lines: {len(agents_lines)}")
    _require(len(agents_text) <= 1600, f"AGENTS.md > 1600 chars: {len(agents_text)}")
    _require("<!--" not in agents_text, "AGENTS.md must contain 0 HTML comments")
    _require("Zero-Self-Invention" in agents_text, "AGENTS.md missing Zero-Self-Invention law")
    _require("upstream-map.toml" in agents_text, "AGENTS.md missing upstream-map.toml reference")
    _require(
        "unreferenced custom scripts" in agents_text.lower(),
        "AGENTS.md missing unreferenced custom scripts ban",
    )

    review_text = (REPO_ROOT / "REVIEW.md").read_text(encoding="utf-8")
    for clause in (
        "Zero-Self-Invention Mandatory Provenance Law",
        "upstream-map.toml",
        "test_w63_zero_self_invention_provenance_gate.py",
        "[self_invention_debt_register]",
        "pr_review_ecosystem_firewall",
        "unreferenced custom scripts",
    ):
        _require(clause in review_text, f"REVIEW.md missing provenance clause: {clause!r}")


@pytest.mark.parametrize(
    "synthetic_rel",
    [
        "scripts/unmapped_custom_runner.py",
        "evals/unmapped_custom_eval.py",
        "src/tier0_sota/unmapped_helper.py",
        "docker/unmapped_workbench.py",
        "ops/unmapped_service.py",
        "pine/pure_upstream/unmapped_indicator.pine",
        "scripts/unmapped_helper.sh",
        "evals/unmapped_harness.mjs",
        "evals/unmapped_grader.cjs",
    ],
)
def test_w63_negative_unmapped_synthetic_file_fails_gate(
    tmp_path: Path, synthetic_rel: str
) -> None:
    """Explicit negative test: any unmapped synthetic file under governed roots FAILS the gate."""
    git_exe = shutil.which("git")
    _require(git_exe is not None, "git executable required")
    if git_exe is None:  # pragma: no cover
        raise AssertionError("git executable missing")

    repo = tmp_path / "synthetic_repo"
    repo.mkdir()
    target = repo / synthetic_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# synthetic unmapped code file\n", encoding="utf-8")
    # Create a boilerplate __init__.py (exempt) AND an executable __init__.py (must NOT be exempt).
    init_file = repo / "src" / "tier0_sota" / "__init__.py"
    init_file.parent.mkdir(parents=True, exist_ok=True)
    init_file.write_text('"""pkg"""\n', encoding="utf-8")
    exec_init = repo / "evals" / "custom_exec_pkg" / "__init__.py"
    exec_init.parent.mkdir(parents=True, exist_ok=True)
    exec_init.write_text("def smuggled_runner() -> int:\n    return 1\n", encoding="utf-8")

    env = _clean_git_env()
    env["GIT_AUTHOR_NAME"] = "w63-test"
    env["GIT_AUTHOR_EMAIL"] = "w63-test@example.invalid"
    env["GIT_COMMITTER_NAME"] = "w63-test"
    env["GIT_COMMITTER_EMAIL"] = "w63-test@example.invalid"
    subprocess.run([git_exe, "-C", str(repo), "init", "-q"], check=True, env=env)
    subprocess.run([git_exe, "-C", str(repo), "add", "."], check=True, env=env)

    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)

    discovered = discover_tracked_provenance_files(repo)
    _require(synthetic_rel in discovered, f"Synthetic file not discovered: {discovered}")
    _require(
        "src/tier0_sota/__init__.py" not in discovered, "boilerplate __init__.py should be excluded"
    )
    _require(
        "evals/custom_exec_pkg/__init__.py" in discovered,
        "executable __init__.py MUST NOT bypass provenance coverage",
    )

    errors = validate_provenance_coverage(discovered, upstream_doc, valid_adrs)
    expected_err = f"unmapped_tracked_file:{synthetic_rel}"
    _require(expected_err in errors, f"Expected {expected_err!r} in errors, got: {errors}")
    _require(
        "unmapped_tracked_file:evals/custom_exec_pkg/__init__.py" in errors,
        f"Executable __init__.py bypassed gate: {errors}",
    )


def test_w63_negative_invalid_how_own_logic_and_missing_adr_fail_gate() -> None:
    """Negative test: non-risk own-logic, invalid how, blank upstream, or unknown ADR fail."""
    base_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)
    tracked = ["src/tier0_sota/risk.py", "scripts/sync_manifest.py"]

    # 1. Unauthorized own-logic on non-risk file
    doc_own = copy.deepcopy(base_doc)
    doc_own["files"]["scripts/sync_manifest.py"]["how"] = "own-logic"
    errs_own = validate_provenance_coverage(tracked, doc_own, valid_adrs)
    _require("forbidden_own_logic:scripts/sync_manifest.py" in errs_own, str(errs_own))

    # 2. Invalid `how`
    doc_how = copy.deepcopy(base_doc)
    doc_how["files"]["scripts/sync_manifest.py"]["how"] = "custom-shim"
    errs_how = validate_provenance_coverage(tracked, doc_how, valid_adrs)
    _require(
        any(e.startswith("invalid_how:scripts/sync_manifest.py:") for e in errs_how),
        str(errs_how),
    )

    # 3. Blank upstream
    doc_up = copy.deepcopy(base_doc)
    doc_up["files"]["scripts/sync_manifest.py"]["upstream"] = "   "
    errs_up = validate_provenance_coverage(tracked, doc_up, valid_adrs)
    _require("missing_upstream:scripts/sync_manifest.py" in errs_up, str(errs_up))

    # 4. Missing or unknown ADR
    doc_adr_missing = copy.deepcopy(base_doc)
    doc_adr_missing["files"]["scripts/sync_manifest.py"].pop("adr", None)
    errs_adr_missing = validate_provenance_coverage(tracked, doc_adr_missing, valid_adrs)
    _require(
        any(
            e.startswith("invalid_or_missing_adr:scripts/sync_manifest.py:")
            for e in errs_adr_missing
        ),
        str(errs_adr_missing),
    )

    doc_adr_unknown = copy.deepcopy(base_doc)
    doc_adr_unknown["files"]["scripts/sync_manifest.py"]["adr"] = "ADR-9999"
    errs_adr_unknown = validate_provenance_coverage(tracked, doc_adr_unknown, valid_adrs)
    _require(
        any(
            e.startswith("unknown_adr_reference:scripts/sync_manifest.py:")
            for e in errs_adr_unknown
        ),
        str(errs_adr_unknown),
    )

    # 5. Superseded ADR (ADR-0004) must be rejected
    doc_adr_sup = copy.deepcopy(base_doc)
    doc_adr_sup["files"]["scripts/sync_manifest.py"]["adr"] = "ADR-0004"
    errs_adr_sup = validate_provenance_coverage(tracked, doc_adr_sup, valid_adrs)
    _require(
        "unknown_adr_reference:scripts/sync_manifest.py:'ADR-0004'" in errs_adr_sup,
        str(errs_adr_sup),
    )


def test_w63_negative_debt_register_cap_overflow_and_new_unmapped_runner_fail_gate(
    tmp_path: Path,
) -> None:
    """Negative test: exceeding debt ratchet cap or admitting a new unmapped runner FAILS."""
    base_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)

    # 1. Ratchet cap raised above hard ceiling (6 -> 7)
    doc_cap = copy.deepcopy(base_doc)
    doc_cap["self_invention_debt_register"]["ratchet_cap"] = DEBT_REGISTER_HARD_CEILING + 1
    errs_cap = validate_self_invention_debt_register(doc_cap, REPO_ROOT, valid_adrs)
    _require(any(e.startswith("ratchet_cap_exceeds_ceiling:") for e in errs_cap), str(errs_cap))

    # 2. Adding a 7th unmapped runner (or re-adding retired power router) overflows ratchet_cap
    doc_add = copy.deepcopy(base_doc)
    new_runner = "scripts/brand_new_custom_runner.py"
    synthetic_file = tmp_path / new_runner
    synthetic_file.parent.mkdir(parents=True, exist_ok=True)
    synthetic_file.write_text("# new runner\n", encoding="utf-8")
    doc_add["self_invention_debt_register"]["runners"].append(
        {
            "path": new_runner,
            "adr": "ADR-0057",
            "status": "frozen_delete_to_add",
            "replacement_targets": ["alibaba/open-code-review"],
            "retirement_plan": "Never admit new debt.",
        }
    )
    errs_add = validate_self_invention_debt_register(doc_add, REPO_ROOT, valid_adrs)
    _require(
        any(e.startswith("debt_register_exceeds_ratchet_cap:") for e in errs_add), str(errs_add)
    )
    _require(f"debt_runner_unmapped_in_files:{new_runner}" in errs_add, str(errs_add))
    _require(f"debt_register_admitted_new_runner:{new_runner}" in errs_add, str(errs_add))

    # Re-adding the W113-retired sota_frameworks_power_router.py monolith MUST fail closed.
    doc_resurrect = copy.deepcopy(base_doc)
    retired_router = "evals/sota_frameworks_power_router.py"
    doc_resurrect["self_invention_debt_register"]["runners"].append(
        {
            "path": retired_router,
            "adr": "ADR-0055",
            "status": "frozen_delete_to_add",
            "replacement_targets": ["cheaper-inference/OmniRoute"],
            "retirement_plan": "Must never be resurrected.",
        }
    )
    errs_resurrect = validate_self_invention_debt_register(doc_resurrect, REPO_ROOT, valid_adrs)
    _require(
        f"debt_register_admitted_new_runner:{retired_router}" in errs_resurrect,
        str(errs_resurrect),
    )
    _require(
        f"debt_runner_unmapped_in_files:{retired_router}" in errs_resurrect,
        str(errs_resurrect),
    )
    _require(
        f"debt_runner_missing_on_disk:{retired_router}" in errs_resurrect,
        str(errs_resurrect),
    )
    _require(
        f"retired_runner_still_in_active_runners:{retired_router}" in errs_resurrect,
        str(errs_resurrect),
    )

    # Resurrecting a retired runner in [files] or on disk MUST fail closed.
    doc_resurrect_file = copy.deepcopy(base_doc)
    doc_resurrect_file["files"][retired_router] = {
        "upstream": "omniroute",
        "how": "integrate",
        "adr": "ADR-0055",
    }
    errs_resurrect_file = validate_self_invention_debt_register(
        doc_resurrect_file, REPO_ROOT, valid_adrs
    )
    _require(
        f"retired_runner_still_mapped_in_files:{retired_router}" in errs_resurrect_file,
        str(errs_resurrect_file),
    )
    resurrect_root = tmp_path / "resurrect_disk"
    for active_entry in base_doc["self_invention_debt_register"]["runners"]:
        p = resurrect_root / active_entry["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# active frozen runner\n", encoding="utf-8")
    revived_disk = resurrect_root / retired_router
    revived_disk.parent.mkdir(parents=True, exist_ok=True)
    revived_disk.write_text("# resurrected monolith\n", encoding="utf-8")
    errs_resurrect_disk = validate_self_invention_debt_register(
        base_doc, resurrect_root, valid_adrs, require_base=False
    )
    _require(
        f"retired_runner_resurrected_on_disk:{retired_router}" in errs_resurrect_disk,
        str(errs_resurrect_disk),
    )

    # 3. Swapping an existing runner for a new runner (count stays <= 8) STILL fails!
    doc_swap = copy.deepcopy(base_doc)
    doc_swap["self_invention_debt_register"]["runners"][0]["path"] = new_runner
    errs_swap = validate_self_invention_debt_register(doc_swap, REPO_ROOT, valid_adrs)
    _require(f"debt_register_admitted_new_runner:{new_runner}" in errs_swap, str(errs_swap))
    _require(f"debt_runner_unmapped_in_files:{new_runner}" in errs_swap, str(errs_swap))

    # 4. Merge-base monotonicity: reintroducing a retired runner vs base FAILS even if in allowlist!
    base_with_6 = copy.deepcopy(base_doc["self_invention_debt_register"])
    base_with_6["ratchet_cap"] = DEBT_REGISTER_HARD_CEILING - 1
    retired_path = base_with_6["runners"].pop(0)["path"]
    errs_mono = validate_self_invention_debt_register(
        base_doc, REPO_ROOT, valid_adrs, base_debt_register=base_with_6
    )
    _require(
        any(e.startswith("debt_ratchet_cap_regressed_vs_base:") for e in errs_mono), str(errs_mono)
    )
    _require(
        f"debt_runner_reintroduced_vs_base:['{retired_path}']" in errs_mono,
        str(errs_mono),
    )

    # 5. Slack ratchet_cap (runners < ratchet_cap) MUST fail closed!
    doc_slack = copy.deepcopy(base_doc)
    doc_slack["self_invention_debt_register"]["runners"].pop(0)
    errs_slack = validate_self_invention_debt_register(doc_slack, REPO_ROOT, valid_adrs)
    _require(
        any(e.startswith("debt_register_slack_cap_must_ratchet_down:") for e in errs_slack),
        str(errs_slack),
    )

    # 6. Synthetic proposed ADR must NOT be accepted by _load_valid_adr_ids
    adr_dir = tmp_path / "docs" / "adr"
    adr_dir.mkdir(parents=True, exist_ok=True)
    (adr_dir / "ADR-0098.md").write_text(
        "---\nstatus: proposed\n---\n# ADR-0098\n", encoding="utf-8"
    )
    (adr_dir / "ADR-0099.md").write_text(
        "---\nstatus: accepted\n---\n# ADR-0099\n", encoding="utf-8"
    )
    loaded = _load_valid_adr_ids(tmp_path)
    _require(loaded == {"ADR-0099"}, f"Expected only accepted ADR-0099, got {loaded}")

    # 7. Extra [files] entry claiming frozen_self_invention_debt outside runners MUST fail!
    doc_extra_debt = copy.deepcopy(base_doc)
    extra_debt_path = "scripts/unregistered_frozen_debt.py"
    doc_extra_debt["files"][extra_debt_path] = {
        "upstream": "custom-unregistered",
        "how": "integrate",
        "adr": "ADR-0057",
        "disposition": "frozen_self_invention_debt",
    }
    errs_extra_debt = validate_self_invention_debt_register(doc_extra_debt, REPO_ROOT, valid_adrs)
    _require(
        f"unregistered_frozen_debt_in_files:['{extra_debt_path}']" in errs_extra_debt,
        str(errs_extra_debt),
    )

    # 8. W115 P2-1: fictitious retired runner, invalid retired_loc, missing lane, dropped history.
    doc_fictitious = copy.deepcopy(base_doc)
    doc_fictitious["self_invention_debt_register"]["retired_runners"].append(
        {
            "path": "evals/never_registered.py",
            "adr": "ADR-0055",
            "status": "retired_deleted",
            "retired_from_lane": "eval_and_durable_agent",
            "retired_loc": -1,
        }
    )
    errs_fict = validate_self_invention_debt_register(
        doc_fictitious,
        REPO_ROOT,
        valid_adrs,
        base_debt_register=copy.deepcopy(base_doc["self_invention_debt_register"]),
        require_base=True,
    )
    _require(
        "retired_runner_not_in_base_active:['evals/never_registered.py']" in errs_fict,
        str(errs_fict),
    )
    _require(
        "retired_runner_invalid_loc:evals/never_registered.py:-1" in errs_fict,
        str(errs_fict),
    )
    for bad_loc in (0, True):
        doc_bad_loc = copy.deepcopy(base_doc)
        doc_bad_loc["self_invention_debt_register"]["retired_runners"][0]["retired_loc"] = bad_loc
        errs_bad_loc = validate_self_invention_debt_register(doc_bad_loc, REPO_ROOT, valid_adrs)
        _require(
            f"retired_runner_invalid_loc:{retired_router}:{bad_loc!r}" in errs_bad_loc,
            str(errs_bad_loc),
        )
    doc_no_lane = copy.deepcopy(base_doc)
    doc_no_lane["self_invention_debt_register"]["retired_runners"][0].pop("retired_from_lane")
    errs_no_lane = validate_self_invention_debt_register(doc_no_lane, REPO_ROOT, valid_adrs)
    _require(
        f"retired_runner_missing_lane:{retired_router}" in errs_no_lane,
        str(errs_no_lane),
    )
    doc_dropped = copy.deepcopy(base_doc)
    doc_dropped["self_invention_debt_register"]["retired_runners"] = []
    errs_dropped = validate_self_invention_debt_register(
        doc_dropped,
        REPO_ROOT,
        valid_adrs,
        base_debt_register=copy.deepcopy(base_doc["self_invention_debt_register"]),
        require_base=True,
    )
    _require(
        "retired_runner_history_dropped:['evals/banked_api_failover.py', "
        f"'{retired_router}', 'evals/tiers_review_policy.py']" in errs_dropped,
        str(errs_dropped),
    )

    # 9. W126 banned-distribution parity, static Compose/systemd network & Alpaca URL self-tests.
    _assert_w126_firewall_and_network_self_tests(tmp_path)


@pytest.mark.parametrize(
    ("repo_slug", "pkg_token"),
    [(slug, tokens[0]) for slug, tokens in sorted(FIREWALLED_PR_REVIEW_FRAMEWORKS.items())],
)
def test_w63_negative_firewalled_pr_review_frameworks_blocked_in_deps(
    repo_slug: str, pkg_token: str
) -> None:
    """Negative test: introducing any of the 9 firewalled PR review frameworks fails the gate."""
    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    clean_pyproject = '[project]\nname = "demo"\ndependencies = ["pydantic>=2.0"]\n'
    clean_uv_lock = 'version = 1\n\n[[package]]\nname = "pydantic"\nversion = "2.14.4"\n'

    _require(
        validate_pr_review_ecosystem_firewall(upstream_doc, clean_pyproject, clean_uv_lock) == [],
        "Clean fixture unexpectedly failed firewall check",
    )

    # 1. Inject via pyproject.toml package name
    bad_pyproject_pkg = f'[project]\nname = "demo"\ndependencies = ["{pkg_token}>=0.1.0"]\n'
    errs_py_pkg = validate_pr_review_ecosystem_firewall(
        upstream_doc, bad_pyproject_pkg, clean_uv_lock
    )
    _require(
        f"firewalled_pr_review_framework_in_pyproject:{repo_slug}" in errs_py_pkg,
        str(errs_py_pkg),
    )

    # 2. Inject via uv.lock git source URL
    bad_lock_git = (
        'version = 1\n\n[[package]]\nname = "custom-dep"\nversion = "0.1.0"\n'
        f'source = {{ git = "https://github.com/{repo_slug}.git" }}\n'
    )
    errs_lock_git = validate_pr_review_ecosystem_firewall(
        upstream_doc, clean_pyproject, bad_lock_git
    )
    _require(
        f"firewalled_pr_review_framework_in_uv_lock:{repo_slug}" in errs_lock_git,
        str(errs_lock_git),
    )

    # 3. Inject via GitHub Actions workflow reference
    errs_wf = validate_pr_review_ecosystem_firewall(
        upstream_doc,
        clean_pyproject,
        clean_uv_lock,
        workflow_texts={"review.yml": f"steps:\n  - uses: {repo_slug}@main\n"},
    )
    _require(
        f"firewalled_pr_review_framework_in_workflow:review.yml:{repo_slug}" in errs_wf,
        str(errs_wf),
    )


def _init_git_repo(repo: Path) -> str:
    """Initialize a clean local git repo for adversarial provenance tests."""
    git_exe = shutil.which("git")
    _require(git_exe is not None, "git executable required")
    if git_exe is None:  # pragma: no cover
        raise AssertionError("git executable missing")
    env = _clean_git_env()
    env["GIT_AUTHOR_NAME"] = "w7-r6-test"
    env["GIT_AUTHOR_EMAIL"] = "w7-r6-test@example.invalid"
    env["GIT_COMMITTER_NAME"] = "w7-r6-test"
    env["GIT_COMMITTER_EMAIL"] = "w7-r6-test@example.invalid"
    subprocess.run([git_exe, "-C", str(repo), "init", "-q"], check=True, env=env)
    return git_exe


def test_w7_r6_p1_5_executable_init_py_rhs_and_annotation_cannot_bypass_provenance(
    tmp_path: Path,
) -> None:
    """P1-5: executable RHS or annotation in __init__.py MUST NOT qualify as boilerplate."""
    adversarial_cases = {
        "call_in_all_list": "__all__ = [run()]\n",
        "call_in_all_tuple": "__all__ = (run(),)\n",
        "name_in_all_list": "__all__ = [dynamic_name]\n",
        "binop_in_all_list": '__all__ = ["a" + "b"]\n',
        "starred_in_all_list": "__all__ = [*run()]\n",
        "nested_list_in_all": "__all__ = [[run()]]\n",
        "call_in_version_rhs": "__version__ = run()\n",
        "call_in_version_annotation": '__version__: run() = "1"\n',
        "call_in_bare_annotation": "__version__: run()\n",
        "call_inside_subscript_annotation": '__version__: list[run()] = "1"\n',
        "call_inside_union_annotation": '__version__: str | run() = "1"\n',
        "walrus_in_annotation": '__version__: (x := run()) = "1"\n',
        "fstring_in_annotation": '__version__: f"{run()}" = "1"\n',
        "lambda_in_annotation": '__version__: (lambda: "1") = "1"\n',
        "comp_in_annotation": '__version__: [run() for _ in (1,)] = "1"\n',
        "non_name_attr_in_annotation": '__version__: "".__class__ = "1"\n',
        "static_ann_exec_rhs": "__all__: list[str] = [run()]\n",
    }
    for case_name, source in adversarial_cases.items():
        init_path = tmp_path / case_name / "__init__.py"
        init_path.parent.mkdir(parents=True, exist_ok=True)
        init_path.write_text(source, encoding="utf-8")
        _require(
            not _is_boilerplate_init_py(init_path),
            f"P1-5 bypass: {case_name} ({source!r}) falsely treated as boilerplate",
        )

    # Missing file on disk must fail closed (not treated as boilerplate).
    _require(
        not _is_boilerplate_init_py(tmp_path / "missing" / "__init__.py"),
        "Missing __init__.py must fail closed as non-boilerplate",
    )

    # Pure static literal + static type annotation boilerplate remains exempt.
    static_init = tmp_path / "static_ok" / "__init__.py"
    static_init.parent.mkdir(parents=True, exist_ok=True)
    static_init.write_text(
        '"""Static package."""\n'
        "from __future__ import annotations\n"
        "import typing\n"
        '__version__: str = "1.0.0"\n'
        '__all__: typing.Final[tuple[str, ...]] = ("a", "b")\n',
        encoding="utf-8",
    )
    _require(
        _is_boilerplate_init_py(static_init),
        "Pure static boilerplate __init__.py should remain exempt",
    )

    # End-to-end discovery + provenance gate catches both primary audit counterexamples.
    repo = tmp_path / "repo_p1_5"
    repo.mkdir()
    exec_rhs_rel = "evals/exec_rhs_pkg/__init__.py"
    exec_ann_rel = "scripts/exec_ann_pkg/__init__.py"
    static_rel = "src/static_pkg/__init__.py"
    for rel, body in (
        (exec_rhs_rel, "__all__ = [run()]\n"),
        (exec_ann_rel, '__version__: run() = "1"\n'),
        (static_rel, '"""pkg"""\n__version__: str | None = None\n__all__: list[str] = ["x"]\n'),
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    git_exe = _init_git_repo(repo)
    subprocess.run([git_exe, "-C", str(repo), "add", "."], check=True, env=_clean_git_env())

    discovered = discover_tracked_provenance_files(repo)
    _require(exec_rhs_rel in discovered, f"Executable RHS __init__.py missed: {discovered}")
    _require(exec_ann_rel in discovered, f"Executable annotation __init__.py missed: {discovered}")
    _require(
        static_rel not in discovered, f"Static boilerplate __init__.py not exempt: {discovered}"
    )

    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)
    cov_errors = validate_provenance_coverage(discovered, upstream_doc, valid_adrs)
    _require(f"unmapped_tracked_file:{exec_rhs_rel}" in cov_errors, str(cov_errors))
    _require(f"unmapped_tracked_file:{exec_ann_rel}" in cov_errors, str(cov_errors))


def test_w7_r6_p1_6_non_ascii_and_quoted_tracked_paths_discovered_via_nul_delimited_git(
    tmp_path: Path,
) -> None:
    """P1-6: git ls-files -z discovers non-ASCII paths (e.g. scripts/café.py) without C-quoting."""
    repo = tmp_path / "repo_p1_6"
    repo.mkdir()

    cafe_py = "scripts/caf\u00e9.py"
    naive_py = "evals/na\u00efve_runner.py"
    cafe_exec_init = "scripts/caf\u00e9/__init__.py"
    cafe_static_init = "src/caf\u00e9_pkg/__init__.py"

    for rel, body in (
        (cafe_py, "# unmapped non-ASCII script\n"),
        (naive_py, "# unmapped non-ASCII eval\n"),
        (cafe_exec_init, "__all__ = [run()]\n"),
        (cafe_static_init, '"""café pkg"""\n__all__ = ["ok"]\n'),
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    git_exe = _init_git_repo(repo)
    env = _clean_git_env()
    # Explicitly force core.quotePath=true to prove -z bypasses git octal/C-quoting.
    subprocess.run(
        [git_exe, "-C", str(repo), "config", "core.quotePath", "true"],
        check=True,
        env=env,
    )
    subprocess.run([git_exe, "-C", str(repo), "add", "."], check=True, env=env)

    discovered = discover_tracked_provenance_files(repo)
    _require(cafe_py in discovered, f"Non-ASCII path {cafe_py!r} missed: {discovered}")
    _require(naive_py in discovered, f"Non-ASCII path {naive_py!r} missed: {discovered}")
    _require(
        cafe_exec_init in discovered,
        f"Non-ASCII executable __init__.py missed: {discovered}",
    )
    _require(
        cafe_static_init not in discovered,
        f"Non-ASCII static boilerplate __init__.py should remain exempt: {discovered}",
    )
    _require(
        all('"' not in p and "\\303" not in p for p in discovered),
        f"Quoted path leaked into discovery output: {discovered}",
    )

    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)
    cov_errors = validate_provenance_coverage(discovered, upstream_doc, valid_adrs)
    _require(f"unmapped_tracked_file:{cafe_py}" in cov_errors, str(cov_errors))
    _require(f"unmapped_tracked_file:{naive_py}" in cov_errors, str(cov_errors))
    _require(f"unmapped_tracked_file:{cafe_exec_init}" in cov_errors, str(cov_errors))


def test_w7_r6_p1_7_pr_review_firewall_blocks_build_system_requires_and_workflow_run_steps() -> (
    None
):
    """P1-7: firewall blocks [build-system].requires and workflow run: invocations."""
    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    clean_pyproject = (
        '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n\n'
        '[project]\nname = "demo"\ndependencies = ["pydantic>=2.0"]\n'
    )
    clean_uv_lock = 'version = 1\n\n[[package]]\nname = "pydantic"\nversion = "2.14.4"\n'

    # 1. [build-system] requires = ["pr-agent"] and normalized underscore/version variants
    for bad_req, expected_slug in (
        ("pr-agent", "The-PR-Agent/pr-agent"),
        ("PR_Agent>=0.2.0", "The-PR-Agent/pr-agent"),
        ("kodus-ai", "kodustech/kodus-ai"),
        ("qodo-merge[cli]", "The-PR-Agent/pr-agent"),
    ):
        bad_pyproject = (
            f'[build-system]\nrequires = ["hatchling", "{bad_req}"]\n'
            'build-backend = "hatchling.build"\n'
        )
        errs = validate_pr_review_ecosystem_firewall(upstream_doc, bad_pyproject, clean_uv_lock)
        _require(
            f"firewalled_pr_review_framework_in_pyproject:{expected_slug}" in errs,
            f"Expected [build-system].requires block for {bad_req!r}, got: {errs}",
        )

    # 2. Workflow run: invocations (uvx, uv tool run, pip install, npx, bunx, --with=...)
    workflow_cases = (
        ("uvx-pr-agent.yml", "steps:\n  - run: uvx pr-agent\n", "The-PR-Agent/pr-agent"),
        (
            "uv-tool-run.yml",
            (
                "jobs:\n  review:\n    runs-on: ubuntu-latest\n    steps:\n"
                "      - run: |\n"
                "          set -euo pipefail\n"
                "          uv tool run --from pr_agent==0.2.0 pr-agent\n"
            ),
            "The-PR-Agent/pr-agent",
        ),
        (
            "uv-with-qodo.yml",
            "steps:\n  - run: uv run --with=pydantic,qodo-merge python -c 'print(1)'\n",
            "The-PR-Agent/pr-agent",
        ),
        (
            "pip-kodus.yml",
            "steps:\n  - run: pip install kodus-ai>=1.0\n",
            "kodustech/kodus-ai",
        ),
        (
            "npx-kodus.yml",
            "steps:\n  - run: npx @kodustech/kodus-ai@latest\n",
            "kodustech/kodus-ai",
        ),
        (
            "bunx-proval.yml",
            "steps:\n  - run: bunx proval\n",
            "seoes/proval",
        ),
    )
    for wf_name, wf_body, expected_slug in workflow_cases:
        errs = validate_pr_review_ecosystem_firewall(
            upstream_doc,
            clean_pyproject,
            clean_uv_lock,
            workflow_texts={wf_name: wf_body},
        )
        _require(
            f"firewalled_pr_review_framework_in_workflow:{wf_name}:{expected_slug}" in errs,
            f"Expected workflow run: block for {wf_name}, got: {errs}",
        )

    # 3. Extra entry declared in upstream-map.toml pr_review_ecosystem_firewall is also enforced
    extended_doc = copy.deepcopy(upstream_doc)
    extended_doc["rules"]["pr_review_ecosystem_firewall"].append(
        {
            "repo": "acme/shadow-reviewer",
            "license": "AGPL-3.0",
            "reason": "Synthetic extra firewalled reviewer",
        }
    )
    errs_ext_py = validate_pr_review_ecosystem_firewall(
        extended_doc,
        '[build-system]\nrequires = ["shadow-reviewer"]\n',
        clean_uv_lock,
    )
    _require(
        "firewalled_pr_review_framework_in_pyproject:acme/shadow-reviewer" in errs_ext_py,
        str(errs_ext_py),
    )
    errs_ext_wf = validate_pr_review_ecosystem_firewall(
        extended_doc,
        clean_pyproject,
        clean_uv_lock,
        workflow_texts={"ext.yml": "steps:\n  - run: uvx shadow-reviewer\n"},
    )
    _require(
        "firewalled_pr_review_framework_in_workflow:ext.yml:acme/shadow-reviewer" in errs_ext_wf,
        str(errs_ext_wf),
    )

    # 4. Malformed workflow YAML fails closed instead of silently skipping run: scanning
    errs_bad_yaml = validate_pr_review_ecosystem_firewall(
        upstream_doc,
        clean_pyproject,
        clean_uv_lock,
        workflow_texts={"broken.yml": "steps:\n  - run: [unclosed\n"},
    )
    _require("invalid_workflow_yaml:broken.yml" in errs_bad_yaml, str(errs_bad_yaml))

    # 5. Benign workflow tokens (e.g. approval/mirage/comments) must NOT false-positive
    benign_wf = (
        "jobs:\n  ci:\n    runs-on: ubuntu-latest\n    steps:\n"
        "      - run: |\n"
        "          # uvx pr-agent is banned\n"
        '          echo "approval granted for mirage review"\n'
    )
    errs_benign = validate_pr_review_ecosystem_firewall(
        upstream_doc,
        clean_pyproject,
        clean_uv_lock,
        workflow_texts={"benign.yml": benign_wf},
    )
    _require(errs_benign == [], f"Benign workflow falsely flagged: {errs_benign}")


def test_w7_r6_p2_5_base_debt_register_retrieval_failure_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-5: missing/unreadable base debt register MUST fail closed under enforcement."""
    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)

    # 1. Git repo without origin/main or main ref raises instead of returning None
    orphan_repo = tmp_path / "orphan_repo"
    orphan_repo.mkdir()
    _init_git_repo(orphan_repo)
    with pytest.raises(RuntimeError, match="base_debt_register_unavailable:"):
        _load_base_debt_register(orphan_repo)

    # 2. Base main branch whose upstream-map.toml lacks [self_invention_debt_register] raises
    no_reg_repo = tmp_path / "no_reg_repo"
    no_reg_repo.mkdir()
    git_exe = _init_git_repo(no_reg_repo)
    env = _clean_git_env()
    env["GIT_AUTHOR_NAME"] = "w7-r6-test"
    env["GIT_AUTHOR_EMAIL"] = "w7-r6-test@example.invalid"
    env["GIT_COMMITTER_NAME"] = "w7-r6-test"
    env["GIT_COMMITTER_EMAIL"] = "w7-r6-test@example.invalid"
    (no_reg_repo / "upstream-map.toml").write_text("[rules]\n", encoding="utf-8")
    subprocess.run(
        [git_exe, "-C", str(no_reg_repo), "checkout", "-q", "-b", "main"], check=True, env=env
    )
    subprocess.run(
        [git_exe, "-C", str(no_reg_repo), "add", "upstream-map.toml"], check=True, env=env
    )
    subprocess.run(
        [git_exe, "-C", str(no_reg_repo), "commit", "-q", "-m", "init"], check=True, env=env
    )
    with pytest.raises(RuntimeError, match="missing_self_invention_debt_register"):
        _load_base_debt_register(no_reg_repo)

    # 3. Missing git executable raises instead of returning None
    with monkeypatch.context() as mp:
        mp.setattr(shutil, "which", lambda _name: None)
        with pytest.raises(RuntimeError, match="git_executable_missing"):
            _load_base_debt_register(REPO_ROOT)

    # 4. Passing base_debt_register=None under enforcement reports failure (never [])
    errs_missing_base = validate_self_invention_debt_register(
        upstream_doc, REPO_ROOT, valid_adrs, base_debt_register=None
    )
    _require("missing_base_debt_register" in errs_missing_base, str(errs_missing_base))

    # 5. Malformed base debt register fails closed instead of silently skipping checks
    errs_malformed_base = validate_self_invention_debt_register(
        upstream_doc,
        REPO_ROOT,
        valid_adrs,
        base_debt_register={"ratchet_cap": "9", "runners": "not-a-list"},
    )
    _require("invalid_base_debt_ratchet_cap:'9'" in errs_malformed_base, str(errs_malformed_base))
    _require("invalid_base_debt_runners" in errs_malformed_base, str(errs_malformed_base))

    # 6. Live repo enforcement test fails closed if base retrieval raises OR returns None
    with monkeypatch.context() as mp:
        mp.setattr(
            f"{__name__}._load_base_debt_register",
            lambda _root: (_ for _ in ()).throw(RuntimeError("base_debt_register_unavailable:sim")),
        )
        with pytest.raises(RuntimeError, match="base_debt_register_unavailable:sim"):
            test_w63_live_repo_zero_self_invention_provenance_gate_passes()

    with monkeypatch.context() as mp:
        mp.setattr(f"{__name__}._load_base_debt_register", lambda _root: None)
        with pytest.raises(AssertionError, match="Base debt register"):
            test_w63_live_repo_zero_self_invention_provenance_gate_passes()


def test_w7_r7_p1_d_boilerplate_init_blocks_arbitrary_subscripts_and_shadowed_typing(
    tmp_path: Path,
) -> None:
    """P1-D: __init__.py boilerplate rejects arbitrary/shadowed subscripts and user names."""
    adversarial_cases = {
        "bare_probe_subscript": "__all__: Probe[42] = []\n",
        "imported_probe_subscript": "from evil import Probe\n__all__: Probe[42] = []\n",
        "shadowed_final_import": "from evil import Final\n__all__: Final[list[str]] = []\n",
        "shadowed_final_with_future": (
            "from __future__ import annotations\n"
            "from evil import Final\n"
            "__all__: Final[list[str]] = []\n"
        ),
        "shadowed_typing_module": (
            "import evil as typing\n__all__: typing.Final[list[str]] = []\n"
        ),
        "relative_typing_import": "from .typing import Final\n__all__: Final[list[str]] = []\n",
        "shadowed_builtin_list": "from evil import list\n__all__: list[str] = []\n",
        "shadowed_builtin_str_in_slice": "from evil import str\n__all__: list[str] = []\n",
        "shadowed_builtin_str_in_union": ("from evil import str\n__version__: str | None = None\n"),
        "user_name_in_slice": "from evil import Probe\n__all__: list[Probe] = []\n",
        "user_name_bare_annotation": 'from evil import Probe\n__version__: Probe = "1"\n',
        "user_name_in_union": "from evil import Probe\n__version__: Probe | None = None\n",
        "unsafe_star_import_shadowing": "from evil import *\n__all__: list[str] = []\n",
        "typing_non_generic_aliased_to_final": (
            "from typing import cast as Final\n__all__: Final[list[str]] = []\n"
        ),
        "call_inside_typing_final_slice": (
            "from typing import Final\n__all__: Final[run()] = []\n"
        ),
        "nested_probe_inside_typing_final": (
            "from typing import Final\n__all__: Final[Probe[42]] = []\n"
        ),
        "chained_subscript_on_generic": (
            "from typing import Final\n__all__: Final[list[str]][0] = []\n"
        ),
        "shadowed_collections_module": (
            "import evil as collections\n__all__: collections.abc.Sequence[str] = ()\n"
        ),
        "unimported_final_fails_closed": '__all__: Final[list[str]] = ["a"]\n',
        "slice_node_inside_builtin_subscript": "__all__: list[1:2] = []\n",
        "unimported_typing_attr_fails_closed": '__all__: typing.Final[list[str]] = ["a"]\n',
    }
    for case_name, source in adversarial_cases.items():
        init_path = tmp_path / "neg" / case_name / "__init__.py"
        init_path.parent.mkdir(parents=True, exist_ok=True)
        init_path.write_text(source, encoding="utf-8")
        _require(
            not _is_boilerplate_init_py(init_path),
            f"P1-D bypass: {case_name} ({source!r}) falsely treated as boilerplate",
        )

    positive_cases = {
        "typing_final_list_str": 'from typing import Final\n__all__: Final[list[str]] = ["a"]\n',
        "typing_module_final_tuple": (
            "import typing\n__all__: typing.Final[tuple[str, ...]] = ('a', 'b')\n"
        ),
        "collections_abc_from_import": (
            'from collections.abc import Sequence\n__all__: Sequence[str] = ("a",)\n'
        ),
        "collections_abc_dotted": (
            'import collections.abc\n__all__: collections.abc.Sequence[str] = ("a",)\n'
        ),
        "typing_annotated_literal": (
            "from typing import Annotated, Literal\n"
            '__version__: Annotated[Literal["1.0.0"], "semver"] = "1.0.0"\n'
        ),
        "typing_optional_str": "from typing import Optional\n__version__: Optional[str] = None\n",
    }
    for case_name, source in positive_cases.items():
        init_path = tmp_path / "pos" / case_name / "__init__.py"
        init_path.parent.mkdir(parents=True, exist_ok=True)
        init_path.write_text(source, encoding="utf-8")
        _require(
            _is_boilerplate_init_py(init_path),
            f"P1-D false positive: valid static boilerplate {case_name} rejected",
        )

    # End-to-end discovery + provenance coverage check for P1-D counterexamples.
    repo = tmp_path / "repo_p1_d"
    repo.mkdir()
    probe_rel = "evals/probe_sub/__init__.py"
    evil_final_rel = "scripts/evil_final/__init__.py"
    valid_final_rel = "src/valid_final/__init__.py"
    for rel, body in (
        (probe_rel, "from evil import Probe\n__all__: Probe[42] = []\n"),
        (evil_final_rel, "from evil import Final\n__all__: Final[list[str]] = []\n"),
        (valid_final_rel, 'from typing import Final\n__all__: Final[list[str]] = ["a"]\n'),
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    git_exe = _init_git_repo(repo)
    subprocess.run([git_exe, "-C", str(repo), "add", "."], check=True, env=_clean_git_env())

    discovered = discover_tracked_provenance_files(repo)
    _require(probe_rel in discovered, f"Probe[42] __init__.py missed: {discovered}")
    _require(evil_final_rel in discovered, f"evil Final __init__.py missed: {discovered}")
    _require(
        valid_final_rel not in discovered,
        f"Valid typing.Final boilerplate __init__.py not exempt: {discovered}",
    )

    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)
    cov_errors = validate_provenance_coverage(discovered, upstream_doc, valid_adrs)
    _require(f"unmapped_tracked_file:{probe_rel}" in cov_errors, str(cov_errors))
    _require(f"unmapped_tracked_file:{evil_final_rel}" in cov_errors, str(cov_errors))


def test_w7_r7_p1_e_workflow_run_firewall_does_not_truncate_at_quoted_hash() -> None:
    """P1-E: quoted/escaped `#` in workflow `run:` MUST NOT hide firewalled commands."""
    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    clean_pyproject = '[project]\nname = "demo"\ndependencies = ["pydantic>=2.0"]\n'
    clean_uv_lock = 'version = 1\n\n[[package]]\nname = "pydantic"\nversion = "2.14.4"\n'

    # Direct tokenizer checks on primary P1-E counterexamples.
    _require(
        "pr-agent" in _extract_workflow_run_tokens("echo 'x # y'; uvx pr-agent"),
        "Single-quoted `#` hid `uvx pr-agent`",
    )
    _require(
        "pr-agent" in _extract_workflow_run_tokens('echo "a # b" && uvx pr-agent'),
        "Double-quoted `#` hid `uvx pr-agent`",
    )

    adversarial_workflows = (
        (
            "single-quoted-hash-block.yml",
            "steps:\n  - run: |\n      echo 'x # y'; uvx pr-agent\n",
            "The-PR-Agent/pr-agent",
        ),
        (
            "single-quoted-hash-inline.yml",
            "steps:\n  - run: \"echo 'x # y'; uvx pr-agent\"\n",
            "The-PR-Agent/pr-agent",
        ),
        (
            "double-quoted-hash.yml",
            'steps:\n  - run: |\n      echo "a # b" && uvx pr-agent\n',
            "The-PR-Agent/pr-agent",
        ),
        (
            "escaped-dquote-before-hash.yml",
            'steps:\n  - run: |\n      echo "a \\" # b" && uvx pr-agent\n',
            "The-PR-Agent/pr-agent",
        ),
        (
            "nested-cmdsub-dquote-hash.yml",
            'steps:\n  - run: |\n      echo "x $(echo "a # b") # y" && uvx pr-agent\n',
            "The-PR-Agent/pr-agent",
        ),
        (
            "escaped-unquoted-hash.yml",
            "steps:\n  - run: |\n      echo \\# ; uvx pr-agent\n",
            "The-PR-Agent/pr-agent",
        ),
        (
            "ansi-c-quoted-hash.yml",
            "steps:\n  - run: |\n      echo $'a \\' # b'; uvx pr-agent\n",
            "The-PR-Agent/pr-agent",
        ),
        (
            "comment-trailing-backslash.yml",
            "steps:\n  - run: |\n      # innocent comment \\\n      uvx pr-agent\n",
            "The-PR-Agent/pr-agent",
        ),
        (
            "egg-fragment-hash.yml",
            (
                "steps:\n  - run: |\n"
                "      pip install git+https://example.com/org/repo.git#egg=pr-agent\n"
            ),
            "The-PR-Agent/pr-agent",
        ),
        (
            "param-expansion-hash.yml",
            "steps:\n  - run: |\n      echo ${foo#bar} && uvx pr-agent\n",
            "The-PR-Agent/pr-agent",
        ),
        (
            "quote-concat-token.yml",
            'steps:\n  - run: |\n      uvx pr"-"agent\n',
            "The-PR-Agent/pr-agent",
        ),
        (
            "line-continuation-split-token.yml",
            "steps:\n  - run: |\n      uvx pr-\\\nagent\n",
            "The-PR-Agent/pr-agent",
        ),
    )
    for wf_name, wf_body, expected_slug in adversarial_workflows:
        errs = validate_pr_review_ecosystem_firewall(
            upstream_doc,
            clean_pyproject,
            clean_uv_lock,
            workflow_texts={wf_name: wf_body},
        )
        _require(
            f"firewalled_pr_review_framework_in_workflow:{wf_name}:{expected_slug}" in errs,
            f"P1-E bypass in {wf_name}: expected firewall hit for {expected_slug}, got {errs}",
        )

    # Real comments AFTER balanced quotes (including escaped trailing backslash) still strip.
    benign_workflows = {
        "trailing-comment-after-dquote.yml": (
            'steps:\n  - run: |\n      echo "a # b" # uvx pr-agent is banned\n'
        ),
        "trailing-comment-after-squote.yml": (
            "steps:\n  - run: |\n      echo 'x # y' # uvx pr-agent is banned\n"
        ),
        "escaped-backslash-closes-dquote.yml": (
            'steps:\n  - run: |\n      echo "a \\\\" # uvx pr-agent is banned\n'
        ),
    }
    errs_benign = validate_pr_review_ecosystem_firewall(
        upstream_doc,
        clean_pyproject,
        clean_uv_lock,
        workflow_texts=benign_workflows,
    )
    _require(errs_benign == [], f"Benign commented workflows falsely flagged: {errs_benign}")


def test_w7_r7_p2_c_git_ls_files_raw_bytes_preserves_cr_vs_lf_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-C: git ls-files -z runs in raw bytes mode so `\\r` and `\\n` paths stay distinct."""
    observed_kwargs: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        observed_kwargs.clear()
        observed_kwargs.update(kwargs)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=b"scripts/a\rb.py\x00scripts/a\nb.py\x00scripts/raw_\xff.py\x00",
            stderr=b"",
        )

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", _fake_run)
        discovered = discover_tracked_provenance_files(tmp_path)

    _require(
        observed_kwargs.get("text") is False,
        f"Expected text=False for raw bytes git ls-files -z, got: {observed_kwargs}",
    )
    _require(
        "encoding" not in observed_kwargs and "errors" not in observed_kwargs,
        f"encoding/errors must not be passed with text=False: {observed_kwargs}",
    )
    _require(
        "universal_newlines" not in observed_kwargs,
        f"universal_newlines must not be passed: {observed_kwargs}",
    )
    _require(
        discovered == ["scripts/a\nb.py", "scripts/a\rb.py", "scripts/raw_\udcff.py"],
        f"Expected distinct LF/CR/surrogate paths, got: {discovered!r}",
    )

    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)
    cov_errors = validate_provenance_coverage(discovered, upstream_doc, valid_adrs)
    _require("unmapped_tracked_file:scripts/a\rb.py" in cov_errors, str(cov_errors))
    _require("unmapped_tracked_file:scripts/a\nb.py" in cov_errors, str(cov_errors))
    _require("unmapped_tracked_file:scripts/raw_\udcff.py" in cov_errors, str(cov_errors))

    # Non-zero exit with raw bytes stderr fails closed with clean decoded message.
    def _fake_fail_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=128,
            stdout=b"",
            stderr=b"fatal: not a git repository\xff\n",
        )

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", _fake_fail_run)
        with pytest.raises(AssertionError, match=r"git ls-files failed \(rc=128\)"):
            discover_tracked_provenance_files(tmp_path)


def test_w7_r8_p1_03_unquoted_cmdsub_hash_suffix_does_not_hide_pr_agent() -> None:
    """R8 P1-03: `echo $(printf x)#tag; uvx pr-agent` must not treat `#tag; ...` as a comment."""
    tokens = _extract_workflow_run_tokens("echo $(printf x)#tag; uvx pr-agent")
    _require("pr-agent" in tokens, f"Unquoted $(...)#tag hid pr-agent! tokens={tokens}")

    tokens_nested = _extract_workflow_run_tokens(
        "echo $(echo $(printf y))#suffix && pip install pr-agent"
    )
    _require(
        "pr-agent" in tokens_nested,
        f"Nested $(...)#suffix hid pr-agent! tokens={tokens_nested}",
    )
