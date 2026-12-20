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
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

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


def _is_custom_dashboard_asset(path: str) -> bool:
    """Return True for hand-written web assets disallowed under src/ or scripts/."""
    custom_exts = (".html", ".htm", ".css", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
    return path.lower().endswith(custom_exts)


class _ComposeSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader subclass honoring Compose !override / !reset tags safely."""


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


def _expand_compose_ports(pub_raw: Any) -> list[int | str]:
    """Expand Compose published port or range (e.g. '4000-4002'), failing closed on unresolved."""
    if isinstance(pub_raw, int) and not isinstance(pub_raw, bool):
        return [pub_raw]
    text = str(pub_raw or "").strip()
    if text.isdigit():
        return [int(text)]
    rng = re.fullmatch(r"(\d+)-(\d+)", text)
    if rng:
        lo, hi = int(rng.group(1)), int(rng.group(2))
        if 0 <= lo <= hi and (hi - lo) <= 1024:
            return list(range(lo, hi + 1))
    return [f"<unresolved-port:{text}>"]


def _resolve_shell_defaults(text: str) -> str:
    """Resolve ${VAR:-default} / ${VAR-default} expressions to their fallback values."""
    pat = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*:-?([^{}]*)\}")
    prev = None
    cur = text
    while cur != prev:
        prev = cur
        cur = pat.sub(r"\1", cur)
    return cur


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


def _extract_compose_network_evidence(
    repo_root: Path,
) -> tuple[list[int | str], list[str], list[str]]:
    """Parse ALL docker/**/compose*.yml port bindings (incl. FINOS overlays) and resolved URLs."""
    bound_ports: list[int | str] = []
    bind_hosts: list[str] = []
    endpoints: list[str] = []
    url_re = re.compile(r"(?:https?|wss?|tcp)://[^\s'\",;\]})]+", re.IGNORECASE)

    compose_files = sorted((repo_root / "docker").rglob("compose*.yml"))
    _require(bool(compose_files), "expected docker/**/compose*.yml launch surfaces")
    for compose_path in compose_files:
        # _ComposeSafeLoader inherits strictly from yaml.SafeLoader (seq/map/scalar only).
        doc = yaml.load(compose_path.read_text(encoding="utf-8"), Loader=_ComposeSafeLoader) or {}  # noqa: S506
        if not isinstance(doc, dict):
            continue
        for raw_str in _iter_yaml_strings(doc):
            resolved = _resolve_shell_defaults(raw_str)
            endpoints.extend(url_re.findall(resolved))
        for svc_name, svc_cfg in (doc.get("services") or {}).items():
            if not isinstance(svc_cfg, dict):
                continue
            for entry in svc_cfg.get("ports") or []:
                if isinstance(entry, dict):
                    host_ip = str(entry.get("host_ip") or "").strip()
                    bind_hosts.append(host_ip if host_ip else f"<unspecified:{svc_name}>")
                    bound_ports.extend(_expand_compose_ports(entry.get("published")))
                elif isinstance(entry, str):
                    spec = entry.split("/", 1)[0].strip()
                    parts = spec.rsplit(":", 2)
                    if len(parts) == 3:
                        host_ip, pub_str, _ = parts
                        bind_hosts.append(host_ip.strip("[]") or f"<unspecified:{svc_name}>")
                        bound_ports.extend(_expand_compose_ports(pub_str))
                    else:
                        bind_hosts.append(f"<unspecified:{svc_name}>")
                        bound_ports.extend(_expand_compose_ports(parts[0]))
                else:
                    bind_hosts.append(f"<malformed:{svc_name}>")

    env_example = repo_root / ".env.example"
    if env_example.is_file():
        for line in env_example.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            endpoints.extend(url_re.findall(_resolve_shell_defaults(stripped)))
    return bound_ports, bind_hosts, sorted(set(endpoints))


def _extract_systemd_dashboard_bindings(repo_root: Path) -> tuple[list[str], list[int | str]]:
    """Require one resolved --host and --port per governed systemd dashboard ExecStart."""
    hosts: list[str] = []
    ports: list[int | str] = []
    for svc_rel in (
        "ops/systemd/tier0-openbb-odp.service",
        "docker/systemd/tier0-marimo-workbench.service",
    ):
        svc_text = (repo_root / svc_rel).read_text(encoding="utf-8")
        exec_lines = [
            ln.strip() for ln in svc_text.splitlines() if ln.strip().startswith("ExecStart=")
        ]
        exec_text = "\n".join(exec_lines)
        h_matches = re.findall(r"--host(?:=|\s+)([^\s'\"\\]+)", exec_text)
        hosts.append(h_matches[0] if len(h_matches) == 1 else f"<missing-or-ambiguous:{svc_rel}>")
        p_matches = re.findall(r"--port(?:=|\s+)([^\s'\"\\]+)", exec_text)
        if len(p_matches) == 1 and p_matches[0].isdigit():
            ports.append(int(p_matches[0]))
        else:
            ports.append(f"<missing-or-ambiguous-port:{svc_rel}>")
    return hosts, ports


def _probe_lossless_coverage_offline() -> tuple[int, int]:
    """Run real execution.build_lossless_coverage_record on protected + uncovered offline stubs."""
    from tier0_sota.live import execution

    now = datetime.now(UTC)
    with tempfile.TemporaryDirectory() as td:
        lane = SimpleNamespace(
            account="ALPACA_PA1",
            environment="PAPER",
            duckdb_path=Path(td) / "probe.duckdb",
            trading_client=None,
            rate_budget=SimpleNamespace(max_rpm=1000, exit_reserve_rpm=100, _timestamps=()),
        )
        farm = SimpleNamespace(
            lanes={"ALPACA_PA1": lane},
            environment="PAPER",
            autonomous_opt_in=False,
            required_accounts=("ALPACA_PA1",),
        )
        positions = {
            "ALPACA_PA1": {
                "NVDA": SimpleNamespace(
                    symbol="NVDA", qty="10", side="long", current_price="100.00"
                )
            }
        }
        stop_order = SimpleNamespace(
            id="stop-probe-1",
            symbol="NVDA",
            side="sell",
            order_type="stop",
            time_in_force="gtc",
            status="new",
            qty="10",
            filled_qty="0",
            stop_price="98.00",
        )
        protected_rec = execution.build_lossless_coverage_record(
            cast("Any", farm),
            {},
            positions,
            session="RTH",
            now_utc=now,
            last_feed_trade={},
            open_orders={"ALPACA_PA1": [stop_order]},
        )
        uncovered_rec = execution.build_lossless_coverage_record(
            cast("Any", farm),
            {},
            positions,
            session="RTH",
            now_utc=now,
            last_feed_trade={},
            open_orders={"ALPACA_PA1": []},
        )
        return int(protected_rec["unprotected_shares_count"]), int(
            uncovered_rec["unprotected_shares_count"]
        )


def _verify_compounding_behavior_offline(
    repo_root: Path,
) -> tuple[bool, bool, bool, bool, dict[str, Any]]:
    """Invoke real run_compounding_reflection(offline=True) and generated feedback policy."""
    from scripts.run_compounding_reflection import run_compounding_reflection

    from tier0_sota.live.compounding_feedback import evaluate_symbol_feedback_gate

    reflection_doc = repo_root / "docs/COMPOUNDING_SELF_REFLECTION_LOOP.md"
    _require(
        reflection_doc.is_file() and reflection_doc.stat().st_size > 0,
        "docs/COMPOUNDING_SELF_REFLECTION_LOOP.md missing or empty",
    )

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        fresh_ts = datetime.now(UTC).isoformat()
        (tmp_dir / "paper_farm_live_performance_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "tier0.paper-farm-live-performance.v1",
                    "as_of_utc": fresh_ts,
                    "generated_at_utc": fresh_ts,
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "summary": {
                        "combined_equity_usd": 1_500_000.0,
                        "realized_pnl_usd": -25_000.0,
                        "profit_factor": 0.54,
                        "expectancy_usd": -117.6,
                        "win_rate": 0.42,
                        "avg_win_usd": 326.8,
                        "avg_loss_usd": -472.9,
                    },
                    "per_lane": {
                        "ALPACA_PA1": {
                            "per_symbol_roundtrip_pnl": {
                                "ANDD": {
                                    "symbol": "ANDD",
                                    "roundtrips": 3,
                                    "win_count": 0,
                                    "loss_count": 3,
                                    "win_rate": 0.0,
                                    "realized_pnl_usd": -9307.81,
                                },
                                "NVDA": {
                                    "symbol": "NVDA",
                                    "roundtrips": 8,
                                    "win_count": 6,
                                    "loss_count": 2,
                                    "win_rate": 0.75,
                                    "profit_factor": 2.4,
                                    "realized_pnl_usd": 4200.0,
                                },
                            }
                        }
                    },
                    "live_1share_performance": {
                        "present": True,
                        "realized_pnl_usd": -2125.0,
                        "profit_factor": 0.22,
                        "expectancy_usd": -15.2,
                        "win_rate": 0.40,
                        "avg_win_usd": 11.0,
                        "avg_loss_usd": -33.4,
                        "per_symbol_roundtrip_pnl": {
                            "ANT": {
                                "symbol": "ANT",
                                "roundtrips": 40,
                                "win_count": 10,
                                "loss_count": 30,
                                "win_rate": 0.25,
                                "realized_pnl_usd": -2253.56,
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        rep = run_compounding_reflection(offline=True, manifest_dir=tmp_dir)
        policy_path = tmp_dir / "compounding_feedback_policy_manifest.json"
        policy_exists = policy_path.is_file()
        gen_policy = json.loads(policy_path.read_text(encoding="utf-8")) if policy_exists else {}

    sb = rep.get("compounding_improvement_scoreboard") or {}
    live_ref = (rep.get("dspy") or {}).get("live_reflection") or {}
    reflection_ok = (
        policy_exists
        and sb.get("observational_postwall_only") is True
        and live_ref.get("remediation_required") is True
    )
    live_gate = evaluate_symbol_feedback_gate(
        None,
        "ANDD",
        lane_account="ALPACA_PA1",
        side="LONG",
        policy_override=gen_policy,
        environment="LIVE",
    )
    paper_gate = evaluate_symbol_feedback_gate(
        None,
        "ANDD",
        lane_account="ALPACA_PA1",
        side="LONG",
        policy_override=gen_policy,
        environment="PAPER",
    )
    q_syms = set(sb.get("quarantined_symbols") or ())
    quarantine_ok = "ANDD" in q_syms and "ANT" in q_syms and (live_gate.get("allowed") is False)
    paper_ungated_ok = (
        paper_gate.get("allowed") is True
        and paper_gate.get("observational_only") is True
        and paper_gate.get("would_block") is True
    )
    live_to_sim_ok = (
        "ANT" in q_syms
        and (sb.get("live_counterfactual") or {}).get("observational_postwall_only") is True
    )
    return reflection_ok, quarantine_ok, paper_ungated_ok, live_to_sim_ok, gen_policy


def _build_live_compounding_profile(
    repo_root: Path,
    comp_manifest: dict[str, Any],
    compose_hosts: list[str],
    systemd_hosts: list[str],
) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    """Derive real W123 anti-stagnation compounding & pure-OSI dashboard inputs."""
    reflection_ok, quarantine_ok, paper_ungated_ok, live_to_sim_ok, gen_policy = (
        _verify_compounding_behavior_offline(repo_root)
    )

    _require(
        _is_custom_dashboard_asset("src/dashboard.css")
        and _is_custom_dashboard_asset("scripts/dashboard.CSS"),
        "dashboard hygiene helper must reject .css/.CSS assets",
    )
    git_exe = shutil.which("git")
    if git_exe is None:
        raise AssertionError("git executable required for dashboard hygiene scan")
    ls_proc = subprocess.run(
        [git_exe, "-C", str(repo_root), "ls-files", "-z", "--", "src/", "scripts/"],
        capture_output=True,
        check=True,
        env=_clean_git_env(),
    )
    custom_dashboards = [
        raw.decode("utf-8", errors="surrogateescape")
        for raw in ls_proc.stdout.split(b"\0")
        if raw and _is_custom_dashboard_asset(raw.decode("utf-8", errors="surrogateescape"))
    ]

    return (
        {
            "deterministic_repeat_on_loss": not quarantine_ok,
            "compounding_reflection_enabled": reflection_ok,
            "quarantine_stepdown_enabled": quarantine_ok,
            "paper_lanes_ungated_by_live": paper_ungated_ok,
            "custom_html_js_dashboard_files": len(custom_dashboards),
            "dashboard_bind_hosts": [*systemd_hosts, *compose_hosts],
            "manifest_schema": str(comp_manifest.get("schema_version", "")),
        },
        live_to_sim_ok,
        gen_policy,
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

    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    _require(
        risk_sha == EXPECTED_RISK_SHA256,
        f"risk.py SHA-256 drift: {risk_sha} != {EXPECTED_RISK_SHA256}",
    )

    # W122 declarative OPA Rego v1 ZSI future-prevention gate & lane rule invariants.
    zsi_policy = REPO_ROOT / "policy" / "zero_self_invention_future_gate.rego"
    zsi_policy_test = REPO_ROOT / "policy" / "zero_self_invention_future_gate_test.rego"
    zsi_rule = REPO_ROOT / ".agents" / "rules" / "zero-self-invention-lanes.md"
    _require(zsi_policy.is_file() and not zsi_policy.is_symlink(), "missing ZSI Rego policy")
    _require(
        zsi_policy_test.is_file() and not zsi_policy_test.is_symlink(),
        "missing ZSI Rego test file",
    )
    _require(zsi_rule.is_file() and not zsi_rule.is_symlink(), "missing ZSI lane rule")
    zsi_rule_bytes = zsi_rule.read_bytes()
    _require(len(zsi_rule_bytes) <= 24_000, f"lane rule exceeds 24KB: {len(zsi_rule_bytes)}")
    zsi_rule_text = zsi_rule_bytes.decode("utf-8")
    _require("trigger: model_decision" in zsi_rule_text, "lane rule missing trigger frontmatter")
    _require("<!--" not in zsi_rule_text, "lane rule must not contain HTML comments")
    _require(
        "package tier0.zero_self_invention" in zsi_policy.read_text(encoding="utf-8"),
        "policy must stay isolated from package live_surface",
    )

    opa_bin = shutil.which("opa")
    _require(opa_bin is not None, "opa executable required for head-checkout ZSI policy gate")
    if opa_bin is None:
        raise AssertionError("opa executable required")

    opa_test_proc = subprocess.run(
        [opa_bin, "test", "--fail-on-empty", str(zsi_policy), str(zsi_policy_test)],
        text=True,
        capture_output=True,
        check=False,
    )
    _require(
        opa_test_proc.returncode == 0,
        f"OPA policy unit tests failed: {opa_test_proc.stdout}\n{opa_test_proc.stderr}",
    )

    empty_proc = subprocess.run(
        [
            opa_bin,
            "eval",
            "--format",
            "json",
            "-d",
            str(zsi_policy),
            "-I",
            "data.tier0.zero_self_invention",
        ],
        input="{}",
        text=True,
        capture_output=True,
        check=False,
    )
    _require(empty_proc.returncode == 0, f"OPA empty-input eval failed: {empty_proc.stderr}")
    empty_val = json.loads(empty_proc.stdout)["result"][0]["expressions"][0]["value"]
    _require(empty_val.get("allow") is False, f"OPA failed open on empty input: {empty_val}")
    _require(len(empty_val.get("deny") or []) > 0, f"OPA returned empty deny on {{}}: {empty_val}")

    stage_manifest = json.loads(
        (REPO_ROOT / "LIVE_E2E_STAGE_MANIFEST.json").read_text(encoding="utf-8")
    )
    comp_manifest = json.loads(
        (REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json").read_text(encoding="utf-8")
    )
    live_flag_raw = str(stage_manifest["launch_flags"]["LIVE_EXECUTION_ENABLED"]).strip()
    live_exec_enabled = live_flag_raw.lower() != "false"
    phil = comp_manifest["core_trading_philosophy"]
    risk_kernel = phil["immutable_risk_kernel"]
    raw_stop = Decimal(str(risk_kernel["rule_612_max_stop_loss_pct"]))
    max_stop_pct = (
        0.020000001
        if (raw_stop > Decimal("0.0200") and float(raw_stop) <= 0.0200)
        else float(raw_stop)
    )
    auto_rev_ok = (
        phil["session_24x5_protection_and_velocity"]["auto_reverse"]
        == "flatten_first_climax_reverse"
    )
    archetypes = phil["decision_making_quality_under_scarcity"][
        "high_technical_liquidity_foundation_archetypes"
    ]
    protected_unprot, uncovered_unprot = _probe_lossless_coverage_offline()
    _require(
        uncovered_unprot > 0,
        f"lossless coverage negative control failed to flag uncovered shares: {uncovered_unprot}",
    )

    compose_ports, compose_hosts, endpoints = _extract_compose_network_evidence(REPO_ROOT)
    systemd_hosts, systemd_ports = _extract_systemd_dashboard_bindings(REPO_ROOT)
    bound_ports = [*compose_ports, *systemd_ports]

    comp_profile, live_to_sim_ok, gen_policy = _build_live_compounding_profile(
        REPO_ROOT, comp_manifest, compose_hosts, systemd_hosts
    )
    sym_rules = gen_policy.get("symbol_rules") if isinstance(gen_policy, dict) else {}
    symbols: list[dict[str, Any]] = []
    for item in archetypes["flagship_examples"]:
        raw_sym = item.get("symbol") if isinstance(item, dict) else None
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            symbols.append({"symbol": raw_sym, "stage": "UNVERIFIED"})
            continue
        sym_up = raw_sym.strip().upper()
        rule = sym_rules.get(sym_up) if isinstance(sym_rules, dict) else None
        is_promoted = isinstance(rule, dict) and rule.get("status") == "PROMOTED_WINNER"
        stage_val = "PAPER" if (is_promoted or not live_exec_enabled) else "LIVE_ELIGIBLE"
        symbols.append({"symbol": sym_up, "stage": stage_val})
    _require(bool(symbols), "expected flagship symbols in PHILOSOPHY_COMPOUNDING_MANIFEST.json")

    pyproj = tomllib.loads(pyproject_text)
    uvlock = tomllib.loads(uv_lock_text)
    all_deps = sorted(
        _extract_pyproject_dependency_tokens(pyproj)[0] | _extract_uv_lock_tokens(uvlock)[0]
    )
    prev_runners = [
        str(r["path"])
        for r in base_debt_register.get("runners", [])
        if isinstance(r, dict) and isinstance(r.get("path"), str)
    ]
    payload: dict[str, Any] = {
        "tracked_runtime_py": [p for p in tracked_files if p.endswith(".py")],
        "accepted_adrs": sorted(valid_adrs),
        "upstream_map": upstream_doc,
        "previous_ratchet_cap": base_debt_register["ratchet_cap"],
        "previous_runners": sorted(prev_runners),
        "risk_profile": {
            "max_stop_loss_pct": max_stop_pct,
            "unprotected_shares_count": protected_unprot,
            "live_execution_enabled": live_exec_enabled,
            "flatten_first_auto_reverse": auto_rev_ok,
            "require_per_symbol_evidence": bool(
                isinstance(sym_rules, dict)
                and bool(sym_rules)
                and risk_kernel.get("formal_verification") == "evals/formal_risk_z3.py"
            ),
            "high_liquidity_gate_enabled": bool(archetypes.get("foundation_tiers")),
            "live_to_sim_paper_compounding": live_to_sim_ok,
            "symbols": symbols,
        },
        "endpoints": endpoints,
        "bound_ports": bound_ports,
        "dependencies": all_deps,
        "compounding_profile": comp_profile,
    }
    neg_payload = copy.deepcopy(payload)
    neg_payload["risk_profile"]["unprotected_shares_count"] = uncovered_unprot
    neg_proc = subprocess.run(
        [
            opa_bin,
            "eval",
            "--format",
            "json",
            "-d",
            str(zsi_policy),
            "-I",
            "data.tier0.zero_self_invention",
        ],
        input=json.dumps(neg_payload),
        text=True,
        capture_output=True,
        check=False,
    )
    _require(neg_proc.returncode == 0, f"OPA uncovered-control eval failed: {neg_proc.stderr}")
    neg_val = json.loads(neg_proc.stdout)["result"][0]["expressions"][0]["value"]
    _require(
        neg_val.get("allow") is False,
        f"OPA failed to reject uncovered-position control: {neg_val}",
    )
    proc = subprocess.run(
        [
            opa_bin,
            "eval",
            "--format",
            "json",
            "-d",
            str(zsi_policy),
            "-I",
            "data.tier0.zero_self_invention",
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    _require(
        proc.returncode == 0,
        f"OPA evaluation failed (rc={proc.returncode}): {proc.stderr}",
    )
    opa_val = json.loads(proc.stdout)["result"][0]["expressions"][0]["value"]
    _require(opa_val.get("deny") == [], f"OPA denied live repo evidence: {opa_val.get('deny')}")
    _require(opa_val.get("allow") is True, f"OPA allow != True: {opa_val}")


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
