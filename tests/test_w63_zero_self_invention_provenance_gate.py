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
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.requirements import InvalidRequirement, Requirement

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

PROVENANCE_ROOTS: tuple[str, ...] = ("src/", "evals/", "scripts/", "pine/")
PROVENANCE_SUFFIXES: tuple[str, ...] = (".py", ".pine", ".sh", ".mjs", ".cjs")
ALLOWED_HOW_NON_RISK: frozenset[str] = frozenset({"install", "integrate", "build-on"})
ALLOWED_HOW_ALL: frozenset[str] = ALLOWED_HOW_NON_RISK | {"own-logic"}
OWN_LOGIC_ONLY_PATH = "src/tier0_sota/risk.py"
ADR_ID_RE = re.compile(r"^ADR-\d{4}$")

DEBT_REGISTER_HARD_CEILING = 9
FROZEN_DEBT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "evals/banked_api_failover.py",
        "evals/banked_api_sota/planner.py",
        "evals/jev_decision_engine.py",
        "evals/pr_review_eval_v2/ast_diff_context.py",
        "evals/pr_review_eval_v2/meter_and_grade.py",
        "evals/sota_frameworks_power_router.py",
        "evals/tiers_review_policy.py",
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


def _is_static_literal_value(node: ast.expr) -> bool:
    """True iff `node` is an `ast.Constant` or a flat list/tuple of `ast.Constant` only."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(isinstance(elt, ast.Constant) for elt in node.elts)
    return False


def _is_static_dotted_name(node: ast.expr) -> bool:
    """True iff `node` is a bare identifier or dotted attribute chain rooted at `ast.Name`."""
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Attribute):
        return _is_static_dotted_name(node.value)
    return False


def _is_static_annotation(node: ast.expr) -> bool:
    """True iff `node` is a purely static type annotation with no executable AST nodes."""
    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    if isinstance(node, ast.Attribute):
        return _is_static_dotted_name(node)
    if isinstance(node, ast.Subscript):
        return _is_static_dotted_name(node.value) and _is_static_annotation(node.slice)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_static_annotation(elt) for elt in node.elts)
    if isinstance(node, ast.BinOp):
        return (
            isinstance(node.op, ast.BitOr)
            and _is_static_annotation(node.left)
            and _is_static_annotation(node.right)
        )
    return False


def _is_boilerplate_init_py(path: Path) -> bool:
    """Return True iff __init__.py contains only docstring/import/__all__ boilerplate."""
    if not path.is_file():
        return False
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, OSError, UnicodeDecodeError):
        return False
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
                and _is_static_annotation(node.annotation)
                and (node.value is None or _is_static_literal_value(node.value))
            ):
                continue
            return False
        return False
    return True


def discover_tracked_provenance_files(repo_root: Path) -> list[str]:
    """List tracked `.py`, `.pine`, `.sh`, `.mjs`, `.cjs` files under governed roots."""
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
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
        env=_clean_git_env(),
    )
    _require(
        proc.returncode == 0,
        f"git ls-files failed (rc={proc.returncode}): {proc.stderr.strip()}",
    )

    governed: list[str] = []
    # NUL-delimited (`-z`) output is never C-quoted, so non-ASCII / special-character
    # paths (e.g. `scripts/café.py`) are discovered verbatim instead of as `"...\303\251..."`.
    for rel in proc.stdout.split("\x00"):
        if not rel:
            continue
        if not rel.lower().endswith(PROVENANCE_SUFFIXES):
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
        base_runners = base_debt_register.get("runners")
        if not isinstance(base_runners, list):
            errors.append("invalid_base_debt_runners")
        else:
            base_paths: set[str] = set()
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


def _extract_workflow_run_tokens(script: str) -> set[str]:
    """Extract normalized package/CLI tokens referenced inside a workflow `run:` script."""
    tokens: set[str] = set()
    joined = re.sub(r"\\\r?\n", " ", script)
    # Strip POSIX shell comments (only `#` at line start or preceded by horizontal whitespace).
    no_comments = re.sub(r"(?m)(?:^|(?<=[ \t]))#[^\n]*", "", joined)
    raw_words = re.split(r"[\s;|&()<>`\"']+", no_comments)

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

    for word in raw_words:
        if not word:
            continue
        _add_word_and_parts(word)
        if "=" in word:
            _add_word_and_parts(word.split("=", 1)[1])
            _add_word_and_parts(word.rsplit("=", 1)[-1])
        if "#egg=" in word.lower():
            egg_part = re.split(r"#egg=", word, maxsplit=1, flags=re.IGNORECASE)[1]
            _add_word_and_parts(egg_part.split("&", 1)[0])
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


def test_w63_live_repo_zero_self_invention_provenance_gate_passes() -> None:
    """Positive gate: 100% of tracked src/evals/scripts/pine files are mapped with valid ADRs."""
    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)
    _require(len(valid_adrs) >= 50, f"Expected >=50 ADRs under docs/adr/, found {len(valid_adrs)}")

    tracked_files = discover_tracked_provenance_files(REPO_ROOT)
    _require(
        len(tracked_files) >= 163,
        f"Expected >=163 governed code files, discovered {len(tracked_files)}",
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

    # 1. Ratchet cap raised above hard ceiling (9 -> 10)
    doc_cap = copy.deepcopy(base_doc)
    doc_cap["self_invention_debt_register"]["ratchet_cap"] = 10
    errs_cap = validate_self_invention_debt_register(doc_cap, REPO_ROOT, valid_adrs)
    _require(any(e.startswith("ratchet_cap_exceeds_ceiling:") for e in errs_cap), str(errs_cap))

    # 2. Adding a 10th unmapped runner overflows ratchet_cap AND triggers unmapped + new runner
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

    # 3. Swapping an existing runner for a new runner (count stays <= 9) STILL fails!
    doc_swap = copy.deepcopy(base_doc)
    doc_swap["self_invention_debt_register"]["runners"][0]["path"] = new_runner
    errs_swap = validate_self_invention_debt_register(doc_swap, REPO_ROOT, valid_adrs)
    _require(f"debt_register_admitted_new_runner:{new_runner}" in errs_swap, str(errs_swap))
    _require(f"debt_runner_unmapped_in_files:{new_runner}" in errs_swap, str(errs_swap))

    # 4. Merge-base monotonicity: reintroducing a retired runner vs base FAILS even if in allowlist!
    base_with_8 = copy.deepcopy(base_doc["self_invention_debt_register"])
    base_with_8["ratchet_cap"] = 8
    retired_path = base_with_8["runners"].pop(0)["path"]
    errs_mono = validate_self_invention_debt_register(
        base_doc, REPO_ROOT, valid_adrs, base_debt_register=base_with_8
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
