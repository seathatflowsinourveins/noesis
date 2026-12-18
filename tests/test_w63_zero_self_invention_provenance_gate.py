"""Wave 63 Permanent Mechanical & Constitutional Zero-Self-Invention Provenance Gate.

Strictly offline, zero-network, deterministic, and fail-closed under both normal
Python execution and `python -O` (never relies on stripped `assert` statements
for gate enforcement).
"""

from __future__ import annotations

import ast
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
from packaging.requirements import Requirement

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


def _is_boilerplate_init_py(path: Path) -> bool:
    """Return True iff __init__.py contains only docstring/import/__all__ boilerplate."""
    if not path.is_file():
        return True
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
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
                isinstance(t, ast.Name) and t.id in {"__all__", "__version__"} for t in node.targets
            )
            if targets_ok and isinstance(node.value, (ast.List, ast.Tuple, ast.Constant)):
                continue
            return False
        if isinstance(node, ast.AnnAssign):
            target_ok = isinstance(node.target, ast.Name) and node.target.id in {
                "__all__",
                "__version__",
            }
            if target_ok and (
                node.value is None or isinstance(node.value, (ast.List, ast.Tuple, ast.Constant))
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
            "--",
            *PROVENANCE_ROOTS,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=_clean_git_env(),
    )
    _require(
        proc.returncode == 0,
        f"git ls-files failed (rc={proc.returncode}): {proc.stderr.strip()}",
    )

    governed: list[str] = []
    for raw_line in proc.stdout.splitlines():
        rel = raw_line.strip()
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


def _load_base_debt_register(repo_root: Path) -> dict[str, Any] | None:
    """Read [self_invention_debt_register] from origin/main or main for monotonicity checks."""
    git_exe = shutil.which("git")
    if git_exe is None:
        return None
    safe_dir = f"safe.directory={repo_root.resolve().as_posix()}"
    env = _clean_git_env()
    for ref_spec in ("origin/main:upstream-map.toml", "main:upstream-map.toml"):
        proc = subprocess.run(
            [git_exe, "-c", safe_dir, "-C", str(repo_root), "show", ref_spec],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            continue
        base_doc = tomllib.loads(proc.stdout)
        reg = base_doc.get("self_invention_debt_register")
        return reg if isinstance(reg, dict) else None
    return None


def validate_self_invention_debt_register(
    upstream_doc: dict[str, Any],
    repo_root: Path,
    valid_adr_ids: set[str],
    *,
    base_debt_register: dict[str, Any] | None = None,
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

    if base_debt_register is not None:
        base_cap = base_debt_register.get("ratchet_cap")
        if isinstance(base_cap, int) and not isinstance(base_cap, bool) and ratchet_cap > base_cap:
            errors.append(f"debt_ratchet_cap_regressed_vs_base:{ratchet_cap}>{base_cap}")
        base_runners = base_debt_register.get("runners")
        if isinstance(base_runners, list):
            base_paths = {
                str(r["path"])
                for r in base_runners
                if isinstance(r, dict) and isinstance(r.get("path"), str)
            }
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

    uv_sources = pyproject_doc.get("tool", {}).get("uv", {}).get("sources", {})
    if isinstance(uv_sources, dict):
        for pkg_key, src_spec in uv_sources.items():
            pkg_names.add(_normalize_pkg_name(str(pkg_key)))
            raw_specs.append(str(src_spec).lower())

    return pkg_names, raw_specs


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

    for repo_slug, pkg_tokens in sorted(FIREWALLED_PR_REVIEW_FRAMEWORKS.items()):
        slug_lower = repo_slug.lower()
        norm_tokens = {_normalize_pkg_name(tok) for tok in pkg_tokens}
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
        if workflow_texts:
            for wf_name, wf_body in sorted(workflow_texts.items()):
                if slug_lower in wf_body.lower():
                    errors.append(
                        f"firewalled_pr_review_framework_in_workflow:{wf_name}:{repo_slug}"
                    )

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

    debt_errors = validate_self_invention_debt_register(
        upstream_doc,
        REPO_ROOT,
        valid_adrs,
        base_debt_register=_load_base_debt_register(REPO_ROOT),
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


def test_unregistered_frozen_debt_in_files_rejected() -> None:
    """Negative test: extra [files] frozen_self_invention_debt outside runners fails gate."""
    doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    valid_adrs = _load_valid_adr_ids(REPO_ROOT)
    extra_path = "scripts/unregistered_frozen_debt.py"
    doc["files"][extra_path] = {
        "upstream": "custom-unregistered",
        "how": "integrate",
        "adr": "ADR-0057",
        "disposition": "frozen_self_invention_debt",
    }
    errs = validate_self_invention_debt_register(doc, REPO_ROOT, valid_adrs)
    _require(
        f"unregistered_frozen_debt_in_files:['{extra_path}']" in errs,
        str(errs),
    )
